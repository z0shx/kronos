"""Kronos Predictor 训练器
基于 finetune/train_predictor.py 实现
"""

import sys
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Callable
from datetime import datetime
import asyncio
import logging
import time
import json

# 添加 finetune 目录到路径
sys.path.append(str(Path(__file__).parent.parent.parent.parent / "finetune"))

try:
    from .finetune_config import Config
    # 添加 finetune 目录到路径以导入原始模块
    finetune_path = str(Path(__file__).parent.parent.parent.parent / "finetune")
    if finetune_path not in sys.path:
        sys.path.append(finetune_path)
    
    from dataset import QlibDataset
    from model.kronos import KronosTokenizer, KronosPredictor
    from utils.training_utils import set_seed, get_model_size, format_time
    FINETUNE_AVAILABLE = True
except ImportError as e:
    FINETUNE_AVAILABLE = False
    print(f"Warning: finetune modules not available: {e}")
    
    # 提供备用的 set_seed 函数
    def set_seed(seed: int, rank: int = 0):
        """设置随机种子以确保可重现性"""
        import random
        actual_seed = seed + rank
        random.seed(actual_seed)
        np.random.seed(actual_seed)
        torch.manual_seed(actual_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(actual_seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    
    def get_model_size(model: torch.nn.Module) -> str:
        """计算模型参数数量"""
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if total_params >= 1e9:
            return f"{total_params / 1e9:.1f}B"
        elif total_params >= 1e6:
            return f"{total_params / 1e6:.1f}M"
        else:
            return f"{total_params / 1e3:.1f}K"
    
    def format_time(seconds: float) -> str:
        """格式化时间"""
        import datetime
        return str(datetime.timedelta(seconds=int(seconds)))

from utils.logger.logger import get_logger

logger = get_logger("core.finetune.predictor_trainer")


class PredictorTrainer:
    """Predictor 训练器"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """初始化 Predictor 训练器"""
        self.config = config or self._get_default_config()
        self.tokenizer = None
        self.predictor = None
        self.device = None
        self.training_active = False
        
        # 设置设备
        self._setup_device()
        
        # 创建保存目录
        self.save_dir = Path(self.config['save_path']) / self.config['predictor_save_folder_name']
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"PredictorTrainer initialized on device: {self.device}")
    
    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置"""
        return {
            'save_path': "checkpoints/finetune",
            'predictor_save_folder_name': "predictor",
            'pretrained_tokenizer_path': "NeoQuasar/Kronos-Tokenizer-base",
            'pretrained_predictor_path': "NeoQuasar/Kronos-Predictor-base",
            'epochs': 100,
            'batch_size': 16,
            'predictor_learning_rate': 1e-4,
            'adam_weight_decay': 1e-2,
            'adam_beta1': 0.9,
            'adam_beta2': 0.999,
            'accumulation_steps': 4,
            'log_interval': 10,
            'num_workers': 2,
            'seed': 42,
            'clip_grad_norm': 2.0,
            'predictor_loss_weight': 1.0
        }
    
    def _setup_device(self):
        """设置训练设备"""
        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")
            torch.cuda.set_device(0)
            logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
        else:
            self.device = torch.device("cpu")
            logger.info("Using CPU device")
    
    def load_models(
        self,
        tokenizer_path: Optional[str] = None,
        predictor_path: Optional[str] = None
    ) -> Tuple[bool, str]:
        """加载 Tokenizer 和 Predictor 模型"""
        try:
            if not FINETUNE_AVAILABLE:
                return False, "Finetune 模块不可用，请检查依赖"
            
            tokenizer_path = tokenizer_path or self.config['pretrained_tokenizer_path']
            predictor_path = predictor_path or self.config['pretrained_predictor_path']
            
            logger.info(f"Loading tokenizer from: {tokenizer_path}")
            logger.info(f"Loading predictor from: {predictor_path}")
            
            # 加载 Tokenizer
            self.tokenizer = KronosTokenizer.from_pretrained(tokenizer_path)
            self.tokenizer = self.tokenizer.to(self.device)
            self.tokenizer.eval()  # Tokenizer 在预测训练中保持评估模式
            
            # 加载 Predictor
            self.predictor = KronosPredictor.from_pretrained(predictor_path)
            self.predictor = self.predictor.to(self.device)
            
            # 获取模型大小信息
            tokenizer_size = get_model_size(self.tokenizer)
            predictor_size = get_model_size(self.predictor)
            
            logger.info(f"Models loaded successfully - Tokenizer: {tokenizer_size}, Predictor: {predictor_size}")
            return True, f"✅ 模型加载成功 - Tokenizer: {tokenizer_size}, Predictor: {predictor_size}"
            
        except Exception as e:
            error_msg = f"模型加载失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def create_dataloaders(self) -> Tuple[bool, str, Optional[Tuple]]:
        """创建数据加载器"""
        try:
            if not FINETUNE_AVAILABLE:
                return False, "Finetune 模块不可用", None
            
            logger.info("Creating dataloaders...")
            
            # 创建数据集
            train_dataset = QlibDataset('train')
            val_dataset = QlibDataset('val')
            
            logger.info(f"Train dataset size: {len(train_dataset)}, Val dataset size: {len(val_dataset)}")
            
            # 创建数据加载器
            from torch.utils.data import DataLoader
            
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.config['batch_size'],
                shuffle=True,
                num_workers=self.config['num_workers'],
                pin_memory=True,
                drop_last=True
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config['batch_size'],
                shuffle=False,
                num_workers=self.config['num_workers'],
                pin_memory=True,
                drop_last=False
            )
            
            logger.info(f"Dataloaders created. Train steps/epoch: {len(train_loader)}, Val steps: {len(val_loader)}")
            return True, "✅ 数据加载器创建成功", (train_loader, val_loader, train_dataset, val_dataset)
            
        except Exception as e:
            error_msg = f"数据加载器创建失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, None
    
    async def train(
        self,
        epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
        batch_size: Optional[int] = None,
        device: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        predictor_path: Optional[str] = None,
        progress_callback: Optional[Callable] = None,
        log_callback: Optional[Callable] = None
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """
        训练 Predictor 模型
        
        Args:
            epochs: 训练轮数
            learning_rate: 学习率
            batch_size: 批次大小
            device: 训练设备
            tokenizer_path: Tokenizer 模型路径
            predictor_path: Predictor 模型路径
            progress_callback: 进度回调函数
            log_callback: 日志回调函数
            
        Returns:
            (success, message, training_results)
        """
        try:
            if self.training_active:
                return False, "训练正在进行中，请等待完成", None
            
            self.training_active = True
            
            # 更新配置
            if epochs is not None:
                self.config['epochs'] = epochs
            if learning_rate is not None:
                self.config['predictor_learning_rate'] = learning_rate
            if batch_size is not None:
                self.config['batch_size'] = batch_size
            if device is not None:
                self._setup_device_from_string(device)
            
            # 设置随机种子
            set_seed(self.config['seed'], 0)
            
            if log_callback:
                log_callback("🚀 开始 Predictor 微调训练...")
                log_callback(f"📊 训练配置: epochs={self.config['epochs']}, lr={self.config['predictor_learning_rate']}, batch_size={self.config['batch_size']}")
                log_callback(f"🖥️ 训练设备: {self.device}")
                log_callback("=" * 50)
            
            # 加载模型
            if self.tokenizer is None or self.predictor is None:
                success, msg = self.load_models(tokenizer_path, predictor_path)
                if not success:
                    self.training_active = False
                    return False, msg, None
            
            # 创建数据加载器
            success, msg, dataloaders = self.create_dataloaders()
            if not success:
                self.training_active = False
                return False, msg, None
            
            train_loader, val_loader, train_dataset, val_dataset = dataloaders
            
            # 设置优化器和调度器（只优化 Predictor）
            optimizer = torch.optim.AdamW(
                self.predictor.parameters(),
                lr=self.config['predictor_learning_rate'],
                weight_decay=self.config['adam_weight_decay'],
                betas=(self.config['adam_beta1'], self.config['adam_beta2'])
            )
            
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer=optimizer,
                max_lr=self.config['predictor_learning_rate'],
                steps_per_epoch=len(train_loader),
                epochs=self.config['epochs'],
                pct_start=0.03,
                div_factor=10
            )
            
            # 训练循环
            start_time = time.time()
            best_val_loss = float('inf')
            training_results = {
                'train_losses': [],
                'val_losses': [],
                'best_val_loss': best_val_loss,
                'training_time': 0,
                'model_path': None
            }
            
            for epoch_idx in range(self.config['epochs']):
                if not self.training_active:  # 检查是否被停止
                    break
                
                epoch_start_time = time.time()
                
                # 训练阶段
                train_loss = await self._train_epoch(
                    epoch_idx, train_loader, train_dataset, optimizer, scheduler,
                    progress_callback, log_callback
                )
                
                if train_loss is None:  # 训练被中断
                    break
                
                # 验证阶段
                val_loss = await self._validate_epoch(
                    epoch_idx, val_loader, val_dataset, log_callback
                )
                
                if val_loss is None:  # 验证被中断
                    break
                
                # 记录结果
                training_results['train_losses'].append(train_loss)
                training_results['val_losses'].append(val_loss)
                
                # 保存最佳模型
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    training_results['best_val_loss'] = best_val_loss
                    
                    # 保存模型
                    save_path = self.save_dir / "checkpoints" / "best_model"
                    save_path.mkdir(parents=True, exist_ok=True)
                    self.predictor.save_pretrained(str(save_path))
                    training_results['model_path'] = str(save_path)
                    
                    if log_callback:
                        log_callback(f"💾 最佳模型已保存 (Val Loss: {best_val_loss:.4f})")
                
                # 更新进度
                if progress_callback:
                    progress = (epoch_idx + 1) / self.config['epochs']
                    progress_callback(progress, f"Epoch {epoch_idx + 1}/{self.config['epochs']} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
                
                # 记录时间
                epoch_time = time.time() - epoch_start_time
                total_time = time.time() - start_time
                
                if log_callback:
                    log_callback(f"Epoch {epoch_idx + 1}/{self.config['epochs']} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
                    log_callback(f"Epoch Time: {format_time(epoch_time)}, Total Time: {format_time(total_time)}")
                    log_callback("-" * 30)
                
                # 异步让出控制权
                await asyncio.sleep(0.01)
            
            training_results['training_time'] = time.time() - start_time
            
            if log_callback:
                log_callback("=" * 50)
                log_callback(f"✅ Predictor 训练完成!")
                log_callback(f"🏆 最佳验证损失: {best_val_loss:.4f}")
                log_callback(f"⏱️ 总训练时间: {format_time(training_results['training_time'])}")
                if training_results['model_path']:
                    log_callback(f"💾 模型保存路径: {training_results['model_path']}")
            
            self.training_active = False
            return True, "✅ Predictor 训练完成", training_results
            
        except Exception as e:
            self.training_active = False
            error_msg = f"Predictor 训练失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, None
    
    async def _train_epoch(
        self,
        epoch_idx: int,
        train_loader,
        train_dataset,
        optimizer,
        scheduler,
        progress_callback: Optional[Callable],
        log_callback: Optional[Callable]
    ) -> Optional[float]:
        """训练一个 epoch"""
        try:
            self.predictor.train()
            self.tokenizer.eval()  # Tokenizer 保持评估模式
            train_dataset.set_epoch_seed(epoch_idx * 10000)
            
            total_loss = 0.0
            batch_count = 0
            
            for i, (ori_batch_x, ori_batch_y) in enumerate(train_loader):
                if not self.training_active:
                    return None
                
                ori_batch_x = ori_batch_x.squeeze(0).to(self.device, non_blocking=True)
                ori_batch_y = ori_batch_y.squeeze(0).to(self.device, non_blocking=True)
                
                # 梯度累积循环
                current_batch_total_loss = 0.0
                for j in range(self.config['accumulation_steps']):
                    start_idx = j * (ori_batch_x.shape[0] // self.config['accumulation_steps'])
                    end_idx = (j + 1) * (ori_batch_x.shape[0] // self.config['accumulation_steps'])
                    batch_x = ori_batch_x[start_idx:end_idx]
                    batch_y = ori_batch_y[start_idx:end_idx]
                    
                    # 使用 Tokenizer 编码（不计算梯度）
                    with torch.no_grad():
                        zs, _, _, _ = self.tokenizer(batch_x)
                        _, z = zs
                    
                    # Predictor 前向传播
                    pred_y = self.predictor(z)
                    
                    # 损失计算
                    predictor_loss = F.mse_loss(pred_y, batch_y)
                    loss = predictor_loss * self.config['predictor_loss_weight']
                    
                    loss_scaled = loss / self.config['accumulation_steps']
                    current_batch_total_loss += loss.item()
                    loss_scaled.backward()
                
                # 优化器步骤
                torch.nn.utils.clip_grad_norm_(self.predictor.parameters(), max_norm=self.config['clip_grad_norm'])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                avg_loss = current_batch_total_loss / self.config['accumulation_steps']
                total_loss += avg_loss
                batch_count += 1
                
                # 日志记录
                if (i + 1) % self.config['log_interval'] == 0 and log_callback:
                    lr = optimizer.param_groups[0]['lr']
                    log_callback(f"  Step {i + 1}/{len(train_loader)} - LR: {lr:.6f}, Loss: {avg_loss:.4f}")
                
                # 异步让出控制权
                if i % 10 == 0:
                    await asyncio.sleep(0.001)
            
            return total_loss / batch_count if batch_count > 0 else 0.0
            
        except Exception as e:
            logger.error(f"Training epoch failed: {e}")
            return None
    
    async def _validate_epoch(
        self,
        epoch_idx: int,
        val_loader,
        val_dataset,
        log_callback: Optional[Callable]
    ) -> Optional[float]:
        """验证一个 epoch"""
        try:
            self.predictor.eval()
            self.tokenizer.eval()
            val_dataset.set_epoch_seed(0)
            
            total_val_loss = 0.0
            val_sample_count = 0
            
            with torch.no_grad():
                for ori_batch_x, ori_batch_y in val_loader:
                    if not self.training_active:
                        return None
                    
                    ori_batch_x = ori_batch_x.squeeze(0).to(self.device, non_blocking=True)
                    ori_batch_y = ori_batch_y.squeeze(0).to(self.device, non_blocking=True)
                    
                    # Tokenizer 编码
                    zs, _, _, _ = self.tokenizer(ori_batch_x)
                    _, z = zs
                    
                    # Predictor 预测
                    pred_y = self.predictor(z)
                    
                    # 损失计算
                    val_loss_item = F.mse_loss(pred_y, ori_batch_y)
                    
                    total_val_loss += val_loss_item.item() * ori_batch_x.size(0)
                    val_sample_count += ori_batch_x.size(0)
                    
                    # 异步让出控制权
                    await asyncio.sleep(0.001)
            
            return total_val_loss / val_sample_count if val_sample_count > 0 else 0.0
            
        except Exception as e:
            logger.error(f"Validation epoch failed: {e}")
            return None
    
    def _setup_device_from_string(self, device_str: str):
        """从字符串设置设备"""
        if device_str == "auto":
            self._setup_device()
        elif device_str == "cpu":
            self.device = torch.device("cpu")
        elif device_str.startswith("cuda"):
            if torch.cuda.is_available():
                self.device = torch.device(device_str)
                cuda_id = int(device_str.split(":")[-1]) if ":" in device_str else 0
                torch.cuda.set_device(cuda_id)
            else:
                self.device = torch.device("cpu")
                logger.warning("CUDA not available, falling back to CPU")
        
        # 移动模型到新设备
        if self.tokenizer is not None:
            self.tokenizer = self.tokenizer.to(self.device)
        if self.predictor is not None:
            self.predictor = self.predictor.to(self.device)
    
    def stop_training(self):
        """停止训练"""
        self.training_active = False
        logger.info("Training stop requested")
    
    def get_training_status(self) -> Dict[str, Any]:
        """获取训练状态"""
        return {
            'training_active': self.training_active,
            'device': str(self.device),
            'tokenizer_loaded': self.tokenizer is not None,
            'predictor_loaded': self.predictor is not None,
            'save_dir': str(self.save_dir)
        }