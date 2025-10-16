"""
OKX CLI Trainer Module
集成 Kronos 微调功能的训练器模块
"""

import os
import sys
import time
import json
import yaml
import logging
import traceback
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.distributed as dist

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from model import Kronos, KronosTokenizer, KronosPredictor
from finetune_csv.config_loader import ConfigLoader, CustomFinetuneConfig
from finetune_csv.finetune_tokenizer import train_tokenizer, set_seed, setup_logging as setup_tokenizer_logging
from finetune_csv.finetune_base_model import train_model, create_dataloaders, setup_logging as setup_basemodel_logging
from .config_generator import ConfigGenerator


class KronosTrainer:
    """Kronos 模型训练器"""
    
    def __init__(self, config_path: Optional[str] = None, logger: Optional[logging.Logger] = None):
        """
        初始化训练器
        
        Args:
            config_path: 配置文件路径
            logger: 日志记录器
        """
        self.config_path = config_path
        self.logger = logger or self._setup_default_logger()
        self.config = None
        self.device = None
        self.rank = 0
        self.world_size = 1
        self.local_rank = 0
        
        if config_path and os.path.exists(config_path):
            self._load_config()
            self._setup_device()
    
    def _setup_default_logger(self) -> logging.Logger:
        """设置默认日志记录器"""
        logger = logging.getLogger("okx_trainer")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def _load_config(self):
        """加载配置文件"""
        try:
            self.config = CustomFinetuneConfig(self.config_path)
            self.logger.info(f"配置文件加载成功: {self.config_path}")
        except Exception as e:
            self.logger.error(f"配置文件加载失败: {e}")
            raise
    
    def _setup_device(self):
        """设置设备配置"""
        self.rank = int(os.environ.get("RANK", "0"))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", str(getattr(self.config, 'device_id', 0))))
        
        if self.config.use_cuda and torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device(f"cuda:{self.local_rank}")
        else:
            self.device = torch.device("cpu")
        
        self.logger.info(f"使用设备: {self.device} (rank={self.rank}, world_size={self.world_size})")
    
    def _setup_distributed(self):
        """设置分布式训练"""
        if self.world_size > 1 and torch.cuda.is_available():
            backend = os.environ.get("DIST_BACKEND", "nccl").lower()
            if not dist.is_initialized():
                dist.init_process_group(backend=backend)
            self.logger.info(f"分布式训练已初始化: backend={backend}, world_size={self.world_size}")
        else:
            self.logger.info("未启用分布式训练，使用单GPU/CPU训练")
    
    def _create_directories(self):
        """创建必要的目录"""
        os.makedirs(self.config.tokenizer_save_path, exist_ok=True)
        os.makedirs(self.config.basemodel_save_path, exist_ok=True)
        self.logger.info(f"创建目录: {self.config.tokenizer_save_path}")
        self.logger.info(f"创建目录: {self.config.basemodel_save_path}")
    
    def _check_existing_models(self) -> Tuple[bool, bool]:
        """检查现有模型"""
        tokenizer_exists = os.path.exists(self.config.tokenizer_best_model_path)
        basemodel_exists = os.path.exists(self.config.basemodel_best_model_path)
        
        self.logger.info(f"Tokenizer 模型存在: {tokenizer_exists}")
        self.logger.info(f"Basemodel 模型存在: {basemodel_exists}")
        
        return tokenizer_exists, basemodel_exists
    
    def train_tokenizer_phase(self, progress_callback=None) -> bool:
        """
        训练 Tokenizer 阶段
        
        Args:
            progress_callback: 进度回调函数
            
        Returns:
            bool: 训练是否成功
        """
        self.logger.info("=" * 60)
        self.logger.info("开始 Tokenizer 微调阶段")
        self.logger.info("=" * 60)
        
        tokenizer_exists, _ = self._check_existing_models()
        if tokenizer_exists and self.config.skip_existing:
            self.logger.info("Tokenizer 模型已存在，跳过训练")
            return True
        
        try:
            # 设置日志
            log_dir = os.path.join(self.config.base_save_path, "logs")
            logger = setup_tokenizer_logging(self.config.exp_name, log_dir, self.rank)
            
            # 设置随机种子
            set_seed(self.config.seed)
            
            # 加载或初始化 tokenizer
            if getattr(self.config, 'pre_trained_tokenizer', True):
                logger.info("加载预训练 tokenizer...")
                tokenizer = KronosTokenizer.from_pretrained(self.config.pretrained_tokenizer_path)
            else:
                logger.info("随机初始化 Tokenizer 架构")
                cfg_path = os.path.join(self.config.pretrained_tokenizer_path, 'config.json')
                with open(cfg_path, 'r') as f:
                    arch = json.load(f)
                tokenizer = KronosTokenizer(
                    d_in=arch.get('d_in', 6),
                    d_model=arch.get('d_model', 256),
                    n_heads=arch.get('n_heads', 4),
                    ff_dim=arch.get('ff_dim', 512),
                    n_enc_layers=arch.get('n_enc_layers', 4),
                    n_dec_layers=arch.get('n_dec_layers', 4),
                    ffn_dropout_p=arch.get('ffn_dropout_p', 0.0),
                    attn_dropout_p=arch.get('attn_dropout_p', 0.0),
                    resid_dropout_p=arch.get('resid_dropout_p', 0.0),
                    s1_bits=arch.get('s1_bits', 10),
                    s2_bits=arch.get('s2_bits', 10),
                    beta=arch.get('beta', 0.05),
                    gamma0=arch.get('gamma0', 1.0),
                    gamma=arch.get('gamma', 1.1),
                    zeta=arch.get('zeta', 0.05),
                    group_size=arch.get('group_size', 4)
                )
            
            tokenizer = tokenizer.to(self.device)
            
            model_size = sum(p.numel() for p in tokenizer.parameters())
            logger.info(f"Tokenizer 参数量: {model_size:,}")
            
            # 记录训练配置
            logger.info("=== 训练配置 ===")
            logger.info(f"数据路径: {self.config.data_path}")
            logger.info(f"回看窗口: {self.config.lookback_window}")
            logger.info(f"预测窗口: {self.config.predict_window}")
            logger.info(f"批次大小: {self.config.batch_size}")
            logger.info(f"学习率: {self.config.tokenizer_learning_rate}")
            logger.info(f"训练轮数: {self.config.tokenizer_epochs}")
            logger.info(f"设备: {self.device}")
            
            # 开始训练
            logger.info("开始 tokenizer 微调训练...")
            start_time = time.time()
            
            # 调用进度回调
            if progress_callback:
                progress_callback("tokenizer", 0, "开始训练")
            
            best_val_loss = train_tokenizer(
                tokenizer,
                self.device,
                self.config,
                self.config.tokenizer_save_path,
                logger,
            )
            
            training_time = time.time() - start_time
            
            final_msg = f"Tokenizer 训练完成！最佳验证损失: {best_val_loss:.4f}\n训练时间: {training_time/60:.2f} 分钟\n模型保存至: {self.config.tokenizer_save_path}"
            logger.info(final_msg)
            self.logger.info(final_msg)
            
            # 调用进度回调
            if progress_callback:
                progress_callback("tokenizer", 100, "训练完成")
            
            return True
            
        except Exception as e:
            error_msg = f"Tokenizer 训练失败: {str(e)}"
            self.logger.error(error_msg)
            self.logger.error(traceback.format_exc())
            if progress_callback:
                progress_callback("tokenizer", -1, f"训练失败: {str(e)}")
            return False
    
    def train_basemodel_phase(self, progress_callback=None) -> bool:
        """
        训练 Basemodel 阶段
        
        Args:
            progress_callback: 进度回调函数
            
        Returns:
            bool: 训练是否成功
        """
        self.logger.info("=" * 60)
        self.logger.info("开始 Basemodel 微调阶段")
        self.logger.info("=" * 60)
        
        # 检查微调后的 tokenizer 是否存在
        if getattr(self.config, 'pre_trained_tokenizer', True):
            if not os.path.exists(self.config.finetuned_tokenizer_path):
                error_msg = f"微调后的 tokenizer 不存在: {self.config.finetuned_tokenizer_path}"
                self.logger.error(error_msg)
                if progress_callback:
                    progress_callback("basemodel", -1, error_msg)
                return False
        
        _, basemodel_exists = self._check_existing_models()
        if basemodel_exists and self.config.skip_existing:
            self.logger.info("Basemodel 模型已存在，跳过训练")
            return True
        
        try:
            # 设置日志
            log_dir = os.path.join(self.config.base_save_path, "logs")
            logger = setup_basemodel_logging(self.config.exp_name, log_dir, self.rank)
            
            # 设置随机种子
            set_seed(self.config.seed)
            
            # 加载微调后的 tokenizer
            if getattr(self.config, 'pre_trained_tokenizer', True):
                logger.info("加载微调后的 tokenizer...")
                tokenizer = KronosTokenizer.from_pretrained(self.config.finetuned_tokenizer_path)
            else:
                logger.info("随机初始化 Tokenizer 架构用于 Predictor 训练")
                cfg_path = os.path.join(self.config.pretrained_tokenizer_path, 'config.json')
                with open(cfg_path, 'r') as f:
                    arch = json.load(f)
                tokenizer = KronosTokenizer(
                    d_in=arch.get('d_in', 6),
                    d_model=arch.get('d_model', 256),
                    n_heads=arch.get('n_heads', 4),
                    ff_dim=arch.get('ff_dim', 512),
                    n_enc_layers=arch.get('n_enc_layers', 4),
                    n_dec_layers=arch.get('n_dec_layers', 4),
                    ffn_dropout_p=arch.get('ffn_dropout_p', 0.0),
                    attn_dropout_p=arch.get('attn_dropout_p', 0.0),
                    resid_dropout_p=arch.get('resid_dropout_p', 0.0),
                    s1_bits=arch.get('s1_bits', 10),
                    s2_bits=arch.get('s2_bits', 10),
                    beta=arch.get('beta', 0.05),
                    gamma0=arch.get('gamma0', 1.0),
                    gamma=arch.get('gamma', 1.1),
                    zeta=arch.get('zeta', 0.05),
                    group_size=arch.get('group_size', 4)
                )
            
            tokenizer = tokenizer.to(self.device)
            
            # 加载预训练的 predictor
            if getattr(self.config, 'pre_trained_predictor', True):
                logger.info("加载预训练 predictor...")
                model = Kronos.from_pretrained(self.config.pretrained_predictor_path)
            else:
                logger.info("随机初始化 Predictor 架构")
                cfg_path = os.path.join(self.config.pretrained_predictor_path, 'config.json')
                with open(cfg_path, 'r') as f:
                    arch = json.load(f)
                model = Kronos(
                    s1_bits=arch.get('s1_bits', 10),
                    s2_bits=arch.get('s2_bits', 10),
                    n_layers=arch.get('n_layers', 12),
                    d_model=arch.get('d_model', 832),
                    n_heads=arch.get('n_heads', 16),
                    ff_dim=arch.get('ff_dim', 2048),
                    ffn_dropout_p=arch.get('ffn_dropout_p', 0.2),
                    attn_dropout_p=arch.get('attn_dropout_p', 0.0),
                    resid_dropout_p=arch.get('resid_dropout_p', 0.2),
                    token_dropout_p=arch.get('token_dropout_p', 0.0),
                    learn_te=arch.get('learn_te', True)
                )
            
            model = model.to(self.device)
            
            model_size = sum(p.numel() for p in model.parameters())
            logger.info(f"模型参数量: {model_size:,}")
            
            # 记录训练配置
            logger.info("=== 训练配置 ===")
            logger.info(f"数据路径: {self.config.data_path}")
            logger.info(f"回看窗口: {self.config.lookback_window}")
            logger.info(f"预测窗口: {self.config.predict_window}")
            logger.info(f"批次大小: {self.config.batch_size}")
            logger.info(f"学习率: {self.config.predictor_learning_rate}")
            logger.info(f"训练轮数: {self.config.basemodel_epochs}")
            logger.info(f"设备: {self.device}")
            logger.info(f"Tokenizer 路径: {self.config.finetuned_tokenizer_path}")
            logger.info(f"预训练模型路径: {self.config.pretrained_predictor_path}")
            
            # 开始训练
            logger.info("开始微调训练...")
            start_time = time.time()
            
            # 调用进度回调
            if progress_callback:
                progress_callback("basemodel", 0, "开始训练")
            
            best_val_loss = train_model(
                model,
                tokenizer,
                self.device,
                self.config,
                self.config.basemodel_save_path,
                logger,
            )
            
            training_time = time.time() - start_time
            
            final_msg = f"Basemodel 训练完成！最佳验证损失: {best_val_loss:.4f}\n训练时间: {training_time/60:.2f} 分钟\n模型保存至: {self.config.basemodel_save_path}"
            logger.info(final_msg)
            self.logger.info(final_msg)
            
            # 调用进度回调
            if progress_callback:
                progress_callback("basemodel", 100, "训练完成")
            
            return True
            
        except Exception as e:
            error_msg = f"Basemodel 训练失败: {str(e)}"
            self.logger.error(error_msg)
            self.logger.error(traceback.format_exc())
            if progress_callback:
                progress_callback("basemodel", -1, f"训练失败: {str(e)}")
            return False
    
    def run_sequential_training(self, progress_callback=None) -> bool:
        """
        运行顺序训练（tokenizer -> basemodel）
        
        Args:
            progress_callback: 进度回调函数，接收 (phase, progress, message) 参数
            
        Returns:
            bool: 训练是否成功
        """
        if not self.config:
            self.logger.error("配置未加载，无法开始训练")
            return False
        
        self.logger.info("开始 Kronos 模型顺序微调训练")
        self.logger.info(f"实验名称: {self.config.experiment_name}")
        self.logger.info(f"实验描述: {self.config.experiment_description}")
        
        # 设置分布式训练
        self._setup_distributed()
        
        # 创建目录
        self._create_directories()
        
        # 检查现有模型
        tokenizer_exists, basemodel_exists = self._check_existing_models()
        
        total_start_time = time.time()
        
        try:
            # 阶段1: 训练 Tokenizer
            if self.config.train_tokenizer:
                success = self.train_tokenizer_phase(progress_callback)
                if not success:
                    self.logger.error("Tokenizer 训练失败，终止训练")
                    return False
            else:
                self.logger.info("跳过 Tokenizer 训练阶段")
            
            # 阶段2: 训练 Basemodel
            if self.config.train_basemodel:
                success = self.train_basemodel_phase(progress_callback)
                if not success:
                    self.logger.error("Basemodel 训练失败，终止训练")
                    return False
            else:
                self.logger.info("跳过 Basemodel 训练阶段")
            
            total_time = time.time() - total_start_time
            
            self.logger.info("=" * 60)
            self.logger.info("训练完成！")
            self.logger.info("=" * 60)
            self.logger.info(f"总训练时间: {total_time/60:.2f} 分钟")
            self.logger.info(f"Tokenizer 模型: {self.config.tokenizer_best_model_path}")
            self.logger.info(f"Basemodel 模型: {self.config.basemodel_best_model_path}")
            self.logger.info("=" * 60)
            
            return True
            
        except Exception as e:
            self.logger.error(f"训练过程中发生错误: {str(e)}")
            self.logger.error(traceback.format_exc())
            return False
    
    def create_config_from_params(self, **kwargs) -> str:
        """
        从参数创建配置文件
        
        Args:
            **kwargs: 配置参数
            
        Returns:
            str: 生成的配置文件路径
        """
        generator = ConfigGenerator(self.logger)
        
        # 检查必需参数
        required_params = [
            'data_path', 'exp_name', 'pretrained_tokenizer_path',
            'pretrained_predictor_path', 'base_save_path'
        ]
        
        for param in required_params:
            if param not in kwargs:
                raise ValueError(f"缺少必需参数: {param}")
        
        # 生成配置文件
        config_path = generator.generate_and_save_config(**kwargs)
        self.logger.info(f"配置文件已生成: {config_path}")
        
        return config_path
    
    def create_config_from_okx_data(self, symbol: str, timeframe: str, **kwargs) -> str:
        """
        从 OKX 数据参数创建配置文件
        
        Args:
            symbol: 交易对符号
            timeframe: 时间框架
            **kwargs: 其他配置参数
            
        Returns:
            str: 生成的配置文件路径
        """
        generator = ConfigGenerator(self.logger)
        
        # 检查必需参数
        required_params = [
            'data_path', 'pretrained_tokenizer_path',
            'pretrained_predictor_path', 'base_save_path'
        ]
        
        for param in required_params:
            if param not in kwargs:
                raise ValueError(f"缺少必需参数: {param}")
        
        # 生成配置文件
        config_path = generator.create_config_from_okx_data(
            symbol=symbol,
            timeframe=timeframe,
            **kwargs
        )
        self.logger.info(f"OKX 配置文件已生成: {config_path}")
        
        return config_path
    
    def validate_config(self, config_path: str) -> bool:
        """
        验证配置文件
        
        Args:
            config_path: 配置文件路径
            
        Returns:
            bool: 配置是否有效
        """
        try:
            config = CustomFinetuneConfig(config_path)
            
            # 检查必要的路径
            if not config.data_path or not os.path.exists(config.data_path):
                self.logger.error(f"数据文件不存在: {config.data_path}")
                return False
            
            if not config.pretrained_tokenizer_path or not os.path.exists(config.pretrained_tokenizer_path):
                self.logger.error(f"预训练 tokenizer 路径不存在: {config.pretrained_tokenizer_path}")
                return False
            
            if not config.pretrained_predictor_path or not os.path.exists(config.pretrained_predictor_path):
                self.logger.error(f"预训练 predictor 路径不存在: {config.pretrained_predictor_path}")
                return False
            
            self.logger.info("配置文件验证通过")
            return True
            
        except Exception as e:
            self.logger.error(f"配置文件验证失败: {e}")
            return False
    
    def train(self, config_path: str, skip_tokenizer: bool = False, skip_basemodel: bool = False, progress_callback=None) -> dict:
        """
        执行 Kronos 模型微调训练
        
        Args:
            config_path: 配置文件路径
            skip_tokenizer: 是否跳过 tokenizer 训练
            skip_basemodel: 是否跳过 basemodel 训练
            progress_callback: 进度回调函数
            
        Returns:
            dict: 训练结果
        """
        if skip_tokenizer and skip_basemodel:
            raise ValueError("不能同时跳过 tokenizer 和 basemodel 训练")
        
        total_start_time = time.time()
        
        # 加载配置
        self.config_path = config_path
        self._load_config()
        self._setup_device()
        
        # 设置训练阶段
        self.config.train_tokenizer = not skip_tokenizer
        self.config.train_basemodel = not skip_basemodel
        
        # 创建进度监控器
        monitor = TrainingProgressMonitor(self.logger)
        
        # 包装进度回调
        def wrapped_callback(stage: str, progress: int, message: str):
            monitor.update_progress(progress, message)
            if progress_callback:
                # 提供更详细的进度信息
                metrics = {
                    "message": message,
                    "stage": stage,
                    "timestamp": time.time(),
                    "elapsed_time": time.time() - total_start_time
                }
                progress_callback(stage, progress, 100, metrics)
        
        results = {}
        
        try:
            # 执行顺序训练
            success = self.run_sequential_training(wrapped_callback)
            
            # 完成最后一个阶段
            monitor.finish_phase(success)
            
            if success:
                total_time = time.time() - total_start_time
                results['total_time'] = f"{total_time/60:.2f} 分钟"
                results['success'] = True
                
                # 收集训练结果
                if not skip_tokenizer:
                    results['tokenizer'] = {
                        'final_loss': 'N/A',  # 这里应该从实际训练中获取
                        'training_time': 'N/A',
                        'model_path': self.config.tokenizer_best_model_path
                    }
                
                if not skip_basemodel:
                    results['basemodel'] = {
                        'final_loss': 'N/A',  # 这里应该从实际训练中获取
                        'training_time': 'N/A',
                        'model_path': self.config.basemodel_best_model_path
                    }
                
                # 记录训练摘要
                monitor.log_summary()
                self.logger.info("🎉 训练成功完成")
            else:
                results['success'] = False
                results['error'] = "训练失败"
                
        except Exception as e:
            error_msg = f"训练过程中发生错误: {e}"
            self.logger.error(error_msg, exc_info=True)
            
            # 完成当前阶段（失败）
            monitor.finish_phase(False)
            monitor.log_summary()
            
            # 提供详细的错误信息
            full_traceback = traceback.format_exc()
            self.logger.error(f"完整错误堆栈:\n{full_traceback}")
            
            results['success'] = False
            results['error'] = str(e)
            results['traceback'] = full_traceback
            results['summary'] = monitor.get_summary()
        
        return results


class TrainingProgressMonitor:
    """训练进度监控器"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger("progress_monitor")
        self.current_phase = None
        self.current_progress = 0
        self.start_time = None
        self.phase_history = []
        self.last_update_time = None
        self.update_interval = 5.0  # 最小更新间隔（秒）
    
    def start_phase(self, phase: str):
        """开始新阶段"""
        if self.current_phase:
            # 完成上一个阶段
            self.finish_phase(True)
        
        self.current_phase = phase
        self.current_progress = 0
        self.start_time = time.time()
        self.last_update_time = self.start_time
        
        self.logger.info("=" * 50)
        self.logger.info(f"🚀 开始阶段: {phase}")
        self.logger.info("=" * 50)
    
    def update_progress(self, progress: int, message: str = "", force_update: bool = False):
        """更新进度"""
        current_time = time.time()
        
        # 控制更新频率，避免日志过多
        if not force_update and self.last_update_time:
            if current_time - self.last_update_time < self.update_interval:
                return
        
        self.current_progress = progress
        elapsed = current_time - self.start_time if self.start_time else 0
        
        if progress >= 0:
            # 计算预估剩余时间
            if progress > 0:
                estimated_total = elapsed * 100 / progress
                remaining = estimated_total - elapsed
                eta_str = f"ETA: {remaining/60:.1f}分钟" if remaining > 60 else f"ETA: {remaining:.0f}秒"
            else:
                eta_str = "ETA: 计算中..."
            
            # 创建进度条
            bar_length = 30
            filled_length = int(bar_length * progress // 100)
            bar = "█" * filled_length + "░" * (bar_length - filled_length)
            
            self.logger.info(f"[{self.current_phase}] {bar} {progress:3d}% | {message}")
            self.logger.info(f"    ⏱️  耗时: {elapsed/60:.1f}分钟 | {eta_str}")
        else:
            self.logger.error(f"[{self.current_phase}] ❌ 错误: {message}")
        
        self.last_update_time = current_time
    
    def finish_phase(self, success: bool = True):
        """完成阶段"""
        if not self.current_phase:
            return
            
        elapsed = time.time() - self.start_time if self.start_time else 0
        status = "✅ 成功" if success else "❌ 失败"
        
        # 记录阶段历史
        self.phase_history.append({
            'phase': self.current_phase,
            'success': success,
            'duration': elapsed,
            'final_progress': self.current_progress
        })
        
        self.logger.info("=" * 50)
        self.logger.info(f"{status} 阶段 {self.current_phase} 完成")
        self.logger.info(f"    ⏱️  总耗时: {elapsed/60:.2f} 分钟")
        self.logger.info("=" * 50)
    
    def get_summary(self) -> dict:
        """获取训练摘要"""
        total_time = sum(phase['duration'] for phase in self.phase_history)
        successful_phases = [phase for phase in self.phase_history if phase['success']]
        
        return {
            'total_phases': len(self.phase_history),
            'successful_phases': len(successful_phases),
            'total_time': total_time,
            'phases': self.phase_history
        }
    
    def log_summary(self):
        """记录训练摘要"""
        summary = self.get_summary()
        
        self.logger.info("🎯 训练摘要")
        self.logger.info("=" * 60)
        self.logger.info(f"总阶段数: {summary['total_phases']}")
        self.logger.info(f"成功阶段: {summary['successful_phases']}")
        self.logger.info(f"总耗时: {summary['total_time']/60:.2f} 分钟")
        
        for phase in summary['phases']:
            status = "✅" if phase['success'] else "❌"
            self.logger.info(f"  {status} {phase['phase']}: {phase['duration']/60:.2f} 分钟")
        
        self.logger.info("=" * 60)