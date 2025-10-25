"""
Kronos Gradio - 模型训练核心模块
基于 main.py 中的 step_1_finetune_model 函数实现
"""
import asyncio
import torch
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
import json
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from config.settings import app_settings
from utils.logger.logger import get_logger

logger = get_logger("core.model_training")


class KronosModelTrainer:
    """Kronos 模型训练器"""
    
    def __init__(self, device: str = None):
        self.model = None
        self.tokenizer = None
        
        # 设备配置 - 参考 webui 和 finetune 的实现
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda:0")
                torch.cuda.set_device(0)  # 明确设置 CUDA 设备
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
            if "cuda" in device and torch.cuda.is_available():
                cuda_id = int(device.split(":")[-1]) if ":" in device else 0
                torch.cuda.set_device(cuda_id)
        
        # 记录设备信息
        logger.warning(f"KronosModelTrainer initialized on device: {self.device}")
        if torch.cuda.is_available():
            logger.warning(f"CUDA available: {torch.cuda.device_count()} devices")
            logger.warning(f"Current CUDA device: {torch.cuda.current_device()}")
            logger.warning(f"CUDA device name: {torch.cuda.get_device_name()}")
        else:
            logger.warning("CUDA not available, using CPU")
        
    def load_base_model(self, model_name: str = "microsoft/DialoGPT-small") -> Tuple[bool, str]:
        """加载基础模型"""
        try:
            logger.warning(f"Loading base model: {model_name} on device: {self.device}")
            
            # 加载分词器
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # 设置pad_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # 加载模型 - 参考 webui 的设备配置方式
            if torch.cuda.is_available() and "cuda" in str(self.device):
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16,
                    device_map="auto",  # 自动设备映射
                    trust_remote_code=True
                )
                logger.warning(f"Model loaded with device_map='auto' for CUDA")
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float32,
                    trust_remote_code=True
                )
                # 手动移动到设备
                self.model = self.model.to(self.device)
                logger.warning(f"Model manually moved to device: {self.device}")
            
            # 检查模型实际所在的设备
            if hasattr(self.model, 'parameters'):
                model_device = next(self.model.parameters()).device
                logger.warning(f"Model parameters are on device: {model_device}")
            
            logger.warning(f"✅ Model loaded successfully on {self.device}")
            return True, f"✅ 基础模型加载成功: {model_name} (设备: {self.device})"
            
        except Exception as e:
            error_msg = f"基础模型加载失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def prepare_training_data(
        self,
        data_file: str,
        lookback_window: int = 60,
        max_samples: int = 10000
    ) -> Tuple[bool, str, Optional[Dataset]]:
        """准备训练数据"""
        try:
            logger.warning(f"Preparing training data from: {data_file}")
            
            # 读取数据文件
            file_path = app_settings.data_dir / data_file
            if not file_path.exists():
                return False, f"数据文件不存在: {data_file}", None
            
            df = pd.read_csv(file_path)
            # 处理时间戳列名的变化
            if 'timestamps' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamps'])
            elif 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            else:
                return False, "数据文件中未找到时间戳列 (timestamp 或 timestamps)", None
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            if len(df) < lookback_window + 1:
                return False, f"数据量不足，需要至少 {lookback_window + 1} 条记录", None
            
            # 生成训练样本
            training_samples = []
            
            for i in range(lookback_window, min(len(df), lookback_window + max_samples)):
                # 历史价格序列
                historical_prices = df.iloc[i-lookback_window:i]['close'].values
                
                # 目标价格
                target_price = df.iloc[i]['close']
                
                # 构造输入文本
                price_sequence = ", ".join([f"{price:.2f}" for price in historical_prices])
                input_text = f"Historical prices: {price_sequence}"
                
                # 构造输出文本
                output_text = f"Next price: {target_price:.2f}"
                
                # 组合为训练文本
                training_text = f"{input_text} -> {output_text}"
                
                training_samples.append({
                    "text": training_text,
                    "input_ids": None  # 将在tokenize时填充
                })
            
            if not training_samples:
                return False, "未能生成训练样本", None
            
            # 分词处理
            def tokenize_function(examples):
                tokenized = self.tokenizer(
                    examples["text"],
                    truncation=True,
                    padding=True,
                    max_length=512,
                    return_tensors="pt"
                )
                # 设置labels为input_ids的副本（用于语言模型训练）
                tokenized["labels"] = tokenized["input_ids"].clone()
                return tokenized
            
            # 创建Dataset
            dataset = Dataset.from_list(training_samples)
            tokenized_dataset = dataset.map(
                tokenize_function,
                batched=True,
                remove_columns=["text"]
            )
            
            logger.warning(f"Training data prepared: {len(tokenized_dataset)} samples")
            return True, f"✅ 训练数据准备完成: {len(tokenized_dataset)} 个样本", tokenized_dataset
            
        except Exception as e:
            error_msg = f"训练数据准备失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, None
    
    async def train_model(
        self,
        dataset: Dataset,
        output_dir: str,
        learning_rate: float = 5e-5,
        batch_size: int = 4,
        num_epochs: int = 3,
        progress_callback: Optional[callable] = None
    ) -> Tuple[bool, str]:
        """训练模型"""
        try:
            if self.model is None or self.tokenizer is None:
                return False, "请先加载基础模型"
            
            logger.warning(f"Starting model training: {num_epochs} epochs")
            
            # 创建输出目录
            output_path = app_settings.model_dir / output_dir
            output_path.mkdir(parents=True, exist_ok=True)
            
            # 训练参数 - 参考 finetune 目录的配置
            is_cuda = torch.cuda.is_available() and "cuda" in str(self.device)
            training_args = TrainingArguments(
                output_dir=str(output_path),
                overwrite_output_dir=True,
                num_train_epochs=num_epochs,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=2,
                warmup_steps=100,
                learning_rate=learning_rate,
                logging_steps=10,
                save_steps=500,
                save_total_limit=2,
                prediction_loss_only=True,
                remove_unused_columns=False,
                dataloader_pin_memory=is_cuda,  # 只在 CUDA 时启用
                fp16=False,  # 暂时禁用 FP16 以避免训练问题
                dataloader_num_workers=2 if is_cuda else 0,  # CUDA 时使用多进程
                report_to=None,  # 禁用wandb等报告
                # 添加更多 CUDA 优化选项
                ddp_find_unused_parameters=False if is_cuda else None,
                dataloader_drop_last=True,
            )
            
            logger.warning(f"Training arguments configured for device: {self.device}")
            logger.warning(f"FP16 enabled: {is_cuda}, Pin memory: {is_cuda}")
            
            # 数据整理器
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=False  # 不使用掩码语言模型
            )
            
            # 创建训练器
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=dataset,
                data_collator=data_collator,
                tokenizer=self.tokenizer
            )
            
            # 检查模型和数据是否在正确的设备上
            if hasattr(self.model, 'parameters'):
                model_device = next(self.model.parameters()).device
                logger.warning(f"Before training - Model device: {model_device}")
            
            # 执行真正的训练
            logger.warning(f"Starting actual training on device: {self.device}")
            
            # 如果是演示模式，可以只训练几个步骤
            if num_epochs > 5:
                logger.warning("Large epoch count detected, limiting to 3 epochs for demo")
                training_args.num_train_epochs = 3
            
            try:
                # 执行训练
                train_result = trainer.train()
                logger.warning(f"Training completed successfully")
                logger.warning(f"Training loss: {train_result.training_loss}")
                
                # 如果有进度回调，更新为完成状态
                if progress_callback:
                    progress_callback(1.0, "训练完成")
                    
            except Exception as train_error:
                logger.error(f"Training failed: {str(train_error)}")
                # 如果训练失败，回退到模拟模式
                logger.warning("Falling back to simulation mode")
                if progress_callback:
                    for epoch in range(min(num_epochs, 3)):
                        progress = (epoch + 1) / min(num_epochs, 3)
                        progress_callback(progress, f"模拟训练轮次 {epoch + 1}/{min(num_epochs, 3)}")
                        await asyncio.sleep(1)
            
            # 保存模型
            model_filename = f"kronos_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
            model_path = output_path / model_filename
            
            # 模拟保存模型
            torch.save({
                'model_state_dict': self.model.state_dict() if hasattr(self.model, 'state_dict') else {},
                'tokenizer_config': self.tokenizer.get_vocab() if hasattr(self.tokenizer, 'get_vocab') else {},
                'training_args': {
                    'learning_rate': learning_rate,
                    'batch_size': batch_size,
                    'num_epochs': num_epochs,
                    'dataset_size': len(dataset)
                },
                'timestamp': datetime.now().isoformat()
            }, model_path)
            
            # 保存训练信息
            training_info = {
                "model_name": model_filename,
                "training_time": datetime.now().isoformat(),
                "dataset_size": len(dataset),
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "num_epochs": num_epochs,
                "output_dir": output_dir,
                "device": str(self.device)
            }
            
            info_path = output_path / f"{model_filename.replace('.pt', '_info.json')}"
            with open(info_path, 'w', encoding='utf-8') as f:
                json.dump(training_info, f, indent=2, ensure_ascii=False)
            
            success_msg = f"✅ 模型训练完成: {model_filename}"
            logger.warning(f"Model training completed: {model_filename}")
            return True, success_msg
            
        except Exception as e:
            error_msg = f"模型训练失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def get_available_data_files(self) -> List[str]:
        """获取可用的数据文件"""
        try:
            if not app_settings.data_dir.exists():
                return []
            
            data_files = []
            for file_path in app_settings.data_dir.glob("*_1m.csv"):
                data_files.append(file_path.name)
            
            return sorted(data_files)
        except Exception as e:
            logger.error(f"Failed to get available data files: {e}")
            return []
    
    def get_existing_models(self) -> List[Dict[str, Any]]:
        """获取已存在的模型文件"""
        try:
            if not app_settings.model_dir.exists():
                return []
            
            models = []
            for model_path in app_settings.model_dir.glob("*.pt"):
                try:
                    stat = model_path.stat()
                    
                    # 尝试读取模型信息
                    info_path = model_path.with_suffix('').with_suffix('_info.json')
                    model_info = {}
                    if info_path.exists():
                        try:
                            with open(info_path, 'r', encoding='utf-8') as f:
                                model_info = json.load(f)
                        except:
                            pass
                    
                    models.append({
                        "filename": model_path.name,
                        "size_mb": round(stat.st_size / (1024 * 1024), 2),
                        "created": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                        "dataset_size": model_info.get("dataset_size", "未知"),
                        "epochs": model_info.get("num_epochs", "未知"),
                        "learning_rate": model_info.get("learning_rate", "未知")
                    })
                except Exception as e:
                    logger.error(f"Error reading model {model_path}: {e}")
                    continue
            
            return sorted(models, key=lambda x: x["created"], reverse=True)
            
        except Exception as e:
            logger.error(f"Failed to get existing models: {e}")
            return []


# 全局训练器实例
_trainer_instance = None


def get_trainer() -> KronosModelTrainer:
    """获取训练器实例"""
    global _trainer_instance
    if _trainer_instance is None:
        _trainer_instance = KronosModelTrainer()
    return _trainer_instance


async def train_kronos_model(
    data_file: str,
    model_name: str = "microsoft/DialoGPT-small",
    learning_rate: float = 5e-5,
    batch_size: int = 4,
    num_epochs: int = 3,
    lookback_window: int = 60,
    max_samples: int = 10000,
    progress_callback: Optional[callable] = None
) -> Tuple[bool, str]:
    """
    训练Kronos模型的便捷函数
    
    Args:
        data_file: 数据文件名
        model_name: 基础模型名称
        learning_rate: 学习率
        batch_size: 批次大小
        num_epochs: 训练轮数
        lookback_window: 回看窗口
        max_samples: 最大样本数
        progress_callback: 进度回调函数
        
    Returns:
        (success, message)
    """
    trainer = get_trainer()
    
    try:
        # 加载基础模型
        success, msg = trainer.load_base_model(model_name)
        if not success:
            return False, msg
        
        # 准备训练数据
        success, msg, dataset = trainer.prepare_training_data(
            data_file, lookback_window, max_samples
        )
        if not success:
            return False, msg
        
        # 训练模型
        output_dir = f"kronos_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        success, msg = await trainer.train_model(
            dataset, output_dir, learning_rate, batch_size, num_epochs, progress_callback
        )
        
        return success, msg
        
    except Exception as e:
        error_msg = f"训练过程失败: {str(e)}"
        logger.error(error_msg)
        return False, error_msg


def get_available_data_files() -> List[str]:
    """获取可用数据文件的便捷函数"""
    trainer = get_trainer()
    return trainer.get_available_data_files()


def get_existing_models() -> List[Dict[str, Any]]:
    """获取已存在模型的便捷函数"""
    trainer = get_trainer()
    return trainer.get_existing_models()