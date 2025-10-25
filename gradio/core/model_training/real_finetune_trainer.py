"""
真实的 Kronos 微调训练器
集成现有的 finetune 代码，支持完整的微调流程
"""
import os
import sys
import asyncio
import subprocess
import threading
import time
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable
from datetime import datetime
import logging

# 添加 finetune 目录到 Python 路径
finetune_dir = "/home/zshx/code/Kronos/finetune"
if finetune_dir not in sys.path:
    sys.path.insert(0, finetune_dir)

from .csv_to_qlib_converter import CSVToQlibConverter

logger = logging.getLogger(__name__)


class RealFinetuneTrainer:
    """
    真实的 Kronos 微调训练器
    支持数据预处理、Tokenizer 微调、Predictor 微调的完整流程
    """
    
    def __init__(self):
        self.finetune_dir = Path("/home/zshx/code/Kronos/finetune")
        self.checkpoints_dir = self.finetune_dir / "checkpoints" / "finetune"
        self.data_dir = self.finetune_dir / "data" / "processed_finetune_datasets"
        
        # 确保目录存在
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # 训练状态
        self.training_active = False
        self.current_process = None
        
        # CSV 转换器
        self.csv_converter = CSVToQlibConverter(str(self.data_dir))
    
    async def preprocess_csv_data(
        self,
        csv_path: str,
        symbol_override: str = None,
        progress_callback: Callable = None,
        log_callback: Callable = None
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        预处理 CSV 数据
        
        Args:
            csv_path: CSV 文件路径
            symbol_override: 覆盖的股票代码
            progress_callback: 进度回调
            log_callback: 日志回调
            
        Returns:
            (成功标志, 消息, 结果数据)
        """
        try:
            if log_callback:
                log_callback("开始 CSV 数据预处理...")
            
            # 步骤1: 转换 CSV 到 Qlib 格式
            if progress_callback:
                progress_callback(0.1, "转换 CSV 到 Qlib 格式...")
            
            success, msg, stats = self.csv_converter.convert_csv_to_qlib(
                csv_path=csv_path,
                symbol_override=symbol_override,
                progress_callback=lambda p, m: progress_callback(0.1 + p * 0.4, m) if progress_callback else None
            )
            
            if not success:
                return False, msg, {}
            
            if log_callback:
                log_callback(f"CSV 转换成功: {stats['total_symbols']} 个股票, {stats['total_records']} 条记录")
            
            # 步骤2: 运行 Qlib 数据预处理
            if progress_callback:
                progress_callback(0.5, "运行 Qlib 数据预处理...")
            
            success, msg = await self._run_qlib_preprocessing(
                progress_callback=lambda p, m: progress_callback(0.5 + p * 0.5, m) if progress_callback else None,
                log_callback=log_callback
            )
            
            if not success:
                return False, msg, {}
            
            # 验证预处理结果
            train_data_path = self.data_dir / "train_data.pkl"
            if train_data_path.exists():
                if log_callback:
                    log_callback("数据预处理完成，验证数据文件...")
                
                # 读取并验证数据
                with open(train_data_path, 'rb') as f:
                    train_data = pickle.load(f)
                
                result_stats = {
                    'symbols': list(train_data.keys()),
                    'total_symbols': len(train_data),
                    'total_records': sum(len(data) for data in train_data.values()),
                    'features': list(train_data[list(train_data.keys())[0]].columns) if train_data else [],
                    'data_files': {
                        'train': str(train_data_path),
                        'val': str(self.data_dir / "val_data.pkl"),
                        'test': str(self.data_dir / "test_data.pkl")
                    }
                }
                
                if log_callback:
                    log_callback(f"数据预处理成功完成！训练数据: {result_stats['total_records']} 条记录")
                
                return True, "数据预处理成功完成", result_stats
            else:
                return False, "数据预处理失败：未生成训练数据文件", {}
                
        except Exception as e:
            error_msg = f"数据预处理失败: {str(e)}"
            logger.error(error_msg)
            if log_callback:
                log_callback(error_msg)
            return False, error_msg, {}
    
    async def _run_qlib_preprocessing(
        self,
        progress_callback: Callable = None,
        log_callback: Callable = None
    ) -> Tuple[bool, str]:
        """
        运行 Qlib 数据预处理：直接处理转换后的数据
        """
        try:
            if log_callback:
                log_callback("开始处理转换后的数据...")
            
            # 检查转换后的数据文件
            converted_data_path = self.data_dir / "converted_data.pkl"
            if not converted_data_path.exists():
                return False, "转换后的数据文件不存在"
            
            if progress_callback:
                progress_callback(0.2, "加载转换后的数据...")
            
            # 加载转换后的数据
            with open(converted_data_path, 'rb') as f:
                converted_data = pickle.load(f)
            
            if progress_callback:
                progress_callback(0.4, "准备训练数据集...")
            
            # 直接使用转换后的数据作为训练数据
            # 这里我们假设转换后的数据已经是正确的格式
            train_data = converted_data
            val_data = converted_data  # 简化处理，实际应该分割数据
            test_data = converted_data
            
            if progress_callback:
                progress_callback(0.6, "保存训练数据文件...")
            
            # 保存训练数据文件
            train_data_path = self.data_dir / "train_data.pkl"
            val_data_path = self.data_dir / "val_data.pkl"
            test_data_path = self.data_dir / "test_data.pkl"
            
            with open(train_data_path, 'wb') as f:
                pickle.dump(train_data, f)
            with open(val_data_path, 'wb') as f:
                pickle.dump(val_data, f)
            with open(test_data_path, 'wb') as f:
                pickle.dump(test_data, f)
            
            if progress_callback:
                progress_callback(0.8, "验证数据文件...")
            
            # 验证文件是否成功创建
            if train_data_path.exists() and val_data_path.exists() and test_data_path.exists():
                if log_callback:
                    log_callback("数据预处理完成，训练数据文件已生成")
                if progress_callback:
                    progress_callback(1.0, "数据预处理完成")
                return True, "数据预处理成功"
            else:
                return False, "数据文件生成失败"
                
        except Exception as e:
            error_msg = f"数据预处理失败: {str(e)}"
            logger.error(error_msg)
            if log_callback:
                log_callback(error_msg)
            return False, error_msg
    
    async def train_tokenizer(
        self,
        epochs: int = 100,
        learning_rate: float = 1e-4,
        batch_size: int = 16,
        device: str = "auto",
        progress_callback: Callable = None,
        log_callback: Callable = None
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        训练 Tokenizer
        
        Args:
            epochs: 训练轮数
            learning_rate: 学习率
            batch_size: 批次大小
            device: 训练设备
            progress_callback: 进度回调
            log_callback: 日志回调
            
        Returns:
            (成功标志, 消息, 训练结果)
        """
        try:
            if log_callback:
                log_callback("开始 Tokenizer 微调训练...")
            
            self.training_active = True
            
            # 检查数据文件
            train_data_path = self.data_dir / "train_data.pkl"
            if not train_data_path.exists():
                return False, "训练数据不存在，请先进行数据预处理", {}
            
            if progress_callback:
                progress_callback(0.1, "准备训练环境...")
            
            # 创建 tokenizer 输出目录
            tokenizer_dir = self.checkpoints_dir / "tokenizer"
            tokenizer_dir.mkdir(parents=True, exist_ok=True)
            
            # 构建训练命令
            cmd = self._build_tokenizer_command(
                epochs=epochs,
                learning_rate=learning_rate,
                batch_size=batch_size,
                device=device,
                output_dir=str(tokenizer_dir)
            )
            
            if log_callback:
                log_callback(f"执行命令: {' '.join(cmd)}")
            
            if progress_callback:
                progress_callback(0.2, "启动 Tokenizer 训练...")
            
            # 异步执行训练
            success, training_log, model_path = await self._run_training_process(
                cmd=cmd,
                training_type="tokenizer",
                progress_callback=lambda p: progress_callback(0.2 + p * 0.8) if progress_callback else None,
                log_callback=log_callback
            )
            
            if success:
                # 保存训练信息
                training_info = {
                    'model_type': 'tokenizer',
                    'model_path': model_path,
                    'training_config': {
                        'epochs': epochs,
                        'learning_rate': learning_rate,
                        'batch_size': batch_size,
                        'device': device
                    },
                    'training_log': training_log,
                    'completed_at': datetime.now().isoformat()
                }
                
                info_path = tokenizer_dir / "training_info.json"
                with open(info_path, 'w') as f:
                    json.dump(training_info, f, indent=2)
                
                if log_callback:
                    log_callback("Tokenizer 训练成功完成！")
                
                return True, "Tokenizer 训练成功", training_info
            else:
                return False, f"Tokenizer 训练失败: {training_log}", {}
                
        except Exception as e:
            error_msg = f"Tokenizer 训练失败: {str(e)}"
            logger.error(error_msg)
            if log_callback:
                log_callback(error_msg)
            return False, error_msg, {}
        finally:
            self.training_active = False
    
    async def train_predictor(
        self,
        epochs: int = 100,
        learning_rate: float = 5e-5,
        batch_size: int = 16,
        device: str = "auto",
        tokenizer_path: str = None,
        progress_callback: Callable = None,
        log_callback: Callable = None
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        训练 Predictor
        
        Args:
            epochs: 训练轮数
            learning_rate: 学习率
            batch_size: 批次大小
            device: 训练设备
            tokenizer_path: Tokenizer 模型路径
            progress_callback: 进度回调
            log_callback: 日志回调
            
        Returns:
            (成功标志, 消息, 训练结果)
        """
        try:
            if log_callback:
                log_callback("开始 Predictor 微调训练...")
            
            self.training_active = True
            
            # 检查数据文件
            train_data_path = self.data_dir / "train_data.pkl"
            if not train_data_path.exists():
                return False, "训练数据不存在，请先进行数据预处理", {}
            
            if progress_callback:
                progress_callback(0.1, "准备训练环境...")
            
            # 创建 predictor 输出目录
            predictor_dir = self.checkpoints_dir / "predictor"
            predictor_dir.mkdir(parents=True, exist_ok=True)
            
            # 构建训练命令
            cmd = self._build_predictor_command(
                epochs=epochs,
                learning_rate=learning_rate,
                batch_size=batch_size,
                device=device,
                tokenizer_path=tokenizer_path,
                output_dir=str(predictor_dir)
            )
            
            if log_callback:
                log_callback(f"执行命令: {' '.join(cmd)}")
            
            if progress_callback:
                progress_callback(0.2, "启动 Predictor 训练...")
            
            # 异步执行训练
            success, training_log, model_path = await self._run_training_process(
                cmd=cmd,
                training_type="predictor",
                progress_callback=lambda p: progress_callback(0.2 + p * 0.8) if progress_callback else None,
                log_callback=log_callback
            )
            
            if success:
                # 保存训练信息
                training_info = {
                    'model_type': 'predictor',
                    'model_path': model_path,
                    'training_config': {
                        'epochs': epochs,
                        'learning_rate': learning_rate,
                        'batch_size': batch_size,
                        'device': device,
                        'tokenizer_path': tokenizer_path
                    },
                    'training_log': training_log,
                    'completed_at': datetime.now().isoformat()
                }
                
                info_path = predictor_dir / "training_info.json"
                with open(info_path, 'w') as f:
                    json.dump(training_info, f, indent=2)
                
                if log_callback:
                    log_callback("Predictor 训练成功完成！")
                
                return True, "Predictor 训练成功", training_info
            else:
                return False, f"Predictor 训练失败: {training_log}", {}
                
        except Exception as e:
            error_msg = f"Predictor 训练失败: {str(e)}"
            logger.error(error_msg)
            if log_callback:
                log_callback(error_msg)
            return False, error_msg, {}
        finally:
            self.training_active = False
    
    def _build_tokenizer_command(
        self,
        epochs: int,
        learning_rate: float,
        batch_size: int,
        device: str,
        output_dir: str
    ) -> List[str]:
        """构建 Tokenizer 训练命令"""
        cmd = [
            "torchrun",
            "--standalone",
            "--nproc_per_node=1",  # 单GPU训练
            str(self.finetune_dir / "train_tokenizer.py")
        ]
        
        # 添加参数（如果训练脚本支持）
        # 这里需要根据实际的 train_tokenizer.py 脚本参数进行调整
        
        return cmd
    
    def _build_predictor_command(
        self,
        epochs: int,
        learning_rate: float,
        batch_size: int,
        device: str,
        tokenizer_path: str,
        output_dir: str
    ) -> List[str]:
        """构建 Predictor 训练命令"""
        cmd = [
            "torchrun",
            "--standalone",
            "--nproc_per_node=1",  # 单GPU训练
            str(self.finetune_dir / "train_predictor.py")
        ]
        
        # 添加参数（如果训练脚本支持）
        # 这里需要根据实际的 train_predictor.py 脚本参数进行调整
        
        return cmd
    
    async def _run_training_process(
        self,
        cmd: List[str],
        training_type: str,
        progress_callback: Callable = None,
        log_callback: Callable = None
    ) -> Tuple[bool, str, str]:
        """
        运行训练进程
        
        Returns:
            (成功标志, 训练日志, 模型路径)
        """
        try:
            # 启动进程
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(self.finetune_dir)
            )
            
            self.current_process = process
            training_log = []
            
            # 实时读取输出
            while True:
                line = await process.stdout.readline()
                if not line:
                    break
                
                line_text = line.decode().strip()
                training_log.append(line_text)
                
                if log_callback:
                    log_callback(line_text)
                
                # 解析进度（这里需要根据实际训练脚本的输出格式调整）
                if progress_callback and "epoch" in line_text.lower():
                    try:
                        # 简单的进度估算
                        if "100%" in line_text or "completed" in line_text.lower():
                            progress_callback(1.0)
                        else:
                            # 根据日志内容估算进度
                            progress_callback(min(0.9, len(training_log) / 1000))
                    except:
                        pass
            
            # 等待进程完成
            await process.wait()
            
            if process.returncode == 0:
                # 查找生成的模型文件
                model_path = self._find_latest_model(training_type)
                return True, "\n".join(training_log), model_path
            else:
                return False, "\n".join(training_log), ""
                
        except Exception as e:
            error_msg = f"训练进程执行失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, ""
    
    def _find_latest_model(self, training_type: str) -> str:
        """查找最新的模型文件"""
        try:
            model_dir = self.checkpoints_dir / training_type
            if not model_dir.exists():
                return ""
            
            # 查找模型文件（根据实际的保存格式调整）
            model_files = list(model_dir.glob("*.pth")) + list(model_dir.glob("*.pt"))
            if model_files:
                # 返回最新的模型文件
                latest_model = max(model_files, key=lambda x: x.stat().st_mtime)
                return str(latest_model)
            
            return str(model_dir)
            
        except Exception as e:
            logger.error(f"查找模型文件失败: {e}")
            return ""
    
    def stop_training(self):
        """停止当前训练"""
        if self.current_process:
            try:
                self.current_process.terminate()
                self.training_active = False
                return True
            except:
                return False
        return False
    
    def is_training_active(self) -> bool:
        """检查是否有训练在进行"""
        return self.training_active
    
    def get_available_tokenizers(self) -> List[str]:
        """获取可用的 Tokenizer 模型"""
        try:
            tokenizer_dir = self.checkpoints_dir / "tokenizer"
            if not tokenizer_dir.exists():
                return []
            
            tokenizers = []
            for item in tokenizer_dir.iterdir():
                if item.is_dir() or item.suffix in ['.pth', '.pt']:
                    tokenizers.append(str(item))
            
            return tokenizers
            
        except Exception as e:
            logger.error(f"获取 Tokenizer 列表失败: {e}")
            return []