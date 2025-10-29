"""
Kronos Gradio - 微调训练核心模块
集成 finetune_csv 流程，支持配置管理和智能文件选择
"""
import os
import sys
import yaml
import json
import shutil
import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable, Tuple
import pandas as pd

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "finetune_csv"))

# 设置日志
logger = logging.getLogger(__name__)

class TrainingProgress:
    """训练进度管理器"""
    
    def __init__(self, callback: Optional[Callable] = None):
        self.callback = callback
        self.current_step = 0
        self.total_steps = 10
        self.step_descriptions = {
            0: "初始化训练任务",
            1: "验证数据文件",
            2: "生成训练配置",
            3: "准备训练环境",
            4: "开始分词器训练",
            5: "分词器训练进行中",
            6: "分词器训练完成",
            7: "开始预测器训练",
            8: "预测器训练进行中",
            9: "预测器训练完成",
            10: "训练任务完成"
        }
    
    def update(self, step: int, message: str = None):
        """更新进度"""
        self.current_step = step
        if message is None:
            message = self.step_descriptions.get(step, f"执行步骤 {step}")
        
        progress_percent = (step / self.total_steps) * 100
        full_message = f"[{progress_percent:.1f}%] {message}"
        
        if self.callback:
            self.callback(full_message)
    
    def error(self, message: str):
        """报告错误"""
        error_message = f"❌ 错误: {message}"
        if self.callback:
            self.callback(error_message)

def get_available_data_files() -> List[str]:
    """获取可用的数据文件列表，智能选择最新文件"""
    data_files = []
    try:
        # 检查 gradio/data/raw 目录
        gradio_dir = Path(__file__).parent.parent.parent
        data_dir = gradio_dir / "data" / "raw"
        
        if data_dir.exists():
            csv_files = list(data_dir.glob("*.csv"))
            # 按修改时间排序，最新的在前
            csv_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            for file in csv_files:
                data_files.append(str(file))
                logger.info(f"Found data file: {file.name}")
        
        if not data_files:
            logger.warning("No data files found in gradio/data/raw")
            
    except Exception as e:
        logger.error(f"Error getting available data files: {e}")
    
    return data_files

def get_latest_data_file() -> Optional[str]:
    """智能选择最新的数据文件"""
    data_files = get_available_data_files()
    if data_files:
        return data_files[0]  # 返回最新的文件
    return None

def get_available_configs() -> List[str]:
    """获取可用的配置文件列表"""
    configs = []
    try:
        config_dir = project_root / "finetune_csv" / "configs"
        
        if config_dir.exists():
            yaml_files = list(config_dir.glob("*.yaml")) + list(config_dir.glob("*.yml"))
            for file in yaml_files:
                configs.append(str(file))
                logger.info(f"Found config file: {file.name}")
        
        if not configs:
            logger.warning("No config files found")
            
    except Exception as e:
        logger.error(f"Error getting available configs: {e}")
    
    return configs

def get_existing_models() -> List[Dict[str, Any]]:
    """获取已有的模型列表"""
    models = []
    try:
        checkpoints_dir = project_root / "finetune_csv" / "checkpoints"
        
        if checkpoints_dir.exists():
            for exp_dir in checkpoints_dir.iterdir():
                if exp_dir.is_dir():
                    # 检查是否有完整的模型
                    tokenizer_path = exp_dir / "tokenizer" / "best_model"
                    predictor_path = exp_dir / "predictor" / "best_model"
                    
                    if tokenizer_path.exists() and predictor_path.exists():
                        # 尝试读取配置信息
                        config_file = exp_dir / "config.yaml"
                        metadata = {
                            'name': exp_dir.name,
                            'path': str(exp_dir),
                            'tokenizer_path': str(tokenizer_path),
                            'predictor_path': str(predictor_path),
                            'created_time': datetime.fromtimestamp(exp_dir.stat().st_mtime).isoformat(),
                            'has_tokenizer': True,
                            'has_predictor': True
                        }
                        
                        if config_file.exists():
                            try:
                                with open(config_file, 'r', encoding='utf-8') as f:
                                    config = yaml.safe_load(f)
                                metadata.update({
                                    'data_path': config.get('data', {}).get('data_path', 'Unknown'),
                                    'lookback_window': config.get('data', {}).get('lookback_window', 512),
                                    'predict_window': config.get('data', {}).get('predict_window', 48),
                                    'tokenizer_epochs': config.get('training', {}).get('tokenizer_epochs', 30),
                                    'basemodel_epochs': config.get('training', {}).get('basemodel_epochs', 20)
                                })
                            except Exception as e:
                                logger.warning(f"Failed to read config for {exp_dir.name}: {e}")
                        
                        models.append(metadata)
        
        # 按创建时间排序（最新的在前）
        models.sort(key=lambda x: x.get('created_time', ''), reverse=True)
        return models
    except Exception as e:
        logger.error(f"Error getting existing models: {e}")
        return []

def delete_model(model_path: str) -> bool:
    """删除模型"""
    try:
        if os.path.exists(model_path):
            shutil.rmtree(model_path)
            return True
        return False
    except Exception as e:
        logger.error(f"Error deleting model: {e}")
        return False

def generate_config_from_data(
    data_file: str,
    experiment_name: str = None,
    lookback_window: int = 512,
    predict_window: int = 48,
    tokenizer_epochs: int = 30,
    basemodel_epochs: int = 20,
    batch_size: int = 32,
    tokenizer_lr: float = 0.0002,
    predictor_lr: float = 0.000001
) -> str:
    """根据数据文件生成配置文件"""
    try:
        # 生成实验名称
        if not experiment_name:
            filename = Path(data_file).stem
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = f"{filename}_{timestamp}"
        
        # 配置模板
        config = {
            'data': {
                'data_path': str(data_file),
                'lookback_window': lookback_window,
                'predict_window': predict_window,
                'max_context': lookback_window,
                'clip': 5.0,
                'train_ratio': 0.9,
                'val_ratio': 0.1,
                'test_ratio': 0.0
            },
            'training': {
                'tokenizer_epochs': tokenizer_epochs,
                'basemodel_epochs': basemodel_epochs,
                'batch_size': batch_size,
                'log_interval': 50,
                'num_workers': 6,
                'seed': 42,
                'tokenizer_learning_rate': tokenizer_lr,
                'predictor_learning_rate': predictor_lr,
                'adam_beta1': 0.9,
                'adam_beta2': 0.95,
                'adam_weight_decay': 0.1,
                'accumulation_steps': 1
            },
            'model_paths': {
                'pretrained_tokenizer': str(project_root / "pretrained" / "Kronos-Tokenizer-base"),
                'pretrained_predictor': str(project_root / "pretrained" / "Kronos-base"),
                'exp_name': experiment_name,
                'base_path': str(project_root / "finetune_csv" / "checkpoints"),
                'base_save_path': "",
                'finetuned_tokenizer': "",
                'tokenizer_save_name': "tokenizer",
                'basemodel_save_name': "predictor"
            },
            'experiment': {
                'name': "kronos_custom_finetune",
                'description': f"Custom finetune for {Path(data_file).name}",
                'use_comet': False,
                'train_tokenizer': True,
                'train_basemodel': True,
                'skip_existing': False,
                'pre_trained_tokenizer': True,
                'pre_trained_predictor': True
            },
            'device': {
                'use_cuda': True,
                'device_id': 0
            }
        }
        
        # 保存配置文件
        config_dir = project_root / "finetune_csv" / "configs"
        config_dir.mkdir(parents=True, exist_ok=True)
        
        config_file = config_dir / f"config_{experiment_name}.yaml"
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True, indent=2)
        
        logger.info(f"Generated config file: {config_file}")
        return str(config_file)
        
    except Exception as e:
        logger.error(f"Error generating config: {e}")
        raise

async def train_with_finetune_csv(
    data_file: str,
    experiment_name: str = None,
    lookback_window: int = 512,
    predict_window: int = 48,
    tokenizer_epochs: int = 30,
    basemodel_epochs: int = 20,
    batch_size: int = 32,
    tokenizer_lr: float = 0.0002,
    predictor_lr: float = 0.000001,
    progress_callback: Optional[Callable] = None
) -> Dict[str, Any]:
    """使用 finetune_csv 流程进行训练"""
    progress = TrainingProgress(progress_callback)
    
    try:
        # 步骤 0: 初始化
        progress.update(0, "初始化训练任务...")
        await asyncio.sleep(0.1)
        
        # 步骤 1: 验证数据文件
        progress.update(1, "验证数据文件...")
        if not os.path.exists(data_file):
            raise ValueError(f"数据文件不存在: {data_file}")
        
        # 验证数据格式
        df = pd.read_csv(data_file)
        required_columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"数据文件缺少必要列: {missing_columns}")
        
        if len(df) < lookback_window:
            raise ValueError(f"数据量不足，需要至少 {lookback_window} 条记录，当前只有 {len(df)} 条")
        
        await asyncio.sleep(0.1)
        
        # 步骤 2: 生成配置文件
        progress.update(2, "生成训练配置...")
        config_file = generate_config_from_data(
            data_file=data_file,
            experiment_name=experiment_name,
            lookback_window=lookback_window,
            predict_window=predict_window,
            tokenizer_epochs=tokenizer_epochs,
            basemodel_epochs=basemodel_epochs,
            batch_size=batch_size,
            tokenizer_lr=tokenizer_lr,
            predictor_lr=predictor_lr
        )
        await asyncio.sleep(0.1)
        
        # 步骤 3: 准备训练环境
        progress.update(3, "准备训练环境...")
        
        # 导入训练模块
        try:
            from finetune_csv.train_sequential import SequentialTrainer
        except ImportError as e:
            raise ImportError(f"无法导入训练模块: {e}")
        
        # 初始化训练器
        trainer = SequentialTrainer(config_file)
        trainer._create_directories()
        await asyncio.sleep(0.1)
        
        # 步骤 4-6: 分词器训练
        progress.update(4, "开始分词器训练...")
        await asyncio.sleep(0.1)
        
        progress.update(5, f"分词器训练进行中 (共 {tokenizer_epochs} 轮)...")
        tokenizer_success = trainer.train_tokenizer_phase()
        
        if not tokenizer_success:
            raise RuntimeError("分词器训练失败")
        
        progress.update(6, "分词器训练完成")
        await asyncio.sleep(0.1)
        
        # 步骤 7-9: 预测器训练
        progress.update(7, "开始预测器训练...")
        await asyncio.sleep(0.1)
        
        progress.update(8, f"预测器训练进行中 (共 {basemodel_epochs} 轮)...")
        predictor_success = trainer.train_basemodel_phase()
        
        if not predictor_success:
            raise RuntimeError("预测器训练失败")
        
        progress.update(9, "预测器训练完成")
        await asyncio.sleep(0.1)
        
        # 步骤 10: 完成
        progress.update(10, "训练任务完成！")
        
        # 返回训练结果
        result = {
            'success': True,
            'experiment_name': trainer.config.exp_name,
            'config_file': config_file,
            'tokenizer_path': trainer.config.tokenizer_best_model_path,
            'predictor_path': trainer.config.basemodel_best_model_path,
            'data_file': data_file,
            'training_params': {
                'lookback_window': lookback_window,
                'predict_window': predict_window,
                'tokenizer_epochs': tokenizer_epochs,
                'basemodel_epochs': basemodel_epochs,
                'batch_size': batch_size,
                'tokenizer_lr': tokenizer_lr,
                'predictor_lr': predictor_lr
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return result
        
    except Exception as e:
        error_msg = f"训练过程中发生错误: {str(e)}"
        progress.error(error_msg)
        logger.error(error_msg)
        raise Exception(error_msg)

class KronosFinetuneManager:
    """Kronos 微调管理器 - 集成 finetune_csv 流程"""
    
    def __init__(self):
        self.project_root = project_root
        self.finetune_dir = project_root / "finetune_csv"
        self.config_dir = self.finetune_dir / "configs"
        self.checkpoints_dir = self.finetune_dir / "checkpoints"
        
        # 确保目录存在
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    
    def get_available_data_files(self) -> List[str]:
        """获取可用的数据文件"""
        return get_available_data_files()
    
    def get_latest_data_file(self) -> Optional[str]:
        """获取最新的数据文件"""
        return get_latest_data_file()
    
    def get_available_configs(self) -> List[str]:
        """获取可用的配置文件"""
        return get_available_configs()
    
    def get_existing_models(self) -> List[Dict[str, Any]]:
        """获取已有的模型"""
        return get_existing_models()
    
    def delete_model(self, model_path: str) -> bool:
        """删除模型"""
        return delete_model(model_path)
    
    async def start_training(
        self,
        data_file: str,
        experiment_name: str = None,
        lookback_window: int = 512,
        predict_window: int = 48,
        tokenizer_epochs: int = 30,
        basemodel_epochs: int = 20,
        batch_size: int = 32,
        tokenizer_lr: float = 0.0002,
        predictor_lr: float = 0.000001,
        progress_callback: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """开始训练"""
        return await train_with_finetune_csv(
            data_file=data_file,
            experiment_name=experiment_name,
            lookback_window=lookback_window,
            predict_window=predict_window,
            tokenizer_epochs=tokenizer_epochs,
            basemodel_epochs=basemodel_epochs,
            batch_size=batch_size,
            tokenizer_lr=tokenizer_lr,
            predictor_lr=predictor_lr,
            progress_callback=progress_callback
        )