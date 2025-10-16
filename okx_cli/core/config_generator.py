"""
OKX CLI 配置生成器
动态生成 Kronos 微调所需的 YAML 配置文件
"""

import os
import yaml
import logging
from typing import Dict, Any, Optional
from pathlib import Path
from datetime import datetime


class ConfigGenerator:
    """配置文件生成器"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or self._setup_default_logger()
        
        # 默认配置模板
        self.default_config = {
            'data': {
                'data_path': '',
                'lookback_window': 512,
                'predict_window': 48,
                'max_context': 512,
                'clip': 5.0,
                'train_ratio': 0.9,
                'val_ratio': 0.1,
                'test_ratio': 0.0
            },
            'training': {
                'tokenizer_epochs': 30,
                'basemodel_epochs': 20,
                'batch_size': 32,
                'log_interval': 50,
                'num_workers': 6,
                'seed': 42,
                'tokenizer_learning_rate': 0.0002,
                'predictor_learning_rate': 0.000001,
                'adam_beta1': 0.9,
                'adam_beta2': 0.95,
                'adam_weight_decay': 0.1,
                'accumulation_steps': 1
            },
            'model_paths': {
                'pretrained_tokenizer': '',
                'pretrained_predictor': '',
                'exp_name': '',
                'base_path': '',
                'base_save_path': '',
                'finetuned_tokenizer': '',
                'tokenizer_save_name': 'tokenizer',
                'basemodel_save_name': 'basemodel'
            },
            'experiment': {
                'name': 'okx_kronos_finetune',
                'description': 'OKX trading pair prediction model fine-tuning',
                'use_comet': False,
                'train_tokenizer': True,
                'train_basemodel': True,
                'skip_existing': False
            },
            'device': {
                'use_cuda': True,
                'device_id': 0
            }
        }
    
    def _setup_default_logger(self) -> logging.Logger:
        """设置默认日志记录器"""
        logger = logging.getLogger("config_generator")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def generate_config(self, 
                       data_path: str,
                       exp_name: str,
                       pretrained_tokenizer_path: str,
                       pretrained_predictor_path: str,
                       base_save_path: str,
                       **kwargs) -> Dict[str, Any]:
        """
        生成配置字典
        
        Args:
            data_path: 数据文件路径
            exp_name: 实验名称
            pretrained_tokenizer_path: 预训练 tokenizer 路径
            pretrained_predictor_path: 预训练 predictor 路径
            base_save_path: 基础保存路径
            **kwargs: 其他配置参数
            
        Returns:
            Dict[str, Any]: 配置字典
        """
        # 深拷贝默认配置
        config = self._deep_copy_dict(self.default_config)
        
        # 设置必要路径
        config['data']['data_path'] = data_path
        config['model_paths']['exp_name'] = exp_name
        config['model_paths']['pretrained_tokenizer'] = pretrained_tokenizer_path
        config['model_paths']['pretrained_predictor'] = pretrained_predictor_path
        config['model_paths']['base_path'] = base_save_path
        
        # 自动生成路径
        config['model_paths']['base_save_path'] = f"{base_save_path}/{exp_name}"
        config['model_paths']['finetuned_tokenizer'] = f"{base_save_path}/{exp_name}/tokenizer/best_model"
        
        # 更新其他参数
        self._update_config_from_kwargs(config, kwargs)
        
        # 验证配置
        self._validate_config(config)
        
        return config
    
    def _deep_copy_dict(self, d: Dict[str, Any]) -> Dict[str, Any]:
        """深拷贝字典"""
        result = {}
        for key, value in d.items():
            if isinstance(value, dict):
                result[key] = self._deep_copy_dict(value)
            else:
                result[key] = value
        return result
    
    def _update_config_from_kwargs(self, config: Dict[str, Any], kwargs: Dict[str, Any]):
        """从 kwargs 更新配置"""
        # 数据配置
        data_params = [
            'lookback_window', 'predict_window', 'max_context', 'clip',
            'train_ratio', 'val_ratio', 'test_ratio'
        ]
        for param in data_params:
            if param in kwargs:
                config['data'][param] = kwargs[param]
        
        # 训练配置
        training_params = [
            'tokenizer_epochs', 'basemodel_epochs', 'batch_size', 'log_interval',
            'num_workers', 'seed', 'tokenizer_learning_rate', 'predictor_learning_rate',
            'adam_beta1', 'adam_beta2', 'adam_weight_decay', 'accumulation_steps'
        ]
        for param in training_params:
            if param in kwargs:
                config['training'][param] = kwargs[param]
        
        # 实验配置
        experiment_params = [
            'name', 'description', 'use_comet', 'train_tokenizer',
            'train_basemodel', 'skip_existing'
        ]
        for param in experiment_params:
            if param in kwargs:
                config['experiment'][param] = kwargs[param]
        
        # 设备配置
        device_params = ['use_cuda', 'device_id']
        for param in device_params:
            if param in kwargs:
                config['device'][param] = kwargs[param]
        
        # 模型路径配置
        model_path_params = ['tokenizer_save_name', 'basemodel_save_name']
        for param in model_path_params:
            if param in kwargs:
                config['model_paths'][param] = kwargs[param]
    
    def _validate_config(self, config: Dict[str, Any]):
        """验证配置"""
        # 检查必要的路径
        data_path = config['data']['data_path']
        if not data_path:
            raise ValueError("数据路径不能为空")
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"数据文件不存在: {data_path}")
        
        pretrained_tokenizer = config['model_paths']['pretrained_tokenizer']
        if not pretrained_tokenizer:
            raise ValueError("预训练 tokenizer 路径不能为空")
        
        if not os.path.exists(pretrained_tokenizer):
            raise FileNotFoundError(f"预训练 tokenizer 不存在: {pretrained_tokenizer}")
        
        pretrained_predictor = config['model_paths']['pretrained_predictor']
        if not pretrained_predictor:
            raise ValueError("预训练 predictor 路径不能为空")
        
        if not os.path.exists(pretrained_predictor):
            raise FileNotFoundError(f"预训练 predictor 不存在: {pretrained_predictor}")
        
        # 检查数值参数
        if config['data']['lookback_window'] <= 0:
            raise ValueError("lookback_window 必须大于 0")
        
        if config['data']['predict_window'] <= 0:
            raise ValueError("predict_window 必须大于 0")
        
        if config['training']['batch_size'] <= 0:
            raise ValueError("batch_size 必须大于 0")
        
        if config['training']['tokenizer_epochs'] <= 0:
            raise ValueError("tokenizer_epochs 必须大于 0")
        
        if config['training']['basemodel_epochs'] <= 0:
            raise ValueError("basemodel_epochs 必须大于 0")
        
        # 检查比例参数
        ratios = [
            config['data']['train_ratio'],
            config['data']['val_ratio'],
            config['data']['test_ratio']
        ]
        if abs(sum(ratios) - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio 必须等于 1.0")
        
        self.logger.info("配置验证通过")
    
    def save_config(self, config: Dict[str, Any], output_path: str) -> str:
        """
        保存配置到文件
        
        Args:
            config: 配置字典
            output_path: 输出文件路径
            
        Returns:
            str: 保存的文件路径
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 添加生成时间戳
        config_with_meta = {
            '# Generated by OKX CLI': f"Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            **config
        }
        
        # 保存配置
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_with_meta, f, default_flow_style=False, allow_unicode=True, indent=2)
        
        self.logger.info(f"配置文件已保存: {output_path}")
        return output_path
    
    def generate_and_save_config(self,
                                data_path: str,
                                exp_name: str,
                                pretrained_tokenizer_path: str,
                                pretrained_predictor_path: str,
                                base_save_path: str,
                                output_path: Optional[str] = None,
                                **kwargs) -> str:
        """
        生成并保存配置文件
        
        Args:
            data_path: 数据文件路径
            exp_name: 实验名称
            pretrained_tokenizer_path: 预训练 tokenizer 路径
            pretrained_predictor_path: 预训练 predictor 路径
            base_save_path: 基础保存路径
            output_path: 输出文件路径，如果为 None 则自动生成
            **kwargs: 其他配置参数
            
        Returns:
            str: 保存的配置文件路径
        """
        # 生成配置
        config = self.generate_config(
            data_path=data_path,
            exp_name=exp_name,
            pretrained_tokenizer_path=pretrained_tokenizer_path,
            pretrained_predictor_path=pretrained_predictor_path,
            base_save_path=base_save_path,
            **kwargs
        )
        
        # 如果没有指定输出路径，自动生成
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = f"config_{exp_name}_{timestamp}.yaml"
        
        # 保存配置
        return self.save_config(config, output_path)
    
    def create_config_from_okx_data(self,
                                   symbol: str,
                                   timeframe: str,
                                   data_path: str,
                                   pretrained_tokenizer_path: str,
                                   pretrained_predictor_path: str,
                                   base_save_path: str,
                                   **kwargs) -> str:
        """
        从 OKX 数据创建配置
        
        Args:
            symbol: 交易对符号
            timeframe: 时间框架
            data_path: 数据文件路径
            pretrained_tokenizer_path: 预训练 tokenizer 路径
            pretrained_predictor_path: 预训练 predictor 路径
            base_save_path: 基础保存路径
            **kwargs: 其他配置参数
            
        Returns:
            str: 保存的配置文件路径
        """
        # 生成实验名称
        exp_name = f"okx_{symbol.replace('-', '_').lower()}_{timeframe}"
        
        # 设置实验描述
        description = f"OKX {symbol} {timeframe} trading pair prediction fine-tuning"
        kwargs.setdefault('description', description)
        kwargs.setdefault('name', f"okx_{symbol}_{timeframe}_finetune")
        
        # 生成配置文件路径
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = os.path.join(base_save_path, "configs", f"config_{exp_name}_{timestamp}.yaml")
        
        return self.generate_and_save_config(
            data_path=data_path,
            exp_name=exp_name,
            pretrained_tokenizer_path=pretrained_tokenizer_path,
            pretrained_predictor_path=pretrained_predictor_path,
            base_save_path=base_save_path,
            output_path=output_path,
            **kwargs
        )
    
    def get_config_template(self) -> Dict[str, Any]:
        """获取配置模板"""
        return self._deep_copy_dict(self.default_config)
    
    def print_config_help(self):
        """打印配置参数帮助"""
        help_text = """
配置参数说明:

数据配置 (data):
  - data_path: 数据文件路径 (必需)
  - lookback_window: 回看窗口大小 (默认: 512)
  - predict_window: 预测窗口大小 (默认: 48)
  - max_context: 最大上下文长度 (默认: 512)
  - clip: 数据裁剪阈值 (默认: 5.0)
  - train_ratio: 训练集比例 (默认: 0.9)
  - val_ratio: 验证集比例 (默认: 0.1)
  - test_ratio: 测试集比例 (默认: 0.0)

训练配置 (training):
  - tokenizer_epochs: Tokenizer 训练轮数 (默认: 30)
  - basemodel_epochs: Basemodel 训练轮数 (默认: 20)
  - batch_size: 批次大小 (默认: 32)
  - log_interval: 日志间隔 (默认: 50)
  - num_workers: 数据加载器工作进程数 (默认: 6)
  - seed: 随机种子 (默认: 42)
  - tokenizer_learning_rate: Tokenizer 学习率 (默认: 0.0002)
  - predictor_learning_rate: Predictor 学习率 (默认: 0.000001)
  - adam_beta1: Adam 优化器 beta1 (默认: 0.9)
  - adam_beta2: Adam 优化器 beta2 (默认: 0.95)
  - adam_weight_decay: Adam 权重衰减 (默认: 0.1)
  - accumulation_steps: 梯度累积步数 (默认: 1)

模型路径配置 (model_paths):
  - pretrained_tokenizer: 预训练 Tokenizer 路径 (必需)
  - pretrained_predictor: 预训练 Predictor 路径 (必需)
  - exp_name: 实验名称 (必需)
  - base_path: 基础路径 (必需)
  - tokenizer_save_name: Tokenizer 保存名称 (默认: tokenizer)
  - basemodel_save_name: Basemodel 保存名称 (默认: basemodel)

实验配置 (experiment):
  - name: 实验名称 (默认: okx_kronos_finetune)
  - description: 实验描述
  - use_comet: 是否使用 Comet 记录 (默认: False)
  - train_tokenizer: 是否训练 Tokenizer (默认: True)
  - train_basemodel: 是否训练 Basemodel (默认: True)
  - skip_existing: 是否跳过已存在的模型 (默认: False)

设备配置 (device):
  - use_cuda: 是否使用 CUDA (默认: True)
  - device_id: 设备 ID (默认: 0)
        """
        print(help_text)