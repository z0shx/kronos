"""
配置文件读取器 - 用于Gradio预测推理
支持读取finetune_csv配置文件中的模型路径和数据路径
"""
import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
import logging

logger = logging.getLogger(__name__)

class PredictionConfigReader:
    """预测配置读取器"""
    
    def __init__(self, config_path: str = None):
        self.config_path = config_path
        self.config = None
        if config_path:
            self.load_config(config_path)
    
    def load_config(self, config_path: str) -> Dict[str, Any]:
        """加载配置文件"""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
            self.config_path = config_path
            logger.info(f"成功加载配置文件: {config_path}")
            return self.config
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            raise
    
    def get_model_checkpoint_path(self) -> str:
        """获取模型检查点路径 (line 21: base_path)"""
        if not self.config:
            raise ValueError("配置文件未加载")
        
        base_path = self.config.get('model_paths', {}).get('base_path', '')
        exp_name = self.config.get('model_paths', {}).get('exp_name', '')
        
        if not base_path:
            raise ValueError("配置文件中未找到 base_path")
        
        # 构建完整的模型路径
        if exp_name:
            model_path = os.path.join(base_path, exp_name)
        else:
            model_path = base_path
            
        return model_path
    
    def get_data_path(self) -> str:
        """获取数据文件路径 (line 3: data_path)"""
        if not self.config:
            raise ValueError("配置文件未加载")
        
        data_path = self.config.get('data', {}).get('data_path', '')
        if not data_path:
            raise ValueError("配置文件中未找到 data_path")
        
        return data_path
    
    def get_model_config(self) -> Dict[str, Any]:
        """获取模型相关配置"""
        if not self.config:
            raise ValueError("配置文件未加载")
        
        model_paths = self.config.get('model_paths', {})
        data_config = self.config.get('data', {})
        
        return {
            'base_path': model_paths.get('base_path', ''),
            'exp_name': model_paths.get('exp_name', ''),
            'basemodel_save_name': model_paths.get('basemodel_save_name', 'basemodel'),
            'tokenizer_save_name': model_paths.get('tokenizer_save_name', 'tokenizer'),
            'pretrained_predictor': model_paths.get('pretrained_predictor', ''),
            'pretrained_tokenizer': model_paths.get('pretrained_tokenizer', ''),
            'lookback_window': data_config.get('lookback_window', 512),
            'predict_window': data_config.get('predict_window', 48),
            'max_context': data_config.get('max_context', 512)
        }
    
    def get_data_config(self) -> Dict[str, Any]:
        """获取数据相关配置"""
        if not self.config:
            raise ValueError("配置文件未加载")
        
        data_config = self.config.get('data', {})
        
        return {
            'data_path': data_config.get('data_path', ''),
            'lookback_window': data_config.get('lookback_window', 512),
            'predict_window': data_config.get('predict_window', 48),
            'max_context': data_config.get('max_context', 512),
            'clip': data_config.get('clip', 5.0),
            'test_ratio': data_config.get('test_ratio', 0.0),
            'train_ratio': data_config.get('train_ratio', 0.9),
            'val_ratio': data_config.get('val_ratio', 0.1)
        }
    
    def validate_model_paths(self) -> Dict[str, bool]:
        """验证模型路径是否存在"""
        model_config = self.get_model_config()
        base_path = model_config['base_path']
        exp_name = model_config['exp_name']
        
        if not base_path or not exp_name:
            return {
                'base_path_exists': False,
                'tokenizer_exists': False,
                'basemodel_exists': False,
                'error': '缺少 base_path 或 exp_name'
            }
        
        model_dir = os.path.join(base_path, exp_name)
        tokenizer_dir = os.path.join(model_dir, 'tokenizer')
        basemodel_dir = os.path.join(model_dir, 'basemodel')
        
        return {
            'base_path_exists': os.path.exists(model_dir),
            'tokenizer_exists': os.path.exists(tokenizer_dir),
            'basemodel_exists': os.path.exists(basemodel_dir),
            'model_dir': model_dir,
            'tokenizer_dir': tokenizer_dir,
            'basemodel_dir': basemodel_dir
        }
    
    def validate_data_path(self) -> Dict[str, bool]:
        """验证数据文件路径是否存在"""
        try:
            data_path = self.get_data_path()
            exists = os.path.exists(data_path)
            
            return {
                'data_path_exists': exists,
                'data_path': data_path,
                'error': None if exists else f"数据文件不存在: {data_path}"
            }
        except Exception as e:
            return {
                'data_path_exists': False,
                'data_path': '',
                'error': str(e)
            }

def get_available_config_files() -> List[Dict[str, str]]:
    """获取可用的配置文件列表"""
    config_dir = Path("/home/zshx/code/Kronos/finetune_csv/configs")
    config_files = []
    
    if config_dir.exists():
        for config_file in config_dir.glob("config_*.yaml"):
            try:
                # 尝试读取配置文件获取基本信息
                reader = PredictionConfigReader(str(config_file))
                model_config = reader.get_model_config()
                data_config = reader.get_data_config()
                
                config_files.append({
                    'name': config_file.name,
                    'path': str(config_file),
                    'exp_name': model_config.get('exp_name', ''),
                    'data_path': data_config.get('data_path', ''),
                    'predict_window': data_config.get('predict_window', 48)
                })
            except Exception as e:
                logger.warning(f"跳过无效配置文件 {config_file}: {e}")
                continue
    
    return config_files

def load_config_for_prediction(config_path: str) -> Dict[str, Any]:
    """为预测加载配置文件并返回所需信息"""
    reader = PredictionConfigReader(config_path)
    
    # 获取所有配置
    model_config = reader.get_model_config()
    data_config = reader.get_data_config()
    
    # 验证路径
    model_validation = reader.validate_model_paths()
    data_validation = reader.validate_data_path()
    
    return {
        'config_path': config_path,
        'model_config': model_config,
        'data_config': data_config,
        'model_validation': model_validation,
        'data_validation': data_validation,
        'is_valid': (model_validation.get('tokenizer_exists', False) and 
                    model_validation.get('basemodel_exists', False) and 
                    data_validation.get('data_path_exists', False))
    }