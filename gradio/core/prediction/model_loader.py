"""
微调模型加载器 - 用于Gradio预测推理
参考webui/app.py的模型加载方式，支持加载finetune_csv训练的微调模型
"""
import os
import sys
import torch
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))

logger = logging.getLogger(__name__)

# 尝试导入Kronos模型
try:
    from model import Kronos, KronosTokenizer, KronosPredictor
    MODEL_AVAILABLE = True
    logger.info("Kronos模型库导入成功")
except ImportError as e:
    MODEL_AVAILABLE = False
    logger.warning(f"Kronos模型库导入失败: {e}")

class FinetuneModelLoader:
    """微调模型加载器"""
    
    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.predictor = None
        self.device = 'cpu'
        self.model_config = None
        self.loaded_model_path = None
    
    def detect_device(self) -> str:
        """检测可用设备"""
        if torch.cuda.is_available():
            device = 'cuda'
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"检测到CUDA设备: {gpu_name}")
        else:
            device = 'cpu'
            logger.info("使用CPU设备")
        
        return device
    
    def validate_model_paths(self, model_dir: str) -> Dict[str, Any]:
        """验证模型路径和文件完整性"""
        tokenizer_dir = os.path.join(model_dir, 'tokenizer')
        basemodel_dir = os.path.join(model_dir, 'basemodel')
        
        validation_result = {
            'valid': True,
            'errors': [],
            'tokenizer_path': tokenizer_dir,
            'basemodel_path': basemodel_dir
        }
        
        # 检查tokenizer目录
        if not os.path.exists(tokenizer_dir):
            validation_result['valid'] = False
            validation_result['errors'].append(f"Tokenizer目录不存在: {tokenizer_dir}")
        else:
            # 检查tokenizer必需文件
            required_tokenizer_files = ['config.json', 'tokenizer.json']
            for file_name in required_tokenizer_files:
                file_path = os.path.join(tokenizer_dir, file_name)
                if not os.path.exists(file_path):
                    validation_result['valid'] = False
                    validation_result['errors'].append(f"Tokenizer文件缺失: {file_path}")
        
        # 检查basemodel目录
        if not os.path.exists(basemodel_dir):
            validation_result['valid'] = False
            validation_result['errors'].append(f"Basemodel目录不存在: {basemodel_dir}")
        else:
            # 检查basemodel必需文件
            required_model_files = ['config.json', 'pytorch_model.bin']
            for file_name in required_model_files:
                file_path = os.path.join(basemodel_dir, file_name)
                if not os.path.exists(file_path):
                    # 尝试查找.safetensors文件
                    if file_name == 'pytorch_model.bin':
                        safetensors_path = os.path.join(basemodel_dir, 'model.safetensors')
                        if not os.path.exists(safetensors_path):
                            validation_result['valid'] = False
                            validation_result['errors'].append(f"模型权重文件缺失: {file_path} 或 {safetensors_path}")
                    else:
                        validation_result['valid'] = False
                        validation_result['errors'].append(f"Basemodel文件缺失: {file_path}")
        
        return validation_result
    
    def load_finetuned_model(self, model_dir: str, device: str = None) -> Dict[str, Any]:
        """加载微调模型"""
        if not MODEL_AVAILABLE:
            return {
                'success': False,
                'error': 'Kronos模型库不可用，请检查安装'
            }
        
        try:
            # 设置设备
            if device is None:
                device = self.detect_device()
            self.device = device
            
            # 验证模型路径
            validation = self.validate_model_paths(model_dir)
            if not validation['valid']:
                return {
                    'success': False,
                    'error': f"模型验证失败: {'; '.join(validation['errors'])}"
                }
            
            tokenizer_path = validation['tokenizer_path']
            basemodel_path = validation['basemodel_path']
            
            logger.info(f"开始加载微调模型: {model_dir}")
            logger.info(f"Tokenizer路径: {tokenizer_path}")
            logger.info(f"Basemodel路径: {basemodel_path}")
            
            # 加载tokenizer
            logger.info("加载tokenizer...")
            self.tokenizer = KronosTokenizer.from_pretrained(tokenizer_path)
            logger.info("Tokenizer加载成功")
            
            # 加载model
            logger.info("加载basemodel...")
            self.model = Kronos.from_pretrained(basemodel_path)
            logger.info("Basemodel加载成功")
            
            # 创建predictor
            logger.info("创建predictor...")
            self.predictor = KronosPredictor(
                self.model, 
                self.tokenizer, 
                device=device, 
                max_context=512  # 默认上下文长度
            )
            logger.info("Predictor创建成功")
            
            # 保存配置信息
            self.model_config = {
                'model_dir': model_dir,
                'tokenizer_path': tokenizer_path,
                'basemodel_path': basemodel_path,
                'device': device,
                'max_context': 512
            }
            self.loaded_model_path = model_dir
            
            return {
                'success': True,
                'message': f'微调模型加载成功: {model_dir}',
                'model_info': {
                    'model_dir': model_dir,
                    'device': device,
                    'tokenizer_vocab_size': len(self.tokenizer) if self.tokenizer else 0,
                    'model_parameters': sum(p.numel() for p in self.model.parameters()) if self.model else 0
                }
            }
            
        except Exception as e:
            logger.error(f"加载微调模型失败: {e}")
            return {
                'success': False,
                'error': f'模型加载失败: {str(e)}'
            }
    
    def load_pretrained_model(self, model_key: str = 'kronos-small', device: str = None) -> Dict[str, Any]:
        """加载预训练模型（作为备选方案）"""
        if not MODEL_AVAILABLE:
            return {
                'success': False,
                'error': 'Kronos模型库不可用，请检查安装'
            }
        
        # 预训练模型配置
        AVAILABLE_MODELS = {
            'kronos-mini': {
                'name': 'Kronos-mini',
                'model_id': 'NeoQuasar/Kronos-mini',
                'tokenizer_id': 'NeoQuasar/Kronos-Tokenizer-2k',
                'context_length': 2048,
                'params': '4.1M'
            },
            'kronos-small': {
                'name': 'Kronos-small',
                'model_id': 'NeoQuasar/Kronos-small',
                'tokenizer_id': 'NeoQuasar/Kronos-Tokenizer-base',
                'context_length': 512,
                'params': '24.7M'
            },
            'kronos-base': {
                'name': 'Kronos-base',
                'model_id': 'NeoQuasar/Kronos-base',
                'tokenizer_id': 'NeoQuasar/Kronos-Tokenizer-base',
                'context_length': 512,
                'params': '102.3M'
            }
        }
        
        if model_key not in AVAILABLE_MODELS:
            return {
                'success': False,
                'error': f'不支持的预训练模型: {model_key}'
            }
        
        try:
            # 设置设备
            if device is None:
                device = self.detect_device()
            self.device = device
            
            model_config = AVAILABLE_MODELS[model_key]
            
            logger.info(f"加载预训练模型: {model_config['name']}")
            
            # 加载tokenizer和model
            self.tokenizer = KronosTokenizer.from_pretrained(model_config['tokenizer_id'])
            self.model = Kronos.from_pretrained(model_config['model_id'])
            
            # 创建predictor
            self.predictor = KronosPredictor(
                self.model, 
                self.tokenizer, 
                device=device, 
                max_context=model_config['context_length']
            )
            
            self.model_config = model_config
            self.loaded_model_path = model_config['model_id']
            
            return {
                'success': True,
                'message': f'预训练模型加载成功: {model_config["name"]}',
                'model_info': model_config
            }
            
        except Exception as e:
            logger.error(f"加载预训练模型失败: {e}")
            return {
                'success': False,
                'error': f'预训练模型加载失败: {str(e)}'
            }
    
    def is_model_loaded(self) -> bool:
        """检查模型是否已加载"""
        return (self.tokenizer is not None and 
                self.model is not None and 
                self.predictor is not None)
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取当前加载的模型信息"""
        if not self.is_model_loaded():
            return {'loaded': False, 'error': '模型未加载'}
        
        return {
            'loaded': True,
            'model_path': self.loaded_model_path,
            'device': self.device,
            'config': self.model_config,
            'tokenizer_vocab_size': len(self.tokenizer) if self.tokenizer else 0,
            'model_parameters': sum(p.numel() for p in self.model.parameters()) if self.model else 0
        }
    
    def clear_model(self):
        """清理模型，释放内存"""
        if self.predictor:
            del self.predictor
            self.predictor = None
        
        if self.model:
            del self.model
            self.model = None
        
        if self.tokenizer:
            del self.tokenizer
            self.tokenizer = None
        
        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.model_config = None
        self.loaded_model_path = None
        logger.info("模型已清理，内存已释放")

# 全局模型加载器实例
_global_model_loader = None

def get_global_model_loader() -> FinetuneModelLoader:
    """获取全局模型加载器实例"""
    global _global_model_loader
    if _global_model_loader is None:
        _global_model_loader = FinetuneModelLoader()
    return _global_model_loader

def clear_global_model_loader():
    """清理全局模型加载器"""
    global _global_model_loader
    if _global_model_loader:
        _global_model_loader.clear_model()
        _global_model_loader = None