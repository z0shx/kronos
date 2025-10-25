"""
Kronos 模型管理器
管理微调后的模型，包括保存、加载、列表和删除功能
"""

import os
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import logging

from utils.logger.logger import get_logger

logger = get_logger("core.finetune.model_manager")


class ModelManager:
    """模型管理器"""
    
    def __init__(self, base_path: str = "checkpoints/finetune"):
        """初始化模型管理器"""
        self.base_path = Path(base_path)
        self.tokenizer_dir = self.base_path / "tokenizer"
        self.predictor_dir = self.base_path / "predictor"
        
        # 创建目录
        self.tokenizer_dir.mkdir(parents=True, exist_ok=True)
        self.predictor_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"ModelManager initialized with base path: {self.base_path}")
    
    def save_model_info(
        self,
        model_type: str,
        model_name: str,
        training_config: Dict[str, Any],
        training_results: Dict[str, Any],
        model_path: str
    ) -> Tuple[bool, str]:
        """
        保存模型信息
        
        Args:
            model_type: 模型类型 ('tokenizer' 或 'predictor')
            model_name: 模型名称
            training_config: 训练配置
            training_results: 训练结果
            model_path: 模型保存路径
            
        Returns:
            (success, message)
        """
        try:
            if model_type not in ['tokenizer', 'predictor']:
                return False, f"不支持的模型类型: {model_type}"
            
            # 创建模型信息
            model_info = {
                'name': model_name,
                'type': model_type,
                'created_time': datetime.now().isoformat(),
                'model_path': model_path,
                'training_config': training_config,
                'training_results': training_results,
                'version': '1.0'
            }
            
            # 保存模型信息文件
            info_dir = self.tokenizer_dir if model_type == 'tokenizer' else self.predictor_dir
            info_file = info_dir / f"{model_name}_info.json"
            
            with open(info_file, 'w', encoding='utf-8') as f:
                json.dump(model_info, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Model info saved: {info_file}")
            return True, f"✅ 模型信息已保存: {model_name}"
            
        except Exception as e:
            error_msg = f"保存模型信息失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def list_models(self, model_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        列出所有模型
        
        Args:
            model_type: 模型类型过滤 ('tokenizer', 'predictor' 或 None 表示所有)
            
        Returns:
            模型信息列表
        """
        try:
            models = []
            
            # 检查的目录列表
            dirs_to_check = []
            if model_type is None:
                dirs_to_check = [
                    (self.tokenizer_dir, 'tokenizer'),
                    (self.predictor_dir, 'predictor')
                ]
            elif model_type == 'tokenizer':
                dirs_to_check = [(self.tokenizer_dir, 'tokenizer')]
            elif model_type == 'predictor':
                dirs_to_check = [(self.predictor_dir, 'predictor')]
            
            # 扫描模型信息文件
            for model_dir, dir_type in dirs_to_check:
                if not model_dir.exists():
                    continue
                
                for info_file in model_dir.glob("*_info.json"):
                    try:
                        with open(info_file, 'r', encoding='utf-8') as f:
                            model_info = json.load(f)
                        
                        # 检查模型文件是否存在
                        model_path = Path(model_info.get('model_path', ''))
                        model_exists = model_path.exists() and model_path.is_dir()
                        
                        model_info['model_exists'] = model_exists
                        model_info['info_file'] = str(info_file)
                        
                        models.append(model_info)
                        
                    except Exception as e:
                        logger.warning(f"Failed to load model info from {info_file}: {e}")
            
            # 按创建时间排序（最新的在前）
            models.sort(key=lambda x: x.get('created_time', ''), reverse=True)
            
            logger.info(f"Found {len(models)} models (type: {model_type or 'all'})")
            return models
            
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []
    
    def get_model_info(self, model_name: str, model_type: str) -> Optional[Dict[str, Any]]:
        """
        获取特定模型的信息
        
        Args:
            model_name: 模型名称
            model_type: 模型类型
            
        Returns:
            模型信息字典或 None
        """
        try:
            if model_type not in ['tokenizer', 'predictor']:
                return None
            
            info_dir = self.tokenizer_dir if model_type == 'tokenizer' else self.predictor_dir
            info_file = info_dir / f"{model_name}_info.json"
            
            if not info_file.exists():
                return None
            
            with open(info_file, 'r', encoding='utf-8') as f:
                model_info = json.load(f)
            
            # 检查模型文件是否存在
            model_path = Path(model_info.get('model_path', ''))
            model_info['model_exists'] = model_path.exists() and model_path.is_dir()
            model_info['info_file'] = str(info_file)
            
            return model_info
            
        except Exception as e:
            logger.error(f"Failed to get model info for {model_name}: {e}")
            return None
    
    def delete_model(self, model_name: str, model_type: str) -> Tuple[bool, str]:
        """
        删除模型
        
        Args:
            model_name: 模型名称
            model_type: 模型类型
            
        Returns:
            (success, message)
        """
        try:
            if model_type not in ['tokenizer', 'predictor']:
                return False, f"不支持的模型类型: {model_type}"
            
            # 获取模型信息
            model_info = self.get_model_info(model_name, model_type)
            if not model_info:
                return False, f"模型不存在: {model_name}"
            
            # 删除模型文件
            model_path = Path(model_info['model_path'])
            if model_path.exists():
                if model_path.is_dir():
                    shutil.rmtree(model_path)
                else:
                    model_path.unlink()
                logger.info(f"Deleted model files: {model_path}")
            
            # 删除信息文件
            info_file = Path(model_info['info_file'])
            if info_file.exists():
                info_file.unlink()
                logger.info(f"Deleted model info: {info_file}")
            
            return True, f"✅ 模型已删除: {model_name}"
            
        except Exception as e:
            error_msg = f"删除模型失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def get_available_models_for_prediction(self) -> Dict[str, List[str]]:
        """
        获取可用于预测的模型列表
        
        Returns:
            {'tokenizer': [...], 'predictor': [...]}
        """
        try:
            result = {'tokenizer': [], 'predictor': []}
            
            # 获取所有模型
            all_models = self.list_models()
            
            for model_info in all_models:
                if model_info.get('model_exists', False):
                    model_type = model_info.get('type')
                    model_name = model_info.get('name')
                    
                    if model_type in result and model_name:
                        result[model_type].append(model_name)
            
            logger.info(f"Available models for prediction: {result}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to get available models: {e}")
            return {'tokenizer': [], 'predictor': []}
    
    def format_models_table(self, models: List[Dict[str, Any]]) -> List[List[str]]:
        """
        格式化模型列表为表格数据
        
        Args:
            models: 模型信息列表
            
        Returns:
            表格数据 [[row1], [row2], ...]
        """
        try:
            table_data = []
            
            for model_info in models:
                name = model_info.get('name', 'Unknown')
                model_type = model_info.get('type', 'Unknown')
                created_time = model_info.get('created_time', '')
                
                # 格式化创建时间
                if created_time:
                    try:
                        dt = datetime.fromisoformat(created_time)
                        formatted_time = dt.strftime('%Y-%m-%d %H:%M')
                    except:
                        formatted_time = created_time[:16]  # 截取前16个字符
                else:
                    formatted_time = 'Unknown'
                
                # 获取训练结果
                training_results = model_info.get('training_results', {})
                best_loss = training_results.get('best_val_loss', 'N/A')
                if isinstance(best_loss, float):
                    best_loss = f"{best_loss:.4f}"
                
                training_time = training_results.get('training_time', 0)
                if isinstance(training_time, (int, float)) and training_time > 0:
                    hours = int(training_time // 3600)
                    minutes = int((training_time % 3600) // 60)
                    if hours > 0:
                        time_str = f"{hours}h {minutes}m"
                    else:
                        time_str = f"{minutes}m"
                else:
                    time_str = 'N/A'
                
                # 模型状态
                status = "✅ 可用" if model_info.get('model_exists', False) else "❌ 缺失"
                
                table_data.append([
                    name,
                    model_type.title(),
                    formatted_time,
                    str(best_loss),
                    time_str,
                    status
                ])
            
            return table_data
            
        except Exception as e:
            logger.error(f"Failed to format models table: {e}")
            return []
    
    def cleanup_orphaned_files(self) -> Tuple[int, str]:
        """
        清理孤立的文件（没有对应模型文件的信息文件）
        
        Returns:
            (cleaned_count, message)
        """
        try:
            cleaned_count = 0
            
            for model_dir in [self.tokenizer_dir, self.predictor_dir]:
                if not model_dir.exists():
                    continue
                
                for info_file in model_dir.glob("*_info.json"):
                    try:
                        with open(info_file, 'r', encoding='utf-8') as f:
                            model_info = json.load(f)
                        
                        model_path = Path(model_info.get('model_path', ''))
                        if not model_path.exists():
                            info_file.unlink()
                            cleaned_count += 1
                            logger.info(f"Cleaned orphaned info file: {info_file}")
                            
                    except Exception as e:
                        logger.warning(f"Failed to process {info_file}: {e}")
            
            message = f"✅ 清理完成，删除了 {cleaned_count} 个孤立文件"
            logger.info(message)
            return cleaned_count, message
            
        except Exception as e:
            error_msg = f"清理失败: {str(e)}"
            logger.error(error_msg)
            return 0, error_msg
    
    def get_model_path(self, model_name: str, model_type: str) -> Optional[str]:
        """
        获取模型的实际路径
        
        Args:
            model_name: 模型名称
            model_type: 模型类型
            
        Returns:
            模型路径或 None
        """
        model_info = self.get_model_info(model_name, model_type)
        if model_info and model_info.get('model_exists', False):
            return model_info.get('model_path')
        return None