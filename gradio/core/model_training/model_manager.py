"""
简单的模型管理器
用于替代缺失的 ModelManager 类
"""
import os
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from utils.logger.logger import get_logger

logger = get_logger("core.model_training.model_manager")


class ModelManager:
    """简单的模型管理器"""
    
    def __init__(self):
        self.models_info_file = Path("gradio/data/models_info.json")
        self.models_info_file.parent.mkdir(parents=True, exist_ok=True)
    
    def list_models(self) -> List[Dict[str, Any]]:
        """列出所有模型"""
        try:
            if self.models_info_file.exists():
                with open(self.models_info_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return []
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            return []
    
    def save_model_info(self, model_type: str, model_name: str, 
                       training_config: Dict[str, Any], 
                       training_results: Dict[str, Any] = None,
                       model_path: str = "") -> bool:
        """保存模型信息"""
        try:
            models = self.list_models()
            
            model_info = {
                "model_name": model_name,
                "model_type": model_type,
                "created_time": datetime.now().isoformat(),
                "training_config": training_config,
                "training_results": training_results or {},
                "model_path": model_path,
                "status": "completed"
            }
            
            models.append(model_info)
            
            with open(self.models_info_file, 'w', encoding='utf-8') as f:
                json.dump(models, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Model info saved: {model_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save model info: {e}")
            return False
    
    def format_models_table(self, models: List[Dict[str, Any]]) -> List[List[str]]:
        """格式化模型表格数据"""
        table_data = []
        
        for model in models:
            try:
                name = model.get("model_name", "未知")
                model_type = model.get("model_type", "未知")
                created_time = model.get("created_time", "未知")
                
                # 格式化创建时间
                if created_time != "未知":
                    try:
                        dt = datetime.fromisoformat(created_time)
                        created_time = dt.strftime("%Y-%m-%d %H:%M")
                    except:
                        pass
                
                # 获取训练结果
                results = model.get("training_results", {})
                best_loss = results.get("best_loss", "未知")
                if isinstance(best_loss, (int, float)):
                    best_loss = f"{best_loss:.4f}"
                
                training_time = results.get("training_time", "未知")
                status = model.get("status", "未知")
                
                table_data.append([
                    name,
                    model_type,
                    created_time,
                    str(best_loss),
                    str(training_time),
                    status
                ])
                
            except Exception as e:
                logger.error(f"Error formatting model {model}: {e}")
                continue
        
        return table_data