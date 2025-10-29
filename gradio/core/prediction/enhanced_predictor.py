"""
增强的预测推理功能 - 整合配置读取、模型加载和数据处理
支持加载微调模型进行预测推理，并保存JSON结果
"""
import os
import sys
import json
import asyncio
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable, Tuple
import torch

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))

# 导入我们创建的模块
from .config_reader import PredictionConfigReader, load_config_for_prediction
from .model_loader import FinetuneModelLoader, get_global_model_loader
from .data_handler import DataFileHandler, get_global_data_handler

logger = logging.getLogger(__name__)

class EnhancedPredictionProgress:
    """增强的预测进度管理器"""
    
    def __init__(self, callback: Optional[Callable] = None):
        self.callback = callback
        self.current_step = 0
        self.total_steps = 10
        self.step_descriptions = {
            0: "初始化预测任务",
            1: "加载配置文件",
            2: "验证模型路径",
            3: "加载微调模型",
            4: "加载数据文件",
            5: "数据预处理",
            6: "准备预测输入",
            7: "执行预测推理",
            8: "处理预测结果",
            9: "保存JSON结果",
            10: "预测任务完成"
        }
    
    def update(self, step: int, message: str = None):
        """更新进度"""
        self.current_step = step
        if message is None:
            message = self.step_descriptions.get(step, f"执行步骤 {step}")
        
        progress_percent = (step / self.total_steps) * 100
        full_message = f"[{progress_percent:.1f}%] {message}"
        
        logger.info(full_message)
        
        if self.callback:
            try:
                self.callback(step, self.total_steps, full_message)
            except Exception as e:
                logger.warning(f"进度回调失败: {e}")
    
    def error(self, message: str):
        """报告错误"""
        error_message = f"[错误] {message}"
        logger.error(error_message)
        
        if self.callback:
            try:
                self.callback(-1, self.total_steps, error_message)
            except Exception as e:
                logger.warning(f"错误回调失败: {e}")

class EnhancedKronosPredictor:
    """增强的Kronos预测器"""
    
    def __init__(self):
        self.config_reader = None
        self.model_loader = get_global_model_loader()
        self.data_handler = get_global_data_handler()
        self.prediction_results = None
        self.prediction_metadata = None
    
    async def predict_from_config(
        self,
        config_path: str,
        data_length: Optional[int] = None,
        predict_steps: int = 48,
        prediction_name: str = None,
        progress_callback: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """从配置文件进行预测"""
        progress = EnhancedPredictionProgress(progress_callback)
        
        try:
            # 步骤 0: 初始化
            progress.update(0, "初始化预测任务...")
            await asyncio.sleep(0.1)
            
            # 步骤 1: 加载配置文件
            progress.update(1, "加载配置文件...")
            config_info = load_config_for_prediction(config_path)
            
            if not config_info['is_valid']:
                raise ValueError(f"配置文件验证失败: {config_info}")
            
            self.config_reader = PredictionConfigReader(config_path)
            model_config = config_info['model_config']
            data_config = config_info['data_config']
            
            await asyncio.sleep(0.1)
            
            # 步骤 2: 验证模型路径
            progress.update(2, "验证模型路径...")
            model_validation = config_info['model_validation']
            
            if not model_validation['tokenizer_exists'] or not model_validation['basemodel_exists']:
                raise ValueError(f"模型文件不完整: {model_validation}")
            
            model_dir = model_validation['model_dir']
            await asyncio.sleep(0.1)
            
            # 步骤 3: 加载微调模型
            progress.update(3, "加载微调模型...")
            device = self.model_loader.detect_device()
            
            load_result = self.model_loader.load_finetuned_model(model_dir, device)
            if not load_result['success']:
                raise ValueError(f"模型加载失败: {load_result['error']}")
            
            await asyncio.sleep(0.1)
            
            # 步骤 4: 加载数据文件
            progress.update(4, "加载数据文件...")
            data_path = data_config['data_path']
            
            # 如果指定了数据长度，使用指定长度，否则使用默认3天数据
            if data_length is None:
                # 先加载数据获取总行数
                temp_load_result = self.data_handler.load_data_file(data_path)
                if not temp_load_result['success']:
                    raise ValueError(f"数据加载失败: {temp_load_result['error']}")
                
                total_rows = temp_load_result['data_info']['total_rows']
                data_length = self.data_handler.get_default_data_length(total_rows)
            
            # 重新加载指定长度的数据
            load_result = self.data_handler.load_data_file(data_path, data_length)
            if not load_result['success']:
                raise ValueError(f"数据加载失败: {load_result['error']}")
            
            await asyncio.sleep(0.1)
            
            # 步骤 5: 数据预处理
            progress.update(5, "数据预处理...")
            data, data_info = self.data_handler.get_data_for_prediction()
            
            # 检查数据长度是否足够
            lookback_window = model_config.get('lookback_window', 512)
            if len(data) < lookback_window:
                raise ValueError(f"数据长度不足，需要至少 {lookback_window} 行，当前只有 {len(data)} 行")
            
            await asyncio.sleep(0.1)
            
            # 步骤 6: 准备预测输入
            progress.update(6, "准备预测输入...")
            
            # 取最后lookback_window条数据作为输入
            input_data = data.tail(lookback_window).copy()
            
            # 准备输入特征
            required_columns = ['open', 'high', 'low', 'close']
            if not all(col in input_data.columns for col in required_columns):
                missing_cols = [col for col in required_columns if col not in input_data.columns]
                raise ValueError(f"数据缺少必需的列: {missing_cols}")
            
            # 添加volume列（如果不存在则填充0）
            if 'volume' not in input_data.columns:
                input_data['volume'] = 0.0
            
            features = ['open', 'high', 'low', 'close', 'volume']
            input_features = input_data[features].values.astype(np.float32)
            
            await asyncio.sleep(0.1)
            
            # 步骤 7: 执行预测推理
            progress.update(7, f"执行预测推理 (预测 {predict_steps} 步)...")
            
            # 使用加载的模型进行预测
            if not self.model_loader.is_model_loaded():
                raise ValueError("模型未正确加载")
            
            predictor = self.model_loader.predictor
            
            # 执行预测
            predictions = await self._run_prediction(
                predictor, 
                input_features, 
                predict_steps,
                progress_callback
            )
            
            await asyncio.sleep(0.1)
            
            # 步骤 8: 处理预测结果
            progress.update(8, "处理预测结果...")
            
            # 生成未来时间戳
            future_timestamps = self._generate_future_timestamps(
                input_data, 
                predict_steps
            )
            
            # 格式化预测结果
            prediction_results = []
            for i, (timestamp, pred) in enumerate(zip(future_timestamps, predictions)):
                prediction_results.append({
                    'step': i + 1,
                    'timestamp': timestamp.isoformat() if hasattr(timestamp, 'isoformat') else str(timestamp),
                    'predicted_open': float(pred[0]),
                    'predicted_high': float(pred[1]),
                    'predicted_low': float(pred[2]),
                    'predicted_close': float(pred[3]),
                    'predicted_volume': float(pred[4]) if len(pred) > 4 else 0.0
                })
            
            await asyncio.sleep(0.1)
            
            # 步骤 9: 保存JSON结果
            progress.update(9, "保存JSON结果...")
            
            # 生成预测名称
            if not prediction_name:
                exp_name = model_config.get('exp_name', 'unknown')
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                prediction_name = f"prediction_{exp_name}_{timestamp}"
            
            # 创建预测元数据
            self.prediction_metadata = {
                'prediction_name': prediction_name,
                'config_path': config_path,
                'model_config': model_config,
                'data_config': data_config,
                'prediction_params': {
                    'predict_steps': predict_steps,
                    'data_length': data_length,
                    'lookback_window': lookback_window,
                    'device': device
                },
                'data_info': data_info,
                'input_data_summary': {
                    'total_rows': len(input_data),
                    'first_timestamp': input_data.iloc[0].get('timestamp', 'N/A'),
                    'last_timestamp': input_data.iloc[-1].get('timestamp', 'N/A'),
                    'price_range': {
                        'min_close': float(input_data['close'].min()),
                        'max_close': float(input_data['close'].max()),
                        'last_close': float(input_data['close'].iloc[-1])
                    }
                },
                'prediction_summary': {
                    'total_predictions': len(prediction_results),
                    'first_prediction_timestamp': prediction_results[0]['timestamp'] if prediction_results else None,
                    'last_prediction_timestamp': prediction_results[-1]['timestamp'] if prediction_results else None,
                    'predicted_price_range': {
                        'min_close': min(p['predicted_close'] for p in prediction_results),
                        'max_close': max(p['predicted_close'] for p in prediction_results),
                        'first_close': prediction_results[0]['predicted_close'] if prediction_results else None,
                        'last_close': prediction_results[-1]['predicted_close'] if prediction_results else None
                    }
                },
                'created_time': datetime.now().isoformat(),
                'predictions': prediction_results
            }
            
            # 保存结果
            save_result = await self._save_prediction_results(prediction_name, self.prediction_metadata)
            
            await asyncio.sleep(0.1)
            
            # 步骤 10: 完成
            progress.update(10, "预测任务完成！")
            
            return {
                'success': True,
                'prediction_name': prediction_name,
                'predictions': prediction_results,
                'metadata': self.prediction_metadata,
                'files': save_result,
                'summary': {
                    'model_dir': model_dir,
                    'data_path': data_path,
                    'data_length': data_length,
                    'predict_steps': predict_steps,
                    'device': device,
                    'total_predictions': len(prediction_results)
                }
            }
            
        except Exception as e:
            error_msg = f"预测过程中发生错误: {str(e)}"
            progress.error(error_msg)
            logger.error(error_msg, exc_info=True)
            return {
                'success': False,
                'error': error_msg
            }
    
    async def _run_prediction(
        self, 
        predictor, 
        input_features: np.ndarray, 
        predict_steps: int,
        progress_callback: Optional[Callable] = None
    ) -> List[List[float]]:
        """执行预测"""
        try:
            # 这里需要根据实际的predictor接口进行调整
            # 假设predictor有一个predict方法
            if hasattr(predictor, 'predict'):
                predictions = predictor.predict(input_features, predict_steps)
            else:
                # 如果没有predict方法，尝试其他可能的方法
                raise NotImplementedError("预测器没有实现predict方法")
            
            # 确保返回格式正确
            if isinstance(predictions, torch.Tensor):
                predictions = predictions.cpu().numpy()
            
            if isinstance(predictions, np.ndarray):
                predictions = predictions.tolist()
            
            return predictions
            
        except Exception as e:
            logger.error(f"预测执行失败: {e}")
            raise
    
    def _generate_future_timestamps(
        self, 
        input_data: pd.DataFrame, 
        predict_steps: int
    ) -> List:
        """生成未来时间戳"""
        timestamps = []
        
        # 查找时间戳列
        timestamp_col = None
        for col in ['timestamp', 'time', 'datetime']:
            if col in input_data.columns:
                timestamp_col = col
                break
        
        if timestamp_col:
            try:
                # 计算时间间隔
                last_two_timestamps = pd.to_datetime(input_data[timestamp_col].tail(2))
                time_diff = last_two_timestamps.iloc[1] - last_two_timestamps.iloc[0]
                
                # 生成未来时间戳
                last_timestamp = last_two_timestamps.iloc[1]
                for i in range(1, predict_steps + 1):
                    future_timestamp = last_timestamp + (time_diff * i)
                    timestamps.append(future_timestamp)
                    
            except Exception as e:
                logger.warning(f"生成时间戳失败: {e}")
                # 如果时间戳生成失败，使用步骤编号
                timestamps = [f"step_{i+1}" for i in range(predict_steps)]
        else:
            # 如果没有时间戳列，使用步骤编号
            timestamps = [f"step_{i+1}" for i in range(predict_steps)]
        
        return timestamps
    
    async def _save_prediction_results(
        self, 
        prediction_name: str, 
        metadata: Dict[str, Any]
    ) -> Dict[str, str]:
        """保存预测结果"""
        try:
            # 创建保存目录
            gradio_dir = Path(__file__).parent.parent.parent
            pred_dir = gradio_dir / "data" / "predictions"
            pred_dir.mkdir(parents=True, exist_ok=True)
            
            # 保存JSON文件
            json_file = pred_dir / f"{prediction_name}.json"
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            
            # 保存CSV文件（仅预测结果）
            csv_file = pred_dir / f"{prediction_name}.csv"
            pred_df = pd.DataFrame(metadata['predictions'])
            pred_df.to_csv(csv_file, index=False)
            
            logger.info(f"预测结果已保存: JSON={json_file}, CSV={csv_file}")
            
            return {
                'json_file': str(json_file),
                'csv_file': str(csv_file)
            }
            
        except Exception as e:
            logger.error(f"保存预测结果失败: {e}")
            raise
    
    def get_prediction_results(self) -> Optional[Dict[str, Any]]:
        """获取最近的预测结果"""
        return self.prediction_metadata
    
    def clear_results(self):
        """清理预测结果"""
        self.prediction_results = None
        self.prediction_metadata = None

# 全局增强预测器实例
_global_enhanced_predictor = None

def get_global_enhanced_predictor() -> EnhancedKronosPredictor:
    """获取全局增强预测器实例"""
    global _global_enhanced_predictor
    if _global_enhanced_predictor is None:
        _global_enhanced_predictor = EnhancedKronosPredictor()
    return _global_enhanced_predictor

def clear_global_enhanced_predictor():
    """清理全局增强预测器"""
    global _global_enhanced_predictor
    if _global_enhanced_predictor:
        _global_enhanced_predictor.clear_results()
        _global_enhanced_predictor = None