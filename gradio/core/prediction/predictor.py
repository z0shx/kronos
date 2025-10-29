"""
Kronos Gradio - 预测推理核心模块
支持加载 finetune_csv 训练的模型进行预测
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
from typing import List, Dict, Any, Optional, Callable, Tuple
import torch

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))

# 设置日志
logger = logging.getLogger(__name__)

class PredictionProgress:
    """预测进度管理器"""
    
    def __init__(self, callback: Optional[Callable] = None):
        self.callback = callback
        self.current_step = 0
        self.total_steps = 8
        self.step_descriptions = {
            0: "初始化预测任务",
            1: "检测设备环境",
            2: "加载模型和分词器",
            3: "验证数据文件",
            4: "预处理数据",
            5: "生成未来时间戳",
            6: "执行预测",
            7: "保存预测结果",
            8: "预测任务完成"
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

def detect_device() -> str:
    """检测可用设备"""
    if torch.cuda.is_available():
        device = f"cuda:{torch.cuda.current_device()}"
        logger.info(f"Using CUDA device: {device}")
        return device
    else:
        logger.info("CUDA not available, using CPU")
        return "cpu"

def get_available_models() -> List[Dict[str, Any]]:
    """获取可用的训练模型列表"""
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
                        # 读取配置信息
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
                                import yaml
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
        logger.error(f"Error getting available models: {e}")
        return []

def get_available_data_files() -> List[str]:
    """获取可用的数据文件列表"""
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

def get_existing_predictions() -> List[Dict[str, Any]]:
    """获取已有的预测结果"""
    predictions = []
    try:
        # 检查 gradio/data/predictions 目录
        gradio_dir = Path(__file__).parent.parent.parent
        pred_dir = gradio_dir / "data" / "predictions"
        
        if pred_dir.exists():
            json_files = list(pred_dir.glob("*.json"))
            
            for file in json_files:
                try:
                    with open(file, 'r', encoding='utf-8') as f:
                        pred_data = json.load(f)
                    
                    # 添加文件信息
                    pred_data['file_path'] = str(file)
                    pred_data['file_name'] = file.name
                    pred_data['file_size'] = file.stat().st_size
                    pred_data['created_time'] = datetime.fromtimestamp(file.stat().st_mtime).isoformat()
                    
                    predictions.append(pred_data)
                except Exception as e:
                    logger.warning(f"Failed to read prediction file {file}: {e}")
        
        # 按创建时间排序（最新的在前）
        predictions.sort(key=lambda x: x.get('created_time', ''), reverse=True)
        return predictions
    except Exception as e:
        logger.error(f"Error getting existing predictions: {e}")
        return []

def delete_prediction_files(prediction_name: str) -> bool:
    """删除预测文件"""
    try:
        gradio_dir = Path(__file__).parent.parent.parent
        pred_dir = gradio_dir / "data" / "predictions"
        
        # 删除 JSON 和 CSV 文件
        json_file = pred_dir / f"{prediction_name}.json"
        csv_file = pred_dir / f"{prediction_name}.csv"
        
        deleted = False
        if json_file.exists():
            json_file.unlink()
            deleted = True
        if csv_file.exists():
            csv_file.unlink()
            deleted = True
        
        return deleted
    except Exception as e:
        logger.error(f"Error deleting prediction files: {e}")
        return False

async def predict_with_kronos_model(
    model_path: str,
    data_file: str,
    prediction_name: str = None,
    predict_steps: int = 48,
    progress_callback: Optional[Callable] = None
) -> Dict[str, Any]:
    """使用 Kronos 模型进行预测"""
    progress = PredictionProgress(progress_callback)
    
    try:
        # 步骤 0: 初始化
        progress.update(0, "初始化预测任务...")
        await asyncio.sleep(0.1)
        
        # 步骤 1: 检测设备
        progress.update(1, "检测设备环境...")
        device = detect_device()
        await asyncio.sleep(0.1)
        
        # 步骤 2: 加载模型和分词器
        progress.update(2, "加载模型和分词器...")
        
        # 检查模型路径
        model_dir = Path(model_path)
        tokenizer_path = model_dir / "tokenizer" / "best_model"
        predictor_path = model_dir / "predictor" / "best_model"
        
        if not tokenizer_path.exists():
            raise ValueError(f"分词器模型不存在: {tokenizer_path}")
        if not predictor_path.exists():
            raise ValueError(f"预测器模型不存在: {predictor_path}")
        
        # 导入 Kronos 预测器
        try:
            sys.path.append(str(project_root / "finetune_csv"))
            from finetune_base_model import KronosPredictor
        except ImportError as e:
            raise ImportError(f"无法导入 KronosPredictor: {e}")
        
        # 初始化预测器
        predictor = KronosPredictor(
            tokenizer_path=str(tokenizer_path),
            model_path=str(predictor_path),
            device=device
        )
        await asyncio.sleep(0.1)
        
        # 步骤 3: 验证数据文件
        progress.update(3, "验证数据文件...")
        if not os.path.exists(data_file):
            raise ValueError(f"数据文件不存在: {data_file}")
        
        # 读取数据
        df = pd.read_csv(data_file)
        required_columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"数据文件缺少必要列: {missing_columns}")
        
        if len(df) < 512:  # 最少需要512条历史数据
            raise ValueError(f"数据量不足，需要至少512条记录，当前只有{len(df)}条")
        
        await asyncio.sleep(0.1)
        
        # 步骤 4: 预处理数据
        progress.update(4, "预处理数据...")
        
        # 确保时间戳格式正确
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # 取最后512条数据作为输入
        input_data = df.tail(512).copy()
        
        # 准备输入特征
        features = ['open', 'high', 'low', 'close', 'volume']
        input_features = input_data[features].values.astype(np.float32)
        
        await asyncio.sleep(0.1)
        
        # 步骤 5: 生成未来时间戳
        progress.update(5, "生成未来时间戳...")
        
        # 计算时间间隔
        time_diff = input_data['timestamp'].iloc[-1] - input_data['timestamp'].iloc[-2]
        
        # 生成未来时间戳
        future_timestamps = []
        last_timestamp = input_data['timestamp'].iloc[-1]
        for i in range(1, predict_steps + 1):
            future_timestamp = last_timestamp + (time_diff * i)
            future_timestamps.append(future_timestamp)
        
        await asyncio.sleep(0.1)
        
        # 步骤 6: 执行预测
        progress.update(6, f"执行预测 (预测 {predict_steps} 步)...")
        
        # 使用预测器进行预测
        predictions = predictor.predict(
            input_features,
            predict_steps=predict_steps
        )
        
        await asyncio.sleep(0.1)
        
        # 步骤 7: 保存预测结果
        progress.update(7, "保存预测结果...")
        
        # 生成预测名称
        if not prediction_name:
            data_filename = Path(data_file).stem
            model_name = Path(model_path).name
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            prediction_name = f"{data_filename}_{model_name}_{timestamp}"
        
        # 准备预测结果
        prediction_results = []
        for i, (timestamp, pred) in enumerate(zip(future_timestamps, predictions)):
            prediction_results.append({
                'step': i + 1,
                'timestamp': timestamp.isoformat(),
                'predicted_open': float(pred[0]),
                'predicted_high': float(pred[1]),
                'predicted_low': float(pred[2]),
                'predicted_close': float(pred[3]),
                'predicted_volume': float(pred[4])
            })
        
        # 创建预测元数据
        prediction_metadata = {
            'prediction_name': prediction_name,
            'model_path': model_path,
            'data_file': data_file,
            'predict_steps': predict_steps,
            'device': device,
            'input_data_length': len(input_data),
            'last_timestamp': input_data['timestamp'].iloc[-1].isoformat(),
            'first_prediction_timestamp': future_timestamps[0].isoformat(),
            'last_prediction_timestamp': future_timestamps[-1].isoformat(),
            'created_time': datetime.now().isoformat(),
            'predictions': prediction_results
        }
        
        # 保存到文件
        gradio_dir = Path(__file__).parent.parent.parent
        pred_dir = gradio_dir / "data" / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存 JSON 文件
        json_file = pred_dir / f"{prediction_name}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(prediction_metadata, f, indent=2, ensure_ascii=False)
        
        # 保存 CSV 文件
        csv_file = pred_dir / f"{prediction_name}.csv"
        pred_df = pd.DataFrame(prediction_results)
        pred_df.to_csv(csv_file, index=False)
        
        await asyncio.sleep(0.1)
        
        # 步骤 8: 完成
        progress.update(8, "预测任务完成！")
        
        return {
            'success': True,
            'prediction_name': prediction_name,
            'json_file': str(json_file),
            'csv_file': str(csv_file),
            'predict_steps': predict_steps,
            'predictions': prediction_results,
            'metadata': prediction_metadata
        }
        
    except Exception as e:
        error_msg = f"预测过程中发生错误: {str(e)}"
        progress.error(error_msg)
        logger.error(error_msg)
        raise Exception(error_msg)

# 全局预测器实例管理
_global_predictor = None

def get_global_predictor():
    """获取全局预测器实例"""
    return _global_predictor

def set_global_predictor(predictor):
    """设置全局预测器实例"""
    global _global_predictor
    _global_predictor = predictor

def clear_global_predictor():
    """清除全局预测器实例"""
    global _global_predictor
    if _global_predictor:
        del _global_predictor
        _global_predictor = None
        # 清理GPU内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

class KronosPredictionManager:
    """Kronos 预测管理器"""
    
    def __init__(self):
        self.project_root = project_root
        self.gradio_dir = Path(__file__).parent.parent.parent
        self.data_dir = self.gradio_dir / "data"
        self.predictions_dir = self.data_dir / "predictions"
        
        # 确保目录存在
        self.predictions_dir.mkdir(parents=True, exist_ok=True)
    
    def get_available_models(self) -> List[Dict[str, Any]]:
        """获取可用的模型"""
        return get_available_models()
    
    def get_available_data_files(self) -> List[str]:
        """获取可用的数据文件"""
        return get_available_data_files()
    
    def get_existing_predictions(self) -> List[Dict[str, Any]]:
        """获取已有的预测结果"""
        return get_existing_predictions()
    
    def delete_prediction_files(self, prediction_name: str) -> bool:
        """删除预测文件"""
        return delete_prediction_files(prediction_name)
    
    async def start_prediction(
        self,
        model_path: str,
        data_file: str,
        prediction_name: str = None,
        predict_steps: int = 48,
        progress_callback: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """开始预测"""
        return await predict_with_kronos_model(
            model_path=model_path,
            data_file=data_file,
            prediction_name=prediction_name,
            predict_steps=predict_steps,
            progress_callback=progress_callback
        )