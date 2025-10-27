"""
Kronos Gradio - 预测推理核心模块
基于 main.py 中的 step_2_predict_price 函数实现
"""
import os
import sys
import json
import pandas as pd
import torch
import numpy as np
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
import asyncio
import traceback

# 设置日志
logger = logging.getLogger(__name__)

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent.parent
sys.path.append(str(project_root))

from model.kronos import KronosPredictor
from config.settings import app_settings

class PredictionProgress:
    """预测进度管理器"""
    
    def __init__(self, callback: Optional[Callable] = None):
        self.callback = callback
        self.current_step = 0
        self.total_steps = 10
        self.step_descriptions = {
            0: "初始化预测任务",
            1: "检测GPU设备",
            2: "加载模型和分词器",
            3: "验证模型完整性",
            4: "加载历史数据",
            5: "数据预处理和验证",
            6: "生成未来时间戳",
            7: "执行价格预测",
            8: "处理预测结果",
            9: "保存预测数据",
            10: "预测任务完成"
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
        device_name = torch.cuda.get_device_name(0)
        return f"cuda:0 ({device_name})"
    else:
        return "cpu"

def get_available_models() -> List[str]:
    """获取可用的模型列表"""
    models = []
    try:
        # 检查预训练模型目录
        model_base_dir = os.path.join(os.path.dirname(__file__), "../../../finetune/checkpoints/finetune")
        model_base_dir = os.path.abspath(model_base_dir)
        
        if os.path.exists(model_base_dir):
            # 查找 predictor 和 tokenizer 目录
            predictor_dir = os.path.join(model_base_dir, "predictor", "checkpoints")
            tokenizer_dir = os.path.join(model_base_dir, "tokenizer", "checkpoints")
            
            if os.path.exists(predictor_dir) and os.path.exists(tokenizer_dir):
                # 检查是否有 best_model 目录
                predictor_model = os.path.join(predictor_dir, "best_model")
                tokenizer_model = os.path.join(tokenizer_dir, "best_model")
                
                if os.path.exists(predictor_model) and os.path.exists(tokenizer_model):
                    models.append(f"finetune/best_model")
                    logger.info(f"Found model: finetune/best_model")
                
                # 检查其他可能的模型目录
                for item in os.listdir(predictor_dir):
                    item_path = os.path.join(predictor_dir, item)
                    tokenizer_path = os.path.join(tokenizer_dir, item)
                    if (os.path.isdir(item_path) and os.path.exists(tokenizer_path) 
                        and item != "best_model"):
                        models.append(f"finetune/{item}")
                        logger.info(f"Found model: finetune/{item}")
        
        if not models:
            logger.warning("No models found in finetune directory")
            
    except Exception as e:
        logger.error(f"Error getting available models: {e}")
    
    return models

def get_available_data_files() -> List[str]:
    """获取可用的数据文件列表"""
    data_files = []
    try:
        # 检查多个数据目录
        data_dirs = [
            os.path.join(os.path.dirname(__file__), "../../../data"),
            os.path.join(os.path.dirname(__file__), "../../../data/processed_datasets")
        ]
        
        for data_dir in data_dirs:
            data_dir = os.path.abspath(data_dir)
            if os.path.exists(data_dir):
                for file in os.listdir(data_dir):
                    if file.endswith('.csv'):
                        file_path = os.path.join(data_dir, file)
                        # 使用相对路径显示
                        if "processed_datasets" in data_dir:
                            display_name = f"processed_datasets/{file}"
                        else:
                            display_name = file
                        data_files.append(file_path)
                        logger.info(f"Found data file: {display_name}")
        
        if not data_files:
            logger.warning("No data files found")
            
    except Exception as e:
        logger.error(f"Error getting available data files: {e}")
    
    return data_files

def get_existing_predictions() -> List[Dict[str, Any]]:
    """获取已有的预测结果列表"""
    try:
        predictions_dir = project_root / "data" / "predictions"
        predictions = []
        
        if predictions_dir.exists():
            json_files = list(predictions_dir.glob("*.json"))
            for json_file in json_files:
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    metadata = data.get('metadata', {})
                    predictions.append({
                        'filename': json_file.name,
                        'filepath': str(json_file),
                        'symbol': metadata.get('symbol', 'Unknown'),
                        'timeframe': metadata.get('timeframe', 'Unknown'),
                        'predict_window': metadata.get('predict_window', 0),
                        'created_time': metadata.get('timestamp', 'Unknown'),
                        'prediction_count': len(data.get('predictions', []))
                    })
                except Exception as e:
                    print(f"读取预测文件 {json_file} 失败: {e}")
                    continue
        
        # 按创建时间排序（最新的在前）
        predictions.sort(key=lambda x: x.get('created_time', ''), reverse=True)
        return predictions
    except Exception as e:
        print(f"获取预测列表失败: {e}")
        return []

def delete_prediction(prediction_file: str) -> bool:
    """删除预测文件"""
    try:
        if not os.path.exists(prediction_file):
            return False
        
        # 删除 JSON 文件
        os.remove(prediction_file)
        
        # 删除对应的 CSV 文件（如果存在）
        csv_file = prediction_file.replace('.json', '.csv')
        if os.path.exists(csv_file):
            os.remove(csv_file)
        
        return True
    except Exception as e:
        print(f"删除预测文件失败: {e}")
        return False

async def predict_with_kronos_model(
    model_name: str,
    data_file: str,
    timeframe: str = "1m",
    lookback_window: int = 512,
    predict_window: int = 10,
    update_data: bool = False,
    progress_callback: Optional[Callable] = None
) -> Dict[str, Any]:
    """
    使用 Kronos 模型进行价格预测
    基于 main.py 中的 step_2_predict_price 函数实现
    """
    progress = PredictionProgress(progress_callback)
    
    try:
        # 步骤 0: 初始化
        progress.update(0, "初始化预测任务...")
        await asyncio.sleep(0.1)  # 让界面有时间更新
        
        # 验证输入参数
        if not model_name:
            raise ValueError("模型名称不能为空")
        
        # 如果是相对路径，转换为绝对路径
        if not os.path.isabs(model_name):
            if model_name.startswith("finetune/"):
                model_base_dir = os.path.join(os.path.dirname(__file__), "../../../finetune/checkpoints/finetune")
                model_base_dir = os.path.abspath(model_base_dir)
                model_subpath = model_name.replace("finetune/", "")
                model_name = os.path.join(model_base_dir, "predictor", "checkpoints", model_subpath)
        
        if not os.path.exists(model_name):
            raise ValueError(f"模型路径无效: {model_name}")
        
        if not data_file or not os.path.exists(data_file):
            raise ValueError(f"数据文件路径无效: {data_file}")
        
        # 步骤 1: 检测设备
        progress.update(1, "检测GPU设备...")
        device = detect_device()
        await asyncio.sleep(0.1)
        
        # 步骤 2: 加载模型和分词器
        progress.update(2, "加载Kronos模型和分词器...")
        
        # 构建分词器路径
        model_path = Path(model_name)
        
        # 如果模型路径包含 predictor/checkpoints，则构建对应的 tokenizer 路径
        if "predictor/checkpoints" in str(model_path):
            # 从 predictor/checkpoints/xxx 转换为 tokenizer/checkpoints/xxx
            model_parts = model_path.parts
            predictor_idx = None
            for i, part in enumerate(model_parts):
                if part == "predictor":
                    predictor_idx = i
                    break
            
            if predictor_idx is not None:
                tokenizer_parts = list(model_parts)
                tokenizer_parts[predictor_idx] = "tokenizer"
                tokenizer_path = Path(*tokenizer_parts)
            else:
                raise ValueError("无法构建分词器路径")
        else:
            # 备用方案
            model_base_dir = model_path.parent.parent.parent
            tokenizer_path = model_base_dir / "tokenizer" / "checkpoints" / model_path.name
        
        if not tokenizer_path.exists():
            raise ValueError(f"找不到分词器路径: {tokenizer_path}")
        
        # 加载模型和分词器
        from model import Kronos, KronosTokenizer
        
        try:
            # 加载分词器
            tokenizer = KronosTokenizer.from_pretrained(str(tokenizer_path))
            # 加载模型
            model = Kronos.from_pretrained(model_name)
        except Exception as e:
            raise ValueError(f"加载模型或分词器失败: {str(e)}")
        
        # 初始化预测器
        device_name = device.split('(')[0].strip()  # 提取设备名称
        predictor = KronosPredictor(
            model=model,
            tokenizer=tokenizer,
            device=device_name,
            max_context=lookback_window
        )
        await asyncio.sleep(0.2)
        
        # 步骤 3: 验证模型
        progress.update(3, "验证模型完整性...")
        # 这里可以添加模型验证逻辑
        await asyncio.sleep(0.1)
        
        # 步骤 4: 加载历史数据
        progress.update(4, "加载历史数据...")
        
        # 提取交易对符号 (支持新格式 ETH_USDT_timestamp.csv)
        filename = os.path.basename(data_file)
        if '_' in filename and filename.endswith('.csv'):
            # 新格式: ETH_USDT_timestamp.csv -> ETH-USDT
            parts = filename.replace('.csv', '').split('_')
            if len(parts) >= 3:  # ETH_USDT_timestamp
                symbol = f"{parts[0]}-{parts[1]}"
            else:
                symbol = filename.replace('.csv', '')
        else:
            # 旧格式兼容
            symbol = filename.replace('_1m.csv', '').replace('.csv', '')
        
        # 读取数据
        df = pd.read_csv(data_file)
        
        # 验证数据格式
        required_columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"数据文件缺少必要列: {missing_columns}")
        
        await asyncio.sleep(0.1)
        
        # 步骤 5: 数据预处理
        progress.update(5, "数据预处理和验证...")
        
        # 确保有足够的历史数据
        if len(df) < lookback_window:
            raise ValueError(f"历史数据不足，需要至少 {lookback_window} 条记录，当前只有 {len(df)} 条")
        
        # 获取最新的历史数据
        recent_data = df.tail(lookback_window).copy()
        
        # 数据预处理
        recent_data['timestamp'] = pd.to_datetime(recent_data['timestamp'])
        recent_data = recent_data.sort_values('timestamp')
        
        await asyncio.sleep(0.1)
        
        # 步骤 6: 生成未来时间戳
        progress.update(6, "生成未来时间戳...")
        
        # 计算时间间隔
        time_intervals = {
            '1m': timedelta(minutes=1),
            '5m': timedelta(minutes=5),
            '15m': timedelta(minutes=15),
            '1h': timedelta(hours=1),
            '4h': timedelta(hours=4),
            '1d': timedelta(days=1)
        }
        
        interval = time_intervals.get(timeframe, timedelta(minutes=1))
        last_timestamp = recent_data['timestamp'].iloc[-1]
        
        future_timestamps = []
        for i in range(1, predict_window + 1):
            future_timestamp = last_timestamp + (interval * i)
            future_timestamps.append(future_timestamp)
        
        await asyncio.sleep(0.1)
        
        # 步骤 7: 执行预测
        progress.update(7, f"执行价格预测 (预测 {predict_window} 个时间步)...")
        
        # 准备时间戳数据
        x_timestamp = recent_data['timestamp']
        
        # 准备输入数据
        input_df = recent_data[['open', 'high', 'low', 'close', 'volume']].copy()
        if 'amount' not in recent_data.columns:
            input_df['amount'] = input_df['volume'] * input_df[['open', 'high', 'low', 'close']].mean(axis=1)
        else:
            input_df['amount'] = recent_data['amount']
        
        # 执行预测
        predictions = predictor.predict(
            df=input_df,
            x_timestamp=x_timestamp,
            y_timestamp=pd.Series(future_timestamps),
            pred_len=predict_window
        )
        
        await asyncio.sleep(0.2)
        
        # 步骤 8: 处理预测结果
        progress.update(8, "处理预测结果...")
        
        # 格式化预测结果 - predictions 是一个 DataFrame
        prediction_results = []
        for i in range(len(predictions)):
            row = predictions.iloc[i]
            prediction_results.append({
                'timestamp': future_timestamps[i].isoformat(),
                'open': float(row['open']),
                'high': float(row['high']),
                'low': float(row['low']),
                'close': float(row['close']),
                'volume': float(row['volume']),
                'amount': float(row['amount'])
            })
        
        await asyncio.sleep(0.1)
        
        # 步骤 9: 保存预测数据
        progress.update(9, "保存预测数据...")
        
        # 创建预测目录
        predictions_dir = project_root / "data" / "predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)
        
        # 生成文件名
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename_base = f"{symbol}_{timeframe}_pred_{timestamp_str}"
        
        # 准备保存的数据
        save_data = {
            'metadata': {
                'symbol': symbol,
                'timeframe': timeframe,
                'lookback_window': lookback_window,
                'predict_window': predict_window,
                'model_path': model_name,
                'tokenizer_path': str(tokenizer_path),
                'device': device,
                'timestamp': datetime.now().isoformat(),
                'prediction_start': future_timestamps[0].isoformat(),
                'prediction_end': future_timestamps[-1].isoformat(),
                'data_file': data_file
            },
            'predictions': prediction_results,
            'timestamps': [ts.isoformat() for ts in future_timestamps]
        }
        
        # 保存 JSON 文件
        json_file = predictions_dir / f"{filename_base}.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
        
        # 保存 CSV 文件
        csv_file = predictions_dir / f"{filename_base}.csv"
        pred_df = pd.DataFrame(prediction_results)
        pred_df.to_csv(csv_file, index=False)
        
        await asyncio.sleep(0.1)
        
        # 步骤 10: 完成
        progress.update(10, f"预测完成！已保存到 {json_file.name}")
        
        return save_data
        
    except Exception as e:
        error_msg = f"预测过程中发生错误: {str(e)}"
        progress.error(error_msg)
        
        # 记录详细错误信息
        print(f"预测错误详情: {traceback.format_exc()}")
        
        raise Exception(error_msg)

# 全局预测器实例（用于复用）
_global_predictor = None

def get_global_predictor():
    """获取全局预测器实例"""
    return _global_predictor

def set_global_predictor(predictor):
    """设置全局预测器实例"""
    global _global_predictor
    _global_predictor = predictor