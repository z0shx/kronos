"""
数据文件处理器 - 用于Gradio预测推理
支持自动指定和手动选择数据文件，以及数据长度选择功能
"""
import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class DataFileHandler:
    """数据文件处理器"""
    
    def __init__(self):
        self.data_dir = Path("/home/zshx/code/Kronos/data/raw")
        self.loaded_data = None
        self.data_info = None
    
    def get_available_data_files(self) -> List[Dict[str, Any]]:
        """获取可用的数据文件列表"""
        data_files = []
        
        if not self.data_dir.exists():
            logger.warning(f"数据目录不存在: {self.data_dir}")
            return data_files
        
        # 支持的文件格式
        supported_extensions = ['.csv', '.feather', '.parquet']
        
        for file_path in self.data_dir.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                try:
                    # 获取文件基本信息
                    file_stat = file_path.stat()
                    file_size = file_stat.st_size
                    modified_time = datetime.fromtimestamp(file_stat.st_mtime)
                    
                    # 尝试读取文件头部获取数据信息
                    data_info = self._get_file_data_info(str(file_path))
                    
                    data_files.append({
                        'name': file_path.name,
                        'path': str(file_path),
                        'size': file_size,
                        'size_mb': round(file_size / (1024 * 1024), 2),
                        'modified_time': modified_time.strftime('%Y-%m-%d %H:%M:%S'),
                        'extension': file_path.suffix.lower(),
                        'data_info': data_info
                    })
                    
                except Exception as e:
                    logger.warning(f"跳过无效数据文件 {file_path}: {e}")
                    continue
        
        # 按修改时间排序，最新的在前
        data_files.sort(key=lambda x: x['modified_time'], reverse=True)
        
        return data_files
    
    def _get_file_data_info(self, file_path: str) -> Dict[str, Any]:
        """获取文件数据信息"""
        try:
            # 根据文件扩展名选择读取方法
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path, nrows=5)  # 只读取前5行
            elif file_path.endswith('.feather'):
                df = pd.read_feather(file_path)
                df = df.head(5)  # 只取前5行
            elif file_path.endswith('.parquet'):
                df = pd.read_parquet(file_path)
                df = df.head(5)  # 只取前5行
            else:
                return {'error': '不支持的文件格式'}
            
            # 检查必需的列
            required_columns = ['open', 'high', 'low', 'close']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            # 获取完整文件的行数（重新读取）
            if file_path.endswith('.csv'):
                total_rows = sum(1 for _ in open(file_path)) - 1  # 减去标题行
            else:
                # 对于feather和parquet，需要完整读取来获取行数
                if file_path.endswith('.feather'):
                    full_df = pd.read_feather(file_path)
                else:
                    full_df = pd.read_parquet(file_path)
                total_rows = len(full_df)
            
            # 估算数据时间跨度（假设1分钟颗粒度）
            estimated_days = total_rows / (24 * 60)  # 1440分钟/天
            
            return {
                'total_rows': total_rows,
                'columns': list(df.columns),
                'required_columns_present': len(missing_columns) == 0,
                'missing_columns': missing_columns,
                'estimated_days': round(estimated_days, 2),
                'sample_data': df.head(3).to_dict('records') if len(df) > 0 else []
            }
            
        except Exception as e:
            return {'error': f'读取文件失败: {str(e)}'}
    
    def load_data_file(self, file_path: str, max_length: Optional[int] = None) -> Dict[str, Any]:
        """加载数据文件"""
        try:
            if not os.path.exists(file_path):
                return {
                    'success': False,
                    'error': f'数据文件不存在: {file_path}'
                }
            
            logger.info(f"加载数据文件: {file_path}")
            
            # 根据文件扩展名选择读取方法
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            elif file_path.endswith('.feather'):
                df = pd.read_feather(file_path)
            elif file_path.endswith('.parquet'):
                df = pd.read_parquet(file_path)
            else:
                return {
                    'success': False,
                    'error': f'不支持的文件格式: {file_path}'
                }
            
            # 验证必需的列
            required_columns = ['open', 'high', 'low', 'close']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                return {
                    'success': False,
                    'error': f'数据文件缺少必需的列: {missing_columns}'
                }
            
            # 数据预处理
            df = self._preprocess_data(df)
            
            # 如果指定了最大长度，截取最后的数据
            if max_length and len(df) > max_length:
                df = df.tail(max_length).reset_index(drop=True)
                logger.info(f"数据已截取到最后 {max_length} 行")
            
            # 保存加载的数据
            self.loaded_data = df
            self.data_info = {
                'file_path': file_path,
                'total_rows': len(df),
                'columns': list(df.columns),
                'date_range': self._get_date_range(df),
                'data_quality': self._check_data_quality(df)
            }
            
            logger.info(f"数据加载成功: {len(df)} 行数据")
            
            return {
                'success': True,
                'message': f'数据加载成功: {len(df)} 行数据',
                'data_info': self.data_info,
                'data_preview': df.head(5).to_dict('records')
            }
            
        except Exception as e:
            logger.error(f"加载数据文件失败: {e}")
            return {
                'success': False,
                'error': f'加载数据文件失败: {str(e)}'
            }
    
    def _preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """数据预处理"""
        # 确保数值列为float类型
        numeric_columns = ['open', 'high', 'low', 'close', 'volume'] if 'volume' in df.columns else ['open', 'high', 'low', 'close']
        
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 处理时间戳列（如果存在）
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        elif 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'], errors='coerce')
        
        # 删除包含NaN的行
        df = df.dropna()
        
        # 重置索引
        df = df.reset_index(drop=True)
        
        return df
    
    def _get_date_range(self, df: pd.DataFrame) -> Dict[str, Any]:
        """获取数据的时间范围"""
        date_info = {'has_timestamp': False}
        
        # 查找时间戳列
        timestamp_col = None
        for col in ['timestamp', 'time', 'datetime']:
            if col in df.columns:
                timestamp_col = col
                break
        
        if timestamp_col:
            try:
                timestamps = pd.to_datetime(df[timestamp_col])
                date_info.update({
                    'has_timestamp': True,
                    'start_time': timestamps.min().strftime('%Y-%m-%d %H:%M:%S'),
                    'end_time': timestamps.max().strftime('%Y-%m-%d %H:%M:%S'),
                    'time_span_days': (timestamps.max() - timestamps.min()).days
                })
            except Exception as e:
                logger.warning(f"处理时间戳列失败: {e}")
        
        return date_info
    
    def _check_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """检查数据质量"""
        quality_info = {
            'total_rows': len(df),
            'missing_values': df.isnull().sum().to_dict(),
            'duplicate_rows': df.duplicated().sum(),
            'price_anomalies': 0
        }
        
        # 检查价格异常（high < low, close < 0等）
        try:
            if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
                anomalies = 0
                anomalies += (df['high'] < df['low']).sum()  # high < low
                anomalies += (df['close'] <= 0).sum()  # 负价格或零价格
                anomalies += (df['open'] <= 0).sum()
                quality_info['price_anomalies'] = anomalies
        except Exception as e:
            logger.warning(f"检查价格异常失败: {e}")
        
        return quality_info
    
    def get_data_length_options(self, total_rows: int) -> List[Dict[str, Any]]:
        """获取数据长度选择选项"""
        # 基于1分钟颗粒度计算
        options = []
        
        # 预定义的时间长度选项
        time_options = [
            {'name': '1天', 'minutes': 24 * 60, 'rows': 24 * 60},
            {'name': '3天', 'minutes': 3 * 24 * 60, 'rows': 3 * 24 * 60},
            {'name': '1周', 'minutes': 7 * 24 * 60, 'rows': 7 * 24 * 60},
            {'name': '2周', 'minutes': 14 * 24 * 60, 'rows': 14 * 24 * 60},
            {'name': '1个月', 'minutes': 30 * 24 * 60, 'rows': 30 * 24 * 60},
            {'name': '3个月', 'minutes': 90 * 24 * 60, 'rows': 90 * 24 * 60},
        ]
        
        for option in time_options:
            if option['rows'] <= total_rows:
                options.append({
                    'name': option['name'],
                    'rows': option['rows'],
                    'available': True,
                    'description': f"{option['name']} ({option['rows']} 数据点)"
                })
            else:
                options.append({
                    'name': option['name'],
                    'rows': option['rows'],
                    'available': False,
                    'description': f"{option['name']} (需要 {option['rows']} 数据点，当前只有 {total_rows})"
                })
        
        # 添加全部数据选项
        options.append({
            'name': '全部数据',
            'rows': total_rows,
            'available': True,
            'description': f"全部数据 ({total_rows} 数据点)"
        })
        
        return options
    
    def get_default_data_length(self, total_rows: int) -> int:
        """获取默认数据长度（最少3天数据）"""
        min_length = 3 * 24 * 60  # 3天 = 4320个数据点
        
        if total_rows >= min_length:
            return min_length
        else:
            # 如果数据不足3天，返回全部数据
            return total_rows
    
    def is_data_loaded(self) -> bool:
        """检查数据是否已加载"""
        return self.loaded_data is not None
    
    def get_loaded_data_info(self) -> Dict[str, Any]:
        """获取已加载数据的信息"""
        if not self.is_data_loaded():
            return {'loaded': False, 'error': '数据未加载'}
        
        return {
            'loaded': True,
            'data_info': self.data_info,
            'data_shape': self.loaded_data.shape,
            'columns': list(self.loaded_data.columns)
        }
    
    def get_data_for_prediction(self, length: Optional[int] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """获取用于预测的数据"""
        if not self.is_data_loaded():
            raise ValueError("数据未加载")
        
        data = self.loaded_data.copy()
        
        # 如果指定了长度，截取最后的数据
        if length and len(data) > length:
            data = data.tail(length).reset_index(drop=True)
        
        # 准备数据信息
        data_info = {
            'total_rows': len(data),
            'columns': list(data.columns),
            'date_range': self._get_date_range(data),
            'data_quality': self._check_data_quality(data)
        }
        
        return data, data_info
    
    def clear_data(self):
        """清理已加载的数据"""
        self.loaded_data = None
        self.data_info = None
        logger.info("数据已清理")

# 全局数据处理器实例
_global_data_handler = None

def get_global_data_handler() -> DataFileHandler:
    """获取全局数据处理器实例"""
    global _global_data_handler
    if _global_data_handler is None:
        _global_data_handler = DataFileHandler()
    return _global_data_handler

def clear_global_data_handler():
    """清理全局数据处理器"""
    global _global_data_handler
    if _global_data_handler:
        _global_data_handler.clear_data()
        _global_data_handler = None