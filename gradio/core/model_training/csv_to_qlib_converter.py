"""
CSV 到 Qlib 数据格式转换器
支持标准金融数据字段的转换，确保与 Kronos 微调流程兼容
"""
import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class CSVToQlibConverter:
    """
    CSV 数据到 Qlib 格式转换器
    支持标准金融数据字段：date, symbol, open, high, low, close, volume
    """
    
    def __init__(self, output_dir: str = None):
        """
        初始化转换器
        
        Args:
            output_dir: 输出目录，默认为 ../data/qlib_processed
        """
        if output_dir is None:
            # 默认使用 gradio/data/qlib_processed 目录
            gradio_dir = Path(__file__).parent.parent.parent
            self.output_dir = str(gradio_dir / "data" / "qlib_processed")
        else:
            self.output_dir = output_dir
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        
        # 标准字段映射
        self.field_mapping = {
            'date': ['date', 'datetime', 'timestamp', 'time', 'timestamps'],
            'symbol': ['symbol', 'instrument', 'ticker', 'code'],
            'open': ['open', 'Open', 'OPEN'],
            'high': ['high', 'High', 'HIGH'],
            'low': ['low', 'Low', 'LOW'],
            'close': ['close', 'Close', 'CLOSE'],
            'volume': ['volume', 'Volume', 'VOLUME', 'vol', 'Vol']
        }
        
        # Qlib 标准特征列表
        self.qlib_features = ['open', 'close', 'high', 'low', 'volume', 'vwap', 'amount']
    
    def detect_csv_format(self, csv_path: str) -> Dict[str, Any]:
        """
        检测 CSV 文件格式和字段映射
        
        Args:
            csv_path: CSV 文件路径
            
        Returns:
            包含格式信息的字典
        """
        try:
            # 读取前几行来检测格式
            df_sample = pd.read_csv(csv_path, nrows=5)
            columns = df_sample.columns.tolist()
            
            # 检测字段映射
            detected_fields = {}
            for standard_field, possible_names in self.field_mapping.items():
                for col in columns:
                    if col.lower() in [name.lower() for name in possible_names]:
                        detected_fields[standard_field] = col
                        break
            
            # 检测数据类型和范围
            df_full = pd.read_csv(csv_path)
            
            format_info = {
                'total_rows': len(df_full),
                'columns': columns,
                'detected_fields': detected_fields,
                'missing_fields': [],
                'data_preview': df_sample.to_dict('records'),
                'date_range': None,
                'symbols': []
            }
            
            # 检查必需字段
            required_fields = ['date', 'open', 'high', 'low', 'close', 'volume']
            for field in required_fields:
                if field not in detected_fields:
                    format_info['missing_fields'].append(field)
            
            # 检测日期范围
            if 'date' in detected_fields:
                date_col = detected_fields['date']
                try:
                    df_full[date_col] = pd.to_datetime(df_full[date_col])
                    format_info['date_range'] = {
                        'start': df_full[date_col].min().strftime('%Y-%m-%d'),
                        'end': df_full[date_col].max().strftime('%Y-%m-%d')
                    }
                except:
                    logger.warning(f"无法解析日期列: {date_col}")
            
            # 检测股票代码
            if 'symbol' in detected_fields:
                symbol_col = detected_fields['symbol']
                unique_symbols = df_full[symbol_col].unique().tolist()
                format_info['symbols'] = unique_symbols[:10]  # 最多显示10个
            else:
                # 如果没有symbol列，从文件名推断
                filename = Path(csv_path).stem
                format_info['symbols'] = [filename]
            
            return format_info
            
        except Exception as e:
            logger.error(f"检测 CSV 格式失败: {e}")
            return {
                'error': str(e),
                'total_rows': 0,
                'columns': [],
                'detected_fields': {},
                'missing_fields': ['date', 'open', 'high', 'low', 'close', 'volume']
            }
    
    def convert_csv_to_qlib(
        self, 
        csv_path: str, 
        symbol_override: str = None,
        progress_callback=None
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        将 CSV 数据转换为 Qlib 格式
        
        Args:
            csv_path: CSV 文件路径
            symbol_override: 覆盖的股票代码
            progress_callback: 进度回调函数
            
        Returns:
            (成功标志, 消息, 转换结果)
        """
        try:
            if progress_callback:
                progress_callback(0.1, "正在读取 CSV 文件...")
            
            # 检测格式
            format_info = self.detect_csv_format(csv_path)
            if 'error' in format_info:
                return False, f"CSV 格式检测失败: {format_info['error']}", {}
            
            if format_info['missing_fields']:
                missing = ', '.join(format_info['missing_fields'])
                return False, f"CSV 文件缺少必需字段: {missing}", {}
            
            if progress_callback:
                progress_callback(0.2, "正在加载数据...")
            
            # 读取完整数据
            df = pd.read_csv(csv_path)
            detected_fields = format_info['detected_fields']
            
            if progress_callback:
                progress_callback(0.3, "正在标准化字段名...")
            
            # 标准化列名
            column_mapping = {}
            for standard_field, csv_column in detected_fields.items():
                column_mapping[csv_column] = standard_field
            
            df = df.rename(columns=column_mapping)
            
            if progress_callback:
                progress_callback(0.4, "正在处理日期时间...")
            
            # 处理日期时间
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')
            df = df.sort_index()
            
            if progress_callback:
                progress_callback(0.5, "正在计算衍生指标...")
            
            # 计算衍生指标
            # 计算 amount (成交额)
            if 'amount' not in df.columns:
                df['amount'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4 * df['volume']
            
            # 计算 vwap (成交量加权平均价)
            if 'vwap' not in df.columns:
                df['vwap'] = df['amount'] / df['volume']
                # 处理除零情况
                df['vwap'] = df['vwap'].fillna((df['open'] + df['high'] + df['low'] + df['close']) / 4)
            
            if progress_callback:
                progress_callback(0.6, "正在清理数据...")
            
            # 数据清理
            # 移除 NaN 值
            df = df.dropna()
            
            # 确保数值类型
            numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'amount', 'vwap']
            for col in numeric_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # 再次移除可能产生的 NaN
            df = df.dropna()
            
            if progress_callback:
                progress_callback(0.7, "正在组织数据结构...")
            
            # 按股票代码组织数据
            if 'symbol' in df.columns:
                # 多股票数据
                symbols = df['symbol'].unique()
                data_dict = {}
                for symbol in symbols:
                    symbol_data = df[df['symbol'] == symbol].drop('symbol', axis=1)
                    # 只保留 Qlib 标准特征
                    available_features = [col for col in self.qlib_features if col in symbol_data.columns]
                    data_dict[symbol] = symbol_data[available_features]
            else:
                # 单股票数据
                symbol = symbol_override or Path(csv_path).stem
                available_features = [col for col in self.qlib_features if col in df.columns]
                data_dict = {symbol: df[available_features]}
            
            if progress_callback:
                progress_callback(0.8, "正在保存转换结果...")
            
            # 保存为 pickle 格式，使用时间戳命名
            timestamp_seconds = int(datetime.now().timestamp())
            
            # 如果是单个交易对，使用交易对名称
            if len(data_dict) == 1:
                symbol = list(data_dict.keys())[0]
                filename = f"{symbol.replace('-', '_')}_{timestamp_seconds}.pkl"
            else:
                filename = f"multi_symbols_{timestamp_seconds}.pkl"
            
            output_path = Path(self.output_dir) / filename
            with open(output_path, 'wb') as f:
                pickle.dump(data_dict, f)
            
            if progress_callback:
                progress_callback(0.9, "正在生成统计信息...")
            
            # 生成统计信息
            stats = {
                'total_symbols': len(data_dict),
                'symbols': list(data_dict.keys()),
                'date_range': {
                    'start': min(data.index.min() for data in data_dict.values()).strftime('%Y-%m-%d'),
                    'end': max(data.index.max() for data in data_dict.values()).strftime('%Y-%m-%d')
                },
                'total_records': sum(len(data) for data in data_dict.values()),
                'features': available_features,
                'output_path': str(output_path)
            }
            
            if progress_callback:
                progress_callback(1.0, "转换完成！")
            
            return True, "CSV 数据转换为 Qlib 格式成功", stats
            
        except Exception as e:
            error_msg = f"CSV 转换失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, {}
    
    def validate_qlib_data(self, data_path: str) -> Tuple[bool, str, Dict[str, Any]]:
        """
        验证转换后的 Qlib 数据
        
        Args:
            data_path: 数据文件路径
            
        Returns:
            (验证结果, 消息, 验证统计)
        """
        try:
            with open(data_path, 'rb') as f:
                data_dict = pickle.load(f)
            
            validation_stats = {
                'symbols': list(data_dict.keys()),
                'symbol_stats': {}
            }
            
            for symbol, data in data_dict.items():
                symbol_stats = {
                    'records': len(data),
                    'features': list(data.columns),
                    'date_range': {
                        'start': data.index.min().strftime('%Y-%m-%d %H:%M:%S'),
                        'end': data.index.max().strftime('%Y-%m-%d %H:%M:%S')
                    },
                    'missing_values': data.isnull().sum().to_dict(),
                    'data_preview': data.head(3).to_dict('records')
                }
                validation_stats['symbol_stats'][symbol] = symbol_stats
            
            return True, "数据验证通过", validation_stats
            
        except Exception as e:
            error_msg = f"数据验证失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, {}
    
    def get_sample_csv_format(self) -> str:
        """
        返回标准 CSV 格式示例
        """
        return """
标准 CSV 格式示例：

方式1 - 单股票数据：
date,open,high,low,close,volume
2024-01-01 00:00:00,100.0,105.0,99.0,103.0,1000000
2024-01-01 01:00:00,103.0,106.0,102.0,105.0,1200000

方式2 - 多股票数据：
date,symbol,open,high,low,close,volume
2024-01-01 00:00:00,AAPL,100.0,105.0,99.0,103.0,1000000
2024-01-01 00:00:00,MSFT,200.0,205.0,199.0,203.0,800000

必需字段：
- date: 日期时间 (支持多种格式)
- open: 开盘价
- high: 最高价  
- low: 最低价
- close: 收盘价
- volume: 成交量

可选字段：
- symbol: 股票代码 (多股票时必需)
- amount: 成交额 (自动计算)
- vwap: 成交量加权平均价 (自动计算)
"""