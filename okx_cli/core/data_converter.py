"""
数据格式转换模块

提供 OKX API 数据到 Kronos 模型格式的转换功能。
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import pandas as pd
import numpy as np

from .config import get_config
from okx_cli.utils.logger import setup_logger
from okx_cli.utils.helpers import (
    safe_float_convert,
    clean_dataframe,
    ensure_directory,
    format_file_size,
    timestamp_to_datetime,
    datetime_to_timestamp,
    validate_trading_pair,
    validate_timeframe
)


class DataConverter:
    """数据格式转换器"""
    
    def __init__(self):
        """初始化数据转换器"""
        self.config = get_config()
        self.logger = setup_logger("data_converter")
        
        # 数据配置
        self.data_config = self.config.get_data_config()
        self.format_config = self.data_config.get("format", {})
        
        # 列名配置
        self.timestamp_column = self.format_config.get("timestamp_column", "timestamp")
        self.ohlcv_columns = self.format_config.get("ohlcv_columns", ["open", "high", "low", "close", "volume"])
        self.float_precision = self.format_config.get("float_precision", "float32")
    
    def okx_to_kronos_format(self, df: pd.DataFrame, trading_pair: str, timeframe: str) -> pd.DataFrame:
        """
        将 OKX 格式数据转换为 Kronos 格式
        
        Args:
            df: OKX 格式的 DataFrame
            trading_pair: 交易对
            timeframe: 时间周期
        
        Returns:
            Kronos 格式的 DataFrame
        """
        if df.empty:
            self.logger.warning("输入数据为空")
            return pd.DataFrame()
        
        try:
            # 复制数据避免修改原始数据
            kronos_df = df.copy()
            
            # 确保必要的列存在
            required_columns = [self.timestamp_column] + self.ohlcv_columns
            missing_columns = [col for col in required_columns if col not in kronos_df.columns]
            
            if missing_columns:
                raise ValueError(f"缺少必要的列: {missing_columns}")
            
            # 数据清理
            kronos_df = clean_dataframe(kronos_df)
            
            # 时间戳处理
            if not pd.api.types.is_datetime64_any_dtype(kronos_df[self.timestamp_column]):
                kronos_df[self.timestamp_column] = pd.to_datetime(kronos_df[self.timestamp_column], utc=True)
            
            # 确保时间戳为 UTC
            if kronos_df[self.timestamp_column].dt.tz is None:
                kronos_df[self.timestamp_column] = kronos_df[self.timestamp_column].dt.tz_localize('UTC')
            elif kronos_df[self.timestamp_column].dt.tz != timezone.utc:
                kronos_df[self.timestamp_column] = kronos_df[self.timestamp_column].dt.tz_convert('UTC')
            
            # 数值类型转换
            for col in self.ohlcv_columns:
                if col in kronos_df.columns:
                    kronos_df[col] = kronos_df[col].apply(safe_float_convert)
            
            # 添加元数据列
            kronos_df['trading_pair'] = trading_pair
            kronos_df['timeframe'] = timeframe
            
            # 计算技术指标 (可选)
            kronos_df = self._add_technical_indicators(kronos_df)
            
            # 按时间排序
            kronos_df = kronos_df.sort_values(self.timestamp_column).reset_index(drop=True)
            
            # 验证数据质量
            self._validate_data_quality(kronos_df)
            
            self.logger.info(f"成功转换 {len(kronos_df)} 条数据到 Kronos 格式")
            return kronos_df
            
        except Exception as e:
            self.logger.error(f"数据格式转换失败: {e}")
            raise
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        添加技术指标
        
        Args:
            df: 输入 DataFrame
        
        Returns:
            添加技术指标后的 DataFrame
        """
        try:
            # 价格变化
            df['price_change'] = df['close'].pct_change().astype(self.float_precision)
            
            # 价格范围
            df['price_range'] = ((df['high'] - df['low']) / df['close']).astype(self.float_precision)
            
            # 成交量变化
            df['volume_change'] = df['volume'].pct_change().astype(self.float_precision)
            
            # 简单移动平均线
            for window in [5, 10, 20]:
                df[f'sma_{window}'] = df['close'].rolling(window=window).mean().astype(self.float_precision)
            
            # 指数移动平均线
            for span in [12, 26]:
                df[f'ema_{span}'] = df['close'].ewm(span=span).mean().astype(self.float_precision)
            
            # RSI (相对强弱指数)
            df['rsi_14'] = self._calculate_rsi(df['close'], 14).astype(self.float_precision)
            
            # MACD
            macd_line, signal_line, histogram = self._calculate_macd(df['close'])
            df['macd'] = macd_line.astype(self.float_precision)
            df['macd_signal'] = signal_line.astype(self.float_precision)
            df['macd_histogram'] = histogram.astype(self.float_precision)
            
            # 布林带
            bb_upper, bb_middle, bb_lower = self._calculate_bollinger_bands(df['close'])
            df['bb_upper'] = bb_upper.astype(self.float_precision)
            df['bb_middle'] = bb_middle.astype(self.float_precision)
            df['bb_lower'] = bb_lower.astype(self.float_precision)
            
            return df
            
        except Exception as e:
            self.logger.warning(f"添加技术指标失败: {e}")
            return df
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """计算 RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """计算 MACD"""
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    def _calculate_bollinger_bands(self, prices: pd.Series, window: int = 20, std_dev: int = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """计算布林带"""
        middle = prices.rolling(window=window).mean()
        std = prices.rolling(window=window).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        return upper, middle, lower
    
    def _validate_data_quality(self, df: pd.DataFrame):
        """
        验证数据质量
        
        Args:
            df: 要验证的 DataFrame
        """
        # 检查空值
        null_counts = df.isnull().sum()
        if null_counts.any():
            self.logger.warning(f"数据包含空值: {null_counts[null_counts > 0].to_dict()}")
        
        # 检查重复时间戳
        duplicate_timestamps = df[self.timestamp_column].duplicated().sum()
        if duplicate_timestamps > 0:
            self.logger.warning(f"发现 {duplicate_timestamps} 个重复时间戳")
        
        # 检查价格数据合理性
        for col in ['open', 'high', 'low', 'close']:
            if col in df.columns:
                if (df[col] <= 0).any():
                    self.logger.warning(f"发现非正数价格: {col}")
                
                if df[col].isnull().any():
                    self.logger.warning(f"发现空价格数据: {col}")
        
        # 检查 OHLC 逻辑
        if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
            invalid_ohlc = (
                (df['high'] < df['low']) |
                (df['high'] < df['open']) |
                (df['high'] < df['close']) |
                (df['low'] > df['open']) |
                (df['low'] > df['close'])
            ).sum()
            
            if invalid_ohlc > 0:
                self.logger.warning(f"发现 {invalid_ohlc} 条无效的 OHLC 数据")
    
    def save_to_csv(self, df: pd.DataFrame, file_path: Union[str, Path], **kwargs) -> bool:
        """
        保存数据到 CSV 文件
        
        Args:
            df: 要保存的 DataFrame
            file_path: 文件路径
            **kwargs: 其他 pandas.to_csv 参数
        
        Returns:
            是否保存成功
        """
        try:
            file_path = Path(file_path)
            ensure_directory(file_path.parent)
            
            # 默认参数
            csv_kwargs = {
                'index': False,
                'encoding': 'utf-8',
                'float_format': '%.8f'
            }
            csv_kwargs.update(kwargs)
            
            df.to_csv(file_path, **csv_kwargs)
            
            file_size = file_path.stat().st_size
            self.logger.info(f"数据已保存到 {file_path} (大小: {format_file_size(file_size)})")
            return True
            
        except Exception as e:
            self.logger.error(f"保存 CSV 文件失败: {e}")
            return False
    
    def load_from_csv(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """
        从 CSV 文件加载数据
        
        Args:
            file_path: 文件路径
            **kwargs: 其他 pandas.read_csv 参数
        
        Returns:
            加载的 DataFrame
        """
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                raise FileNotFoundError(f"文件不存在: {file_path}")
            
            # 默认参数
            csv_kwargs = {
                'encoding': 'utf-8',
                'parse_dates': [self.timestamp_column] if self.timestamp_column in kwargs.get('usecols', []) or 'usecols' not in kwargs else False
            }
            csv_kwargs.update(kwargs)
            
            df = pd.read_csv(file_path, **csv_kwargs)
            
            # 确保时间戳列为 datetime 类型
            if self.timestamp_column in df.columns and not pd.api.types.is_datetime64_any_dtype(df[self.timestamp_column]):
                df[self.timestamp_column] = pd.to_datetime(df[self.timestamp_column], utc=True)
            
            self.logger.info(f"从 {file_path} 加载了 {len(df)} 条数据")
            return df
            
        except Exception as e:
            self.logger.error(f"加载 CSV 文件失败: {e}")
            return pd.DataFrame()
    
    def save_to_parquet(self, df: pd.DataFrame, file_path: Union[str, Path], **kwargs) -> bool:
        """
        保存数据到 Parquet 文件 (更高效的存储格式)
        
        Args:
            df: 要保存的 DataFrame
            file_path: 文件路径
            **kwargs: 其他 pandas.to_parquet 参数
        
        Returns:
            是否保存成功
        """
        try:
            file_path = Path(file_path)
            ensure_directory(file_path.parent)
            
            # 默认参数
            parquet_kwargs = {
                'index': False,
                'compression': 'snappy'
            }
            parquet_kwargs.update(kwargs)
            
            df.to_parquet(file_path, **parquet_kwargs)
            
            file_size = file_path.stat().st_size
            self.logger.info(f"数据已保存到 {file_path} (大小: {format_file_size(file_size)})")
            return True
            
        except Exception as e:
            self.logger.error(f"保存 Parquet 文件失败: {e}")
            return False
    
    def load_from_parquet(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """
        从 Parquet 文件加载数据
        
        Args:
            file_path: 文件路径
            **kwargs: 其他 pandas.read_parquet 参数
        
        Returns:
            加载的 DataFrame
        """
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                raise FileNotFoundError(f"文件不存在: {file_path}")
            
            df = pd.read_parquet(file_path, **kwargs)
            
            self.logger.info(f"从 {file_path} 加载了 {len(df)} 条数据")
            return df
            
        except Exception as e:
            self.logger.error(f"加载 Parquet 文件失败: {e}")
            return pd.DataFrame()
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """
        获取数据摘要信息
        
        Args:
            df: 要分析的 DataFrame
        
        Returns:
            数据摘要字典
        """
        if df.empty:
            return {"error": "数据为空"}
        
        summary = {
            "total_records": len(df),
            "columns": list(df.columns),
            "data_types": df.dtypes.to_dict(),
            "memory_usage": df.memory_usage(deep=True).sum(),
            "null_counts": df.isnull().sum().to_dict(),
        }
        
        # 时间范围
        if self.timestamp_column in df.columns:
            summary["time_range"] = {
                "start": df[self.timestamp_column].min().isoformat(),
                "end": df[self.timestamp_column].max().isoformat(),
                "duration_hours": (df[self.timestamp_column].max() - df[self.timestamp_column].min()).total_seconds() / 3600
            }
        
        # 数值列统计
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        if len(numeric_columns) > 0:
            summary["numeric_stats"] = df[numeric_columns].describe().to_dict()
        
        return summary