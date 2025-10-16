"""
辅助函数模块

提供通用的辅助函数和工具。
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import pandas as pd
import numpy as np


def ensure_directory(path: Union[str, Path]) -> Path:
    """
    确保目录存在，如果不存在则创建
    
    Args:
        path: 目录路径
    
    Returns:
        Path 对象
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_json_load(file_path: Union[str, Path]) -> Optional[Dict]:
    """
    安全地加载 JSON 文件
    
    Args:
        file_path: JSON 文件路径
    
    Returns:
        解析后的字典，如果失败返回 None
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, Exception):
        return None


def safe_json_save(data: Dict, file_path: Union[str, Path]) -> bool:
    """
    安全地保存 JSON 文件
    
    Args:
        data: 要保存的数据
        file_path: 保存路径
    
    Returns:
        是否保存成功
    """
    try:
        file_path = Path(file_path)
        ensure_directory(file_path.parent)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


def timestamp_to_datetime(timestamp: Union[int, float, str]) -> datetime:
    """
    将时间戳转换为 datetime 对象
    
    Args:
        timestamp: 时间戳 (秒或毫秒)
    
    Returns:
        datetime 对象
    """
    timestamp = float(timestamp)
    
    # 判断是秒还是毫秒
    if timestamp > 1e10:  # 毫秒
        timestamp = timestamp / 1000
    
    return datetime.fromtimestamp(timestamp, tz=timezone.utc)


def datetime_to_timestamp(dt: datetime, milliseconds: bool = True) -> int:
    """
    将 datetime 对象转换为时间戳
    
    Args:
        dt: datetime 对象
        milliseconds: 是否返回毫秒时间戳
    
    Returns:
        时间戳
    """
    timestamp = dt.timestamp()
    return int(timestamp * 1000) if milliseconds else int(timestamp)


def format_duration(seconds: float) -> str:
    """
    格式化时间间隔
    
    Args:
        seconds: 秒数
    
    Returns:
        格式化的时间字符串
    """
    if seconds < 60:
        return f"{seconds:.1f}秒"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}分钟"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}小时"


def format_file_size(size_bytes: int) -> str:
    """
    格式化文件大小
    
    Args:
        size_bytes: 字节数
    
    Returns:
        格式化的大小字符串
    """
    if size_bytes < 1024:
        return f"{size_bytes}B"
    elif size_bytes < 1024**2:
        return f"{size_bytes/1024:.1f}KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes/(1024**2):.1f}MB"
    else:
        return f"{size_bytes/(1024**3):.1f}GB"


def validate_trading_pair(pair: str) -> bool:
    """
    验证交易对格式
    
    Args:
        pair: 交易对字符串 (如 "BTC-USDT")
    
    Returns:
        是否为有效格式
    """
    if not isinstance(pair, str):
        return False
    
    parts = pair.split('-')
    if len(parts) != 2:
        return False
    
    base, quote = parts
    return len(base) > 0 and len(quote) > 0


def validate_timeframe(timeframe: str) -> bool:
    """
    验证时间周期格式
    
    Args:
        timeframe: 时间周期 (如 "1m", "5m", "1H", "1D")
    
    Returns:
        是否为有效格式
    """
    valid_timeframes = [
        "1m", "3m", "5m", "15m", "30m",
        "1H", "2H", "4H", "6H", "8H", "12H",
        "1D", "3D", "1W", "1M"
    ]
    return timeframe in valid_timeframes


def safe_float_convert(value: Any, default: float = 0.0) -> float:
    """
    安全地转换为 float32 类型
    
    Args:
        value: 要转换的值
        default: 默认值
    
    Returns:
        转换后的 float32 值
    """
    try:
        return np.float32(float(value))
    except (ValueError, TypeError):
        return np.float32(default)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    清理 DataFrame 数据
    
    Args:
        df: 原始 DataFrame
    
    Returns:
        清理后的 DataFrame
    """
    # 复制数据避免修改原始数据
    df_clean = df.copy()
    
    # 移除重复行
    df_clean = df_clean.drop_duplicates()
    
    # 处理无穷大值
    df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
    
    # 移除全为 NaN 的行
    df_clean = df_clean.dropna(how='all')
    
    return df_clean


def retry_with_backoff(func, max_retries: int = 3, backoff_factor: float = 1.0):
    """
    带退避的重试装饰器
    
    Args:
        func: 要重试的函数
        max_retries: 最大重试次数
        backoff_factor: 退避因子
    
    Returns:
        装饰器函数
    """
    def decorator(*args, **kwargs):
        last_exception = None
        
        for attempt in range(max_retries + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < max_retries:
                    wait_time = backoff_factor * (2 ** attempt)
                    time.sleep(wait_time)
                else:
                    raise last_exception
    
    return decorator


def chunk_list(lst: List, chunk_size: int) -> List[List]:
    """
    将列表分块
    
    Args:
        lst: 原始列表
        chunk_size: 块大小
    
    Returns:
        分块后的列表
    """
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def merge_configs(base_config: Dict, override_config: Dict) -> Dict:
    """
    合并配置字典
    
    Args:
        base_config: 基础配置
        override_config: 覆盖配置
    
    Returns:
        合并后的配置
    """
    merged = base_config.copy()
    
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged


def get_file_hash(file_path: Union[str, Path]) -> Optional[str]:
    """
    获取文件的 MD5 哈希值
    
    Args:
        file_path: 文件路径
    
    Returns:
        MD5 哈希值，如果失败返回 None
    """
    import hashlib
    
    try:
        with open(file_path, 'rb') as f:
            file_hash = hashlib.md5()
            for chunk in iter(lambda: f.read(4096), b""):
                file_hash.update(chunk)
        return file_hash.hexdigest()
    except Exception:
        return None


def is_valid_date_range(start_date: str, end_date: str) -> bool:
    """
    验证日期范围是否有效
    
    Args:
        start_date: 开始日期 (YYYY-MM-DD 格式)
        end_date: 结束日期 (YYYY-MM-DD 格式)
    
    Returns:
        是否为有效的日期范围
    """
    try:
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        return start <= end
    except ValueError:
        return False


def timestamp_to_datetime(timestamp: Union[int, float, str]) -> datetime:
    """
    将时间戳转换为 datetime 对象
    
    Args:
        timestamp: 时间戳（秒或毫秒）
    
    Returns:
        datetime 对象
    """
    try:
        ts = float(timestamp)
        # 如果是毫秒时间戳，转换为秒
        if ts > 1e10:
            ts = ts / 1000
        return datetime.fromtimestamp(ts)
    except (ValueError, OSError):
        raise ValueError(f"无效的时间戳: {timestamp}")


def datetime_to_timestamp(dt: datetime) -> int:
    """
    将 datetime 对象转换为时间戳
    
    Args:
        dt: datetime 对象
    
    Returns:
        时间戳（秒）
    """
    return int(dt.timestamp())