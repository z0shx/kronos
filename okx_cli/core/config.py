"""
配置管理模块

提供配置文件加载、环境变量管理和默认配置。
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from dotenv import load_dotenv

from okx_cli.utils.helpers import safe_json_load, merge_configs


class Config:
    """配置管理类"""
    
    def __init__(self, config_file: Optional[str] = None):
        """
        初始化配置管理器
        
        Args:
            config_file: 配置文件路径 (可选)
        """
        self._config = self._load_default_config()
        
        # 加载环境变量
        self._load_env_vars()
        
        # 加载配置文件
        if config_file:
            self._load_config_file(config_file)
    
    def _load_default_config(self) -> Dict[str, Any]:
        """加载默认配置"""
        return {
            "okx": {
                "api_key": "",
                "secret_key": "",
                "passphrase": "",
                "sandbox": False,
                "base_url": "https://www.okx.com",
                "timeout": 30,
                "rate_limit": {
                    "requests_per_second": 10,
                    "burst_limit": 20
                }
            },
            "data": {
                "default_timeframe": "1H",
                "default_limit": 1000,
                "data_dir": "./data",
                "cache_dir": "./cache",
                "supported_timeframes": [
                    "1m", "3m", "5m", "15m", "30m",
                    "1H", "2H", "4H", "6H", "8H", "12H",
                    "1D", "3D", "1W", "1M"
                ],
                "format": {
                    "timestamp_column": "timestamp",
                    "ohlcv_columns": ["open", "high", "low", "close", "volume"],
                    "float_precision": "float32"
                }
            },
            "model": {
                "kronos_model_path": "./model",
                "finetune": {
                    "batch_size": 32,
                    "learning_rate": 1e-4,
                    "epochs": 10,
                    "validation_split": 0.2,
                    "early_stopping_patience": 3
                },
                "prediction": {
                    "sequence_length": 100,
                    "prediction_horizon": 24,
                    "confidence_threshold": 0.7
                }
            },
            "logging": {
                "level": "INFO",
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                "file": "./logs/okx_cli.log",
                "max_file_size": "10MB",
                "backup_count": 5
            },
            "cli": {
                "default_trading_pair": "BTC-USDT",
                "progress_bar": True,
                "auto_retry": True,
                "max_retries": 3,
                "retry_delay": 1.0
            },
            "proxy": {
                "enabled": False,
                "http": "",
                "https": "",
                "username": "",
                "password": ""
            },
            "download": {
                "api": {
                    "base_url": "https://www.okx.com",
                    "endpoint": "/api/v5/market/history-candles",
                    "timeout": 30
                },
                "concurrency": {
                    "max_concurrent_requests": 20,
                    "rate_limit_period": 3,
                    "batch_size": 300
                },
                "retry": {
                    "max_attempts": 3,
                    "delay": 1.0,
                    "backoff_factor": 2.0
                },
                "storage": {
                    "data_dir": "./data/processed_datasets",
                    "buffer_size": 1000,
                    "checkpoint_dir": "./data/checkpoints"
                },
                "defaults": {
                    "symbol": "ETH-USDT",
                    "timeframe": "1m",
                    "days": 1095
                },
                "progress": {
                    "show_progress_bar": True,
                    "update_interval": 1
                }
            }
        }
    
    def _load_env_vars(self):
        """加载环境变量"""
        # 尝试加载 .env 文件 (多个位置)
        env_files = [
            Path(".env"),                    # 当前目录
            Path("okx_cli/.env"),           # okx_cli 子目录
            Path(__file__).parent.parent / ".env"  # 相对于当前文件的位置
        ]
        
        for env_file in env_files:
            if env_file.exists():
                load_dotenv(env_file)
                break
        
        # 映射环境变量到配置
        env_mappings = {
            "OKX_API_KEY": ["okx", "api_key"],
            "OKX_SECRET_KEY": ["okx", "secret_key"],
            "OKX_PASSPHRASE": ["okx", "passphrase"],
            "OKX_SANDBOX": ["okx", "sandbox"],
            "DATA_DIR": ["data", "data_dir"],
            "CACHE_DIR": ["data", "cache_dir"],
            "MODEL_PATH": ["model", "kronos_model_path"],
            "LOG_LEVEL": ["logging", "level"],
            "LOG_FILE": ["logging", "file"],
            "PROXY_ENABLED": ["proxy", "enabled"],
            "PROXY_URL": ["proxy", "http"],
            "PROXY_USERNAME": ["proxy", "username"],
            "PROXY_PASSWORD": ["proxy", "password"]
        }
        
        for env_var, config_path in env_mappings.items():
            value = os.getenv(env_var)
            if value is not None:
                self._set_nested_config(config_path, value)
    
    def _load_config_file(self, config_file: str):
        """
        加载配置文件
        
        Args:
            config_file: 配置文件路径
        """
        config_path = Path(config_file)
        if not config_path.exists():
            return
        
        try:
            if config_path.suffix.lower() in ['.yaml', '.yml']:
                with open(config_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    # 替换环境变量
                    content = self._expand_env_vars(content)
                    file_config = yaml.safe_load(content)
            elif config_path.suffix.lower() == '.json':
                file_config = safe_json_load(config_path)
            else:
                return
            
            if file_config:
                self._config = merge_configs(self._config, file_config)
                
        except Exception as e:
            print(f"警告: 无法加载配置文件 {config_file}: {e}")
    
    def _expand_env_vars(self, content: str) -> str:
        """
        展开配置文件中的环境变量
        
        Args:
            content: 配置文件内容
            
        Returns:
            展开后的内容
        """
        import re
        
        # 匹配 ${VAR} 或 ${VAR:default} 格式
        def replace_env_var(match):
            var_expr = match.group(1)
            if ':' in var_expr:
                var_name, default_value = var_expr.split(':', 1)
                value = os.getenv(var_name, default_value)
            else:
                value = os.getenv(var_expr, '')
            
            # 类型转换
            if isinstance(value, str):
                if value.lower() in ['true', 'false']:
                    return str(value.lower() == 'true').lower()
                elif value.isdigit():
                    return value
                elif value.replace('.', '').replace('-', '').isdigit():
                    return value
            
            return value
        
        # 替换环境变量
        pattern = r'\$\{([^}]+)\}'
        return re.sub(pattern, replace_env_var, content)
    
    def _set_nested_config(self, path: list, value: Any):
        """
        设置嵌套配置值
        
        Args:
            path: 配置路径列表
            value: 配置值
        """
        config = self._config
        for key in path[:-1]:
            if key not in config:
                config[key] = {}
            config = config[key]
        
        # 类型转换
        if isinstance(value, str):
            if value.lower() in ['true', 'false']:
                value = value.lower() == 'true'
            elif value.isdigit():
                value = int(value)
            elif value.replace('.', '').replace('-', '').isdigit():
                value = float(value)
        
        config[path[-1]] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值
        
        Args:
            key: 配置键 (支持点分隔的嵌套键，如 "okx.api_key")
            default: 默认值
        
        Returns:
            配置值
        """
        keys = key.split('.')
        config = self._config
        
        try:
            for k in keys:
                config = config[k]
            return config
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """
        设置配置值
        
        Args:
            key: 配置键 (支持点分隔的嵌套键)
            value: 配置值
        """
        keys = key.split('.')
        self._set_nested_config(keys, value)
    
    def get_okx_config(self) -> Dict[str, Any]:
        """获取 OKX API 配置"""
        return self.get("okx", {})
    
    def get_data_config(self) -> Dict[str, Any]:
        """获取数据配置"""
        return self.get("data", {})
    
    def get_model_config(self) -> Dict[str, Any]:
        """获取模型配置"""
        return self.get("model", {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """获取日志配置"""
        return self.get("logging", {})
    
    def get_proxy_config(self) -> Dict[str, Any]:
        """获取代理配置"""
        return self.get("proxy", {})
    
    def get_download_config(self) -> Dict[str, Any]:
        """获取下载配置"""
        return self.get("download", {})
    
    def validate_okx_credentials(self) -> bool:
        """
        验证 OKX API 凭据是否完整
        
        Returns:
            是否有效
        """
        okx_config = self.get_okx_config()
        required_fields = ["api_key", "secret_key", "passphrase"]
        
        return all(
            okx_config.get(field) and okx_config.get(field).strip()
            for field in required_fields
        )
    
    def is_sandbox_mode(self) -> bool:
        """是否为沙盒模式"""
        return self.get("okx.sandbox", False)
    
    def get_supported_timeframes(self) -> list:
        """获取支持的时间周期"""
        return self.get("data.supported_timeframes", [])
    
    def get_data_directory(self) -> Path:
        """获取数据目录路径"""
        data_dir = self.get("data.data_dir", "./data")
        return Path(data_dir)
    
    def get_cache_directory(self) -> Path:
        """获取缓存目录路径"""
        cache_dir = self.get("data.cache_dir", "./cache")
        return Path(cache_dir)
    
    def get_model_path(self) -> Path:
        """获取模型路径"""
        model_path = self.get("model.kronos_model_path", "./model")
        return Path(model_path)
    
    def to_dict(self) -> Dict[str, Any]:
        """返回完整配置字典"""
        return self._config.copy()


# 全局配置实例
_global_config: Optional[Config] = None


def get_config(config_file: Optional[str] = None) -> Config:
    """
    获取全局配置实例
    
    Args:
        config_file: 配置文件路径 (仅在首次调用时有效)
    
    Returns:
        配置实例
    """
    global _global_config
    
    if _global_config is None:
        _global_config = Config(config_file)
    
    return _global_config


def reset_config():
    """重置全局配置实例"""
    global _global_config
    _global_config = None