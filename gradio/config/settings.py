"""
Kronos Gradio Application Configuration Settings
"""
import os
from pathlib import Path
from typing import Optional, Dict, Any
from pydantic import Field
from pydantic_settings import BaseSettings
import yaml


class AppSettings(BaseSettings):
    """Application settings configuration"""
    
    # Application settings
    app_name: str = "Kronos Gradio"
    app_version: str = "0.1.1"
    debug: bool = False
    
    # Server settings
    host: str = "0.0.0.0"
    port: int = 7861
    reload: bool = False
    
    # Logging settings
    log_level: str = "WARNING"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_dir: Optional[str] = None
    
    # Data settings - 统一路径配置
    data_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "data")
    raw_data_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "data" / "raw")
    processed_data_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "data" / "processed")
    qlib_data_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "data" / "qlib")
    
    # Model and output directories
    model_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent.parent / "finetune_csv" / "checkpoints")
    prediction_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "data" / "predictions")
    chart_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "data" / "charts")
    checkpoint_dir: Path = Field(default_factory=lambda: Path(__file__).parent.parent / "checkpoints")
    
    # Legacy settings for backward compatibility
    output_dir: Optional[str] = None
    
    # OKX API settings (for backward compatibility)
    okx_api_key: Optional[str] = None
    okx_secret_key: Optional[str] = None
    okx_passphrase: Optional[str] = None
    okx_api_name: Optional[str] = None
    okx_permissions: Optional[str] = None
    
    # Proxy settings
    proxy_enabled: Optional[str] = None
    proxy_url: Optional[str] = None
    
    # Data format settings
    data_granularity: str = "1m"  # 统一使用1m颗粒度
    data_file_pattern: str = "{symbol}_{timestamp}.csv"
    
    # Model settings
    default_model_config: str = "kronos-base"
    available_models: list = Field(default_factory=lambda: ["kronos-mini", "kronos-small", "kronos-base"])
    
    # OKX API settings
    okx_api_base_url: str = "https://www.okx.com"
    okx_websocket_url: str = "wss://ws.okx.com:8443/ws/v5/public"
    okx_proxy_url: str = "http://127.0.0.1:20171"  # Network proxy for OKX API
    
    # Data settings
    default_trading_pairs: list = Field(default_factory=lambda: ["BTC-USDT", "ETH-USDT", "SOL-USDT"])
    max_download_days: int = 1095  # 3 years
    default_download_days: int = 1095
    
    # Prediction settings
    default_lookback_window: int = 96
    default_predict_window: int = 24
    max_predict_window: int = 168  # 1 week
    
    # Chart settings
    chart_update_interval: int = 5  # seconds
    max_chart_points: int = 1000
    
    def __post_init__(self):
        """确保所有目录存在"""
        for attr_name in ['data_dir', 'raw_data_dir', 'processed_data_dir', 'qlib_data_dir', 
                         'prediction_dir', 'chart_dir', 'checkpoint_dir']:
            if hasattr(self, attr_name):
                path = getattr(self, attr_name)
                if isinstance(path, Path):
                    path.mkdir(parents=True, exist_ok=True)
    
    @property
    def okx_api(self) -> 'OKXAPISettings':
        """Get OKX API settings"""
        return get_okx_settings()
    
    class Config:
        env_file = ".env"
        env_prefix = ""  # 允许无前缀的环境变量
        extra = "ignore"  # 忽略额外的字段而不是报错


class OKXAPISettings(BaseSettings):
    """OKX API configuration"""
    
    api_key: Optional[str] = None
    secret_key: Optional[str] = None
    passphrase: Optional[str] = None
    api_name: Optional[str] = None
    permissions: Optional[str] = None
    ip: Optional[str] = None
    flag: str = "1"  # API flag setting
    sandbox: bool = False  # Whether to use sandbox environment
    
    # Proxy settings
    proxy_enabled: Optional[str] = None
    proxy_url: Optional[str] = None
    
    # Directory settings (deprecated - use AppSettings instead)
    data_dir: Optional[str] = None
    output_dir: Optional[str] = None
    model_dir: Optional[str] = None
    checkpoint_dir: Optional[str] = None
    log_dir: Optional[str] = None
    
    # Log settings
    log_level: Optional[str] = None
    
    class Config:
        env_file = ".env"
        env_prefix = ""  # 允许无前缀的环境变量
        extra = "ignore"  # 忽略额外的字段而不是报错


def load_config_from_yaml(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        return {}
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML configuration: {e}")


def get_app_settings() -> AppSettings:
    """Get application settings instance"""
    settings = AppSettings()
    # 确保目录创建
    try:
        settings.__post_init__()
    except Exception:
        pass  # 忽略目录创建错误
    return settings


def get_okx_settings() -> OKXAPISettings:
    """Get OKX API settings instance"""
    return OKXAPISettings()


# Global settings instances
app_settings = get_app_settings()
okx_settings = get_okx_settings()