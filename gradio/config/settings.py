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
    app_version: str = "0.1.0"
    debug: bool = False
    
    # Server settings
    host: str = "0.0.0.0"
    port: int = 7861
    reload: bool = False
    
    # Logging settings
    log_level: str = "WARNING"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_dir: Optional[str] = None
    
    # Data settings
    data_dir: Path = Field(default_factory=lambda: Path("../data"))
    model_dir: Path = Field(default_factory=lambda: Path("../finetune_csv/checkpoints"))
    prediction_dir: Path = Field(default_factory=lambda: Path("../data/predictions"))
    chart_dir: Path = Field(default_factory=lambda: Path("../data/charts"))
    output_dir: Optional[str] = None
    checkpoint_dir: Optional[str] = None
    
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
    data_file_pattern: str = "{symbol}_1m.csv"
    
    # Model settings
    default_model_config: str = "kronos-base"
    available_models: list = Field(default_factory=lambda: ["kronos-mini", "kronos-small", "kronos-base"])
    
    # OKX API settings
    okx_api_base_url: str = "https://www.okx.com"
    okx_api_flag: str = "1"  # 1 for demo trading, 0 for live trading
    okx_websocket_url: str = "wss://ws.okx.com:8443/ws/v5/public"
    okx_websocket_private_url: str = "wss://ws.okx.com:8443/ws/v5/private"
    okx_proxy_url: str = "http://127.0.0.1:20171"  # Network proxy for OKX API
    
    # Trading settings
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
    
    # Risk management settings
    max_position_size: float = 0.1  # 10% of account
    default_stop_loss: float = 0.02  # 2%
    default_take_profit: float = 0.05  # 5%
    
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
    flag: str = "1"  # Demo trading by default
    sandbox: bool = False  # Whether to use sandbox environment
    
    # Proxy settings
    proxy_enabled: Optional[str] = None
    proxy_url: Optional[str] = None
    
    # Directory settings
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
    return AppSettings()


def get_okx_settings() -> OKXAPISettings:
    """Get OKX API settings instance"""
    return OKXAPISettings()


# Global settings instances
app_settings = get_app_settings()
okx_settings = get_okx_settings()