"""
Kronos Gradio Application Logging System
"""
import logging
import sys
from pathlib import Path
from typing import Optional
from config.settings import app_settings


class KronosLogger:
    """Kronos application logger"""
    
    def __init__(self, name: str = "kronos_gradio"):
        self.name = name
        self.logger = logging.getLogger(name)
        self._setup_logger()
    
    def _setup_logger(self):
        """Setup logger configuration"""
        # Set log level from settings (WARNING by default)
        log_level = getattr(logging, app_settings.log_level.upper(), logging.WARNING)
        self.logger.setLevel(log_level)
        
        # Avoid duplicate handlers
        if self.logger.handlers:
            return
        
        # Create formatter
        formatter = logging.Formatter(app_settings.log_format)
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler (optional)
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        file_handler = logging.FileHandler(log_dir / "kronos_gradio.log")
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
    
    def debug(self, message: str, **kwargs):
        """Log debug message"""
        self.logger.debug(message, **kwargs)
    
    def info(self, message: str, **kwargs):
        """Log info message"""
        self.logger.info(message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message"""
        self.logger.warning(message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message"""
        self.logger.error(message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message"""
        self.logger.critical(message, **kwargs)
    
    def exception(self, message: str, **kwargs):
        """Log exception with traceback"""
        self.logger.exception(message, **kwargs)


def get_logger(name: Optional[str] = None) -> KronosLogger:
    """Get logger instance"""
    if name is None:
        name = "kronos_gradio"
    return KronosLogger(name)


# Global logger instance
logger = get_logger()