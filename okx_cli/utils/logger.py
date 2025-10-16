"""
日志工具模块

提供统一的日志配置和管理功能。
"""

import logging
import sys
from pathlib import Path
from typing import Optional


def get_logger(
    name: str = "okx_cli",
    verbose: bool = False,
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    获取配置好的日志记录器
    
    Args:
        name: 日志记录器名称
        verbose: 是否启用详细日志
        log_file: 日志文件路径 (可选)
    
    Returns:
        配置好的日志记录器
    """
    level = logging.DEBUG if verbose else logging.INFO
    return setup_logger(name, level, log_file)


def setup_logger(
    name: str = "okx_cli",
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    设置日志记录器
    
    Args:
        name: 日志记录器名称
        level: 日志级别
        log_file: 日志文件路径 (可选)
        format_string: 自定义格式字符串 (可选)
    
    Returns:
        配置好的日志记录器
    """
    logger = logging.getLogger(name)
    
    # 避免重复添加处理器
    if logger.handlers:
        return logger
    
    logger.setLevel(level)
    
    # 默认格式
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    formatter = logging.Formatter(format_string)
    
    # 控制台处理器
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 文件处理器 (可选)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)  # 文件记录更详细的日志
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


class ProgressLogger:
    """
    进度日志记录器
    
    用于记录长时间运行任务的进度信息。
    """
    
    def __init__(self, logger: logging.Logger, total_steps: int, description: str = "Processing"):
        self.logger = logger
        self.total_steps = total_steps
        self.current_step = 0
        self.description = description
        
    def update(self, steps: int = 1, message: str = ""):
        """更新进度"""
        self.current_step += steps
        progress = (self.current_step / self.total_steps) * 100
        
        log_message = f"{self.description}: {self.current_step}/{self.total_steps} ({progress:.1f}%)"
        if message:
            log_message += f" - {message}"
            
        self.logger.info(log_message)
    
    def finish(self, message: str = "完成"):
        """完成进度记录"""
        self.logger.info(f"{self.description}: {message}")


def log_function_call(logger: logging.Logger):
    """
    函数调用日志装饰器
    
    Args:
        logger: 日志记录器
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            func_name = func.__name__
            logger.debug(f"调用函数: {func_name}")
            
            try:
                result = func(*args, **kwargs)
                logger.debug(f"函数 {func_name} 执行成功")
                return result
            except Exception as e:
                logger.error(f"函数 {func_name} 执行失败: {e}")
                raise
                
        return wrapper
    return decorator


def log_api_request(logger: logging.Logger, url: str, method: str = "GET", **kwargs):
    """
    记录 API 请求日志
    
    Args:
        logger: 日志记录器
        url: 请求 URL
        method: 请求方法
        **kwargs: 其他请求参数
    """
    logger.debug(f"API 请求: {method} {url}")
    if kwargs:
        logger.debug(f"请求参数: {kwargs}")


def log_api_response(logger: logging.Logger, response, duration: float = None):
    """
    记录 API 响应日志
    
    Args:
        logger: 日志记录器
        response: 响应对象
        duration: 请求耗时 (秒)
    """
    status_code = getattr(response, 'status_code', 'Unknown')
    logger.debug(f"API 响应: 状态码 {status_code}")
    
    if duration:
        logger.debug(f"请求耗时: {duration:.2f}s")


def log_data_info(logger: logging.Logger, data, description: str = "数据"):
    """
    记录数据信息日志
    
    Args:
        logger: 日志记录器
        data: 数据对象 (DataFrame, list, dict 等)
        description: 数据描述
    """
    try:
        if hasattr(data, 'shape'):  # DataFrame
            logger.info(f"{description}形状: {data.shape}")
        elif hasattr(data, '__len__'):  # list, dict 等
            logger.info(f"{description}长度: {len(data)}")
        else:
            logger.info(f"{description}类型: {type(data)}")
    except Exception as e:
        logger.warning(f"无法记录{description}信息: {e}")


def log_error_with_context(logger: logging.Logger, error: Exception, context: str = ""):
    """
    记录带上下文的错误日志
    
    Args:
        logger: 日志记录器
        error: 异常对象
        context: 错误上下文
    """
    error_msg = f"错误: {type(error).__name__}: {error}"
    if context:
        error_msg = f"{context} - {error_msg}"
    
    logger.error(error_msg)
    logger.debug("错误详情:", exc_info=True)