"""
预测推理命令模块

提供使用 Kronos 模型进行价格预测的 CLI 命令。
Step 4: 使用启动的模型服务进行推理预测。
"""

import click
import os
import sys
import pickle
import requests
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Union
import pandas as pd

from ..utils.logger import get_logger
from ..utils.helpers import format_duration
from ..utils.workflow import validate_workflow_dependencies, check_step3_status

logger = get_logger(__name__)


@click.command()
@click.option('--server-url', default='http://localhost:8080', help='模型服务器 URL (默认: http://localhost:8080)')
@click.option('--data-dir', help='Kronos 格式数据目录 (用于非实时预测)')
@click.option('--pair', default='BTC-USDT', help='交易对 (默认: BTC-USDT)')
@click.option('--timeframe', default='1h', help='时间框架 (默认: 1h)')
@click.option('--lookback', default=100, help='回看窗口大小 (默认: 100)')
@click.option('--predict-len', default=10, help='预测长度 (默认: 10)')
@click.option('--temperature', default=0.7, help='生成温度 (默认: 0.7)')
@click.option('--top-p', default=0.9, help='Top-p 采样 (默认: 0.9)')
@click.option('--timeout', default=60, help='请求超时时间(秒) (默认: 60)')
@click.option('--realtime', is_flag=True, help='使用实时数据进行预测')
@click.option('--output', help='输出文件路径 (CSV 格式)')
@click.option('--plot', help='生成预测图表并保存到指定路径')
@click.pass_context
def predict(ctx, server_url, data_dir, pair, timeframe, lookback, predict_len, 
           temperature, top_p, timeout, realtime, output, plot):
    """
    Step 4: 推理预测
    使用启动的模型服务进行推理预测
    """
    logger = ctx.obj['logger']
    
    # 步骤依赖检查
    logger.info("🔍 检查 Step 4 依赖关系...")
    is_valid, errors = validate_workflow_dependencies(
        4, 
        server_url=server_url, 
        realtime=realtime, 
        data_dir=data_dir
    )
    
    if not is_valid:
        logger.error("❌ Step 4 依赖检查失败:")
        for error in errors:
            logger.error(f"   {error}")
        sys.exit(1)
    
    # 验证服务状态
    success, message, details = check_step3_status(server_url, timeout=10)
    if success:
        logger.info(f"✅ {message}")
        if 'model_status' in details:
            model_status = details['model_status']
            if model_status.get('loaded'):
                logger.info(f"   - 模型: {model_status.get('model_name', 'Unknown')}")
                logger.info(f"   - 状态: 已加载")
    
    logger.info("🚀 开始 Step 4: 模型预测")
    # ... existing code ...