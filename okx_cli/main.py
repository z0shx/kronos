#!/usr/bin/env python3
"""
OKX CLI 主入口文件
基于 Kronos 的 4 步骤加密货币价格预测工作流程
"""

import sys
import os
import logging
import click
from typing import Optional

# 添加当前目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from .utils.logger import get_logger
from .commands.download import download
from .commands.async_download import async_download
from .commands.finetune import finetune  
from .commands.serve import serve
from .commands.predict import predict
from .utils.workflow import display_workflow_status


@click.group()
@click.option('--verbose', '-v', is_flag=True, help='启用详细日志输出')
@click.option('--log-file', help='指定日志文件路径')
@click.pass_context
def cli(ctx, verbose, log_file):
    """
    OKX CLI - 基于 Kronos 的 4 步骤加密货币价格预测工作流程
    
    4 步骤工作流程:
    1. download: 下载微调数据
    2. finetune: 微调模型  
    3. serve: 启动模型服务
    4. predict: 推理预测
    """

    # 初始化上下文
    ctx.ensure_object(dict)
    
    # 设置日志
    logger = get_logger(__name__, verbose=verbose, log_file=log_file)
    ctx.obj['logger'] = logger
    ctx.obj['verbose'] = verbose


# 注册命令
cli.add_command(download)
cli.add_command(async_download)
cli.add_command(finetune)
cli.add_command(serve)
cli.add_command(predict)


@cli.command()
def version():
    """显示版本信息"""
    click.echo("OKX CLI v2.0.0")
    click.echo("基于 Kronos 的 4 步骤加密货币价格预测工作流程")
    click.echo("")
    click.echo("工作流程:")
    click.echo("  1. download - 下载微调数据")
    click.echo("  2. finetune - 微调模型")
    click.echo("  3. serve    - 启动模型服务")
    click.echo("  4. predict  - 推理预测")


@cli.command()
def workflow():
    """显示完整工作流程示例"""
    click.echo("🔄 OKX CLI 4 步骤工作流程")
    click.echo("=" * 50)
    click.echo("")
    
    click.echo("📥 Step 1: 下载微调数据")
    click.echo("   okx-cli download --symbols BTC-USDT,ETH-USDT --timeframe 1h --days 30")
    click.echo("   okx-cli download --symbols BTC-USDT --timeframe 4h --days 90 --output-dir ./custom_data")
    click.echo("")
    
    click.echo("🔧 Step 2: 微调模型")
    click.echo("   okx-cli finetune --data-dir ./data/processed_datasets")
    click.echo("   okx-cli finetune --data-dir ./data/processed_datasets --epochs 20 --batch-size 64")
    click.echo("")
    
    click.echo("🚀 Step 3: 启动模型服务")
    click.echo("   okx-cli serve --model-dir ./experiments/model_20241201_120000")
    click.echo("   okx-cli serve --model-dir ./experiments/model_20241201_120000 --port 8081 --daemon")
    click.echo("")
    
    click.echo("🔮 Step 4: 推理预测")
    click.echo("   okx-cli predict --realtime --pair BTC-USDT")
    click.echo("   okx-cli predict --data-dir ./data/processed_datasets --pair BTC-USDT --output results.csv")
    click.echo("")
    
    click.echo("💡 提示:")
    click.echo("   - 使用 'okx-cli status' 检查当前工作流程状态")
    click.echo("   - 每个步骤都会自动检查前置依赖")
    click.echo("   - 添加 --verbose 参数查看详细日志")


@cli.command()
def status():
    """检查当前工作流程状态"""
    display_workflow_status()


def main():
    """主入口点"""
    cli()