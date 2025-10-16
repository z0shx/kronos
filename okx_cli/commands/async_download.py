"""
异步下载命令

实现高效的 OKX 历史数据下载功能，支持：
- 并发请求和速率限制
- 实时数据写入
- 断点续传
- 进度监控
"""

import asyncio
import click
from pathlib import Path
from datetime import datetime

from ..core.config import get_config
from ..core.async_downloader import OKXAsyncDownloader
from ..utils.logger import setup_logger


@click.command()
@click.option(
    '--symbol', '-s',
    default=None,
    help='交易对符号 (如 ETH-USDT)，默认从配置文件读取'
)
@click.option(
    '--days', '-d',
    type=int,
    default=None,
    help='下载天数，默认从配置文件读取'
)
@click.option(
    '--timeframe', '-t',
    default=None,
    help='时间周期 (如 1m, 5m, 1H)，默认从配置文件读取'
)
@click.option(
    '--output', '-o',
    type=click.Path(),
    default=None,
    help='输出文件路径，默认自动生成'
)
@click.option(
    '--config', '-c',
    type=click.Path(),
    default=None,
    help='配置文件路径'
)
@click.option(
    '--force', '-f',
    is_flag=True,
    help='强制重新下载，忽略断点续传'
)
@click.option(
    '--verbose', '-v',
    is_flag=True,
    help='显示详细日志'
)
@click.option(
    '--max-records',
    type=int,
    default=None,
    help='最大记录数限制 (用于测试，如 3000)'
)
def async_download(symbol, days, timeframe, output, config, force, verbose, max_records):
    """
    异步下载 OKX 历史数据
    
    使用高效的并发请求下载历史 K 线数据，支持断点续传和实时进度显示。
    所有参数都可以通过配置文件设置，命令行参数会覆盖配置文件设置。
    
    示例:
        okx_cli async-download                    # 使用配置文件默认参数
        okx_cli async-download -s BTC-USDT -d 30 # 下载 BTC-USDT 最近 30 天数据
    """
    # 设置日志级别
    logger = setup_logger("async_download", level="DEBUG" if verbose else "INFO")
    
    try:
        # 加载配置
        if config is None:
            # 默认使用 okx_cli 目录下的配置文件
            config = Path(__file__).parent.parent / "config.yaml"
        config_manager = get_config(str(config))
        download_config = config_manager.get_download_config()
        
        # 获取参数 (命令行参数优先于配置文件)
        symbol = symbol or download_config.get("defaults", {}).get("symbol", "ETH-USDT")
        days = days or download_config.get("defaults", {}).get("days", 1095)
        timeframe = timeframe or download_config.get("defaults", {}).get("timeframe", "1m")
        
        # 生成输出文件路径
        if output is None:
            data_dir = Path(download_config.get("storage", {}).get("data_dir", "./data/processed_datasets"))
            output = data_dir / f"{symbol}_{timeframe}_{days}days.csv"
        else:
            output = Path(output)
        
        logger.info(f"开始异步下载任务")
        logger.info(f"交易对: {symbol}")
        logger.info(f"时间周期: {timeframe}")
        logger.info(f"下载天数: {days}")
        logger.info(f"输出文件: {output}")
        
        # 检查现有文件
        if output.exists() and not force:
            logger.info(f"发现现有文件: {output}")
            logger.info("使用断点续传模式，如需重新下载请使用 --force 参数")
        elif force and output.exists():
            logger.info("强制模式：将重新下载所有数据")
            output.unlink()  # 删除现有文件
        
        # 运行异步下载
        asyncio.run(_run_download(config_manager, symbol, days, timeframe, output, max_records))
        
    except KeyboardInterrupt:
        logger.info("下载被用户中断")
        click.echo("\n下载已取消")
    except Exception as e:
        logger.error(f"下载失败: {e}")
        click.echo(f"错误: {e}", err=True)
        raise click.Abort()


async def _run_download(config_manager, symbol: str, days: int, timeframe: str, output_file: Path, max_records: int = None):
    """运行异步下载任务"""
    logger = setup_logger("async_download")
    
    # 更新配置中的时间周期
    download_config = config_manager.get_download_config()
    download_config["defaults"]["timeframe"] = timeframe
    
    # 传递完整的配置管理器，而不是只传递下载配置
    async with OKXAsyncDownloader() as downloader:
        success = await downloader.download_historical_data(
            symbol=symbol,
            days=days,
            output_file=output_file,
            max_records=max_records
        )
        
        if success:
            logger.info("下载完成！")
            click.echo(f"\n✅ 下载完成！数据已保存到: {output_file}")
            
            # 显示文件信息
            if output_file.exists():
                file_size = output_file.stat().st_size
                size_mb = file_size / (1024 * 1024)
                click.echo(f"📁 文件大小: {size_mb:.2f} MB")
                
                # 尝试读取行数
                try:
                    with open(output_file, 'r') as f:
                        line_count = sum(1 for _ in f) - 1  # 减去标题行
                    click.echo(f"📊 数据行数: {line_count:,} 条")
                except Exception:
                    pass
        else:
            logger.error("下载失败")
            click.echo("❌ 下载失败，请检查日志获取详细信息", err=True)
            raise click.Abort()


# 为了向后兼容，保留原有的 download 命令名称
@click.command()
@click.option(
    '--symbol', '-s',
    default=None,
    help='交易对符号 (如 ETH-USDT)，默认从配置文件读取'
)
@click.option(
    '--days', '-d',
    type=int,
    default=None,
    help='下载天数，默认从配置文件读取'
)
@click.option(
    '--timeframe', '-t',
    default=None,
    help='时间周期 (如 1m, 5m, 1H)，默认从配置文件读取'
)
@click.option(
    '--output', '-o',
    type=click.Path(),
    default=None,
    help='输出文件路径，默认自动生成'
)
@click.option(
    '--config', '-c',
    type=click.Path(),
    default=None,
    help='配置文件路径'
)
@click.option(
    '--force', '-f',
    is_flag=True,
    help='强制重新下载，忽略断点续传'
)
@click.option(
    '--verbose', '-v',
    is_flag=True,
    help='显示详细日志'
)
def download(symbol, days, timeframe, output, config, force, verbose):
    """
    下载 OKX 历史数据 (异步版本)
    
    这是新的高性能下载命令，支持并发请求和断点续传。
    
    示例:
        okx_cli download                          # 使用配置文件默认参数
        okx_cli download -s BTC-USDT -d 30       # 下载 BTC-USDT 最近 30 天数据
    """
    # 直接调用异步下载函数
    ctx = click.get_current_context()
    ctx.invoke(async_download, 
               symbol=symbol, 
               days=days, 
               timeframe=timeframe, 
               output=output, 
               config=config, 
               force=force, 
               verbose=verbose)


if __name__ == '__main__':
    async_download()