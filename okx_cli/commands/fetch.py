"""
数据获取命令模块

提供从 OKX 获取历史 K 线数据的 CLI 命令。
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
import click
from tqdm import tqdm

from core.okx_api import OKXAPIClient, OKXAPIError
from core.data_converter import DataConverter
from core.config import get_config
from utils.logger import setup_logger
from utils.helpers import (
    validate_trading_pair,
    validate_timeframe,
    is_valid_date_range,
    format_duration,
    ensure_directory
)


@click.command()
@click.option(
    '--pair', '-p',
    required=True,
    help='交易对 (如: BTC-USDT, ETH-USDT)'
)
@click.option(
    '--timeframe', '-t',
    default='1H',
    help='时间周期 (如: 1m, 5m, 15m, 1H, 4H, 1D)',
    show_default=True
)
@click.option(
    '--start-date', '-s',
    help='开始日期 (YYYY-MM-DD 格式)'
)
@click.option(
    '--end-date', '-e',
    help='结束日期 (YYYY-MM-DD 格式)'
)
@click.option(
    '--days', '-d',
    type=int,
    help='获取最近 N 天的数据 (与 start-date/end-date 互斥)'
)
@click.option(
    '--limit', '-l',
    type=int,
    default=1000,
    help='单次请求的数据条数限制 (最大 1440)',
    show_default=True
)
@click.option(
    '--output', '-o',
    help='输出文件路径 (支持 .csv 和 .parquet 格式)'
)
@click.option(
    '--format',
    type=click.Choice(['csv', 'parquet'], case_sensitive=False),
    default='csv',
    help='输出文件格式',
    show_default=True
)
@click.option(
    '--overwrite',
    is_flag=True,
    help='覆盖已存在的输出文件'
)
@click.option(
    '--no-indicators',
    is_flag=True,
    help='不添加技术指标'
)
@click.option(
    '--test-connection',
    is_flag=True,
    help='仅测试 API 连接，不获取数据'
)
@click.option(
    '--verbose', '-v',
    is_flag=True,
    help='显示详细日志'
)
def fetch(
    pair: str,
    timeframe: str,
    start_date: Optional[str],
    end_date: Optional[str],
    days: Optional[int],
    limit: int,
    output: Optional[str],
    format: str,
    overwrite: bool,
    no_indicators: bool,
    test_connection: bool,
    verbose: bool
):
    """
    从 OKX 获取历史 K 线数据
    
    示例:
    
    \b
    # 获取 BTC-USDT 最近 7 天的 1 小时数据
    okx-cli fetch -p BTC-USDT -t 1H -d 7
    
    \b
    # 获取指定日期范围的数据并保存为 CSV
    okx-cli fetch -p ETH-USDT -t 4H -s 2024-01-01 -e 2024-01-31 -o eth_data.csv
    
    \b
    # 获取数据并保存为 Parquet 格式
    okx-cli fetch -p BTC-USDT -t 1D --format parquet -o btc_daily.parquet
    """
    # 设置日志
    log_level = "DEBUG" if verbose else "INFO"
    logger = setup_logger("fetch_command", getattr(__import__('logging'), log_level))
    
    try:
        # 验证参数
        if not validate_trading_pair(pair):
            raise click.BadParameter(f"无效的交易对格式: {pair}")
        
        if not validate_timeframe(timeframe):
            raise click.BadParameter(f"不支持的时间周期: {timeframe}")
        
        # 验证日期参数
        if days and (start_date or end_date):
            raise click.BadParameter("--days 参数不能与 --start-date/--end-date 同时使用")
        
        if start_date and end_date and not is_valid_date_range(start_date, end_date):
            raise click.BadParameter("无效的日期范围")
        
        # 初始化 API 客户端
        logger.info("初始化 OKX API 客户端...")
        api_client = OKXAPIClient()
        
        # 测试连接
        if test_connection:
            logger.info("测试 API 连接...")
            if api_client.test_connection():
                click.echo("✅ OKX API 连接测试成功")
                return
            else:
                click.echo("❌ OKX API 连接测试失败")
                return
        
        # 检查 API 凭据
        config = get_config()
        if not config.validate_okx_credentials():
            logger.warning("OKX API 凭据未配置，将使用公共 API")
        
        # 计算时间范围
        if days:
            end_time = datetime.now()
            start_time = end_time - timedelta(days=days)
            logger.info(f"获取最近 {days} 天的数据")
        elif start_date and end_date:
            start_time = datetime.strptime(start_date, "%Y-%m-%d")
            end_time = datetime.strptime(end_date, "%Y-%m-%d")
            logger.info(f"获取 {start_date} 到 {end_date} 的数据")
        elif start_date:
            start_time = datetime.strptime(start_date, "%Y-%m-%d")
            end_time = datetime.now()
            logger.info(f"获取从 {start_date} 到现在的数据")
        else:
            # 默认获取最近 7 天的数据
            days = 7
            end_time = datetime.now()
            start_time = end_time - timedelta(days=days)
            logger.info(f"获取最近 {days} 天的数据 (默认)")
        
        # 获取数据
        logger.info(f"开始获取 {pair} {timeframe} K 线数据...")
        
        start_fetch_time = datetime.now()
        
        with tqdm(desc="获取数据", unit="条") as pbar:
            df = api_client.get_kline_data(
                trading_pair=pair,
                timeframe=timeframe,
                start_time=start_time.isoformat(),
                end_time=end_time.isoformat(),
                limit=limit
            )
            pbar.update(len(df))
        
        fetch_duration = (datetime.now() - start_fetch_time).total_seconds()
        
        if df.empty:
            click.echo("❌ 未获取到任何数据")
            return
        
        logger.info(f"获取到 {len(df)} 条数据，耗时 {format_duration(fetch_duration)}")
        
        # 数据转换
        logger.info("转换数据格式...")
        converter = DataConverter()
        
        # 如果不需要技术指标，临时修改配置
        if no_indicators:
            # 这里可以添加跳过技术指标的逻辑
            pass
        
        kronos_df = converter.okx_to_kronos_format(df, pair, timeframe)
        
        # 显示数据摘要
        summary = converter.get_data_summary(kronos_df)
        click.echo(f"\n📊 数据摘要:")
        click.echo(f"   记录数: {summary['total_records']:,}")
        click.echo(f"   时间范围: {summary.get('time_range', {}).get('start', 'N/A')} 到 {summary.get('time_range', {}).get('end', 'N/A')}")
        click.echo(f"   持续时间: {summary.get('time_range', {}).get('duration_hours', 0):.1f} 小时")
        click.echo(f"   内存使用: {summary['memory_usage'] / 1024 / 1024:.2f} MB")
        
        # 保存数据
        if output:
            output_path = Path(output)
            
            # 检查文件是否存在
            if output_path.exists() and not overwrite:
                if not click.confirm(f"文件 {output_path} 已存在，是否覆盖？"):
                    click.echo("操作已取消")
                    return
            
            # 确保输出目录存在
            ensure_directory(output_path.parent)
            
            # 根据格式保存
            logger.info(f"保存数据到 {output_path}...")
            
            if format.lower() == 'parquet':
                success = converter.save_to_parquet(kronos_df, output_path)
            else:
                success = converter.save_to_csv(kronos_df, output_path)
            
            if success:
                click.echo(f"✅ 数据已保存到 {output_path}")
            else:
                click.echo(f"❌ 保存数据失败")
                return
        else:
            # 默认保存到数据目录
            data_dir = config.get_data_directory()
            ensure_directory(data_dir)
            
            filename = f"{pair.replace('-', '_')}_{timeframe}_{start_time.strftime('%Y%m%d')}_{end_time.strftime('%Y%m%d')}.csv"
            output_path = data_dir / filename
            
            logger.info(f"保存数据到默认位置: {output_path}")
            
            if converter.save_to_csv(kronos_df, output_path):
                click.echo(f"✅ 数据已保存到 {output_path}")
            else:
                click.echo(f"❌ 保存数据失败")
        
        # 显示前几行数据预览
        if len(kronos_df) > 0:
            click.echo(f"\n📋 数据预览 (前 5 行):")
            preview_columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            available_columns = [col for col in preview_columns if col in kronos_df.columns]
            click.echo(kronos_df[available_columns].head().to_string(index=False))
        
        click.echo(f"\n✅ 数据获取完成！")
        
    except OKXAPIError as e:
        logger.error(f"OKX API 错误: {e}")
        click.echo(f"❌ API 错误: {e}")
    except Exception as e:
        logger.error(f"获取数据失败: {e}")
        click.echo(f"❌ 错误: {e}")


if __name__ == '__main__':
    fetch()