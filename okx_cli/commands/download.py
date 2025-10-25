"""
Step 1: 数据下载命令模块

从 OKX API 下载数据并转换为 Kronos 训练数据集格式。
严格按照 Kronos 训练数据集要求保存数据。
"""

import os
import pickle
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any
import click
from tqdm import tqdm

from ..core.okx_api import OKXAPIClient, OKXAPIError
from ..core.config import get_config
from ..utils.logger import setup_logger
from ..utils.helpers import (
    validate_trading_pair,
    validate_timeframe,
    is_valid_date_range,
    format_duration,
    ensure_directory
)


def preprocess_for_kronos(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    将 OKX 数据转换为 Kronos 要求的格式
    
    Args:
        df: OKX 原始数据
        symbol: 交易对符号
        
    Returns:
        转换后的 DataFrame
    """
    # 确保时间戳列存在并转换为 datetime
    if 'timestamps' not in df.columns:
        if 'timestamp' in df.columns:
            df['timestamps'] = df['timestamp']
        elif 'date' in df.columns:
            df['timestamps'] = df['date']
        else:
            # 如果没有时间戳，创建一个默认的时间序列
            df['timestamps'] = pd.date_range(
                start='2024-01-01', 
                periods=len(df), 
                freq='1H'
            )
    
    # 转换时间戳为 pandas datetime
    df['timestamps'] = pd.to_datetime(df['timestamps'])
    
    # 确保必需的 OHLCV 列存在
    required_columns = ['open', 'high', 'low', 'close']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"缺少必需列: {col}")
    
    # 重命名列以符合 Kronos 要求
    column_mapping = {
        'volume': 'vol',
        'amount': 'amt'
    }
    df = df.rename(columns=column_mapping)
    
    # 确保数据类型正确
    numeric_columns = ['open', 'high', 'low', 'close']
    if 'vol' in df.columns:
        numeric_columns.append('vol')
    if 'amt' in df.columns:
        numeric_columns.append('amt')
    
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 删除包含 NaN 的行
    df = df.dropna(subset=numeric_columns)
    
    # 按时间排序
    df = df.sort_values('timestamps').reset_index(drop=True)
    
    # 验证数据质量
    validate_data_quality(df)
    
    # 添加 symbol 列
    df['symbol'] = symbol
    
    # 重命名 timestamps 为 date 以符合标准格式
    df['date'] = df['timestamps']
    
    # 只保留 Kronos 需要的列，包括 date 和 symbol
    kronos_columns = ['date', 'symbol', 'open', 'high', 'low', 'close']
    if 'volume' in df.columns:
        kronos_columns.append('volume')
    if 'amount' in df.columns:
        kronos_columns.append('amount')
    
    return df[kronos_columns]


def validate_data_quality(df: pd.DataFrame):
    """
    验证数据质量是否符合 Kronos 要求
    """
    # 检查 OHLC 逻辑
    invalid_high = df['high'] < df[['open', 'close']].max(axis=1)
    invalid_low = df['low'] > df[['open', 'close']].min(axis=1)
    
    if invalid_high.any():
        click.echo(f"警告: 发现 {invalid_high.sum()} 条数据的最高价小于开盘价或收盘价")
    
    if invalid_low.any():
        click.echo(f"警告: 发现 {invalid_low.sum()} 条数据的最低价大于开盘价或收盘价")
    
    # 检查价格为正数
    price_columns = ['open', 'high', 'low', 'close']
    for col in price_columns:
        if (df[col] <= 0).any():
            click.echo(f"警告: 发现 {col} 列中有非正数值")


def split_data_by_time(df: pd.DataFrame, symbol: str) -> Dict[str, pd.DataFrame]:
    """
    按照 Kronos 要求的时间范围分割数据
    
    Returns:
        包含 train, val, test 数据的字典
    """
    # Kronos 默认时间范围配置
    train_start = "2011-01-01"
    train_end = "2022-12-31"
    val_start = "2022-09-01"
    val_end = "2024-06-30"
    test_start = "2024-04-01"
    test_end = "2025-06-05"
    
    # 转换为 datetime
    train_start_dt = pd.to_datetime(train_start)
    train_end_dt = pd.to_datetime(train_end)
    val_start_dt = pd.to_datetime(val_start)
    val_end_dt = pd.to_datetime(val_end)
    test_start_dt = pd.to_datetime(test_start)
    test_end_dt = pd.to_datetime(test_end)
    
    # 分割数据
    train_data = df[
        (df['timestamps'] >= train_start_dt) & 
        (df['timestamps'] <= train_end_dt)
    ].copy()
    
    val_data = df[
        (df['timestamps'] >= val_start_dt) & 
        (df['timestamps'] <= val_end_dt)
    ].copy()
    
    test_data = df[
        (df['timestamps'] >= test_start_dt) & 
        (df['timestamps'] <= test_end_dt)
    ].copy()
    
    # 如果数据不在标准时间范围内，使用比例分割
    if len(train_data) == 0 and len(val_data) == 0 and len(test_data) == 0:
        click.echo("数据不在标准时间范围内，使用比例分割 (70%/15%/15%)")
        
        total_len = len(df)
        train_end_idx = int(total_len * 0.7)
        val_end_idx = int(total_len * 0.85)
        
        train_data = df.iloc[:train_end_idx].copy()
        val_data = df.iloc[train_end_idx:val_end_idx].copy()
        test_data = df.iloc[val_end_idx:].copy()
    
    # 检查最小长度要求 (lookback_window + predict_window + 1 = 101)
    min_length = 101
    
    result = {}
    for split_name, split_data in [("train", train_data), ("val", val_data), ("test", test_data)]:
        if len(split_data) >= min_length:
            # 移除时间戳列，只保留数值特征
            split_data_clean = split_data.drop('timestamps', axis=1)
            result[split_name] = {symbol: split_data_clean}
            click.echo(f"{split_name} 数据: {len(split_data)} 条记录")
        else:
            click.echo(f"警告: {split_name} 数据长度不足 ({len(split_data)} < {min_length})，跳过")
    
    return result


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
    default=365,
    help='获取最近 N 天的数据 (默认 365 天)',
    show_default=True
)
@click.option(
    '--output-dir', '-o',
    default='./data/processed_datasets',
    help='输出目录 (Kronos 标准路径)',
    show_default=True
)
@click.option(
    '--limit', '-l',
    type=int,
    default=1000,
    help='单次请求的数据条数限制',
    show_default=True
)
@click.option(
    '--overwrite',
    is_flag=True,
    help='覆盖已存在的数据文件'
)
@click.option(
    '--test-connection',
    is_flag=True,
    help='仅测试 API 连接，不下载数据'
)
@click.option(
    '--verbose', '-v',
    is_flag=True,
    help='显示详细日志'
)
def download(
    pair: str,
    timeframe: str,
    start_date: Optional[str],
    end_date: Optional[str],
    days: int,
    output_dir: str,
    limit: int,
    overwrite: bool,
    test_connection: bool,
    verbose: bool
):
    """
    Step 1: 从 OKX API 下载数据并转换为 Kronos 训练格式
    
    下载的数据将按照 Kronos 训练数据集要求进行预处理和分割，
    保存为 train_data.pkl, val_data.pkl, test_data.pkl 格式。
    
    示例:
    
    \b
    # 下载 BTC-USDT 最近一年的数据
    python -m okx_cli.main download -p BTC-USDT -t 1H -d 365
    
    \b
    # 下载指定日期范围的数据
    python -m okx_cli.main download -p ETH-USDT -t 4H -s 2023-01-01 -e 2024-01-01
    
    \b
    # 指定输出目录
    python -m okx_cli.main download -p BTC-USDT -o ./my_data
    """
    # 设置日志
    log_level = "DEBUG" if verbose else "INFO"
    logger = setup_logger("download_command", getattr(__import__('logging'), log_level))
    
    try:
        # 验证参数
        if not validate_trading_pair(pair):
            raise click.BadParameter(f"无效的交易对格式: {pair}")
        
        if not validate_timeframe(timeframe):
            raise click.BadParameter(f"不支持的时间周期: {timeframe}")
        
        # 验证日期参数
        if start_date and end_date and not is_valid_date_range(start_date, end_date):
            raise click.BadParameter("无效的日期范围")
        
        # 创建输出目录
        output_path = Path(output_dir)
        ensure_directory(output_path)
        
        # 检查现有文件
        train_file = output_path / "train_data.pkl"
        val_file = output_path / "val_data.pkl"
        test_file = output_path / "test_data.pkl"
        
        if not overwrite and any(f.exists() for f in [train_file, val_file, test_file]):
            existing_files = [f.name for f in [train_file, val_file, test_file] if f.exists()]
            if not click.confirm(f"文件 {', '.join(existing_files)} 已存在，是否覆盖？"):
                click.echo("操作已取消")
                return
        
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
        if start_date and end_date:
            start_time = datetime.strptime(start_date, "%Y-%m-%d")
            end_time = datetime.strptime(end_date, "%Y-%m-%d")
            logger.info(f"获取 {start_date} 到 {end_date} 的数据")
        elif start_date:
            start_time = datetime.strptime(start_date, "%Y-%m-%d")
            end_time = datetime.now()
            logger.info(f"获取从 {start_date} 到现在的数据")
        else:
            # 使用 days 参数
            end_time = datetime.now()
            start_time = end_time - timedelta(days=days)
            logger.info(f"获取最近 {days} 天的数据")
        
        # 获取数据
        logger.info(f"开始获取 {pair} {timeframe} K 线数据...")
        click.echo(f"📥 正在下载 {pair} {timeframe} 数据...")
        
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
        click.echo(f"✅ 成功获取 {len(df)} 条数据")
        
        # 转换为 Kronos 格式
        click.echo("🔄 正在转换为 Kronos 格式...")
        symbol = pair.replace('-', '_')  # 将 BTC-USDT 转换为 BTC_USDT
        
        try:
            processed_df = preprocess_for_kronos(df, symbol)
            logger.info(f"数据预处理完成，保留 {len(processed_df)} 条有效记录")
        except Exception as e:
            logger.error(f"数据预处理失败: {e}")
            click.echo(f"❌ 数据预处理失败: {e}")
            return
        
        # 分割数据
        click.echo("📊 正在分割训练/验证/测试数据...")
        split_data = split_data_by_time(processed_df, symbol)
        
        if not split_data:
            click.echo("❌ 数据分割失败，没有生成有效的数据集")
            return
        
        # 保存数据
        click.echo("💾 正在保存 Kronos 格式数据...")
        
        saved_files = []
        for split_name, data in split_data.items():
            file_path = output_path / f"{split_name}_data.pkl"
            
            with open(file_path, 'wb') as f:
                pickle.dump(data, f)
            
            saved_files.append(file_path)
            logger.info(f"保存 {split_name} 数据到: {file_path}")
        
        # 显示结果
        click.echo("\n✅ 数据下载和转换完成！")
        click.echo(f"📁 输出目录: {output_path}")
        click.echo("📄 生成的文件:")
        for file_path in saved_files:
            file_size = file_path.stat().st_size / 1024  # KB
            click.echo(f"  - {file_path.name} ({file_size:.1f} KB)")
        
        click.echo(f"\n🎯 下一步: 使用 'finetune' 命令开始模型微调")
        
    except OKXAPIError as e:
        logger.error(f"OKX API 错误: {e}")
        click.echo(f"❌ OKX API 错误: {e}")
    except Exception as e:
        logger.error(f"下载失败: {e}")
        click.echo(f"❌ 下载失败: {e}")
        if verbose:
            import traceback
            click.echo(traceback.format_exc())