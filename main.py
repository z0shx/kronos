#!/usr/bin/env python3
"""
OKX 交易对预测模型训练平台 - 极简化三步操作
基于 Kronos 的完整工作流程：下载数据 -> 微调模型 -> 预测推理
"""

import sys
import os
import argparse
import asyncio
import logging
import json
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

# 尝试导入 torch，如果不存在则在需要时再导入
try:
    import torch
except ImportError:
    torch = None

# 尝试导入 plotly，如果不存在则在需要时再导入
try:
    import plotly.graph_objects as go
    import plotly.utils
except ImportError:
    go = None
    plotly = None

# 添加 okx_cli 到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'okx_cli'))

from okx_cli.core.config import get_config
from okx_cli.core.async_downloader import OKXAsyncDownloader
from okx_cli.utils.logger import get_logger, setup_logger


def setup_logging(verbose: bool = False):
    """设置日志"""
    level = logging.DEBUG if verbose else logging.INFO
    setup_logger(level=level)
    return get_logger(__name__)


async def step_0_download_data(config_path: str = None, verbose: bool = False, max_records: int = None):
    """
    步骤0：下载数据
    使用异步并发下载器获取 OKX 历史数据
    """
    logger = get_logger(__name__)
    logger.info("🚀 开始执行步骤0：下载数据")
    
    try:
        # 加载配置
        config = get_config(config_path or "config.yaml")
        
        # 获取下载参数（从 download.defaults 配置中获取）
        download_config = config.get_download_config()
        defaults = download_config.get('defaults', {})
        test_mode = download_config.get('test_mode', {})
        
        symbol = defaults.get('symbol', 'BTC-USDT')
        timeframe = defaults.get('timeframe', '1m')
        days = defaults.get('days', 1095)  # 默认3年数据，与配置文件和Gradio应用保持一致
        
        # 处理 max_records 参数
        if max_records is None:
            # 检查是否启用测试模式
            test_mode_enabled = test_mode.get('enabled', False)
            
            if test_mode_enabled:
                max_records = test_mode.get('max_records', 3000)
            else:
                max_records = defaults.get('max_records', None)
        
        # 设置 timeframe 到配置中
        download_config['timeframe'] = timeframe
        
        logger.info(f"📊 下载参数: {symbol}, {timeframe}, {days}天")
        if max_records:
            logger.info(f"🔢 最大记录数限制: {max_records}")
        
        # 创建异步下载器并执行下载
        async with OKXAsyncDownloader(config.to_dict()) as downloader:
            result = await downloader.download_historical_data(
                symbol=symbol,
                days=days,
                max_records=max_records
            )
        
        if result['success']:
            logger.info(f"✅ 数据下载完成!")
            logger.info(f"📁 文件路径: {result['file_path']}")
            logger.info(f"📈 记录数量: {result['total_records']}")
            logger.info(f"⏱️  下载时间: {result['duration']:.2f}秒")
            logger.info(f"🚀 下载速度: {result['records_per_second']:.1f} 条/秒")
            return True
        else:
            logger.error(f"❌ 数据下载失败: {result.get('error', '未知错误')}")
            return False
            
    except Exception as e:
        logger.error(f"❌ 步骤0执行失败: {str(e)}")
        if verbose:
            logger.exception("详细错误信息:")
        return False


def step_1_finetune_model(config_path: str = None, verbose: bool = False):
    """
    步骤1：微调模型
    基于下载的数据微调 Kronos 模型
    """
    import os
    import sys
    import subprocess
    from pathlib import Path
    
    logger = get_logger(__name__)
    logger.info("🔧 开始执行步骤1：微调模型")
    
    try:
        # 添加 finetune 目录到 Python 路径
        finetune_dir = Path(__file__).parent / "finetune"
        if str(finetune_dir) not in sys.path:
            sys.path.insert(0, str(finetune_dir))
        
        # 导入必要的模块
        from finetune.config import Config
        from finetune.csv_data_preprocess import CSVDataPreprocessor
        
        # 初始化配置
        config_instance = Config()
        config_dict = config_instance.__dict__
        
        logger.info("📋 微调配置:")
        config_instance.print_config()
        
        # 检查数据文件是否存在
        csv_data_path = getattr(config_instance, 'csv_data_path', None)
        if csv_data_path is None:
            logger.error("❌ 配置中未找到 csv_data_path")
            return False
        
        # 调整路径：如果路径以 ../ 开头，说明是相对于 finetune 目录的，需要调整为相对于项目根目录
        if csv_data_path.startswith('../'):
            csv_data_path = csv_data_path[3:]  # 移除 '../'
        
        if not Path(csv_data_path).exists():
            logger.error(f"❌ CSV数据文件不存在: {csv_data_path}")
            logger.info("💡 请确保数据文件路径正确")
            return False
        
        logger.info(f"📊 使用CSV数据文件: {csv_data_path}")
        
        # 步骤1: 数据预处理
        logger.info("=" * 60)
        logger.info("📊 步骤1/3: 数据预处理")
        logger.info("=" * 60)
        
        preprocessor = CSVDataPreprocessor(csv_data_path)
        success = preprocessor.run_preprocessing()
        
        if not success:
            logger.error("❌ 数据预处理失败")
            return False
        
        logger.info("✅ 数据预处理完成")
        
        # 检查预处理后的数据文件是否存在
        dataset_path = getattr(config_instance, 'dataset_path', 'data/processed_finetune_datasets')
        # 调整路径：如果路径以 ../ 开头，说明是相对于 finetune 目录的，需要调整为相对于项目根目录
        if dataset_path.startswith('../'):
            dataset_path = dataset_path[3:]  # 移除 '../'
        train_file = Path(dataset_path) / "train_data.pkl"
        val_file = Path(dataset_path) / "val_data.pkl"
        
        if not train_file.exists() or not val_file.exists():
            logger.error(f"❌ 预处理后的数据文件不存在: {train_file}, {val_file}")
            return False
        
        # 步骤2: 训练分词器 (Tokenizer)
        logger.info("=" * 60)
        logger.info("🔤 步骤2/3: 训练分词器")
        logger.info("=" * 60)
        
        # 检查是否有GPU可用
        gpu_count = 0
        if torch is not None:
            try:
                gpu_count = torch.cuda.device_count()
            except Exception:
                gpu_count = 0
        if gpu_count == 0:
            logger.warning("⚠️  未检测到GPU，将使用CPU训练（速度较慢）")
            # 单GPU/CPU训练
            from finetune.train_tokenizer import main as train_tokenizer_main
            train_tokenizer_main(config_dict)
        else:
            logger.info(f"🚀 检测到 {gpu_count} 个GPU，使用分布式训练")
            # 使用 torchrun 进行分布式训练
            tokenizer_cmd = [
                "torchrun", 
                "--standalone", 
                f"--nproc_per_node={gpu_count}",
                str(finetune_dir / "train_tokenizer.py")
            ]
            
            result = subprocess.run(
                tokenizer_cmd, 
                cwd=str(finetune_dir),
                capture_output=True, 
                text=True
            )
            
            if result.returncode != 0:
                logger.error("❌ 分词器训练失败")
                logger.error(f"错误输出: {result.stderr}")
                return False
        
        logger.info("✅ 分词器训练完成")
        
        # 检查分词器是否训练成功
        tokenizer_path = getattr(config_instance, 'finetuned_tokenizer_path', 'checkpoints/finetune/tokenizer')
        if not Path(tokenizer_path).exists():
            logger.error(f"❌ 训练后的分词器不存在: {tokenizer_path}")
            return False
        
        # 步骤3: 训练预测器 (Predictor)
        logger.info("=" * 60)
        logger.info("🔮 步骤3/3: 训练预测器")
        logger.info("=" * 60)
        
        if gpu_count == 0:
            logger.warning("⚠️  未检测到GPU，将使用CPU训练（速度较慢）")
            # 单GPU/CPU训练
            from finetune.train_predictor import main as train_predictor_main
            train_predictor_main(config_dict)
        else:
            logger.info(f"🚀 使用 {gpu_count} 个GPU进行分布式训练")
            # 使用 torchrun 进行分布式训练
            predictor_cmd = [
                "torchrun", 
                "--standalone", 
                f"--nproc_per_node={gpu_count}",
                str(finetune_dir / "train_predictor.py")
            ]
            
            result = subprocess.run(
                predictor_cmd, 
                cwd=str(finetune_dir),
                capture_output=True, 
                text=True
            )
            
            if result.returncode != 0:
                logger.error("❌ 预测器训练失败")
                logger.error(f"错误输出: {result.stderr}")
                return False
        
        logger.info("✅ 预测器训练完成")
        
        # 检查预测器是否训练成功
        predictor_path = getattr(config_instance, 'finetuned_predictor_path', 'checkpoints/finetune/predictor')
        if not Path(predictor_path).exists():
            logger.error(f"❌ 训练后的预测器不存在: {predictor_path}")
            return False
        
        # 微调完成
        logger.info("=" * 60)
        logger.info("🎉 微调流程全部完成!")
        logger.info("=" * 60)
        logger.info(f"📁 分词器保存路径: {tokenizer_path}")
        logger.info(f"📁 预测器保存路径: {predictor_path}")
        logger.info("💡 现在可以执行步骤2进行预测: python main.py --step=2")
        
        return True
        
    except ImportError as e:
        logger.error(f"❌ 导入模块失败: {str(e)}")
        logger.error("💡 请确保 finetune 目录下的所有依赖都已正确安装")
        if verbose:
            logger.exception("详细错误信息:")
        return False
    except Exception as e:
        logger.error(f"❌ 步骤1执行失败: {str(e)}")
        if verbose:
            logger.exception("详细错误信息:")
        return False


async def _check_and_update_data(df, data_file, symbol, timeframe, config, logger, verbose=False):
    """
    检查数据是否为最新，如果不是则使用OKX API获取增量数据并更新CSV文件
    
    Args:
        df: 当前数据DataFrame
        data_file: 数据文件路径
        symbol: 交易对符号
        timeframe: 时间颗粒度
        config: 配置对象
        logger: 日志记录器
        verbose: 是否启用详细日志
    
    Returns:
        更新后的DataFrame，如果无需更新则返回None
    """
    try:
        # 获取最新的时间戳（最大值）
        last_timestamp = df['timestamps'].max()
        current_time = datetime.now()
        
        # 根据时间颗粒度计算时间间隔
        timeframe_minutes = {
            '1m': 1, '3m': 3, '5m': 5, '15m': 15, '30m': 30,
            '1H': 60, '2H': 120, '4H': 240, '6H': 360, '12H': 720, '1D': 1440
        }
        
        interval_minutes = timeframe_minutes.get(timeframe, 1)
        time_diff = current_time - last_timestamp
        
        # 如果时间差小于2个时间间隔，认为数据是最新的
        threshold_minutes = interval_minutes * 2
        if time_diff.total_seconds() / 60 < threshold_minutes:
            logger.info(f"✅ 数据已是最新，最后时间戳: {last_timestamp}")
            return None
        
        logger.info(f"⚠️  数据需要更新，最后时间戳: {last_timestamp}")
        logger.info(f"📅 当前时间: {current_time}")
        logger.info(f"⏰ 时间差: {time_diff}")
        
        # 使用OKX API获取增量数据
        logger.info("🔄 开始获取增量数据...")
        
        # 计算需要获取的数据起始时间戳（从最后时间戳的下一个间隔开始）
        start_timestamp = last_timestamp + timedelta(minutes=interval_minutes)
        start_timestamp_ms = int(start_timestamp.timestamp() * 1000)
        
        # 创建OKX下载器实例
        async with OKXAsyncDownloader(config.to_dict()) as downloader:
            # 获取增量数据
            new_data = await _fetch_incremental_data(
                downloader, symbol, timeframe, start_timestamp_ms, current_time, logger, verbose
            )
            
            if not new_data:
                logger.info("ℹ️  没有新数据需要更新")
                return None
            
            # 将新数据转换为DataFrame
            new_df = pd.DataFrame(new_data)
            new_df['timestamps'] = pd.to_datetime(new_df['timestamps'])
            
            logger.info(f"📥 获取到 {len(new_df)} 条新数据")
            
            # 合并数据
            updated_df = pd.concat([df, new_df], ignore_index=True)
            updated_df = updated_df.sort_values('timestamps').reset_index(drop=True)
            
            # 去重（基于时间戳）
            updated_df = updated_df.drop_duplicates(subset=['timestamps'], keep='last').reset_index(drop=True)
            
            # 保存更新后的数据到CSV文件
            updated_df.to_csv(data_file, index=False)
            logger.info(f"💾 数据已更新并保存到: {data_file}")
            
            return updated_df
            
    except Exception as e:
        logger.error(f"❌ 数据更新失败: {str(e)}")
        if verbose:
            logger.exception("详细错误信息:")
        return None


async def _fetch_incremental_data(downloader, symbol, timeframe, start_timestamp_ms, end_time, logger, verbose=False):
    """
    使用OKX API获取增量数据
    
    Args:
        downloader: OKX下载器实例
        symbol: 交易对符号
        timeframe: 时间颗粒度
        start_timestamp_ms: 开始时间戳（毫秒）
        end_time: 结束时间
        logger: 日志记录器
        verbose: 是否启用详细日志
    
    Returns:
        新数据列表
    """
    try:
        all_new_data = []
        current_timestamp_ms = start_timestamp_ms
        end_timestamp_ms = int(end_time.timestamp() * 1000)
        
        # 批量大小（OKX API限制）
        batch_size = 100
        max_requests = 10  # 限制最大请求数，避免获取过多数据
        request_count = 0
        
        while current_timestamp_ms < end_timestamp_ms and request_count < max_requests:
            # 使用after参数获取从指定时间戳开始的数据
            url = f"{downloader.base_url}{downloader.endpoint}"
            params = {
                "instId": symbol,
                "bar": timeframe,
                "limit": batch_size,
                "after": str(current_timestamp_ms)  # 使用after参数获取指定时间之后的数据
            }
            
            if verbose:
                logger.info(f"🔍 请求参数: {params}")
            
            try:
                # 速率限制
                await downloader.rate_limiter.acquire()
                
                # 发送请求
                async with downloader.session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        
                        if data.get("code") == "0" and data.get("data"):
                            # 转换数据格式
                            batch_data = downloader._convert_okx_data(data["data"])
                            
                            if batch_data:
                                all_new_data.extend(batch_data)
                                
                                # 更新时间戳为最新获取的数据的时间戳
                                last_item_timestamp = batch_data[-1]['timestamps']
                                if isinstance(last_item_timestamp, pd.Timestamp):
                                    current_timestamp_ms = int(last_item_timestamp.timestamp() * 1000)
                                else:
                                    current_timestamp_ms = int(pd.to_datetime(last_item_timestamp).timestamp() * 1000)
                                
                                if verbose:
                                    logger.info(f"📊 获取到 {len(batch_data)} 条数据，最新时间戳: {last_item_timestamp}")
                                
                                # 如果返回的数据少于批量大小，说明已经获取完所有数据
                                if len(batch_data) < batch_size:
                                    break
                            else:
                                break
                        else:
                            logger.warning(f"API返回错误: {data}")
                            break
                    else:
                        logger.warning(f"HTTP错误 {response.status}: {await response.text()}")
                        break
                        
            except Exception as e:
                logger.error(f"请求失败: {str(e)}")
                break
            
            request_count += 1
            
            # 添加小延迟避免过于频繁的请求
            await asyncio.sleep(0.1)
        
        logger.info(f"📈 总共获取到 {len(all_new_data)} 条增量数据")
        return all_new_data
        
    except Exception as e:
        logger.error(f"❌ 增量数据获取失败: {str(e)}")
        if verbose:
            logger.exception("详细错误信息:")
        return []


async def step_2_predict(config_path: str = None, verbose: bool = False, timeframe: str = '1m', pred_len: int = 120):
    """
    步骤2：预测模块
    使用微调后的模型进行价格预测
    
    Args:
        config_path: 配置文件路径
        verbose: 是否启用详细日志
        timeframe: 时间颗粒度 (1m, 3m, 5m, 15m, 30m, 1H, 2H, 4H, 6H, 12H, 1D)
        pred_len: 预测长度（预测多少个时间点）
    """
    logger = get_logger(__name__)
    logger.info("🔮 开始执行步骤2：预测模块")
    logger.info(f"⚙️  预测参数: 颗粒度={timeframe}, 预测长度={pred_len}")
    
    try:
        # 加载配置
        config = get_config(config_path or "okx_cli/config.yaml")
        
        # 导入必要的模块
        import pandas as pd
        import numpy as np
        import torch
        from datetime import datetime
        from pathlib import Path
        import json
        
        # 导入 Kronos 模型
        from model import KronosTokenizer, Kronos, KronosPredictor
        
        logger.info("📋 加载配置和模型...")
        
        # 模型路径配置
        tokenizer_path = "finetune/checkpoints/finetune/tokenizer/checkpoints/best_model"
        predictor_path = "finetune/checkpoints/finetune/predictor/checkpoints/best_model"
        
        # 检查模型文件是否存在
        if not Path(tokenizer_path).exists():
            logger.error(f"❌ 微调后的分词器不存在: {tokenizer_path}")
            logger.info("💡 请先运行 python main.py --step=1 进行模型微调")
            return False
            
        if not Path(predictor_path).exists():
            logger.error(f"❌ 微调后的预测器不存在: {predictor_path}")
            logger.info("💡 请先运行 python main.py --step=1 进行模型微调")
            return False
        
        # 根据时间颗粒度动态选择数据文件路径
        # 获取下载配置中的交易对信息
        download_config = config.get_download_config()
        defaults = download_config.get('defaults', {})
        symbol = defaults.get('symbol', 'ETH-USDT')
        days = defaults.get('days', 1095)
        
        # 构建数据文件路径
        data_file = f"data/processed_datasets/{symbol}_{timeframe}_{days}days.csv"
        if not Path(data_file).exists():
            logger.error(f"❌ 数据文件不存在: {data_file}")
            logger.info(f"💡 请先运行 python main.py --step=0 下载 {symbol} {timeframe} 数据")
            return False
        
        logger.info("📊 加载历史数据...")
        
        # 加载数据
        df = pd.read_csv(data_file)
        logger.info(f"📈 数据加载完成，共 {len(df)} 条记录")
        
        # 数据预处理
        df['timestamps'] = pd.to_datetime(df['timestamps'])
        df = df.sort_values('timestamps').reset_index(drop=True)
        
        # 检查数据是否需要更新
        logger.info("🔍 检查数据是否为最新...")
        updated_df = await _check_and_update_data(df, data_file, symbol, timeframe, config, logger, verbose)
        if updated_df is not None:
            df = updated_df
            logger.info(f"📈 数据更新完成，当前共 {len(df)} 条记录")
        
        # 预测参数配置 - 使用微调时的配置参数
        # 导入微调配置以确保参数一致性
        from finetune.config import Config as FinetuneConfig
        finetune_config = FinetuneConfig()
        lookback_window = finetune_config.lookback_window  # 使用微调时的 lookback_window (512)
        predict_window = pred_len  # 使用传入的预测长度参数
        
        logger.info(f"🔧 预测参数: timeframe={timeframe}, lookback_window={lookback_window}, predict_window={predict_window}")
        
        # 确保有足够的历史数据
        if len(df) < lookback_window:
            logger.error(f"❌ 历史数据不足，需要至少 {lookback_window} 条记录，当前只有 {len(df)} 条")
            return False
        
        # 准备输入数据（使用最新的历史数据）
        x_df = df.tail(lookback_window)[['open', 'high', 'low', 'close', 'volume', 'amount']].copy()
        x_timestamp = df.tail(lookback_window)['timestamps'].copy()
        
        # 根据时间颗粒度生成正确的时间间隔
        def get_time_delta_and_freq(timeframe):
            """根据时间颗粒度返回时间间隔和频率字符串"""
            timeframe_map = {
                '1m': (pd.Timedelta(minutes=1), '1min'),
                '3m': (pd.Timedelta(minutes=3), '3min'),
                '5m': (pd.Timedelta(minutes=5), '5min'),
                '15m': (pd.Timedelta(minutes=15), '15min'),
                '30m': (pd.Timedelta(minutes=30), '30min'),
                '1H': (pd.Timedelta(hours=1), '1H'),
                '2H': (pd.Timedelta(hours=2), '2H'),
                '4H': (pd.Timedelta(hours=4), '4H'),
                '6H': (pd.Timedelta(hours=6), '6H'),
                '12H': (pd.Timedelta(hours=12), '12H'),
                '1D': (pd.Timedelta(days=1), '1D'),
            }
            return timeframe_map.get(timeframe, (pd.Timedelta(minutes=1), '1min'))
        
        # 生成未来时间戳（基于最后一个时间戳）
        last_timestamp = df['timestamps'].iloc[-1]
        time_delta, freq_str = get_time_delta_and_freq(timeframe)
        
        future_timestamps = pd.date_range(
            start=last_timestamp + time_delta,
            periods=predict_window,
            freq=freq_str
        )
        
        # 将 DatetimeIndex 转换为 Series（calc_time_stamps 函数需要）
        y_timestamp = pd.Series(future_timestamps)
        
        logger.info(f"📅 预测时间范围: {future_timestamps[0]} 到 {future_timestamps[-1]}")
        
        # 检查GPU可用性
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        logger.info(f"🖥️  使用设备: {device}")
        
        logger.info("🤖 加载微调后的模型...")
        
        # 加载微调后的分词器和模型
        try:
            tokenizer = KronosTokenizer.from_pretrained(tokenizer_path)
            model = Kronos.from_pretrained(predictor_path)
            logger.info("✅ 模型加载成功")
        except Exception as e:
            logger.error(f"❌ 模型加载失败: {str(e)}")
            # 尝试使用预训练模型作为备选
            logger.info("🔄 尝试使用预训练模型...")
            try:
                tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
                model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
                logger.warning("⚠️  使用预训练模型进行预测（非微调模型）")
            except Exception as e2:
                logger.error(f"❌ 预训练模型加载也失败: {str(e2)}")
                return False
        
        # 创建预测器
        predictor = KronosPredictor(
            model=model, 
            tokenizer=tokenizer, 
            device=device, 
            max_context=lookback_window
        )
        
        logger.info("🔮 开始进行价格预测...")
        
        # 执行预测
        pred_df = predictor.predict(
            df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=predict_window,
            T=1.0,
            top_p=0.9,
            sample_count=1,
            verbose=verbose
        )
        
        logger.info("✅ 预测完成!")
        
        # 保存预测结果
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存为CSV
        csv_file = f"data/predictions/prediction_{timestamp_str}.csv"
        pred_df.to_csv(csv_file, index=False)
        logger.info(f"💾 预测结果已保存到: {csv_file}")
        
        # 保存为JSON（包含元数据）
        json_file = f"data/predictions/prediction_{timestamp_str}.json"
        prediction_data = {
            "metadata": {
                "timestamp": timestamp_str,
                "model_type": "Kronos",
                "tokenizer_path": tokenizer_path,
                "predictor_path": predictor_path,
                "data_source": data_file,
                "timeframe": timeframe,
                "symbol": symbol,
                "lookback_window": lookback_window,
                "predict_window": predict_window,
                "device": device,
                "prediction_start": future_timestamps[0].isoformat(),
                "prediction_end": future_timestamps[-1].isoformat()
            },
            "predictions": pred_df.to_dict('records')
        }
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(prediction_data, f, indent=2, ensure_ascii=False)
        logger.info(f"📋 预测元数据已保存到: {json_file}")
        
        # 显示预测结果摘要
        logger.info("=" * 60)
        logger.info("📊 预测结果摘要")
        logger.info("=" * 60)
        logger.info(f"📈 预测价格范围:")
        logger.info(f"   开盘价: {pred_df['open'].min():.4f} - {pred_df['open'].max():.4f}")
        logger.info(f"   最高价: {pred_df['high'].min():.4f} - {pred_df['high'].max():.4f}")
        logger.info(f"   最低价: {pred_df['low'].min():.4f} - {pred_df['low'].max():.4f}")
        logger.info(f"   收盘价: {pred_df['close'].min():.4f} - {pred_df['close'].max():.4f}")
        logger.info(f"📊 预测交易量范围: {pred_df['volume'].min():.2f} - {pred_df['volume'].max():.2f}")
        
        # 显示最近几个预测点
        logger.info("🔮 前5个预测点:")
        for i in range(min(5, len(pred_df))):
            row = pred_df.iloc[i]
            timestamp = future_timestamps[i]
            logger.info(f"   {timestamp.strftime('%Y-%m-%d %H:%M')} | "
                       f"开:{row['open']:.4f} 高:{row['high']:.4f} "
                       f"低:{row['low']:.4f} 收:{row['close']:.4f}")
        
        logger.info("=" * 60)
        logger.info("🎉 预测任务完成!")
        logger.info(f"📁 结果文件: {csv_file}")
        logger.info(f"📋 元数据文件: {json_file}")
        logger.info("=" * 60)
        
        return True
        
    except ImportError as e:
        logger.error(f"❌ 导入模块失败: {str(e)}")
        logger.error("💡 请确保 Kronos 模型模块已正确安装")
        if verbose:
            logger.exception("详细错误信息:")
        return False
    except Exception as e:
        logger.error(f"❌ 步骤2执行失败: {str(e)}")
        if verbose:
            logger.exception("详细错误信息:")
        return False


def step_3_generate_charts(config_path: str = None, verbose: bool = False, prediction_file: str = None):
    """
    步骤3：生成图表
    基于预测结果生成交互式 K 线图表
    """
    logger = get_logger(__name__)
    logger.info("📊 开始执行步骤3：生成图表")
    
    try:
        # 检查 plotly 是否可用
        if go is None or plotly is None:
            logger.error("❌ plotly 库未安装，无法生成图表")
            logger.info("💡 请运行: pip install plotly")
            return False
        
        # 创建图表输出目录
        charts_dir = Path("data/charts")
        charts_dir.mkdir(parents=True, exist_ok=True)
        
        # 获取预测结果文件列表
        predictions_dir = Path("data/predictions")
        if not predictions_dir.exists():
            logger.error("❌ 预测结果目录不存在: data/predictions/")
            logger.info("💡 请先运行 python main.py --step=2 生成预测结果")
            return False
        
        # 如果指定了特定文件，只处理该文件
        if prediction_file:
            json_files = [Path(prediction_file)]
            if not json_files[0].exists():
                logger.error(f"❌ 指定的预测文件不存在: {prediction_file}")
                return False
        else:
            # 获取所有 JSON 预测文件
            json_files = list(predictions_dir.glob("*.json"))
            if not json_files:
                logger.error("❌ 未找到预测结果文件")
                logger.info("💡 请先运行 python main.py --step=2 生成预测结果")
                return False
        
        logger.info(f"📁 找到 {len(json_files)} 个预测结果文件")
        
        # 处理每个预测文件
        for json_file in json_files:
            logger.info(f"📊 处理预测文件: {json_file.name}")
            
            try:
                # 读取预测结果
                with open(json_file, 'r', encoding='utf-8') as f:
                    prediction_data = json.load(f)
                
                metadata = prediction_data.get('metadata', {})
                predictions = prediction_data.get('predictions', [])
                
                if not predictions:
                    logger.warning(f"⚠️  预测文件 {json_file.name} 中没有预测数据")
                    continue
                
                # 读取历史数据
                data_source = metadata.get('data_source', '')
                if not data_source or not Path(data_source).exists():
                    logger.warning(f"⚠️  历史数据文件不存在: {data_source}")
                    continue
                
                logger.info(f"📈 读取历史数据: {data_source}")
                historical_df = pd.read_csv(data_source)
                historical_df['timestamps'] = pd.to_datetime(historical_df['timestamps'])
                
                # 转换预测数据为 DataFrame
                pred_df = pd.DataFrame(predictions)
                
                # 生成预测时间戳
                lookback_window = metadata.get('lookback_window', 512)
                predict_window = metadata.get('predict_window', len(predictions))
                timeframe = metadata.get('timeframe', '1m')
                
                # 计算时间间隔
                time_interval = _calculate_time_interval(timeframe)
                
                # 使用最后的历史数据点作为起始点
                if len(historical_df) >= lookback_window:
                    last_historical_timestamp = historical_df['timestamps'].iloc[-1]
                    pred_timestamps = pd.date_range(
                        start=last_historical_timestamp + time_interval,
                        periods=len(pred_df),
                        freq=time_interval
                    )
                else:
                    logger.warning("⚠️  历史数据不足，使用默认时间戳")
                    pred_timestamps = pd.date_range(
                        start=datetime.now(),
                        periods=len(pred_df),
                        freq=time_interval
                    )
                
                # 生成图表
                chart_fig = _create_prediction_chart(
                    historical_df=historical_df,
                    pred_df=pred_df,
                    pred_timestamps=pred_timestamps,
                    lookback_window=lookback_window,
                    metadata=metadata
                )
                
                # 保存图表为 JPG 格式
                chart_filename = f"chart_{json_file.stem}.jpg"
                chart_path = charts_dir / chart_filename
                
                # 使用 plotly 的 to_image 方法保存为 JPG
                chart_fig.write_image(
                    str(chart_path),
                    format="jpeg",
                    width=1200,
                    height=600,
                    scale=2  # 提高图片质量
                )
                
                logger.info(f"✅ 图表已保存: {chart_path}")
                
            except Exception as e:
                logger.error(f"❌ 处理文件 {json_file.name} 时出错: {str(e)}")
                if verbose:
                    logger.exception("详细错误信息:")
                continue
        
        logger.info("=" * 60)
        logger.info("🎉 图表生成完成!")
        logger.info(f"📁 图表目录: {charts_dir}")
        logger.info("💡 JPG 图片已保存，可以使用图片查看器打开")
        logger.info("=" * 60)
        
        return True
        
    except Exception as e:
        logger.error(f"❌ 步骤3执行失败: {str(e)}")
        if verbose:
            logger.exception("详细错误信息:")
        return False


def _calculate_time_interval(timeframe: str) -> timedelta:
    """计算时间间隔"""
    timeframe_map = {
        '1m': timedelta(minutes=1),
        '3m': timedelta(minutes=3),
        '5m': timedelta(minutes=5),
        '15m': timedelta(minutes=15),
        '30m': timedelta(minutes=30),
        '1H': timedelta(hours=1),
        '2H': timedelta(hours=2),
        '4H': timedelta(hours=4),
        '6H': timedelta(hours=6),
        '12H': timedelta(hours=12),
        '1D': timedelta(days=1)
    }
    return timeframe_map.get(timeframe, timedelta(minutes=1))


async def step_4_execute_trading(config_path: str = None, verbose: bool = False, trading_mode: str = "simulation", strategy: str = "trend_following"):
    """
    步骤4：执行交易
    基于预测结果执行交易策略，支持模拟交易和实盘交易
    """
    logger = get_logger(__name__)
    logger.info("💹 开始执行步骤4：交易执行")
    
    try:
        # 导入交易相关模块
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'gradio'))
        from core.trading.executor import execute_trading_workflow, TradingConfig
        
        # 加载配置
        config = get_config(config_path or "config.yaml")
        
        # 创建交易配置
        trading_config = TradingConfig(
            trading_mode=trading_mode,
            strategy=strategy,
            initial_balance=10000.0,
            commission_rate=0.001,
            max_position_size=0.8,
            stop_loss_pct=0.05,
            take_profit_pct=0.1,
            max_loss_pct=0.2,
            risk_ratio=0.02,
            symbol="BTC-USDT",
            leverage=1.0
        )
        
        logger.info(f"🎯 交易模式: {trading_mode}")
        logger.info(f"📊 交易策略: {strategy}")
        logger.info(f"💰 初始资金: ${trading_config.initial_balance:.2f}")
        
        # 执行交易工作流
        result = await execute_trading_workflow(trading_config)
        
        if result.success:
            logger.info("=" * 60)
            logger.info("📊 交易执行完成 - 最终报告")
            logger.info("=" * 60)
            logger.info(f"💰 初始资金: ${result.initial_balance:.2f}")
            logger.info(f"💰 当前余额: ${result.final_balance:.2f}")
            logger.info(f"📈 总价值: ${result.total_value:.2f}")
            logger.info(f"💹 总盈亏: ${result.total_pnl:.2f} ({result.total_pnl_pct:.2f}%)")
            logger.info(f"🔄 总交易次数: {result.total_trades}")
            logger.info(f"✅ 成功交易: {result.successful_trades}")
            logger.info(f"📊 成功率: {result.success_rate:.1f}%")
            logger.info(f"📁 交易报告已保存: {result.report_file}")
            logger.info("=" * 60)
            return True
        else:
            logger.error(f"❌ 交易执行失败: {result.error_message}")
            return False
        
    except Exception as e:
        logger.error(f"❌ 步骤4执行失败: {str(e)}")
        if verbose:
            logger.exception("详细错误信息:")
        return False


def _create_prediction_chart(historical_df, pred_df, pred_timestamps, lookback_window, metadata):
    """创建预测图表"""
    # 获取用于显示的历史数据（最后 lookback_window 个点）
    display_historical = historical_df.tail(lookback_window).copy()
    
    # 创建图表
    fig = go.Figure()
    
    # 添加历史数据（蜡烛图）
    fig.add_trace(go.Candlestick(
        x=display_historical['timestamps'],
        open=display_historical['open'],
        high=display_historical['high'],
        low=display_historical['low'],
        close=display_historical['close'],
        name=f'历史数据 ({len(display_historical)} 个点)',
        increasing_line_color='#26A69A',
        decreasing_line_color='#EF5350'
    ))
    
    # 添加预测数据（蜡烛图）
    fig.add_trace(go.Candlestick(
        x=pred_timestamps,
        open=pred_df['open'],
        high=pred_df['high'],
        low=pred_df['low'],
        close=pred_df['close'],
        name=f'预测数据 ({len(pred_df)} 个点)',
        increasing_line_color='#66BB6A',
        decreasing_line_color='#FF7043'
    ))
    
    # 获取元数据信息
    symbol = metadata.get('symbol', 'Unknown')
    timeframe = metadata.get('timeframe', '1m')
    model_type = metadata.get('model_type', 'Kronos')
    timestamp = metadata.get('timestamp', 'Unknown')
    
    # 更新布局
    fig.update_layout(
        title=f'{model_type} 金融预测结果 - {symbol} ({timeframe}) - {timestamp}',
        xaxis_title='时间',
        yaxis_title='价格',
        template='plotly_white',
        height=600,
        width=1200,  # 设置宽度以确保图片质量
        showlegend=True,
        xaxis=dict(
            rangeslider_visible=False,
            type='date'
        )
    )
    
    # 添加注释
    fig.add_annotation(
        text=f"模型: {model_type}<br>交易对: {symbol}<br>时间框架: {timeframe}<br>历史窗口: {lookback_window}<br>预测长度: {len(pred_df)}",
        xref="paper", yref="paper",
        x=0.02, y=0.98,
        xanchor="left", yanchor="top",
        showarrow=False,
        font=dict(size=10),
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor="rgba(0,0,0,0.2)",
        borderwidth=1
    )
    
    # 返回 plotly 图表对象而不是 HTML
    return fig


def main():
    """主入口函数"""
    parser = argparse.ArgumentParser(
        description="OKX 交易对预测模型训练平台 - 极简化三步操作",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python main.py --step=0          # 下载数据
  python main.py --step=1          # 微调模型
  python main.py --step=2          # 预测推理
  python main.py --step=3          # 生成图表
  python main.py --step=4          # 执行交易
  python main.py --step=0 -v       # 详细日志模式
  python main.py --step=0 -c custom_config.yaml  # 自定义配置文件
  python main.py --step=2 --timeframe=1H --pred-len=48  # 1小时颗粒度，预测48个点
  python main.py --step=3 --prediction-file=data/predictions/prediction_xxx.json  # 生成指定文件的图表
  python main.py --step=4 --trading-mode=simulation --strategy=trend_following  # 模拟交易，趋势跟踪策略

五步工作流程:
  步骤0: 异步并发下载 OKX 历史数据
  步骤1: 基于下载数据微调 Kronos 模型  
  步骤2: 使用微调模型进行价格预测
  步骤3: 基于预测结果生成交互式图表
  步骤4: 基于预测结果执行交易策略
  
步骤2专用参数:
  --timeframe: 时间颗粒度 (1m, 3m, 5m, 15m, 30m, 1H, 2H, 4H, 6H, 12H, 1D)
  --pred-len:  预测长度，即预测多少个时间点 (默认: 120)
  
步骤3专用参数:
  --prediction-file: 指定预测结果文件路径 (默认处理所有文件)
  
步骤4专用参数:
  --trading-mode: 交易模式 (simulation=模拟交易, live=实盘交易，默认: simulation)
  --strategy:     交易策略 (trend_following=趋势跟踪, mean_reversion=均值回归，默认: trend_following)
        """
    )
    
    parser.add_argument(
        '--step', 
        type=int, 
        choices=[0, 1, 2, 3, 4], 
        required=True,
        help='执行步骤: 0=下载数据, 1=微调模型, 2=预测推理, 3=生成图表, 4=执行交易'
    )
    
    parser.add_argument(
        '-c', '--config',
        type=str,
        default=None,
        help='配置文件路径 (默认: okx_cli/config.yaml)'
    )
    
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='启用详细日志输出'
    )
    
    parser.add_argument(
        '--max-records',
        type=int,
        default=None,
        help='最大记录数限制 (用于测试，如 3000)'
    )
    
    # 步骤2专用参数
    parser.add_argument(
        '--timeframe', '--granularity',
        type=str,
        default='1m',
        choices=['1m', '3m', '5m', '15m', '30m', '1H', '2H', '4H', '6H', '12H', '1D'],
        help='时间颗粒度 (仅用于步骤2预测，默认: 1m)'
    )
    
    parser.add_argument(
        '--pred-len', '--prediction-length',
        type=int,
        default=120,
        help='预测长度，即预测多少个时间点 (仅用于步骤2预测，默认: 120)'
    )
    
    # 步骤3专用参数
    parser.add_argument(
        '--prediction-file',
        type=str,
        default=None,
        help='指定预测结果文件路径 (仅用于步骤3图表生成，默认处理所有文件)'
    )
    
    # 步骤4专用参数
    parser.add_argument(
        '--trading-mode',
        type=str,
        default='simulation',
        choices=['simulation', 'live'],
        help='交易模式 (仅用于步骤4交易执行，默认: simulation)'
    )
    
    parser.add_argument(
        '--strategy',
        type=str,
        default='trend_following',
        choices=['trend_following', 'mean_reversion'],
        help='交易策略 (仅用于步骤4交易执行，默认: trend_following)'
    )
    
    args = parser.parse_args()
    
    # 设置日志
    logger = setup_logging(args.verbose)
    
    # 显示启动信息
    logger.info("=" * 60)
    logger.info("🚀 OKX 交易对预测模型训练平台")
    logger.info("=" * 60)
    logger.info(f"📋 执行步骤: {args.step}")
    logger.info(f"📁 配置文件: {args.config or 'okx_cli/config.yaml'}")
    logger.info(f"📝 详细日志: {'启用' if args.verbose else '禁用'}")
    logger.info("=" * 60)
    
    # 执行对应步骤
    success = False
    
    if args.step == 0:
        # 步骤0：下载数据（异步）
        success = asyncio.run(step_0_download_data(args.config, args.verbose, args.max_records))
    elif args.step == 1:
        # 步骤1：微调模型
        success = step_1_finetune_model(args.config, args.verbose)
    elif args.step == 2:
        # 步骤2：预测推理（异步）
        success = asyncio.run(step_2_predict(args.config, args.verbose, args.timeframe, args.pred_len))
    elif args.step == 3:
        # 步骤3：生成图表
        success = step_3_generate_charts(args.config, args.verbose, args.prediction_file)
    elif args.step == 4:
        # 步骤4：执行交易（异步）
        success = asyncio.run(step_4_execute_trading(args.config, args.verbose, args.trading_mode, args.strategy))
    
    # 显示结果
    logger.info("=" * 60)
    if success:
        logger.info(f"✅ 步骤{args.step}执行成功!")
        if args.step < 4:
            logger.info(f"💡 下一步: python main.py --step={args.step + 1}")
        elif args.step == 4:
            logger.info("🎉 完整工作流程已完成！")
    else:
        logger.error(f"❌ 步骤{args.step}执行失败!")
        sys.exit(1)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()