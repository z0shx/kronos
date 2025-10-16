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
from pathlib import Path

# 尝试导入 torch，如果不存在则在需要时再导入
try:
    import torch
except ImportError:
    torch = None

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
        days = defaults.get('days', 30)
        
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


def step_2_predict(config_path: str = None, verbose: bool = False):
    """
    步骤2：预测模块
    使用微调后的模型进行价格预测
    """
    logger = get_logger(__name__)
    logger.info("🔮 开始执行步骤2：预测模块")
    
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
        
        # 数据文件路径
        data_file = "data/processed_datasets/ETH-USDT_1m_1095days.csv"
        if not Path(data_file).exists():
            logger.error(f"❌ 数据文件不存在: {data_file}")
            logger.info("💡 请先运行 python main.py --step=0 下载数据")
            return False
        
        logger.info("📊 加载历史数据...")
        
        # 加载数据
        df = pd.read_csv(data_file)
        logger.info(f"📈 数据加载完成，共 {len(df)} 条记录")
        
        # 数据预处理
        df['timestamps'] = pd.to_datetime(df['timestamps'])
        df = df.sort_values('timestamps').reset_index(drop=True)
        
        # 预测参数配置
        lookback_window = config.get('model', {}).get('finetune', {}).get('lookback_window', 512)
        predict_window = config.get('model', {}).get('finetune', {}).get('predict_window', 120)
        
        logger.info(f"🔧 预测参数: lookback_window={lookback_window}, predict_window={predict_window}")
        
        # 确保有足够的历史数据
        if len(df) < lookback_window:
            logger.error(f"❌ 历史数据不足，需要至少 {lookback_window} 条记录，当前只有 {len(df)} 条")
            return False
        
        # 准备输入数据（使用最新的历史数据）
        x_df = df.tail(lookback_window)[['open', 'high', 'low', 'close', 'volume', 'amount']].copy()
        x_timestamp = df.tail(lookback_window)['timestamps'].copy()
        
        # 生成未来时间戳（基于最后一个时间戳）
        last_timestamp = df['timestamps'].iloc[-1]
        future_timestamps = pd.date_range(
            start=last_timestamp + pd.Timedelta(minutes=1),
            periods=predict_window,
            freq='1min'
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
  python main.py --step=0 -v       # 详细日志模式
  python main.py --step=0 -c custom_config.yaml  # 自定义配置文件

三步工作流程:
  步骤0: 异步并发下载 OKX 历史数据
  步骤1: 基于下载数据微调 Kronos 模型  
  步骤2: 使用微调模型进行价格预测
        """
    )
    
    parser.add_argument(
        '--step', 
        type=int, 
        choices=[0, 1, 2], 
        required=True,
        help='执行步骤: 0=下载数据, 1=微调模型, 2=预测推理'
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
        # 步骤2：预测推理
        success = step_2_predict(args.config, args.verbose)
    
    # 显示结果
    logger.info("=" * 60)
    if success:
        logger.info(f"✅ 步骤{args.step}执行成功!")
        if args.step < 2:
            logger.info(f"💡 下一步: python main.py --step={args.step + 1}")
    else:
        logger.error(f"❌ 步骤{args.step}执行失败!")
        sys.exit(1)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()