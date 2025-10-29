"""
Kronos 数据处理器 - 集成微调数据预处理功能
基于 finetune/csv_data_preprocess.py 实现
"""
import os
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple, Callable
from pathlib import Path
import asyncio
from tqdm import tqdm

from utils.logger.logger import get_logger

logger = get_logger("core.data_processor")


class KronosDataProcessor:
    """Kronos 数据处理器 - 将下载的CSV数据转换为微调格式"""
    
    def __init__(self, data_dir: str = None, qlib_dir: str = None):
        """
        初始化数据处理器
        
        Args:
            data_dir: 原始数据目录
            qlib_dir: 微调数据输出目录
        """
        if data_dir is None:
            # 默认使用 gradio/data/raw 目录
            gradio_dir = Path(__file__).parent.parent.parent
            data_dir = gradio_dir / "data" / "raw"
        if qlib_dir is None:
            # 默认使用 gradio/data/qlib 目录
            gradio_dir = Path(__file__).parent.parent.parent
            qlib_dir = gradio_dir / "data" / "qlib"
            
        self.data_dir = Path(data_dir).resolve()
        self.qlib_dir = Path(qlib_dir).resolve()
        self.qlib_dir.mkdir(parents=True, exist_ok=True)
        
        # 数据字段配置
        self.data_fields = ['open', 'close', 'high', 'low', 'volume', 'vwap']
        self.feature_list = ['open', 'close', 'high', 'low', 'vol', 'amt']
        
        # 处理状态
        self.is_processing = False
        self.current_progress = 0.0
        self.current_status = ""
        
        logger.info(f"Data processor initialized, qlib directory: {self.qlib_dir.absolute()}")
    
    def get_available_csv_files(self) -> List[Dict[str, Any]]:
        """获取可用的CSV文件列表"""
        csv_files = []
        
        if not self.data_dir.exists():
            return csv_files
        
        for csv_file in self.data_dir.glob("*.csv"):
            try:
                # 获取文件信息
                stat = csv_file.stat()
                file_info = {
                    'symbol': csv_file.stem,
                    'file_path': str(csv_file),
                    'file_size': stat.st_size,
                    'modified_time': datetime.fromtimestamp(stat.st_mtime),
                    'size_mb': round(stat.st_size / (1024 * 1024), 2)
                }
                
                # 尝试读取文件头部获取数据范围
                try:
                    df_sample = pd.read_csv(csv_file, nrows=1)
                    if 'timestamps' in df_sample.columns:
                        df_full = pd.read_csv(csv_file)
                        df_full['timestamps'] = pd.to_datetime(df_full['timestamps'])
                        file_info['data_start'] = df_full['timestamps'].min()
                        file_info['data_end'] = df_full['timestamps'].max()
                        file_info['data_points'] = len(df_full)
                except Exception as e:
                    logger.warning(f"Failed to read data range for {csv_file}: {e}")
                    file_info['data_start'] = None
                    file_info['data_end'] = None
                    file_info['data_points'] = 0
                
                csv_files.append(file_info)
                
            except Exception as e:
                logger.error(f"Error processing file {csv_file}: {e}")
        
        return sorted(csv_files, key=lambda x: x['modified_time'], reverse=True)
    
    def get_existing_pickle_files(self) -> List[Dict[str, Any]]:
        """获取已存在的pickle文件列表"""
        pickle_files = []
        
        if not self.qlib_dir.exists():
            return pickle_files
        
        for pickle_file in self.qlib_dir.glob("*.pkl"):
            try:
                stat = pickle_file.stat()
                file_info = {
                    'name': pickle_file.name,
                    'file_path': str(pickle_file),
                    'file_size': stat.st_size,
                    'modified_time': datetime.fromtimestamp(stat.st_mtime),
                    'size_mb': round(stat.st_size / (1024 * 1024), 2)
                }
                
                # 尝试读取pickle文件获取数据信息
                try:
                    with open(pickle_file, 'rb') as f:
                        data = pickle.load(f)
                    
                    if isinstance(data, dict):
                        file_info['symbols'] = list(data.keys())
                        file_info['symbol_count'] = len(data)
                        
                        # 获取数据范围信息
                        if data:
                            first_symbol = list(data.keys())[0]
                            symbol_data = data[first_symbol]
                            if hasattr(symbol_data, 'index'):
                                file_info['data_start'] = symbol_data.index.min()
                                file_info['data_end'] = symbol_data.index.max()
                                file_info['data_points'] = len(symbol_data)
                    
                except Exception as e:
                    logger.warning(f"Failed to read pickle file {pickle_file}: {e}")
                    file_info['symbols'] = []
                    file_info['symbol_count'] = 0
                
                pickle_files.append(file_info)
                
            except Exception as e:
                logger.error(f"Error processing pickle file {pickle_file}: {e}")
        
        return sorted(pickle_files, key=lambda x: x['modified_time'], reverse=True)
    
    async def process_csv_to_finetune_data(
        self,
        csv_files: List[str],
        train_time_range: Tuple[str, str] = ("2022-01-01", "2023-06-30"),
        val_time_range: Tuple[str, str] = ("2023-07-01", "2023-12-31"),
        test_time_range: Tuple[str, str] = ("2024-01-01", "2024-12-31"),
        lookback_window: int = 512,
        predict_window: int = 120,
        progress_callback: Optional[Callable] = None
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        将CSV文件处理为微调数据格式
        
        Args:
            csv_files: CSV文件路径列表
            train_time_range: 训练数据时间范围
            val_time_range: 验证数据时间范围
            test_time_range: 测试数据时间范围
            lookback_window: 回看窗口大小
            predict_window: 预测窗口大小
            progress_callback: 进度回调函数
            
        Returns:
            (success, message, processing_stats)
        """
        try:
            if self.is_processing:
                return False, "⚠️ 正在处理中，请等待当前处理完成", {}
            
            self.is_processing = True
            self.current_progress = 0.0
            
            # 初始化数据存储
            all_data = {}
            processing_stats = {
                'total_files': len(csv_files),
                'processed_files': 0,
                'failed_files': 0,
                'total_symbols': 0,
                'processing_time': 0
            }
            
            start_time = datetime.now()
            
            # 处理每个CSV文件
            for i, csv_file in enumerate(csv_files):
                try:
                    self.current_status = f"处理文件 {i+1}/{len(csv_files)}: {Path(csv_file).name}"
                    if progress_callback:
                        await progress_callback(
                            progress=i / len(csv_files) * 0.8,  # 80%用于文件处理
                            status=self.current_status
                        )
                    
                    # 加载CSV数据
                    df = pd.read_csv(csv_file)
                    
                    # 数据预处理
                    success, processed_df, symbol_name = await self._preprocess_csv_data(
                        df, csv_file, lookback_window, predict_window
                    )
                    
                    if success:
                        all_data[symbol_name] = processed_df
                        processing_stats['processed_files'] += 1
                        processing_stats['total_symbols'] += 1
                        logger.info(f"Successfully processed {symbol_name}: {len(processed_df)} records")
                    else:
                        processing_stats['failed_files'] += 1
                        logger.warning(f"Failed to process {csv_file}")
                    
                except Exception as e:
                    processing_stats['failed_files'] += 1
                    logger.error(f"Error processing {csv_file}: {e}")
            
            if not all_data:
                self.is_processing = False
                return False, "❌ 没有成功处理任何数据文件", processing_stats
            
            # 分割数据集
            self.current_status = "分割训练、验证和测试数据集..."
            if progress_callback:
                await progress_callback(progress=0.85, status=self.current_status)
            
            train_data, val_data, test_data = await self._split_datasets(
                all_data, train_time_range, val_time_range, test_time_range
            )
            
            # 保存pickle文件
            self.current_status = "保存微调数据文件..."
            if progress_callback:
                await progress_callback(progress=0.95, status=self.current_status)
            
            await self._save_pickle_files(train_data, val_data, test_data)
            
            # 完成处理
            processing_stats['processing_time'] = (datetime.now() - start_time).total_seconds()
            
            self.current_status = "数据处理完成"
            if progress_callback:
                await progress_callback(progress=1.0, status=self.current_status)
            
            self.is_processing = False
            
            success_msg = (
                f"✅ 数据处理完成！\n"
                f"📁 处理文件: {processing_stats['processed_files']}/{processing_stats['total_files']}\n"
                f"📊 处理符号: {processing_stats['total_symbols']} 个\n"
                f"⏱️ 处理时间: {processing_stats['processing_time']:.1f} 秒\n"
                f"💾 输出目录: {self.qlib_dir}"
            )
            
            return True, success_msg, processing_stats
            
        except Exception as e:
            self.is_processing = False
            error_msg = f"数据处理失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, processing_stats
    
    async def _preprocess_csv_data(
        self, 
        df: pd.DataFrame, 
        csv_file: str, 
        lookback_window: int, 
        predict_window: int
    ) -> Tuple[bool, Optional[pd.DataFrame], str]:
        """预处理单个CSV文件的数据"""
        try:
            # 转换时间戳
            df['timestamps'] = pd.to_datetime(df['timestamps'])
            df = df.set_index('timestamps')
            
            # 检查必需列
            required_columns = ['open', 'high', 'low', 'close', 'volume']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                logger.error(f"Missing required columns in {csv_file}: {missing_columns}")
                return False, None, ""
            
            # 计算额外字段
            if 'amount' not in df.columns:
                df['amount'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4 * df['volume']
            
            if 'vwap' not in df.columns:
                df['vwap'] = df['amount'] / df['volume']
                df['vwap'] = df['vwap'].fillna((df['open'] + df['high'] + df['low'] + df['close']) / 4)
            
            # 重命名列以匹配特征列表
            df['vol'] = df['volume']
            df['amt'] = df['amount']
            
            # 选择特征列
            df = df[self.feature_list]
            
            # 移除NaN值
            df = df.dropna()
            
            # 检查数据长度
            min_required_length = lookback_window + predict_window + 1
            if len(df) < min_required_length:
                logger.warning(f"Insufficient data in {csv_file}: {len(df)} < {min_required_length}")
                return False, None, ""
            
            # 提取符号名称
            symbol_name = Path(csv_file).stem
            
            return True, df, symbol_name
            
        except Exception as e:
            logger.error(f"Error preprocessing {csv_file}: {e}")
            return False, None, ""
    
    async def _split_datasets(
        self,
        all_data: Dict[str, pd.DataFrame],
        train_time_range: Tuple[str, str],
        val_time_range: Tuple[str, str],
        test_time_range: Tuple[str, str]
    ) -> Tuple[Dict, Dict, Dict]:
        """分割数据集为训练、验证和测试集"""
        train_data, val_data, test_data = {}, {}, {}
        
        # 转换时间范围
        train_start, train_end = pd.Timestamp(train_time_range[0]), pd.Timestamp(train_time_range[1])
        val_start, val_end = pd.Timestamp(val_time_range[0]), pd.Timestamp(val_time_range[1])
        test_start, test_end = pd.Timestamp(test_time_range[0]), pd.Timestamp(test_time_range[1])
        
        for symbol, symbol_df in all_data.items():
            # 创建时间掩码
            train_mask = (symbol_df.index >= train_start) & (symbol_df.index <= train_end)
            val_mask = (symbol_df.index >= val_start) & (symbol_df.index <= val_end)
            test_mask = (symbol_df.index >= test_start) & (symbol_df.index <= test_end)
            
            # 应用掩码分割数据
            train_data[symbol] = symbol_df[train_mask]
            val_data[symbol] = symbol_df[val_mask]
            test_data[symbol] = symbol_df[test_mask]
            
            logger.info(f"Symbol {symbol} split: Train={len(train_data[symbol])}, "
                       f"Val={len(val_data[symbol])}, Test={len(test_data[symbol])}")
        
        return train_data, val_data, test_data
    
    async def _save_pickle_files(
        self, 
        train_data: Dict, 
        val_data: Dict, 
        test_data: Dict
    ):
        """保存pickle文件"""
        # 保存训练数据
        with open(self.qlib_dir / "train_data.pkl", 'wb') as f:
            pickle.dump(train_data, f)
        
        # 保存验证数据
        with open(self.qlib_dir / "val_data.pkl", 'wb') as f:
            pickle.dump(val_data, f)
        
        # 保存测试数据
        with open(self.qlib_dir / "test_data.pkl", 'wb') as f:
            pickle.dump(test_data, f)
        
        logger.info(f"Saved pickle files to {self.qlib_dir}")
    
    async def clear_finetune_data(self) -> Tuple[bool, str]:
        """清理微调数据"""
        try:
            cleared_files = []
            
            if self.qlib_dir.exists():
                for pickle_file in self.qlib_dir.glob("*.pkl"):
                    try:
                        pickle_file.unlink()
                        cleared_files.append(pickle_file.name)
                        logger.info(f"Deleted {pickle_file}")
                    except Exception as e:
                        logger.error(f"Failed to delete {pickle_file}: {e}")
            
            if cleared_files:
                success_msg = f"✅ 已清理 {len(cleared_files)} 个微调数据文件:\n" + "\n".join(f"• {f}" for f in cleared_files)
            else:
                success_msg = "ℹ️ 没有找到需要清理的微调数据文件"
            
            return True, success_msg
            
        except Exception as e:
            error_msg = f"清理微调数据失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def get_processing_status(self) -> Dict[str, Any]:
        """获取处理状态"""
        return {
            'is_processing': self.is_processing,
            'current_progress': self.current_progress,
            'current_status': self.current_status,
            'qlib_dir': str(self.qlib_dir),
            'available_csv_files': len(self.get_available_csv_files()),
            'existing_pickle_files': len(self.get_existing_pickle_files())
        }


# 全局实例
_processor_instance = None


def get_data_processor() -> KronosDataProcessor:
    """获取数据处理器实例"""
    global _processor_instance
    if _processor_instance is None:
        _processor_instance = KronosDataProcessor()
    return _processor_instance