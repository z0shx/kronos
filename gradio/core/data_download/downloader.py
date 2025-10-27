"""
Kronos Gradio - 数据下载模块
参考 main.py 中的 step_0_download_data 实现逻辑
"""
import os
import sys
import asyncio
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple, Callable
from pathlib import Path

# 添加项目根目录到路径
project_root = os.path.join(os.path.dirname(__file__), '../../..')
sys.path.insert(0, project_root)

from api.okx_rest.client import fetch_trading_pairs, fetch_kline_data, OKXRestClient
from utils.logger.logger import get_logger
from okx_cli.core.config import get_config
from okx_cli.core.async_downloader import OKXAsyncDownloader

logger = get_logger("core.data_download")


class KronosDataDownloader:
    """Kronos 数据下载器 - 参考 main.py 实现"""
    
    def __init__(self, data_dir: str = "../data"):
        """
        初始化下载器
        
        Args:
            data_dir: 数据存储目录 (相对于 gradio/ 目录)
        """
        # 确保 data_dir 是 Path 对象
        if isinstance(data_dir, str):
            self.data_dir = Path(data_dir)
        else:
            self.data_dir = data_dir
        
        # 确保目录存在
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # 下载状态
        self.is_downloading = False
        self.current_progress = 0.0
        self.current_status = ""
        self.download_stats = {}
        
        logger.warning(f"Data downloader initialized, data directory: {self.data_dir.absolute()}")
    
    async def get_trading_pairs(self) -> Tuple[bool, str, List[str]]:
        """
        获取交易对列表
        
        Returns:
            (success, message, trading_pairs)
        """
        try:
            success, msg, pairs = await fetch_trading_pairs()
            
            if success:
                logger.warning(f"Retrieved {len(pairs)} trading pairs")
                return True, msg, pairs
            else:
                # 如果API失败，返回常用交易对作为备选
                fallback_pairs = [
                    'BTC-USDT', 'ETH-USDT', 'BNB-USDT', 'ADA-USDT', 'XRP-USDT',
                    'SOL-USDT', 'DOT-USDT', 'DOGE-USDT', 'AVAX-USDT', 'MATIC-USDT',
                    'LINK-USDT', 'UNI-USDT', 'LTC-USDT', 'ATOM-USDT', 'FTM-USDT'
                ]
                logger.warning(f"API failed, using fallback pairs: {msg}")
                return True, f"⚠️ API获取失败，使用备选交易对 ({len(fallback_pairs)}个)", fallback_pairs
                
        except Exception as e:
            error_msg = f"获取交易对失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, []
    
    async def download_historical_data(
        self,
        symbol: str,
        days: int = 1095,  # 默认3年
        bar: str = '1m',
        progress_callback: Optional[Callable] = None,
        force_redownload: bool = False
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        下载历史数据 - 使用 OKXAsyncDownloader 实现并发下载
        
        Args:
            symbol: 交易对符号
            days: 下载天数
            bar: 时间周期
            progress_callback: 进度回调函数
            force_redownload: 是否强制重新下载
            
        Returns:
            (success, message, download_stats)
        """
        try:
            if self.is_downloading:
                return False, "⚠️ 正在下载中，请等待当前下载完成", {}
            
            self.is_downloading = True
            self.current_progress = 0.0
            self.current_status = f"开始下载 {symbol} 历史数据..."
            
            # 更新进度
            if progress_callback:
                progress_callback(0.0, self.current_status)
            
            # 记录下载开始时间
            download_start_time = datetime.now()
            
            # 获取配置
            try:
                config = get_config()
                logger.warning(f"📊 下载参数: {symbol}, {bar}, {days}天")
            except Exception as e:
                logger.error(f"Failed to load config: {e}")
                self.is_downloading = False
                return False, f"❌ 配置加载失败: {str(e)}", {}
            
            # 创建进度回调包装器
            def wrapped_progress_callback(progress: float, message: str):
                # 将下载进度映射到总进度的 10%-95%
                total_progress = 0.1 + (progress * 0.85)
                self.current_progress = total_progress
                self.current_status = message
                if progress_callback:
                    progress_callback(total_progress, message)
            
            # 使用 OKXAsyncDownloader 进行并发下载
            self.current_status = f"初始化异步下载器..."
            if progress_callback:
                progress_callback(0.05, self.current_status)
            
            # 创建异步下载器并执行下载
            async with OKXAsyncDownloader(config.to_dict()) as downloader:
                # 保存下载器实例以便停止
                self._async_downloader = downloader
                
                # 设置进度回调
                if hasattr(downloader, 'set_progress_callback'):
                    downloader.set_progress_callback(wrapped_progress_callback)
                
                self.current_status = f"开始并发下载 {symbol} 数据..."
                if progress_callback:
                    progress_callback(0.1, self.current_status)
                
                # 指定输出文件路径，使用新的命名格式
                # 确保 self.data_dir 是 Path 对象
                if isinstance(self.data_dir, str):
                    self.data_dir = Path(self.data_dir)
                
                # 生成时间戳（秒）
                timestamp_seconds = int(datetime.now().timestamp())
                
                # 创建原始数据目录
                raw_data_dir = self.data_dir / "raw"
                raw_data_dir.mkdir(parents=True, exist_ok=True)
                
                # 新的文件命名格式：{SYMBOL}_{timestamp_seconds}.csv
                output_file = raw_data_dir / f"{symbol.replace('-', '_')}_{timestamp_seconds}.csv"
                
                # 执行下载
                result = await downloader.download_historical_data(
                    symbol=symbol,
                    days=days,
                    max_records=None,  # 不限制记录数
                    output_file=output_file  # 指定输出文件路径，传递 Path 对象
                )
            
            if not result['success']:
                self.is_downloading = False
                error_msg = result.get('error', '未知错误')
                return False, f"❌ 数据下载失败: {error_msg}", {}
            
            # 计算下载统计
            download_end_time = datetime.now()
            download_duration = (download_end_time - download_start_time).total_seconds()
            
            # 获取文件信息
            file_path = Path(result['file_path'])
            if not file_path.exists():
                self.is_downloading = False
                return False, f"❌ 下载的文件不存在: {result['file_path']}", {}
            
            # 读取数据以获取记录数和时间范围
            try:
                df = pd.read_csv(file_path)
                records_count = len(df)
                if 'timestamp' in df.columns:
                    data_range = f"{df['timestamp'].min()} ~ {df['timestamp'].max()}"
                else:
                    data_range = "未知时间范围"
            except Exception as e:
                logger.warning(f"Failed to read downloaded file for stats: {e}")
                records_count = result.get('total_records', 0)
                data_range = "未知时间范围"
            
            self.download_stats = {
                'symbol': symbol,
                'records_count': records_count,
                'file_path': str(file_path),
                'file_size_mb': round(file_path.stat().st_size / (1024 * 1024), 2),
                'download_duration': round(download_duration, 2),
                'download_speed': round(records_count / download_duration, 2) if download_duration > 0 else 0,
                'start_time': (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d %H:%M:%S'),
                'end_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'data_range': data_range,
                'concurrent_download': True,  # 标记为并发下载
                'okx_async_downloader': True  # 标记使用了 OKXAsyncDownloader
            }
            
            self.current_status = f"✅ 下载完成！"
            self.current_progress = 1.0
            if progress_callback:
                progress_callback(1.0, self.current_status)
            
            logger.warning(f"Data saved to: {result['file_path']}")
            logger.warning(f"Download completed: {self.download_stats}")
            
            self.is_downloading = False
            self._async_downloader = None  # 清除下载器实例
            return True, f"✅ {symbol} 数据下载完成！共 {records_count} 条记录", self.download_stats
            
        except Exception as e:
            self.is_downloading = False
            self._async_downloader = None  # 清除下载器实例
            error_msg = f"下载过程中发生错误: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, {}
    
    def _convert_to_dataframe(self, kline_data: List[Dict[str, Any]]) -> pd.DataFrame:
        """
        将K线数据转换为DataFrame
        参考 main.py 中的数据格式
        """
        try:
            df = pd.DataFrame(kline_data)
            
            # 确保时间戳格式正确
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # 确保数值列的数据类型
            numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'amount']
            for col in numeric_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # 按时间排序
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            logger.debug(f"Converted {len(df)} records to DataFrame")
            return df
            
        except Exception as e:
            logger.error(f"Failed to convert data to DataFrame: {e}")
            return pd.DataFrame()
    
    def _save_to_csv(self, df: pd.DataFrame, symbol: str) -> Tuple[bool, str]:
        """
        保存数据到CSV文件
        文件命名格式: {SYMBOL}_{timestamp_seconds}.csv
        """
        try:
            # 确保 self.data_dir 是 Path 对象
            if isinstance(self.data_dir, str):
                self.data_dir = Path(self.data_dir)
            
            # 生成时间戳（秒）
            timestamp_seconds = int(datetime.now().timestamp())
            
            # 创建原始数据目录
            raw_data_dir = self.data_dir / "raw"
            raw_data_dir.mkdir(parents=True, exist_ok=True)
            
            # 新的文件命名格式：ETH_USDT_时间戳秒.csv
            file_path = raw_data_dir / f"{symbol.replace('-', '_')}_{timestamp_seconds}.csv"
            
            # 确保 file_path 是 Path 对象
            if isinstance(file_path, str):
                file_path = Path(file_path)
            
            # 保存为CSV
            df.to_csv(file_path, index=False)
            
            logger.warning(f"Data saved to: {file_path}")
            return True, f"数据已保存到: {file_path}"
            
        except Exception as e:
            error_msg = f"保存文件失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def get_existing_data_files(self) -> List[Dict[str, Any]]:
        """
        获取已存在的数据文件列表
        新格式: {SYMBOL}_{timestamp_seconds}.csv (如: BTC_USDT_1234567890.csv)
        
        Returns:
            文件信息列表
        """
        try:
            files_info = []
            
            # 确保 self.data_dir 是 Path 对象
            if isinstance(self.data_dir, str):
                self.data_dir = Path(self.data_dir)
            
            # 检查 raw 数据目录
            raw_data_dir = self.data_dir / "raw"
            if not raw_data_dir.exists():
                return files_info
            
            # 搜索新格式的文件: *_*.csv (排除旧格式 *_1m.csv)
            for file_path in raw_data_dir.glob("*_*.csv"):
                # 跳过旧格式的文件
                if file_path.name.endswith('_1m.csv'):
                    continue
                    
                try:
                    # 获取文件基本信息
                    stat = file_path.stat()
                    file_size_mb = round(stat.st_size / (1024 * 1024), 2)
                    modified_time = datetime.fromtimestamp(stat.st_mtime)
                    
                    # 从文件名解析交易对和时间戳
                    # 格式: BTC_USDT_1234567890.csv
                    file_stem = file_path.stem  # 去掉 .csv
                    parts = file_stem.split('_')
                    
                    if len(parts) >= 3:
                        # 最后一部分是时间戳，前面的部分组成交易对
                        timestamp_part = parts[-1]
                        symbol_parts = parts[:-1]
                        symbol = '_'.join(symbol_parts)
                        
                        # 验证时间戳是否为数字
                        try:
                            timestamp_int = int(timestamp_part)
                            # 转换为可读时间
                            timestamp_readable = datetime.fromtimestamp(timestamp_int).strftime('%Y-%m-%d %H:%M:%S')
                        except ValueError:
                            # 如果不是有效时间戳，跳过此文件
                            continue
                    else:
                        # 文件名格式不符合预期，跳过
                        continue
                    
                    record_count = 0
                    data_range = "未知"
                    
                    try:
                        df = pd.read_csv(file_path, nrows=1)  # 只读取第一行检查格式
                        if not df.empty:
                            full_df = pd.read_csv(file_path)
                            record_count = len(full_df)
                            
                            # 检查时间戳列名（可能是 timestamp 或 timestamps）
                            timestamp_col = None
                            if 'timestamp' in full_df.columns:
                                timestamp_col = 'timestamp'
                            elif 'timestamps' in full_df.columns:
                                timestamp_col = 'timestamps'
                            
                            if timestamp_col and not full_df.empty:
                                full_df[timestamp_col] = pd.to_datetime(full_df[timestamp_col])
                                min_time = full_df[timestamp_col].min()
                                max_time = full_df[timestamp_col].max()
                                data_range = f"{min_time.strftime('%Y-%m-%d')} ~ {max_time.strftime('%Y-%m-%d')}"
                    except Exception as e:
                        logger.warning(f"Failed to read data from {file_path}: {e}")
                    
                    files_info.append({
                        'symbol': symbol,
                        'file_name': file_path.name,
                        'file_path': str(file_path),
                        'file_size_mb': file_size_mb,
                        'record_count': record_count,
                        'data_range': data_range,
                        'modified_time': modified_time.strftime('%Y-%m-%d %H:%M:%S'),
                        'download_time': timestamp_readable
                    })
                    
                except Exception as e:
                    logger.warning(f"Failed to process file {file_path}: {e}")
                    continue
            
            # 按修改时间排序
            files_info.sort(key=lambda x: x['modified_time'], reverse=True)
            
            logger.debug(f"Found {len(files_info)} data files in new format")
            return files_info
            
        except Exception as e:
            logger.error(f"Failed to get existing data files: {e}")
            return []
    
    def get_download_status(self) -> Dict[str, Any]:
        """
        获取当前下载状态
        
        Returns:
            下载状态信息
        """
        return {
            'is_downloading': self.is_downloading,
            'progress': self.current_progress,
            'status': self.current_status,
            'stats': self.download_stats
        }
    
    async def stop_download(self) -> bool:
        """
        停止当前下载
        
        Returns:
            是否成功停止
        """
        try:
            if self.is_downloading:
                self.is_downloading = False
                self.current_status = "下载已停止"
                
                # 如果有异步下载器实例，调用其停止方法
                if hasattr(self, '_async_downloader') and self._async_downloader:
                    await self._async_downloader.stop_download()
                    logger.warning("Async downloader stopped")
                
                logger.warning("Download stopped by user")
                return True
            else:
                return False
        except Exception as e:
            logger.error(f"Failed to stop download: {e}")
            return False
    
    def delete_data_file(self, symbol: str) -> Tuple[bool, str]:
        """
        删除指定交易对的数据文件
        新格式: {SYMBOL}_{timestamp_seconds}.csv
        
        Args:
            symbol: 交易对符号 (如: BTC-USDT 或 BTC_USDT)
            
        Returns:
            (success, message)
        """
        try:
            # 确保 self.data_dir 是 Path 对象
            if isinstance(self.data_dir, str):
                self.data_dir = Path(self.data_dir)
            
            # 检查 raw 数据目录
            raw_data_dir = self.data_dir / "raw"
            if not raw_data_dir.exists():
                return False, f"数据目录不存在: {raw_data_dir}"
            
            # 标准化交易对格式 (将 BTC-USDT 转换为 BTC_USDT)
            normalized_symbol = symbol.replace('-', '_')
            
            # 查找匹配的文件 (格式: BTC_USDT_*.csv)
            pattern = f"{normalized_symbol}_*.csv"
            matching_files = list(raw_data_dir.glob(pattern))
            
            # 过滤掉旧格式的文件 (*_1m.csv)
            matching_files = [f for f in matching_files if not f.name.endswith('_1m.csv')]
            
            if not matching_files:
                return False, f"未找到交易对 {symbol} 的数据文件"
            
            deleted_files = []
            for file_path in matching_files:
                try:
                    file_path.unlink()
                    deleted_files.append(file_path.name)
                    logger.warning(f"Deleted data file: {file_path}")
                except Exception as e:
                    logger.error(f"Failed to delete {file_path}: {e}")
            
            if deleted_files:
                files_list = ', '.join(deleted_files)
                return True, f"✅ 已删除 {symbol} 的 {len(deleted_files)} 个数据文件: {files_list}"
            else:
                return False, f"删除 {symbol} 的数据文件时发生错误"
            
        except Exception as e:
            error_msg = f"删除文件失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg


# 全局下载器实例
_downloader_instance = None


def get_data_downloader() -> KronosDataDownloader:
    """获取数据下载器实例"""
    global _downloader_instance
    if _downloader_instance is None:
        _downloader_instance = KronosDataDownloader()
    return _downloader_instance