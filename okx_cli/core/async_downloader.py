"""
异步并发数据下载器

实现高效的 OKX API 数据下载，支持：
- 20 请求/3秒 的并发限制
- 实时数据写入和排序
- 断点续传和错误恢复
- 进度监控和状态显示
"""

import asyncio
import aiohttp
import json
import time
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any
from collections import deque
import logging
from tqdm.asyncio import tqdm

from .config import get_config
from ..utils.logger import setup_logger


class AsyncRateLimiter:
    """异步速率限制器 - 20 请求/3秒"""
    
    def __init__(self, max_requests: int = 20, time_window: int = 3):
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = deque()
        self.lock = asyncio.Lock()
    
    async def acquire(self):
        """获取请求许可"""
        while True:
            async with self.lock:
                now = time.time()
                
                # 清理过期请求
                while self.requests and self.requests[0] <= now - self.time_window:
                    self.requests.popleft()
                
                # 检查是否可以发送请求
                if len(self.requests) < self.max_requests:
                    self.requests.append(now)
                    return
                
                # 计算需要等待的时间
                oldest_request = self.requests[0]
                sleep_time = self.time_window - (now - oldest_request)
            
            # 在锁外等待，避免阻塞其他请求
            if sleep_time > 0:
                await asyncio.sleep(min(sleep_time, 0.1))  # 最多等待0.1秒，然后重试
            else:
                # 短暂等待后重试
                await asyncio.sleep(0.01)


class StreamingDataWriter:
    """流式数据写入器"""
    
    def __init__(self, file_path: Path, buffer_size: int = 1000):
        # 确保 file_path 是 Path 对象
        if isinstance(file_path, str):
            self.file_path = Path(file_path)
        else:
            self.file_path = file_path
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self.buffer = []
        self.buffer_size = buffer_size
        self.lock = asyncio.Lock()
        self.total_records = 0
        self.header_written = False
        
        # 如果文件存在，删除它以确保覆盖
        if self.file_path.exists():
            self.file_path.unlink()
        
        # 创建文件头
        self._write_header()
    
    def _write_header(self):
        """写入 CSV 文件头"""
        header = "date,symbol,timestamps,open,high,low,close,volume,amount\n"
        with open(self.file_path, 'w') as f:
            f.write(header)
        self.header_written = True
    
    async def write_batch(self, data_batch: List[Dict]):
        """写入数据批次"""
        async with self.lock:
            self.buffer.extend(data_batch)
            self.total_records += len(data_batch)
            
            if len(self.buffer) >= self.buffer_size:
                await self._flush_buffer()
    
    async def _flush_buffer(self):
        """刷新缓冲区到文件"""
        if not self.buffer:
            return
        
        # 转换为 DataFrame 并排序
        df = pd.DataFrame(self.buffer)
        df['timestamps'] = pd.to_datetime(df['timestamps'])
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('timestamps')
        
        # 确保列顺序正确：date, symbol, timestamps, open, high, low, close, volume, amount
        column_order = ['date', 'symbol', 'timestamps', 'open', 'high', 'low', 'close', 'volume', 'amount']
        df = df[column_order]
        
        # 追加写入文件
        df.to_csv(self.file_path, mode='a', header=False, index=False)
        self.buffer.clear()
    
    async def finalize(self):
        """完成写入，刷新剩余缓冲区"""
        async with self.lock:
            if self.buffer:
                await self._flush_buffer()


class ProgressMonitor:
    """进度监控器"""
    
    def __init__(self, total_requests: int, symbol: str):
        self.total_requests = total_requests
        self.symbol = symbol
        self.completed_requests = 0
        self.total_records = 0
        self.start_time = time.time()
        self.lock = asyncio.Lock()
        self.last_request_time = time.time()
        self.request_times = deque(maxlen=100)  # 保存最近100个请求的时间
        
        self.pbar = tqdm(
            total=total_requests,
            desc=f"📥 下载 {symbol} 数据",
            unit="批次",
            ncols=120,
            position=0,
            leave=True
        )
    
    async def update_progress(self, records_count: int):
        """更新进度"""
        async with self.lock:
            current_time = time.time()
            self.completed_requests += 1
            self.total_records += records_count
            self.request_times.append(current_time)
            
            # 计算整体速度
            elapsed = current_time - self.start_time
            overall_speed = self.total_records / elapsed if elapsed > 0 else 0
            
            # 计算最近的请求速率 (最近100个请求)
            if len(self.request_times) >= 2:
                recent_duration = self.request_times[-1] - self.request_times[0]
                recent_requests_per_sec = (len(self.request_times) - 1) / recent_duration if recent_duration > 0 else 0
            else:
                recent_requests_per_sec = 0
            
            self.pbar.set_postfix({
                '记录数': f"{self.total_records:,}",
                '数据速度': f"{overall_speed:.0f} 条/秒",
                '请求速率': f"{recent_requests_per_sec:.1f} 请求/秒"
            })
            self.pbar.update(1)
    
    def close(self):
        """关闭进度条"""
        self.pbar.close()


class CheckpointManager:
    """断点续传管理器"""
    
    def __init__(self, checkpoint_file: Path):
        # 确保 checkpoint_file 是 Path 对象
        if isinstance(checkpoint_file, str):
            self.checkpoint_file = Path(checkpoint_file)
        else:
            self.checkpoint_file = checkpoint_file
        self.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    
    def save_checkpoint(self, symbol: str, last_timestamp: datetime, total_records: int):
        """保存下载检查点"""
        checkpoint = {
            "symbol": symbol,
            "last_timestamp": last_timestamp.isoformat(),
            "total_records": total_records,
            "timestamp": datetime.now().isoformat()
        }
        
        with open(self.checkpoint_file, 'w') as f:
            json.dump(checkpoint, f, indent=2)
    
    def load_checkpoint(self, symbol: str) -> Optional[Dict]:
        """加载下载检查点"""
        if not self.checkpoint_file.exists():
            return None
        
        try:
            with open(self.checkpoint_file, 'r') as f:
                checkpoint = json.load(f)
            
            if checkpoint.get("symbol") == symbol:
                return checkpoint
        except Exception:
            pass
        
        return None
    
    def clear_checkpoint(self):
        """清除检查点"""
        if self.checkpoint_file.exists():
            self.checkpoint_file.unlink()


class OKXAsyncDownloader:
    """OKX 异步数据下载器"""
    
    def __init__(self, config: Optional[Dict] = None):
        if config is None:
            full_config = get_config()
            self.config = full_config.get_download_config()
            self.proxy_config = full_config.get_proxy_config()
        else:
            # 如果传入了完整配置，提取下载和代理配置
            if isinstance(config, dict):
                self.config = config.get("download", {})
                self.proxy_config = config.get("proxy", {})
            else:
                self.config = config
                self.proxy_config = {}
        
        # 初始化组件
        self.rate_limiter = AsyncRateLimiter(
            max_requests=self.config.get("concurrency", {}).get("max_concurrent_requests", 20),
            time_window=self.config.get("concurrency", {}).get("rate_limit_period", 3)
        )
        
        self.logger = setup_logger("async_downloader")
        self.session = None
        
        # API 配置
        self.base_url = self.config.get("api", {}).get("base_url", "https://www.okx.com")
        self.endpoint = self.config.get("api", {}).get("endpoint", "/api/v5/market/history-candles")
        self.timeout = self.config.get("api", {}).get("timeout", 30)
        self.batch_size = self.config.get("concurrency", {}).get("batch_size", 300)
        
        # 重试配置
        retry_config = self.config.get("retry", {})
        self.max_attempts = retry_config.get("max_attempts", 3)
        self.retry_delay = retry_config.get("delay", 1.0)
        self.backoff_factor = retry_config.get("backoff_factor", 2.0)
        
        # 下载控制
        self.is_cancelled = False
        self.running_tasks = []
        self.progress_callback = None
    
    async def __aenter__(self):
        """异步上下文管理器入口"""
        await self._create_session()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        await self._close_session()
    
    async def _create_session(self):
        """创建 HTTP 会话"""
        connector = aiohttp.TCPConnector(
            limit=30,  # 连接池大小
            limit_per_host=20,  # 每个主机的连接数
            ttl_dns_cache=300,  # DNS 缓存时间
            use_dns_cache=True,
        )
        
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        
        # 配置代理
        proxy = None
        if self.proxy_config.get("enabled", False):
            proxy = self.proxy_config.get("http", "")
            self.logger.info(f"使用代理: {proxy}")
        else:
            self.logger.info("未启用代理")
        
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            trust_env=True
        )
        
        self.proxy = proxy
    
    async def _close_session(self):
        """关闭 HTTP 会话"""
        if self.session:
            await self.session.close()
    
    def set_progress_callback(self, callback):
        """设置进度回调函数"""
        self.progress_callback = callback
    
    async def stop_download(self) -> bool:
        """停止当前下载"""
        try:
            self.is_cancelled = True
            self.logger.info("正在停止下载...")
            
            # 取消所有运行中的任务
            for task in self.running_tasks:
                if not task.done():
                    task.cancel()
            
            # 等待所有任务完成取消
            if self.running_tasks:
                try:
                    await asyncio.gather(*self.running_tasks, return_exceptions=True)
                except Exception:
                    pass
            
            self.running_tasks.clear()
            self.logger.info("下载已停止")
            return True
            
        except Exception as e:
            self.logger.error(f"停止下载失败: {e}")
            return False
    
    async def _fetch_batch(self, symbol: str, after_timestamp: int, semaphore: asyncio.Semaphore) -> Optional[List[Dict]]:
        """获取单个批次的数据"""
        # 检查是否已取消
        if self.is_cancelled:
            return None
            
        async with semaphore:
            try:
                # 添加超时控制
                await asyncio.wait_for(self.rate_limiter.acquire(), timeout=10.0)
            except asyncio.TimeoutError:
                self.logger.error(f"速率限制器获取超时: {after_timestamp}")
                return None
            
            url = f"{self.base_url}{self.endpoint}"
            params = {
                "instId": symbol,
                "bar": self.config.get("timeframe", "1m"),
                "limit": self.batch_size,
                "after": str(after_timestamp)
            }
            
            for attempt in range(self.max_attempts):
                try:
                    # 为每个请求添加超时
                    timeout = aiohttp.ClientTimeout(total=15.0, connect=5.0)
                    async with self.session.get(url, params=params, proxy=self.proxy, timeout=timeout) as response:
                        if response.status == 200:
                            data = await response.json()
                            
                            if data.get("code") == "0" and data.get("data"):
                                return self._convert_okx_data(data["data"], symbol)
                            else:
                                self.logger.warning(f"API 返回错误: {data}")
                                return None
                        else:
                            self.logger.warning(f"HTTP 错误 {response.status}: {await response.text()}")
                
                except asyncio.TimeoutError:
                    self.logger.warning(f"请求超时 (尝试 {attempt + 1}/{self.max_attempts}): {after_timestamp}")
                except Exception as e:
                    self.logger.warning(f"请求失败 (尝试 {attempt + 1}/{self.max_attempts}): {e}")
                    
                if attempt < self.max_attempts - 1:
                    delay = self.retry_delay * (self.backoff_factor ** attempt)
                    await asyncio.sleep(delay)
                else:
                    self.logger.error(f"批次请求最终失败: {after_timestamp}")
                    return None
        
        return None
    
    def _convert_okx_data(self, raw_data: List[List], symbol: str) -> List[Dict]:
        """转换 OKX 原始数据为标准格式"""
        converted_data = []
        
        for item in raw_data:
            try:
                # OKX 数据格式: [ts, o, h, l, c, vol, volCcy, volUsd, confirm]
                timestamp = int(item[0])
                open_price = float(item[1])
                high_price = float(item[2])
                low_price = float(item[3])
                close_price = float(item[4])
                volume = float(item[5]) if item[5] else 0.0
                
                # 计算 amount (参考 Kronos 要求)
                amount = (open_price + high_price + low_price + close_price) / 4 * volume
                
                # 转换时间戳为日期时间
                dt = pd.to_datetime(timestamp, unit='ms')
                
                converted_data.append({
                    "date": dt,  # Qlib 需要的 date 列
                    "symbol": symbol,  # Qlib 需要的 symbol 列
                    "timestamps": dt,  # 保留原始时间戳列
                    "open": open_price,
                    "high": high_price,
                    "low": low_price,
                    "close": close_price,
                    "volume": volume,
                    "amount": amount
                })
            except (ValueError, IndexError) as e:
                self.logger.warning(f"数据转换失败: {item}, 错误: {e}")
                continue
        
        return converted_data
    
    async def download_historical_data(
        self,
        symbol: str,
        days: int = 1095,
        output_file: Optional[Path] = None,
        max_records: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        下载历史数据
        
        Args:
            symbol: 交易对符号 (如 ETH-USDT)
            days: 下载天数
            output_file: 输出文件路径
            max_records: 最大记录数限制 (用于测试)
        
        Returns:
            下载结果字典
        """
        if output_file is None:
            data_dir = Path(self.config.get("storage", {}).get("data_dir", "./data/processed_datasets"))
            timeframe = self.config.get("timeframe", "1m")
            output_file = data_dir / f"{symbol}_{timeframe}_{days}days.csv"
        else:
            # 确保 output_file 是 Path 对象
            if isinstance(output_file, str):
                output_file = Path(output_file)
        
        self.logger.info(f"开始下载 {symbol} 最近 {days} 天的数据")
        
        # 计算时间范围
        end_time = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        start_time = end_time - timedelta(days=days)
        
        # 检查断点续传
        checkpoint_file = output_file.parent / ".download_checkpoint.json"
        checkpoint_manager = CheckpointManager(checkpoint_file)
        checkpoint = checkpoint_manager.load_checkpoint(symbol)
        
        if checkpoint:
            last_timestamp = pd.to_datetime(checkpoint["last_timestamp"])
            self.logger.info(f"发现断点续传记录，从 {last_timestamp} 继续下载")
            end_time = last_timestamp
        
        # 计算需要的批次数
        total_minutes = int((end_time - start_time).total_seconds() / 60)
        estimated_batches = max(1, total_minutes // self.batch_size)
        
        self.logger.info(f"开始下载 {symbol} 的历史数据")
        self.logger.info(f"时间范围: {start_time} 到 {end_time}")
        self.logger.info(f"预计批次数: {estimated_batches}")
        self.logger.info(f"批次大小: {self.batch_size}")
        self.logger.info(f"速率限制: {self.rate_limiter.max_requests} 请求/{self.rate_limiter.time_window} 秒")
        
        if max_records:
            self.logger.info(f"最大记录数限制: {max_records}")
        
        # 初始化组件
        data_writer = StreamingDataWriter(output_file, self.config.get("storage", {}).get("buffer_size", 1000))
        progress_monitor = ProgressMonitor(estimated_batches, symbol)
        
        # 并发控制
        max_concurrent = self.config.get("concurrency", {}).get("max_concurrent_requests", 20)
        semaphore = asyncio.Semaphore(max_concurrent)
        self.logger.info(f"最大并发数: {max_concurrent}")
        
        try:
            # 生成时间戳序列
            current_time = end_time
            tasks = []
            
            while current_time > start_time:
                timestamp_ms = int(current_time.timestamp() * 1000)
                task = self._fetch_batch(symbol, timestamp_ms, semaphore)
                tasks.append((task, current_time))
                
                # 向前移动时间窗口
                current_time -= timedelta(minutes=self.batch_size)
            
            self.logger.info(f"创建了 {len(tasks)} 个下载任务")
            
            # 真正的并发执行任务
            self.logger.info(f"开始并发执行 {len(tasks)} 个任务，最大并发数: {max_concurrent}")
            
            # 记录开始时间用于性能监控
            start_time = time.time()
            completed_requests = 0
            total_records_downloaded = 0
            failed_count = 0
            
            # 使用 asyncio.gather 实现真正的并发，支持任务取消
            task_list = [task for task, _ in tasks]
            batch_times = [batch_time for _, batch_time in tasks]
            
            # 创建任务对象以便可以取消
            running_tasks = [asyncio.create_task(task) for task in task_list]
            self.running_tasks = running_tasks  # 保存到实例变量以便停止
            
            try:
                # 使用 asyncio.wait 替代 as_completed，提供更好的控制
                pending_tasks = set(running_tasks)
                
                while pending_tasks and not self.is_cancelled:
                    # 设置任务超时，避免无限等待
                    done, pending_tasks = await asyncio.wait(
                        pending_tasks, 
                        timeout=30.0,  # 30秒超时
                        return_when=asyncio.FIRST_COMPLETED
                    )
                    
                    # 检查是否被取消
                    if self.is_cancelled:
                        self.logger.info("检测到取消信号，停止下载")
                        for task in pending_tasks:
                            task.cancel()
                        pending_tasks.clear()
                        break
                    
                    # 处理完成的任务
                    for completed_task in done:
                        try:
                            result = await completed_task
                            completed_requests += 1
                            
                            if result:
                                await data_writer.write_batch(result)
                                total_records_downloaded += len(result)
                                await progress_monitor.update_progress(len(result))
                                
                                # 调用进度回调
                                if self.progress_callback:
                                    progress_percent = completed_requests / len(running_tasks)
                                    progress_msg = f"已完成 {completed_requests}/{len(running_tasks)} 批次，记录数: {total_records_downloaded:,}"
                                    try:
                                        self.progress_callback(progress_percent, progress_msg)
                                    except Exception as e:
                                        self.logger.warning(f"进度回调失败: {e}")
                                
                                # 检查是否达到最大记录数限制
                                if max_records and total_records_downloaded >= max_records:
                                    self.logger.info(f"达到最大记录数限制 {max_records}，停止下载")
                                    # 取消所有剩余任务
                                    for task in pending_tasks:
                                        task.cancel()
                                    pending_tasks.clear()
                                    break
                                
                                # 定期保存检查点
                                if completed_requests % 10 == 0:
                                    checkpoint_manager.save_checkpoint(symbol, end_time, data_writer.total_records)
                            else:
                                failed_count += 1
                            
                            # 计算并显示实时速率
                            elapsed_time = time.time() - start_time
                            if elapsed_time > 0:
                                requests_per_second = completed_requests / elapsed_time
                                if completed_requests % 20 == 0:  # 每20个请求显示一次速率
                                    self.logger.info(f"当前请求速率: {requests_per_second:.2f} 请求/秒")
                            
                        except asyncio.CancelledError:
                            # 任务被取消，这是正常的
                            self.logger.debug("任务被取消")
                            continue
                        except Exception as e:
                            self.logger.error(f"任务执行失败: {e}")
                            failed_count += 1
                            continue
                    
                    # 如果有超时的任务，记录警告
                    if not done and pending_tasks:
                        self.logger.warning(f"有 {len(pending_tasks)} 个任务可能超时，继续等待...")
                        
            finally:
                # 确保所有任务都被取消
                for task in running_tasks:
                    if not task.done():
                        task.cancel()
                
                # 等待所有任务完成取消
                try:
                    await asyncio.gather(*running_tasks, return_exceptions=True)
                except Exception:
                    pass
                
                # 记录统计信息
                self.logger.info(f"任务完成统计: 成功 {completed_requests - failed_count}, 失败 {failed_count}, 总计 {len(running_tasks)}")
            
            # 完成写入
            await data_writer.finalize()
            progress_monitor.close()
            
            # 清除检查点
            checkpoint_manager.clear_checkpoint()
            
            # 计算下载统计信息
            duration = time.time() - progress_monitor.start_time
            records_per_second = data_writer.total_records / duration if duration > 0 else 0
            
            self.logger.info(f"下载完成，共获取 {data_writer.total_records} 条记录")
            self.logger.info(f"数据已保存到: {output_file}")
            
            return {
                "success": True,
                "file_path": str(output_file),
                "total_records": data_writer.total_records,
                "duration": duration,
                "records_per_second": records_per_second
            }
            
        except Exception as e:
            self.logger.error(f"下载过程中发生错误: {e}")
            progress_monitor.close()
            return {
                "success": False,
                "error": str(e),
                "file_path": str(output_file) if output_file else "",
                "total_records": 0,
                "duration": 0,
                "records_per_second": 0
            }