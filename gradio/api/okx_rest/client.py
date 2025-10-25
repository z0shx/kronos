"""
Kronos Gradio - OKX REST API 客户端
独立实现，不依赖 okx_api/ 目录
"""
import asyncio
import aiohttp
import hmac
import hashlib
import base64
import json
import time
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from config.settings import app_settings
from utils.logger.logger import get_logger

logger = get_logger("api.okx_rest")


class RateLimiter:
    """速率限制器"""
    
    def __init__(self, max_requests: int = 20, time_window: int = 2):
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = []
        self._lock = asyncio.Lock()
    
    async def acquire(self):
        """获取请求许可"""
        async with self._lock:
            now = time.time()
            # 清理过期的请求记录
            self.requests = [req_time for req_time in self.requests if now - req_time < self.time_window]
            
            # 如果请求数量超过限制，等待
            if len(self.requests) >= self.max_requests:
                sleep_time = self.time_window - (now - self.requests[0])
                if sleep_time > 0:
                    await asyncio.sleep(sleep_time)
                    return await self.acquire()
            
            # 记录当前请求
            self.requests.append(now)


class OKXRestClient:
    """OKX REST API 客户端"""
    
    def __init__(self):
        self.base_url = "https://www.okx.com"
        self.api_key = app_settings.okx_api.api_key
        self.secret_key = app_settings.okx_api.secret_key
        self.passphrase = app_settings.okx_api.passphrase
        self.is_sandbox = app_settings.okx_api.sandbox
        
        if self.is_sandbox:
            self.base_url = "https://www.okx.com"  # OKX 没有单独的沙盒环境
        
        # 网络代理配置
        self.proxy_url = app_settings.okx_proxy_url
        
        self.session = None
        self.rate_limiter = RateLimiter(max_requests=20, time_window=2)
    
    async def __aenter__(self):
        """异步上下文管理器入口"""
        # 创建带代理的 session
        connector = aiohttp.TCPConnector()
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=30)
        )
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        if self.session:
            await self.session.close()
    
    def _generate_signature(self, timestamp: str, method: str, request_path: str, body: str = "") -> str:
        """生成签名"""
        try:
            message = timestamp + method.upper() + request_path + body
            signature = base64.b64encode(
                hmac.new(
                    self.secret_key.encode('utf-8'),
                    message.encode('utf-8'),
                    hashlib.sha256
                ).digest()
            ).decode('utf-8')
            return signature
        except Exception as e:
            logger.error(f"Failed to generate signature: {e}")
            return ""
    
    def _get_headers(self, method: str, request_path: str, body: str = "", require_auth: bool = True) -> Dict[str, str]:
        """获取请求头"""
        headers = {
            'Content-Type': 'application/json',
        }
        
        # 如果需要认证且有API密钥，则添加认证头
        if require_auth and self.api_key and self.secret_key and self.passphrase:
            timestamp = datetime.utcnow().isoformat()[:-3] + 'Z'
            headers.update({
                'OK-ACCESS-KEY': self.api_key,
                'OK-ACCESS-SIGN': self._generate_signature(timestamp, method, request_path, body),
                'OK-ACCESS-TIMESTAMP': timestamp,
                'OK-ACCESS-PASSPHRASE': self.passphrase,
            })
            
            if self.is_sandbox:
                headers['x-simulated-trading'] = '1'
        
        return headers
    
    async def _make_request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
        use_rate_limit: bool = True,
        require_auth: bool = True
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """发送HTTP请求"""
        try:
            if not self.session:
                return False, "Session not initialized", None
            
            # 应用速率限制
            if use_rate_limit:
                await self.rate_limiter.acquire()
            
            url = f"{self.base_url}{endpoint}"
            body = json.dumps(data) if data else ""
            headers = self._get_headers(method, endpoint, body, require_auth)
            
            async with self.session.request(
                method=method,
                url=url,
                headers=headers,
                params=params,
                data=body if data else None,
                proxy=self.proxy_url,
                timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                
                response_text = await response.text()
                
                if response.status == 200:
                    try:
                        response_data = json.loads(response_text)
                        if response_data.get('code') == '0':
                            return True, "Success", response_data
                        else:
                            error_msg = response_data.get('msg', 'Unknown error')
                            return False, f"API Error: {error_msg}", response_data
                    except json.JSONDecodeError:
                        return False, f"Invalid JSON response: {response_text}", None
                else:
                    return False, f"HTTP {response.status}: {response_text}", None
                    
        except asyncio.TimeoutError:
            return False, "Request timeout", None
        except Exception as e:
            error_msg = f"Request failed: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, None
    
    async def get_trading_pairs(self) -> Tuple[bool, str, List[str]]:
        """获取交易对列表"""
        try:
            success, msg, data = await self._make_request(
                'GET',
                '/api/v5/public/instruments',
                params={'instType': 'SPOT'},
                require_auth=False
            )
            
            if not success:
                return False, msg, []
            
            instruments = data.get('data', [])
            trading_pairs = []
            
            for instrument in instruments:
                inst_id = instrument.get('instId', '')
                if inst_id and '-USDT' in inst_id:  # 只获取USDT交易对
                    trading_pairs.append(inst_id)
            
            # 排序并限制数量
            trading_pairs.sort()
            trading_pairs = trading_pairs[:50]  # 限制前50个
            
            logger.warning(f"Retrieved {len(trading_pairs)} trading pairs")
            return True, f"✅ 获取到 {len(trading_pairs)} 个交易对", trading_pairs
            
        except Exception as e:
            error_msg = f"获取交易对失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, []
    
    async def get_kline_data(
        self,
        symbol: str,
        bar: str = '1m',
        limit: int = 100,
        after: Optional[str] = None,
        before: Optional[str] = None
    ) -> Tuple[bool, str, List[List]]:
        """
        获取K线数据
        
        Args:
            symbol: 交易对符号
            bar: 时间周期 (1m, 5m, 1H, 1D等)
            limit: 数据条数限制 (最大300)
            after: 请求此时间戳之前的数据 (用于历史数据下载)
            before: 请求此时间戳之后的数据
            
        Returns:
            (success, message, raw_candles_data)
        """
        try:
            params = {
                'instId': symbol,
                'bar': bar,
                'limit': str(min(limit, 300))  # OKX API 限制最大300条
            }
            
            if after:
                params['after'] = after
            if before:
                params['before'] = before
            
            success, msg, data = await self._make_request(
                'GET',
                '/api/v5/market/candles',
                params=params,
                require_auth=False
            )
            
            if not success:
                return False, msg, []
            
            candles = data.get('data', [])
            
            logger.debug(f"Retrieved {len(candles)} candles for {symbol}")
            return True, f"✅ 获取到 {len(candles)} 条K线数据", candles
            
        except Exception as e:
            error_msg = f"获取K线数据失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, []
    
    async def get_historical_klines(
        self,
        symbol: str,
        start_time: datetime,
        end_time: datetime,
        bar: str = '1m',
        progress_callback: Optional[callable] = None
    ) -> Tuple[bool, str, List[Dict[str, Any]]]:
        """
        获取历史K线数据 (支持大量数据下载)
        
        Args:
            symbol: 交易对符号
            bar: 时间周期
            start_time: 开始时间
            end_time: 结束时间
            progress_callback: 进度回调函数
            
        Returns:
            (success, message, processed_kline_data)
        """
        try:
            all_klines = []
            current_time = end_time
            batch_count = 0
            
            # 计算预估批次数
            total_minutes = int((end_time - start_time).total_seconds() / 60)
            estimated_batches = max(1, total_minutes // 300)  # 每批300条数据
            
            logger.warning(f"Starting historical download for {symbol}: {start_time} to {end_time}")
            logger.warning(f"Estimated batches: {estimated_batches}")
            
            while current_time > start_time:
                # 使用 after 参数获取历史数据
                after_timestamp = str(int(current_time.timestamp() * 1000))
                
                success, msg, candles = await self.get_kline_data(
                    symbol=symbol,
                    bar=bar,
                    limit=300,
                    after=after_timestamp
                )
                
                if not success:
                    logger.error(f"Failed to fetch batch: {msg}")
                    break
                
                if not candles:
                    logger.warning("No more data available")
                    break
                
                # 转换数据格式
                batch_data = self._convert_candles_to_dict(candles)
                
                # 过滤时间范围
                filtered_data = [
                    item for item in batch_data 
                    if start_time <= item['timestamp'] <= end_time
                ]
                
                all_klines.extend(filtered_data)
                batch_count += 1
                
                # 更新进度
                if progress_callback:
                    progress = min(batch_count / estimated_batches, 1.0)
                    progress_callback(
                        progress, 
                        f"下载 {symbol} 历史数据... ({batch_count}/{estimated_batches}) - {len(all_klines)} 条记录"
                    )
                
                # 更新时间指针到最早的数据时间
                if filtered_data:
                    earliest_time = min(item['timestamp'] for item in filtered_data)
                    current_time = earliest_time - timedelta(minutes=1)
                else:
                    # 如果没有有效数据，向前移动一个批次的时间
                    current_time -= timedelta(minutes=300)
                
                # 避免请求过快
                await asyncio.sleep(0.1)
            
            # 按时间排序并去重
            all_klines.sort(key=lambda x: x['timestamp'])
            
            # 去重 (基于时间戳)
            seen_timestamps = set()
            unique_klines = []
            for kline in all_klines:
                timestamp_key = kline['timestamp'].isoformat()
                if timestamp_key not in seen_timestamps:
                    seen_timestamps.add(timestamp_key)
                    unique_klines.append(kline)
            
            logger.warning(f"Historical download completed: {len(unique_klines)} records")
            return True, f"✅ 历史数据下载完成: {len(unique_klines)} 条记录", unique_klines
            
        except Exception as e:
            error_msg = f"历史数据下载失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, []
    
    def _convert_candles_to_dict(self, candles: List[List]) -> List[Dict[str, Any]]:
        """将原始K线数据转换为字典格式"""
        converted_data = []
        
        for candle in candles:
            try:
                # OKX返回的数据格式: [timestamp, open, high, low, close, volume, volCcy, volCcyQuote, confirm]
                timestamp = int(candle[0])
                dt = datetime.fromtimestamp(timestamp / 1000)
                
                open_price = float(candle[1])
                high_price = float(candle[2])
                low_price = float(candle[3])
                close_price = float(candle[4])
                volume = float(candle[5]) if candle[5] else 0.0
                
                # 计算 amount (参考 main.py 中的逻辑)
                amount = (open_price + high_price + low_price + close_price) / 4 * volume
                
                converted_data.append({
                    'timestamp': dt,
                    'open': open_price,
                    'high': high_price,
                    'low': low_price,
                    'close': close_price,
                    'volume': volume,
                    'amount': amount
                })
            except (IndexError, ValueError) as e:
                logger.warning(f"Failed to parse candle: {candle}, error: {e}")
                continue
        
        return converted_data
    
    async def get_ticker(self, symbol: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """获取ticker数据"""
        try:
            success, msg, data = await self._make_request(
                'GET',
                '/api/v5/market/ticker',
                params={'instId': symbol}
            )
            
            if not success:
                return False, msg, None
            
            tickers = data.get('data', [])
            if not tickers:
                return False, f"No ticker data for {symbol}", None
            
            ticker = tickers[0]
            ticker_data = {
                'symbol': ticker.get('instId', ''),
                'last_price': float(ticker.get('last', 0)),
                'bid_price': float(ticker.get('bidPx', 0)),
                'ask_price': float(ticker.get('askPx', 0)),
                'volume_24h': float(ticker.get('vol24h', 0)),
                'change_24h': float(ticker.get('chg24h', 0)),
                'timestamp': datetime.fromtimestamp(int(ticker.get('ts', 0)) / 1000).isoformat()
            }
            
            return True, "✅ Ticker数据获取成功", ticker_data
            
        except Exception as e:
            error_msg = f"获取Ticker数据失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, None
    
    async def get_account_balance(self) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """获取账户余额"""
        try:
            success, msg, data = await self._make_request(
                'GET',
                '/api/v5/account/balance'
            )
            
            if not success:
                return False, msg, None
            
            balance_data = data.get('data', [])
            if not balance_data:
                return False, "No balance data", None
            
            account = balance_data[0]
            details = account.get('details', [])
            
            balances = {}
            for detail in details:
                currency = detail.get('ccy', '')
                available = float(detail.get('availBal', 0))
                frozen = float(detail.get('frozenBal', 0))
                
                if available > 0 or frozen > 0:
                    balances[currency] = {
                        'available': available,
                        'frozen': frozen,
                        'total': available + frozen
                    }
            
            return True, "✅ 账户余额获取成功", balances
            
        except Exception as e:
            error_msg = f"获取账户余额失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, None


# 全局客户端实例
_client_instance = None


async def get_okx_client() -> OKXRestClient:
    """获取OKX客户端实例"""
    global _client_instance
    if _client_instance is None:
        _client_instance = OKXRestClient()
    return _client_instance


async def fetch_trading_pairs() -> Tuple[bool, str, List[str]]:
    """获取交易对的便捷函数"""
    async with OKXRestClient() as client:
        return await client.get_trading_pairs()


async def fetch_kline_data(
    symbol: str,
    bar: str = '1m',
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    progress_callback: Optional[callable] = None
) -> Tuple[bool, str, List[Dict[str, Any]]]:
    """获取K线数据的便捷函数"""
    async with OKXRestClient() as client:
        if start_time and end_time:
            # 使用历史数据下载
            return await client.get_historical_klines(
                symbol=symbol,
                start_time=start_time,
                end_time=end_time,
                bar=bar,
                progress_callback=progress_callback
            )
        else:
            # 使用简单的K线数据获取
            success, msg, candles = await client.get_kline_data(
                symbol=symbol,
                bar=bar,
                limit=100
            )
            
            if success:
                kline_data = client._convert_candles_to_dict(candles)
                return True, msg, kline_data
            else:
                return False, msg, []


async def fetch_ticker(symbol: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """获取ticker数据的便捷函数"""
    async with OKXRestClient() as client:
        return await client.get_ticker(symbol)


async def fetch_account_balance() -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """获取账户余额的便捷函数"""
    async with OKXRestClient() as client:
        return await client.get_account_balance()