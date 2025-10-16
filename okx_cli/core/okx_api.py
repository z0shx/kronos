"""
OKX API 客户端模块

提供 OKX 交易所 API 的封装和数据获取功能。
"""

import time
import hmac
import hashlib
import base64
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import requests
import pandas as pd
from urllib.parse import urljoin

from .config import get_config
from ..utils.logger import setup_logger
from ..utils.helpers import (
    timestamp_to_datetime, 
    datetime_to_timestamp,
    retry_with_backoff,
    safe_float_convert
)


class OKXAPIError(Exception):
    """OKX API 异常类"""
    pass


class RateLimiter:
    """简单的速率限制器"""
    
    def __init__(self, requests_per_second: int = 10):
        self.requests_per_second = requests_per_second
        self.min_interval = 1.0 / requests_per_second
        self.last_request_time = 0
    
    def wait_if_needed(self):
        """如果需要，等待以满足速率限制"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_interval:
            sleep_time = self.min_interval - time_since_last
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()


class OKXAPIClient:
    """OKX API 客户端"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化 OKX API 客户端
        
        Args:
            config: 配置字典，如果为 None 则从配置文件加载
        """
        if config is None:
            from .config import get_config
            full_config = get_config()
            config = full_config.get_okx_config()
            self.proxy_config = full_config.get_proxy_config()
        else:
            self.proxy_config = {}
        
        self.api_key = config.get("api_key", "")
        self.secret_key = config.get("secret_key", "")
        self.passphrase = config.get("passphrase", "")
        self.sandbox = config.get("sandbox", False)
        self.timeout = config.get("timeout", 30)
        
        # 设置基础 URL
        if self.sandbox:
            self.base_url = "https://www.okx.com"  # 沙盒环境
        else:
            self.base_url = config.get("base_url", "https://www.okx.com")
        
        # 初始化速率限制器
        rate_config = config.get("rate_limit", {})
        self.rate_limiter = RateLimiter(
            requests_per_second=rate_config.get("requests_per_second", 10)
        )
        
        # 初始化日志
        self.logger = setup_logger("okx_api")
        
        # 验证凭据
        if not self._validate_credentials():
            self.logger.warning("OKX API 凭据不完整，某些功能可能无法使用")
    
    def _validate_credentials(self) -> bool:
        """验证 API 凭据"""
        return all([
            self.api_key and self.api_key.strip(),
            self.secret_key and self.secret_key.strip(),
            self.passphrase and self.passphrase.strip()
        ])
    
    def _generate_signature(self, timestamp: str, method: str, request_path: str, body: str = "") -> str:
        """
        生成 API 签名
        
        Args:
            timestamp: 时间戳
            method: HTTP 方法
            request_path: 请求路径
            body: 请求体
        
        Returns:
            签名字符串
        """
        message = timestamp + method.upper() + request_path + body
        signature = hmac.new(
            self.secret_key.encode('utf-8'),
            message.encode('utf-8'),
            hashlib.sha256
        ).digest()
        return base64.b64encode(signature).decode('utf-8')
    
    def _get_headers(self, method: str, request_path: str, body: str = "") -> Dict[str, str]:
        """
        获取请求头
        
        Args:
            method: HTTP 方法
            request_path: 请求路径
            body: 请求体
        
        Returns:
            请求头字典
        """
        timestamp = datetime.now(timezone.utc).isoformat()[:-3] + 'Z'
        
        headers = {
            'Content-Type': 'application/json',
            'OK-ACCESS-KEY': self.api_key,
            'OK-ACCESS-SIGN': self._generate_signature(timestamp, method, request_path, body),
            'OK-ACCESS-TIMESTAMP': timestamp,
            'OK-ACCESS-PASSPHRASE': self.passphrase,
        }
        
        if self.sandbox:
            headers['x-simulated-trading'] = '1'
        
        return headers
    
    @retry_with_backoff
    def _make_request(self, method: str, endpoint: str, params: Optional[Dict] = None, data: Optional[Dict] = None) -> Dict:
        """
        发送 API 请求
        
        Args:
            method: HTTP 方法
            endpoint: API 端点
            params: URL 参数
            data: 请求数据
        
        Returns:
            响应数据
        """
        # 速率限制
        self.rate_limiter.wait_if_needed()
        
        url = urljoin(self.base_url, endpoint)
        request_path = endpoint
        
        # 构建请求体
        body = ""
        if data:
            import json
            body = json.dumps(data)
        
        # 获取请求头
        headers = self._get_headers(method, request_path, body)
        
        try:
            self.logger.debug(f"API 请求: {method} {url}")
            
            # 准备代理配置
            proxies = None
            if self.proxy_config.get("enabled", False):
                proxy_url = self.proxy_config.get("url", "")
                if proxy_url:
                    proxies = {
                        "http": proxy_url,
                        "https": proxy_url
                    }
                    self.logger.debug(f"使用代理: {proxy_url}")
            
            response = requests.request(
                method=method,
                url=url,
                headers=headers,
                params=params,
                data=body if body else None,
                timeout=self.timeout,
                proxies=proxies
            )
            
            self.logger.debug(f"API 响应: {response.status_code}")
            
            # 检查响应状态
            if response.status_code != 200:
                raise OKXAPIError(f"API 请求失败: {response.status_code} - {response.text}")
            
            # 解析响应
            result = response.json()
            
            # 检查 API 错误
            if result.get('code') != '0':
                error_msg = result.get('msg', '未知错误')
                raise OKXAPIError(f"API 错误: {result.get('code')} - {error_msg}")
            
            return result
            
        except requests.RequestException as e:
            raise OKXAPIError(f"网络请求失败: {e}")
        except Exception as e:
            raise OKXAPIError(f"请求处理失败: {e}")
    
    def get_trading_pairs(self) -> List[Dict]:
        """
        获取交易对列表
        
        Returns:
            交易对信息列表
        """
        endpoint = "/api/v5/public/instruments"
        params = {"instType": "SPOT"}
        
        response = self._make_request("GET", endpoint, params=params)
        return response.get('data', [])
    
    def get_kline_data(
        self,
        trading_pair: str,
        timeframe: str = "1H",
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        limit: int = 1000
    ) -> pd.DataFrame:
        """
        获取 K 线数据
        
        Args:
            trading_pair: 交易对 (如 "BTC-USDT")
            timeframe: 时间周期 (如 "1m", "5m", "1H", "1D")
            start_time: 开始时间 (ISO 格式或时间戳)
            end_time: 结束时间 (ISO 格式或时间戳)
            limit: 数据条数限制 (最大 1440)
        
        Returns:
            K 线数据 DataFrame
        """
        endpoint = "/api/v5/market/history-candles"
        
        # 构建参数
        params = {
            "instId": trading_pair,
            "bar": timeframe,
            "limit": min(limit, 1440)  # OKX 限制
        }
        
        # 处理时间参数
        if start_time:
            if isinstance(start_time, str) and start_time.isdigit():
                params["after"] = start_time
            else:
                # 转换为时间戳
                dt = datetime.fromisoformat(start_time.replace('Z', '+00:00'))
                params["after"] = str(datetime_to_timestamp(dt))
        
        if end_time:
            if isinstance(end_time, str) and end_time.isdigit():
                params["before"] = end_time
            else:
                # 转换为时间戳
                dt = datetime.fromisoformat(end_time.replace('Z', '+00:00'))
                params["before"] = str(datetime_to_timestamp(dt))
        
        try:
            response = self._make_request("GET", endpoint, params=params)
            data = response.get('data', [])
            
            if not data:
                self.logger.warning(f"未获取到 {trading_pair} 的 K 线数据")
                return pd.DataFrame()
            
            # 转换为 DataFrame
            df = self._convert_kline_data(data)
            
            self.logger.info(f"获取到 {len(df)} 条 {trading_pair} K 线数据")
            return df
            
        except Exception as e:
            self.logger.error(f"获取 K 线数据失败: {e}")
            raise
    
    def _convert_kline_data(self, data: List[List]) -> pd.DataFrame:
        """
        转换 K 线数据格式
        
        Args:
            data: OKX API 返回的原始数据
        
        Returns:
            标准化的 DataFrame
        """
        if not data:
            return pd.DataFrame()
        
        # OKX K 线数据格式: [timestamp, open, high, low, close, volume, volCcy, volCcyQuote, confirm]
        columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume', 'vol_ccy', 'vol_ccy_quote', 'confirm']
        
        df = pd.DataFrame(data, columns=columns)
        
        # 数据类型转换
        df['timestamp'] = pd.to_datetime(df['timestamp'].astype(int), unit='ms', utc=True)
        
        # 转换为 float32
        numeric_columns = ['open', 'high', 'low', 'close', 'volume']
        for col in numeric_columns:
            df[col] = df[col].apply(safe_float_convert)
        
        # 选择需要的列
        df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
        
        # 按时间排序
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        return df
    
    def get_ticker(self, trading_pair: str) -> Dict:
        """
        获取交易对行情信息
        
        Args:
            trading_pair: 交易对
        
        Returns:
            行情信息
        """
        endpoint = "/api/v5/market/ticker"
        params = {"instId": trading_pair}
        
        response = self._make_request("GET", endpoint, params=params)
        data = response.get('data', [])
        
        return data[0] if data else {}
    
    def get_account_balance(self) -> List[Dict]:
        """
        获取账户余额 (需要 API 权限)
        
        Returns:
            账户余额信息
        """
        if not self._validate_credentials():
            raise OKXAPIError("API 凭据未配置")
        
        endpoint = "/api/v5/account/balance"
        
        response = self._make_request("GET", endpoint)
        return response.get('data', [])
    
    def test_connection(self) -> bool:
        """
        测试 API 连接
        
        Returns:
            连接是否成功
        """
        try:
            endpoint = "/api/v5/public/time"
            response = self._make_request("GET", endpoint)
            
            if response.get('code') == '0':
                self.logger.info("OKX API 连接测试成功")
                return True
            else:
                self.logger.error("OKX API 连接测试失败")
                return False
                
        except Exception as e:
            self.logger.error(f"OKX API 连接测试失败: {e}")
            return False