"""
Kronos Gradio - OKX WebSocket API 客户端
独立实现，不依赖 okx_api/ 目录
"""
import asyncio
import websockets
import json
import hmac
import hashlib
import base64
import time
from datetime import datetime
from typing import Dict, Any, Optional, Callable, List
from config.settings import app_settings
from utils.logger.logger import get_logger

logger = get_logger("api.okx_websocket")


class OKXWebSocketClient:
    """OKX WebSocket API 客户端"""
    
    def __init__(self):
        self.ws_url = "wss://ws.okx.com:8443/ws/v5/public"
        self.private_ws_url = "wss://ws.okx.com:8443/ws/v5/private"
        
        self.api_key = app_settings.okx_api.api_key
        self.secret_key = app_settings.okx_api.secret_key
        self.passphrase = app_settings.okx_api.passphrase
        self.is_sandbox = app_settings.okx_api.sandbox
        
        self.websocket = None
        self.is_connected = False
        self.subscriptions = {}
        self.message_handlers = {}
        self.ping_task = None
        
    async def connect(self, private: bool = False) -> Tuple[bool, str]:
        """连接WebSocket"""
        try:
            url = self.private_ws_url if private else self.ws_url
            
            self.websocket = await websockets.connect(
                url,
                ping_interval=20,
                ping_timeout=10,
                close_timeout=10
            )
            
            self.is_connected = True
            
            # 如果是私有连接，需要进行身份验证
            if private:
                success, msg = await self._authenticate()
                if not success:
                    await self.disconnect()
                    return False, f"Authentication failed: {msg}"
            
            # 启动消息处理任务
            asyncio.create_task(self._message_handler())
            
            # 启动心跳任务
            self.ping_task = asyncio.create_task(self._ping_handler())
            
            logger.warning(f"WebSocket connected: {'private' if private else 'public'}")
            return True, "✅ WebSocket连接成功"
            
        except Exception as e:
            error_msg = f"WebSocket连接失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    async def disconnect(self):
        """断开WebSocket连接"""
        try:
            self.is_connected = False
            
            if self.ping_task:
                self.ping_task.cancel()
                self.ping_task = None
            
            if self.websocket:
                await self.websocket.close()
                self.websocket = None
            
            self.subscriptions.clear()
            self.message_handlers.clear()
            
            logger.warning("WebSocket disconnected")
            
        except Exception as e:
            logger.error(f"Error during disconnect: {e}")
    
    def _generate_signature(self, timestamp: str, method: str, request_path: str) -> str:
        """生成签名"""
        try:
            message = timestamp + method + request_path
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
    
    async def _authenticate(self) -> Tuple[bool, str]:
        """身份验证"""
        try:
            timestamp = str(int(time.time()))
            signature = self._generate_signature(timestamp, 'GET', '/users/self/verify')
            
            auth_message = {
                "op": "login",
                "args": [{
                    "apiKey": self.api_key,
                    "passphrase": self.passphrase,
                    "timestamp": timestamp,
                    "sign": signature
                }]
            }
            
            await self.websocket.send(json.dumps(auth_message))
            
            # 等待认证响应
            response = await asyncio.wait_for(self.websocket.recv(), timeout=10)
            response_data = json.loads(response)
            
            if response_data.get('event') == 'login' and response_data.get('code') == '0':
                return True, "Authentication successful"
            else:
                error_msg = response_data.get('msg', 'Unknown authentication error')
                return False, error_msg
                
        except Exception as e:
            return False, f"Authentication error: {str(e)}"
    
    async def _message_handler(self):
        """消息处理器"""
        try:
            while self.is_connected and self.websocket:
                try:
                    message = await asyncio.wait_for(self.websocket.recv(), timeout=1)
                    await self._process_message(message)
                except asyncio.TimeoutError:
                    continue
                except websockets.exceptions.ConnectionClosed:
                    logger.warning("WebSocket connection closed")
                    self.is_connected = False
                    break
                except Exception as e:
                    logger.error(f"Message handler error: {e}")
                    
        except Exception as e:
            logger.error(f"Message handler failed: {e}")
            self.is_connected = False
    
    async def _process_message(self, message: str):
        """处理接收到的消息"""
        try:
            data = json.loads(message)
            
            # 处理不同类型的消息
            if 'event' in data:
                # 事件消息（订阅确认、错误等）
                await self._handle_event_message(data)
            elif 'arg' in data and 'data' in data:
                # 数据消息
                await self._handle_data_message(data)
            else:
                logger.warning(f"Unknown message format: {data}")
                
        except json.JSONDecodeError:
            logger.error(f"Invalid JSON message: {message}")
        except Exception as e:
            logger.error(f"Error processing message: {e}")
    
    async def _handle_event_message(self, data: Dict[str, Any]):
        """处理事件消息"""
        event = data.get('event')
        code = data.get('code', '')
        msg = data.get('msg', '')
        
        if event == 'subscribe':
            if code == '0':
                logger.warning(f"Subscription successful: {data.get('arg', {})}")
            else:
                logger.error(f"Subscription failed: {msg}")
        elif event == 'unsubscribe':
            if code == '0':
                logger.warning(f"Unsubscription successful: {data.get('arg', {})}")
            else:
                logger.error(f"Unsubscription failed: {msg}")
        elif event == 'error':
            logger.error(f"WebSocket error: {msg}")
    
    async def _handle_data_message(self, data: Dict[str, Any]):
        """处理数据消息"""
        try:
            arg = data.get('arg', {})
            channel = arg.get('channel', '')
            inst_id = arg.get('instId', '')
            
            # 构造处理器键
            handler_key = f"{channel}:{inst_id}" if inst_id else channel
            
            # 调用对应的处理器
            if handler_key in self.message_handlers:
                handler = self.message_handlers[handler_key]
                await handler(data)
            else:
                # 默认处理器
                logger.warning(f"Received data for {handler_key}: {len(data.get('data', []))} items")
                
        except Exception as e:
            logger.error(f"Error handling data message: {e}")
    
    async def _ping_handler(self):
        """心跳处理器"""
        try:
            while self.is_connected and self.websocket:
                await asyncio.sleep(25)  # 每25秒发送一次ping
                if self.is_connected and self.websocket:
                    ping_message = {"op": "ping"}
                    await self.websocket.send(json.dumps(ping_message))
                    
        except Exception as e:
            logger.error(f"Ping handler error: {e}")
    
    async def subscribe(
        self,
        channel: str,
        inst_id: str = None,
        handler: Optional[Callable] = None
    ) -> Tuple[bool, str]:
        """订阅频道"""
        try:
            if not self.is_connected or not self.websocket:
                return False, "WebSocket not connected"
            
            # 构造订阅参数
            arg = {"channel": channel}
            if inst_id:
                arg["instId"] = inst_id
            
            subscribe_message = {
                "op": "subscribe",
                "args": [arg]
            }
            
            await self.websocket.send(json.dumps(subscribe_message))
            
            # 保存订阅信息
            sub_key = f"{channel}:{inst_id}" if inst_id else channel
            self.subscriptions[sub_key] = arg
            
            # 保存消息处理器
            if handler:
                self.message_handlers[sub_key] = handler
            
            logger.warning(f"Subscribed to {sub_key}")
            return True, f"✅ 订阅成功: {sub_key}"
            
        except Exception as e:
            error_msg = f"订阅失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    async def unsubscribe(self, channel: str, inst_id: str = None) -> Tuple[bool, str]:
        """取消订阅"""
        try:
            if not self.is_connected or not self.websocket:
                return False, "WebSocket not connected"
            
            # 构造取消订阅参数
            arg = {"channel": channel}
            if inst_id:
                arg["instId"] = inst_id
            
            unsubscribe_message = {
                "op": "unsubscribe",
                "args": [arg]
            }
            
            await self.websocket.send(json.dumps(unsubscribe_message))
            
            # 移除订阅信息
            sub_key = f"{channel}:{inst_id}" if inst_id else channel
            self.subscriptions.pop(sub_key, None)
            self.message_handlers.pop(sub_key, None)
            
            logger.warning(f"Unsubscribed from {sub_key}")
            return True, f"✅ 取消订阅成功: {sub_key}"
            
        except Exception as e:
            error_msg = f"取消订阅失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    async def subscribe_ticker(self, inst_id: str, handler: Optional[Callable] = None) -> Tuple[bool, str]:
        """订阅ticker数据"""
        return await self.subscribe("tickers", inst_id, handler)
    
    async def subscribe_kline(
        self,
        inst_id: str,
        bar: str = "1m",
        handler: Optional[Callable] = None
    ) -> Tuple[bool, str]:
        """订阅K线数据"""
        channel = f"candle{bar}"
        return await self.subscribe(channel, inst_id, handler)
    
    async def subscribe_orderbook(self, inst_id: str, handler: Optional[Callable] = None) -> Tuple[bool, str]:
        """订阅订单簿数据"""
        return await self.subscribe("books", inst_id, handler)
    
    async def subscribe_trades(self, inst_id: str, handler: Optional[Callable] = None) -> Tuple[bool, str]:
        """订阅成交数据"""
        return await self.subscribe("trades", inst_id, handler)
    
    def get_subscriptions(self) -> Dict[str, Dict[str, Any]]:
        """获取当前订阅列表"""
        return self.subscriptions.copy()
    
    def is_subscribed(self, channel: str, inst_id: str = None) -> bool:
        """检查是否已订阅"""
        sub_key = f"{channel}:{inst_id}" if inst_id else channel
        return sub_key in self.subscriptions


# 全局WebSocket客户端实例
_ws_client_instance = None


def get_ws_client() -> OKXWebSocketClient:
    """获取WebSocket客户端实例"""
    global _ws_client_instance
    if _ws_client_instance is None:
        _ws_client_instance = OKXWebSocketClient()
    return _ws_client_instance


async def create_ticker_handler(callback: Callable[[Dict[str, Any]], None]) -> Callable:
    """创建ticker数据处理器"""
    async def handler(data: Dict[str, Any]):
        try:
            ticker_data = data.get('data', [])
            for ticker in ticker_data:
                processed_ticker = {
                    'symbol': ticker.get('instId', ''),
                    'last_price': float(ticker.get('last', 0)),
                    'bid_price': float(ticker.get('bidPx', 0)),
                    'ask_price': float(ticker.get('askPx', 0)),
                    'volume_24h': float(ticker.get('vol24h', 0)),
                    'change_24h': float(ticker.get('chg24h', 0)),
                    'timestamp': datetime.fromtimestamp(int(ticker.get('ts', 0)) / 1000).isoformat()
                }
                callback(processed_ticker)
        except Exception as e:
            logger.error(f"Error processing ticker data: {e}")
    
    return handler


async def create_kline_handler(callback: Callable[[Dict[str, Any]], None]) -> Callable:
    """创建K线数据处理器"""
    async def handler(data: Dict[str, Any]):
        try:
            kline_data = data.get('data', [])
            for kline in kline_data:
                # OKX K线数据格式: [timestamp, open, high, low, close, volume, volCcy, volCcyQuote, confirm]
                processed_kline = {
                    'timestamp': datetime.fromtimestamp(int(kline[0]) / 1000).isoformat(),
                    'open': float(kline[1]),
                    'high': float(kline[2]),
                    'low': float(kline[3]),
                    'close': float(kline[4]),
                    'volume': float(kline[5]),
                    'confirm': kline[8] == '1'  # 是否确认
                }
                callback(processed_kline)
        except Exception as e:
            logger.error(f"Error processing kline data: {e}")
    
    return handler


async def start_realtime_data_stream(
    symbols: List[str],
    channels: List[str] = None,
    handlers: Dict[str, Callable] = None
) -> Tuple[bool, str, OKXWebSocketClient]:
    """启动实时数据流"""
    try:
        if channels is None:
            channels = ["tickers"]
        
        if handlers is None:
            handlers = {}
        
        client = get_ws_client()
        
        # 连接WebSocket
        success, msg = await client.connect()
        if not success:
            return False, msg, client
        
        # 订阅数据
        for symbol in symbols:
            for channel in channels:
                handler = handlers.get(f"{channel}:{symbol}")
                success, msg = await client.subscribe(channel, symbol, handler)
                if not success:
                    logger.error(f"Failed to subscribe {channel} for {symbol}: {msg}")
        
        return True, "✅ 实时数据流启动成功", client
        
    except Exception as e:
        error_msg = f"启动实时数据流失败: {str(e)}"
        logger.error(error_msg)
        return False, error_msg, None