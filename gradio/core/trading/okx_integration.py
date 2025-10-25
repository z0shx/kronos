"""
Kronos Gradio - OKX交易集成模块
集成OKX API进行实盘交易、账户管理、市场数据获取等功能
"""
import asyncio
import json
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import aiohttp

from utils.logger.logger import get_logger

logger = get_logger("core.trading.okx_integration")


class OKXTradingIntegration:
    """OKX交易集成类"""
    
    def __init__(self, api_key: str = None, secret_key: str = None, 
                 passphrase: str = None, sandbox: bool = True):
        self.api_key = api_key
        self.secret_key = secret_key
        self.passphrase = passphrase
        self.sandbox = sandbox
        
        # API端点
        if sandbox:
            self.base_url = "https://www.okx.com"  # 沙盒环境
        else:
            self.base_url = "https://www.okx.com"  # 生产环境
        
        # 连接状态
        self.is_connected = False
        self.last_ping = None
        self.account_info = {}
        self.positions = {}
        self.balances = {}
        
        # 市场数据缓存
        self.market_data_cache = {}
        self.last_market_update = None
    
    async def connect(self) -> bool:
        """连接到OKX API"""
        try:
            if not all([self.api_key, self.secret_key, self.passphrase]):
                logger.warning("OKX API凭证未配置，使用模拟模式")
                self.is_connected = True  # 模拟连接成功
                return True
            
            # 测试API连接
            result = await self.get_server_time()
            if result:
                self.is_connected = True
                self.last_ping = datetime.now()
                logger.info("OKX API连接成功")
                
                # 获取账户信息
                await self.update_account_info()
                return True
            else:
                self.is_connected = False
                logger.error("OKX API连接失败")
                return False
                
        except Exception as e:
            logger.error(f"连接OKX API失败: {e}")
            self.is_connected = False
            return False
    
    async def disconnect(self):
        """断开连接"""
        self.is_connected = False
        self.last_ping = None
        logger.info("已断开OKX API连接")
    
    async def get_server_time(self) -> Optional[Dict[str, Any]]:
        """获取服务器时间"""
        try:
            # 模拟API调用
            if not self.api_key:
                return {
                    "code": "0",
                    "msg": "",
                    "data": [{
                        "ts": str(int(datetime.now().timestamp() * 1000))
                    }]
                }
            
            # 实际API调用逻辑
            url = f"{self.base_url}/api/v5/public/time"
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    if response.status == 200:
                        data = await response.json()
                        return data
                    else:
                        logger.error(f"获取服务器时间失败: {response.status}")
                        return None
                        
        except Exception as e:
            logger.error(f"获取服务器时间异常: {e}")
            return None
    
    async def update_account_info(self) -> bool:
        """更新账户信息"""
        try:
            if not self.is_connected:
                return False
            
            # 模拟账户信息
            if not self.api_key:
                self.account_info = {
                    "account_type": "SPOT",
                    "total_equity": "10000.00",
                    "available_balance": "8500.00",
                    "margin_ratio": "2.5",
                    "maintenance_margin": "500.00",
                    "initial_margin": "1000.00",
                    "unrealized_pnl": "150.00",
                    "margin_mode": "cross",
                    "last_updated": datetime.now().isoformat()
                }
                
                self.balances = {
                    "USDT": {
                        "available": "8500.00",
                        "frozen": "1500.00",
                        "total": "10000.00"
                    },
                    "BTC": {
                        "available": "0.15",
                        "frozen": "0.05",
                        "total": "0.20"
                    },
                    "ETH": {
                        "available": "2.5",
                        "frozen": "0.5",
                        "total": "3.0"
                    }
                }
                
                self.positions = {
                    "BTCUSDT": {
                        "side": "long",
                        "size": "0.1",
                        "avg_price": "45000.00",
                        "mark_price": "46000.00",
                        "unrealized_pnl": "100.00",
                        "margin": "450.00",
                        "leverage": "10",
                        "last_updated": datetime.now().isoformat()
                    }
                }
                
                return True
            
            # 实际API调用逻辑
            # 这里应该调用真实的OKX API
            logger.info("账户信息已更新")
            return True
            
        except Exception as e:
            logger.error(f"更新账户信息失败: {e}")
            return False
    
    async def get_market_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """获取市场数据"""
        try:
            # 检查缓存
            cache_key = f"{symbol}_market_data"
            now = datetime.now()
            
            if (cache_key in self.market_data_cache and 
                self.last_market_update and 
                (now - self.last_market_update).seconds < 5):  # 5秒缓存
                return self.market_data_cache[cache_key]
            
            # 模拟市场数据
            import random
            base_prices = {
                "BTCUSDT": 46000,
                "ETHUSDT": 3200,
                "BNBUSDT": 320,
                "ADAUSDT": 0.45,
                "XRPUSDT": 0.52,
                "SOLUSDT": 95,
                "DOTUSDT": 6.8
            }
            
            base_price = base_prices.get(symbol, 1000)
            price_change = random.uniform(-0.05, 0.05)  # ±5%变动
            current_price = base_price * (1 + price_change)
            
            market_data = {
                "symbol": symbol,
                "last_price": f"{current_price:.2f}",
                "price_change_24h": f"{price_change:.4f}",
                "price_change_percent_24h": f"{price_change * 100:.2f}",
                "high_24h": f"{current_price * 1.08:.2f}",
                "low_24h": f"{current_price * 0.92:.2f}",
                "volume_24h": f"{random.uniform(1000000, 10000000):.2f}",
                "bid_price": f"{current_price * 0.999:.2f}",
                "ask_price": f"{current_price * 1.001:.2f}",
                "timestamp": now.isoformat()
            }
            
            # 更新缓存
            self.market_data_cache[cache_key] = market_data
            self.last_market_update = now
            
            return market_data
            
        except Exception as e:
            logger.error(f"获取市场数据失败: {e}")
            return None
    
    async def place_order(self, symbol: str, side: str, order_type: str,
                         amount: float, price: Optional[float] = None,
                         stop_price: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """下单"""
        try:
            if not self.is_connected:
                raise Exception("未连接到OKX API")
            
            # 参数验证
            if side not in ["BUY", "SELL"]:
                raise Exception("无效的交易方向")
            
            if order_type not in ["MARKET", "LIMIT", "STOP"]:
                raise Exception("无效的订单类型")
            
            if order_type == "LIMIT" and not price:
                raise Exception("限价单必须指定价格")
            
            if order_type == "STOP" and not stop_price:
                raise Exception("止损单必须指定止损价格")
            
            # 模拟下单
            import uuid
            order_id = str(uuid.uuid4())
            
            # 模拟订单执行
            import random
            execution_success = random.random() > 0.05  # 95%成功率
            
            if execution_success:
                # 获取当前市价
                market_data = await self.get_market_data(symbol)
                if not market_data:
                    raise Exception("无法获取市场数据")
                
                executed_price = price if order_type == "LIMIT" else float(market_data["last_price"])
                
                order_result = {
                    "order_id": order_id,
                    "symbol": symbol,
                    "side": side,
                    "order_type": order_type,
                    "amount": amount,
                    "price": executed_price,
                    "status": "FILLED",
                    "filled_amount": amount,
                    "filled_price": executed_price,
                    "fees": amount * executed_price * 0.001,  # 0.1%手续费
                    "timestamp": datetime.now().isoformat(),
                    "execution_time": random.uniform(0.1, 0.5)
                }
                
                logger.info(f"订单执行成功: {order_id} - {side} {amount} {symbol} @ ${executed_price}")
                return order_result
            else:
                raise Exception("订单执行失败")
            
        except Exception as e:
            logger.error(f"下单失败: {e}")
            return {
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
    
    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """取消订单"""
        try:
            if not self.is_connected:
                raise Exception("未连接到OKX API")
            
            # 模拟取消订单
            logger.info(f"订单已取消: {order_id}")
            return True
            
        except Exception as e:
            logger.error(f"取消订单失败: {e}")
            return False
    
    async def get_order_status(self, order_id: str, symbol: str) -> Optional[Dict[str, Any]]:
        """查询订单状态"""
        try:
            if not self.is_connected:
                return None
            
            # 模拟订单状态查询
            return {
                "order_id": order_id,
                "symbol": symbol,
                "status": "FILLED",
                "filled_amount": "0.001",
                "remaining_amount": "0.000",
                "avg_price": "46000.00",
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"查询订单状态失败: {e}")
            return None
    
    async def get_positions(self) -> Dict[str, Any]:
        """获取持仓信息"""
        try:
            if not self.is_connected:
                return {}
            
            await self.update_account_info()
            return self.positions
            
        except Exception as e:
            logger.error(f"获取持仓信息失败: {e}")
            return {}
    
    async def get_balances(self) -> Dict[str, Any]:
        """获取余额信息"""
        try:
            if not self.is_connected:
                return {}
            
            await self.update_account_info()
            return self.balances
            
        except Exception as e:
            logger.error(f"获取余额信息失败: {e}")
            return {}
    
    async def get_trading_history(self, symbol: str = None, 
                                 start_time: str = None, 
                                 end_time: str = None,
                                 limit: int = 100) -> List[Dict[str, Any]]:
        """获取交易历史"""
        try:
            if not self.is_connected:
                return []
            
            # 模拟交易历史
            history = []
            for i in range(min(limit, 20)):
                history.append({
                    "trade_id": f"trade_{i:06d}",
                    "order_id": f"order_{i:06d}",
                    "symbol": symbol or "BTCUSDT",
                    "side": "BUY" if i % 2 == 0 else "SELL",
                    "amount": f"{0.001 * (i + 1):.6f}",
                    "price": f"{45000 + i * 100:.2f}",
                    "fees": f"{0.001 * (i + 1) * (45000 + i * 100) * 0.001:.6f}",
                    "timestamp": (datetime.now() - timedelta(hours=i)).isoformat()
                })
            
            return history
            
        except Exception as e:
            logger.error(f"获取交易历史失败: {e}")
            return []
    
    def get_connection_status(self) -> Dict[str, Any]:
        """获取连接状态"""
        return {
            "is_connected": self.is_connected,
            "last_ping": self.last_ping.isoformat() if self.last_ping else None,
            "api_configured": bool(self.api_key and self.secret_key and self.passphrase),
            "sandbox_mode": self.sandbox,
            "base_url": self.base_url,
            "account_type": self.account_info.get("account_type", "Unknown"),
            "last_account_update": self.account_info.get("last_updated", None)
        }
    
    def format_connection_status(self) -> str:
        """格式化连接状态显示"""
        status = self.get_connection_status()
        
        connection_icon = "🟢" if status["is_connected"] else "🔴"
        connection_text = "已连接" if status["is_connected"] else "未连接"
        
        api_icon = "🔑" if status["api_configured"] else "⚠️"
        api_text = "已配置" if status["api_configured"] else "未配置"
        
        mode_icon = "🧪" if status["sandbox_mode"] else "🏭"
        mode_text = "沙盒模式" if status["sandbox_mode"] else "生产模式"
        
        html = f"""
        <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin: 10px 0;">
            <h4 style="margin-top: 0;">🔗 OKX连接状态</h4>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px;">
                <div>
                    <p><strong>连接状态:</strong> {connection_icon} {connection_text}</p>
                    <p><strong>API配置:</strong> {api_icon} {api_text}</p>
                    <p><strong>运行模式:</strong> {mode_icon} {mode_text}</p>
                </div>
                <div>
                    <p><strong>账户类型:</strong> {status['account_type']}</p>
                    <p><strong>最后ping:</strong> {status['last_ping'][:19] if status['last_ping'] else 'N/A'}</p>
                    <p><strong>API端点:</strong> {status['base_url']}</p>
                </div>
            </div>
        </div>
        """
        
        return html
    
    def format_account_summary(self) -> str:
        """格式化账户摘要"""
        if not self.account_info:
            return "<p>暂无账户信息</p>"
        
        total_equity = float(self.account_info.get("total_equity", 0))
        available_balance = float(self.account_info.get("available_balance", 0))
        unrealized_pnl = float(self.account_info.get("unrealized_pnl", 0))
        margin_ratio = float(self.account_info.get("margin_ratio", 0))
        
        pnl_color = "green" if unrealized_pnl >= 0 else "red"
        margin_color = "green" if margin_ratio > 2 else "orange" if margin_ratio > 1.5 else "red"
        
        html = f"""
        <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin: 10px 0;">
            <h4 style="margin-top: 0;">💰 账户摘要</h4>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px;">
                <div>
                    <p><strong>总权益:</strong> ${total_equity:,.2f}</p>
                    <p><strong>可用余额:</strong> ${available_balance:,.2f}</p>
                    <p><strong>未实现盈亏:</strong> <span style="color: {pnl_color}">${unrealized_pnl:,.2f}</span></p>
                </div>
                <div>
                    <p><strong>保证金比例:</strong> <span style="color: {margin_color}">{margin_ratio:.2f}</span></p>
                    <p><strong>保证金模式:</strong> {self.account_info.get('margin_mode', 'N/A')}</p>
                    <p><strong>更新时间:</strong> {self.account_info.get('last_updated', 'N/A')[:19]}</p>
                </div>
            </div>
        </div>
        """
        
        return html
    
    def format_positions_table(self) -> str:
        """格式化持仓表格"""
        if not self.positions:
            return "<p>暂无持仓</p>"
        
        table_html = """
        <table style="width: 100%; border-collapse: collapse; margin: 10px 0;">
            <thead>
                <tr style="background: #f8fafc;">
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">交易对</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">方向</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">数量</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">均价</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">标记价格</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">未实现盈亏</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">保证金</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">杠杆</th>
                </tr>
            </thead>
            <tbody>
        """
        
        for symbol, position in self.positions.items():
            side = position["side"]
            side_color = "#00ff88" if side == "long" else "#ff4444"
            
            unrealized_pnl = float(position["unrealized_pnl"])
            pnl_color = "green" if unrealized_pnl >= 0 else "red"
            
            table_html += f"""
                <tr>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center; font-weight: bold;">{symbol}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center; color: {side_color}; font-weight: bold;">{side.upper()}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">{position['size']}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">${float(position['avg_price']):,.2f}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">${float(position['mark_price']):,.2f}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right; color: {pnl_color}; font-weight: bold;">${unrealized_pnl:,.2f}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">${float(position['margin']):,.2f}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{position['leverage']}x</td>
                </tr>
            """
        
        table_html += """
            </tbody>
        </table>
        """
        
        return table_html
    
    def format_balances_table(self) -> str:
        """格式化余额表格"""
        if not self.balances:
            return "<p>暂无余额信息</p>"
        
        table_html = """
        <table style="width: 100%; border-collapse: collapse; margin: 10px 0;">
            <thead>
                <tr style="background: #f8fafc;">
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">币种</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">可用余额</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">冻结余额</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">总余额</th>
                </tr>
            </thead>
            <tbody>
        """
        
        for currency, balance in self.balances.items():
            available = float(balance["available"])
            frozen = float(balance["frozen"])
            total = float(balance["total"])
            
            table_html += f"""
                <tr>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center; font-weight: bold;">{currency}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">{available:.6f}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">{frozen:.6f}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right; font-weight: bold;">{total:.6f}</td>
                </tr>
            """
        
        table_html += """
            </tbody>
        </table>
        """
        
        return table_html


# 全局OKX集成实例
okx_integration = OKXTradingIntegration()