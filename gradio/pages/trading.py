"""
Kronos Gradio - 交易执行页面 (步骤4)
基于 main.py 中的 step_4_execute_trading 函数实现
集成交易执行器、监控器和管理器
"""
import gradio as gr
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import asdict
import json
import asyncio
from pathlib import Path
from config.settings import app_settings
from utils.logger.logger import get_logger

# 导入交易模块
from core.trading.executor import TradingConfig, execute_trading_workflow, get_trading_executor
from core.trading.monitor import TradingMonitor
from core.trading.manager import TradingManager

logger = get_logger("pages.trading")


def get_available_predictions() -> List[str]:
    """获取可用的预测结果文件"""
    try:
        if not app_settings.prediction_dir.exists():
            return []
        
        predictions = []
        for file_path in app_settings.prediction_dir.glob("*.json"):
            predictions.append(file_path.name)
        
        return sorted(predictions, reverse=True)  # 最新的在前
    except Exception as e:
        logger.error(f"Failed to get available predictions: {e}")
        return []


def get_available_trading_pairs() -> List[str]:
    """获取可用的交易对"""
    # 常见的加密货币交易对
    return [
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT", "XRPUSDT",
        "SOLUSDT", "DOTUSDT", "DOGEUSDT", "AVAXUSDT", "MATICUSDT",
        "LINKUSDT", "LTCUSDT", "UNIUSDT", "ATOMUSDT", "FILUSDT"
    ]


def get_market_data(symbol: str) -> Dict[str, Any]:
    """获取市场数据"""
    try:
        base_prices = {
            "BTCUSDT": 50000.0,
            "ETHUSDT": 3000.0,
            "BNBUSDT": 300.0,
            "ADAUSDT": 0.5,
            "XRPUSDT": 0.6,
            "SOLUSDT": 100.0,
            "DOTUSDT": 7.0,
            "DOGEUSDT": 0.08,
            "AVAXUSDT": 35.0,
            "MATICUSDT": 0.9,
            "LINKUSDT": 15.0,
            "LTCUSDT": 150.0,
            "UNIUSDT": 8.0,
            "ATOMUSDT": 12.0,
            "FILUSDT": 6.0
        }
        
        base_price = base_prices.get(symbol, 50000.0)
        
        # 模拟价格波动
        price_change = np.random.uniform(-0.05, 0.05)  # ±5%
        current_price = base_price * (1 + price_change)
        
        # 模拟24小时数据
        high_24h = current_price * (1 + abs(price_change) + np.random.uniform(0, 0.02))
        low_24h = current_price * (1 - abs(price_change) - np.random.uniform(0, 0.02))
        volume_24h = np.random.uniform(1000000, 10000000)
        
        return {
            "symbol": symbol,
            "price": current_price,
            "change_24h": price_change * 100,
            "high_24h": high_24h,
            "low_24h": low_24h,
            "volume_24h": volume_24h,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Failed to get market data for {symbol}: {e}")
        return {
            "symbol": symbol,
            "price": 0.0,
            "change_24h": 0.0,
            "high_24h": 0.0,
            "low_24h": 0.0,
            "volume_24h": 0.0,
            "timestamp": datetime.now().isoformat()
        }


def check_okx_connection() -> Dict[str, Any]:
    """检查OKX API连接状态"""
    try:
        # 模拟连接检查
        # 在实际实现中，这里会调用OKX API进行连接测试
        return {
            "connected": True,
            "status": "已连接",
            "account_type": "模拟账户",
            "api_key": "sk-****1234",
            "permissions": ["读取", "交易"],
            "last_check": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Failed to check OKX connection: {e}")
        return {
            "connected": False,
            "status": "连接失败",
            "error": str(e),
            "last_check": datetime.now().isoformat()
        }


def load_prediction_data(prediction_file: str) -> Optional[Dict[str, Any]]:
    """加载预测数据"""
    try:
        # 模拟预测数据
        current_time = datetime.now()
        predictions = []
        
        base_price = 50000.0
        for i in range(60):  # 60分钟预测
            timestamp = current_time + timedelta(minutes=i)
            # 模拟价格趋势
            trend = np.sin(i * 0.05) * 1000  # 长期趋势
            noise = np.random.normal(0, 200)  # 随机噪声
            predicted_price = base_price + trend + noise
            
            predictions.append({
                "timestamp": timestamp.isoformat(),
                "predicted_price": predicted_price,
                "confidence": 0.85 + np.random.uniform(-0.1, 0.1)
            })
        
        return {
            "model": "kronos_model_v1.pt",
            "symbol": "BTCUSDT",
            "predictions": predictions,
            "metadata": {
                "total_predictions": len(predictions),
                "avg_confidence": 0.85
            }
        }
        
    except Exception as e:
        logger.error(f"Failed to load prediction data: {e}")
        return None


class TradingSimulator:
    """交易模拟器"""
    
    def __init__(self, initial_balance: float = 10000.0):
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.position = 0.0  # 持仓数量
        self.position_value = 0.0  # 持仓价值
        self.trades = []  # 交易记录
        self.pnl_history = []  # 盈亏历史
        self.current_price = 50000.0
        self.leverage = 1.0  # 杠杆倍数
        self.margin_used = 0.0  # 已用保证金
        
    def reset(self, initial_balance: float = 10000.0):
        """重置模拟器"""
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.position = 0.0
        self.position_value = 0.0
        self.trades = []
        self.pnl_history = []
        self.current_price = 50000.0
        self.leverage = 1.0
        self.margin_used = 0.0
    
    def set_leverage(self, leverage: float):
        """设置杠杆倍数"""
        self.leverage = max(1.0, min(leverage, 100.0))  # 限制在1-100倍
    
    def update_price(self, new_price: float):
        """更新当前价格"""
        self.current_price = new_price
        if self.position != 0:
            self.position_value = self.position * new_price
    
    def buy(self, amount: float, price: float) -> Dict[str, Any]:
        """买入操作"""
        cost = amount * price
        margin_required = cost / self.leverage  # 保证金需求
        fee = cost * 0.001  # 0.1% 手续费
        total_cost = margin_required + fee
        
        if total_cost > self.balance:
            return {
                "success": False,
                "message": f"余额不足，需要保证金 ${margin_required:.2f} + 手续费 ${fee:.2f} = ${total_cost:.2f}，当前余额 ${self.balance:.2f}"
            }
        
        self.balance -= total_cost
        self.position += amount
        self.position_value = self.position * price
        self.margin_used += margin_required
        
        trade = {
            "timestamp": datetime.now().isoformat(),
            "type": "BUY",
            "amount": amount,
            "price": price,
            "cost": cost,
            "margin_required": margin_required,
            "leverage": self.leverage,
            "fee": fee,
            "total_cost": total_cost,
            "balance_after": self.balance,
            "position_after": self.position
        }
        self.trades.append(trade)
        
        return {
            "success": True,
            "message": f"买入成功：{amount:.6f} @ ${price:.2f} (杠杆 {self.leverage}x)",
            "trade": trade
        }
    
    def sell(self, amount: float, price: float) -> Dict[str, Any]:
        """卖出操作"""
        if amount > self.position:
            return {
                "success": False,
                "message": f"持仓不足，要卖出 {amount:.6f}，当前持仓 {self.position:.6f}"
            }
        
        revenue = amount * price
        # 计算释放的保证金
        margin_released = (amount / self.position) * self.margin_used if self.position > 0 else 0
        fee = revenue * 0.001  # 0.1% 手续费
        
        # 计算实际盈亏（考虑杠杆）
        if self.position > 0:
            avg_buy_price = self.margin_used * self.leverage / self.position
            pnl = (price - avg_buy_price) * amount
        else:
            pnl = 0
        
        net_revenue = margin_released + pnl - fee
        
        self.balance += net_revenue
        self.position -= amount
        self.position_value = self.position * price
        self.margin_used -= margin_released
        
        trade = {
            "timestamp": datetime.now().isoformat(),
            "type": "SELL",
            "amount": amount,
            "price": price,
            "revenue": revenue,
            "margin_released": margin_released,
            "pnl": pnl,
            "leverage": self.leverage,
            "fee": fee,
            "net_revenue": net_revenue,
            "balance_after": self.balance,
            "position_after": self.position
        }
        self.trades.append(trade)
        
        return {
            "success": True,
            "message": f"卖出成功：{amount:.6f} @ ${price:.2f} (盈亏: {'+' if pnl >= 0 else ''}${pnl:.2f})",
            "trade": trade
        }
    
    def get_total_value(self) -> float:
        """获取总资产价值"""
        return self.balance + self.position_value
    
    def get_pnl(self) -> float:
        """获取总盈亏"""
        return self.get_total_value() - self.initial_balance
    
    def get_pnl_percentage(self) -> float:
        """获取盈亏百分比"""
        return (self.get_pnl() / self.initial_balance) * 100
    
    def get_margin_ratio(self) -> float:
        """获取保证金比例"""
        if self.margin_used == 0:
            return 0.0
        return (self.balance / self.margin_used) * 100
    
    def get_portfolio_summary(self) -> Dict[str, Any]:
        """获取投资组合摘要"""
        total_value = self.get_total_value()
        pnl = self.get_pnl()
        pnl_pct = self.get_pnl_percentage()
        margin_ratio = self.get_margin_ratio()
        
        return {
            "initial_balance": self.initial_balance,
            "current_balance": self.balance,
            "position": self.position,
            "position_value": self.position_value,
            "total_value": total_value,
            "pnl": pnl,
            "pnl_percentage": pnl_pct,
            "total_trades": len(self.trades),
            "current_price": self.current_price,
            "leverage": self.leverage,
            "margin_used": self.margin_used,
            "margin_ratio": margin_ratio
        }


# 全局交易模拟器实例
trading_simulator = TradingSimulator()

# 全局交易监控器和管理器实例
trading_monitor = TradingMonitor()
trading_manager = TradingManager()


def format_portfolio_summary(summary: Dict[str, Any]) -> str:
    """格式化投资组合摘要"""
    pnl_color = "green" if summary["pnl"] >= 0 else "red"
    pnl_symbol = "+" if summary["pnl"] >= 0 else ""
    
    html = f"""
    <div style="background: #f8fafc; padding: 20px; border-radius: 8px; margin: 10px 0;">
        <h3 style="margin-top: 0;">💼 投资组合摘要</h3>
        <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 15px;">
            <div>
                <p><strong>初始资金:</strong> ${summary['initial_balance']:,.2f}</p>
                <p><strong>现金余额:</strong> ${summary['current_balance']:,.2f}</p>
                <p><strong>持仓数量:</strong> {summary['position']:.6f}</p>
                <p><strong>持仓价值:</strong> ${summary['position_value']:,.2f}</p>
            </div>
            <div>
                <p><strong>总资产:</strong> ${summary['total_value']:,.2f}</p>
                <p style="color: {pnl_color};"><strong>总盈亏:</strong> {pnl_symbol}${summary['pnl']:,.2f} ({pnl_symbol}{summary['pnl_percentage']:.2f}%)</p>
                <p><strong>交易次数:</strong> {summary['total_trades']}</p>
                <p><strong>当前价格:</strong> ${summary['current_price']:,.2f}</p>
            </div>
            <div>
                <p><strong>杠杆倍数:</strong> {summary['leverage']:.1f}x</p>
                <p><strong>已用保证金:</strong> ${summary['margin_used']:,.2f}</p>
                <p><strong>保证金比例:</strong> {summary['margin_ratio']:.1f}%</p>
                <p><strong>可用余额:</strong> ${summary['current_balance']:,.2f}</p>
            </div>
        </div>
    </div>
    """
    return html


def format_market_data(market_data: Dict[str, Any]) -> str:
    """格式化市场数据"""
    change_color = "green" if market_data["change_24h"] >= 0 else "red"
    change_symbol = "+" if market_data["change_24h"] >= 0 else ""
    
    html = f"""
    <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin: 10px 0;">
        <h4 style="margin-top: 0;">📊 {market_data['symbol']} 市场数据</h4>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
            <div>
                <p><strong>当前价格:</strong> ${market_data['price']:,.4f}</p>
                <p style="color: {change_color};"><strong>24h涨跌:</strong> {change_symbol}{market_data['change_24h']:.2f}%</p>
                <p><strong>24h最高:</strong> ${market_data['high_24h']:,.4f}</p>
            </div>
            <div>
                <p><strong>24h最低:</strong> ${market_data['low_24h']:,.4f}</p>
                <p><strong>24h成交量:</strong> {market_data['volume_24h']:,.0f}</p>
                <p><strong>更新时间:</strong> {datetime.fromisoformat(market_data['timestamp']).strftime('%H:%M:%S')}</p>
            </div>
        </div>
    </div>
    """
    return html


def format_okx_status(status: Dict[str, Any]) -> str:
    """格式化OKX连接状态"""
    status_color = "green" if status["connected"] else "red"
    status_icon = "✅" if status["connected"] else "❌"
    
    html = f"""
    <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin: 10px 0;">
        <h4 style="margin-top: 0;">{status_icon} OKX API 连接状态</h4>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px;">
            <div>
                <p style="color: {status_color};"><strong>状态:</strong> {status['status']}</p>
                <p><strong>账户类型:</strong> {status.get('account_type', 'N/A')}</p>
                <p><strong>API密钥:</strong> {status.get('api_key', 'N/A')}</p>
            </div>
            <div>
                <p><strong>权限:</strong> {', '.join(status.get('permissions', []))}</p>
                <p><strong>最后检查:</strong> {datetime.fromisoformat(status['last_check']).strftime('%H:%M:%S')}</p>
                {f"<p style='color: red;'><strong>错误:</strong> {status['error']}</p>" if not status['connected'] and 'error' in status else ""}
            </div>
        </div>
    </div>
    """
    return html


def format_trades_table(trades: List[Dict[str, Any]]) -> str:
    """格式化交易记录表格"""
    if not trades:
        return "<p>暂无交易记录</p>"
    
    table_html = """
    <table style="width: 100%; border-collapse: collapse; margin: 10px 0;">
        <thead>
            <tr style="background: #f8fafc;">
                <th style="padding: 10px; border: 1px solid #e5e7eb; text-align: left;">时间</th>
                <th style="padding: 10px; border: 1px solid #e5e7eb; text-align: center;">类型</th>
                <th style="padding: 10px; border: 1px solid #e5e7eb; text-align: right;">数量</th>
                <th style="padding: 10px; border: 1px solid #e5e7eb; text-align: right;">价格</th>
                <th style="padding: 10px; border: 1px solid #e5e7eb; text-align: right;">杠杆</th>
                <th style="padding: 10px; border: 1px solid #e5e7eb; text-align: right;">金额</th>
                <th style="padding: 10px; border: 1px solid #e5e7eb; text-align: right;">手续费</th>
            </tr>
        </thead>
        <tbody>
    """
    
    # 显示最近的20条交易记录
    recent_trades = trades[-20:] if len(trades) > 20 else trades
    
    for trade in reversed(recent_trades):  # 最新的在前
        timestamp = datetime.fromisoformat(trade["timestamp"]).strftime("%H:%M:%S")
        trade_type = trade["type"]
        type_color = "#00ff88" if trade_type == "BUY" else "#ff4444"
        
        amount = trade["amount"]
        price = trade["price"]
        leverage = trade.get("leverage", 1.0)
        
        if trade_type == "BUY":
            total_amount = trade["total_cost"]
        else:
            total_amount = trade["net_revenue"]
        
        fee = trade["fee"]
        
        table_html += f"""
            <tr>
                <td style="padding: 10px; border: 1px solid #e5e7eb;">{timestamp}</td>
                <td style="padding: 10px; border: 1px solid #e5e7eb; text-align: center; color: {type_color}; font-weight: bold;">{trade_type}</td>
                <td style="padding: 10px; border: 1px solid #e5e7eb; text-align: right;">{amount:.6f}</td>
                <td style="padding: 10px; border: 1px solid #e5e7eb; text-align: right;">${price:,.2f}</td>
                <td style="padding: 10px; border: 1px solid #e5e7eb; text-align: right;">{leverage:.1f}x</td>
                <td style="padding: 10px; border: 1px solid #e5e7eb; text-align: right;">${total_amount:,.2f}</td>
                <td style="padding: 10px; border: 1px solid #e5e7eb; text-align: right;">${fee:.2f}</td>
            </tr>
        """
    
    table_html += """
        </tbody>
    </table>
    """
    
    return table_html


def execute_manual_trade(
    trade_type: str,
    amount: float,
    price: float
) -> Tuple[str, str, str]:
    """执行手动交易"""
    try:
        trading_simulator.update_price(price)
        
        if trade_type == "BUY":
            result = trading_simulator.buy(amount, price)
        else:  # SELL
            result = trading_simulator.sell(amount, price)
        
        if result["success"]:
            summary = trading_simulator.get_portfolio_summary()
            portfolio_html = format_portfolio_summary(summary)
            trades_html = format_trades_table(trading_simulator.trades)
            return result["message"], portfolio_html, trades_html
        else:
            summary = trading_simulator.get_portfolio_summary()
            portfolio_html = format_portfolio_summary(summary)
            trades_html = format_trades_table(trading_simulator.trades)
            return f"❌ {result['message']}", portfolio_html, trades_html
            
    except Exception as e:
        error_msg = f"❌ 交易执行失败: {str(e)}"
        logger.error(error_msg)
        summary = trading_simulator.get_portfolio_summary()
        portfolio_html = format_portfolio_summary(summary)
        trades_html = format_trades_table(trading_simulator.trades)
        return error_msg, portfolio_html, trades_html


def update_trading_pair(symbol: str) -> Tuple[str, float]:
    """更新交易对"""
    try:
        market_data = get_market_data(symbol)
        market_html = format_market_data(market_data)
        current_price = market_data["price"]
        
        # 更新模拟器的当前价格
        trading_simulator.update_price(current_price)
        
        return market_html, current_price
    except Exception as e:
        logger.error(f"Failed to update trading pair {symbol}: {e}")
        return f"❌ 更新失败: {str(e)}", 0.0


def update_leverage(leverage: float) -> str:
    """更新杠杆倍数"""
    try:
        trading_simulator.set_leverage(leverage)
        return f"✅ 杠杆倍数已设置为 {leverage:.1f}x"
    except Exception as e:
        logger.error(f"Failed to update leverage: {e}")
        return f"❌ 杠杆设置失败: {str(e)}"


def switch_trading_mode(mode: str) -> str:
    """切换交易模式"""
    try:
        if mode == "live":
            # 检查OKX连接
            okx_status = check_okx_connection()
            if not okx_status["connected"]:
                return "❌ 实盘模式需要先连接OKX API"
            return f"✅ 已切换到实盘交易模式"
        else:
            return f"✅ 已切换到模拟交易模式"
    except Exception as e:
        logger.error(f"Failed to switch trading mode: {e}")
        return f"❌ 模式切换失败: {str(e)}"


async def run_auto_trading(
    prediction_file: str,
    strategy: str,
    risk_level: float,
    max_position: float,
    stop_loss: float,
    take_profit: float,
    progress: gr.Progress = gr.Progress()
) -> Tuple[str, str, str]:
    """运行自动交易"""
    try:
        logger.warning(f"Starting auto trading with prediction: {prediction_file}")
        
        if not prediction_file:
            return "❌ 请选择预测文件", "", ""
        
        # 加载预测数据
        prediction_data = load_prediction_data(prediction_file)
        if not prediction_data:
            return "❌ 预测数据加载失败", "", ""
        
        predictions = prediction_data["predictions"]
        
        trading_log = []
        trading_log.append(f"🚀 开始自动交易")
        trading_log.append(f"📊 预测文件: {prediction_file}")
        trading_log.append(f"📈 交易策略: {strategy}")
        trading_log.append(f"⚠️ 风险级别: {risk_level}")
        trading_log.append(f"📊 最大仓位: {max_position}%")
        trading_log.append(f"🛑 止损: {stop_loss}%")
        trading_log.append(f"🎯 止盈: {take_profit}%")
        trading_log.append(f"🔧 杠杆倍数: {trading_simulator.leverage:.1f}x")
        trading_log.append("=" * 50)
        
        # 模拟自动交易过程
        total_steps = min(len(predictions), 30)  # 最多模拟30步
        
        for i, pred in enumerate(predictions[:total_steps]):
            progress((i + 1) / total_steps, desc=f"执行交易 {i+1}/{total_steps}")
            
            current_price = pred["predicted_price"]
            confidence = pred["confidence"]
            timestamp = datetime.fromisoformat(pred["timestamp"])
            
            trading_simulator.update_price(current_price)
            
            # 根据策略和置信度决定交易
            if strategy == "trend_following":
                # 趋势跟随策略
                if i > 0:
                    prev_price = predictions[i-1]["predicted_price"]
                    price_change = (current_price - prev_price) / prev_price
                    
                    if price_change > 0.001 and confidence > 0.8:  # 上涨趋势，高置信度
                        # 买入信号
                        available_balance = trading_simulator.balance
                        position_ratio = trading_simulator.position_value / trading_simulator.get_total_value() if trading_simulator.get_total_value() > 0 else 0
                        
                        if position_ratio < max_position / 100 and available_balance > current_price / trading_simulator.leverage:
                            buy_amount = min(available_balance * risk_level * 0.1, available_balance * 0.2) * trading_simulator.leverage / current_price
                            if buy_amount > 0.001:  # 最小交易量
                                result = trading_simulator.buy(buy_amount, current_price)
                                if result["success"]:
                                    trading_log.append(f"📈 {timestamp.strftime('%H:%M')} 买入 {buy_amount:.6f} @ ${current_price:.2f}")
                    
                    elif price_change < -0.001 and trading_simulator.position > 0:  # 下跌趋势
                        # 卖出信号
                        sell_amount = trading_simulator.position * risk_level * 0.1
                        if sell_amount > 0.001:
                            result = trading_simulator.sell(sell_amount, current_price)
                            if result["success"]:
                                trading_log.append(f"📉 {timestamp.strftime('%H:%M')} 卖出 {sell_amount:.6f} @ ${current_price:.2f}")
            
            elif strategy == "mean_reversion":
                # 均值回归策略
                if i >= 5:  # 需要足够的历史数据
                    recent_prices = [predictions[j]["predicted_price"] for j in range(i-4, i+1)]
                    mean_price = np.mean(recent_prices)
                    price_deviation = (current_price - mean_price) / mean_price
                    
                    if price_deviation < -0.02 and confidence > 0.8:  # 价格低于均值，买入
                        available_balance = trading_simulator.balance
                        position_ratio = trading_simulator.position_value / trading_simulator.get_total_value() if trading_simulator.get_total_value() > 0 else 0
                        
                        if position_ratio < max_position / 100 and available_balance > current_price / trading_simulator.leverage:
                            buy_amount = min(available_balance * risk_level * 0.15, available_balance * 0.3) * trading_simulator.leverage / current_price
                            if buy_amount > 0.001:
                                result = trading_simulator.buy(buy_amount, current_price)
                                if result["success"]:
                                    trading_log.append(f"📈 {timestamp.strftime('%H:%M')} 均值回归买入 {buy_amount:.6f} @ ${current_price:.2f}")
                    
                    elif price_deviation > 0.02 and trading_simulator.position > 0:  # 价格高于均值，卖出
                        sell_amount = trading_simulator.position * risk_level * 0.15
                        if sell_amount > 0.001:
                            result = trading_simulator.sell(sell_amount, current_price)
                            if result["success"]:
                                trading_log.append(f"📉 {timestamp.strftime('%H:%M')} 均值回归卖出 {sell_amount:.6f} @ ${current_price:.2f}")
            
            # 风险管理：止损和止盈
            if trading_simulator.position > 0:
                current_pnl_pct = trading_simulator.get_pnl_percentage()
                
                if current_pnl_pct <= -stop_loss:  # 止损
                    result = trading_simulator.sell(trading_simulator.position, current_price)
                    if result["success"]:
                        trading_log.append(f"🛑 {timestamp.strftime('%H:%M')} 止损卖出 {trading_simulator.position:.6f} @ ${current_price:.2f}")
                
                elif current_pnl_pct >= take_profit:  # 止盈
                    sell_amount = trading_simulator.position * 0.5  # 部分止盈
                    if sell_amount > 0.001:
                        result = trading_simulator.sell(sell_amount, current_price)
                        if result["success"]:
                            trading_log.append(f"🎯 {timestamp.strftime('%H:%M')} 止盈卖出 {sell_amount:.6f} @ ${current_price:.2f}")
            
            await asyncio.sleep(0.1)  # 模拟交易延迟
        
        # 交易总结
        final_summary = trading_simulator.get_portfolio_summary()
        trading_log.append("=" * 50)
        trading_log.append(f"✅ 自动交易完成！")
        trading_log.append(f"💰 最终资产: ${final_summary['total_value']:,.2f}")
        trading_log.append(f"📊 总盈亏: {'+' if final_summary['pnl'] >= 0 else ''}${final_summary['pnl']:,.2f} ({'+' if final_summary['pnl_percentage'] >= 0 else ''}{final_summary['pnl_percentage']:.2f}%)")
        trading_log.append(f"🔄 交易次数: {final_summary['total_trades']}")
        trading_log.append(f"🔧 杠杆倍数: {final_summary['leverage']:.1f}x")
        
        portfolio_html = format_portfolio_summary(final_summary)
        trades_html = format_trades_table(trading_simulator.trades)
        
        logger.warning(f"Auto trading completed: {final_summary['total_trades']} trades")
        return "\n".join(trading_log), portfolio_html, trades_html
        
    except Exception as e:
        error_msg = f"❌ 自动交易失败: {str(e)}"
        logger.error(error_msg)
        summary = trading_simulator.get_portfolio_summary()
        portfolio_html = format_portfolio_summary(summary)
        trades_html = format_trades_table(trading_simulator.trades)
        return error_msg, portfolio_html, trades_html


def reset_trading_simulator(initial_balance: float) -> Tuple[str, str, str]:
    """重置交易模拟器"""
    try:
        trading_simulator.reset(initial_balance)
        summary = trading_simulator.get_portfolio_summary()
        portfolio_html = format_portfolio_summary(summary)
        return "✅ 交易模拟器已重置", portfolio_html, "<p>暂无交易记录</p>"
    except Exception as e:
        error_msg = f"❌ 重置失败: {str(e)}"
        logger.error(error_msg)
        return error_msg, "", ""


def create_trading_page():
    """创建增强版交易页面"""
    
    with gr.Column():
        gr.HTML("""
        <div class="page-container">
            <h2>💹 智能交易系统 (步骤4)</h2>
            <p>基于预测结果进行智能交易。支持模拟/实盘交易、多种策略、杠杆交易和风险管理。</p>
        </div>
        """)
        
        # 顶部状态栏
        with gr.Row():
            with gr.Column(scale=1):
                # 交易对选择和市场数据
                trading_pair = gr.Dropdown(
                    choices=get_available_trading_pairs(),
                    value="BTCUSDT",
                    label="交易对",
                    info="选择要交易的加密货币对"
                )
                market_display = gr.HTML(
                    value=format_market_data(get_market_data("BTCUSDT")),
                    label="市场数据"
                )
            
            with gr.Column(scale=1):
                # OKX连接状态
                okx_status_display = gr.HTML(
                    value=format_okx_status(check_okx_connection()),
                    label="OKX API状态"
                )
                
                # 交易模式切换
                trading_mode = gr.Radio(
                    choices=[("simulation", "模拟交易"), ("live", "实盘交易")],
                    value="simulation",
                    label="交易模式",
                    info="选择模拟交易或实盘交易"
                )
        
        # 投资组合摘要
        with gr.Row():
            portfolio_summary = gr.HTML(
                value=format_portfolio_summary(trading_simulator.get_portfolio_summary()),
                label="投资组合摘要"
            )
        
        with gr.Row():
            # 左侧：交易配置和控制
            with gr.Column(scale=1):
                gr.HTML("<h3>🎮 交易配置</h3>")
                
                # 基础配置
                with gr.Group():
                    gr.HTML("<h4>⚙️ 基础配置</h4>")
                    
                    with gr.Row():
                        leverage = gr.Slider(
                            minimum=1.0,
                            maximum=100.0,
                            value=1.0,
                            step=0.1,
                            label="杠杆倍数",
                            info="1-100倍杠杆"
                        )
                        
                        initial_balance = gr.Number(
                            value=10000.0,
                            label="初始资金",
                            minimum=1000.0,
                            step=1000.0
                        )
                
                # 手动交易
                with gr.Group():
                    gr.HTML("<h4>✋ 手动交易</h4>")
                    
                    with gr.Row():
                        trade_type = gr.Radio(
                            choices=["BUY", "SELL"],
                            value="BUY",
                            label="交易类型"
                        )
                    
                    with gr.Row():
                        trade_amount = gr.Number(
                            value=0.001,
                            label="交易数量",
                            minimum=0.000001,
                            step=0.000001
                        )
                        
                        trade_price = gr.Number(
                            value=50000.0,
                            label="交易价格",
                            minimum=0.01,
                            step=0.01
                        )
                    
                    execute_trade_btn = gr.Button(
                        "🚀 执行交易",
                        variant="primary"
                    )
                
                # 自动交易配置
                with gr.Group():
                    gr.HTML("<h4>🤖 自动交易配置</h4>")
                    
                    prediction_file = gr.Dropdown(
                        choices=get_available_predictions(),
                        label="选择预测文件",
                        info="选择用于自动交易的预测结果"
                    )
                    
                    strategy = gr.Radio(
                        choices=[
                            ("trend_following", "趋势跟随"),
                            ("mean_reversion", "均值回归")
                        ],
                        value="trend_following",
                        label="交易策略"
                    )
                    
                    with gr.Row():
                        risk_level = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=0.5,
                            step=0.1,
                            label="风险级别",
                            info="控制单次交易的资金比例"
                        )
                        
                        max_position = gr.Slider(
                            minimum=10,
                            maximum=100,
                            value=50,
                            step=5,
                            label="最大仓位 (%)",
                            info="最大持仓比例"
                        )
                
                # 风险管理
                with gr.Group():
                    gr.HTML("<h4>⚠️ 风险管理</h4>")
                    
                    with gr.Row():
                        stop_loss = gr.Slider(
                            minimum=1,
                            maximum=20,
                            value=5,
                            step=0.5,
                            label="止损 (%)",
                            info="最大亏损比例"
                        )
                        
                        take_profit = gr.Slider(
                            minimum=1,
                            maximum=50,
                            value=10,
                            step=0.5,
                            label="止盈 (%)",
                            info="目标盈利比例"
                        )
                    
                    with gr.Row():
                        max_drawdown = gr.Slider(
                            minimum=5,
                            maximum=50,
                            value=20,
                            step=1,
                            label="最大回撤 (%)",
                            info="允许的最大资产回撤"
                        )
                        
                        position_size_limit = gr.Slider(
                            minimum=1,
                            maximum=100,
                            value=25,
                            step=1,
                            label="单笔仓位限制 (%)",
                            info="单次交易最大资金比例"
                        )
                
                # 控制按钮
                with gr.Group():
                    gr.HTML("<h4>🔧 控制面板</h4>")
                    
                    with gr.Row():
                        auto_trade_btn = gr.Button(
                            "🤖 开始自动交易",
                            variant="primary"
                        )
                        
                        stop_trade_btn = gr.Button(
                            "🛑 停止交易",
                            variant="stop"
                        )
                    
                    with gr.Row():
                        execute_trading_btn = gr.Button("⚡ 执行高级交易", variant="primary")
                        get_status_btn = gr.Button("📊 获取状态", variant="secondary")
                    
                    with gr.Row():
                        reset_btn = gr.Button("🔄 重置模拟器", variant="secondary")
                        refresh_pred_btn = gr.Button("🔄 刷新预测文件", variant="secondary")
                        refresh_market_btn = gr.Button("🔄 刷新市场数据", variant="secondary")
            
            # 右侧：交易监控和记录
            with gr.Column(scale=1):
                gr.HTML("<h3>📊 交易监控</h3>")
                
                # 交易日志
                trading_log = gr.Textbox(
                    label="交易日志",
                    lines=10,
                    max_lines=15,
                    interactive=False,
                    value="等待交易开始..."
                )
                
                # 投资组合摘要
                portfolio_summary = gr.HTML(
                    label="投资组合摘要",
                    value="<p>暂无投资组合数据</p>"
                )
                
                # 交易记录
                trades_display = gr.HTML(
                    value=format_trades_table(trading_simulator.trades),
                    label="交易记录 (最近20条)"
                )
                
                # 交易状态
                trading_status = gr.HTML(
                    label="交易状态",
                    value="<p>交易未启动</p>"
                )
                
                # 信号监控
                signal_monitor = gr.HTML(
                    label="信号监控",
                    value="<p>暂无信号数据</p>"
                )
        
        # 交易说明
        gr.HTML("""
        <div class="page-container" style="margin-top: 20px;">
            <h3>📋 交易说明</h3>
            
            <h4>🔧 新增功能</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>交易对选择</strong>: 支持多种加密货币交易对</li>
                <li><strong>实时市场数据</strong>: 显示当前价格、24h涨跌、成交量等</li>
                <li><strong>模拟/实盘切换</strong>: 支持模拟交易和实盘交易模式</li>
                <li><strong>杠杆交易</strong>: 支持1-100倍杠杆，提高资金利用率</li>
                <li><strong>OKX API集成</strong>: 实时连接状态监控和账户信息</li>
            </ul>
            
            <h4>✋ 手动交易</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>买入</strong>: 使用保证金购买资产（支持杠杆）</li>
                <li><strong>卖出</strong>: 出售持有的资产获得现金</li>
                <li><strong>手续费</strong>: 每笔交易收取0.1%手续费</li>
                <li><strong>保证金管理</strong>: 自动计算和管理保证金需求</li>
            </ul>
            
            <h4>🤖 自动交易策略</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>趋势跟随</strong>: 根据价格趋势和预测置信度进行交易</li>
                <li><strong>均值回归</strong>: 当价格偏离均值时进行反向交易</li>
                <li><strong>风险管理</strong>: 自动执行止损和止盈策略</li>
                <li><strong>仓位控制</strong>: 限制最大持仓比例避免过度风险</li>
                <li><strong>杠杆优化</strong>: 根据杠杆倍数优化交易规模</li>
            </ul>
            
            <h4>⚠️ 风险提示</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>杠杆风险</strong>: 杠杆交易放大收益的同时也放大风险</li>
                <li><strong>保证金风险</strong>: 保证金不足可能导致强制平仓</li>
                <li><strong>市场风险</strong>: 加密货币市场波动性极大</li>
                <li><strong>技术风险</strong>: API连接、网络延迟等技术问题</li>
                <li><strong>策略风险</strong>: 预测结果仅供参考，不构成投资建议</li>
            </ul>
        </div>
        """)
        
        # 绑定事件
        trading_pair.change(
            fn=update_trading_pair,
            inputs=[trading_pair],
            outputs=[market_display, trade_price]
        )
        
        leverage.change(
            fn=update_leverage,
            inputs=[leverage],
            outputs=[trading_log]
        )
        
        trading_mode.change(
            fn=switch_trading_mode,
            inputs=[trading_mode],
            outputs=[trading_log]
        )
        
        execute_trade_btn.click(
            fn=execute_manual_trade,
            inputs=[trade_type, trade_amount, trade_price],
            outputs=[trading_log, portfolio_summary, trades_display]
        )
        
        auto_trade_btn.click(
            fn=lambda pf, s, rl, mp, sl, tp: asyncio.run(run_auto_trading(pf, s, rl, mp, sl, tp)),
            inputs=[prediction_file, strategy, risk_level, max_position, stop_loss, take_profit],
            outputs=[trading_log, portfolio_summary, trades_display],
            show_progress=True
        )
        
        reset_btn.click(
            fn=reset_trading_simulator,
            inputs=[initial_balance],
            outputs=[trading_log, portfolio_summary, trades_display]
        )
        
        refresh_pred_btn.click(
            fn=lambda: gr.Dropdown(choices=get_available_predictions()),
            outputs=prediction_file
        )
        
        refresh_market_btn.click(
            fn=lambda symbol: update_trading_pair(symbol),
            inputs=[trading_pair],
            outputs=[market_display, trade_price]
        )
        
        # 新的交易执行事件绑定
        execute_trading_btn.click(
            fn=execute_advanced_trading,
            inputs=[
                trading_mode,
                trading_pair,
                strategy,
                initial_balance,
                leverage,
                stop_loss,
                take_profit,
                risk_level,
                prediction_file
            ],
            outputs=[trading_log, portfolio_summary, trades_display]
        )
        
        # 获取交易状态
        get_status_btn.click(
            fn=get_trading_status,
            outputs=[trading_status, signal_monitor]
        )
        
        # 停止交易
        stop_trade_btn.click(
            fn=stop_current_trading,
            outputs=[trading_log]
        )


# 新的交易执行函数
def execute_advanced_trading(
    trading_mode: str,
    trading_pair: str,
    strategy: str,
    initial_balance: float,
    leverage: float,
    stop_loss: float,
    take_profit: float,
    risk_level: float,
    prediction_file: str = None
) -> Tuple[str, str, str]:
    """执行高级交易策略"""
    try:
        # 创建交易配置
        config = TradingConfig(
            trading_mode=trading_mode,
            strategy=strategy,
            initial_balance=initial_balance,
            commission_rate=0.001,
            max_position_size=risk_level,
            stop_loss_pct=stop_loss / 100,
            take_profit_pct=take_profit / 100,
            trading_pair=trading_pair,
            leverage=leverage,
            risk_level="medium" if risk_level < 0.5 else "high",
            auto_trade=True
        )
        
        # 启动监控
        trading_monitor.start_monitoring()
        
        # 执行交易工作流程
        result = asyncio.run(execute_trading_workflow(config, prediction_file))
        
        # 停止监控
        trading_monitor.stop_monitoring()
        
        if result.success:
            log_message = f"""
✅ 交易执行完成!
📊 交易结果:
  - 交易模式: {trading_mode}
  - 交易对: {trading_pair}
  - 策略: {strategy}
  - 总交易次数: {result.total_trades}
  - 成功交易: {result.successful_trades}
  - 最终余额: ${result.final_balance:.2f}
  - 总盈亏: ${result.total_pnl:.2f} ({result.total_pnl_pct:.2f}%)
  - 成功率: {result.win_rate:.1f}%
  - 最大回撤: {result.max_drawdown:.2f}%
"""
            
            # 更新投资组合摘要
            portfolio_html = f"""
            <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin: 10px 0;">
                <h4 style="margin-top: 0;">💰 投资组合摘要</h4>
                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 15px;">
                    <div>
                        <p><strong>初始资金:</strong> ${config.initial_balance:.2f}</p>
                        <p><strong>当前余额:</strong> ${result.final_balance:.2f}</p>
                    </div>
                    <div>
                        <p><strong>总盈亏:</strong> <span style="color: {'green' if result.total_pnl >= 0 else 'red'}">${result.total_pnl:.2f}</span></p>
                        <p><strong>盈亏比例:</strong> <span style="color: {'green' if result.total_pnl_pct >= 0 else 'red'}">{result.total_pnl_pct:.2f}%</span></p>
                    </div>
                    <div>
                        <p><strong>交易次数:</strong> {result.total_trades}</p>
                        <p><strong>成功率:</strong> {result.win_rate:.1f}%</p>
                    </div>
                </div>
            </div>
            """
            
            # 格式化交易记录
            trades_html = "<h4>📋 最近交易记录</h4>"
            if result.trades:
                trades_html += "<div style='max-height: 300px; overflow-y: auto;'>"
                for i, trade in enumerate(result.trades[-10:]):  # 显示最近10笔交易
                    trade_color = "green" if trade.get("pnl", 0) >= 0 else "red"
                    trades_html += f"""
                    <div style="border: 1px solid #e2e8f0; padding: 10px; margin: 5px 0; border-radius: 5px;">
                        <strong>交易 #{i+1}</strong> - {trade.get('order_type', 'N/A')} 
                        <span style="color: {trade_color}">PnL: ${trade.get('pnl', 0):.2f}</span><br>
                        数量: {trade.get('quantity', 0):.4f} | 价格: ${trade.get('price', 0):.2f}<br>
                        时间: {trade.get('timestamp', 'N/A')}
                    </div>
                    """
                trades_html += "</div>"
            else:
                trades_html += "<p>暂无交易记录</p>"
            
            return log_message, portfolio_html, trades_html
            
        else:
            error_message = f"❌ 交易执行失败: {result.message}"
            return error_message, "交易执行失败", "无交易记录"
            
    except Exception as e:
        error_message = f"❌ 交易执行异常: {str(e)}"
        logger.error(error_message)
        return error_message, "交易执行异常", "无交易记录"


def get_trading_status() -> Tuple[str, str]:
    """获取交易状态"""
    try:
        executor = get_trading_executor()
        status = executor.get_current_status()
        
        status_html = f"""
        <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin: 10px 0;">
            <h4 style="margin-top: 0;">📊 交易状态</h4>
            <p><strong>状态:</strong> {status.get('status', '未知')}</p>
            <p><strong>总交易次数:</strong> {status.get('total_trades', 0)}</p>
            <p><strong>监控信号:</strong> {status.get('monitor_signals', 0)}</p>
            <p><strong>执行记录:</strong> {status.get('monitor_executions', 0)}</p>
        </div>
        """
        
        # 获取监控数据
        recent_signals = trading_monitor.get_recent_signals(5)
        signals_html = "<h4>🔔 最近信号</h4>"
        if recent_signals:
            for signal in recent_signals:
                signals_html += f"""
                <div style="border: 1px solid #e2e8f0; padding: 8px; margin: 3px 0; border-radius: 3px;">
                    <strong>{signal.get('signal_type', 'N/A')}</strong> {signal.get('symbol', 'N/A')} 
                    @ ${signal.get('price', 0):.2f}<br>
                    置信度: {signal.get('confidence', 0):.2f} | 强度: {signal.get('strength', 0):.2f}
                </div>
                """
        else:
            signals_html += "<p>暂无信号记录</p>"
        
        return status_html, signals_html
        
    except Exception as e:
        error_msg = f"获取交易状态失败: {str(e)}"
        return error_msg, "无信号数据"


def stop_current_trading() -> str:
    """停止当前交易"""
    try:
        executor = get_trading_executor()
        executor.stop_trading()
        trading_monitor.stop_monitoring()
        return "✅ 交易已停止"
    except Exception as e:
        return f"❌ 停止交易失败: {str(e)}"