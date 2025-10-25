"""
Kronos Gradio - 模拟交易核心模块
基于 main.py 中的 step_4_simulate_trading 函数实现
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
import json
from dataclasses import dataclass, asdict
from enum import Enum
from config.settings import app_settings
from utils.logger.logger import get_logger

logger = get_logger("core.trading")


class OrderType(Enum):
    """订单类型"""
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    """订单状态"""
    PENDING = "pending"
    FILLED = "filled"
    CANCELLED = "cancelled"


class TradingStrategy(Enum):
    """交易策略"""
    TREND_FOLLOWING = "trend_following"
    MEAN_REVERSION = "mean_reversion"
    MANUAL = "manual"


@dataclass
class Trade:
    """交易记录"""
    id: str
    timestamp: str
    order_type: str
    price: float
    quantity: float
    amount: float
    status: str
    strategy: str
    pnl: float = 0.0
    commission: float = 0.0


@dataclass
class Position:
    """持仓信息"""
    symbol: str
    quantity: float
    avg_price: float
    current_price: float
    unrealized_pnl: float
    realized_pnl: float


@dataclass
class Portfolio:
    """投资组合"""
    balance: float
    total_value: float
    positions: List[Position]
    trades: List[Trade]
    pnl: float
    win_rate: float
    max_drawdown: float


class KronosTradingSimulator:
    """Kronos 交易模拟器"""
    
    def __init__(self, initial_balance: float = 10000.0):
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.positions = {}  # symbol -> Position
        self.trades = []
        self.commission_rate = 0.001  # 0.1% 手续费
        self.current_price = 0.0
        self.current_timestamp = None
        
        # 风险管理参数
        self.max_position_size = 0.1  # 最大仓位比例
        self.stop_loss_pct = 0.02  # 止损比例 2%
        self.take_profit_pct = 0.05  # 止盈比例 5%
        
        # 策略参数
        self.strategy = TradingStrategy.MANUAL
        self.trend_window = 20
        self.mean_reversion_window = 10
        
    def load_prediction_data(self, pred_file: str) -> Tuple[bool, str, Optional[List[Dict[str, Any]]]]:
        """加载预测数据"""
        try:
            file_path = app_settings.prediction_dir / pred_file
            if not file_path.exists():
                return False, f"预测文件不存在: {pred_file}", None
            
            with open(file_path, 'r', encoding='utf-8') as f:
                pred_data = json.load(f)
            
            predictions = pred_data.get('predictions', [])
            logger.warning(f"Prediction data loaded: {pred_file}, {len(predictions)} predictions")
            return True, f"✅ 预测数据加载成功: {len(predictions)} 个预测", predictions
            
        except Exception as e:
            error_msg = f"预测数据加载失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, None
    
    def update_current_price(self, price: float, timestamp: str):
        """更新当前价格"""
        self.current_price = price
        self.current_timestamp = timestamp
        
        # 更新持仓的未实现盈亏
        for symbol, position in self.positions.items():
            if position.quantity != 0:
                position.current_price = price
                position.unrealized_pnl = (price - position.avg_price) * position.quantity
    
    def calculate_position_size(self, price: float, risk_amount: float = None) -> float:
        """计算仓位大小"""
        if risk_amount is None:
            risk_amount = self.balance * self.max_position_size
        
        max_quantity = risk_amount / price
        return max_quantity
    
    def place_order(
        self,
        order_type: OrderType,
        quantity: float,
        price: float = None,
        strategy: str = "manual"
    ) -> Tuple[bool, str, Optional[Trade]]:
        """下单"""
        try:
            if price is None:
                price = self.current_price
            
            if price <= 0:
                return False, "价格必须大于0", None
            
            amount = quantity * price
            commission = amount * self.commission_rate
            
            # 检查余额
            if order_type == OrderType.BUY:
                total_cost = amount + commission
                if total_cost > self.balance:
                    return False, f"余额不足: 需要 {total_cost:.2f}, 可用 {self.balance:.2f}", None
            
            # 检查持仓（卖出时）
            if order_type == OrderType.SELL:
                current_position = self.positions.get("default", Position("default", 0, 0, price, 0, 0))
                if quantity > current_position.quantity:
                    return False, f"持仓不足: 需要 {quantity}, 可用 {current_position.quantity}", None
            
            # 创建交易记录
            trade_id = f"trade_{len(self.trades) + 1}_{datetime.now().strftime('%H%M%S')}"
            trade = Trade(
                id=trade_id,
                timestamp=self.current_timestamp or datetime.now().isoformat(),
                order_type=order_type.value,
                price=price,
                quantity=quantity,
                amount=amount,
                status=OrderStatus.FILLED.value,
                strategy=strategy,
                commission=commission
            )
            
            # 执行交易
            if order_type == OrderType.BUY:
                self._execute_buy(trade)
            else:
                self._execute_sell(trade)
            
            self.trades.append(trade)
            
            logger.warning(f"Order executed: {order_type.value} {quantity} @ {price}")
            return True, f"✅ 订单执行成功: {order_type.value.upper()} {quantity} @ {price:.2f}", trade
            
        except Exception as e:
            error_msg = f"下单失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, None
    
    def _execute_buy(self, trade: Trade):
        """执行买入"""
        symbol = "default"
        
        # 更新余额
        total_cost = trade.amount + trade.commission
        self.balance -= total_cost
        
        # 更新持仓
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol, 0, 0, trade.price, 0, 0)
        
        position = self.positions[symbol]
        
        # 计算新的平均价格
        total_quantity = position.quantity + trade.quantity
        if total_quantity > 0:
            total_cost_basis = (position.quantity * position.avg_price) + trade.amount
            position.avg_price = total_cost_basis / total_quantity
        
        position.quantity = total_quantity
        position.current_price = trade.price
    
    def _execute_sell(self, trade: Trade):
        """执行卖出"""
        symbol = "default"
        position = self.positions[symbol]
        
        # 计算实现盈亏
        realized_pnl = (trade.price - position.avg_price) * trade.quantity
        trade.pnl = realized_pnl
        
        # 更新余额
        proceeds = trade.amount - trade.commission
        self.balance += proceeds
        
        # 更新持仓
        position.quantity -= trade.quantity
        position.realized_pnl += realized_pnl
        position.current_price = trade.price
        
        if position.quantity == 0:
            position.avg_price = 0
    
    def check_risk_management(self) -> List[str]:
        """检查风险管理"""
        alerts = []
        
        for symbol, position in self.positions.items():
            if position.quantity == 0:
                continue
            
            # 检查止损
            if position.quantity > 0:  # 多头持仓
                loss_pct = (position.current_price - position.avg_price) / position.avg_price
                if loss_pct <= -self.stop_loss_pct:
                    alerts.append(f"触发止损: {symbol} 亏损 {loss_pct*100:.2f}%")
            
            # 检查止盈
            if position.quantity > 0:  # 多头持仓
                profit_pct = (position.current_price - position.avg_price) / position.avg_price
                if profit_pct >= self.take_profit_pct:
                    alerts.append(f"触发止盈: {symbol} 盈利 {profit_pct*100:.2f}%")
        
        return alerts
    
    def execute_strategy(self, predictions: List[Dict[str, Any]]) -> List[str]:
        """执行交易策略"""
        signals = []
        
        if not predictions or len(predictions) < 2:
            return signals
        
        try:
            if self.strategy == TradingStrategy.TREND_FOLLOWING:
                signals = self._trend_following_strategy(predictions)
            elif self.strategy == TradingStrategy.MEAN_REVERSION:
                signals = self._mean_reversion_strategy(predictions)
            
        except Exception as e:
            logger.error(f"Strategy execution failed: {e}")
            signals.append(f"策略执行失败: {str(e)}")
        
        return signals
    
    def _trend_following_strategy(self, predictions: List[Dict[str, Any]]) -> List[str]:
        """趋势跟踪策略"""
        signals = []
        
        # 计算预测价格的趋势
        prices = [p['predicted_price'] for p in predictions[:5]]  # 使用前5个预测
        
        if len(prices) < 2:
            return signals
        
        # 计算趋势强度
        trend = np.mean(np.diff(prices))
        trend_strength = abs(trend) / prices[0]
        
        current_position = self.positions.get("default", Position("default", 0, 0, self.current_price, 0, 0))
        
        # 强上涨趋势且无持仓 -> 买入
        if trend > 0 and trend_strength > 0.01 and current_position.quantity == 0:
            quantity = self.calculate_position_size(self.current_price)
            success, msg, trade = self.place_order(OrderType.BUY, quantity, strategy="trend_following")
            if success:
                signals.append(f"趋势跟踪买入: {quantity:.4f} @ {self.current_price:.2f}")
            else:
                signals.append(f"买入失败: {msg}")
        
        # 强下跌趋势且有持仓 -> 卖出
        elif trend < 0 and trend_strength > 0.01 and current_position.quantity > 0:
            quantity = current_position.quantity
            success, msg, trade = self.place_order(OrderType.SELL, quantity, strategy="trend_following")
            if success:
                signals.append(f"趋势跟踪卖出: {quantity:.4f} @ {self.current_price:.2f}")
            else:
                signals.append(f"卖出失败: {msg}")
        
        return signals
    
    def _mean_reversion_strategy(self, predictions: List[Dict[str, Any]]) -> List[str]:
        """均值回归策略"""
        signals = []
        
        # 计算预测价格与当前价格的偏离
        if not predictions:
            return signals
        
        next_pred_price = predictions[0]['predicted_price']
        deviation = (next_pred_price - self.current_price) / self.current_price
        
        current_position = self.positions.get("default", Position("default", 0, 0, self.current_price, 0, 0))
        
        # 预测价格显著高于当前价格且无持仓 -> 买入
        if deviation > 0.02 and current_position.quantity == 0:
            quantity = self.calculate_position_size(self.current_price)
            success, msg, trade = self.place_order(OrderType.BUY, quantity, strategy="mean_reversion")
            if success:
                signals.append(f"均值回归买入: {quantity:.4f} @ {self.current_price:.2f}")
            else:
                signals.append(f"买入失败: {msg}")
        
        # 预测价格显著低于当前价格且有持仓 -> 卖出
        elif deviation < -0.02 and current_position.quantity > 0:
            quantity = current_position.quantity
            success, msg, trade = self.place_order(OrderType.SELL, quantity, strategy="mean_reversion")
            if success:
                signals.append(f"均值回归卖出: {quantity:.4f} @ {self.current_price:.2f}")
            else:
                signals.append(f"卖出失败: {msg}")
        
        return signals
    
    def get_portfolio_summary(self) -> Portfolio:
        """获取投资组合摘要"""
        try:
            # 计算总价值
            total_value = self.balance
            positions_list = []
            
            for symbol, position in self.positions.items():
                if position.quantity != 0:
                    position_value = position.quantity * position.current_price
                    total_value += position_value
                    positions_list.append(position)
            
            # 计算总盈亏
            total_pnl = total_value - self.initial_balance
            
            # 计算胜率
            profitable_trades = sum(1 for trade in self.trades if trade.pnl > 0)
            total_trades = len([trade for trade in self.trades if trade.order_type == "sell"])
            win_rate = (profitable_trades / total_trades * 100) if total_trades > 0 else 0
            
            # 计算最大回撤
            max_drawdown = self._calculate_max_drawdown()
            
            return Portfolio(
                balance=self.balance,
                total_value=total_value,
                positions=positions_list,
                trades=self.trades[-10:],  # 最近10笔交易
                pnl=total_pnl,
                win_rate=win_rate,
                max_drawdown=max_drawdown
            )
            
        except Exception as e:
            logger.error(f"Failed to get portfolio summary: {e}")
            return Portfolio(self.balance, self.balance, [], [], 0, 0, 0)
    
    def _calculate_max_drawdown(self) -> float:
        """计算最大回撤"""
        try:
            if not self.trades:
                return 0.0
            
            # 计算每笔交易后的账户价值
            values = [self.initial_balance]
            current_balance = self.initial_balance
            
            for trade in self.trades:
                if trade.order_type == "buy":
                    current_balance -= (trade.amount + trade.commission)
                else:
                    current_balance += (trade.amount - trade.commission)
                values.append(current_balance)
            
            # 计算最大回撤
            peak = values[0]
            max_drawdown = 0
            
            for value in values:
                if value > peak:
                    peak = value
                drawdown = (peak - value) / peak
                if drawdown > max_drawdown:
                    max_drawdown = drawdown
            
            return max_drawdown * 100  # 转换为百分比
            
        except Exception as e:
            logger.error(f"Failed to calculate max drawdown: {e}")
            return 0.0
    
    def reset_simulation(self):
        """重置模拟"""
        self.balance = self.initial_balance
        self.positions = {}
        self.trades = []
        self.current_price = 0.0
        self.current_timestamp = None
        
        logger.warning("Trading simulation reset")
    
    def get_available_prediction_files(self) -> List[str]:
        """获取可用的预测文件"""
        try:
            if not app_settings.prediction_dir.exists():
                return []
            
            pred_files = []
            for file_path in app_settings.prediction_dir.glob("*_pred_*.json"):
                pred_files.append(file_path.name)
            
            return sorted(pred_files, reverse=True)  # 最新的在前
        except Exception as e:
            logger.error(f"Failed to get available prediction files: {e}")
            return []


# 全局交易模拟器实例
_simulator_instance = None


def get_simulator() -> KronosTradingSimulator:
    """获取交易模拟器实例"""
    global _simulator_instance
    if _simulator_instance is None:
        _simulator_instance = KronosTradingSimulator()
    return _simulator_instance


def simulate_trading(
    pred_file: str,
    strategy: str = "manual",
    initial_balance: float = 10000.0
) -> Tuple[bool, str, Optional[Portfolio]]:
    """
    模拟交易的便捷函数
    
    Args:
        pred_file: 预测文件名
        strategy: 交易策略
        initial_balance: 初始资金
        
    Returns:
        (success, message, portfolio)
    """
    simulator = get_simulator()
    
    try:
        # 重置模拟器
        simulator.reset_simulation()
        simulator.initial_balance = initial_balance
        simulator.balance = initial_balance
        
        # 设置策略
        if strategy == "trend_following":
            simulator.strategy = TradingStrategy.TREND_FOLLOWING
        elif strategy == "mean_reversion":
            simulator.strategy = TradingStrategy.MEAN_REVERSION
        else:
            simulator.strategy = TradingStrategy.MANUAL
        
        # 加载预测数据
        success, msg, predictions = simulator.load_prediction_data(pred_file)
        if not success:
            return False, msg, None
        
        # 模拟交易过程
        if predictions:
            # 设置初始价格
            first_pred = predictions[0]
            simulator.update_current_price(
                first_pred['predicted_price'],
                first_pred['timestamp']
            )
            
            # 执行策略
            if simulator.strategy != TradingStrategy.MANUAL:
                signals = simulator.execute_strategy(predictions)
                logger.warning(f"Strategy signals: {signals}")
        
        # 获取投资组合摘要
        portfolio = simulator.get_portfolio_summary()
        
        return True, f"✅ 交易模拟完成", portfolio
        
    except Exception as e:
        error_msg = f"交易模拟失败: {str(e)}"
        logger.error(error_msg)
        return False, error_msg, None


def get_available_prediction_files() -> List[str]:
    """获取可用预测文件的便捷函数"""
    simulator = get_simulator()
    return simulator.get_available_prediction_files()