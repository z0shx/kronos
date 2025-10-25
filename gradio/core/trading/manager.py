"""
Kronos Gradio - 交易管理模块
实现交易订单管理、策略回测、报告生成等功能
"""
import asyncio
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass, asdict
import uuid

from utils.logger.logger import get_logger

logger = get_logger("core.trading.manager")


@dataclass
class TradingOrder:
    """交易订单数据结构"""
    order_id: str
    symbol: str
    side: str  # BUY, SELL
    order_type: str  # MARKET, LIMIT, STOP
    amount: float
    price: Optional[float]
    stop_price: Optional[float]
    status: str  # PENDING, FILLED, CANCELLED, FAILED
    timestamp: str
    filled_amount: float = 0.0
    filled_price: Optional[float] = None
    fees: float = 0.0
    execution_time: Optional[float] = None
    error_message: Optional[str] = None


@dataclass
class BacktestResult:
    """回测结果数据结构"""
    strategy_name: str
    start_date: str
    end_date: str
    initial_balance: float
    final_balance: float
    total_return: float
    annualized_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    total_trades: int
    profitable_trades: int
    avg_trade_return: float
    volatility: float
    trades: List[Dict[str, Any]]
    equity_curve: List[Dict[str, Any]]


class TradingManager:
    """交易管理器"""
    
    def __init__(self, data_dir: str = "../data/trading"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.orders_file = self.data_dir / "orders.json"
        self.backtest_file = self.data_dir / "backtests.json"
        self.reports_dir = self.data_dir / "reports"
        self.reports_dir.mkdir(exist_ok=True)
        
        # 内存中的订单管理
        self.active_orders: Dict[str, TradingOrder] = {}
        self.order_history: List[TradingOrder] = []
        
        # 回测结果存储
        self.backtest_results: List[BacktestResult] = []
        
        # 加载历史数据
        self._load_orders()
        self._load_backtests()
    
    def _load_orders(self):
        """加载订单历史"""
        try:
            if self.orders_file.exists():
                with open(self.orders_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                    for order_data in data.get("order_history", []):
                        order = TradingOrder(**order_data)
                        self.order_history.append(order)
                    
                    for order_data in data.get("active_orders", []):
                        order = TradingOrder(**order_data)
                        self.active_orders[order.order_id] = order
                        
                logger.info(f"已加载 {len(self.order_history)} 条历史订单和 {len(self.active_orders)} 条活跃订单")
        except Exception as e:
            logger.error(f"加载订单数据失败: {e}")
    
    def _load_backtests(self):
        """加载回测结果"""
        try:
            if self.backtest_file.exists():
                with open(self.backtest_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                    for result_data in data.get("backtest_results", []):
                        result = BacktestResult(**result_data)
                        self.backtest_results.append(result)
                        
                logger.info(f"已加载 {len(self.backtest_results)} 个回测结果")
        except Exception as e:
            logger.error(f"加载回测数据失败: {e}")
    
    def save_orders(self):
        """保存订单数据"""
        try:
            data = {
                "active_orders": [asdict(order) for order in self.active_orders.values()],
                "order_history": [asdict(order) for order in self.order_history],
                "last_updated": datetime.now().isoformat()
            }
            
            with open(self.orders_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
            logger.info("订单数据已保存")
        except Exception as e:
            logger.error(f"保存订单数据失败: {e}")
    
    def save_backtests(self):
        """保存回测结果"""
        try:
            data = {
                "backtest_results": [asdict(result) for result in self.backtest_results],
                "last_updated": datetime.now().isoformat()
            }
            
            with open(self.backtest_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
                
            logger.info("回测数据已保存")
        except Exception as e:
            logger.error(f"保存回测数据失败: {e}")
    
    def create_order(self, symbol: str, side: str, order_type: str, 
                    amount: float, price: Optional[float] = None, 
                    stop_price: Optional[float] = None) -> str:
        """创建交易订单"""
        order_id = str(uuid.uuid4())
        
        order = TradingOrder(
            order_id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            amount=amount,
            price=price,
            stop_price=stop_price,
            status="PENDING",
            timestamp=datetime.now().isoformat()
        )
        
        self.active_orders[order_id] = order
        logger.info(f"创建订单: {order_id} - {side} {amount} {symbol}")
        
        return order_id
    
    def update_order_status(self, order_id: str, status: str, 
                           filled_amount: float = 0.0, filled_price: Optional[float] = None,
                           fees: float = 0.0, execution_time: Optional[float] = None,
                           error_message: Optional[str] = None):
        """更新订单状态"""
        if order_id not in self.active_orders:
            logger.warning(f"订单 {order_id} 不存在")
            return
        
        order = self.active_orders[order_id]
        order.status = status
        order.filled_amount = filled_amount
        order.filled_price = filled_price
        order.fees = fees
        order.execution_time = execution_time
        order.error_message = error_message
        
        # 如果订单完成，移到历史记录
        if status in ["FILLED", "CANCELLED", "FAILED"]:
            self.order_history.append(order)
            del self.active_orders[order_id]
        
        logger.info(f"更新订单状态: {order_id} -> {status}")
    
    def cancel_order(self, order_id: str) -> bool:
        """取消订单"""
        if order_id not in self.active_orders:
            logger.warning(f"订单 {order_id} 不存在或已完成")
            return False
        
        self.update_order_status(order_id, "CANCELLED")
        logger.info(f"取消订单: {order_id}")
        return True
    
    def get_active_orders(self) -> List[TradingOrder]:
        """获取活跃订单"""
        return list(self.active_orders.values())
    
    def get_order_history(self, limit: int = 50) -> List[TradingOrder]:
        """获取订单历史"""
        return sorted(self.order_history, key=lambda x: x.timestamp, reverse=True)[:limit]
    
    def get_order_by_id(self, order_id: str) -> Optional[TradingOrder]:
        """根据ID获取订单"""
        if order_id in self.active_orders:
            return self.active_orders[order_id]
        
        for order in self.order_history:
            if order.order_id == order_id:
                return order
        
        return None
    
    def get_trading_statistics(self) -> Dict[str, Any]:
        """获取交易统计"""
        all_orders = list(self.active_orders.values()) + self.order_history
        filled_orders = [o for o in all_orders if o.status == "FILLED"]
        
        if not filled_orders:
            return {
                "total_orders": len(all_orders),
                "filled_orders": 0,
                "cancelled_orders": 0,
                "failed_orders": 0,
                "fill_rate": 0.0,
                "total_volume": 0.0,
                "total_fees": 0.0,
                "avg_execution_time": 0.0
            }
        
        cancelled_orders = len([o for o in all_orders if o.status == "CANCELLED"])
        failed_orders = len([o for o in all_orders if o.status == "FAILED"])
        
        total_volume = sum(o.filled_amount * (o.filled_price or 0) for o in filled_orders)
        total_fees = sum(o.fees for o in filled_orders)
        
        execution_times = [o.execution_time for o in filled_orders if o.execution_time is not None]
        avg_execution_time = np.mean(execution_times) if execution_times else 0.0
        
        return {
            "total_orders": len(all_orders),
            "filled_orders": len(filled_orders),
            "cancelled_orders": cancelled_orders,
            "failed_orders": failed_orders,
            "fill_rate": len(filled_orders) / len(all_orders) if all_orders else 0.0,
            "total_volume": total_volume,
            "total_fees": total_fees,
            "avg_execution_time": avg_execution_time
        }
    
    async def run_backtest(self, strategy_name: str, symbol: str, 
                          start_date: str, end_date: str,
                          initial_balance: float = 10000.0,
                          strategy_params: Dict[str, Any] = None) -> BacktestResult:
        """运行策略回测"""
        logger.info(f"开始回测: {strategy_name} on {symbol} from {start_date} to {end_date}")
        
        try:
            # 模拟回测逻辑
            trades = []
            equity_curve = []
            
            # 生成模拟交易数据
            start_dt = datetime.fromisoformat(start_date)
            end_dt = datetime.fromisoformat(end_date)
            current_dt = start_dt
            
            balance = initial_balance
            position = 0.0
            base_price = 50000.0  # 模拟BTC价格
            
            trade_count = 0
            profitable_trades = 0
            
            while current_dt < end_dt:
                # 模拟价格变动
                price_change = np.random.normal(0, 0.02)  # 2%标准差
                current_price = base_price * (1 + price_change)
                
                # 模拟交易信号
                if strategy_name == "trend_following":
                    signal = "BUY" if price_change > 0.01 else "SELL" if price_change < -0.01 else "HOLD"
                elif strategy_name == "mean_reversion":
                    signal = "SELL" if price_change > 0.02 else "BUY" if price_change < -0.02 else "HOLD"
                else:
                    signal = "HOLD"
                
                # 执行交易
                if signal == "BUY" and position <= 0:
                    trade_amount = balance * 0.1 / current_price  # 10%仓位
                    if trade_amount > 0:
                        position += trade_amount
                        balance -= trade_amount * current_price
                        trade_count += 1
                        
                        trades.append({
                            "timestamp": current_dt.isoformat(),
                            "side": "BUY",
                            "amount": trade_amount,
                            "price": current_price,
                            "balance": balance,
                            "position": position
                        })
                
                elif signal == "SELL" and position > 0:
                    sell_amount = position * 0.5  # 卖出一半
                    if sell_amount > 0:
                        position -= sell_amount
                        balance += sell_amount * current_price
                        
                        # 计算盈亏
                        if len(trades) > 0:
                            last_buy = next((t for t in reversed(trades) if t["side"] == "BUY"), None)
                            if last_buy and current_price > last_buy["price"]:
                                profitable_trades += 1
                        
                        trades.append({
                            "timestamp": current_dt.isoformat(),
                            "side": "SELL",
                            "amount": sell_amount,
                            "price": current_price,
                            "balance": balance,
                            "position": position
                        })
                
                # 记录权益曲线
                total_value = balance + position * current_price
                equity_curve.append({
                    "timestamp": current_dt.isoformat(),
                    "balance": balance,
                    "position_value": position * current_price,
                    "total_value": total_value,
                    "price": current_price
                })
                
                current_dt += timedelta(hours=1)  # 每小时一个数据点
                base_price = current_price  # 更新基准价格
            
            # 计算最终结果
            final_balance = balance + position * current_price
            total_return = (final_balance - initial_balance) / initial_balance
            
            # 计算年化收益率
            days = (end_dt - start_dt).days
            annualized_return = (final_balance / initial_balance) ** (365 / days) - 1 if days > 0 else 0
            
            # 计算最大回撤
            peak = initial_balance
            max_drawdown = 0.0
            for point in equity_curve:
                if point["total_value"] > peak:
                    peak = point["total_value"]
                drawdown = (peak - point["total_value"]) / peak
                if drawdown > max_drawdown:
                    max_drawdown = drawdown
            
            # 计算夏普比率
            returns = []
            for i in range(1, len(equity_curve)):
                prev_value = equity_curve[i-1]["total_value"]
                curr_value = equity_curve[i]["total_value"]
                returns.append((curr_value - prev_value) / prev_value)
            
            if returns:
                avg_return = np.mean(returns)
                volatility = np.std(returns)
                sharpe_ratio = avg_return / volatility if volatility > 0 else 0
            else:
                volatility = 0
                sharpe_ratio = 0
            
            # 创建回测结果
            result = BacktestResult(
                strategy_name=strategy_name,
                start_date=start_date,
                end_date=end_date,
                initial_balance=initial_balance,
                final_balance=final_balance,
                total_return=total_return,
                annualized_return=annualized_return,
                max_drawdown=max_drawdown,
                sharpe_ratio=sharpe_ratio,
                win_rate=profitable_trades / trade_count if trade_count > 0 else 0,
                total_trades=trade_count,
                profitable_trades=profitable_trades,
                avg_trade_return=total_return / trade_count if trade_count > 0 else 0,
                volatility=volatility,
                trades=trades,
                equity_curve=equity_curve
            )
            
            # 保存回测结果
            self.backtest_results.append(result)
            self.save_backtests()
            
            logger.info(f"回测完成: 总收益率 {total_return:.2%}, 夏普比率 {sharpe_ratio:.2f}")
            return result
            
        except Exception as e:
            logger.error(f"回测失败: {e}")
            raise
    
    def get_backtest_results(self, limit: int = 10) -> List[BacktestResult]:
        """获取回测结果"""
        return sorted(self.backtest_results, key=lambda x: x.end_date, reverse=True)[:limit]
    
    def generate_trading_report(self, start_date: str, end_date: str) -> Dict[str, Any]:
        """生成交易报告"""
        try:
            # 筛选时间范围内的订单
            start_dt = datetime.fromisoformat(start_date)
            end_dt = datetime.fromisoformat(end_date)
            
            filtered_orders = []
            for order in self.order_history:
                order_dt = datetime.fromisoformat(order.timestamp)
                if start_dt <= order_dt <= end_dt:
                    filtered_orders.append(order)
            
            if not filtered_orders:
                return {
                    "period": f"{start_date} 至 {end_date}",
                    "total_orders": 0,
                    "message": "指定时间范围内无交易记录"
                }
            
            # 统计分析
            filled_orders = [o for o in filtered_orders if o.status == "FILLED"]
            buy_orders = [o for o in filled_orders if o.side == "BUY"]
            sell_orders = [o for o in filled_orders if o.side == "SELL"]
            
            total_volume = sum(o.filled_amount * (o.filled_price or 0) for o in filled_orders)
            total_fees = sum(o.fees for o in filled_orders)
            
            # 按交易对分组
            symbol_stats = {}
            for order in filled_orders:
                symbol = order.symbol
                if symbol not in symbol_stats:
                    symbol_stats[symbol] = {
                        "orders": 0,
                        "volume": 0.0,
                        "fees": 0.0,
                        "buy_orders": 0,
                        "sell_orders": 0
                    }
                
                symbol_stats[symbol]["orders"] += 1
                symbol_stats[symbol]["volume"] += order.filled_amount * (order.filled_price or 0)
                symbol_stats[symbol]["fees"] += order.fees
                
                if order.side == "BUY":
                    symbol_stats[symbol]["buy_orders"] += 1
                else:
                    symbol_stats[symbol]["sell_orders"] += 1
            
            # 生成报告
            report = {
                "period": f"{start_date} 至 {end_date}",
                "summary": {
                    "total_orders": len(filtered_orders),
                    "filled_orders": len(filled_orders),
                    "buy_orders": len(buy_orders),
                    "sell_orders": len(sell_orders),
                    "fill_rate": len(filled_orders) / len(filtered_orders) if filtered_orders else 0,
                    "total_volume": total_volume,
                    "total_fees": total_fees,
                    "avg_order_size": total_volume / len(filled_orders) if filled_orders else 0
                },
                "symbol_breakdown": symbol_stats,
                "daily_stats": self._calculate_daily_stats(filtered_orders),
                "generated_at": datetime.now().isoformat()
            }
            
            # 保存报告
            report_filename = f"trading_report_{start_date}_{end_date}.json"
            report_path = self.reports_dir / report_filename
            
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            
            logger.info(f"交易报告已生成: {report_path}")
            return report
            
        except Exception as e:
            logger.error(f"生成交易报告失败: {e}")
            raise
    
    def _calculate_daily_stats(self, orders: List[TradingOrder]) -> Dict[str, Any]:
        """计算每日统计"""
        daily_stats = {}
        
        for order in orders:
            if order.status != "FILLED":
                continue
                
            date = datetime.fromisoformat(order.timestamp).date().isoformat()
            
            if date not in daily_stats:
                daily_stats[date] = {
                    "orders": 0,
                    "volume": 0.0,
                    "fees": 0.0,
                    "buy_orders": 0,
                    "sell_orders": 0
                }
            
            daily_stats[date]["orders"] += 1
            daily_stats[date]["volume"] += order.filled_amount * (order.filled_price or 0)
            daily_stats[date]["fees"] += order.fees
            
            if order.side == "BUY":
                daily_stats[date]["buy_orders"] += 1
            else:
                daily_stats[date]["sell_orders"] += 1
        
        return daily_stats
    
    def export_orders_to_csv(self, start_date: str, end_date: str) -> str:
        """导出订单到CSV文件"""
        try:
            # 筛选时间范围内的订单
            start_dt = datetime.fromisoformat(start_date)
            end_dt = datetime.fromisoformat(end_date)
            
            filtered_orders = []
            for order in self.order_history:
                order_dt = datetime.fromisoformat(order.timestamp)
                if start_dt <= order_dt <= end_dt:
                    filtered_orders.append(asdict(order))
            
            if not filtered_orders:
                return "指定时间范围内无交易记录"
            
            # 创建DataFrame
            df = pd.DataFrame(filtered_orders)
            
            # 保存CSV
            csv_filename = f"orders_{start_date}_{end_date}.csv"
            csv_path = self.reports_dir / csv_filename
            
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            
            logger.info(f"订单数据已导出: {csv_path}")
            return f"✅ 订单数据已导出到: {csv_path}"
            
        except Exception as e:
            error_msg = f"导出订单数据失败: {e}"
            logger.error(error_msg)
            return f"❌ {error_msg}"


# 全局交易管理器实例
trading_manager = TradingManager()