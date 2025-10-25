"""
Kronos Gradio - 交易执行核心模块
基于 main.py 中的 step_4_execute_trading 函数实现
集成 OKX API、交易模拟器、监控和管理功能
"""
import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Callable
from dataclasses import dataclass, asdict

from config.settings import app_settings
from utils.logger.logger import get_logger
from api.okx_rest.client import OKXRestClient
from .simulator import KronosTradingSimulator, OrderType, TradingStrategy
from .monitor import TradingMonitor, TradingSignal, RiskMetrics, TradeExecution
from .manager import TradingManager, TradingOrder, BacktestResult

logger = get_logger("core.trading.executor")


@dataclass
class TradingConfig:
    """交易配置"""
    trading_mode: str = "simulation"  # simulation, live
    strategy: str = "trend_following"  # trend_following, mean_reversion, manual
    initial_balance: float = 10000.0
    commission_rate: float = 0.001
    max_position_size: float = 0.1
    stop_loss_pct: float = 0.02
    take_profit_pct: float = 0.05
    leverage: float = 1.0
    trading_pair: str = "BTC-USDT"
    risk_level: str = "medium"  # low, medium, high
    auto_trade: bool = False


@dataclass
class TradingResult:
    """交易结果"""
    success: bool
    message: str
    total_trades: int = 0
    successful_trades: int = 0
    final_balance: float = 0.0
    total_pnl: float = 0.0
    total_pnl_pct: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    trades: List[Dict[str, Any]] = None
    report_file: str = ""


class TradingExecutor:
    """交易执行器 - 核心交易执行逻辑"""
    
    def __init__(self, config: TradingConfig):
        self.config = config
        self.simulator = None
        self.okx_client = None
        self.monitor = TradingMonitor()
        self.manager = TradingManager()
        self.is_running = False
        self.progress_callback: Optional[Callable] = None
        
    async def initialize(self) -> Tuple[bool, str]:
        """初始化交易执行器"""
        try:
            # 初始化交易模拟器
            self.simulator = KronosTradingSimulator(
                initial_balance=self.config.initial_balance
            )
            self.simulator.commission_rate = self.config.commission_rate
            self.simulator.max_position_size = self.config.max_position_size
            self.simulator.stop_loss_pct = self.config.stop_loss_pct
            self.simulator.take_profit_pct = self.config.take_profit_pct
            
            logger.info(f"🎯 交易模式: {self.config.trading_mode}")
            logger.info(f"📊 交易策略: {self.config.strategy}")
            logger.info(f"💰 初始资金: ${self.config.initial_balance:.2f}")
            logger.info(f"📈 交易对: {self.config.trading_pair}")
            
            # 如果是实盘交易模式，初始化OKX客户端
            if self.config.trading_mode == "live":
                try:
                    self.okx_client = OKXRestClient()
                    async with self.okx_client:
                        # 验证API连接
                        success, msg, balance = await self.okx_client.get_account_balance()
                        if success:
                            logger.info(f"✅ OKX API连接成功")
                            logger.info(f"💰 账户余额: {balance}")
                        else:
                            logger.error(f"❌ OKX API连接失败: {msg}")
                            return False, f"OKX API连接失败: {msg}"
                except Exception as e:
                    logger.error(f"❌ OKX客户端初始化失败: {str(e)}")
                    return False, f"OKX客户端初始化失败: {str(e)}"
            
            return True, "✅ 交易执行器初始化成功"
            
        except Exception as e:
            error_msg = f"交易执行器初始化失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg
    
    def set_progress_callback(self, callback: Callable):
        """设置进度回调函数"""
        self.progress_callback = callback
    
    async def load_prediction_data(self, prediction_file: str = None) -> Tuple[bool, str, List[Dict[str, Any]]]:
        """加载预测数据"""
        try:
            # 查找预测文件 (相对于项目根目录)
            predictions_dir = Path("../data/predictions")
            if not predictions_dir.exists():
                return False, "❌ 预测数据目录不存在，请先执行步骤2进行预测", []
            
            if prediction_file:
                # 使用指定的预测文件
                prediction_path = predictions_dir / prediction_file
                if not prediction_path.exists():
                    return False, f"❌ 指定的预测文件不存在: {prediction_file}", []
            else:
                # 使用最新的预测文件
                prediction_files = list(predictions_dir.glob("prediction_*.json"))
                if not prediction_files:
                    return False, "❌ 未找到预测文件，请先执行步骤2进行预测", []
                prediction_path = max(prediction_files, key=lambda x: x.stat().st_mtime)
            
            logger.info(f"📈 使用预测文件: {prediction_path.name}")
            
            # 加载预测数据
            with open(prediction_path, 'r', encoding='utf-8') as f:
                pred_data = json.load(f)
            
            predictions = pred_data.get('predictions', [])
            if not predictions:
                return False, "❌ 预测文件中没有预测数据", []
            
            logger.info(f"📊 加载了 {len(predictions)} 条预测数据")
            return True, f"✅ 预测数据加载成功: {len(predictions)} 条", predictions
            
        except Exception as e:
            error_msg = f"加载预测数据失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, []
    
    async def execute_trading_strategy(
        self,
        predictions: List[Dict[str, Any]],
        strategy: str = None
    ) -> TradingResult:
        """执行交易策略"""
        try:
            if strategy is None:
                strategy = self.config.strategy
            
            self.is_running = True
            total_trades = 0
            successful_trades = 0
            
            logger.info("🚀 开始执行交易策略...")
            
            for i, prediction in enumerate(predictions):
                if not self.is_running:
                    logger.info("⏹️ 交易执行已停止")
                    break
                
                try:
                    # 更新当前价格
                    current_price = prediction.get("predicted_price", 0)
                    confidence = prediction.get("confidence", 0)
                    timestamp = prediction.get("timestamp", "")
                    
                    self.simulator.update_current_price(current_price, timestamp)
                    
                    # 生成交易信号
                    signal = await self._generate_trading_signal(
                        prediction, predictions, i, strategy
                    )
                    
                    if signal:
                        self.monitor.add_trading_signal(signal)
                        
                        # 执行交易
                        trade_result = await self._execute_trade(signal)
                        if trade_result:
                            total_trades += 1
                            if trade_result.get("success", False):
                                successful_trades += 1
                                
                                # 记录交易执行
                                execution = TradeExecution(
                                    timestamp=datetime.now(),
                                    signal_id=signal.id,
                                    order_type=signal.action,
                                    quantity=signal.quantity,
                                    price=current_price,
                                    status="filled",
                                    pnl=trade_result.get("pnl", 0.0)
                                )
                                self.monitor.add_trade_execution(execution)
                    
                    # 更新风险指标
                    await self._update_risk_metrics(current_price, timestamp)
                    
                    # 更新进度
                    if self.progress_callback and (i + 1) % 10 == 0:
                        progress = (i + 1) / len(predictions)
                        portfolio = self.simulator.get_portfolio_summary()
                        self.progress_callback(
                            progress,
                            f"执行交易 {i+1}/{len(predictions)} | 总价值: ${portfolio.total_value:.2f} | 盈亏: ${portfolio.pnl:.2f}"
                        )
                    
                    # 避免执行过快
                    await asyncio.sleep(0.01)
                    
                except Exception as e:
                    logger.error(f"❌ 处理预测数据时出错: {str(e)}")
                    continue
            
            # 生成交易结果
            result = await self._generate_trading_result(total_trades, successful_trades)
            
            # 保存交易记录
            await self._save_trading_records(result)
            
            return result
            
        except Exception as e:
            error_msg = f"执行交易策略失败: {str(e)}"
            logger.error(error_msg)
            return TradingResult(
                success=False,
                message=error_msg
            )
        finally:
            self.is_running = False
    
    async def _generate_trading_signal(
        self,
        prediction: Dict[str, Any],
        all_predictions: List[Dict[str, Any]],
        index: int,
        strategy: str
    ) -> Optional[TradingSignal]:
        """生成交易信号"""
        try:
            current_price = prediction.get("predicted_price", 0)
            confidence = prediction.get("confidence", 0)
            timestamp = prediction.get("timestamp", "")
            
            # 根据策略生成信号
            if strategy == "trend_following":
                return await self._trend_following_signal(
                    prediction, all_predictions, index
                )
            elif strategy == "mean_reversion":
                return await self._mean_reversion_signal(
                    prediction, all_predictions, index
                )
            else:
                return None
                
        except Exception as e:
            logger.error(f"生成交易信号失败: {str(e)}")
            return None
    
    async def _trend_following_signal(
        self,
        prediction: Dict[str, Any],
        all_predictions: List[Dict[str, Any]],
        index: int
    ) -> Optional[TradingSignal]:
        """趋势跟踪策略信号"""
        try:
            current_price = prediction.get("predicted_price", 0)
            confidence = prediction.get("confidence", 0)
            timestamp = prediction.get("timestamp", "")
            
            # 需要足够的历史数据
            if index < 1 or confidence < 0.7:
                return None
            
            prev_price = all_predictions[index-1].get("predicted_price", current_price)
            price_change = (current_price - prev_price) / prev_price
            
            # 上涨趋势 - 买入信号
            if price_change > 0.002:
                quantity = self.simulator.calculate_position_size(current_price)
                return TradingSignal(
                    id=f"trend_buy_{index}",
                    timestamp=datetime.fromisoformat(timestamp) if timestamp else datetime.now(),
                    action="buy",
                    symbol=self.config.trading_pair,
                    price=current_price,
                    quantity=quantity,
                    confidence=confidence,
                    strategy="trend_following",
                    reason=f"上涨趋势: {price_change*100:.2f}%"
                )
            
            # 下跌趋势且有持仓 - 卖出信号
            elif price_change < -0.002:
                position = self.simulator.positions.get("default")
                if position and position.quantity > 0:
                    quantity = position.quantity * 0.5  # 卖出50%持仓
                    return TradingSignal(
                        id=f"trend_sell_{index}",
                        timestamp=datetime.fromisoformat(timestamp) if timestamp else datetime.now(),
                        action="sell",
                        symbol=self.config.trading_pair,
                        price=current_price,
                        quantity=quantity,
                        confidence=confidence,
                        strategy="trend_following",
                        reason=f"下跌趋势: {price_change*100:.2f}%"
                    )
            
            return None
            
        except Exception as e:
            logger.error(f"趋势跟踪信号生成失败: {str(e)}")
            return None
    
    async def _mean_reversion_signal(
        self,
        prediction: Dict[str, Any],
        all_predictions: List[Dict[str, Any]],
        index: int
    ) -> Optional[TradingSignal]:
        """均值回归策略信号"""
        try:
            current_price = prediction.get("predicted_price", 0)
            confidence = prediction.get("confidence", 0)
            timestamp = prediction.get("timestamp", "")
            
            # 需要足够的历史数据计算均值
            if index < 10 or confidence < 0.6:
                return None
            
            # 计算最近10个价格的均值
            recent_prices = [
                all_predictions[j].get("predicted_price", 0) 
                for j in range(index-10, index)
            ]
            mean_price = sum(recent_prices) / len(recent_prices)
            price_deviation = (current_price - mean_price) / mean_price
            
            # 价格低于均值 - 买入信号
            if price_deviation < -0.02:
                quantity = self.simulator.calculate_position_size(current_price) * 0.5
                return TradingSignal(
                    id=f"mean_buy_{index}",
                    timestamp=datetime.fromisoformat(timestamp) if timestamp else datetime.now(),
                    action="buy",
                    symbol=self.config.trading_pair,
                    price=current_price,
                    quantity=quantity,
                    confidence=confidence,
                    strategy="mean_reversion",
                    reason=f"价格低于均值: {price_deviation*100:.2f}%"
                )
            
            # 价格高于均值且有持仓 - 卖出信号
            elif price_deviation > 0.02:
                position = self.simulator.positions.get("default")
                if position and position.quantity > 0:
                    quantity = position.quantity * 0.3  # 卖出30%持仓
                    return TradingSignal(
                        id=f"mean_sell_{index}",
                        timestamp=datetime.fromisoformat(timestamp) if timestamp else datetime.now(),
                        action="sell",
                        symbol=self.config.trading_pair,
                        price=current_price,
                        quantity=quantity,
                        confidence=confidence,
                        strategy="mean_reversion",
                        reason=f"价格高于均值: {price_deviation*100:.2f}%"
                    )
            
            return None
            
        except Exception as e:
            logger.error(f"均值回归信号生成失败: {str(e)}")
            return None
    
    async def _execute_trade(self, signal: TradingSignal) -> Optional[Dict[str, Any]]:
        """执行交易"""
        try:
            if self.config.trading_mode == "simulation":
                # 模拟交易
                order_type = OrderType.BUY if signal.action == "buy" else OrderType.SELL
                success, msg, trade = self.simulator.place_order(
                    order_type=order_type,
                    quantity=signal.quantity,
                    price=signal.price,
                    strategy=signal.strategy
                )
                
                if success:
                    logger.info(f"✅ {signal.timestamp} {signal.action.upper()} {signal.quantity:.4f} @ ${signal.price:.2f} (置信度: {signal.confidence:.2f})")
                    return {
                        "success": True,
                        "trade": trade,
                        "pnl": trade.pnl if trade else 0.0
                    }
                else:
                    logger.warning(f"⚠️ {signal.timestamp} 交易失败: {msg}")
                    return {"success": False, "message": msg}
            
            elif self.config.trading_mode == "live" and self.okx_client:
                # 实盘交易
                try:
                    async with self.okx_client:
                        # 获取当前市场价格
                        success, msg, ticker = await self.okx_client.get_ticker(signal.symbol)
                        if not success:
                            logger.error(f"❌ 获取市场价格失败: {msg}")
                            return {"success": False, "message": f"获取市场价格失败: {msg}"}
                        
                        current_market_price = float(ticker.get("last", signal.price))
                        
                        # 风险检查
                        price_diff = abs(current_market_price - signal.price) / signal.price
                        if price_diff > 0.01:  # 价格偏差超过1%
                            logger.warning(f"⚠️ 价格偏差过大: 预期 ${signal.price:.2f}, 市场 ${current_market_price:.2f}")
                            # 可以选择取消交易或使用市场价格
                            signal.price = current_market_price
                        
                        # 检查账户余额
                        success, msg, balance = await self.okx_client.get_account_balance()
                        if not success:
                            logger.error(f"❌ 获取账户余额失败: {msg}")
                            return {"success": False, "message": f"获取账户余额失败: {msg}"}
                        
                        # 计算交易金额
                        trade_amount = signal.quantity * signal.price
                        
                        if signal.action == "buy":
                            # 检查USDT余额是否足够
                            usdt_balance = 0.0
                            for bal in balance:
                                if bal.get("ccy") == "USDT":
                                    usdt_balance = float(bal.get("availBal", 0))
                                    break
                            
                            if usdt_balance < trade_amount:
                                logger.error(f"❌ USDT余额不足: 需要 ${trade_amount:.2f}, 可用 ${usdt_balance:.2f}")
                                return {"success": False, "message": f"USDT余额不足: 需要 ${trade_amount:.2f}, 可用 ${usdt_balance:.2f}"}
                        
                        # 这里应该调用OKX的下单API
                        # 注意：由于OKX API的复杂性，这里只是记录交易意图
                        logger.info(f"🔴 实盘交易意图: {signal.action.upper()} {signal.quantity:.4f} {signal.symbol} @ ${signal.price:.2f}")
                        logger.info(f"💰 交易金额: ${trade_amount:.2f}")
                        logger.info(f"⚠️ 注意: 实际下单功能需要完整的OKX交易API实现")
                        
                        # 模拟成功返回（实际应该返回真实的订单结果）
                        return {
                            "success": True,
                            "pnl": 0.0,
                            "order_id": f"okx_{signal.id}",
                            "executed_price": signal.price,
                            "executed_quantity": signal.quantity,
                            "message": "实盘交易意图已记录（需要完整API实现）"
                        }
                        
                except Exception as e:
                    logger.error(f"❌ 实盘交易执行失败: {str(e)}")
                    return {"success": False, "message": f"实盘交易执行失败: {str(e)}"}
            
            return None
            
        except Exception as e:
            logger.error(f"执行交易失败: {str(e)}")
            return {"success": False, "message": str(e)}
    
    async def _update_risk_metrics(self, current_price: float, timestamp: str):
        """更新风险指标"""
        try:
            portfolio = self.simulator.get_portfolio_summary()
            
            # 计算风险指标
            total_value = portfolio.total_value
            total_pnl = portfolio.pnl
            drawdown = max(0, (self.config.initial_balance - total_value) / self.config.initial_balance)
            
            # 计算波动率 (简化版)
            volatility = 0.0
            if len(self.simulator.trades) > 1:
                recent_pnls = [trade.pnl for trade in self.simulator.trades[-10:]]
                if recent_pnls:
                    import statistics
                    volatility = statistics.stdev(recent_pnls) if len(recent_pnls) > 1 else 0.0
            
            risk_metrics = RiskMetrics(
                timestamp=timestamp if timestamp else datetime.now().isoformat(),
                portfolio_value=total_value,
                max_drawdown=drawdown * 100,  # 转换为百分比
                current_drawdown=drawdown,
                var_95=total_value * 0.05,  # 简化的VaR计算
                sharpe_ratio=total_pnl / max(volatility, 0.01),  # 简化的夏普比率
                volatility=volatility,
                margin_ratio=100.0,  # 简化的保证金比例
                position_concentration=0.0  # 简化的持仓集中度
            )
            
            self.monitor.add_risk_metrics(risk_metrics)
            
        except Exception as e:
            logger.error(f"更新风险指标失败: {str(e)}")
    
    async def _generate_trading_result(self, total_trades: int, successful_trades: int) -> TradingResult:
        """生成交易结果"""
        try:
            portfolio = self.simulator.get_portfolio_summary()
            trades = self.simulator.trades
            
            # 计算最大回撤
            max_drawdown = portfolio.max_drawdown
            
            # 计算胜率
            win_rate = portfolio.win_rate
            
            # 计算盈亏百分比
            pnl_pct = (portfolio.pnl / self.config.initial_balance) * 100
            
            logger.info("=" * 60)
            logger.info("📊 交易执行完成 - 最终报告")
            logger.info("=" * 60)
            logger.info(f"💰 初始资金: ${self.config.initial_balance:.2f}")
            logger.info(f"💰 当前余额: ${portfolio.balance:.2f}")
            logger.info(f"📈 总价值: ${portfolio.total_value:.2f}")
            logger.info(f"💹 总盈亏: ${portfolio.pnl:.2f} ({pnl_pct:.2f}%)")
            logger.info(f"🔄 总交易次数: {total_trades}")
            logger.info(f"✅ 成功交易: {successful_trades}")
            logger.info(f"📊 成功率: {win_rate:.1f}%")
            logger.info(f"📉 最大回撤: {max_drawdown:.2f}%")
            
            return TradingResult(
                success=True,
                message="✅ 交易执行完成",
                total_trades=total_trades,
                successful_trades=successful_trades,
                final_balance=portfolio.balance,
                total_pnl=portfolio.pnl,
                total_pnl_pct=pnl_pct,
                max_drawdown=max_drawdown,
                win_rate=win_rate,
                trades=[asdict(trade) for trade in trades]
            )
            
        except Exception as e:
            error_msg = f"生成交易结果失败: {str(e)}"
            logger.error(error_msg)
            return TradingResult(
                success=False,
                message=error_msg
            )
    
    async def _save_trading_records(self, result: TradingResult):
        """保存交易记录"""
        try:
            # 创建交易记录目录 (相对于项目根目录)
            trading_dir = Path("../data/trading")
            trading_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_file = trading_dir / f"trading_report_{timestamp}.json"
            
            # 保存交易报告
            report_data = {
                "timestamp": timestamp,
                "config": asdict(self.config),
                "result": asdict(result),
                "monitor_data": {
                    "signals": [asdict(signal) for signal in self.monitor.trading_signals],
                    "risk_metrics": [asdict(metrics) for metrics in self.monitor.risk_metrics],
                    "executions": [asdict(execution) for execution in self.monitor.trade_executions]
                }
            }
            
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False, default=str)
            
            result.report_file = str(report_file)
            logger.info(f"📁 交易报告已保存: {report_file}")
            
        except Exception as e:
            logger.error(f"保存交易记录失败: {str(e)}")
    
    def stop_trading(self):
        """停止交易"""
        self.is_running = False
        logger.info("⏹️ 交易执行已停止")
    
    def get_current_status(self) -> Dict[str, Any]:
        """获取当前状态"""
        if not self.simulator:
            return {"status": "未初始化"}
        
        portfolio = self.simulator.get_portfolio_summary()
        return {
            "status": "运行中" if self.is_running else "已停止",
            "portfolio": asdict(portfolio),
            "total_trades": len(self.simulator.trades),
            "monitor_signals": len(self.monitor.trading_signals),
            "monitor_executions": len(self.monitor.trade_executions)
        }


# 全局交易执行器实例
_executor_instance = None


def get_trading_executor(config: TradingConfig = None) -> TradingExecutor:
    """获取交易执行器实例"""
    global _executor_instance
    if _executor_instance is None or config is not None:
        if config is None:
            config = TradingConfig()
        _executor_instance = TradingExecutor(config)
    return _executor_instance


async def execute_trading_workflow(
    config: TradingConfig,
    prediction_file: str = None,
    progress_callback: Callable = None
) -> TradingResult:
    """执行完整的交易工作流程"""
    executor = TradingExecutor(config)
    
    if progress_callback:
        executor.set_progress_callback(progress_callback)
    
    # 初始化
    success, msg = await executor.initialize()
    if not success:
        return TradingResult(success=False, message=msg)
    
    # 加载预测数据
    success, msg, predictions = await executor.load_prediction_data(prediction_file)
    if not success:
        return TradingResult(success=False, message=msg)
    
    # 执行交易策略
    result = await executor.execute_trading_strategy(predictions)
    
    return result