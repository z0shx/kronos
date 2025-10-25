"""
Kronos Gradio - 交易监控模块
实现实时交易状态监控、风险指标监控、交易信号分析等功能
"""
import asyncio
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
from dataclasses import dataclass, asdict
from utils.logger.logger import get_logger

logger = get_logger("core.trading.monitor")


@dataclass
class TradingSignal:
    """交易信号数据结构"""
    timestamp: str
    symbol: str
    signal_type: str  # "BUY", "SELL", "HOLD"
    strength: float  # 信号强度 0-1
    price: float
    confidence: float
    strategy: str
    reason: str


@dataclass
class RiskMetrics:
    """风险指标数据结构"""
    timestamp: str
    portfolio_value: float
    max_drawdown: float
    current_drawdown: float
    var_95: float  # 95% VaR
    sharpe_ratio: float
    volatility: float
    margin_ratio: float
    position_concentration: float


@dataclass
class TradeExecution:
    """交易执行记录"""
    timestamp: str
    trade_id: str
    symbol: str
    side: str  # "BUY", "SELL"
    amount: float
    price: float
    status: str  # "PENDING", "FILLED", "CANCELLED", "FAILED"
    execution_time: Optional[float] = None
    slippage: Optional[float] = None
    fees: Optional[float] = None


class TradingMonitor:
    """交易监控器"""
    
    def __init__(self, data_dir: Path = None):
        self.data_dir = data_dir or Path("../data/trading")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # 监控数据存储
        self.trading_signals: List[TradingSignal] = []
        self.risk_metrics: List[RiskMetrics] = []
        self.trade_executions: List[TradeExecution] = []
        
        # 实时状态
        self.is_monitoring = False
        self.last_update = None
        
        # 风险阈值
        self.risk_thresholds = {
            "max_drawdown": 0.20,  # 最大回撤20%
            "var_95": 0.05,  # 95% VaR 5%
            "margin_ratio": 1.5,  # 保证金比例150%
            "position_concentration": 0.30  # 单一持仓不超过30%
        }
    
    def start_monitoring(self):
        """开始监控"""
        self.is_monitoring = True
        self.last_update = datetime.now()
        logger.info("Trading monitoring started")
    
    def stop_monitoring(self):
        """停止监控"""
        self.is_monitoring = False
        logger.info("Trading monitoring stopped")
    
    def add_trading_signal(self, signal: TradingSignal):
        """添加交易信号"""
        self.trading_signals.append(signal)
        
        # 保持最近1000条记录
        if len(self.trading_signals) > 1000:
            self.trading_signals = self.trading_signals[-1000:]
        
        logger.debug(f"Added trading signal: {signal.signal_type} {signal.symbol} @ {signal.price}")
    
    def add_risk_metrics(self, metrics: RiskMetrics):
        """添加风险指标"""
        self.risk_metrics.append(metrics)
        
        # 保持最近1000条记录
        if len(self.risk_metrics) > 1000:
            self.risk_metrics = self.risk_metrics[-1000:]
        
        # 检查风险阈值
        self._check_risk_alerts(metrics)
    
    def add_trade_execution(self, execution: TradeExecution):
        """添加交易执行记录"""
        self.trade_executions.append(execution)
        
        # 保持最近1000条记录
        if len(self.trade_executions) > 1000:
            self.trade_executions = self.trade_executions[-1000:]
        
        logger.info(f"Trade execution: {execution.side} {execution.amount} {execution.symbol} @ {execution.price}")
    
    def _check_risk_alerts(self, metrics: RiskMetrics):
        """检查风险警报"""
        alerts = []
        
        if metrics.current_drawdown > self.risk_thresholds["max_drawdown"]:
            alerts.append(f"⚠️ 当前回撤 {metrics.current_drawdown:.2%} 超过阈值 {self.risk_thresholds['max_drawdown']:.2%}")
        
        if metrics.var_95 > self.risk_thresholds["var_95"]:
            alerts.append(f"⚠️ VaR95 {metrics.var_95:.2%} 超过阈值 {self.risk_thresholds['var_95']:.2%}")
        
        if metrics.margin_ratio < self.risk_thresholds["margin_ratio"]:
            alerts.append(f"⚠️ 保证金比例 {metrics.margin_ratio:.1f} 低于阈值 {self.risk_thresholds['margin_ratio']:.1f}")
        
        if metrics.position_concentration > self.risk_thresholds["position_concentration"]:
            alerts.append(f"⚠️ 持仓集中度 {metrics.position_concentration:.2%} 超过阈值 {self.risk_thresholds['position_concentration']:.2%}")
        
        if alerts:
            for alert in alerts:
                logger.warning(alert)
    
    def get_recent_signals(self, limit: int = 20) -> List[Dict[str, Any]]:
        """获取最近的交易信号"""
        recent_signals = self.trading_signals[-limit:] if self.trading_signals else []
        return [asdict(signal) for signal in reversed(recent_signals)]
    
    def get_recent_risk_metrics(self, limit: int = 20) -> List[Dict[str, Any]]:
        """获取最近的风险指标"""
        recent_metrics = self.risk_metrics[-limit:] if self.risk_metrics else []
        return [asdict(metrics) for metrics in reversed(recent_metrics)]
    
    def get_recent_executions(self, limit: int = 20) -> List[Dict[str, Any]]:
        """获取最近的交易执行"""
        recent_executions = self.trade_executions[-limit:] if self.trade_executions else []
        return [asdict(execution) for execution in reversed(recent_executions)]
    
    def get_trading_statistics(self) -> Dict[str, Any]:
        """获取交易统计信息"""
        if not self.trade_executions:
            return {
                "total_trades": 0,
                "successful_trades": 0,
                "failed_trades": 0,
                "success_rate": 0.0,
                "avg_execution_time": 0.0,
                "total_fees": 0.0
            }
        
        total_trades = len(self.trade_executions)
        successful_trades = len([t for t in self.trade_executions if t.status == "FILLED"])
        failed_trades = len([t for t in self.trade_executions if t.status == "FAILED"])
        
        execution_times = [t.execution_time for t in self.trade_executions if t.execution_time is not None]
        avg_execution_time = np.mean(execution_times) if execution_times else 0.0
        
        fees = [t.fees for t in self.trade_executions if t.fees is not None]
        total_fees = sum(fees) if fees else 0.0
        
        return {
            "total_trades": total_trades,
            "successful_trades": successful_trades,
            "failed_trades": failed_trades,
            "success_rate": successful_trades / total_trades if total_trades > 0 else 0.0,
            "avg_execution_time": avg_execution_time,
            "total_fees": total_fees
        }
    
    def get_signal_analysis(self) -> Dict[str, Any]:
        """获取信号分析"""
        if not self.trading_signals:
            return {
                "total_signals": 0,
                "buy_signals": 0,
                "sell_signals": 0,
                "hold_signals": 0,
                "avg_confidence": 0.0,
                "avg_strength": 0.0
            }
        
        total_signals = len(self.trading_signals)
        buy_signals = len([s for s in self.trading_signals if s.signal_type == "BUY"])
        sell_signals = len([s for s in self.trading_signals if s.signal_type == "SELL"])
        hold_signals = len([s for s in self.trading_signals if s.signal_type == "HOLD"])
        
        avg_confidence = np.mean([s.confidence for s in self.trading_signals])
        avg_strength = np.mean([s.strength for s in self.trading_signals])
        
        return {
            "total_signals": total_signals,
            "buy_signals": buy_signals,
            "sell_signals": sell_signals,
            "hold_signals": hold_signals,
            "avg_confidence": avg_confidence,
            "avg_strength": avg_strength
        }
    
    def calculate_portfolio_metrics(self, portfolio_data: Dict[str, Any]) -> RiskMetrics:
        """计算投资组合风险指标"""
        current_time = datetime.now().isoformat()
        
        # 模拟计算风险指标
        portfolio_value = portfolio_data.get("total_value", 0.0)
        initial_value = portfolio_data.get("initial_balance", 10000.0)
        
        # 计算回撤
        if self.risk_metrics:
            max_value = max([m.portfolio_value for m in self.risk_metrics] + [portfolio_value])
            current_drawdown = (max_value - portfolio_value) / max_value if max_value > 0 else 0.0
            max_drawdown = max([m.max_drawdown for m in self.risk_metrics] + [current_drawdown])
        else:
            current_drawdown = (initial_value - portfolio_value) / initial_value if initial_value > 0 else 0.0
            max_drawdown = current_drawdown
        
        # 模拟其他风险指标
        var_95 = abs(current_drawdown) * 1.645  # 简化的VaR计算
        
        # 计算夏普比率（简化）
        if self.risk_metrics and len(self.risk_metrics) > 1:
            returns = []
            for i in range(1, len(self.risk_metrics)):
                prev_value = self.risk_metrics[i-1].portfolio_value
                curr_value = self.risk_metrics[i].portfolio_value
                if prev_value > 0:
                    returns.append((curr_value - prev_value) / prev_value)
            
            if returns:
                avg_return = np.mean(returns)
                volatility = np.std(returns)
                sharpe_ratio = avg_return / volatility if volatility > 0 else 0.0
            else:
                volatility = 0.0
                sharpe_ratio = 0.0
        else:
            volatility = 0.0
            sharpe_ratio = 0.0
        
        # 保证金比例
        margin_used = portfolio_data.get("margin_used", 0.0)
        current_balance = portfolio_data.get("current_balance", 0.0)
        margin_ratio = current_balance / margin_used if margin_used > 0 else float('inf')
        
        # 持仓集中度
        position_value = portfolio_data.get("position_value", 0.0)
        position_concentration = position_value / portfolio_value if portfolio_value > 0 else 0.0
        
        return RiskMetrics(
            timestamp=current_time,
            portfolio_value=portfolio_value,
            max_drawdown=max_drawdown,
            current_drawdown=current_drawdown,
            var_95=var_95,
            sharpe_ratio=sharpe_ratio,
            volatility=volatility,
            margin_ratio=margin_ratio,
            position_concentration=position_concentration
        )
    
    def generate_trading_signal(self, prediction_data: Dict[str, Any], current_price: float, strategy: str) -> Optional[TradingSignal]:
        """基于预测数据生成交易信号"""
        try:
            predicted_price = prediction_data.get("predicted_price", current_price)
            confidence = prediction_data.get("confidence", 0.5)
            
            # 计算价格变化
            price_change = (predicted_price - current_price) / current_price
            
            # 生成信号
            if strategy == "trend_following":
                if price_change > 0.01 and confidence > 0.8:
                    signal_type = "BUY"
                    strength = min(abs(price_change) * confidence, 1.0)
                    reason = f"趋势跟随: 预测上涨 {price_change:.2%}, 置信度 {confidence:.2%}"
                elif price_change < -0.01 and confidence > 0.8:
                    signal_type = "SELL"
                    strength = min(abs(price_change) * confidence, 1.0)
                    reason = f"趋势跟随: 预测下跌 {price_change:.2%}, 置信度 {confidence:.2%}"
                else:
                    signal_type = "HOLD"
                    strength = 0.5
                    reason = f"趋势跟随: 信号不明确或置信度不足"
            
            elif strategy == "mean_reversion":
                # 简化的均值回归逻辑
                if price_change < -0.02 and confidence > 0.7:
                    signal_type = "BUY"
                    strength = min(abs(price_change) * confidence, 1.0)
                    reason = f"均值回归: 价格低估 {price_change:.2%}, 置信度 {confidence:.2%}"
                elif price_change > 0.02 and confidence > 0.7:
                    signal_type = "SELL"
                    strength = min(abs(price_change) * confidence, 1.0)
                    reason = f"均值回归: 价格高估 {price_change:.2%}, 置信度 {confidence:.2%}"
                else:
                    signal_type = "HOLD"
                    strength = 0.5
                    reason = f"均值回归: 价格在合理范围内"
            
            else:
                signal_type = "HOLD"
                strength = 0.5
                reason = f"未知策略: {strategy}"
            
            return TradingSignal(
                timestamp=datetime.now().isoformat(),
                symbol="BTCUSDT",  # 默认交易对
                signal_type=signal_type,
                strength=strength,
                price=current_price,
                confidence=confidence,
                strategy=strategy,
                reason=reason
            )
            
        except Exception as e:
            logger.error(f"Failed to generate trading signal: {e}")
            return None
    
    def save_monitoring_data(self):
        """保存监控数据到文件"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # 保存交易信号
            if self.trading_signals:
                signals_file = self.data_dir / f"trading_signals_{timestamp}.json"
                with open(signals_file, 'w', encoding='utf-8') as f:
                    json.dump([asdict(s) for s in self.trading_signals], f, indent=2, ensure_ascii=False)
            
            # 保存风险指标
            if self.risk_metrics:
                metrics_file = self.data_dir / f"risk_metrics_{timestamp}.json"
                with open(metrics_file, 'w', encoding='utf-8') as f:
                    json.dump([asdict(m) for m in self.risk_metrics], f, indent=2, ensure_ascii=False)
            
            # 保存交易执行记录
            if self.trade_executions:
                executions_file = self.data_dir / f"trade_executions_{timestamp}.json"
                with open(executions_file, 'w', encoding='utf-8') as f:
                    json.dump([asdict(e) for e in self.trade_executions], f, indent=2, ensure_ascii=False)
            
            logger.info(f"Monitoring data saved to {self.data_dir}")
            
        except Exception as e:
            logger.error(f"Failed to save monitoring data: {e}")
    
    def load_monitoring_data(self, date_str: str = None):
        """从文件加载监控数据"""
        try:
            if date_str is None:
                date_str = datetime.now().strftime("%Y%m%d")
            
            # 查找匹配的文件
            pattern = f"*{date_str}*.json"
            
            # 加载交易信号
            signal_files = list(self.data_dir.glob(f"trading_signals_{pattern}"))
            if signal_files:
                with open(signal_files[-1], 'r', encoding='utf-8') as f:
                    signal_data = json.load(f)
                    self.trading_signals = [TradingSignal(**s) for s in signal_data]
            
            # 加载风险指标
            metrics_files = list(self.data_dir.glob(f"risk_metrics_{pattern}"))
            if metrics_files:
                with open(metrics_files[-1], 'r', encoding='utf-8') as f:
                    metrics_data = json.load(f)
                    self.risk_metrics = [RiskMetrics(**m) for m in metrics_data]
            
            # 加载交易执行记录
            execution_files = list(self.data_dir.glob(f"trade_executions_{pattern}"))
            if execution_files:
                with open(execution_files[-1], 'r', encoding='utf-8') as f:
                    execution_data = json.load(f)
                    self.trade_executions = [TradeExecution(**e) for e in execution_data]
            
            logger.info(f"Monitoring data loaded from {self.data_dir}")
            
        except Exception as e:
            logger.error(f"Failed to load monitoring data: {e}")


# 全局监控器实例
trading_monitor = TradingMonitor()