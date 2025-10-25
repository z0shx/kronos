"""
Kronos Gradio - 交易管理页面
实现订单管理、策略回测、报告生成等功能
"""
import gradio as gr
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
import json
import asyncio
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from core.trading.manager import trading_manager, TradingOrder, BacktestResult
from utils.logger.logger import get_logger

logger = get_logger("pages.trading_management")


def format_orders_table(orders: List[TradingOrder], show_active: bool = True) -> str:
    """格式化订单表格"""
    if not orders:
        return f"<p>暂无{'活跃' if show_active else '历史'}订单</p>"
    
    table_html = f"""
    <table style="width: 100%; border-collapse: collapse; margin: 10px 0;">
        <thead>
            <tr style="background: #f8fafc;">
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: left;">订单ID</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">交易对</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">方向</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">类型</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">数量</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">价格</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">状态</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: left;">时间</th>
                {'<th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">操作</th>' if show_active else ''}
            </tr>
        </thead>
        <tbody>
    """
    
    for order in orders[:20]:  # 显示最近20条
        order_id_short = order.order_id[:8]
        timestamp = datetime.fromisoformat(order.timestamp).strftime("%m-%d %H:%M")
        
        # 方向颜色
        side_color = "#00ff88" if order.side == "BUY" else "#ff4444"
        
        # 状态颜色和图标
        if order.status == "FILLED":
            status_color = "#00ff88"
            status_icon = "✅"
        elif order.status == "PENDING":
            status_color = "#ffaa00"
            status_icon = "⏳"
        elif order.status == "CANCELLED":
            status_color = "#888888"
            status_icon = "❌"
        else:  # FAILED
            status_color = "#ff4444"
            status_icon = "🚫"
        
        # 价格显示
        if order.order_type == "MARKET":
            price_display = "市价"
        elif order.price:
            price_display = f"${order.price:,.2f}"
        else:
            price_display = "N/A"
        
        table_html += f"""
            <tr>
                <td style="padding: 8px; border: 1px solid #e5e7eb; font-family: monospace;">{order_id_short}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{order.symbol}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center; color: {side_color}; font-weight: bold;">{order.side}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{order.order_type}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">{order.amount:.6f}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">{price_display}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center; color: {status_color};">{status_icon} {order.status}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb;">{timestamp}</td>
        """
        
        if show_active and order.status == "PENDING":
            table_html += f"""
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">
                    <button onclick="cancelOrder('{order.order_id}')" style="background: #ff4444; color: white; border: none; padding: 4px 8px; border-radius: 4px; cursor: pointer;">取消</button>
                </td>
            """
        elif show_active:
            table_html += '<td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">-</td>'
        
        table_html += "</tr>"
    
    table_html += """
        </tbody>
    </table>
    """
    
    if show_active:
        table_html += """
        <script>
        function cancelOrder(orderId) {
            if (confirm('确定要取消这个订单吗？')) {
                // 这里应该调用取消订单的函数
                alert('订单取消功能需要在Gradio中实现');
            }
        }
        </script>
        """
    
    return table_html


def format_backtest_results_table(results: List[BacktestResult]) -> str:
    """格式化回测结果表格"""
    if not results:
        return "<p>暂无回测结果</p>"
    
    table_html = """
    <table style="width: 100%; border-collapse: collapse; margin: 10px 0;">
        <thead>
            <tr style="background: #f8fafc;">
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: left;">策略名称</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">时间范围</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">总收益率</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">年化收益率</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">最大回撤</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">夏普比率</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">胜率</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">交易次数</th>
            </tr>
        </thead>
        <tbody>
    """
    
    for result in results:
        start_date = datetime.fromisoformat(result.start_date).strftime("%m-%d")
        end_date = datetime.fromisoformat(result.end_date).strftime("%m-%d")
        
        # 收益率颜色
        return_color = "#00ff88" if result.total_return > 0 else "#ff4444"
        
        # 夏普比率颜色
        sharpe_color = "#00ff88" if result.sharpe_ratio > 1 else "#ffaa00" if result.sharpe_ratio > 0 else "#ff4444"
        
        # 胜率颜色
        winrate_color = "#00ff88" if result.win_rate > 0.6 else "#ffaa00" if result.win_rate > 0.4 else "#ff4444"
        
        table_html += f"""
            <tr>
                <td style="padding: 8px; border: 1px solid #e5e7eb; font-weight: bold;">{result.strategy_name}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{start_date} ~ {end_date}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right; color: {return_color}; font-weight: bold;">{result.total_return:.2%}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right; color: {return_color};">{result.annualized_return:.2%}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right; color: #ff4444;">{result.max_drawdown:.2%}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right; color: {sharpe_color};">{result.sharpe_ratio:.2f}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right; color: {winrate_color};">{result.win_rate:.1%}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{result.total_trades}</td>
            </tr>
        """
    
    table_html += """
        </tbody>
    </table>
    """
    
    return table_html


def format_trading_statistics(stats: Dict[str, Any]) -> str:
    """格式化交易统计"""
    fill_rate = stats.get("fill_rate", 0)
    fill_color = "green" if fill_rate > 0.9 else "orange" if fill_rate > 0.7 else "red"
    
    html = f"""
    <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin: 10px 0;">
        <h4 style="margin-top: 0;">📊 订单统计</h4>
        <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 15px;">
            <div>
                <p><strong>总订单数:</strong> {stats.get('total_orders', 0)}</p>
                <p><strong>已成交:</strong> <span style="color: green">{stats.get('filled_orders', 0)}</span></p>
                <p><strong>已取消:</strong> <span style="color: orange">{stats.get('cancelled_orders', 0)}</span></p>
                <p><strong>失败:</strong> <span style="color: red">{stats.get('failed_orders', 0)}</span></p>
            </div>
            <div>
                <p><strong>成交率:</strong> <span style="color: {fill_color}">{fill_rate:.1%}</span></p>
                <p><strong>总交易量:</strong> ${stats.get('total_volume', 0):,.2f}</p>
                <p><strong>总手续费:</strong> ${stats.get('total_fees', 0):.2f}</p>
                <p><strong>平均执行时间:</strong> {stats.get('avg_execution_time', 0):.3f}s</p>
            </div>
            <div>
                <p><strong>活跃订单:</strong> {len(trading_manager.get_active_orders())}</p>
                <p><strong>历史订单:</strong> {len(trading_manager.get_order_history())}</p>
                <p><strong>最后更新:</strong> {datetime.now().strftime('%H:%M:%S')}</p>
                <p><strong>数据状态:</strong> <span style="color: green">🟢 正常</span></p>
            </div>
        </div>
    </div>
    """
    
    return html


def create_equity_curve_chart(backtest_result: BacktestResult) -> go.Figure:
    """创建权益曲线图"""
    if not backtest_result.equity_curve:
        fig = go.Figure()
        fig.add_annotation(text="暂无权益曲线数据", x=0.5, y=0.5, showarrow=False)
        return fig
    
    # 准备数据
    df = pd.DataFrame(backtest_result.equity_curve)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 创建子图
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('权益曲线', '价格走势'),
        vertical_spacing=0.1,
        row_heights=[0.7, 0.3]
    )
    
    # 权益曲线
    fig.add_trace(
        go.Scatter(
            x=df['timestamp'],
            y=df['total_value'],
            name='总资产价值',
            line=dict(color='blue', width=2)
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=df['timestamp'],
            y=df['balance'],
            name='现金余额',
            line=dict(color='green', width=1)
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=df['timestamp'],
            y=df['position_value'],
            name='持仓价值',
            line=dict(color='orange', width=1)
        ),
        row=1, col=1
    )
    
    # 价格走势
    fig.add_trace(
        go.Scatter(
            x=df['timestamp'],
            y=df['price'],
            name='价格',
            line=dict(color='purple', width=1)
        ),
        row=2, col=1
    )
    
    # 添加交易点
    if backtest_result.trades:
        trades_df = pd.DataFrame(backtest_result.trades)
        trades_df['timestamp'] = pd.to_datetime(trades_df['timestamp'])
        
        buy_trades = trades_df[trades_df['side'] == 'BUY']
        sell_trades = trades_df[trades_df['side'] == 'SELL']
        
        if not buy_trades.empty:
            fig.add_trace(
                go.Scatter(
                    x=buy_trades['timestamp'],
                    y=buy_trades['price'],
                    mode='markers',
                    marker=dict(color='green', size=8, symbol='triangle-up'),
                    name='买入点'
                ),
                row=2, col=1
            )
        
        if not sell_trades.empty:
            fig.add_trace(
                go.Scatter(
                    x=sell_trades['timestamp'],
                    y=sell_trades['price'],
                    mode='markers',
                    marker=dict(color='red', size=8, symbol='triangle-down'),
                    name='卖出点'
                ),
                row=2, col=1
            )
    
    # 更新布局
    fig.update_layout(
        title=f"{backtest_result.strategy_name} 回测结果",
        height=600,
        showlegend=True
    )
    
    fig.update_yaxes(title_text="价值 ($)", row=1, col=1)
    fig.update_yaxes(title_text="价格 ($)", row=2, col=1)
    fig.update_xaxes(title_text="时间", row=2, col=1)
    
    return fig


def refresh_orders_data() -> Tuple[str, str, str]:
    """刷新订单数据"""
    try:
        active_orders = trading_manager.get_active_orders()
        order_history = trading_manager.get_order_history(20)
        stats = trading_manager.get_trading_statistics()
        
        active_html = format_orders_table(active_orders, show_active=True)
        history_html = format_orders_table(order_history, show_active=False)
        stats_html = format_trading_statistics(stats)
        
        return active_html, history_html, stats_html
        
    except Exception as e:
        error_msg = f"❌ 订单数据刷新失败: {str(e)}"
        logger.error(error_msg)
        return error_msg, error_msg, error_msg


def create_manual_order(symbol: str, side: str, order_type: str, 
                       amount: float, price: Optional[float]) -> str:
    """创建手动订单"""
    try:
        if not symbol or not side or not order_type or amount <= 0:
            return "❌ 请填写完整的订单信息"
        
        if order_type == "LIMIT" and (not price or price <= 0):
            return "❌ 限价订单必须指定价格"
        
        order_id = trading_manager.create_order(
            symbol=symbol,
            side=side,
            order_type=order_type,
            amount=amount,
            price=price if order_type == "LIMIT" else None
        )
        
        # 模拟订单执行（实际应该调用交易所API）
        import random
        import time
        
        # 模拟执行延迟
        execution_time = random.uniform(0.1, 0.5)
        time.sleep(0.1)  # 简短延迟
        
        # 模拟执行结果
        if random.random() > 0.1:  # 90%成功率
            filled_price = price if price else random.uniform(45000, 55000)  # 模拟市价
            trading_manager.update_order_status(
                order_id=order_id,
                status="FILLED",
                filled_amount=amount,
                filled_price=filled_price,
                fees=amount * filled_price * 0.001,  # 0.1%手续费
                execution_time=execution_time
            )
            return f"✅ 订单已成交: {order_id[:8]} - {side} {amount} {symbol} @ ${filled_price:,.2f}"
        else:
            trading_manager.update_order_status(
                order_id=order_id,
                status="FAILED",
                error_message="模拟执行失败"
            )
            return f"❌ 订单执行失败: {order_id[:8]}"
        
    except Exception as e:
        error_msg = f"❌ 创建订单失败: {str(e)}"
        logger.error(error_msg)
        return error_msg


def cancel_order_by_id(order_id: str) -> str:
    """根据ID取消订单"""
    try:
        if not order_id:
            return "❌ 请输入订单ID"
        
        # 查找匹配的订单（支持部分ID匹配）
        active_orders = trading_manager.get_active_orders()
        matching_orders = [o for o in active_orders if o.order_id.startswith(order_id)]
        
        if not matching_orders:
            return f"❌ 未找到订单ID以 '{order_id}' 开头的活跃订单"
        
        if len(matching_orders) > 1:
            return f"❌ 找到多个匹配的订单，请输入更完整的订单ID"
        
        order = matching_orders[0]
        success = trading_manager.cancel_order(order.order_id)
        
        if success:
            return f"✅ 订单已取消: {order.order_id[:8]} - {order.side} {order.amount} {order.symbol}"
        else:
            return f"❌ 取消订单失败: {order.order_id[:8]}"
        
    except Exception as e:
        error_msg = f"❌ 取消订单失败: {str(e)}"
        logger.error(error_msg)
        return error_msg


async def run_strategy_backtest(strategy_name: str, symbol: str, 
                               start_date: str, end_date: str,
                               initial_balance: float) -> Tuple[str, str, go.Figure]:
    """运行策略回测"""
    try:
        if not all([strategy_name, symbol, start_date, end_date]):
            return "❌ 请填写完整的回测参数", "", go.Figure()
        
        if initial_balance <= 0:
            return "❌ 初始资金必须大于0", "", go.Figure()
        
        # 验证日期格式
        try:
            start_dt = datetime.fromisoformat(start_date)
            end_dt = datetime.fromisoformat(end_date)
            if start_dt >= end_dt:
                return "❌ 开始日期必须早于结束日期", "", go.Figure()
        except ValueError:
            return "❌ 日期格式错误，请使用 YYYY-MM-DD 格式", "", go.Figure()
        
        # 运行回测
        result = await trading_manager.run_backtest(
            strategy_name=strategy_name,
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            initial_balance=initial_balance
        )
        
        # 格式化结果
        status_msg = f"""✅ 回测完成: {strategy_name}
📊 总收益率: {result.total_return:.2%}
📈 年化收益率: {result.annualized_return:.2%}
📉 最大回撤: {result.max_drawdown:.2%}
⚡ 夏普比率: {result.sharpe_ratio:.2f}
🎯 胜率: {result.win_rate:.1%}
🔄 交易次数: {result.total_trades}
💰 最终资金: ${result.final_balance:,.2f}"""
        
        # 更新回测结果表格
        backtest_results = trading_manager.get_backtest_results(10)
        results_html = format_backtest_results_table(backtest_results)
        
        # 创建权益曲线图
        equity_chart = create_equity_curve_chart(result)
        
        return status_msg, results_html, equity_chart
        
    except Exception as e:
        error_msg = f"❌ 回测失败: {str(e)}"
        logger.error(error_msg)
        return error_msg, "", go.Figure()


def generate_report(start_date: str, end_date: str) -> str:
    """生成交易报告"""
    try:
        if not start_date or not end_date:
            return "❌ 请选择报告时间范围"
        
        report = trading_manager.generate_trading_report(start_date, end_date)
        
        if report.get("total_orders", 0) == 0:
            return f"📋 报告生成完成\n\n{report.get('message', '指定时间范围内无交易记录')}"
        
        summary = report["summary"]
        
        report_text = f"""📋 交易报告已生成
        
📅 报告期间: {report['period']}
📊 订单统计:
  • 总订单数: {summary['total_orders']}
  • 已成交: {summary['filled_orders']}
  • 买入订单: {summary['buy_orders']}
  • 卖出订单: {summary['sell_orders']}
  • 成交率: {summary['fill_rate']:.1%}

💰 交易统计:
  • 总交易量: ${summary['total_volume']:,.2f}
  • 总手续费: ${summary['total_fees']:,.2f}
  • 平均订单大小: ${summary['avg_order_size']:,.2f}

📈 交易对分布:"""
        
        for symbol, stats in report["symbol_breakdown"].items():
            report_text += f"""
  • {symbol}: {stats['orders']}笔订单, ${stats['volume']:,.2f}交易量"""
        
        report_text += f"\n\n✅ 详细报告已保存到 reports/ 目录"
        
        return report_text
        
    except Exception as e:
        error_msg = f"❌ 生成报告失败: {str(e)}"
        logger.error(error_msg)
        return error_msg


def export_orders(start_date: str, end_date: str) -> str:
    """导出订单数据"""
    try:
        if not start_date or not end_date:
            return "❌ 请选择导出时间范围"
        
        result = trading_manager.export_orders_to_csv(start_date, end_date)
        return result
        
    except Exception as e:
        error_msg = f"❌ 导出失败: {str(e)}"
        logger.error(error_msg)
        return error_msg


def create_trading_management_page():
    """创建交易管理页面"""
    
    with gr.Column():
        gr.HTML("""
        <div class="page-container">
            <h2>🎛️ 交易管理中心</h2>
            <p>管理交易订单、运行策略回测、生成交易报告。</p>
        </div>
        """)
        
        # 订单管理
        with gr.Row():
            with gr.Column():
                gr.HTML("<h3>📋 订单管理</h3>")
                
                # 手动下单
                with gr.Group():
                    gr.HTML("<h4>🎯 手动下单</h4>")
                    
                    with gr.Row():
                        order_symbol = gr.Dropdown(
                            choices=["BTCUSDT", "ETHUSDT", "BNBUSDT", "ADAUSDT", "XRPUSDT"],
                            value="BTCUSDT",
                            label="交易对"
                        )
                        order_side = gr.Radio(
                            choices=["BUY", "SELL"],
                            value="BUY",
                            label="方向"
                        )
                        order_type = gr.Radio(
                            choices=["MARKET", "LIMIT"],
                            value="MARKET",
                            label="订单类型"
                        )
                    
                    with gr.Row():
                        order_amount = gr.Number(
                            label="数量",
                            value=0.001,
                            minimum=0.000001,
                            step=0.000001
                        )
                        order_price = gr.Number(
                            label="价格 (限价单)",
                            value=50000,
                            minimum=0,
                            step=0.01
                        )
                    
                    create_order_btn = gr.Button("📤 提交订单", variant="primary")
                    order_status = gr.Textbox(
                        label="订单状态",
                        lines=2,
                        interactive=False
                    )
                
                # 订单取消
                with gr.Group():
                    gr.HTML("<h4>❌ 取消订单</h4>")
                    
                    with gr.Row():
                        cancel_order_id = gr.Textbox(
                            label="订单ID (支持部分匹配)",
                            placeholder="输入订单ID前几位..."
                        )
                        cancel_order_btn = gr.Button("❌ 取消订单", variant="stop")
                    
                    cancel_status = gr.Textbox(
                        label="取消状态",
                        lines=1,
                        interactive=False
                    )
        
        # 订单显示
        with gr.Row():
            with gr.Column():
                gr.HTML("<h3>📊 订单状态</h3>")
                
                refresh_orders_btn = gr.Button("🔄 刷新订单数据", variant="secondary")
                
                # 统计信息
                stats_display = gr.HTML(
                    value=format_trading_statistics(trading_manager.get_trading_statistics()),
                    label="订单统计"
                )
                
                # 活跃订单
                with gr.Group():
                    gr.HTML("<h4>⏳ 活跃订单</h4>")
                    active_orders_display = gr.HTML(
                        value=format_orders_table(trading_manager.get_active_orders(), show_active=True),
                        label="活跃订单"
                    )
                
                # 历史订单
                with gr.Group():
                    gr.HTML("<h4>📜 历史订单</h4>")
                    order_history_display = gr.HTML(
                        value=format_orders_table(trading_manager.get_order_history(20), show_active=False),
                        label="历史订单"
                    )
        
        # 策略回测
        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML("<h3>🧪 策略回测</h3>")
                
                with gr.Group():
                    gr.HTML("<h4>⚙️ 回测参数</h4>")
                    
                    backtest_strategy = gr.Dropdown(
                        choices=["trend_following", "mean_reversion"],
                        value="trend_following",
                        label="策略名称"
                    )
                    
                    backtest_symbol = gr.Dropdown(
                        choices=["BTCUSDT", "ETHUSDT", "BNBUSDT"],
                        value="BTCUSDT",
                        label="交易对"
                    )
                    
                    with gr.Row():
                        backtest_start = gr.Textbox(
                            label="开始日期",
                            value=(datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d"),
                            placeholder="YYYY-MM-DD"
                        )
                        backtest_end = gr.Textbox(
                            label="结束日期",
                            value=datetime.now().strftime("%Y-%m-%d"),
                            placeholder="YYYY-MM-DD"
                        )
                    
                    backtest_balance = gr.Number(
                        label="初始资金 ($)",
                        value=10000,
                        minimum=100,
                        step=100
                    )
                    
                    run_backtest_btn = gr.Button("🚀 开始回测", variant="primary")
                    backtest_status = gr.Textbox(
                        label="回测状态",
                        lines=8,
                        interactive=False
                    )
            
            with gr.Column(scale=2):
                # 回测结果图表
                equity_chart = gr.Plot(
                    label="权益曲线",
                    value=go.Figure()
                )
        
        # 回测结果
        with gr.Row():
            with gr.Column():
                gr.HTML("<h3>📈 回测结果</h3>")
                
                backtest_results_display = gr.HTML(
                    value=format_backtest_results_table(trading_manager.get_backtest_results(10)),
                    label="历史回测结果"
                )
        
        # 报告生成
        with gr.Row():
            with gr.Column():
                gr.HTML("<h3>📋 报告生成</h3>")
                
                with gr.Row():
                    with gr.Column():
                        gr.HTML("<h4>📊 交易报告</h4>")
                        
                        with gr.Row():
                            report_start = gr.Textbox(
                                label="开始日期",
                                value=(datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d"),
                                placeholder="YYYY-MM-DD"
                            )
                            report_end = gr.Textbox(
                                label="结束日期",
                                value=datetime.now().strftime("%Y-%m-%d"),
                                placeholder="YYYY-MM-DD"
                            )
                        
                        generate_report_btn = gr.Button("📋 生成报告", variant="primary")
                        
                        report_output = gr.Textbox(
                            label="报告内容",
                            lines=10,
                            interactive=False
                        )
                    
                    with gr.Column():
                        gr.HTML("<h4>📤 数据导出</h4>")
                        
                        with gr.Row():
                            export_start = gr.Textbox(
                                label="开始日期",
                                value=(datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d"),
                                placeholder="YYYY-MM-DD"
                            )
                            export_end = gr.Textbox(
                                label="结束日期",
                                value=datetime.now().strftime("%Y-%m-%d"),
                                placeholder="YYYY-MM-DD"
                            )
                        
                        export_orders_btn = gr.Button("📤 导出订单", variant="secondary")
                        
                        export_output = gr.Textbox(
                            label="导出状态",
                            lines=3,
                            interactive=False
                        )
        
        # 说明文档
        gr.HTML("""
        <div class="page-container" style="margin-top: 20px;">
            <h3>📋 使用说明</h3>
            
            <h4>📋 订单管理</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>手动下单</strong>: 支持市价单和限价单，实时提交到交易系统</li>
                <li><strong>订单取消</strong>: 输入订单ID前几位即可快速取消活跃订单</li>
                <li><strong>订单状态</strong>: 实时显示活跃订单和历史订单信息</li>
                <li><strong>订单统计</strong>: 显示成交率、交易量、手续费等关键指标</li>
            </ul>
            
            <h4>🧪 策略回测</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>趋势跟随策略</strong>: 基于价格趋势进行买卖决策</li>
                <li><strong>均值回归策略</strong>: 基于价格偏离均值进行反向操作</li>
                <li><strong>回测参数</strong>: 可自定义时间范围、初始资金等参数</li>
                <li><strong>结果分析</strong>: 显示收益率、夏普比率、最大回撤等指标</li>
                <li><strong>权益曲线</strong>: 可视化展示策略表现和交易点位</li>
            </ul>
            
            <h4>📋 报告生成</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>交易报告</strong>: 生成指定时间范围的详细交易分析</li>
                <li><strong>数据导出</strong>: 将订单数据导出为CSV格式便于分析</li>
                <li><strong>统计分析</strong>: 包含交易对分布、每日统计等信息</li>
                <li><strong>文件保存</strong>: 报告和数据文件自动保存到reports目录</li>
            </ul>
            
            <h4>⚠️ 风险提示</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>模拟环境</strong>: 当前为模拟交易环境，不涉及真实资金</li>
                <li><strong>策略风险</strong>: 回测结果不代表未来表现，请谨慎使用</li>
                <li><strong>市场风险</strong>: 加密货币市场波动较大，请控制风险</li>
                <li><strong>技术风险</strong>: 系统可能存在延迟或故障，请及时监控</li>
            </ul>
        </div>
        """)
        
        # 绑定事件
        create_order_btn.click(
            fn=create_manual_order,
            inputs=[order_symbol, order_side, order_type, order_amount, order_price],
            outputs=[order_status]
        )
        
        cancel_order_btn.click(
            fn=cancel_order_by_id,
            inputs=[cancel_order_id],
            outputs=[cancel_status]
        )
        
        refresh_orders_btn.click(
            fn=refresh_orders_data,
            outputs=[active_orders_display, order_history_display, stats_display]
        )
        
        run_backtest_btn.click(
            fn=run_strategy_backtest,
            inputs=[backtest_strategy, backtest_symbol, backtest_start, backtest_end, backtest_balance],
            outputs=[backtest_status, backtest_results_display, equity_chart]
        )
        
        generate_report_btn.click(
            fn=generate_report,
            inputs=[report_start, report_end],
            outputs=[report_output]
        )
        
        export_orders_btn.click(
            fn=export_orders,
            inputs=[export_start, export_end],
            outputs=[export_output]
        )