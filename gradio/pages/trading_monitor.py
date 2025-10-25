"""
Kronos Gradio - 交易监控页面
实现实时交易状态监控、风险指标监控、交易信号分析等功能
"""
import gradio as gr
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
import json
import asyncio
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from core.trading.monitor import trading_monitor, TradingSignal, RiskMetrics, TradeExecution
from utils.logger.logger import get_logger

logger = get_logger("pages.trading_monitor")


def format_trading_signals_table(signals: List[Dict[str, Any]]) -> str:
    """格式化交易信号表格"""
    if not signals:
        return "<p>暂无交易信号</p>"
    
    table_html = """
    <table style="width: 100%; border-collapse: collapse; margin: 10px 0;">
        <thead>
            <tr style="background: #f8fafc;">
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: left;">时间</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">交易对</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">信号</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">强度</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">置信度</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">策略</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: left;">原因</th>
            </tr>
        </thead>
        <tbody>
    """
    
    for signal in signals[:15]:  # 显示最近15条
        timestamp = datetime.fromisoformat(signal["timestamp"]).strftime("%H:%M:%S")
        signal_type = signal["signal_type"]
        
        # 信号类型颜色
        if signal_type == "BUY":
            signal_color = "#00ff88"
            signal_icon = "📈"
        elif signal_type == "SELL":
            signal_color = "#ff4444"
            signal_icon = "📉"
        else:
            signal_color = "#888888"
            signal_icon = "⏸️"
        
        strength = signal["strength"]
        confidence = signal["confidence"]
        
        # 强度和置信度的颜色
        strength_color = "#00ff88" if strength > 0.7 else "#ffaa00" if strength > 0.4 else "#ff4444"
        confidence_color = "#00ff88" if confidence > 0.8 else "#ffaa00" if confidence > 0.6 else "#ff4444"
        
        table_html += f"""
            <tr>
                <td style="padding: 8px; border: 1px solid #e5e7eb;">{timestamp}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{signal["symbol"]}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center; color: {signal_color}; font-weight: bold;">{signal_icon} {signal_type}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right; color: {strength_color};">{strength:.2f}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right; color: {confidence_color};">{confidence:.2%}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{signal["strategy"]}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; font-size: 12px;">{signal["reason"][:50]}...</td>
            </tr>
        """
    
    table_html += """
        </tbody>
    </table>
    """
    
    return table_html


def format_risk_metrics_table(metrics: List[Dict[str, Any]]) -> str:
    """格式化风险指标表格"""
    if not metrics:
        return "<p>暂无风险指标数据</p>"
    
    latest_metrics = metrics[0] if metrics else {}
    
    html = f"""
    <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin: 10px 0;">
        <h4 style="margin-top: 0;">⚠️ 实时风险指标</h4>
        <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 15px;">
            <div>
                <p><strong>投资组合价值:</strong> ${latest_metrics.get('portfolio_value', 0):,.2f}</p>
                <p><strong>当前回撤:</strong> <span style="color: {'red' if latest_metrics.get('current_drawdown', 0) > 0.1 else 'green'}">{latest_metrics.get('current_drawdown', 0):.2%}</span></p>
                <p><strong>最大回撤:</strong> <span style="color: {'red' if latest_metrics.get('max_drawdown', 0) > 0.2 else 'orange'}">{latest_metrics.get('max_drawdown', 0):.2%}</span></p>
            </div>
            <div>
                <p><strong>VaR (95%):</strong> <span style="color: {'red' if latest_metrics.get('var_95', 0) > 0.05 else 'green'}">{latest_metrics.get('var_95', 0):.2%}</span></p>
                <p><strong>夏普比率:</strong> <span style="color: {'green' if latest_metrics.get('sharpe_ratio', 0) > 1 else 'orange'}">{latest_metrics.get('sharpe_ratio', 0):.2f}</span></p>
                <p><strong>波动率:</strong> {latest_metrics.get('volatility', 0):.2%}</p>
            </div>
            <div>
                <p><strong>保证金比例:</strong> <span style="color: {'red' if latest_metrics.get('margin_ratio', 0) < 1.5 else 'green'}">{latest_metrics.get('margin_ratio', 0):.1f}</span></p>
                <p><strong>持仓集中度:</strong> <span style="color: {'red' if latest_metrics.get('position_concentration', 0) > 0.3 else 'green'}">{latest_metrics.get('position_concentration', 0):.2%}</span></p>
                <p><strong>更新时间:</strong> {datetime.fromisoformat(latest_metrics.get('timestamp', datetime.now().isoformat())).strftime('%H:%M:%S')}</p>
            </div>
        </div>
    </div>
    """
    
    return html


def format_trade_executions_table(executions: List[Dict[str, Any]]) -> str:
    """格式化交易执行表格"""
    if not executions:
        return "<p>暂无交易执行记录</p>"
    
    table_html = """
    <table style="width: 100%; border-collapse: collapse; margin: 10px 0;">
        <thead>
            <tr style="background: #f8fafc;">
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: left;">时间</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">交易ID</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">方向</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">数量</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">价格</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">状态</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">执行时间</th>
                <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">手续费</th>
            </tr>
        </thead>
        <tbody>
    """
    
    for execution in executions[:15]:  # 显示最近15条
        timestamp = datetime.fromisoformat(execution["timestamp"]).strftime("%H:%M:%S")
        trade_id = execution["trade_id"][:8]  # 显示前8位
        side = execution["side"]
        status = execution["status"]
        
        # 方向颜色
        side_color = "#00ff88" if side == "BUY" else "#ff4444"
        
        # 状态颜色
        if status == "FILLED":
            status_color = "#00ff88"
            status_icon = "✅"
        elif status == "PENDING":
            status_color = "#ffaa00"
            status_icon = "⏳"
        elif status == "CANCELLED":
            status_color = "#888888"
            status_icon = "❌"
        else:  # FAILED
            status_color = "#ff4444"
            status_icon = "🚫"
        
        execution_time = execution.get("execution_time", 0) or 0
        fees = execution.get("fees", 0) or 0
        
        table_html += f"""
            <tr>
                <td style="padding: 8px; border: 1px solid #e5e7eb;">{timestamp}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center; font-family: monospace;">{trade_id}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center; color: {side_color}; font-weight: bold;">{side}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">{execution['amount']:.6f}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">${execution['price']:,.2f}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center; color: {status_color};">{status_icon} {status}</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">{execution_time:.3f}s</td>
                <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: right;">${fees:.2f}</td>
            </tr>
        """
    
    table_html += """
        </tbody>
    </table>
    """
    
    return table_html


def format_trading_statistics(stats: Dict[str, Any]) -> str:
    """格式化交易统计信息"""
    success_rate = stats.get("success_rate", 0)
    success_color = "green" if success_rate > 0.7 else "orange" if success_rate > 0.5 else "red"
    
    html = f"""
    <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin: 10px 0;">
        <h4 style="margin-top: 0;">📊 交易统计</h4>
        <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 15px;">
            <div>
                <p><strong>总交易数:</strong> {stats.get('total_trades', 0)}</p>
                <p><strong>成功交易:</strong> <span style="color: green">{stats.get('successful_trades', 0)}</span></p>
                <p><strong>失败交易:</strong> <span style="color: red">{stats.get('failed_trades', 0)}</span></p>
            </div>
            <div>
                <p><strong>成功率:</strong> <span style="color: {success_color}">{success_rate:.1%}</span></p>
                <p><strong>平均执行时间:</strong> {stats.get('avg_execution_time', 0):.3f}s</p>
                <p><strong>总手续费:</strong> ${stats.get('total_fees', 0):.2f}</p>
            </div>
            <div>
                <p><strong>监控状态:</strong> <span style="color: {'green' if trading_monitor.is_monitoring else 'red'}">{'🟢 运行中' if trading_monitor.is_monitoring else '🔴 已停止'}</span></p>
                <p><strong>最后更新:</strong> {trading_monitor.last_update.strftime('%H:%M:%S') if trading_monitor.last_update else 'N/A'}</p>
                <p><strong>数据点数:</strong> {len(trading_monitor.trading_signals)}</p>
            </div>
        </div>
    </div>
    """
    
    return html


def format_signal_analysis(analysis: Dict[str, Any]) -> str:
    """格式化信号分析"""
    total_signals = analysis.get("total_signals", 0)
    
    html = f"""
    <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin: 10px 0;">
        <h4 style="margin-top: 0;">🎯 信号分析</h4>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px;">
            <div>
                <p><strong>总信号数:</strong> {total_signals}</p>
                <p><strong>买入信号:</strong> <span style="color: #00ff88">{analysis.get('buy_signals', 0)} ({analysis.get('buy_signals', 0)/total_signals*100 if total_signals > 0 else 0:.1f}%)</span></p>
                <p><strong>卖出信号:</strong> <span style="color: #ff4444">{analysis.get('sell_signals', 0)} ({analysis.get('sell_signals', 0)/total_signals*100 if total_signals > 0 else 0:.1f}%)</span></p>
                <p><strong>持有信号:</strong> <span style="color: #888888">{analysis.get('hold_signals', 0)} ({analysis.get('hold_signals', 0)/total_signals*100 if total_signals > 0 else 0:.1f}%)</span></p>
            </div>
            <div>
                <p><strong>平均置信度:</strong> {analysis.get('avg_confidence', 0):.2%}</p>
                <p><strong>平均强度:</strong> {analysis.get('avg_strength', 0):.2f}</p>
                <p><strong>信号质量:</strong> <span style="color: {'green' if analysis.get('avg_confidence', 0) > 0.7 else 'orange' if analysis.get('avg_confidence', 0) > 0.5 else 'red'}">{'优秀' if analysis.get('avg_confidence', 0) > 0.7 else '良好' if analysis.get('avg_confidence', 0) > 0.5 else '一般'}</span></p>
                <p><strong>活跃度:</strong> <span style="color: {'green' if total_signals > 50 else 'orange' if total_signals > 20 else 'red'}">{'高' if total_signals > 50 else '中' if total_signals > 20 else '低'}</span></p>
            </div>
        </div>
    </div>
    """
    
    return html


def create_risk_chart(risk_metrics: List[Dict[str, Any]]) -> go.Figure:
    """创建风险指标图表"""
    if not risk_metrics:
        fig = go.Figure()
        fig.add_annotation(text="暂无风险数据", x=0.5, y=0.5, showarrow=False)
        return fig
    
    # 准备数据
    df = pd.DataFrame(risk_metrics)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')
    
    # 创建子图
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('投资组合价值', '回撤分析', '风险指标', '保证金状态'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # 投资组合价值
    fig.add_trace(
        go.Scatter(x=df['timestamp'], y=df['portfolio_value'], 
                  name='投资组合价值', line=dict(color='blue')),
        row=1, col=1
    )
    
    # 回撤分析
    fig.add_trace(
        go.Scatter(x=df['timestamp'], y=df['current_drawdown']*100, 
                  name='当前回撤', line=dict(color='red')),
        row=1, col=2
    )
    fig.add_trace(
        go.Scatter(x=df['timestamp'], y=df['max_drawdown']*100, 
                  name='最大回撤', line=dict(color='darkred')),
        row=1, col=2
    )
    
    # 风险指标
    fig.add_trace(
        go.Scatter(x=df['timestamp'], y=df['var_95']*100, 
                  name='VaR 95%', line=dict(color='orange')),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=df['timestamp'], y=df['volatility']*100, 
                  name='波动率', line=dict(color='purple')),
        row=2, col=1
    )
    
    # 保证金状态
    fig.add_trace(
        go.Scatter(x=df['timestamp'], y=df['margin_ratio'], 
                  name='保证金比例', line=dict(color='green')),
        row=2, col=2
    )
    
    # 更新布局
    fig.update_layout(
        height=600,
        title_text="实时风险监控仪表板",
        showlegend=True
    )
    
    # 更新y轴标签
    fig.update_yaxes(title_text="价值 ($)", row=1, col=1)
    fig.update_yaxes(title_text="回撤 (%)", row=1, col=2)
    fig.update_yaxes(title_text="风险指标 (%)", row=2, col=1)
    fig.update_yaxes(title_text="比例", row=2, col=2)
    
    return fig


def create_signal_chart(signals: List[Dict[str, Any]]) -> go.Figure:
    """创建交易信号图表"""
    if not signals:
        fig = go.Figure()
        fig.add_annotation(text="暂无信号数据", x=0.5, y=0.5, showarrow=False)
        return fig
    
    # 准备数据
    df = pd.DataFrame(signals)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')
    
    # 创建散点图
    fig = go.Figure()
    
    # 按信号类型分组
    for signal_type in ['BUY', 'SELL', 'HOLD']:
        signal_data = df[df['signal_type'] == signal_type]
        if not signal_data.empty:
            color = '#00ff88' if signal_type == 'BUY' else '#ff4444' if signal_type == 'SELL' else '#888888'
            symbol = 'triangle-up' if signal_type == 'BUY' else 'triangle-down' if signal_type == 'SELL' else 'circle'
            
            fig.add_trace(go.Scatter(
                x=signal_data['timestamp'],
                y=signal_data['price'],
                mode='markers',
                marker=dict(
                    color=color,
                    size=signal_data['strength'] * 20 + 5,  # 根据强度调整大小
                    symbol=symbol,
                    opacity=signal_data['confidence']  # 根据置信度调整透明度
                ),
                name=f'{signal_type} 信号',
                text=signal_data['reason'],
                hovertemplate='<b>%{fullData.name}</b><br>' +
                             '时间: %{x}<br>' +
                             '价格: $%{y:.2f}<br>' +
                             '强度: %{marker.size}<br>' +
                             '置信度: %{marker.opacity:.2%}<br>' +
                             '原因: %{text}<extra></extra>'
            ))
    
    # 更新布局
    fig.update_layout(
        title="交易信号分布图",
        xaxis_title="时间",
        yaxis_title="价格 ($)",
        height=400,
        showlegend=True
    )
    
    return fig


def refresh_monitoring_data() -> Tuple[str, str, str, str, str, go.Figure, go.Figure]:
    """刷新监控数据"""
    try:
        # 获取最新数据
        signals = trading_monitor.get_recent_signals(20)
        risk_metrics = trading_monitor.get_recent_risk_metrics(20)
        executions = trading_monitor.get_recent_executions(20)
        stats = trading_monitor.get_trading_statistics()
        analysis = trading_monitor.get_signal_analysis()
        
        # 格式化显示
        signals_html = format_trading_signals_table(signals)
        risk_html = format_risk_metrics_table(risk_metrics)
        executions_html = format_trade_executions_table(executions)
        stats_html = format_trading_statistics(stats)
        analysis_html = format_signal_analysis(analysis)
        
        # 创建图表
        risk_chart = create_risk_chart(risk_metrics)
        signal_chart = create_signal_chart(signals)
        
        return signals_html, risk_html, executions_html, stats_html, analysis_html, risk_chart, signal_chart
        
    except Exception as e:
        error_msg = f"❌ 数据刷新失败: {str(e)}"
        logger.error(error_msg)
        empty_chart = go.Figure()
        return error_msg, error_msg, error_msg, error_msg, error_msg, empty_chart, empty_chart


def start_monitoring() -> str:
    """开始监控"""
    try:
        trading_monitor.start_monitoring()
        return "✅ 交易监控已启动"
    except Exception as e:
        error_msg = f"❌ 启动监控失败: {str(e)}"
        logger.error(error_msg)
        return error_msg


def stop_monitoring() -> str:
    """停止监控"""
    try:
        trading_monitor.stop_monitoring()
        return "✅ 交易监控已停止"
    except Exception as e:
        error_msg = f"❌ 停止监控失败: {str(e)}"
        logger.error(error_msg)
        return error_msg


def save_monitoring_data() -> str:
    """保存监控数据"""
    try:
        trading_monitor.save_monitoring_data()
        return "✅ 监控数据已保存"
    except Exception as e:
        error_msg = f"❌ 保存数据失败: {str(e)}"
        logger.error(error_msg)
        return error_msg


def create_trading_monitor_page():
    """创建交易监控页面"""
    
    with gr.Column():
        gr.HTML("""
        <div class="page-container">
            <h2>📊 交易监控中心</h2>
            <p>实时监控交易状态、风险指标、交易信号和执行情况。</p>
        </div>
        """)
        
        # 控制面板
        with gr.Row():
            with gr.Column(scale=1):
                gr.HTML("<h3>🎮 监控控制</h3>")
                
                with gr.Row():
                    start_btn = gr.Button("🟢 启动监控", variant="primary")
                    stop_btn = gr.Button("🔴 停止监控", variant="stop")
                    refresh_btn = gr.Button("🔄 刷新数据", variant="secondary")
                    save_btn = gr.Button("💾 保存数据", variant="secondary")
                
                control_status = gr.Textbox(
                    label="控制状态",
                    lines=2,
                    interactive=False,
                    placeholder="点击按钮执行操作..."
                )
            
            with gr.Column(scale=2):
                # 交易统计和信号分析
                stats_display = gr.HTML(
                    value=format_trading_statistics(trading_monitor.get_trading_statistics()),
                    label="交易统计"
                )
                
                analysis_display = gr.HTML(
                    value=format_signal_analysis(trading_monitor.get_signal_analysis()),
                    label="信号分析"
                )
        
        # 风险监控
        with gr.Row():
            with gr.Column():
                gr.HTML("<h3>⚠️ 风险监控</h3>")
                
                risk_display = gr.HTML(
                    value=format_risk_metrics_table(trading_monitor.get_recent_risk_metrics(1)),
                    label="实时风险指标"
                )
                
                risk_chart = gr.Plot(
                    value=create_risk_chart(trading_monitor.get_recent_risk_metrics(20)),
                    label="风险指标图表"
                )
        
        # 交易信号监控
        with gr.Row():
            with gr.Column(scale=2):
                gr.HTML("<h3>🎯 交易信号</h3>")
                
                signals_display = gr.HTML(
                    value=format_trading_signals_table(trading_monitor.get_recent_signals(15)),
                    label="最近交易信号"
                )
            
            with gr.Column(scale=1):
                signal_chart = gr.Plot(
                    value=create_signal_chart(trading_monitor.get_recent_signals(50)),
                    label="信号分布图"
                )
        
        # 交易执行监控
        with gr.Row():
            with gr.Column():
                gr.HTML("<h3>⚡ 交易执行</h3>")
                
                executions_display = gr.HTML(
                    value=format_trade_executions_table(trading_monitor.get_recent_executions(15)),
                    label="最近交易执行"
                )
        
        # 说明文档
        gr.HTML("""
        <div class="page-container" style="margin-top: 20px;">
            <h3>📋 监控说明</h3>
            
            <h4>🎮 监控控制</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>启动监控</strong>: 开始实时收集和分析交易数据</li>
                <li><strong>停止监控</strong>: 停止数据收集，保留已有数据</li>
                <li><strong>刷新数据</strong>: 手动更新所有监控面板的数据</li>
                <li><strong>保存数据</strong>: 将监控数据保存到文件系统</li>
            </ul>
            
            <h4>⚠️ 风险监控</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>投资组合价值</strong>: 实时跟踪总资产价值变化</li>
                <li><strong>回撤分析</strong>: 监控当前和最大回撤水平</li>
                <li><strong>VaR指标</strong>: 95%置信度下的风险价值</li>
                <li><strong>保证金比例</strong>: 监控杠杆交易的保证金安全</li>
                <li><strong>持仓集中度</strong>: 防止过度集中投资风险</li>
            </ul>
            
            <h4>🎯 交易信号</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>信号类型</strong>: BUY(买入)、SELL(卖出)、HOLD(持有)</li>
                <li><strong>信号强度</strong>: 0-1范围，表示信号的强弱程度</li>
                <li><strong>置信度</strong>: 预测模型对信号的确信程度</li>
                <li><strong>策略来源</strong>: 趋势跟随或均值回归策略</li>
            </ul>
            
            <h4>⚡ 交易执行</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>执行状态</strong>: PENDING(待执行)、FILLED(已成交)、CANCELLED(已取消)、FAILED(失败)</li>
                <li><strong>执行时间</strong>: 从下单到成交的时间延迟</li>
                <li><strong>滑点分析</strong>: 实际成交价格与预期价格的差异</li>
                <li><strong>手续费统计</strong>: 累计交易成本分析</li>
            </ul>
            
            <h4>🔔 风险警报</h4>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>回撤警报</strong>: 当前回撤超过20%时触发</li>
                <li><strong>保证金警报</strong>: 保证金比例低于150%时触发</li>
                <li><strong>集中度警报</strong>: 单一持仓超过30%时触发</li>
                <li><strong>VaR警报</strong>: 风险价值超过5%时触发</li>
            </ul>
        </div>
        """)
        
        # 绑定事件
        start_btn.click(
            fn=start_monitoring,
            outputs=[control_status]
        )
        
        stop_btn.click(
            fn=stop_monitoring,
            outputs=[control_status]
        )
        
        save_btn.click(
            fn=save_monitoring_data,
            outputs=[control_status]
        )
        
        refresh_btn.click(
            fn=refresh_monitoring_data,
            outputs=[
                signals_display, risk_display, executions_display,
                stats_display, analysis_display, risk_chart, signal_chart
            ]
        )