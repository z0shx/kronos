"""
Kronos Gradio - 图表生成核心模块
基于 main.py 中的 step_3_generate_charts 函数实现
"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
import json
import asyncio
import base64
import io
from config.settings import app_settings
from utils.logger.logger import get_logger

logger = get_logger("core.chart_generation")


class KronosChartGenerator:
    """Kronos 图表生成器 - 基于 main.py step_3_generate_charts 实现"""
    
    def __init__(self):
        self.default_colors = {
            'bullish': '#26a69a',
            'bearish': '#ef5350',
            'volume': '#1f77b4',
            'ma': '#ff7f0e',
            'prediction': '#d62728',
            'background': '#ffffff',
            'historical_bullish': '#26A69A',
            'historical_bearish': '#EF5350',
            'prediction_bullish': '#66BB6A',
            'prediction_bearish': '#FF7043'
        }
        
        # 图表配置模板
        self.chart_templates = {
            'default': {
                'template': 'plotly_white',
                'height': 600,
                'width': 1200
            },
            'dark': {
                'template': 'plotly_dark',
                'height': 600,
                'width': 1200
            },
            'minimal': {
                'template': 'simple_white',
                'height': 500,
                'width': 1000
            }
        }
    
    def _calculate_time_interval(self, timeframe: str) -> timedelta:
        """计算时间间隔 - 参考 main.py 实现"""
        timeframe_map = {
            '1m': timedelta(minutes=1),
            '3m': timedelta(minutes=3),
            '5m': timedelta(minutes=5),
            '15m': timedelta(minutes=15),
            '30m': timedelta(minutes=30),
            '1H': timedelta(hours=1),
            '2H': timedelta(hours=2),
            '4H': timedelta(hours=4),
            '6H': timedelta(hours=6),
            '12H': timedelta(hours=12),
            '1D': timedelta(days=1)
        }
        return timeframe_map.get(timeframe, timedelta(minutes=1))
    
    def load_data_file(self, data_file: str) -> Tuple[bool, str, Optional[pd.DataFrame]]:
        """加载数据文件"""
        try:
            file_path = app_settings.data_dir / data_file
            if not file_path.exists():
                return False, f"数据文件不存在: {data_file}", None
            
            df = pd.read_csv(file_path)
            # 兼容不同的时间戳列名
            if 'timestamps' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamps'])
            elif 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            else:
                return False, "数据文件缺少时间戳列", None
            
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            logger.warning(f"Data file loaded: {data_file}, {len(df)} records")
            return True, f"✅ 数据文件加载成功: {len(df)} 条记录", df
            
        except Exception as e:
            error_msg = f"数据文件加载失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, None
    
    def load_prediction_file(self, pred_file: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """加载预测文件"""
        try:
            file_path = app_settings.prediction_dir / pred_file
            if not file_path.exists():
                return False, f"预测文件不存在: {pred_file}", None
            
            with open(file_path, 'r', encoding='utf-8') as f:
                pred_data = json.load(f)
            
            predictions = pred_data.get('predictions', [])
            logger.warning(f"Prediction file loaded: {pred_file}, {len(predictions)} predictions")
            return True, f"✅ 预测文件加载成功: {len(predictions)} 个预测", pred_data
            
        except Exception as e:
            error_msg = f"预测文件加载失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, None
    
    def create_prediction_chart_main_style(
        self,
        historical_df: pd.DataFrame,
        pred_data: Dict[str, Any],
        lookback_window: int = 512,
        title: str = None
    ) -> go.Figure:
        """创建预测图表 - 基于 main.py _create_prediction_chart 实现"""
        try:
            predictions = pred_data.get('predictions', [])
            metadata = pred_data.get('metadata', {})
            
            if not predictions:
                return go.Figure()
            
            # 转换预测数据为 DataFrame
            pred_df = pd.DataFrame(predictions)
            
            # 生成预测时间戳
            timeframe = metadata.get('timeframe', '1m')
            time_interval = self._calculate_time_interval(timeframe)
            
            # 使用最后的历史数据点作为起始点
            if len(historical_df) >= lookback_window:
                last_historical_timestamp = historical_df['timestamp'].iloc[-1]
                pred_timestamps = pd.date_range(
                    start=last_historical_timestamp + time_interval,
                    periods=len(pred_df),
                    freq=time_interval
                )
            else:
                logger.warning("⚠️  历史数据不足，使用默认时间戳")
                pred_timestamps = pd.date_range(
                    start=datetime.now(),
                    periods=len(pred_df),
                    freq=time_interval
                )
            
            # 获取用于显示的历史数据（最后 lookback_window 个点）
            display_historical = historical_df.tail(lookback_window).copy()
            
            # 创建图表
            fig = go.Figure()
            
            # 添加历史数据（蜡烛图）
            fig.add_trace(go.Candlestick(
                x=display_historical['timestamp'],
                open=display_historical['open'],
                high=display_historical['high'],
                low=display_historical['low'],
                close=display_historical['close'],
                name=f'历史数据 ({len(display_historical)} 个点)',
                increasing_line_color=self.default_colors['historical_bullish'],
                decreasing_line_color=self.default_colors['historical_bearish']
            ))
            
            # 添加预测数据（蜡烛图）
            fig.add_trace(go.Candlestick(
                x=pred_timestamps,
                open=pred_df['open'],
                high=pred_df['high'],
                low=pred_df['low'],
                close=pred_df['close'],
                name=f'预测数据 ({len(pred_df)} 个点)',
                increasing_line_color=self.default_colors['prediction_bullish'],
                decreasing_line_color=self.default_colors['prediction_bearish']
            ))
            
            # 获取元数据信息
            symbol = metadata.get('symbol', 'Unknown')
            timeframe = metadata.get('timeframe', '1m')
            model_type = metadata.get('model_type', 'Kronos')
            timestamp = metadata.get('timestamp', 'Unknown')
            
            # 设置标题
            if not title:
                title = f'{model_type} 金融预测结果 - {symbol} ({timeframe}) - {timestamp}'
            
            # 更新布局
            fig.update_layout(
                title=title,
                xaxis_title='时间',
                yaxis_title='价格',
                template='plotly_white',
                height=600,
                width=1200,
                showlegend=True,
                xaxis=dict(
                    rangeslider_visible=False,
                    type='date'
                )
            )
            
            # 添加注释
            fig.add_annotation(
                text=f"模型: {model_type}<br>交易对: {symbol}<br>时间框架: {timeframe}<br>历史窗口: {lookback_window}<br>预测长度: {len(pred_df)}",
                xref="paper", yref="paper",
                x=0.02, y=0.98,
                xanchor="left", yanchor="top",
                showarrow=False,
                font=dict(size=10),
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="rgba(0,0,0,0.2)",
                borderwidth=1
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Failed to create prediction chart: {e}")
            return go.Figure()

    def save_chart_to_file(
        self,
        fig: go.Figure,
        filename: str,
        format: str = "html",
        width: int = 1200,
        height: int = 600,
        scale: int = 2
    ) -> Tuple[bool, str]:
        """保存图表到文件 - 支持多种格式"""
        try:
            # 确保图表目录存在
            charts_dir = app_settings.data_dir.parent / "data" / "charts"
            charts_dir.mkdir(parents=True, exist_ok=True)
            
            file_path = charts_dir / filename
            
            if format.lower() == "html":
                fig.write_html(str(file_path))
            elif format.lower() in ["jpg", "jpeg"]:
                fig.write_image(
                    str(file_path),
                    format="jpeg",
                    width=width,
                    height=height,
                    scale=scale
                )
            elif format.lower() == "png":
                fig.write_image(
                    str(file_path),
                    format="png",
                    width=width,
                    height=height,
                    scale=scale
                )
            elif format.lower() == "pdf":
                fig.write_image(
                    str(file_path),
                    format="pdf",
                    width=width,
                    height=height,
                    scale=scale
                )
            else:
                return False, f"不支持的格式: {format}"
            
            return True, f"✅ 图表已保存: {file_path}"
            
        except Exception as e:
            error_msg = f"图表保存失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg

    def create_candlestick_chart(
        self,
        df: pd.DataFrame,
        title: str = "K线图",
        height: int = 600,
        style: str = "default"
    ) -> go.Figure:
        """创建K线图"""
        try:
            fig = go.Figure(data=go.Candlestick(
                x=df['timestamp'],
                open=df['open'],
                high=df['high'],
                low=df['low'],
                close=df['close'],
                increasing_line_color=self.default_colors['bullish'],
                decreasing_line_color=self.default_colors['bearish'],
                name="K线"
            ))
            
            template_config = self.chart_templates.get(style, self.chart_templates['default'])
            
            fig.update_layout(
                title=title,
                xaxis_title="时间",
                yaxis_title="价格",
                height=height,
                xaxis_rangeslider_visible=False,
                template=template_config['template']
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Failed to create candlestick chart: {e}")
            return go.Figure()

    def create_line_chart(
        self,
        df: pd.DataFrame,
        column: str = 'close',
        title: str = "价格走势",
        height: int = 400
    ) -> go.Figure:
        """创建线图"""
        try:
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=df['timestamp'],
                y=df[column],
                mode='lines',
                name=column.upper(),
                line=dict(color=self.default_colors['ma'])
            ))
            
            fig.update_layout(
                title=title,
                xaxis_title="时间",
                yaxis_title="价格",
                height=height,
                template="plotly_white"
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Failed to create line chart: {e}")
            return go.Figure()
    
    def create_volume_chart(
        self,
        df: pd.DataFrame,
        title: str = "成交量",
        height: int = 300
    ) -> go.Figure:
        """创建成交量图"""
        try:
            # 计算颜色（基于价格变化）
            colors = []
            for i in range(len(df)):
                if i == 0:
                    colors.append(self.default_colors['volume'])
                else:
                    if df.iloc[i]['close'] >= df.iloc[i-1]['close']:
                        colors.append(self.default_colors['bullish'])
                    else:
                        colors.append(self.default_colors['bearish'])
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                x=df['timestamp'],
                y=df['volume'],
                name="成交量",
                marker_color=colors
            ))
            
            fig.update_layout(
                title=title,
                xaxis_title="时间",
                yaxis_title="成交量",
                height=height,
                template="plotly_white"
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Failed to create volume chart: {e}")
            return go.Figure()
    
    def create_prediction_comparison_chart(
        self,
        df: pd.DataFrame,
        predictions: List[Dict[str, Any]],
        title: str = "预测对比",
        height: int = 600
    ) -> go.Figure:
        """创建预测对比图"""
        try:
            fig = go.Figure()
            
            # 添加历史价格
            fig.add_trace(go.Scatter(
                x=df['timestamp'],
                y=df['close'],
                mode='lines',
                name="历史价格",
                line=dict(color=self.default_colors['ma'])
            ))
            
            # 添加预测价格
            if predictions:
                pred_timestamps = [pd.to_datetime(p['timestamp']) for p in predictions]
                pred_prices = [p['predicted_price'] for p in predictions]
                
                fig.add_trace(go.Scatter(
                    x=pred_timestamps,
                    y=pred_prices,
                    mode='lines+markers',
                    name="预测价格",
                    line=dict(color=self.default_colors['prediction'], dash='dash'),
                    marker=dict(size=6)
                ))
                
                # 添加置信区间
                confidences = [p['confidence'] for p in predictions]
                upper_bound = [p + (1 - c) * p * 0.02 for p, c in zip(pred_prices, confidences)]
                lower_bound = [p - (1 - c) * p * 0.02 for p, c in zip(pred_prices, confidences)]
                
                fig.add_trace(go.Scatter(
                    x=pred_timestamps + pred_timestamps[::-1],
                    y=upper_bound + lower_bound[::-1],
                    fill='toself',
                    fillcolor='rgba(214, 39, 40, 0.2)',
                    line=dict(color='rgba(255,255,255,0)'),
                    name="置信区间",
                    showlegend=True
                ))
            
            fig.update_layout(
                title=title,
                xaxis_title="时间",
                yaxis_title="价格",
                height=height,
                template="plotly_white"
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Failed to create prediction comparison chart: {e}")
            return go.Figure()
    
    def create_technical_indicators_chart(
        self,
        df: pd.DataFrame,
        title: str = "技术指标",
        height: int = 800
    ) -> go.Figure:
        """创建技术指标图"""
        try:
            # 计算技术指标
            df_calc = df.copy()
            
            # 移动平均线
            df_calc['MA5'] = df_calc['close'].rolling(window=5).mean()
            df_calc['MA20'] = df_calc['close'].rolling(window=20).mean()
            
            # RSI
            delta = df_calc['close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df_calc['RSI'] = 100 - (100 / (1 + rs))
            
            # MACD
            exp1 = df_calc['close'].ewm(span=12).mean()
            exp2 = df_calc['close'].ewm(span=26).mean()
            df_calc['MACD'] = exp1 - exp2
            df_calc['MACD_signal'] = df_calc['MACD'].ewm(span=9).mean()
            df_calc['MACD_hist'] = df_calc['MACD'] - df_calc['MACD_signal']
            
            # 创建子图
            fig = make_subplots(
                rows=3, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                subplot_titles=('价格与移动平均线', 'RSI', 'MACD'),
                row_heights=[0.5, 0.25, 0.25]
            )
            
            # 价格和移动平均线
            fig.add_trace(go.Scatter(
                x=df_calc['timestamp'], y=df_calc['close'],
                mode='lines', name='收盘价',
                line=dict(color='black')
            ), row=1, col=1)
            
            fig.add_trace(go.Scatter(
                x=df_calc['timestamp'], y=df_calc['MA5'],
                mode='lines', name='MA5',
                line=dict(color='blue')
            ), row=1, col=1)
            
            fig.add_trace(go.Scatter(
                x=df_calc['timestamp'], y=df_calc['MA20'],
                mode='lines', name='MA20',
                line=dict(color='red')
            ), row=1, col=1)
            
            # RSI
            fig.add_trace(go.Scatter(
                x=df_calc['timestamp'], y=df_calc['RSI'],
                mode='lines', name='RSI',
                line=dict(color='purple')
            ), row=2, col=1)
            
            # 添加RSI超买超卖线
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
            
            # MACD
            fig.add_trace(go.Scatter(
                x=df_calc['timestamp'], y=df_calc['MACD'],
                mode='lines', name='MACD',
                line=dict(color='blue')
            ), row=3, col=1)
            
            fig.add_trace(go.Scatter(
                x=df_calc['timestamp'], y=df_calc['MACD_signal'],
                mode='lines', name='Signal',
                line=dict(color='red')
            ), row=3, col=1)
            
            fig.add_trace(go.Bar(
                x=df_calc['timestamp'], y=df_calc['MACD_hist'],
                name='Histogram',
                marker_color='gray'
            ), row=3, col=1)
            
            fig.update_layout(
                title=title,
                height=height,
                template="plotly_white",
                showlegend=True
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Failed to create technical indicators chart: {e}")
            return go.Figure()
    
    def create_performance_analysis_chart(
        self,
        df: pd.DataFrame,
        title: str = "性能分析",
        height: int = 600
    ) -> go.Figure:
        """创建性能分析图"""
        try:
            # 计算收益率
            df_calc = df.copy()
            df_calc['returns'] = df_calc['close'].pct_change()
            df_calc['cumulative_returns'] = (1 + df_calc['returns']).cumprod() - 1
            
            # 创建子图
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('累积收益率', '价格分布', '收益率分布', '波动率'),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            # 累积收益率
            fig.add_trace(go.Scatter(
                x=df_calc['timestamp'],
                y=df_calc['cumulative_returns'] * 100,
                mode='lines',
                name='累积收益率(%)',
                line=dict(color='green')
            ), row=1, col=1)
            
            # 价格分布
            fig.add_trace(go.Histogram(
                x=df_calc['close'],
                name='价格分布',
                nbinsx=30,
                marker_color='blue',
                opacity=0.7
            ), row=1, col=2)
            
            # 收益率分布
            fig.add_trace(go.Histogram(
                x=df_calc['returns'].dropna() * 100,
                name='收益率分布(%)',
                nbinsx=30,
                marker_color='orange',
                opacity=0.7
            ), row=2, col=1)
            
            # 波动率（滚动标准差）
            rolling_vol = df_calc['returns'].rolling(window=20).std() * np.sqrt(1440) * 100  # 年化波动率
            fig.add_trace(go.Scatter(
                x=df_calc['timestamp'],
                y=rolling_vol,
                mode='lines',
                name='波动率(%)',
                line=dict(color='red')
            ), row=2, col=2)
            
            fig.update_layout(
                title=title,
                height=height,
                template="plotly_white",
                showlegend=True
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Failed to create performance analysis chart: {e}")
            return go.Figure()
    
    def create_prediction_accuracy_chart(
        self,
        predictions: List[Dict[str, Any]],
        title: str = "预测准确性分析",
        height: int = 400
    ) -> go.Figure:
        """创建预测准确性图"""
        try:
            if not predictions:
                return go.Figure()
            
            # 提取数据
            steps = [p['step'] for p in predictions]
            confidences = [p['confidence'] for p in predictions]
            prices = [p['predicted_price'] for p in predictions]
            
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=('预测置信度', '预测价格趋势')
            )
            
            # 置信度图
            fig.add_trace(go.Bar(
                x=steps,
                y=confidences,
                name='置信度',
                marker_color='lightblue'
            ), row=1, col=1)
            
            # 预测价格趋势
            fig.add_trace(go.Scatter(
                x=steps,
                y=prices,
                mode='lines+markers',
                name='预测价格',
                line=dict(color='red'),
                marker=dict(size=8)
            ), row=1, col=2)
            
            fig.update_layout(
                title=title,
                height=height,
                template="plotly_white"
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"Failed to create prediction accuracy chart: {e}")
            return go.Figure()
    
    def get_available_data_files(self) -> List[str]:
        """获取可用的数据文件"""
        try:
            if not app_settings.data_dir.exists():
                return []
            
            data_files = []
            for file_path in app_settings.data_dir.glob("raw/*_*.csv"):
                data_files.append(file_path.name)
            
            return sorted(data_files)
        except Exception as e:
            logger.error(f"Failed to get available data files: {e}")
            return []
    
    def get_available_prediction_files(self) -> List[str]:
        """获取可用的预测文件"""
        try:
            if not app_settings.prediction_dir.exists():
                return []
            
            pred_files = []
            for file_path in app_settings.prediction_dir.glob("*.json"):
                pred_files.append(file_path.name)
            
            return sorted(pred_files, reverse=True)  # 最新的在前
        except Exception as e:
            logger.error(f"Failed to get available prediction files: {e}")
            return []
    
    def get_available_chart_files(self) -> List[str]:
        """获取已生成的图表文件"""
        try:
            charts_dir = app_settings.data_dir.parent / "data" / "charts"
            if not charts_dir.exists():
                return []
            
            chart_files = []
            for file_path in charts_dir.glob("*"):
                if file_path.suffix.lower() in ['.html', '.jpg', '.jpeg', '.png', '.pdf']:
                    chart_files.append(file_path.name)
            
            return sorted(chart_files, reverse=True)  # 最新的在前
        except Exception as e:
            logger.error(f"Failed to get available chart files: {e}")
            return []


# 异步图表生成任务管理
class ChartGenerationTask:
    """图表生成任务"""
    
    def __init__(self, task_id: str):
        self.task_id = task_id
        self.status = "pending"  # pending, running, completed, failed, cancelled
        self.progress = 0
        self.message = ""
        self.result = None
        self.error = None
        self.start_time = None
        self.end_time = None
        self.cancelled = False
    
    def update_progress(self, progress: int, message: str = ""):
        """更新进度"""
        self.progress = progress
        self.message = message
        logger.warning(f"Task {self.task_id}: {progress}% - {message}")
    
    def cancel(self):
        """取消任务"""
        self.cancelled = True
        self.status = "cancelled"
        self.end_time = datetime.now()


# 全局任务管理器
_active_tasks = {}


async def generate_charts_async(
    data_file: str,
    prediction_file: str,
    chart_types: List[str],
    chart_config: Dict[str, Any],
    task_id: str
) -> Tuple[bool, str, List[go.Figure]]:
    """异步生成图表"""
    task = ChartGenerationTask(task_id)
    _active_tasks[task_id] = task
    
    try:
        task.status = "running"
        task.start_time = datetime.now()
        task.update_progress(0, "开始生成图表...")
        
        generator = get_chart_generator()
        charts = []
        
        # 加载数据
        task.update_progress(10, "加载历史数据...")
        if task.cancelled:
            return False, "任务已取消", []
        
        success, msg, df = generator.load_data_file(data_file)
        if not success:
            task.status = "failed"
            task.error = msg
            return False, msg, []
        
        task.update_progress(20, "加载预测数据...")
        if task.cancelled:
            return False, "任务已取消", []
        
        success, msg, pred_data = generator.load_prediction_file(prediction_file)
        if not success:
            task.status = "failed"
            task.error = msg
            return False, msg, []
        
        # 生成图表
        total_charts = len(chart_types)
        for i, chart_type in enumerate(chart_types):
            if task.cancelled:
                return False, "任务已取消", []
            
            progress = 30 + int((i / total_charts) * 60)
            task.update_progress(progress, f"生成 {chart_type} 图表...")
            
            try:
                if chart_type == "prediction_main":
                    fig = generator.create_prediction_chart_main_style(
                        df, pred_data, 
                        lookback_window=chart_config.get('lookback_window', 512),
                        title=chart_config.get('title')
                    )
                elif chart_type == "candlestick":
                    fig = generator.create_candlestick_chart(
                        df, 
                        title=chart_config.get('title', 'K线图'),
                        height=chart_config.get('height', 600),
                        style=chart_config.get('style', 'default')
                    )
                # 添加其他图表类型...
                else:
                    continue
                
                charts.append(fig)
                
            except Exception as e:
                logger.error(f"Failed to generate {chart_type} chart: {e}")
                continue
        
        task.update_progress(90, "保存图表...")
        
        # 保存图表（如果需要）
        if chart_config.get('save_charts', False):
            for i, fig in enumerate(charts):
                if task.cancelled:
                    break
                
                filename = f"chart_{task_id}_{i}.{chart_config.get('export_format', 'html')}"
                generator.save_chart_to_file(
                    fig, filename, 
                    format=chart_config.get('export_format', 'html'),
                    width=chart_config.get('width', 1200),
                    height=chart_config.get('height', 600)
                )
        
        task.update_progress(100, f"✅ 成功生成 {len(charts)} 个图表")
        task.status = "completed"
        task.result = charts
        task.end_time = datetime.now()
        
        return True, f"✅ 成功生成 {len(charts)} 个图表", charts
        
    except Exception as e:
        task.status = "failed"
        task.error = str(e)
        task.end_time = datetime.now()
        error_msg = f"图表生成失败: {str(e)}"
        logger.error(error_msg)
        return False, error_msg, []


def get_task_status(task_id: str) -> Dict[str, Any]:
    """获取任务状态"""
    task = _active_tasks.get(task_id)
    if not task:
        return {"status": "not_found"}
    
    return {
        "status": task.status,
        "progress": task.progress,
        "message": task.message,
        "error": task.error,
        "start_time": task.start_time.isoformat() if task.start_time else None,
        "end_time": task.end_time.isoformat() if task.end_time else None
    }


def cancel_task(task_id: str) -> bool:
    """取消任务"""
    task = _active_tasks.get(task_id)
    if task:
        task.cancel()
        return True
    return False


# 全局图表生成器实例
_chart_generator_instance = None


def get_chart_generator() -> KronosChartGenerator:
    """获取图表生成器实例"""
    global _chart_generator_instance
    if _chart_generator_instance is None:
        _chart_generator_instance = KronosChartGenerator()
    return _chart_generator_instance


def generate_chart(
    chart_type: str,
    data_file: str = None,
    prediction_file: str = None,
    **kwargs
) -> Tuple[bool, str, Optional[go.Figure]]:
    """
    生成图表的便捷函数
    
    Args:
        chart_type: 图表类型
        data_file: 数据文件名
        prediction_file: 预测文件名
        **kwargs: 其他参数
        
    Returns:
        (success, message, figure)
    """
    generator = get_chart_generator()
    
    try:
        # 加载数据
        df = None
        pred_data = None
        
        if data_file:
            success, msg, df = generator.load_data_file(data_file)
            if not success:
                return False, msg, None
        
        if prediction_file:
            success, msg, pred_data = generator.load_prediction_file(prediction_file)
            if not success:
                return False, msg, None
        
        # 生成图表 - 过滤参数以匹配方法签名
        if chart_type == "prediction_main" and df is not None and pred_data:
            # 只传递支持的参数
            valid_kwargs = {k: v for k, v in kwargs.items() if k in ['lookback_window', 'title']}
            fig = generator.create_prediction_chart_main_style(df, pred_data, **valid_kwargs)
        elif chart_type == "candlestick" and df is not None:
            # 只传递支持的参数
            valid_kwargs = {k: v for k, v in kwargs.items() if k in ['title', 'height', 'style']}
            fig = generator.create_candlestick_chart(df, **valid_kwargs)
        elif chart_type == "line" and df is not None:
            # 只传递支持的参数
            valid_kwargs = {k: v for k, v in kwargs.items() if k in ['column', 'title', 'height']}
            fig = generator.create_line_chart(df, **valid_kwargs)
        elif chart_type == "volume" and df is not None:
            # 只传递支持的参数
            valid_kwargs = {k: v for k, v in kwargs.items() if k in ['title', 'height']}
            fig = generator.create_volume_chart(df, **valid_kwargs)
        elif chart_type == "prediction_comparison" and df is not None and pred_data:
            predictions = pred_data.get('predictions', [])
            # 只传递支持的参数
            valid_kwargs = {k: v for k, v in kwargs.items() if k in ['title', 'height']}
            fig = generator.create_prediction_comparison_chart(df, predictions, **valid_kwargs)
        elif chart_type == "technical_indicators" and df is not None:
            # 只传递支持的参数
            valid_kwargs = {k: v for k, v in kwargs.items() if k in ['title', 'height']}
            fig = generator.create_technical_indicators_chart(df, **valid_kwargs)
        elif chart_type == "performance_analysis" and df is not None:
            # 只传递支持的参数
            valid_kwargs = {k: v for k, v in kwargs.items() if k in ['title', 'height']}
            fig = generator.create_performance_analysis_chart(df, **valid_kwargs)
        elif chart_type == "prediction_accuracy" and pred_data:
            predictions = pred_data.get('predictions', [])
            # 只传递支持的参数
            valid_kwargs = {k: v for k, v in kwargs.items() if k in ['title', 'height']}
            fig = generator.create_prediction_accuracy_chart(predictions, **valid_kwargs)
        else:
            return False, f"不支持的图表类型或缺少必要数据: {chart_type}", None
        
        return True, f"✅ {chart_type} 图表生成成功", fig
        
    except Exception as e:
        error_msg = f"图表生成失败: {str(e)}"
        logger.error(error_msg)
        return False, error_msg, None


def get_available_data_files() -> List[str]:
    """获取可用数据文件的便捷函数"""
    generator = get_chart_generator()
    return generator.get_available_data_files()


def get_available_prediction_files() -> List[str]:
    """获取可用预测文件的便捷函数"""
    generator = get_chart_generator()
    return generator.get_available_prediction_files()


def get_available_chart_files() -> List[str]:
    """获取可用图表文件的便捷函数"""
    generator = get_chart_generator()
    return generator.get_available_chart_files()