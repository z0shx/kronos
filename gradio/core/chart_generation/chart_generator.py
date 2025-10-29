"""
Kronos Gradio - 图表生成核心模块
简化版本，专注于K线图和预测结果展示
"""
import os
import json
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging

# 设置日志
logger = logging.getLogger(__name__)

class KronosChartGenerator:
    """Kronos 图表生成器 - 简化版本"""
    
    def __init__(self):
        self.gradio_dir = Path(__file__).parent.parent.parent
        self.data_dir = self.gradio_dir / "data"
        self.predictions_dir = self.data_dir / "predictions"
        
        # 默认颜色配置
        self.colors = {
            'up': '#00ff88',      # 上涨绿色
            'down': '#ff4444',    # 下跌红色
            'prediction': '#ffaa00',  # 预测橙色
            'volume': '#666666',  # 成交量灰色
            'background': '#1e1e1e',  # 背景深色
            'grid': '#333333',    # 网格线
            'text': '#ffffff'     # 文字白色
        }
        
        # 默认布局配置
        self.layout_config = {
            'template': 'plotly_dark',
            'showlegend': True,
            'height': 600,
            'margin': dict(l=50, r=50, t=50, b=50)
        }
    
    def calculate_time_interval(self, timestamps: pd.Series) -> timedelta:
        """计算时间间隔"""
        try:
            if len(timestamps) < 2:
                return timedelta(minutes=1)  # 默认1分钟
            
            # 计算前几个时间戳的间隔
            intervals = []
            for i in range(1, min(6, len(timestamps))):
                interval = timestamps.iloc[i] - timestamps.iloc[i-1]
                intervals.append(interval)
            
            # 返回最常见的间隔
            if intervals:
                return max(set(intervals), key=intervals.count)
            else:
                return timedelta(minutes=1)
        except Exception as e:
            logger.warning(f"计算时间间隔失败: {e}")
            return timedelta(minutes=1)
    
    def load_data_file(self, file_path: str) -> pd.DataFrame:
        """加载数据文件"""
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"数据文件不存在: {file_path}")
            
            df = pd.read_csv(file_path)
            
            # 验证必要列
            required_columns = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"数据文件缺少必要列: {missing_columns}")
            
            # 转换时间戳
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            logger.info(f"成功加载数据文件: {file_path}, 共 {len(df)} 条记录")
            return df
            
        except Exception as e:
            logger.error(f"加载数据文件失败: {e}")
            raise
    
    def load_prediction_file(self, file_path: str) -> Dict[str, Any]:
        """加载预测文件"""
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"预测文件不存在: {file_path}")
            
            with open(file_path, 'r', encoding='utf-8') as f:
                prediction_data = json.load(f)
            
            logger.info(f"成功加载预测文件: {file_path}")
            return prediction_data
            
        except Exception as e:
            logger.error(f"加载预测文件失败: {e}")
            raise
    
    def create_candlestick_chart(
        self,
        df: pd.DataFrame,
        title: str = "K线图",
        show_volume: bool = True,
        height: int = 600
    ) -> go.Figure:
        """创建K线图"""
        try:
            # 创建子图
            if show_volume:
                fig = make_subplots(
                    rows=2, cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.1,
                    subplot_titles=[title, "成交量"],
                    row_heights=[0.7, 0.3]
                )
            else:
                fig = go.Figure()
            
            # 添加K线图
            candlestick = go.Candlestick(
                x=df['timestamp'],
                open=df['open'],
                high=df['high'],
                low=df['low'],
                close=df['close'],
                name="K线",
                increasing_line_color=self.colors['up'],
                decreasing_line_color=self.colors['down'],
                increasing_fillcolor=self.colors['up'],
                decreasing_fillcolor=self.colors['down']
            )
            
            if show_volume:
                fig.add_trace(candlestick, row=1, col=1)
            else:
                fig.add_trace(candlestick)
            
            # 添加成交量
            if show_volume:
                # 成交量颜色根据价格涨跌确定
                volume_colors = []
                for i in range(len(df)):
                    if df['close'].iloc[i] >= df['open'].iloc[i]:
                        volume_colors.append(self.colors['up'])
                    else:
                        volume_colors.append(self.colors['down'])
                
                volume_bar = go.Bar(
                    x=df['timestamp'],
                    y=df['volume'],
                    name="成交量",
                    marker_color=volume_colors,
                    opacity=0.7
                )
                fig.add_trace(volume_bar, row=2, col=1)
            
            # 更新布局
            fig.update_layout(
                template=self.layout_config['template'],
                height=height,
                showlegend=True,
                xaxis_rangeslider_visible=False,
                margin=self.layout_config['margin']
            )
            
            # 更新x轴
            fig.update_xaxes(
                title_text="时间",
                gridcolor=self.colors['grid']
            )
            
            # 更新y轴
            if show_volume:
                fig.update_yaxes(title_text="价格", row=1, col=1, gridcolor=self.colors['grid'])
                fig.update_yaxes(title_text="成交量", row=2, col=1, gridcolor=self.colors['grid'])
            else:
                fig.update_yaxes(title_text="价格", gridcolor=self.colors['grid'])
            
            return fig
            
        except Exception as e:
            logger.error(f"创建K线图失败: {e}")
            raise
    
    def create_prediction_chart(
        self,
        historical_data: pd.DataFrame,
        prediction_data: Dict[str, Any],
        show_last_n: int = 100
    ) -> go.Figure:
        """创建预测图表"""
        try:
            # 取最后N条历史数据
            if len(historical_data) > show_last_n:
                hist_data = historical_data.tail(show_last_n).copy()
            else:
                hist_data = historical_data.copy()
            
            # 解析预测数据
            predictions = prediction_data.get('predictions', [])
            if not predictions:
                raise ValueError("预测数据为空")
            
            # 创建预测DataFrame
            pred_df = pd.DataFrame(predictions)
            pred_df['timestamp'] = pd.to_datetime(pred_df['timestamp'])
            
            # 创建图表
            fig = go.Figure()
            
            # 添加历史K线
            historical_candlestick = go.Candlestick(
                x=hist_data['timestamp'],
                open=hist_data['open'],
                high=hist_data['high'],
                low=hist_data['low'],
                close=hist_data['close'],
                name="历史数据",
                increasing_line_color=self.colors['up'],
                decreasing_line_color=self.colors['down'],
                increasing_fillcolor=self.colors['up'],
                decreasing_fillcolor=self.colors['down']
            )
            fig.add_trace(historical_candlestick)
            
            # 添加预测K线
            prediction_candlestick = go.Candlestick(
                x=pred_df['timestamp'],
                open=pred_df['predicted_open'],
                high=pred_df['predicted_high'],
                low=pred_df['predicted_low'],
                close=pred_df['predicted_close'],
                name="预测数据",
                increasing_line_color=self.colors['prediction'],
                decreasing_line_color=self.colors['prediction'],
                increasing_fillcolor=self.colors['prediction'],
                decreasing_fillcolor=self.colors['prediction'],
                opacity=0.7
            )
            fig.add_trace(prediction_candlestick)
            
            # 添加连接线（历史最后一个点到预测第一个点）
            if len(hist_data) > 0 and len(pred_df) > 0:
                connection_line = go.Scatter(
                    x=[hist_data['timestamp'].iloc[-1], pred_df['timestamp'].iloc[0]],
                    y=[hist_data['close'].iloc[-1], pred_df['predicted_open'].iloc[0]],
                    mode='lines',
                    line=dict(color=self.colors['prediction'], dash='dash', width=2),
                    name="连接线",
                    showlegend=False
                )
                fig.add_trace(connection_line)
            
            # 更新布局
            fig.update_layout(
                title=f"价格预测图表 - {prediction_data.get('prediction_name', 'Unknown')}",
                template=self.layout_config['template'],
                height=self.layout_config['height'],
                showlegend=True,
                xaxis_rangeslider_visible=False,
                margin=self.layout_config['margin']
            )
            
            # 更新轴
            fig.update_xaxes(
                title_text="时间",
                gridcolor=self.colors['grid']
            )
            fig.update_yaxes(
                title_text="价格",
                gridcolor=self.colors['grid']
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"创建预测图表失败: {e}")
            raise
    
    def create_comparison_chart(
        self,
        data_files: List[str],
        column: str = 'close',
        title: str = "价格对比"
    ) -> go.Figure:
        """创建多个数据文件的对比图表"""
        try:
            fig = go.Figure()
            
            colors = px.colors.qualitative.Set1
            
            for i, file_path in enumerate(data_files):
                try:
                    df = self.load_data_file(file_path)
                    filename = Path(file_path).stem
                    
                    # 添加价格线
                    line = go.Scatter(
                        x=df['timestamp'],
                        y=df[column],
                        mode='lines',
                        name=filename,
                        line=dict(color=colors[i % len(colors)], width=2)
                    )
                    fig.add_trace(line)
                    
                except Exception as e:
                    logger.warning(f"加载文件 {file_path} 失败: {e}")
                    continue
            
            # 更新布局
            fig.update_layout(
                title=title,
                template=self.layout_config['template'],
                height=self.layout_config['height'],
                showlegend=True,
                margin=self.layout_config['margin']
            )
            
            # 更新轴
            fig.update_xaxes(
                title_text="时间",
                gridcolor=self.colors['grid']
            )
            fig.update_yaxes(
                title_text=column.capitalize(),
                gridcolor=self.colors['grid']
            )
            
            return fig
            
        except Exception as e:
            logger.error(f"创建对比图表失败: {e}")
            raise
    
    def create_volume_analysis_chart(self, df: pd.DataFrame) -> go.Figure:
        """创建成交量分析图表"""
        try:
            # 创建子图
            fig = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.1,
                subplot_titles=["价格", "成交量分析"],
                row_heights=[0.6, 0.4]
            )
            
            # 添加价格线
            price_line = go.Scatter(
                x=df['timestamp'],
                y=df['close'],
                mode='lines',
                name="收盘价",
                line=dict(color=self.colors['up'], width=2)
            )
            fig.add_trace(price_line, row=1, col=1)
            
            # 计算成交量移动平均
            df['volume_ma'] = df['volume'].rolling(window=20).mean()
            
            # 添加成交量柱状图
            volume_colors = []
            for i in range(len(df)):
                if df['close'].iloc[i] >= df['open'].iloc[i]:
                    volume_colors.append(self.colors['up'])
                else:
                    volume_colors.append(self.colors['down'])
            
            volume_bar = go.Bar(
                x=df['timestamp'],
                y=df['volume'],
                name="成交量",
                marker_color=volume_colors,
                opacity=0.7
            )
            fig.add_trace(volume_bar, row=2, col=1)
            
            # 添加成交量移动平均线
            volume_ma_line = go.Scatter(
                x=df['timestamp'],
                y=df['volume_ma'],
                mode='lines',
                name="成交量MA20",
                line=dict(color=self.colors['prediction'], width=2)
            )
            fig.add_trace(volume_ma_line, row=2, col=1)
            
            # 更新布局
            fig.update_layout(
                title="成交量分析",
                template=self.layout_config['template'],
                height=self.layout_config['height'],
                showlegend=True,
                margin=self.layout_config['margin']
            )
            
            # 更新轴
            fig.update_xaxes(title_text="时间", gridcolor=self.colors['grid'])
            fig.update_yaxes(title_text="价格", row=1, col=1, gridcolor=self.colors['grid'])
            fig.update_yaxes(title_text="成交量", row=2, col=1, gridcolor=self.colors['grid'])
            
            return fig
            
        except Exception as e:
            logger.error(f"创建成交量分析图表失败: {e}")
            raise
    
    def get_available_data_files(self) -> List[str]:
        """获取可用的数据文件"""
        data_files = []
        try:
            raw_data_dir = self.data_dir / "raw"
            if raw_data_dir.exists():
                csv_files = list(raw_data_dir.glob("*.csv"))
                csv_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                data_files = [str(f) for f in csv_files]
        except Exception as e:
            logger.error(f"获取数据文件列表失败: {e}")
        return data_files
    
    def get_available_prediction_files(self) -> List[str]:
        """获取可用的预测文件"""
        pred_files = []
        try:
            if self.predictions_dir.exists():
                json_files = list(self.predictions_dir.glob("*.json"))
                json_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                pred_files = [str(f) for f in json_files]
        except Exception as e:
            logger.error(f"获取预测文件列表失败: {e}")
        return pred_files