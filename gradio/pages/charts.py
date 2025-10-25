"""
Kronos Gradio - 图表生成页面
基于 main.py step_3_generate_charts 实现完整的图表生成功能
"""
import gradio as gr
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json
import asyncio
import uuid
import time
from config.settings import app_settings
from utils.logger.logger import get_logger
from core.chart_generation.chart_generator import (
    get_chart_generator,
    generate_chart,
    get_available_data_files,
    get_available_prediction_files,
    get_available_chart_files,
    generate_charts_async,
    get_task_status,
    cancel_task
)

logger = get_logger("pages.charts")


def get_available_data_files_ui() -> List[str]:
    """获取可用数据文件 - UI 版本"""
    try:
        files = get_available_data_files()
        if not files:
            return ["暂无数据文件"]
        return files
    except Exception as e:
        logger.error(f"Failed to get data files: {e}")
        return ["获取数据文件失败"]


def get_available_prediction_files_ui() -> List[str]:
    """获取可用预测文件 - UI 版本"""
    try:
        files = get_available_prediction_files()
        if not files:
            return ["暂无预测文件"]
        return files
    except Exception as e:
        logger.error(f"Failed to get prediction files: {e}")
        return ["获取预测文件失败"]


def get_available_chart_files_ui() -> List[str]:
    """获取可用图表文件 - UI 版本"""
    try:
        files = get_available_chart_files()
        if not files:
            return ["暂无图表文件"]
        return files
    except Exception as e:
        logger.error(f"Failed to get chart files: {e}")
        return ["获取图表文件失败"]


def refresh_file_lists():
    """刷新文件列表"""
    return (
        gr.Dropdown(choices=get_available_data_files_ui()),
        gr.Dropdown(choices=get_available_prediction_files_ui()),
        gr.Dropdown(choices=get_available_chart_files_ui())
    )


def generate_single_chart(
    chart_type: str,
    data_file: str,
    prediction_file: str,
    title: str,
    height: int,
    style: str,
    lookback_window: int
) -> Tuple[go.Figure, str]:
    """生成单个图表"""
    try:
        if not data_file or data_file == "暂无数据文件":
            return go.Figure(), "❌ 请选择数据文件"
        
        if chart_type in ["prediction_main", "prediction_comparison"] and (not prediction_file or prediction_file == "暂无预测文件"):
            return go.Figure(), "❌ 预测图表需要选择预测文件"
        
        # 生成图表
        success, message, fig = generate_chart(
            chart_type=chart_type,
            data_file=data_file,
            prediction_file=prediction_file if prediction_file != "暂无预测文件" else None,
            title=title if title else None,
            height=height,
            style=style,
            lookback_window=lookback_window
        )
        
        if success and fig:
            return fig, message
        else:
            return go.Figure(), message
            
    except Exception as e:
        error_msg = f"图表生成失败: {str(e)}"
        logger.error(error_msg)
        return go.Figure(), error_msg


def save_chart_to_file(
    fig: go.Figure,
    filename: str,
    export_format: str,
    width: int,
    height: int
) -> str:
    """保存图表到文件"""
    try:
        if not fig or not fig.data:
            return "❌ 没有图表可保存"
        
        if not filename:
            filename = f"chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # 添加文件扩展名
        if not filename.endswith(f".{export_format.lower()}"):
            filename = f"{filename}.{export_format.lower()}"
        
        generator = get_chart_generator()
        success, message = generator.save_chart_to_file(
            fig, filename, export_format, width, height
        )
        
        return message
        
    except Exception as e:
        error_msg = f"图表保存失败: {str(e)}"
        logger.error(error_msg)
        return error_msg


# 全局任务状态存储
_current_task_id = None


def start_batch_chart_generation(
    data_file: str,
    prediction_file: str,
    chart_types: List[str],
    title: str,
    height: int,
    width: int,
    style: str,
    lookback_window: int,
    export_format: str,
    save_charts: bool
) -> Tuple[str, str]:
    """开始批量图表生成"""
    global _current_task_id
    
    try:
        if not data_file or data_file == "暂无数据文件":
            return "❌ 请选择数据文件", ""
        
        if not chart_types:
            return "❌ 请选择至少一种图表类型", ""
        
        # 检查预测图表是否需要预测文件
        prediction_chart_types = ["prediction_main", "prediction_comparison", "prediction_accuracy"]
        needs_prediction = any(ct in prediction_chart_types for ct in chart_types)
        
        if needs_prediction and (not prediction_file or prediction_file == "暂无预测文件"):
            return "❌ 预测图表需要选择预测文件", ""
        
        # 生成任务ID
        task_id = str(uuid.uuid4())
        _current_task_id = task_id
        
        # 配置参数
        chart_config = {
            'title': title if title else None,
            'height': height,
            'width': width,
            'style': style,
            'lookback_window': lookback_window,
            'export_format': export_format,
            'save_charts': save_charts
        }
        
        # 启动异步任务
        asyncio.create_task(generate_charts_async(
            data_file=data_file,
            prediction_file=prediction_file if prediction_file != "暂无预测文件" else None,
            chart_types=chart_types,
            chart_config=chart_config,
            task_id=task_id
        ))
        
        return f"✅ 批量图表生成任务已启动 (ID: {task_id[:8]})", task_id
        
    except Exception as e:
        error_msg = f"启动批量生成失败: {str(e)}"
        logger.error(error_msg)
        return error_msg, ""


def get_batch_generation_status(task_id: str) -> Tuple[str, int, str]:
    """获取批量生成状态"""
    try:
        if not task_id:
            return "❌ 无效的任务ID", 0, ""
        
        status_info = get_task_status(task_id)
        
        if status_info["status"] == "not_found":
            return "❌ 任务不存在", 0, ""
        
        status = status_info["status"]
        progress = status_info["progress"]
        message = status_info["message"]
        error = status_info["error"]
        
        if status == "completed":
            return f"✅ 任务完成: {message}", 100, "completed"
        elif status == "failed":
            return f"❌ 任务失败: {error}", progress, "failed"
        elif status == "cancelled":
            return "⚠️ 任务已取消", progress, "cancelled"
        elif status == "running":
            return f"🔄 进行中: {message}", progress, "running"
        else:
            return f"⏳ 等待中: {message}", progress, "pending"
            
    except Exception as e:
        error_msg = f"获取任务状态失败: {str(e)}"
        logger.error(error_msg)
        return error_msg, 0, "error"


def cancel_batch_generation(task_id: str) -> str:
    """取消批量生成"""
    try:
        if not task_id:
            return "❌ 无效的任务ID"
        
        success = cancel_task(task_id)
        if success:
            return "✅ 任务已取消"
        else:
            return "❌ 取消任务失败"
            
    except Exception as e:
        error_msg = f"取消任务失败: {str(e)}"
        logger.error(error_msg)
        return error_msg


def delete_chart_file(filename: str) -> str:
    """删除图表文件"""
    try:
        if not filename or filename == "暂无图表文件":
            return "❌ 请选择要删除的文件"
        
        charts_dir = app_settings.data_dir.parent / "data" / "charts"
        file_path = charts_dir / filename
        
        if file_path.exists():
            file_path.unlink()
            return f"✅ 文件已删除: {filename}"
        else:
            return f"❌ 文件不存在: {filename}"
            
    except Exception as e:
        error_msg = f"删除文件失败: {str(e)}"
        logger.error(error_msg)
        return error_msg


def rename_chart_file(old_filename: str, new_filename: str) -> str:
    """重命名图表文件"""
    try:
        if not old_filename or old_filename == "暂无图表文件":
            return "❌ 请选择要重命名的文件"
        
        if not new_filename:
            return "❌ 请输入新文件名"
        
        charts_dir = app_settings.data_dir.parent / "data" / "charts"
        old_path = charts_dir / old_filename
        new_path = charts_dir / new_filename
        
        if not old_path.exists():
            return f"❌ 原文件不存在: {old_filename}"
        
        if new_path.exists():
            return f"❌ 新文件名已存在: {new_filename}"
        
        old_path.rename(new_path)
        return f"✅ 文件已重命名: {old_filename} → {new_filename}"
        
    except Exception as e:
        error_msg = f"重命名文件失败: {str(e)}"
        logger.error(error_msg)
        return error_msg


def preview_chart_file(filename: str) -> Tuple[str, str]:
    """预览图表文件"""
    try:
        if not filename or filename == "暂无图表文件":
            return "❌ 请选择要预览的文件", ""
        
        charts_dir = app_settings.data_dir.parent / "data" / "charts"
        file_path = charts_dir / filename
        
        if not file_path.exists():
            return f"❌ 文件不存在: {filename}", ""
        
        # 获取文件信息
        file_size = file_path.stat().st_size
        file_mtime = datetime.fromtimestamp(file_path.stat().st_mtime)
        
        info = f"""
📊 **图表文件信息**
- 文件名: {filename}
- 文件大小: {file_size / 1024:.1f} KB
- 修改时间: {file_mtime.strftime('%Y-%m-%d %H:%M:%S')}
- 文件路径: {file_path}
        """
        
        # 如果是HTML文件，返回文件路径用于预览
        if filename.lower().endswith('.html'):
            return info, str(file_path)
        else:
            return info + "\n\n⚠️ 只有HTML格式的图表支持在线预览", ""
            
    except Exception as e:
        error_msg = f"预览文件失败: {str(e)}"
        logger.error(error_msg)
        return error_msg, ""


def create_charts_page():
    """创建图表生成页面"""
    
    with gr.Row():
        gr.Markdown("# 📊 图表生成模块")
    
    with gr.Row():
        gr.Markdown("基于 main.py step_3_generate_charts 实现的完整图表生成功能")
    
    with gr.Tabs():
        # 单个图表生成
        with gr.Tab("🎯 单个图表生成"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📁 数据选择")
                    
                    data_file_single = gr.Dropdown(
                        choices=get_available_data_files_ui(),
                        label="历史数据文件",
                        value=None,
                        interactive=True
                    )
                    
                    prediction_file_single = gr.Dropdown(
                        choices=get_available_prediction_files_ui(),
                        label="预测结果文件",
                        value=None,
                        interactive=True
                    )
                    
                    refresh_btn_single = gr.Button("🔄 刷新文件列表", variant="secondary")
                    
                    gr.Markdown("### 🎨 图表配置")
                    
                    chart_type_single = gr.Dropdown(
                        choices=[
                            "prediction_main",
                            "candlestick", 
                            "line",
                            "volume",
                            "prediction_comparison",
                            "technical_indicators",
                            "performance_analysis",
                            "prediction_accuracy"
                        ],
                        label="图表类型",
                        value="prediction_main"
                    )
                    
                    title_single = gr.Textbox(
                        label="图表标题",
                        placeholder="留空使用默认标题"
                    )
                    
                    with gr.Row():
                        height_single = gr.Slider(
                            minimum=400,
                            maximum=1000,
                            value=600,
                            step=50,
                            label="图表高度"
                        )
                        
                        style_single = gr.Dropdown(
                            choices=["default", "dark", "minimal"],
                            label="图表样式",
                            value="default"
                        )
                    
                    lookback_window_single = gr.Slider(
                        minimum=50,
                        maximum=1000,
                        value=512,
                        step=50,
                        label="历史窗口大小"
                    )
                    
                    generate_btn_single = gr.Button("🎯 生成图表", variant="primary")
                    
                    gr.Markdown("### 💾 保存配置")
                    
                    filename_single = gr.Textbox(
                        label="文件名",
                        placeholder="留空自动生成"
                    )
                    
                    with gr.Row():
                        export_format_single = gr.Dropdown(
                            choices=["html", "png", "jpg", "pdf"],
                            label="导出格式",
                            value="html"
                        )
                        
                        width_single = gr.Slider(
                            minimum=800,
                            maximum=2000,
                            value=1200,
                            step=100,
                            label="导出宽度"
                        )
                    
                    save_btn_single = gr.Button("💾 保存图表", variant="secondary")
                
                with gr.Column(scale=2):
                    gr.Markdown("### 📊 图表预览")
                    
                    chart_display_single = gr.Plot(
                        label="图表",
                        show_label=False
                    )
                    
                    status_single = gr.Textbox(
                        label="状态",
                        interactive=False,
                        show_label=False
                    )
        
        # 批量图表生成
        with gr.Tab("🚀 批量图表生成"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📁 数据选择")
                    
                    data_file_batch = gr.Dropdown(
                        choices=get_available_data_files_ui(),
                        label="历史数据文件",
                        value=None,
                        interactive=True
                    )
                    
                    prediction_file_batch = gr.Dropdown(
                        choices=get_available_prediction_files_ui(),
                        label="预测结果文件",
                        value=None,
                        interactive=True
                    )
                    
                    refresh_btn_batch = gr.Button("🔄 刷新文件列表", variant="secondary")
                    
                    gr.Markdown("### 🎨 图表配置")
                    
                    chart_types_batch = gr.CheckboxGroup(
                        choices=[
                            "prediction_main",
                            "candlestick",
                            "line", 
                            "volume",
                            "prediction_comparison",
                            "technical_indicators",
                            "performance_analysis",
                            "prediction_accuracy"
                        ],
                        label="图表类型",
                        value=["prediction_main"]
                    )
                    
                    title_batch = gr.Textbox(
                        label="图表标题前缀",
                        placeholder="留空使用默认标题"
                    )
                    
                    with gr.Row():
                        height_batch = gr.Slider(
                            minimum=400,
                            maximum=1000,
                            value=600,
                            step=50,
                            label="图表高度"
                        )
                        
                        width_batch = gr.Slider(
                            minimum=800,
                            maximum=2000,
                            value=1200,
                            step=100,
                            label="图表宽度"
                        )
                    
                    with gr.Row():
                        style_batch = gr.Dropdown(
                            choices=["default", "dark", "minimal"],
                            label="图表样式",
                            value="default"
                        )
                        
                        lookback_window_batch = gr.Slider(
                            minimum=50,
                            maximum=1000,
                            value=512,
                            step=50,
                            label="历史窗口大小"
                        )
                    
                    gr.Markdown("### 💾 导出配置")
                    
                    with gr.Row():
                        export_format_batch = gr.Dropdown(
                            choices=["html", "png", "jpg", "pdf"],
                            label="导出格式",
                            value="html"
                        )
                        
                        save_charts_batch = gr.Checkbox(
                            label="自动保存图表",
                            value=True
                        )
                    
                    with gr.Row():
                        start_batch_btn = gr.Button("🚀 开始批量生成", variant="primary")
                        cancel_batch_btn = gr.Button("⏹️ 取消任务", variant="stop")
                
                with gr.Column(scale=2):
                    gr.Markdown("### 📈 生成进度")
                    
                    progress_batch = gr.Slider(
                        minimum=0,
                        maximum=100,
                        value=0,
                        label="进度",
                        interactive=False
                    )
                    
                    status_batch = gr.Textbox(
                        label="状态",
                        interactive=False,
                        show_label=False
                    )
                    
                    task_id_batch = gr.Textbox(
                        label="任务ID",
                        interactive=False,
                        visible=False
                    )
        
        # 图表管理
        with gr.Tab("📂 图表管理"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📋 图表文件列表")
                    
                    chart_files_list = gr.Dropdown(
                        choices=get_available_chart_files_ui(),
                        label="图表文件",
                        value=None,
                        interactive=True
                    )
                    
                    refresh_btn_manage = gr.Button("🔄 刷新列表", variant="secondary")
                    
                    gr.Markdown("### 🛠️ 文件操作")
                    
                    with gr.Row():
                        preview_btn = gr.Button("👁️ 预览", variant="secondary")
                        delete_btn = gr.Button("🗑️ 删除", variant="stop")
                    
                    new_filename = gr.Textbox(
                        label="新文件名",
                        placeholder="输入新文件名进行重命名"
                    )
                    
                    rename_btn = gr.Button("✏️ 重命名", variant="secondary")
                
                with gr.Column(scale=2):
                    gr.Markdown("### 📊 文件信息")
                    
                    file_info = gr.Markdown("选择文件查看详细信息")
                    
                    chart_preview = gr.HTML(
                        label="图表预览",
                        visible=False
                    )
                    
                    operation_status = gr.Textbox(
                        label="操作状态",
                        interactive=False,
                        show_label=False
                    )
    
    # 事件绑定
    
    # 单个图表生成
    refresh_btn_single.click(
        fn=refresh_file_lists,
        outputs=[data_file_single, prediction_file_single, chart_files_list]
    )
    
    generate_btn_single.click(
        fn=generate_single_chart,
        inputs=[
            chart_type_single,
            data_file_single,
            prediction_file_single,
            title_single,
            height_single,
            style_single,
            lookback_window_single
        ],
        outputs=[chart_display_single, status_single]
    )
    
    save_btn_single.click(
        fn=save_chart_to_file,
        inputs=[
            chart_display_single,
            filename_single,
            export_format_single,
            width_single,
            height_single
        ],
        outputs=[status_single]
    )
    
    # 批量图表生成
    refresh_btn_batch.click(
        fn=refresh_file_lists,
        outputs=[data_file_batch, prediction_file_batch, chart_files_list]
    )
    
    start_batch_btn.click(
        fn=start_batch_chart_generation,
        inputs=[
            data_file_batch,
            prediction_file_batch,
            chart_types_batch,
            title_batch,
            height_batch,
            width_batch,
            style_batch,
            lookback_window_batch,
            export_format_batch,
            save_charts_batch
        ],
        outputs=[status_batch, task_id_batch]
    )
    
    cancel_batch_btn.click(
        fn=cancel_batch_generation,
        inputs=[task_id_batch],
        outputs=[status_batch]
    )
    
    # 图表管理
    refresh_btn_manage.click(
        fn=lambda: gr.Dropdown(choices=get_available_chart_files_ui()),
        outputs=[chart_files_list]
    )
    
    chart_files_list.change(
        fn=preview_chart_file,
        inputs=[chart_files_list],
        outputs=[file_info, chart_preview]
    )
    
    delete_btn.click(
        fn=delete_chart_file,
        inputs=[chart_files_list],
        outputs=[operation_status]
    )
    
    rename_btn.click(
        fn=rename_chart_file,
        inputs=[chart_files_list, new_filename],
        outputs=[operation_status]
    )
    
    # 定时更新批量生成进度
    def update_progress():
        global _current_task_id
        if _current_task_id:
            status_text, progress_val, task_status = get_batch_generation_status(_current_task_id)
            if task_status in ["completed", "failed", "cancelled"]:
                _current_task_id = None
            return status_text, progress_val
        return "等待任务启动...", 0
    
    # 每2秒更新一次进度
    progress_timer = gr.Timer(2.0)
    progress_timer.tick(
        fn=update_progress,
        outputs=[status_batch, progress_batch]
    )


if __name__ == "__main__":
    # 测试页面
    with gr.Blocks() as demo:
        create_charts_page()
    
    demo.launch()