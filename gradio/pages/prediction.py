"""
Kronos Gradio - 预测推理页面
基于 main.py 中的 step_2_predict_price 函数实现
"""
import gradio as gr
import asyncio
import json
import os
import pandas as pd
import zipfile
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

from core.prediction.predictor import (
    get_available_models,
    get_available_data_files,
    get_existing_predictions,
    predict_with_kronos_model,
    delete_prediction
)
from core.finetune.model_manager import ModelManager
from core.prediction.task_manager import (
    get_task_manager,
    run_prediction_with_task_manager
)

def refresh_models() -> gr.Dropdown:
    """刷新可用模型列表"""
    model_choices = []
    
    try:
        # 首先尝试使用 ModelManager 获取微调模型
        model_manager = ModelManager()
        available_models = model_manager.get_available_models_for_prediction()
        
        # 添加 Predictor 模型
        for model_name in available_models.get('predictor', []):
            model_path = model_manager.get_model_path(model_name, 'predictor')
            if model_path:
                display_name = f"🎯 {model_name} (微调模型)"
                model_choices.append((display_name, model_path))
        
        # 如果没有微调模型，回退到原始方法
        if not model_choices:
            models = get_available_models()
            for model_path in models:
                model_name = os.path.basename(model_path)
                display_name = f"📦 {model_name} (预训练模型)"
                model_choices.append((display_name, model_path))
        
    except Exception as e:
        print(f"获取模型列表时出错: {e}")
        # 回退到原始方法
        models = get_available_models()
        for model_path in models:
            model_name = os.path.basename(model_path)
            model_choices.append((model_name, model_path))
    
    if not model_choices:
        model_choices = [("暂无可用模型", "")]
    
    return gr.Dropdown(choices=model_choices, value=model_choices[0][1] if model_choices else "")

def refresh_data_files() -> gr.Dropdown:
    """刷新可用数据文件列表"""
    data_files = get_available_data_files()
    data_choices = []
    for data_path in data_files:
        data_name = os.path.basename(data_path)
        data_choices.append((data_name, data_path))
    
    if not data_choices:
        data_choices = [("暂无可用数据文件", "")]
    
    return gr.Dropdown(choices=data_choices, value=data_choices[0][1] if data_choices else "")

def refresh_predictions() -> Tuple[gr.Dropdown, str]:
    """刷新预测结果列表并返回统计信息"""
    predictions = get_existing_predictions()
    pred_choices = []
    
    for pred in predictions:
        display_name = f"{pred.get('filename', 'Unknown')} ({pred.get('created_time', 'Unknown')})"
        pred_choices.append((display_name, pred.get('filepath', '')))
    
    if not pred_choices:
        pred_choices = [("暂无预测结果", "")]
        stats_html = "<p>暂无预测结果</p>"
    else:
        # 生成统计信息
        total_predictions = len(predictions)
        total_size = sum(pred.get('file_size', 0) for pred in predictions)
        
        # 按模型统计
        model_stats = {}
        for pred in predictions:
            model = pred.get('model', 'Unknown')
            if model not in model_stats:
                model_stats[model] = 0
            model_stats[model] += 1
        
        stats_html = f"""
        <div style="padding: 10px; background-color: #f8f9fa; border-radius: 5px; margin-bottom: 10px;">
        <h4 style="margin: 0 0 10px 0;">📊 预测结果统计</h4>
        <p><strong>总预测数:</strong> {total_predictions}</p>
        <p><strong>总文件大小:</strong> {total_size / 1024:.2f} KB</p>
        <p><strong>按模型分布:</strong></p>
        <ul style="margin: 5px 0;">
        """
        
        for model, count in model_stats.items():
            stats_html += f"<li>{model}: {count} 个预测</li>"
        
        stats_html += """
        </ul>
        </div>
        """
    
    return gr.Dropdown(choices=pred_choices, value=pred_choices[0][1] if pred_choices else ""), stats_html

def calculate_prediction_metrics(prediction_data: Dict[str, Any]) -> Dict[str, Any]:
    """计算预测性能指标"""
    if not prediction_data or 'predictions' not in prediction_data:
        return {}
    
    try:
        predictions = prediction_data['predictions']
        if not predictions:
            return {}
        
        # 提取价格数据
        prices = [pred.get('close', 0) for pred in predictions]
        volumes = [pred.get('volume', 0) for pred in predictions]
        
        if not prices:
            return {}
        
        # 计算基本统计指标
        metrics = {
            'total_points': len(predictions),
            'price_min': min(prices),
            'price_max': max(prices),
            'price_mean': sum(prices) / len(prices),
            'price_start': prices[0],
            'price_end': prices[-1],
            'total_volume': sum(volumes),
            'avg_volume': sum(volumes) / len(volumes) if volumes else 0
        }
        
        # 计算价格变化
        if len(prices) > 1:
            price_changes = []
            for i in range(1, len(prices)):
                change = (prices[i] - prices[i-1]) / prices[i-1] * 100
                price_changes.append(change)
            
            metrics.update({
                'total_change_percent': (prices[-1] - prices[0]) / prices[0] * 100,
                'avg_change_percent': sum(price_changes) / len(price_changes),
                'max_change_percent': max(price_changes),
                'min_change_percent': min(price_changes),
                'volatility': (max(prices) - min(prices)) / min(prices) * 100
            })
        
        # 计算时间范围
        if 'metadata' in prediction_data:
            metadata = prediction_data['metadata']
            metrics.update({
                'timeframe': metadata.get('timeframe', 'Unknown'),
                'lookback_window': metadata.get('lookback_window', 0),
                'predict_window': metadata.get('predict_window', 0),
                'model': metadata.get('model', 'Unknown'),
                'symbol': metadata.get('symbol', 'Unknown'),
                'prediction_time': metadata.get('prediction_time', 'Unknown')
            })
        
        return metrics
        
    except Exception as e:
        print(f"计算预测指标时出错: {e}")
        return {}

def format_prediction_results(prediction_data: Dict[str, Any]) -> str:
    """格式化预测结果为HTML表格"""
    if not prediction_data or 'predictions' not in prediction_data:
        return "<p>暂无预测数据</p>"
    
    try:
        predictions = prediction_data['predictions']
        
        if not predictions:
            return "<p>预测结果为空</p>"
        
        # 计算性能指标
        metrics = calculate_prediction_metrics(prediction_data)
        
        # 创建性能指标HTML
        metrics_html = ""
        if metrics:
            metrics_html = f"""
            <div style="margin-bottom: 20px; padding: 15px; background-color: #e8f4fd; border-radius: 8px; border-left: 4px solid #007bff;">
            <h4 style="margin: 0 0 15px 0; color: #007bff;">📈 预测性能指标</h4>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px;">
                <div><strong>预测点数:</strong> {metrics.get('total_points', 0)}</div>
                <div><strong>交易对:</strong> {metrics.get('symbol', 'Unknown')}</div>
                <div><strong>时间框架:</strong> {metrics.get('timeframe', 'Unknown')}</div>
                <div><strong>模型:</strong> {os.path.basename(metrics.get('model', 'Unknown'))}</div>
                <div><strong>起始价格:</strong> {metrics.get('price_start', 0):.4f}</div>
                <div><strong>结束价格:</strong> {metrics.get('price_end', 0):.4f}</div>
                <div><strong>价格范围:</strong> {metrics.get('price_min', 0):.4f} - {metrics.get('price_max', 0):.4f}</div>
                <div><strong>总变化:</strong> {metrics.get('total_change_percent', 0):.2f}%</div>
                <div><strong>平均变化:</strong> {metrics.get('avg_change_percent', 0):.2f}%</div>
                <div><strong>波动率:</strong> {metrics.get('volatility', 0):.2f}%</div>
                <div><strong>总成交量:</strong> {metrics.get('total_volume', 0):.2f}</div>
                <div><strong>平均成交量:</strong> {metrics.get('avg_volume', 0):.2f}</div>
            </div>
            </div>
            """
        
        # 创建预测数据表格
        html = metrics_html + """
        <div style="max-height: 400px; overflow-y: auto;">
        <table style="width: 100%; border-collapse: collapse; font-size: 12px;">
        <thead style="background-color: #f0f0f0; position: sticky; top: 0;">
        <tr>
        <th style="border: 1px solid #ddd; padding: 8px; text-align: center;">序号</th>
        <th style="border: 1px solid #ddd; padding: 8px; text-align: center;">时间</th>
        <th style="border: 1px solid #ddd; padding: 8px; text-align: center;">开盘价</th>
        <th style="border: 1px solid #ddd; padding: 8px; text-align: center;">最高价</th>
        <th style="border: 1px solid #ddd; padding: 8px; text-align: center;">最低价</th>
        <th style="border: 1px solid #ddd; padding: 8px; text-align: center;">收盘价</th>
        <th style="border: 1px solid #ddd; padding: 8px; text-align: center;">变化%</th>
        <th style="border: 1px solid #ddd; padding: 8px; text-align: center;">成交量</th>
        </tr>
        </thead>
        <tbody>
        """
        
        for i, pred in enumerate(predictions):
            # 获取时间戳
            timestamp = pred.get('timestamp', f"预测点 {i+1}")
            if isinstance(timestamp, str) and 'T' in timestamp:
                try:
                    dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                    timestamp = dt.strftime('%m-%d %H:%M')
                except:
                    pass
            elif isinstance(timestamp, str) and ' ' in timestamp:
                try:
                    dt = datetime.strptime(timestamp, '%Y-%m-%d %H:%M:%S')
                    timestamp = dt.strftime('%m-%d %H:%M')
                except:
                    pass
            
            # 计算价格变化
            change_percent = 0
            if i > 0 and predictions[i-1].get('close', 0) > 0:
                prev_close = predictions[i-1].get('close', 0)
                curr_close = pred.get('close', 0)
                change_percent = (curr_close - prev_close) / prev_close * 100
            
            # 设置变化颜色
            change_color = "#28a745" if change_percent > 0 else "#dc3545" if change_percent < 0 else "#6c757d"
            change_text = f"{change_percent:+.2f}%" if change_percent != 0 else "0.00%"
            
            html += f"""
            <tr style="{'background-color: #f9f9f9;' if i % 2 == 0 else ''}">
            <td style="border: 1px solid #ddd; padding: 6px; text-align: center;">{i+1}</td>
            <td style="border: 1px solid #ddd; padding: 6px; text-align: center; font-size: 11px;">{timestamp}</td>
            <td style="border: 1px solid #ddd; padding: 6px; text-align: right;">{pred.get('open', 0):.4f}</td>
            <td style="border: 1px solid #ddd; padding: 6px; text-align: right;">{pred.get('high', 0):.4f}</td>
            <td style="border: 1px solid #ddd; padding: 6px; text-align: right;">{pred.get('low', 0):.4f}</td>
            <td style="border: 1px solid #ddd; padding: 6px; text-align: right;">{pred.get('close', 0):.4f}</td>
            <td style="border: 1px solid #ddd; padding: 6px; text-align: right; color: {change_color}; font-weight: bold;">{change_text}</td>
            <td style="border: 1px solid #ddd; padding: 6px; text-align: right;">{pred.get('volume', 0):.2f}</td>
            </tr>
            """
        
        html += """
        </tbody>
        </table>
        </div>
        """
        
        return html
        
    except Exception as e:
        return f"<p>格式化预测结果时出错: {str(e)}</p>"

async def run_prediction(model_name: str, data_file: str, timeframe: str, 
                        lookback_window: int, predict_window: int, update_data: bool) -> tuple:
    """执行预测任务"""
    if not model_name or not data_file:
        return "❌ 请选择模型和数据文件", "", "", 0
    
    log_messages = []
    current_progress = 0
    
    def progress_callback(message: str):
        nonlocal current_progress
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")
        
        # 从消息中提取进度百分比
        if '[' in message and '%]' in message:
            try:
                progress_str = message.split('[')[1].split('%]')[0]
                current_progress = float(progress_str)
            except:
                pass
        
        return "\n".join(log_messages)
    
    try:
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] 🚀 开始预测任务")
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] 📊 模型: {os.path.basename(model_name)}")
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] 📁 数据文件: {os.path.basename(data_file)}")
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] ⏱️ 时间框架: {timeframe}")
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] 🔍 回看窗口: {lookback_window}")
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] 🎯 预测窗口: {predict_window}")
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] 🔄 更新数据: {'是' if update_data else '否'}")
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] " + "="*50)
        
        # 执行预测（使用任务管理器）
        task_result = await run_prediction_with_task_manager(
            model_name=model_name,
            data_file=data_file,
            timeframe=timeframe,
            lookback_window=lookback_window,
            predict_window=predict_window,
            update_data=update_data,
            progress_callback=progress_callback
        )
        
        if task_result["status"] == "cancelled":
            log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] ⚠️ 预测任务已被取消")
            return "\n".join(log_messages), "", "⚠️ 任务已取消", current_progress, gr.update(visible=True), gr.update(visible=False)
        elif task_result["status"] == "failed":
            raise Exception(task_result.get("error", "未知错误"))
        
        prediction_results = task_result["result"]
        
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] " + "="*50)
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] ✅ 预测任务完成！")
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] 📈 生成了 {len(prediction_results.get('predictions', []))} 个预测点")
        
        # 格式化预测结果
        results_html = format_prediction_results(prediction_results)
        
        return "\n".join(log_messages), results_html, "✅ 预测完成！", 100, gr.update(visible=True), gr.update(visible=False)
        
    except Exception as e:
        error_msg = f"❌ 预测失败: {str(e)}"
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] {error_msg}")
        return "\n".join(log_messages), "", error_msg, current_progress, gr.update(visible=True), gr.update(visible=False)

def view_prediction_details(prediction_file: str) -> str:
    """查看预测详情"""
    if not prediction_file or not os.path.exists(prediction_file):
        return "<p>请选择有效的预测文件</p>"
    
    try:
        with open(prediction_file, 'r', encoding='utf-8') as f:
            prediction_data = json.load(f)
        
        return format_prediction_results(prediction_data)
        
    except Exception as e:
        return f"<p>读取预测文件失败: {str(e)}</p>"

def delete_prediction_file(prediction_file: str) -> tuple:
    """删除预测文件"""
    if not prediction_file:
        return "❌ 请选择要删除的预测文件", refresh_predictions()[0], refresh_predictions()[1]
    
    try:
        success = delete_prediction(prediction_file)
        if success:
            new_dropdown, new_stats = refresh_predictions()
            return "✅ 预测文件删除成功", new_dropdown, new_stats
        else:
            new_dropdown, new_stats = refresh_predictions()
            return "❌ 预测文件删除失败", new_dropdown, new_stats
    except Exception as e:
        new_dropdown, new_stats = refresh_predictions()
        return f"❌ 删除失败: {str(e)}", new_dropdown, new_stats

def cancel_current_prediction() -> tuple:
    """取消当前预测任务"""
    try:
        task_manager = get_task_manager()
        current_task = task_manager.get_current_task()
        
        if current_task:
            task_manager.cancel_current_task()
            return (
                "⚠️ 预测任务已取消",
                gr.update(visible=True),   # 显示开始按钮
                gr.update(visible=False),  # 隐藏取消按钮
                0  # 重置进度条
            )
        else:
            return (
                "❌ 没有正在运行的预测任务",
                gr.update(visible=True),   # 显示开始按钮
                gr.update(visible=False),  # 隐藏取消按钮
                0  # 重置进度条
            )
    except Exception as e:
        return (
            f"❌ 取消任务失败: {str(e)}",
            gr.update(visible=True),   # 显示开始按钮
            gr.update(visible=False),  # 隐藏取消按钮
            0  # 重置进度条
        )

def create_prediction_page():
    """创建预测推理页面"""
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("## 🔮 价格预测配置")
            
            # 模型选择
            with gr.Row():
                model_dropdown = gr.Dropdown(
                    label="选择模型",
                    choices=[("暂无可用模型", "")],
                    value="",
                    interactive=True
                )
                refresh_model_btn = gr.Button("🔄", size="sm")
            
            # 数据文件选择
            with gr.Row():
                data_dropdown = gr.Dropdown(
                    label="选择数据文件",
                    choices=[("暂无可用数据文件", "")],
                    value="",
                    interactive=True
                )
                refresh_data_btn = gr.Button("🔄", size="sm")
            
            # 预测参数
            timeframe_dropdown = gr.Dropdown(
                label="时间框架",
                choices=[
                    ("1分钟", "1m"),
                    ("5分钟", "5m"),
                    ("15分钟", "15m"),
                    ("1小时", "1h"),
                    ("4小时", "4h"),
                    ("1天", "1d")
                ],
                value="1m"
            )
            
            lookback_window = gr.Slider(
                label="回看窗口",
                minimum=100,
                maximum=1000,
                value=512,
                step=50
            )
            
            predict_window = gr.Slider(
                label="预测窗口",
                minimum=1,
                maximum=100,
                value=10,
                step=1
            )
            
            update_data = gr.Checkbox(
                label="更新数据",
                value=False
            )
            
            # 预测控制按钮
            with gr.Row():
                predict_btn = gr.Button("🚀 开始预测", variant="primary", size="lg", scale=3)
                cancel_btn = gr.Button("⏹️ 取消任务", variant="stop", size="lg", scale=1, visible=False)
            
            # 进度条
            progress_bar = gr.Slider(
                label="预测进度",
                minimum=0,
                maximum=100,
                value=0,
                interactive=False,
                show_label=True
            )
            
            # 状态显示
            status_text = gr.Textbox(
                label="状态",
                value="就绪",
                interactive=False
            )
        
        with gr.Column(scale=2):
            gr.Markdown("## 📊 预测结果")
            
            # 预测日志
            with gr.Tab("实时日志"):
                prediction_log = gr.Textbox(
                    label="预测日志",
                    lines=10,
                    max_lines=20,
                    interactive=False,
                    show_copy_button=True
                )
            
            # 预测结果表格
            with gr.Tab("预测结果"):
                prediction_results = gr.HTML(
                    label="预测结果表格",
                    value="<p>暂无预测结果</p>"
                )
    
    # 预测结果管理
    gr.Markdown("## 📁 预测结果管理")
    
    # 统计信息显示
    prediction_stats = gr.HTML(
        label="预测统计",
        value="<p>暂无预测结果</p>"
    )
    
    with gr.Row():
        with gr.Column(scale=3):
            # 历史预测列表
            with gr.Row():
                predictions_dropdown = gr.Dropdown(
                    label="历史预测",
                    choices=[("暂无预测结果", "")],
                    value="",
                    interactive=True,
                    multiselect=True  # 支持多选
                )
                refresh_predictions_btn = gr.Button("🔄", size="sm")
        
        with gr.Column(scale=1):
            # 单个操作按钮
            gr.Markdown("### 单个操作")
            view_details_btn = gr.Button("👁️ 查看详情", size="sm")
            export_single_btn = gr.Button("📤 导出CSV", size="sm")
            delete_single_btn = gr.Button("🗑️ 删除", size="sm", variant="stop")
            
            # 批量操作按钮
            gr.Markdown("### 批量操作")
            export_batch_btn = gr.Button("📦 批量导出", size="sm", variant="secondary")
            delete_batch_btn = gr.Button("🗑️ 批量删除", size="sm", variant="stop")
    
    # 预测详情显示
    prediction_details = gr.HTML(
        label="预测详情",
        value="<p>请选择预测结果查看详情</p>"
    )
    
    # 导出状态显示
    export_status = gr.Textbox(
        label="导出状态",
        value="",
        interactive=False,
        visible=False
    )
    
    # 事件绑定
    refresh_model_btn.click(
        fn=refresh_models,
        outputs=model_dropdown
    )
    
    refresh_data_btn.click(
        fn=refresh_data_files,
        outputs=data_dropdown
    )
    
    refresh_predictions_btn.click(
        fn=refresh_predictions,
        outputs=[predictions_dropdown, prediction_stats]
    )
    
    predict_btn.click(
        fn=lambda *args: (gr.update(visible=False), gr.update(visible=True)),
        outputs=[predict_btn, cancel_btn]
    ).then(
        fn=run_prediction,
        inputs=[
            model_dropdown,
            data_dropdown,
            timeframe_dropdown,
            lookback_window,
            predict_window,
            update_data
        ],
        outputs=[prediction_log, prediction_results, status_text, progress_bar, predict_btn, cancel_btn]
    )
    
    cancel_btn.click(
        fn=cancel_current_prediction,
        outputs=[status_text, predict_btn, cancel_btn, progress_bar]
    )
    
    # 单个操作事件
    view_details_btn.click(
        fn=lambda selected: view_prediction_details(selected[0] if selected else ""),
        inputs=predictions_dropdown,
        outputs=prediction_details
    )
    
    export_single_btn.click(
        fn=lambda selected: export_predictions_to_csv(selected[:1] if selected else []),
        inputs=predictions_dropdown,
        outputs=export_status
    ).then(
        fn=lambda: gr.update(visible=True),
        outputs=export_status
    )
    
    delete_single_btn.click(
        fn=lambda selected: delete_prediction_file(selected[0] if selected else ""),
        inputs=predictions_dropdown,
        outputs=[status_text, predictions_dropdown, prediction_stats]
    )
    
    # 批量操作事件
    export_batch_btn.click(
        fn=export_predictions_to_csv,
        inputs=predictions_dropdown,
        outputs=export_status
    ).then(
        fn=lambda: gr.update(visible=True),
        outputs=export_status
    )
    
    delete_batch_btn.click(
        fn=batch_delete_predictions,
        inputs=predictions_dropdown,
        outputs=[status_text, predictions_dropdown, prediction_stats]
    )
    
    # 页面加载时刷新列表
    def on_page_load():
        models_dropdown = refresh_models()
        data_dropdown_result = refresh_data_files()
        predictions_dropdown_result, stats_html = refresh_predictions()
        
        return (
            models_dropdown,
            data_dropdown_result,
            predictions_dropdown_result,
            stats_html
        )
    
    # 返回页面加载函数，用于初始化
    return on_page_load

def export_predictions_to_csv(selected_predictions: List[str]) -> str:
    """导出选中的预测结果为CSV文件"""
    if not selected_predictions:
        return "❌ 请选择要导出的预测结果"
    
    try:
        # 创建临时导出目录
        export_dir = "/tmp/kronos_exports"
        os.makedirs(export_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if len(selected_predictions) == 1:
            # 单个文件导出
            prediction_file = selected_predictions[0]
            if not os.path.exists(prediction_file):
                return "❌ 预测文件不存在"
            
            with open(prediction_file, 'r', encoding='utf-8') as f:
                prediction_data = json.load(f)
            
            if 'predictions' not in prediction_data:
                return "❌ 预测数据格式错误"
            
            # 转换为DataFrame
            df = pd.DataFrame(prediction_data['predictions'])
            
            # 添加元数据信息
            if 'metadata' in prediction_data:
                metadata = prediction_data['metadata']
                for key, value in metadata.items():
                    if key not in df.columns:
                        df[f'meta_{key}'] = value
            
            # 保存CSV
            filename = f"prediction_export_{timestamp}.csv"
            export_path = os.path.join(export_dir, filename)
            df.to_csv(export_path, index=False, encoding='utf-8')
            
            return f"✅ 导出成功: {filename}"
            
        else:
            # 多个文件导出为ZIP
            zip_filename = f"predictions_export_{timestamp}.zip"
            zip_path = os.path.join(export_dir, zip_filename)
            
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for i, prediction_file in enumerate(selected_predictions):
                    if not os.path.exists(prediction_file):
                        continue
                    
                    try:
                        with open(prediction_file, 'r', encoding='utf-8') as f:
                            prediction_data = json.load(f)
                        
                        if 'predictions' not in prediction_data:
                            continue
                        
                        # 转换为DataFrame
                        df = pd.DataFrame(prediction_data['predictions'])
                        
                        # 添加元数据
                        if 'metadata' in prediction_data:
                            metadata = prediction_data['metadata']
                            for key, value in metadata.items():
                                if key not in df.columns:
                                    df[f'meta_{key}'] = value
                        
                        # 生成CSV内容
                        csv_content = df.to_csv(index=False, encoding='utf-8')
                        
                        # 添加到ZIP
                        base_name = os.path.splitext(os.path.basename(prediction_file))[0]
                        zipf.writestr(f"{base_name}.csv", csv_content)
                        
                    except Exception as e:
                        print(f"导出文件 {prediction_file} 时出错: {e}")
                        continue
            
            return f"✅ 批量导出成功: {zip_filename}"
            
    except Exception as e:
        return f"❌ 导出失败: {str(e)}"

def batch_delete_predictions(selected_predictions: List[str]) -> Tuple[str, gr.Dropdown, str]:
    """批量删除预测结果"""
    if not selected_predictions:
        return "❌ 请选择要删除的预测结果", refresh_predictions()[0], refresh_predictions()[1]
    
    try:
        success_count = 0
        total_count = len(selected_predictions)
        
        for prediction_file in selected_predictions:
            try:
                if delete_prediction(prediction_file):
                    success_count += 1
            except Exception as e:
                print(f"删除文件 {prediction_file} 时出错: {e}")
                continue
        
        if success_count == total_count:
            message = f"✅ 成功删除 {success_count} 个预测结果"
        elif success_count > 0:
            message = f"⚠️ 成功删除 {success_count}/{total_count} 个预测结果"
        else:
            message = "❌ 删除失败"
        
        new_dropdown, new_stats = refresh_predictions()
        return message, new_dropdown, new_stats
        
    except Exception as e:
        new_dropdown, new_stats = refresh_predictions()
        return f"❌ 批量删除失败: {str(e)}", new_dropdown, new_stats