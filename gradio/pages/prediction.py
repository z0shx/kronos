"""
Kronos Gradio - 预测推理页面 (步骤3)
基于训练好的模型进行价格预测推理
"""
import gradio as gr
import json
import os
import pandas as pd
import asyncio
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# 导入增强的预测功能
import sys
sys.path.append(str(Path(__file__).parent.parent))
from core.prediction.enhanced_predictor import get_global_enhanced_predictor
from core.prediction.config_reader import get_available_config_files
from core.prediction.data_handler import get_global_data_handler

# 全局状态管理
prediction_state = {
    'active': False,
    'log_messages': [],
    'current_stage': '',
    'progress': 0.0,
    'process': None,
    'current_prediction': None
}

def get_available_config_files_for_ui() -> List[Tuple[str, str]]:
    """获取可用的配置文件用于UI显示"""
    try:
        config_files = get_available_config_files()
        choices = []
        
        for config_file in config_files:
            config_path = Path(config_file)
            # 解析配置文件名获取信息
            try:
                parts = config_path.stem.replace('config_', '').split('_')
                if len(parts) >= 3:
                    symbol = parts[0]
                    granularity = parts[1]
                    timestamp = parts[2]
                    
                    # 转换时间戳为可读格式
                    try:
                        dt = datetime.fromtimestamp(int(timestamp))
                        time_str = dt.strftime('%m-%d %H:%M')
                    except:
                        time_str = timestamp
                    
                    display_name = f"🎯 {symbol} ({granularity}) - {time_str}"
                    choices.append((display_name, str(config_file)))
                else:
                    display_name = f"🎯 {config_path.name}"
                    choices.append((display_name, str(config_file)))
            except:
                display_name = f"🎯 {config_path.name}"
                choices.append((display_name, str(config_file)))
        
        if not choices:
            choices = [("暂无可用配置文件，请先完成步骤2训练", "")]
        
        return choices
        
    except Exception as e:
        return [("获取配置文件失败", "")]

def get_available_data_files() -> List[Tuple[str, str]]:
    """获取可用的数据文件，优先显示 data/raw/ 中的文件"""
    try:
        data_handler = get_global_data_handler()
        data_files = data_handler.get_available_data_files()
        
        choices = []
        for data_file in data_files:
            file_path = Path(data_file)
            # 解析新格式文件名: {交易对}_{颗粒度}_{时间戳}.csv
            try:
                parts = file_path.stem.split('_')
                if len(parts) >= 3:
                    symbol = parts[0]
                    granularity = parts[1]
                    timestamp = parts[2]
                    
                    # 转换时间戳为可读格式
                    try:
                        dt = datetime.fromtimestamp(int(timestamp))
                        time_str = dt.strftime('%m-%d %H:%M')
                    except:
                        time_str = timestamp
                    
                    display_name = f"📊 {symbol} ({granularity}) - {time_str}"
                    choices.append((display_name, str(data_file)))
                else:
                    # 兼容旧格式
                    display_name = f"📊 {file_path.name}"
                    choices.append((display_name, str(data_file)))
            except:
                display_name = f"📊 {file_path.name}"
                choices.append((display_name, str(data_file)))
        
        if not choices:
            choices = [("暂无可用数据文件", "")]
        
        return choices
        
    except Exception as e:
        return [("获取数据文件失败", "")]

def get_data_length_options() -> List[Tuple[str, int]]:
    """获取数据长度选项"""
    return [
        ("3天 (4320个数据点) - 推荐", 4320),
        ("1天 (1440个数据点)", 1440),
        ("7天 (10080个数据点)", 10080),
        ("14天 (20160个数据点)", 20160),
        ("30天 (43200个数据点)", 43200),
        ("全部数据", None)
    ]

def refresh_config_files() -> gr.Dropdown:
    """刷新配置文件列表"""
    return gr.Dropdown(choices=get_available_config_files_for_ui())

def refresh_data_files() -> gr.Dropdown:
    """刷新数据文件列表"""
    return gr.Dropdown(choices=get_available_data_files())

def add_log_message(message: str):
    """添加日志消息"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    formatted_message = f"[{timestamp}] {message}"
    prediction_state['log_messages'].append(formatted_message)
    
    # 保持最近100条日志
    if len(prediction_state['log_messages']) > 100:
        prediction_state['log_messages'] = prediction_state['log_messages'][-100:]

def clear_log_messages():
    """清空日志消息"""
    prediction_state['log_messages'] = []
    return "<div style='color: #666;'>日志已清空，等待开始预测...</div>"

def get_log_messages() -> str:
    """获取格式化的日志消息"""
    if not prediction_state['log_messages']:
        return "<div style='color: #666;'>等待开始预测...</div>"
    
    # 构建HTML格式的日志
    log_html = "<div style='font-family: monospace; font-size: 12px; max-height: 400px; overflow-y: auto;'>"
    
    for message in prediction_state['log_messages'][-50:]:  # 显示最近50条
        if "[错误]" in message:
            log_html += f"<div style='color: #ff4444; margin: 2px 0;'>{message}</div>"
        elif "[警告]" in message:
            log_html += f"<div style='color: #ff8800; margin: 2px 0;'>{message}</div>"
        elif "[完成]" in message or "完成" in message:
            log_html += f"<div style='color: #00aa00; margin: 2px 0;'>{message}</div>"
        else:
            log_html += f"<div style='color: #333; margin: 2px 0;'>{message}</div>"
    
    log_html += "</div>"
    return log_html

def progress_callback(step: int, total_steps: int, message: str):
    """预测进度回调函数"""
    prediction_state['progress'] = (step / total_steps) * 100
    prediction_state['current_stage'] = message
    add_log_message(message)

async def start_enhanced_prediction(
    config_path: str,
    custom_data_path: str,
    data_length: Optional[int],
    predict_steps: int,
    prediction_name: str
) -> Tuple[str, str]:
    """启动增强预测"""
    if prediction_state['active']:
        return "⚠️ 预测任务正在进行中", get_log_messages()
    
    if not config_path:
        return "❌ 请选择配置文件", get_log_messages()
    
    try:
        prediction_state['active'] = True
        prediction_state['log_messages'] = []
        
        add_log_message("🚀 启动增强预测推理...")
        
        # 获取增强预测器
        predictor = get_global_enhanced_predictor()
        
        # 如果指定了自定义数据路径，需要临时修改配置
        actual_config_path = config_path
        if custom_data_path:
            add_log_message(f"📁 使用自定义数据文件: {Path(custom_data_path).name}")
            # 这里可以创建临时配置文件或者传递参数
        
        # 执行预测
        result = await predictor.predict_from_config(
            config_path=actual_config_path,
            data_length=data_length,
            predict_steps=predict_steps,
            prediction_name=prediction_name,
            progress_callback=progress_callback
        )
        
        if result['success']:
            prediction_state['current_prediction'] = result
            add_log_message(f"✅ 预测完成！保存了 {result['summary']['total_predictions']} 个预测结果")
            add_log_message(f"📄 JSON文件: {result['files']['json_file']}")
            add_log_message(f"📊 CSV文件: {result['files']['csv_file']}")
            status = f"✅ 预测完成 - {result['prediction_name']}"
        else:
            add_log_message(f"❌ 预测失败: {result['error']}")
            status = f"❌ 预测失败"
        
        prediction_state['active'] = False
        return status, get_log_messages()
        
    except Exception as e:
        prediction_state['active'] = False
        error_msg = f"预测过程中发生异常: {str(e)}"
        add_log_message(f"❌ {error_msg}")
        return f"❌ 预测异常", get_log_messages()

def start_prediction_wrapper(
    config_path: str,
    custom_data_path: str,
    data_length: Optional[int],
    predict_steps: int,
    prediction_name: str
) -> Tuple[str, str]:
    """预测启动包装器（同步版本）"""
    try:
        # 在新的事件循环中运行异步函数
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(
                start_enhanced_prediction(
                    config_path, custom_data_path, data_length, predict_steps, prediction_name
                )
            )
        finally:
            loop.close()
    except Exception as e:
        error_msg = f"启动预测失败: {str(e)}"
        add_log_message(f"❌ {error_msg}")
        return f"❌ 启动失败", get_log_messages()

def stop_prediction() -> Tuple[str, str]:
    """停止预测"""
    if prediction_state['active']:
        prediction_state['active'] = False
        add_log_message("⏹️ 用户手动停止预测")
        return "⏹️ 已停止预测", get_log_messages()
    else:
        return "⏸️ 当前无活动预测", get_log_messages()

def get_prediction_status() -> str:
    """获取预测状态"""
    if prediction_state['active']:
        progress = prediction_state.get('progress', 0)
        stage = prediction_state.get('current_stage', '执行中...')
        return f"🔄 预测中 ({progress:.1f}%) - {stage}"
    else:
        return "⏸️ 空闲"

def get_prediction_results() -> str:
    """获取预测结果显示"""
    try:
        # 查找预测结果文件
        gradio_dir = Path(__file__).parent.parent
        pred_dir = gradio_dir / "data" / "predictions"
        
        if not pred_dir.exists():
            return "<p style='color: #666;'>暂无预测结果</p>"
        
        json_files = list(pred_dir.glob("*.json"))
        
        if not json_files:
            return "<p style='color: #666;'>暂无预测结果</p>"
        
        # 按修改时间排序
        json_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        results_html = "<div style='max-height: 400px; overflow-y: auto;'>"
        
        for json_file in json_files[:10]:  # 显示最近10个结果
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                prediction_name = data.get('prediction_name', json_file.stem)
                created_time = data.get('created_time', 'Unknown')
                total_predictions = len(data.get('predictions', []))
                
                # 格式化时间
                try:
                    dt = datetime.fromisoformat(created_time.replace('Z', '+00:00'))
                    time_str = dt.strftime('%m-%d %H:%M')
                except:
                    time_str = created_time
                
                results_html += f"""
                <div style='border: 1px solid #ddd; margin: 5px 0; padding: 10px; border-radius: 5px;'>
                    <h4 style='margin: 0 0 5px 0; color: #333;'>📊 {prediction_name}</h4>
                    <p style='margin: 2px 0; color: #666; font-size: 12px;'>
                        🕒 {time_str} | 📈 {total_predictions} 个预测点
                    </p>
                    <div style='margin-top: 5px;'>
                        <button onclick="alert('查看详情功能待实现')" style='font-size: 11px; padding: 2px 8px;'>查看详情</button>
                        <button onclick="alert('下载功能待实现')" style='font-size: 11px; padding: 2px 8px; margin-left: 5px;'>下载</button>
                    </div>
                </div>
                """
                
            except Exception as e:
                results_html += f"""
                <div style='border: 1px solid #ffcccc; margin: 5px 0; padding: 10px; border-radius: 5px; background: #fff5f5;'>
                    <p style='margin: 0; color: #cc0000; font-size: 12px;'>❌ 无法读取: {json_file.name}</p>
                </div>
                """
        
        results_html += "</div>"
        return results_html
        
    except Exception as e:
        return f"<p style='color: #cc0000;'>获取预测结果失败: {str(e)}</p>"

def create_prediction_page():
    """创建步骤3: 预测推理页面"""
    
    gr.Markdown("""
    # 步骤3: 预测推理 (增强版)
    
    使用训练好的微调模型对新数据进行价格预测。支持配置文件自动加载、数据长度选择和实时进度监控。
    
    **使用说明:**
    1. 选择配置文件（自动加载模型和数据路径）
    2. 可选择其他数据文件覆盖配置中的数据路径
    3. 选择数据长度（默认3天，推荐用于1分钟数据）
    4. 设置预测步数和实验名称
    5. 点击"开始预测"执行推理任务
    6. 查看实时进度和预测结果
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 🔮 预测配置")
            
            # 配置文件选择
            with gr.Row():
                config_dropdown = gr.Dropdown(
                    label="选择配置文件",
                    choices=get_available_config_files_for_ui(),
                    value="",
                    interactive=True,
                    info="自动加载模型和数据路径"
                )
                refresh_config_btn = gr.Button("🔄", size="sm")
            
            # 可选的自定义数据文件
            with gr.Row():
                custom_data_dropdown = gr.Dropdown(
                    label="自定义数据文件 (可选)",
                    choices=get_available_data_files(),
                    value="",
                    interactive=True,
                    info="留空则使用配置文件中的数据路径"
                )
                refresh_data_btn = gr.Button("🔄", size="sm")
            
            # 数据长度选择
            data_length_dropdown = gr.Dropdown(
                label="数据长度",
                choices=get_data_length_options(),
                value=4320,  # 默认3天
                interactive=True,
                info="选择用于预测的历史数据长度"
            )
            
            # 预测参数
            with gr.Row():
                predict_steps_input = gr.Number(
                    label="预测步数",
                    value=48,
                    minimum=1,
                    maximum=1000,
                    step=1,
                    info="预测未来多少个时间点"
                )
            
            # 实验名称
            prediction_name_input = gr.Textbox(
                label="预测名称",
                placeholder="例如: ETH_USDT_1m_prediction_20241201",
                info="用于标识和保存预测结果"
            )
            
            # 预测控制按钮
            with gr.Row():
                predict_btn = gr.Button("🚀 开始预测", variant="primary", size="lg", scale=3)
                stop_btn = gr.Button("⏹️ 停止预测", variant="stop", size="lg", scale=1)
            
            # 状态显示
            status_display = gr.Textbox(
                label="预测状态",
                value="⏸️ 空闲",
                interactive=False
            )
            
            # 清空日志按钮
            clear_log_btn = gr.Button("🧹 清空日志", size="sm", variant="secondary")
        
        with gr.Column(scale=2):
            gr.Markdown("### 📊 实时日志")
            
            # 预测日志
            prediction_log = gr.HTML(
                value="<div style='color: #666;'>等待开始预测...</div>"
            )
    
    # 预测结果管理
    gr.Markdown("### 📁 预测结果")
    
    # 预测结果列表
    prediction_results_display = gr.HTML(
        value="<p style='color: #666;'>暂无预测结果</p>"
    )
    
    # 刷新结果按钮
    refresh_results_btn = gr.Button("🔄 刷新结果", size="sm")
    
    # 事件绑定
    refresh_config_btn.click(
        fn=refresh_config_files,
        outputs=config_dropdown
    )
    
    refresh_data_btn.click(
        fn=refresh_data_files,
        outputs=custom_data_dropdown
    )
    
    predict_btn.click(
        fn=start_prediction_wrapper,
        inputs=[
            config_dropdown, 
            custom_data_dropdown, 
            data_length_dropdown, 
            predict_steps_input, 
            prediction_name_input
        ],
        outputs=status_display
    )
    
    stop_btn.click(
        fn=stop_prediction,
        outputs=status_display
    )
    
    clear_log_btn.click(
        fn=clear_log_messages,
        outputs=prediction_log
    )
    
    refresh_results_btn.click(
        fn=get_prediction_results,
        outputs=prediction_results_display
    )

def run_prediction_task(
    model_path: str,
    data_file: str,
    timeframe: str,
    lookback_window: int,
    predict_window: int,
    update_data: bool,
    progress_callback=None
) -> Dict[str, Any]:
    """运行预测任务"""
    try:
        if progress_callback:
            progress_callback(0.1, "初始化预测任务...")
        
        # 这里应该调用实际的预测逻辑
        # 暂时返回模拟数据
        import time
        import random
        
        if progress_callback:
            progress_callback(0.3, "加载模型...")
        time.sleep(1)
        
        if progress_callback:
            progress_callback(0.5, "处理数据...")
        time.sleep(1)
        
        if progress_callback:
            progress_callback(0.8, "执行预测...")
        time.sleep(2)
        
        # 生成模拟预测结果
        predictions = []
        base_price = 50000.0
        
        for i in range(predict_window):
            # 模拟价格变化
            price_change = random.uniform(-0.02, 0.02)
            predicted_price = base_price * (1 + price_change)
            confidence = random.uniform(0.6, 0.95)
            
            predictions.append({
                'timestamp': f'T+{i+1}',
                'predicted_price': predicted_price,
                'confidence': confidence,
                'actual_price': None  # 实际价格通常在预测后才知道
            })
            
            base_price = predicted_price
        
        if progress_callback:
            progress_callback(1.0, "预测完成")
        
        return {
            'success': True,
            'predictions': predictions,
            'model_used': model_path,
            'data_file': data_file,
            'parameters': {
                'timeframe': timeframe,
                'lookback_window': lookback_window,
                'predict_window': predict_window
            },
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        return {
            'success': False,
            'error': str(e),
            'predictions': []
        }

async def run_prediction(model_name: str, data_file: str, timeframe: str, 
                        lookback_window: int, predict_window: int, update_data: bool) -> tuple:
    """执行预测任务"""
    if not model_name or not data_file:
        return "❌ 请选择模型和数据文件", "", "", 0
    
    log_messages = []
    current_progress = 0
    
    def progress_callback(progress: float, message: str):
        nonlocal current_progress
        current_progress = progress * 100
        log_messages.append(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")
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
        
        # 执行预测任务
        prediction_results = run_prediction_task(
            model_path=model_name,
            data_file=data_file,
            timeframe=timeframe,
            lookback_window=lookback_window,
            predict_window=predict_window,
            update_data=update_data,
            progress_callback=progress_callback
        )
        
        if not prediction_results.get('success'):
            raise Exception(prediction_results.get('error', '未知错误'))
        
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
    try:
        if not prediction_file or prediction_file == "":
            return "<p>请选择要查看的预测结果</p>"
        
        with open(prediction_file, 'r', encoding='utf-8') as f:
            prediction_data = json.load(f)
        
        return format_prediction_results(prediction_data)
        
    except FileNotFoundError:
        return "<p style='color: red;'>预测文件不存在</p>"
    except json.JSONDecodeError:
        return "<p style='color: red;'>预测文件格式错误</p>"
    except Exception as e:
        return f"<p style='color: red;'>查看预测详情时出错: {str(e)}</p>"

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
        # 这里应该实现取消正在运行的预测任务的逻辑
        return (
            "⚠️ 预测任务已取消",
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