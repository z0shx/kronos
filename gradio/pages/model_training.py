"""
Kronos Gradio - 真实模型微调页面
集成真实的 Kronos 微调功能，支持数据预处理、Tokenizer 和 Predictor 训练
"""
import gradio as gr
from pathlib import Path
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
import torch
import threading
import json
import os

from config.settings import app_settings
from utils.logger.logger import get_logger
from core.finetune import DataPreprocessor, TokenizerTrainer, PredictorTrainer, ModelManager

logger = get_logger("pages.model_training")

# 全局训练状态
training_state = {
    'active': False,
    'current_stage': '',
    'progress': 0.0,
    'log_messages': [],
    'trainer': None
}


def detect_available_devices() -> Dict[str, Any]:
    """检测可用的设备"""
    devices = {
        "cuda_available": torch.cuda.is_available(),
        "cuda_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cuda_devices": [],
        "default_device": "cpu"
    }
    
    if devices["cuda_available"]:
        devices["default_device"] = "cuda:0"
        for i in range(devices["cuda_count"]):
            device_name = torch.cuda.get_device_name(i)
            devices["cuda_devices"].append({
                "id": f"cuda:{i}",
                "name": device_name
            })
    
    return devices


def get_device_choices() -> List[str]:
    """获取设备选择列表"""
    devices = detect_available_devices()
    choices = ["auto", "cpu"]
    
    if devices["cuda_available"]:
        for device in devices["cuda_devices"]:
            choices.append(device["id"])
    
    return choices


def get_device_info() -> str:
    """获取设备信息显示"""
    devices = detect_available_devices()
    
    info_lines = []
    info_lines.append(f"🖥️ **设备状态**")
    
    if devices["cuda_available"]:
        info_lines.append(f"✅ CUDA 可用 ({devices['cuda_count']} 个设备)")
        for device in devices["cuda_devices"]:
            info_lines.append(f"   • {device['id']}: {device['name']}")
        info_lines.append(f"🎯 默认设备: {devices['default_device']}")
    else:
        info_lines.append("❌ CUDA 不可用")
        info_lines.append("🎯 默认设备: CPU")
    
    return "<br>".join(info_lines)


def clear_log_messages():
    """清空日志消息"""
    training_state['log_messages'] = []


def get_available_csv_files() -> List[Tuple[str, str]]:
    """获取可用的 CSV 数据文件列表"""
    csv_files = []
    
    # 搜索项目中的 CSV 文件
    project_root = Path("/home/zshx/code/Kronos")
    
    # 搜索路径
    search_paths = [
        project_root / "data",
        project_root / "data" / "processed_datasets", 
        project_root / "examples" / "data"
    ]
    
    for search_path in search_paths:
        if search_path.exists():
            for csv_file in search_path.rglob("*.csv"):
                # 排除预测结果文件
                if "prediction" not in csv_file.name.lower():
                    relative_path = csv_file.relative_to(project_root)
                    display_name = f"{relative_path.parent.name}/{csv_file.name}"
                    csv_files.append((display_name, str(csv_file)))
    
    # 按文件名排序
    csv_files.sort(key=lambda x: x[0])
    
    if not csv_files:
        csv_files = [("暂无可用的 CSV 文件", "")]
    
    return csv_files


def refresh_csv_files():
    """刷新 CSV 文件列表"""
    csv_files = get_available_csv_files()
    return gr.Dropdown(choices=csv_files)


def preview_csv_data(csv_file_path):
    """CSV 文件预览功能"""
    if not csv_file_path:
        return "<p style='color: #666;'>请选择 CSV 文件以预览数据...</p>"
    
    try:
        import pandas as pd
        df = pd.read_csv(csv_file_path)
        
        # 检查必需的列
        required_columns = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        file_name = Path(csv_file_path).name
        
        preview_html = f"""
        <div style="margin: 10px 0;">
            <h6>📊 数据概览</h6>
            <p><strong>文件名:</strong> {file_name}</p>
            <p><strong>数据行数:</strong> {len(df)}</p>
            <p><strong>列数:</strong> {len(df.columns)}</p>
            <p><strong>列名:</strong> {', '.join(df.columns.tolist())}</p>
        """
        
        if missing_columns:
            preview_html += f"""
            <p style="color: red;"><strong>⚠️ 缺少必需列:</strong> {', '.join(missing_columns)}</p>
            """
        else:
            preview_html += """
            <p style="color: green;"><strong>✅ 数据格式正确</strong></p>
            """
        
        # 显示前几行数据
        preview_html += f"""
            <h6>📋 数据预览 (前5行)</h6>
            {df.head().to_html(classes='table table-striped', table_id='data-preview')}
        </div>
        """
        
        return preview_html
        
    except Exception as e:
        return f"<p style='color: red;'>❌ 文件读取失败: {str(e)}</p>"


def get_training_types() -> List[str]:
    """获取训练类型选项"""
    return [
        "完整微调流程 (配置 + 数据准备 + 模型微调 + 回测)",
        "步骤1: 配置",
        "步骤2: 数据准备",
        "步骤3: 模型微调",
        "步骤4: 回测",
        "步骤1+2: 配置 + 数据准备",
        "步骤3+4: 模型微调 + 回测"
    ]


def refresh_models_display():
    """刷新模型显示"""
    try:
        model_manager = ModelManager()
        models = model_manager.list_models()
        table_data = model_manager.format_models_table(models)
        
        if not table_data:
            return "<p>暂无训练好的模型</p>"
        
        # 构建 HTML 表格
        table_html = """
        <table style="width: 100%; border-collapse: collapse; margin: 10px 0;">
            <thead>
                <tr style="background: #f8fafc;">
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: left;">模型名称</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">类型</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">创建时间</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">最佳损失</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">训练时长</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">状态</th>
                </tr>
            </thead>
            <tbody>
        """
        
        for row in table_data:
            table_html += f"""
                <tr>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; font-family: monospace;">{row[0]}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{row[1]}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{row[2]}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{row[3]}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{row[4]}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{row[5]}</td>
                </tr>
            """
        
        table_html += """
            </tbody>
        </table>
        """
        
        return table_html
        
    except Exception as e:
        logger.error(f"Failed to refresh models display: {e}")
        return f"<p>❌ 获取模型列表失败: {str(e)}</p>"


def add_log_message(message: str):
    """添加日志消息"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    training_state['log_messages'].append(f"[{timestamp}] {message}")
    # 保持最近100条日志
    if len(training_state['log_messages']) > 100:
        training_state['log_messages'] = training_state['log_messages'][-100:]


def get_current_log() -> str:
    """获取当前日志"""
    return "\n".join(training_state['log_messages'])


async def run_data_preprocessing(
    csv_file_path: str,
    progress_callback,
    log_callback
) -> Tuple[bool, str]:
    """运行 CSV 到 Qlib 数据转换和预处理"""
    try:
        log_callback("📊 开始 CSV 到 Qlib 数据转换...")
        
        if not csv_file_path:
            return False, "请上传 CSV 数据文件"
        
        # 检查文件是否存在
        if not Path(csv_file_path).exists():
            return False, f"数据文件不存在: {csv_file_path}"
        
        log_callback(f"📁 处理文件: {Path(csv_file_path).name}")
        
        # 使用我们创建的真实微调训练器
        from core.model_training.real_finetune_trainer import RealFinetuneTrainer
        
        trainer = RealFinetuneTrainer()
        
        # 执行 CSV 到 Qlib 数据转换
        log_callback("🔄 步骤1: CSV 数据转换为 Qlib 格式...")
        progress_callback(0.2)
        
        success, message, stats = await trainer.preprocess_csv_data(
            csv_path=csv_file_path,
            progress_callback=progress_callback,
            log_callback=log_callback
        )
        
        if not success:
            return False, f"CSV 到 Qlib 转换失败: {message}"
        
        log_callback("✅ CSV 到 Qlib 数据转换完成")
        progress_callback(1.0)
        return True, "数据预处理完成"
        
    except Exception as e:
        error_msg = f"数据预处理异常: {str(e)}"
        log_callback(f"❌ {error_msg}")
        return False, error_msg


async def run_tokenizer_training(
    epochs: int,
    learning_rate: float,
    batch_size: int,
    device: str,
    progress_callback,
    log_callback
) -> Tuple[bool, str, Optional[str]]:
    """运行 Tokenizer 训练"""
    try:
        trainer = TokenizerTrainer()
        training_state['trainer'] = trainer
        
        success, msg, results = await trainer.train(
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            device=device,
            progress_callback=progress_callback,
            log_callback=log_callback
        )
        
        if success and results:
            # 保存模型信息
            model_manager = ModelManager()
            model_name = f"tokenizer_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            model_manager.save_model_info(
                model_type='tokenizer',
                model_name=model_name,
                training_config={
                    'epochs': epochs,
                    'learning_rate': learning_rate,
                    'batch_size': batch_size,
                    'device': device
                },
                training_results=results,
                model_path=results.get('model_path', '')
            )
            
            return True, msg, results.get('model_path')
        
        return success, msg, None
        
    except Exception as e:
        error_msg = f"Tokenizer 训练失败: {str(e)}"
        logger.error(error_msg)
        return False, error_msg, None


async def run_predictor_training(
    epochs: int,
    learning_rate: float,
    batch_size: int,
    device: str,
    tokenizer_path: Optional[str],
    progress_callback,
    log_callback
) -> Tuple[bool, str, Optional[str]]:
    """运行 Predictor 训练"""
    try:
        trainer = PredictorTrainer()
        training_state['trainer'] = trainer
        
        success, msg, results = await trainer.train(
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            device=device,
            tokenizer_path=tokenizer_path,
            progress_callback=progress_callback,
            log_callback=log_callback
        )
        
        if success and results:
            # 保存模型信息
            model_manager = ModelManager()
            model_name = f"predictor_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            model_manager.save_model_info(
                model_type='predictor',
                model_name=model_name,
                training_config={
                    'epochs': epochs,
                    'learning_rate': learning_rate,
                    'batch_size': batch_size,
                    'device': device,
                    'tokenizer_path': tokenizer_path
                },
                training_results=results,
                model_path=results.get('model_path', '')
            )
            
            return True, msg, results.get('model_path')
        
        return success, msg, None
        
    except Exception as e:
        error_msg = f"Predictor 训练失败: {str(e)}"
        logger.error(error_msg)
        return False, error_msg, None


async def start_training(
    training_type: str,
    csv_file,
    learning_rate: float,
    batch_size: int,
    epochs: int,
    device: str
) -> str:
    """开始训练流程"""
    try:
        if training_state['active']:
            return "❌ 训练正在进行中，请等待完成或停止当前训练"
        
        # 检查 CSV 文件
        if not csv_file:
            return "❌ 请选择 CSV 数据文件"
        
        # 检查文件是否存在
        if not Path(csv_file).exists():
            return f"❌ CSV 文件不存在: {csv_file}"
        
        training_state['active'] = True
        training_state['log_messages'] = []
        training_state['progress'] = 0.0
        
        def progress_callback(progress: float, desc: str = ""):
            training_state['progress'] = progress
            training_state['current_stage'] = desc
        
        def log_callback(message: str):
            add_log_message(message)
        
        log_callback("🚀 开始 Kronos 真实微调训练...")
        log_callback(f"📋 训练类型: {training_type}")
        log_callback(f"📁 CSV 文件: {csv_file}")
        log_callback(f"🖥️ 训练设备: {device}")
        log_callback("=" * 50)
        
        # 使用新的 Kronos 微调管理器
        from core.model_training.kronos_finetune_manager import KronosFinetuneManager
        
        trainer = KronosFinetuneManager()
        training_state['trainer'] = trainer
        
        # 获取交易对符号（从 CSV 文件名提取）
        symbol = Path(csv_file).stem.split('_')[0] if '_' in Path(csv_file).stem else "UNKNOWN"
        
        # 根据训练类型执行相应步骤
        if "完整微调流程" in training_type:
            # 执行完整的四步骤流程
            training_state['current_stage'] = "执行完整微调流程..."
            log_callback("🚀 执行 Kronos 完整微调流程 (四个步骤)")
            
            success, msg, results = await trainer.run_complete_finetune_pipeline(
                symbol=symbol,
                csv_file_path=csv_file,
                progress_callback=progress_callback,
                log_callback=log_callback
            )
            
            if not success:
                training_state['active'] = False
                return f"❌ 完整微调流程失败: {msg}"
            
            log_callback("🎉 完整微调流程成功完成!")
            
        else:
            # 执行单独步骤
            if "配置" in training_type:
                training_state['current_stage'] = "配置中..."
                log_callback("🔧 步骤1: 配置")
                
                success, msg, config_result = await trainer.step_1_configuration(
                    symbol=symbol,
                    csv_file_path=csv_file,
                    progress_callback=progress_callback,
                    log_callback=log_callback
                )
                
                if not success:
                    training_state['active'] = False
                    return f"❌ 配置失败: {msg}"
                
                log_callback("✅ 配置完成")
            
            if "数据准备" in training_type:
                training_state['current_stage'] = "数据准备中..."
                log_callback("📊 步骤2: 数据准备")
                
                success, msg, data_result = await trainer.step_2_data_preparation(
                    progress_callback=progress_callback,
                    log_callback=log_callback
                )
                
                if not success:
                    training_state['active'] = False
                    return f"❌ 数据准备失败: {msg}"
                
                log_callback("✅ 数据准备完成")
            
            if "模型微调" in training_type:
                training_state['current_stage'] = "模型微调中..."
                log_callback("🤖 步骤3: 模型微调")
                
                success, msg, training_result = await trainer.step_3_model_finetuning(
                    progress_callback=progress_callback,
                    log_callback=log_callback
                )
                
                if not success:
                    training_state['active'] = False
                    return f"❌ 模型微调失败: {msg}"
                
                log_callback("✅ 模型微调完成")
            
            if "回测" in training_type:
                training_state['current_stage'] = "回测中..."
                log_callback("📈 步骤4: 回测")
                
                success, msg, backtest_result = await trainer.step_4_backtesting(
                    progress_callback=progress_callback,
                    log_callback=log_callback
                )
                
                if not success:
                    training_state['active'] = False
                    return f"❌ 回测失败: {msg}"
                
                log_callback("✅ 回测完成")
        
        training_state['active'] = False
        training_state['current_stage'] = "训练完成"
        training_state['progress'] = 1.0
        
        log_callback("=" * 50)
        log_callback("🎉 Kronos 微调训练全部完成!")
        log_callback("💡 您现在可以在预测页面使用微调后的模型进行预测")
        
        return "✅ 训练完成！请查看训练日志了解详细信息。"
        
    except Exception as e:
        training_state['active'] = False
        error_msg = f"❌ 训练失败: {str(e)}"
        logger.error(error_msg)
        add_log_message(error_msg)
        return error_msg


def stop_training():
    """停止训练"""
    if training_state['active'] and training_state['trainer']:
        training_state['trainer'].stop_training()
        training_state['active'] = False
        training_state['current_stage'] = "训练已停止"
        add_log_message("⏹️ 训练已被用户停止")
        return "✅ 训练已停止"
    return "ℹ️ 当前没有正在进行的训练"


def get_training_status():
    """获取训练状态"""
    if training_state['active']:
        return f"🔄 {training_state['current_stage']} ({training_state['progress']:.1%})"
    else:
        return "⏸️ 空闲"


def create_model_training_page():
    """创建模型训练页面"""
    
    with gr.Column():
        gr.HTML("""
        <div class="page-container">
            <h2>🤖 Kronos 微调训练</h2>
            <p>按照 Kronos 标准微调流程，分为四个步骤：<strong>配置</strong> → <strong>数据准备</strong> → <strong>模型微调</strong> → <strong>回测</strong>。支持单步执行或完整流程。</p>
        </div>
        """)
        
        with gr.Row():
            # 左侧：训练配置
            with gr.Column(scale=1):
                gr.HTML("<h3>⚙️ 训练配置</h3>")
                
                # 训练类型选择
                training_type = gr.Dropdown(
                    choices=get_training_types(),
                    value=get_training_types()[0],
                    label="训练类型",
                    info="选择要执行的训练步骤"
                )
                
                # 数据配置
                with gr.Group():
                    gr.HTML("<h4>📊 数据配置</h4>")
                    
                    # CSV 文件选择
                    gr.HTML("<p style='color: #666; margin: 5px 0;'>选择已下载的 CSV 数据文件 (来自步骤 0 的数据下载)</p>")
                    csv_file = gr.Dropdown(
                        choices=get_available_csv_files(),
                        value=get_available_csv_files()[0][1] if get_available_csv_files() else "",
                        label="选择 CSV 数据文件",
                        info="选择要用于微调的 CSV 数据文件"
                    )
                    
                    # 刷新 CSV 文件列表按钮
                    refresh_csv_btn = gr.Button("🔄 刷新 CSV 文件列表", variant="secondary", size="sm")
                    
                    # 数据预览区域
                    with gr.Group():
                        gr.HTML("<h5>📋 数据预览</h5>")
                        data_preview = gr.HTML(
                            value="<p style='color: #666;'>请选择 CSV 文件以预览数据...</p>",
                            label="数据预览"
                        )
                
                # 训练参数
                with gr.Group():
                    gr.HTML("<h4>🎛️ 训练参数</h4>")
                    
                    # 设备选择
                    device_selection = gr.Dropdown(
                        choices=get_device_choices(),
                        value="auto",
                        label="训练设备",
                        info="选择用于训练的设备"
                    )
                    
                    learning_rate = gr.Slider(
                        minimum=1e-6,
                        maximum=1e-2,
                        value=1e-4,
                        step=1e-6,
                        label="学习率",
                        info="模型训练的学习率"
                    )
                    
                    batch_size = gr.Slider(
                        minimum=1,
                        maximum=64,
                        value=16,
                        step=1,
                        label="批次大小",
                        info="每个训练批次的样本数量"
                    )
                    
                    epochs = gr.Slider(
                        minimum=1,
                        maximum=200,
                        value=50,
                        step=1,
                        label="训练轮数",
                        info="模型训练的总轮数"
                    )
                
                # 控制按钮
                with gr.Row():
                    train_btn = gr.Button(
                        "🚀 开始训练",
                        variant="primary",
                        size="lg"
                    )
                    stop_btn = gr.Button(
                        "⏹️ 停止训练",
                        variant="stop",
                        size="lg"
                    )
                
                # 刷新按钮
                with gr.Row():
                    refresh_device_btn = gr.Button("🔄 刷新设备", variant="secondary")
            
            # 右侧：训练监控和模型管理
            with gr.Column(scale=1):
                gr.HTML("<h3>📊 训练监控</h3>")
                
                # 训练状态
                training_status = gr.HTML(
                    value="⏸️ 空闲",
                    label="训练状态"
                )
                
                # 训练日志
                training_log = gr.Textbox(
                    label="训练日志",
                    lines=12,
                    interactive=False,
                    placeholder="点击开始训练按钮开始...",
                    max_lines=12
                )
                
                gr.HTML("<h3>🗂️ 模型管理</h3>")
                
                # 刷新模型按钮
                refresh_models_btn = gr.Button("🔄 刷新模型列表", variant="secondary")
                
                # 模型列表
                models_display = gr.HTML(
                    value=refresh_models_display(),
                    label="已训练的模型"
                )
        
        # 设备信息显示
        device_info_display = gr.HTML(
            value=get_device_info(),
            label="设备信息"
        )
        
        # 训练说明
        gr.HTML("""
        <div class="page-container" style="margin-top: 20px;">
            <h3>📋 训练说明</h3>
            <ul style="margin: 15px 0; padding-left: 20px;">
                <li><strong>完整微调流程</strong>: 包含 CSV 到 Qlib 数据转换、Tokenizer 微调和 Predictor 微调三个步骤</li>
                <li><strong>CSV 数据要求</strong>: 需包含 date, symbol, open, high, low, close, volume 字段</li>
                <li><strong>数据转换</strong>: 自动将 CSV 数据转换为 Qlib 格式，兼容 Kronos 微调流程</li>
                <li><strong>Tokenizer 微调</strong>: 基于 finetune/train_tokenizer.py 实现</li>
                <li><strong>Predictor 微调</strong>: 基于 finetune/train_predictor.py 实现</li>
                <li><strong>模型保存</strong>: 训练完成的模型自动保存并可在预测页面使用</li>
                <li><strong>实时监控</strong>: 支持实时查看训练进度和日志</li>
            </ul>
        </div>
        """)
        
        # CSV 文件预览功能
        def preview_csv_data(csv_file_path):
            if not csv_file_path:
                return "<p style='color: #666;'>请选择 CSV 文件以预览数据...</p>"
            
            try:
                import pandas as pd
                df = pd.read_csv(csv_file_path)
                
                # 检查必需的列
                required_columns = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume']
                missing_columns = [col for col in required_columns if col not in df.columns]
                
                file_name = Path(csv_file_path).name
                
                preview_html = f"""
                <div style="margin: 10px 0;">
                    <h6>📊 数据概览</h6>
                    <p><strong>文件名:</strong> {file_name}</p>
                    <p><strong>数据行数:</strong> {len(df)}</p>
                    <p><strong>列数:</strong> {len(df.columns)}</p>
                    <p><strong>列名:</strong> {', '.join(df.columns.tolist())}</p>
                """
                
                if missing_columns:
                    preview_html += f"""
                    <p style="color: red;"><strong>⚠️ 缺少必需列:</strong> {', '.join(missing_columns)}</p>
                    """
                else:
                    preview_html += """
                    <p style="color: green;"><strong>✅ 数据格式正确</strong></p>
                    """
                
                # 显示前几行数据
                preview_html += f"""
                    <h6>📋 数据预览 (前5行)</h6>
                    {df.head().to_html(classes='table table-striped', table_id='data-preview')}
                </div>
                """
                
                return preview_html
                
            except Exception as e:
                return f"<p style='color: red;'>❌ 文件读取失败: {str(e)}</p>"
        
        csv_file.change(
            fn=preview_csv_data,
            inputs=csv_file,
            outputs=data_preview
        )
        
        refresh_csv_btn.click(
            fn=refresh_csv_files,
            outputs=csv_file
        )
        
        # 训练事件
        train_btn.click(
            fn=start_training,
            inputs=[
                training_type, csv_file,
                learning_rate, batch_size, epochs, device_selection
            ],
            outputs=gr.Textbox(visible=False)  # 隐藏输出，使用日志显示
        )
        
        # 停止训练事件
        stop_btn.click(
            fn=stop_training,
            outputs=gr.Textbox(visible=False)
        )
        
        refresh_device_btn.click(
            fn=lambda: [gr.Dropdown(choices=get_device_choices()), gr.HTML(value=get_device_info())],
            outputs=[device_selection, device_info_display]
        )
        
        refresh_models_btn.click(
            fn=refresh_models_display,
            outputs=models_display
        )
        
        # 定期更新训练状态和日志
        def update_training_info():
            status = get_training_status()
            log = get_current_log()
            return status, log
        
        # 每2秒更新一次状态
        gr.Timer(2.0).tick(
            fn=update_training_info,
            outputs=[training_status, training_log]
        )