"""
Kronos 简化版 - 微调训练页面
集成 finetune_csv/ 流程，支持智能文件选择和完整的微调训练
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
import yaml
import subprocess
import sys

from config.settings import app_settings
from utils.logger.logger import get_logger

logger = get_logger("pages.model_training")

# 全局训练状态
training_state = {
    'active': False,
    'current_stage': '',
    'progress': 0.0,
    'log_messages': [],
    'trainer': None,
    'training_process': None,  # 新增：存储训练进程对象
    # 新增字段
    'exp_name': '',
    'csv_file_path': '',
    'tokenizer_epochs': 0,
    'basemodel_epochs': 0,
    'current_epoch': 0,
    'total_epochs': 0,
    'current_step': 0,
    'total_steps': 0,
    'learning_rate': 0.0,
    'start_time': None,
    'stage_start_time': None,
    'estimated_completion_time': None,
    'training_losses': [],  # 存储训练loss数据
    'validation_losses': [],  # 存储验证loss数据
    'tokenizer_losses': [],  # Tokenizer训练loss
    'basemodel_losses': [],  # Basemodel训练loss
    'current_loss': 0.0,
    'best_loss': float('inf'),
    'vq_loss': 0.0,
    'recon_loss_pre': 0.0,
    'recon_loss_all': 0.0
}


def get_auto_device() -> str:
    """自动检测并返回最佳设备"""
    if torch.cuda.is_available():
        return "cuda:0"
    else:
        return "cpu"



def clear_log_messages():
    """清空日志消息"""
    training_state['log_messages'] = []


def create_config_file(csv_file_path: str, exp_name: str, tokenizer_epochs: int, 
                      basemodel_epochs: int, batch_size: int, learning_rate: float,
                      date_range_type: str = "最近90天", start_date: str = "", end_date: str = "") -> str:
    """创建配置文件"""
    try:
        # 项目根目录
        project_root = Path("/home/zshx/code/Kronos")
        
        # 配置文件保存路径
        config_dir = project_root / "finetune_csv" / "configs"
        config_dir.mkdir(exist_ok=True)
        
        config_file = config_dir / f"config_{exp_name}.yaml"
        
        # 处理日期范围
        date_filter_config = {}
        if date_range_type == "最近90天":
            from datetime import datetime, timedelta
            end_dt = datetime.now()
            start_dt = end_dt - timedelta(days=90)
            date_filter_config = {
                'use_date_filter': True,
                'start_date': start_dt.strftime('%Y-%m-%d'),
                'end_date': end_dt.strftime('%Y-%m-%d')
            }
        elif date_range_type == "自定义区间":
            if start_date and end_date:
                date_filter_config = {
                    'use_date_filter': True,
                    'start_date': start_date,
                    'end_date': end_date
                }
            else:
                date_filter_config = {'use_date_filter': False}
        else:  # 全部数据
            date_filter_config = {'use_date_filter': False}

        # 配置内容
        config = {
            'data': {
                'data_path': str(csv_file_path),
                'lookback_window': 512,
                'predict_window': 48,
                'max_context': 512,
                'clip': 5.0,
                'train_ratio': 0.9,
                'val_ratio': 0.1,
                'test_ratio': 0.0,
                **date_filter_config  # 添加日期过滤配置
            },
            'training': {
                'tokenizer_epochs': tokenizer_epochs,
                'basemodel_epochs': basemodel_epochs,
                'batch_size': batch_size,
                'log_interval': 50,
                'num_workers': 6,
                'seed': 42,
                'tokenizer_learning_rate': learning_rate,
                'predictor_learning_rate': learning_rate / 200,  # 预测器学习率通常更小
                'adam_beta1': 0.9,
                'adam_beta2': 0.95,
                'adam_weight_decay': 0.1,
                'accumulation_steps': 1
            },
            'model_paths': {
                'pretrained_tokenizer': "NeoQuasar/Kronos-Tokenizer-base",
                'pretrained_predictor': "NeoQuasar/Kronos-base",
                'exp_name': exp_name,
                'base_path': str(project_root / "finetune_csv" / "checkpoints"),
                'base_save_path': "",
                'finetuned_tokenizer': "",
                'tokenizer_save_name': "tokenizer",
                'basemodel_save_name': "basemodel"
            },
            'experiment': {
                'name': "kronos_custom_finetune",
                'description': f"Custom finetune for {exp_name}",
                'use_comet': False,
                'train_tokenizer': True,
                'train_basemodel': True,
                'skip_existing': False
            },
            'device': {
                'use_cuda': torch.cuda.is_available(),
                'device_id': 0
            }
        }
        
        # 保存配置文件
        with open(config_file, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        logger.info(f"配置文件已创建: {config_file}")
        return str(config_file)
        
    except Exception as e:
        logger.error(f"创建配置文件失败: {e}")
        raise


def run_finetune_training(config_file_path: str) -> Tuple[bool, str]:
    """运行 finetune_csv 训练"""
    try:
        project_root = Path("/home/zshx/code/Kronos")
        train_script = project_root / "finetune_csv" / "train_sequential.py"
        
        if not train_script.exists():
            return False, f"训练脚本不存在: {train_script}"
        
        # 构建命令
        cmd = [
            sys.executable, str(train_script),
            "--config", config_file_path
        ]
        
        add_log_message(f"开始执行训练命令: {' '.join(cmd)}")
        
        # 运行训练
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(project_root),
            bufsize=1,
            universal_newlines=True
        )
        
        # 保存进程对象到全局状态
        training_state['training_process'] = process
        
        # 实时读取输出
        for line in process.stdout:
            line = line.strip()
            if line:
                add_log_message(line)
            
            # 检查是否被停止
            if not training_state['active']:
                add_log_message("⏹️ 检测到停止信号，正在终止训练进程...")
                break
        
        # 等待完成
        return_code = process.wait()
        
        if return_code == 0:
            add_log_message("✅ 训练完成！")
            return True, "训练成功完成"
        else:
            add_log_message(f"❌ 训练失败，退出码: {return_code}")
            return False, f"训练失败，退出码: {return_code}"
            
    except Exception as e:
        error_msg = f"训练执行异常: {str(e)}"
        add_log_message(f"❌ {error_msg}")
        return False, error_msg


def get_available_csv_files() -> List[Tuple[str, str]]:
    """获取可用的 CSV 数据文件列表，优先显示 data/raw/ 目录下的文件"""
    csv_files = []
    
    # 项目根目录
    project_root = Path("/home/zshx/code/Kronos")
    
    # 优先搜索 data/raw/ 目录（步骤1下载的数据）
    raw_data_path = project_root / "data" / "raw"
    
    if raw_data_path.exists():
        for csv_file in raw_data_path.glob("*.csv"):
            try:
                # 验证文件
                if not csv_file.exists() or csv_file.stat().st_size == 0:
                    continue
                
                # 解析新格式文件名：{交易对}_{颗粒度}_{时间戳}.csv
                file_name = csv_file.stem
                parts = file_name.split('_')
                
                if len(parts) >= 3:
                    trading_pair = parts[0]
                    granularity = parts[1] 
                    timestamp = parts[2]
                    
                    # 转换时间戳为可读格式
                    try:
                        dt = datetime.fromtimestamp(int(timestamp))
                        date_str = dt.strftime("%Y-%m-%d %H:%M")
                    except:
                        date_str = timestamp
                    
                    display_name = f"📊 {trading_pair} ({granularity}) - {date_str}"
                    csv_files.append((display_name, str(csv_file)))
                else:
                    # 兼容旧格式
                    display_name = f"📁 {csv_file.name}"
                    csv_files.append((display_name, str(csv_file)))
                        
            except Exception as e:
                logger.error(f"处理CSV文件时出错 {csv_file}: {e}")
                continue
    
    # 如果 data/raw/ 没有文件，搜索其他位置
    if not csv_files:
        search_paths = [
            project_root / "data",
            project_root / "finetune_csv" / "data"
        ]
        
        for search_path in search_paths:
            if search_path.exists():
                for csv_file in search_path.rglob("*.csv"):
                    try:
                        if csv_file.exists() and csv_file.stat().st_size > 0:
                            if "prediction" not in csv_file.name.lower():
                                relative_path = csv_file.relative_to(project_root)
                                display_name = f"📁 {relative_path}"
                                csv_files.append((display_name, str(csv_file)))
                    except Exception as e:
                        continue
    
    # 按时间戳倒序排序（最新的在前）
    csv_files.sort(key=lambda x: x[0], reverse=True)
    
    if not csv_files:
        csv_files = [("暂无可用的 CSV 文件", "")]
        logger.info("未找到任何有效的CSV文件")
    else:
        logger.info(f"找到 {len(csv_files)} 个有效的CSV文件")
    
    return csv_files


def refresh_csv_files():
    """刷新 CSV 文件列表"""
    csv_files = get_available_csv_files()
    return gr.Dropdown(choices=csv_files)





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


def toggle_custom_date_visibility(date_range_type):
    """根据日期范围类型控制自定义日期输入框的显示"""
    if date_range_type == "自定义区间":
        return gr.update(visible=True)
    else:
        return gr.update(visible=False)

def get_button_states():
    """获取按钮状态"""
    is_training = training_state['active']
    
    if is_training:
        # 训练中：开始按钮变为停止按钮，停止按钮隐藏
        start_btn_update = gr.update(
            value="⏹️ 停止训练", 
            variant="stop",
            interactive=True
        )
        stop_btn_update = gr.update(visible=False)
    else:
        # 未训练：显示开始按钮，停止按钮隐藏
        start_btn_update = gr.update(
            value="🚀 开始微调训练", 
            variant="primary",
            interactive=True
        )
        stop_btn_update = gr.update(visible=False)
    
    return start_btn_update, stop_btn_update

def get_progress_states():
    """获取双进度条状态"""
    current_epoch = training_state.get('current_epoch', 0)
    total_epochs = training_state.get('total_epochs', 1)
    current_step = training_state.get('current_step', 0)
    total_steps = training_state.get('total_steps', 1)
    
    # 当前epoch进度 (基于steps) - 转换为百分比
    if total_steps > 0:
        epoch_progress_value = min((current_step / total_steps) * 100, 100.0)
    else:
        epoch_progress_value = 0.0
    
    # 总体训练进度 (基于epochs) - 转换为百分比
    if total_epochs > 0:
        total_progress_value = min((current_epoch / total_epochs) * 100, 100.0)
    else:
        total_progress_value = 0.0
    
    # 构建进度条显示文本
    epoch_text = f"Epoch {current_epoch}/{total_epochs} - Step {current_step}/{total_steps}"
    total_text = f"总进度: {current_epoch}/{total_epochs} epochs ({total_progress_value:.1f}%)"
    
    return (
        gr.update(value=epoch_progress_value, label=f"当前Epoch进度 - {epoch_text}"),
        gr.update(value=total_progress_value, label=f"总体训练进度 - {total_text}")
    )

def handle_training_button_click(
    csv_file_path: str,
    exp_name: str,
    tokenizer_epochs: int,
    basemodel_epochs: int,
    batch_size: int,
    learning_rate: float,
    date_range_type: str = "最近90天",
    start_date: str = "",
    end_date: str = ""
):
    """统一处理训练按钮点击事件"""
    is_training = training_state['active']
    
    if is_training:
        # 当前正在训练，执行停止操作
        result = stop_training()
        # 返回结果和更新后的按钮状态
        start_btn_update, stop_btn_update = get_button_states()
        return result, start_btn_update, stop_btn_update
    else:
        # 当前未训练，执行开始操作
        result = start_training(
            csv_file_path, exp_name, tokenizer_epochs, basemodel_epochs,
            batch_size, learning_rate, date_range_type, start_date, end_date
        )
        # 返回结果和更新后的按钮状态
        start_btn_update, stop_btn_update = get_button_states()
        return result, start_btn_update, stop_btn_update


def parse_loss_from_log(message: str):
    """从日志消息中解析loss数据"""
    import re
    
    # 解析详细训练信息 (格式: "[Epoch 1/5, Step 1950/43714] LR: 0.000283, Loss: -0.0320")
    detailed_pattern = r'\[Epoch\s+(\d+)/(\d+),\s+Step\s+(\d+)/(\d+)\]\s+LR:\s+([\d.e-]+),\s+Loss:\s+([-\d.e]+)'
    detailed_match = re.search(detailed_pattern, message)
    if detailed_match:
        current_epoch = int(detailed_match.group(1))
        total_epochs = int(detailed_match.group(2))
        current_step = int(detailed_match.group(3))
        total_steps = int(detailed_match.group(4))
        learning_rate = float(detailed_match.group(5))
        loss_value = float(detailed_match.group(6))
        
        # 更新训练状态
        training_state['current_epoch'] = current_epoch
        training_state['total_epochs'] = total_epochs
        training_state['current_step'] = current_step
        training_state['total_steps'] = total_steps
        training_state['learning_rate'] = learning_rate
        training_state['current_loss'] = loss_value
        
        # 计算详细进度
        epoch_progress = (current_epoch - 1) / total_epochs
        step_progress = current_step / total_steps / total_epochs
        total_progress = epoch_progress + step_progress
        
        # 根据训练阶段调整进度
        if 'tokenizer' in training_state['current_stage'].lower():
            training_state['progress'] = 0.2 + (total_progress * 0.4)
        elif 'basemodel' in training_state['current_stage'].lower() or 'predictor' in training_state['current_stage'].lower():
            training_state['progress'] = 0.6 + (total_progress * 0.4)
        
        # 存储训练loss数据
        training_state['training_losses'].append({
            'epoch': current_epoch,
            'step': current_step,
            'loss': loss_value,
            'lr': learning_rate,
            'timestamp': datetime.now().isoformat(),
            'stage': training_state['current_stage']
        })
        
        # 更新最佳loss
        if loss_value < training_state['best_loss']:
            training_state['best_loss'] = loss_value
        
        # 更新预计完成时间
        training_state['estimated_completion_time'] = estimate_completion_time()
        return
    
    # 解析VQ Loss (格式: "- VQ Loss: -0.0716")
    vq_loss_pattern = r'-\s+VQ\s+Loss:\s+([-\d.e]+)'
    vq_match = re.search(vq_loss_pattern, message)
    if vq_match:
        vq_loss = float(vq_match.group(1))
        training_state['vq_loss'] = vq_loss
        return
    
    # 解析Recon Loss (格式: "- Recon Loss Pre: 0.0051" 或 "- Recon Loss All: 0.0030")
    recon_loss_pattern = r'-\s+Recon\s+Loss\s+(Pre|All):\s+([\d.e]+)'
    recon_match = re.search(recon_loss_pattern, message)
    if recon_match:
        recon_type = recon_match.group(1).lower()
        recon_loss = float(recon_match.group(2))
        training_state[f'recon_loss_{recon_type}'] = recon_loss
        return
    
    # 解析训练loss (格式: "Loss: 0.1234" 或 "Training Loss: 0.1234")
    train_loss_pattern = r'(?:Training\s+)?Loss:\s*([-\d.e]+)'
    train_match = re.search(train_loss_pattern, message, re.IGNORECASE)
    if train_match:
        loss_value = float(train_match.group(1))
        training_state['current_loss'] = loss_value
        training_state['training_losses'].append({
            'epoch': training_state['current_epoch'],
            'step': training_state['current_step'],
            'loss': loss_value,
            'timestamp': datetime.now().isoformat(),
            'stage': training_state['current_stage']
        })
        if loss_value < training_state['best_loss']:
            training_state['best_loss'] = loss_value
    
    # 解析验证loss (格式: "Validation Loss: 0.1234")
    val_loss_pattern = r'Validation\s+Loss:\s*([-\d.e]+)'
    val_match = re.search(val_loss_pattern, message, re.IGNORECASE)
    if val_match:
        loss_value = float(val_match.group(1))
        training_state['validation_losses'].append({
            'epoch': training_state['current_epoch'],
            'step': training_state['current_step'],
            'loss': loss_value,
            'timestamp': datetime.now().isoformat(),
            'stage': training_state['current_stage']
        })
    
    # 解析epoch信息 (格式: "Epoch 1/10" 或 "--- Epoch 1/10 Summary ---")
    epoch_pattern = r'Epoch\s+(\d+)/(\d+)'
    epoch_match = re.search(epoch_pattern, message)
    if epoch_match:
        current_epoch = int(epoch_match.group(1))
        total_epochs = int(epoch_match.group(2))
        training_state['current_epoch'] = current_epoch
        training_state['total_epochs'] = total_epochs
        
        # 更新进度
        if 'tokenizer' in training_state['current_stage'].lower():
            # Tokenizer阶段进度 (占总进度的40%)
            stage_progress = current_epoch / total_epochs
            training_state['progress'] = 0.2 + (stage_progress * 0.4)
        elif 'basemodel' in training_state['current_stage'].lower() or 'predictor' in training_state['current_stage'].lower():
            # Basemodel阶段进度 (占总进度的40%)
            stage_progress = current_epoch / total_epochs
            training_state['progress'] = 0.6 + (stage_progress * 0.4)


def estimate_completion_time():
    """估算训练完成时间"""
    if not training_state['start_time'] or training_state['progress'] <= 0:
        return None
    
    elapsed_time = datetime.now() - training_state['start_time']
    if training_state['progress'] > 0:
        total_estimated_time = elapsed_time / training_state['progress']
        remaining_time = total_estimated_time - elapsed_time
        completion_time = datetime.now() + remaining_time
        return completion_time
    return None


def add_log_message(message: str):
    """添加日志消息"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    training_state['log_messages'].append(f"[{timestamp}] {message}")
    
    # 解析日志中的loss数据
    parse_loss_from_log(message)
    
    # 保持最近100条日志
    if len(training_state['log_messages']) > 100:
        training_state['log_messages'] = training_state['log_messages'][-100:]


def get_current_log() -> str:
    """获取当前日志"""
    return "\n".join(training_state['log_messages'])


def get_log_messages() -> str:
    """获取日志消息HTML格式，支持自动滚动"""
    if not training_state['log_messages']:
        return "<div style='color: #666; padding: 10px;'>等待开始训练...</div>"
    
    # 构建HTML，包含自动滚动功能
    html = """
    <div id="training-logs" style="
        font-family: 'Courier New', monospace; 
        font-size: 12px; 
        line-height: 1.4; 
        background: #f8f9fa; 
        border: 1px solid #e9ecef; 
        border-radius: 4px; 
        padding: 10px; 
        max-height: 400px; 
        overflow-y: auto;
        white-space: pre-wrap;
    ">
    """
    
    # 只显示最近50条日志
    recent_logs = training_state['log_messages'][-50:]
    for msg in recent_logs:
        # 根据消息类型添加不同的样式
        if "❌" in msg or "失败" in msg or "错误" in msg:
            color = "#dc3545"  # 红色
        elif "✅" in msg or "完成" in msg or "成功" in msg:
            color = "#28a745"  # 绿色
        elif "📝" in msg or "🎯" in msg or "🚀" in msg:
            color = "#007bff"  # 蓝色
        elif "⚙️" in msg or "📊" in msg:
            color = "#6c757d"  # 灰色
        else:
            color = "#212529"  # 默认黑色
        
        html += f'<div style="color: {color}; margin: 2px 0;">{msg}</div>'
    
    html += """
    </div>
    <script>
        // 自动滚动到底部
        setTimeout(function() {
            var logsDiv = document.getElementById('training-logs');
            if (logsDiv) {
                logsDiv.scrollTop = logsDiv.scrollHeight;
            }
        }, 100);
    </script>
    """
    
    return html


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


def start_training(
    csv_file_path: str,
    exp_name: str,
    tokenizer_epochs: int,
    basemodel_epochs: int,
    batch_size: int,
    learning_rate: float,
    date_range_type: str = "最近90天",
    start_date: str = "",
    end_date: str = ""
) -> str:
    """开始训练流程"""
    try:
        if training_state['active']:
            return "❌ 训练正在进行中，请等待完成或停止当前训练"
        
        if not csv_file_path:
            return "❌ 请选择CSV数据文件"
        
        # 如果实验名称为空，自动从文件名提取
        if not exp_name.strip():
            # 从文件路径提取文件名（不含扩展名）
            file_name = Path(csv_file_path).stem
            exp_name = file_name
            add_log_message(f"💡 自动设置实验名称为: {exp_name}")
        
        # 验证实验名称
        if not exp_name.strip():
            return "❌ 无法确定实验名称"
        
        # 设置训练状态
        training_state['active'] = True
        training_state['current_stage'] = '准备训练'
        training_state['progress'] = 0.0
        training_state['exp_name'] = exp_name
        training_state['csv_file_path'] = csv_file_path
        training_state['tokenizer_epochs'] = tokenizer_epochs
        training_state['basemodel_epochs'] = basemodel_epochs
        training_state['current_epoch'] = 0
        training_state['total_epochs'] = tokenizer_epochs + basemodel_epochs
        training_state['start_time'] = datetime.now()
        training_state['stage_start_time'] = datetime.now()
        training_state['estimated_completion_time'] = None
        training_state['training_losses'] = []
        training_state['validation_losses'] = []
        training_state['tokenizer_losses'] = []
        training_state['basemodel_losses'] = []
        training_state['current_loss'] = 0.0
        training_state['best_loss'] = float('inf')
        clear_log_messages()
        
        add_log_message("🚀 开始微调训练流程...")
        add_log_message(f"📊 数据文件: {csv_file_path}")
        add_log_message(f"🏷️ 实验名称: {exp_name}")
        add_log_message(f"⚙️ 训练参数: Tokenizer轮数={tokenizer_epochs}, Basemodel轮数={basemodel_epochs}")
        add_log_message(f"⚙️ 批次大小={batch_size}, 学习率={learning_rate}")
        
        def training_thread():
            try:
                # 步骤1: 创建配置文件
                training_state['current_stage'] = '创建配置文件'
                training_state['progress'] = 0.1
                add_log_message("📝 步骤1: 创建配置文件...")
                
                config_file = create_config_file(
                    csv_file_path, exp_name, tokenizer_epochs, 
                    basemodel_epochs, batch_size, learning_rate,
                    date_range_type, start_date, end_date
                )
                add_log_message(f"✅ 配置文件已创建: {config_file}")
                
                # 步骤2: 运行训练
                training_state['current_stage'] = '执行训练'
                training_state['progress'] = 0.2
                add_log_message("🎯 步骤2: 开始执行训练...")
                
                success, message = run_finetune_training(config_file)
                
                if success:
                    training_state['current_stage'] = '训练完成'
                    training_state['progress'] = 1.0
                    add_log_message("🎉 训练流程全部完成！")
                    add_log_message("💡 提示: 训练好的模型已保存到 finetune_csv/checkpoints/ 目录")
                    add_log_message("📈 您可以在步骤3（预测推理）中使用训练好的模型")
                else:
                    training_state['current_stage'] = '训练失败'
                    add_log_message(f"❌ 训练失败: {message}")
                
            except Exception as e:
                training_state['current_stage'] = '训练异常'
                add_log_message(f"❌ 训练异常: {str(e)}")
            finally:
                training_state['active'] = False
                training_state['training_process'] = None
        
        # 启动训练线程
        thread = threading.Thread(target=training_thread)
        thread.daemon = True
        thread.start()
        
        return "✅ 训练已开始，请查看实时日志..."
        
    except Exception as e:
        training_state['active'] = False
        error_msg = f"启动训练失败: {str(e)}"
        add_log_message(f"❌ {error_msg}")
        return f"❌ {error_msg}"


def stop_training() -> str:
    """停止训练"""
    try:
        if not training_state['active']:
            return "❌ 当前没有正在进行的训练"
        
        # 设置停止标志
        training_state['active'] = False
        training_state['current_stage'] = '正在停止'
        add_log_message("⏹️ 训练停止请求已发出，正在终止进程...")
        
        # 终止训练进程
        if training_state['training_process']:
            try:
                import psutil
                import signal
                
                process = training_state['training_process']
                
                # 获取进程及其子进程
                try:
                    parent = psutil.Process(process.pid)
                    children = parent.children(recursive=True)
                    
                    # 先尝试优雅地终止子进程
                    for child in children:
                        try:
                            child.terminate()
                            add_log_message(f"🔄 终止子进程 PID: {child.pid}")
                        except psutil.NoSuchProcess:
                            pass
                    
                    # 终止主进程
                    parent.terminate()
                    add_log_message(f"🔄 终止主进程 PID: {parent.pid}")
                    
                    # 等待进程结束
                    try:
                        parent.wait(timeout=5)
                        add_log_message("✅ 进程已优雅终止")
                    except psutil.TimeoutExpired:
                        # 如果优雅终止失败，强制杀死
                        add_log_message("⚠️ 优雅终止超时，强制杀死进程...")
                        for child in children:
                            try:
                                child.kill()
                            except psutil.NoSuchProcess:
                                pass
                        parent.kill()
                        add_log_message("💀 进程已强制终止")
                        
                except psutil.NoSuchProcess:
                    add_log_message("ℹ️ 进程已不存在")
                except Exception as proc_error:
                    add_log_message(f"⚠️ 进程终止异常: {str(proc_error)}")
                    # 备用方法：直接终止subprocess
                    try:
                        process.terminate()
                        process.wait(timeout=5)
                    except:
                        process.kill()
                
                # 清理CUDA缓存
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        add_log_message("🧹 已清理CUDA缓存")
                except:
                    pass
                    
            except ImportError:
                # 如果没有psutil，使用基本方法
                add_log_message("⚠️ psutil未安装，使用基本终止方法")
                try:
                    training_state['training_process'].terminate()
                    training_state['training_process'].wait(timeout=5)
                except:
                    training_state['training_process'].kill()
            
            training_state['training_process'] = None
        
        training_state['current_stage'] = '已停止'
        add_log_message("✅ 训练已完全停止")
        
        return "✅ 训练已停止"
        
    except Exception as e:
        add_log_message(f"❌ 停止训练异常: {str(e)}")
        return f"❌ 停止训练失败: {str(e)}"


def get_training_status() -> str:
    """获取训练状态"""
    if training_state['active']:
        stage = training_state['current_stage']
        progress = training_state['progress']
        exp_name = training_state['exp_name']
        csv_file = training_state['csv_file_path']
        current_epoch = training_state['current_epoch']
        tokenizer_epochs = training_state['tokenizer_epochs']
        basemodel_epochs = training_state['basemodel_epochs']
        current_loss = training_state['current_loss']
        best_loss = training_state['best_loss']
        
        # 计算已用时间
        elapsed_time = ""
        estimated_completion = ""
        if training_state['start_time']:
            elapsed = datetime.now() - training_state['start_time']
            elapsed_minutes = int(elapsed.total_seconds() / 60)
            elapsed_seconds = int(elapsed.total_seconds() % 60)
            elapsed_time = f"{elapsed_minutes}分{elapsed_seconds}秒"
            
            # 估算完成时间
            completion_time = estimate_completion_time()
            if completion_time:
                remaining = completion_time - datetime.now()
                if remaining.total_seconds() > 0:
                    remaining_minutes = int(remaining.total_seconds() / 60)
                    remaining_seconds = int(remaining.total_seconds() % 60)
                    estimated_completion = f"预计还需 {remaining_minutes}分{remaining_seconds}秒"
                else:
                    estimated_completion = "即将完成"
        
        # 获取文件名
        file_name = Path(csv_file).name if csv_file else "未知"
        
        return f"""
        <div style="padding: 20px; background: linear-gradient(135deg, #e3f2fd 0%, #f3e5f5 100%); border-radius: 12px; border: 1px solid #1976d2;">
            <div style="display: flex; align-items: center; margin-bottom: 15px;">
                <h3 style="margin: 0; color: #1976d2; font-size: 18px;">🚀 训练进行中</h3>
                <div style="margin-left: auto; background: #4caf50; color: white; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: bold;">
                    {progress:.1%}
                </div>
            </div>
            
            <!-- 实验信息 -->
            <div style="background: rgba(255,255,255,0.8); padding: 12px; border-radius: 8px; margin-bottom: 15px;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 13px;">
                    <div><strong>🏷️ 实验名称:</strong> {exp_name}</div>
                    <div><strong>📊 数据文件:</strong> {file_name}</div>
                    <div><strong>🔄 Tokenizer轮数:</strong> {tokenizer_epochs}</div>
                    <div><strong>🎯 Basemodel轮数:</strong> {basemodel_epochs}</div>
                </div>
            </div>
            
            <!-- 当前状态 -->
            <div style="background: rgba(255,255,255,0.8); padding: 12px; border-radius: 8px; margin-bottom: 15px;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 13px;">
                    <div><strong>📍 当前阶段:</strong> {stage}</div>
                    <div><strong>📈 当前轮次:</strong> {training_state['current_epoch']}/{training_state['total_epochs']}</div>
                    <div><strong>🔢 当前步数:</strong> {training_state['current_step']}/{training_state['total_steps']}</div>
                    <div><strong>📊 学习率:</strong> {training_state['learning_rate']:.6f}</div>
                    <div><strong>📉 当前Loss:</strong> {current_loss:.4f}</div>
                    <div><strong>🏆 最佳Loss:</strong> {best_loss:.4f}</div>
                </div>
            </div>
            
            <!-- Loss详情 -->
            <div style="background: rgba(255,255,255,0.8); padding: 12px; border-radius: 8px; margin-bottom: 15px;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 13px;">
                    <div><strong>🔥 VQ Loss:</strong> {training_state['vq_loss']:.4f}</div>
                    <div><strong>🔧 Recon Loss Pre:</strong> {training_state['recon_loss_pre']:.4f}</div>
                    <div><strong>✨ Recon Loss All:</strong> {training_state['recon_loss_all']:.4f}</div>
                    <div><strong>📊 总Loss数:</strong> {len(training_state['training_losses'])}</div>
                </div>
            </div>
            
            <!-- 时间信息 -->
            <div style="background: rgba(255,255,255,0.8); padding: 12px; border-radius: 8px; margin-bottom: 15px;">
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 13px;">
                    <div><strong>⏱️ 已用时间:</strong> {elapsed_time}</div>
                    <div><strong>⏰ 预计完成:</strong> {estimated_completion}</div>
                </div>
            </div>
            
            <!-- 进度条 -->
            <div style="margin-bottom: 10px;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px;">
                    <span style="font-size: 12px; font-weight: bold; color: #1976d2;">训练进度</span>
                    <span style="font-size: 12px; color: #666;">{progress:.1%}</span>
                </div>
                <div style="background: #e0e0e0; border-radius: 10px; height: 12px; overflow: hidden;">
                    <div style="background: linear-gradient(90deg, #4caf50 0%, #2196f3 100%); height: 100%; border-radius: 10px; width: {progress:.1%}; transition: width 0.3s ease;"></div>
                </div>
            </div>
        </div>
        """
    else:
        return """
        <div style="padding: 20px; background: #f5f5f5; border-radius: 12px; border: 1px solid #ddd;">
            <div style="text-align: center;">
                <h3 style="margin: 0 0 10px 0; color: #666; font-size: 18px;">⏸️ 等待开始训练</h3>
                <p style="margin: 0; color: #999; font-size: 14px;">选择数据文件和参数后点击开始训练</p>
                <div style="margin-top: 15px; padding: 10px; background: rgba(255,255,255,0.8); border-radius: 8px;">
                    <p style="margin: 0; font-size: 12px; color: #666;">💡 训练将包含两个阶段：Tokenizer微调 → Basemodel微调</p>
                </div>
            </div>
        </div>
        """


def get_training_results():
    """获取训练结果图表"""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        
        # 如果没有训练数据，返回空图表
        if not training_state['training_losses'] and not training_state['validation_losses']:
            fig = go.Figure()
            fig.add_annotation(
                text="暂无训练数据<br>开始训练后将显示Loss曲线",
                xref="paper", yref="paper",
                x=0.5, y=0.5, xanchor='center', yanchor='middle',
                showarrow=False,
                font=dict(size=16, color="gray")
            )
            fig.update_layout(
                title="训练Loss曲线",
                xaxis_title="训练步数",
                yaxis_title="Loss值",
                height=400,
                showlegend=False
            )
            return fig
        
        # 创建子图：训练loss和验证loss
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('训练Loss曲线', '验证Loss曲线'),
            vertical_spacing=0.1
        )
        
        # 训练loss数据
        if training_state['training_losses']:
            train_data = training_state['training_losses']
            
            # 使用step作为x轴，提供更细粒度的更新
            train_steps = []
            train_losses = []
            train_stages = []
            
            for d in train_data:
                # 计算全局步数：(epoch-1) * total_steps_per_epoch + current_step
                if 'step' in d:
                    global_step = (d['epoch'] - 1) * (training_state['total_steps'] // training_state['total_epochs'] if training_state['total_epochs'] > 0 else 1000) + d['step']
                    train_steps.append(global_step)
                else:
                    # 如果没有step信息，使用epoch * 1000作为近似
                    train_steps.append(d['epoch'] * 1000)
                train_losses.append(d['loss'])
                train_stages.append(d['stage'])
            
            # 分别显示Tokenizer和Basemodel的loss
            tokenizer_steps = [s for s, stage in zip(train_steps, train_stages) if 'tokenizer' in stage.lower()]
            tokenizer_losses = [l for l, stage in zip(train_losses, train_stages) if 'tokenizer' in stage.lower()]
            
            basemodel_steps = [s for s, stage in zip(train_steps, train_stages) if 'basemodel' in stage.lower() or 'predictor' in stage.lower()]
            basemodel_losses = [l for l, stage in zip(train_losses, train_stages) if 'basemodel' in stage.lower() or 'predictor' in stage.lower()]
            
            if tokenizer_steps:
                fig.add_trace(
                    go.Scatter(
                        x=tokenizer_steps, y=tokenizer_losses,
                        mode='lines+markers',
                        name='Tokenizer训练Loss',
                        line=dict(color='#2196F3', width=2),
                        marker=dict(size=4)
                    ),
                    row=1, col=1
                )
            
            if basemodel_steps:
                fig.add_trace(
                    go.Scatter(
                        x=basemodel_steps, y=basemodel_losses,
                        mode='lines+markers',
                        name='Basemodel训练Loss',
                        line=dict(color='#FF9800', width=2),
                        marker=dict(size=4)
                    ),
                    row=1, col=1
                )
        
        # 验证loss数据
        if training_state['validation_losses']:
            val_data = training_state['validation_losses']
            
            # 使用step作为x轴，提供更细粒度的更新
            val_steps = []
            val_losses = []
            val_stages = []
            
            for d in val_data:
                # 计算全局步数：(epoch-1) * total_steps_per_epoch + current_step
                if 'step' in d:
                    global_step = (d['epoch'] - 1) * (training_state['total_steps'] // training_state['total_epochs'] if training_state['total_epochs'] > 0 else 1000) + d['step']
                    val_steps.append(global_step)
                else:
                    # 如果没有step信息，使用epoch * 1000作为近似
                    val_steps.append(d['epoch'] * 1000)
                val_losses.append(d['loss'])
                val_stages.append(d['stage'])
            
            # 分别显示Tokenizer和Basemodel的验证loss
            tokenizer_val_steps = [s for s, stage in zip(val_steps, val_stages) if 'tokenizer' in stage.lower()]
            tokenizer_val_losses = [l for l, stage in zip(val_losses, val_stages) if 'tokenizer' in stage.lower()]
            
            basemodel_val_steps = [s for s, stage in zip(val_steps, val_stages) if 'basemodel' in stage.lower() or 'predictor' in stage.lower()]
            basemodel_val_losses = [l for l, stage in zip(val_losses, val_stages) if 'basemodel' in stage.lower() or 'predictor' in stage.lower()]
            
            if tokenizer_val_steps:
                fig.add_trace(
                    go.Scatter(
                        x=tokenizer_val_steps, y=tokenizer_val_losses,
                        mode='lines+markers',
                        name='Tokenizer验证Loss',
                        line=dict(color='#4CAF50', width=2),
                        marker=dict(size=4)
                    ),
                    row=2, col=1
                )
            
            if basemodel_val_steps:
                fig.add_trace(
                    go.Scatter(
                        x=basemodel_val_steps, y=basemodel_val_losses,
                        mode='lines+markers',
                        name='Basemodel验证Loss',
                        line=dict(color='#E91E63', width=2),
                        marker=dict(size=4)
                    ),
                    row=2, col=1
                )
        
        # 更新布局
        fig.update_layout(
            title=f"训练结果 - {training_state['exp_name']}",
            height=600,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        # 更新x轴和y轴标签
        fig.update_xaxes(title_text="Training Steps", row=1, col=1)
        fig.update_xaxes(title_text="Training Steps", row=2, col=1)
        fig.update_yaxes(title_text="Loss", row=1, col=1)
        fig.update_yaxes(title_text="Loss", row=2, col=1)
        
        return fig
        
    except ImportError:
        # 如果没有plotly，返回HTML表格
        return get_training_results_html()
    except Exception as e:
        logger.error(f"生成训练结果图表失败: {e}")
        return get_training_results_html()


def get_training_results_html():
    """获取训练结果HTML表格（备用方案）"""
    if not training_state['training_losses'] and not training_state['validation_losses']:
        return """
        <div style="padding: 20px; text-align: center; background: #f5f5f5; border-radius: 8px;">
            <h4 style="color: #666;">📊 训练结果</h4>
            <p style="color: #999;">暂无训练数据，开始训练后将显示Loss统计</p>
        </div>
        """
    
    html = """
    <div style="padding: 15px; background: #fff; border-radius: 8px; border: 1px solid #ddd;">
        <h4 style="margin: 0 0 15px 0; color: #333;">📊 训练结果统计</h4>
    """
    
    # 当前训练统计
    if training_state['active'] or training_state['training_losses']:
        current_loss = training_state['current_loss']
        best_loss = training_state['best_loss']
        total_steps = len(training_state['training_losses'])
        
        html += f"""
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-bottom: 15px;">
            <div style="background: #e3f2fd; padding: 10px; border-radius: 6px; text-align: center;">
                <div style="font-size: 12px; color: #666;">当前Loss</div>
                <div style="font-size: 16px; font-weight: bold; color: #1976d2;">{current_loss:.4f}</div>
            </div>
            <div style="background: #e8f5e8; padding: 10px; border-radius: 6px; text-align: center;">
                <div style="font-size: 12px; color: #666;">最佳Loss</div>
                <div style="font-size: 16px; font-weight: bold; color: #4caf50;">{best_loss:.4f}</div>
            </div>
            <div style="background: #fff3e0; padding: 10px; border-radius: 6px; text-align: center;">
                <div style="font-size: 12px; color: #666;">训练步数</div>
                <div style="font-size: 16px; font-weight: bold; color: #ff9800;">{total_steps}</div>
            </div>
        </div>
        """
    
    # 最近的loss记录
    if training_state['training_losses']:
        recent_losses = training_state['training_losses'][-5:]  # 最近5条记录
        html += """
        <div style="margin-top: 15px;">
            <h5 style="margin: 0 0 10px 0; color: #333;">最近训练记录</h5>
            <table style="width: 100%; border-collapse: collapse; font-size: 12px;">
                <thead>
                    <tr style="background: #f5f5f5;">
                        <th style="padding: 8px; border: 1px solid #ddd; text-align: left;">Epoch</th>
                        <th style="padding: 8px; border: 1px solid #ddd; text-align: left;">阶段</th>
                        <th style="padding: 8px; border: 1px solid #ddd; text-align: right;">Loss</th>
                        <th style="padding: 8px; border: 1px solid #ddd; text-align: center;">时间</th>
                    </tr>
                </thead>
                <tbody>
        """
        
        for loss_data in recent_losses:
            timestamp = datetime.fromisoformat(loss_data['timestamp']).strftime("%H:%M:%S")
            html += f"""
                <tr>
                    <td style="padding: 8px; border: 1px solid #ddd;">{loss_data['epoch']}</td>
                    <td style="padding: 8px; border: 1px solid #ddd;">{loss_data['stage']}</td>
                    <td style="padding: 8px; border: 1px solid #ddd; text-align: right; font-family: monospace;">{loss_data['loss']:.4f}</td>
                    <td style="padding: 8px; border: 1px solid #ddd; text-align: center;">{timestamp}</td>
                </tr>
            """
        
        html += """
                </tbody>
            </table>
        </div>
        """
    
    html += "</div>"
    return html


def get_trained_models() -> str:
    """获取已训练的模型列表"""
    try:
        project_root = Path("/home/zshx/code/Kronos")
        checkpoints_dir = project_root / "finetune_csv" / "checkpoints"
        
        if not checkpoints_dir.exists():
            return "<p style='color: #666;'>暂无训练好的模型</p>"
        
        models = []
        for exp_dir in checkpoints_dir.iterdir():
            if exp_dir.is_dir():
                tokenizer_path = exp_dir / "tokenizer" / "best_model"
                basemodel_path = exp_dir / "basemodel" / "best_model"
                
                tokenizer_exists = tokenizer_path.exists()
                basemodel_exists = basemodel_path.exists()
                
                if tokenizer_exists or basemodel_exists:
                    status = []
                    if tokenizer_exists:
                        status.append("Tokenizer✅")
                    if basemodel_exists:
                        status.append("Basemodel✅")
                    
                    models.append({
                        'name': exp_dir.name,
                        'status': " | ".join(status),
                        'path': str(exp_dir)
                    })
        
        if not models:
            return "<p style='color: #666;'>暂无训练好的模型</p>"
        
        # 构建HTML表格
        html = """
        <table style="width: 100%; border-collapse: collapse; margin: 10px 0;">
            <thead>
                <tr style="background: #f8fafc;">
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: left;">实验名称</th>
                    <th style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">训练状态</th>
                </tr>
            </thead>
            <tbody>
        """
        
        for model in models:
            html += f"""
                <tr>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; font-family: monospace;">{model['name']}</td>
                    <td style="padding: 8px; border: 1px solid #e5e7eb; text-align: center;">{model['status']}</td>
                </tr>
            """
        
        html += """
            </tbody>
        </table>
        """
        
        return html
        
    except Exception as e:
        return f"<p style='color: red;'>获取模型列表失败: {str(e)}</p>"


def create_model_training_page():
    """创建模型训练页面 - 步骤2: 微调训练"""
    
    with gr.Row():
        with gr.Column(scale=3):
            gr.Markdown("## 🤖 步骤2: 微调训练")
            gr.Markdown("基于步骤1下载的数据对 Kronos 模型进行微调，提升预测准确性")
            
            # 训练配置区域
            with gr.Group():
                gr.Markdown("### 📋 训练配置")
                
                # 数据选择 - 智能推荐最新文件
                with gr.Row():
                    csv_file = gr.Dropdown(
                        choices=get_available_csv_files(),
                        label="选择数据文件",
                        info="优先显示 data/raw/ 中的最新数据文件"
                    )
                    refresh_csv_btn = gr.Button("🔄 刷新", size="sm")
                
                # 数据时间区间配置
                with gr.Group():
                    gr.Markdown("#### 📅 数据时间区间配置")
                    
                    with gr.Row():
                        date_range_type = gr.Radio(
                            choices=["最近90天", "自定义区间", "全部数据"],
                            value="最近90天",
                            label="时间区间类型",
                            info="选择要用于训练的数据时间范围"
                        )
                    
                    with gr.Row(visible=False) as custom_date_row:
                        start_date = gr.Textbox(
                            label="开始日期",
                            placeholder="YYYY-MM-DD",
                            info="格式: 2024-01-01"
                        )
                        end_date = gr.Textbox(
                            label="结束日期", 
                            placeholder="YYYY-MM-DD",
                            info="格式: 2024-12-31"
                        )
                
                # 实验名称
                exp_name = gr.Textbox(
                    label="实验名称",
                    placeholder="留空将自动使用数据文件名",
                    info="用于标识本次训练实验，留空将自动从数据文件名提取"
                )
                
                # 训练参数
                with gr.Row():
                    tokenizer_epochs = gr.Number(
                        value=5,
                        label="Tokenizer 训练轮数",
                        minimum=1,
                        maximum=50,
                        step=1,
                        info="Tokenizer 模型训练轮数"
                    )
                    basemodel_epochs = gr.Number(
                        value=10,
                        label="Basemodel 训练轮数",
                        minimum=1,
                        maximum=100,
                        step=1,
                        info="Basemodel 模型训练轮数"
                    )
                
                with gr.Row():
                    batch_size = gr.Number(
                        value=32,
                        label="批次大小",
                        minimum=1,
                        maximum=128,
                        step=1,
                        info="每次训练的样本数量"
                    )
                    learning_rate = gr.Number(
                        value=0.001,
                        label="学习率",
                        minimum=0.0001,
                        maximum=0.1,
                        step=0.0001,
                        info="控制模型学习速度"
                    )
            
            # 训练控制区域
            with gr.Group():
                gr.Markdown("### 🎮 训练控制")
                
                with gr.Row():
                    start_btn = gr.Button("🚀 开始微调训练", variant="primary", size="lg")
                    stop_btn = gr.Button("⏹️ 停止训练", variant="stop", size="lg")
                
                # 训练状态
                training_status = gr.HTML(
                    label="训练状态",
                    value=get_training_status()
                )
                
                # 双进度条显示
                with gr.Group():
                    gr.Markdown("#### 📊 训练进度")
                    
                    # 当前Epoch进度条
                    epoch_progress = gr.Slider(
                        minimum=0,
                        maximum=100,
                        value=0,
                        label="当前Epoch进度",
                        interactive=False,
                        show_label=True
                    )
                    
                    # 总体训练进度条
                    total_progress = gr.Slider(
                        minimum=0,
                        maximum=100,
                        value=0,
                        label="总体训练进度",
                        interactive=False,
                        show_label=True
                    )
                
                # 训练结果
                training_result = gr.Textbox(
                    label="训练结果",
                    value="",
                    interactive=False
                )
                
                # 训练结果图表
                with gr.Group():
                    gr.Markdown("### 📈 训练结果可视化")
                    
                    # 使用 Plot 组件显示训练图表
                    training_chart = gr.Plot(
                        label="Loss曲线图表",
                        show_label=True
                    )
        
        with gr.Column(scale=2):
            # 实时日志
            with gr.Group():
                gr.Markdown("### 📊 实时训练日志")
                
                log_display = gr.HTML(
                    value="<div style='color: #666;'>等待开始训练...</div>",
                    label="训练日志"
                )
                
                clear_log_btn = gr.Button("🗑️ 清空日志", size="sm")
    
    # 已训练模型展示
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 🎯 已训练模型")
            
            models_display = gr.HTML(
                value=get_trained_models(),
                label="模型列表"
            )
            
            refresh_models_btn = gr.Button("🔄 刷新模型列表", size="sm")
    

    
    # 详细说明
    with gr.Row():
        with gr.Column():
            gr.Markdown("""
            ### 📚 微调训练说明
            
            #### 🎯 训练流程
            1. **Tokenizer 训练**: 首先训练 Tokenizer 模型，学习数据的表示方式
            2. **Basemodel 训练**: 然后训练 Basemodel，学习预测逻辑
            3. **模型保存**: 训练完成的模型保存到 `finetune_csv/checkpoints/` 目录
            
            #### 📊 数据要求
            - 使用步骤1下载的 CSV 数据文件
            - 文件格式: `{交易对}_{颗粒度}_{时间戳}.csv`
            - 包含 OHLCV 数据 (开盘价、最高价、最低价、收盘价、成交量)
            - 建议使用至少 1000 条历史数据进行训练
            
            #### ⚙️ 参数建议
            - **Tokenizer 训练轮数**: 5-10 轮 (通常较少轮数即可)
            - **Basemodel 训练轮数**: 10-50 轮 (根据数据量调整)
            - **批次大小**: 32 (根据显存大小调整，显存小可调至16)
            - **学习率**: 0.001 (默认值，适合大多数情况)
            
            #### 🚀 使用流程
            1. 选择步骤1下载的数据文件
            2. 设置实验名称 (建议包含交易对和时间信息)
            3. 调整训练参数 (可使用默认值)
            4. 点击"开始微调训练"
            5. 观察训练日志和进度
            6. 训练完成后，可在步骤3进行预测推理
            
            #### 💡 提示
            - 训练时间取决于数据量和参数设置，通常需要几分钟到几小时
            - 可以随时停止训练，已训练的部分会被保存
            - 系统会自动验证数据格式，确保训练顺利进行
            """)
    
    # 事件绑定
    refresh_csv_btn.click(
        fn=refresh_csv_files,
        outputs=csv_file
    )
    
    # 日期范围类型变化时控制自定义日期输入框的显示
    date_range_type.change(
        fn=toggle_custom_date_visibility,
        inputs=date_range_type,
        outputs=custom_date_row
    )
    
    start_btn.click(
        fn=handle_training_button_click,
        inputs=[csv_file, exp_name, tokenizer_epochs, basemodel_epochs, batch_size, learning_rate, 
                date_range_type, start_date, end_date],
        outputs=[training_result, start_btn, stop_btn]
    )
    
    stop_btn.click(
        fn=stop_training,
        outputs=training_result
    )
    
    clear_log_btn.click(
        fn=clear_log_messages,
        outputs=log_display
    )
    
    refresh_models_btn.click(
        fn=get_trained_models,
        outputs=models_display
    )
    
    # 定时更新训练状态、日志、图表、按钮状态和进度条
    def update_training_info():
        status = get_training_status()
        logs = get_log_messages()
        
        # 更新图表 - 确保返回正确的Plotly图表对象
        chart = get_training_results()
        
        # 更新按钮状态
        start_btn_update, stop_btn_update = get_button_states()
        
        # 更新进度条状态
        epoch_progress_update, total_progress_update = get_progress_states()
            
        return status, logs, chart, start_btn_update, stop_btn_update, epoch_progress_update, total_progress_update
    
    # 添加定时器，每2秒自动更新训练状态、日志和图表
    timer = gr.Timer(value=2.0)  # 每2秒触发一次
    
    # 绑定定时器事件
    timer.tick(
        fn=update_training_info,
        outputs=[training_status, log_display, training_chart, start_btn, stop_btn, epoch_progress, total_progress]
    )
    
    return [
        csv_file, exp_name, tokenizer_epochs, basemodel_epochs, batch_size, learning_rate,
        date_range_type, start_date, end_date, custom_date_row,
        start_btn, stop_btn, training_status, epoch_progress, total_progress, training_result, training_chart,
        log_display, clear_log_btn, models_display, refresh_models_btn,
        refresh_csv_btn, timer
    ]