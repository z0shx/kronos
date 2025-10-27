"""
Kronos Gradio - 主页
系统概览和快速操作入口
"""
import gradio as gr
from pathlib import Path
import json
from datetime import datetime
from config.settings import app_settings
from utils.logger.logger import get_logger

logger = get_logger("pages.home")


def get_system_status():
    """获取系统状态信息"""
    try:
        status = {
            "data_dir": app_settings.data_dir.exists(),
            "model_dir": app_settings.model_dir.exists(),
            "prediction_dir": app_settings.prediction_dir.exists(),
            "chart_dir": app_settings.chart_dir.exists(),
        }
        
        # 检查数据文件
        data_files = []
        if status["data_dir"]:
            data_files = list(app_settings.data_dir.glob("raw/*_*.csv"))
        
        # 检查模型文件
        model_files = []
        if status["model_dir"]:
            model_files = list(app_settings.model_dir.glob("*.pt"))
        
        # 检查预测结果
        prediction_files = []
        if status["prediction_dir"]:
            prediction_files = list(app_settings.prediction_dir.glob("*.json"))
        
        return {
            "directories": status,
            "data_files": len(data_files),
            "model_files": len(model_files),
            "prediction_files": len(prediction_files),
            "last_update": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
    except Exception as e:
        logger.error(f"Failed to get system status: {e}")
        return {
            "directories": {"error": str(e)},
            "data_files": 0,
            "model_files": 0,
            "prediction_files": 0,
            "last_update": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }


def refresh_system_status():
    """刷新系统状态"""
    status = get_system_status()
    
    status_html = f"""
    <div class="page-container">
        <h3>📊 系统状态概览</h3>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0;">
            <div style="background: #f0f9ff; padding: 15px; border-radius: 8px; border-left: 4px solid #3b82f6;">
                <h4>📁 数据文件</h4>
                <p style="font-size: 24px; font-weight: bold; color: #3b82f6;">{status['data_files']}</p>
                <p>个交易对数据文件</p>
            </div>
            <div style="background: #f0fdf4; padding: 15px; border-radius: 8px; border-left: 4px solid #10b981;">
                <h4>🤖 模型文件</h4>
                <p style="font-size: 24px; font-weight: bold; color: #10b981;">{status['model_files']}</p>
                <p>个训练好的模型</p>
            </div>
            <div style="background: #fefce8; padding: 15px; border-radius: 8px; border-left: 4px solid #f59e0b;">
                <h4>🔮 预测结果</h4>
                <p style="font-size: 24px; font-weight: bold; color: #f59e0b;">{status['prediction_files']}</p>
                <p>个预测结果文件</p>
            </div>
        </div>
        <p style="color: #6b7280; font-size: 12px;">最后更新: {status['last_update']}</p>
    </div>
    """
    
    return status_html


def get_workflow_guide():
    """获取工作流程指南"""
    return """
    <div class="page-container">
        <h3>🚀 四步工作流程指南</h3>
        <div style="margin: 20px 0;">
            <div style="display: flex; align-items: center; margin: 15px 0; padding: 15px; background: #f8fafc; border-radius: 8px;">
                <div style="background: #3b82f6; color: white; border-radius: 50%; width: 30px; height: 30px; display: flex; align-items: center; justify-content: center; margin-right: 15px; font-weight: bold;">1</div>
                <div>
                    <h4 style="margin: 0; color: #1f2937;">步骤0: 数据下载</h4>
                    <p style="margin: 5px 0; color: #6b7280;">从 OKX API 下载历史交易数据，支持多交易对并发下载</p>
                </div>
            </div>
            
            <div style="display: flex; align-items: center; margin: 15px 0; padding: 15px; background: #f8fafc; border-radius: 8px;">
                <div style="background: #10b981; color: white; border-radius: 50%; width: 30px; height: 30px; display: flex; align-items: center; justify-content: center; margin-right: 15px; font-weight: bold;">2</div>
                <div>
                    <h4 style="margin: 0; color: #1f2937;">步骤1: 模型微调</h4>
                    <p style="margin: 5px 0; color: #6b7280;">基于下载的历史数据微调 Kronos 时间序列预测模型</p>
                </div>
            </div>
            
            <div style="display: flex; align-items: center; margin: 15px 0; padding: 15px; background: #f8fafc; border-radius: 8px;">
                <div style="background: #f59e0b; color: white; border-radius: 50%; width: 30px; height: 30px; display: flex; align-items: center; justify-content: center; margin-right: 15px; font-weight: bold;">3</div>
                <div>
                    <h4 style="margin: 0; color: #1f2937;">步骤2: 预测推理</h4>
                    <p style="margin: 5px 0; color: #6b7280;">使用微调好的模型进行价格预测和趋势分析</p>
                </div>
            </div>
            
            <div style="display: flex; align-items: center; margin: 15px 0; padding: 15px; background: #f8fafc; border-radius: 8px;">
                <div style="background: #8b5cf6; color: white; border-radius: 50%; width: 30px; height: 30px; display: flex; align-items: center; justify-content: center; margin-right: 15px; font-weight: bold;">4</div>
                <div>
                    <h4 style="margin: 0; color: #1f2937;">步骤3: 图表生成</h4>
                    <p style="margin: 5px 0; color: #6b7280;">基于预测结果生成交互式 K 线图表和可视化分析</p>
                </div>
            </div>
            
            <div style="display: flex; align-items: center; margin: 15px 0; padding: 15px; background: #fef2f2; border-radius: 8px; border: 1px solid #fecaca;">
                <div style="background: #ef4444; color: white; border-radius: 50%; width: 30px; height: 30px; display: flex; align-items: center; justify-content: center; margin-right: 15px; font-weight: bold;">+</div>
                <div>
                    <h4 style="margin: 0; color: #1f2937;">模拟交易</h4>
                    <p style="margin: 5px 0; color: #6b7280;">基于预测结果进行模拟交易，验证策略效果</p>
                </div>
            </div>
        </div>
    </div>
    """


def create_home_page():
    """创建主页界面"""
    
    with gr.Column():
        # 系统状态
        status_display = gr.HTML(value=refresh_system_status())
        
        # 刷新按钮
        with gr.Row():
            refresh_btn = gr.Button("🔄 刷新状态", variant="secondary")
        
        # 工作流程指南
        workflow_guide = gr.HTML(value=get_workflow_guide())
        
        # 快速操作
        with gr.Row():
            gr.HTML("""
            <div class="page-container">
                <h3>⚡ 快速操作</h3>
                <p>点击上方标签页开始使用对应功能：</p>
                <ul style="margin: 15px 0; padding-left: 20px;">
                    <li><strong>数据下载</strong>: 开始下载交易对历史数据</li>
                    <li><strong>模型微调</strong>: 训练或微调预测模型</li>
                    <li><strong>预测推理</strong>: 执行价格预测分析</li>
                    <li><strong>图表可视化</strong>: 查看预测结果图表</li>
                    <li><strong>模拟交易</strong>: 进行模拟交易操作</li>
                </ul>
            </div>
            """)
        
        # 绑定事件
        refresh_btn.click(
            fn=refresh_system_status,
            outputs=status_display
        )