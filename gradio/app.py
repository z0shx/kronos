"""
Kronos Gradio Web Application
基于 Kronos 时间序列预测模型的 OKX 交易对预测平台
"""
import gradio as gr
from pathlib import Path
import sys

# Add current directory to Python path
sys.path.append(str(Path(__file__).parent))

from config.settings import app_settings
from utils.logger.logger import get_logger
from pages.home import create_home_page
from pages.data_download import create_data_download_page
from pages.model_training import create_model_training_page
from pages.prediction import create_prediction_page
from pages.charts import create_charts_page
from pages.trading import create_trading_page

# Initialize logger
logger = get_logger("app")


def create_app() -> gr.Blocks:
    """Create and configure the Gradio application"""
    
    # Custom CSS for styling
    custom_css = """
    .gradio-container {
        max-width: 1400px !important;
        margin: 0 auto;
    }
    
    .main-header {
        text-align: center;
        background: linear-gradient(135deg, #1f2937 0%, #3b82f6 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    
    .page-container {
        background: #f8fafc;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    
    .status-success {
        color: #10b981;
        font-weight: bold;
    }
    
    .status-error {
        color: #ef4444;
        font-weight: bold;
    }
    
    .status-warning {
        color: #f59e0b;
        font-weight: bold;
    }
    
    .nav-button {
        background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
        border: none;
        color: white;
        padding: 10px 20px;
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    
    .nav-button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4);
    }
    """
    
    # Create the main application
    with gr.Blocks(
        title=app_settings.app_name,
        css=custom_css,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="gray",
            neutral_hue="slate"
        )
    ) as app:
        
        # Main header
        with gr.Row():
            gr.HTML(f"""
            <div class="main-header">
                <h1>🚀 {app_settings.app_name}</h1>
                <p>基于 Kronos 时间序列预测模型的 OKX 交易对预测平台</p>
                <p>版本: {app_settings.app_version}</p>
            </div>
            """)
        
        # Navigation tabs
        with gr.Tabs() as tabs:
            
            # 主页 - 系统概览
            with gr.TabItem("🏠 主页", id="home"):
                create_home_page()
            
            # 步骤0：数据下载页面
            with gr.TabItem("📥 数据下载 (步骤0)", id="download"):
                create_data_download_page()
            
            # 步骤1：模型微调页面
            with gr.TabItem("🤖 模型微调 (步骤1)", id="training"):
                create_model_training_page()
            
            # 步骤2：预测推理页面
            with gr.TabItem("🔮 预测推理 (步骤2)", id="prediction"):
                create_prediction_page()
            
            # 步骤3：图表可视化页面
            with gr.TabItem("📊 图表可视化 (步骤3)", id="charts"):
                create_charts_page()
            
            # 模拟交易页面
            with gr.TabItem("💰 模拟交易", id="trading"):
                create_trading_page()
        
        # Footer
        with gr.Row():
            gr.HTML("""
            <div style="text-align: center; padding: 20px; color: #6b7280; border-top: 1px solid #e5e7eb; margin-top: 20px;">
                <p>Kronos Gradio Web Application - 时间序列预测与交易平台</p>
                <p>基于 main.py 四步工作流程：数据下载 → 模型微调 → 预测推理 → 图表生成</p>
            </div>
            """)
    
    logger.warning(f"Gradio application created successfully")
    return app


def main():
    """Main application entry point"""
    try:
        logger.warning(f"Starting {app_settings.app_name} v{app_settings.app_version}")
        logger.warning(f"Server configuration: {app_settings.host}:{app_settings.port}")
        
        # Create and launch the application
        app = create_app()
        
        app.launch(
            server_name=app_settings.host,
            server_port=app_settings.port,
            debug=app_settings.debug,
            share=False,
            show_error=True,
            quiet=False
        )
        
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        raise


if __name__ == "__main__":
    main()