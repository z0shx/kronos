"""
Kronos Gradio - 数据下载页面 (步骤0)
参考 main.py 中的 step_0_download_data 实现
"""
import gradio as gr
import asyncio
import time
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple

from core.data_download.downloader import get_data_downloader
from utils.logger.logger import get_logger

logger = get_logger("pages.data_download")


class DataDownloadInterface:
    """数据下载界面管理器"""
    
    def __init__(self):
        self.downloader = get_data_downloader()
        self.download_task = None
        self.is_downloading = False
        
    async def get_trading_pairs_async(self) -> Tuple[bool, str, List[str]]:
        """异步获取交易对列表"""
        try:
            return await self.downloader.get_trading_pairs()
        except Exception as e:
            logger.error(f"Failed to get trading pairs: {e}")
            return False, str(e), []
    
    def get_trading_pairs_sync(self) -> List[str]:
        """同步获取交易对列表（用于界面初始化）"""
        try:
            # 使用备选交易对列表
            fallback_pairs = [
                'BTC-USDT', 'ETH-USDT', 'BNB-USDT', 'ADA-USDT', 'XRP-USDT',
                'SOL-USDT', 'DOT-USDT', 'DOGE-USDT', 'AVAX-USDT', 'MATIC-USDT',
                'LINK-USDT', 'UNI-USDT', 'LTC-USDT', 'ATOM-USDT', 'FTM-USDT',
                'NEAR-USDT', 'ALGO-USDT', 'VET-USDT', 'ICP-USDT', 'FIL-USDT'
            ]
            return fallback_pairs
        except Exception as e:
            logger.error(f"Failed to get trading pairs: {e}")
            return ['BTC-USDT', 'ETH-USDT']
    
    async def refresh_trading_pairs(self) -> gr.update:
        """刷新交易对列表"""
        try:
            success, msg, pairs = await self.get_trading_pairs_async()
            if success and pairs:
                logger.warning(f"Refreshed trading pairs: {len(pairs)} pairs")
                return gr.update(choices=pairs, value=[pairs[0]] if pairs else [])
            else:
                # 使用备选列表
                fallback_pairs = self.get_trading_pairs_sync()
                return gr.update(choices=fallback_pairs, value=[fallback_pairs[0]])
        except Exception as e:
            logger.error(f"Failed to refresh trading pairs: {e}")
            fallback_pairs = self.get_trading_pairs_sync()
            return gr.update(choices=fallback_pairs, value=[fallback_pairs[0]])
    
    def get_existing_files_info(self) -> str:
        """获取现有数据文件信息的HTML表格"""
        try:
            files_info = self.downloader.get_existing_data_files()
            
            if not files_info:
                return """
                <div style="text-align: center; padding: 20px; color: #6b7280;">
                    <p>📂 暂无数据文件</p>
                    <p style="font-size: 0.9em;">下载数据后，文件将显示在这里</p>
                </div>
                """
            
            # 构建HTML表格
            table_html = """
            <div style="overflow-x: auto;">
                <table style="width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 0.9em;">
                    <thead>
                        <tr style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white;">
                            <th style="padding: 12px 8px; border: 1px solid #e5e7eb; text-align: left;">交易对</th>
                            <th style="padding: 12px 8px; border: 1px solid #e5e7eb; text-align: center;">记录数</th>
                            <th style="padding: 12px 8px; border: 1px solid #e5e7eb; text-align: center;">文件大小</th>
                            <th style="padding: 12px 8px; border: 1px solid #e5e7eb; text-align: center;">数据范围</th>
                            <th style="padding: 12px 8px; border: 1px solid #e5e7eb; text-align: center;">更新时间</th>
                        </tr>
                    </thead>
                    <tbody>
            """
            
            for i, file_info in enumerate(files_info):
                # 交替行颜色
                bg_color = "#f8fafc" if i % 2 == 0 else "#ffffff"
                
                table_html += f"""
                    <tr style="background: {bg_color}; transition: background-color 0.2s;">
                        <td style="padding: 10px 8px; border: 1px solid #e5e7eb; font-weight: bold; color: #1f2937;">
                            {file_info['symbol']}
                        </td>
                        <td style="padding: 10px 8px; border: 1px solid #e5e7eb; text-align: center; color: #059669;">
                            {file_info['record_count']:,}
                        </td>
                        <td style="padding: 10px 8px; border: 1px solid #e5e7eb; text-align: center; color: #7c3aed;">
                            {file_info['file_size_mb']} MB
                        </td>
                        <td style="padding: 10px 8px; border: 1px solid #e5e7eb; text-align: center; font-family: monospace; color: #374151;">
                            {file_info['data_range']}
                        </td>
                        <td style="padding: 10px 8px; border: 1px solid #e5e7eb; text-align: center; color: #6b7280;">
                            {file_info['modified_time']}
                        </td>
                    </tr>
                """
            
            table_html += """
                    </tbody>
                </table>
            </div>
            """
            
            # 添加统计信息
            total_files = len(files_info)
            total_size = sum(f['file_size_mb'] for f in files_info)
            total_records = sum(f['record_count'] for f in files_info)
            
            stats_html = f"""
            <div style="margin-top: 15px; padding: 15px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        border-radius: 8px; color: white; text-align: center;">
                <div style="display: flex; justify-content: space-around; flex-wrap: wrap;">
                    <div style="margin: 5px;">
                        <strong>📁 文件总数:</strong> {total_files}
                    </div>
                    <div style="margin: 5px;">
                        <strong>📊 总记录数:</strong> {total_records:,}
                    </div>
                    <div style="margin: 5px;">
                        <strong>💾 总大小:</strong> {total_size:.2f} MB
                    </div>
                </div>
            </div>
            """
            
            return table_html + stats_html
            
        except Exception as e:
            logger.error(f"Failed to get existing files info: {e}")
            return f"""
            <div style="text-align: center; padding: 20px; color: #ef4444;">
                <p>❌ 获取文件信息失败</p>
                <p style="font-size: 0.9em;">{str(e)}</p>
            </div>
            """
    
    async def start_download(
        self,
        selected_symbols: List[str],
        download_days: int,
        force_redownload: bool,
        progress: gr.Progress = gr.Progress()
    ) -> Tuple[str, str, str]:
        """开始下载数据"""
        try:
            if not selected_symbols:
                return "❌ 请至少选择一个交易对", "", self.get_existing_files_info()
            
            if download_days <= 0 or download_days > 3650:  # 最大10年
                return "❌ 下载天数必须在 1-3650 之间", "", self.get_existing_files_info()
            
            if self.is_downloading:
                return "⚠️ 正在下载中，请等待当前下载完成", "", self.get_existing_files_info()
            
            self.is_downloading = True
            
            # 下载统计
            total_symbols = len(selected_symbols)
            completed_symbols = 0
            failed_symbols = []
            download_results = []
            
            start_time = time.time()
            
            # 逐个下载交易对
            for i, symbol in enumerate(selected_symbols):
                try:
                    # 创建单个下载的进度回调
                    def symbol_progress_callback(symbol_progress: float, message: str):
                        # 简化的进度回调，不使用 Gradio progress
                        pass
                    
                    # 下载单个交易对的数据
                    success, msg, stats = await self.downloader.download_historical_data(
                        symbol=symbol,
                        days=download_days,
                        bar='1m',
                        progress_callback=symbol_progress_callback,
                        force_redownload=force_redownload
                    )
                    
                    if success:
                        completed_symbols += 1
                        download_results.append(f"✅ {symbol}: {stats.get('records_count', 0)} 条记录")
                    else:
                        failed_symbols.append(symbol)
                        download_results.append(f"❌ {symbol}: {msg}")
                    
                except Exception as e:
                    failed_symbols.append(symbol)
                    download_results.append(f"❌ {symbol}: {str(e)}")
                    logger.error(f"Failed to download {symbol}: {e}")
            
            # 完成下载
            self.is_downloading = False
            end_time = time.time()
            total_duration = end_time - start_time
            
            # 生成下载报告
            if completed_symbols == total_symbols:
                status_icon = "🎉"
                status_text = "全部下载完成"
            elif completed_symbols > 0:
                status_icon = "⚠️"
                status_text = "部分下载完成"
            else:
                status_icon = "❌"
                status_text = "下载失败"
            
            summary = f"""
{status_icon} {status_text}

📊 下载统计:
• 总交易对: {total_symbols}
• 成功下载: {completed_symbols}
• 失败数量: {len(failed_symbols)}
• 总耗时: {total_duration:.1f} 秒

📋 详细结果:
{chr(10).join(download_results)}
            """
            
            if failed_symbols:
                summary += f"\n\n❌ 失败的交易对: {', '.join(failed_symbols)}"
            
            # 更新进度到100%
            progress(1.0, f"{status_text} - {completed_symbols}/{total_symbols}")
            
            # 刷新文件列表
            files_info = self.get_existing_files_info()
            
            return summary.strip(), "", files_info
            
        except Exception as e:
            self.is_downloading = False
            error_msg = f"下载过程中发生错误: {str(e)}"
            logger.error(error_msg)
            return f"❌ {error_msg}", "", self.get_existing_files_info()
    
    async def stop_download(self) -> str:
        """停止下载"""
        try:
            if not self.is_downloading:
                return "⚠️ 当前没有正在进行的下载任务"
            
            success = await self.downloader.stop_download()
            if success:
                self.is_downloading = False
                return "✅ 下载已停止"
            else:
                return "❌ 停止下载失败"
        except Exception as e:
            logger.error(f"Failed to stop download: {e}")
            return f"❌ 停止下载失败: {str(e)}"
    
    def delete_data_file(self, symbol: str) -> Tuple[str, str]:
        """删除数据文件"""
        try:
            if not symbol:
                return "❌ 请输入要删除的交易对符号", self.get_existing_files_info()
            
            success, msg = self.downloader.delete_data_file(symbol)
            
            if success:
                return f"✅ {msg}", self.get_existing_files_info()
            else:
                return f"❌ {msg}", self.get_existing_files_info()
                
        except Exception as e:
            logger.error(f"Failed to delete data file: {e}")
            return f"❌ 删除失败: {str(e)}", self.get_existing_files_info()


# 全局界面实例
_interface_instance = None


def get_interface() -> DataDownloadInterface:
    """获取界面实例"""
    global _interface_instance
    if _interface_instance is None:
        _interface_instance = DataDownloadInterface()
    return _interface_instance


def create_data_download_page():
    """创建数据下载页面"""
    interface = get_interface()
    
    with gr.Column():
        # 页面标题
        gr.HTML("""
        <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    border-radius: 10px; margin-bottom: 20px; color: white;">
            <h1 style="margin: 0; font-size: 2em;">📥 数据下载 (步骤0)</h1>
            <p style="margin: 10px 0 0 0; font-size: 1.1em; opacity: 0.9;">
                从 OKX API 下载历史交易数据，支持多交易对并发下载
            </p>
        </div>
        """)
        
        with gr.Row():
            # 左侧：下载配置
            with gr.Column(scale=2):
                gr.HTML("""
                <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin-bottom: 15px;">
                    <h3 style="margin: 0; color: #374151;">⚙️ 下载配置</h3>
                </div>
                """)
                
                with gr.Row():
                    # 交易对选择
                    with gr.Column(scale=3):
                        trading_pairs = gr.CheckboxGroup(
                            choices=interface.get_trading_pairs_sync(),
                            value=["BTC-USDT"],
                            label="选择交易对",
                            info="选择要下载数据的交易对（支持多选）",
                            elem_id="trading_pairs_selector"
                        )
                    
                    with gr.Column(scale=1):
                        # 刷新交易对按钮
                        refresh_pairs_btn = gr.Button(
                            "🔄 刷新交易对",
                            variant="secondary",
                            size="sm"
                        )
                
                with gr.Row():
                    # 下载天数
                    download_days = gr.Slider(
                        minimum=1,
                        maximum=1095,  # 3年
                        value=1095,
                        step=1,
                        label="下载天数",
                        info="从当前时间往前下载的天数（默认3年=1095天）"
                    )
                    
                    # 强制重新下载选项
                    force_redownload = gr.Checkbox(
                        label="强制重新下载",
                        value=False,
                        info="忽略现有文件，重新下载全部数据"
                    )
                
                # 下载控制按钮
                with gr.Row():
                    download_btn = gr.Button(
                        "🚀 开始下载",
                        variant="primary",
                        size="lg",
                        scale=2
                    )
                    
                    stop_btn = gr.Button(
                        "⏹️ 停止下载",
                        variant="stop",
                        size="lg",
                        scale=1
                    )
                
                # 下载状态显示
                status_display = gr.Textbox(
                    label="下载状态",
                    lines=8,
                    interactive=False,
                    placeholder="点击开始下载按钮开始...",
                    show_copy_button=True
                )
            
            # 右侧：数据文件管理
            with gr.Column(scale=2):
                gr.HTML("""
                <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin-bottom: 15px;">
                    <h3 style="margin: 0; color: #374151;">📁 数据文件管理</h3>
                </div>
                """)
                
                # 文件管理控制
                with gr.Row():
                    refresh_files_btn = gr.Button(
                        "🔄 刷新文件列表",
                        variant="secondary",
                        scale=2
                    )
                    
                    delete_symbol_input = gr.Textbox(
                        placeholder="输入交易对符号 (如: BTC-USDT)",
                        label="删除文件",
                        scale=2
                    )
                    
                    delete_btn = gr.Button(
                        "🗑️ 删除",
                        variant="stop",
                        scale=1
                    )
                
                # 文件列表显示
                files_display = gr.HTML(
                    value=interface.get_existing_files_info(),
                    label="已下载的数据文件"
                )
        
        # 下载说明和技术细节
        gr.HTML("""
        <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                    padding: 20px; border-radius: 10px; margin-top: 20px; color: white;">
            <h3 style="margin: 0 0 15px 0;">📋 下载说明</h3>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px;">
                <div>
                    <h4 style="margin: 0 0 10px 0;">🔧 技术规格</h4>
                    <ul style="margin: 0; padding-left: 20px; line-height: 1.6;">
                        <li><strong>数据格式:</strong> 统一使用 1m 颗粒度</li>
                        <li><strong>文件命名:</strong> {SYMBOL}_1m.csv</li>
                        <li><strong>存储位置:</strong> ../data/ 目录</li>
                        <li><strong>API来源:</strong> OKX REST API</li>
                    </ul>
                </div>
                <div>
                    <h4 style="margin: 0 0 10px 0;">⚡ 功能特性</h4>
                    <ul style="margin: 0; padding-left: 20px; line-height: 1.6;">
                        <li><strong>分页下载:</strong> 每次请求300条数据</li>
                        <li><strong>增量更新:</strong> 自动检测现有数据</li>
                        <li><strong>并发下载:</strong> 支持多交易对同时下载</li>
                        <li><strong>实时进度:</strong> 显示下载进度和速度</li>
                    </ul>
                </div>
            </div>
        </div>
        """)
        
        # 绑定事件处理
        
        # 刷新交易对
        refresh_pairs_btn.click(
            fn=interface.refresh_trading_pairs,
            outputs=trading_pairs
        )
        
        # 开始下载
        download_btn.click(
            fn=interface.start_download,
            inputs=[trading_pairs, download_days, force_redownload],
            outputs=[status_display, delete_symbol_input, files_display],
            show_progress=True
        )
        
        # 停止下载
        stop_btn.click(
            fn=interface.stop_download,
            outputs=status_display
        )
        
        # 刷新文件列表
        refresh_files_btn.click(
            fn=lambda: interface.get_existing_files_info(),
            outputs=files_display
        )
        
        # 删除文件
        delete_btn.click(
            fn=interface.delete_data_file,
            inputs=delete_symbol_input,
            outputs=[status_display, files_display]
        )
    
    return gr.Column()