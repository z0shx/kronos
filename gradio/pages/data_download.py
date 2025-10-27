"""
Kronos Gradio - 数据下载页面
重构版本：支持网络代理配置、Kronos微调数据整理、月份下载、SSE实时日志和清理功能
"""
import os
import sys
import time
import asyncio
import gradio as gr
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import json
import queue
import threading
from collections import deque

# 添加项目根目录到路径
project_root = os.path.join(os.path.dirname(__file__), '../..')
sys.path.insert(0, project_root)

from api.okx_rest.client import fetch_trading_pairs
from core.data_download.downloader import get_data_downloader
from core.data_download.kronos_data_processor import get_data_processor
from utils.logger.logger import get_logger
from config.settings import app_settings

logger = get_logger("pages.data_download")


class LogManager:
    """日志管理器 - 支持实时日志展示"""
    
    def __init__(self, max_logs: int = 1000):
        """初始化日志管理器"""
        self.max_logs = max_logs
        self.logs = deque(maxlen=max_logs)
        self.log_queue = queue.Queue()
        self._lock = threading.Lock()
    
    def add_log(self, level: str, message: str, timestamp: Optional[datetime] = None):
        """添加日志条目"""
        if timestamp is None:
            timestamp = datetime.now()
        
        log_entry = {
            'timestamp': timestamp.strftime('%H:%M:%S'),
            'level': level,
            'message': message
        }
        
        with self._lock:
            self.logs.append(log_entry)
            self.log_queue.put(log_entry)
    
    def get_recent_logs(self, count: int = 50) -> List[Dict]:
        """获取最近的日志"""
        with self._lock:
            return list(self.logs)[-count:]
    
    def clear_logs(self):
        """清空日志"""
        with self._lock:
            self.logs.clear()
            # 清空队列
            while not self.log_queue.empty():
                try:
                    self.log_queue.get_nowait()
                except queue.Empty:
                    break
    
    def format_logs_for_display(self, logs: List[Dict] = None) -> str:
        """格式化日志用于显示"""
        if logs is None:
            logs = self.get_recent_logs()
        
        if not logs:
            return "暂无日志..."
        
        formatted_logs = []
        for log in logs:
            level_icon = {
                'INFO': '📝',
                'SUCCESS': '✅',
                'WARNING': '⚠️',
                'ERROR': '❌',
                'PROGRESS': '⏳'
            }.get(log['level'], '📝')
            
            formatted_logs.append(f"[{log['timestamp']}] {level_icon} {log['message']}")
        
        return '\n'.join(formatted_logs)


# 全局日志管理器
_log_manager = LogManager()


class DataDownloadInterface:
    """数据下载界面管理类 - 重构版本"""
    
    def __init__(self):
        """初始化数据下载界面"""
        self.downloader = get_data_downloader()
        self.processor = get_data_processor()
        self.is_downloading = False
        self.is_processing = False
        self.log_manager = _log_manager
        
        # 从配置获取默认代理设置
        self.default_proxy_url = app_settings.proxy_url or "http://127.0.0.1:20171"
        
        logger.info("Data download interface initialized with Kronos finetune support")
        self.log_manager.add_log('INFO', '数据下载界面已初始化，支持Kronos微调数据处理')
    
    def add_log(self, level: str, message: str):
        """添加日志到管理器"""
        self.log_manager.add_log(level, message)
        logger.info(f"[{level}] {message}")
    
    def get_logs_display(self) -> str:
        """获取格式化的日志显示"""
        return self.log_manager.format_logs_for_display()
    
    def clear_logs(self) -> str:
        """清空日志"""
        self.log_manager.clear_logs()
        self.add_log('INFO', '日志已清空')
        return self.get_logs_display()

    async def get_trading_pairs_async(self) -> Tuple[bool, str, List[str]]:
        """异步获取交易对列表"""
        try:
            success, msg, pairs = await fetch_trading_pairs()
            
            if success:
                self.trading_pairs = pairs
                logger.info(f"Retrieved {len(pairs)} trading pairs")
                return True, msg, pairs
            else:
                # 如果API失败，返回常用交易对作为备选
                fallback_pairs = [
                    'BTC-USDT', 'ETH-USDT', 'BNB-USDT', 'ADA-USDT', 'XRP-USDT',
                    'SOL-USDT', 'DOT-USDT', 'DOGE-USDT', 'AVAX-USDT', 'MATIC-USDT',
                    'LINK-USDT', 'UNI-USDT', 'LTC-USDT', 'ATOM-USDT', 'FTM-USDT'
                ]
                self.trading_pairs = fallback_pairs
                logger.warning(f"API failed, using fallback pairs: {msg}")
                return True, f"⚠️ API获取失败，使用备选交易对 ({len(fallback_pairs)}个)", fallback_pairs
                
        except Exception as e:
            error_msg = f"获取交易对失败: {str(e)}"
            logger.error(error_msg)
            return False, error_msg, []
    
    def get_trading_pairs_sync(self) -> List[str]:
        """同步获取交易对列表（用于界面初始化）"""
        try:
            # 尝试从缓存获取
            if hasattr(self, 'trading_pairs') and self.trading_pairs:
                return self.trading_pairs
            
            # 如果没有缓存，返回默认列表
            default_pairs = [
                'BTC-USDT', 'ETH-USDT', 'BNB-USDT', 'ADA-USDT', 'XRP-USDT',
                'SOL-USDT', 'DOT-USDT', 'DOGE-USDT', 'AVAX-USDT', 'MATIC-USDT'
            ]
            return default_pairs
        except Exception as e:
            logger.error(f"Failed to get trading pairs sync: {e}")
            return []
    
    def months_to_days(self, months: int) -> int:
        """将月份转换为天数（近似计算）"""
        return months * 30  # 简化计算，每月按30天计算
    
    async def refresh_trading_pairs(self) -> gr.update:
        """刷新交易对列表"""
        try:
            success, msg, pairs = await self.get_trading_pairs_async()
            if success and pairs:
                logger.warning(f"Refreshed trading pairs: {len(pairs)} pairs")
                return gr.update(choices=pairs, value=pairs[0] if pairs else "")
            else:
                # 使用备选列表
                fallback_pairs = self.get_trading_pairs_sync()
                return gr.update(choices=fallback_pairs, value=fallback_pairs[0] if fallback_pairs else "")
        except Exception as e:
            logger.error(f"Failed to refresh trading pairs: {e}")
            fallback_pairs = self.get_trading_pairs_sync()
            return gr.update(choices=fallback_pairs, value=fallback_pairs[0] if fallback_pairs else "")
    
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
    
    async def start_download_and_process(
        self,
        proxy_url: str,
        selected_symbol: str,
        download_months: int,
        force_redownload: bool,
        auto_process_finetune: bool,
        progress: gr.Progress = gr.Progress()
    ) -> Tuple[str, str]:
        """开始下载数据并处理微调数据 - 支持实时日志"""
        try:
            # 清空之前的日志
            self.log_manager.clear_logs()
            
            if not selected_symbol:
                error_msg = "❌ 请选择一个交易对"
                self.add_log('ERROR', error_msg)
                return error_msg, self.get_logs_display()
            
            if download_months <= 0 or download_months > 120:  # 最大10年
                error_msg = "❌ 下载月数必须在 1-120 之间"
                self.add_log('ERROR', error_msg)
                return error_msg, self.get_logs_display()
            
            if self.is_downloading or self.is_processing:
                error_msg = "⚠️ 正在下载或处理中，请等待当前任务完成"
                self.add_log('WARNING', error_msg)
                return error_msg, self.get_logs_display()
            
            self.is_downloading = True
            self.add_log('INFO', f'开始下载任务 - 交易对: {selected_symbol}, 月数: {download_months}')
            
            # 转换月份为天数
            download_days = self.months_to_days(download_months)
            self.add_log('INFO', f'下载天数: {download_days}天')
            
            # 更新代理设置（如果提供）
            if proxy_url and proxy_url.strip():
                self.add_log('INFO', f'使用代理: {proxy_url}')
                logger.info(f"Using proxy: {proxy_url}")
            
            # 下载统计
            download_results = []
            downloaded_files = []
            
            start_time = time.time()
            self.add_log('PROGRESS', f'开始下载交易对 {selected_symbol} 的数据...')
            
            # 第一阶段：下载数据
            try:
                # 更新进度（70%用于下载）
                progress(0.1, f"下载 {selected_symbol}")
                self.add_log('PROGRESS', f"下载 {selected_symbol}")
                
                # 创建下载的进度回调
                def symbol_progress_callback(symbol_progress: float, message: str):
                    # 记录详细的下载进度
                    self.add_log('PROGRESS', f"{selected_symbol}: {message}")
                    # 更新 Gradio 进度条 - 将下载进度映射到总进度的70%
                    total_progress = symbol_progress * 0.7
                    progress(total_progress, f"{selected_symbol}: {message}")
                
                # 下载交易对的数据
                success, msg, stats = await self.downloader.download_historical_data(
                    symbol=selected_symbol,
                    days=download_days,
                    bar='1m',
                    progress_callback=symbol_progress_callback,
                    force_redownload=force_redownload
                )
                
                if success:
                    result_msg = f"✅ {selected_symbol}: {stats.get('records_count', 0)} 条记录"
                    download_results.append(result_msg)
                    self.add_log('SUCCESS', result_msg)
                    
                    # 记录下载的文件路径
                    if 'file_path' in stats:
                        downloaded_files.append(stats['file_path'])
                else:
                    error_msg = f"❌ {selected_symbol}: {msg}"
                    download_results.append(error_msg)
                    self.add_log('ERROR', error_msg)
                
            except Exception as e:
                error_msg = f"❌ {selected_symbol}: {str(e)}"
                download_results.append(error_msg)
                self.add_log('ERROR', error_msg)
                logger.error(f"Failed to download {selected_symbol}: {e}")
            
            # 第二阶段：处理微调数据（如果启用）
            if auto_process_finetune and success:
                progress(0.75, "处理微调数据...")
                self.add_log('PROGRESS', '开始处理微调数据...')
                download_results.append("\n--- 开始处理微调数据 ---")
                
                try:
                    # 获取CSV文件
                    csv_files = [f for f in downloaded_files if f.endswith('.csv')]
                    if not csv_files:
                        # 如果没有具体文件路径，扫描数据目录
                        csv_files = [str(f) for f in self.processor.get_available_csv_files()]
                        csv_files = [f['file_path'] for f in csv_files if selected_symbol.replace('-', '_') in f['symbol']]
                    
                    if csv_files:
                        self.add_log('INFO', f'找到 {len(csv_files)} 个CSV文件待处理')
                        
                        # 处理微调数据
                        async def processing_progress_callback(progress_val, status):
                            progress(0.75 + progress_val * 0.25, status)
                            self.add_log('PROGRESS', status)
                        
                        process_success, process_msg, process_stats = await self.processor.process_csv_to_finetune_data(
                            csv_files=csv_files,
                            progress_callback=processing_progress_callback
                        )
                        
                        if process_success:
                            success_msg = f"✅ 微调数据处理完成: {process_msg}"
                            download_results.append(success_msg)
                            self.add_log('SUCCESS', success_msg)
                        else:
                            error_msg = f"❌ 微调数据处理失败: {process_msg}"
                            download_results.append(error_msg)
                            self.add_log('ERROR', error_msg)
                    else:
                        warning_msg = "⚠️ 没有找到可处理的CSV文件"
                        download_results.append(warning_msg)
                        self.add_log('WARNING', warning_msg)
                        
                except Exception as e:
                    error_msg = f"❌ 微调数据处理异常: {str(e)}"
                    download_results.append(error_msg)
                    self.add_log('ERROR', error_msg)
                    logger.error(f"Finetune processing error: {e}")
            
            # 完成任务
            self.is_downloading = False
            end_time = time.time()
            total_duration = end_time - start_time
            
            # 生成下载报告
            if success:
                status_icon = "🎉"
                status_text = "任务完成"
                self.add_log('SUCCESS', f'任务完成！交易对 {selected_symbol} 下载成功')
            else:
                status_icon = "❌"
                status_text = "任务失败"
                self.add_log('ERROR', f'任务失败！交易对 {selected_symbol} 下载失败')
            
            self.add_log('INFO', f'总耗时: {total_duration:.1f} 秒')
            
            summary = f"""
{status_icon} {status_text}

📊 任务统计:
• 交易对: {selected_symbol}
• 下载状态: {'成功' if success else '失败'}
• 下载月数: {download_months} 个月
• 总耗时: {total_duration:.1f} 秒

📋 详细结果:
{chr(10).join(download_results)}
            """
            
            # 更新进度到100%
            progress(1.0, f"{status_text} - {selected_symbol}")
            
            return summary.strip(), self.get_logs_display()
            
        except Exception as e:
            self.is_downloading = False
            error_msg = f"任务执行过程中发生错误: {str(e)}"
            self.add_log('ERROR', error_msg)
            logger.error(error_msg)
            return error_msg, self.get_logs_display()

    async def stop_download(self) -> str:
        """停止下载"""
        try:
            if not self.is_downloading and not self.is_processing:
                msg = "ℹ️ 当前没有正在进行的下载或处理任务"
                self.add_log('INFO', msg)
                return msg
            
            # 停止下载器
            if self.is_downloading:
                self.add_log('INFO', '正在停止下载任务...')
                success = await self.downloader.stop_download()
                if success:
                    self.is_downloading = False
                    msg = "✅ 下载已停止"
                    self.add_log('SUCCESS', msg)
                    return msg
                else:
                    msg = "❌ 停止下载失败"
                    self.add_log('ERROR', msg)
                    return msg
            
            # 停止处理器
            if self.is_processing:
                self.add_log('INFO', '正在停止数据处理任务...')
                self.is_processing = False
                msg = "✅ 数据处理已停止"
                self.add_log('SUCCESS', msg)
                return msg
                
        except Exception as e:
            error_msg = f"❌ 停止任务时发生错误: {str(e)}"
            self.add_log('ERROR', error_msg)
            logger.error(f"Failed to stop tasks: {e}")
            return error_msg
    
    async def clear_finetune_data(self) -> str:
        """清理微调数据"""
        try:
            self.add_log('INFO', '开始清理微调数据...')
            success, message = await self.processor.clear_finetune_data()
            
            if success:
                self.add_log('SUCCESS', f'微调数据清理完成: {message}')
            else:
                self.add_log('ERROR', f'微调数据清理失败: {message}')
            
            return message
        except Exception as e:
            error_msg = f"清理微调数据失败: {str(e)}"
            self.add_log('ERROR', error_msg)
            logger.error(error_msg)
            return error_msg
    
    def get_finetune_data_info(self) -> str:
        """获取微调数据信息"""
        try:
            pickle_files = self.processor.get_existing_pickle_files()
            
            if not pickle_files:
                return "📁 微调数据目录: 空\n\nℹ️ 还没有生成微调数据文件"
            
            info_lines = ["📁 微调数据文件:"]
            total_size = 0
            
            for file_info in pickle_files:
                size_mb = file_info.get('size_mb', 0)
                total_size += size_mb
                modified = file_info.get('modified_time', 'Unknown')
                symbols = file_info.get('symbol_count', 0)
                
                if isinstance(modified, datetime):
                    modified_str = modified.strftime('%Y-%m-%d %H:%M')
                else:
                    modified_str = str(modified)
                
                info_lines.append(f"• {file_info['name']}: {size_mb:.1f}MB, {symbols} 符号, {modified_str}")
            
            info_lines.append(f"\n📊 总大小: {total_size:.1f}MB")
            info_lines.append(f"📂 存储位置: {self.processor.qlib_dir}")
            
            return "\n".join(info_lines)
            
        except Exception as e:
            logger.error(f"Failed to get finetune data info: {e}")
            return f"❌ 获取微调数据信息失败: {str(e)}"
    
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
            <h1 style="margin: 0; font-size: 2em;">📥 数据下载与微调数据处理 (步骤0)</h1>
            <p style="margin: 10px 0 0 0; font-size: 1.1em; opacity: 0.9;">
                从 OKX API 下载历史交易数据并自动整理为Kronos微调格式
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
                
                # 网络代理配置
                with gr.Group():
                    gr.HTML("""
                    <div style="background: #e0f2fe; padding: 10px; border-radius: 6px; margin-bottom: 10px;">
                        <h4 style="margin: 0; color: #0277bd;">🌐 网络代理</h4>
                    </div>
                    """)
                    
                    proxy_url = gr.Textbox(
                        label="代理URL",
                        value=interface.default_proxy_url,
                        placeholder="例如: http://127.0.0.1:20171",
                        info="留空表示不使用代理"
                    )
                
                with gr.Row():
                    # 交易对选择
                    with gr.Column(scale=3):
                        trading_pairs = gr.Dropdown(
                            choices=interface.get_trading_pairs_sync(),
                            value="BTC-USDT",
                            label="选择交易对",
                            info="选择要下载数据的交易对（单选）",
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
                    # 下载月数
                    download_months = gr.Number(
                        label="下载月数",
                        value=36,
                        minimum=1,
                        maximum=120,
                        step=1,
                        info="将自动转换为对应天数"
                    )
                    
                    # 强制重新下载选项
                    force_redownload = gr.Checkbox(
                        label="强制重新下载",
                        value=False,
                        info="忽略现有文件，重新下载全部数据"
                    )
                
                # 微调数据处理选项
                with gr.Group():
                    auto_process_finetune = gr.Checkbox(
                        label="自动生成微调数据",
                        value=True,
                        info="下载完成后自动整理为微调格式"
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
                        "⏹️ 停止任务",
                        variant="stop",
                        size="lg",
                        scale=1
                    )
                
                # 下载状态显示
                status_display = gr.Textbox(
                    label="任务状态",
                    lines=6,
                    interactive=False,
                    placeholder="点击开始下载按钮开始...",
                    show_copy_button=True
                )
            
            # 右侧：实时日志和数据管理
            with gr.Column(scale=2):
                gr.HTML("""
                <div style="background: #f8fafc; padding: 15px; border-radius: 8px; margin-bottom: 15px;">
                    <h3 style="margin: 0; color: #374151;">📊 实时日志与数据管理</h3>
                </div>
                """)
                
                # 实时日志显示
                with gr.Group():
                    gr.HTML("""
                    <div style="background: #f3e5f5; padding: 10px; border-radius: 6px; margin-bottom: 10px;">
                        <h4 style="margin: 0; color: #7b1fa2;">📝 实时日志</h4>
                    </div>
                    """)
                    
                    with gr.Row():
                        refresh_logs_btn = gr.Button(
                            "🔄 刷新日志",
                            variant="secondary",
                            size="sm",
                            scale=1
                        )
                        clear_logs_btn = gr.Button(
                            "🗑️ 清空日志",
                            variant="stop",
                            size="sm",
                            scale=1
                        )
                    
                    # 实时日志显示区域
                    logs_display = gr.Textbox(
                        label="实时日志",
                        value=interface.get_logs_display(),
                        interactive=False,
                        lines=8,
                        show_copy_button=True,
                        autoscroll=True
                    )
                
                # 微调数据管理
                with gr.Group():
                    gr.HTML("""
                    <div style="background: #e8f5e8; padding: 10px; border-radius: 6px; margin-bottom: 10px;">
                        <h4 style="margin: 0; color: #2e7d32;">🎯 微调数据管理</h4>
                    </div>
                    """)
                    
                    with gr.Row():
                        refresh_finetune_btn = gr.Button(
                            "🔄 刷新信息",
                            variant="secondary",
                            size="sm"
                        )
                        clear_finetune_btn = gr.Button(
                            "🗑️ 清理数据",
                            variant="stop",
                            size="sm"
                        )
                    
                    finetune_info = gr.Textbox(
                        label="微调数据信息",
                        value=interface.get_finetune_data_info(),
                        interactive=False,
                        lines=4
                    )
                
                # 原始文件管理
                with gr.Group():
                    gr.HTML("""
                    <div style="background: #fff3e0; padding: 10px; border-radius: 6px; margin-bottom: 10px;">
                        <h4 style="margin: 0; color: #ef6c00;">📁 原始文件管理</h4>
                    </div>
                    """)
                    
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
            <h3 style="margin: 0 0 15px 0;">📋 使用说明</h3>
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
                        <li><strong>实时日志:</strong> SSE实时展示下载进度</li>
                    </ul>
                </div>
            </div>
            <div style="margin-top: 15px; padding: 15px; background: rgba(255,255,255,0.1); border-radius: 8px;">
                <h4 style="margin: 0 0 10px 0;">🎯 微调数据处理</h4>
                <p style="margin: 0; line-height: 1.6;">下载完成后自动按照Kronos微调步骤整理数据，生成 train_data.pkl、val_data.pkl、test_data.pkl 文件，保存在 data/qlib/ 目录下。实时日志将显示详细的处理进度。</p>
            </div>
        </div>
        """)
        
        # 绑定事件处理
        
        # 刷新交易对
        refresh_pairs_btn.click(
            fn=interface.refresh_trading_pairs,
            outputs=trading_pairs
        )
        
        # 开始下载和处理 - 更新为返回两个输出
        download_btn.click(
            fn=interface.start_download_and_process,
            inputs=[proxy_url, trading_pairs, download_months, force_redownload, auto_process_finetune],
            outputs=[status_display, logs_display],
            show_progress=True
        )
        
        # 停止任务
        stop_btn.click(
            fn=interface.stop_download,
            outputs=status_display
        )
        
        # 刷新日志
        refresh_logs_btn.click(
            fn=interface.get_logs_display,
            outputs=logs_display
        )
        
        # 清空日志
        clear_logs_btn.click(
            fn=interface.clear_logs,
            outputs=logs_display
        )
        
        # 刷新文件列表
        refresh_files_btn.click(
            fn=lambda: interface.get_existing_files_info(),
            outputs=files_display
        )
        
        # 刷新微调数据信息
        refresh_finetune_btn.click(
            fn=lambda: interface.get_finetune_data_info(),
            outputs=finetune_info
        )
        
        # 清理微调数据
        clear_finetune_btn.click(
            fn=interface.clear_finetune_data,
            outputs=status_display
        )
        
        # 删除文件
        delete_btn.click(
            fn=interface.delete_data_file,
            inputs=delete_symbol_input,
            outputs=[status_display, files_display]
        )
    
    return gr.Column()