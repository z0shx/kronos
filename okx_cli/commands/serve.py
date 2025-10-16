"""
模型服务启动命令模块

提供启动微调完成的 Kronos 模型服务的 CLI 命令。
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import click
from flask import Flask, jsonify, request
from flask_cors import CORS

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent.parent))

try:
    from model import Kronos, KronosTokenizer, KronosPredictor
    MODEL_AVAILABLE = True
except ImportError:
    MODEL_AVAILABLE = False
    click.echo("⚠️  警告: 无法导入 Kronos 模型，请检查依赖安装")


class KronosModelServer:
    """Kronos 模型服务器"""
    
    def __init__(self):
        self.app = Flask(__name__)
        CORS(self.app)
        self.tokenizer = None
        self.model = None
        self.predictor = None
        self.model_info = {}
        self._setup_routes()
    
    def _setup_routes(self):
        """设置 API 路由"""
        
        @self.app.route('/health', methods=['GET'])
        def health_check():
            """健康检查"""
            return jsonify({
                'status': 'healthy',
                'model_loaded': self.predictor is not None,
                'timestamp': time.time()
            })
        
        @self.app.route('/model/status', methods=['GET'])
        def model_status():
            """获取模型状态"""
            if not MODEL_AVAILABLE:
                return jsonify({
                    'available': False,
                    'loaded': False,
                    'message': 'Kronos 模型库不可用'
                }), 400
            
            if self.predictor is not None:
                return jsonify({
                    'available': True,
                    'loaded': True,
                    'model_info': self.model_info,
                    'message': '模型已加载并可用'
                })
            else:
                return jsonify({
                    'available': True,
                    'loaded': False,
                    'message': '模型可用但未加载'
                })
        
        @self.app.route('/model/load', methods=['POST'])
        def load_model():
            """加载模型"""
            if not MODEL_AVAILABLE:
                return jsonify({'error': 'Kronos 模型库不可用'}), 400
            
            try:
                data = request.get_json() or {}
                model_path = data.get('model_path')
                tokenizer_path = data.get('tokenizer_path')
                device = data.get('device', 'cpu')
                
                if not model_path or not tokenizer_path:
                    return jsonify({'error': '需要提供 model_path 和 tokenizer_path'}), 400
                
                # 验证路径存在
                if not Path(model_path).exists():
                    return jsonify({'error': f'模型路径不存在: {model_path}'}), 400
                
                if not Path(tokenizer_path).exists():
                    return jsonify({'error': f'Tokenizer 路径不存在: {tokenizer_path}'}), 400
                
                # 加载模型
                click.echo(f"🔄 正在加载模型...")
                click.echo(f"   Tokenizer: {tokenizer_path}")
                click.echo(f"   Model: {model_path}")
                click.echo(f"   Device: {device}")
                
                self.tokenizer = KronosTokenizer.from_pretrained(tokenizer_path)
                self.model = Kronos.from_pretrained(model_path)
                self.predictor = KronosPredictor(
                    self.model, 
                    self.tokenizer, 
                    device=device,
                    max_context=512
                )
                
                self.model_info = {
                    'model_path': str(model_path),
                    'tokenizer_path': str(tokenizer_path),
                    'device': device,
                    'max_context': 512,
                    'loaded_at': time.time()
                }
                
                click.echo("✅ 模型加载成功")
                
                return jsonify({
                    'success': True,
                    'message': '模型加载成功',
                    'model_info': self.model_info
                })
                
            except Exception as e:
                click.echo(f"❌ 模型加载失败: {e}")
                return jsonify({'error': f'模型加载失败: {str(e)}'}), 500
        
        @self.app.route('/predict', methods=['POST'])
        def predict():
            """执行预测"""
            if not self.predictor:
                return jsonify({'error': '模型未加载'}), 400
            
            try:
                data = request.get_json()
                if not data:
                    return jsonify({'error': '请提供预测数据'}), 400
                
                # 这里可以添加具体的预测逻辑
                # 目前返回一个简单的响应
                return jsonify({
                    'success': True,
                    'message': '预测功能待实现',
                    'data': data
                })
                
            except Exception as e:
                return jsonify({'error': f'预测失败: {str(e)}'}), 500
    
    def start(self, host='0.0.0.0', port=8080, debug=False):
        """启动服务器"""
        click.echo(f"🚀 启动 Kronos 模型服务...")
        click.echo(f"   地址: http://{host}:{port}")
        click.echo(f"   健康检查: http://{host}:{port}/health")
        click.echo(f"   模型状态: http://{host}:{port}/model/status")
        click.echo("   按 Ctrl+C 停止服务")
        
        try:
            self.app.run(host=host, port=port, debug=debug)
        except KeyboardInterrupt:
            click.echo("\n🛑 服务已停止")
        except Exception as e:
            click.echo(f"❌ 服务启动失败: {e}")


def validate_model_paths(model_dir: Path) -> tuple[Optional[Path], Optional[Path]]:
    """
    验证模型路径并查找 tokenizer 和 predictor
    
    Args:
        model_dir: 模型目录路径
        
    Returns:
        tuple: (tokenizer_path, predictor_path)
    """
    if not model_dir.exists():
        return None, None
    
    tokenizer_path = None
    predictor_path = None
    
    # 查找 tokenizer
    for pattern in ['*tokenizer*', '*Tokenizer*']:
        tokenizer_candidates = list(model_dir.glob(pattern))
        if tokenizer_candidates:
            tokenizer_path = tokenizer_candidates[0]
            break
    
    # 查找 predictor/model
    for pattern in ['*predictor*', '*Predictor*', '*model*', '*Model*']:
        predictor_candidates = list(model_dir.glob(pattern))
        if predictor_candidates:
            predictor_path = predictor_candidates[0]
            break
    
    return tokenizer_path, predictor_path


@click.command()
@click.option('--model-dir', '-m', 
              type=click.Path(exists=True, path_type=Path),
              default='./experiments',
              help='微调模型输出目录 (默认: ./experiments)')
@click.option('--exp-name', '-e',
              help='实验名称，用于定位具体的模型')
@click.option('--tokenizer-path', '-t',
              type=click.Path(exists=True, path_type=Path),
              help='Tokenizer 模型路径 (可选，自动检测)')
@click.option('--predictor-path', '-p',
              type=click.Path(exists=True, path_type=Path),
              help='Predictor 模型路径 (可选，自动检测)')
@click.option('--host', '-h',
              default='0.0.0.0',
              help='服务器主机地址 (默认: 0.0.0.0)')
@click.option('--port', '-P',
              default=8080,
              type=int,
              help='服务器端口 (默认: 8080)')
@click.option('--device', '-d',
              default='cpu',
              type=click.Choice(['cpu', 'cuda', 'cuda:0', 'cuda:1']),
              help='运行设备 (默认: cpu)')
@click.option('--auto-load', '-a',
              is_flag=True,
              help='自动加载找到的模型')
@click.option('--debug',
              is_flag=True,
              help='启用调试模式')
@click.option('--verbose', '-v',
              is_flag=True,
              help='详细输出')
def serve(model_dir, exp_name, tokenizer_path, predictor_path, host, port, device, auto_load, debug, verbose):
    """
    启动微调完成的 Kronos 模型服务
    
    Step 3: 启动微调完成的模型
    启动 Kronos 模型服务，提供 API 接口
    """
    
    import click
    import os
    import sys
    import time
    import signal
    import subprocess
    from pathlib import Path
    
    from ..utils.logger import get_logger
    from ..utils.workflow import validate_workflow_dependencies, check_step2_output, check_step3_status
    
    logger = get_logger(__name__)
    
    
    @click.command()
    @click.option('--model-dir', required=True, help='微调模型目录路径')
    @click.option('--host', default='localhost', help='服务器主机地址 (默认: localhost)')
    @click.option('--port', default=8080, help='服务器端口 (默认: 8080)')
    @click.option('--workers', default=1, help='工作进程数 (默认: 1)')
    @click.option('--max-length', default=512, help='最大序列长度 (默认: 512)')
    @click.option('--device', default='auto', help='设备类型 (auto/cpu/cuda, 默认: auto)')
    @click.option('--batch-size', default=1, help='推理批次大小 (默认: 1)')
    @click.option('--timeout', default=300, help='请求超时时间(秒) (默认: 300)')
    @click.option('--log-level', default='INFO', help='日志级别 (默认: INFO)')
    @click.option('--daemon', is_flag=True, help='以守护进程模式运行')
    @click.option('--pid-file', help='PID 文件路径 (守护进程模式)')
    @click.pass_context
    def serve(ctx, model_dir, host, port, workers, max_length, device, 
              batch_size, timeout, log_level, daemon, pid_file):
        """
        Step 3: 启动微调完成的 Kronos 模型服务
        
        示例:
            okx-cli serve --model-dir ./experiments/model_20241201_120000
            okx-cli serve --model-dir ./experiments/model_20241201_120000 --port 8081
            okx-cli serve --model-dir ./experiments/model_20241201_120000 --daemon --pid-file ./serve.pid
        """
        logger = ctx.obj['logger']
        
        # 步骤依赖检查
        logger.info("🔍 检查 Step 3 依赖关系...")
        is_valid, errors = validate_workflow_dependencies(3, model_dir=model_dir)
        
        if not is_valid:
            logger.error("❌ Step 3 依赖检查失败:")
            for error in errors:
                logger.error(f"   {error}")
            sys.exit(1)
        
        # 验证模型目录详细信息
        success, message, details = check_step2_output(model_dir)
        if success:
            logger.info(f"✅ {message}")
            logger.info(f"   - 模型文件: {', '.join(details['model_files'][:3])}{'...' if len(details['model_files']) > 3 else ''}")
        
        # 检查端口是否已被占用
        server_url = f"http://{host}:{port}"
        is_running, status_msg, _ = check_step3_status(server_url, timeout=5)
        
        if is_running:
            logger.warning(f"⚠️ 服务已在运行: {server_url}")
            logger.info(f"   状态: {status_msg}")
            
            # 询问是否重启
            if click.confirm("是否重启服务?"):
                logger.info("🔄 正在重启服务...")
                # 这里可以添加停止现有服务的逻辑
            else:
                logger.info("✅ 使用现有服务")
                return
        
        logger.info("🚀 开始 Step 3: 启动模型服务")
        
        # 显示服务配置
        logger.info("📋 服务配置:")
        logger.info(f"   - 模型目录: {model_dir}")
        logger.info(f"   - 服务地址: {server_url}")
        logger.info(f"   - 工作进程: {workers}")
        logger.info(f"   - 最大序列长度: {max_length}")
        logger.info(f"   - 设备: {device}")
        logger.info(f"   - 批次大小: {batch_size}")
        logger.info(f"   - 超时时间: {timeout}秒")
        logger.info(f"   - 守护进程: {'是' if daemon else '否'}")
        
        try:
            # 导入 Kronos 服务模块
            try:
                from kronos.serve import start_server
            except ImportError:
                logger.error("❌ 无法导入 Kronos 服务模块")
                logger.error("   请确保已正确安装 Kronos 包")
                sys.exit(1)
            
            # 准备服务参数
            serve_args = {
                'model_dir': model_dir,
                'host': host,
                'port': port,
                'workers': workers,
                'max_length': max_length,
                'device': device,
                'batch_size': batch_size,
                'timeout': timeout,
                'log_level': log_level
            }
            
            if daemon:
                # 守护进程模式
                logger.info("⏳ 启动守护进程...")
                
                # 设置 PID 文件
                if not pid_file:
                    pid_file = f"./kronos_serve_{port}.pid"
                
                # 启动守护进程
                result = start_daemon_server(serve_args, pid_file)
                
                if result.get('success', False):
                    pid = result.get('pid')
                    logger.info(f"✅ Step 3 完成！服务已启动 (PID: {pid})")
                    logger.info(f"   - 服务地址: {server_url}")
                    logger.info(f"   - PID 文件: {pid_file}")
                    logger.info("🎯 下一步: 使用模型进行预测")
                    logger.info(f"   okx-cli predict --server-url {server_url} --pair BTC-USDT --realtime")
                else:
                    error_msg = result.get('error', '未知错误')
                    logger.error(f"❌ 启动守护进程失败: {error_msg}")
                    sys.exit(1)
            else:
                # 前台模式
                logger.info("⏳ 启动服务...")
                
                # 设置信号处理
                def signal_handler(signum, frame):
                    logger.info("🛑 接收到停止信号，正在关闭服务...")
                    sys.exit(0)
                signal.signal(signal.SIGINT, signal_handler)
                signal.signal(signal.SIGTERM, signal_handler)
                
                # 启动服务
                logger.info(f"🌐 服务启动中... {server_url}")
                logger.info("   按 Ctrl+C 停止服务")
                
                try:
                    start_server(**serve_args)
                except KeyboardInterrupt:
                    logger.info("🛑 服务已停止")
                except Exception as e:
                    logger.error(f"❌ 服务运行错误: {str(e)}")
                    sys.exit(1)
            
        except Exception as e:
            logger.error(f"❌ 启动服务时发生错误: {str(e)}")
            sys.exit(1)
    
    def start_daemon_server(serve_args, pid_file):
        """
        启动守护进程服务
        
        Args:
            serve_args: 服务参数
            pid_file: PID 文件路径
            
        Returns:
            dict: 启动结果
        """
        try:
            # 构建启动命令
            cmd = [
                sys.executable, '-c',
                f"""
import os
import sys
from kronos.serve import start_server

# 写入 PID 文件
with open('{pid_file}', 'w') as f:
    f.write(str(os.getpid()))

# 启动服务
start_server(**{serve_args})
"""
            ]
            
            # 启动子进程
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True
            )
            
            # 等待一段时间确保服务启动
            time.sleep(3)
            
            # 检查进程是否还在运行
            if process.poll() is None:
                # 读取 PID
                if os.path.exists(pid_file):
                    with open(pid_file, 'r') as f:
                        pid = int(f.read().strip())
                    
                    return {
                        'success': True,
                        'pid': pid,
                        'pid_file': pid_file
                    }
                else:
                    return {
                        'success': False,
                        'error': 'PID 文件未创建'
                    }
            else:
                return {
                    'success': False,
                    'error': f'进程启动失败，退出码: {process.returncode}'
                }
                
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }


if __name__ == '__main__':
    serve()