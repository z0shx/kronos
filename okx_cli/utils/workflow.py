"""
工作流程依赖检查和状态验证工具
"""

import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import requests
import click

from .logger import get_logger

logger = get_logger(__name__)


def check_step1_output(data_dir: str) -> Tuple[bool, str, Dict]:
    """
    检查 Step 1 (download) 的输出
    
    Args:
        data_dir: 数据目录路径
        
    Returns:
        (是否成功, 状态信息, 详细信息)
    """
    try:
        data_path = Path(data_dir)
        if not data_path.exists():
            return False, f"数据目录不存在: {data_dir}", {}
        
        # 检查必需的文件
        required_files = ['train_data.pkl', 'val_data.pkl', 'test_data.pkl']
        missing_files = []
        
        for file_name in required_files:
            file_path = data_path / file_name
            if not file_path.exists():
                missing_files.append(file_name)
        
        if missing_files:
            return False, f"缺少必需的数据文件: {', '.join(missing_files)}", {}
        
        # 检查数据文件内容
        train_file = data_path / 'train_data.pkl'
        try:
            with open(train_file, 'rb') as f:
                train_data = pickle.load(f)
            
            if not isinstance(train_data, dict):
                return False, "训练数据格式错误，应为字典格式", {}
            
            symbols = list(train_data.keys())
            total_samples = sum(len(data) for data in train_data.values())
            
            details = {
                'symbols': symbols,
                'symbol_count': len(symbols),
                'total_samples': total_samples,
                'data_files': required_files
            }
            
            return True, f"Step 1 输出验证成功，包含 {len(symbols)} 个交易对，共 {total_samples} 条数据", details
            
        except Exception as e:
            return False, f"读取训练数据失败: {str(e)}", {}
            
    except Exception as e:
        return False, f"检查 Step 1 输出时发生错误: {str(e)}", {}


def check_step2_output(model_dir: str) -> Tuple[bool, str, Dict]:
    """
    检查 Step 2 (finetune) 的输出
    
    Args:
        model_dir: 模型目录路径
        
    Returns:
        (是否成功, 状态信息, 详细信息)
    """
    try:
        model_path = Path(model_dir)
        if not model_path.exists():
            return False, f"模型目录不存在: {model_dir}", {}
        
        # 检查必需的模型文件
        required_patterns = [
            'tokenizer*',  # tokenizer 相关文件
            'predictor*',  # predictor 相关文件
            'config.json'  # 配置文件
        ]
        
        found_files = []
        for pattern in required_patterns:
            matching_files = list(model_path.glob(pattern))
            if matching_files:
                found_files.extend([f.name for f in matching_files])
        
        if not found_files:
            return False, "未找到微调模型文件", {}
        
        # 检查配置文件
        config_file = model_path / 'config.json'
        if config_file.exists():
            try:
                import json
                with open(config_file, 'r') as f:
                    config = json.load(f)
                
                details = {
                    'model_files': found_files,
                    'config': config,
                    'model_dir': str(model_path)
                }
                
                return True, f"Step 2 输出验证成功，找到 {len(found_files)} 个模型文件", details
                
            except Exception as e:
                return False, f"读取模型配置失败: {str(e)}", {}
        else:
            details = {
                'model_files': found_files,
                'model_dir': str(model_path)
            }
            return True, f"Step 2 输出验证成功，找到 {len(found_files)} 个模型文件（无配置文件）", details
            
    except Exception as e:
        return False, f"检查 Step 2 输出时发生错误: {str(e)}", {}


def check_step3_status(server_url: str, timeout: int = 10) -> Tuple[bool, str, Dict]:
    """
    检查 Step 3 (serve) 的状态
    
    Args:
        server_url: 服务器 URL
        timeout: 超时时间
        
    Returns:
        (是否成功, 状态信息, 详细信息)
    """
    try:
        # 检查健康状态
        response = requests.get(f"{server_url}/health", timeout=timeout)
        
        if response.status_code == 200:
            health_data = response.json()
            
            # 检查模型状态
            try:
                model_response = requests.get(f"{server_url}/api/model-status", timeout=timeout)
                if model_response.status_code == 200:
                    model_data = model_response.json()
                    
                    details = {
                        'server_url': server_url,
                        'health': health_data,
                        'model_status': model_data
                    }
                    
                    if model_data.get('loaded'):
                        return True, f"Step 3 服务运行正常，模型已加载", details
                    else:
                        return True, f"Step 3 服务运行正常，但模型未加载", details
                else:
                    details = {
                        'server_url': server_url,
                        'health': health_data
                    }
                    return True, f"Step 3 服务运行正常", details
                    
            except Exception:
                details = {
                    'server_url': server_url,
                    'health': health_data
                }
                return True, f"Step 3 服务运行正常", details
        else:
            return False, f"服务返回错误状态码: {response.status_code}", {}
            
    except requests.exceptions.ConnectionError:
        return False, f"无法连接到服务器 {server_url}", {}
    except requests.exceptions.Timeout:
        return False, f"连接超时 ({timeout}秒)", {}
    except Exception as e:
        return False, f"检查 Step 3 状态时发生错误: {str(e)}", {}


def validate_workflow_dependencies(step: int, **kwargs) -> Tuple[bool, List[str]]:
    """
    验证工作流程依赖关系
    
    Args:
        step: 当前步骤 (1-4)
        **kwargs: 步骤相关参数
        
    Returns:
        (是否通过验证, 错误信息列表)
    """
    errors = []
    
    if step == 2:  # finetune 依赖 download
        data_dir = kwargs.get('data_dir')
        if not data_dir:
            errors.append("Step 2 需要指定 --data-dir 参数")
        else:
            success, message, _ = check_step1_output(data_dir)
            if not success:
                errors.append(f"Step 1 依赖检查失败: {message}")
                errors.append("💡 请先运行: okx-cli download --symbols <交易对> --timeframe <时间框架> --days <天数>")
    
    elif step == 3:  # serve 依赖 finetune
        model_dir = kwargs.get('model_dir')
        if not model_dir:
            errors.append("Step 3 需要指定 --model-dir 参数")
        else:
            success, message, _ = check_step2_output(model_dir)
            if not success:
                errors.append(f"Step 2 依赖检查失败: {message}")
                errors.append("💡 请先运行: okx-cli finetune --data-dir <数据目录>")
    
    elif step == 4:  # predict 依赖 serve (如果使用服务器模式)
        server_url = kwargs.get('server_url')
        realtime = kwargs.get('realtime', False)
        data_dir = kwargs.get('data_dir')
        
        if server_url:
            success, message, _ = check_step3_status(server_url)
            if not success:
                errors.append(f"Step 3 依赖检查失败: {message}")
                errors.append("💡 请先运行: okx-cli serve --model-dir <模型目录>")
        
        if not realtime and data_dir:
            success, message, _ = check_step1_output(data_dir)
            if not success:
                errors.append(f"Step 1 依赖检查失败: {message}")
                errors.append("💡 请先运行: okx-cli download --symbols <交易对> --timeframe <时间框架> --days <天数>")
    
    return len(errors) == 0, errors


def display_workflow_status():
    """显示当前工作流程状态"""
    click.echo("🔍 检查工作流程状态...")
    click.echo("")
    
    # 检查常见的输出目录
    common_paths = {
        'Step 1': './data/processed_datasets',
        'Step 2': './experiments',
        'Step 3': 'http://localhost:8080'
    }
    
    for step, path in common_paths.items():
        if step == 'Step 3':
            success, message, details = check_step3_status(path)
        elif step == 'Step 1':
            success, message, details = check_step1_output(path)
        elif step == 'Step 2':
            # 查找实验目录下的模型
            exp_path = Path(path)
            if exp_path.exists():
                model_dirs = [d for d in exp_path.iterdir() if d.is_dir()]
                if model_dirs:
                    success, message, details = check_step2_output(str(model_dirs[0]))
                else:
                    success, message, details = False, "未找到模型目录", {}
            else:
                success, message, details = False, "实验目录不存在", {}
        
        status_icon = "✅" if success else "❌"
        click.echo(f"{status_icon} {step}: {message}")
    
    click.echo("")
    click.echo("💡 使用 'okx-cli workflow' 查看完整工作流程示例")