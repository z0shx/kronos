"""
Step 2: 微调模型
使用下载的 Kronos 格式数据微调模型
"""

import click
import os
import sys
from pathlib import Path

from ..utils.logger import get_logger
from ..utils.helpers import format_duration
from ..utils.workflow import validate_workflow_dependencies, check_step1_output

logger = get_logger(__name__)


@click.command()
@click.option('--data-dir', required=True, help='Kronos 格式训练数据目录路径')
@click.option('--output-dir', default='./experiments', help='模型输出目录 (默认: ./experiments)')
@click.option('--epochs', default=10, help='训练轮数 (默认: 10)')
@click.option('--batch-size', default=32, help='批次大小 (默认: 32)')
@click.option('--learning-rate', default=1e-4, help='学习率 (默认: 1e-4)')
@click.option('--max-length', default=512, help='最大序列长度 (默认: 512)')
@click.option('--warmup-steps', default=100, help='预热步数 (默认: 100)')
@click.option('--save-steps', default=500, help='保存间隔步数 (默认: 500)')
@click.option('--eval-steps', default=100, help='评估间隔步数 (默认: 100)')
@click.option('--gradient-accumulation-steps', default=1, help='梯度累积步数 (默认: 1)')
@click.option('--fp16', is_flag=True, help='使用 FP16 混合精度训练')
@click.option('--resume-from-checkpoint', help='从检查点恢复训练')
@click.pass_context
def finetune(ctx, data_dir, output_dir, epochs, batch_size, learning_rate, 
             max_length, warmup_steps, save_steps, eval_steps, 
             gradient_accumulation_steps, fp16, resume_from_checkpoint):
    """
    Step 2: 使用 Kronos 格式数据微调模型
    
    示例:
        okx-cli finetune --data-dir ./data/processed_datasets
        okx-cli finetune --data-dir ./data/processed_datasets --epochs 20 --batch-size 64
        okx-cli finetune --data-dir ./data/processed_datasets --fp16 --gradient-accumulation-steps 2
    """
    logger = ctx.obj['logger']
    
    # 步骤依赖检查
    logger.info("🔍 检查 Step 2 依赖关系...")
    is_valid, errors = validate_workflow_dependencies(2, data_dir=data_dir)
    
    if not is_valid:
        logger.error("❌ Step 2 依赖检查失败:")
        for error in errors:
            logger.error(f"   {error}")
        sys.exit(1)
    
    # 验证数据目录详细信息
    success, message, details = check_step1_output(data_dir)
    if success:
        logger.info(f"✅ {message}")
        logger.info(f"   - 交易对: {', '.join(details['symbols'][:5])}{'...' if len(details['symbols']) > 5 else ''}")
        logger.info(f"   - 总样本数: {details['total_samples']:,}")
    
    logger.info("🚀 开始 Step 2: 微调模型")
    
    # 显示微调配置
    logger.info("📋 微调配置:")
    logger.info(f"   - 数据目录: {data_dir}")
    logger.info(f"   - 输出目录: {output_dir}")
    logger.info(f"   - 训练轮数: {epochs}")
    logger.info(f"   - 批次大小: {batch_size}")
    logger.info(f"   - 学习率: {learning_rate}")
    logger.info(f"   - 最大序列长度: {max_length}")
    logger.info(f"   - 预热步数: {warmup_steps}")
    logger.info(f"   - 混合精度: {'启用' if fp16 else '禁用'}")
    
    try:
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 导入 Kronos 微调模块
        try:
            from kronos.finetune import finetune_model
        except ImportError:
            logger.error("❌ 无法导入 Kronos 微调模块")
            logger.error("   请确保已正确安装 Kronos 包")
            sys.exit(1)
        
        # 准备微调参数
        finetune_args = {
            'data_dir': data_dir,
            'output_dir': output_dir,
            'num_train_epochs': epochs,
            'per_device_train_batch_size': batch_size,
            'learning_rate': learning_rate,
            'max_length': max_length,
            'warmup_steps': warmup_steps,
            'save_steps': save_steps,
            'eval_steps': eval_steps,
            'gradient_accumulation_steps': gradient_accumulation_steps,
            'fp16': fp16,
            'resume_from_checkpoint': resume_from_checkpoint
        }
        
        logger.info("⏳ 开始微调过程...")
        
        # 执行微调
        result = finetune_model(**finetune_args)
        
        if result.get('success', False):
            model_path = result.get('model_path', output_dir)
            logger.info(f"✅ Step 2 完成！模型已保存到: {model_path}")
            logger.info("📊 微调统计:")
            
            if 'stats' in result:
                stats = result['stats']
                logger.info(f"   - 训练损失: {stats.get('train_loss', 'N/A')}")
                logger.info(f"   - 验证损失: {stats.get('eval_loss', 'N/A')}")
                logger.info(f"   - 训练时间: {format_duration(stats.get('train_time', 0))}")
            
            logger.info("🎯 下一步: 启动模型服务")
            logger.info(f"   okx-cli serve --model-dir {model_path}")
        else:
            error_msg = result.get('error', '未知错误')
            logger.error(f"❌ 微调失败: {error_msg}")
            sys.exit(1)
            
    except KeyboardInterrupt:
        logger.warning("⚠️ 用户中断微调过程")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ 微调过程中发生错误: {str(e)}")
        sys.exit(1)