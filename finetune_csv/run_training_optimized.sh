#!/bin/bash

# Optimized training script for CUDA memory management
# This script includes all the memory optimizations to prevent CUDA OOM errors

echo "Starting Kronos tokenizer training with memory optimizations..."
echo "Configuration: ETH-USDT_1m_1761634572"
echo "Optimizations applied:"
echo "  - Batch size reduced from 32 to 8"
echo "  - Gradient accumulation steps increased to 4"
echo "  - PyTorch CUDA memory management: expandable_segments=True"
echo "  - GPU memory monitoring and clearing enabled"
echo "  - Number of workers reduced to 4"
echo ""

# Set PyTorch CUDA memory management (also set in code, but double-check)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Optional: Set additional memory optimization environment variables
export CUDA_LAUNCH_BLOCKING=1  # For better error reporting
export TORCH_SHOW_CPP_STACKTRACES=1  # For debugging

# Clear any existing GPU processes (optional, uncomment if needed)
# nvidia-smi --gpu-reset

echo "Environment variables set:"
echo "  PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
echo "  CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING"
echo ""

# Run the training
echo "Starting training..."
python train_sequential.py --config configs/config_ETH-USDT_1m_1761634572.yaml

echo "Training completed!"