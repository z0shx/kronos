#!/bin/bash

# Kronos Gradio Environment Setup Script
# This script sets up the conda environment and installs dependencies using uv

set -e

echo "🚀 Setting up Kronos Gradio environment..."

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "❌ Error: conda is not installed or not in PATH"
    exit 1
fi

# Create conda environment from environment.yml
echo "📦 Creating conda environment 'kronos_gradio'..."
conda env create -f environment.yml

# Activate the environment
echo "🔧 Activating environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate kronos_gradio

# Check if uv is available
if ! command -v uv &> /dev/null; then
    echo "📥 Installing uv..."
    pip install uv
fi

# Install additional dependencies using uv from pyproject.toml
echo "📚 Installing additional Python dependencies with uv..."
uv pip install -e .

echo "✅ Environment setup completed!"
echo "📋 To activate the environment, run:"
echo "   conda activate kronos_gradio"
echo ""
echo "🚀 To start the Gradio application, run:"
echo "   cd gradio && python app.py"