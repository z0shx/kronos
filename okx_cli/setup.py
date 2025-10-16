#!/usr/bin/env python3
"""
OKX CLI 工具安装脚本
"""

from setuptools import setup, find_packages
import os

# 读取 README 文件
def read_readme():
    readme_path = os.path.join(os.path.dirname(__file__), 'README.md')
    if os.path.exists(readme_path):
        with open(readme_path, 'r', encoding='utf-8') as f:
            return f.read()
    return "OKX 交易对预测模型 CLI 训练平台"

# 读取依赖
def read_requirements():
    req_path = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    with open(req_path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name="okx-cli",
    version="1.0.0",
    author="Kronos Team",
    author_email="team@kronos.ai",
    description="OKX 交易对预测模型 CLI 训练平台",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/kronos/okx-cli",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Office/Business :: Financial :: Investment",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    entry_points={
        "console_scripts": [
            "okx-cli=okx_cli.main:cli",
        ],
    },
    include_package_data=True,
    package_data={
        "okx_cli": [
            "config.example.yaml",
            ".env.example",
        ],
    },
    zip_safe=False,
)