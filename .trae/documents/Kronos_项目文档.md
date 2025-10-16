# Kronos 金融时间序列预测平台项目文档

## 1. 项目概述

### 1.1 项目简介

Kronos 是首个开源的金融 K 线数据基础模型，专门为金融市场时间序列预测而设计。该项目基于 Transformer 架构，采用创新的二进制球面量化（Binary Spherical Quantization, BSQ）技术，能够有效处理金融数据的高噪声特性。

### 1.2 核心特性

* **专业化设计**：专门针对金融 K 线数据（OHLCV）优化

* **分层量化**：创新的 BSQ 量化技术，将连续数据转换为分层离散 token

* **多模型支持**：提供 mini/small/base/large 四种不同规模的预训练模型

* **完整工具链**：包含训练、推理、微调、评估的完整工具链

* **Web 界面**：提供直观的 Web 界面进行预测和结果可视化

* **API 服务**：完整的 RESTful API 支持批量预测和系统集成

### 1.3 技术亮点

* **Binary Spherical Quantization**：创新的量化方法，有效压缩金融数据

* **两阶段框架**：分词器 + 预测器的解耦设计

* **多 GPU 训练**：支持分布式训练和推理

* **Hugging Face 集成**：无缝集成 Hugging Face 生态系统

## 2. 项目结构

```
Kronos/
├── model/                      # 核心模型代码
│   ├── __init__.py            # 模型导出接口
│   ├── kronos.py              # Kronos 主模型和分词器
│   └── module.py              # Transformer 模块和量化器
├── examples/                   # 使用示例
│   ├── data/                  # 示例数据
│   ├── prediction_example.py  # 单次预测示例
│   ├── prediction_batch_example.py  # 批量预测示例
│   └── prediction_wo_vol_example.py # 无成交量预测示例
├── finetune/                  # 微调训练代码
│   ├── config.py              # 训练配置
│   ├── dataset.py             # 数据集处理
│   ├── qlib_data_preprocess.py # Qlib 数据预处理
│   ├── train_tokenizer.py     # 分词器训练
│   ├── train_predictor.py     # 预测器训练
│   └── qlib_test.py           # 回测评估
├── webui/                     # Web 界面
│   ├── app.py                 # Flask 应用主文件
│   ├── templates/             # HTML 模板
│   ├── prediction_results/    # 预测结果存储
│   └── requirements.txt       # Web 依赖
├── figures/                   # 项目图片资源
├── requirements.txt           # 项目依赖
└── README.md                  # 项目说明
```

## 3. 核心组件说明

### 3.1 KronosTokenizer（分词器）

**功能**：将连续的 OHLCV 数据转换为离散的 token 序列

**核心技术**：

* **编码器-解码器架构**：使用 Transformer 编码器提取特征

* **BSQuantizer**：二进制球面量化器，将连续向量量化为离散 token

* **分层量化**：支持 s1\_bits 和 s2\_bits 两级量化精度

**主要方法**：

```python
# 编码：数据 -> token 索引
indices = tokenizer.encode(data, half=False)

# 解码：token 索引 -> 重构数据
reconstructed = tokenizer.decode(indices, half=False)
```

### 3.2 Kronos（预测模型）

**功能**：基于历史 token 序列预测未来的 token

**核心技术**：

* **解码器架构**：使用 Transformer 解码器进行自回归预测

* **因果注意力**：确保预测时只能看到历史信息

* **多尺度预测**：支持不同长度的预测窗口

**主要参数**：

* `s1_bits`, `s2_bits`：量化位数

* `n_layers`：Transformer 层数

* `d_model`：模型维度

* `n_heads`：注意力头数

### 3.3 KronosPredictor（预测器）

**功能**：端到端的预测接口，处理数据预处理、预测和后处理

**核心功能**：

* **数据标准化**：自动处理数据归一化和反归一化

* **批量预测**：支持多个时间序列的并行预测

* **采样策略**：支持温度采样、核采样等多种采样方法

**使用示例**：

```python
predictor = KronosPredictor(model, tokenizer, device="cuda:0")
predictions = predictor.predict(
    df=historical_data,
    x_timestamp=historical_timestamps,
    y_timestamp=future_timestamps,
    pred_len=24,
    T=1.0,
    top_p=0.9
)
```

### 3.4 BSQuantizer（量化器）

**功能**：实现二进制球面量化算法

**技术原理**：

* **球面投影**：将向量投影到单位球面

* **二进制编码**：使用二进制码本进行量化

* **分层结构**：支持粗粒度和细粒度两级量化

**关键参数**：

* `beta`：量化强度参数

* `gamma0`, `gamma`：球面投影参数

* `zeta`：正则化参数

* `group_size`：分组大小

## 4. 模型规格

| 模型           | 参数量    | 上下文长度 | 分词器                   | 开源状态 |
| ------------ | ------ | ----- | --------------------- | ---- |
| Kronos-mini  | 4.1M   | 2048  | Kronos-Tokenizer-2k   | ✅    |
| Kronos-small | 24.7M  | 512   | Kronos-Tokenizer-base | ✅    |
| Kronos-base  | 102.3M | 512   | Kronos-Tokenizer-base | ✅    |
| Kronos-large | 499.2M | 512   | Kronos-Tokenizer-base | ❌    |

## 5. 安装和配置

### 5.1 环境要求

* **Python**: 3.10+

* **PyTorch**: 2.0+

* **CUDA**: 11.8+ (GPU 推理)

* **内存**: 8GB+ (mini), 16GB+ (small/base)

* **存储**: 10GB+ (模型和数据)

### 5.2 安装步骤

1. **克隆项目**

```bash
git clone https://github.com/shiyu-coder/Kronos.git
cd Kronos
```

1. **安装依赖**

```bash
pip install -r requirements.txt
```

1. **验证安装**

```bash
python examples/prediction_example.py
```

### 5.3 Web 界面部署

1. **安装 Web 依赖**

```bash
cd webui
pip install -r requirements.txt
```

1. **启动服务**

```bash
python app.py
# 或使用脚本
bash start.sh
```

1. **访问界面**

```
http://localhost:5000
```

## 6. 使用指南

### 6.1 快速开始

**基础预测示例**：

```python
from model import Kronos, KronosTokenizer, KronosPredictor
import pandas as pd

# 1. 加载模型
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")

# 2. 创建预测器
predictor = KronosPredictor(model, tokenizer, device="cuda:0")

# 3. 准备数据
df = pd.read_csv("your_data.csv")
x_df = df[['open', 'high', 'low', 'close', 'volume', 'amount']]
x_timestamp = pd.to_datetime(df['timestamp'])

# 4. 生成预测
predictions = predictor.predict(
    df=x_df,
    x_timestamp=x_timestamp,
    y_timestamp=future_timestamps,
    pred_len=24
)
```

### 6.2 批量预测

```python
# 准备多个数据集
df_list = [df1, df2, df3]
x_timestamp_list = [ts1, ts2, ts3]
y_timestamp_list = [future_ts1, future_ts2, future_ts3]

# 批量预测
predictions_list = predictor.predict_batch(
    df_list=df_list,
    x_timestamp_list=x_timestamp_list,
    y_timestamp_list=y_timestamp_list,
    pred_len=24,
    verbose=True
)
```

### 6.3 数据格式要求

**必需列**：

* `open`: 开盘价

* `high`: 最高价

* `low`: 最低价

* `close`: 收盘价

**可选列**：

* `volume`: 成交量

* `amount`: 成交额

* `timestamp`: 时间戳

**数据格式示例**：

```csv
timestamp,open,high,low,close,volume,amount
2024-01-01 09:30:00,100.0,102.0,99.0,101.0,1000000,101000000
2024-01-01 09:35:00,101.0,103.0,100.0,102.0,1200000,122400000
```

## 7. 微调训练

### 7.1 配置文件

编辑 `finetune/config.py` 设置训练参数：

```python
class Config:
    # 数据路径
    qlib_data_path = "~/.qlib/qlib_data/cn_data"
    dataset_path = "./data/processed_datasets"
    
    # 训练参数
    epochs = 30
    batch_size = 50
    tokenizer_learning_rate = 2e-4
    predictor_learning_rate = 4e-5
    
    # 模型路径
    pretrained_tokenizer_path = "NeoQuasar/Kronos-Tokenizer-base"
    pretrained_predictor_path = "NeoQuasar/Kronos-small"
```

### 7.2 数据准备

```bash
# 预处理数据
python finetune/qlib_data_preprocess.py
```

### 7.3 训练流程

```bash
# 1. 微调分词器
torchrun --standalone --nproc_per_node=2 finetune/train_tokenizer.py

# 2. 微调预测器
torchrun --standalone --nproc_per_node=2 finetune/train_predictor.py

# 3. 评估模型
python finetune/qlib_test.py --device cuda:0
```

## 8. API 使用

### 8.1 启动 API 服务

```bash
cd webui
python app.py
```

### 8.2 API 调用示例

**单次预测**：

```python
import requests

response = requests.post('http://localhost:5000/api/predict', json={
    "data": [
        {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 1000000}
    ],
    "model_name": "kronos-small",
    "pred_len": 24,
    "temperature": 1.0,
    "top_p": 0.9
})

predictions = response.json()
```

**批量预测**：

```python
response = requests.post('http://localhost:5000/api/predict_batch', json={
    "datasets": [dataset1, dataset2, dataset3],
    "model_name": "kronos-base",
    "pred_len": 48
})
```

## 9. 性能优化

### 9.1 GPU 优化

* **模型并行**：大模型可使用多 GPU 并行

* **批处理**：增大 batch\_size 提高 GPU 利用率

* **混合精度**：使用 FP16 减少显存占用

### 9.2 推理优化

* **模型缓存**：预加载常用模型到内存

* **批量推理**：合并多个请求进行批量处理

* **异步处理**：使用异步队列处理长时间任务

### 9.3 内存优化

* **梯度检查点**：训练时使用梯度检查点节省内存

* **数据流水线**：优化数据加载和预处理流程

* **模型量化**：使用 INT8 量化减少模型大小

## 10. 故障排除

### 10.1 常见问题

**Q: 模型加载失败**

```
A: 检查网络连接和 Hugging Face Hub 访问权限
   可以设置 HF_ENDPOINT 环境变量使用镜像站点
```

**Q: GPU 内存不足**

```
A: 减小 batch_size 或使用更小的模型
   可以使用 CPU 推理作为备选方案
```

**Q: 预测结果异常**

```
A: 检查输入数据格式和数值范围
   确保数据已正确标准化
```

### 10.2 调试技巧

* **启用详细日志**：设置 `verbose=True`

* **检查数据质量**：验证输入数据的完整性

* **逐步调试**：从简单示例开始逐步增加复杂度

## 11. 贡献指南

### 11.1 开发环境

```bash
# 安装开发依赖
pip install -r requirements-dev.txt

# 运行测试
python -m pytest tests/

# 代码格式化
black model/ finetune/ webui/
```

### 11.2 提交规范

* **代码风格**：遵循 PEP 8 规范

* **测试覆盖**：新功能需要包含单元测试

* **文档更新**：更新相关文档和示例

## 12. 许可证

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE) 文件。

## 13. 引用

如果您在研究中使用了 Kronos，请引用我们的论文：

```bibtex
@misc{shi2025kronos,
      title={Kronos: A Foundation Model for the Language of Financial Markets}, 
      author={Yu Shi and Zongliang Fu and Shuo Chen and Bohan Zhao and Wei Xu and Changshui Zhang and Jian Li},
      year={2025},
      eprint={2508.02739},
      archivePrefix={arXiv},
      primaryClass={q-fin.ST},
      url={https://arxiv.org/abs/2508.02739}, 
}
```

