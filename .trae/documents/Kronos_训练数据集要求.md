# Kronos 训练数据集要求

## 1. 概述

Kronos 是专门为金融时间序列预测设计的开源基础模型，支持两种主要的数据使用场景：
- **基础预测**：使用预训练模型进行直接预测
- **模型微调**：使用自定义数据集对模型进行微调训练

本文档详细说明了 Kronos 模型在这两种场景下的数据集要求、格式规范和准备流程。

## 2. 数据格式要求

### 2.1 基础数据结构

Kronos 模型主要处理金融 K 线数据，核心数据结构为 **OHLCV** 格式：

| 字段名 | 数据类型 | 必需性 | 描述 |
|--------|----------|--------|------|
| open | float | 必需 | 开盘价 |
| high | float | 必需 | 最高价 |
| low | float | 必需 | 最低价 |
| close | float | 必需 | 收盘价 |
| volume | float | 可选 | 成交量 |
| amount | float | 可选 | 成交额 |
| timestamps | datetime | 推荐 | 时间戳 |

### 2.2 时间戳要求

- **格式**：支持多种时间戳格式，包括 `timestamps`、`timestamp`、`date`
- **类型**：pandas datetime 格式
- **连续性**：时间序列应保持连续性，避免大的时间间隔
- **时区**：建议使用统一时区，避免时区混乱

### 2.3 数据质量要求

- **完整性**：避免缺失值（NaN），如有缺失值会在预处理时自动删除
- **数值范围**：价格和成交量应为正数
- **时间顺序**：数据应按时间顺序排列
- **数据精度**：建议保持适当的小数位数精度

## 3. 支持的文件格式

### 3.1 CSV 格式
```csv
timestamps,open,high,low,close,volume,amount
2024-01-01 09:30:00,100.0,102.5,99.8,101.2,1000000,101200000
2024-01-01 09:35:00,101.2,103.0,100.5,102.8,1200000,123360000
```

### 3.2 Feather 格式
- 支持 Apache Arrow Feather 格式
- 提供更快的读写性能
- 保持数据类型信息

### 3.3 Pickle 格式（微调专用）
- 用于微调训练的预处理数据
- 存储格式：`{symbol: DataFrame}` 字典结构
- 文件名：`train_data.pkl`、`val_data.pkl`、`test_data.pkl`

## 4. 数据存储位置和路径配置

### 4.1 基础预测数据
```
examples/data/
├── XSHG_5min_600977.csv          # 示例股票数据
├── BTC_USDT_USDT-5m-futures.feather  # 示例期货数据
└── your_custom_data.csv          # 自定义数据文件
```

### 4.2 微调训练数据

#### Qlib 原始数据路径
```
~/.qlib/qlib_data/cn_data/        # Qlib 中国市场数据
```

#### 预处理后数据路径
```
./data/processed_datasets/
├── train_data.pkl                # 训练集
├── val_data.pkl                  # 验证集
└── test_data.pkl                 # 测试集
```

### 4.3 配置文件路径设置

在 `finetune/config.py` 中配置：
```python
# Qlib 数据路径
self.qlib_data_path = "~/.qlib/qlib_data/cn_data"

# 预处理数据保存路径
self.dataset_path = "./data/processed_datasets"

# 支持的特征列表
self.feature_list = ['open', 'high', 'low', 'close', 'vol', 'amt']
```

## 5. 数据预处理要求

### 5.1 滑动窗口参数
```python
lookback_window = 90      # 历史回看窗口长度
predict_window = 10       # 预测窗口长度
max_context = 512         # 模型最大上下文长度
```

### 5.2 数据归一化
- **方法**：实例级别归一化（Instance-level normalization）
- **公式**：`(x - mean) / (std + 1e-5)`
- **裁剪**：数值裁剪到 `[-clip, clip]` 范围内（默认 clip=5.0）

### 5.3 时间特征生成
自动生成以下时间特征：
```python
time_feature_list = ['minute', 'hour', 'weekday', 'day', 'month']
```

### 5.4 数据过滤条件
- 过滤掉长度不足 `lookback_window + predict_window + 1` 的序列
- 自动删除包含 NaN 值的记录

## 6. 数据集分割策略

### 6.1 时间范围配置
```python
# 训练集时间范围
train_time_range = ["2011-01-01", "2022-12-31"]

# 验证集时间范围  
val_time_range = ["2022-09-01", "2024-06-30"]

# 测试集时间范围
test_time_range = ["2024-04-01", "2025-06-05"]

# 回测时间范围
backtest_time_range = ["2024-07-01", "2025-06-05"]
```

### 6.2 分割原则
- **时间顺序**：严格按照时间顺序分割，避免数据泄露
- **重叠设计**：验证集和测试集的开始时间早于前一个集合的结束时间，以适应 `lookback_window`
- **连续性**：确保各个数据集之间的时间连续性

## 7. 数据准备流程

### 7.1 基础预测数据准备

#### 步骤 1：数据文件准备
```python
import pandas as pd

# 读取数据文件
df = pd.read_csv("./data/your_data.csv")

# 转换时间戳
df['timestamps'] = pd.to_datetime(df['timestamps'])

# 确保包含必需列
required_columns = ['open', 'high', 'low', 'close']
assert all(col in df.columns for col in required_columns)
```

#### 步骤 2：数据验证
```python
# 检查数据完整性
assert not df[required_columns].isnull().any().any()

# 检查数据长度
min_length = lookback_window + predict_window
assert len(df) >= min_length
```

### 7.2 微调训练数据准备

#### 步骤 1：安装和配置 Qlib
```bash
pip install qlib
```

#### 步骤 2：下载 Qlib 数据
```python
import qlib
from qlib.data import D

# 初始化 Qlib
qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")

# 数据会自动下载到指定路径
```

#### 步骤 3：运行数据预处理
```bash
cd finetune
python qlib_data_preprocess.py
```

#### 步骤 4：验证预处理结果
```python
import pickle

# 检查生成的数据文件
with open("./data/processed_datasets/train_data.pkl", 'rb') as f:
    train_data = pickle.load(f)
    
print(f"训练数据包含 {len(train_data)} 个股票")
print(f"示例股票数据形状: {list(train_data.values())[0].shape}")
```

## 8. 示例数据格式

### 8.1 CSV 文件示例
```csv
timestamps,open,high,low,close,volume,amount
2024-01-01 09:30:00,3150.25,3155.80,3148.90,3152.45,125000000,394065625000
2024-01-01 09:35:00,3152.45,3158.20,3150.10,3156.80,118000000,372284000000
2024-01-01 09:40:00,3156.80,3162.35,3154.25,3160.15,132000000,416899800000
2024-01-01 09:45:00,3160.15,3165.70,3157.80,3163.25,128000000,404736000000
```

### 8.2 预处理后数据结构
```python
# train_data.pkl 结构示例
{
    'SH000001': DataFrame with columns ['open', 'high', 'low', 'close', 'vol', 'amt'],
    'SH000002': DataFrame with columns ['open', 'high', 'low', 'close', 'vol', 'amt'],
    ...
}
```

## 9. 数据验证和质量检查

### 9.1 Web UI 数据验证
使用 Kronos Web UI 进行数据验证：
```bash
cd webui
python app.py
```

访问 `http://localhost:5000` 上传数据文件进行验证。

### 9.2 数据质量检查清单
- [ ] 时间戳格式正确且连续
- [ ] OHLC 数据逻辑合理（high ≥ max(open,close), low ≤ min(open,close)）
- [ ] 无缺失值或异常值
- [ ] 数据长度满足最小要求
- [ ] 文件格式正确（CSV/Feather）
- [ ] 列名符合规范

### 9.3 常见数据问题及解决方案

| 问题 | 症状 | 解决方案 |
|------|------|----------|
| 时间戳缺失 | 无法生成时间特征 | 添加 timestamps 列或使用默认时间序列 |
| 数据长度不足 | 训练时报错 | 确保数据长度 ≥ lookback_window + predict_window |
| 缺失值过多 | 预处理后数据为空 | 清理数据或使用插值方法填充 |
| 时间不连续 | 预测结果异常 | 检查并修复时间序列的连续性 |
| 数值范围异常 | 模型性能差 | 检查价格和成交量的合理性 |

## 10. 性能优化建议

### 10.1 数据存储优化
- 使用 Feather 格式提高读写速度
- 对于大数据集，考虑分批处理
- 预处理后的数据使用 pickle 格式缓存

### 10.2 内存优化
- 及时释放不需要的数据对象
- 使用适当的数据类型（如 float32 而非 float64）
- 分批加载大数据集

### 10.3 训练效率优化
```python
# 配置合适的批次大小和迭代次数
batch_size = 50
n_train_iter = 2000 * batch_size  # 每个 epoch 的样本数
n_val_iter = 400 * batch_size     # 验证集样本数
```

## 11. 常见问题和注意事项

### 11.1 数据兼容性
- 确保时间戳格式与 pandas 兼容
- 注意不同交易所的数据格式差异
- 统一数据的时区和交易时间

### 11.2 模型限制
- 最大上下文长度限制为 512
- 输入特征维度固定为 6（OHLCV + amount）
- 时间特征维度固定为 5

### 11.3 部署注意事项
- 生产环境中确保数据实时性
- 建立数据质量监控机制
- 定期更新和重新训练模型

### 11.4 许可和合规
- 确保数据使用符合相关法规
- 注意数据提供商的使用条款
- 保护用户数据隐私

## 12. 技术支持和资源

### 12.1 相关文档
- [Kronos 项目文档](./Kronos_项目文档.md)
- [Kronos 技术架构文档](./Kronos_技术架构文档.md)
- [Qlib 官方文档](https://qlib.readthedocs.io/)

### 12.2 示例代码
- `examples/prediction_example.py` - 基础预测示例
- `examples/prediction_batch_example.py` - 批量预测示例
- `finetune/qlib_data_preprocess.py` - 数据预处理示例

### 12.3 社区支持
- GitHub Issues: 报告问题和获取帮助
- 项目文档: 查看最新的使用指南
- 示例代码: 参考完整的实现示例

---

**注意**：本文档基于 Kronos 项目的当前版本编写，具体要求可能随版本更新而变化。建议定期查看项目文档以获取最新信息。