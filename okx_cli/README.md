# OKX CLI - 交易对预测模型训练平台

OKX CLI 是一个专为 Kronos 模型设计的命令行工具，用于获取 OKX 交易所数据、训练模型和进行价格预测。

## 功能特性

- 🚀 **高性能下载**: 异步并发下载，支持 20 请求/3秒 的高速数据获取
- 🔄 **数据获取**: 从 OKX API 获取历史 K 线数据
- 💾 **实时写入**: 持续写入同一数据文件，支持断点续传
- 🤖 **模型训练**: 使用 Kronos 模型进行微调训练
- 📈 **价格预测**: 基于训练模型进行价格预测
- 📊 **批量处理**: 支持批量预测和数据处理
- 🔧 **配置管理**: 灵活的配置文件和环境变量支持
- 📝 **详细日志**: 完整的操作日志和错误追踪
- 🌐 **代理支持**: 默认支持网络代理，适应各种网络环境

## 安装

### 方式一：直接安装
```bash
cd okx_cli
pip install -e .
```

### 方式二：安装依赖
```bash
cd okx_cli
pip install -r requirements.txt
```

## 配置

### 1. 创建配置文件
```bash
cp config.example.yaml config.yaml
```

### 2. 设置环境变量
```bash
cp .env.example .env
```

### 3. 配置 OKX API 凭据
在 `config.yaml` 或 `.env` 文件中填入您的 OKX API 凭据：
- API Key
- Secret Key  
- Passphrase

## 使用方法

### 数据下载 (推荐使用异步版本)

#### 异步高性能下载
```bash
# 使用配置文件默认参数下载 (推荐)
okx-cli async-download

# 下载指定交易对数据
okx-cli async-download -s BTC-USDT -d 30

# 下载不同时间周期数据
okx-cli async-download -s ETH-USDT -t 5m -d 7

# 强制重新下载
okx-cli async-download -s BTC-USDT -d 30 --force

# 详细模式查看下载进度
okx-cli async-download --verbose
```

#### 传统数据获取
```bash
# 获取 BTC-USDT 1小时 K线数据
okx-cli fetch --pair BTC-USDT --timeframe 1H --days 30

# 获取多个交易对数据
okx-cli fetch --pair BTC-USDT,ETH-USDT --timeframe 1H --days 7

# 指定输出格式和路径
okx-cli fetch --pair BTC-USDT --timeframe 1H --days 30 --format parquet --output ./data/
```

### 模型训练
```bash
# 使用默认参数训练
okx-cli finetune --data ./data/BTC-USDT_1H.csv

# 自定义训练参数
okx-cli finetune --data ./data/BTC-USDT_1H.csv --epochs 20 --batch-size 64 --learning-rate 0.001

# 从检查点恢复训练
okx-cli finetune --data ./data/BTC-USDT_1H.csv --resume ./checkpoints/model_epoch_10.pt
```

### 价格预测
```bash
# 单次预测
okx-cli predict --model ./model/kronos_btc.pt --data ./data/BTC-USDT_1H.csv

# 实时预测
okx-cli predict --model ./model/kronos_btc.pt --pair BTC-USDT --realtime

# 批量预测
okx-cli predict --model ./model/kronos_btc.pt --data ./data/ --batch --output ./predictions/
```

### 其他命令
```bash
# 查看版本
okx-cli version

# 检查状态
okx-cli status

# 测试 API 连接
okx-cli fetch --pair BTC-USDT --test-connection
```

## 命令参数

### async-download 命令 (推荐)
- `--symbol, -s`: 交易对符号 (如 ETH-USDT)，默认从配置文件读取
- `--days, -d`: 下载天数，默认从配置文件读取 (默认 1095 天/3年)
- `--timeframe, -t`: 时间周期 (1m, 5m, 1H 等)，默认从配置文件读取
- `--output, -o`: 输出文件路径，默认自动生成
- `--config, -c`: 配置文件路径 (默认 config.yaml)
- `--force, -f`: 强制重新下载，忽略断点续传
- `--verbose, -v`: 显示详细日志和进度信息

**特性:**
- ⚡ 异步并发下载 (20 请求/3秒)
- 💾 实时数据写入和排序
- 🔄 断点续传支持
- 📊 实时进度条显示
- 🌐 自动使用网络代理
- 🛡️ 自动错误重试

### fetch 命令
- `--pair`: 交易对 (如 BTC-USDT)
- `--timeframe`: 时间周期 (1m, 5m, 1H, 1D 等)
- `--days`: 获取天数
- `--start-date`: 开始日期
- `--end-date`: 结束日期
- `--format`: 输出格式 (csv, parquet)
- `--output`: 输出目录
- `--overwrite`: 覆盖已存在文件
- `--no-indicators`: 跳过技术指标计算

### finetune 命令
- `--data`: 训练数据路径
- `--model`: 预训练模型路径
- `--output`: 输出模型路径
- `--epochs`: 训练轮数
- `--batch-size`: 批次大小
- `--learning-rate`: 学习率
- `--validation-split`: 验证集比例
- `--early-stopping`: 启用早停
- `--gpu`: 使用 GPU

### predict 命令
- `--model`: 模型路径
- `--data`: 输入数据
- `--pair`: 交易对
- `--horizon`: 预测时间范围
- `--confidence`: 置信度阈值
- `--output`: 输出文件
- `--realtime`: 实时预测
- `--plot`: 生成预测图表

## 配置文件说明

### config.yaml
主配置文件，包含：
- OKX API 设置
- 数据下载配置 (并发、重试、存储等)
- 网络代理配置
- 数据处理参数
- 模型训练参数
- 日志配置

**下载配置示例:**
```yaml
download:
  concurrency:
    max_concurrent_requests: 20    # 最大并发请求数
    rate_limit_period: 3          # 速率限制周期 (秒)
    batch_size: 300               # 每批次数据量
  defaults:
    symbol: "ETH-USDT"
    timeframe: "1m"
    days: 1095                    # 默认下载 3 年数据
  storage:
    data_dir: "./data/processed_datasets"
    buffer_size: 1000             # 写入缓冲区大小
```

### .env
环境变量文件，包含：
- API 凭据
- 目录路径
- 默认设置

## 目录结构

```
okx_cli/
├── __init__.py
├── main.py              # CLI 主入口
├── commands/            # CLI 命令
│   ├── async_download.py # 异步高性能下载
│   ├── download.py      # 传统数据下载
│   ├── fetch.py         # 数据获取
│   ├── finetune.py      # 模型训练
│   └── predict.py       # 价格预测
├── core/                # 核心功能
│   ├── async_downloader.py # 异步下载器
│   ├── okx_api.py       # OKX API 客户端
│   ├── data_converter.py # 数据转换
│   └── config.py        # 配置管理
├── utils/               # 工具函数
│   ├── logger.py        # 日志工具
│   └── helpers.py       # 辅助函数
├── config.example.yaml  # 配置示例
├── .env.example         # 环境变量示例
└── requirements.txt     # 依赖列表
```

## 故障排除

### 常见问题

1. **API 认证失败**
   - 检查 API 凭据是否正确
   - 确认 API 权限设置
   - 验证时间同步

2. **数据获取失败**
   - 检查网络连接
   - 验证交易对格式
   - 确认时间范围有效

3. **模型训练错误**
   - 检查数据格式
   - 验证模型路径
   - 确认 GPU 可用性

### 日志查看
```bash
# 查看详细日志
okx-cli --verbose [command]

# 查看日志文件
tail -f ./logs/okx_cli.log
```

## 开发

### 运行测试
```bash
pytest tests/
```

### 代码格式化
```bash
black okx_cli/
flake8 okx_cli/
```

## 许可证

MIT License

## 支持

如有问题或建议，请提交 Issue 或联系开发团队。