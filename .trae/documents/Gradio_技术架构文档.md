# Gradio Web 应用技术架构文档

## 1. 架构设计

```mermaid
graph TD
    A[用户浏览器] --> B[Gradio Frontend]
    B --> C[Python Backend]
    C --> D[独立实现的核心模块]
    C --> E[独立实现的 OKX REST 客户端]
    C --> F[独立实现的 OKX WebSocket 客户端]
    C --> G[Kronos 模型集成]
    C --> H[HTTP SSE 服务]
    C --> I[时间颗粒度转换器]
    
    subgraph "前端层 (Gradio)"
        B
        J[实时图表渲染]
        K[多颗粒度切换]
        L[交互式界面组件]
    end
    
    subgraph "后端层 (gradio/ 独立实现)"
        C
        D
        E
        F
        G
        H
        I
    end
    
    subgraph "数据层"
        M[{SYMBOL}_1m.csv 文件]
        N[转换后的 1h/1d 数据]
        O[模型检查点]
        P[预测结果 JSON]
        Q[图表缓存]
    end
    
    subgraph "外部服务"
        R[OKX REST API]
        S[OKX WebSocket API]
    end
    
    subgraph "参考代码 (不调用)"
        T[okx_api/ 目录]
        U[webui/ 目录]
    end
    
    E --> R
    F --> S
    C --> M
    I --> N
    C --> O
    C --> P
    H --> Q
    H --> J
    H --> K
```

## 2. 技术描述

- **前端**: Gradio@4.0+ + plotly@5.0+ + 自定义 CSS
- **后端**: Python@3.10 + asyncio + FastAPI (SSE 支持)
- **环境管理**: conda (kronos_gradio 环境) + uv (依赖管理)
- **核心依赖**: torch@2.0+, pandas@2.0+, aiohttp@3.8+, websockets@11.0+
- **数据存储**: 本地文件系统 ({SYMBOL}_1m.csv 格式)
- **实时通信**: HTTP SSE (图表) + WebSocket (价格推送)

## 3. 路由定义

| 路由 | 功能 |
|------|------|
| / | 主页，系统概览和四步工作流程导航 |
| /download | 数据下载页面（步骤0），配置下载和进度监控 |
| /train | 模型微调页面（步骤1），训练配置和进度监控 |
| /predict | 预测推理页面（步骤2），预测执行和结果展示 |
| /charts | 图表可视化页面（步骤3），交互式图表生成 |
| /trading | 模拟交易页面，交易执行和风险控制 |

## 4. API 定义

### 4.1 核心 API

数据下载相关
```
POST /api/download/start
```

请求:
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| symbol | string | true | 交易对符号 (如 BTC-USDT) |
| days | integer | true | 下载天数 (默认 1095) |
| timeframe | string | true | 时间颗粒度 (固定 1m) |

响应:
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| task_id | string | 下载任务 ID |
| status | string | 任务状态 |

模型微调相关
```
POST /api/train/start
```

请求:
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| data_file | string | true | 数据文件路径 |
| learning_rate | float | false | 学习率 (默认 1e-4) |
| batch_size | integer | false | 批次大小 (默认 8) |
| epochs | integer | false | 训练轮数 (默认 10) |

响应:
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| task_id | string | 训练任务 ID |
| status | string | 任务状态 |

预测推理相关
```
POST /api/predict/start
```

请求:
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| model_path | string | true | 模型路径 |
| data_file | string | true | 数据文件路径 |
| timeframe | string | true | 时间颗粒度 |
| pred_len | integer | true | 预测长度 |

响应:
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| prediction_file | string | 预测结果文件路径 |
| status | string | 预测状态 |

图表生成相关
```
POST /api/charts/generate
```

请求:
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| prediction_file | string | true | 预测结果文件路径 |
| timeframe | string | true | 时间颗粒度 |

响应:
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| chart_data | object | 图表数据 |
| status | string | 生成状态 |

模拟交易相关
```
POST /api/trading/place_order
```

请求:
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| instId | string | true | 交易对 |
| tdMode | string | true | 交易模式 |
| side | string | true | 买卖方向 |
| ordType | string | true | 订单类型 |
| sz | string | true | 数量 |
| px | string | false | 价格 (限价单必需) |

响应:
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| ordId | string | 订单 ID |
| status | string | 订单状态 |

## 5. 服务器架构图

```mermaid
graph TD
    A[Gradio Frontend] --> B[路由控制器]
    B --> C[业务逻辑层]
    C --> D[数据访问层]
    D --> E[(本地文件系统)]

    subgraph "业务逻辑层"
        C1[数据下载服务]
        C2[模型训练服务]
        C3[预测推理服务]
        C4[图表生成服务]
        C5[模拟交易服务]
    end

    subgraph "外部接口层"
        F[OKX REST 客户端]
        G[OKX WebSocket 客户端]
        H[Kronos 模型接口]
    end

    subgraph "实时通信层"
        I[SSE 事件流]
        J[WebSocket 连接池]
    end

    C --> C1
    C --> C2
    C --> C3
    C --> C4
    C --> C5
    
    C1 --> F
    C5 --> F
    C4 --> I
    C5 --> J
    C2 --> H
    C3 --> H
```

## 6. 数据模型

### 6.1 数据模型定义

```mermaid
erDiagram
    KLINE_DATA ||--o{ PREDICTION_RESULT : generates
    PREDICTION_RESULT ||--o{ CHART_DATA : creates
    TRADING_CONFIG ||--o{ ORDER : places

    KLINE_DATA {
        datetime timestamps PK
        float open
        float high
        float low
        float close
        float volume
        float amount
        string symbol
        string timeframe
    }

    PREDICTION_RESULT {
        string id PK
        datetime timestamp
        string model_path
        string data_source
        json predictions
        json metadata
    }

    CHART_DATA {
        string id PK
        string prediction_id FK
        json chart_config
        json plot_data
        datetime created_at
    }

    TRADING_CONFIG {
        string id PK
        string api_key
        string secret_key
        string passphrase
        string environment
        json risk_settings
    }

    ORDER {
        string ordId PK
        string instId
        string side
        string ordType
        float sz
        float px
        string status
        datetime created_at
    }
```

### 6.2 数据定义语言

K线数据表 (CSV 文件格式)
```csv
timestamps,open,high,low,close,volume,amount
2024-01-01 00:00:00,42000.0,42100.0,41900.0,42050.0,1.5,63075.0
2024-01-01 00:01:00,42050.0,42150.0,42000.0,42100.0,2.1,88410.0
```

预测结果表 (JSON 文件格式)
```json
{
  "metadata": {
    "timestamp": "20241201_120000",
    "model_type": "Kronos",
    "symbol": "BTC-USDT",
    "timeframe": "1m",
    "lookback_window": 512,
    "predict_window": 120
  },
  "predictions": [
    {
      "timestamp": "2024-01-01 01:00:00",
      "open": 42100.0,
      "high": 42200.0,
      "low": 42050.0,
      "close": 42150.0,
      "volume": 1.8
    }
  ]
}
```

交易配置表 (JSON 配置文件)
```json
{
  "api_config": {
    "api_key": "your_api_key",
    "secret_key": "your_secret_key", 
    "passphrase": "your_passphrase",
    "environment": "1",
    "base_url": "https://www.okx.com"
  },
  "risk_settings": {
    "max_position_size": 1000.0,
    "stop_loss_pct": 0.02,
    "take_profit_pct": 0.05,
    "max_daily_loss": 500.0
  }
}
```

## 7. 核心模块架构

### 7.1 数据下载模块 (gradio/core/downloader.py)

```python
class OKXDataDownloader:
    """独立实现的 OKX 数据下载器"""
    
    async def download_historical_data(self, symbol: str, days: int) -> dict:
        """下载历史数据，参考 main.py step_0_download_data 实现"""
        pass
    
    async def update_incremental_data(self, symbol: str) -> dict:
        """增量更新数据"""
        pass
    
    def _save_to_csv(self, data: list, symbol: str) -> str:
        """保存为 {SYMBOL}_1m.csv 格式"""
        pass
```

### 7.2 模型训练模块 (gradio/core/trainer.py)

```python
class KronosTrainer:
    """Kronos 模型训练器"""
    
    def start_training(self, config: dict) -> str:
        """开始训练，参考 main.py step_1_finetune_model 实现"""
        pass
    
    def monitor_training_progress(self, task_id: str) -> dict:
        """监控训练进度"""
        pass
    
    def get_available_models(self) -> list:
        """获取可用模型列表"""
        pass
```

### 7.3 预测推理模块 (gradio/core/predictor.py)

```python
class KronosPredictor:
    """Kronos 预测推理器"""
    
    async def predict(self, model_path: str, data_file: str, config: dict) -> dict:
        """执行预测，参考 main.py step_2_predict 实现"""
        pass
    
    def load_model(self, model_path: str) -> bool:
        """加载模型"""
        pass
    
    def preprocess_data(self, data_file: str, timeframe: str) -> pd.DataFrame:
        """数据预处理"""
        pass
```

### 7.4 图表生成模块 (gradio/core/chart_generator.py)

```python
class ChartGenerator:
    """图表生成器"""
    
    def generate_prediction_chart(self, prediction_file: str) -> dict:
        """生成预测图表，参考 main.py step_3_generate_charts 实现"""
        pass
    
    def create_realtime_chart(self, symbol: str, timeframe: str) -> dict:
        """创建实时图表"""
        pass
    
    def convert_timeframe(self, data: pd.DataFrame, target_timeframe: str) -> pd.DataFrame:
        """时间颗粒度转换"""
        pass
```

### 7.5 模拟交易模块 (gradio/core/trading.py)

```python
class OKXTradingClient:
    """独立实现的 OKX 交易客户端"""
    
    def __init__(self, api_key: str, secret_key: str, passphrase: str, flag: str = '1'):
        """初始化交易客户端，flag='1' 表示模拟盘"""
        pass
    
    async def place_order(self, order_data: dict) -> dict:
        """下单操作"""
        pass
    
    async def cancel_order(self, ord_id: str, inst_id: str) -> dict:
        """撤单操作"""
        pass
    
    async def get_account_balance(self) -> dict:
        """查询账户余额"""
        pass
    
    async def get_positions(self) -> dict:
        """查询持仓信息"""
        pass
    
    async def get_orders(self, status: str = 'live') -> dict:
        """查询订单列表"""
        pass
```

### 7.6 实时通信模块 (gradio/core/realtime.py)

```python
class SSEManager:
    """HTTP SSE 事件流管理器"""
    
    def start_chart_stream(self, chart_id: str) -> AsyncGenerator:
        """启动图表数据流"""
        pass
    
    def update_chart_data(self, chart_id: str, data: dict):
        """更新图表数据"""
        pass

class WebSocketManager:
    """WebSocket 连接管理器"""
    
    async def connect_okx_websocket(self, symbol: str) -> bool:
        """连接 OKX WebSocket"""
        pass
    
    async def subscribe_kline(self, symbol: str, timeframe: str):
        """订阅 K 线数据"""
        pass
    
    def broadcast_price_update(self, data: dict):
        """广播价格更新"""
        pass
```

## 8. 页面技术实现方案

### 8.1 主页 (gradio/pages/home.py)

```python
def create_home_page():
    """创建主页界面"""
    with gr.Blocks(title="Kronos 预测平台") as home:
        gr.Markdown("# 🚀 Kronos 时间序列预测平台")
        
        # 系统状态卡片
        with gr.Row():
            status_card = gr.HTML()
            
        # 四步工作流程导航
        with gr.Row():
            step0_btn = gr.Button("步骤0: 数据下载", variant="primary")
            step1_btn = gr.Button("步骤1: 模型微调", variant="secondary") 
            step2_btn = gr.Button("步骤2: 预测推理", variant="secondary")
            step3_btn = gr.Button("步骤3: 图表生成", variant="secondary")
            
        # 快速操作区域
        with gr.Row():
            trading_btn = gr.Button("模拟交易", variant="stop")
            
    return home
```

### 8.2 数据下载页面 (gradio/pages/download.py)

```python
def create_download_page():
    """创建数据下载页面"""
    with gr.Blocks() as download:
        gr.Markdown("## 📊 步骤0: 数据下载")
        
        # 下载配置
        with gr.Row():
            symbol_input = gr.Dropdown(
                choices=["BTC-USDT", "ETH-USDT", "SOL-USDT"],
                value="BTC-USDT",
                label="交易对"
            )
            days_input = gr.Number(value=1095, label="下载天数")
            
        download_btn = gr.Button("开始下载", variant="primary")
        
        # 进度监控
        progress_bar = gr.Progress()
        status_text = gr.Textbox(label="下载状态", interactive=False)
        
        # 数据文件管理
        file_list = gr.DataFrame(label="数据文件列表")
        
        # 事件绑定
        download_btn.click(
            fn=start_download,
            inputs=[symbol_input, days_input],
            outputs=[status_text, file_list]
        )
        
    return download
```

### 8.3 模型微调页面 (gradio/pages/train.py)

```python
def create_train_page():
    """创建模型微调页面"""
    with gr.Blocks() as train:
        gr.Markdown("## 🔧 步骤1: 模型微调")
        
        # 训练参数配置
        with gr.Row():
            data_file_input = gr.Dropdown(label="数据文件")
            learning_rate_input = gr.Slider(
                minimum=1e-6, maximum=1e-2, value=1e-4,
                label="学习率", step=1e-6
            )
            
        with gr.Row():
            batch_size_input = gr.Slider(
                minimum=1, maximum=32, value=8,
                label="批次大小", step=1
            )
            epochs_input = gr.Slider(
                minimum=1, maximum=100, value=10,
                label="训练轮数", step=1
            )
            
        train_btn = gr.Button("开始训练", variant="primary")
        
        # 训练进度监控
        with gr.Row():
            loss_plot = gr.Plot(label="训练损失")
            metrics_plot = gr.Plot(label="验证指标")
            
        training_log = gr.Textbox(label="训练日志", lines=10)
        
        # 模型管理
        model_list = gr.DataFrame(label="已训练模型")
        
    return train
```

### 8.4 预测推理页面 (gradio/pages/predict.py)

```python
def create_predict_page():
    """创建预测推理页面"""
    with gr.Blocks() as predict:
        gr.Markdown("## 🔮 步骤2: 预测推理")
        
        # 预测参数设置
        with gr.Row():
            model_input = gr.Dropdown(label="选择模型")
            timeframe_input = gr.Dropdown(
                choices=["1m", "5m", "15m", "1H", "1D"],
                value="1m",
                label="时间颗粒度"
            )
            
        with gr.Row():
            pred_len_input = gr.Slider(
                minimum=1, maximum=500, value=120,
                label="预测长度", step=1
            )
            update_data_checkbox = gr.Checkbox(
                label="自动更新数据", value=True
            )
            
        predict_btn = gr.Button("开始预测", variant="primary")
        
        # 结果展示
        prediction_table = gr.DataFrame(label="预测结果")
        
        with gr.Row():
            stats_text = gr.Textbox(label="统计信息", lines=5)
            download_btn = gr.Button("下载结果", variant="secondary")
            
    return predict
```

### 8.5 图表可视化页面 (gradio/pages/charts.py)

```python
def create_charts_page():
    """创建图表可视化页面"""
    with gr.Blocks() as charts:
        gr.Markdown("## 📈 步骤3: 图表可视化")
        
        # 图表控制面板
        with gr.Row():
            prediction_file_input = gr.Dropdown(label="预测结果文件")
            timeframe_selector = gr.Radio(
                choices=["1m", "1h", "1d"],
                value="1m",
                label="显示颗粒度"
            )
            
        generate_chart_btn = gr.Button("生成图表", variant="primary")
        
        # 交互式图表
        chart_plot = gr.Plot(label="K线图表", height=600)
        
        # 实时更新控制
        with gr.Row():
            realtime_checkbox = gr.Checkbox(label="实时更新", value=False)
            refresh_btn = gr.Button("手动刷新", variant="secondary")
            
    return charts
```

### 8.6 模拟交易页面 (gradio/pages/trading.py)

```python
def create_trading_page():
    """创建模拟交易页面"""
    with gr.Blocks() as trading:
        gr.Markdown("## 💰 模拟交易")
        
        # API 配置
        with gr.Accordion("API 配置", open=False):
            api_key_input = gr.Textbox(label="API Key", type="password")
            secret_key_input = gr.Textbox(label="Secret Key", type="password")
            passphrase_input = gr.Textbox(label="Passphrase", type="password")
            test_connection_btn = gr.Button("测试连接")
            
        # 账户信息
        with gr.Row():
            balance_display = gr.JSON(label="账户余额")
            positions_display = gr.DataFrame(label="持仓信息")
            
        # 交易操作
        with gr.Row():
            with gr.Column():
                inst_id_input = gr.Dropdown(label="交易对")
                side_input = gr.Radio(choices=["buy", "sell"], label="方向")
                ord_type_input = gr.Radio(
                    choices=["market", "limit"], 
                    value="limit",
                    label="订单类型"
                )
                size_input = gr.Number(label="数量")
                price_input = gr.Number(label="价格")
                place_order_btn = gr.Button("下单", variant="primary")
                
        # 订单管理
        orders_table = gr.DataFrame(label="订单列表")
        
        # 风险控制
        with gr.Accordion("风险控制", open=True):
            stop_loss_input = gr.Number(label="止损价格")
            take_profit_input = gr.Number(label="止盈价格")
            max_position_input = gr.Number(label="最大仓位")
            
    return trading
```

## 9. 环境配置和部署

### 9.1 环境创建脚本 (gradio/setup_env.sh)

```bash
#!/bin/bash
# 创建 conda 环境
conda create -n kronos_gradio python=3.10 -y
conda activate kronos_gradio

# 安装 uv 包管理器
pip install uv

# 使用 uv 安装依赖
uv pip install gradio==4.44.0
uv pip install torch==2.0.1
uv pip install pandas==2.0.3
uv pip install plotly==5.17.0
uv pip install aiohttp==3.8.6
uv pip install websockets==11.0.3
uv pip install fastapi==0.104.1
uv pip install sse-starlette==1.6.5
```

### 9.2 启动脚本 (gradio/run.py)

```python
#!/usr/bin/env python3
"""
Gradio Web 应用启动脚本
"""
import gradio as gr
from pages.home import create_home_page
from pages.download import create_download_page
from pages.train import create_train_page
from pages.predict import create_predict_page
from pages.charts import create_charts_page
from pages.trading import create_trading_page

def main():
    """主启动函数"""
    
    # 创建多页面应用
    with gr.Blocks(
        title="Kronos 预测平台",
        theme=gr.themes.Soft(),
        css="custom.css"
    ) as app:
        
        # 创建标签页
        with gr.Tabs():
            with gr.TabItem("🏠 主页"):
                create_home_page()
                
            with gr.TabItem("📊 数据下载"):
                create_download_page()
                
            with gr.TabItem("🔧 模型微调"):
                create_train_page()
                
            with gr.TabItem("🔮 预测推理"):
                create_predict_page()
                
            with gr.TabItem("📈 图表可视化"):
                create_charts_page()
                
            with gr.TabItem("💰 模拟交易"):
                create_trading_page()
    
    # 启动应用
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=False
    )

if __name__ == "__main__":
    main()
```

### 9.3 错误处理策略

```python
class KronosError(Exception):
    """Kronos 应用基础异常类"""
    pass

class DataDownloadError(KronosError):
    """数据下载异常"""
    pass

class ModelTrainingError(KronosError):
    """模型训练异常"""
    pass

class PredictionError(KronosError):
    """预测推理异常"""
    pass

class TradingError(KronosError):
    """交易操作异常"""
    pass

# 错误处理装饰器
def handle_errors(func):
    """错误处理装饰器 - 直接报错，不使用降级操作"""
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            # 记录错误日志
            logger.error(f"函数 {func.__name__} 执行失败: {str(e)}")
            # 直接抛出异常，不进行降级处理
            raise e
    return wrapper
```

这个技术架构文档提供了完整的 Gradio Web 应用实现方案，确保与现有的 webui/ 和 okx_api/ 目录完全独立，同时参考 main.py 的四个核心步骤进行功能实现。