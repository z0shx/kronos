# Kronos 简化版 Gradio 应用技术架构文档

## 1. 架构设计

```mermaid
graph TD
    A[用户浏览器] --> B[Gradio Frontend]
    B --> C[Python Backend]
    C --> D[数据下载模块]
    C --> E[微调训练模块]
    C --> F[预测推理模块]
    D --> G[OKX API]
    E --> H[finetune_csv 脚本]
    F --> I[Kronos 模型]
    C --> J[文件系统]

    subgraph "前端层"
        B
    end

    subgraph "后端层"
        C
        D
        E
        F
    end

    subgraph "数据存储层"
        J
        K[data/raw/]
        L[finetune_csv/configs/]
        M[finetune_csv/checkpoints/]
    end

    subgraph "外部服务"
        G
        H
        I
    end

    J --> K
    J --> L
    J --> M
```

## 2. 技术描述

- 前端：Gradio@4.0+ + HTML/CSS/JavaScript
- 后端：Python@3.10+ + asyncio + threading
- 模型：Kronos (Hugging Face Transformers)
- 数据处理：pandas + numpy
- 可视化：matplotlib + plotly
- 文件管理：pathlib + os

## 3. 路由定义

| 路由 | 用途 |
|------|------|
| / | 主页，显示应用概览和导航 |
| /download | 数据下载页面，管理交易数据下载 |
| /training | 微调训练页面，配置和执行模型训练 |
| /prediction | 预测推理页面，加载模型进行预测 |

## 4. API 定义

### 4.1 数据下载 API

**下载交易数据**
```
POST /api/download_data
```

请求参数：
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| symbol | string | true | 交易对，如 "BTC-USDT" |
| timeframe | string | true | 时间颗粒度，如 "1m" |
| start_date | string | true | 开始日期，格式 "YYYY-MM-DD" |
| end_date | string | true | 结束日期，格式 "YYYY-MM-DD" |

响应：
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| success | boolean | 下载是否成功 |
| filename | string | 保存的文件名 |
| file_path | string | 文件完整路径 |
| message | string | 状态消息 |

示例：
```json
{
  "symbol": "BTC-USDT",
  "timeframe": "1m",
  "start_date": "2024-01-01",
  "end_date": "2024-01-31"
}
```

**获取已下载文件列表**
```
GET /api/downloaded_files
```

响应：
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| files | array | 文件信息列表 |
| total_count | integer | 文件总数 |

### 4.2 微调训练 API

**开始训练**
```
POST /api/start_training
```

请求参数：
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| data_file | string | true | 数据文件路径 |
| config | object | true | 训练配置参数 |
| exp_name | string | true | 实验名称 |

响应：
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| success | boolean | 训练启动是否成功 |
| task_id | string | 训练任务ID |
| config_path | string | 保存的配置文件路径 |

**获取训练状态**
```
GET /api/training_status/{task_id}
```

响应：
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| status | string | 训练状态：running/completed/failed |
| progress | float | 训练进度 0.0-1.0 |
| current_epoch | integer | 当前训练轮数 |
| logs | array | 最新训练日志 |

### 4.3 预测推理 API

**执行预测**
```
POST /api/predict
```

请求参数：
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| model_path | string | true | 模型路径 |
| data_file | string | true | 数据文件路径 |
| pred_length | integer | true | 预测长度（天数） |
| timeframe | string | true | 时间颗粒度 |

响应：
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| success | boolean | 预测是否成功 |
| predictions | array | 预测结果数据 |
| chart_data | object | 图表数据 |

## 5. 服务器架构图

```mermaid
graph TD
    A[Gradio Web Server] --> B[路由控制器]
    B --> C[数据下载服务]
    B --> D[训练管理服务]
    B --> E[预测服务]
    
    C --> F[OKX API 客户端]
    C --> G[文件管理器]
    
    D --> H[配置生成器]
    D --> I[训练任务管理器]
    D --> J[finetune_csv 执行器]
    
    E --> K[模型加载器]
    E --> L[预测执行器]
    E --> M[结果可视化器]
    
    subgraph "服务层"
        C
        D
        E
    end
    
    subgraph "工具层"
        F
        G
        H
        I
        J
        K
        L
        M
    end
```

## 6. 数据模型

### 6.1 数据模型定义

```mermaid
erDiagram
    DATA_FILE ||--o{ TRAINING_CONFIG : uses
    TRAINING_CONFIG ||--|| TRAINED_MODEL : generates
    TRAINED_MODEL ||--o{ PREDICTION_RESULT : produces

    DATA_FILE {
        string filename PK
        string symbol
        string timeframe
        datetime start_date
        datetime end_date
        integer file_size
        datetime created_at
    }
    
    TRAINING_CONFIG {
        string config_id PK
        string exp_name
        string data_file_path
        float learning_rate
        integer batch_size
        integer epochs
        datetime created_at
    }
    
    TRAINED_MODEL {
        string model_id PK
        string model_name
        string config_id FK
        string model_path
        float best_loss
        integer training_duration
        datetime created_at
    }
    
    PREDICTION_RESULT {
        string prediction_id PK
        string model_id FK
        string data_file_path
        integer pred_length
        json predictions
        datetime created_at
    }
```

### 6.2 数据定义语言

**数据文件表 (data_files)**
```sql
-- 创建数据文件记录表
CREATE TABLE data_files (
    filename VARCHAR(255) PRIMARY KEY,
    symbol VARCHAR(50) NOT NULL,
    timeframe VARCHAR(10) NOT NULL,
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    file_size BIGINT NOT NULL,
    file_path VARCHAR(500) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- 创建索引
CREATE INDEX idx_data_files_symbol ON data_files(symbol);
CREATE INDEX idx_data_files_timeframe ON data_files(timeframe);
CREATE INDEX idx_data_files_created_at ON data_files(created_at DESC);

-- 初始化数据
INSERT INTO data_files (filename, symbol, timeframe, start_date, end_date, file_size, file_path)
VALUES ('BTC-USDT_1m_1761630259.csv', 'BTC-USDT', '1m', '2024-01-01', '2024-01-31', 1048576, '/data/raw/BTC-USDT_1m_1761630259.csv');
```

**训练配置表 (training_configs)**
```sql
-- 创建训练配置表
CREATE TABLE training_configs (
    config_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    exp_name VARCHAR(255) NOT NULL,
    data_file_path VARCHAR(500) NOT NULL,
    learning_rate FLOAT DEFAULT 0.0002,
    batch_size INTEGER DEFAULT 32,
    epochs INTEGER DEFAULT 30,
    config_path VARCHAR(500) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- 创建索引
CREATE INDEX idx_training_configs_exp_name ON training_configs(exp_name);
CREATE INDEX idx_training_configs_created_at ON training_configs(created_at DESC);
```

**训练模型表 (trained_models)**
```sql
-- 创建训练模型表
CREATE TABLE trained_models (
    model_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_name VARCHAR(255) NOT NULL,
    config_id UUID REFERENCES training_configs(config_id),
    model_path VARCHAR(500) NOT NULL,
    best_loss FLOAT,
    training_duration INTEGER,
    status VARCHAR(20) DEFAULT 'training',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- 创建索引
CREATE INDEX idx_trained_models_model_name ON trained_models(model_name);
CREATE INDEX idx_trained_models_status ON trained_models(status);
CREATE INDEX idx_trained_models_created_at ON trained_models(created_at DESC);
```

**预测结果表 (prediction_results)**
```sql
-- 创建预测结果表
CREATE TABLE prediction_results (
    prediction_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_id UUID REFERENCES trained_models(model_id),
    data_file_path VARCHAR(500) NOT NULL,
    pred_length INTEGER NOT NULL,
    predictions JSONB NOT NULL,
    chart_data JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- 创建索引
CREATE INDEX idx_prediction_results_model_id ON prediction_results(model_id);
CREATE INDEX idx_prediction_results_created_at ON prediction_results(created_at DESC);
```