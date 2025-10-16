# Kronos 金融时间序列预测平台技术架构文档

## 1. 架构设计

```mermaid
graph TD
    A[用户浏览器] --> B[Flask Web 应用]
    A --> C[REST API 接口]
    
    B --> D[KronosPredictor 核心引擎]
    C --> D
    
    D --> E[KronosTokenizer 分词器]
    D --> F[Kronos 预测模型]
    
    E --> G[BSQuantizer 量化器]
    F --> H[Transformer 架构]
    
    I[Hugging Face Hub] --> E
    I --> F
    
    J[本地文件系统] --> K[训练数据]
    J --> L[预测结果]
    
    subgraph "前端层"
        A
        B
    end
    
    subgraph "API 服务层"
        C
        D
    end
    
    subgraph "模型层"
        E
        F
        G
        H
    end
    
    subgraph "数据层"
        I
        J
        K
        L
    end
```

## 2. 技术描述

- **前端**: Flask@2.3 + Jinja2 模板 + Plotly.js 可视化
- **后端**: Python@3.10 + PyTorch@2.0 + Hugging Face Transformers
- **模型**: Transformer 解码器架构 + Binary Spherical Quantization
- **数据处理**: Pandas + NumPy + 自定义数据预处理管道

## 3. 路由定义

| 路由 | 用途 |
|------|------|
| / | 主页，显示平台概览和模型选择界面 |
| /predict | 预测页面，提供数据上传和预测功能 |
| /api/models | 获取可用模型列表和配置信息 |
| /api/predict | POST 接口，执行单次预测任务 |
| /api/predict_batch | POST 接口，执行批量预测任务 |
| /api/upload | POST 接口，上传数据文件 |
| /api/results/<id> | GET 接口，获取预测结果 |
| /finetune | 微调训练页面和配置界面 |

## 4. API 定义

### 4.1 核心预测 API

**单次预测接口**
```
POST /api/predict
```

请求参数:
| 参数名称 | 参数类型 | 是否必需 | 描述 |
|----------|----------|----------|------|
| data | array | true | OHLCV 历史数据数组 |
| model_name | string | true | 模型名称 (kronos-mini/small/base) |
| pred_len | integer | true | 预测长度 (1-120) |
| temperature | float | false | 采样温度 (0.1-2.0, 默认1.0) |
| top_p | float | false | 核采样概率 (0.1-1.0, 默认0.9) |
| sample_count | integer | false | 采样次数 (1-10, 默认1) |

响应结果:
| 参数名称 | 参数类型 | 描述 |
|----------|----------|------|
| success | boolean | 预测是否成功 |
| predictions | array | 预测结果数组 |
| metadata | object | 预测元数据信息 |

请求示例:
```json
{
  "data": [
    {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 1000000},
    {"open": 101.0, "high": 103.0, "low": 100.0, "close": 102.0, "volume": 1200000}
  ],
  "model_name": "kronos-small",
  "pred_len": 24,
  "temperature": 1.0,
  "top_p": 0.9,
  "sample_count": 1
}
```

**批量预测接口**
```
POST /api/predict_batch
```

请求参数:
| 参数名称 | 参数类型 | 是否必需 | 描述 |
|----------|----------|----------|------|
| datasets | array | true | 多个数据集的数组 |
| model_name | string | true | 模型名称 |
| pred_len | integer | true | 预测长度 |
| batch_size | integer | false | 批处理大小 (默认32) |

**模型信息接口**
```
GET /api/models
```

响应结果:
| 参数名称 | 参数类型 | 描述 |
|----------|----------|------|
| models | array | 可用模型列表 |
| default_model | string | 默认模型名称 |

### 4.2 数据管理 API

**文件上传接口**
```
POST /api/upload
```

请求参数:
| 参数名称 | 参数类型 | 是否必需 | 描述 |
|----------|----------|----------|------|
| file | file | true | CSV 或 Feather 格式的数据文件 |
| file_type | string | false | 文件类型标识 |

**预测结果查询**
```
GET /api/results/{result_id}
```

响应结果:
| 参数名称 | 参数类型 | 描述 |
|----------|----------|------|
| result_id | string | 结果唯一标识符 |
| status | string | 预测状态 (pending/completed/failed) |
| predictions | array | 预测结果数据 |
| created_at | string | 创建时间戳 |

## 5. 服务器架构图

```mermaid
graph TD
    A[客户端请求] --> B[Flask 应用层]
    B --> C[路由控制器]
    C --> D[业务逻辑层]
    D --> E[模型服务层]
    E --> F[数据访问层]

    subgraph "应用服务器"
        B
        C
        D
    end

    subgraph "模型推理服务"
        E
        G[模型缓存]
        H[GPU 计算资源]
    end

    subgraph "数据存储层"
        F
        I[文件系统]
        J[结果缓存]
    end
```

## 6. 数据模型

### 6.1 数据模型定义

```mermaid
erDiagram
    PREDICTION_TASK ||--o{ PREDICTION_RESULT : generates
    PREDICTION_TASK ||--|| MODEL_CONFIG : uses
    PREDICTION_RESULT ||--o{ OHLCV_DATA : contains

    PREDICTION_TASK {
        string task_id PK
        string model_name
        datetime created_at
        datetime updated_at
        string status
        json parameters
        int pred_len
    }

    PREDICTION_RESULT {
        string result_id PK
        string task_id FK
        datetime timestamp
        float open
        float high
        float low
        float close
        float volume
        float amount
    }

    MODEL_CONFIG {
        string model_name PK
        string model_path
        string tokenizer_path
        int context_length
        string parameters
        boolean is_available
    }

    OHLCV_DATA {
        string data_id PK
        datetime timestamp
        float open
        float high
        float low
        float close
        float volume
        float amount
    }
```

### 6.2 数据定义语言

**预测任务表 (prediction_tasks)**
```sql
-- 创建预测任务表
CREATE TABLE prediction_tasks (
    task_id VARCHAR(36) PRIMARY KEY DEFAULT gen_random_uuid(),
    model_name VARCHAR(50) NOT NULL,
    status VARCHAR(20) DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    parameters JSONB NOT NULL,
    pred_len INTEGER NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- 创建索引
CREATE INDEX idx_prediction_tasks_status ON prediction_tasks(status);
CREATE INDEX idx_prediction_tasks_created_at ON prediction_tasks(created_at DESC);
CREATE INDEX idx_prediction_tasks_model_name ON prediction_tasks(model_name);

-- 预测结果表
CREATE TABLE prediction_results (
    result_id VARCHAR(36) PRIMARY KEY DEFAULT gen_random_uuid(),
    task_id VARCHAR(36) REFERENCES prediction_tasks(task_id),
    timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    open DECIMAL(15,6) NOT NULL,
    high DECIMAL(15,6) NOT NULL,
    low DECIMAL(15,6) NOT NULL,
    close DECIMAL(15,6) NOT NULL,
    volume DECIMAL(20,2),
    amount DECIMAL(20,2),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- 模型配置表
CREATE TABLE model_configs (
    model_name VARCHAR(50) PRIMARY KEY,
    model_path VARCHAR(255) NOT NULL,
    tokenizer_path VARCHAR(255) NOT NULL,
    context_length INTEGER NOT NULL,
    parameters JSONB,
    is_available BOOLEAN DEFAULT true,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- 初始化数据
INSERT INTO model_configs (model_name, model_path, tokenizer_path, context_length, parameters) VALUES
('kronos-mini', 'NeoQuasar/Kronos-mini', 'NeoQuasar/Kronos-Tokenizer-2k', 2048, '{"params": "4.1M", "description": "Lightweight model"}'),
('kronos-small', 'NeoQuasar/Kronos-small', 'NeoQuasar/Kronos-Tokenizer-base', 512, '{"params": "24.7M", "description": "Balanced model"}'),
('kronos-base', 'NeoQuasar/Kronos-base', 'NeoQuasar/Kronos-Tokenizer-base', 512, '{"params": "102.3M", "description": "High-performance model"}');
```