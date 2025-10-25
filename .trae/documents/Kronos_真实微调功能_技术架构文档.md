# Kronos 真实微调功能 - 技术架构文档

## 1. 架构设计

```mermaid
graph TD
    A[Gradio Frontend] --> B[微调控制器]
    B --> C[数据预处理模块]
    B --> D[Tokenizer训练模块]
    B --> E[Predictor训练模块]
    B --> F[模型管理模块]
    
    C --> G[Qlib数据接口]
    C --> H[CSV数据处理器]
    
    D --> I[Kronos Tokenizer]
    E --> J[Kronos Predictor]
    
    F --> K[模型存储]
    F --> L[元信息数据库]
    
    subgraph "前端层"
        A
    end
    
    subgraph "业务逻辑层"
        B
        C
        D
        E
        F
    end
    
    subgraph "数据层"
        G
        H
        K
        L
    end
    
    subgraph "外部服务"
        M[Qlib数据源]
        N[Hugging Face模型库]
    end
    
    G --> M
    I --> N
    J --> N
```

## 2. 技术描述

- **前端**: Gradio@4.0 + 自定义CSS样式
- **后端**: Python@3.10 + asyncio异步处理
- **数据处理**: pyqlib@0.9.6 + pandas@2.0 + numpy@1.24
- **机器学习**: torch@2.0 + transformers@4.30 + datasets@2.12
- **模型存储**: 本地文件系统 + JSON元信息

## 3. 路由定义

| 路由 | 功能 |
|------|------|
| /finetune/data-preprocessing | 数据预处理页面，支持Qlib和CSV数据处理 |
| /finetune/tokenizer-training | Tokenizer微调训练页面 |
| /finetune/predictor-training | Predictor微调训练页面 |
| /finetune/model-management | 微调模型管理页面 |
| /finetune/prediction-validation | 使用微调模型进行预测验证 |

## 4. API定义

### 4.1 数据预处理API

**Qlib数据下载**
```
POST /api/finetune/download-qlib-data
```

Request:
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| market | string | true | 股票市场，如'csi300', 'csi500' |
| start_date | string | true | 开始日期，格式'YYYY-MM-DD' |
| end_date | string | true | 结束日期，格式'YYYY-MM-DD' |
| data_dir | string | false | 数据保存目录 |

Response:
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| success | boolean | 下载是否成功 |
| message | string | 状态消息 |
| data_path | string | 数据保存路径 |

Example:
```json
{
  "market": "csi300",
  "start_date": "2020-01-01",
  "end_date": "2024-01-01",
  "data_dir": "./data/qlib_data"
}
```

**数据预处理**
```
POST /api/finetune/preprocess-data
```

Request:
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| data_source | string | true | 数据源类型：'qlib' 或 'csv' |
| data_path | string | true | 数据文件路径 |
| lookback_window | integer | false | 回看窗口大小，默认512 |
| predict_window | integer | false | 预测窗口大小，默认120 |
| train_ratio | float | false | 训练集比例，默认0.7 |
| val_ratio | float | false | 验证集比例，默认0.15 |

Response:
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| success | boolean | 预处理是否成功 |
| message | string | 状态消息 |
| dataset_info | object | 数据集统计信息 |

### 4.2 模型训练API

**Tokenizer训练**
```
POST /api/finetune/train-tokenizer
```

Request:
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| dataset_path | string | true | 预处理数据集路径 |
| learning_rate | float | false | 学习率，默认1e-4 |
| batch_size | integer | false | 批次大小，默认16 |
| epochs | integer | false | 训练轮数，默认100 |
| device | string | false | 训练设备，默认'auto' |
| model_name | string | false | 模型保存名称 |

Response:
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| success | boolean | 训练是否成功 |
| message | string | 状态消息 |
| model_path | string | 模型保存路径 |
| training_metrics | object | 训练指标 |

**Predictor训练**
```
POST /api/finetune/train-predictor
```

Request:
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| dataset_path | string | true | 预处理数据集路径 |
| tokenizer_path | string | true | 微调后的Tokenizer路径 |
| learning_rate | float | false | 学习率，默认5e-5 |
| batch_size | integer | false | 批次大小，默认16 |
| epochs | integer | false | 训练轮数，默认100 |
| device | string | false | 训练设备，默认'auto' |
| model_name | string | false | 模型保存名称 |

Response:
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| success | boolean | 训练是否成功 |
| message | string | 状态消息 |
| model_path | string | 模型保存路径 |
| training_metrics | object | 训练指标 |

### 4.3 模型管理API

**获取模型列表**
```
GET /api/finetune/models
```

Response:
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| models | array | 模型列表 |

**删除模型**
```
DELETE /api/finetune/models/{model_id}
```

**预测验证**
```
POST /api/finetune/predict
```

Request:
| 参数名 | 参数类型 | 是否必需 | 描述 |
|--------|----------|----------|------|
| model_path | string | true | 微调模型路径 |
| test_data_path | string | true | 测试数据路径 |
| pred_len | integer | false | 预测长度，默认120 |

Response:
| 参数名 | 参数类型 | 描述 |
|--------|----------|------|
| success | boolean | 预测是否成功 |
| predictions | array | 预测结果 |
| metrics | object | 评估指标 |

## 5. 服务架构图

```mermaid
graph TD
    A[Gradio UI Layer] --> B[API Gateway]
    B --> C[微调服务层]
    
    subgraph "微调服务层"
        C --> D[数据预处理服务]
        C --> E[Tokenizer训练服务]
        C --> F[Predictor训练服务]
        C --> G[模型管理服务]
        C --> H[预测验证服务]
    end
    
    subgraph "核心组件层"
        D --> I[QlibDataProcessor]
        D --> J[CSVDataProcessor]
        E --> K[TokenizerTrainer]
        F --> L[PredictorTrainer]
        G --> M[ModelManager]
        H --> N[PredictionValidator]
    end
    
    subgraph "存储层"
        O[(模型存储)]
        P[(数据存储)]
        Q[(元信息存储)]
    end
    
    I --> P
    J --> P
    K --> O
    L --> O
    M --> O
    M --> Q
    N --> O
```

## 6. 数据模型

### 6.1 数据模型定义

```mermaid
erDiagram
    FINETUNE_DATASET ||--o{ TRAINING_JOB : has
    TRAINING_JOB ||--|| FINETUNED_MODEL : produces
    FINETUNED_MODEL ||--o{ PREDICTION_RESULT : generates
    
    FINETUNE_DATASET {
        string id PK
        string name
        string data_source
        string data_path
        datetime created_at
        json metadata
        int total_samples
        string status
    }
    
    TRAINING_JOB {
        string id PK
        string dataset_id FK
        string job_type
        json hyperparameters
        string device
        string status
        datetime started_at
        datetime completed_at
        json training_metrics
        string model_path
    }
    
    FINETUNED_MODEL {
        string id PK
        string name
        string model_type
        string training_job_id FK
        string model_path
        string tokenizer_path
        datetime created_at
        json model_config
        json performance_metrics
        string status
    }
    
    PREDICTION_RESULT {
        string id PK
        string model_id FK
        string test_data_path
        datetime created_at
        json predictions
        json evaluation_metrics
        string status
    }
```

### 6.2 数据定义语言

**微调数据集表 (finetune_datasets)**
```sql
-- 创建表
CREATE TABLE finetune_datasets (
    id VARCHAR(36) PRIMARY KEY DEFAULT (UUID()),
    name VARCHAR(255) NOT NULL,
    data_source ENUM('qlib', 'csv') NOT NULL,
    data_path VARCHAR(500) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    metadata JSON,
    total_samples INTEGER DEFAULT 0,
    status ENUM('processing', 'ready', 'error') DEFAULT 'processing'
);

-- 创建索引
CREATE INDEX idx_datasets_created_at ON finetune_datasets(created_at DESC);
CREATE INDEX idx_datasets_status ON finetune_datasets(status);
```

**训练任务表 (training_jobs)**
```sql
-- 创建表
CREATE TABLE training_jobs (
    id VARCHAR(36) PRIMARY KEY DEFAULT (UUID()),
    dataset_id VARCHAR(36) NOT NULL,
    job_type ENUM('tokenizer', 'predictor') NOT NULL,
    hyperparameters JSON NOT NULL,
    device VARCHAR(20) DEFAULT 'auto',
    status ENUM('pending', 'running', 'completed', 'failed') DEFAULT 'pending',
    started_at TIMESTAMP NULL,
    completed_at TIMESTAMP NULL,
    training_metrics JSON,
    model_path VARCHAR(500),
    FOREIGN KEY (dataset_id) REFERENCES finetune_datasets(id)
);

-- 创建索引
CREATE INDEX idx_jobs_dataset_id ON training_jobs(dataset_id);
CREATE INDEX idx_jobs_status ON training_jobs(status);
CREATE INDEX idx_jobs_created_at ON training_jobs(started_at DESC);
```

**微调模型表 (finetuned_models)**
```sql
-- 创建表
CREATE TABLE finetuned_models (
    id VARCHAR(36) PRIMARY KEY DEFAULT (UUID()),
    name VARCHAR(255) NOT NULL,
    model_type ENUM('tokenizer', 'predictor', 'complete') NOT NULL,
    training_job_id VARCHAR(36) NOT NULL,
    model_path VARCHAR(500) NOT NULL,
    tokenizer_path VARCHAR(500),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    model_config JSON,
    performance_metrics JSON,
    status ENUM('training', 'ready', 'error') DEFAULT 'training',
    FOREIGN KEY (training_job_id) REFERENCES training_jobs(id)
);

-- 创建索引
CREATE INDEX idx_models_created_at ON finetuned_models(created_at DESC);
CREATE INDEX idx_models_status ON finetuned_models(status);
CREATE INDEX idx_models_type ON finetuned_models(model_type);
```

**预测结果表 (prediction_results)**
```sql
-- 创建表
CREATE TABLE prediction_results (
    id VARCHAR(36) PRIMARY KEY DEFAULT (UUID()),
    model_id VARCHAR(36) NOT NULL,
    test_data_path VARCHAR(500) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    predictions JSON,
    evaluation_metrics JSON,
    status ENUM('running', 'completed', 'error') DEFAULT 'running',
    FOREIGN KEY (model_id) REFERENCES finetuned_models(id)
);

-- 创建索引
CREATE INDEX idx_predictions_model_id ON prediction_results(model_id);
CREATE INDEX idx_predictions_created_at ON prediction_results(created_at DESC);
```

**初始化数据**
```sql
-- 插入示例数据集
INSERT INTO finetune_datasets (name, data_source, data_path, metadata, total_samples, status)
VALUES 
('CSI300_2020_2024', 'qlib', './data/qlib_data/csi300', '{"market": "csi300", "start_date": "2020-01-01", "end_date": "2024-01-01"}', 50000, 'ready'),
('Custom_BTC_Data', 'csv', './data/custom/btc_1h.csv', '{"symbol": "BTC-USDT", "timeframe": "1h"}', 30000, 'ready');
```