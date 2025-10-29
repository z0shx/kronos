import os
from datetime import datetime


class Config:
    """
    Configuration class for Kronos fine-tuning.
    Contains all hyperparameters and paths for data processing, training, and evaluation.
    """

    # ==================== Data and Feature Parameters ====================
    # Qlib data configuration (for Qlib-based data)
    qlib_data_path = "/path/to/qlib/data"  # Update this path if using Qlib data
    instrument = "csi300"
    
    # CSV data configuration (for CSV-based data)
    # Note: This will be set dynamically by the application
    csv_data_path = None
    
    # Time range for the entire dataset
    dataset_begin_time = "2022-01-01"
    dataset_end_time = "2025-01-01"
    
    # Window parameters
    lookback_window = 512  # Context length for the model
    predict_window = 120   # Prediction horizon
    
    # Feature configuration
    feature_list = ['open', 'close', 'high', 'low', 'vol', 'amt']
    time_feature_list = ['minute', 'hour', 'weekday', 'day', 'month']
    
    # Data normalization
    clip = 5.0  # Clipping value for normalized features

    # ==================== Dataset Splitting and Paths ====================
    # Time ranges for train/val/test splits
    train_time_range = ("2022-01-01", "2023-06-30")
    val_time_range = ("2023-07-01", "2023-12-31")
    test_time_range = ("2024-01-01", "2024-12-31")
    
    # Dataset storage path
    dataset_path = "../data/processed_finetune_datasets"

    # ==================== Training Hyperparameters ====================
    # Training epochs
    epochs = 100  # Full training epochs
    tokenizer_epochs = 100  # Full training epochs
    predictor_epochs = 100  # Full training epochs
    
    # Batch sizes
    batch_size = 16  # Increased for better training
    tokenizer_batch_size = 16
    predictor_batch_size = 16
    
    # Learning rates
    tokenizer_learning_rate = 1e-4
    predictor_learning_rate = 5e-5
    adam_weight_decay = 1e-2
    adam_beta1 = 0.9
    adam_beta2 = 0.999
    
    # Gradient accumulation
    accumulation_steps = 4  # Increased for better gradient estimation
    tokenizer_accumulation_steps = 4
    predictor_accumulation_steps = 4
    
    # Training iterations per epoch
    n_train_iter = 500  # Increased for full training
    n_val_iter = 100  # Increased for better validation
    
    # Logging
    log_interval = 10
    
    # Random seed
    seed = 42
    
    # Save folder names
    tokenizer_save_folder_name = "tokenizer"
    predictor_save_folder_name = "predictor"
    
    # Comet configuration
    comet_config = {
        'api_key': 'your_api_key',
        'project_name': 'kronos-finetune',
        'workspace': 'your_workspace'
    }
    comet_tag = 'finetune'
    comet_name = 'kronos-finetune-test'
    
    # Number of workers for data loading
    num_workers = 2

    # ==================== Experiment Logging and Saving ====================
    # Comet ML configuration
    use_comet = False  # Set to True if you want to use Comet ML logging
    comet_api_key = "your_comet_api_key"
    comet_project_name = "kronos-finetune"
    comet_workspace = "your_workspace"
    
    # Save paths
    save_path = "checkpoints/finetune"
    
    # ==================== Model and Checkpoint Paths ====================
    # Pre-trained model paths (update these to actual available models)
    pretrained_tokenizer_path = "NeoQuasar/Kronos-Tokenizer-base"
    pretrained_predictor_path = "NeoQuasar/Kronos-small"
    
    # Fine-tuned model save paths
    finetuned_tokenizer_path = f"{save_path}/tokenizer/checkpoints/best_model"
    finetuned_predictor_path = f"{save_path}/predictor"
    
    # ==================== Backtesting Parameters ====================
    backtest_time_range = ("2024-01-01", "2024-12-31")
    backtest_benchmark = "SH000300"
    backtest_n_symbol_hold = 50
    backtest_n_symbol_drop = 5
    backtest_hold_thresh = 0.05

    def __init__(self):
        """Initialize configuration and create necessary directories."""
        # Convert class attributes to instance attributes
        for attr_name in dir(self.__class__):
            if not attr_name.startswith('_') and not callable(getattr(self.__class__, attr_name)):
                setattr(self, attr_name, getattr(self.__class__, attr_name))
        
        # Create directories if they don't exist
        os.makedirs(self.dataset_path, exist_ok=True)
        os.makedirs(self.save_path, exist_ok=True)
        os.makedirs(self.finetuned_tokenizer_path, exist_ok=True)
        os.makedirs(self.finetuned_predictor_path, exist_ok=True)
        
        # Validate CSV data path only if it's set
        if self.csv_data_path is not None and not os.path.exists(self.csv_data_path):
            print(f"Warning: CSV data file not found at {self.csv_data_path}")
            print("Please ensure the data file exists before running preprocessing.")
    
    def get_tokenizer_config(self):
        """Get configuration specific to tokenizer training."""
        return {
            'epochs': self.tokenizer_epochs,
            'batch_size': self.tokenizer_batch_size,
            'learning_rate': self.tokenizer_lr,
            'accumulation_steps': self.tokenizer_accumulation_steps,
            'save_path': self.finetuned_tokenizer_path,
            'pretrained_path': self.pretrained_tokenizer_path,
        }
    
    def get_predictor_config(self):
        """Get configuration specific to predictor training."""
        return {
            'epochs': self.predictor_epochs,
            'batch_size': self.predictor_batch_size,
            'learning_rate': self.predictor_lr,
            'accumulation_steps': self.predictor_accumulation_steps,
            'save_path': self.finetuned_predictor_path,
            'pretrained_path': self.pretrained_predictor_path,
        }
    
    def set_csv_data_path(self, csv_path: str):
        """Set the CSV data file path."""
        self.csv_data_path = csv_path
        if csv_path is not None and not os.path.exists(csv_path):
            print(f"Warning: CSV data file not found at {csv_path}")
            print("Please ensure the data file exists before running preprocessing.")
    
    def print_config(self):
        """Print current configuration for debugging."""
        print("=" * 50)
        print("Kronos Fine-tuning Configuration")
        print("=" * 50)
        print(f"CSV Data Path: {self.csv_data_path}")
        print(f"Dataset Path: {self.dataset_path}")
        print(f"Save Path: {self.save_path}")
        print(f"Lookback Window: {self.lookback_window}")
        print(f"Predict Window: {self.predict_window}")
        print(f"Train Time Range: {self.train_time_range}")
        print(f"Val Time Range: {self.val_time_range}")
        print(f"Test Time Range: {self.test_time_range}")
        print(f"Tokenizer Epochs: {self.tokenizer_epochs}")
        print(f"Predictor Epochs: {self.predictor_epochs}")
        print(f"Random Seed: {self.seed}")
        print("=" * 50)
