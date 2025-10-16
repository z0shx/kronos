import os
import pickle
import numpy as np
import pandas as pd
from tqdm import trange

from config import Config


class CSVDataPreprocessor:
    """
    A class to handle the loading, processing, and splitting of CSV financial data.
    This preprocessor converts CSV data to the same format as QlibDataPreprocessor
    for compatibility with existing training pipeline.
    """

    def __init__(self, csv_file_path: str = None):
        """
        Initializes the preprocessor with configuration and CSV file path.
        
        Args:
            csv_file_path (str): Path to the CSV file containing financial data
        """
        self.config = Config()
        self.csv_file_path = csv_file_path or self.config.csv_data_path
        self.data_fields = ['open', 'close', 'high', 'low', 'volume', 'vwap']
        self.data = {}  # A dictionary to store processed data for each symbol.

    def load_csv_data(self):
        """
        Loads raw data from CSV file, processes it, and stores it in the same format
        as QlibDataPreprocessor for compatibility.
        """
        print(f"Loading and processing data from CSV: {self.csv_file_path}")
        
        # Load CSV data
        df = pd.read_csv(self.csv_file_path)
        
        # Convert timestamps to datetime
        df['timestamps'] = pd.to_datetime(df['timestamps'])
        df = df.set_index('timestamps')
        
        # Ensure required columns exist
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Calculate additional fields if not present
        if 'amount' not in df.columns:
            # Calculate amount as average price * volume
            df['amount'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4 * df['volume']
        
        # Calculate vwap (Volume Weighted Average Price) if not present
        if 'vwap' not in df.columns:
            df['vwap'] = df['amount'] / df['volume']
            # Handle division by zero
            df['vwap'] = df['vwap'].fillna((df['open'] + df['high'] + df['low'] + df['close']) / 4)
        
        # Rename volume to vol for consistency with existing code
        df['vol'] = df['volume']
        df['amt'] = df['amount']
        
        # Select features according to config
        df = df[self.config.feature_list]
        
        # Remove any NaN values
        df = df.dropna()
        
        # Extract symbol name from file path or use default
        symbol_name = os.path.basename(self.csv_file_path).split('.')[0]
        if not symbol_name:
            symbol_name = "ETH-USDT"
        
        # Filter data based on time range if specified
        if hasattr(self.config, 'dataset_begin_time') and hasattr(self.config, 'dataset_end_time'):
            start_time = pd.Timestamp(self.config.dataset_begin_time)
            end_time = pd.Timestamp(self.config.dataset_end_time)
            df = df[(df.index >= start_time) & (df.index <= end_time)]
        
        # Check if we have enough data
        min_required_length = self.config.lookback_window + self.config.predict_window + 1
        if len(df) < min_required_length:
            raise ValueError(f"Insufficient data: {len(df)} rows, but need at least {min_required_length}")
        
        # Store the processed data
        self.data[symbol_name] = df
        
        print(f"Successfully loaded {len(df)} records for symbol {symbol_name}")
        print(f"Data range: {df.index.min()} to {df.index.max()}")

    def prepare_dataset(self):
        """
        Splits the loaded data into train, validation, and test sets and saves them to disk.
        Uses the same format as QlibDataPreprocessor for compatibility.
        """
        print("Splitting data into train, validation, and test sets...")
        train_data, val_data, test_data = {}, {}, {}

        symbol_list = list(self.data.keys())
        for i in trange(len(symbol_list), desc="Preparing Datasets"):
            symbol = symbol_list[i]
            symbol_df = self.data[symbol]

            # Define time ranges from config
            train_start, train_end = self.config.train_time_range
            val_start, val_end = self.config.val_time_range
            test_start, test_end = self.config.test_time_range

            # Convert to pandas Timestamp for comparison
            train_start = pd.Timestamp(train_start)
            train_end = pd.Timestamp(train_end)
            val_start = pd.Timestamp(val_start)
            val_end = pd.Timestamp(val_end)
            test_start = pd.Timestamp(test_start)
            test_end = pd.Timestamp(test_end)

            # Create boolean masks for each dataset split
            train_mask = (symbol_df.index >= train_start) & (symbol_df.index <= train_end)
            val_mask = (symbol_df.index >= val_start) & (symbol_df.index <= val_end)
            test_mask = (symbol_df.index >= test_start) & (symbol_df.index <= test_end)

            # Apply masks to create the final datasets
            train_data[symbol] = symbol_df[train_mask]
            val_data[symbol] = symbol_df[val_mask]
            test_data[symbol] = symbol_df[test_mask]

            print(f"Symbol {symbol}:")
            print(f"  Train: {len(train_data[symbol])} samples ({train_data[symbol].index.min()} to {train_data[symbol].index.max()})")
            print(f"  Val: {len(val_data[symbol])} samples ({val_data[symbol].index.min()} to {val_data[symbol].index.max()})")
            print(f"  Test: {len(test_data[symbol])} samples ({test_data[symbol].index.min()} to {test_data[symbol].index.max()})")

        # Save the datasets using pickle in the same format as QlibDataPreprocessor
        os.makedirs(self.config.dataset_path, exist_ok=True)
        
        with open(f"{self.config.dataset_path}/train_data.pkl", 'wb') as f:
            pickle.dump(train_data, f)
        with open(f"{self.config.dataset_path}/val_data.pkl", 'wb') as f:
            pickle.dump(val_data, f)
        with open(f"{self.config.dataset_path}/test_data.pkl", 'wb') as f:
            pickle.dump(test_data, f)

        print("Datasets prepared and saved successfully.")
        print(f"Saved to: {self.config.dataset_path}")

    def run_preprocessing(self):
        """
        Runs the complete preprocessing pipeline: load CSV data and prepare datasets.
        
        Returns:
            bool: True if preprocessing completed successfully, False otherwise.
        """
        try:
            print("Starting CSV data preprocessing...")
            self.load_csv_data()
            self.prepare_dataset()
            print("CSV data preprocessing completed successfully!")
            return True
        except Exception as e:
            print(f"Error during preprocessing: {str(e)}")
            return False


if __name__ == '__main__':
    # This block allows the script to be run directly to perform CSV data preprocessing
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess CSV financial data for Kronos fine-tuning')
    parser.add_argument('--csv_path', type=str, 
                       default='data/processed_datasets/ETH-USDT_1m_1095days.csv',
                       help='Path to the CSV file containing financial data')
    
    args = parser.parse_args()
    
    preprocessor = CSVDataPreprocessor(csv_file_path=args.csv_path)
    preprocessor.run_preprocessing()