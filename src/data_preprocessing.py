import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import yaml
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Data preprocessing pipeline for industrial sensor data
    """
    
    def __init__(self, config_path="config.yaml"):
        """
        Initialize preprocessor with configuration
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.scaler = None
        self.feature_names = None
        
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def load_data(self, file_path=None):
        """
        Load dataset from CSV file
        
        Args:
            file_path: Path to CSV file (uses config if None)
            
        Returns:
            pandas DataFrame
        """
        if file_path is None:
            file_path = self.config['data']['raw_data_path']
        
        logger.info(f"Loading data from {file_path}")
        
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            logger.info("Please run 'python src/download_data.py' first")
            raise
    
    def explore_data(self, df):
        """
        Display basic data exploration information
        
        Args:
            df: pandas DataFrame
        """
        logger.info("\n" + "="*50)
        logger.info("DATA EXPLORATION")
        logger.info("="*50)
        
        logger.info(f"\nDataset Shape: {df.shape}")
        logger.info(f"Columns: {df.columns.tolist()}")
        
        logger.info("\nData Types:")
        logger.info(df.dtypes)
        
        logger.info("\nMissing Values:")
        logger.info(df.isnull().sum())
        
        logger.info("\nBasic Statistics:")
        logger.info(df.describe())
        
        if 'Machine failure' in df.columns:
            logger.info("\nTarget Variable Distribution:")
            logger.info(df['Machine failure'].value_counts())
            logger.info(f"Failure Rate: {df['Machine failure'].mean():.2%}")
        
        logger.info("="*50 + "\n")
    
    def clean_data(self, df):
        """
        Clean the dataset
        
        Args:
            df: pandas DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Cleaning data...")
        
        df_clean = df.copy()
        
        # Remove duplicates
        initial_rows = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        removed_duplicates = initial_rows - len(df_clean)
        if removed_duplicates > 0:
            logger.info(f"Removed {removed_duplicates} duplicate rows")
        
        # Handle missing values
        missing_cols = df_clean.columns[df_clean.isnull().any()].tolist()
        if missing_cols:
            logger.info(f"Handling missing values in: {missing_cols}")
            
            for col in missing_cols:
                if df_clean[col].dtype in ['float64', 'int64']:
                    # Fill numerical columns with median
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
                else:
                    # Fill categorical columns with mode
                    df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        
        logger.info(f"Data cleaning complete. Final shape: {df_clean.shape}")
        return df_clean
    
    def prepare_features(self, df):
        """
        Prepare features for modeling
        
        Args:
            df: pandas DataFrame
            
        Returns:
            X (features), y (target)
        """
        logger.info("Preparing features...")
        
        # Define feature columns
        feature_cols = self.config['features']['numerical_features'].copy()
        categorical_cols = self.config['features']['categorical_features']
        target_col = self.config['features']['target_column']
        
        # One-hot encode categorical features
        if categorical_cols:
            df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
        else:
            df_encoded = df.copy()
        
        # Get all feature columns (including one-hot encoded)
        all_cols = df_encoded.columns.tolist()
        feature_cols = [col for col in all_cols if col not in 
                       [target_col, 'UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF']]
        
        # Separate features and target
        X = df_encoded[feature_cols]
        y = df_encoded[target_col]
        
        self.feature_names = feature_cols
        
        logger.info(f"Features prepared. Shape: {X.shape}")
        logger.info(f"Feature columns: {feature_cols}")
        
        return X, y
    
    def scale_features(self, X_train, X_test=None):
        """
        Scale numerical features
        
        Args:
            X_train: Training features
            X_test: Test features (optional)
            
        Returns:
            Scaled features
        """
        if not self.config['preprocessing']['scale_features']:
            logger.info("Feature scaling disabled")
            return X_train, X_test
        
        logger.info("Scaling features...")
        
        scaler_type = self.config['preprocessing']['scaler_type']
        
        if scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        elif scaler_type == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")
        
        # Fit and transform training data
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        
        # Transform test data if provided
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
            X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled, None
    
    def split_data(self, X, y):
        """
        Split data into training and testing sets
        
        Args:
            X: Features
            y: Target variable
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        test_size = self.config['model']['test_size']
        random_state = self.config['model']['random_state']
        
        logger.info(f"Splitting data (test_size={test_size})...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=y  # Maintain class distribution
        )
        
        logger.info(f"Training set: {X_train.shape}")
        logger.info(f"Test set: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def save_processed_data(self, X_train, X_test, y_train, y_test):
        """
        Save processed data to CSV files
        
        Args:
            X_train, X_test, y_train, y_test: Split datasets
        """
        logger.info("Saving processed data...")
        
        output_dir = Path(self.config['data']['processed_data_path'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Combine features and target
        train_df = X_train.copy()
        train_df['Machine failure'] = y_train
        
        test_df = X_test.copy()
        test_df['Machine failure'] = y_test
        
        # Save to CSV
        train_path = output_dir / 'train.csv'
        test_path = output_dir / 'test.csv'
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        logger.info(f"Saved training data to {train_path}")
        logger.info(f"Saved test data to {test_path}")
    
    def preprocess_pipeline(self, data_path=None):
        """
        Complete preprocessing pipeline
        
        Args:
            data_path: Path to raw data file
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        # Load data
        df = self.load_data(data_path)
        
        # Explore data
        self.explore_data(df)
        
        # Clean data
        df_clean = self.clean_data(df)
        
        # Prepare features
        X, y = self.prepare_features(df_clean)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        # Save processed data
        self.save_processed_data(X_train_scaled, X_test_scaled, y_train, y_test)
        
        logger.info("Preprocessing pipeline complete!")
        
        return X_train_scaled, X_test_scaled, y_train, y_test


def main():
    """
    Main function to run preprocessing
    """
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.preprocess_pipeline()
    
    print("\n" + "="*50)
    print("PREPROCESSING COMPLETE")
    print("="*50)
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Number of features: {X_train.shape[1]}")
    print(f"Failure rate (train): {y_train.mean():.2%}")
    print(f"Failure rate (test): {y_test.mean():.2%}")
    print("="*50)


if __name__ == "__main__":
    main()
