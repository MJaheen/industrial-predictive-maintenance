"""
Unit tests for data preprocessing module
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_preprocessing import DataPreprocessor


@pytest.fixture
def sample_data():
    """Create sample data for testing"""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'UDI': range(1, n_samples + 1),
        'Product ID': [f'L{i}' for i in range(1, n_samples + 1)],
        'Type': np.random.choice(['L', 'M', 'H'], n_samples),
        'Air temperature [K]': np.random.normal(300, 2, n_samples),
        'Process temperature [K]': np.random.normal(310, 1, n_samples),
        'Rotational speed [rpm]': np.random.normal(1500, 100, n_samples),
        'Torque [Nm]': np.random.normal(40, 10, n_samples),
        'Tool wear [min]': np.random.randint(0, 250, n_samples),
        'Machine failure': np.random.choice([0, 1], n_samples, p=[0.97, 0.03]),
    }
    
    return pd.DataFrame(data)


class TestDataPreprocessor:
    """Test cases for DataPreprocessor class"""
    
    def test_initialization(self):
        """Test preprocessor initialization"""
        preprocessor = DataPreprocessor()
        assert preprocessor is not None
        assert preprocessor.config is not None
    
    def test_clean_data(self, sample_data):
        """Test data cleaning"""
        preprocessor = DataPreprocessor()
        
        # Add some duplicates
        data_with_duplicates = pd.concat([sample_data, sample_data.head(5)])
        
        cleaned = preprocessor.clean_data(data_with_duplicates)
        
        assert len(cleaned) == len(sample_data)
        assert cleaned.duplicated().sum() == 0
    
    def test_prepare_features(self, sample_data):
        """Test feature preparation"""
        preprocessor = DataPreprocessor()
        
        X, y = preprocessor.prepare_features(sample_data)
        
        assert len(X) == len(sample_data)
        assert len(y) == len(sample_data)
        assert 'Machine failure' not in X.columns
        assert 'UDI' not in X.columns
    
    def test_split_data(self, sample_data):
        """Test train/test split"""
        preprocessor = DataPreprocessor()
        
        X, y = preprocessor.prepare_features(sample_data)
        X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
        
        assert len(X_train) > 0
        assert len(X_test) > 0
        assert len(X_train) + len(X_test) == len(X)
    
    def test_scale_features(self, sample_data):
        """Test feature scaling"""
        preprocessor = DataPreprocessor()
        
        X, y = preprocessor.prepare_features(sample_data)
        X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
        
        X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
        
        # Check that scaling was applied
        assert X_train_scaled.shape == X_train.shape
        assert X_test_scaled.shape == X_test.shape
        
        # Check that mean is close to 0 for scaled features
        assert abs(X_train_scaled.mean().mean()) < 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
