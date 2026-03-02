"""
Unit tests for model training module
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from model_training import PredictiveMaintenanceModel


@pytest.fixture
def sample_train_data():
    """Create sample training data"""
    np.random.seed(42)
    n_samples = 200
    n_features = 8
    
    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f'feature_{i}' for i in range(n_features)]
    )
    
    y = pd.Series(np.random.choice([0, 1], n_samples, p=[0.9, 0.1]))
    
    return X, y


class TestPredictiveMaintenanceModel:
    """Test cases for PredictiveMaintenanceModel class"""
    
    def test_initialization(self):
        """Test model initialization"""
        model = PredictiveMaintenanceModel()
        assert model is not None
        assert model.config is not None
        assert len(model.models) == 0
    
    def test_random_forest_training(self, sample_train_data):
        """Test Random Forest training"""
        model_trainer = PredictiveMaintenanceModel()
        X, y = sample_train_data
        
        rf_model = model_trainer.train_random_forest(X, y)
        
        assert rf_model is not None
        assert hasattr(rf_model, 'predict')
        assert hasattr(rf_model, 'predict_proba')
    
    def test_xgboost_training(self, sample_train_data):
        """Test XGBoost training"""
        model_trainer = PredictiveMaintenanceModel()
        X, y = sample_train_data
        
        xgb_model = model_trainer.train_xgboost(X, y)
        
        assert xgb_model is not None
        assert hasattr(xgb_model, 'predict')
        assert hasattr(xgb_model, 'predict_proba')
    
    def test_logistic_regression_training(self, sample_train_data):
        """Test Logistic Regression training"""
        model_trainer = PredictiveMaintenanceModel()
        X, y = sample_train_data
        
        lr_model = model_trainer.train_logistic_regression(X, y)
        
        assert lr_model is not None
        assert hasattr(lr_model, 'predict')
        assert hasattr(lr_model, 'predict_proba')
    
    def test_predictions(self, sample_train_data):
        """Test model predictions"""
        model_trainer = PredictiveMaintenanceModel()
        X, y = sample_train_data
        
        # Train a model
        model = model_trainer.train_random_forest(X, y)
        
        # Make predictions
        predictions = model.predict(X)
        
        assert len(predictions) == len(X)
        assert set(predictions).issubset({0, 1})
    
    def test_feature_importance(self, sample_train_data):
        """Test feature importance extraction"""
        model_trainer = PredictiveMaintenanceModel()
        X, y = sample_train_data
        
        # Train a model
        model = model_trainer.train_random_forest(X, y)
        
        # Get feature importance
        importance = model_trainer.get_feature_importance(model, X.columns.tolist())
        
        assert importance is not None
        assert len(importance) > 0
        assert 'feature' in importance.columns
        assert 'importance' in importance.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
