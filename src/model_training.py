import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from sklearn.model_selection import cross_val_score, GridSearchCV
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import yaml
import logging
from pathlib import Path
import json
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PredictiveMaintenanceModel:
    """
    Machine learning model trainer for predictive maintenance
    """
    
    def __init__(self, config_path="config.yaml"):
        """
        Initialize model trainer
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def load_data(self, train_path=None, test_path=None):
        """
        Load preprocessed training and test data
        
        Args:
            train_path: Path to training data
            test_path: Path to test data
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        if train_path is None:
            train_path = self.config['data']['train_data']
        if test_path is None:
            test_path = self.config['data']['test_data']
        
        logger.info(f"Loading training data from {train_path}")
        train_df = pd.read_csv(train_path)
        
        logger.info(f"Loading test data from {test_path}")
        test_df = pd.read_csv(test_path)
        
        # Separate features and target
        target_col = self.config['features']['target_column']
        
        X_train = train_df.drop(columns=[target_col])
        y_train = train_df[target_col]
        
        X_test = test_df.drop(columns=[target_col])
        y_test = test_df[target_col]
        
        logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def handle_imbalance(self, X_train, y_train):
        """
        Handle class imbalance using SMOTE
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Balanced X_train, y_train
        """
        method = self.config['preprocessing']['handle_imbalance']
        
        if method == 'none':
            logger.info("No imbalance handling applied")
            return X_train, y_train
        
        logger.info(f"Handling class imbalance using {method}")
        logger.info(f"Original class distribution: {y_train.value_counts().to_dict()}")
        
        if method == 'smote':
            smote = SMOTE(random_state=self.config['model']['random_state'])
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
        else:
            raise ValueError(f"Unknown imbalance handling method: {method}")
        
        logger.info(f"Balanced class distribution: {pd.Series(y_train_balanced).value_counts().to_dict()}")
        
        return X_train_balanced, y_train_balanced
    
    def train_random_forest(self, X_train, y_train):
        """
        Train Random Forest model
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Trained model
        """
        logger.info("Training Random Forest model...")
        
        rf_params = self.config['model']['random_forest']
        
        model = RandomForestClassifier(
            n_estimators=rf_params['n_estimators'],
            max_depth=rf_params['max_depth'],
            min_samples_split=rf_params['min_samples_split'],
            min_samples_leaf=rf_params['min_samples_leaf'],
            max_features=rf_params['max_features'],
            class_weight=rf_params['class_weight'],
            random_state=self.config['model']['random_state'],
            n_jobs=-1,
            verbose=0
        )
        
        model.fit(X_train, y_train)
        
        logger.info("Random Forest training complete")
        
        return model
    
    def train_xgboost(self, X_train, y_train):
        """
        Train XGBoost model
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Trained model
        """
        logger.info("Training XGBoost model...")
        
        xgb_params = self.config['model']['xgboost']
        
        # Clean feature names for XGBoost (remove special characters)
        X_train_clean = X_train.copy()
        feature_name_mapping = {}
        
        for col in X_train_clean.columns:
            # Replace special characters with underscores
            clean_name = col.replace('[', '_').replace(']', '_').replace('<', '_').replace('>', '_').replace(' ', '_')
            clean_name = clean_name.replace('__', '_').strip('_')  # Clean up multiple underscores
            feature_name_mapping[clean_name] = col
            X_train_clean = X_train_clean.rename(columns={col: clean_name})
        
        model = xgb.XGBClassifier(
            n_estimators=xgb_params['n_estimators'],
            max_depth=xgb_params['max_depth'],
            learning_rate=xgb_params['learning_rate'],
            subsample=xgb_params['subsample'],
            colsample_bytree=xgb_params['colsample_bytree'],
            scale_pos_weight=xgb_params['scale_pos_weight'],
            random_state=self.config['model']['random_state'],
            n_jobs=-1,
            verbosity=0
        )
        
        model.fit(X_train_clean, y_train)
        
        # Store feature mapping for later use
        model.feature_name_mapping = feature_name_mapping
        
        logger.info("XGBoost training complete")
        
        return model
    
    def train_logistic_regression(self, X_train, y_train):
        """
        Train Logistic Regression model
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Trained model
        """
        logger.info("Training Logistic Regression model...")
        
        lr_params = self.config['model']['logistic_regression']
        
        model = LogisticRegression(
            max_iter=lr_params['max_iter'],
            class_weight=lr_params['class_weight'],
            solver=lr_params['solver'],
            C=lr_params['C'],
            random_state=self.config['model']['random_state'],
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        logger.info("Logistic Regression training complete")
        
        return model
    
    def cross_validate_model(self, model, X, y, cv_folds=5):
        """
        Perform cross-validation
        
        Args:
            model: Trained model
            X: Features
            y: Labels
            cv_folds: Number of folds
            
        Returns:
            CV scores
        """
        logger.info(f"Performing {cv_folds}-fold cross-validation...")
        
        scores = cross_val_score(
            model, X, y,
            cv=cv_folds,
            scoring='f1',
            n_jobs=-1
        )
        
        logger.info(f"CV F1 Scores: {scores}")
        logger.info(f"Mean CV F1: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        return scores
    
    def train_all_models(self, X_train, y_train):
        """
        Train all models
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Dictionary of trained models
        """
        logger.info("\n" + "="*50)
        logger.info("TRAINING ALL MODELS")
        logger.info("="*50)
        
        # Handle class imbalance
        X_train_balanced, y_train_balanced = self.handle_imbalance(X_train, y_train)
        
        # Train Random Forest
        self.models['random_forest'] = self.train_random_forest(
            X_train_balanced, y_train_balanced
        )
        
        # Train XGBoost
        self.models['xgboost'] = self.train_xgboost(
            X_train_balanced, y_train_balanced
        )
        
        # Train Logistic Regression
        self.models['logistic_regression'] = self.train_logistic_regression(
            X_train_balanced, y_train_balanced
        )
        
        logger.info(f"\nTrained {len(self.models)} models successfully")
        logger.info("="*50 + "\n")
        
        return self.models
    
    def get_feature_importance(self, model, feature_names, top_n=15):
        """
        Get feature importance from tree-based models
        
        Args:
            model: Trained model
            feature_names: List of feature names
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return importance_df.head(top_n)
        else:
            logger.warning("Model does not have feature_importances_ attribute")
            return None
    
    def save_model(self, model, model_name):
        """
        Save trained model to disk
        
        Args:
            model: Trained model
            model_name: Name of the model
        """
        model_dir = Path(self.config['model_save']['directory'])
        model_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = model_dir / f"{model_name}_model.pkl"
        
        joblib.dump(model, model_path)
        logger.info(f"Saved {model_name} model to {model_path}")
        
        # Save metadata
        metadata = {
            'model_name': model_name,
            'timestamp': datetime.now().isoformat(),
            'model_type': type(model).__name__,
            'model_path': str(model_path)
        }
        
        metadata_path = model_dir / f"{model_name}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def save_all_models(self):
        """
        Save all trained models
        """
        logger.info("Saving all models...")
        
        for model_name, model in self.models.items():
            self.save_model(model, model_name)
        
        logger.info("All models saved successfully")
    
    def load_model(self, model_path):
        """
        Load a saved model
        
        Args:
            model_path: Path to saved model
            
        Returns:
            Loaded model
        """
        logger.info(f"Loading model from {model_path}")
        model = joblib.load(model_path)
        return model


def main():
    """
    Main function to train models
    """
    # Initialize model trainer
    trainer = PredictiveMaintenanceModel()
    
    # Load data
    X_train, X_test, y_train, y_test = trainer.load_data()
    
    # Train all models
    models = trainer.train_all_models(X_train, y_train)
    
    # Display feature importance for Random Forest
    if 'random_forest' in models:
        feature_importance = trainer.get_feature_importance(
            models['random_forest'],
            X_train.columns.tolist()
        )
        
        if feature_importance is not None:
            print("\nTop 15 Important Features (Random Forest):")
            print(feature_importance.to_string(index=False))
    
    # Save all models
    trainer.save_all_models()
    
    print("\n" + "="*50)
    print("MODEL TRAINING COMPLETE")
    print("="*50)
    print(f"Trained models: {list(models.keys())}")
    print(f"Models saved to: {trainer.config['model_save']['directory']}")
    print("="*50)


if __name__ == "__main__":
    main()
