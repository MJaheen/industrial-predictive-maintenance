import pandas as pd
import numpy as np
import joblib
import yaml
import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MaintenancePredictor:
    """
    Predictor for equipment failure
    """
    
    def __init__(self, model_path, config_path="config.yaml"):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model
            config_path: Path to configuration file
        """
        self.model = self.load_model(model_path)
        self.config = self._load_config(config_path)
        self.model_name = Path(model_path).stem.replace('_model', '')
        
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def load_model(self, model_path):
        """
        Load trained model
        
        Args:
            model_path: Path to model file
            
        Returns:
            Loaded model
        """
        logger.info(f"Loading model from {model_path}")
        return joblib.load(model_path)
    
    def preprocess_input(self, data):
        """
        Preprocess input data to match training format
        
        Args:
            data: Input DataFrame or dict
            
        Returns:
            Preprocessed DataFrame
        """
        if isinstance(data, dict):
            data = pd.DataFrame([data])
        
        # Ensure all required columns are present
        required_cols = self.config['features']['numerical_features']
        
        missing_cols = set(required_cols) - set(data.columns)
        if missing_cols:
            logger.warning(f"Missing columns: {missing_cols}")
            logger.warning("These will be filled with default values")
            
            for col in missing_cols:
                data[col] = 0  # Fill with default value
        
        return data
    
    def predict(self, data):
        """
        Make predictions
        
        Args:
            data: Input data (DataFrame or dict)
            
        Returns:
            Predictions array
        """
        # Preprocess input
        data_processed = self.preprocess_input(data)
        
        # Handle XGBoost models with cleaned feature names
        if hasattr(self.model, 'feature_name_mapping'):
            reverse_mapping = {v: k for k, v in self.model.feature_name_mapping.items()}
            data_processed = data_processed.rename(columns=reverse_mapping)
        
        # Make predictions
        predictions = self.model.predict(data_processed)
        
        return predictions
    
    def predict_proba(self, data):
        """
        Get prediction probabilities
        
        Args:
            data: Input data (DataFrame or dict)
            
        Returns:
            Probability array
        """
        if not hasattr(self.model, 'predict_proba'):
            logger.warning("Model does not support probability predictions")
            return None
        
        # Preprocess input
        data_processed = self.preprocess_input(data)
        
        # Handle XGBoost models with cleaned feature names
        if hasattr(self.model, 'feature_name_mapping'):
            reverse_mapping = {v: k for k, v in self.model.feature_name_mapping.items()}
            data_processed = data_processed.rename(columns=reverse_mapping)
        
        # Get probabilities
        probabilities = self.model.predict_proba(data_processed)
        
        return probabilities
    
    def predict_with_details(self, data):
        """
        Make predictions with detailed output
        
        Args:
            data: Input data (DataFrame or dict)
            
        Returns:
            DataFrame with predictions and probabilities
        """
        # Preprocess input
        data_processed = self.preprocess_input(data)
        
        # Handle XGBoost models with cleaned feature names
        if hasattr(self.model, 'feature_name_mapping'):
            reverse_mapping = {v: k for k, v in self.model.feature_name_mapping.items()}
            data_processed = data_processed.rename(columns=reverse_mapping)
        
        # Make predictions
        predictions = self.predict(data)
        probabilities = self.predict_proba(data)
        
        # Create results DataFrame
        results = data_processed.copy()
        results['prediction'] = predictions
        results['prediction_label'] = ['Failure' if p == 1 else 'No Failure' 
                                       for p in predictions]
        
        if probabilities is not None:
            results['failure_probability'] = probabilities[:, 1]
            results['no_failure_probability'] = probabilities[:, 0]
        
        return results
    
    def predict_from_file(self, file_path):
        """
        Make predictions from CSV file
        
        Args:
            file_path: Path to CSV file
            
        Returns:
            DataFrame with predictions
        """
        logger.info(f"Loading data from {file_path}")
        data = pd.read_csv(file_path)
        
        logger.info(f"Making predictions for {len(data)} samples...")
        results = self.predict_with_details(data)
        
        return results
    
    def save_predictions(self, results, output_path):
        """
        Save predictions to file
        
        Args:
            results: DataFrame with predictions
            output_path: Path to save results
        """
        results.to_csv(output_path, index=False)
        logger.info(f"Predictions saved to {output_path}")


def predict_single_sample():
    """
    Example: Predict for a single sample
    """
    # Example sensor reading
    sample_data = {
        'Air temperature [K]': 300.0,
        'Process temperature [K]': 310.5,
        'Rotational speed [rpm]': 1500,
        'Torque [Nm]': 45.0,
        'Tool wear [min]': 120,
        'Type_L': 1,  # Product type L
        'Type_M': 0   # Not type M
    }
    
    # Initialize predictor (using Random Forest model)
    model_path = "models/random_forest_model.pkl"
    
    if not Path(model_path).exists():
        logger.error(f"Model not found at {model_path}")
        logger.info("Please train the model first using: python src/model_training.py")
        return
    
    predictor = MaintenancePredictor(model_path)
    
    # Make prediction
    results = predictor.predict_with_details(sample_data)
    
    print("\n" + "="*50)
    print("PREDICTION RESULTS")
    print("="*50)
    print(f"\nInput:")
    for key, value in sample_data.items():
        print(f"  {key}: {value}")
    
    print(f"\nPrediction: {results['prediction_label'].iloc[0]}")
    
    if 'failure_probability' in results.columns:
        failure_prob = results['failure_probability'].iloc[0]
        print(f"Failure Probability: {failure_prob:.2%}")
        
        if failure_prob > 0.7:
            print("\n⚠️  HIGH RISK - Immediate maintenance recommended")
        elif failure_prob > 0.4:
            print("\n⚠️  MEDIUM RISK - Schedule maintenance soon")
        else:
            print("\n✓ LOW RISK - Normal operation")
    
    print("="*50)


def main():
    """
    Main function for command-line predictions
    """
    parser = argparse.ArgumentParser(
        description='Make predictions using trained model'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default='models/random_forest_model.pkl',
        help='Path to trained model'
    )
    
    parser.add_argument(
        '--input',
        type=str,
        help='Path to input CSV file'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='predictions.csv',
        help='Path to save predictions'
    )
    
    parser.add_argument(
        '--example',
        action='store_true',
        help='Run example prediction'
    )
    
    args = parser.parse_args()
    
    if args.example:
        predict_single_sample()
        return
    
    if not args.input:
        logger.error("Please provide input file using --input argument")
        logger.info("Or use --example flag to run example prediction")
        return
    
    # Initialize predictor
    predictor = MaintenancePredictor(args.model)
    
    # Make predictions from file
    results = predictor.predict_from_file(args.input)
    
    # Save results
    predictor.save_predictions(results, args.output)
    
    # Display summary
    print("\n" + "="*50)
    print("PREDICTION SUMMARY")
    print("="*50)
    print(f"Total samples: {len(results)}")
    print(f"Predicted failures: {(results['prediction'] == 1).sum()}")
    print(f"Predicted no failures: {(results['prediction'] == 0).sum()}")
    print(f"Failure rate: {results['prediction'].mean():.2%}")
    print(f"\nResults saved to: {args.output}")
    print("="*50)


if __name__ == "__main__":
    main()
