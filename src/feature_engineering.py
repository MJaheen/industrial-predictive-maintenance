
import pandas as pd
import numpy as np
import yaml
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Feature engineering for industrial sensor data
    """
    
    def __init__(self, config_path="config.yaml"):
        """
        Initialize feature engineer
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
    
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def create_temperature_features(self, df):
        """
        Create temperature-based features
        
        Args:
            df: pandas DataFrame
            
        Returns:
            DataFrame with new features
        """
        logger.info("Creating temperature features...")
        
        df_new = df.copy()
        
        # Temperature difference (important indicator of system stress)
        df_new['temp_difference'] = (
            df_new['Process temperature [K]'] - df_new['Air temperature [K]']
        )
        
        # Temperature ratio
        df_new['temp_ratio'] = (
            df_new['Process temperature [K]'] / df_new['Air temperature [K]']
        )
        
        # Average temperature
        df_new['avg_temperature'] = (
            df_new['Process temperature [K]'] + df_new['Air temperature [K]']
        ) / 2
        
        # Temperature variance indicator
        df_new['temp_variance'] = np.abs(
            df_new['Process temperature [K]'] - df_new['Air temperature [K]']
        )
        
        return df_new
    
    def create_mechanical_features(self, df):
        """
        Create mechanical/physical features
        
        Args:
            df: pandas DataFrame
            
        Returns:
            DataFrame with new features
        """
        logger.info("Creating mechanical features...")
        
        df_new = df.copy()
        
        # Power (approximation: Torque × Angular Velocity)
        # Convert RPM to rad/s: RPM * 2π/60
        angular_velocity = df_new['Rotational speed [rpm]'] * (2 * np.pi / 60)
        df_new['power'] = df_new['Torque [Nm]'] * angular_velocity
        
        # Torque to speed ratio
        df_new['torque_speed_ratio'] = (
            df_new['Torque [Nm]'] / (df_new['Rotational speed [rpm]'] + 1)
        )
        
        # Tool wear rate (wear per rotation)
        df_new['wear_per_rotation'] = (
            df_new['Tool wear [min]'] / (df_new['Rotational speed [rpm]'] + 1)
        )
        
        # Wear-speed interaction
        df_new['wear_speed_interaction'] = (
            df_new['Tool wear [min]'] * df_new['Rotational speed [rpm]']
        )
        
        # Torque squared (stress indicator)
        df_new['torque_squared'] = df_new['Torque [Nm]'] ** 2
        
        return df_new
    
    def create_stress_indicators(self, df):
        """
        Create system stress indicator features
        
        Args:
            df: pandas DataFrame
            
        Returns:
            DataFrame with new features
        """
        logger.info("Creating stress indicator features...")
        
        df_new = df.copy()
        
        # Combined stress score
        # Normalize each component to 0-1 range then combine
        torque_norm = (df_new['Torque [Nm]'] - df_new['Torque [Nm]'].min()) / \
                      (df_new['Torque [Nm]'].max() - df_new['Torque [Nm]'].min())
        
        wear_norm = (df_new['Tool wear [min]'] - df_new['Tool wear [min]'].min()) / \
                    (df_new['Tool wear [min]'].max() - df_new['Tool wear [min]'].min())
        
        temp_diff_norm = (df_new['temp_difference'] - df_new['temp_difference'].min()) / \
                        (df_new['temp_difference'].max() - df_new['temp_difference'].min())
        
        df_new['stress_score'] = (torque_norm + wear_norm + temp_diff_norm) / 3
        
        # High stress indicator (binary)
        df_new['high_stress'] = (df_new['stress_score'] > 0.7).astype(int)
        
        return df_new
    
    def create_interaction_features(self, df):
        """
        Create interaction features between variables
        
        Args:
            df: pandas DataFrame
            
        Returns:
            DataFrame with new features
        """
        logger.info("Creating interaction features...")
        
        df_new = df.copy()
        
        # Torque × Temperature difference
        df_new['torque_temp_interaction'] = (
            df_new['Torque [Nm]'] * df_new['temp_difference']
        )
        
        # Speed × Temperature
        df_new['speed_temp_interaction'] = (
            df_new['Rotational speed [rpm]'] * df_new['avg_temperature']
        )
        
        # Three-way interaction: Torque × Speed × Wear
        df_new['torque_speed_wear'] = (
            df_new['Torque [Nm]'] * 
            df_new['Rotational speed [rpm]'] * 
            df_new['Tool wear [min]']
        )
        
        return df_new
    
    def create_polynomial_features(self, df):
        """
        Create polynomial features for non-linear relationships
        
        Args:
            df: pandas DataFrame
            
        Returns:
            DataFrame with new features
        """
        logger.info("Creating polynomial features...")
        
        df_new = df.copy()
        
        # Squared terms
        df_new['rotational_speed_squared'] = df_new['Rotational speed [rpm]'] ** 2
        df_new['tool_wear_squared'] = df_new['Tool wear [min]'] ** 2
        
        # Square root terms (diminishing returns)
        df_new['tool_wear_sqrt'] = np.sqrt(df_new['Tool wear [min]'])
        df_new['torque_sqrt'] = np.sqrt(df_new['Torque [Nm]'])
        
        return df_new
    
    def create_binned_features(self, df):
        """
        Create binned/categorical versions of continuous features
        
        Args:
            df: pandas DataFrame
            
        Returns:
            DataFrame with new features
        """
        logger.info("Creating binned features...")
        
        df_new = df.copy()
        
        # Bin tool wear into categories
        df_new['wear_category'] = pd.cut(
            df_new['Tool wear [min]'],
            bins=[0, 50, 100, 150, 200, 300],
            labels=['very_low', 'low', 'medium', 'high', 'very_high']
        )
        
        # Bin speed into categories
        df_new['speed_category'] = pd.cut(
            df_new['Rotational speed [rpm]'],
            bins=3,
            labels=['low', 'medium', 'high']
        )
        
        # One-hot encode the categories
        df_new = pd.get_dummies(df_new, columns=['wear_category', 'speed_category'], 
                                drop_first=True)
        
        return df_new
    
    def create_all_features(self, df):
        """
        Create all engineered features
        
        Args:
            df: pandas DataFrame
            
        Returns:
            DataFrame with all new features
        """
        logger.info("Starting feature engineering...")
        
        df_engineered = df.copy()
        
        # Apply all feature engineering functions
        df_engineered = self.create_temperature_features(df_engineered)
        df_engineered = self.create_mechanical_features(df_engineered)
        df_engineered = self.create_stress_indicators(df_engineered)
        df_engineered = self.create_interaction_features(df_engineered)
        df_engineered = self.create_polynomial_features(df_engineered)
        df_engineered = self.create_binned_features(df_engineered)
        
        # Log the new features created
        original_cols = set(df.columns)
        new_cols = set(df_engineered.columns) - original_cols
        
        logger.info(f"Created {len(new_cols)} new features:")
        logger.info(f"New features: {sorted(new_cols)}")
        
        logger.info(f"Total features: {df_engineered.shape[1]}")
        
        return df_engineered
    
    def select_features(self, df, method='variance', threshold=0.01):
        """
        Select most important features
        
        Args:
            df: pandas DataFrame
            method: Feature selection method
            threshold: Variance threshold for filtering
            
        Returns:
            DataFrame with selected features
        """
        logger.info(f"Selecting features using {method} method...")
        
        if method == 'variance':
            # Remove low variance features
            from sklearn.feature_selection import VarianceThreshold
            
            # Separate numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            selector = VarianceThreshold(threshold=threshold)
            selector.fit(df[numeric_cols])
            
            selected_cols = numeric_cols[selector.get_support()].tolist()
            
            # Keep non-numeric columns
            non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
            final_cols = selected_cols + non_numeric_cols
            
            logger.info(f"Selected {len(selected_cols)} numeric features")
            
            return df[final_cols]
        
        return df


def main():
    """
    Main function to demonstrate feature engineering
    """
    # Load data
    df = pd.read_csv("data/raw/ai4i2020.csv")
    
    logger.info(f"Original data shape: {df.shape}")
    
    # Initialize feature engineer
    engineer = FeatureEngineer()
    
    # Create features
    df_engineered = engineer.create_all_features(df)
    
    logger.info(f"Engineered data shape: {df_engineered.shape}")
    
    # Display sample
    print("\nSample of engineered features:")
    print(df_engineered.head())
    
    # Save engineered dataset
    output_path = "data/processed/engineered_features.csv"
    df_engineered.to_csv(output_path, index=False)
    logger.info(f"Saved engineered features to {output_path}")


if __name__ == "__main__":
    main()
