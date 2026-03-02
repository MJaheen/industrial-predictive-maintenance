import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, roc_auc_score
)
import joblib
import yaml
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)


class ModelEvaluator:
    """
    Model evaluation and reporting
    """
    
    def __init__(self, config_path="config.yaml"):
        """
        Initialize evaluator
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.results = {}
        
    def _load_config(self, config_path):
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def load_data(self, test_path=None):
        """
        Load test data
        
        Args:
            test_path: Path to test data
            
        Returns:
            X_test, y_test
        """
        if test_path is None:
            test_path = self.config['data']['test_data']
        
        logger.info(f"Loading test data from {test_path}")
        test_df = pd.read_csv(test_path)
        
        target_col = self.config['features']['target_column']
        
        X_test = test_df.drop(columns=[target_col])
        y_test = test_df[target_col]
        
        return X_test, y_test
    
    def load_model(self, model_path):
        """
        Load a trained model
        
        Args:
            model_path: Path to saved model
            
        Returns:
            Loaded model
        """
        logger.info(f"Loading model from {model_path}")
        return joblib.load(model_path)
    
    def evaluate_model(self, model, X_test, y_test, model_name="Model"):
        """
        Evaluate a single model
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            model_name: Name of the model
            
        Returns:
            Dictionary of metrics
        """
        logger.info(f"Evaluating {model_name}...")
        
        # Handle XGBoost models with cleaned feature names
        X_test_eval = X_test.copy()
        if hasattr(model, 'feature_name_mapping'):
            # Reverse the mapping for evaluation
            reverse_mapping = {v: k for k, v in model.feature_name_mapping.items()}
            X_test_eval = X_test_eval.rename(columns=reverse_mapping)
        
        # Make predictions
        y_pred = model.predict(X_test_eval)
        y_pred_proba = model.predict_proba(X_test_eval)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
        }
        
        # ROC-AUC (if probability predictions available)
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics['confusion_matrix'] = cm
        metrics['true_negatives'] = cm[0, 0]
        metrics['false_positives'] = cm[0, 1]
        metrics['false_negatives'] = cm[1, 0]
        metrics['true_positives'] = cm[1, 1]
        
        # Store predictions
        metrics['y_pred'] = y_pred
        metrics['y_pred_proba'] = y_pred_proba
        
        # Log results
        logger.info(f"{model_name} Results:")
        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall:    {metrics['recall']:.4f}")
        logger.info(f"  F1 Score:  {metrics['f1_score']:.4f}")
        if 'roc_auc' in metrics:
            logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        return metrics
    
    def plot_confusion_matrix(self, cm, model_name, save_path=None):
        """
        Plot confusion matrix
        
        Args:
            cm: Confusion matrix
            model_name: Name of the model
            save_path: Path to save plot
        """
        plt.figure(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Failure', 'Failure'],
                   yticklabels=['No Failure', 'Failure'])
        
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved confusion matrix to {save_path}")
        
        plt.close()
    
    def plot_roc_curve(self, y_test, metrics_list, save_path=None):
        """
        Plot ROC curves for all models
        
        Args:
            y_test: True labels
            metrics_list: List of metrics dictionaries
            save_path: Path to save plot
        """
        plt.figure(figsize=(10, 8))
        
        for metrics in metrics_list:
            if metrics['y_pred_proba'] is not None:
                fpr, tpr, _ = roc_curve(y_test, metrics['y_pred_proba'])
                auc = metrics['roc_auc']
                
                plt.plot(fpr, tpr, linewidth=2,
                        label=f"{metrics['model_name']} (AUC = {auc:.3f})")
        
        # Plot diagonal line
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved ROC curve to {save_path}")
        
        plt.close()
    
    def plot_metrics_comparison(self, metrics_list, save_path=None):
        """
        Plot comparison of metrics across models
        
        Args:
            metrics_list: List of metrics dictionaries
            save_path: Path to save plot
        """
        # Prepare data
        model_names = [m['model_name'] for m in metrics_list]
        metric_names = ['accuracy', 'precision', 'recall', 'f1_score']
        
        data = {metric: [m[metric] for m in metrics_list] for metric in metric_names}
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(model_names))
        width = 0.2
        
        for i, metric in enumerate(metric_names):
            offset = width * (i - 1.5)
            ax.bar(x + offset, data[metric], width, label=metric.replace('_', ' ').title())
        
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=15, ha='right')
        ax.legend(loc='lower right')
        ax.set_ylim([0, 1.1])
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved metrics comparison to {save_path}")
        
        plt.close()
    
    def generate_classification_report(self, y_test, y_pred, model_name):
        """
        Generate detailed classification report
        
        Args:
            y_test: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            
        Returns:
            Classification report as string
        """
        report = classification_report(
            y_test, y_pred,
            target_names=['No Failure', 'Failure'],
            digits=4
        )
        
        logger.info(f"\nClassification Report - {model_name}:\n{report}")
        
        return report
    
    def evaluate_all_models(self, X_test, y_test):
        """
        Evaluate all saved models
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            List of metrics dictionaries
        """
        logger.info("\n" + "="*50)
        logger.info("EVALUATING ALL MODELS")
        logger.info("="*50)
        
        model_dir = Path(self.config['model_save']['directory'])
        model_files = list(model_dir.glob('*_model.pkl'))
        
        metrics_list = []
        
        for model_file in model_files:
            model_name = model_file.stem.replace('_model', '')
            
            # Load model
            model = self.load_model(model_file)
            
            # Evaluate model
            metrics = self.evaluate_model(model, X_test, y_test, model_name)
            metrics_list.append(metrics)
            
            # Generate classification report
            report = self.generate_classification_report(
                y_test, metrics['y_pred'], model_name
            )
        
        logger.info("="*50 + "\n")
        
        return metrics_list
    
    def create_visualizations(self, y_test, metrics_list):
        """
        Create all visualizations
        
        Args:
            y_test: True labels
            metrics_list: List of metrics dictionaries
        """
        logger.info("Creating visualizations...")
        
        figures_dir = Path(self.config['reporting']['figures_dir'])
        figures_dir.mkdir(parents=True, exist_ok=True)
        
        # Confusion matrices for each model
        for metrics in metrics_list:
            cm_path = figures_dir / f"confusion_matrix_{metrics['model_name']}.png"
            self.plot_confusion_matrix(
                metrics['confusion_matrix'],
                metrics['model_name'],
                cm_path
            )
        
        # ROC curves comparison
        roc_path = figures_dir / "roc_curves_comparison.png"
        self.plot_roc_curve(y_test, metrics_list, roc_path)
        
        # Metrics comparison
        comparison_path = figures_dir / "metrics_comparison.png"
        self.plot_metrics_comparison(metrics_list, comparison_path)
        
        logger.info(f"All visualizations saved to {figures_dir}")
    
    def generate_report(self, metrics_list):
        """
        Generate performance report in Markdown format
        
        Args:
            metrics_list: List of metrics dictionaries
        """
        logger.info("Generating performance report...")
        
        report_path = Path(self.config['reporting']['report_path'])
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_path, 'w') as f:
            f.write("# Model Performance Report\n\n")
            f.write(f"Generated: {pd.Timestamp.now()}\n\n")
            
            f.write("## Summary\n\n")
            f.write("| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |\n")
            f.write("|-------|----------|-----------|--------|----------|----------|\n")
            
            for metrics in metrics_list:
                f.write(f"| {metrics['model_name']} | "
                       f"{metrics['accuracy']:.4f} | "
                       f"{metrics['precision']:.4f} | "
                       f"{metrics['recall']:.4f} | "
                       f"{metrics['f1_score']:.4f} | ")
                
                if 'roc_auc' in metrics:
                    f.write(f"{metrics['roc_auc']:.4f} |\n")
                else:
                    f.write("N/A |\n")
            
            f.write("\n## Detailed Results\n\n")
            
            for metrics in metrics_list:
                f.write(f"### {metrics['model_name']}\n\n")
                
                f.write("**Confusion Matrix:**\n\n")
                cm = metrics['confusion_matrix']
                f.write(f"- True Negatives: {cm[0,0]}\n")
                f.write(f"- False Positives: {cm[0,1]}\n")
                f.write(f"- False Negatives: {cm[1,0]}\n")
                f.write(f"- True Positives: {cm[1,1]}\n\n")
                
                f.write("**Performance Metrics:**\n\n")
                f.write(f"- Accuracy: {metrics['accuracy']:.4f}\n")
                f.write(f"- Precision: {metrics['precision']:.4f}\n")
                f.write(f"- Recall: {metrics['recall']:.4f}\n")
                f.write(f"- F1-Score: {metrics['f1_score']:.4f}\n")
                
                if 'roc_auc' in metrics:
                    f.write(f"- ROC-AUC: {metrics['roc_auc']:.4f}\n")
                
                f.write("\n")
            
            f.write("## Visualizations\n\n")
            f.write("- [ROC Curves Comparison](figures/roc_curves_comparison.png)\n")
            f.write("- [Metrics Comparison](figures/metrics_comparison.png)\n")
            
            for metrics in metrics_list:
                f.write(f"- [{metrics['model_name']} Confusion Matrix]"
                       f"(figures/confusion_matrix_{metrics['model_name']}.png)\n")
        
        logger.info(f"Performance report saved to {report_path}")


def main():
    """
    Main function to evaluate models
    """
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Load test data
    X_test, y_test = evaluator.load_data()
    
    # Evaluate all models
    metrics_list = evaluator.evaluate_all_models(X_test, y_test)
    
    # Create visualizations
    evaluator.create_visualizations(y_test, metrics_list)
    
    # Generate report
    evaluator.generate_report(metrics_list)
    
    # Display summary
    print("\n" + "="*50)
    print("MODEL EVALUATION COMPLETE")
    print("="*50)
    print("\nPerformance Summary:")
    
    summary_df = pd.DataFrame([{
        'Model': m['model_name'],
        'Accuracy': f"{m['accuracy']:.4f}",
        'Precision': f"{m['precision']:.4f}",
        'Recall': f"{m['recall']:.4f}",
        'F1-Score': f"{m['f1_score']:.4f}",
        'ROC-AUC': f"{m.get('roc_auc', 0):.4f}" if 'roc_auc' in m else 'N/A'
    } for m in metrics_list])
    
    print(summary_df.to_string(index=False))
    print("="*50)


if __name__ == "__main__":
    main()
