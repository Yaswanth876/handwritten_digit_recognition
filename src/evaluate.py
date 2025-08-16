"""
Model Evaluation Module for Handwritten Digit Recognition
Evaluates and compares model performance
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

class DigitModelEvaluator:
    def __init__(self):
        """Initialize the model evaluator"""
        self.results = {}
        
    def evaluate_model(self, model, model_name, X_test, y_test):
        """Evaluate a single model"""
        print(f"🔍 Evaluating {model_name}...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        # Store results
        self.results[model_name] = {
            'accuracy': accuracy,
            'predictions': y_pred,
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        print(f"✅ {model_name} Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        return accuracy, y_pred
    
    def compare_models(self, lr_model, rf_model, X_test, y_test):
        """Compare both models"""
        print("📊 Model Comparison")
        print("=" * 50)
        
        # Evaluate both models
        lr_accuracy, lr_pred = self.evaluate_model(lr_model, "Logistic Regression", X_test, y_test)
        rf_accuracy, rf_pred = self.evaluate_model(rf_model, "Random Forest", X_test, y_test)
        
        print("=" * 50)
        
        # Determine the better model
        if lr_accuracy > rf_accuracy:
            print(f"🏆 Winner: Logistic Regression (+{(lr_accuracy-rf_accuracy)*100:.2f}%)")
        elif rf_accuracy > lr_accuracy:
            print(f"🏆 Winner: Random Forest (+{(rf_accuracy-lr_accuracy)*100:.2f}%)")
        else:
            print("🤝 It's a tie!")
            
        return self.results
    
    def plot_accuracy_comparison(self, save_path="../results/accuracy_comparison.png"):
        """Create accuracy comparison bar chart"""
        models = list(self.results.keys())
        accuracies = [self.results[model]['accuracy'] for model in models]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, accuracies, color=['#3498db', '#e74c3c'], alpha=0.8)
        
        # Add value labels on bars
        for bar, accuracy in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{accuracy:.4f}\n({accuracy*100:.2f}%)', 
                    ha='center', va='bottom', fontweight='bold')
        
        plt.title('Model Accuracy Comparison', fontsize=16, fontweight='bold')
        plt.ylabel('Accuracy', fontsize=12)
        plt.xlabel('Models', fontsize=12)
        plt.ylim(0, 1.1)
        plt.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"💾 Accuracy comparison saved to: {save_path}")
    
    def plot_confusion_matrices(self, save_path="../results/confusion_matrices.png"):
        """Plot confusion matrices for both models"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        for idx, (model_name, results) in enumerate(self.results.items()):
            cm = results['confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       ax=axes[idx], cbar_kws={'shrink': 0.8})
            axes[idx].set_title(f'{model_name}\nAccuracy: {results["accuracy"]:.4f}', 
                               fontweight='bold')
            axes[idx].set_xlabel('Predicted Label')
            axes[idx].set_ylabel('True Label')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"💾 Confusion matrices saved to: {save_path}")

if __name__ == "__main__":
    from data_loader import DigitDataLoader
    from train_models import DigitModelTrainer
    import joblib
    
    # Load data
    loader = DigitDataLoader()
    X_train, X_test, y_train, y_test = loader.load_data()
    
    # Load trained models (or train them)
    try:
        lr_model = joblib.load('../results/logistic_regression_model.pkl')
        rf_model = joblib.load('../results/random_forest_model.pkl')
    except FileNotFoundError:
        trainer = DigitModelTrainer()
        lr_model, rf_model = trainer.train_all_models(X_train, y_train)
    
    # Evaluate models
    evaluator = DigitModelEvaluator()
    results = evaluator.compare_models(lr_model, rf_model, X_test, y_test)
    evaluator.plot_accuracy_comparison()
    evaluator.plot_confusion_matrices()