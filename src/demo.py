"""
Complete Demo Script for F'Stival 2025
Handwritten Digit Recognition System Demo
"""

import time
import os
import sys
from data_loader import DigitDataLoader
from train_models import DigitModelTrainer
from evaluate import DigitModelEvaluator
from predict import DigitPredictor
import joblib

class FstivalDemo:
    def __init__(self):
        """Initialize the complete demo"""
        self.loader = None
        self.trainer = None
        self.evaluator = None
        self.predictor = None
        self.models = {}
        
    def setup_demo(self):
        """Setup all components for the demo"""
        print("🎪 Welcome to F'Stival 2025!")
        print("🔢 Handwritten Digit Recognition System Demo")
        print("🛠️  Built with Scikit-learn")
        print("=" * 60)
        
        # Initialize components
        self.loader = DigitDataLoader()
        self.trainer = DigitModelTrainer()
        self.evaluator = DigitModelEvaluator()
        
    def run_complete_demo(self):
        """Run the complete 5-7 minute demo"""
        print("\n🚀 Starting Complete Demo...")
        
        # Step 1: Load and visualize data (1-2 minutes)
        print("\n📊 STEP 1: Loading Dataset")
        X_train, X_test, y_train, y_test = self.loader.load_data()
        self.loader.visualize_samples()
        
        time.sleep(2)  # Give audience time to see
        
        # Step 2: Train models (1-2 minutes)
        print("\n🤖 STEP 2: Training AI Models")
        lr_model, rf_model = self.trainer.train_all_models(X_train, y_train)
        
        self.models = {
            'Logistic Regression': lr_model,
            'Random Forest': rf_model
        }
        
        time.sleep(1)
        
        # Step 3: Evaluate and compare (1-2 minutes)
        print("\n📈 STEP 3: Model Performance Comparison")
        results = self.evaluator.compare_models(lr_model, rf_model, X_test, y_test)
        self.evaluator.plot_accuracy_comparison()
        
        time.sleep(2)
        
        # Step 4: Live predictions (2-3 minutes)
        print("\n🎯 STEP 4: Live Prediction Demo")
        self.predictor = DigitPredictor(self.models)
        
        # Show multiple predictions
        self.predictor.demo_prediction(X_test, y_test, num_samples=3)
        
        # Interactive prediction with audience
        self.predictor.interactive_prediction(X_test, y_test)
        
        # Final wrap-up
        self.wrap_up_demo()
        
    def wrap_up_demo(self):
        """Wrap up the demo with key takeaways"""
        print("\n🎉 DEMO COMPLETE!")
        print("=" * 60)
        print("🔑 KEY TAKEAWAYS:")
        print("   ✅ Scikit-learn makes machine learning accessible")
        print("   ✅ Different algorithms have different strengths")
        print("   ✅ 95%+ accuracy on handwritten digit recognition")
        print("   ✅ Real-world applications: postal services, banking, forms")
        print("\n📚 This project is open-source and available for exploration!")
        print("🙋‍♀️ Questions from the audience?")

if __name__ == "__main__":
    # Run the complete F'Stival demo
    demo = FstivalDemo()
    demo.setup_demo()
    demo.run_complete_demo()