"""
Model Training Module for Handwritten Digit Recognition
Trains Logistic Regression and Random Forest models
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
import time

class DigitModelTrainer:
    def __init__(self):
        """Initialize the model trainer"""
        self.logistic_model = None
        self.random_forest_model = None
        
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression model"""
        print("🔄 Training Logistic Regression model...")
        start_time = time.time()
        
        # Initialize and train the model
        self.logistic_model = LogisticRegression(max_iter=1000, random_state=42)
        self.logistic_model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        print(f"✅ Logistic Regression trained in {training_time:.2f} seconds")
        
        return self.logistic_model
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        print("🌲 Training Random Forest model...")
        start_time = time.time()
        
        # Initialize and train the model
        self.random_forest_model = RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        )
        self.random_forest_model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        print(f"✅ Random Forest trained in {training_time:.2f} seconds")
        
        return self.random_forest_model
    
    def train_all_models(self, X_train, y_train):
        """Train both models"""
        print("🚀 Starting model training process...")
        print("=" * 50)
        
        # Train both models
        lr_model = self.train_logistic_regression(X_train, y_train)
        rf_model = self.train_random_forest(X_train, y_train)
        
        # Save models
        joblib.dump(lr_model, '../results/logistic_regression_model.pkl')
        joblib.dump(rf_model, '../results/random_forest_model.pkl')
        
        print("=" * 50)
        print("🎉 All models trained and saved successfully!")
        
        return lr_model, rf_model

if __name__ == "__main__":
    from data_loader import DigitDataLoader
    
    # Load data
    loader = DigitDataLoader()
    X_train, X_test, y_train, y_test = loader.load_data()
    
    # Train models
    trainer = DigitModelTrainer()
    lr_model, rf_model = trainer.train_all_models(X_train, y_train)