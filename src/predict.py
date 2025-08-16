"""
Prediction Module for Handwritten Digit Recognition
Makes predictions on new digit images
"""

import matplotlib.pyplot as plt
import numpy as np
import random

class DigitPredictor:
    def __init__(self, models):
        """Initialize predictor with trained models"""
        self.models = models
        
    def predict_single_digit(self, image_data, true_label=None):
        """Predict a single digit using both models"""
        # Reshape image for display (8x8)
        image_2d = image_data.reshape(8, 8)
        
        # Make predictions with both models
        predictions = {}
        for model_name, model in self.models.items():
            pred = model.predict([image_data])[0]
            confidence = np.max(model.predict_proba([image_data])[0])
            predictions[model_name] = {'prediction': pred, 'confidence': confidence}
        
        return image_2d, predictions
    
    def demo_prediction(self, X_test, y_test, num_samples=3):
        """Demonstrate predictions on random test samples"""
        print("🎯 Live Prediction Demo")
        print("=" * 50)
        
        # Select random samples
        random_indices = random.sample(range(len(X_test)), num_samples)
        
        fig, axes = plt.subplots(1, num_samples, figsize=(15, 5))
        if num_samples == 1:
            axes = [axes]
            
        for idx, test_idx in enumerate(random_indices):
            image_data = X_test[test_idx]
            true_label = y_test[test_idx]
            
            # Get predictions
            image_2d, predictions = self.predict_single_digit(image_data, true_label)
            
            # Display the image
            axes[idx].imshow(image_2d, cmap='gray', interpolation='nearest')
            axes[idx].set_title(f'True: {true_label}', fontweight='bold')
            axes[idx].axis('off')
            
            # Print predictions
            print(f"Sample {idx + 1}: True Label = {true_label}")
            for model_name, result in predictions.items():
                pred = result['prediction']
                conf = result['confidence']
                status = "✅" if pred == true_label else "❌"
                print(f"  {model_name}: {pred} (confidence: {conf:.3f}) {status}")
            print()
        
        plt.suptitle('Live Prediction Results', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        return random_indices
    
    def interactive_prediction(self, X_test, y_test):
        """Interactive prediction for live demo"""
        print("🎲 Interactive Prediction Mode")
        print("Press Enter to predict a random digit...")
        
        input()  # Wait for user input
        
        # Pick a random sample
        random_idx = random.randint(0, len(X_test) - 1)
        image_data = X_test[random_idx]
        true_label = y_test[random_idx]
        
        # Show the image
        image_2d = image_data.reshape(8, 8)
        plt.figure(figsize=(6, 6))
        plt.imshow(image_2d, cmap='gray', interpolation='nearest')
        plt.title('What digit is this?', fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.show()
        
        # Get audience guess
        print("What digit do you think this is? (Audience guess)")
        input("Press Enter to reveal the answer...")
        
        # Make predictions
        _, predictions = self.predict_single_digit(image_data, true_label)
        
        print(f"\n🎯 RESULTS:")
        print(f"True Label: {true_label}")
        print(f"Audience Guess: [Let audience participate]")
        
        for model_name, result in predictions.items():
            pred = result['prediction']
            conf = result['confidence']
            status = "✅ CORRECT!" if pred == true_label else "❌ Wrong"
            print(f"{model_name}: {pred} (confidence: {conf:.3f}) {status}")

if __name__ == "__main__":
    from data_loader import DigitDataLoader
    import joblib
    
    # Load data
    loader = DigitDataLoader()
    X_train, X_test, y_train, y_test = loader.load_data()
    
    # Load models
    models = {
        'Logistic Regression': joblib.load('../results/logistic_regression_model.pkl'),
        'Random Forest': joblib.load('../results/random_forest_model.pkl')
    }
    
    # Create predictor and run demo
    predictor = DigitPredictor(models)
    predictor.demo_prediction(X_test, y_test)