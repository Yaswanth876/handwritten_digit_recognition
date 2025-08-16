"""
Data Loader Module for Handwritten Digit Recognition
Loads and visualizes the Scikit-learn digits dataset
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split

class DigitDataLoader:
    def __init__(self):
        """Initialize the data loader"""
        self.digits = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data(self):
        """Load the digits dataset from sklearn"""
        print("📊 Loading handwritten digits dataset...")
        self.digits = datasets.load_digits()
        
        # Split the data into training and testing sets
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.digits.data, self.digits.target, test_size=0.2, random_state=42
        )
        
        print(f"✅ Dataset loaded successfully!")
        print(f"   - Total samples: {len(self.digits.data)}")
        print(f"   - Training samples: {len(self.X_train)}")
        print(f"   - Test samples: {len(self.X_test)}")
        print(f"   - Image size: 8x8 pixels")
        print(f"   - Number of classes: {len(np.unique(self.digits.target))}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def visualize_samples(self, save_path="../results/sample_digits.png"):
        """Display sample digits from the dataset"""
        if self.digits is None:
            self.load_data()
            
        # Create a 2x5 grid to show 10 sample digits
        fig, axes = plt.subplots(2, 5, figsize=(12, 6))
        fig.suptitle('Sample Handwritten Digits from Dataset', fontsize=16, fontweight='bold')
        
        for i, ax in enumerate(axes.flat):
            # Display the digit image
            ax.imshow(self.digits.images[i], cmap='gray', interpolation='nearest')
            ax.set_title(f'Digit: {self.digits.target[i]}', fontsize=12, fontweight='bold')
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"💾 Sample digits saved to: {save_path}")

if __name__ == "__main__":
    loader = DigitDataLoader()
    X_train, X_test, y_train, y_test = loader.load_data()
    loader.visualize_samples()