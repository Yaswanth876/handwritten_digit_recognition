# 🔢 Handwritten Digit Recognition System

**F'Stival 2025 Project Showcase**  
*Built with Scikit-learn*

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Teaching AI to read handwritten digits with 95%+ accuracy using machine learning!

## 🎯 Project Overview

This project demonstrates the power of **Scikit-learn** for handwritten digit recognition using the classic digits dataset. We compare two machine learning approaches - **Logistic Regression** and **Random Forest** - to classify 8×8 pixel handwritten digits (0-9) with impressive accuracy.

### ✨ Key Features
- 📊 **Interactive Data Visualization** - See the dataset come alive
- 🤖 **Dual Model Training** - Compare different ML algorithms
- 📈 **Performance Analysis** - Detailed accuracy comparison and confusion matrices
- 🎯 **Live Predictions** - Real-time digit classification demo
- 🎪 **Demo Mode** - Complete 5-7 minute presentation flow

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation
1. **Clone this repository**
   ```bash
   git clone https://github.com/yourusername/handwritten-digit-recognition
   cd handwritten-digit-recognition
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the complete demo**
   ```bash
   cd src
   python demo.py
   ```

That's it! The demo will automatically:
- Load and visualize the dataset
- Train both models
- Compare their performance
- Show live predictions
- Generate all result visualizations

## 📁 Project Structure

```
handwritten_digit_recognition/
│
├── 📂 src/                          # Source code
│   ├── data_loader.py               # Dataset loading and visualization
│   ├── train_models.py              # Model training (LR + RF)
│   ├── evaluate.py                  # Performance evaluation
│   ├── predict.py                   # Prediction functionality
│   └── demo.py                      # Complete demo script
│
├── 📂 results/                      # Generated outputs
│   ├── sample_digits.png            # Dataset visualization
│   ├── accuracy_comparison.png      # Model performance chart
│   ├── confusion_matrices.png       # Detailed evaluation matrices
│   ├── logistic_regression_model.pkl # Trained LR model
│   └── random_forest_model.pkl      # Trained RF model
│
├── 📂 slides/                       # Presentation materials
│   └── presentation_outline.md      # Slide deck structure
│
├── README.md                        # This file 
└── requirements.txt                 # Python dependencies
```

## 🔧 Individual Components

### 1. Data Loading & Visualization
```bash
cd src
python data_loader.py
```
- Loads the Scikit-learn digits dataset (1,797 samples)
- Splits into training (80%) and testing (20%) sets
- Generates sample digit visualization

### 2. Model Training
```bash
python train_models.py
```
- Trains Logistic Regression model
- Trains Random Forest Classifier (100 trees)
- Saves both models for later use
- Reports training time for each model

### 3. Model Evaluation
```bash
python evaluate.py
```
- Evaluates both models on test data
- Generates accuracy comparison chart
- Creates confusion matrices
- Determines the winning model

### 4. Live Predictions
```bash
python predict.py
```
- Demonstrates predictions on random test samples
- Interactive mode for audience engagement
- Shows model confidence levels

## 📊 Expected Results

### Model Performance
| Model | Typical Accuracy | Training Time |
|-------|-----------------|---------------|
| **Logistic Regression** | 97-98% | ~1-2 seconds |
| **Random Forest** | 96-97% | ~3-5 seconds |

### Dataset Statistics
- **Total Samples**: 1,797 handwritten digits
- **Image Size**: 8×8 pixels (64 features)
- **Classes**: 10 (digits 0-9)
- **Train/Test Split**: 80/20
- **Data Type**: Grayscale values (0-16)

## 🔬 Technical Details

### Algorithms Used

#### Logistic Regression
- **Type**: Linear classification algorithm
- **Strengths**: Fast, interpretable, works well with separable data
- **Parameters**: `max_iter=1000, random_state=42`

#### Random Forest
- **Type**: Ensemble method using multiple decision trees
- **Strengths**: Robust, handles non-linear patterns, reduced overfitting
- **Parameters**: `n_estimators=100, random_state=42, n_jobs=-1`

### Data Preprocessing
- **Normalization**: Built into Scikit-learn digits dataset
- **Feature scaling**: Not required (pixel values already 0-16)
- **Train-test split**: 80/20 with `random_state=42` for reproducibility

## 🌟 Real-World Applications

This digit recognition system demonstrates technology used in:

- **📮 Postal Services** - Automatic ZIP code recognition
- **🏦 Banking** - Check processing and routing
- **📋 Form Processing** - Digitizing handwritten forms
- **🏥 Healthcare** - Prescription number recognition
- **📚 Document Digitization** - Historical records processing

## 🛠️ Customization Options

### Modify Models
```python
# In train_models.py, adjust parameters:
LogisticRegression(max_iter=2000, C=0.1)  # Different regularization
RandomForestClassifier(n_estimators=200)  # More trees
```

### Add New Models
```python
from sklearn.svm import SVC
svm_model = SVC(kernel='rbf', random_state=42)
# Add to training and evaluation pipeline
```

### Change Visualization
```python
# In data_loader.py, modify grid size:
fig, axes = plt.subplots(3, 5, figsize=(15, 9))  # Show 15 samples
```

## 🐛 Troubleshooting

### Common Issues

**Import Error: No module named 'sklearn'**
```bash
pip install scikit-learn
```

**Matplotlib display issues**
```bash
# For headless systems:
import matplotlib
matplotlib.use('Agg')
```

**File path errors**
- Ensure you're running scripts from the `src/` directory
- All paths are relative to `src/` folder

**Model loading fails**
- Run `train_models.py` first to generate model files
- Check that `results/` folder exists

## 📈 Performance Optimization

### Speed Up Training
```python
# Use fewer Random Forest trees for faster training
RandomForestClassifier(n_estimators=50, n_jobs=-1)

# Reduce Logistic Regression iterations if converging early
LogisticRegression(max_iter=500)
```

### Memory Optimization
- Models are automatically saved to disk
- Large visualizations use `bbox_inches='tight'` to reduce file size
- Joblib compression can be enabled: `joblib.dump(model, file, compress=3)`

## 🤝 Contributing

This is an educational project for F'Stival 2025. Feel free to:
- Fork and experiment with different models
- Add new visualizations
- Improve the demo script
- Suggest real-world applications

## 📚 Learning Resources

### Scikit-learn Documentation
- [User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Digits Dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [Logistic Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)

### Machine Learning Concepts
- [Confusion Matrix Explained](https://en.wikipedia.org/wiki/Confusion_matrix)
- [Train-Test Split Best Practices](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Model Evaluation Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🎓 Academic Context

**Event**: F'Stival 2025 at TCE  
**Category**: Open-source tool demonstration  
**Tool Showcased**: Scikit-learn  
**Audience**: College students and faculty  
**Duration**: 5-7 minute demo

## 👨‍💻 Author

**[Yaswanth V]**  
*TCE Student*  
📧 [vsyaswanth008@gmail.com]  
🐙 [GitHub Profile](https://github.com/yaswanth876)

---

## 🏆 Acknowledgments

- **Scikit-learn community** for the amazing open-source library
- **TCE F'Stival 2025** for the opportunity to showcase this project
- **Digits dataset creators** for providing clean, educational data
- **Python ecosystem** for making machine learning accessible

---

**⭐ If this project helped you learn about machine learning, please give it a star!**

**🎯 Ready to run your demo? Execute `python src/demo.py` and amaze your audience!**