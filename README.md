# 🏠 House Price Prediction using Machine Learning

## 📌 Problem Statement
Real estate price prediction is a key problem in data science. House prices depend on multiple factors like number of rooms, location, tax rate, crime rate, etc. The goal of this project is to build a machine learning model that can predict the median house price (MEDV) based on given features.

---

## 🎯 Objective
- Analyze housing dataset
- Handle missing values
- Perform feature scaling
- Train multiple regression models
- Compare model performance
- Select best model for prediction

---

## 📊 Dataset Overview
Important features used:
- RM → Average number of rooms
- LSTAT → Lower status population percentage
- CHAS → Charles River dummy variable
- TAX → Property tax rate
- MEDV → Target variable (House Price)

---

## ⚙️ Workflow

### 1. Data Exploration
- Loaded dataset using pandas
- Checked info, statistics, and categorical values
- Visualized data using histograms

### 2. Data Visualization
- Scatter plots for outlier detection
- Correlation matrix for feature importance
- Scatter matrix for feature relationships

### 3. Train-Test Split
- Standard train_test_split
- StratifiedShuffleSplit based on CHAS feature

### 4. Missing Value Handling
Used `SimpleImputer(strategy="median")` to fill missing values.

---

### 5. Feature Scaling & Pipeline
Created a pipeline:
- Missing value imputation
- Standard scaling

---

### 6. Models Used
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

---

## 📈 Model Performance

| Model | Mean RMSE | Std Deviation |
|------|-----------|--------------|
| Linear Regression | 5.01 | 1.06 |
| Decision Tree | 4.53 | 1.37 |
| Random Forest | ⭐ 3.30 | 0.74 |

---

## 🏆 Best Model
Random Forest Regressor performed best due to:
- Lowest error
- Better generalization
- Stable cross-validation results

---

## 🔁 Cross Validation
Performed 10-fold cross validation for better evaluation.

---

## 💾 Model Saving
Model saved using pickle:

```python
import pickle
pickle.dump(model, open("House_price_prediction.pkl", "wb"))
