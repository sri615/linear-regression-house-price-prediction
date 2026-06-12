# House Price Prediction using Linear Regression

## Overview

This project demonstrates the implementation of a Linear Regression model using Scikit-learn to predict house prices. The Boston Housing Dataset is used to train and evaluate the model. The project covers the complete machine learning workflow, including data preprocessing, train-test splitting, model training, prediction, and performance evaluation using Root Mean Squared Error (RMSE).

## Objectives

* Understand the fundamentals of regression modeling.
* Split data into training and testing sets.
* Train a Linear Regression model using Scikit-learn.
* Predict house prices for unseen data.
* Evaluate model performance using RMSE.

## Dataset

**Dataset:** Boston Housing Dataset

### Features

* CRIM – Per capita crime rate by town
* ZN – Proportion of residential land zoned for large lots
* INDUS – Proportion of non-retail business acres per town
* CHAS – Charles River dummy variable
* NOX – Nitric oxide concentration
* RM – Average number of rooms per dwelling
* AGE – Proportion of owner-occupied units built before 1940
* DIS – Weighted distances to employment centers
* RAD – Accessibility to radial highways
* TAX – Property tax rate
* PTRATIO – Pupil-teacher ratio by town
* B – Proportion related to the Black population
* LSTAT – Percentage of lower status population

### Target Variable

* MEDV – Median value of owner-occupied homes

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Google Colab

## Project Workflow

1. Load the dataset.
2. Separate features and target variable.
3. Split the dataset into training and testing sets.
4. Train a Linear Regression model.
5. Predict house prices on the test dataset.
6. Evaluate model performance using RMSE.
7. Generate a prediction report.

## Model Training

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
```

## Prediction

```python
y_pred = model.predict(X_test)
```

## Evaluation

```python
from sklearn.metrics import mean_squared_error
import numpy as np

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)
```

## Sample Prediction Output

| Actual Price | Predicted Price |
| ------------ | --------------- |
| 23.6         | 28.99           |
| 32.4         | 36.03           |
| 13.6         | 14.82           |
| 22.8         | 25.03           |
| 16.1         | 18.77           |

## Results

The Linear Regression model successfully predicted house prices using the provided housing features. Model performance was evaluated using RMSE, which measures the average prediction error. Lower RMSE values indicate better model accuracy.

## Files Included

* `HousePrice_Prediction.ipynb` – Google Colab notebook
* `Predicted_Values_Report.csv` – Prediction results
* `linear_regression_model.pkl` – Saved trained model
* `README.md` – Project documentation

## Learning Outcomes

* Understanding of supervised machine learning.
* Knowledge of regression modeling techniques.
* Experience with Scikit-learn's Linear Regression algorithm.
* Ability to evaluate models using RMSE.
* Practical implementation of a complete machine learning workflow.

