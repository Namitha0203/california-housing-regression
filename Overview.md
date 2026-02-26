## California Housing Price Prediction – Regression Models
### Project Overview
This project focuses on predicting California housing prices using multiple machine learning regression algorithms. The dataset used is the California Housing Dataset from Scikit‑Learn, which includes demographic, geographic, and housing-related features.

The main objectives are:

Preparing and scaling the dataset

Training multiple regression models

Evaluating each model using MAE, MSE, and R²

Comparing performance to identify the best and worst algorithms

### Dataset Description
The dataset contains 8 numerical input features:

MedInc – Median income

HouseAge – Average age of houses

AveRooms – Average number of rooms

AveBedrms – Average number of bedrooms

Population – Population of the area

AveOccup – Average occupancy

Latitude – Geographic coordinate

Longitude – Geographic coordinate

Target variable:

MedHouseValue – Median house price (in $100,000 units)

### Workflow Summary
1. Load the Dataset
python
from sklearn.datasets import fetch_california_housing
data = fetch_california_housing()

2. Create DataFrame
python
df = pd.DataFrame(data.data, columns=data.feature_names)
df['MedHouseValue'] = data.target

3. Train–Test Split
python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

4. Feature Scaling
python
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)

5. Models Implemented
Linear Regression

Decision Tree Regressor

Random Forest Regressor

Gradient Boosting Regressor

Support Vector Regressor (SVR)

6. Evaluation Metrics
MAE – Mean Absolute Error

MSE – Mean Squared Error

R² Score – Variance explained by the model

### 📊 Model Performance
Model	MAE	R² Score
Linear Regression	416.78	0.610
Decision Tree	416.78	0.610
SVR	614.04	0.379
Gradient Boosting	331.21	0.787
Random Forest	293.11	0.815
#### 🟢 Best Performing Model: Random Forest Regressor
Random Forest achieved the lowest MAE (293.11) and the highest R² score (0.815).
It performs best because it:

Captures complex, non‑linear relationships

Reduces overfitting using multiple decision trees

Handles large datasets effectively

Produces stable and accurate predictions

#### 🔴 Worst Performing Model: Support Vector Regressor (SVR)
SVR showed the highest MAE (614.04) and lowest R² score (0.379).
Its poor performance is due to:

Difficulty handling large datasets

Sensitivity to feature scaling and kernel choice

Need for extensive hyperparameter tuning

### Conclusion
This project demonstrates how different regression algorithms perform on the California Housing dataset.
Random Forest proved to be the most accurate and reliable model, while SVR performed the worst.
Gradient Boosting also performed strongly, while Linear Regression and Decision Tree provided moderate results.

The project highlights the importance of:

Proper preprocessing

Feature scaling

Choosing suitable models for non‑linear data

Evaluating performance using multiple metrics

### Technologies Used
Python

Scikit‑Learn

Pandas

NumPy

Matplotlib / Seaborn
