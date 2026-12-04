# Develop a linear regression model to predict house price based on features such as the
# number of rooms, location, size and other relevant factors. Collect a suitable dataset from
# Kaggle, preprocess it, and train the model to make accurate predictions.


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load Dataset
df = pd.read_csv("train.csv")

print("Dataset Loaded Successfully!")
print(df.head())

# 2. Select Important Features
features = [
    "BedroomAbvGr",    
    "GrLivArea",      
    "FullBath",        
    "HalfBath",      
    "TotRmsAbvGrd",    
    "OverallQual",    
    "YearBuilt",       
    "LotArea",         
    "Neighborhood",  
    "GarageCars",     
    "TotalBsmtSF"     
]

X = df[features]
y = np.log1p(df["SalePrice"])

# 3. Identify Numeric and Categorical Columns
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns

# 4. Preprocess Numeric Data
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# 5. Preprocess Categorical Data
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Missing"
    )),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 6. Combine Preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 7. Create Linear Regression Pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# 8. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 9. Train Model
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# 10. Make Predictions
predictions_log = model.predict(X_test)

# Convert log predictions back to house prices
y_actual = np.expm1(y_test)
y_predicted = np.maximum(0, np.expm1(predictions_log))

# 11. Evaluate Model
mae = mean_absolute_error(y_actual, y_predicted)

rmse = np.sqrt(
    mean_squared_error(y_actual, y_predicted)
)

r2 = r2_score(y_actual, y_predicted)

print("\nMODEL PERFORMANCE")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# 12. Actual vs Predicted Plot
plt.figure(figsize=(8, 5))

plt.scatter(y_actual, y_predicted, alpha=0.6)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")

plt.tight_layout()
plt.show()

# 13. Residual Plot
residuals = y_actual - y_predicted

plt.figure(figsize=(8, 5))

plt.scatter(y_predicted, residuals, alpha=0.6)
plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Prices")
plt.ylabel("Prediction Errors")
plt.title("Residual Analysis")

plt.tight_layout()
plt.show()

# 14. Save Trained Model
joblib.dump(model, "house_price_model.pkl")

print("\nModel Saved Successfully!")

# 15. Predict Price for a New House
new_house = pd.DataFrame([{
    "GrLivArea": 1800,
    "BedroomAbvGr": 3,
    "FullBath": 2,
    "HalfBath": 1,
    "TotRmsAbvGrd": 7,
    "OverallQual": 7,
    "YearBuilt": 2005,
    "LotArea": 8500,
    "Neighborhood": "CollgCr",
    "GarageCars": 2,
    "TotalBsmtSF": 900
}])

predicted_price = np.expm1(model.predict(new_house)[0])

print("\nPREDICTED HOUSE PRICE")
print("$", round(predicted_price, 2))
