# ==========================================================
# IMPORT LIBRARIES
# ==========================================================

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib

# ==========================================================
# LOAD DATASET
# ==========================================================

df = pd.read_csv("Student_performance_data.csv")

print("First Five Rows")
print(df.head())

# ==========================================================
# BASIC INFORMATION
# ==========================================================

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nUnique Values")
print(df.nunique())

print("\nDescriptive Statistics")
print(df.describe())

# ==========================================================
# CHECK MISSING VALUES
# ==========================================================

print("\nMissing Values")
print(df.isnull().sum())

# ==========================================================
# PAIRPLOT
# ==========================================================

sns.pairplot(
    df,
    vars=["Age", "StudyTimeWeekly", "Absences", "GPA"]
)

plt.show()

# ==========================================================
# CORRELATION MATRIX
# ==========================================================

plt.figure(figsize=(14,10))

correlation_matrix = df.corr(numeric_only=True)

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Matrix")

plt.show()

# ==========================================================
# HIGHLY CORRELATED FEATURES
# ==========================================================

def find_highly_correlated_columns(data, threshold=0.80):

    corr_matrix = data.corr().abs()

    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    columns = [
        column
        for column in upper.columns
        if any(upper[column] > threshold)
    ]

    return columns


df_corr = df.drop(columns=["StudentID"], errors="ignore")

high_corr = find_highly_correlated_columns(df_corr)

if high_corr:

    print("\nHighly Correlated Columns")

    print(high_corr)

else:

    print("\nNo Highly Correlated Features Found")

# ==========================================================
# DROP UNNECESSARY COLUMNS
# ==========================================================

df.drop(
    columns=["StudentID", "GradeClass","ParentOccupation","Gender","Ethnicity"],
    inplace=True,
    errors="ignore"
)

print("\nRemaining Columns")

print(df.columns)

# ==========================================================
# FEATURE / TARGET SPLIT
# ==========================================================

X = df.drop("GPA", axis=1)

y = df["GPA"]

# ==========================================================
# TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.20,
    random_state=42

)

# ==========================================================
# FEATURE SCALING
# ==========================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ==========================================================
# HYPERPARAMETER TUNING
# ==========================================================

parameters = {

    "n_neighbors":[3,5,7,9,11,13],

    "weights":["uniform","distance"],

    "metric":["euclidean","manhattan"]

}

grid = GridSearchCV(

    estimator=KNeighborsRegressor(),

    param_grid=parameters,

    cv=5,

    scoring="r2",

    n_jobs=-1

)

grid.fit(X_train, y_train)

print("\nBest Parameters")

print(grid.best_params_)

print("\nBest Cross Validation Score")

print(grid.best_score_)

# ==========================================================
# BEST MODEL
# ==========================================================

model = grid.best_estimator_

# ==========================================================
# TRAIN MODEL
# ==========================================================

model.fit(X_train, y_train)

# ==========================================================
# PREDICTIONS
# ==========================================================

y_pred = model.predict(X_test)

# ==========================================================
# MODEL EVALUATION
# ==========================================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nModel Performance")

print(f"MAE  : {mae:.3f}")

print(f"MSE  : {mse:.3f}")

print(f"RMSE : {rmse:.3f}")

print(f"R²   : {r2:.3f}")

# ==========================================================
# CROSS VALIDATION
# ==========================================================

cv_scores = cross_val_score(

    model,

    X_train,

    y_train,

    cv=5,

    scoring="r2"

)

print("\nCross Validation Scores")

print(cv_scores)

print("\nAverage CV Score")

print(cv_scores.mean())

# ==========================================================
# ACTUAL VS PREDICTED
# ==========================================================

plt.figure(figsize=(7,7))

plt.scatter(y_test, y_pred)

plt.plot(

    [y_test.min(), y_test.max()],

    [y_test.min(), y_test.max()],

    color="red"

)

plt.xlabel("Actual GPA")

plt.ylabel("Predicted GPA")

plt.title("Actual vs Predicted")

plt.show()

# ==========================================================
# RESIDUAL PLOT
# ==========================================================

residuals = y_test - y_pred

plt.figure(figsize=(7,5))

plt.scatter(y_pred, residuals)

plt.axhline(y=0, color="red")

plt.xlabel("Predicted GPA")

plt.ylabel("Residual")

plt.title("Residual Plot")

plt.show()

# ==========================================================
# SAVE MODEL
# ==========================================================

joblib.dump(model, "knn_gpa_model.pkl")

joblib.dump(scaler, "scaler.pkl")

print("\nModel Saved Successfully")