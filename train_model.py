# ==============================
# IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# ==============================
# LOAD DATASET
# ==============================
df = pd.read_csv("data.csv")



if 'Order_ID' in df.columns:
    df = df.drop(['Order_ID'], axis=1)

# Fill numeric columns
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical columns
for col in df.select_dtypes(include=['object', 'string']).columns:
    df[col] = df[col].fillna(df[col].mode()[0])




for col in ['Distance_km', 'Delivery_Time_min']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    df = df[(df[col] >= Q1 - 1.5 * IQR) & (df[col] <= Q3 + 1.5 * IQR)]


df['Distance_per_min'] = df['Distance_km'] / (df['Preparation_Time_min'] + 1)
df['Exp_Distance'] = df['Courier_Experience_yrs'] * df['Distance_km']

# NEW FEATURES
df['Speed_factor'] = df['Distance_km'] / (df['Courier_Experience_yrs'] + 1)
df['Prep_Traffic'] = df['Preparation_Time_min'] * df['Distance_km']


X = df.drop('Delivery_Time_min', axis=1)
y = df['Delivery_Time_min']

# Encoding
X = pd.get_dummies(X, drop_first=True)

# Save features for UI
joblib.dump(X.columns, "model_features.pkl")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "scaler.pkl")



# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Random Forest (TUNED) ⭐
rf = RandomForestRegressor(
    n_estimators=500,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)

rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)


print("\n----- MODEL COMPARISON -----")

print("\nLinear Regression")
print("RMSE:", np.sqrt(mean_squared_error(y_test, lr_pred)))
print("R2:", r2_score(y_test, lr_pred))

print("\nRandom Forest (FINAL MODEL)")
print("RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))
print("R2:", r2_score(y_test, rf_pred))


joblib.dump(rf, "model.pkl")

print("\nFinal model saved (Random Forest)")