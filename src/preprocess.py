import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler


def handle_missing_values(df):
    df = df.fillna(df.median(numeric_only=True))
    return df


def remove_outliers(df):
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1
    df = df[~((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))).any(axis=1)]
    return df


def preprocess_data(file_path):
    df = pd.read_csv(file_path)

    df = handle_missing_values(df)
    df = remove_outliers(df)

    X = df[["R&D Spend", "Administration", "Marketing Spend"]]
    y = df["Profit"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler, "models/scaler.pkl")

    return X_scaled, y
