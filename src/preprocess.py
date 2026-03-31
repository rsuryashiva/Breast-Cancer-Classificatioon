import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

def load_data(path):
    df = pd.read_csv(path)
    df = df.drop(columns=["id"])
    df["diagnosis"] = df["diagnosis"].map({"B": 0, "M": 1})
    return df

def split_data(df):
    X = df.drop(columns=["diagnosis"])
    y = df["diagnosis"]

    return train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE
    )