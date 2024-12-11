import pandas as pd
import re


def load_dataset(filepath):
    return pd.read_csv(filepath)


def explore_data(df, text_col, label_col):
    return {
        "shape": df.shape,
        "labels": df[label_col].value_counts().to_dict(),
        "avg_length": df[text_col].str.len().mean(),
        "sample": df.head(3).to_dict()
    }
