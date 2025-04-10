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


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def preprocess_dataset(df, text_col):
    df = df.copy()
    df[text_col] = df[text_col].apply(clean_text)
    df = df[df[text_col].str.len() > 0]
    return df.reset_index(drop=True)
