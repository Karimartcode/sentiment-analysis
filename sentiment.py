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


from sklearn.feature_extraction.text import TfidfVectorizer

def vectorize(train_texts, test_texts, max_features=5000):
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return X_train, X_test, vectorizer


from sklearn.model_selection import train_test_split

def split_data(df, text_col, label_col, test_size=0.2):
    X = df[text_col].values
    y = df[label_col].values
    return train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)


from sklearn.naive_bayes import MultinomialNB

def train_naive_bayes(X_train, y_train):
    model = MultinomialNB()
    model.fit(X_train, y_train)
    return model


from sklearn.linear_model import LogisticRegression

def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate(y_true, y_pred, average='binary'):
    pos_label = None
    if average == 'binary':
        labels = list(set(y_true))
        if len(labels) == 2:
            pos_label = labels[0]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average='weighted', zero_division=0),
        "recall": recall_score(y_true, y_pred, average='weighted', zero_division=0),
        "f1": f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }


from sklearn.metrics import confusion_matrix as sk_confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_confusion_matrix(y_true, y_pred, labels=None, filename="confusion_matrix.png"):
    cm = sk_confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    if labels:
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45)
        ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i][j]), ha='center', va='center')
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


import pickle

def save_model(model, vectorizer, filepath):
    with open(filepath, 'wb') as f:
        pickle.dump({"model": model, "vectorizer": vectorizer}, f)


def load_model(filepath):
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data["model"], data["vectorizer"]


def predict_text(text, model, vectorizer):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    return model.predict(vec)[0]
