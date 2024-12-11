import pandas as pd
import re


def load_dataset(filepath):
    return pd.read_csv(filepath)
