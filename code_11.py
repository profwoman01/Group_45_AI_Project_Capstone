import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report, confusion_matrix

df = pd.read_csv("bilingual_intent_dataset.csv")
print("Loaded shape:", df.shape)
print(df.head(3))

# Check available packages
for pkg in ["torch", "transformers", "datasets", "sklearn"]:
    try:
        __import__(pkg)
        print(f"{pkg}: available")
    except ImportError:
        print(f"{pkg}: NOT available")