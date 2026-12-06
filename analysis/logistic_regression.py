#imports and load data

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

REPO_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(REPO_ROOT / "src"))

from preprocess import prepare_data

RANDOM_STATE = 42

CSV_PATH = REPO_ROOT / "data" / "url_train_combined.csv"

texts, labels = prepare_data(str(CSV_PATH))

df = pd.DataFrame({
    "headline": texts,
    "label": labels
})

df = df[df["label"].isin(["FoxNews", "NBC"])]

# Remove empty headlines
df = df[df["headline"].str.strip() != ""]

# Normalize for duplicate detection
df["headline"] = df["headline"].str.lower().str.strip()

# Remove identical headlines with conflicting labels
conflicts = df.groupby("headline")["label"].transform("nunique")
df = df[conflicts == 1]

# Remove duplicate headlines
df = df.drop_duplicates(subset="headline")

df["target"] = df["label"].map({
    "FoxNews": 0,
    "NBC": 1
})

#split data

print("Dataset size:", len(df))
print(df["label"].value_counts())
print(df.head())

X_train, X_val, y_train, y_val = train_test_split(
    df["headline"],
    df["target"],
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=df["target"]
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

# tf-idf

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.5,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_val_tfidf = vectorizer.transform(X_val)

print("Training matrix:", X_train_tfidf.shape)
print("Validation matrix:", X_val_tfidf.shape)

#train 

model = LogisticRegression(
    C=10,
    penalty="l2",
    solver="liblinear",
    max_iter=1000,
    random_state=RANDOM_STATE
)

model.fit(X_train_tfidf, y_train)

#evaluate 
train_preds = model.predict(X_train_tfidf)
val_preds = model.predict(X_val_tfidf)

train_acc = accuracy_score(y_train, train_preds)
val_acc = accuracy_score(y_val, val_preds)

print("Training accuracy:", train_acc)
print("Validation accuracy:", val_acc)

print(classification_report(
    y_val,
    val_preds,
    target_names=["FoxNews", "NBC"]
))

#confusion matrix

ConfusionMatrixDisplay.from_predictions(
    y_val,
    val_preds,
    display_labels=["Fox News", "NBC News"],
    cmap="Blues"
)

plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()

plt.savefig(
    REPO_ROOT / "analysis" / "logistic_confusion.png",
    dpi=150
)

plt.show()

#experiment 1 - common words per outlet 

feature_names = vectorizer.get_feature_names_out()

coefficients = model.coef_[0]

coef_df = pd.DataFrame({

    "feature": feature_names,

    "coefficient": coefficients

})

custom_stop_words = set(ENGLISH_STOP_WORDS).union({

    "doesn", "didn", "isn", "wasn", "wouldn",

    "couldn", "shouldn", "hasn", "haven",

    "hes", "shes", "heres", "thats", "whats",

    "im", "ive", "youre", "theyre", "dont",

    "cant", "wont", "ve", "ll", "re",

    "sa", "se", "ch", "following"

})

def meaningful_feature(feature):

    words = feature.split()

    # Exclude features containing stop words

    if any(word in custom_stop_words for word in words):

        return False

    # Exclude short tokens and likely tokenization artifacts

    if any(len(word) < 3 for word in words):

        return False

    return True

filtered_coef_df = coef_df[

    coef_df["feature"].apply(meaningful_feature)

].copy()

filtered_coef_df = filtered_coef_df.sort_values("coefficient")

top_fox = filtered_coef_df.head(15)

top_nbc = filtered_coef_df.tail(15)

top_features = pd.concat([

    top_fox,

    top_nbc

])

colors = [
    "firebrick" if coef < 0 else "steelblue"
    for coef in top_features["coefficient"]
]

plt.figure(figsize=(10, 9))

plt.barh(
    top_features["feature"],
    top_features["coefficient"],
    color=colors
)

plt.axvline(0, color="black")

plt.xlabel("Logistic Regression Coefficient")
plt.title("Most Predictive Content Word Features of News Source")

plt.tight_layout()

plt.savefig(
    REPO_ROOT / "analysis" / "logistic_coefficients.png",
    dpi=150
)

plt.show()

#expirement 2 - bigram effectiveness

results = []

for ngrams in [(1, 1), (2, 2), (1, 2)]:

    vec = TfidfVectorizer(
        ngram_range=ngrams,
        min_df=3,
        max_df=0.5,
        sublinear_tf=True
    )

    train_features = vec.fit_transform(X_train)
    val_features = vec.transform(X_val)

    clf = LogisticRegression(
        C=1.0,
        solver="liblinear",
        max_iter=1000,
        random_state=42
    )

    clf.fit(train_features, y_train)

    preds = clf.predict(val_features)

    acc = accuracy_score(y_val, preds)

    results.append({
        "ngram_range": str(ngrams),
        "num_features": train_features.shape[1],
        "accuracy": acc
    })

results_df = pd.DataFrame(results)

print(results_df)

#experiment 3 - PCA 

from sklearn.decomposition import TruncatedSVD

dimensions = [2, 10, 25, 50, 100, 200]

svd_results = []

for k in dimensions:

    svd = TruncatedSVD(
        n_components=k,
        random_state=42
    )

    X_train_svd = svd.fit_transform(X_train_tfidf)
    X_val_svd = svd.transform(X_val_tfidf)

    clf = LogisticRegression(
        C=1.0,
        max_iter=1000
    )

    clf.fit(X_train_svd, y_train)

    preds = clf.predict(X_val_svd)

    acc = accuracy_score(y_val, preds)

    svd_results.append({
        "dimensions": k,
        "accuracy": acc,
        "variance_explained":
            svd.explained_variance_ratio_.sum()
    })

svd_df = pd.DataFrame(svd_results)

print(svd_df)

plt.figure(figsize=(8, 5))

plt.plot(
    svd_df["dimensions"],
    svd_df["accuracy"],
    marker="o",
    label="SVD + Logistic Regression"
)

plt.axhline(
    val_acc,
    linestyle="--",
    label="Full TF-IDF + Logistic Regression"
)

plt.xlabel("Number of SVD Components")
plt.ylabel("Validation Accuracy")
plt.title("Effect of Dimensionality Reduction on Classification")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    REPO_ROOT / "analysis" / "logistic_svd.png",
    dpi=150
)

plt.show()

#regularization and parameter tuning

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.5,
        sublinear_tf=True
    )),
    ("logistic", LogisticRegression(
        solver="liblinear",
        max_iter=1000,
        random_state=42
    ))
])

param_grid = {
    "logistic__C": [0.01, 0.1, 1, 10, 100]
}

search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    return_train_score=True
)

search.fit(X_train, y_train)

print("Best parameters:", search.best_params_)
print("Best CV accuracy:", search.best_score_)

print(
    "Validation accuracy:",
    search.score(X_val, y_val)
)

cv_results = pd.DataFrame(search.cv_results_)

c_values = cv_results["param_logistic__C"].astype(float)

plt.figure(figsize=(8, 5))

plt.semilogx(
    c_values,
    cv_results["mean_train_score"],
    marker="o",
    label="Training accuracy"
)

plt.semilogx(
    c_values,
    cv_results["mean_test_score"],
    marker="o",
    label="Cross-validation accuracy"
)

plt.xlabel("C (Inverse Regularization Strength)")
plt.ylabel("Accuracy")
plt.title("Effect of Logistic Regression Regularization")
plt.legend()
plt.tight_layout()

plt.savefig(
    REPO_ROOT / "analysis" / "logistic_c_tuning.png",
    dpi=150
)

plt.show()



