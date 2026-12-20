import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Membaca dataset
df = pd.read_csv(
    "PRDECT-ID Dataset.csv",
    sep=None,
    engine="python"
)

# 2. Mengambil kolom ulasan dan sentimen
df = df[["Customer Review", "Sentiment"]].dropna()
df = df.drop_duplicates()

df["Customer Review"] = df["Customer Review"].astype(str)
df["Sentiment"] = df["Sentiment"].astype(str).str.strip()

# 3. Memisahkan data dan label
X = df["Customer Review"]
y = df["Sentiment"]

# 4. Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Menyiapkan Cross Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 6. Menyiapkan tiga algoritma dan parameter
models = {
    "Naive Bayes": {
        "classifier": MultinomialNB(),
        "params": {
            "classifier__alpha": [0.1, 0.5, 1.0]
        }
    },

    "Logistic Regression": {
        "classifier": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),
        "params": {
            "classifier__C": [0.1, 1, 10]
        }
    },

    "LinearSVC": {
        "classifier": LinearSVC(
            random_state=42
        ),
        "params": {
            "classifier__C": [0.1, 1, 10]
        }
    }
}

hasil = []
best_model = None
best_name = ""
best_f1 = -1

# 7. Training, tuning, dan evaluasi
for name, config in models.items():

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=5000
        )),
        ("classifier", config["classifier"])
    ])

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=config["params"],
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    model = grid.best_estimator_
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    hasil.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Macro": f1,
        "CV F1 Macro": grid.best_score_,
        "Best Parameters": str(grid.best_params_)
    })

    print("\n================================")
    print("MODEL:", name)
    print("PARAMETER TERBAIK:", grid.best_params_)
    print("CV F1 MACRO:", round(grid.best_score_ * 100, 2), "%")
    print("AKURASI:", round(accuracy * 100, 2), "%")
    print("PRECISION:", round(precision * 100, 2), "%")
    print("RECALL:", round(recall * 100, 2), "%")
    print("F1 MACRO:", round(f1 * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_name = name

# 8. Menyimpan hasil evaluasi
hasil_df = pd.DataFrame(hasil)
hasil_df.to_csv("hasil_evaluasi_model.csv", index=False)

# 9. Menyimpan model terbaik
joblib.dump(best_model, "model_sentimen_terbaik.pkl")

print("\n================================")
print("TRAINING SELESAI")
print("MODEL TERBAIK:", best_name)
print("F1 MACRO TERBAIK:", round(best_f1 * 100, 2), "%")
print("Model disimpan sebagai model_sentimen_terbaik.pkl")
print("Hasil evaluasi disimpan sebagai hasil_evaluasi_model.csv")
