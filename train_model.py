import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/diabetes_data_upload.csv")

print("Dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")


# ==========================================
# 2. CLEAN COLUMN NAMES
# ==========================================

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)


# ==========================================
# 3. CLEAN TEXT VALUES
# ==========================================

for column in df.select_dtypes(include="object").columns:
    df[column] = (
        df[column]
        .astype(str)
        .str.strip()
        .str.lower()
    )


# ==========================================
# 4. ENCODE TARGET
# ==========================================

df["class"] = df["class"].map({
    "positive": 1,
    "negative": 0
})


# ==========================================
# 5. ENCODE GENDER
# ==========================================

df["gender"] = df["gender"].map({
    "male": 1,
    "female": 0
})


# ==========================================
# 6. ENCODE YES / NO FEATURES
# ==========================================

yes_no_columns = [
    "polyuria",
    "polydipsia",
    "sudden_weight_loss",
    "weakness",
    "polyphagia",
    "genital_thrush",
    "visual_blurring",
    "itching",
    "irritability",
    "delayed_healing",
    "partial_paresis",
    "muscle_stiffness",
    "alopecia",
    "obesity"
]

for column in yes_no_columns:

    df[column] = df[column].map({
        "yes": 1,
        "no": 0
    })


# ==========================================
# 7. CHECK DATA
# ==========================================

print("\nTarget distribution:")
print(df["class"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())


if df.isnull().any().any():

    raise ValueError(
        "Encoding produced missing values. "
        "Check the dataset values."
    )


# ==========================================
# 8. FEATURES AND TARGET
# ==========================================

X = df.drop("class", axis=1)

y = df["class"]


print("\nFeatures used:")

for feature in X.columns:
    print(f"- {feature}")


# ==========================================
# 9. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 10. DEFINE MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}


best_model = None
best_model_name = None
best_accuracy = 0


# ==========================================
# 11. TRAIN AND COMPARE
# ==========================================

print("\n================================")
print("MODEL COMPARISON")
print("================================")


for name, model in models.items():

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print(f"\n{name}")
    print("-" * 30)

    print(
        f"Accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "Negative",
                "Positive"
            ],
            zero_division=0
        )
    )

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model = model
        best_model_name = name


# ==========================================
# 12. BEST MODEL
# ==========================================

print("\n================================")
print("BEST MODEL")
print("================================")

print(
    f"Model: {best_model_name}"
)

print(
    f"Accuracy: "
    f"{best_accuracy * 100:.2f}%"
)


# ==========================================
# 13. SAVE MODEL
# ==========================================

os.makedirs(
    "model",
    exist_ok=True
)


joblib.dump(
    best_model,
    "model/diabetes_model.pkl"
)


joblib.dump(
    list(X.columns),
    "model/features.pkl"
)


print("\nModel saved successfully!")