import joblib
import pandas as pd


model = joblib.load(
    "model/diabetes_model.pkl"
)

features = joblib.load(
    "model/features.pkl"
)


def yes_no(question):
    answer = input(f"{question} (yes/no): ").strip().lower()

    return 1 if answer == "yes" else 0


print("\n=== Diabetes Risk Predictor ===\n")

age = int(input("Age: "))

gender_input = input(
    "Gender (male/female): "
).strip().lower()

# LabelEncoder alphabetically maps female=0, male=1
gender = 1 if gender_input == "male" else 0


data = {
    "age": age,
    "gender": gender,
    "polyuria": yes_no("Frequent urination?"),
    "polydipsia": yes_no("Excessive thirst?"),
    "sudden_weight_loss": yes_no("Sudden weight loss?"),
    "weakness": yes_no("Weakness?"),
    "polyphagia": yes_no("Excessive hunger?"),
    "genital_thrush": yes_no("Genital thrush?"),
    "visual_blurring": yes_no("Visual blurring?"),
    "itching": yes_no("Itching?"),
    "irritability": yes_no("Irritability?"),
    "delayed_healing": yes_no("Delayed healing?"),
    "partial_paresis": yes_no("Partial paresis?"),
    "muscle_stiffness": yes_no("Muscle stiffness?"),
    "alopecia": yes_no("Alopecia?"),
    "obesity": yes_no("Obesity?")
}


patient = pd.DataFrame([data])

# Ensure correct feature order
patient = patient[features]


prediction = model.predict(patient)[0]

probability = model.predict_proba(patient)[0][1]


print("\n--- Prediction ---")

if prediction == 1:
    print("Higher predicted diabetes risk.")
else:
    print("Lower predicted diabetes risk.")

print(
    f"Model probability: {probability * 100:.2f}%"
)

print(
    "\nThis prediction is for educational purposes "
    "and is not a medical diagnosis."
)