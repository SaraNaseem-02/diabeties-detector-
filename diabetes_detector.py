"""
Diabetes Risk Detector
-----------------------
A beginner-friendly machine learning project that predicts diabetes risk
from basic health measurements (glucose, BMI, age, etc.) using Logistic
Regression written FROM SCRATCH — no numpy, no pandas, no scikit-learn.

Everything (training data + model) lives in this ONE file, so there is
nothing extra to download — just run the script.

Based on patterns from the well-known Pima Indians Diabetes dataset
(a small representative sample is embedded below for training).

Usage:
    python diabetes_detector.py --train
        -> trains the model and shows accuracy on the sample data

    python diabetes_detector.py --predict --glucose 148 --bmi 33.6 --age 50 \
        --pregnancies 6 --bp 72 --insulin 0 --skin 35 --pedigree 0.627
        -> predicts diabetes risk for a patient

    python diabetes_detector.py --demo
        -> runs training + a few example predictions automatically
"""

import argparse
import math
import random

# ---------------------------------------------------------------------------
# 1. Embedded training data
#    Each row: [Pregnancies, Glucose, BloodPressure, SkinThickness,
#               Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome]
#    Outcome: 1 = diabetic, 0 = not diabetic
#    (A small representative sample inspired by the Pima Indians dataset)
# ---------------------------------------------------------------------------
TRAINING_DATA = [
    [6, 148, 72, 35, 0, 33.6, 0.627, 50, 1],
    [1, 85, 66, 29, 0, 26.6, 0.351, 31, 0],
    [8, 183, 64, 0, 0, 23.3, 0.672, 32, 1],
    [1, 89, 66, 23, 94, 28.1, 0.167, 21, 0],
    [0, 137, 40, 35, 168, 43.1, 2.288, 33, 1],
    [5, 116, 74, 0, 0, 25.6, 0.201, 30, 0],
    [3, 78, 50, 32, 88, 31.0, 0.248, 26, 1],
    [10, 115, 0, 0, 0, 35.3, 0.134, 29, 0],
    [2, 197, 70, 45, 543, 30.5, 0.158, 53, 1],
    [8, 125, 96, 0, 0, 0.0, 0.232, 54, 1],
    [4, 110, 92, 0, 0, 37.6, 0.191, 30, 0],
    [10, 168, 74, 0, 0, 38.0, 0.537, 34, 1],
    [10, 139, 80, 0, 0, 27.1, 1.441, 57, 0],
    [1, 189, 60, 23, 846, 30.1, 0.398, 59, 1],
    [5, 166, 72, 19, 175, 25.8, 0.587, 51, 1],
    [7, 100, 0, 0, 0, 30.0, 0.484, 32, 1],
    [0, 118, 84, 47, 230, 45.8, 0.551, 31, 1],
    [7, 107, 74, 0, 0, 29.6, 0.254, 31, 1],
    [1, 103, 30, 38, 83, 43.3, 0.183, 33, 0],
    [1, 115, 70, 30, 96, 34.6, 0.529, 32, 1],
    [3, 126, 88, 41, 235, 39.3, 0.704, 27, 0],
    [8, 99, 84, 0, 0, 35.4, 0.388, 50, 0],
    [7, 196, 90, 0, 0, 39.8, 0.451, 41, 1],
    [9, 119, 80, 35, 0, 29.0, 0.263, 29, 1],
    [11, 143, 94, 33, 146, 36.6, 0.254, 51, 1],
    [10, 125, 70, 26, 115, 31.1, 0.205, 41, 1],
    [7, 147, 76, 0, 0, 39.4, 0.257, 43, 1],
    [1, 97, 66, 15, 140, 23.2, 0.487, 22, 0],
    [13, 145, 82, 19, 110, 22.2, 0.245, 57, 0],
    [5, 117, 92, 0, 0, 34.1, 0.337, 38, 0],
    [5, 109, 75, 26, 0, 36.0, 0.546, 60, 0],
    [3, 158, 76, 36, 245, 31.6, 0.851, 28, 1],
    [3, 88, 58, 11, 54, 24.8, 0.267, 22, 0],
    [6, 92, 92, 0, 0, 19.9, 0.188, 28, 0],
    [10, 122, 78, 31, 0, 27.6, 0.512, 45, 0],
    [4, 103, 60, 33, 192, 24.0, 0.966, 33, 0],
    [11, 138, 76, 0, 0, 33.2, 0.420, 35, 0],
    [9, 102, 76, 37, 0, 32.9, 0.665, 46, 1],
    [2, 90, 68, 42, 0, 38.2, 0.503, 27, 1],
    [4, 111, 72, 47, 207, 37.1, 1.390, 56, 1],
]

FEATURE_NAMES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]


# ---------------------------------------------------------------------------
# 2. Feature scaling (normalization) — helps gradient descent converge
# ---------------------------------------------------------------------------
def compute_scaling_params(data):
    """Finds min and max for each feature column, used to scale values to 0-1."""
    n_features = len(data[0]) - 1  # exclude the Outcome column
    mins, maxs = [], []
    for i in range(n_features):
        column = [row[i] for row in data]
        mins.append(min(column))
        maxs.append(max(column))
    return mins, maxs


def scale_row(row, mins, maxs):
    """Scales a single row of raw feature values to the 0-1 range."""
    scaled = []
    for value, mn, mx in zip(row, mins, maxs):
        if mx - mn == 0:
            scaled.append(0.0)
        else:
            scaled.append((value - mn) / (mx - mn))
    return scaled


# ---------------------------------------------------------------------------
# 3. Logistic Regression from scratch
# ---------------------------------------------------------------------------
def sigmoid(z):
    """Squashes any number into a probability between 0 and 1."""
    z = max(min(z, 20), -20)  # clip to avoid math overflow
    return 1 / (1 + math.exp(-z))


def predict_probability(weights, bias, features):
    """Computes the model's predicted probability of diabetes for one patient."""
    z = bias + sum(w * x for w, x in zip(weights, features))
    return sigmoid(z)


def train_model(data, learning_rate=0.5, epochs=2000):
    """
    Trains a logistic regression model using gradient descent.
    Returns the learned weights, bias, and scaling parameters.
    """
    mins, maxs = compute_scaling_params(data)
    n_features = len(data[0]) - 1

    # Start with all weights and bias at zero
    weights = [0.0] * n_features
    bias = 0.0

    scaled_rows = [(scale_row(row[:-1], mins, maxs), row[-1]) for row in data]

    for epoch in range(epochs):
        weight_gradients = [0.0] * n_features
        bias_gradient = 0.0

        for features, label in scaled_rows:
            prediction = predict_probability(weights, bias, features)
            error = prediction - label

            for i in range(n_features):
                weight_gradients[i] += error * features[i]
            bias_gradient += error

        n = len(scaled_rows)
        for i in range(n_features):
            weights[i] -= learning_rate * (weight_gradients[i] / n)
        bias -= learning_rate * (bias_gradient / n)

    return weights, bias, mins, maxs


def evaluate_accuracy(data, weights, bias, mins, maxs):
    """Checks how many training examples the model classifies correctly."""
    correct = 0
    for row in data:
        features = scale_row(row[:-1], mins, maxs)
        prob = predict_probability(weights, bias, features)
        predicted_label = 1 if prob >= 0.5 else 0
        if predicted_label == row[-1]:
            correct += 1
    return round((correct / len(data)) * 100, 2)


# ---------------------------------------------------------------------------
# 4. Risk category + report
# ---------------------------------------------------------------------------
def risk_category(probability):
    """Converts a raw probability into an easy-to-read risk label."""
    if probability < 0.33:
        return "🟢 Low Risk"
    elif probability < 0.66:
        return "🟡 Medium Risk"
    else:
        return "🔴 High Risk"


def print_patient_report(patient, probability):
    print("=" * 55)
    print("🩺  DIABETES RISK ASSESSMENT REPORT")
    print("=" * 55)
    for name, value in zip(FEATURE_NAMES, patient):
        print(f"{name:<28}: {value}")
    print("-" * 55)
    print(f"Predicted probability       : {round(probability * 100, 2)}%")
    print(f"Risk category                : {risk_category(probability)}")
    print("=" * 55)
    print("⚠️  This is an educational demo, NOT a medical diagnosis.")
    print("    Always consult a certified doctor for real health concerns.")


# ---------------------------------------------------------------------------
# 5. Command-line interface
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="🩺 Diabetes Risk Detector - a beginner-friendly ML project (built from scratch)"
    )
    parser.add_argument("--train", action="store_true", help="Train the model and show accuracy")
    parser.add_argument("--demo", action="store_true", help="Train + run a few example predictions")
    parser.add_argument("--predict", action="store_true", help="Predict risk for a custom patient")

    parser.add_argument("--pregnancies", type=float, default=0)
    parser.add_argument("--glucose", type=float, default=100)
    parser.add_argument("--bp", type=float, default=70, help="Blood pressure")
    parser.add_argument("--skin", type=float, default=20, help="Skin thickness")
    parser.add_argument("--insulin", type=float, default=0)
    parser.add_argument("--bmi", type=float, default=25.0)
    parser.add_argument("--pedigree", type=float, default=0.3, help="Diabetes pedigree function")
    parser.add_argument("--age", type=float, default=30)

    args = parser.parse_args()

    random.seed(42)  # keeps results reproducible

    if not (args.train or args.demo or args.predict):
        parser.print_help()
        return

    weights, bias, mins, maxs = train_model(TRAINING_DATA)

    if args.train or args.demo:
        accuracy = evaluate_accuracy(TRAINING_DATA, weights, bias, mins, maxs)
        print(f"✅ Model trained. Training accuracy: {accuracy}% "
              f"(on {len(TRAINING_DATA)} sample records)")

    if args.demo:
        print("\n📋 Example predictions:\n")
        examples = [
            [6, 148, 72, 35, 0, 33.6, 0.627, 50],   # likely high risk
            [1, 85, 66, 29, 0, 26.6, 0.351, 31],    # likely low risk
            [2, 120, 74, 25, 60, 27.5, 0.4, 40],    # borderline case
        ]
        for patient in examples:
            features = scale_row(patient, mins, maxs)
            prob = predict_probability(weights, bias, features)
            print_patient_report(patient, prob)
            print()

    if args.predict:
        patient = [
            args.pregnancies, args.glucose, args.bp, args.skin,
            args.insulin, args.bmi, args.pedigree, args.age
        ]
        features = scale_row(patient, mins, maxs)
        prob = predict_probability(weights, bias, features)
        print()
        print_patient_report(patient, prob)


if __name__ == "__main__":
    main()
