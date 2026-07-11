<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:c0392b,50:e67e22,100:2c3e50&height=180&section=header&text=Diabetes%20Risk%20Detector&fontSize=36&fontColor=ffffff&animation=twinkling&fontAlignY=38&desc=🩺%20Beginner-Friendly%20ML%20Project%20(Built%20From%20Scratch)&descAlignY=62&descSize=15" width="100%"/>

![Python](https://img.shields.io/badge/Python-3.7+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Level](https://img.shields.io/badge/Level-Beginner-e67e22?style=for-the-badge)
![No Dependencies](https://img.shields.io/badge/Dependencies-None-brightgreen?style=for-the-badge)

</div>

## 🩺 What It Does

Predicts diabetes risk from basic health measurements using **Logistic Regression written completely from scratch** — no numpy, no pandas, no scikit-learn. Everything, including the training data, lives in **one single file**, so there's nothing extra to download or install.

Inspired by patterns from the well-known Pima Indians Diabetes dataset (a small sample is embedded directly in the script for training).

## 📊 Features Used

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-hour serum insulin |
| BMI | Body Mass Index |
| DiabetesPedigreeFunction | Genetic risk score |
| Age | Age in years |

## ▶️ How to Run

**1. Quick demo (train + see example predictions):**
```bash
python diabetes_detector.py --demo
```

**2. Just train and check accuracy:**
```bash
python diabetes_detector.py --train
```

**3. Predict risk for your own patient data:**
```bash
python diabetes_detector.py --predict --glucose 148 --bmi 33.6 --age 50 \
    --pregnancies 6 --bp 72 --insulin 0 --skin 35 --pedigree 0.627
```

## 📊 Example Output

```
🩺  DIABETES RISK ASSESSMENT REPORT
=======================================================
Glucose                     : 148
BMI                         : 33.6
Age                         : 50
-------------------------------------------------------
Predicted probability       : 91.7%
Risk category                : 🔴 High Risk
=======================================================
⚠️  This is an educational demo, NOT a medical diagnosis.
```

## 🧠 How the Model Works

1. **Feature scaling** — each value is normalized to a 0–1 range so training is stable
2. **Logistic regression** — predicts a probability using a weighted sum passed through a sigmoid function
3. **Gradient descent** — the model adjusts its weights over 2000 training rounds (epochs) to minimize prediction error
4. **Risk category** — the final probability is converted into Low / Medium / High risk

## 🚀 Ideas to Extend This Project

- [ ] Add more training data for better accuracy
- [ ] Add a Flask/Streamlit web form for entering patient data
- [ ] Compare against scikit-learn's LogisticRegression for accuracy check
- [ ] Add cross-validation instead of a single train/test split
- [ ] Visualize feature importance (which factors matter most)

## ⚠️ Disclaimer

This project is for **educational purposes only**. It is not a certified medical tool and should never be used for real diagnosis. Always consult a qualified doctor for health concerns.

## 👩‍🔬 Author

**Sara Naseem** — B.Tech Biotechnology

<div align="center">
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c3e50,50:e67e22,100:c0392b&height=100&section=footer"/>
</div>
