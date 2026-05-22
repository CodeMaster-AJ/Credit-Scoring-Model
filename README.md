# CodeAlpha Credit Scoring Model

## Project Overview

This is **Task 1: Credit Scoring Model** for the CodeAlpha Machine Learning Internship. The project builds a machine learning model that predicts whether a customer has **Good Credit Risk** or **Bad Credit Risk** based on their financial and personal details.

## Objective

To develop a simple, interpretable credit scoring model using the German Credit Dataset. The model helps financial institutions assess the risk level of loan applicants.

## Dataset

- **Source:** German Credit Data
- **Records:** 1000
- **Features:** Age, Sex, Job, Housing, Saving accounts, Checking account, Credit amount, Duration, Purpose

> **Note:** The original dataset does not contain a target column. A new target column named **Risk** was created using rule-based logic to label customers as Good Credit (1) or Bad Credit (0).

### Rule for creating Risk column:

```
If Credit amount <= median(Credit amount)
AND Duration <= median(Duration)
AND Checking account != "little"
Then Risk = 1 (Good Credit)
Else Risk = 0 (Bad Credit)
```

## Features

- Predicts credit risk from customer inputs
- Clean and beginner-friendly code
- Interactive web UI with Streamlit
- Model trained using Random Forest Classifier

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Workflow

1. Load dataset
2. Drop unnecessary columns
3. Handle missing values
4. Create target column using rule-based logic
5. Encode categorical variables
6. Split data into training and testing sets
7. Train RandomForestClassifier
8. Evaluate model performance
9. Save model and feature columns
10. Deploy with Streamlit UI

## Folder Structure

```
CodeAlpha_Credit_Scoring_Model/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── dataset/
│   └── german_credit_data.csv
├── models/
│   ├── credit_model.pkl
│   └── feature_columns.pkl
└── screenshots/
    └── output.png
```

## Installation

1. Clone or download the project.

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

### Step 1: Train the model

```bash
python train_model.py
```

This will:
- Load and preprocess the dataset
- Create the Risk target column
- Train a RandomForestClassifier
- Evaluate the model
- Save the trained model and feature columns to the `models/` folder

### Step 2: Run the Streamlit app

```bash
streamlit run app.py
```

This will open the web app in your browser where you can input customer details and get credit risk predictions.

## Model Evaluation Metrics

After training, the model prints the following metrics:

| Metric      | Description                             |
|-------------|-----------------------------------------|
| Accuracy    | Overall correctness of predictions      |
| Precision   | Accuracy of positive predictions        |
| Recall      | Ability to find all positive samples    |
| F1-Score    | Harmonic mean of precision and recall   |
| ROC-AUC     | Ability to distinguish between classes  |
| Confusion Matrix | Breakdown of correct/incorrect predictions |

## Screenshots

![Output](screenshots/output.png)

## LinkedIn Video Explanation Script

> Hi everyone! This is my first task for the CodeAlpha Machine Learning Internship — a Credit Scoring Model.  
> I used the German Credit Dataset which has 1000 records with features like Age, Job, Housing, and Credit Amount.  
> Since the dataset didn't have a target column, I created one using a simple rule: if the customer's credit amount and duration are below median and their checking account is not "little", they are labeled as Good Credit Risk.  
> I trained a Random Forest Classifier with 100 trees and achieved good evaluation scores.  
> Finally, I built a Streamlit web app where you can enter customer details and get instant predictions.  
> Thank you for watching!

## Conclusion

This Credit Scoring Model demonstrates a complete machine learning pipeline from data preprocessing to model deployment. The Random Forest Classifier provides reliable predictions, and the Streamlit UI makes it easy to use for real-time credit risk assessment. The project is simple, beginner-friendly, and suitable for the CodeAlpha internship submission.
