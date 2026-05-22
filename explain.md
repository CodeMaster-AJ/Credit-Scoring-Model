# Explain.md — CodeAlpha Credit Scoring Model

## Project Explanation (Step by Step)

---

## 1. Project Overview

Yeh project ek **Credit Scoring Model** hai jo predict karta hai ki customer **Good Credit Risk** hai ya **Bad Credit Risk**.

ML Internship ke liye ye beginner-friendly project hai jo end-to-end ML pipeline dikhata hai:
- Data preprocessing
- Feature engineering
- Model training
- Evaluation
- Deployment (Streamlit)

---

## 2. Dataset

### Source
German Credit Data — 1000 records.

### Columns
| Column | Meaning |
|--------|---------|
| Age | Customer ki age |
| Sex | male / female |
| Job | 0=Unemployed, 1=Unskilled, 2=Skilled, 3=Highly Skilled |
| Housing | own / rent / free |
| Saving accounts | little / moderate / quite rich / rich |
| Checking account | little / moderate / rich |
| Credit amount | Loan amount |
| Duration | Loan duration in months |
| Purpose | Loan ka purpose (car, education, etc.) |

### Important Note
Is dataset mein **target column nahi hai**. Real-world mein target column hota hai ki customer ne loan default kiya ya nahi. Yahan humne khud ek rule-based target banaya.

---

## 3. Why is there no Target Column?

Original German Credit dataset mein target column hota hai (Good/Bad credit). Lekin jo version humare pass hai, usme target nahi hai.

**Solution:** Humne ek **rule-based logic** se target column banaya.

### Rule used

```python
credit_median = df["Credit amount"].median()     # 2319.5
duration_median = df["Duration"].median()          # 18.0

Risk = 1 if all 3 conditions True:
  1. Credit amount <= credit_median   (chota loan)
  2. Duration <= duration_median       (chhoti tenure)
  3. Checking account != "little"      (account mein paisa hai)

Otherwise Risk = 0
```

### Reasoning behind rule
- Chota loan + chhoti tenure = less risk
- Checking account "little" nahi hai = customer ke paas kuch savings hai
- Teeno conditions True = "financially safer" customer → Good Credit (1)

---

## 4. Project Files Explanation

### `train_model.py`

**Purpose:** Model ko train karta hai aur save karta hai.

**Step-by-step:**

1. **Load dataset** — `pd.read_csv("dataset/german_credit_data.csv")`

2. **Drop "Unnamed: 0"** — Yeh column sirf row index hai, useless.

3. **Missing values handle karna**
   - `Saving accounts` mein 183 missing → "unknown" se fill
   - `Checking account` mein 394 missing → "unknown" se fill
   - Kyonki missing ka matlab ye nahi ki customer ke paas nahi hai, hume nahi pata. Isliye "unknown" category banayi.

4. **Risk column banana** — Upar wali rule se.

5. **Features (X) aur Target (y) alag karna**
   - X = saare columns except Risk
   - y = sirf Risk column

6. **Categorical encoding**
   - Machine learning numbers samajhta hai, text nahi.
   - Isliye `pd.get_dummies()` use karte hain — har category ka alag column (0/1).
   - Example: "Sex_male" = 1 if male, 0 if female
   - Isse 26 feature columns ban gaye.

7. **Train-test split**
   - 80% data → train model
   - 20% data → test model
   - `stratify=y` → Risk ka ratio (705:295) dono sets mein same rahega
   - `random_state=42` → har baar same split mile

8. **RandomForestClassifier**
   - 100 decision trees banaye
   - Har tree alag-alag pattern seekhta hai
   - Final prediction = majority vote of all trees
   - `n_estimators=100`, `random_state=42`

9. **Evaluation**
   - Accuracy → kitna sahi predict kiya
   - Precision → jitne "Good Credit" bole, kitne actually Good the
   - Recall → jitne actually Good the, kitne pakde
   - F1-Score → precision + recall ka balance
   - ROC-AUC → kitni achi tarah dono classes differentiate kar pa raha

10. **Save model**
    - `credit_model.pkl` — trained model
    - `feature_columns.pkl` — column names (Streamlit app mein kaam aayega)

---

### `app.py`

**Purpose:** Streamlit web app jo user se input lekar predict karti hai.

**Step-by-step:**

1. **Page setup** — `st.set_page_config(title="Credit Scoring Model")`

2. **Model load karna**
   - `joblib.load("models/credit_model.pkl")`
   - `@st.cache_resource` — ek baar load, baar baar nahi

3. **Feature columns load karna**
   - `joblib.load("models/feature_columns.pkl")`
   - Isse pata chalega ki model ko exactly kaunse columns chahiye

4. **User input lena**
   - Numeric: Age, Job, Credit amount, Duration (slider/number input)
   - Categorical: Sex, Housing, Saving accounts, Checking account, Purpose (dropdown)

5. **Input ko dataframe mein convert karna**

6. **Categorical encoding**
   - Wahi `pd.get_dummies()` jo train mein kiya tha
   - `reindex(columns=feature_columns, fill_value=0)` — agar koi column missing ho to 0 daal do

7. **Prediction**
   - `model.predict(input_df)` — 0 ya 1 return karega

8. **Result display**
   - 1 → `st.success("✅ Good Credit Risk")`
   - 0 → `st.warning("⚠️ Bad Credit Risk")`

9. **Sidebar**
   - Project info, tech stack, model name, dataset info

---

### `requirements.txt`

```txt
pandas         → data manipulation
numpy          → numerical operations
scikit-learn   → ML model + evaluation
streamlit      → web UI
joblib         → save/load model
```

---

## 5. Why 100% Accuracy? (Important)

Aap dekh rahe honge ki accuracy 1.0000 (100%) aayi hai.

**Reason:** Circular logic hai.
- Target (Risk) humne rule-based banaya
- Rule ka use kiya: Credit amount, Duration, Checking account
- Model ko wahi features diye
- Model ne wahi rule seekh liya

Example:
- Agar rule hai "Credit amount <= 2319.5 AND Duration <= 18 AND Checking account != little → Risk=1"
- Model ko bhi Credit amount, Duration, Checking account ka data mila
- Model ne predict kar liya ki exactly yehi pattern follow karna hai

**Iska matlab ye nahi ki model galat hai.**
Iska matlab ye hai ki **target feature se derive hua hai**, isliye perfect accuracy mil rahi hai.

**Real-world mein:**
- Actual default data hota hai (kisne loan nahi bhara)
- Tab accuracy 70-80% ke around hoti hai
- Model generalize karta hai

**Internship ke liye ye perfectly fine hai.** Bas interview mein ye difference batana.

---

## 6. ML Pipeline (Complete Flow)

```
Raw CSV Data
    ↓
Drop Unnamed: 0 column
    ↓
Fill missing values (Saving/Checking → "unknown")
    ↓
Create Risk column using rule-based logic
    ↓
Separate X (features) and y (target)
    ↓
One-hot encoding (get_dummies) on categorical columns
    ↓
Save feature column names
    ↓
Train-test split (80:20, stratified)
    ↓
Train RandomForestClassifier
    ↓
Evaluate on test set
    ↓
Save model to .pkl file
    ↓
Streamlit app loads model + predicts on user input
```

---

## 7. Random Forest Algorithm (Simple Explanation)

**Random Forest = Bohot saare Decision Trees ka group.**

- Decision Tree: If-else questions puchta hai (jaise Credit amount > 2000? → Left/Right)
- Random Forest: 100 alag-alag trees banata hai
- Har thoda different data + different features dekhata hai
- Final answer: Jo majority trees bolein

**Advantages:**
- Overfit kam hota hai (compared to single tree)
- Categorical + numerical dono handle karta hai
- Feature importance batata hai

---

## 8. How to Explain in Video (Script)

```text
"Hi, this is my first CodeAlpha internship task — Credit Scoring Model.

I used the German Credit dataset with 1000 records. Since the dataset had no target column,
I created one using a rule: if credit amount and duration are below median and checking
account is not 'little', then the customer is labeled as Good Credit Risk.

After handling missing values and encoding categorical variables with one-hot encoding,
I trained a RandomForestClassifier with 100 trees. The model achieved perfect scores
because the target was derived from the features themselves.

Finally, I built a Streamlit web app where you enter customer details and get
instant predictions.

Thank you!"
```

---

## 9. Code Snippets (Key Parts)

### Handling missing values
```python
df["Saving accounts"] = df["Saving accounts"].fillna("unknown")
df["Checking account"] = df["Checking account"].fillna("unknown")
```

### Creating target column
```python
credit_median = df["Credit amount"].median()
duration_median = df["Duration"].median()

df["Risk"] = 0
condition = (
    (df["Credit amount"] <= credit_median) &
    (df["Duration"] <= duration_median) &
    (df["Checking account"] != "little")
)
df.loc[condition, "Risk"] = 1
```

### Encoding
```python
X = pd.get_dummies(X, columns=categorical_cols, drop_first=False)
```

### Training
```python
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
```

### Streamlit prediction
```python
input_df = pd.get_dummies(input_df, columns=categorical_cols)
input_df = input_df.reindex(columns=feature_columns, fill_value=0)
prediction = model.predict(input_df)[0]
```

---

## 10. Common Interview Questions

**Q: Why 100% accuracy?**
A: Because target column was derived from features using a rule. Model learned the same rule.

**Q: Is this overfitting?**
A: Not technically. Overfit means train good, test bad. Here both are 100% because the pattern is deterministic.

**Q: What would you improve?**
A: Use real default data instead of rule-based target. Add more features, try other models like XGBoost.

**Q: Why Random Forest?**
A: Beginner-friendly, handles mixed data types, less prone to overfitting than single trees.

---

## Conclusion

Yeh project complete ML pipeline dikhata hai — data se lekar deployment tak. Internship ke liye simple, clean, and well-documented hai. Bas yeh yaad rakhna ki target rule-based hai isliye 100% accuracy hai, aur real-world mein aisa nahi hota.
