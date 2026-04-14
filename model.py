import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def train_churn_model(df):
    data = df.copy()

    if "customerID" in data.columns:
        data.drop("customerID", axis=1, inplace=True)

    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
        data["TotalCharges"] = data["TotalCharges"].fillna(data["TotalCharges"].median())

    for col in data.columns:
        if data[col].dtype == "object":
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))

    X = data.drop("Churn", axis=1)
    y = data["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        max_depth=8
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "cm": confusion_matrix(y_test, preds),
        "features": X.columns,
        "importance": model.feature_importances_
    }

    return model, metrics


def predict_single_customer(model, tenure, monthly, total, contract,
                            internet, payment, online_sec, tech):

    contract_map = {
        "Month-to-month": 0,
        "One year": 1,
        "Two year": 2
    }

    internet_map = {
        "DSL": 0,
        "Fiber optic": 1,
        "No": 2
    }

    payment_map = {
        "Electronic check": 2,
        "Mailed check": 3,
        "Bank transfer (automatic)": 0,
        "Credit card (automatic)": 1
    }

    yes_no = {"No": 0, "Yes": 1}

    row = {
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "Contract": contract_map[contract],
        "InternetService": internet_map[internet],
        "PaymentMethod": payment_map[payment],
        "OnlineSecurity": yes_no[online_sec],
        "TechSupport": yes_no[tech]
    }

    X = pd.DataFrame([row])

    # fill any missing training columns with 0
    for col in model.feature_names_in_:
        if col not in X.columns:
            X[col] = 0

    X = X[model.feature_names_in_]

    prob = model.predict_proba(X)[0][1]

    return prob