import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from model import train_churn_model, predict_single_customer

st.set_page_config(page_title="Churn App", layout="wide")

st.title("Customer Churn Prediction SaaS Demo")
st.write("Upload a customer dataset to begin.")

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.success("File uploaded successfully")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")

    if "Churn" in df.columns:
        if st.button("Train Model"):
            with st.spinner("Training model..."):
                model, metrics = train_churn_model(df)

                st.session_state["model"] = model
                st.session_state["metrics"] = metrics
                st.session_state["trained"] = True
        if st.session_state.get("trained", False):

            metrics = st.session_state["metrics"]

            st.success("Model trained successfully")

            c1, c2 = st.columns(2)
            c3, c4 = st.columns(2)

            c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
            c2.metric("Precision", f"{metrics['precision']:.2%}")
            c3.metric("Recall", f"{metrics['recall']:.2%}")
            c4.metric("F1 Score", f"{metrics['f1']:.2%}")

            st.success("Model trained successfully")

            c1, c2 = st.columns(2)
            c3, c4 = st.columns(2)

            c1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
            c2.metric("Precision", f"{metrics['precision']:.2%}")
            c3.metric("Recall", f"{metrics['recall']:.2%}")
            c4.metric("F1 Score", f"{metrics['f1']:.2%}")

            st.subheader("Confusion Matrix")

            fig, ax = plt.subplots(figsize=(7,5))
            fig.patch.set_facecolor("#0E1117")
            ax.set_facecolor("#0E1117")

            sns.heatmap(
                metrics["cm"],
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                ax=ax,
                annot_kws={"size":16}
            )

            ax.set_xlabel("Predicted", color="white")
            ax.set_ylabel("Actual", color="white")
            ax.tick_params(colors="white")

            st.pyplot(fig)
            st.subheader("Top Features Driving Churn")

            fi = pd.DataFrame({
                "Feature": metrics["features"],
                "Importance": metrics["importance"]
            })

            fi = fi.sort_values("Importance", ascending=False).head(10)

            fig, ax = plt.subplots(figsize=(10,5))
            fig.patch.set_facecolor("#0E1117")
            ax.set_facecolor("#0E1117")

            ax.barh(fi["Feature"], fi["Importance"])
            ax.invert_yaxis()

            ax.set_xlabel("Importance", color="white")
            ax.tick_params(colors="white")

            for spine in ax.spines.values():
                spine.set_color("white")

            st.pyplot(fig)
            st.divider()
            st.header("Single Customer Churn Predictor")

            if "model" in st.session_state:

                col1, col2 = st.columns(2)

                with col1:
                    tenure = st.slider("Tenure (months)", 0, 72, 12)
                    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
                    total = st.number_input("Total Charges", 0.0, 10000.0, 500.0)
                    contract = st.selectbox(
                        "Contract",
                        ["Month-to-month", "One year", "Two year"]
                    )

                with col2:
                    internet = st.selectbox(
                        "Internet Service",
                        ["DSL", "Fiber optic", "No"]
                    )

                    payment = st.selectbox(
                        "Payment Method",
                        [
                            "Electronic check",
                            "Mailed check",
                            "Bank transfer (automatic)",
                            "Credit card (automatic)"
                        ]
                    )

                    online_sec = st.selectbox("Online Security", ["Yes", "No"])
                    tech = st.selectbox("Tech Support", ["Yes", "No"])

                if st.button("Predict Customer Churn"):

                    prob = predict_single_customer(
                        st.session_state["model"],
                        tenure,
                        monthly,
                        total,
                        contract,
                        internet,
                        payment,
                        online_sec,
                        tech
                    )

                    risk = int(prob * 100)

                    if risk >= 70:
                        st.error(f"🔴 High Churn Risk: {risk}%")

                    elif risk >= 40:
                        st.warning(f"🟡 Moderate Churn Risk: {risk}%")

                    else:
                        st.success(f"🟢 Low Churn Risk: {risk}%")

            else:
                st.info("Train the model first to enable prediction.")
    else:
        st.error("Dataset must contain a column named Churn")