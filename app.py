import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train_model import train_and_save

DATA_PATH = Path("student_performance.csv")
MODEL_PATH = Path("model.joblib")
METRICS_PATH = Path("metrics.json")

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def load_assets():
    if not DATA_PATH.exists() or not MODEL_PATH.exists() or not METRICS_PATH.exists():
        train_and_save(str(DATA_PATH), str(MODEL_PATH), str(METRICS_PATH))

    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return df, model, metadata


def classify_score(score: float) -> tuple[str, str]:
    if score >= 85:
        return "Excellent", "🟢"
    if score >= 70:
        return "Good", "🔵"
    if score >= 50:
        return "Average", "🟡"
    return "Needs Support", "🔴"


def get_recommendations(inputs: dict) -> list[str]:
    tips = []
    if inputs["Hours_Studied"] < 4.0:
        tips.append("Increase daily study time to at least 4–5 focused hours.")
    if inputs["Attendance"] < 75.0:
        tips.append("Improve class attendance above 75% to avoid missing core concepts.")
    if inputs["Sleep_Hours"] < 6.5 or inputs["Sleep_Hours"] > 8.5:
        tips.append("Aim for 7–8 hours of consistent sleep to maximize memory retention.")
    if inputs["Tutoring_Sessions"] == 0 and inputs["Previous_Scores"] < 65:
        tips.append("Consider adding 1–2 weekly tutoring or doubt-clearing sessions.")
    if not tips:
        tips.append("Great study habits! Maintain consistency and practice timed mock tests.")
    return tips


df, model, metadata = load_assets()

st.title("🎓 Student Performance Prediction System")
st.caption(
    f"Supervised Machine Learning Dashboard | Active Model: **{metadata['best_model']}** "
    f"(Test $R^2$ = {metadata['metrics'][metadata['best_model']]['R2_Score']})"
)

tab_predict, tab_insights, tab_eval = st.tabs(
    ["🔮 Predict Performance", "📊 Data Insights", "⚙️ Model & Dataset"]
)

# ---------------- TAB 1: PREDICTION ----------------
with tab_predict:
    col_form, col_result = st.columns([1.15, 1], gap="large")

    with col_form:
        st.subheader("Enter Student Details")
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                hours_studied = st.slider("Daily Study Hours", 1.0, 10.0, 5.5, 0.5)
                attendance = st.slider("Attendance (%)", 50.0, 100.0, 82.0, 1.0)
                previous_scores = st.slider("Previous Exam Score", 40.0, 100.0, 74.0, 1.0)
                sleep_hours = st.slider("Daily Sleep Hours", 4.0, 9.5, 7.5, 0.5)

            with c2:
                tutoring_sessions = st.slider("Weekly Tutoring Sessions", 0, 5, 1, 1)
                extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])
                parental_support = st.selectbox("Parental Support", ["High", "Medium", "Low"])
                internet_access = st.selectbox("Internet Access at Home", ["Yes", "No"])

            submitted = st.form_submit_button(
                "Predict Exam Score", type="primary", width="stretch"
            )

    with col_result:
        st.subheader("Prediction Result")
        input_data = {
            "Hours_Studied": hours_studied,
            "Attendance": attendance,
            "Previous_Scores": previous_scores,
            "Sleep_Hours": sleep_hours,
            "Tutoring_Sessions": tutoring_sessions,
            "Extracurricular_Activities": extracurricular,
            "Parental_Support": parental_support,
            "Internet_Access": internet_access,
        }

        input_df = pd.DataFrame([input_data])
        predicted_score = float(np.clip(model.predict(input_df)[0], 0, 100))
        category, icon = classify_score(predicted_score)
        status = "Pass" if predicted_score >= 40 else "At Risk (Fail)"

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Score", f"{predicted_score:.1f} / 100")
        m2.metric("Performance Band", f"{icon} {category}")
        m3.metric("Status", status)

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=predicted_score,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Predicted Final Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#2563eb"},
                    "steps": [
                        {"range": [0, 50], "color": "#fee2e2"},
                        {"range": [50, 70], "color": "#fef3c7"},
                        {"range": [70, 85], "color": "#dbeafe"},
                        {"range": [85, 100], "color": "#dcfce7"},
                    ],
                },
            )
        )
        gauge.update_layout(height=270, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(gauge, width="stretch")

        st.markdown("**Actionable Recommendations:**")
        for tip in get_recommendations(input_data):
            st.markdown(f"- {tip}")

# ---------------- TAB 2: DATA INSIGHTS ----------------
with tab_insights:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Students", f"{len(df):,}")
    k2.metric("Average Score", f"{df['Exam_Score'].mean():.1f}")
    k3.metric("Pass Rate (≥ 40)", f"{(df['Exam_Score'] >= 40).mean() * 100:.1f}%")
    k4.metric("Avg Attendance", f"{df['Attendance'].mean():.1f}%")

    st.divider()

    g1, g2 = st.columns(2)
    with g1:
        fig_hours = px.scatter(
            df,
            x="Hours_Studied",
            y="Exam_Score",
            color="Parental_Support",
            title="Study Hours vs. Exam Score",
            opacity=0.7,
        )
        st.plotly_chart(fig_hours, width="stretch")

    with g2:
        fig_dist = px.histogram(
            df,
            x="Exam_Score",
            nbins=25,
            title="Exam Score Distribution",
            color_discrete_sequence=["#2563eb"],
        )
        st.plotly_chart(fig_dist, width="stretch")

    g3, g4 = st.columns(2)
    with g3:
        fig_att = px.scatter(
            df,
            x="Attendance",
            y="Exam_Score",
            color="Extracurricular_Activities",
            title="Attendance (%) vs. Exam Score",
            opacity=0.7,
        )
        st.plotly_chart(fig_att, width="stretch")

    with g4:
        fi_df = pd.DataFrame(metadata["feature_importance"]).head(8)
        fig_fi = px.bar(
            fi_df.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top Feature Importances (Random Forest)",
            color_discrete_sequence=["#16a34a"],
        )
        st.plotly_chart(fig_fi, width="stretch")

# ---------------- TAB 3: MODEL & DATASET ----------------
with tab_eval:
    st.subheader("Model Comparison (80/20 Train-Test Split)")
    metrics_df = pd.DataFrame(metadata["metrics"]).T.reset_index()
    metrics_df.columns = ["Model", "R² Score", "MAE (Points)", "RMSE (Points)"]
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    eval_df = pd.DataFrame({
        "Actual Score": metadata["test_actual"],
        "Predicted Score": metadata["test_predicted"],
    })
    fig_eval = px.scatter(
        eval_df,
        x="Actual Score",
        y="Predicted Score",
        title=f"Actual vs. Predicted Exam Scores ({metadata['best_model']})",
        opacity=0.75,
    )
    fig_eval.add_shape(
        type="line",
        x0=eval_df["Actual Score"].min(),
        y0=eval_df["Actual Score"].min(),
        x1=eval_df["Actual Score"].max(),
        y1=eval_df["Actual Score"].max(),
        line=dict(color="red", dash="dash"),
    )
    st.plotly_chart(fig_eval, width="stretch")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(50), width="stretch")
    st.download_button(
        "Download Full Dataset (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="student_performance.csv",
        mime="text/csv",
    )