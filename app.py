import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Recreate dataset (same logic)
# -----------------------------
np.random.seed(42)
n = 300

study_hours = np.random.uniform(0, 6, n)
attendance = np.random.uniform(40, 100, n)
internal_marks = np.random.uniform(5, 30, n)
assignments = np.random.uniform(30, 100, n)

norm_study = study_hours / 6
norm_att = (attendance - 40) / 60
norm_internal = (internal_marks - 5) / 25
norm_assign = (assignments - 30) / 70

performance_score = (
    0.30 * norm_internal +
    0.25 * norm_att +
    0.25 * norm_study +
    0.20 * norm_assign
)

final_result = (performance_score > 0.55).astype(int)

df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance": attendance,
    "internal_marks": internal_marks,
    "assignment_completion": assignments,
    "final_result": final_result
})

# -----------------------------
# Train Model
# -----------------------------
X = df.drop("final_result", axis=1)
y = df["final_result"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression()
model.fit(X_scaled, y)

# -----------------------------
# Recommendation Function
# -----------------------------
def generate_recommendation(study_hours, attendance, internal_marks, assignment_completion):
    recommendations = []

    if internal_marks < 15:
        recommendations.append("Improve conceptual understanding for internal exams.")
    if study_hours < 3:
        recommendations.append("Increase daily study time to at least 3–4 hours.")
    if attendance < 75:
        recommendations.append("Maintain attendance above 75%.")
    if assignment_completion < 70:
        recommendations.append("Complete assignments on time.")

    if not recommendations:
        recommendations.append("Excellent performance. Keep it up!")

    return recommendations

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🎓 AI Academic Performance Predictor")

st.write("Enter your preparation details below:")

study_input = st.slider("Study Hours per Day", 0.0, 6.0, 2.0)
attendance_input = st.slider("Attendance (%)", 40.0, 100.0, 70.0)
internal_input = st.slider("Internal Marks (out of 30)", 5.0, 30.0, 15.0)
assignment_input = st.slider("Assignment Completion (%)", 30.0, 100.0, 60.0)

if st.button("Predict Performance"):
    input_data = np.array([[study_input, attendance_input, internal_input, assignment_input]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.success(f"✅ Likely to PASS (Confidence: {probability:.2f})")
    else:
        st.error(f"⚠️ Risk of FAIL (Confidence: {1-probability:.2f})")

    st.subheader("📌 Study Recommendations:")
    recs = generate_recommendation(study_input, attendance_input, internal_input, assignment_input)
    for r in recs:
        st.write("- " + r)