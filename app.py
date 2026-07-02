import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Student GPA Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = joblib.load("knn_gpa_model.pkl")
scaler = joblib.load("scaler.pkl")

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("🎓 Student GPA Prediction System")
st.markdown(
"""
Predict a student's **Grade Point Average (GPA)** using a
**K-Nearest Neighbors Regression Model**.

Fill in the student's academic and lifestyle information in the sidebar.
"""
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("📋 Student Information")

age = st.sidebar.slider("Age", 15, 18, 16)

gender = st.sidebar.selectbox(
    "Gender",
    [0,1],
    format_func=lambda x: "Male" if x==0 else "Female"
)

ethnicity = st.sidebar.selectbox(
    "Ethnicity",
    [0,1,2,3]
)

parental_education = st.sidebar.selectbox(
    "Parental Education",
    [0,1,2,3,4]
)

study_time = st.sidebar.slider(
    "Study Time Weekly (Hours)",
    0.0,
    20.0,
    10.0
)

absences = st.sidebar.slider(
    "Absences",
    0,
    30,
    5
)

tutoring = st.sidebar.selectbox(
    "Tutoring",
    [0,1],
    format_func=lambda x:"No" if x==0 else "Yes"
)

parental_support = st.sidebar.selectbox(
    "Parental Support",
    [0,1,2,3,4]
)

extracurricular = st.sidebar.selectbox(
    "Extracurricular Activities",
    [0,1],
    format_func=lambda x:"No" if x==0 else "Yes"
)

sports = st.sidebar.selectbox(
    "Sports",
    [0,1],
    format_func=lambda x:"No" if x==0 else "Yes"
)

music = st.sidebar.selectbox(
    "Music",
    [0,1],
    format_func=lambda x:"No" if x==0 else "Yes"
)

volunteering = st.sidebar.selectbox(
    "Volunteering",
    [0,1],
    format_func=lambda x:"No" if x==0 else "Yes"
)

# --------------------------------------------------
# DATAFRAME
# --------------------------------------------------

input_data = pd.DataFrame({

    "Age":[age],
    "Gender":[gender],
    "Ethnicity":[ethnicity],
    "ParentalEducation":[parental_education],
    "StudyTimeWeekly":[study_time],
    "Absences":[absences],
    "Tutoring":[tutoring],
    "ParentalSupport":[parental_support],
    "Extracurricular":[extracurricular],
    "Sports":[sports],
    "Music":[music],
    "Volunteering":[volunteering]

})

# --------------------------------------------------
# SHOW INPUT
# --------------------------------------------------

st.subheader("📄 Student Details")

st.dataframe(input_data,use_container_width=True)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("🎯 Predict GPA"):

    scaled = scaler.transform(input_data)

    prediction = model.predict(scaled)[0]

    st.success(f"🎓 Predicted GPA : **{prediction:.2f}**")

    if prediction >= 3.5:

        st.balloons()

        st.success("🌟 Excellent Academic Performance")

    elif prediction >= 3.0:

        st.info("👍 Good Academic Performance")

    elif prediction >= 2.0:

        st.warning("📚 Average Performance")

    else:

        st.error("⚠ Student Needs Academic Improvement")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
"""
### 📌 About

This application predicts a student's GPA using a **K-Nearest Neighbors Regression Model** trained on academic and lifestyle features.

**Technologies Used**

- Python
- Streamlit
- Scikit-Learn
- Pandas
- Joblib
"""
)