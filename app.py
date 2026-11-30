
import streamlit as st
import pandas as pd
import joblib

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

# ==================================================
# 2. LOAD SAVED MODEL
# ==================================================

@st.cache_resource
def load_saved_model():
    return joblib.load("student_performance_model.pkl")


try:
    saved_model = load_saved_model()

    preprocessor = saved_model["preprocessor"]
    model = saved_model["model"]
    feature_columns = saved_model["feature_columns"]

except Exception as e:
    st.error(f"Unable to load the saved model: {e}")
    st.stop()


# ==================================================
# 3. EXTRACT CATEGORICAL COLUMNS AND CATEGORIES
# ==================================================

categorical_cols = []
encoder = None

for name, transformer, columns in preprocessor.transformers_:

    if name == "cat":
        categorical_cols = list(columns)

        if hasattr(transformer, "categories_"):
            encoder = transformer

        elif hasattr(transformer, "named_steps"):
            for step in transformer.named_steps.values():
                if hasattr(step, "categories_"):
                    encoder = step
                    break

        break

if encoder is None:
    st.error("Unable to find the fitted OneHotEncoder.")
    st.stop()

category_options = {
    col: list(categories)
    for col, categories in zip(
        categorical_cols,
        encoder.categories_
    )
}

# Check that all required categorical features exist
missing_categories = [
    col for col in categorical_cols
    if col not in category_options or len(category_options[col]) == 0
]

if missing_categories:
    st.error(f"Missing category values: {missing_categories}")
    st.stop()


# ==================================================
# 4. APPLICATION TITLE
# ==================================================

st.title("🎓 Student Performance Prediction")

st.write(
    "Enter student information to generate "
    "an experimental grade prediction."
)

st.warning(
    "This is a learning project. Model performance is low, "
    "so predictions are not reliable for academic decisions."
)


# ==================================================
# 5. STUDENT INPUT FORM
# ==================================================

with st.form("student_form"):

    st.subheader("Student Information")

    # Personal and academic details

    Region = st.selectbox(
        "Region",
        category_options["Region"]
    )

    Gender = st.selectbox(
        "Gender",
        category_options["Gender"]
    )

    Enrollment_Type = st.selectbox(
        "Enrollment Type",
        category_options["Enrollment_Type"]
    )

    Subject_Group = st.selectbox(
        "Subject Group",
        category_options["Subject_Group"]
    )

    # Previous academic marks

    st.subheader("Previous Academic Marks")

    SSC_I_Marks = st.number_input(
        "SSC I Marks",
        min_value=0.0,
        max_value=1000.0,
        value=500.0
    )

    SSC_II_Marks = st.number_input(
        "SSC II Marks",
        min_value=0.0,
        max_value=1000.0,
        value=500.0
    )

    HSSC_I_Marks = st.number_input(
        "HSSC I Marks",
        min_value=0.0,
        max_value=1000.0,
        value=500.0
    )

    Attendance_Rate = st.slider(
        "Attendance Rate",
        min_value=0.0,
        max_value=100.0,
        value=80.0
    )

    # Family background

    st.subheader("Family Background")

    Parent_Education_Level = st.selectbox(
        "Parent Education Level",
        category_options["Parent_Education_Level"]
    )

    Parent_Income = st.selectbox(
        "Parent Income",
        category_options["Parent_Income"]
    )

    # Study habits

    st.subheader("Study Habits")

    Study_Hours = st.number_input(
        "Study Hours",
        min_value=0.0,
        max_value=24.0,
        value=3.0
    )

    Extra_Tuition = st.selectbox(
        "Extra Tuition",
        category_options["Extra_Tuition"]
    )

    School_Type = st.selectbox(
        "School Type",
        category_options["School_Type"]
    )

    Previous_Failures = st.number_input(
        "Previous Failures",
        min_value=0,
        max_value=20,
        value=0
    )

    Co_Curricular_Activities = st.selectbox(
        "Co-Curricular Activities",
        category_options["Co_Curricular_Activities"]
    )

    Exam_Attempts = st.number_input(
        "Exam Attempts",
        min_value=1,
        max_value=20,
        value=1
    )

    # ==================================================
    # 6. FEATURE ENGINEERING
    # ==================================================

    SSC_Average = (
        SSC_I_Marks + SSC_II_Marks
    ) / 2

    Previous_Average = (
        SSC_Average + HSSC_I_Marks
    ) / 2

    Study_Category = (
        "Low" if Study_Hours < 2
        else "Medium" if Study_Hours < 5
        else "High"
    )

    submitted = st.form_submit_button(
        "Predict Grade",
        use_container_width=True
    )


# ==================================================
# 7. PREDICTION
# ==================================================

if submitted:

    input_values = {
        "Region": Region,
        "Gender": Gender,
        "Enrollment_Type": Enrollment_Type,
        "Subject_Group": Subject_Group,
        "SSC_I_Marks": SSC_I_Marks,
        "SSC_II_Marks": SSC_II_Marks,
        "HSSC_I_Marks": HSSC_I_Marks,
        "Attendance_Rate": Attendance_Rate,
        "Parent_Education_Level": Parent_Education_Level,
        "Parent_Income": Parent_Income,
        "Study_Hours": Study_Hours,
        "Extra_Tuition": Extra_Tuition,
        "School_Type": School_Type,
        "Previous_Failures": Previous_Failures,
        "Co_Curricular_Activities": Co_Curricular_Activities,
        "Exam_Attempts": Exam_Attempts,
        "SSC_Average": SSC_Average,
        "Previous_Average": Previous_Average,
        "Study_Category": Study_Category
    }

    try:

        # Create input DataFrame in saved model column order
        input_data = pd.DataFrame(
            [input_values],
            columns=feature_columns
        )

        # Convert numerical features to numeric data types
        numerical_cols = [
            col for col in feature_columns
            if col not in categorical_cols
        ]

        for col in numerical_cols:
            input_data[col] = pd.to_numeric(
                input_data[col],
                errors="raise"
            )

        # Ensure categorical values are strings
        for col in categorical_cols:
            input_data[col] = input_data[col].astype(str)

        # Apply trained preprocessing
        transformed_data = preprocessor.transform(
            input_data
        )

        # Predict grade
        prediction = model.predict(
            transformed_data
        )[0]

        # Calculate predicted class probability
        if not hasattr(model, "predict_proba"):
            st.error(
                "The saved model does not support probability predictions."
            )
            st.stop()

        probabilities = model.predict_proba(
            transformed_data
        )[0]

        predicted_index = list(model.classes_).index(
            prediction
        )

        prediction_percentage = (
            probabilities[predicted_index] * 100
        )

        # ==========================================
        # 8. DISPLAY PREDICTION RESULT
        # ==========================================

        st.divider()

        st.subheader("Prediction Result")

        st.success(
            f"Predicted Grade: {prediction}"
        )

        st.metric(
            label="Predicted Class Probability",
            value=f"{prediction_percentage:.2f}%"
        )

        st.progress(
            float(prediction_percentage / 100)
        )

        st.caption(
            "This percentage is the model's estimated probability "
            "for the predicted grade. It is not the student's "
            "expected examination percentage or the model's accuracy."
        )

        st.info(
            "This is an experimental machine learning prediction. "
            "It should not be used as a guaranteed academic result."
        )

    except Exception as e:

        st.error("Prediction failed.")

        st.exception(e)
