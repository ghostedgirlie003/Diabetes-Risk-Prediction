
from pathlib import Path
import math

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Diabetes Insight Lab",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "diabetes_rf_model.joblib"
OUTPUT_DIR = BASE_DIR / "outputs"


# ==================================================
# 3. LOAD MODEL
# ==================================================

@st.cache_resource
def load_model():

    loaded = joblib.load(MODEL_PATH)

    if isinstance(loaded, dict):
        model = loaded["model"]
        feature_names = loaded.get("feature_names")
    else:
        model = loaded
        feature_names = getattr(model, "feature_names_in_", None)

    if feature_names is None:
        feature_names = [
            "age", "gender", "polyuria", "polydipsia",
            "sudden_weight_loss", "weakness", "polyphagia",
            "genital_thrush", "visual_blurring", "itching",
            "irritability", "delayed_healing", "partial_paresis",
            "muscle_stiffness", "alopecia", "obesity"
        ]

    return model, list(feature_names)


if not MODEL_PATH.exists():
    st.error("Model not found. Please run main.py first.")
    st.stop()

model, feature_names = load_model()


# ==================================================
# 4. SYMPTOMS
# ==================================================

SYMPTOMS = [
    "polyuria",
    "polydipsia",
    "sudden_weight_loss",
    "weakness",
    "polyphagia",
    "genital_thrush",
    "visual_blurring",
    "itching",
    "irritability",
    "delayed_healing",
    "partial_paresis",
    "muscle_stiffness",
    "alopecia",
    "obesity"
]

SYMPTOM_LABELS = {
    "polyuria": "Frequent urination",
    "polydipsia": "Excessive thirst",
    "sudden_weight_loss": "Sudden weight loss",
    "weakness": "Weakness",
    "polyphagia": "Increased hunger",
    "genital_thrush": "Genital thrush",
    "visual_blurring": "Blurred vision",
    "itching": "Itching",
    "irritability": "Irritability",
    "delayed_healing": "Slow wound healing",
    "partial_paresis": "Partial muscle weakness",
    "muscle_stiffness": "Muscle stiffness",
    "alopecia": "Hair loss",
    "obesity": "Obesity"
}


# ==================================================
# 5. CUSTOM STYLE
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #F8F7F2;
    color: #292B20;
}

section[data-testid="stSidebar"] {
    background-color: #E9E8DD;
}

h1, h2, h3 {
    color: #4F5127;
}

div[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E4E2D8;
    padding: 18px;
    border-radius: 16px;
}

div[data-testid="stMetricLabel"] {
    color: #777967;
}

div[data-testid="stMetricValue"] {
    color: #4F5127;
}

div.stButton > button {
    background-color: #4F5127;
    color: white;
    border-radius: 12px;
    border: none;
    padding: 0.55rem 1rem;
}

div.stButton > button:hover {
    background-color: #686B38;
    color: white;
}

div[data-testid="stFormSubmitButton"] button {
    background-color: #4F5127;
    color: white;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 6. HELPER FUNCTIONS
# ==================================================

def build_input(age, gender, answers):

    row = {
        "age": age,
        "gender": 1 if gender == "Male" else 0
    }

    for symptom in SYMPTOMS:
        row[symptom] = int(answers.get(symptom, False))

    return pd.DataFrame(
        [[row.get(feature, 0) for feature in feature_names]],
        columns=feature_names
    )


def get_positive_probability(input_data):

    probabilities = model.predict_proba(input_data)[0]

    classes = list(model.classes_)

    if 1 in classes:
        index = classes.index(1)
    else:
        index = len(probabilities) - 1

    return float(probabilities[index])


def get_importance():

    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame()

    return pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )


def show_prediction_result(probability):

    percentage = probability * 100

    st.subheader("Your Model Result")

    if probability >= 0.70:

        st.error(
            f"Higher model-predicted probability: {percentage:.1f}%"
        )

        st.write(
            "The selected answers match patterns associated "
            "with diabetes in the training dataset."
        )

    elif probability >= 0.40:

        st.warning(
            f"Moderate model-predicted probability: {percentage:.1f}%"
        )

        st.write(
            "The selected answers show a mixed pattern."
        )

    else:

        st.success(
            f"Lower model-predicted probability: {percentage:.1f}%"
        )

        st.write(
            "The selected answers match fewer patterns "
            "associated with diabetes in the training dataset."
        )

    st.progress(min(max(probability, 0.0), 1.0))

    st.info(
        "This probability is the model's estimated probability "
        "for the positive class, not your personal medical risk. "
        "It is not a diagnosis and cannot identify Type 1 or Type 2."
    )


def show_output_image(filename, caption=None):

    image_path = OUTPUT_DIR / filename

    if image_path.exists():

        st.image(
            str(image_path),
            caption=caption,
            use_container_width=True
        )

    else:

        st.info(
            f"{filename} not found. Run eda.py to generate it."
        )


# ==================================================
# 7. SIDEBAR
# ==================================================

st.sidebar.title("🩺 Diabetes Insight Lab")

st.sidebar.caption(
    "Explore patterns. Understand symptoms. Learn through AI."
)

page = st.sidebar.radio(
    "Navigate",
    [
        "Home",
        "Risk Awareness",
        "Diabetes Guide",
        "Symptom Constellation",
        "Decision Detective",
        "Model Lab",
        "Explore Dataset"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Machine Learning | Healthcare | Early Awareness"
)


# ==================================================
# 8. HOME PAGE
# ==================================================

if page == "Home":

    st.title("Diabetes Insight Lab")

    st.write(
        "An interactive machine-learning application "
        "exploring symptoms and patterns associated "
        "with early-stage diabetes."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset", "UCI Early Stage")

    with col2:
        st.metric("ML Algorithm", "Random Forest")

    with col3:
        st.metric("Test Accuracy", "90%")

    st.divider()

    st.subheader("Explore the Lab")

    col1, col2 = st.columns(2)

    with col1:

        st.info(
            "### Risk Awareness\n"
            "Explore the model's output using age, gender "
            "and symptom information."
        )

        st.info(
            "### Diabetes Guide\n"
            "Understand Type 1, Type 2 and Gestational Diabetes."
        )

        st.info(
            "### Symptom Constellation\n"
            "Explore the features that influence the model."
        )

    with col2:

        st.info(
            "### Decision Detective\n"
            "Compare predictions by changing one symptom."
        )

        st.info(
            "### Model Lab\n"
            "Explore performance metrics and model evaluation."
        )

        st.info(
            "### Explore Dataset\n"
            "Discover patterns in the original dataset."
        )

    st.divider()

    st.subheader("How the system works")

    steps = st.columns(4)

    workflow = [
        ("01", "Dataset", "UCI dataset"),
        ("02", "Preprocessing", "Data cleaning"),
        ("03", "Random Forest", "Model training"),
        ("04", "Prediction", "Model evaluation")
    ]

    for col, item in zip(steps, workflow):

        with col:
            st.metric(item[1], item[0])
            st.caption(item[2])

    st.warning(
        "This application is an educational project, "
        "not a medical diagnostic tool."
    )


# ==================================================
# 9. RISK AWARENESS
# ==================================================

elif page == "Risk Awareness":

    st.title("Risk Awareness")

    st.write(
        "Enter your information and select symptoms "
        "to explore the machine-learning model's output."
    )

    with st.form("risk_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=30
            )

        with col2:

            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

        st.subheader("Select Symptoms")

        st.caption(
            "Select the symptoms you want to include."
        )

        answers = {}

        columns = st.columns(2)

        for i, symptom in enumerate(SYMPTOMS):

            with columns[i % 2]:

                answers[symptom] = st.checkbox(
                    SYMPTOM_LABELS[symptom],
                    key=f"risk_{symptom}"
                )

        submitted = st.form_submit_button(
            "Analyze My Answers",
            use_container_width=True
        )

    if submitted:

        input_data = build_input(
            age,
            gender,
            answers
        )

        probability = get_positive_probability(input_data)

        st.divider()

        st.metric(
            "Symptoms selected",
            sum(answers.values())
        )

        show_prediction_result(probability)


# ==================================================
# 10. DIABETES GUIDE
# ==================================================

elif page == "Diabetes Guide":

    st.title("Diabetes Guide")

    st.write(
        "Understand different types of diabetes, "
        "their symptoms, risk factors and diagnostic tests."
    )

    st.divider()

    st.subheader("Understanding Diabetes")

    st.write(
        "Diabetes is a chronic condition that affects "
        "how the body regulates blood glucose. Insulin "
        "is a hormone that helps glucose enter cells "
        "to be used for energy."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Type 1", "Autoimmune")

    with col2:
        st.metric("Type 2", "Insulin resistance")

    with col3:
        st.metric("Gestational", "Pregnancy-related")

    st.divider()

    st.subheader("Explore Diabetes Types")

    diabetes_type = st.radio(
        "Select a type",
        [
            "Type 1 Diabetes",
            "Type 2 Diabetes",
            "Gestational Diabetes"
        ],
        horizontal=True
    )

    if diabetes_type == "Type 1 Diabetes":

        st.info("Type 1 Diabetes")

        st.write(
            "Type 1 diabetes is an autoimmune condition "
            "in which the immune system attacks the "
            "insulin-producing beta cells in the pancreas."
        )

        st.subheader("What happens in the body?")

        st.write(
            "The body produces very little or no insulin, "
            "causing glucose to build up in the bloodstream."
        )

        st.subheader("Common symptoms")

        st.write(
            "- Frequent urination\n"
            "- Excessive thirst\n"
            "- Increased hunger\n"
            "- Unexplained weight loss\n"
            "- Fatigue\n"
            "- Blurred vision"
        )

        st.subheader("Important facts")

        st.write(
            "- Can develop at any age.\n"
            "- Is not caused by eating too much sugar.\n"
            "- Requires insulin treatment."
        )

    elif diabetes_type == "Type 2 Diabetes":

        st.info("Type 2 Diabetes")

        st.write(
            "Type 2 diabetes occurs when the body's cells "
            "do not respond effectively to insulin. This "
            "is called insulin resistance."
        )

        st.subheader("What happens in the body?")

        st.write(
            "The pancreas may initially produce more insulin "
            "to compensate. Over time, it may not produce "
            "enough to maintain normal blood glucose."
        )

        st.subheader("Common symptoms")

        st.write(
            "- Frequent urination\n"
            "- Excessive thirst\n"
            "- Increased hunger\n"
            "- Fatigue\n"
            "- Blurred vision\n"
            "- Slow wound healing\n"
            "- Tingling or numbness"
        )

        st.subheader("Risk factors")

        st.write(
            "- Family history\n"
            "- Physical inactivity\n"
            "- Excess body weight\n"
            "- Increasing age\n"
            "- History of gestational diabetes"
        )

    else:

        st.info("Gestational Diabetes")

        st.write(
            "Gestational diabetes develops during pregnancy "
            "when the body cannot produce enough insulin "
            "to meet increased needs."
        )

        st.subheader("Important facts")

        st.write(
            "- Develops during pregnancy.\n"
            "- Often has no noticeable symptoms.\n"
            "- Is identified through glucose screening.\n"
            "- Can increase the future risk of Type 2 diabetes."
        )

    st.divider()

    st.subheader("Type 1 vs Type 2: Comparison")

    comparison = pd.DataFrame({

        "Feature": [
            "Main mechanism",
            "Insulin production",
            "Typical onset",
            "Main treatment",
            "Prevention"
        ],

        "Type 1": [
            "Autoimmune destruction",
            "Very little or none",
            "Any age",
            "Insulin",
            "No established prevention"
        ],

        "Type 2": [
            "Insulin resistance",
            "Initially present, may decline",
            "Any age, more common in adults",
            "Lifestyle changes, medication, sometimes insulin",
            "Some cases can be delayed or prevented"
        ]

    })

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    st.subheader("How Do Doctors Identify Diabetes Types?")

    with st.expander("1. Blood glucose tests"):

        st.write(
            "Blood glucose tests help identify elevated "
            "blood sugar levels."
        )

    with st.expander("2. HbA1c test"):

        st.write(
            "HbA1c estimates average blood glucose "
            "over approximately the previous 2–3 months."
        )

    with st.expander("3. Autoantibody tests"):

        st.write(
            "Certain autoantibodies can help identify "
            "the autoimmune process associated with Type 1."
        )

    with st.expander("4. C-peptide test"):

        st.write(
            "C-peptide helps doctors assess how much "
            "insulin the pancreas is producing."
        )

    st.divider()

    st.subheader("Test Your Knowledge")

    quiz_questions = [
        {
            "question": "Which type is an autoimmune condition?",
            "options": ["Type 1", "Type 2", "Gestational"],
            "answer": "Type 1",
            "explanation": "Type 1 involves an immune attack on insulin-producing beta cells."
        },
        {
            "question": "Which type is associated with insulin resistance?",
            "options": ["Type 1", "Type 2", "Neither"],
            "answer": "Type 2",
            "explanation": "Insulin resistance is a central feature of Type 2 diabetes."
        },
        {
            "question": "Which test estimates average blood sugar over 2–3 months?",
            "options": ["C-peptide", "HbA1c", "Autoantibody test"],
            "answer": "HbA1c",
            "explanation": "HbA1c reflects average blood glucose over approximately 2–3 months."
        }
    ]

    for i, question in enumerate(quiz_questions):

        st.markdown(
            f"**Question {i + 1}: {question['question']}**"
        )

        answer = st.radio(
            "Choose your answer:",
            question["options"],
            key=f"quiz_{i}",
            label_visibility="collapsed"
        )

        if st.button(
            "Check Answer",
            key=f"check_{i}"
        ):

            if answer == question["answer"]:
                st.success("Correct!")
            else:
                st.error(
                    f"Correct answer: {question['answer']}"
                )

            st.caption(question["explanation"])

    st.divider()

    st.warning(
        "Symptoms alone cannot determine diabetes type. "
        "A healthcare professional uses clinical assessment "
        "and appropriate laboratory tests."
    )


# ==================================================
# 11. SYMPTOM CONSTELLATION
# ==================================================

elif page == "Symptom Constellation":

    st.title("Symptom Constellation")

    st.write(
        "Explore which features contributed most "
        "to the trained Random Forest model."
    )

    importance_df = get_importance()

    if importance_df.empty:

        st.warning("Feature importance is unavailable.")

    else:

        importance_df = importance_df.head(12)

        selected_feature = st.selectbox(
            "Choose a feature",
            importance_df["Feature"].tolist(),
            format_func=lambda x: SYMPTOM_LABELS.get(
                x,
                x.replace("_", " ").title()
            )
        )

        values = importance_df["Importance"].tolist()

        labels = [
            SYMPTOM_LABELS.get(
                feature,
                feature.replace("_", " ").title()
            )
            for feature in importance_df["Feature"]
        ]

        selected_index = list(
            importance_df["Feature"]
        ).index(selected_feature)

        angles = [
            2 * math.pi * i / len(values)
            for i in range(len(values))
        ]

        fig, ax = plt.subplots(
            figsize=(8, 8),
            subplot_kw={"projection": "polar"}
        )

        fig.patch.set_facecolor("#F8F7F2")
        ax.set_facecolor("#F8F7F2")

        ax.set_theta_offset(math.pi / 2)
        ax.set_theta_direction(-1)

        ax.set_xticks(angles)
        ax.set_xticklabels(
            labels,
            fontsize=9,
            color="#4F5127"
        )

        ax.set_ylim(0, max(values) * 1.35)

        for i, value in enumerate(values):

            color = (
                "#C77D8A"
                if i == selected_index
                else "#777B45"
            )

            ax.plot(
                [angles[i], angles[i]],
                [0, value],
                linewidth=3,
                color=color
            )

            ax.scatter(
                angles[i],
                value,
                s=110 if i == selected_index else 45,
                color=color
            )

        ax.grid(color="#D8D7CC")

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        selected_importance = importance_df.loc[
            importance_df["Feature"] == selected_feature,
            "Importance"
        ].iloc[0]

        st.subheader(
            SYMPTOM_LABELS.get(
                selected_feature,
                selected_feature.replace("_", " ").title()
            )
        )

        st.metric(
            "Feature Importance",
            f"{selected_importance:.3f}"
        )

        st.caption(
            "Feature importance indicates how useful a feature "
            "was to the model overall. It does not establish "
            "that a symptom causes diabetes."
        )

        with st.expander("View importance table"):

            display_df = importance_df.copy()

            display_df["Feature"] = display_df["Feature"].map(
                lambda x: SYMPTOM_LABELS.get(
                    x,
                    x.replace("_", " ").title()
                )
            )

            st.dataframe(
                display_df,
                hide_index=True,
                use_container_width=True
            )


# ==================================================
# 12. DECISION DETECTIVE
# ==================================================

elif page == "Decision Detective":

    st.title("Decision Detective")

    st.write(
        "Change one symptom and compare the model's "
        "predicted probability."
    )

    with st.form("detective_form"):

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=30,
            key="detective_age"
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"],
            key="detective_gender"
        )

        st.subheader("Starting Symptoms")

        answers = {}

        for symptom in SYMPTOMS:

            answers[symptom] = st.checkbox(
                SYMPTOM_LABELS[symptom],
                key=f"detective_{symptom}"
            )

        st.divider()

        selected_symptom = st.selectbox(
            "Choose one symptom to change",
            SYMPTOMS,
            format_func=lambda x: SYMPTOM_LABELS[x]
        )

        submitted = st.form_submit_button(
            "Compare Predictions",
            use_container_width=True
        )

    if submitted:

        original_input = build_input(
            age,
            gender,
            answers
        )

        original_probability = get_positive_probability(
            original_input
        )

        changed_answers = answers.copy()

        changed_answers[selected_symptom] = (
            not changed_answers[selected_symptom]
        )

        changed_input = build_input(
            age,
            gender,
            changed_answers
        )

        changed_probability = get_positive_probability(
            changed_input
        )

        original_percent = original_probability * 100
        changed_percent = changed_probability * 100

        difference = changed_percent - original_percent

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Original Prediction",
                f"{original_percent:.1f}%"
            )

        with col2:

            st.metric(
                "Changed Prediction",
                f"{changed_percent:.1f}%",
                delta=f"{difference:+.1f} percentage points"
            )

        st.subheader("What Changed?")

        st.write(
            f"Selected symptom: **{SYMPTOM_LABELS[selected_symptom]}**"
        )

        if changed_answers[selected_symptom]:

            st.info("The symptom was switched ON.")

        else:

            st.info("The symptom was switched OFF.")

        if difference > 0:

            st.warning(
                "The model's predicted probability increased."
            )

        elif difference < 0:

            st.success(
                "The model's predicted probability decreased."
            )

        else:

            st.info(
                "The model's output did not change."
            )

        st.caption(
            "This is an experiment showing model behavior, "
            "not proof that a symptom causes or prevents diabetes."
        )


# ==================================================
# 13. MODEL LAB
# ==================================================

elif page == "Model Lab":

    st.title("Model Lab")

    st.write(
        "Explore the evaluation results of the "
        "Random Forest classification model."
    )

    st.caption(
        "These are the results from your previously recorded "
        "model run. Update them if you retrain your model."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Accuracy", "90%")

    with col2:
        st.metric("Precision", "100%")

    with col3:
        st.metric("Recall", "86%")

    with col4:
        st.metric("F1 Score", "92%")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("ROC-AUC", "0.96")

    with col2:
        st.metric("Specificity", "100%")

    st.divider()

    st.subheader("Confusion Matrix")

    cm_df = pd.DataFrame(
        [
            [16, 0],
            [5, 30]
        ],
        index=["Actual Negative", "Actual Positive"],
        columns=["Predicted Negative", "Predicted Positive"]
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )

    st.write(
        "The model correctly identified 30 positive cases "
        "and 16 negative cases in the recorded test set."
    )

    st.divider()

    st.subheader("ROC Curve")

    show_output_image(
        "roc_curve.png",
        "ROC Curve"
    )

    st.subheader("Feature Importance")

    show_output_image(
        "feature_importance.png",
        "Feature Importance"
    )

    with st.expander("Understand the evaluation metrics"):

        st.markdown("""
        **Accuracy:** Percentage of all predictions that were correct.

        **Precision:** Of the cases predicted positive, how many were actually positive?

        **Recall:** Of the actual positive cases, how many did the model identify?

        **F1 Score:** Harmonic mean of precision and recall.

        **ROC-AUC:** Measures how well the model distinguishes between the two classes.

        **Specificity:** Percentage of actual negative cases correctly identified.
        """)


# ==================================================
# 14. EXPLORE DATASET
# ==================================================

elif page == "Explore Dataset":

    st.title("Explore Dataset")

    st.write(
        "Explore distributions and patterns "
        "in the dataset used for this project."
    )

    st.subheader("Class Distribution")

    show_output_image(
        "class_distribution.png",
        "Diabetes Class Distribution"
    )

    st.divider()

    st.subheader("Age Distribution")

    show_output_image(
        "age_distribution.png",
        "Age Distribution"
    )

    st.divider()

    st.subheader("Gender vs Class")

    show_output_image(
        "gender_vs_class.png",
        "Gender Comparison"
    )

    st.divider()

    st.subheader("Symptom Analysis")

    show_output_image(
        "symptom_analysis.png",
        "Symptom Frequency"
    )

    st.divider()

    st.subheader("Correlation Heatmap")

    show_output_image(
        "correlation_heatmap.png",
        "Feature Correlations"
    )


# ==================================================
# 15. FOOTER
# ==================================================

st.sidebar.divider()

st.sidebar.caption(
    "Diabetes Insight Lab | Machine Learning Project"
)

st.sidebar.caption(
    "For educational purposes only. Not a medical diagnosis."
)
