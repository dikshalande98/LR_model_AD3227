import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Placement Prediction")
st.write(
    "This application uses Logistic Regression to estimate whether "
    "a student is likely to be placed based on the provided academic "
    "and placement-related details."
)

DATA_URL = (
    "https://huggingface.co/datasets/Krooz/Campus_Recruitment_CSV/"
    "resolve/main/raw_datasets/train.csv"
)
TARGET_COLUMN = "PlacementStatus"


# --------------------------------------------------
# Load and prepare dataset
# --------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_URL)


try:
    df = load_data()
except Exception as error:
    st.error("The dataset could not be loaded. Please check your internet connection.")
    st.exception(error)
    st.stop()

if TARGET_COLUMN not in df.columns:
    st.error(
        f"Expected target column '{TARGET_COLUMN}' was not found. "
        f"Available columns: {df.columns.tolist()}"
    )
    st.stop()

# Convert known Yes/No fields to numeric values.
for column in ["ExtracurricularActivities", "PlacementTraining"]:
    if column in df.columns:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .str.lower()
            .map({"yes": 1, "no": 0})
        )

# Convert target labels to 1 (Placed) and 0 (Not placed).
target_text = (
    df[TARGET_COLUMN]
    .astype("string")
    .str.strip()
    .str.lower()
    .str.replace(r"[\s_-]+", "", regex=True)
)
target_map = {
    "placed": 1,
    "notplaced": 0,
}
df[TARGET_COLUMN] = target_text.map(target_map)

# Remove rows with unknown target labels; feature missing values are imputed.
df = df.dropna(subset=[TARGET_COLUMN]).copy()
df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

if df.empty or df[TARGET_COLUMN].nunique() < 2:
    st.error("The dataset must contain both Placed and Not Placed target classes.")
    st.stop()

X = df.drop(columns=[TARGET_COLUMN]).copy()
y = df[TARGET_COLUMN].copy()

# Convert numeric-looking columns to numeric values where possible.
for column in X.columns:
    if X[column].dtype == "object" or str(X[column].dtype) == "string":
        converted = pd.to_numeric(X[column], errors="coerce")
        if converted.notna().sum() > 0:
            non_missing_original = X[column].notna().sum()
            if converted.notna().sum() >= max(1, int(non_missing_original * 0.8)):
                X[column] = converted

numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
categorical_features = [c for c in X.columns if c not in numeric_features]

if not numeric_features and not categorical_features:
    st.error("No usable input features were found in the dataset.")
    st.stop()

# Use stratification when each class has enough records.
class_counts = y.value_counts()
stratify_target = y if class_counts.min() >= 2 else None

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_target
    )
except ValueError as error:
    st.error("The dataset could not be split into training and testing sets.")
    st.exception(error)
    st.stop()


# --------------------------------------------------
# Build original and scaled Logistic Regression models
# --------------------------------------------------
def make_preprocessor(scale_numeric):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=numeric_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(
            ("categorical", categorical_transformer, categorical_features)
        )

    return ColumnTransformer(transformers=transformers)


original_model = Pipeline(
    steps=[
        ("preprocessor", make_preprocessor(scale_numeric=False)),
        ("classifier", LogisticRegression(max_iter=1000))
    ]
)

scaled_model = Pipeline(
    steps=[
        ("preprocessor", make_preprocessor(scale_numeric=True)),
        ("classifier", LogisticRegression(max_iter=1000))
    ]
)

try:
    original_model.fit(X_train, y_train)
    scaled_model.fit(X_train, y_train)

    original_predictions = original_model.predict(X_test)
    scaled_predictions = scaled_model.predict(X_test)

    original_accuracy = accuracy_score(y_test, original_predictions)
    scaled_accuracy = accuracy_score(y_test, scaled_predictions)
except Exception as error:
    st.error("Model training failed. Please check the dataset and feature values.")
    st.exception(error)
    st.stop()


# --------------------------------------------------
# Sidebar navigation
# --------------------------------------------------
page = st.sidebar.radio(
    "Navigation",
    ["Home", "Dataset", "Data Analysis", "Model Performance", "Predict Placement"]
)


if page == "Home":
    st.subheader("Welcome")
    st.write(
        "Explore the student dataset, review the Logistic Regression model "
        "performance, and enter student details to generate a placement prediction."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Total records", f"{len(df):,}")
    col2.metric("Input features", len(X.columns))
    col3.metric("Original model accuracy", f"{original_accuracy * 100:.2f}%")

    st.info(
        "Prediction is an estimate based on patterns in the supplied dataset. "
        "It is not a guarantee of an actual placement outcome."
    )


elif page == "Dataset":
    st.subheader("Dataset Overview")

    col1, col2 = st.columns(2)
    col1.metric("Rows", len(df))
    col2.metric("Columns", len(df.columns))

    st.write("First five records")
    st.dataframe(df.head(), use_container_width=True)

    st.write("Dataset information")
    info_df = pd.DataFrame({
        "Column": df.columns,
        "Data type": [str(dtype) for dtype in df.dtypes],
        "Missing values": [int(df[c].isna().sum()) for c in df.columns]
    })
    st.dataframe(info_df, use_container_width=True)

    st.write("Statistical summary")
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

    st.write("Duplicate records:", int(df.duplicated().sum()))


elif page == "Data Analysis":
    st.subheader("Data Analysis")

    st.write("Placement status distribution")
    placement_counts = (
        df[TARGET_COLUMN]
        .map({1: "Placed", 0: "Not Placed"})
        .value_counts()
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    placement_counts.plot(kind="bar", ax=ax)
    ax.set_title("Student Placement Distribution")
    ax.set_xlabel("Placement Status")
    ax.set_ylabel("Number of Students")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
    plt.close(fig)

    st.write("Correlation between numeric features")
    numeric_df = df.select_dtypes(include=["number"])
    if numeric_df.shape[1] >= 2:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(numeric_df.corr(), annot=True, cmap="Blues", fmt=".2f", ax=ax)
        ax.set_title("Correlation Heatmap")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("There are not enough numeric columns to create a correlation heatmap.")


elif page == "Model Performance":
    st.subheader("Model Performance")

    col1, col2 = st.columns(2)
    col1.metric("Original Logistic Regression", f"{original_accuracy * 100:.2f}%")
    col2.metric("Scaled Logistic Regression", f"{scaled_accuracy * 100:.2f}%")

    accuracy_comparison = pd.DataFrame({
        "Model": ["Original Model", "Scaled Model"],
        "Accuracy (%)": [original_accuracy * 100, scaled_accuracy * 100]
    })

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(
        accuracy_comparison["Model"],
        accuracy_comparison["Accuracy (%)"]
    )
    ax.set_title("Original vs Scaled Model Accuracy")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    for bar, value in zip(bars, accuracy_comparison["Accuracy (%)"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.2f}%",
            ha="center"
        )
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, original_predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Placed", "Placed"],
        yticklabels=["Not Placed", "Placed"],
        ax=ax
    )
    ax.set_xlabel("Predicted Status")
    ax.set_ylabel("Actual Status")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Report")
    report = classification_report(
        y_test,
        original_predictions,
        labels=[0, 1],
        target_names=["Not Placed", "Placed"],
        output_dict=True,
        zero_division=0
    )
    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)


elif page == "Predict Placement":
    st.subheader("Enter Student Details")
    st.write("Complete the fields below and click Predict Placement.")

    with st.form("placement_prediction_form"):
        user_values = {}

        col_left, col_right = st.columns(2)

        for index, feature in enumerate(X.columns):
            container = col_left if index % 2 == 0 else col_right

            with container:
                if feature in numeric_features:
                    series = pd.to_numeric(X[feature], errors="coerce").dropna()
                    default_value = float(series.median()) if not series.empty else 0.0
                    min_value = float(series.min()) if not series.empty else 0.0
                    max_value = float(series.max()) if not series.empty else 100.0

                    if min_value == max_value:
                        min_value -= 1.0
                        max_value += 1.0

                    user_values[feature] = st.number_input(
                        feature.replace("_", " "),
                        min_value=min_value,
                        max_value=max_value,
                        value=min(max(default_value, min_value), max_value),
                        key=f"input_{feature}"
                    )
                else:
                    options = (
                        X[feature]
                        .dropna()
                        .astype(str)
                        .value_counts()
                        .index
                        .tolist()
                    )
                    if not options:
                        options = ["Unknown"]
                    user_values[feature] = st.selectbox(
                        feature.replace("_", " "),
                        options,
                        key=f"input_{feature}"
                    )

        submitted = st.form_submit_button("Predict Placement")

    if submitted:
        student_data = pd.DataFrame([user_values], columns=X.columns)

        try:
            prediction = int(original_model.predict(student_data)[0])
            probabilities = original_model.predict_proba(student_data)[0]
            placed_probability = float(
                probabilities[list(original_model.named_steps["classifier"].classes_).index(1)]
            )

            st.subheader("Prediction Result")
            if prediction == 1:
                st.success("Congratulations! The model predicts that the student is likely to be PLACED.")
            else:
                st.warning("The model predicts that the student is likely to be NOT PLACED.")

            st.metric("Estimated placement probability", f"{placed_probability * 100:.2f}%")
            st.caption(
                "This probability is a model estimate, not a guarantee of placement."
            )
        except Exception as error:
            st.error("Prediction could not be completed.")
            st.exception(error)


st.sidebar.markdown("---")
st.sidebar.caption("Student Placement Prediction | Logistic Regression")
