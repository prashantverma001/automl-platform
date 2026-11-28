"""
==============================================================================
 No-Code Interactive AutoML & ML Diagnostic Platform (Pro Edition)
==============================================================================
 Features:
 - Classification & Regression Support
 - 6 Missing-Value Imputation Strategies (Mean, Median, Mode, Constant 0, KNN, Drop)
 - EDA Visualizations (Correlation Heatmap & Missing Value Breakdown)
 - AutoML Leaderboard (Compare All Models in 1 Click & Auto-Load #1 Winner)
 - Overfitting Detector, 2D Decision Boundary / Actual-vs-Predicted, Feature Importance
 - Live Single-Row Prediction Playground & .pkl Model Export
 - MySQL Experiment Tracking & Downloadable Markdown Report
 - Google Gemini AI Mentor & Context-Aware Chatbot
==============================================================================
 Run with:  python -m streamlit run app.py
==============================================================================
"""

import io
import json
import pickle
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.datasets import load_diabetes, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# ------------------------------------------------------------------------
# Optional third-party integrations
# ------------------------------------------------------------------------
try:
    import mysql.connector

    MYSQL_LIB_AVAILABLE = True
except ImportError:
    MYSQL_LIB_AVAILABLE = False

try:
    from google import genai
    from google.genai import types

    GEMINI_LIB_AVAILABLE = True
except ImportError:
    GEMINI_LIB_AVAILABLE = False


# ==========================================================================
# PAGE CONFIG
# ==========================================================================
st.set_page_config(
    page_title="AutoML & ML Diagnostic Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stAppDeployButton {display: none;}
    </style>
    """,
    unsafe_allow_html=True,
)
# ==========================================================================
# SESSION STATE INITIALIZATION
# ==========================================================================
DEFAULT_STATE = {
    "trained": False,
    "task_type": "Classification",
    "model": None,
    "model_name": None,
    "hyperparams": {},
    "dataset_name": None,
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "train_preds": None,
    "test_preds": None,
    "metrics": {},
    "feature_names": None,
    "class_names": None,
    "prep_bundle": None,
    "leaderboard_df": None,
    "last_ai_insight": "",
    "chat_history": [],
    "df": None,
    "mysql_history_df": None,
    "mysql_config": {
        "host": "localhost",
        "port": 3306,
        "user": "root",
        "password": "",
        "database": "ml_playground_db",
    },
    "gemini_api_key": "",
}
for key, val in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ==========================================================================
# SECTION A: DATA INGESTION & LEAK-FREE PREPROCESSING
# ==========================================================================
@st.cache_data(show_spinner=False)
def load_builtin_dataset(name: str) -> pd.DataFrame:
    """Load built-in demo datasets without duplicate target columns."""
    if name == "Iris (Classification)":
        data = load_iris(as_frame=True)
        df = data.data.copy()
        mapping = {i: str(cls) for i, cls in enumerate(data.target_names)}
        df["target"] = pd.Series(data.target).map(mapping)
        return df
    elif name == "Wine (Classification)":
        data = load_wine(as_frame=True)
        df = data.data.copy()
        mapping = {i: str(cls) for i, cls in enumerate(data.target_names)}
        df["target"] = pd.Series(data.target).map(mapping)
        return df
    elif name == "Diabetes Progression (Regression)":
        data = load_diabetes(as_frame=True)
        df = data.data.copy()
        df["target"] = data.target
        return df
    else:
        raise ValueError(f"Unknown builtin dataset: {name}")


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    filename = uploaded_file.name.lower()
    if filename.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    elif filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Please upload a .csv, .xlsx, or .xls file.")


def prepare_and_split_data(
    df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    task_type: str,
    impute_strategy: str,
    test_size_pct: int,
    max_categories: int = 20,
):
    """
    Leak-free preprocessing supporting 6 imputation modes and both Classification & Regression.
    Returns processed arrays plus a preprocessing bundle for live single-row inference.
    """
    work_df = df[feature_cols + [target_col]].copy()
    work_df = work_df.dropna(subset=[target_col])

    # Option: Drop all rows containing any missing feature values
    if impute_strategy == "drop_rows":
        work_df = work_df.dropna(subset=feature_cols)

    if len(work_df) < 10:
        raise ValueError("Not enough valid rows after cleaning (need at least 10 rows).")

    X_raw = work_df[feature_cols].copy()
    y_raw = work_df[target_col]

    # Target encoding depending on task type
    if task_type == "Classification":
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_raw.astype(str))
        class_names = [str(c) for c in label_encoder.classes_]
        if len(class_names) < 2:
            raise ValueError("Classification target must have at least 2 distinct classes.")
    else:
        label_encoder = None
        class_names = None
        y_encoded = pd.to_numeric(y_raw, errors="coerce").to_numpy()
        if np.isnan(y_encoded).any():
            raise ValueError("Regression target column must contain only numeric values.")

    numeric_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
    raw_cat_cols = [c for c in X_raw.columns if c not in numeric_cols]

    dropped_cols = []
    categorical_cols = []
    for col in raw_cat_cols:
        if X_raw[col].nunique(dropna=True) > max_categories:
            dropped_cols.append(col)
        else:
            categorical_cols.append(col)

    usable_cols = numeric_cols + categorical_cols
    if not usable_cols:
        raise ValueError("No usable feature columns left after filtering high-cardinality columns.")
    X_raw = X_raw[usable_cols]

    # Stratify only for classification when every class has >= 2 samples
    use_stratify = None
    if task_type == "Classification":
        _, counts = np.unique(y_encoded, return_counts=True)
        if np.all(counts >= 2):
            use_stratify = y_encoded

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_raw,
        y_encoded,
        test_size=test_size_pct / 100.0,
        random_state=42,
        stratify=use_stratify,
    )

    X_train_df = X_train_df.copy()
    X_test_df = X_test_df.copy()

    # Numeric Imputation (fit ONLY on X_train)
    num_imputer = None
    if numeric_cols:
        if impute_strategy == "knn":
            num_imputer = KNNImputer(n_neighbors=min(5, max(1, len(X_train_df) - 1)))
        elif impute_strategy == "constant_zero":
            num_imputer = SimpleImputer(strategy="constant", fill_value=0)
        elif impute_strategy in ("mean", "median", "most_frequent"):
            num_imputer = SimpleImputer(strategy=impute_strategy)
        else:
            num_imputer = SimpleImputer(strategy="median")

        X_train_df[numeric_cols] = num_imputer.fit_transform(X_train_df[numeric_cols])
        X_test_df[numeric_cols] = num_imputer.transform(X_test_df[numeric_cols])

    # Categorical Imputation + One-Hot Encoding (fit ONLY on X_train)
    cat_imputer = None
    if categorical_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        X_train_df[categorical_cols] = cat_imputer.fit_transform(X_train_df[categorical_cols])
        X_test_df[categorical_cols] = cat_imputer.transform(X_test_df[categorical_cols])

        X_train_enc = pd.get_dummies(X_train_df, columns=categorical_cols, drop_first=False, dtype=float)
        X_test_enc = pd.get_dummies(X_test_df, columns=categorical_cols, drop_first=False, dtype=float)
        X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0.0)
    else:
        X_train_enc = X_train_df.astype(float)
        X_test_enc = X_test_df.astype(float)

    encoded_columns = X_train_enc.columns.tolist()

    # Standard Scaling (fit ONLY on X_train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc)
    X_test_scaled = scaler.transform(X_test_enc)

    # Save metadata for live single-row inference later
    col_defaults = {}
    col_options = {}
    for col in numeric_cols:
        col_defaults[col] = float(X_raw[col].median()) if not X_raw[col].dropna().empty else 0.0
    for col in categorical_cols:
        opts = sorted(X_raw[col].dropna().astype(str).unique().tolist())
        col_options[col] = opts if opts else ["Unknown"]

    prep_bundle = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "num_imputer": num_imputer,
        "cat_imputer": cat_imputer,
        "encoded_columns": encoded_columns,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "col_defaults": col_defaults,
        "col_options": col_options,
    }

    return X_train_scaled, X_test_scaled, y_train, y_test, encoded_columns, class_names, dropped_cols, prep_bundle


def transform_single_row(input_dict: dict, prep_bundle: dict) -> np.ndarray:
    """Transform one user-entered row safely using the fitted training pipeline."""
    clean_dict = {}
    for col in prep_bundle["numeric_cols"]:
        val = input_dict.get(col)
        clean_dict[col] = prep_bundle["col_defaults"][col] if val is None else float(val)
    for col in prep_bundle["categorical_cols"]:
        clean_dict[col] = input_dict.get(col)

    row_df = pd.DataFrame([clean_dict])
    numeric_cols = prep_bundle["numeric_cols"]
    categorical_cols = prep_bundle["categorical_cols"]

    if numeric_cols and prep_bundle["num_imputer"] is not None:
        row_df[numeric_cols] = prep_bundle["num_imputer"].transform(row_df[numeric_cols])

    if categorical_cols:
        if prep_bundle["cat_imputer"] is not None:
            row_df[categorical_cols] = prep_bundle["cat_imputer"].transform(row_df[categorical_cols])
        row_enc = pd.get_dummies(row_df, columns=categorical_cols, drop_first=False, dtype=float)
        row_enc = row_enc.reindex(columns=prep_bundle["encoded_columns"], fill_value=0.0)
    else:
        row_enc = row_df[prep_bundle["encoded_columns"]].astype(float)

    return prep_bundle["scaler"].transform(row_enc)


# ==========================================================================
# SECTION B: DYNAMIC MACHINE LEARNING ENGINE (CLASSIFICATION & REGRESSION)
# ==========================================================================
CLASSIFICATION_MODELS = {
    "Decision Tree": DecisionTreeClassifier,
    "Random Forest": RandomForestClassifier,
    "Support Vector Machine (SVM)": SVC,
    "K-Nearest Neighbors (KNN)": KNeighborsClassifier,
    "Logistic Regression": LogisticRegression,
}

REGRESSION_MODELS = {
    "Decision Tree Regressor": DecisionTreeRegressor,
    "Random Forest Regressor": RandomForestRegressor,
    "Support Vector Regressor (SVR)": SVR,
    "K-Nearest Neighbors Regressor": KNeighborsRegressor,
    "Linear Regression": LinearRegression,
    "Ridge Regression": Ridge,
}


def get_default_params(model_name: str) -> dict:
    """Default hyperparameters used by the AutoML multi-model benchmark."""
    defaults = {
        "Decision Tree": {"max_depth": 5, "random_state": 42},
        "Random Forest": {"n_estimators": 100, "max_depth": 8, "random_state": 42},
        "Support Vector Machine (SVM)": {"C": 1.0, "kernel": "rbf", "probability": True, "random_state": 42},
        "K-Nearest Neighbors (KNN)": {"n_neighbors": 5},
        "Logistic Regression": {"C": 1.0, "max_iter": 500, "random_state": 42},
        "Decision Tree Regressor": {"max_depth": 5, "random_state": 42},
        "Random Forest Regressor": {"n_estimators": 100, "max_depth": 8, "random_state": 42},
        "Support Vector Regressor (SVR)": {"C": 1.0, "kernel": "rbf"},
        "K-Nearest Neighbors Regressor": {"n_neighbors": 5},
        "Linear Regression": {},
        "Ridge Regression": {"alpha": 1.0, "random_state": 42},
    }
    return defaults.get(model_name, {}).copy()


def render_hyperparam_controls(model_name: str) -> dict:
    params = {}
    st.sidebar.markdown("#### ⚙️ Hyperparameters")

    if model_name in ("Decision Tree", "Decision Tree Regressor"):
        params["max_depth"] = st.sidebar.slider("max_depth", 1, 30, 5)
        params["min_samples_split"] = st.sidebar.slider("min_samples_split", 2, 20, 2)
        if model_name == "Decision Tree":
            params["criterion"] = st.sidebar.selectbox("criterion", ["gini", "entropy", "log_loss"])
        else:
            params["criterion"] = st.sidebar.selectbox("criterion", ["squared_error", "friedman_mse", "absolute_error"])
        params["random_state"] = 42

    elif model_name in ("Random Forest", "Random Forest Regressor"):
        params["n_estimators"] = st.sidebar.slider("n_estimators", 10, 500, 100, step=10)
        params["max_depth"] = st.sidebar.slider("max_depth", 1, 30, 8)
        params["min_samples_split"] = st.sidebar.slider("min_samples_split", 2, 20, 2)
        params["random_state"] = 42

    elif model_name in ("Support Vector Machine (SVM)", "Support Vector Regressor (SVR)"):
        params["C"] = st.sidebar.slider("C (Regularization)", 0.01, 10.0, 1.0, step=0.01)
        params["kernel"] = st.sidebar.selectbox("kernel", ["rbf", "linear", "poly", "sigmoid"])
        if params["kernel"] == "poly":
            params["degree"] = st.sidebar.slider("degree", 2, 6, 3)
        params["gamma"] = st.sidebar.selectbox("gamma", ["scale", "auto"])
        if model_name == "Support Vector Machine (SVM)":
            params["probability"] = True
            params["random_state"] = 42

    elif model_name in ("K-Nearest Neighbors (KNN)", "K-Nearest Neighbors Regressor"):
        params["n_neighbors"] = st.sidebar.slider("n_neighbors", 1, 30, 5)
        params["weights"] = st.sidebar.selectbox("weights", ["uniform", "distance"])
        params["p"] = st.sidebar.selectbox("p (1=Manhattan, 2=Euclidean)", [1, 2])

    elif model_name == "Logistic Regression":
        params["C"] = st.sidebar.slider("C (Inverse Regularization)", 0.01, 10.0, 1.0, step=0.01)
        params["max_iter"] = st.sidebar.slider("max_iter", 100, 2000, 500, step=100)
        params["solver"] = st.sidebar.selectbox("solver", ["lbfgs", "liblinear", "saga"])
        params["random_state"] = 42

    elif model_name == "Ridge Regression":
        params["alpha"] = st.sidebar.slider("alpha (Regularization)", 0.01, 20.0, 1.0, step=0.05)
        params["random_state"] = 42

    return params


def train_selected_model(task_type: str, model_name: str, params: dict, X_train, X_test, y_train, y_test):
    registry = CLASSIFICATION_MODELS if task_type == "Classification" else REGRESSION_MODELS
    model_cls = registry[model_name]
    run_params = params.copy()

    if "K-Nearest Neighbors" in model_name and run_params.get("n_neighbors", 5) > len(X_train):
        run_params["n_neighbors"] = max(1, len(X_train))

    # Disable SVC probability calibration if any training class has < 5 samples
    if model_name == "Support Vector Machine (SVM)" and run_params.get("probability"):
        _, cls_counts = np.unique(y_train, return_counts=True)
        if np.min(cls_counts) < 5:
            run_params["probability"] = False

    model = model_cls(**run_params)
    model.fit(X_train, y_train)

    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    if task_type == "Classification":
        metrics = {
            "train_score": float(accuracy_score(y_train, train_preds)),
            "test_score": float(accuracy_score(y_test, test_preds)),
            "precision": float(precision_score(y_test, test_preds, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_test, test_preds, average="weighted", zero_division=0)),
            "f1": float(f1_score(y_test, test_preds, average="weighted", zero_division=0)),
        }
    else:
        metrics = {
            "train_score": float(r2_score(y_train, train_preds)),
            "test_score": float(r2_score(y_test, test_preds)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, test_preds))),
            "mae": float(mean_absolute_error(y_test, test_preds)),
        }

    return {"model": model, "train_preds": train_preds, "test_preds": test_preds, "metrics": metrics}


def run_automl_benchmark(task_type: str, X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """Train all models for the chosen task type and return a ranked leaderboard."""
    registry = CLASSIFICATION_MODELS if task_type == "Classification" else REGRESSION_MODELS
    rows = []
    for m_name in registry:
        try:
            res = train_selected_model(task_type, m_name, get_default_params(m_name), X_train, X_test, y_train, y_test)
            m = res["metrics"]
            if task_type == "Classification":
                rows.append(
                    {
                        "Model": m_name,
                        "Train Accuracy": round(m["train_score"], 4),
                        "Test Accuracy": round(m["test_score"], 4),
                        "F1-Score": round(m["f1"], 4),
                        "Overfit Gap": round(m["train_score"] - m["test_score"], 4),
                    }
                )
            else:
                rows.append(
                    {
                        "Model": m_name,
                        "Train R²": round(m["train_score"], 4),
                        "Test R²": round(m["test_score"], 4),
                        "RMSE": round(m["rmse"], 4),
                        "MAE": round(m["mae"], 4),
                    }
                )
        except Exception:
            continue

    df_lb = pd.DataFrame(rows)
    sort_col = "Test Accuracy" if task_type == "Classification" else "Test R²"
    if not df_lb.empty:
        df_lb = df_lb.sort_values(by=sort_col, ascending=False).reset_index(drop=True)
        df_lb.index = df_lb.index + 1
    return df_lb


# ==========================================================================
# SECTION C: INTERACTIVE DIAGNOSTIC VISUALIZATIONS (PLOTLY)
# ==========================================================================
def plot_train_vs_test_score(train_score: float, test_score: float, metric_label: str):
    gap = train_score - test_score
    fig = go.Figure(
        data=[
            go.Bar(
                x=[f"Train {metric_label}", f"Test {metric_label}"],
                y=[train_score, test_score],
                marker_color=["#4C78A8", "#F58518"],
                text=[f"{train_score:.3f}", f"{test_score:.3f}"],
                textposition="outside",
            )
        ]
    )
    y_min = min(0.0, train_score - 0.1, test_score - 0.1)
    fig.update_layout(
        title=f"Overfitting / Underfitting Detector ({metric_label})",
        yaxis=dict(title=metric_label, range=[y_min, 1.12]),
        showlegend=False,
        height=400,
    )
    return fig, gap


def plot_decision_boundary(model_name: str, params: dict, X_train, y_train, X_test, y_test, class_names: list):
    X_all = np.vstack([X_train, X_test]).astype(float)
    y_all = np.concatenate([y_train, y_test])

    if len(np.unique(y_train)) < 2:
        raise ValueError("Training split has fewer than 2 classes.")

    if X_all.shape[1] > 2:
        pca = PCA(n_components=2, random_state=42)
        X_train_2d = pca.fit_transform(X_train.astype(float))
        X_all_2d = pca.transform(X_all)
        explained = np.nan_to_num(pca.explained_variance_ratio_.sum())
        axis_note = f"(PCA — {explained * 100:.1f}% variance)"
    elif X_all.shape[1] == 2:
        X_train_2d = X_train.astype(float)
        X_all_2d = X_all
        axis_note = ""
    else:
        X_train_2d = np.hstack([X_train.astype(float), np.zeros((X_train.shape[0], 1))])
        X_all_2d = np.hstack([X_all, np.zeros((X_all.shape[0], 1))])
        axis_note = "(1D padded)"

    model_cls = CLASSIFICATION_MODELS[model_name]
    viz_params = {k: v for k, v in params.items() if k != "probability"}
    if "K-Nearest Neighbors" in model_name and viz_params.get("n_neighbors", 5) > len(X_train_2d):
        viz_params["n_neighbors"] = max(1, len(X_train_2d))

    viz_model = model_cls(**viz_params)
    viz_model.fit(X_train_2d, y_train)

    x_min, x_max = float(X_all_2d[:, 0].min()) - 1.0, float(X_all_2d[:, 0].max()) + 1.0
    y_min, y_max = float(X_all_2d[:, 1].min()) - 1.0, float(X_all_2d[:, 1].max()) + 1.0
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 160), np.linspace(y_min, y_max, 160))
    Z = viz_model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=np.linspace(x_min, x_max, 160),
            y=np.linspace(y_min, y_max, 160),
            z=Z,
            showscale=False,
            opacity=0.35,
            colorscale="Portland",
            contours=dict(coloring="heatmap"),
            line=dict(width=0),
        )
    )
    for class_idx in np.unique(y_all):
        mask = y_all == class_idx
        label = class_names[class_idx] if class_idx < len(class_names) else str(class_idx)
        fig.add_trace(
            go.Scatter(
                x=X_all_2d[mask, 0],
                y=X_all_2d[mask, 1],
                mode="markers",
                name=label,
                marker=dict(size=8, line=dict(width=1, color="white")),
            )
        )
    fig.update_layout(title=f"2D Decision Boundary {axis_note}", xaxis_title="PC 1", yaxis_title="PC 2", height=480)
    return fig


def plot_actual_vs_predicted(y_true, y_pred):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=y_true, y=y_pred, mode="markers", name="Predictions", marker=dict(size=8, color="#4C78A8", opacity=0.75))
    )
    min_val = float(min(np.min(y_true), np.min(y_pred)))
    max_val = float(max(np.max(y_true), np.max(y_pred)))
    fig.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color="#E45756", dash="dash"),
        )
    )
    fig.update_layout(
        title="Actual vs. Predicted Values (Test Set)",
        xaxis_title="Actual Value",
        yaxis_title="Predicted Value",
        height=480,
    )
    return fig


def plot_feature_importance(model, feature_names: list):
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]
    sorted_features = [feature_names[i] for i in order]
    sorted_importances = importances[order]

    fig = go.Figure(
        go.Bar(x=sorted_importances[::-1], y=sorted_features[::-1], orientation="h", marker_color="#54A24B")
    )
    fig.update_layout(title="Feature Importance", xaxis_title="Importance", height=max(400, 25 * len(feature_names)))
    return fig


def plot_confusion_matrix_heatmap(y_true, y_pred, class_names: list):
    labels_idx = list(range(len(class_names))) if class_names else None
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    labels = class_names if class_names else [str(i) for i in range(cm.shape[0])]
    fig = px.imshow(
        cm,
        text_auto=True,
        x=labels,
        y=labels,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted", y="Actual", color="Count"),
    )
    fig.update_layout(title="Confusion Matrix (Test Set)", height=480)
    return fig


# ==========================================================================
# SECTION D: MYSQL DATABASE INTEGRATION
# ==========================================================================
def get_mysql_connection(config: dict):
    if not MYSQL_LIB_AVAILABLE:
        raise RuntimeError("mysql-connector-python is not installed.")
    return mysql.connector.connect(
        host=config["host"],
        port=int(config["port"]),
        user=config["user"],
        password=config["password"],
        database=config["database"],
        connection_timeout=5,
    )


def ensure_database_and_table(config: dict):
    if not MYSQL_LIB_AVAILABLE:
        raise RuntimeError("mysql-connector-python is not installed.")
    db_name = "".join(ch for ch in config["database"] if ch.isalnum() or ch == "_")
    if not db_name:
        raise ValueError("Invalid database name.")

    root_conn = mysql.connector.connect(
        host=config["host"],
        port=int(config["port"]),
        user=config["user"],
        password=config["password"],
        connection_timeout=5,
    )
    cursor = root_conn.cursor()
    cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}`")
    root_conn.commit()
    cursor.close()
    root_conn.close()

    conn = get_mysql_connection({**config, "database": db_name})
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS experiment_logs (
            id INT AUTO_INCREMENT PRIMARY KEY,
            timestamp DATETIME NOT NULL,
            dataset_name VARCHAR(255),
            model_name VARCHAR(255),
            hyperparameters TEXT,
            train_accuracy FLOAT,
            test_accuracy FLOAT
        )
        """
    )
    conn.commit()
    cursor.close()
    conn.close()


def save_experiment_log(config: dict, dataset_name: str, model_name: str, hyperparams: dict, train_score: float, test_score: float):
    conn = get_mysql_connection(config)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO experiment_logs
            (timestamp, dataset_name, model_name, hyperparameters, train_accuracy, test_accuracy)
        VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (datetime.now(), dataset_name, model_name, json.dumps(hyperparams), float(train_score), float(test_score)),
    )
    conn.commit()
    cursor.close()
    conn.close()


def fetch_experiment_logs(config: dict) -> pd.DataFrame:
    conn = get_mysql_connection(config)
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        "SELECT id, timestamp, dataset_name, model_name, hyperparameters, train_accuracy, test_accuracy "
        "FROM experiment_logs ORDER BY timestamp DESC LIMIT 200"
    )
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return pd.DataFrame(rows)


# ==========================================================================
# SECTION E: GENERATIVE AI SUITE (GOOGLE GENAI SDK)
# ==========================================================================
GEMINI_MODEL_ID = "gemini-3.8-flash"



def get_gemini_client(api_key: str):
    if not GEMINI_LIB_AVAILABLE:
        raise RuntimeError("google-genai is not installed. Run: python -m pip install google-genai")
    if not api_key:
        raise RuntimeError("No Gemini API key provided.")
    return genai.Client(api_key=api_key)


def build_state_context() -> str:
    if not st.session_state.trained:
        return "No model has been trained yet."
    ctx = {
        "task_type": st.session_state.task_type,
        "dataset_name": st.session_state.dataset_name,
        "model_name": st.session_state.model_name,
        "hyperparameters": st.session_state.hyperparams,
        "num_features": len(st.session_state.feature_names or []),
        "feature_names": st.session_state.feature_names,
        "class_names": st.session_state.class_names,
        "metrics": {k: round(v, 4) for k, v in st.session_state.metrics.items()},
    }
    return json.dumps(ctx, indent=2)


def get_ai_insights(api_key: str) -> str:
    client = get_gemini_client(api_key)
    context = build_state_context()
    prompt = f"""You are an expert Machine Learning mentor reviewing a training run.
Here is the current experiment state (JSON):
{context}

Please provide, in a friendly but technically precise tone:
1. A plain-language explanation of how well this model performed.
2. A diagnosis of whether the model shows signs of overfitting, underfitting, or is well-balanced (compare train vs test score).
3. Two to four concrete suggestions for hyperparameter adjustments or preprocessing changes to improve this dataset/model combination.

Keep the response well-structured with short headers and bullet points. Do not repeat raw JSON."""
    response = client.models.generate_content(model=GEMINI_MODEL_ID, contents=prompt)
    return response.text


def get_chat_response(api_key: str, user_message: str, history: list) -> str:
    client = get_gemini_client(api_key)
    context = build_state_context()
    
    # Purani chat ko simple text format mein jodne ke liye
    past_turns = "\n".join(
        f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}"
        for t in history
        if t.get("content") and not str(t["content"]).startswith(("❌", "⚠️"))
    )

    prompt = (
        "You are a helpful Machine Learning assistant embedded inside an interactive AutoML Streamlit app.\n"
        f"Current App State:\n{context}\n\n"
        f"Previous Conversation:\n{past_turns}\n\n"
        f"User Question: {user_message}"
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL_ID,
        contents=prompt,
    )
    return response.text or "⚠️ Empty response from Gemini."

def build_markdown_report() -> str:
    metrics_lines = "\n".join([f"- **{k}**: `{v:.4f}`" for k, v in st.session_state.metrics.items()])
    ai_section = st.session_state.last_ai_insight or "_AI Insights were not generated for this run._"
    return f"""# AutoML Experiment Report
- **Generated at:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- **Task Type:** {st.session_state.task_type}
- **Dataset:** {st.session_state.dataset_name}
- **Model:** {st.session_state.model_name}
- **Hyperparameters:** `{json.dumps(st.session_state.hyperparams)}`

## Evaluation Metrics
{metrics_lines}

## AI Mentor Insights
{ai_section}
"""


# ==========================================================================
# UI: HEADER
# ==========================================================================
st.title("🧠 No-Code AutoML & ML Diagnostic Platform")
st.caption(
    "Upload data, explore correlations, benchmark multiple ML models in 1 click, "
    "make live predictions, and get Gemini AI insights."
)

# ==========================================================================
# SIDEBAR: 1) DATA SOURCE
# ==========================================================================
st.sidebar.header("1️⃣ Data Source")
data_source = st.sidebar.radio("Choose a data source", ["Use built-in dataset", "Upload your own file"])

df = None
dataset_name = None

if data_source == "Upload your own file":
    uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
    if uploaded_file is not None:
        try:
            df = read_uploaded_file(uploaded_file)
            dataset_name = uploaded_file.name
        except Exception as e:
            st.sidebar.error(f"❌ Failed to read file: {e}")
else:
    builtin_choice = st.sidebar.selectbox(
        "Built-in dataset",
        ["Iris (Classification)", "Wine (Classification)", "Diabetes Progression (Regression)"],
    )
    df = load_builtin_dataset(builtin_choice)
    dataset_name = builtin_choice

if df is not None:
    if st.session_state.dataset_name != dataset_name:
        st.session_state.trained = False
        st.session_state.leaderboard_df = None
        st.session_state.last_ai_insight = ""
    st.session_state.df = df
    st.session_state.dataset_name = dataset_name

# ==========================================================================
# MAIN: DATA PREVIEW & EDA
# ==========================================================================
if st.session_state.df is not None:
    df = st.session_state.df

    st.subheader("📊 Dataset Overview & Exploratory Data Analysis (EDA)")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Rows", df.shape[0])
    col_b.metric("Columns", df.shape[1])
    col_c.metric("Missing Cells", int(df.isnull().sum().sum()))
    col_d.metric("Duplicate Rows", int(df.duplicated().sum()))

    tab_preview, tab_missing, tab_corr = st.tabs(["🔍 Data Preview", "🧩 Missing Values", "🔥 Correlation Heatmap"])
    with tab_preview:
        st.dataframe(df.head(15), width="stretch")
    with tab_missing:
        missing_df = df.isnull().sum().reset_index()
        missing_df.columns = ["Column", "Missing Count"]
        missing_df["Missing %"] = (missing_df["Missing Count"] / max(1, len(df)) * 100).round(2)
        st.dataframe(missing_df, width="stretch")
    with tab_corr:
        num_df = df.select_dtypes(include=[np.number])
        num_df = num_df.loc[:, num_df.nunique(dropna=True) > 1]
        if num_df.shape[1] >= 2:
            corr_fig = px.imshow(
                num_df.corr(),
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Feature Correlation Matrix",
            )
            st.plotly_chart(corr_fig, width="stretch")
        else:
            st.info("Need at least 2 varying numeric columns to plot a correlation heatmap.")

    # ----------------------------------------------------------------
    # SIDEBAR: 2) PROBLEM TYPE, TARGET & PREPROCESSING
    # ----------------------------------------------------------------
    st.sidebar.header("2️⃣ Target & Preprocessing")
    all_columns = df.columns.tolist()
    target_col = st.sidebar.selectbox("🎯 Target Column (y)", all_columns, index=len(all_columns) - 1)

    auto_is_reg = pd.api.types.is_float_dtype(df[target_col]) or (
        pd.api.types.is_numeric_dtype(df[target_col]) and df[target_col].nunique() > 15
    )
    task_type = st.sidebar.radio(
        "📌 Problem Type",
        ["Classification", "Regression"],
        index=1 if auto_is_reg else 0,
    )

    feature_candidates = [c for c in all_columns if c != target_col]
    feature_cols = st.sidebar.multiselect("🧬 Feature Columns (X)", feature_candidates, default=feature_candidates)

    impute_options = {
        "mean": "Mean (Average for numbers)",
        "median": "Median (Middle value - best for outliers)",
        "most_frequent": "Mode (Most frequent value)",
        "constant_zero": "Constant (Fill missing numbers with 0)",
        "knn": "KNN Imputer (Smart neighbor-based estimate)",
        "drop_rows": "Drop Rows (Remove rows with missing values)",
    }
    impute_strategy = st.sidebar.selectbox(
        "🧹 Missing-Value Imputation Strategy",
        options=list(impute_options.keys()),
        format_func=lambda k: impute_options[k],
    )

    # ----------------------------------------------------------------
    # SIDEBAR: 3) MODEL CONFIGURATION
    # ----------------------------------------------------------------
    st.sidebar.header("3️⃣ Model Configuration")
    model_registry = CLASSIFICATION_MODELS if task_type == "Classification" else REGRESSION_MODELS
    model_name = st.sidebar.selectbox("Choose Model", list(model_registry.keys()))
    hyperparams = render_hyperparam_controls(model_name)

    test_size_pct = st.sidebar.slider("Test set size (%)", 10, 50, 20, step=5)

    train_clicked = st.sidebar.button("🚀 Train Selected Model", type="primary", width="stretch")
    benchmark_clicked = st.sidebar.button("⚡ Compare All Models (AutoML)", width="stretch")

    # ----------------------------------------------------------------
    # TRAINING / BENCHMARK EXECUTION
    # ----------------------------------------------------------------
    if train_clicked or benchmark_clicked:
        if not feature_cols:
            st.error("⚠️ Please select at least one feature column.")
        else:
            try:
                with st.spinner("Preprocessing data and training..."):
                    (
                        X_train,
                        X_test,
                        y_train,
                        y_test,
                        feature_names,
                        class_names,
                        dropped_cols,
                        prep_bundle,
                    ) = prepare_and_split_data(df, feature_cols, target_col, task_type, impute_strategy, test_size_pct)

                    results = train_selected_model(task_type, model_name, hyperparams, X_train, X_test, y_train, y_test)

                    if benchmark_clicked:
                        lb_df = run_automl_benchmark(task_type, X_train, X_test, y_train, y_test)
                        st.session_state.leaderboard_df = lb_df
                        if not lb_df.empty:
                            best_model_name = lb_df.iloc[0]["Model"]
                            best_params = get_default_params(best_model_name)
                            results = train_selected_model(
                                task_type, best_model_name, best_params, X_train, X_test, y_train, y_test
                            )
                            model_name = best_model_name
                            hyperparams = best_params

                if dropped_cols:
                    st.warning(
                        f"⚠️ Skipped high-cardinality text columns (>20 unique values): {', '.join(dropped_cols)}"
                    )

                st.session_state.trained = True
                st.session_state.task_type = task_type
                st.session_state.model = results["model"]
                st.session_state.model_name = model_name
                st.session_state.hyperparams = hyperparams
                st.session_state.X_train, st.session_state.X_test = X_train, X_test
                st.session_state.y_train, st.session_state.y_test = y_train, y_test
                st.session_state.train_preds = results["train_preds"]
                st.session_state.test_preds = results["test_preds"]
                st.session_state.metrics = results["metrics"]
                st.session_state.feature_names = feature_names
                st.session_state.class_names = class_names
                st.session_state.prep_bundle = prep_bundle
                st.session_state.last_ai_insight = ""

                st.success(f"✅ Training complete! Active model: **{model_name}**")
            except Exception as e:
                st.error(f"❌ Training failed: {e}")
                st.code(traceback.format_exc())

    # ----------------------------------------------------------------
    # AUTOML LEADERBOARD (IF RUN)
    # ----------------------------------------------------------------
    if st.session_state.leaderboard_df is not None and not st.session_state.leaderboard_df.empty:
        st.divider()
        st.subheader("🏆 AutoML Model Leaderboard (All Models Compared)")
        st.dataframe(st.session_state.leaderboard_df, width="stretch")

    # ----------------------------------------------------------------
    # RESULTS DASHBOARD
    # ----------------------------------------------------------------
    if st.session_state.trained:
        st.divider()
        st.subheader(
            f"📈 Results — {st.session_state.model_name} ({st.session_state.task_type}) on {st.session_state.dataset_name}"
        )

        m = st.session_state.metrics
        if st.session_state.task_type == "Classification":
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Train Accuracy", f"{m['train_score']:.3f}")
            c2.metric("Test Accuracy", f"{m['test_score']:.3f}")
            c3.metric("Precision", f"{m['precision']:.3f}")
            c4.metric("Recall", f"{m['recall']:.3f}")
            c5.metric("F1-Score", f"{m['f1']:.3f}")
            metric_label = "Accuracy"
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Train R² Score", f"{m['train_score']:.3f}")
            c2.metric("Test R² Score", f"{m['test_score']:.3f}")
            c3.metric("RMSE (Error)", f"{m['rmse']:.3f}")
            c4.metric("MAE (Error)", f"{m['mae']:.3f}")
            metric_label = "R² Score"

        # Overfitting / Underfitting Detector
        fig_score, gap = plot_train_vs_test_score(m["train_score"], m["test_score"], metric_label)
        st.plotly_chart(fig_score, width="stretch")

        if gap > 0.15:
            st.warning(
                f"⚠️ **Possible Overfitting Detected!** Train {metric_label} exceeds Test {metric_label} by "
                f"{gap:.3f}. Try lowering `max_depth` or increasing regularization."
            )
        elif m["train_score"] < 0.6 and m["test_score"] < 0.6:
            st.info(
                f"ℹ️ Both Train and Test {metric_label} are low — possible **underfitting**. "
                "Try a more flexible model or additional features."
            )
        else:
            st.success(f"✅ Train/Test {metric_label} gap looks healthy.")

        # Diagnostic Plots
        col_left, col_right = st.columns(2)
        with col_left:
            if st.session_state.task_type == "Classification":
                try:
                    fig_boundary = plot_decision_boundary(
                        st.session_state.model_name,
                        st.session_state.hyperparams,
                        st.session_state.X_train,
                        st.session_state.y_train,
                        st.session_state.X_test,
                        st.session_state.y_test,
                        st.session_state.class_names,
                    )
                    st.plotly_chart(fig_boundary, width="stretch")
                except Exception as e:
                    st.info(f"Decision boundary unavailable: {e}")
            else:
                fig_reg = plot_actual_vs_predicted(st.session_state.y_test, st.session_state.test_preds)
                st.plotly_chart(fig_reg, width="stretch")

        with col_right:
            model = st.session_state.model
            if hasattr(model, "feature_importances_"):
                st.plotly_chart(plot_feature_importance(model, st.session_state.feature_names), width="stretch")
            elif st.session_state.task_type == "Classification":
                st.plotly_chart(
                    plot_confusion_matrix_heatmap(
                        st.session_state.y_test, st.session_state.test_preds, st.session_state.class_names
                    ),
                    width="stretch",
                )
            elif hasattr(model, "coef_"):
                coefs = np.ravel(model.coef_)
                if len(coefs) == len(st.session_state.feature_names):
                    order = np.argsort(np.abs(coefs))[::-1]
                    fig_coef = go.Figure(
                        go.Bar(
                            x=[coefs[i] for i in order][::-1],
                            y=[st.session_state.feature_names[i] for i in order][::-1],
                            orientation="h",
                            marker_color="#4C78A8",
                        )
                    )
                    fig_coef.update_layout(title="Linear Model Coefficients", height=450)
                    st.plotly_chart(fig_coef, width="stretch")

        if st.session_state.task_type == "Classification":
            with st.expander("🔢 Confusion Matrix (Test Set)"):
                st.plotly_chart(
                    plot_confusion_matrix_heatmap(
                        st.session_state.y_test, st.session_state.test_preds, st.session_state.class_names
                    ),
                    width="stretch",
                )

        # ------------------------------------------------------------
        # LIVE SINGLE-ROW PREDICTION & MODEL EXPORT
        # ------------------------------------------------------------
        st.divider()
        st.subheader("🔮 Live Prediction & Model Export")

        tab_predict, tab_export = st.tabs(["🎯 Test Custom Input (Single Prediction)", "📦 Download Model & Report"])

        with tab_predict:
            bundle = st.session_state.prep_bundle
            if bundle:
                with st.form("live_predict_form"):
                    st.caption("Enter feature values below to test your trained model on a brand-new sample:")
                    user_inputs = {}
                    cols_grid = st.columns(3)
                    all_input_cols = bundle["numeric_cols"] + bundle["categorical_cols"]

                    for idx, col in enumerate(all_input_cols):
                        with cols_grid[idx % 3]:
                            if col in bundle["numeric_cols"]:
                                user_inputs[col] = st.number_input(
                                    col, value=float(bundle["col_defaults"][col]), format="%.4f"
                                )
                            else:
                                user_inputs[col] = st.selectbox(col, options=bundle["col_options"][col])

                    predict_btn = st.form_submit_button("✨ Predict Now", type="primary")

                if predict_btn:
                    try:
                        X_single = transform_single_row(user_inputs, bundle)
                        raw_pred = st.session_state.model.predict(X_single)[0]
                        if st.session_state.task_type == "Classification":
                            pred_label = bundle["label_encoder"].inverse_transform([int(raw_pred)])[0]
                            st.success(f"🎯 **Predicted Class:** `{pred_label}`")
                            if hasattr(st.session_state.model, "predict_proba"):
                                try:
                                    probs = st.session_state.model.predict_proba(X_single)[0]
                                    prob_df = pd.DataFrame(
                                        {"Class": st.session_state.class_names, "Confidence (%)": np.round(probs * 100, 2)}
                                    ).sort_values(by="Confidence (%)", ascending=False)
                                    st.dataframe(prob_df, width="stretch")
                                except Exception:
                                    pass
                        else:
                            st.success(f"🎯 **Predicted Value:** `{float(raw_pred):.4f}`")
                    except Exception as e:
                        st.error(f"❌ Prediction error: {e}")

        with tab_export:
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                pkg_buffer = io.BytesIO()
                pickle.dump(
                    {
                        "model": st.session_state.model,
                        "prep_bundle": st.session_state.prep_bundle,
                        "task_type": st.session_state.task_type,
                        "model_name": st.session_state.model_name,
                    },
                    pkg_buffer,
                )
                st.download_button(
                    label="⬇️ Download Trained Model (.pkl)",
                    data=pkg_buffer.getvalue(),
                    file_name=f"{st.session_state.model_name.lower().replace(' ', '_')}_bundle.pkl",
                    mime="application/octet-stream",
                    width="stretch",
                )
            with col_dl2:
                st.download_button(
                    label="📄 Download Experiment Report (.md)",
                    data=build_markdown_report(),
                    file_name="automl_experiment_report.md",
                    mime="text/markdown",
                    width="stretch",
                )

        # ------------------------------------------------------------
        # SECTION D UI: MYSQL EXPERIMENT TRACKING
        # ------------------------------------------------------------
        st.divider()
        st.subheader("🗄️ Experiment Tracking (MySQL)")

        with st.expander("⚙️ MySQL Connection Settings"):
            c1, c2 = st.columns(2)
            st.session_state.mysql_config["host"] = c1.text_input("Host", st.session_state.mysql_config["host"])
            st.session_state.mysql_config["port"] = c2.number_input("Port", value=st.session_state.mysql_config["port"])
            st.session_state.mysql_config["user"] = c1.text_input("User", st.session_state.mysql_config["user"])
            st.session_state.mysql_config["password"] = c2.text_input(
                "Password", st.session_state.mysql_config["password"], type="password"
            )
            st.session_state.mysql_config["database"] = st.text_input(
                "Database name", st.session_state.mysql_config["database"]
            )

        if not MYSQL_LIB_AVAILABLE:
            st.info("ℹ️ `mysql-connector-python` is not installed.")
        else:
            save_col, load_col = st.columns([1, 1])
            with save_col:
                if st.button("💾 Save Experiment Log", width="stretch"):
                    try:
                        ensure_database_and_table(st.session_state.mysql_config)
                        save_experiment_log(
                            st.session_state.mysql_config,
                            st.session_state.dataset_name,
                            f"{st.session_state.model_name} ({st.session_state.task_type})",
                            st.session_state.hyperparams,
                            st.session_state.metrics["train_score"],
                            st.session_state.metrics["test_score"],
                        )
                        st.success("✅ Experiment logged to MySQL!")
                    except Exception as e:
                        st.error(f"❌ Could not save to MySQL: {e}")

            with load_col:
                if st.button("📜 Load / Refresh Past History", width="stretch"):
                    try:
                        ensure_database_and_table(st.session_state.mysql_config)
                        st.session_state.mysql_history_df = fetch_experiment_logs(st.session_state.mysql_config)
                    except Exception as e:
                        st.error(f"❌ Could not fetch history from MySQL: {e}")

            if st.session_state.mysql_history_df is not None:
                if st.session_state.mysql_history_df.empty:
                    st.info("No experiments logged yet.")
                else:
                    st.dataframe(st.session_state.mysql_history_df, width="stretch")

        # ------------------------------------------------------------
        # SECTION E UI: GENERATIVE AI SUITE (GEMINI)
        # ------------------------------------------------------------
        st.divider()
        st.subheader("🤖 Generative AI Suite (Google Gemini)")

        with st.expander("🔑 Gemini API Key"):
            key_input = st.text_input(
                "Enter your Gemini API key",
                value=st.session_state.gemini_api_key,
                type="password",
                help="Get a free key at https://aistudio.google.com/app/apikey",
            )
            st.session_state.gemini_api_key = key_input

        secret_key = ""
        try:
            secret_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            secret_key = ""
        effective_key = st.session_state.gemini_api_key or secret_key

        if not GEMINI_LIB_AVAILABLE:
            st.info("ℹ️ `google-genai` is not installed. Run `python -m pip install google-genai` to enable AI features.")
        else:
            if st.button("🤖 Generate Auto AI Insights"):
                if not effective_key:
                    st.warning("⚠️ Please enter a Gemini API key above first.")
                else:
                    try:
                        with st.spinner("Asking Gemini for insights..."):
                            insight_text = get_ai_insights(effective_key)
                            st.session_state.last_ai_insight = insight_text
                        st.markdown(insight_text)
                    except Exception as e:
                        st.error(f"❌ Gemini insight generation failed: {e}")
            elif st.session_state.last_ai_insight:
                st.markdown(st.session_state.last_ai_insight)

            st.markdown("#### 💬 Context-Aware AI Chatbot")
            for turn in st.session_state.chat_history:
                with st.chat_message(turn["role"]):
                    st.markdown(turn["content"])

            user_msg = st.chat_input("Ask about ML concepts or your current model setup...")
            if user_msg:
                st.session_state.chat_history.append({"role": "user", "content": user_msg})
                with st.chat_message("user"):
                    st.markdown(user_msg)
                if not effective_key:
                    reply = "⚠️ Please enter a Gemini API key in the section above so I can respond."
                else:
                    try:
                        reply = get_chat_response(effective_key, user_msg, st.session_state.chat_history[:-1])
                    except Exception as e:
                        reply = f"❌ Gemini chat failed: {e}"
                st.session_state.chat_history.append({"role": "assistant", "content": reply})
                with st.chat_message("assistant"):
                    st.markdown(reply)

else:
    st.info("👈 Upload a CSV/Excel file or choose a built-in dataset from the sidebar to get started.")