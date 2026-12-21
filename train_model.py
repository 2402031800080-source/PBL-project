import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from generate_dataset import create_dataset

NUMERIC_FEATURES = [
    "Hours_Studied",
    "Attendance",
    "Previous_Scores",
    "Sleep_Hours",
    "Tutoring_Sessions",
]

CATEGORICAL_FEATURES = [
    "Extracurricular_Activities",
    "Parental_Support",
    "Internet_Access",
]

TARGET_COL = "Exam_Score"


def train_and_save(
    data_path: str = "student_performance.csv",
    model_path: str = "model.joblib",
    metrics_path: str = "metrics.json",
) -> dict:
    if not Path(data_path).exists():
        create_dataset(data_path)

    df = pd.read_csv(data_path)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
        ),
    }

    results = {}
    trained_pipelines = {}
    predictions_map = {}

    for name, regressor in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", regressor),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        results[name] = {
            "R2_Score": round(float(r2_score(y_test, y_pred)), 4),
            "MAE": round(float(mean_absolute_error(y_test, y_pred)), 3),
            "RMSE": round(float(root_mean_squared_error(y_test, y_pred)), 3),
        }
        trained_pipelines[name] = pipeline
        predictions_map[name] = y_pred

    # Select best model based on R2 score
    best_model_name = max(results, key=lambda k: results[k]["R2_Score"])
    best_pipeline = trained_pipelines[best_model_name]

    # Extract feature importances from Random Forest for analytics tab
    rf_pipeline = trained_pipelines["Random Forest Regressor"]
    raw_feature_names = rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "").replace("_", " ")
        for name in raw_feature_names
    ]
    importances = rf_pipeline.named_steps["regressor"].feature_importances_
    feature_importance = sorted(
        [
            {"Feature": f, "Importance": round(float(imp), 4)}
            for f, imp in zip(clean_names, importances)
        ],
        key=lambda x: x["Importance"],
        reverse=True,
    )

    joblib.dump(best_pipeline, model_path)

    metadata = {
        "best_model": best_model_name,
        "metrics": results,
        "feature_importance": feature_importance,
        "test_actual": [round(float(v), 2) for v in y_test.tolist()],
        "test_predicted": [round(float(v), 2) for v in predictions_map[best_model_name].tolist()],
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Best Model: {best_model_name}")
    for name, m in results.items():
        print(f"  {name} -> R2: {m['R2_Score']}, MAE: {m['MAE']}, RMSE: {m['RMSE']}")

    return metadata


if __name__ == "__main__":
    train_and_save()