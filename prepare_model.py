import os
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

load_dotenv()

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
DATA_PATH = os.environ.get("DATA_PATH", "/home/mle-user/mlflow_s3_backup/data/initial_data.csv")

df = pd.read_csv(DATA_PATH)

if "total_charges" in df.columns:
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")

if "monthly_charges" in df.columns:
    df["monthly_charges"] = pd.to_numeric(df["monthly_charges"], errors="coerce")


target_col = "target"
X = df.drop(columns=[target_col])
y = df[target_col]

# 3. X_test и y_test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# 4. Сборка и обучение модели
num_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

num_pipe = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

cat_pipe = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ],
    remainder="drop",
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ]
)

model.fit(X_train, y_train)

# 5. Предсказание
threshold = 0.5
proba = model.predict_proba(X_test)[:, 1]
prediction = (proba >= threshold).astype(int)

print("Подготовка завершена. Строк в df:", len(df))
print("X_test:", X_test.shape, "| y_test:", y_test.shape)
print("prediction:", prediction.shape, "| proba:", proba.shape)

metrics = {}

_, err1, _, err2 = confusion_matrix(y_test, prediction).ravel()
auc = roc_auc_score(y_test, proba)
precision = precision_score(y_test, prediction)
recall = recall_score(y_test, prediction)
f1 = f1_score(y_test, prediction)
logloss = log_loss(y_test, proba)

metrics["err1"] = err1
metrics["err2"] = err2
metrics["auc"] = auc
metrics["precision"] = precision
metrics["recall"] = recall
metrics["f1"] = f1
metrics["logloss"] = logloss

print("Метрики:", metrics)


TRACKING_SERVER_HOST = "127.0.0.1"
TRACKING_SERVER_PORT = 5000
TRACKING_URI = f"http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}"

EXPERIMENT_NAME = "churn_AnisenkovPD"
RUN_NAME = "model_0_registry"
REGISTRY_MODEL_NAME = "churn_model_AnisenkovPD"

os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.environ.get(
    "MLFLOW_S3_ENDPOINT_URL", "https://storage.yandexcloud.net"
)
os.environ["AWS_ACCESS_KEY_ID"] = os.environ["AWS_ACCESS_KEY_ID"]
os.environ["AWS_SECRET_ACCESS_KEY"] = os.environ["AWS_SECRET_ACCESS_KEY"]

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

pip_requirements = "requirements.txt"
X_test_sig = X_test.copy()
for col in X_test_sig.select_dtypes(include=["object"]).columns:
    X_test_sig[col] = X_test_sig[col].fillna("").astype(str)

signature = infer_signature(X_test_sig, prediction)
input_example = X_test_sig.head(5)

metadata = {
    "model_type": "LogisticRegression",
    "preprocessor": "ColumnTransformer(SimpleImputer, StandardScaler, OneHotEncoder)",
    "threshold": 0.5,
    "test_size": 0.2,
}

if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
    mlflow.create_experiment(EXPERIMENT_NAME)

experiment_id = mlflow.get_experiment_by_name(EXPERIMENT_NAME).experiment_id

with mlflow.start_run(run_name=RUN_NAME, experiment_id=experiment_id) as run:
    run_id = run.info.run_id
    mlflow.log_metrics(metrics)
    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="models",
        registered_model_name=REGISTRY_MODEL_NAME,
        pip_requirements=pip_requirements,
        signature=signature,
        input_example=input_example,
        metadata=metadata,
    )

print("Run ID:", run_id)
print("Model URI:", model_info.model_uri)
