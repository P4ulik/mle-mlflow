import os
import mlflow
import mlflow.sklearn
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

load_dotenv()

TRACKING_SERVER_HOST = "127.0.0.1"
TRACKING_SERVER_PORT = 5000
TRACKING_URI = f"http://{TRACKING_SERVER_HOST}:{TRACKING_SERVER_PORT}"
REGISTRY_MODEL_NAME = "churn_model_AnisenkovPD"
DATA_PATH = os.environ.get("DATA_PATH", "/home/mle-user/mlflow_s3_backup/data/initial_data.csv")

os.environ["MLFLOW_S3_ENDPOINT_URL"] = "https://storage.yandexcloud.net"
os.environ["AWS_ACCESS_KEY_ID"] = os.environ["AWS_ACCESS_KEY_ID"]
os.environ["AWS_SECRET_ACCESS_KEY"] = os.environ["AWS_SECRET_ACCESS_KEY"]

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

df = pd.read_csv(DATA_PATH)
if "total_charges" in df.columns:
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce")
if "monthly_charges" in df.columns:
    df["monthly_charges"] = pd.to_numeric(df["monthly_charges"], errors="coerce")

target_col = "target"
X = df.drop(columns=[target_col])
y = df[target_col]

_, X_test, _, _ = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

loaded_model = mlflow.sklearn.load_model(model_uri=f"models:/{REGISTRY_MODEL_NAME}/1")
model_predictions = loaded_model.predict(X_test).astype(int)

assert model_predictions.dtype == int

print(model_predictions[:10])