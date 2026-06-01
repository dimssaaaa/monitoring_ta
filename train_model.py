"""
Model Training Script with MLflow and DagsHub Logging
Handles preprocessing, model training, and metrics logging
"""

import os
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import warnings

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

import mlflow
import mlflow.sklearn

warnings.filterwarnings('ignore')


def init_dagshub_tracking():
    """Configure MLflow tracking via DagsHub (local .env or CI secrets)."""
    username = os.getenv("DAGSHUB_USERNAME") or os.getenv("MLFLOW_TRACKING_USERNAME")
    token = os.getenv("DAGSHUB_TOKEN") or os.getenv("MLFLOW_TRACKING_PASSWORD")
    repo = os.getenv("DAGSHUB_REPO", "monitoring_ta")

    if not username or not token:
        print("[WARNING] DagsHub credentials not set; using local MLflow only.")
        return

    try:
        import dagshub

        dagshub.init(repo=repo, repo_owner=username, token=token)
    except Exception as exc:
        print(f"[WARNING] dagshub.init failed: {exc}")

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        f"https://dagshub.com/{username}/{repo}.mlflow",
    )
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    os.environ.setdefault("MLFLOW_TRACKING_USERNAME", username)
    os.environ.setdefault("MLFLOW_TRACKING_PASSWORD", token)
    mlflow.set_tracking_uri(tracking_uri)
    print(f"[INFO] MLflow tracking URI: {tracking_uri}")


def resolve_data_path() -> str:
    """Pick dataset path: env override, preprocessed output, or default raw CSV."""
    candidates = [
        os.getenv("TRAINING_DATA_PATH"),
        "preprocessing/data_penjualan_preprocessed/preprocessed.csv",
        "data/retail_sales_dataset.csv",
        "data/data_penjualan.csv",
    ]
    for path in candidates:
        if path and Path(path).exists():
            return path
    return "data/retail_sales_dataset.csv"


class ModelTrainer:
    """Main class for model training with MLflow logging"""
    
    def __init__(self, experiment_name="sales_prediction_model"):
        """Initialize the model trainer
        
        Args:
            experiment_name: Name of the MLflow experiment
        """
        self.experiment_name = experiment_name
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.metrics = {}
        
        # Create output directories
        self.output_dir = Path("Workflow-CI/outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup MLflow
        self._setup_mlflow()
    
    def _setup_mlflow(self):
        """Setup MLflow experiment (logging happens inside an active run)."""
        mlflow.set_experiment(self.experiment_name)
    
    def load_data(self, data_path: str) -> pd.DataFrame:
        """Load and explore data
        
        Args:
            data_path: Path to CSV file
            
        Returns:
            Loaded DataFrame
        """
        print(f"[INFO] Loading data from {data_path}")
        df = pd.read_csv(data_path)
        print(f"[INFO] Dataset shape: {df.shape}")
        print(f"[INFO] Columns: {df.columns.tolist()}")
        print(f"[INFO] Missing values:\n{df.isnull().sum()}")
        
        return df
    
    def preprocess_data(self, df: pd.DataFrame, target_col: str = None) -> tuple:
        """Preprocess data
        
        Args:
            df: Input DataFrame
            target_col: Target column name (auto-detected if None)
            
        Returns:
            Tuple of (X, y) after preprocessing
        """
        print("[INFO] Starting preprocessing...")
        df = df.copy()
        
        # Remove duplicate rows
        initial_rows = len(df)
        df.drop_duplicates(inplace=True)
        print(f"[INFO] Removed {initial_rows - len(df)} duplicate rows")
        
        # Drop rows with missing values
        df.dropna(inplace=True)
        print(f"[INFO] Dataset shape after dropping NaNs: {df.shape}")
        
        # Auto-detect target column if not specified
        if target_col is None:
            for col in ['High_Value', 'high_value', 'target', 'label']:
                if col in df.columns:
                    target_col = col
                    break
        
        if target_col and target_col in df.columns:
            y = df[target_col].copy()
            drop_cols = [target_col]
            # Avoid target leakage from derived totals
            for leak_col in ("Total Amount", "Total", "total_amount"):
                if leak_col in df.columns and leak_col not in drop_cols:
                    drop_cols.append(leak_col)
            X = df.drop(columns=drop_cols)
        else:
            print("[WARNING] No target column found. Using last column as target.")
            y = df.iloc[:, -1].copy()
            X = df.iloc[:, :-1].copy()
        
        # Encode categorical columns
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
            else:
                X[col] = self.label_encoders[col].transform(X[col].astype(str))
            print(f"[INFO] Encoded categorical column: {col}")
        
        # Scale numerical columns
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            if self.scaler is None:
                self.scaler = StandardScaler()
                X[numerical_cols] = self.scaler.fit_transform(X[numerical_cols])
            else:
                X[numerical_cols] = self.scaler.transform(X[numerical_cols])
            print(f"[INFO] Scaled numerical columns: {list(numerical_cols)}")
        
        print(f"[INFO] Final dataset shape - X: {X.shape}, y: {y.shape}")
        print(f"[INFO] Target distribution:\n{y.value_counts()}")
        
        return X, y
    
    def train(self, X, y, test_size=0.2, random_state=42, **model_params):
        """Train Random Forest model
        
        Args:
            X: Features
            y: Target
            test_size: Test set size ratio
            random_state: Random seed
            **model_params: Additional RandomForest parameters
        """
        print("[INFO] Starting model training...")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        print(f"[INFO] Train set size: {X_train.shape[0]}")
        print(f"[INFO] Test set size: {X_test.shape[0]}")
        
        # Default model parameters
        default_params = {
            'n_estimators': 100,
            'max_depth': 15,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': random_state,
            'n_jobs': -1,
            'verbose': 0
        }
        default_params.update(model_params)
        
        # Log model parameters
        for param, value in default_params.items():
            mlflow.log_param(f"model_{param}", value)
        
        # Train model
        self.model = RandomForestClassifier(**default_params)
        self.model.fit(X_train, y_train)
        print("[INFO] Model training completed!")
        
        # Evaluate
        print("[INFO] Evaluating model...")
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'train_size': X_train.shape[0],
            'test_size': X_test.shape[0],
        }
        
        # Log metrics to MLflow
        for metric_name, metric_value in self.metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        
        print("\n" + "="*60)
        print("MODEL PERFORMANCE METRICS")
        print("="*60)
        for metric_name, metric_value in self.metrics.items():
            print(f"{metric_name:20s}: {metric_value:.4f}")
        
        # Log classification report
        print("\n" + "="*60)
        print("CLASSIFICATION REPORT")
        print("="*60)
        class_report = classification_report(y_test, y_pred)
        print(class_report)
        mlflow.log_text(class_report, "classification_report.txt")
        
        # Log confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nConfusion Matrix:\n{cm}")
        mlflow.log_text(str(cm), "confusion_matrix.txt")
        
        return self.metrics
    
    def save_model(self):
        """Save model and related objects"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        print("[INFO] Saving model artifacts...")
        
        # Save model
        model_path = self.output_dir / "rf_model.pkl"
        joblib.dump(self.model, model_path)
        print(f"[INFO] Model saved to {model_path}")
        
        # Save scaler
        if self.scaler:
            scaler_path = self.output_dir / "scaler.pkl"
            joblib.dump(self.scaler, scaler_path)
            print(f"[INFO] Scaler saved to {scaler_path}")
        
        # Save label encoders
        if self.label_encoders:
            encoders_path = self.output_dir / "label_encoders.pkl"
            joblib.dump(self.label_encoders, encoders_path)
            print(f"[INFO] Label encoders saved to {encoders_path}")
        
        # Log artifacts to MLflow
        mlflow.log_artifact(str(model_path))
        if self.scaler:
            mlflow.log_artifact(str(scaler_path))
        if self.label_encoders:
            mlflow.log_artifact(str(encoders_path))
        
        print("[INFO] Artifacts logged to MLflow!")
    
    def save_metrics_csv(self):
        """Save metrics to CSV"""
        metrics_path = self.output_dir / "model_metrics.csv"
        metrics_df = pd.DataFrame([self.metrics])
        metrics_df['timestamp'] = datetime.now().isoformat()
        metrics_df.to_csv(metrics_path, index=False)
        
        # Also save in root for GitHub Actions
        metrics_df.to_csv("model_metrics.csv", index=False)
        print(f"[INFO] Metrics saved to {metrics_path}")


def main():
    """Main training pipeline"""
    print("="*60)
    print("STARTING MODEL TRAINING PIPELINE")
    print(f"Start time: {datetime.now().isoformat()}")
    print("="*60)

    init_dagshub_tracking()
    
    try:
        data_path = resolve_data_path()
        if not Path(data_path).exists():
            raise FileNotFoundError(
                f"Dataset not found: {data_path}. "
                "Upload data to DagsHub/GitHub or set TRAINING_DATA_PATH."
            )

        # Initialize trainer
        trainer = ModelTrainer(experiment_name="sales_prediction_mlflow")
        
        # Start MLflow run
        with mlflow.start_run():
            mlflow.log_param("python_version", f"{__import__('sys').version}")
            mlflow.log_param("run_date", datetime.now().isoformat())
            df = trainer.load_data(data_path)
            mlflow.log_param("data_path", data_path)
            mlflow.log_param("data_rows", df.shape[0])
            mlflow.log_param("data_columns", df.shape[1])
            
            # Preprocess
            X, y = trainer.preprocess_data(df)
            
            # Train
            metrics = trainer.train(X, y)
            
            # Save model
            trainer.save_model()
            
            # Save metrics
            trainer.save_metrics_csv()
            
            print("\n" + "="*60)
            print("TRAINING COMPLETED SUCCESSFULLY!")
            print(f"End time: {datetime.now().isoformat()}")
            print("="*60)
            
            # Log run info
            run_id = mlflow.active_run().info.run_id
            print(f"\n[INFO] MLflow Run ID: {run_id}")
            print(f"[INFO] Check your DagsHub repo for logged artifacts!")
            
            return 0
        
    except Exception as e:
        print(f"\n[ERROR] Training failed: {str(e)}")
        import traceback
        traceback.print_exc()
        if mlflow.active_run():
            mlflow.log_param("error", str(e))
        return 1


if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)
