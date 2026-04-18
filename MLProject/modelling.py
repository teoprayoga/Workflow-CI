"""
modelling.py
Model Training Pipeline dengan MLflow Autolog

Kelas  : Membangun Sistem Machine Learning (SMSML)
Penulis: Teo Prayoga Kartika
Deskripsi:
    Script ini melatih model klasifikasi Random Forest pada dataset Wine Quality
    yang sudah diproses, menggunakan MLflow Tracking UI untuk menyimpan
    artefak dan metrik pelatihan secara otomatis (autolog).

Penggunaan:
    python modelling.py

MLflow UI:
    mlflow ui --host 0.0.0.0 --port 5000
"""

import os
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


# ──────────────────────────────────────────────
# KONFIGURASI
# ──────────────────────────────────────────────

DATA_DIR = "winequality_preprocessing"
MLFLOW_EXPERIMENT = "Wine-Quality-Classification"
MLFLOW_RUN_NAME = "RandomForest-Autolog"
MODEL_NAME = "wine-quality-rf-model"

RANDOM_STATE = 42
N_ESTIMATORS = 100
MAX_DEPTH = None
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 1


# ──────────────────────────────────────────────
# 1. LOAD DATA
# ──────────────────────────────────────────────

def load_data(data_dir: str) -> tuple:
    """Memuat data train dan test yang sudah diproses."""
    X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv'))
    X_test  = pd.read_csv(os.path.join(data_dir, 'X_test.csv'))
    y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).squeeze()
    y_test  = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).squeeze()

    print(f"[INFO] Data loaded.")
    print(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"  y_train: {y_train.shape}, y_test: {y_test.shape}")
    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────
# 2. CONFUSION MATRIX PLOT
# ──────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path='confusion_matrix.png'):
    """Membuat dan menyimpan plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    if class_names is None:
        class_names = [f"Class {i}" for i in sorted(set(y_true))]

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Confusion Matrix - Wine Quality Classification', fontsize=14)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Confusion matrix disimpan ke: {save_path}")
    return save_path


# ──────────────────────────────────────────────
# 3. FEATURE IMPORTANCE PLOT
# ──────────────────────────────────────────────

def plot_feature_importance(model, feature_names, save_path='feature_importance.png'):
    """Membuat dan menyimpan plot feature importance."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    plt.bar(range(len(feature_names)),
            importances[indices],
            color='steelblue', edgecolor='black')
    plt.xticks(range(len(feature_names)),
               [feature_names[i] for i in indices],
               rotation=45, ha='right')
    plt.title('Feature Importance - Random Forest', fontsize=14)
    plt.xlabel('Fitur')
    plt.ylabel('Importance Score')
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Feature importance disimpan ke: {save_path}")
    return save_path


# ──────────────────────────────────────────────
# 4. TRAINING DENGAN MLFLOW AUTOLOG
# ──────────────────────────────────────────────

def train_model():
    """
    Melatih model Random Forest menggunakan MLflow Autolog.
    Semua parameter, metrik, dan artefak model disimpan otomatis.
    """
    print("\n" + "=" * 60)
    print("  MODEL TRAINING - WINE QUALITY CLASSIFICATION")
    print("  MLflow Autolog Enabled")
    print("=" * 60)

    # Load data
    X_train, X_test, y_train, y_test = load_data(DATA_DIR)
    feature_names = X_train.columns.tolist()
    class_names = ['Type 0', 'Type 1', 'Type 2']

    # Setup MLflow
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    # Enable autolog
    mlflow.sklearn.autolog(
        log_input_examples=True,
        log_model_signatures=True,
        log_models=True,
        silent=False
    )

    with mlflow.start_run(run_name=MLFLOW_RUN_NAME) as run:
        run_id = run.info.run_id
        print(f"\n[INFO] MLflow Run ID: {run_id}")
        print(f"[INFO] Experiment: {MLFLOW_EXPERIMENT}")

        # Train model
        print("\n[INFO] Melatih model Random Forest...")
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            min_samples_split=MIN_SAMPLES_SPLIT,
            min_samples_leaf=MIN_SAMPLES_LEAF,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        model.fit(X_train, y_train)

        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_test  = model.predict(X_test)

        # Metrics
        train_accuracy = accuracy_score(y_train, y_pred_train)
        test_accuracy  = accuracy_score(y_test, y_pred_test)
        precision = precision_score(y_test, y_pred_test, average='weighted')
        recall    = recall_score(y_test, y_pred_test, average='weighted')
        f1        = f1_score(y_test, y_pred_test, average='weighted')

        print(f"\n[RESULT] Training Accuracy : {train_accuracy:.4f}")
        print(f"[RESULT] Test Accuracy     : {test_accuracy:.4f}")
        print(f"[RESULT] Precision (weighted): {precision:.4f}")
        print(f"[RESULT] Recall (weighted)   : {recall:.4f}")
        print(f"[RESULT] F1-Score (weighted) : {f1:.4f}")

        print("\n[INFO] Classification Report:")
        print(classification_report(y_test, y_pred_test,
                                    target_names=class_names))

        # Log additional metrics manually (beyond autolog)
        mlflow.log_metric("test_accuracy_manual", test_accuracy)
        mlflow.log_metric("test_precision_weighted", precision)
        mlflow.log_metric("test_recall_weighted", recall)
        mlflow.log_metric("test_f1_weighted", f1)

        # Log tags
        mlflow.set_tag("author", "Teo Prayoga Kartika")
        mlflow.set_tag("dataset", "Wine Quality (sklearn)")
        mlflow.set_tag("algorithm", "RandomForestClassifier")
        mlflow.set_tag("level", "basic")

        # Log artifacts: confusion matrix
        cm_path = plot_confusion_matrix(y_test, y_pred_test,
                                        class_names=class_names,
                                        save_path='confusion_matrix.png')
        mlflow.log_artifact(cm_path)

        # Log artifacts: feature importance
        fi_path = plot_feature_importance(model, feature_names,
                                          save_path='feature_importance.png')
        mlflow.log_artifact(fi_path)

        print(f"\n[INFO] Semua artefak berhasil disimpan di MLflow.")
        print(f"[INFO] Run ID: {run_id}")
        print(f"[INFO] Tracking URI: {mlflow.get_tracking_uri()}")
        print("\n[SELESAI] Model berhasil dilatih dan disimpan!")
        print("=" * 60)

        return model, run_id


if __name__ == "__main__":
    model, run_id = train_model()
    print(f"\nUntuk melihat MLflow UI, jalankan:")
    print(f"  mlflow ui --host 0.0.0.0 --port 5000")
    print(f"  Kemudian buka http://localhost:5000")
