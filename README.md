# Workflow-CI - Wine Quality Classification

Repository ini berisi MLflow Project dan GitHub Actions CI workflow untuk otomatisasi pelatihan model klasifikasi Wine Quality.

## Struktur Repository

```
Workflow-CI/
├── .github/
│   └── workflows/
│       └── train.yml          # GitHub Actions CI workflow
└── MLProject/
    ├── MLProject              # MLflow Project definition
    ├── conda.yaml             # Environment dependencies
    ├── modelling.py           # Model training script
    └── winequality_preprocessing/  # Preprocessed dataset
        ├── X_train.csv
        ├── X_test.csv
        ├── y_train.csv
        └── y_test.csv
```

## Cara Menjalankan

### Lokal
```bash
cd MLProject
python modelling.py
mlflow ui --port 5000
```

### MLflow Project
```bash
mlflow run MLProject/
```

### GitHub Actions
Trigger otomatis saat push ke `main` branch, atau manual via:
**Actions** → **CI - Train Wine Quality Model** → **Run workflow**

## Author
Teo Prayoga Kartika | Dicoding Indonesia | SMSML
