# ML-E-COMMERCE — Analyse Comportementale Clientèle Retail

> Atelier Machine Learning · GI2 · Année 2025-2026
> Préparé par Fadoua Drira

Prédiction du churn, segmentation par clustering et régression du chiffre d'affaires sur un dataset de 52 features issu d'un e-commerce de cadeaux.

---

## Structure du projet

```
ML-E-COMMERCE/
├── data/
│   ├── raw/                  # CSV brut original
│   ├── processed/            # Données nettoyées (retail_customers_clean.csv)
│   └── train_test/           # X_train, X_test, y_train, y_test, PCA
├── notebooks/
│   └── processingStep.ipynb  # Exploration & prototypage
├── src/
│   ├── utils.py              # Fonctions partagées, chemins, visualisations
│   ├── preprocessing.py      # Pipeline complet de préparation
│   ├── train_model.py        # Entraînement (clustering, classification, régression)
│   └── predict.py            # Prédiction sur nouvelles données (CLI)
├── models/                   # Artefacts sauvegardés (.joblib)
├── app/
│   └── app.py                # Interface Web Flask
├── reports/                  # Graphiques générés automatiquement
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Cloner le dépôt
git clone <url-du-repo>
cd ML-E-COMMERCE

# 2. Créer l'environnement virtuel
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

---

## Guide d'utilisation

### 1. Placer les données brutes

```
data/raw/retail_customers_COMPLETE_CATEGORICAL.csv
```

### 2. Prétraitement complet

```bash
cd src
python preprocessing.py
```

Génère :
- `data/processed/retail_customers_clean.csv`
- `data/train_test/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`
- `data/train_test/X_train_pca.csv`, `X_test_pca.csv`
- `models/scaler.joblib`, `models/pca.joblib`

### 3. Entraînement des modèles

```bash
python train_model.py
```

Génère dans `models/` :
- `best_classifier.joblib` (Random Forest ou Logistic Regression, meilleur AUC-ROC)
- `kmeans.joblib`
- `regressor.joblib`

Génère dans `reports/` : courbes ROC, heatmaps, importances de features…

### 4. Prédiction CLI

```bash
# Démonstration avec 5 clients synthétiques
python predict.py --sample

# Sur un fichier CSV de nouveaux clients
python predict.py --input data/raw/new_customers.csv --output reports/predictions.csv
```

### 5. Interface Web Flask

```bash
cd app
python app.py
```

Ouvrir **http://127.0.0.1:5000** dans le navigateur.

---

## Chaîne de traitement

```
CSV brut → Nettoyage → Feature Engineering → Encodage → Scaling → Split
    → Clustering K-Means | Classification RF/LR | Régression RF
    → Évaluation (AUC, RMSE, Silhouette) → Flask API → Interface Web
```

---

## Modèles disponibles

| Modèle | Tâche | Métrique principale |
|---|---|---|
| Random Forest | Classification Churn | AUC-ROC |
| Logistic Regression | Classification Churn | AUC-ROC |
| K-Means | Clustering clients | Silhouette Score |
| Random Forest Regressor | Régression MonetaryTotal | R², RMSE |

---

## Auteur

Projet réalisé dans le cadre du module Machine Learning — GI2.
