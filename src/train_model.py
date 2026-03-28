"""
train_model.py — Entraînement des modèles ML
Projet : Analyse Comportementale Clientèle Retail (E-commerce Cadeaux)

Modèles :
  1. Clustering K-Means (non supervisé)
  2. Classification Churn — Random Forest + Logistic Regression
  3. Régression MonetaryTotal — Random Forest Regressor
"""

import pandas as pd
import numpy as np
import joblib
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve,
    mean_squared_error, r2_score,
    silhouette_score
)

from utils import MDL_PATH, TT_PATH, RPT_PATH, COLORS


# ════════════════════════════════════════════════════════════════════════════
# CHARGEMENT DES DONNÉES PRÉPARÉES
# ════════════════════════════════════════════════════════════════════════════

def load_train_test():
    """Charge X_train, X_test, y_train, y_test depuis data/train_test/."""
    X_train = pd.read_csv(TT_PATH / 'X_train.csv')
    X_test  = pd.read_csv(TT_PATH / 'X_test.csv')
    y_train = pd.read_csv(TT_PATH / 'y_train.csv').squeeze()
    y_test  = pd.read_csv(TT_PATH / 'y_test.csv').squeeze()
    print(f"✅ Données chargées : X_train={X_train.shape} | X_test={X_test.shape}")
    return X_train, X_test, y_train, y_test


def load_pca_data():
    """Charge les données ACP pour le clustering."""
    X_tr = pd.read_csv(TT_PATH / 'X_train_pca.csv')
    X_te = pd.read_csv(TT_PATH / 'X_test_pca.csv')
    return X_tr, X_te


# ════════════════════════════════════════════════════════════════════════════
# 1. CLUSTERING K-MEANS
# ════════════════════════════════════════════════════════════════════════════

def train_kmeans(X_pca: pd.DataFrame,
                 k_range: range = range(2, 9),
                 n_clusters: int = 4) -> KMeans:
    """
    Entraîne K-Means sur les composantes ACP.
    Génère la courbe du coude (Elbow) et le score silhouette.
    """
    print("\n── CLUSTERING K-MEANS ──────────────────────────────────")

    # Courbe du coude
    inertias = []
    silhouettes = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_pca)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_pca, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(list(k_range), inertias, 'bo-', linewidth=2)
    axes[0].set_title('Elbow Method — Inertie', fontweight='bold')
    axes[0].set_xlabel('Nombre de clusters (k)')
    axes[0].set_ylabel('Inertie')

    axes[1].plot(list(k_range), silhouettes, 'gs-', linewidth=2)
    axes[1].set_title('Score Silhouette', fontweight='bold')
    axes[1].set_xlabel('Nombre de clusters (k)')
    axes[1].set_ylabel('Silhouette Score')

    plt.tight_layout()
    plt.savefig(RPT_PATH / 'kmeans_elbow.png', dpi=150)
    plt.close()
    print(f"💾 kmeans_elbow.png sauvegardé")

    # Modèle final
    best_k = n_clusters
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_pca)
    sil = silhouette_score(X_pca, labels)
    print(f"✅ K-Means entraîné : k={best_k} | Silhouette={sil:.3f}")

    # Visualisation 2D (PC1 vs PC2)
    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(X_pca.iloc[:, 0], X_pca.iloc[:, 1],
                         c=labels, cmap='Set2', alpha=0.6, s=20)
    ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
               marker='X', s=200, c='black', zorder=5, label='Centroïdes')
    ax.set_title(f'K-Means k={best_k} — Projection PC1/PC2', fontweight='bold')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.legend()
    plt.colorbar(scatter, ax=ax, label='Cluster')
    plt.tight_layout()
    plt.savefig(RPT_PATH / 'kmeans_clusters.png', dpi=150)
    plt.close()
    print(f"💾 kmeans_clusters.png sauvegardé")

    joblib.dump(kmeans, MDL_PATH / 'kmeans.joblib')
    print(f"💾 kmeans.joblib → {MDL_PATH}")
    return kmeans


# ════════════════════════════════════════════════════════════════════════════
# 2. CLASSIFICATION — CHURN
# ════════════════════════════════════════════════════════════════════════════

def evaluate_classifier(model, X_test, y_test, name: str) -> dict:
    """Évalue un classifieur et retourne les métriques."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc  = roc_auc_score(y_test, y_proba)
    rep  = classification_report(y_test, y_pred, output_dict=True)
    cm   = confusion_matrix(y_test, y_pred)

    print(f"\n  {'─'*50}")
    print(f"  Modèle : {name}")
    print(f"  AUC-ROC : {auc:.4f}")
    print(f"  Accuracy : {rep['accuracy']:.4f}")
    print(f"  F1-score (churn=1) : {rep['1']['f1-score']:.4f}")
    print(classification_report(y_test, y_pred))

    # Matrice de confusion
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Fidèle', 'Parti'],
                yticklabels=['Fidèle', 'Parti'])
    ax.set_title(f'Confusion Matrix — {name}', fontweight='bold')
    ax.set_xlabel('Prédit')
    ax.set_ylabel('Réel')
    plt.tight_layout()
    fname = f"confusion_{name.replace(' ', '_').lower()}.png"
    plt.savefig(RPT_PATH / fname, dpi=150)
    plt.close()

    return {'name': name, 'auc': auc, 'y_proba': y_proba,
            'accuracy': rep['accuracy'], 'f1': rep['1']['f1-score']}


def train_classification(X_train, X_test, y_train, y_test):
    """
    Entraîne Random Forest et Logistic Regression pour prédire le Churn.
    Sélectionne le meilleur modèle par AUC-ROC.
    """
    print("\n── CLASSIFICATION CHURN ────────────────────────────────")

    results = []

    # ── Random Forest ────────────────────────────────────────────────────
    print("\n[1/2] Random Forest — GridSearchCV …")
    param_grid_rf = {
        'n_estimators' : [100, 200],
        'max_depth'    : [None, 10, 20],
        'class_weight' : ['balanced'],
    }
    rf = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid_rf, cv=3, scoring='roc_auc', n_jobs=-1
    )
    rf.fit(X_train, y_train)
    best_rf = rf.best_estimator_
    print(f"  Meilleurs params RF : {rf.best_params_}")
    res_rf = evaluate_classifier(best_rf, X_test, y_test, 'Random Forest')
    results.append((best_rf, res_rf))

    # ── Logistic Regression ──────────────────────────────────────────────
    print("\n[2/2] Logistic Regression …")
    lr = LogisticRegression(
        max_iter=1000, class_weight='balanced', random_state=42
    )
    lr.fit(X_train, y_train)
    res_lr = evaluate_classifier(lr, X_test, y_test, 'Logistic Regression')
    results.append((lr, res_lr))

    # ── Courbe ROC comparée ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    for model, res in results:
        fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
        ax.plot(fpr, tpr, linewidth=2, label=f"{res['name']} (AUC={res['auc']:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Aléatoire')
    ax.set_title('Courbe ROC — Comparaison Modèles', fontweight='bold')
    ax.set_xlabel('Taux Faux Positifs')
    ax.set_ylabel('Taux Vrais Positifs')
    ax.legend()
    plt.tight_layout()
    plt.savefig(RPT_PATH / 'roc_curve.png', dpi=150)
    plt.close()
    print("\n💾 roc_curve.png sauvegardé")

    # ── Meilleur modèle ──────────────────────────────────────────────────
    best_model, best_res = max(results, key=lambda x: x[1]['auc'])
    print(f"\n🏆 Meilleur modèle : {best_res['name']} (AUC={best_res['auc']:.4f})")
    joblib.dump(best_model, MDL_PATH / 'best_classifier.joblib')
    print(f"💾 best_classifier.joblib → {MDL_PATH}")

    # ── Importance des features (RF) ─────────────────────────────────────
    if hasattr(best_rf, 'feature_importances_'):
        importances = pd.Series(best_rf.feature_importances_,
                                index=X_train.columns).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 6))
        importances.head(20).plot(kind='barh', ax=ax, color=COLORS['main'])
        ax.invert_yaxis()
        ax.set_title('Top 20 Features — Random Forest', fontweight='bold')
        ax.set_xlabel('Importance')
        plt.tight_layout()
        plt.savefig(RPT_PATH / 'feature_importance.png', dpi=150)
        plt.close()
        print("💾 feature_importance.png sauvegardé")

    return best_model


# ════════════════════════════════════════════════════════════════════════════
# 3. RÉGRESSION — MonetaryTotal
# ════════════════════════════════════════════════════════════════════════════

def train_regression(X_train, X_test, y_train_reg, y_test_reg):
    """
    Entraîne un Random Forest Regressor pour prédire MonetaryTotal.
    Évalue avec RMSE et R².
    """
    print("\n── RÉGRESSION MONETARY TOTAL ───────────────────────────")

    reg = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    reg.fit(X_train, y_train_reg)

    y_pred = reg.predict(X_test)
    rmse   = np.sqrt(mean_squared_error(y_test_reg, y_pred))
    r2     = r2_score(y_test_reg, y_pred)

    print(f"  RMSE : {rmse:.2f} £")
    print(f"  R²   : {r2:.4f}")

    # Prédit vs Réel
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test_reg, y_pred, alpha=0.3, color=COLORS['main'], s=10)
    lims = [min(y_test_reg.min(), y_pred.min()),
            max(y_test_reg.max(), y_pred.max())]
    ax.plot(lims, lims, 'r--', linewidth=1.5, label='Parfait')
    ax.set_title(f'Régression MonetaryTotal — R²={r2:.3f}', fontweight='bold')
    ax.set_xlabel('Valeurs Réelles (£)')
    ax.set_ylabel('Valeurs Prédites (£)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(RPT_PATH / 'regression_pred_vs_real.png', dpi=150)
    plt.close()
    print("💾 regression_pred_vs_real.png sauvegardé")

    joblib.dump(reg, MDL_PATH / 'regressor.joblib')
    print(f"💾 regressor.joblib → {MDL_PATH}")
    return reg


# ════════════════════════════════════════════════════════════════════════════
# PIPELINE D'ENTRAÎNEMENT
# ════════════════════════════════════════════════════════════════════════════

def run_training_pipeline():
    """Exécute l'entraînement complet des 3 types de modèles."""
    print("=" * 60)
    print("PIPELINE ENTRAÎNEMENT — DÉMARRAGE")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_train_test()
    X_train_pca, X_test_pca          = load_pca_data()

    # 1 — Clustering
    kmeans = train_kmeans(X_train_pca)

    # 2 — Classification Churn
    clf = train_classification(X_train, X_test, y_train, y_test)

    # 3 — Régression (si MonetaryTotal présente dans les données originales)
    clean_path = Path(__file__).resolve().parent.parent / 'data' / 'processed' / 'retail_customers_clean.csv'
    if clean_path.exists():
        df_clean = pd.read_csv(clean_path)
        if 'MonetaryTotal' in df_clean.columns:
            from preprocessing import encode_features, drop_useless_features, add_engineered_features
            df_reg = add_engineered_features(df_clean)
            df_reg = drop_useless_features(df_reg)
            df_reg = encode_features(df_reg)
            bool_c = df_reg.select_dtypes(include='bool').columns
            df_reg[bool_c] = df_reg[bool_c].astype(int)
            if 'MonetaryTotal' in df_reg.columns:
                y_reg = df_reg['MonetaryTotal']
                X_reg = df_reg.drop(columns=['MonetaryTotal', 'Churn'], errors='ignore')
                from sklearn.model_selection import train_test_split
                Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
                    X_reg, y_reg, test_size=0.2, random_state=42)
                scaler = joblib.load(MDL_PATH / 'scaler.joblib')
                cols = [c for c in X_train.columns if c in Xr_tr.columns]
                train_regression(Xr_tr[cols], Xr_te[cols], yr_tr, yr_te)

    print("\n" + "=" * 60)
    print("✅ ENTRAÎNEMENT TERMINÉ — modèles dans /models/")
    print("=" * 60)
    return clf


if __name__ == '__main__':
    run_training_pipeline()
