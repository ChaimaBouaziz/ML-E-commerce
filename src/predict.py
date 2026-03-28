"""
predict.py — Prédiction sur nouvelles données
Projet : Analyse Comportementale Clientèle Retail (E-commerce Cadeaux)

Usage CLI :
  python predict.py --input data/raw/new_customers.csv --output reports/predictions.csv
  python predict.py --sample   # génère 5 prédictions de démonstration
"""

import argparse
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
from utils import MDL_PATH, RPT_PATH, PROC_PATH


# ════════════════════════════════════════════════════════════════════════════
# CHARGEMENT DES ARTEFACTS
# ════════════════════════════════════════════════════════════════════════════

def load_artifacts():
    """Charge le scaler, l'ACP et le classifieur depuis /models/."""
    artefacts = {}
    for name, fname in [
        ('scaler',     'scaler.joblib'),
        ('pca',        'pca.joblib'),
        ('classifier', 'best_classifier.joblib'),
    ]:
        path = MDL_PATH / fname
        if path.exists():
            artefacts[name] = joblib.load(path)
            print(f"✅ {fname} chargé")
        else:
            print(f"⚠️  {fname} introuvable — lancer train_model.py d'abord")
    return artefacts


# ════════════════════════════════════════════════════════════════════════════
# PRÉPARATION D'UN NOUVEAU CLIENT
# ════════════════════════════════════════════════════════════════════════════

def prepare_input(df_new: pd.DataFrame, artefacts: dict) -> pd.DataFrame:
    """
    Applique la même chaîne de transformation qu'à l'entraînement :
      1. Feature Engineering minimal
      2. Encodage (ordinal + dummy) — colonnes identiques à l'entraînement
      3. Scaling avec le scaler sauvegardé
    Retourne un DataFrame scalé prêt pour la prédiction.
    """
    df = df_new.copy()

    # ── Feature Engineering ──────────────────────────────────────────────
    if 'MonetaryTotal' in df.columns and 'Recency' in df.columns:
        df['MonetaryPerDay'] = df['MonetaryTotal'] / (df['Recency'] + 1)
    if 'MonetaryTotal' in df.columns and 'Frequency' in df.columns:
        df['AvgBasketValue'] = df['MonetaryTotal'] / df['Frequency']
    tenure_col = 'CustomerTenureDays' if 'CustomerTenureDays' in df.columns else 'CustomerTenure'
    if 'Recency' in df.columns and tenure_col in df.columns:
        df['TenureRatio'] = df['Recency'] / (df[tenure_col] + 1)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # ── Alignement des colonnes sur le scaler ────────────────────────────
    scaler = artefacts.get('scaler')
    if scaler is None:
        raise RuntimeError("Scaler non disponible")

    expected_cols = scaler.feature_names_in_
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0    # colonne absente → 0

    # Convertir booléens
    bool_cols = df.select_dtypes(include='bool').columns
    df[bool_cols] = df[bool_cols].astype(int)

    df_aligned = df[expected_cols].fillna(0)
    df_scaled  = pd.DataFrame(
        scaler.transform(df_aligned),
        columns=expected_cols
    )
    return df_scaled


# ════════════════════════════════════════════════════════════════════════════
# PRÉDICTION CHURN
# ════════════════════════════════════════════════════════════════════════════

def predict_churn(df_new: pd.DataFrame, artefacts: dict) -> pd.DataFrame:
    """
    Prédit le churn pour chaque ligne de df_new.
    Retourne un DataFrame avec colonnes :
      - Churn_Predicted (0/1)
      - Churn_Probability (%)
      - Churn_Risk_Label (Faible / Modéré / Élevé / Critique)
    """
    clf = artefacts.get('classifier')
    if clf is None:
        raise RuntimeError("Classifieur non disponible — lancer train_model.py")

    X_scaled = prepare_input(df_new, artefacts)

    proba      = clf.predict_proba(X_scaled)[:, 1]
    prediction = clf.predict(X_scaled)

    def risk_label(p):
        if p < 0.25:  return 'Faible'
        if p < 0.50:  return 'Modéré'
        if p < 0.75:  return 'Élevé'
        return 'Critique'

    result = df_new.copy()
    result['Churn_Predicted']    = prediction
    result['Churn_Probability']  = (proba * 100).round(1)
    result['Churn_Risk_Label']   = [risk_label(p) for p in proba]
    return result


# ════════════════════════════════════════════════════════════════════════════
# PRÉDICTION CLUSTER
# ════════════════════════════════════════════════════════════════════════════

def predict_cluster(df_new: pd.DataFrame, artefacts: dict) -> np.ndarray:
    """Assigne chaque client à un cluster K-Means via ACP."""
    pca    = artefacts.get('pca')
    kmeans_path = MDL_PATH / 'kmeans.joblib'

    if pca is None or not kmeans_path.exists():
        print("⚠️  ACP ou K-Means non disponible")
        return np.array([-1] * len(df_new))

    kmeans   = joblib.load(kmeans_path)
    X_scaled = prepare_input(df_new, artefacts)
    X_pca    = pca.transform(X_scaled)
    return kmeans.predict(X_pca)


# ════════════════════════════════════════════════════════════════════════════
# DÉMONSTRATION AVEC DONNÉES SYNTHÉTIQUES
# ════════════════════════════════════════════════════════════════════════════

def generate_sample_customers(n: int = 5) -> pd.DataFrame:
    """Génère n clients synthétiques pour la démo."""
    np.random.seed(0)
    data = {
        'CustomerID'             : range(90000, 90000 + n),
        'Recency'                : [5,  200, 350, 30,  120],
        'Frequency'              : [20, 3,   1,  15,   7 ],
        'MonetaryTotal'          : [3500, 150, 80, 2200, 600],
        'MonetaryAvg'            : [175,  50, 80, 147,  86 ],
        'MonetaryStd'            : [80,   20, 0,  60,   30 ],
        'TotalQuantity'          : [500, 30,  10, 300,  90 ],
        'CustomerTenureDays'     : [700, 60,  10, 500, 200 ],
        'Age'                    : [35,  55,  28, 42,  38  ],
        'SatisfactionScore'      : [5,   2,   1,  4,   3   ],
        'SupportTicketsCount'    : [0,   5,   8,  1,   2   ],
        'ReturnRatio'            : [0.02, 0.3, 0.5, 0.05, 0.1],
    }
    return pd.DataFrame(data).reindex(columns=data.keys())


# ════════════════════════════════════════════════════════════════════════════
# INTERFACE CLI
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Prédiction Churn — E-commerce Cadeaux"
    )
    parser.add_argument('--input',  type=str, help="CSV de nouveaux clients")
    parser.add_argument('--output', type=str, default='reports/predictions.csv',
                        help="Chemin de sortie CSV")
    parser.add_argument('--sample', action='store_true',
                        help="Lancer une démonstration sur 5 clients synthétiques")
    args = parser.parse_args()

    print("=" * 60)
    print("PRÉDICTION CHURN — DÉMARRAGE")
    print("=" * 60)

    artefacts = load_artifacts()

    if args.sample or args.input is None:
        print("\n📋 Mode démonstration — 5 clients synthétiques")
        df_new = generate_sample_customers(5)
    else:
        df_new = pd.read_csv(args.input)
        print(f"\n📋 {len(df_new)} clients chargés depuis {args.input}")

    # Prédictions
    df_results = predict_churn(df_new, artefacts)
    df_results['Cluster'] = predict_cluster(df_new, artefacts)

    # Affichage
    cols_show = ['CustomerID', 'Recency', 'Frequency', 'MonetaryTotal',
                 'Churn_Predicted', 'Churn_Probability', 'Churn_Risk_Label', 'Cluster']
    cols_show = [c for c in cols_show if c in df_results.columns]
    print("\n" + df_results[cols_show].to_string(index=False))

    # Résumé risque
    if 'Churn_Risk_Label' in df_results.columns:
        print("\n── Résumé des risques ──")
        print(df_results['Churn_Risk_Label'].value_counts().to_string())

    # Sauvegarde
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(out_path, index=False)
    print(f"\n💾 Prédictions sauvegardées → {out_path}")

    print("\n✅ PRÉDICTION TERMINÉE")


if __name__ == '__main__':
    main()
