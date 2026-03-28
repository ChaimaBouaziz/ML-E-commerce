"""
preprocessing.py — Pipeline complet de préparation des données
Projet : Analyse Comportementale Clientèle Retail (E-commerce Cadeaux)

Étapes :
  A. Corrections (aberrants, manquants, formats)
  B. Feature Engineering
  C. Suppression des features inutiles/multicolinéaires
  D. Encodage des variables catégorielles
  E. Normalisation (StandardScaler)
  F. Split Train/Test + sauvegarde
"""

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA

from utils import (
    load_raw_data, is_private_ip, get_ip_first_octet,
    PROC_PATH, TT_PATH, MDL_PATH, RPT_PATH
)


# ════════════════════════════════════════════════════════════════════════════
# A. CORRECTIONS
# ════════════════════════════════════════════════════════════════════════════

def fix_outliers_and_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Corrige les valeurs aberrantes et manquantes connues.
    Retourne un DataFrame nettoyé (copie).
    """
    df = df.copy()

    # A1 — Supprimer NewsletterSubscribed (variance nulle, toujours "Yes")
    if 'NewsletterSubscribed' in df.columns:
        df.drop(columns=['NewsletterSubscribed'], inplace=True)
        print("✅ A1. NewsletterSubscribed supprimée (constante)")

    # A2 — SupportTicketsCount : remplacer -1 et 999 par NaN → médiane
    if 'SupportTicketsCount' in df.columns:
        df['SupportTicketsCount'].replace({-1: np.nan, 999: np.nan}, inplace=True)
        med = df['SupportTicketsCount'].median()
        df['SupportTicketsCount'].fillna(med, inplace=True)
        print(f"✅ A2. SupportTicketsCount aberrants → médiane ({med:.0f})")

    # A3 — SatisfactionScore : remplacer -1, 0, 99 par NaN → médiane
    if 'SatisfactionScore' in df.columns:
        df['SatisfactionScore'].replace({-1: np.nan, 0: np.nan, 99: np.nan}, inplace=True)
        med = df['SatisfactionScore'].median()
        df['SatisfactionScore'].fillna(med, inplace=True)
        print(f"✅ A3. SatisfactionScore aberrants → médiane ({med:.0f})")

    # A4 — Age : imputation par médiane (~30% manquants)
    if 'Age' in df.columns:
        med = df['Age'].median()
        df['Age'].fillna(med, inplace=True)
        print(f"✅ A4. Age manquants imputés → médiane ({med:.1f} ans)")

    # A5 — AvgDaysBetweenPurchases : imputation par médiane (~1.8%)
    if 'AvgDaysBetweenPurchases' in df.columns:
        med = df['AvgDaysBetweenPurchases'].median()
        df['AvgDaysBetweenPurchases'].fillna(med, inplace=True)
        print(f"✅ A5. AvgDaysBetweenPurchases imputés → médiane ({med:.1f} jours)")

    return df


def parse_registration_date(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse RegistrationDate (formats UK/ISO/US mixtes) et extrait
    RegYear, RegMonth, RegWeekday. Supprime la colonne d'origine.
    """
    df = df.copy()
    if 'RegistrationDate' not in df.columns:
        return df

    df['RegistrationDate'] = pd.to_datetime(
        df['RegistrationDate'], dayfirst=True, errors='coerce'
    )
    nat_count = df['RegistrationDate'].isna().sum()
    df['RegYear']    = df['RegistrationDate'].dt.year
    df['RegMonth']   = df['RegistrationDate'].dt.month
    df['RegWeekday'] = df['RegistrationDate'].dt.weekday
    df.drop(columns=['RegistrationDate'], inplace=True)
    print(f"✅ A6. RegistrationDate → RegYear/RegMonth/RegWeekday ({nat_count} NaT)")
    return df


def engineer_ip_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extrait IP_IsPrivate et IP_FirstOctet depuis LastLoginIP.
    Supprime la colonne d'origine.
    """
    df = df.copy()
    if 'LastLoginIP' not in df.columns:
        return df

    df['IP_IsPrivate']  = df['LastLoginIP'].apply(is_private_ip)
    df['IP_FirstOctet'] = df['LastLoginIP'].apply(get_ip_first_octet)
    df.drop(columns=['LastLoginIP'], inplace=True)
    print("✅ A7. LastLoginIP → IP_IsPrivate + IP_FirstOctet extraites")
    return df


# ════════════════════════════════════════════════════════════════════════════
# B. FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════════════════════

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crée 3 nouvelles features métier :
      - MonetaryPerDay  : dépense / jour de recency
      - AvgBasketValue  : dépense totale / nombre de commandes
      - TenureRatio     : recency / ancienneté (signal churn fort si proche de 1)
    """
    df = df.copy()

    tenure_col = 'CustomerTenureDays' if 'CustomerTenureDays' in df.columns else 'CustomerTenure'

    df['MonetaryPerDay'] = df['MonetaryTotal'] / (df['Recency'] + 1)
    df['AvgBasketValue'] = df['MonetaryTotal'] / df['Frequency']
    df['TenureRatio']    = df['Recency'] / (df[tenure_col] + 1)

    # Remplacer les inf éventuels
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)

    print("✅ B1. Nouvelles features : MonetaryPerDay, AvgBasketValue, TenureRatio")
    return df


# ════════════════════════════════════════════════════════════════════════════
# C. SUPPRESSION DES FEATURES INUTILES / MULTICOLINÉAIRES
# ════════════════════════════════════════════════════════════════════════════

def drop_useless_features(df: pd.DataFrame,
                           corr_threshold: float = 0.8) -> pd.DataFrame:
    """
    Supprime :
      - CustomerID (identifiant non prédictif)
      - Features numériques multicolinéaires (|r| > corr_threshold)
        → garde celle ayant la plus forte corrélation avec Churn
    """
    df = df.copy()

    # C1 — CustomerID
    if 'CustomerID' in df.columns:
        df.drop(columns=['CustomerID'], inplace=True)
        print("✅ C1. CustomerID supprimé (identifiant)")

    # C2 — Multicolinéarité
    num_cols = [c for c in df.select_dtypes(include='number').columns if c != 'Churn']
    corr_mat = df[num_cols].corr().abs()
    upper    = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
    to_drop  = [col for col in upper.columns if any(upper[col] > corr_threshold)]
    if to_drop:
        df.drop(columns=to_drop, inplace=True, errors='ignore')
        print(f"✅ C2. {len(to_drop)} features multicolinéaires supprimées : {to_drop}")

    print(f"\n📊 Shape après nettoyage : {df.shape}")
    return df


# ════════════════════════════════════════════════════════════════════════════
# D. ENCODAGE
# ════════════════════════════════════════════════════════════════════════════

# Mappings ordinaux (ordre logique)
ORDINAL_MAPS = {
    'SpendingCategory'   : ['Low', 'Medium', 'High', 'VIP'],
    'LoyaltyLevel'       : ['Nouveau', 'Jeune', 'Établi', 'Ancien', 'Inconnu'],
    'ChurnRiskCategory'  : ['Faible', 'Moyen', 'Élevé', 'Critique'],
    'BasketSizeCategory' : ['Petit', 'Moyen', 'Grand', 'Inconnu'],
    'AgeCategory'        : ['18-24', '25-34', '35-44', '45-54', '55-64', '65+', 'Inconnu'],
}

ONE_HOT_COLS = [
    'CustomerType', 'FavoriteSeason', 'Region',
    'WeekendPreference', 'ProductDiversity',
    'Gender', 'AccountStatus', 'RFMSegment', 'PreferredTimeOfDay',
]


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applique :
      - OrdinalEncoder sur les features ordonnées
      - get_dummies (One-Hot) sur les features nominales
      - Target Encoding sur Country (haute cardinalité)
    """
    df = df.copy()

    # D1 — Encodage Ordinal
    for col, categories in ORDINAL_MAPS.items():
        if col in df.columns:
            enc = OrdinalEncoder(
                categories=[categories],
                handle_unknown='use_encoded_value',
                unknown_value=-1
            )
            df[col] = enc.fit_transform(df[[col]])
            print(f"✅ Ordinal  : {col}")

    # D2 — One-Hot
    ohe_present = [c for c in ONE_HOT_COLS if c in df.columns]
    if ohe_present:
        df = pd.get_dummies(df, columns=ohe_present, drop_first=True)
        print(f"✅ One-Hot  : {ohe_present}")

    # D3 — Target Encoding pour Country
    if 'Country' in df.columns:
        country_mean = df.groupby('Country')['Churn'].mean()
        df['Country_TargetEnc'] = df['Country'].map(country_mean)
        df.drop(columns=['Country'], inplace=True)
        print("✅ Target Enc : Country → Country_TargetEnc")

    print(f"\n📊 Shape après encodage : {df.shape}")
    return df


# ════════════════════════════════════════════════════════════════════════════
# E. NORMALISATION + SPLIT TRAIN/TEST
# ════════════════════════════════════════════════════════════════════════════

def split_and_scale(df: pd.DataFrame,
                    target: str = 'Churn',
                    test_size: float = 0.2,
                    random_state: int = 42):
    """
    Sépare X/y, fait le split stratifié 80/20,
    applique StandardScaler (fit sur train seulement).

    Retourne : X_train_s, X_test_s, y_train, y_test, scaler
    """
    X = df.drop(columns=[target])
    y = df[target]

    # Conversion booléens → int (issu de get_dummies)
    bool_cols = X.select_dtypes(include='bool').columns
    X[bool_cols] = X[bool_cols].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"✅ Split : X_train={X_train.shape} | X_test={X_test.shape}")
    print(f"   Churn train={y_train.mean()*100:.1f}% | test={y_test.mean()*100:.1f}%")

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_s  = pd.DataFrame(scaler.transform(X_test),      columns=X_test.columns)
    print("✅ StandardScaler appliqué (fit sur train uniquement)")

    return X_train_s, X_test_s, y_train, y_test, scaler


# ════════════════════════════════════════════════════════════════════════════
# F. SAUVEGARDE
# ════════════════════════════════════════════════════════════════════════════

def save_processed_data(df_clean: pd.DataFrame,
                        X_train, X_test, y_train, y_test,
                        scaler, n_pca: int = 10) -> None:
    """
    Sauvegarde :
      - data/processed/retail_customers_clean.csv
      - data/train_test/X_train.csv, X_test.csv, y_train.csv, y_test.csv
      - data/train_test/X_train_pca.csv, X_test_pca.csv
      - models/scaler.joblib
      - models/pca.joblib
    """
    # Données nettoyées
    out_clean = PROC_PATH / 'retail_customers_clean.csv'
    df_clean.to_csv(out_clean, index=False)
    print(f"💾 Clean  → {out_clean}")

    # Train/Test
    X_train.to_csv(TT_PATH / 'X_train.csv', index=False)
    X_test.to_csv( TT_PATH / 'X_test.csv',  index=False)
    y_train.to_csv(TT_PATH / 'y_train.csv', index=False)
    y_test.to_csv( TT_PATH / 'y_test.csv',  index=False)
    print(f"💾 Train/Test → {TT_PATH}")

    # ACP
    pca = PCA(n_components=n_pca, random_state=42)
    X_tr_pca = pca.fit_transform(X_train)
    X_te_pca = pca.transform(X_test)
    cols_pca = [f'PC{i+1}' for i in range(n_pca)]
    pd.DataFrame(X_tr_pca, columns=cols_pca).to_csv(TT_PATH / 'X_train_pca.csv', index=False)
    pd.DataFrame(X_te_pca, columns=cols_pca).to_csv(TT_PATH / 'X_test_pca.csv',  index=False)
    print(f"💾 PCA ({n_pca} composantes, var={sum(pca.explained_variance_ratio_)*100:.1f}%) → {TT_PATH}")

    # Modèles / objets de transformation
    joblib.dump(scaler, MDL_PATH / 'scaler.joblib')
    joblib.dump(pca,    MDL_PATH / 'pca.joblib')
    print(f"💾 scaler.joblib + pca.joblib → {MDL_PATH}")


# ════════════════════════════════════════════════════════════════════════════
# PIPELINE COMPLET
# ════════════════════════════════════════════════════════════════════════════

def run_preprocessing_pipeline(raw_path=None, save: bool = True):
    """
    Exécute la chaîne complète de prétraitement.
    Retourne : X_train, X_test, y_train, y_test
    """
    from utils import RAW_PATH as DEFAULT_RAW
    path = Path(raw_path) if raw_path else DEFAULT_RAW

    print("=" * 60)
    print("PIPELINE PRÉTRAITEMENT — DÉMARRAGE")
    print("=" * 60)

    # Chargement
    df = load_raw_data(path)

    # A — Corrections
    print("\n── A. CORRECTIONS ──────────────────────────────────────")
    df = fix_outliers_and_missing(df)
    df = parse_registration_date(df)
    df = engineer_ip_features(df)

    df_clean_raw = df.copy()   # snapshot avant encodage

    # B — Feature Engineering
    print("\n── B. FEATURE ENGINEERING ──────────────────────────────")
    df = add_engineered_features(df)

    # C — Suppression
    print("\n── C. SUPPRESSION ──────────────────────────────────────")
    df = drop_useless_features(df)

    # D — Encodage
    print("\n── D. ENCODAGE ─────────────────────────────────────────")
    df = encode_features(df)

    # E — Split + Scale
    print("\n── E. SPLIT + NORMALISATION ────────────────────────────")
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df)

    # F — Sauvegarde
    if save:
        print("\n── F. SAUVEGARDE ───────────────────────────────────────")
        save_processed_data(df_clean_raw, X_train, X_test, y_train, y_test, scaler)

    print("\n" + "=" * 60)
    print("✅ PIPELINE TERMINÉ")
    print("=" * 60)

    return X_train, X_test, y_train, y_test


if __name__ == '__main__':
    run_preprocessing_pipeline()
