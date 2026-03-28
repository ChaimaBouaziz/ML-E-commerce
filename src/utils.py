"""
utils.py — Fonctions utilitaires partagées
Projet : Analyse Comportementale Clientèle Retail (E-commerce Cadeaux)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ─── Couleurs projet ────────────────────────────────────────────────────────
COLORS = {
    'main':  '#3498db',
    'churn': '#e74c3c',
    'safe':  '#2ecc71',
    'warn':  '#f39c12',
}

# ─── Chemins projet ─────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent.parent
RAW_PATH  = BASE_DIR / 'data' / 'raw'   / 'retail_customers_COMPLETE_CATEGORICAL.csv'
PROC_PATH = BASE_DIR / 'data' / 'processed'
TT_PATH   = BASE_DIR / 'data' / 'train_test'
RPT_PATH  = BASE_DIR / 'reports'
MDL_PATH  = BASE_DIR / 'models'

for p in [PROC_PATH, TT_PATH, RPT_PATH, MDL_PATH]:
    p.mkdir(parents=True, exist_ok=True)


# ════════════════════════════════════════════════════════════════════════════
# 1. CHARGEMENT
# ════════════════════════════════════════════════════════════════════════════

def load_raw_data(path: Path = RAW_PATH) -> pd.DataFrame:
    """Charge le CSV brut et retourne une copie de travail."""
    df = pd.read_csv(path)
    print(f"✅ Données chargées : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
    return df.copy()


# ════════════════════════════════════════════════════════════════════════════
# 2. QUALITÉ DES DONNÉES
# ════════════════════════════════════════════════════════════════════════════

def report_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Résumé des valeurs manquantes avec visualisation."""
    missing     = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    miss_df = (pd.DataFrame({'Nb Manquants': missing, '% Manquants': missing_pct})
                 .query('`Nb Manquants` > 0')
                 .sort_values('% Manquants', ascending=False))

    print(f"📌 {len(miss_df)} colonne(s) avec valeurs manquantes :\n")
    print(miss_df.to_string())

    if len(miss_df) > 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = [COLORS['churn'] if v > 30 else COLORS['warn']
                  for v in miss_df['% Manquants']]
        miss_df['% Manquants'].plot(kind='barh', ax=ax, color=colors)
        ax.axvline(30, color='red', linestyle='--', linewidth=1.5, label='Seuil 30%')
        ax.set_title('Taux de Valeurs Manquantes', fontweight='bold')
        ax.set_xlabel('Pourcentage (%)')
        ax.legend()
        for i, v in enumerate(miss_df['% Manquants']):
            ax.text(v + 0.2, i, f'{v:.1f}%', va='center')
        plt.tight_layout()
        plt.savefig(RPT_PATH / 'missing_values.png', dpi=150)
        plt.close()
        print(f"\n💾 Graphique sauvegardé → {RPT_PATH / 'missing_values.png'}")

    return miss_df


def report_duplicates(df: pd.DataFrame) -> None:
    """Détecte les lignes et identifiants dupliqués."""
    n_dup_rows = df.duplicated().sum()
    n_dup_ids  = df['CustomerID'].duplicated().sum() if 'CustomerID' in df.columns else 'N/A'
    print(f"Lignes dupliquées exactes : {n_dup_rows}")
    print(f"CustomerID dupliqués      : {n_dup_ids}")
    if n_dup_rows == 0:
        print("✅ Aucun doublon détecté")


def report_outliers(df: pd.DataFrame) -> None:
    """Affiche les valeurs aberrantes connues dans SupportTickets et Satisfaction."""
    print("═══ SupportTicketsCount ═══")
    if 'SupportTicketsCount' in df.columns:
        ab = df['SupportTicketsCount'].isin([-1, 999])
        print(df['SupportTicketsCount'].value_counts().sort_index().to_string())
        print(f"\n  Aberrantes (-1, 999) : {ab.sum()} lignes ({ab.mean()*100:.1f}%)")

    print("\n═══ SatisfactionScore ═══")
    if 'SatisfactionScore' in df.columns:
        ab = df['SatisfactionScore'].isin([-1, 0, 99])
        print(df['SatisfactionScore'].value_counts().sort_index().to_string())
        print(f"\n  Aberrantes (-1, 0, 99) : {ab.sum()} lignes ({ab.mean()*100:.1f}%)")


# ════════════════════════════════════════════════════════════════════════════
# 3. VISUALISATIONS GÉNÉRIQUES
# ════════════════════════════════════════════════════════════════════════════

def plot_distributions(df: pd.DataFrame, features: list, title: str,
                       filename: str, color: str = 'main') -> None:
    """Histogrammes + médiane pour une liste de features."""
    n   = len(features)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, features):
        data = df[col].dropna()
        ax.hist(data, bins=35, color=COLORS[color], edgecolor='white', alpha=0.85)
        ax.axvline(data.median(), color='red', linestyle='--',
                   label=f'Médiane: {data.median():.1f}')
        ax.set_title(col, fontweight='bold')
        ax.legend(fontsize=8)
    plt.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(RPT_PATH / filename, dpi=150)
    plt.close()
    print(f"💾 {filename} sauvegardé")


def plot_churn_by_feature(df: pd.DataFrame, col: str,
                          global_churn_pct: float, filename: str) -> None:
    """Taux de churn par catégorie d'une feature."""
    data = (df.groupby(col)['Churn'].mean() * 100).sort_values(ascending=False)
    colors = [COLORS['churn'] if v > 50 else COLORS['warn'] if v > 25 else COLORS['safe']
              for v in data]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(data.index, data.values, color=colors, edgecolor='white')
    ax.axhline(global_churn_pct, color='navy', linestyle='--', linewidth=1.5,
               label=f'Moyenne ({global_churn_pct:.1f}%)')
    for bar, val in zip(bars, data.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', fontweight='bold')
    ax.set_title(f'Taux de Churn par {col}', fontsize=13, fontweight='bold')
    ax.set_ylabel('Taux de Churn (%)')
    ax.set_ylim(0, 110)
    ax.legend()
    plt.tight_layout()
    plt.savefig(RPT_PATH / filename, dpi=150)
    plt.close()
    print(f"💾 {filename} sauvegardé")


def plot_correlation_heatmap(df: pd.DataFrame, top_n: int = 15,
                             target: str = 'Churn') -> None:
    """Heatmap de corrélation des top_n features avec la cible."""
    num_df    = df.select_dtypes(include='number')
    corr_churn = num_df.corr()[target].drop(target).sort_values(key=abs, ascending=False)
    top_features = corr_churn.head(top_n).index.tolist() + [target]
    corr_matrix  = df[top_features].corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
                center=0, square=True, linewidths=0.5, ax=ax,
                cbar_kws={'shrink': 0.8}, annot_kws={'size': 8})
    ax.set_title(f'Matrice de Corrélation — Top {top_n} Features & {target}',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(RPT_PATH / 'correlation_heatmap.png', dpi=150)
    plt.close()
    print(f"💾 correlation_heatmap.png sauvegardé")
    return corr_churn


# ════════════════════════════════════════════════════════════════════════════
# 4. IP UTILITIES
# ════════════════════════════════════════════════════════════════════════════

def is_private_ip(ip) -> int:
    """Retourne 1 si l'IP est privée (RFC 1918), 0 sinon."""
    try:
        parts = [int(x) for x in str(ip).split('.')]
        return int(
            parts[0] == 10 or
            (parts[0] == 172 and 16 <= parts[1] <= 31) or
            (parts[0] == 192 and parts[1] == 168)
        )
    except Exception:
        return 0


def get_ip_first_octet(ip) -> int:
    """Extrait le premier octet de l'adresse IP."""
    try:
        return int(str(ip).split('.')[0])
    except Exception:
        return 0
