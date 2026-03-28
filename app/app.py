"""
app/app.py — Interface Web Flask pour la prédiction Churn
Projet : Analyse Comportementale Clientèle Retail (E-commerce Cadeaux)

Lancer :
  cd app
  python app.py
Puis ouvrir http://127.0.0.1:5000
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# ─── Chemins ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
MDL_PATH = BASE_DIR / 'models'

# ─── Chargement des artefacts au démarrage ──────────────────────────────────
ARTEFACTS = {}
for name, fname in [('scaler', 'scaler.joblib'),
                    ('pca',    'pca.joblib'),
                    ('clf',    'best_classifier.joblib'),
                    ('km',     'kmeans.joblib')]:
    p = MDL_PATH / fname
    if p.exists():
        ARTEFACTS[name] = joblib.load(p)


# ════════════════════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Reçoit un JSON de features client et retourne la prédiction."""
    try:
        data = request.get_json(force=True)

        # Construire un DataFrame minimal
        df = pd.DataFrame([data])

        # Feature Engineering
        df['MonetaryPerDay'] = df.get('MonetaryTotal', pd.Series([0])) / (df.get('Recency', pd.Series([1])) + 1)
        df['AvgBasketValue'] = df.get('MonetaryTotal', pd.Series([0])) / df.get('Frequency', pd.Series([1]))
        tenure_col = 'CustomerTenureDays' if 'CustomerTenureDays' in df.columns else 'CustomerTenure'
        if tenure_col in df.columns:
            df['TenureRatio'] = df['Recency'] / (df[tenure_col] + 1)
        else:
            df['TenureRatio'] = 0

        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        # Alignement + scaling
        scaler = ARTEFACTS.get('scaler')
        clf    = ARTEFACTS.get('clf')

        if scaler is None or clf is None:
            return jsonify({'error': 'Modèles non disponibles — lancer train_model.py'}), 503

        expected_cols = scaler.feature_names_in_
        for col in expected_cols:
            if col not in df.columns:
                df[col] = 0
        X = df[expected_cols].fillna(0).astype(float)
        X_scaled = scaler.transform(X)

        proba      = float(clf.predict_proba(X_scaled)[0, 1])
        prediction = int(clf.predict(X_scaled)[0])

        def risk_label(p):
            if p < 0.25: return 'Faible'
            if p < 0.50: return 'Modéré'
            if p < 0.75: return 'Élevé'
            return 'Critique'

        # Cluster
        cluster = -1
        pca = ARTEFACTS.get('pca')
        km  = ARTEFACTS.get('km')
        if pca and km:
            X_pca   = pca.transform(X_scaled)
            cluster = int(km.predict(X_pca)[0])

        return jsonify({
            'churn_predicted'   : prediction,
            'churn_probability' : round(proba * 100, 1),
            'churn_risk_label'  : risk_label(proba),
            'cluster'           : cluster,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/health')
def health():
    """Endpoint de santé pour vérifier que l'API fonctionne."""
    loaded = list(ARTEFACTS.keys())
    return jsonify({'status': 'ok', 'models_loaded': loaded})


# ════════════════════════════════════════════════════════════════════════════
# TEMPLATE HTML (inline pour simplicité)
# ════════════════════════════════════════════════════════════════════════════

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Churn Predictor — E-commerce Cadeaux</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #f0f4f8; color: #333; }
  header { background: #2c3e50; color: white; padding: 20px 40px; }
  header h1 { font-size: 1.6rem; }
  header p  { font-size: .9rem; opacity: .8; margin-top: 4px; }
  main { max-width: 860px; margin: 30px auto; padding: 0 20px; }
  .card { background: white; border-radius: 10px; padding: 28px;
          box-shadow: 0 2px 10px rgba(0,0,0,.08); margin-bottom: 24px; }
  h2 { font-size: 1.1rem; margin-bottom: 18px; color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 6px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 14px; }
  label { display: block; font-size: .85rem; font-weight: 600; margin-bottom: 4px; color: #555; }
  input  { width: 100%; padding: 8px 10px; border: 1px solid #ddd; border-radius: 6px;
           font-size: .9rem; transition: border .2s; }
  input:focus { outline: none; border-color: #3498db; }
  .btn { display: block; width: 100%; padding: 13px; background: #3498db; color: white;
         border: none; border-radius: 8px; font-size: 1rem; font-weight: 600;
         cursor: pointer; margin-top: 10px; transition: background .2s; }
  .btn:hover { background: #217dbb; }
  #result { display: none; }
  .result-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }
  .metric { text-align: center; padding: 18px; border-radius: 8px; }
  .metric span { display: block; font-size: 2rem; font-weight: 700; }
  .metric p  { font-size: .8rem; margin-top: 4px; opacity: .8; }
  .risk-Faible   { background: #d5f5e3; color: #1e8449; }
  .risk-Modéré   { background: #fef9e7; color: #b7950b; }
  .risk-Élevé    { background: #fdebd0; color: #ca6f1e; }
  .risk-Critique { background: #fadbd8; color: #a93226; }
  .badge { display: inline-block; padding: 4px 12px; border-radius: 20px; font-weight: 700; font-size: 1.1rem; }
</style>
</head>
<body>
<header>
  <h1>🛍️ Churn Predictor — E-commerce Cadeaux</h1>
  <p>Saisissez les caractéristiques d'un client pour estimer son risque de départ</p>
</header>
<main>
  <div class="card">
    <h2>Données Client</h2>
    <div class="grid">
      <div><label>Recency (jours)</label><input type="number" id="Recency" value="30" min="0"></div>
      <div><label>Frequency (commandes)</label><input type="number" id="Frequency" value="10" min="1"></div>
      <div><label>MonetaryTotal (£)</label><input type="number" id="MonetaryTotal" value="800" step="0.01"></div>
      <div><label>Age (ans)</label><input type="number" id="Age" value="38" min="18" max="90"></div>
      <div><label>CustomerTenureDays</label><input type="number" id="CustomerTenureDays" value="365"></div>
      <div><label>SatisfactionScore (1-5)</label><input type="number" id="SatisfactionScore" value="3" min="1" max="5"></div>
      <div><label>SupportTicketsCount</label><input type="number" id="SupportTicketsCount" value="1" min="0"></div>
      <div><label>ReturnRatio (0-1)</label><input type="number" id="ReturnRatio" value="0.05" step="0.01" min="0" max="1"></div>
      <div><label>UniqueProducts</label><input type="number" id="UniqueProducts" value="20" min="1"></div>
      <div><label>CancelledTrans</label><input type="number" id="CancelledTrans" value="0" min="0"></div>
    </div>
    <button class="btn" onclick="predict()">🔍 Prédire le Churn</button>
  </div>

  <div class="card" id="result">
    <h2>Résultat de la Prédiction</h2>
    <div class="result-grid">
      <div class="metric" id="risk-box">
        <span id="risk-label">—</span>
        <p>Niveau de Risque</p>
      </div>
      <div class="metric" style="background:#eaf4fb;">
        <span id="proba-val" style="color:#2980b9;">—</span>
        <p>Probabilité de Churn</p>
      </div>
      <div class="metric" style="background:#f4ecf7;">
        <span id="pred-val" style="color:#6c3483;">—</span>
        <p>Prédiction (0=Fidèle / 1=Parti)</p>
      </div>
      <div class="metric" style="background:#eafaf1;">
        <span id="cluster-val" style="color:#1e8449;">—</span>
        <p>Segment Client (Cluster)</p>
      </div>
    </div>
    <p id="error-msg" style="color:red;margin-top:12px;"></p>
  </div>
</main>

<script>
async function predict() {
  const fields = ['Recency','Frequency','MonetaryTotal','Age',
                  'CustomerTenureDays','SatisfactionScore',
                  'SupportTicketsCount','ReturnRatio',
                  'UniqueProducts','CancelledTrans'];
  const payload = {};
  fields.forEach(f => { payload[f] = parseFloat(document.getElementById(f).value) || 0; });

  try {
    const res  = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    document.getElementById('result').style.display = 'block';
    document.getElementById('error-msg').textContent = '';

    if (data.error) {
      document.getElementById('error-msg').textContent = '⚠️ ' + data.error;
      return;
    }

    const riskBox = document.getElementById('risk-box');
    riskBox.className = 'metric risk-' + data.churn_risk_label;
    document.getElementById('risk-label').textContent = data.churn_risk_label;
    document.getElementById('proba-val').textContent  = data.churn_probability + ' %';
    document.getElementById('pred-val').textContent   = data.churn_predicted === 1 ? '1 — Parti' : '0 — Fidèle';
    document.getElementById('cluster-val').textContent = data.cluster >= 0 ? 'Cluster ' + data.cluster : 'N/A';
  } catch(e) {
    document.getElementById('result').style.display = 'block';
    document.getElementById('error-msg').textContent = '⚠️ Erreur réseau : ' + e.message;
  }
}
</script>
</body>
</html>"""


# ─── Écrire le template dans app/templates/ ─────────────────────────────────
templates_dir = Path(__file__).resolve().parent / 'templates'
templates_dir.mkdir(exist_ok=True)
(templates_dir / 'index.html').write_text(HTML_TEMPLATE, encoding='utf-8')


if __name__ == '__main__':
    print("🚀 Serveur Flask démarré → http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
