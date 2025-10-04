
# 💹 Barbell Momentum AI — Streamlit

Dashboard pour exécuter une stratégie **Barbell Momentum** (80% Core / 20% Momentum) pour un concours sur 1 mois.

## Déploiement (Streamlit Cloud)
1. Crée un nouveau repo GitHub et copie ces fichiers à la racine :
   - `app.py`
   - `requirements.txt`
   - `universe.csv` (optionnel; sinon fallback intégré)
   - `.gitignore`
2. Va sur https://streamlit.io/cloud → **New app** → sélectionne ton repo → déploie.
3. C’est tout ✅

## Utilisation
- Dans la barre latérale, règle le **Core ratio**, le **nombre de titres momentum**, **STOP/TP**, **earnings window** et l’**ETF de repli**.
- Clique **Scanner le marché** → puis **Générer l'allocation**.
- Télécharge **barbell_trade_plan.csv** et **logs** si besoin.
- Enregistre un **snapshot** quotidien pour suivre le P&L.

## Données
- Par défaut, l’univers est lu depuis `universe.csv` (colonne `ticker`). Tu peux aussi l’importer via l’UI.
- Les prix sont récupérés avec `yfinance` (période 6 mois, daily).

## Remarques
- Ce dashboard est **pédagogique**. Il ne place aucun ordre réel.
- Les stops/take profits sont des **alertes** (simulation).

Made by Gloire N’kela Ouad × ChatGPT — 2025
