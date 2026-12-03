# TP Machine Learning — Étape 10 : Pipeline complet sur `load_wine` (UASZ)

**Université Assane Seck de Ziguinchor** — Master 2 Génie Logiciel  
Cours de Machine Learning — Classification multiclasse avec `scikit-learn` et **Streamlit**.

## Contenu du dépôt
- `wine_pipeline.py` : module Python réutilisable (chargement `load_wine`, exploration, découpage stratifié, validation croisée 5 plis `f1_macro`, évaluation sur le jeu de test).
- `app.py` : application interactive **Streamlit** (exploration, courbes de validation croisée, matrices de confusion, justification des choix, simulateur de prédiction).
- `TP_Etape10_Wine_Pipeline.ipynb` : notebook Jupyter complet et exécuté répondant pas à pas aux consignes de l'étape 10.
- `requirements.txt` : dépendances pour déploiement sur Streamlit Community Cloud.

## Exécution locale

```bash
python -m venv .venv
source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
