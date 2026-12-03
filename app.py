"""Application Streamlit — Étape 10 du TP Machine Learning (UASZ Master 2 GL)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from wine_pipeline import run_wine_experiment

st.set_page_config(
    page_title="Wine Classifier — TP ML UASZ (Étape 10)",
    page_icon="🍷",
    layout="wide",
)

st.title("🍷 Classification Multiclasse — Jeu de données Wine")
st.caption(
    "Université Assane Seck de Ziguinchor · Master 2 Génie Logiciel · "
    "TP Machine Learning — Étape 10 : Pipeline complet sur `load_wine` (scikit-learn)"
)

with st.sidebar:
    st.header("⚙️ Paramètres du pipeline")
    test_size = st.slider(
        "Proportion du jeu de test", min_value=0.20, max_value=0.40, value=0.30, step=0.05
    )
    cv_splits = st.slider(
        "Nombre de plis (Validation croisée)", min_value=3, max_value=10, value=5, step=1
    )
    random_state = st.number_input("Graine aléatoire (random_state)", min_value=0, value=42, step=1)
    st.markdown("---")
    st.markdown(
        "**Contraintes de l'Étape 10 :**\n"
        "- Exploration rapide (classes, NaN, échelles)\n"
        "- Split stratifié train / test\n"
        "- ≥ 2 modèles comparés + CV\n"
        "- Évaluation test + matrice de confusion\n"
        "- Justification des choix"
    )


@st.cache_data(show_spinner="Entraînement et validation croisée en cours…")
def cached_experiment(ts: float, rs: int, k_cv: int):
    return run_wine_experiment(test_size=ts, random_state=rs, cv_splits=k_cv)


res = cached_experiment(test_size, int(random_state), cv_splits)
X: pd.DataFrame = res["X"]
y: pd.Series = res["y"]
target_names: list[str] = res["target_names"]
exp = res["exploration"]
X_tr: pd.DataFrame = res["X_tr"]
X_te: pd.DataFrame = res["X_te"]
y_tr: pd.Series = res["y_tr"]
y_te: pd.Series = res["y_te"]
evaluations = res["evaluations"]
best_model = res["best_model"]

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Exploration des données",
        "2. Découpage & Validation croisée",
        "3. Évaluation Test & Justification",
        "4. Prédire un vin (Démo)",
    ]
)

# ------------------------------------------------------------------ Tab 1
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Échantillons (vins)", exp["n_samples"])
    c2.metric("Variables chimiques", exp["n_features"])
    c3.metric("Classes", len(target_names))
    c4.metric("Valeurs manquantes", exp["missing_total"])

    col_left, col_right = st.columns([1, 1.3])
    with col_left:
        st.subheader("Répartition des 3 classes")
        st.dataframe(exp["class_summary"], use_container_width=True, hide_index=True)

        fig_cls, ax_cls = plt.subplots(figsize=(5, 3.2))
        bars = ax_cls.bar(
            exp["class_summary"]["Libellé"],
            exp["class_summary"]["Effectif"],
            color=["#0b5052", "#0284c7", "#d97706"],
        )
        ax_cls.set_ylabel("Nombre de vins")
        ax_cls.set_title("Distribution des classes (Wine)")
        ax_cls.bar_label(bars)
        st.pyplot(fig_cls)
        plt.close(fig_cls)

    with col_right:
        st.subheader("Comparaison des échelles (min, moyenne, écart-type, max)")
        st.dataframe(exp["scale_summary"], use_container_width=True)
        st.info(
            "Observation clé : `proline` varie de **278 à 1680** tandis que "
            "`nonflavanoid_phenols` varie de **0.13 à 0.66**. Sans standardisation, "
            "les distances euclidiennes (k-NN) et la régularisation (Régression Logistique) "
            "seraient dominées par les variables à grande échelle."
        )

    with st.expander("Aperçu des premières lignes du jeu de données"):
        preview = X.copy()
        preview["classe"] = [target_names[i] for i in y]
        st.dataframe(preview.head(10), use_container_width=True)

# ------------------------------------------------------------------ Tab 2
with tab2:
    st.subheader("Découpage entraînement / test stratifié")
    s1, s2, s3 = st.columns(3)
    s1.metric("Taille entraînement", f"{len(X_tr)} ({100 * (1 - test_size):.0f} %)")
    s2.metric("Taille test", f"{len(X_te)} ({100 * test_size:.0f} %)")
    s3.metric("Plis CV (stratifiés)", cv_splits)

    split_df = pd.DataFrame(
        {
            "Classe": target_names,
            "Train": [int((y_tr == i).sum()) for i in range(len(target_names))],
            "Test": [int((y_te == i).sum()) for i in range(len(target_names))],
        }
    )
    st.dataframe(split_df, use_container_width=True, hide_index=True)

    st.subheader("Réglage des hyperparamètres par validation croisée (F1-macro)")
    cols = st.columns(len(evaluations))
    for col, ev in zip(cols, evaluations):
        with col:
            st.markdown(f"**{ev.name}**")
            st.caption(f"Meilleur : `{ev.param_name} = {ev.best_param}` (CV F1 = **{ev.best_cv_f1:.3f}**)")
            fig_cv, ax_cv = plt.subplots(figsize=(4.5, 3.0))
            labels = [str(v) for v in ev.param_values]
            ax_cv.plot(labels, ev.cv_scores, marker="o", color="#0b5052", linewidth=2)
            ax_cv.set_xlabel(ev.param_name)
            ax_cv.set_ylabel("F1-macro moyen (CV)")
            ax_cv.set_ylim(max(0.5, min(ev.cv_scores) - 0.05), 1.01)
            ax_cv.grid(True, linestyle="--", alpha=0.4)
            st.pyplot(fig_cv)
            plt.close(fig_cv)

# ------------------------------------------------------------------ Tab 3
with tab3:
    st.subheader("Comparaison finale sur le jeu de test (jamais vu pendant le réglage)")
    st.dataframe(res["comparison"], use_container_width=True, hide_index=True)
    st.success(
        f"Modèle retenu : **{best_model.name}** (`{best_model.param_name} = {best_model.best_param}`) "
        f"— F1-macro test = **{best_model.f1_macro:.3f}**, Exactitude = **{best_model.accuracy:.3f}**."
    )

    st.subheader("Matrices de confusion (3 × 3)")
    cm_cols = st.columns(len(evaluations))
    for col, ev in zip(cm_cols, evaluations):
        with col:
            st.markdown(f"**{ev.name}**")
            fig_cm, ax_cm = plt.subplots(figsize=(3.8, 3.3))
            im = ax_cm.imshow(ev.confusion, cmap="Greens")
            ax_cm.set_xticks(range(len(target_names)))
            ax_cm.set_yticks(range(len(target_names)))
            ax_cm.set_xticklabels(target_names, rotation=20)
            ax_cm.set_yticklabels(target_names)
            ax_cm.set_xlabel("Prédit")
            ax_cm.set_ylabel("Vrai")
            for i in range(len(target_names)):
                for j in range(len(target_names)):
                    val = int(ev.confusion[i, j])
                    color = "white" if val > ev.confusion.max() / 2 else "black"
                    ax_cm.text(j, i, str(val), ha="center", va="center", color=color, fontweight="bold")
            fig_cm.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
            st.pyplot(fig_cm)
            plt.close(fig_cm)

    with st.expander("Rapport détaillé par classe (meilleur modèle)"):
        rep_df = pd.DataFrame(best_model.report).T.round(3)
        st.dataframe(rep_df, use_container_width=True)

    rf_eval = next(ev for ev in evaluations if "Forêt" in ev.name)
    with st.expander("Variables les plus discriminantes (Forêt Aléatoire)"):
        imp = pd.Series(rf_eval.estimator.feature_importances_, index=X.columns).sort_values()
        fig_imp, ax_imp = plt.subplots(figsize=(7, 4))
        imp.plot(kind="barh", ax=ax_imp, color="#0b5052")
        ax_imp.set_xlabel("Importance")
        ax_imp.set_title("Importance des 13 mesures chimiques (RandomForest)")
        st.pyplot(fig_imp)
        plt.close(fig_imp)

    st.subheader("Justification des choix (Prétraitement, Modèle, Métrique)")
    st.markdown(
        """
- **Prétraitement (`StandardScaler` dans un `Pipeline`)** : Les 13 variables chimiques présentent des ordres de grandeur très différents (ex. `proline` jusqu'à 1680 contre `nonflavanoid_phenols` < 0,7). La standardisation est indispensable pour k-NN (distances euclidiennes) et la Régression Logistique (régularisation L2). L'intégration dans un `Pipeline` garantit que la moyenne et l'écart-type sont appris **uniquement sur les plis d'entraînement**, éliminant toute fuite de données. La Forêt Aléatoire étant invariante aux transformations monotones d'échelle, elle ne nécessite pas de standardisation.
- **Découpage (`stratify=y`)** : Avec seulement 178 observations réparties en 3 classes légèrement déséquilibrées (59 / 71 / 48), la stratification préserve exactement les proportions dans l'entraînement (70 %) et le test (30 %), et la validation croisée stratifiée à 5 plis stabilise le choix d'hyperparamètre.
- **Métrique (`f1_score(..., average="macro")`)** : Dans un problème multiclasse où les 3 cépages ont la même importance métier malgré des effectifs légèrement inégaux, le **F1-macro** attribue un poids égal à chaque classe et sanctionne à la fois les faux positifs et les faux négatifs.
- **Modèle retenu** : La comparaison montre d'excellentes performances après standardisation et réglage par CV ; on retient le modèle maximisant le **F1-macro en validation croisée** tout en conservant une généralisation solide sur le jeu de test (matrice de confusion quasi diagonale).
        """
    )

# ------------------------------------------------------------------ Tab 4
with tab4:
    st.subheader("Tester le modèle en direct sur un profil chimique de vin")
    model_choice = st.selectbox(
        "Modèle utilisé pour la prédiction",
        [ev.name for ev in evaluations],
        index=[ev.name for ev in evaluations].index(best_model.name),
    )
    chosen_eval = next(ev for ev in evaluations if ev.name == model_choice)

    preset_idx = st.selectbox(
        "Pré-remplir avec un échantillon réel du jeu de test :",
        options=list(range(len(X_te))),
        format_func=lambda i: f"Vin test #{i + 1} (vraie classe : {target_names[int(y_te.iloc[i])]})",
    )
    base_row = X_te.iloc[preset_idx]

    input_vals = {}
    cols_in = st.columns(3)
    for idx, feat in enumerate(X.columns):
        with cols_in[idx % 3]:
            fmin = float(X[feat].min())
            fmax = float(X[feat].max())
            step = max((fmax - fmin) / 100.0, 0.01)
            input_vals[feat] = st.slider(
                feat,
                min_value=fmin,
                max_value=fmax,
                value=float(base_row[feat]),
                step=step,
            )

    sample_df = pd.DataFrame([input_vals])
    pred_class = int(chosen_eval.estimator.predict(sample_df)[0])
    proba = chosen_eval.estimator.predict_proba(sample_df)[0]

    st.markdown("---")
    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Classe prédite", target_names[pred_class])
        st.caption(f"Vraie classe de l'exemple initial : **{target_names[int(y_te.iloc[preset_idx])]}**")
    with r2:
        proba_df = pd.DataFrame(
            {"Classe": target_names, "Probabilité (%)": np.round(proba * 100, 2)}
        )
        st.bar_chart(proba_df.set_index("Classe"))
