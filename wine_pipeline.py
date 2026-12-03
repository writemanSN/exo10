"""Pipeline complet de classification multiclasse sur le jeu Wine (Étape 10 du TP)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelEvaluation:
    """Résultats de validation croisée et d'évaluation finale pour un modèle."""

    name: str
    param_name: str
    param_values: list[Any]
    cv_scores: list[float]
    best_param: Any
    best_cv_f1: float
    estimator: Any
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    confusion: np.ndarray
    report: dict[str, Any]
    y_pred: np.ndarray


def load_wine_dataset() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Charge le jeu Wine de scikit-learn sous forme de DataFrame/Series."""
    wine = load_wine(as_frame=True)
    X = wine.data.copy()
    y = wine.target.copy()
    target_names = [str(name) for name in wine.target_names]
    return X, y, target_names


def explore_dataset(X: pd.DataFrame, y: pd.Series, target_names: list[str]) -> dict[str, Any]:
    """Calcule les statistiques d'exploration : classes, valeurs manquantes et échelles."""
    counts = y.value_counts().sort_index()
    props = y.value_counts(normalize=True).sort_index()
    class_summary = pd.DataFrame(
        {
            "Classe (id)": counts.index,
            "Libellé": [target_names[i] for i in counts.index],
            "Effectif": counts.values,
            "Proportion (%)": (props.values * 100).round(2),
        }
    )

    missing_total = int(X.isna().sum().sum())

    desc = X.describe().T[["min", "mean", "std", "max"]].copy()
    desc["amplitude (max - min)"] = desc["max"] - desc["min"]
    desc = desc.round(4)

    return {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "class_summary": class_summary,
        "missing_total": missing_total,
        "scale_summary": desc,
    }


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.30,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Découpe le jeu en entraînement et test avec stratification sur la cible."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def _evaluate_candidate_grid(
    name: str,
    param_name: str,
    param_values: list[Any],
    builder: Any,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_te: pd.DataFrame,
    y_te: pd.Series,
    target_names: list[str],
    cv: StratifiedKFold,
) -> ModelEvaluation:
    """Règle un hyperparamètre par validation croisée F1-macro puis évalue sur le test."""
    cv_scores: list[float] = []
    for val in param_values:
        est = builder(val)
        scores = cross_val_score(est, X_tr, y_tr, cv=cv, scoring="f1_macro")
        cv_scores.append(float(scores.mean()))

    best_idx = int(np.argmax(cv_scores))
    best_param = param_values[best_idx]
    best_cv_f1 = cv_scores[best_idx]

    final_model = builder(best_param)
    final_model.fit(X_tr, y_tr)
    y_pred = final_model.predict(X_te)

    return ModelEvaluation(
        name=name,
        param_name=param_name,
        param_values=param_values,
        cv_scores=cv_scores,
        best_param=best_param,
        best_cv_f1=best_cv_f1,
        estimator=final_model,
        accuracy=float(accuracy_score(y_te, y_pred)),
        precision_macro=float(precision_score(y_te, y_pred, average="macro")),
        recall_macro=float(recall_score(y_te, y_pred, average="macro")),
        f1_macro=float(f1_score(y_te, y_pred, average="macro")),
        confusion=confusion_matrix(y_te, y_pred),
        report=classification_report(
            y_te, y_pred, target_names=target_names, digits=3, output_dict=True
        ),
        y_pred=y_pred,
    )


def run_wine_experiment(
    test_size: float = 0.30,
    random_state: int = 42,
    cv_splits: int = 5,
) -> dict[str, Any]:
    """Exécute tout le pipeline de l'étape 10 sur load_wine et retourne les résultats."""
    X, y, target_names = load_wine_dataset()
    exploration = explore_dataset(X, y, target_names)
    X_tr, X_te, y_tr, y_te = split_dataset(X, y, test_size=test_size, random_state=random_state)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    specs = [
        (
            "k-NN (StandardScaler)",
            "n_neighbors",
            [1, 3, 5, 7, 9, 11, 15],
            lambda k: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
        ),
        (
            "Régression Logistique (StandardScaler)",
            "C",
            [0.01, 0.1, 1.0, 10.0, 50.0],
            lambda c: make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, max_iter=2000, random_state=random_state),
            ),
        ),
        (
            "Forêt Aléatoire",
            "max_depth",
            [2, 3, 5, 8, None],
            lambda d: RandomForestClassifier(
                n_estimators=200, max_depth=d, random_state=random_state
            ),
        ),
    ]

    evaluations: list[ModelEvaluation] = [
        _evaluate_candidate_grid(
            name, pname, pvals, builder, X_tr, y_tr, X_te, y_te, target_names, cv
        )
        for name, pname, pvals, builder in specs
    ]

    comparison_df = pd.DataFrame(
        [
            {
                "Modèle": ev.name,
                "Meilleur hyperparamètre": f"{ev.param_name} = {ev.best_param}",
                "F1-macro CV (train)": round(ev.best_cv_f1, 4),
                "Exactitude (test)": round(ev.accuracy, 4),
                "Précision macro (test)": round(ev.precision_macro, 4),
                "Rappel macro (test)": round(ev.recall_macro, 4),
                "F1-macro (test)": round(ev.f1_macro, 4),
            }
            for ev in evaluations
        ]
    ).sort_values(by="F1-macro (test)", ascending=False, ignore_index=True)

    best_model = max(evaluations, key=lambda ev: (ev.best_cv_f1, ev.f1_macro))

    return {
        "X": X,
        "y": y,
        "target_names": target_names,
        "exploration": exploration,
        "X_tr": X_tr,
        "X_te": X_te,
        "y_tr": y_tr,
        "y_te": y_te,
        "evaluations": evaluations,
        "comparison": comparison_df,
        "best_model": best_model,
    }
