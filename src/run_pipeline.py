"""Tum projeyi bastan sona calistirir: veri, egitim, test, kayit.

Calistirmak icin: python -m src.run_pipeline
Ayni fonksiyonlar proje.ipynb icinde de kullaniliyor.
"""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CV_FOLDS,
    FEATURE_COLUMNS,
    PHYSICS_FEATURES,
    PRIMARY_METRIC,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_SIZE,
)
from src.data_prep import (
    create_train_test_split,
    generate_eda_artifacts,
    load_raw_data,
    split_features_target,
)
from src.evaluate import evaluate_model_on_test, save_evaluation_plots, select_champion
from src.experiment import (
    VARIANTS,
    experiments_table,
    run_algorithm_experiments,
    save_experiment_plot,
    select_best_variant,
    serializable_row,
)
from src.models import get_baseline_spec, get_model_specs
from src.parametre_analizi import run_parameter_analysis
from src.trainer import build_cv_splitter, train_and_tune_model


def _build_demo_presets(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    champion_estimator: Any,
) -> dict[str, dict[str, Any]]:
    """Arayuz icin test verisinden bir normal ve bir arizali kayit secer."""
    normal_df = X_test[y_test == 0]
    failure_df = X_test[y_test == 1]
    normal_probs = champion_estimator.predict_proba(normal_df)[:, 1]
    failure_probs = champion_estimator.predict_proba(failure_df)[:, 1]

    normal_row = normal_df.iloc[int(normal_probs.argmin())]
    failure_row = failure_df.iloc[int(failure_probs.argmax())]

    def to_clean_dict(row: pd.Series) -> dict[str, Any]:
        return {
            col: (str(row[col]) if col == "Type" else float(row[col]))
            for col in FEATURE_COLUMNS
        }

    return {
        "normal_sample": to_clean_dict(normal_row),
        "failure_sample": to_clean_dict(failure_row),
    }


def evaluate_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: Any,
) -> dict[str, Any]:
    """Her seye 'Normal' diyen basit modeli (taban) dener."""
    trained = train_and_tune_model(get_baseline_spec(), X_train, y_train, cv=cv, scoring=PRIMARY_METRIC)
    evaluation = evaluate_model_on_test(trained, X_test, y_test)
    evaluation.update({"variant": "ham", "variant_label": "Ham", "smote": False, "physics": False})
    return evaluation


def finalize_and_save(
    baseline_eval: dict[str, Any],
    experiment_rows: list[dict[str, Any]],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    eda_summary: dict[str, Any],
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Her modelin en iyi kosulunu secer; modelleri, grafikleri ve metrikleri kaydeder."""
    plots_dir = artifacts_dir / "plots"
    models_dir = artifacts_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Her algoritma icin 4 kosuldan CV F1'i en yuksek olan son model olur
    final_evals: list[dict[str, Any]] = [baseline_eval]
    estimators: dict[str, Any] = {}
    for key in dict.fromkeys(r["key"] for r in experiment_rows):
        best = select_best_variant([r for r in experiment_rows if r["key"] == key])
        final_evals.append(best)
        estimators[key] = best["_estimator"]
        joblib.dump(best["_estimator"], models_dir / f"{key}.joblib")

    champion_key = select_champion(final_evals)
    save_evaluation_plots(final_evals, plots_dir=plots_dir)
    save_experiment_plot(experiment_rows, plots_dir / "deney_karsilastirma.png")
    experiments_table(experiment_rows).round(4).to_csv(
        artifacts_dir / "deney_sonuclari.csv", index=False
    )

    payload = {
        "dataset": {
            "rows": eda_summary["rows"],
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "random_state": RANDOM_STATE,
            "primary_metric": PRIMARY_METRIC,
            "features": FEATURE_COLUMNS,
            "physics_features": PHYSICS_FEATURES,
        },
        "champion_key": champion_key,
        "champion_selection_rule": "5 katlı CV'de F1 ortalaması en yüksek model",
        "variant_selection_rule": (
            "Her algoritma 4 koşulda eğitildi. Son model CV F1'i en yüksek koşul "
            "(test verisine bakmadan)."
        ),
        "variants": [v["label"] for v in VARIANTS],
        "models": [serializable_row({k: v for k, v in m.items() if k != "_curves"}) for m in final_evals],
        "experiments": [serializable_row(r) for r in experiment_rows],
        "demo_presets": _build_demo_presets(X_test, y_test, estimators[champion_key]),
    }

    with (artifacts_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def run_full_pipeline(
    data_path: Path = RAW_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    verbose: bool = False,
) -> dict[str, Any]:
    """Tum adimlari sirayla calistirir."""
    # Veriyi tanima (grafikler)
    raw_df = load_raw_data(data_path)
    eda_summary = generate_eda_artifacts(
        raw_df,
        plots_dir=artifacts_dir / "plots",
        summary_path=artifacts_dir / "eda_summary.json",
    )

    # Veriyi bol (80/20) ve sizinti sutunlarini cikar
    X, y = split_features_target(raw_df)
    X_train, X_test, y_train, y_test = create_train_test_split(X, y)
    cv = build_cv_splitter(cv_folds=CV_FOLDS, random_state=RANDOM_STATE)

    # Taban model + 4 model x 4 kosul deneyi
    baseline_eval = evaluate_baseline(X_train, y_train, X_test, y_test, cv)
    experiment_rows: list[dict[str, Any]] = []
    for spec in get_model_specs():
        experiment_rows += run_algorithm_experiments(
            spec, X_train, y_train, X_test, y_test, cv=cv, verbose=verbose
        )

    # En iyi kosullari kaydet (arayuz bunlari kullanir)
    payload = finalize_and_save(
        baseline_eval, experiment_rows, X_train, X_test, y_test, eda_summary, artifacts_dir
    )

    # Parametre analizi: her ayar tek tek denenir (sadece CV)
    specs = get_model_specs()
    best_rows = {
        s.key: select_best_variant([r for r in experiment_rows if r["key"] == s.key]) for s in specs
    }
    run_parameter_analysis(specs, best_rows, X_train, y_train, artifacts_dir, cv=cv)
    return payload


def _print_summary(payload: dict[str, Any]) -> None:
    """Sonuclari terminale yazar."""
    champion_key = payload["champion_key"]
    print(f"\nEn iyi model (CV F1): {champion_key}")
    print("-" * 110)
    print(
        f"{'Model':<26} {'Ekip':<14} {'Secilen kosul':<18} {'CV F1':>8} {'Test F1':>8} "
        f"{'Recall':>8} {'Prec':>8} {'ROC-AUC':>8} {'PR-AUC':>8}"
    )
    print("-" * 110)
    for m in payload["models"]:
        tm = m["test_metrics"]
        mark = " *" if m["key"] == champion_key else ""
        print(
            f"{(m['display_name'] + mark):<26} {m['owner']:<14} {m['variant_label']:<18} "
            f"{m['cv_f1_mean']:>8.4f} {tm['f1']:>8.4f} "
            f"{tm['recall']:>8.4f} {tm['precision']:>8.4f} "
            f"{tm['roc_auc']:>8.4f} {tm['pr_auc']:>8.4f}"
        )


if __name__ == "__main__":
    summary = run_full_pipeline(verbose=True)
    _print_summary(summary)
