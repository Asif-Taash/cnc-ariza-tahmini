"""Deney: her model 4 kosulda egitilir.

    1. Ham              : 6 girdi
    2. Ham + SMOTE      : 6 girdi, egitimde SMOTE
    3. Fiziksel         : 6 girdi + 3 fiziksel sutun
    4. Fiziksel + SMOTE : 9 sutun, egitimde SMOTE

Amac: SMOTE ve fiziksel sutunlar ise yariyor mu, gormek. Her modelin son hali
CV F1'i en yuksek kosuldan secilir (test verisine bakmadan).
"""

from pathlib import Path
import time
from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline as SkPipeline

from src.config import PRIMARY_METRIC, RANDOM_STATE
from src.data_prep import build_preprocessor
from src.evaluate import evaluate_model_on_test
from src.models import ModelSpec
from src.trainer import TrainedModelResult, build_cv_splitter, train_and_tune_model

VARIANTS: list[dict[str, Any]] = [
    {"key": "ham", "label": "Ham", "smote": False, "physics": False},
    {"key": "ham_smote", "label": "Ham + SMOTE", "smote": True, "physics": False},
    {"key": "fiziksel", "label": "Fiziksel", "smote": False, "physics": True},
    {"key": "fiziksel_smote", "label": "Fiziksel + SMOTE", "smote": True, "physics": True},
]
SMOTE_STRATEGIES = [0.1, 0.25, 0.5, 1.0]  # ariza / normal orani (1.0 = esit)


def build_smote_pipeline(
    spec: ModelSpec,
    use_physics: bool = False,
    sampling_strategy: float = 0.25,
    random_state: int = RANDOM_STATE,
) -> ImbPipeline:
    """SMOTE'lu pipeline kurar.

    SMOTE sadece fit sirasinda calisir. Dogrulama ve test verisine yapay ornek eklenmez.
    """
    prep = build_preprocessor(scale_numeric=spec.scale_numeric, use_physics=use_physics)
    # imblearn ic ice pipeline kabul etmiyor, o yuzden fiziksel adimi ayri ekliyoruz
    if isinstance(prep, SkPipeline):
        pre_steps = [
            ("physics", prep.named_steps["physics"]),
            ("preprocessor", prep.named_steps["columns"]),
        ]
    else:
        pre_steps = [("preprocessor", prep)]
    return ImbPipeline(
        steps=[
            *pre_steps,
            ("smote", SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)),
            ("classifier", clone(spec.estimator)),
        ]
    )


def build_smote_param_grid(spec: ModelSpec) -> dict[str, list[Any]]:
    """SMOTE varken class_weight kapatilir (iki kez agirlik olmasin) ve oran denenir."""
    grid: dict[str, list[Any]] = {"smote__sampling_strategy": list(SMOTE_STRATEGIES)}
    for key, values in spec.param_grid.items():
        if key.endswith("class_weight"):
            grid[key] = [None]
        elif spec.key == "mlp_classifier" and key == "classifier__alpha":
            grid[key] = [0.001, 0.01]
        elif spec.key == "mlp_classifier" and key == "classifier__learning_rate_init":
            grid[key] = [0.005]
        else:
            grid[key] = list(values)
    return grid


def train_with_smote(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold | None = None,
    use_physics: bool = False,
    scoring: str = PRIMARY_METRIC,
) -> TrainedModelResult:
    """SMOTE'lu modeli 5-katli CV ile ayarlar."""
    search = GridSearchCV(
        estimator=build_smote_pipeline(spec, use_physics=use_physics),
        param_grid=build_smote_param_grid(spec),
        cv=cv or build_cv_splitter(),
        scoring=scoring,
        refit=True,
        return_train_score=True,
        n_jobs=-1,
    )
    start = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - start

    best_idx = int(search.best_index_)
    cv_results = search.cv_results_
    return TrainedModelResult(
        spec=spec,
        best_estimator=search.best_estimator_,
        best_params=dict(search.best_params_),
        cv_f1_mean=float(cv_results["mean_test_score"][best_idx]),
        cv_f1_std=float(cv_results["std_test_score"][best_idx]),
        cv_train_f1_mean=float(cv_results["mean_train_score"][best_idx]),
        fit_seconds=round(elapsed, 3),
    )


def train_variant(
    spec: ModelSpec,
    variant: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold | None = None,
) -> TrainedModelResult:
    """Bir modeli tek bir kosulda egitir."""
    if variant["smote"]:
        return train_with_smote(spec, X_train, y_train, cv=cv, use_physics=variant["physics"])
    return train_and_tune_model(spec, X_train, y_train, cv=cv, use_physics=variant["physics"])


def run_algorithm_experiments(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedKFold | None = None,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Bir modeli 4 kosulda egitir ve test sonuclarini dondurur."""
    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        trained = train_variant(spec, variant, X_train, y_train, cv=cv)
        evaluation = evaluate_model_on_test(trained, X_test, y_test)
        evaluation.update(
            {
                "variant": variant["key"],
                "variant_label": variant["label"],
                "smote": variant["smote"],
                "physics": variant["physics"],
                "_estimator": trained.best_estimator,
            }
        )
        rows.append(evaluation)
        if verbose:
            tm = evaluation["test_metrics"]
            print(
                f"{spec.display_name:<22} {variant['label']:<17} "
                f"CV F1 = {evaluation['cv_f1_mean']:.3f}   Test F1 = {tm['f1']:.3f}   "
                f"Recall = {tm['recall']:.3f}   Precision = {tm['precision']:.3f}   "
                f"({evaluation['fit_seconds']:.0f} sn)"
            )
    return rows


def select_best_variant(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """CV F1'i en yuksek kosulu secer (test verisine bakmadan)."""
    return max(rows, key=lambda r: (r["cv_f1_mean"], -r["cv_f1_std"]))


def experiments_table(all_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Deney sonuclarini tabloya cevirir."""
    records = []
    for r in all_rows:
        tm = r["test_metrics"]
        records.append(
            {
                "Algoritma": r["display_name"],
                "Kişi": r["owner"],
                "Koşul": r["variant_label"],
                "CV F1": r["cv_f1_mean"],
                "Test F1": tm["f1"],
                "Recall": tm["recall"],
                "Precision": tm["precision"],
                "PR-AUC": tm["pr_auc"],
                "Yakalanan arıza (TP)": r["confusion_matrix"]["tp"],
                "Yanlış alarm (FP)": r["confusion_matrix"]["fp"],
                "Süre (sn)": r["fit_seconds"],
            }
        )
    return pd.DataFrame(records)


def serializable_row(row: dict[str, Any]) -> dict[str, Any]:
    """JSON'a yazmak icin model nesnelerini cikarir."""
    return {k: v for k, v in row.items() if not k.startswith("_")}


def save_experiment_plot(all_rows: list[dict[str, Any]], output_path: Path) -> None:
    """4 model x 4 kosul test F1 grafigini kaydeder."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = experiments_table(all_rows)
    algorithms = list(dict.fromkeys(table["Algoritma"]))
    labels = [v["label"] for v in VARIANTS]
    colors = ["#94a3b8", "#f59e0b", "#0284c7", "#7c3aed"]
    hatches = ["", "//", "", "//"]

    x = np.arange(len(algorithms))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for i, (label, color, hatch) in enumerate(zip(labels, colors, hatches)):
        values = [
            float(table[(table["Algoritma"] == a) & (table["Koşul"] == label)]["Test F1"].iloc[0])
            for a in algorithms
        ]
        bars = ax.bar(
            x + (i - 1.5) * width, values, width=width, label=label,
            color=color, hatch=hatch, edgecolor="white", linewidth=0.6,
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(algorithms, fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test F1 (arıza sınıfı)")
    ax.set_title("4 algoritma x 4 koşul: SMOTE ve fiziksel sütunların etkisi", fontsize=11, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, frameon=False, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
