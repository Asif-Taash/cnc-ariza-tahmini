"""Parametre analizi: her ayarin F1'e etkisini gosterir.

GridSearch sadece en iyi ayari verir. Burada secilen kosulda bir ayari genis bir
aralikta degistiriyoruz (digerleri sabit) ve her deger icin 5-katli CV F1 olcuyoruz.
Test verisi burada kullanilmaz.
"""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import PRIMARY_METRIC
from src.experiment import build_smote_param_grid, build_smote_pipeline
from src.models import ModelSpec
from src.trainer import build_cv_splitter, build_model_pipeline

# Her model icin degistirilecek ayarlar ve denenecek degerler
PARAM_RANGES: dict[str, list[dict[str, Any]]] = {
    "logistic_regression": [
        {"param": "classifier__C", "label": "C (ceza katsayısının tersi)",
         "values": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0], "log": True},
    ],
    "svc_rbf": [
        {"param": "classifier__estimator__C", "label": "C (hata cezası)",
         "values": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0], "log": True},
        {"param": "classifier__estimator__gamma", "label": "gamma (eğrilik)",
         "values": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], "log": True},
    ],
    "hist_gradient_boosting": [
        {"param": "classifier__learning_rate", "label": "learning_rate (öğrenme hızı)",
         "values": [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5], "log": True},
        {"param": "classifier__max_leaf_nodes", "label": "max_leaf_nodes (yaprak sayısı)",
         "values": [3, 5, 7, 10, 15, 20, 31, 63], "log": True},
        {"param": "classifier__max_iter", "label": "max_iter (ağaç sayısı üst sınırı)",
         "values": [25, 50, 100, 150, 200, 300, 500], "log": True},
    ],
    "mlp_classifier": [
        {"param": "classifier__hidden_layer_sizes", "label": "gizli katmanlar",
         "values": [(16,), (32,), (64,), (64, 32), (100, 50), (128, 64), (256, 128)], "log": False},
        {"param": "classifier__alpha", "label": "alpha (L2 cezası)",
         "values": [1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0], "log": True},
        {"param": "classifier__learning_rate_init", "label": "learning_rate_init (öğrenme hızı)",
         "values": [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05], "log": True},
        # Epok sayisi ust siniri (early_stopping daha once durdurabilir)
        {"param": "classifier__max_iter", "label": "max_iter (epok sayısı)",
         "values": [5, 10, 25, 50, 100, 200, 500], "log": True},
    ],
}


def _tp(y_true: Any, y_pred: Any) -> int:
    """Dogru bulunan ariza sayisi."""
    return int(((np.asarray(y_true) == 1) & (np.asarray(y_pred) == 1)).sum())


def _fp(y_true: Any, y_pred: Any) -> int:
    """Yanlis alarm sayisi (normal kayda ariza demek)."""
    return int(((np.asarray(y_true) == 0) & (np.asarray(y_pred) == 1)).sum())


# F1'in yaninda her katta bulunan ariza ve yanlis alarm sayisi da olculur
SCORING = {"f1": PRIMARY_METRIC, "tp": make_scorer(_tp), "fp": make_scorer(_fp)}

SMOTE_RANGE = {"param": "smote__sampling_strategy", "label": "SMOTE oranı (arıza / normal)",
               "values": [0.05, 0.1, 0.25, 0.5, 0.75, 1.0], "log": False}


def _fmt(value: Any) -> str:
    """Degeri tabloda gosterilecek metne cevirir."""
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(str(v) for v in value) + ")"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _same(a: Any, b: Any) -> bool:
    """Liste/tuple ve float farklarini gormezden gelerek karsilastirir."""
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return list(a) == list(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return bool(np.isclose(float(a), float(b)))
    return a == b


def param_ranges_for(spec: ModelSpec, smote: bool) -> list[dict[str, Any]]:
    """Modelin ayarlarini dondurur; SMOTE varsa oran da eklenir."""
    ranges = list(PARAM_RANGES[spec.key])
    return ranges + [SMOTE_RANGE] if smote else ranges


def build_variant_pipeline(spec: ModelSpec, smote: bool, physics: bool) -> Any:
    """Kosula gore SMOTE'lu veya SMOTE'suz pipeline kurar."""
    if smote:
        return build_smote_pipeline(spec, use_physics=physics)
    return build_model_pipeline(spec, use_physics=physics)


def analyze_parameters(
    spec: ModelSpec,
    best_row: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold | None = None,
) -> pd.DataFrame:
    """Her ayari tek tek degistirip CV F1 egrisini cikarir.

    best_row: deney tablosundan secilen satir (smote, physics, best_params).
    """
    base = build_variant_pipeline(spec, best_row["smote"], best_row["physics"])
    base.set_params(**best_row["best_params"])
    records: list[dict[str, Any]] = []
    for item in param_ranges_for(spec, best_row["smote"]):
        # GridSearch'te olmayan ayarlarda modelin kendi degeri secilen sayilir
        chosen = best_row["best_params"].get(item["param"], base.get_params().get(item["param"]))
        values = list(item["values"])
        if chosen == "scale":
            # gamma="scale" da grafikte gorunsun diye sayisal degerini kullaniyoruz
            values.append("scale")
        search = GridSearchCV(
            estimator=clone(base),
            param_grid={item["param"]: values},
            cv=cv or build_cv_splitter(),
            scoring=SCORING,
            refit=False,
            return_train_score=True,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        res = search.cv_results_
        part = []
        for i, value in enumerate(values):
            if value == "scale":
                g = _scale_gamma(base, X_train)
                x, label = g, f"scale ({g:.2f})"
            elif isinstance(value, (tuple, list)):
                x, label = float(i), _fmt(value)
            else:
                x, label = float(value), _fmt(value)
            part.append(
                {
                    "Algoritma": spec.display_name,
                    "Koşul": best_row["variant_label"],
                    "Parametre": item["label"],
                    "param": item["param"],
                    "Değer": label,
                    "x": x,
                    "log": item["log"],
                    "CV F1": float(res["mean_test_f1"][i]),
                    "CV F1 std": float(res["std_test_f1"][i]),
                    "Eğitim F1": float(res["mean_train_f1"][i]),
                    # 5 katin toplami: egitim verisindeki 271 arizanin kaci bulundu, kac yanlis alarm
                    "CV bulunan arıza": int(round(res["mean_test_tp"][i] * search.n_splits_)),
                    "CV yanlış alarm": int(round(res["mean_test_fp"][i] * search.n_splits_)),
                    "Seçilen": chosen is not None and _same(chosen, value),
                }
            )
        part.sort(key=lambda r: r["x"])
        for order, rec in enumerate(part):
            rec["Sıra"] = order
        records += part
    return pd.DataFrame(records)


def _scale_gamma(pipeline: Any, X: pd.DataFrame) -> float:
    """gamma="scale" degerini hesaplar: 1 / (sutun sayisi x varyans)."""
    Z = X
    for name, step in pipeline.steps:
        if name in ("smote", "classifier"):
            continue
        Z = clone(step).fit_transform(Z)
    Z = np.asarray(Z, dtype=float)
    return float(1.0 / (Z.shape[1] * Z.var()))


def grid_edge_report(spec: ModelSpec, best_row: dict[str, Any]) -> pd.DataFrame:
    """GridSearch'te secilen deger listenin ucunda mi, onu kontrol eder.

    Listeler kucukten buyuge yazili. class_weight gibi ayarlar "Kategorik" olur.
    """
    grid = build_smote_param_grid(spec) if best_row["smote"] else spec.param_grid
    rows = []
    for param, values in grid.items():
        chosen = best_row["best_params"].get(param)
        if len(values) < 2:
            continue
        if param.endswith("class_weight"):
            position = "Kategorik"
        else:
            idx = next(i for i, v in enumerate(values) if _same(v, chosen))
            position = "En küçük (sınır)" if idx == 0 else "En büyük (sınır)" if idx == len(values) - 1 else "Arada"
        rows.append(
            {
                "Algoritma": spec.display_name,
                "Parametre": param.replace("classifier__estimator__", "").replace("classifier__", ""),
                "Denenen değerler": ", ".join(_fmt(v) for v in values),
                "Seçilen": _fmt(chosen),
                "Konum": position,
            }
        )
    return pd.DataFrame(rows)


def curve_edge_summary(analysis: pd.DataFrame) -> pd.DataFrame:
    """Her egride en yuksek CV F1'in nerede oldugunu gosterir."""
    rows = []
    for (algo, label), part in analysis.groupby(["Algoritma", "Parametre"], sort=False):
        part = part.sort_values("Sıra")
        best = part.loc[part["CV F1"].idxmax()]
        chosen = part[part["Seçilen"]]
        rows.append(
            {
                "Algoritma": algo,
                "Parametre": label,
                "Aralık": f'{part["Değer"].iloc[0]} - {part["Değer"].iloc[-1]}',
                "Seçilen değer": chosen["Değer"].iloc[0] if len(chosen) else "-",
                "Seçilenin CV F1": float(chosen["CV F1"].iloc[0]) if len(chosen) else np.nan,
                "Eğrinin tepesi": best["Değer"],
                "Tepedeki CV F1": float(best["CV F1"]),
            }
        )
    return pd.DataFrame(rows)


def save_parameter_plot(analysis: pd.DataFrame, output_path: Path) -> None:
    """Bir modelin tum ayar egrilerini tek grafikte cizer."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(dict.fromkeys(analysis["Parametre"]))
    fig, axes = plt.subplots(1, len(labels), figsize=(4.6 * len(labels), 3.6), squeeze=False)
    for ax, label in zip(axes[0], labels):
        part = analysis[analysis["Parametre"] == label].sort_values("Sıra")
        categorical = not bool(part["log"].iloc[0]) and part["param"].iloc[0].endswith("hidden_layer_sizes")
        x = part["Sıra"].to_numpy() if categorical else part["x"].to_numpy()
        cv_mean, cv_std = part["CV F1"].to_numpy(), part["CV F1 std"].to_numpy()
        ax.plot(x, part["Eğitim F1"], "--", color="#94a3b8", marker=".", label="Eğitim F1")
        ax.plot(x, cv_mean, color="#0284c7", marker="o", label="Doğrulama (CV) F1")
        ax.fill_between(x, cv_mean - cv_std, cv_mean + cv_std, color="#0284c7", alpha=0.12)
        sel = part["Seçilen"].to_numpy()
        if sel.any():
            ax.scatter(x[sel], cv_mean[sel], s=130, facecolors="none", edgecolors="#dc2626",
                       linewidths=2, zorder=5, label="Seçilen")
        if bool(part["log"].iloc[0]):
            # Log eksende sadece denenen degerleri yaz (ust uste binmesin)
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(NullLocator())
            ticks = part[~part["Değer"].str.startswith("scale")]
            ax.set_xticks(ticks["x"].to_numpy())
            ax.set_xticklabels(ticks["Değer"], rotation=45, fontsize=7.5)
        if categorical:
            ax.set_xticks(x)
            ax.set_xticklabels(part["Değer"], rotation=35, fontsize=7.5)
        ax.set_title(label, fontsize=10)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("F1 (arıza sınıfı)")
    axes[0][0].legend(fontsize=7.5, loc="lower left")
    algo, cond = analysis["Algoritma"].iloc[0], analysis["Koşul"].iloc[0]
    fig.suptitle(f"{algo} ({cond}): ayarların F1'e etkisi (5-katlı CV)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_parameter_tables(
    analyses: list[pd.DataFrame],
    specs: list[ModelSpec],
    best_rows: dict[str, dict[str, Any]],
    artifacts_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Egrileri ve sinir kontrolunu CSV olarak kaydeder."""
    all_analysis = pd.concat(analyses, ignore_index=True)
    columns = ["Algoritma", "Koşul", "Parametre", "Değer", "CV F1", "CV F1 std", "Eğitim F1",
               "CV bulunan arıza", "CV yanlış alarm", "Seçilen"]
    # 6 hane: tablolarda 3 haneye yuvarlarken iki kez yuvarlama hatasi olmasin
    all_analysis[columns].round(6).to_csv(artifacts_dir / "parametre_analizi.csv", index=False)
    edges = pd.concat([grid_edge_report(s, best_rows[s.key]) for s in specs], ignore_index=True)
    edges.to_csv(artifacts_dir / "grid_sinir_kontrolu.csv", index=False)
    return all_analysis, edges


def run_parameter_analysis(
    specs: list[ModelSpec],
    best_rows: dict[str, dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    artifacts_dir: Path,
    cv: StratifiedKFold | None = None,
) -> pd.DataFrame:
    """4 model icin analizi yapar, CSV ve grafikleri kaydeder."""
    analyses = []
    for spec in specs:
        analysis = analyze_parameters(spec, best_rows[spec.key], X_train, y_train, cv=cv)
        save_parameter_plot(analysis, artifacts_dir / "plots" / f"parametre_{spec.key}.png")
        analyses.append(analysis)
    return save_parameter_tables(analyses, specs, best_rows, artifacts_dir)[0]
