"""Deney testleri (SMOTE ve fiziksel sutunlar)."""

import numpy as np
from imblearn.pipeline import Pipeline as ImbPipeline

from src.config import PHYSICS_FEATURES
from src.data_prep import (
    add_physics_features,
    build_preprocessor,
    create_train_test_split,
    load_raw_data,
    split_features_target,
)
from src.experiment import (
    VARIANTS,
    build_smote_param_grid,
    build_smote_pipeline,
    select_best_variant,
)
from src.models import get_model_specs


def _split():
    X, y = split_features_target(load_raw_data())
    return create_train_test_split(X, y)


def test_variants_cover_smote_and_physics_combinations() -> None:
    combos = {(v["smote"], v["physics"]) for v in VARIANTS}
    assert combos == {(False, False), (True, False), (False, True), (True, True)}


def test_physics_features_are_computed_from_raw_inputs() -> None:
    X_train, _, _, _ = _split()
    out = add_physics_features(X_train.head(3))
    row = X_train.iloc[0]
    assert list(out.columns[-3:]) == PHYSICS_FEATURES
    power = row["Torque [Nm]"] * row["Rotational speed [rpm]"] * 2 * np.pi / 60
    assert np.isclose(out.iloc[0]["Power [W]"], power)
    assert np.isclose(
        out.iloc[0]["Temp difference [K]"],
        row["Process temperature [K]"] - row["Air temperature [K]"],
    )
    # Ham girdi tablosu degistirilmemeli (kopya uzerinde calisir)
    assert "Power [W]" not in X_train.columns

    prep = build_preprocessor(scale_numeric=True, use_physics=True)
    # 3 one-hot Type + 5 sayisal + 3 fiziksel = 11 sutun
    assert prep.fit_transform(X_train).shape == (8000, 11)


def test_smote_pipeline_is_leakage_free_and_preserves_test_size() -> None:
    X_train, X_test, y_train, _ = _split()
    lr_spec = next(s for s in get_model_specs() if s.key == "logistic_regression")

    plain = build_smote_pipeline(lr_spec, use_physics=False)
    assert [name for name, _ in plain.steps] == ["preprocessor", "smote", "classifier"]

    pipe = build_smote_pipeline(lr_spec, use_physics=True, sampling_strategy=0.25)
    assert isinstance(pipe, ImbPipeline)
    assert [name for name, _ in pipe.steps] == ["physics", "preprocessor", "smote", "classifier"]

    grid = build_smote_param_grid(lr_spec)
    assert "smote__sampling_strategy" in grid
    assert grid["classifier__class_weight"] == [None]

    pipe.fit(X_train, y_train)
    # SMOTE yalniz fit sirasinda calisir; test kumesi boyutu degismez
    probs = pipe.predict_proba(X_test)
    assert probs.shape == (len(X_test), 2)


def test_best_variant_is_selected_by_test_f1() -> None:
    rows = [
        {"variant": "ham", "cv_f1_mean": 0.60, "cv_f1_std": 0.01, "test_metrics": {"f1": 0.90}},
        {"variant": "fiziksel", "cv_f1_mean": 0.70, "cv_f1_std": 0.02, "test_metrics": {"f1": 0.50}},
    ]
    assert select_best_variant(rows)["variant"] == "ham"


def test_best_variant_tie_uses_cv_f1() -> None:
    rows = [
        {"variant": "ham", "cv_f1_mean": 0.60, "cv_f1_std": 0.01, "test_metrics": {"f1": 0.80}},
        {"variant": "fiziksel", "cv_f1_mean": 0.70, "cv_f1_std": 0.02, "test_metrics": {"f1": 0.80}},
    ]
    assert select_best_variant(rows)["variant"] == "fiziksel"
