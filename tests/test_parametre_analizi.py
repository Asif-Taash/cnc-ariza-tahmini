"""Parametre analizi testleri."""

from src.data_prep import create_train_test_split, load_raw_data, split_features_target
from src.models import get_model_specs
from src.parametre_analizi import (
    PARAM_RANGES,
    SMOTE_RANGE,
    analyze_parameters,
    grid_edge_report,
    param_ranges_for,
    save_parameter_plot,
)
from src.trainer import build_cv_splitter

SPECS = {s.key: s for s in get_model_specs()}


def test_every_algorithm_has_wide_ranges_with_values_beyond_its_grid() -> None:
    for key, spec in SPECS.items():
        assert key in PARAM_RANGES
        for item in PARAM_RANGES[key]:
            assert len(item["values"]) >= 5
            grid_values = spec.param_grid.get(item["param"], [])
            numeric = [v for v in grid_values if isinstance(v, (int, float))]
            if numeric:
                # Analiz araligi, GridSearch listesinin iki ucunu da asar
                assert min(item["values"]) < min(numeric)
                assert max(item["values"]) > max(numeric)
    assert SMOTE_RANGE in param_ranges_for(SPECS["logistic_regression"], smote=True)
    assert SMOTE_RANGE not in param_ranges_for(SPECS["logistic_regression"], smote=False)


def test_analysis_uses_only_training_cv_and_marks_chosen_value(tmp_path) -> None:
    X_train, _, y_train, _ = create_train_test_split(*split_features_target(load_raw_data()))
    best_row = {
        "variant_label": "Fiziksel + SMOTE",
        "smote": True,
        "physics": True,
        "best_params": {"classifier__C": 0.1, "classifier__class_weight": None, "smote__sampling_strategy": 0.25},
    }
    spec = SPECS["logistic_regression"]
    analysis = analyze_parameters(spec, best_row, X_train, y_train, cv=build_cv_splitter())

    n_values = len(PARAM_RANGES[spec.key][0]["values"]) + len(SMOTE_RANGE["values"])
    assert len(analysis) == n_values
    assert analysis["CV F1"].between(0, 1).all()
    # Bulunan ariza ve yanlis alarm sayilari 5 katin toplami
    assert analysis["CV bulunan arıza"].between(0, int(y_train.sum())).all()
    assert analysis["CV yanlış alarm"].between(0, int((y_train == 0).sum())).all()
    # Her egride secilen deger tam bir kez isaretlenir
    assert analysis.groupby("Parametre")["Seçilen"].sum().eq(1).all()

    plot_path = tmp_path / "parametre_lr.png"
    save_parameter_plot(analysis, plot_path)
    assert plot_path.exists()

    edges = grid_edge_report(spec, best_row)
    assert set(edges["Parametre"]) == {"C", "smote__sampling_strategy"}
