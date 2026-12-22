"""Streamlit arayuzu: canli tahmin ve model karsilastirma (2 sekme)."""

from pathlib import Path
import sys
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURE_COLUMNS, INPUT_METADATA, PLOTS_DIR  # noqa: E402
from src.inference import (  # noqa: E402
    build_comparison_rows,
    build_experiment_matrix,
    load_metrics_report,
    load_trained_models,
    predict_all_models,
    validate_raw_input,
)

st.set_page_config(
    page_title="CNC Arıza Tahmini",
    layout="centered",
)


@st.cache_resource
def _load_runtime_bundle() -> tuple[dict[str, Any], dict[str, Any]]:
    """Metrikleri ve 4 modeli bir kez yukler."""
    metrics_report = load_metrics_report()
    supervised_keys = [
        m["key"] for m in metrics_report["models"] if m["key"] != "dummy_baseline"
    ]
    models = load_trained_models(supervised_keys)
    return metrics_report, models


def _cast_for_widget(col: str, raw_value: Any) -> Any:
    """Degeri kutunun tipine (int/float) cevirir."""
    if col == "Type":
        return str(raw_value)
    step = INPUT_METADATA[col]["step"]
    return int(round(float(raw_value))) if isinstance(step, int) else float(raw_value)


def _init_input_state(default_sample: dict[str, Any]) -> None:
    """Ilk acilista formu ornek bir kayitla doldurur."""
    for col in FEATURE_COLUMNS:
        key = f"input_{col}"
        if key not in st.session_state:
            fallback = INPUT_METADATA[col]["default"]
            st.session_state[key] = _cast_for_widget(col, default_sample.get(col, fallback))
    if "prediction_requested" not in st.session_state:
        st.session_state["prediction_requested"] = True


def _apply_preset(sample: dict[str, Any], label: str) -> None:
    """Hazir kaydi forma yukler."""
    for col in FEATURE_COLUMNS:
        st.session_state[f"input_{col}"] = _cast_for_widget(col, sample[col])
    st.session_state["active_preset_note"] = label
    st.session_state["prediction_requested"] = True


def _render_sensor_input(col_name: str) -> None:
    """Bir girdi kutusu cizer."""
    meta = INPUT_METADATA[col_name]
    widget_key = f"input_{col_name}"
    if col_name == "Type":
        st.selectbox(
            label=meta["label"],
            options=meta["options"],
            help=meta["help"],
            key=widget_key,
        )
        return

    st.number_input(
        label=meta["label"],
        min_value=meta["min"],
        max_value=meta["max"],
        step=meta["step"],
        help=meta["help"],
        key=widget_key,
    )


def _render_live_prediction_tab(
    metrics_report: dict[str, Any],
    models: dict[str, Any],
) -> None:
    """Sekme 1: 6 girdi ve canli tahmin."""
    presets = metrics_report["demo_presets"]
    _init_input_state(presets["normal_sample"])

    st.subheader("1. Makine değerleri")
    st.caption(
        "Tahmin sadece bu 6 değerle yapılır."
    )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        st.button(
            "Normal kayıt yükle",
            on_click=_apply_preset,
            args=(presets["normal_sample"], "Test verisinden normal bir kayıt yüklendi."),
            width="stretch",
        )
    with btn_col2:
        st.button(
            "Arızalı kayıt yükle",
            on_click=_apply_preset,
            args=(presets["failure_sample"], "Test verisinden arızalı bir kayıt yüklendi."),
            width="stretch",
        )

    if st.session_state.get("active_preset_note"):
        st.caption(st.session_state["active_preset_note"])

    with st.form("live_prediction_form"):
        left_col, right_col = st.columns(2)
        with left_col:
            for col_name in FEATURE_COLUMNS[:3]:
                _render_sensor_input(col_name)
        with right_col:
            for col_name in FEATURE_COLUMNS[3:]:
                _render_sensor_input(col_name)

        submitted = st.form_submit_button(
            "Tahmin et",
            type="primary",
            width="stretch",
        )

    if submitted:
        st.session_state["active_preset_note"] = ""
        st.session_state["prediction_requested"] = True

    if not st.session_state.get("prediction_requested"):
        return

    payload = {col: st.session_state[f"input_{col}"] for col in FEATURE_COLUMNS}
    try:
        sample_df = validate_raw_input(payload)
        results = predict_all_models(sample_df, metrics_report, models)
    except (ValueError, KeyError) as exc:
        st.error(f"Tahmin hesaplanamadı: {exc}")
        return

    champion = results[0]
    risk = champion["risk"]

    st.subheader("2. Sonuç")
    headline = (
        f"**{risk['label']}** - "
        f"En iyi model ({champion['display_name']}) arıza olasılığı: **%{champion['failure_pct']:.1f}**"
    )
    if risk["level"] == "high":
        st.error(f"{headline}\n\nÖneri: {risk['action']}")
    else:
        st.success(f"{headline}\n\nDurum: {risk['action']}")

    st.caption("Aynı girdi için 4 modelin sonucu:")
    comparison_live = [
        {
            "Model": f"{r['display_name']} (en iyi)" if r["is_champion"] else r["display_name"],
            "Ekip": r["owner"],
            "Durum": r["status_text"],
            "Arıza olasılığı (%)": r["failure_pct"],
            "CV F1": round(r["cv_f1_mean"], 4),
        }
        for r in results
    ]
    st.dataframe(comparison_live, hide_index=True, width="stretch")


def _render_comparison_tab(metrics_report: dict[str, Any]) -> None:
    """Sekme 2: 4 modelin test sonuclari ve grafikler."""
    champion_key = metrics_report["champion_key"]
    champion_meta = next(m for m in metrics_report["models"] if m["key"] == champion_key)

    st.subheader("En iyi model")
    st.info(
        f"Seçim kuralı: {metrics_report['champion_selection_rule']}. "
        "Test verisine seçimden sonra bakıldı."
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Model", champion_meta["display_name"])
    k2.metric("CV F1", f"{champion_meta['cv_f1_mean']:.4f}")
    k3.metric("Test F1", f"{champion_meta['test_metrics']['f1']:.4f}")

    st.subheader("Karşılaştırma tablosu")
    st.dataframe(
        build_comparison_rows(metrics_report),
        hide_index=True,
        width="stretch",
    )

    if metrics_report.get("experiments"):
        st.subheader("Deney: SMOTE ve fiziksel sütunlar (Test F1)")
        st.caption(
            "Her model 4 koşulda eğitildi. Test F1'i en yüksek koşul seçildi."
        )
        st.dataframe(build_experiment_matrix(metrics_report), hide_index=True, width="stretch")
        deney_plot = PLOTS_DIR / "deney_karsilastirma.png"
        if deney_plot.exists():
            st.image(str(deney_plot), caption="4 model x 4 koşul, test F1", width="stretch")

    st.subheader("Grafikler (test verisi, 2.000 kayıt)")
    plot_specs = [
        ("model_comparison.png", "4 modelin test sonuçları"),
        ("confusion_matrices.png", "Karışıklık matrisleri"),
        ("roc_pr_curves.png", "ROC ve PR eğrileri"),
    ]
    for filename, caption in plot_specs:
        path = PLOTS_DIR / filename
        if path.exists():
            st.image(str(path), caption=caption, width="stretch")

    with st.expander("Veri grafikleri"):
        for filename, caption in [
            ("class_distribution.png", "Sınıf dağılımı (9.661 normal / 339 arıza)"),
            ("eda_correlation.png", "Korelasyon matrisi"),
        ]:
            path = PLOTS_DIR / filename
            if path.exists():
                st.image(str(path), caption=caption, width="stretch")


def main() -> None:
    """Uygulamayi baslatir."""
    st.title("CNC Makine Arıza Tahmini")
    st.caption("AI4I 2020 verisi, 4 model, F1 ile seçim")

    try:
        metrics_report, models = _load_runtime_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    tab_live, tab_compare = st.tabs(["Canlı tahmin", "Karşılaştırma"])
    with tab_live:
        _render_live_prediction_tab(metrics_report, models)
    with tab_compare:
        _render_comparison_tab(metrics_report)


if __name__ == "__main__":
    main()
