"""Case A assembly pipeline — wires the core into one render-ready result.

:func:`build_case_a` runs the full flow once — load (real or synthetic) ->
window features -> train the trust-instrumented model -> run the gated agent ->
build every figure -> map governance -> compute ROI — and returns a
:class:`CaseAResult`. The Streamlit app is then a thin view over this object.

Per-well/timeline figures are built from a single representative instance (so the
time axis is coherent), while the model and calibration curve use all loaded data.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..trust.audit import AuditTrail
from ..trust.autonomy import AutonomyLevel, Guardrails
from ..trust.governance import Framework, assess
from . import figures as figs
from .agent import PredictiveMaintenanceAgent
from .data import DATA_ROOT, data_source, load_or_synthetic
from .features import binary_target, make_features, split_xy
from .model import FailurePredictor
from .roi import RoiAssumptions, roi_from_assumptions, roi_summary
from .schema import LABEL_COL, SENSORS

# the trust mechanisms this app actually wires in (-> full governance coverage)
WIRED_MECHANISMS = ("autonomy", "audit", "uncertainty", "drift", "explain")
# Case A is an O&G well system: in scope for AI/security regimes, not wind/grid codes.
CASE_A_FRAMEWORKS = (Framework.EU_AI_ACT, Framework.NIS2, Framework.IEC_62443)


@dataclass(frozen=True)
class CaseAResult:
    data_source: str
    metrics: object
    figures: dict
    decisions: list
    drift_reports: list
    governance: object
    roi_baseline: object
    roi_predictive: object
    roi: dict
    audit: object = None
    feature_names: list = field(default_factory=list)
    top_feature: str = ""
    n_decisions: int = 0          # decisions actually evaluated/shown
    n_windows_total: int = 0      # total feature windows on the instance


def build_case_a(root=DATA_ROOT, *, window=30, step=10,
                 autonomy_level=AutonomyLevel.AUTO_BOUNDED, guardrails=None,
                 assumptions=None, well_id="A-12", fault_threshold=0.5,
                 n_drivers=8, seed=0, max_decisions=120):
    guardrails = guardrails or Guardrails()
    assumptions = assumptions or RoiAssumptions()

    # -- perceive: load (real or synthetic) --------------------------------
    source = data_source(root)
    frames = load_or_synthetic(root, seed=seed)
    all_df = pd.concat(frames, ignore_index=True)
    instance = frames[0]  # representative well for the time-axis figures

    # -- features + model (trained on all loaded data) ---------------------
    feats_all = make_features(all_df, window=window, step=step)
    X_all, y_all = split_xy(feats_all)
    yb_all = binary_target(y_all)
    model = FailurePredictor(random_state=seed, threshold=fault_threshold).fit(X_all, yb_all)
    metrics = model.evaluate(X_all, yb_all)
    proba_all = np.asarray(model.predict_proba(X_all))
    importance = model.feature_importance(X_all)
    top_feature = importance[0][0]

    # -- per-instance features for the agent timeline ----------------------
    feats_inst = make_features(instance, window=window, step=step)
    X_inst, _ = split_xy(feats_inst)

    # -- drift: normal (reference) vs fault (current) on the instance ------
    normal_raw = instance[instance[LABEL_COL] == 0]
    fault_raw = instance[instance[LABEL_COL] != 0]
    reference = {s: normal_raw[s].to_numpy() for s in SENSORS}
    current = fault_raw if len(fault_raw) else instance

    audit = AuditTrail()
    agent = PredictiveMaintenanceAgent(
        model, autonomy_level=autonomy_level, guardrails=guardrails, audit=audit,
        well_id=well_id, fault_threshold=fault_threshold,
        drift_reference=reference, n_drivers=n_drivers,
    )
    drift_reports, worst_band = agent.assess_drift(current)

    # -- act: run the gated agent across the instance ----------------------
    if len(X_inst) > max_decisions:
        idx = np.linspace(0, len(X_inst) - 1, max_decisions).astype(int)
        X_steps = X_inst.iloc[idx]
    else:
        X_steps = X_inst
    decisions = agent.run(X_steps, drift_band=worst_band)

    # -- explanation target: the most fault-confident instance row ---------
    inst_proba = np.asarray(model.predict_proba(X_inst))
    top_fault_row = X_inst.iloc[[int(np.argmax(inst_proba))]]
    explanation = model.explain(top_fault_row)[0]

    # -- ROI ---------------------------------------------------------------
    roi_baseline, roi_predictive = roi_from_assumptions(assumptions)
    roi = roi_summary(roi_baseline, roi_predictive)

    # -- figures -----------------------------------------------------------
    figures = {
        "sensor_stream": figs.sensor_stream(instance),
        "feature_trend": figs.feature_trend(feats_inst, top_feature),
        "shap_drivers": figs.shap_drivers(explanation, top_n=n_drivers),
        "reliability": figs.reliability_curve(proba_all, yb_all.to_numpy()),
        "drift_bars": figs.drift_bars(drift_reports),
        "gate_timeline": figs.gate_timeline(decisions),
        "roi_panel": figs.roi_panel(roi_baseline, roi_predictive),
    }

    return CaseAResult(
        data_source=source,
        metrics=metrics,
        figures=figures,
        decisions=decisions,
        drift_reports=drift_reports,
        governance=assess(WIRED_MECHANISMS, frameworks=CASE_A_FRAMEWORKS),
        roi_baseline=roi_baseline,
        roi_predictive=roi_predictive,
        roi=roi,
        audit=audit,
        feature_names=list(X_all.columns),
        top_feature=top_feature,
        n_decisions=len(decisions),
        n_windows_total=len(X_inst),
    )
