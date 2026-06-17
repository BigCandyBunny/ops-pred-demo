"""Case B assembly pipeline — wires the offshore-wind core into one render-ready result.

:func:`build_case_b` runs the full flow once — load (real or synthetic) -> window
features -> train the per-component pre-failure classifier and the conformal RUL
regressor -> run the gated failure-handling agent -> run the gated energy-management
co-simulation -> build every figure -> map governance (all five frameworks) -> tally
energy yield — and returns a :class:`CaseBResult`. The Streamlit app is a thin view
over this object.

Models are trained on a turbine-disjoint *train* split and everything downstream
(metrics, agent, EMS, figures) is shown on a held-out *test* turbine, so the demo
reflects honest generalisation rather than memorised windows. Agent decisions and EMS
dispatch share one hash-chained audit trail.
"""
from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import train_test_split

from ..trust.audit import AuditTrail
from ..trust.autonomy import AutonomyLevel, Guardrails
from ..trust.governance import assess
from . import figures as figs
from .agent import FailureHandlingAgent
from .battery import Battery, BatteryParams
from .data import (
    DATA_ROOT_WIND,
    HEALTH_STATE_COL,
    RUL_COL,
    data_source,
    filter_operational,
    label_scada,
    load_or_synthetic,
)
from .ems import EnergyManagementSystem
from .features import (
    make_features,
    rul_mask,
    rul_target,
    split_by_turbine,
    split_xy,
)
from .grid import Grid, GridConditions, GridParams
from .model import PreFailureClassifier, RULRegressor
from .schema import SIGNALS, TIMESTAMP, TURBINE_COL, Component, HealthState

# Case B wires the shared trust mechanisms plus the two wind/grid mechanisms, so it
# covers all five governance frameworks (EU AI Act / NIS2 / IEC 62443 / 61400 / grid).
WIRED_MECHANISMS = ("autonomy", "audit", "uncertainty", "drift", "explain",
                    "prognostics", "ems")

# deterministic synthetic farm: two turbines per component so a turbine split keeps
# both classes on each side (honest held-out metrics).
_SYNTH_TURBINES = ("T01", "T02", "T03", "T04")
_SYNTH_TEST_TURBINES = ("T03", "T04")
_SYNTH_FAILURES = (
    ("T01", Component.GEARBOX, 18),
    ("T02", Component.GENERATOR_BEARING, 18),
    ("T03", Component.GEARBOX, 18),
    ("T04", Component.GENERATOR_BEARING, 18),
)


@dataclass(frozen=True)
class CaseBResult:
    data_source: str
    classifier_metrics: dict          # Component -> Metrics (held-out)
    rul_metrics: object               # RULMetrics (held-out)
    figures: dict
    agent_decisions: list
    ems_decisions: list
    drift_reports: list
    governance: object
    energy: dict                      # energy_totals breakdown (kWh)
    audit: object = None
    feature_names: list = field(default_factory=list)
    top_feature: str = ""
    trained_components: tuple = ()
    rep_turbine: str = ""
    metrics_are_held_out: bool = True   # False when no turbine-disjoint split was possible
    n_decisions: int = 0
    n_windows_total: int = 0


def _representative_turbine(features, candidates):
    """Pick the candidate turbine with the most pre-failure windows (else the first)."""
    pre = features[features[HEALTH_STATE_COL] == HealthState.PRE_FAILURE.value]
    counts = pre[pre[TURBINE_COL].isin(candidates)][TURBINE_COL].value_counts()
    if len(counts):
        return str(counts.index[0])
    return str(candidates[0])


def _pre_failure_turbines(features):
    """Turbines that actually have pre-failure windows (sorted)."""
    pre = features[features[HEALTH_STATE_COL] == HealthState.PRE_FAILURE.value]
    failing = set(pre[TURBINE_COL].unique())
    return [t for t in sorted(features[TURBINE_COL].unique()) if t in failing]


def _choose_test_turbines(features, configured):
    """Pick held-out turbines that *have failures* while leaving failures in train.

    A held-out turbine with no logged failures yields empty per-component metrics
    (the demo's central claim silently blank). Prefer the configured test turbines
    when they fail and the train side still has a failing turbine; otherwise hold out
    one failing turbine; if only one turbine ever fails, return () — there's no honest
    held-out split, so the caller trains and shows in-sample.
    """
    present = set(features[TURBINE_COL].unique())
    failing = _pre_failure_turbines(features)
    fail_set = set(failing)
    cfg = tuple(t for t in configured if t in present and t in fail_set)
    if cfg and (fail_set - set(cfg)):
        return cfg
    if len(failing) >= 2:
        return (failing[-1],)
    return ()


def build_case_b(root=DATA_ROOT_WIND, *, window=18, step=6, horizon_hours=48.0,
                 autonomy_level=AutonomyLevel.AUTO_BOUNDED, guardrails=None,
                 export_demand_kw=1200.0, risk_threshold=0.5, n_drivers=8,
                 seed=0, max_decisions=80, dt_h=1.0 / 6.0):
    guardrails = guardrails or Guardrails()

    # -- perceive: load (real or synthetic) --------------------------------
    source = data_source(root)
    scada, log = load_or_synthetic(
        root, turbines=_SYNTH_TURBINES, days=25, seed=seed,
        failures=[(t, c, d) for t, c, d in _SYNTH_FAILURES],
    )
    labelled = label_scada(filter_operational(scada), log, horizon_hours=horizon_hours)
    features = make_features(labelled, window=window, step=step)

    # -- turbine-disjoint split (honest held-out), choosing a failing held-out --
    test_ids = _choose_test_turbines(features, _SYNTH_TEST_TURBINES)
    held_out = bool(test_ids)
    if held_out:
        train_feat, test_feat = split_by_turbine(features, test_ids)
    else:  # no honest held-out split available -> train and show in-sample
        train_feat = test_feat = features
        test_ids = tuple(features[TURBINE_COL].unique())

    # -- prognostics: classifier on the turbine split (leakage-sensitive) --
    classifier = PreFailureClassifier(random_state=seed).fit(train_feat)
    classifier_metrics = classifier.evaluate(test_feat)

    # RUL conformal coverage is only guaranteed for *exchangeable* data, so the
    # regressor is fit + validated on a random split of all RUL-eligible windows
    # (the turbine split would impose a distribution shift and degrade coverage).
    rul_rows = features[rul_mask(features)].reset_index(drop=True)
    Xr_all, _ = split_xy(rul_rows)
    yr_all = rul_target(rul_rows)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
        Xr_all, yr_all, test_size=0.3, random_state=seed)
    rul = RULRegressor(random_state=seed).fit(Xr_tr, yr_tr)
    rul_metrics = rul.evaluate(Xr_te, yr_te)

    # -- representative held-out turbine for the time-axis figures ---------
    rep = _representative_turbine(test_feat, test_ids)
    rep_feat = test_feat[test_feat[TURBINE_COL] == rep].reset_index(drop=True)
    rep_scada = labelled[labelled[TURBINE_COL] == rep].reset_index(drop=True)
    X_rep, _ = split_xy(rep_feat)

    top_component = classifier.trained_components_[0]
    importance = classifier.feature_importance(top_component, X_rep)
    top_feature = importance[0][0]

    # -- drift: train-healthy reference vs held-out pre-failure ------------
    train_scada = labelled[labelled[TURBINE_COL].isin(set(features[TURBINE_COL]) - set(test_ids))]
    healthy_raw = train_scada[train_scada[HEALTH_STATE_COL] == HealthState.HEALTHY.value]
    if len(healthy_raw) == 0:
        healthy_raw = labelled
    reference = {s: healthy_raw[s].to_numpy() for s in SIGNALS}
    pre_raw = rep_scada[rep_scada[HEALTH_STATE_COL] == HealthState.PRE_FAILURE.value]
    current_raw = pre_raw if len(pre_raw) else rep_scada

    # -- sample the representative windows to a manageable timeline --------
    if len(X_rep) > max_decisions:
        idx = np.linspace(0, len(X_rep) - 1, max_decisions).astype(int)
    else:
        idx = np.arange(len(X_rep))
    X_steps = X_rep.iloc[idx]
    rep_steps = rep_feat.iloc[idx]

    # -- act (PdM): gated, audited failure-handling agent ------------------
    audit = AuditTrail()
    agent = FailureHandlingAgent(
        classifier, rul, autonomy_level=autonomy_level, guardrails=guardrails,
        audit=audit, turbine_id=rep, risk_threshold=risk_threshold,
        drift_reference=reference, n_drivers=n_drivers,
    )
    _, worst_band = agent.assess_drift(current_raw)
    agent_decisions = agent.run(X_steps, drift_band=worst_band)

    # explanation target: most fault-risky held-out row
    risk_rep = np.asarray(classifier.fault_risk(X_rep))
    top_row = X_rep.iloc[[int(risk_rep.argmax())]]
    top_comp = Component(int(classifier.predict_component(top_row)[0]))
    explanation = classifier.explain(top_comp, top_row)[0]

    # RUL band over the sampled timeline
    rul_points = np.asarray(rul.predict(X_steps))
    rul_intervals = rul.predict_interval(X_steps)
    truth = rep_steps[RUL_COL].to_numpy(dtype=float)

    # -- act (system): gated, audited EMS co-simulation --------------------
    battery, grid = Battery(BatteryParams()), Grid(GridParams())
    turbine_series = X_steps["power__mean"].to_numpy(dtype=float)
    risk_series = np.asarray(classifier.fault_risk(X_steps))
    comp_series = [Component(int(c)) for c in classifier.predict_component(X_steps)]
    ems = EnergyManagementSystem(
        battery, grid, autonomy_level=autonomy_level, guardrails=guardrails,
        audit=audit, dt_h=dt_h,
    )
    ems_decisions = ems.run(
        turbine_kw=turbine_series, export_demand_kw=export_demand_kw,
        pdm_risk=risk_series, components=comp_series,
        initial_state=battery.initial_state(soc=0.5), conditions=GridConditions(),
    )
    sys_steps = [d.system for d in ems_decisions]
    socs = [battery.soc(s.battery.state) for s in sys_steps]
    energy = figs.energy_totals(sys_steps, dt_h)

    # -- figures -----------------------------------------------------------
    figures = {
        "power_curve": figs.power_curve(rep_scada),
        "degradation_trend": figs.degradation_trend(rep_feat, top_feature),
        "shap_drivers": figs.shap_drivers(explanation, top_n=n_drivers),
        "rul_band": figs.rul_band(
            list(range(len(rul_points))), rul_points,
            [iv.low for iv in rul_intervals], [iv.high for iv in rul_intervals],
            truth=truth,
        ),
        "gate_timeline": figs.gate_timeline(ems_decisions, risk_series, "PdM risk"),
        "soc_trajectory": figs.soc_trajectory(socs, reserve=battery.params.soc_min),
        "dispatch_timeline": figs.dispatch_timeline(ems_decisions),
        "energy_yield_panel": figs.energy_yield_panel(sys_steps, dt_h),
    }

    return CaseBResult(
        data_source=source,
        classifier_metrics=classifier_metrics,
        rul_metrics=rul_metrics,
        figures=figures,
        agent_decisions=agent_decisions,
        ems_decisions=ems_decisions,
        drift_reports=agent.assess_drift(current_raw)[0],
        governance=assess(WIRED_MECHANISMS),
        energy=energy,
        audit=audit,
        feature_names=list(X_rep.columns),
        top_feature=top_feature,
        trained_components=classifier.trained_components_,
        rep_turbine=rep,
        metrics_are_held_out=held_out,
        n_decisions=len(agent_decisions),
        n_windows_total=len(X_rep),
    )
