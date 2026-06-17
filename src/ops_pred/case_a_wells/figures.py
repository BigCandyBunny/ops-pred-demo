"""Plotly figure layer for Case A — UI-agnostic visuals for three audiences.

Per the architecture principle, every chart is built here and returned as a
``plotly.graph_objects.Figure``; the Streamlit (later Dash) UI is a thin re-skin.
Grouped by audience:

* Engineer      — :func:`sensor_stream`, :func:`feature_trend`
* Domain expert — :func:`shap_drivers`, :func:`reliability_curve`, :func:`drift_bars`
* Decision-maker — :func:`gate_timeline`, :func:`roi_panel`

Two pure helpers (:func:`fault_regions`, :func:`roi_summary`) carry the logic and
are unit-tested directly.
"""
import numpy as np
import plotly.graph_objects as go

from ..trust.drift import DriftBand
from ..trust.uncertainty import reliability_bins
from .roi import RoiMetrics, roi_summary  # re-exported for callers/tests
from .schema import LABEL_COL, SENSORS, TIMESTAMP

# shared palette
_BAND_COLOR = {
    DriftBand.STABLE: "#2ca02c",
    DriftBand.MODERATE: "#ff7f0e",
    DriftBand.SIGNIFICANT: "#d62728",
}
_TRANSIENT_FILL = "rgba(255,127,14,0.15)"   # transient regions (class+100)
_FAULT_FILL = "rgba(214,39,40,0.15)"        # steady-fault regions


# --------------------------------------------------------------- pure helpers
def fault_regions(labels):
    """Contiguous non-normal runs as (start, end_inclusive, raw_label)."""
    labels = list(labels)
    regions = []
    i, n = 0, len(labels)
    while i < n:
        v = labels[i]
        if v == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and labels[j + 1] == v:
            j += 1
        regions.append((i, j, int(v)))
        i = j + 1
    return regions


def _add_fault_shading(fig, timestamps, labels):
    for start, end, raw in fault_regions(labels):
        fig.add_vrect(
            x0=timestamps[start], x1=timestamps[end],
            fillcolor=_TRANSIENT_FILL if raw >= 100 else _FAULT_FILL,
            line_width=0, layer="below",
        )


# --------------------------------------------------------------- engineer views
def sensor_stream(df, sensors=SENSORS, normalize=True):
    """Raw sensor traces over time with transient/fault regions shaded."""
    ts = df[TIMESTAMP]
    fig = go.Figure()
    for sensor in sensors:
        y = df[sensor].to_numpy(dtype=float)
        if normalize:
            sd = y.std()
            y = (y - y.mean()) / sd if sd > 0 else y - y.mean()
        fig.add_trace(go.Scatter(x=ts, y=y, mode="lines", name=sensor))
    _add_fault_shading(fig, ts.tolist(), df[LABEL_COL].tolist())
    fig.update_layout(
        title="Sensor stream (fault/transient regions shaded)",
        xaxis_title="time",
        yaxis_title="z-score" if normalize else "value",
    )
    return fig


def feature_trend(features, feature_name):
    """A single engineered feature over time, with fault regions shaded."""
    ts = features[TIMESTAMP]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=features[feature_name], mode="lines",
                             name=feature_name))
    _add_fault_shading(fig, ts.tolist(), features[LABEL_COL].tolist())
    fig.update_layout(title=f"Feature trend: {feature_name}",
                      xaxis_title="time", yaxis_title=feature_name)
    return fig


# ------------------------------------------------------------ domain-expert views
def shap_drivers(explanation, top_n=8):
    """Horizontal bar of a prediction's top SHAP drivers, coloured by sign."""
    top = explanation.top_features(top_n)
    top = list(reversed(top))  # largest at the top of a horizontal bar
    names = [c.feature for c in top]
    values = [c.shap_value for c in top]
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in values]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h",
                           marker_color=colors))
    fig.update_layout(
        title="Top fault drivers (SHAP)",
        xaxis_title="contribution to fault margin", yaxis_title="feature",
    )
    return fig


def reliability_curve(confidences, outcomes, n_bins=10):
    """Calibration diagram: mean confidence vs empirical accuracy + y=x reference."""
    bins = [b for b in reliability_bins(confidences, outcomes, n_bins) if b.count]
    x = [b.mean_confidence for b in bins]
    y = [b.accuracy for b in bins]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(dash="dash", color="gray"),
                             name="perfect calibration"))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name="model"))
    fig.update_layout(title="Reliability (calibration) curve",
                      xaxis_title="mean predicted confidence",
                      yaxis_title="empirical accuracy")
    return fig


def drift_bars(reports):
    """PSI per feature, coloured by band, with the 0.1 / 0.25 threshold lines."""
    names = [r.feature for r in reports]
    psis = [r.psi for r in reports]
    colors = [_BAND_COLOR[r.band] for r in reports]
    fig = go.Figure(go.Bar(x=names, y=psis, marker_color=colors))
    fig.add_hline(y=0.10, line_dash="dash", line_color="#ff7f0e",
                  annotation_text="moderate")
    fig.add_hline(y=0.25, line_dash="dash", line_color="#d62728",
                  annotation_text="significant")
    fig.update_layout(title="Input drift (PSI) by feature",
                      xaxis_title="feature", yaxis_title="PSI")
    return fig


# ----------------------------------------------------------- decision-maker views
def gate_timeline(decisions):
    """Decisions over time, coloured by gate outcome (executed / approval / observe)."""
    xs = list(range(len(decisions)))
    ys = [d.prediction.probability for d in decisions]

    def color(d):
        if d.executed:
            return "#2ca02c"           # auto-executed
        if d.requires_human:
            return "#ff7f0e"           # escalated to human
        return "#7f7f7f"               # observed only

    colors = [color(d) for d in decisions]
    texts = [
        (d.gate.decision.value if d.gate else "observe_only")
        for d in decisions
    ]
    fig = go.Figure(go.Scatter(
        x=xs, y=ys, mode="markers",
        marker=dict(size=12, color=colors),
        text=texts, name="decisions",
    ))
    fig.update_layout(title="Autonomy gate timeline",
                      xaxis_title="decision #", yaxis_title="P(fault)")
    return fig


def roi_panel(baseline, predictive):
    """Reactive baseline vs predictive across metrics, normalised to baseline = 100%."""
    cats = ["Unplanned downtime", "False-alarm rate", "Annual cost"]
    base_vals = [baseline.downtime_hours, baseline.false_alarm_rate,
                 baseline.annual_cost_eur]
    pred_vals = [predictive.downtime_hours, predictive.false_alarm_rate,
                 predictive.annual_cost_eur]
    base_pct = [100.0 if b else 0.0 for b in base_vals]
    pred_pct = [(p / b * 100.0) if b else 0.0 for p, b in zip(pred_vals, base_vals)]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=cats, y=base_pct, name="Reactive baseline",
                         marker_color="#7f7f7f"))
    fig.add_trace(go.Bar(x=cats, y=pred_pct, name="Predictive",
                         marker_color="#2ca02c"))
    fig.update_layout(barmode="group", title="Before / after: reactive vs predictive",
                      yaxis_title="% of baseline")
    return fig
