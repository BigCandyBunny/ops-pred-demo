"""Plotly figure layer for Case B — UI-agnostic visuals for the three audiences.

Per the architecture principle, every chart is built here and returned as a
``plotly.graph_objects.Figure``; the Streamlit (later Dash) UI is a thin re-skin.
Grouped by audience:

* Engineer       — :func:`power_curve`, :func:`degradation_trend`
* Domain expert  — :func:`shap_drivers`, :func:`rul_band`
* Decision-maker — :func:`gate_timeline`, :func:`soc_trajectory`,
                   :func:`dispatch_timeline`, :func:`energy_yield_panel`

Two pure helpers (:func:`prefailure_regions`, :func:`energy_totals`) carry the logic
and are unit-tested directly.
"""
import numpy as np
import plotly.graph_objects as go

from ..trust.drift import DriftBand
from .schema import HealthState, TIMESTAMP

_HEALTHY = "#1f77b4"
_PREFAIL = "#d62728"
_PREFAIL_FILL = "rgba(214,39,40,0.15)"
_BAND_FILL = "rgba(31,119,180,0.20)"
_BAND_COLOR = {
    DriftBand.STABLE: "#2ca02c",
    DriftBand.MODERATE: "#ff7f0e",
    DriftBand.SIGNIFICANT: "#d62728",
}
HEALTH_STATE_COL = "health_state"


# --------------------------------------------------------------- pure helpers
def prefailure_regions(states):
    """Contiguous PRE_FAILURE runs as (start, end_inclusive) index pairs."""
    states = list(states)
    pre = HealthState.PRE_FAILURE.value
    regions = []
    i, n = 0, len(states)
    while i < n:
        if states[i] != pre:
            i += 1
            continue
        j = i
        while j + 1 < n and states[j + 1] == pre:
            j += 1
        regions.append((i, j))
        i = j + 1
    return regions


def energy_totals(steps, dt_h):
    """Aggregate where the turbine energy went over a co-sim run (kWh).

    Conserves: ``turbine == delivered + grid_loss + stored_delta + battery_loss +
    curtailed`` (the per-step residual is ~0, so the totals balance too).
    """
    turbine = sum(s.turbine_kw for s in steps) * dt_h
    delivered = sum(s.grid.delivered_kw for s in steps) * dt_h
    grid_loss = sum(s.grid.loss_kw for s in steps) * dt_h
    curtailed = sum(s.curtailed_kw for s in steps) * dt_h
    stored_delta = sum(s.battery.energy_to_storage_kwh for s in steps)
    battery_loss = sum(s.battery.loss_kwh for s in steps)
    return {
        "turbine": turbine,
        "delivered": delivered,
        "grid_loss": grid_loss,
        "stored_delta": stored_delta,
        "battery_loss": battery_loss,
        "curtailed": curtailed,
    }


def _shade_prefailure(fig, timestamps, states):
    for start, end in prefailure_regions(states):
        fig.add_vrect(x0=timestamps[start], x1=timestamps[end],
                      fillcolor=_PREFAIL_FILL, line_width=0, layer="below")


# --------------------------------------------------------------- engineer views
def power_curve(scada):
    """Active power vs wind speed, healthy vs pre-failure points coloured."""
    wind = scada["wind_speed"].to_numpy(dtype=float)
    power = scada["power"].to_numpy(dtype=float)
    fig = go.Figure()
    if HEALTH_STATE_COL in scada.columns:
        states = scada[HEALTH_STATE_COL].to_numpy()
        pre = states == HealthState.PRE_FAILURE.value
        fig.add_trace(go.Scatter(x=wind[~pre], y=power[~pre], mode="markers",
                                 name="healthy", marker=dict(color=_HEALTHY, size=4,
                                                             opacity=0.5)))
        fig.add_trace(go.Scatter(x=wind[pre], y=power[pre], mode="markers",
                                 name="pre-failure", marker=dict(color=_PREFAIL, size=5)))
    else:
        fig.add_trace(go.Scatter(x=wind, y=power, mode="markers",
                                 name="power", marker=dict(color=_HEALTHY, size=4)))
    fig.update_layout(title="Power curve (pre-failure underperformance)",
                      xaxis_title="wind speed (m/s)", yaxis_title="active power (kW)")
    return fig


def degradation_trend(features, feature_name):
    """A single engineered feature over time, pre-failure windows shaded."""
    ts = features[TIMESTAMP]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=features[feature_name], mode="lines",
                             name=feature_name))
    if HEALTH_STATE_COL in features.columns:
        _shade_prefailure(fig, ts.tolist(), features[HEALTH_STATE_COL].tolist())
    fig.update_layout(title=f"Degradation trend: {feature_name}",
                      xaxis_title="time", yaxis_title=feature_name)
    return fig


# ------------------------------------------------------------ domain-expert views
def shap_drivers(explanation, top_n=8):
    """Horizontal bar of a prediction's top SHAP drivers, coloured by sign."""
    top = list(reversed(explanation.top_features(top_n)))
    names = [c.feature for c in top]
    values = [c.shap_value for c in top]
    colors = [_PREFAIL if v > 0 else _HEALTHY for v in values]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=colors))
    fig.update_layout(title="Top failure drivers (SHAP)",
                      xaxis_title="contribution to fault margin", yaxis_title="feature")
    return fig


def rul_band(index, points, lows, highs, truth=None):
    """RUL point estimate with its conformal prediction band over decisions."""
    index = list(index)
    fig = go.Figure()
    # band as an upper trace filled down to the lower trace
    fig.add_trace(go.Scatter(x=index, y=list(highs), mode="lines",
                             line=dict(width=0), name="band upper", showlegend=False))
    fig.add_trace(go.Scatter(x=index, y=list(lows), mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=_BAND_FILL,
                             name="conformal band"))
    fig.add_trace(go.Scatter(x=index, y=list(points), mode="lines+markers",
                             line=dict(color=_HEALTHY), name="RUL estimate"))
    if truth is not None:
        fig.add_trace(go.Scatter(x=index, y=list(truth), mode="lines",
                                 line=dict(color="#2ca02c", dash="dash"),
                                 name="actual RUL"))
    fig.update_layout(title="Remaining useful life (point + conformal band)",
                      xaxis_title="decision #", yaxis_title="RUL (hours)")
    return fig


# ----------------------------------------------------------- decision-maker views
def gate_timeline(decisions, y_values, y_title="risk"):
    """Gated decisions over time, coloured by outcome (executed / human / observe)."""
    xs = list(range(len(decisions)))

    def color(d):
        if getattr(d, "executed", False):
            return "#2ca02c"
        if getattr(d, "requires_human", False):
            return "#ff7f0e"
        return "#7f7f7f"

    colors = [color(d) for d in decisions]
    texts = [(d.gate.decision.value if getattr(d, "gate", None) else "observe")
             for d in decisions]
    fig = go.Figure(go.Scatter(x=xs, y=list(y_values), mode="markers",
                               marker=dict(size=11, color=colors), text=texts,
                               name="decisions"))
    fig.update_layout(title="Autonomy gate timeline",
                      xaxis_title="decision #", yaxis_title=y_title)
    return fig


def soc_trajectory(socs, reserve=None):
    """Battery state of charge over the dispatch run."""
    xs = list(range(len(socs)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=list(socs), mode="lines", name="SoC",
                             line=dict(color=_HEALTHY)))
    if reserve is not None:
        fig.add_hline(y=reserve, line_dash="dash", line_color="#ff7f0e",
                      annotation_text="risk reserve floor")
    fig.update_layout(title="Battery state of charge", xaxis_title="step",
                      yaxis_title="SoC (fraction)", yaxis_range=[0, 1])
    return fig


def dispatch_timeline(decisions):
    """Turbine generation, accepted export, battery power, and curtailment over time."""
    xs = list(range(len(decisions)))
    turbine = [d.turbine_kw for d in decisions]
    export = [d.system.grid.accepted_kw for d in decisions]
    battery = [d.system.battery.power_kw for d in decisions]
    curtailed = [d.system.curtailed_kw for d in decisions]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=turbine, mode="lines", name="turbine"))
    fig.add_trace(go.Scatter(x=xs, y=export, mode="lines", name="export (onshore)"))
    fig.add_trace(go.Scatter(x=xs, y=battery, mode="lines", name="battery (+chg/-dis)"))
    fig.add_trace(go.Scatter(x=xs, y=curtailed, mode="lines", name="curtailed"))
    fig.update_layout(title="Dispatch timeline (store / export / curtail)",
                      xaxis_title="step", yaxis_title="power (kW)")
    return fig


def energy_yield_panel(steps, dt_h):
    """Where the generated energy went over the run (MWh) — the yield breakdown."""
    t = energy_totals(steps, dt_h)
    cats = ["Delivered onshore", "Net stored", "Battery loss", "Grid loss", "Curtailed"]
    vals = [t["delivered"], t["stored_delta"], t["battery_loss"],
            t["grid_loss"], t["curtailed"]]
    mwh = [v / 1000.0 for v in vals]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#ff7f0e", "#d62728"]
    fig = go.Figure(go.Bar(x=cats, y=mwh, marker_color=colors))
    fig.update_layout(
        title=f"Energy yield breakdown ({t['turbine'] / 1000.0:.1f} MWh generated)",
        yaxis_title="energy (MWh)")
    return fig
