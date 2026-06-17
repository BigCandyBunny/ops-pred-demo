"""Failure-handling agent — the perceive -> reason -> act loop for Case B (wind).

Mirrors Case A's agent contract, but reasons over the wind PdM models and acts with
operational, domain-specific actions:

* **Perceive / reason** — an aggregate fault risk and the most-likely failing
  component from the :class:`~ops_pred.case_b_wind.model.PreFailureClassifier`, its
  top SHAP drivers, and a remaining-useful-life **point + conformal interval** from
  the :class:`~ops_pred.case_b_wind.model.RULRegressor`. An optional input-drift
  assessment runs against the training distribution.
* **Act** — when risk crosses the threshold, recommend an action chosen by *urgency*
  from the RUL interval's **lower bound** (the soonest plausible failure — a
  deliberately conservative trigger):

      far out  -> create_work_order   (schedule maintenance)
      closer   -> derate_turbine      (relieve thermal/mechanical load)
      imminent -> curtail_turbine     (protective stop)

  The action is run through the staged-autonomy gate under the guardrails. A
  protective stop's production cost typically exceeds the auto-cost ceiling, so the
  most disruptive action escalates to a human on its own. Significant input drift
  also overrides an autonomous EXECUTE down to human approval.
* **Record** — every decision, action or not, is appended to the hash-chained audit
  trail for traceability.

Pure orchestration: returns :class:`TurbineDecision` dataclasses, no UI.
"""
from dataclasses import dataclass

from ..trust.autonomy import (
    AutonomyLevel,
    Decision,
    GateResult,
    Guardrails,
    ProposedAction,
    evaluate,
)
from ..trust.drift import DriftBand, monitor
from ..trust.uncertainty import Interval
from .schema import Component


def severity_from_risk(risk):
    """Map an aggregate fault risk to a 1-5 operational severity."""
    if risk >= 0.95:
        return 5
    if risk >= 0.85:
        return 4
    if risk >= 0.70:
        return 3
    if risk >= 0.50:
        return 2
    return 1


@dataclass(frozen=True)
class TurbineDecision:
    turbine_id: str
    fault_risk: float
    component: Component | None
    rul_point: float | None
    rul_interval: Interval | None
    fault_predicted: bool
    action: ProposedAction | None
    gate: GateResult | None
    drift_band: DriftBand
    top_drivers: tuple
    requires_human: bool
    executed: bool
    audit_seq: int | None
    summary: str


class FailureHandlingAgent:
    def __init__(self, classifier, rul_regressor, *,
                 autonomy_level=AutonomyLevel.AUTO_BOUNDED, guardrails=None,
                 audit=None, turbine_id="T07", risk_threshold=0.5,
                 drift_reference=None, actor="wind-pdm-agent", n_drivers=5,
                 curtail_hours=12.0, derate_hours=48.0,
                 work_order_cost_eur=3_000.0, derate_cost_eur=8_000.0,
                 curtail_cost_eur=25_000.0):
        self.classifier = classifier
        self.rul_regressor = rul_regressor
        self.autonomy_level = autonomy_level
        self.guardrails = guardrails or Guardrails()
        self.audit = audit
        self.turbine_id = turbine_id
        self.risk_threshold = risk_threshold
        self.drift_reference = drift_reference
        self.actor = actor
        self.n_drivers = n_drivers
        self.curtail_hours = curtail_hours
        self.derate_hours = derate_hours
        self.work_order_cost_eur = work_order_cost_eur
        self.derate_cost_eur = derate_cost_eur
        self.curtail_cost_eur = curtail_cost_eur

    # -- perceive -------------------------------------------------------------
    def assess_drift(self, recent_raw, n_bins=10):
        """PSI drift of recent raw SCADA vs. the training distribution."""
        if not self.drift_reference:
            return [], DriftBand.STABLE
        current = {s: recent_raw[s].to_numpy() for s in self.drift_reference}
        reports = monitor(self.drift_reference, current, n_bins=n_bins)
        worst = max((r.band for r in reports), default=DriftBand.STABLE)
        return reports, worst

    # -- reason ---------------------------------------------------------------
    def _recommend_action(self, risk, component, rul_point, rul_interval):
        """Choose an operational action by urgency (RUL interval lower bound)."""
        severity = severity_from_risk(risk)
        # conservative trigger: act on the soonest plausible failure, not the point
        rul_low = rul_interval.low if rul_interval is not None else rul_point
        comp_name = component.name if component is not None else "unknown"
        band = (f"{rul_interval.low:.0f}-{rul_interval.high:.0f} h"
                if rul_interval is not None else f"~{rul_point:.0f} h")

        if rul_low <= self.curtail_hours:
            kind, cost, severity = "curtail_turbine", self.curtail_cost_eur, max(severity, 4)
        elif rul_low <= self.derate_hours:
            kind, cost, severity = "derate_turbine", self.derate_cost_eur, max(severity, 3)
        else:
            kind, cost = "create_work_order", self.work_order_cost_eur

        summary = (f"{kind.replace('_', ' ')} on {self.turbine_id} — {comp_name} "
                   f"degradation, RUL {band}")
        return ProposedAction(
            kind=kind, confidence=float(risk), severity=int(severity),
            reversible=True, est_cost_eur=float(cost), summary=summary,
        )

    def _gate(self, action, drift_band):
        gate = evaluate(action, self.autonomy_level, self.guardrails)
        return self._apply_drift_escalation(gate, drift_band)

    # -- reason + act ---------------------------------------------------------
    def step(self, features_row, drift_band=DriftBand.STABLE):
        """Process a single feature row into a gated, audited decision."""
        risk = float(self.classifier.fault_risk(features_row)[0])
        component = Component(int(self.classifier.predict_component(features_row)[0]))
        rul_point = float(self.rul_regressor.predict(features_row)[0])
        rul_interval = self.rul_regressor.predict_interval(features_row)[0]
        explanation = self.classifier.explain(component, features_row)[0]
        top = tuple(
            (c.feature, float(c.shap_value))
            for c in explanation.top_features(self.n_drivers)
        )
        fault = risk >= self.risk_threshold

        if not fault:
            decision = self._normal_decision(risk, drift_band)
        else:
            decision = self._fault_decision(
                risk, component, rul_point, rul_interval, top, drift_band
            )
        return self._with_audit(decision)

    def run(self, features_df, drift_band=DriftBand.STABLE):
        """Process each row of a feature frame in order."""
        return [
            self.step(features_df.iloc[[i]], drift_band=drift_band)
            for i in range(len(features_df))
        ]

    # -- decision builders ----------------------------------------------------
    def _normal_decision(self, risk, drift_band):
        return TurbineDecision(
            turbine_id=self.turbine_id,
            fault_risk=risk,
            component=None,
            rul_point=None,
            rul_interval=None,
            fault_predicted=False,
            action=None,
            gate=None,
            drift_band=drift_band,
            top_drivers=(),
            requires_human=False,
            executed=False,
            audit_seq=None,
            summary=(f"No imminent failure on {self.turbine_id} "
                     f"(risk={risk:.2f}); monitoring."),
        )

    def _fault_decision(self, risk, component, rul_point, rul_interval, top, drift_band):
        action = self._recommend_action(risk, component, rul_point, rul_interval)
        gate = self._gate(action, drift_band)
        executed = gate.decision is Decision.EXECUTE
        return TurbineDecision(
            turbine_id=self.turbine_id,
            fault_risk=risk,
            component=component,
            rul_point=rul_point,
            rul_interval=rul_interval,
            fault_predicted=True,
            action=action,
            gate=gate,
            drift_band=drift_band,
            top_drivers=top,
            requires_human=gate.requires_human,
            executed=executed,
            audit_seq=None,
            summary=(f"{component.name} degradation on {self.turbine_id} "
                     f"(risk={risk:.2f}, RUL~{rul_point:.0f}h); "
                     f"{action.kind} -> gate={gate.decision.value}."),
        )

    def _apply_drift_escalation(self, gate, drift_band):
        """Significant input drift overrides an autonomous EXECUTE -> human approval."""
        if drift_band is DriftBand.SIGNIFICANT and gate.decision is Decision.EXECUTE:
            reasons = gate.reasons + (
                "input drift significant — model may be operating out of distribution",
            )
            return GateResult(Decision.REQUIRE_APPROVAL, gate.level, reasons,
                              requires_human=True)
        return gate

    # -- record ---------------------------------------------------------------
    def _with_audit(self, decision):
        if self.audit is None:
            return decision
        entry = self.audit.append(
            actor=self.actor,
            action="agent_decision",
            payload={
                "turbine_id": decision.turbine_id,
                "fault_predicted": decision.fault_predicted,
                "fault_risk": round(decision.fault_risk, 6),
                "component": decision.component.name if decision.component else None,
                "rul_point": (round(decision.rul_point, 3)
                              if decision.rul_point is not None else None),
                "rul_low": (round(decision.rul_interval.low, 3)
                            if decision.rul_interval is not None else None),
                "rul_high": (round(decision.rul_interval.high, 3)
                             if decision.rul_interval is not None else None),
                "action": decision.action.kind if decision.action else None,
                "gate": decision.gate.decision.value if decision.gate else None,
                "requires_human": decision.requires_human,
                "executed": decision.executed,
                "top_driver": decision.top_drivers[0][0] if decision.top_drivers else None,
            },
        )
        return TurbineDecision(
            turbine_id=decision.turbine_id,
            fault_risk=decision.fault_risk,
            component=decision.component,
            rul_point=decision.rul_point,
            rul_interval=decision.rul_interval,
            fault_predicted=decision.fault_predicted,
            action=decision.action,
            gate=decision.gate,
            drift_band=decision.drift_band,
            top_drivers=decision.top_drivers,
            requires_human=decision.requires_human,
            executed=decision.executed,
            audit_seq=entry.seq,
            summary=decision.summary,
        )
