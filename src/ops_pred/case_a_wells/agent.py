"""Predictive-failure agent — the perceive -> reason -> act loop for Case A.

This is the keystone that ties the model to the whole trust layer into one
auditable, human-gated decision:

* **Perceive / reason** — a calibrated P(fault) and its top SHAP drivers from the
  :class:`~ops_pred.case_a_wells.model.FailurePredictor`, plus an optional input
  drift assessment against the training distribution.
* **Act** — if a fault is predicted, propose a CMMS work order (severity scaled
  from the probability) and run it through the staged-autonomy gate under the
  configured guardrails. Significant input drift escalates a would-be autonomous
  EXECUTE down to human approval (the model may be operating out of distribution).
* **Record** — every decision, fault or not, is appended to the hash-chained
  audit trail for traceability.

Pure orchestration: returns :class:`AgentDecision` dataclasses, no UI.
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
from .model import Prediction


def severity_from_probability(p):
    """Map a calibrated fault probability to a 1-5 operational severity."""
    if p >= 0.95:
        return 5
    if p >= 0.85:
        return 4
    if p >= 0.70:
        return 3
    if p >= 0.50:
        return 2
    return 1


@dataclass(frozen=True)
class AgentDecision:
    well_id: str
    prediction: Prediction
    fault_predicted: bool
    action: ProposedAction | None
    gate: GateResult | None
    drift_band: DriftBand
    top_drivers: tuple
    requires_human: bool
    executed: bool
    audit_seq: int | None
    summary: str


class PredictiveMaintenanceAgent:
    def __init__(self, model, *, autonomy_level=AutonomyLevel.AUTO_BOUNDED,
                 guardrails=None, audit=None, well_id="A-12",
                 fault_threshold=0.5, work_order_cost_eur=2500.0,
                 drift_reference=None, actor="pdm-agent", n_drivers=5):
        self.model = model
        self.autonomy_level = autonomy_level
        self.guardrails = guardrails or Guardrails()
        self.audit = audit
        self.well_id = well_id
        self.fault_threshold = fault_threshold
        self.work_order_cost_eur = work_order_cost_eur
        self.drift_reference = drift_reference
        self.actor = actor
        self.n_drivers = n_drivers

    # -- perceive -------------------------------------------------------------
    def assess_drift(self, recent_raw, n_bins=10):
        """PSI drift of recent raw sensor readings vs. the training distribution."""
        if not self.drift_reference:
            return [], DriftBand.STABLE
        current = {s: recent_raw[s].to_numpy() for s in self.drift_reference}
        reports = monitor(self.drift_reference, current, n_bins=n_bins)
        worst = max((r.band for r in reports), default=DriftBand.STABLE)
        return reports, worst

    # -- reason + act ---------------------------------------------------------
    def step(self, features_row, drift_band=DriftBand.STABLE):
        """Process a single feature row into a gated, audited decision."""
        prediction = self.model.predict_records(features_row)[0]
        explanation = self.model.explain(features_row)[0]
        top = tuple(
            (c.feature, float(c.shap_value))
            for c in explanation.top_features(self.n_drivers)
        )
        fault = prediction.probability >= self.fault_threshold

        if not fault:
            decision = self._normal_decision(prediction, top, drift_band)
        else:
            decision = self._fault_decision(prediction, top, drift_band)

        return self._with_audit(decision)

    def run(self, features_df, drift_band=DriftBand.STABLE):
        """Process each row of a feature frame in order."""
        return [
            self.step(features_df.iloc[[i]], drift_band=drift_band)
            for i in range(len(features_df))
        ]

    # -- decision builders ----------------------------------------------------
    def _normal_decision(self, prediction, top, drift_band):
        return AgentDecision(
            well_id=self.well_id,
            prediction=prediction,
            fault_predicted=False,
            action=None,
            gate=None,
            drift_band=drift_band,
            top_drivers=top,
            requires_human=False,
            executed=False,
            audit_seq=None,
            summary=(f"No fault on well {self.well_id} "
                     f"(P(fault)={prediction.probability:.2f}); monitoring."),
        )

    def _fault_decision(self, prediction, top, drift_band):
        severity = severity_from_probability(prediction.probability)
        action = ProposedAction(
            kind="create_work_order",
            confidence=prediction.probability,
            severity=severity,
            reversible=True,  # a work order can be cancelled before dispatch
            est_cost_eur=self.work_order_cost_eur,
            summary=f"Raise CMMS work order for well {self.well_id} (sev {severity})",
        )
        gate = evaluate(action, self.autonomy_level, self.guardrails)
        gate = self._apply_drift_escalation(gate, drift_band)
        executed = gate.decision is Decision.EXECUTE
        return AgentDecision(
            well_id=self.well_id,
            prediction=prediction,
            fault_predicted=True,
            action=action,
            gate=gate,
            drift_band=drift_band,
            top_drivers=top,
            requires_human=gate.requires_human,
            executed=executed,
            audit_seq=None,
            summary=(f"Fault predicted on well {self.well_id} "
                     f"(P={prediction.probability:.2f}, sev {severity}); "
                     f"gate={gate.decision.value}."),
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
                "well_id": decision.well_id,
                "fault_predicted": decision.fault_predicted,
                "probability": round(decision.prediction.probability, 6),
                "label": decision.prediction.label,
                "drift_band": decision.drift_band.name,
                "gate": decision.gate.decision.value if decision.gate else None,
                "requires_human": decision.requires_human,
                "executed": decision.executed,
                "top_driver": decision.top_drivers[0][0] if decision.top_drivers else None,
            },
        )
        # audit_seq is the only field set post-hoc; rebuild the frozen decision
        return AgentDecision(
            well_id=decision.well_id,
            prediction=decision.prediction,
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
