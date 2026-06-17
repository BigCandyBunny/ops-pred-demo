"""Energy-management supervisory controller — the gated, audited dispatch loop.

The EMS closes Case B's system loop. Each step it chooses a **dispatch** — a battery
power setpoint and an export setpoint — runs it through the staged-autonomy gate, and
applies the result to the co-simulation plant (:mod:`system`). It is the (b)+(d)
"auto-handling" story: store / export / curtail under human-overridable autonomy.

Dispatch policy:

* **Baseline** — hold export at demand; the battery charges the surplus
  (``turbine - export``) or discharges to cover a deficit.
* **PdM-risk modulation** — as the aggregate fault risk rises, cut the export
  commitment (``risk_export_derate``) and raise a SoC **reserve floor**
  (``risk_reserve_frac``) that limits discharge, so the system banks energy to ride
  through a likely turbine trip ("de-risk export"). This is the explicit tie from PdM
  risk into dispatch the brief calls for.

Trust:

* The dispatch is wrapped as a :class:`ProposedAction` and gated. A large risk-driven
  curtailment is high-severity and (under bounded autonomy) escalates to a human;
  significant input drift overrides an autonomous EXECUTE. When the proposed dispatch
  is not approved, the EMS applies a conservative **fallback** (hold the previous
  export steady, bank only surplus, never discharge) so the plant keeps running
  safely while a human decides.
* Every decision is appended to the hash-chained audit trail.

Pure orchestration over the (tested) physics; returns :class:`EMSDecision` dataclasses.
"""
import math
from dataclasses import dataclass

import numpy as np

from ..trust.autonomy import (
    AutonomyLevel,
    Decision,
    GateResult,
    Guardrails,
    ProposedAction,
    evaluate,
)
from ..trust.drift import DriftBand
from .grid import GridConditions
from .schema import Component
from .system import cosim_step


@dataclass(frozen=True)
class Dispatch:
    battery_setpoint: float      # kW; >0 charge, <0 discharge
    export_setpoint: float       # kW
    reserve_soc: float           # policy SoC floor the dispatch protects


@dataclass(frozen=True)
class EMSDecision:
    turbine_kw: float
    pdm_risk: float
    component: Component | None
    proposed: Dispatch           # what the controller wanted
    dispatch: Dispatch           # what was actually applied (== proposed if executed)
    action: ProposedAction
    gate: GateResult
    system: object               # SystemStep from the applied dispatch
    drift_band: DriftBand
    requires_human: bool
    executed: bool               # whether the proposed (vs fallback) dispatch ran
    audit_seq: int | None
    summary: str


class EnergyManagementSystem:
    def __init__(self, battery, grid, *, autonomy_level=AutonomyLevel.AUTO_BOUNDED,
                 guardrails=None, audit=None, actor="wind-ems", dt_h=1.0 / 6.0,
                 risk_export_derate=0.6, risk_reserve_frac=0.5,
                 price_eur_per_kwh=0.08, curtail_threshold=0.05):
        self.battery = battery
        self.grid = grid
        self.autonomy_level = autonomy_level
        self.guardrails = guardrails or Guardrails()
        self.audit = audit
        self.actor = actor
        self.dt_h = dt_h
        self.risk_export_derate = risk_export_derate
        self.risk_reserve_frac = risk_reserve_frac
        self.price_eur_per_kwh = price_eur_per_kwh
        self.curtail_threshold = curtail_threshold

    # -- reason (dispatch policy) --------------------------------------------
    @staticmethod
    def _safe_risk(pdm_risk):
        """Normalise risk to [0, 1]; a non-finite (NaN/inf) risk fails *safe* to
        maximum protection (1.0) rather than silently disabling de-risking."""
        if not math.isfinite(pdm_risk):
            return 1.0
        return min(1.0, max(0.0, pdm_risk))

    def _propose(self, turbine_kw, export_demand_kw, state, pdm_risk):
        risk = self._safe_risk(pdm_risk)
        p = self.battery.params
        export_sp = max(0.0, export_demand_kw * (1.0 - self.risk_export_derate * risk))
        batt_sp = turbine_kw - export_sp  # +charge surplus / -discharge deficit

        reserve = p.soc_min + (p.soc_max - p.soc_min) * self.risk_reserve_frac * risk
        if batt_sp < 0:  # discharging — don't drain below the (risk-scaled) reserve
            usable = p.capacity_kwh * state.soh
            above_reserve = max(0.0, state.stored_kwh - reserve * usable)
            batt_sp = max(batt_sp, -above_reserve / self.dt_h)
        return Dispatch(batt_sp, export_sp, reserve)

    def _safe_fallback(self, turbine_kw, prev_export_kw, state):
        """Hold the previous export steady; bank only surplus, never discharge."""
        export_sp = prev_export_kw
        batt_sp = max(0.0, turbine_kw - export_sp)
        return Dispatch(batt_sp, export_sp, self.battery.params.soc_min)

    def _classify(self, proposed, export_demand_kw, pdm_risk):
        if export_demand_kw > 0:
            reduction = min(1.0, max(
                0.0, (export_demand_kw - proposed.export_setpoint) / export_demand_kw))
        else:
            reduction = 0.0
        severity = min(5, 1 + math.ceil(4 * reduction))
        lost = max(0.0, export_demand_kw - proposed.export_setpoint)
        cost = lost * self.dt_h * self.price_eur_per_kwh

        if reduction > self.curtail_threshold:
            kind = "curtail_export"
            confidence = min(1.0, max(0.0, pdm_risk))
            summary = (f"de-risk export -> {proposed.export_setpoint:.0f} kW "
                       f"(risk={pdm_risk:.2f}, sev {severity})")
        else:
            kind = "dispatch"
            confidence = 0.95
            summary = f"routine dispatch: export {proposed.export_setpoint:.0f} kW"
        return ProposedAction(
            kind=kind, confidence=float(confidence), severity=int(severity),
            reversible=True, est_cost_eur=float(cost), summary=summary,
        )

    def _gate(self, action, drift_band):
        gate = evaluate(action, self.autonomy_level, self.guardrails)
        if drift_band is DriftBand.SIGNIFICANT and gate.decision is Decision.EXECUTE:
            reasons = gate.reasons + (
                "input drift significant — model may be operating out of distribution",
            )
            return GateResult(Decision.REQUIRE_APPROVAL, gate.level, reasons,
                              requires_human=True)
        return gate

    # -- act + record --------------------------------------------------------
    def step(self, *, turbine_kw, export_demand_kw, battery_state, prev_export_kw,
             pdm_risk=0.0, component=None, conditions=None, drift_band=DriftBand.STABLE):
        conditions = conditions or GridConditions()
        risk = self._safe_risk(pdm_risk)  # NaN/inf -> max protection, recorded as such
        proposed = self._propose(turbine_kw, export_demand_kw, battery_state, risk)
        action = self._classify(proposed, export_demand_kw, risk)
        gate = self._gate(action, drift_band)

        executed = gate.decision is Decision.EXECUTE
        applied = proposed if executed else self._safe_fallback(
            turbine_kw, prev_export_kw, battery_state)

        system = cosim_step(
            turbine_kw, applied.battery_setpoint, applied.export_setpoint,
            self.battery, battery_state, self.grid, prev_export_kw,
            dt_h=self.dt_h, conditions=conditions,
        )
        decision = EMSDecision(
            turbine_kw=turbine_kw,
            pdm_risk=risk,
            component=component,
            proposed=proposed,
            dispatch=applied,
            action=action,
            gate=gate,
            system=system,
            drift_band=drift_band,
            requires_human=gate.requires_human,
            executed=executed,
            audit_seq=None,
            summary=(f"{action.kind}: applied export "
                     f"{applied.export_setpoint:.0f} kW, battery "
                     f"{applied.battery_setpoint:+.0f} kW; gate={gate.decision.value}."),
        )
        return self._with_audit(decision)

    def run(self, *, turbine_kw, export_demand_kw, pdm_risk, initial_state,
            components=None, conditions=None, drift_band=DriftBand.STABLE):
        """Roll :meth:`step` over equal-length series, carrying state + export forward."""
        turbine = np.asarray(turbine_kw, dtype=float)
        n = len(turbine)

        # any sequence-typed argument must match the turbine series length; a scalar
        # broadcasts. Validate up front so a short series fails clearly (not mid-loop
        # with an IndexError and a half-built audit chain).
        for name, seq in (("export_demand_kw", export_demand_kw), ("pdm_risk", pdm_risk),
                          ("components", components), ("conditions", conditions),
                          ("drift_band", drift_band)):
            if isinstance(seq, (list, tuple, np.ndarray)) and len(seq) != n:
                raise ValueError(
                    f"{name} has length {len(seq)} but turbine_kw has length {n}")

        def _at(seq, i, default):
            if seq is None:
                return default
            if isinstance(seq, (list, tuple, np.ndarray)):
                return seq[i]
            return seq

        decisions = []
        state = initial_state
        prev_export = 0.0
        for i in range(n):
            d = self.step(
                turbine_kw=float(turbine[i]),
                export_demand_kw=float(_at(export_demand_kw, i, 0.0)),
                battery_state=state,
                prev_export_kw=prev_export,
                pdm_risk=float(_at(pdm_risk, i, 0.0)),
                component=_at(components, i, None),
                conditions=_at(conditions, i, GridConditions()),
                drift_band=_at(drift_band, i, DriftBand.STABLE),
            )
            decisions.append(d)
            state = d.system.battery.state
            prev_export = d.system.grid.accepted_kw
        return decisions

    def _with_audit(self, decision):
        if self.audit is None:
            return decision
        entry = self.audit.append(
            actor=self.actor,
            action="ems_dispatch",
            payload={
                "turbine_kw": round(decision.turbine_kw, 3),
                "pdm_risk": round(decision.pdm_risk, 6),
                "component": decision.component.name if decision.component else None,
                "action": decision.action.kind,
                "export_setpoint_kw": round(decision.dispatch.export_setpoint, 3),
                "battery_setpoint_kw": round(decision.dispatch.battery_setpoint, 3),
                "accepted_export_kw": round(decision.system.grid.accepted_kw, 3),
                "gate": decision.gate.decision.value,
                "requires_human": decision.requires_human,
                "executed": decision.executed,
            },
        )
        return EMSDecision(
            turbine_kw=decision.turbine_kw,
            pdm_risk=decision.pdm_risk,
            component=decision.component,
            proposed=decision.proposed,
            dispatch=decision.dispatch,
            action=decision.action,
            gate=decision.gate,
            system=decision.system,
            drift_band=decision.drift_band,
            requires_human=decision.requires_human,
            executed=decision.executed,
            audit_seq=entry.seq,
            summary=decision.summary,
        )
