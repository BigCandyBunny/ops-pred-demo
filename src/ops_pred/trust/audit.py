"""Append-only, hash-chained audit trail — tamper-evident traceability.

Each appended entry carries the hash of the entry before it, forming a chain
rooted at a fixed genesis hash:

    GENESIS_HASH → e0.hash → e1.hash → …

An entry's hash is the SHA-256 of its canonical content *including* its
``prev_hash`` and ``seq``. Mutating a payload, reordering entries, or deleting
one from the middle therefore breaks the chain, and :func:`verify_chain` reports
the first compromised sequence number.

Scope of the guarantee (be honest about it): this is **tamper-evidence given a
trusted writer**. An unkeyed hash chain does NOT provide non-repudiation and does
not, on its own, detect *trailing truncation* or *wholesale forgery* by a party
who can recompute hashes. To detect truncation/rollback, record the chain ``tip``
and length out of band and pass them to :func:`verify_chain` as
``expected_tip`` / ``expected_length``. True non-repudiation would require signing
each entry (e.g. Ed25519) with a key held outside the writer — deliberately left
as a future enhancement. This still supplies the EU AI Act Art. 12 record-keeping
evidence the rest of the trust layer writes into.
"""
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    timestamp: str
    actor: str
    action: str
    payload: dict
    prev_hash: str
    entry_hash: str


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    broken_seq: int | None
    reason: str


def _compute_hash(seq, timestamp, actor, action, payload, prev_hash):
    """Deterministic SHA-256 over an entry's canonical content.

    No ``default=str`` coercion: a non-JSON-native value (e.g. a datetime) is
    rejected rather than silently stringified, which would let distinct payloads
    collide to the same hash.
    """
    try:
        content = json.dumps(
            {
                "seq": seq,
                "timestamp": timestamp,
                "actor": actor,
                "action": action,
                "payload": payload,
                "prev_hash": prev_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    except TypeError as exc:
        raise ValueError(f"audit payload must be JSON-serializable: {exc}") from exc
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class AuditTrail:
    """In-memory append-only log. Reads expose copies; integrity is verifiable."""

    def __init__(self):
        self._entries = []

    def append(self, actor, action, payload, *, timestamp=None):
        """Append an entry chained to the current tip and return it."""
        seq = len(self._entries)
        prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
        if timestamp is None:
            timestamp = datetime.now(timezone.utc).isoformat()
        payload = dict(payload)  # defensive copy; entry owns its snapshot
        entry_hash = _compute_hash(seq, timestamp, actor, action, payload, prev_hash)
        entry = AuditEntry(
            seq=seq,
            timestamp=timestamp,
            actor=actor,
            action=action,
            payload=payload,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self._entries.append(entry)
        return entry

    @property
    def entries(self):
        return tuple(self._entries)

    @property
    def tip(self):
        """Hash of the last entry (GENESIS_HASH if empty); record this out of band
        to later detect trailing truncation via verify_chain's expected_tip."""
        return self._entries[-1].entry_hash if self._entries else GENESIS_HASH

    def __len__(self):
        return len(self._entries)

    def verify(self):
        return verify_chain(self._entries)


def verify_chain(entries, expected_tip=None, expected_length=None):
    """Walk the chain, recomputing every hash; report the first break.

    Pass an externally-recorded ``expected_tip`` and/or ``expected_length`` to
    detect trailing truncation/rollback — an unkeyed chain that has had its tail
    dropped stays internally linked, so only an out-of-band anchor catches it.
    """
    prev_hash = GENESIS_HASH
    for i, e in enumerate(entries):
        if e.seq != i:
            return VerifyResult(False, e.seq, f"seq {e.seq} out of order at position {i}")
        if e.prev_hash != prev_hash:
            return VerifyResult(False, e.seq, "broken link to previous entry")
        expected = _compute_hash(
            e.seq, e.timestamp, e.actor, e.action, e.payload, e.prev_hash
        )
        if e.entry_hash != expected:
            return VerifyResult(False, e.seq, "entry hash mismatch (content tampered)")
        prev_hash = e.entry_hash

    last_seq = entries[-1].seq if len(entries) else None
    if expected_length is not None and len(entries) != expected_length:
        return VerifyResult(False, last_seq,
                            f"length {len(entries)} != expected {expected_length} "
                            "(chain truncated?)")
    if expected_tip is not None and prev_hash != expected_tip:
        return VerifyResult(False, last_seq, "tip does not match external anchor "
                            "(chain truncated or rewritten?)")
    return VerifyResult(True, None, "intact")
