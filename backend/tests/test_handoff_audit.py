"""Fictional filesystem tests; never access project market or final-test data."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml.backtesting import handoff_audit as a


class TestHandoffAudit(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.raw = {name: b"fictional bytes" for name in (*a.PINS, *a.IMPLEMENTATIONS)}
        def seal(name, obj):
            key = a.IDENTITIES[name][0]
            obj["status"] = "PASSED"
            obj[key] = a.identity(obj)
            self.raw[name] = a.encode(obj)
            return key, obj[key]
        def linked(parent):
            ctx = {"parent_report": parent, "parent_fingerprint": a.fingerprint(self.raw[parent])}
            return {"source_context": ctx, "source_context_id": a.identity(ctx)}
        policy = {"synthetic_only": True}
        ids = {}
        ids[a.ANCESTOR] = seal(a.ANCESTOR, {"readiness_contract": {"permissions": a.PERMISSIONS}, "policy": policy})
        ids[a.PARENT] = seal(a.PARENT, {**linked(a.ANCESTOR), **a.PROTECTED, "permissions": a.PERMISSIONS, "policy": policy})
        ids[a.MANIFEST] = seal(a.MANIFEST, {})
        bc = {"protected": a.PROTECTED, "permissions": a.PERMISSIONS,
              "inference": {"market": {"exchange": "Binance", "symbol": "BTCUSDT", "market_type": "spot"},
                            "cross_exchange_model_use": "DENY", "model_id": ids[a.MANIFEST][1],
                            "model_fingerprint": a.fingerprint(self.raw[a.MODEL]), "feature_columns": list(range(28))}}
        ids[a.DOWNSTREAM] = seal(a.DOWNSTREAM, {**linked(a.PARENT), "integration_contract": bc,
                                               "integration_contract_id": a.identity(bc), "policy": policy})
        cc = {"protected": a.PROTECTED, "permissions": a.PERMISSIONS, "parent_contract_id": a.identity(bc),
              "scope": "FICTIONAL_ONLY", "official_live_prediction": False, "live_services_verified": False,
              "operational_limits": {"freshness_ms": None, "clock_skew_ms": None}}
        rows = []
        for i in range(60):
            state = "AVAILABLE" if i < 8 else "UNAVAILABLE"
            rows.append({"name": str(i), "expected_state": state, "result": {"scope": "FICTIONAL_ONLY",
                         "official_live_prediction": False, "delivery": {"state": state,
                         "recommendation": "NO_TRADE", "production_authorization": False}}})
        ids[a.HANDOFF] = seal(a.HANDOFF, {**linked(a.DOWNSTREAM), "handoff_contract": cc,
              "handoff_contract_id": a.identity(cc), "policy": policy, "cases": rows,
              "inventory": {"cases": 60, "available": 8, "unavailable": 52}})
        self.pins = {n: (len(self.raw[n]), a.fingerprint(self.raw[n])["sha256"]) for n in a.PINS}
        for attr, v in (("PINS", self.pins), ("IDENTITIES", ids)):
            p = patch.object(a, attr, v)
            p.start()
            self.addCleanup(p.stop)
        for name, data in self.raw.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def run_audit(self, verify_only=False):
        return a.run_audit(backend=self.root, verify_only=verify_only)

    def test_create(self):
        state, report = self.run_audit()
        self.assertEqual(state, "CREATED")
        self.assertEqual(report["audit_contract"]["protected"], a.PROTECTED)
        self.assertEqual((self.root / a.REPORT).read_bytes(), a.encode(report))

    def test_reuse(self):
        self.assertEqual(self.run_audit()[1], self.run_audit()[1])
        self.assertEqual(self.run_audit()[0], "REUSED")

    def test_verify(self):
        self.run_audit()
        self.assertEqual(self.run_audit(True)[0], "VERIFIED")

    def test_verify_absent(self):
        with self.assertRaises(ValueError):
            self.run_audit(True)
        self.assertFalse((self.root / a.REPORT).exists())

    def test_missing_evidence(self):
        (self.root / a.MODEL).unlink()
        with self.assertRaises(ValueError):
            self.run_audit()

    def test_modified_evidence(self):
        (self.root / a.HANDOFF).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.run_audit()
        self.assertFalse((self.root / a.REPORT).exists())

    def test_existing_report_not_overwritten(self):
        self.run_audit()
        target = self.root / a.REPORT
        target.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.run_audit()
        self.assertEqual(target.read_bytes(), b"changed")

    def test_implementation_changed_after_create(self):
        self.run_audit()
        (self.root / a.IMPLEMENTATIONS[0]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.run_audit(True)

    def test_protected_decision(self):
        obj = self.run_audit()[1]
        self.assertEqual(obj["audit_contract"]["permissions"], a.PERMISSIONS)
        self.assertFalse(obj["audit_contract"]["git_commit_or_push_authorized"])

    def test_identity_rejects_mutation(self):
        obj = json.loads(self.raw[a.HANDOFF])
        key, expected = a.IDENTITIES[a.HANDOFF]
        obj["status"] = "FAILED"
        with self.assertRaises(ValueError):
            a.verify_identity(obj, key, expected)

    def test_no_runtime_claim(self):
        report = self.run_audit()[1]
        self.assertFalse(report["verification"]["runtime_replay_performed_by_audit"])
        self.assertFalse(report["verification"]["full_regression_executed_by_audit"])
        self.assertFalse(report["verification"]["git_state_verified_by_audit"])

    def test_change_during_audit(self):
        changed = dict(self.raw)
        changed[a.IMPLEMENTATIONS[0]] = b"changed"
        with patch.object(a, "read_sources", side_effect=[self.raw, changed]):
            with self.assertRaises(ValueError):
                self.run_audit()
        self.assertFalse((self.root / a.REPORT).exists())
