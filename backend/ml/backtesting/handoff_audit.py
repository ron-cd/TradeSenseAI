"""Phase 4.7D: pinned, offline handoff closure audit (no trading authorization)."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

BACKEND = Path(__file__).resolve().parents[2]
VERSION = "handoff-audit-v1"
REPORT = f"reports/backtesting-v1/{VERSION}/handoff_audit.json"
PARENT = 'reports/backtesting-v1/engineering-inventory-v1/engineering_inventory.json'
ANCESTOR = 'reports/backtesting-v1/consolidated-readiness-v1/strategy_readiness.json'
MANIFEST = 'reports/modeling-v1/final-model-v1/model_manifest.json'
MODEL = 'reports/modeling-v1/final-model-v1/model.ubj'
HANDOFF = 'reports/backtesting-v1/handoff-readiness-v1/handoff_readiness.json'
DOWNSTREAM = 'reports/backtesting-v1/downstream-contract-v1/downstream_contract.json'
PINS = {'reports/backtesting-v1/downstream-contract-v1/downstream_contract.json': (12113, '12bc9b5d7b47939824d5084cc286c74403fd0d0fcd648b5e44b6e3c35e975b14'), 'reports/backtesting-v1/engineering-inventory-v1/engineering_inventory.json': (5134, 'a868ab4b5c33d366748490df9a68e4eb5a1c148becc82d054f302aa3075f3269'), 'reports/backtesting-v1/consolidated-readiness-v1/strategy_readiness.json': (36728, '89978646730c975e41bd689e0c81b6d4b913090e9a3d973e0b4bad34d5e4bd9f'), 'reports/modeling-v1/final-model-v1/model_manifest.json': (37558, 'bc9a82677ccad1889da5c006c6a54d68d50306bcff09614c4e99e0f078f12073'), 'reports/modeling-v1/final-model-v1/model.ubj': (505690, '89080a9daee3ec44756107f8752c16395cd3f641474eafbbe8ba9fcd2be55546'), 'ml/backtesting/engineering_inventory.py': (5751, '8b0e851d2c365d03f3bfceab26d9391cc3117a8b5b122407eb34e5367d7e3fc1'), 'ml/backtesting/explore_engineering_inventory.py': (1137, 'ad89747c84cbf612f37ab5a89d0eca963128b13cb6388218a840d9485bcc0359'), 'tests/test_engineering_inventory.py': (6659, 'e64183a8cbd2ffead5ed81cb1bf96e0fda64c35576cf7b8cf2d20f89dcb92130'), 'ml/backtesting/downstream_contract.py': (12514, '10663663bfa7e1d131d1a4ec2cecf7c883746ddb15d8e7ca55ada0efb8f57910'), 'ml/backtesting/explore_downstream_contract.py': (1258, '4b61273c67364b1d15de7a6f3d20bd7021e51a0cf33a56e27da3b084ed1fd98b'), 'tests/test_downstream_contract.py': (11697, '4d62b420e40c811367d77171ab072a79d4a8d0cdb0b6f0cdeffcda9903c50f96'), 'reports/backtesting-v1/handoff-readiness-v1/handoff_readiness.json': (41081, '801a8058e60d3df8ef0b9d9bba07120ddba8153e6dad20233857a5cfb0020859'), 'ml/backtesting/handoff_enforcement.py': (11315, '5db45725388a528c91d4ff71c40d46963fca6827536909e7a27fba1aa4ec9578'), 'ml/backtesting/handoff_readiness.py': (13640, 'f9c1d764a44e4356cb185ba4ee9d8e85eabc8ca6baeb6b178c5f5d3915273708'), 'ml/backtesting/explore_handoff_readiness.py': (1008, 'b991626893c8fee28f185e5edbdb9c7495ef119e9ff96a0921fc3ccecd0dd911'), 'tests/test_handoff_readiness.py': (12734, '4462ad1fa73c29a307271cfeb3422feddbdfc936e970b211d19523ab2dbf5060')}

IMPLEMENTATIONS = (
    "ml/backtesting/handoff_audit.py",
    "ml/backtesting/explore_handoff_audit.py",
    "tests/test_handoff_audit.py",
)
IDENTITIES = {
    ANCESTOR: ("consolidated_readiness_id", "20ab3623761e8d78de7daafa19b17d4bb492996bddffb4bf761a7c8536528556"),
    PARENT: ("engineering_inventory_id", "487fb6767675a737f6ce3ce77a99b7db8922877979737421da77be3fff52150b"),
    DOWNSTREAM: ("downstream_contract_id", "99ffb4d075c8a4d835dbd5e09b8e48cc2ac2626b91c79d7f0c2354c379c0231b"),
    HANDOFF: ("handoff_readiness_id", "c9e1742a82b546e6e79eb25a75d8a02e60c063ac4f2dba1797308254b8f0c554"),
    MANIFEST: ("model_id", "a2ee1a0e36ee9ac23d9fe6dc47555250f428c6a00e5c664ad41ac6271d7539e1"),
}
PROTECTED = {"disposition": "NO_TRADE", "economic_readiness": "NOT_ESTABLISHED",
             "eligible_candidates": 0, "production_authorization": False,
             "final_test_sealed": True, "phase_4_6": "DEFERRED_NO_ELIGIBLE_STRATEGY"}
ALLOW = ("read_only_monitoring_development", "read_only_prediction_development",
         "synthetic_testing", "approved_report_analysis")
DENY = ("active_strategy_selection", "model_driven_paper_trading", "live_trading",
        "exchange_order_submission", "final_test_access", "final_test_unseal",
        "production_authorization", "threshold_optimization", "model_fitting",
        "historical_strategy_reevaluation", "new_candidate_configuration")
PERMISSIONS = {**dict.fromkeys(ALLOW, "ALLOW_DEVELOPMENT_ONLY"), **dict.fromkeys(DENY, "DENY")}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def fingerprint(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()

def encode(value):
    return json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False).encode() + b"\n"

def checked_path(root, name):
    path = root / name
    require(path.resolve() == path and not path.is_symlink(), "Redirected path: " + name)
    return path

def read_sources(root):
    result = {}
    for name in (*PINS, *IMPLEMENTATIONS):
        path = checked_path(root, name)
        require(path.is_file(), "Missing evidence: " + name)
        raw = path.read_bytes()
        if name in PINS:
            size, sha = PINS[name]
            require(fingerprint(raw) == {"bytes": size, "sha256": sha},
                    "Approved fingerprint mismatch: " + name)
        result[name] = raw
    return result

def verify_identity(obj, key, expected):
    body = dict(obj)
    actual = body.pop(key, None)
    require(obj.get("status") == "PASSED" and actual == expected == identity(body),
            "Approved identity mismatch: " + key)

def build_report(raw):
    for name, (size, sha) in PINS.items():
        require(fingerprint(raw[name]) == {"bytes": size, "sha256": sha},
                "Approved fingerprint mismatch: " + name)
    docs = {name: json.loads(raw[name]) for name in IDENTITIES}
    for name, (key, expected) in IDENTITIES.items():
        verify_identity(docs[name], key, expected)
    old, a, b, c, m = (docs[n] for n in (ANCESTOR, PARENT, DOWNSTREAM, HANDOFF, MANIFEST))
    for child, parent in ((a, ANCESTOR), (b, PARENT), (c, DOWNSTREAM)):
        ctx = child["source_context"]
        require(ctx["parent_report"] == parent and ctx["parent_fingerprint"] == fingerprint(raw[parent])
                and child["source_context_id"] == identity(ctx), "Parent linkage mismatch")
    bc, cc = b["integration_contract"], c["handoff_contract"]
    require(b["integration_contract_id"] == identity(bc)
            and c["handoff_contract_id"] == identity(cc)
            and cc["parent_contract_id"] == b["integration_contract_id"], "Contract linkage mismatch")
    require(bc["protected"] == cc["protected"] == PROTECTED
            and {k: a[k] for k in PROTECTED} == PROTECTED, "Protected decision changed")
    require(old["readiness_contract"]["permissions"] == a["permissions"] == bc["permissions"]
            == cc["permissions"] == PERMISSIONS, "Permissions changed")
    require(old["policy"] == a["policy"] == b["policy"] == c["policy"], "Policy changed")
    inf = bc["inference"]
    require(inf["market"]["exchange"] == "Binance" and inf["market"]["symbol"] == "BTCUSDT"
            and inf["market"]["market_type"] == "spot" and inf["cross_exchange_model_use"] == "DENY"
            and inf["model_id"] == m["model_id"] and inf["model_fingerprint"] == fingerprint(raw[MODEL])
            and len(inf["feature_columns"]) == 28, "Model compatibility changed")
    require(cc["scope"] == "FICTIONAL_ONLY" and cc["official_live_prediction"] is False
            and cc["operational_limits"] == {"freshness_ms": None, "clock_skew_ms": None}
            and cc["live_services_verified"] is False, "Scope changed")
    rows = c["cases"]
    states = [row["result"]["delivery"]["state"] for row in rows]
    require(len(rows) == 60 and len(set(row["name"] for row in rows)) == 60
            and states.count("AVAILABLE") == 8 and states.count("UNAVAILABLE") == 52
            and c["inventory"] == {"cases": 60, "available": 8, "unavailable": 52}, "Scenario inventory changed")
    for row in rows:
        result = row["result"]
        d = result["delivery"]
        require(result["scope"] == "FICTIONAL_ONLY" and result["official_live_prediction"] is False
                and d["state"] == row["expected_state"] and d["recommendation"] == "NO_TRADE"
                and d["production_authorization"] is False, "Scenario boundary changed")
    context = {"approved_fingerprints": {n: fingerprint(raw[n]) for n in PINS},
               "implementation_fingerprints": {n: fingerprint(raw[n]) for n in IMPLEMENTATIONS},
               "approved_identities": {key: expected for key, expected in IDENTITIES.values()},
               "handoff_contract_id": c["handoff_contract_id"],
               "handoff_source_context_id": c["source_context_id"]}
    contract = {"scope": "APPROVED_ARTIFACT_AUDIT_ONLY", "protected": PROTECTED,
                "permissions": PERMISSIONS, "model_market": inf["market"],
                "cross_exchange_model_use": "DENY", "fictional_inventory": c["inventory"],
                "operational_limits": cc["operational_limits"], "official_live_prediction": False,
                "closure": "ENGINEERING_ONLY_PENDING_LOCAL_APPROVAL",
                "live_integration_verified": False, "git_commit_or_push_authorized": False}
    report = {"version": VERSION, "status": "PASSED", "source_context": context,
              "source_context_id": identity(context), "audit_contract": contract,
              "audit_contract_id": identity(contract), "policy": c["policy"],
              "verification": {"approved_pinned_artifacts": len(PINS),
                               "recorded_fictional_outcomes": 60,
                               "runtime_replay_performed_by_audit": False,
                               "full_regression_executed_by_audit": False,
                               "git_state_verified_by_audit": False,
                               "new_authorization_granted": False}}
    report["handoff_audit_id"] = identity(report)
    return report

def run_audit(*, verify_only=False, backend=BACKEND):
    root = Path(backend).resolve()
    target = checked_path(root, REPORT)
    require(not verify_only or target.is_file(), "Audit report missing")
    raw = read_sources(root)
    report = build_report(raw)
    encoded = encode(report)
    require(read_sources(root) == raw, "Evidence changed during audit")
    checked_path(root, REPORT)
    if target.exists():
        require(target.is_file() and target.read_bytes() == encoded,
                "Existing audit differs; refusing overwrite")
        return ("VERIFIED" if verify_only else "REUSED"), report
    require(not verify_only, "Audit report missing")
    target.parent.mkdir(parents=True, exist_ok=True)
    checked_path(root, REPORT)
    # Exclusive publication: never replace an existing report.
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".audit-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        require(read_sources(root) == raw, "Evidence changed before publication")
        os.link(tmp, target)
    finally:
        os.unlink(tmp)
    return "CREATED", report
