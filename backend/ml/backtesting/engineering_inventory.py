"""Phase 4.7A: immutable inventory of authenticated development evidence."""
from copy import deepcopy
import json
from pathlib import Path

from ml.backtesting import alignment_readiness as ar
from ml.backtesting import consolidated_readiness as parent
from ml.backtesting import development_readiness as dr
from ml.backtesting import synthetic_readiness as p

BACKEND = parent.BACKEND
VERSION = 'engineering-inventory-v1'
REPORT = f'reports/backtesting-v1/{VERSION}/engineering_inventory.json'

REFERENCE_COMMIT = 'b9e753fb05b9e493a10ee27838d5c879b2953a8d'

PARENT_ID = '20ab3623761e8d78de7daafa19b17d4bb492996bddffb4bf761a7c8536528556'
CONTRACT_ID = 'd08d3447896750d4c3ece4f3f55d8293337affc0b881df5d41def275764d8f3a'
CONTEXT_ID = 'de86b9f37a5cc44673de2a9c40a3d06aa2a7bef224a5210d29b39afde81cd8b0'

PARENT_FP = {
    'bytes': 36728,
    'sha256': '89978646730c975e41bd689e0c81b6d4b913090e9a3d973e0b4bad34d5e4bd9f',
}

IMPLEMENTATIONS = (
    'ml/backtesting/engineering_inventory.py',
    'ml/backtesting/explore_engineering_inventory.py',
)

require = p.require


def authenticate(raw):
    require(
        p.fingerprint(raw) == PARENT_FP,
        'Approved 4.5D bytes changed'
    )

    report = p.verified(
        raw,
        'consolidated_readiness_id',
        PARENT_ID
    )

    contract = report['readiness_contract']
    a = report['assessment']

    require(
        report['readiness_contract_id']
        == p.identity(contract)
        == CONTRACT_ID
        and contract == parent.contract(),
        'Approved contract changed'
    )

    require(
        report['source_context_id']
        == p.identity(report['source_context'])
        == CONTEXT_ID,
        'Approved source context changed'
    )

    require(
        a['disposition'] == 'NO_TRADE'
        and a['eligible_candidates'] == 0
        and a['eligible_ranked'] == []
        and a['final_strategy_selected'] is False
        and a['production_authorization'] is False
        and a['final_test_access'] is False
        and a['phase_4_6'] == 'DEFERRED_NO_ELIGIBLE_STRATEGY'
        and a['economic_readiness'] == 'NOT_ESTABLISHED'
        and contract['final_test_sealed'] is True,
        'Protected disposition changed'
    )

    require(
        report['policy'] == parent.policy(),
        'Approved policy changed'
    )

    return report


def implementation_fingerprints(root):
    return {
        name: p.fingerprint(
            ar.checked_path(root, name).read_bytes()
        )
        for name in IMPLEMENTATIONS
    }


def snapshot(root):
    path = ar.checked_path(root, parent.REPORT)
    raw = path.read_bytes()

    approved = authenticate(raw)
    fps = implementation_fingerprints(root)

    status, verified = parent.run_readiness(
        verify_only=True,
        backend=root
    )

    require(
        status == 'VERIFIED'
        and p.canonical(verified) == p.canonical(approved),
        'Parent full verification mismatch'
    )

    require(
        path.read_bytes() == raw
        and implementation_fingerprints(root) == fps,
        'Inventory sources changed during verification'
    )

    return {
        'reference_git_commit': REFERENCE_COMMIT,
        'parent_report': parent.REPORT,
        'parent_fingerprint': deepcopy(PARENT_FP),
        'consolidated_readiness_id': PARENT_ID,
        'readiness_contract_id': CONTRACT_ID,
        'parent_source_context_id': CONTEXT_ID,
        'implementation_fingerprints': fps,
    }, approved


def build_report(context, approved):
    a = approved['assessment']

    report = {
        'version': VERSION,
        'status': 'PASSED',

        'source_context': deepcopy(context),
        'source_context_id': p.identity(context),

        'inventory': deepcopy(a['engineering']),
        'historical_inventory': deepcopy(
            a['historical_inventory']
        ),

        'limitations': deepcopy(a['limitations']),

        'disposition': a['disposition'],
        'eligible_candidates': a['eligible_candidates'],
        'economic_readiness': a['economic_readiness'],
        'phase_4_6': a['phase_4_6'],

        'production_authorization': False,
        'final_test_sealed': True,

        'permissions': deepcopy(
            approved['readiness_contract']['permissions']
        ),

        'policy': deepcopy(approved['policy']),

        'scope': (
            'Evidence inventory only; '
            'no new authorization or readiness upgrades.'
        ),

        'verification': {
            'approved_parent_chain_verified': True,
            'git_commit_reverified': False,
            'regression_suite_reexecuted': False,
            'live_services_verified': False,
        },
    }

    report['engineering_inventory_id'] = p.identity(report)

    return report


def run_inventory(*, verify_only=False, backend=BACKEND):
    root = Path(backend).resolve()
    target = ar.checked_path(root, REPORT)

    require(
        not verify_only or target.is_file(),
        'Engineering inventory missing'
    )

    context, approved = snapshot(root)

    expected = build_report(context, approved)

    encoded = json.dumps(
        expected,
        indent=2,
        ensure_ascii=True,
        allow_nan=False
    ).encode() + b'\n'

    require(
        ar.checked_path(root, REPORT) == target,
        'Inventory target redirected'
    )

    if target.exists():
        require(
            target.read_bytes() == encoded,
            'Existing inventory differs; refusing overwrite'
        )

        return (
            'VERIFIED' if verify_only else 'REUSED'
        ), expected

    require(
        not verify_only,
        'Engineering inventory missing'
    )

    dr.atomic_publish(target, expected)

    return 'CREATED', expected
