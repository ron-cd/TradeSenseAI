import json
from copy import deepcopy

import pytest

from ml.backtesting import engineering_inventory as inv
from ml.backtesting import consolidated_readiness as parent
from ml.backtesting import synthetic_readiness as p


def encode(report):
    return json.dumps(
        report,
        indent=2,
        ensure_ascii=True,
        allow_nan=False
    ).encode() + b'\n'


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    # Fictional evidence: test the inventory without
    # production artifacts.

    report = {
        'status': 'PASSED',

        'readiness_contract': parent.contract(),

        'source_context': {
            'fixture': True
        },

        'policy': parent.policy(),

        'assessment': {
            'disposition': 'NO_TRADE',
            'eligible_candidates': 0,
            'eligible_ranked': [],
            'final_strategy_selected': False,
            'production_authorization': False,
            'final_test_access': False,

            'phase_4_6': 'DEFERRED_NO_ELIGIBLE_STRATEGY',
            'economic_readiness': 'NOT_ESTABLISHED',

            'engineering': {
                'risk_controls': 'VERIFIED_SYNTHETIC_ONLY'
            },

            'historical_inventory': {
                'runs': 1
            },

            'limitations': [
                'Fictional test evidence'
            ],
        },
    }

    report['readiness_contract_id'] = p.identity(
        report['readiness_contract']
    )

    report['source_context_id'] = p.identity(
        report['source_context']
    )

    report['consolidated_readiness_id'] = p.identity(report)

    raw = encode(report)

    for name, value in (
        ('PARENT_ID', report['consolidated_readiness_id']),
        ('CONTRACT_ID', report['readiness_contract_id']),
        ('CONTEXT_ID', report['source_context_id']),
        ('PARENT_FP', p.fingerprint(raw)),
    ):
        monkeypatch.setattr(inv, name, value)

    for name in inv.IMPLEMENTATIONS:
        path = tmp_path / name

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        path.write_bytes(b'# fictional implementation\n')

    path = tmp_path / parent.REPORT

    path.parent.mkdir(parents=True)

    path.write_bytes(raw)

    def verify(*, verify_only, backend):
        assert verify_only is True
        assert backend == tmp_path

        return 'VERIFIED', deepcopy(report)

    monkeypatch.setattr(
        parent,
        'run_readiness',
        verify
    )

    return tmp_path, report


def test_lifecycle(workspace):
    root, approved = workspace

    status, report = inv.run_inventory(backend=root)

    assert status == 'CREATED'

    assert report['inventory'] == (
        approved['assessment']['engineering']
    )

    assert report['permissions'] == (
        approved['readiness_contract']['permissions']
    )

    assert report['production_authorization'] is False
    assert report['final_test_sealed'] is True

    body = dict(report)

    assert body.pop('engineering_inventory_id') == p.identity(body)

    target = root / inv.REPORT
    original = target.read_bytes()

    assert inv.run_inventory(
        backend=root
    ) == ('REUSED', report)

    assert inv.run_inventory(
        backend=root,
        verify_only=True
    ) == ('VERIFIED', report)

    assert target.read_bytes() == original


def test_verify_missing(workspace):
    root, _ = workspace

    with pytest.raises(ValueError, match='missing'):
        inv.run_inventory(
            backend=root,
            verify_only=True
        )

    assert not (root / inv.REPORT).exists()


def test_parent_tampered(workspace):
    root, _ = workspace

    path = root / parent.REPORT

    path.write_bytes(path.read_bytes() + b' ')

    with pytest.raises(ValueError, match='bytes changed'):
        inv.run_inventory(backend=root)

    assert not (root / inv.REPORT).exists()


@pytest.mark.parametrize(
    'status',
    ['CREATED', 'REUSED', 'FAILED']
)
def test_parent_not_verified(workspace, monkeypatch, status):
    root, report = workspace

    monkeypatch.setattr(
        parent,
        'run_readiness',
        lambda **kw: (status, report)
    )

    with pytest.raises(
        ValueError,
        match='full verification mismatch'
    ):
        inv.run_inventory(backend=root)

    assert not (root / inv.REPORT).exists()


def test_parent_report_mismatch(workspace, monkeypatch):
    root, report = workspace

    bad = deepcopy(report)

    bad['assessment']['production_authorization'] = True

    monkeypatch.setattr(
        parent,
        'run_readiness',
        lambda **kw: ('VERIFIED', bad)
    )

    with pytest.raises(
        ValueError,
        match='full verification mismatch'
    ):
        inv.run_inventory(backend=root)


def test_parent_verification_error(workspace, monkeypatch):
    root, _ = workspace

    def fail(**kw):
        raise ValueError('Parent evidence missing')

    monkeypatch.setattr(
        parent,
        'run_readiness',
        fail
    )

    with pytest.raises(
        ValueError,
        match='Parent evidence missing'
    ):
        inv.run_inventory(backend=root)

    assert not (root / inv.REPORT).exists()


def test_source_changed_during_verification(
    workspace,
    monkeypatch
):
    root, report = workspace

    def changed(**kw):
        (root / inv.IMPLEMENTATIONS[0]).write_bytes(b'changed')

        return 'VERIFIED', report

    monkeypatch.setattr(
        parent,
        'run_readiness',
        changed
    )

    with pytest.raises(
        ValueError,
        match='sources changed'
    ):
        inv.run_inventory(backend=root)

    assert not (root / inv.REPORT).exists()


def test_inventory_tampered(workspace):
    root, _ = workspace

    inv.run_inventory(backend=root)

    target = root / inv.REPORT

    target.write_bytes(b'changed')

    for verify_only in (False, True):
        with pytest.raises(
            ValueError,
            match='refusing overwrite'
        ):
            inv.run_inventory(
                backend=root,
                verify_only=verify_only
            )

        assert target.read_bytes() == b'changed'


def test_implementation_changed_after_publication(workspace):
    root, _ = workspace

    inv.run_inventory(backend=root)

    target = root / inv.REPORT
    original = target.read_bytes()

    (root / inv.IMPLEMENTATIONS[1]).write_bytes(b'changed')

    with pytest.raises(
        ValueError,
        match='refusing overwrite'
    ):
        inv.run_inventory(
            backend=root,
            verify_only=True
        )

    assert target.read_bytes() == original
