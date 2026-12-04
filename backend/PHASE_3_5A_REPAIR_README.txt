TradeSense AI - Phase 3.5A repair (existing saved experiment)

Extract into E:\Code Projects\TradeSenseAI\backend, preserving file paths and
exact bytes. Close editors on these files before extraction; do not re-save
or autoformat fingerprinted source files. No data or model files are included.

The original explore_imbalance.py is corrected in place. The config and
experiment implementation are byte-identical to the uploaded archive. The
existing tests are included with one extra display regression test. The
archived original runner is evidence of the old source fingerprint.

Run in the approved activated environment, from backend:
  python repair_imbalance_report.py --check-only
  python -m ml.modeling.environment verify
  python -m pytest tests/test_imbalance_experiment.py -q
  python -m pytest tests -q
  python repair_imbalance_report.py
  python -m ml.modeling.explore_imbalance
  python -m ml.modeling.explore_imbalance --verify-only

Expected: 26 phase tests; 555 total if the earlier 529 tests are unchanged.
The repair stages copies of both existing models and a revised report, runs
live verification with fitting and targeted test-file access guards, archives
the old report, then atomically replaces only the report. Do not run concurrent
experiment or repair commands. The old comparison ID is preserved in the
archive; the new ID reflects the changed display runner only. All model bytes,
metrics, weights, prediction hashes and other source fingerprints are unchanged.
If any command fails, stop and share the full error. Do not delete models or
regenerate data. The earlier explore_imbalance_fixed.py is not needed.

Add these root .gitignore rules:
/backend/reports/modeling-v1/imbalance-v1/
/backend/reports/modeling-v1/.imbalance-stage-*/
/backend/reports/modeling-v1/.imbalance-repair/
/backend/reports/modeling-v1/.imbalance-repair-stage-*/

Local validation performed in a compatibility harness: 26 tests passed.
Offline checks against the uploaded artifacts and actual report display passed.
Staging, backup, replacement and failure preservation tested with a mocked live
verifier. Full native project/data integration requires your Windows environment.
