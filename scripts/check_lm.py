"""Mandatory offline gate of the unified ACAN 15.0 generative tabular ConceptModel: none skipped.

Certifies the unified text-to-table codec, ConceptModel hierarchy growth (layers and concepts),
within-concept conditional operator, save/load parity, streaming cursor parity, checkpoint resume,
queue/archive/export, OpenAI-compatible API, and dialogue preparation inside the worker image.
"""
import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROFILE = 'acan-concept-network-v1'
PROTOCOL = 'controlled-v1'
SUITES = (
    'test_tabular_text.py',
    'test_unified_tabular_lm.py',
    'test_tabular_lm.py',
    'test_concept_lm.py',
    'test_long_training.py',
    'test_service.py',
    'test_history_navigation.py',
    'test_openai_api.py',
    'test_dialogue_data.py',
)
REQUIRED_TESTS = {
    'test_it_is_the_tabular_concept_model_with_no_second_engine',
    'test_a_distribution_is_a_probability_vector_and_the_cursor_agrees_with_logp',
    'test_conditional_operator_survives_save_and_load_with_exact_parity',
    'test_online_morphogenetic_growth_preserves_parents_and_fine_centered_cond',
    'test_mid_pass_checkpoint_rows_resumes_to_identical_model',
    'test_tabular_trainer_archive_round_trip_and_standalone_export',
    'test_the_checkpoint_contract_is_the_one_of_every_saved_project',
    'test_interrupted_long_training_resumes_by_itself_but_not_forever',
}
MIN_TESTS = 55
NOT_IN_WORKER = (
    'requires a CUDA GPU',
    'Requires the ui extra',
    'The site is not installed',
    'The official client is not installed',
    'Requires 2 GB of free disk',
)


def cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from cases(item)
        else:
            yield item.id().rsplit('.', 1)[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='reports/lm-audit.json')
    args = parser.parse_args()
    import torch, transformers
    from acan.lm.checkpoints import contract
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    suite = unittest.TestSuite()
    for pattern in SUITES:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern=pattern))
    present = set(cases(suite))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    elsewhere = [f'{test.id()}: {reason}' for test, reason in result.skipped if reason in NOT_IN_WORKER]
    skipped = [f'{test.id()}: {reason}' for test, reason in result.skipped if reason not in NOT_IN_WORKER]
    verified = result.wasSuccessful() and not skipped and REQUIRED_TESTS.issubset(present)
    passed = verified and result.testsRun >= MIN_TESTS
    report = dict(status='passed' if passed else 'failed', profile=PROFILE, contract=contract(),
                  controlled_protocol=PROTOCOL, controls_verified=verified, required_controls=sorted(REQUIRED_TESTS),
                  missing_controls=sorted(REQUIRED_TESTS - present), gpu_verified=False,
                  tests_run=result.testsRun, skipped=len(skipped), skipped_tests=skipped, not_run_in_worker=elsewhere,
                  torch=torch.__version__, transformers=transformers.__version__,
                  commit=os.environ.get('ACAN_SOURCE_COMMIT') or subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  run_id=int(os.environ.get('GITHUB_RUN_ID', 0)),
                  tree=os.environ.get('ACAN_SOURCE_TREE') or subprocess.check_output(['git', 'rev-parse', 'HEAD^{tree}'], text=True).strip(),
                  log=stream.getvalue())
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(stream.getvalue())
    print(json.dumps({key: report[key] for key in ('status', 'profile', 'tests_run', 'skipped', 'skipped_tests', 'missing_controls', 'gpu_verified')}))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
