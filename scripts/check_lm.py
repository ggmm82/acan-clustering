"""Mandatory offline gate of the generative model, the concept network: its tests run with PyTorch, none skipped.

It certifies the mechanics (torch and numpy read alike, token by token as in bulk, growth that reads as before,
checkpoints that resume, the queue, the service and its API), not the quality of a model learned on billions of
tokens.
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
SUITES = ('test_concept_net.py', 'test_unified_learning.py', 'test_concept_lm.py', 'test_long_training.py', 'test_service.py',
          'test_history_navigation.py', 'test_openai_api.py', 'test_dialogue_data.py')
# The checks without which the generative model is not verified (each must be present and pass).
REQUIRED_TESTS = {
    'test_numpy_reads_as_torch_and_the_cursor_as_the_whole_document',
    'test_saved_and_restored_network_reads_the_same_and_goes_on_learning',
    'test_more_concepts_or_one_more_layer_read_as_before_and_go_on_learning',
    'test_splits_past_32_concepts_keep_the_memory_and_read_exactly_as_before',
    'test_a_network_saved_without_contents_and_families_reads_as_it_did',
    'test_wider_more_groups_and_a_longer_window_read_as_before',
    'test_the_checkpoint_contract_is_the_one_of_every_saved_project',
    'test_interrupted_long_training_resumes_by_itself_but_not_forever',
}
MIN_TESTS = 60
# The tests the image of the worker cannot run, by the reason they give: a GPU (gpu_verified is false), the page and the
# official client (not installed in the worker: those tests run in the Python jobs, with PyTorch too) and a large disk.
NOT_IN_WORKER = ('requires a CUDA GPU', 'Requires the ui extra', 'The site is not installed', 'The official client is not installed',
                 'Requires 2 GB of free disk')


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
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))     # the cores of the CI runner: the tests compare with a tolerance
    suite = unittest.TestSuite()
    for pattern in SUITES:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern=pattern))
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
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(stream.getvalue())
    print(json.dumps({key: report[key] for key in ('status', 'profile', 'tests_run', 'skipped', 'skipped_tests', 'missing_controls', 'gpu_verified')}))
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
