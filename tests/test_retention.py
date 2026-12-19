"""Retention of the saved copies: the best and the newest stay, the rest gives its space back."""

import tempfile
import unittest
from pathlib import Path

try:                                                          # fcntl: the worker runs on a POSIX system
    from acan.lm.retention import prune
except ImportError:
    prune = None


def copy(root, name, payload=b'x' * 16):
    folder = Path(root) / name
    folder.mkdir(parents=True)
    (folder / 'manifest.json').write_text('{}')
    (folder / 'state.json').write_text('{}')
    (folder / 'model.pkl').write_bytes(payload)
    return folder


@unittest.skipUnless(prune is not None, 'Dependent on POSIX file locking')
class PruneTest(unittest.TestCase):
    def test_keeps_the_best_and_the_newest_and_gives_the_old_copies_back(self):
        with tempfile.TemporaryDirectory() as root:
            for step in (10, 20, 30, 40):
                copy(root, f'step-{step:012d}-x')
            copy(root, 'milestone-step-000000000100-y')
            copy(root, 'best-abc')
            result = prune(root, keep=1)
            self.assertEqual([path.name for path in Path(root).glob('step-*')], ['step-000000000040-x'])
            self.assertEqual(list(Path(root).glob('milestone-*')), [])
            self.assertEqual([path.name for path in Path(root).glob('best-*')], ['best-abc'])
            self.assertEqual(len(result['removed']), 4)
            self.assertGreater(result['bytes'], 0)

    def test_milestones_stay_when_asked_and_the_copy_in_use_never_goes(self):
        with tempfile.TemporaryDirectory() as root:
            for step in (10, 20):
                copy(root, f'step-{step:012d}-x')
            copy(root, 'milestone-step-000000000100-y')
            result = prune(root, keep=1, milestones=True, current='step-000000000010-x')
            self.assertEqual(sorted(path.name for path in Path(root).glob('step-*')),
                             ['step-000000000010-x', 'step-000000000020-x'])
            self.assertEqual(len(list(Path(root).glob('milestone-*'))), 1)
            self.assertEqual(result['removed'], [])

    def test_an_empty_project_is_left_alone(self):
        with tempfile.TemporaryDirectory() as root:
            result = prune(root, keep=1)
            self.assertEqual(result, dict(removed=[], bytes=0))


if __name__ == '__main__':
    unittest.main()
