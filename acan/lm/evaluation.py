"""The final check of a checkpoint of the concept network: the error on the test documents, never used to learn or
to choose a checkpoint, and the speed of reading and writing."""
import json

from . import checkpoints
from .store import Store


class Cancelled(Exception):
    pass


def evaluate_checkpoint(root, identifier, stop_event=None):
    store = Store(root)
    with store.db() as db:
        row = dict(db.execute('SELECT * FROM evaluations WHERE id=?', (identifier,)).fetchone())
    options = json.loads(row['request'])
    job = store.job(row['job'], row['owner'])
    directory = store.directory('jobs', job['id'])

    def check():
        with store.db() as db:
            status = db.execute('SELECT status FROM evaluations WHERE id=?', (identifier,)).fetchone()[0]
        if status == 'cancelling' or (stop_event and stop_event.is_set()):
            raise Cancelled()
    try:
        check()
        snapshot = directory/'checkpoints'/options['checkpoint']
        checkpoints.verify(snapshot)
        from .concept_trainer import evaluate
        scores = evaluate(store, job, dict(test_batches=options['max_batches'], context_lengths=options['context_lengths'],
                                           new_tokens=options['new_tokens']), snapshot, check)
        performance = scores.pop('performance')
        result = dict(job=job['id'], checkpoint=options['checkpoint'], step=scores['step'], architecture='tabular-next', device='cpu',
                      records=dict(selected_checkpoint=dict(quality=scores, performance=performance)), comparison=[],
                      protocol=dict(test='deterministically spread sample of disjoint document test split, never used for checkpoint selection',
                                    max_batches=options['max_batches'], scope='Bounded diagnostic of the concept language model.'))
        with store.db() as db:
            db.execute("UPDATE evaluations SET status='completed',result=? WHERE id=?", (json.dumps(result, allow_nan=False), identifier))
    except Cancelled:
        with store.db() as db:
            db.execute("UPDATE evaluations SET status='cancelled',error=NULL WHERE id=?", (identifier,))
    except Exception as exc:
        with store.db() as db:
            db.execute("UPDATE evaluations SET status='failed',error=? WHERE id=?", (str(exc), identifier))
        raise
