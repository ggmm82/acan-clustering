"""Write from an immutable checkpoint of the concept network."""
import json

from . import checkpoints
from .store import Store


def generate(root, request_id):
    store = Store(root)
    with store.db() as db:
        row = dict(db.execute('SELECT * FROM generations WHERE id=?', (request_id,)).fetchone())
    request = json.loads(row['request'])
    job = store.job(row['job'], row['owner'])
    try:
        directory = store.directory('jobs', job['id']) / 'checkpoints' / request['checkpoint']
        checkpoints.verify(directory)
        from .concept_trainer import generate as concept_generate
        result = concept_generate(store, job, request, directory)
        with store.db() as db:
            db.execute("UPDATE generations SET status='completed',result=? WHERE id=?", (json.dumps(result), request_id))
    except Exception as exc:
        with store.db() as db:
            db.execute("UPDATE generations SET status='failed',error=? WHERE id=?", (str(exc), request_id))
        raise
