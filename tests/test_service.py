"""Offline gates of the service: safe persistence, isolation of the workspaces, public texts and projects."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

LM = all(importlib.util.find_spec(name) for name in ('torch','transformers','safetensors'))


class TestDurableStore(unittest.TestCase):
    def test_corpus_streaming_ownership_and_restart(self):
        from acan.lm.store import Store, owner_key
        with tempfile.TemporaryDirectory() as root:
            store = Store(root)
            owner, other = owner_key('a'*64), owner_key('b'*64)
            corpus = store.create_corpus(owner, 'notes.txt', 6)
            store.append_corpus(corpus['id'], owner, 0, b'hello ')
            with self.assertRaises(KeyError):
                store.corpus(corpus['id'], other)
            ready = store.finish_corpus(corpus['id'], owner)
            job = store.create_job(owner, dict(corpus_id=corpus['id']))
            store.update(job['id'], status='running', checkpoint='immutable-snapshot')
            restarted = Store(root)
            self.assertEqual(restarted.job(job['id'], owner)['checkpoint'], 'immutable-snapshot')
            restarted.reconcile()
            self.assertEqual(restarted.job(job['id'], owner)['status'], 'interrupted')
            with self.assertRaises(KeyError):
                restarted.job(job['id'], other)
            self.assertEqual(len(ready['sha256']), 64)
            from acan.lm.checkpoints import for_resume
            empty=Path(root)/'empty-checkpoints';empty.mkdir()
            self.assertIsNone(for_resume(empty,'fixture'))
            with self.assertRaises(ValueError):
                for_resume(empty,'fixture',saved_name='missing-learned-checkpoint')
            with self.assertRaises(ValueError):
                for_resume(empty,'fixture',completed_steps=1)




@unittest.skipUnless(LM and importlib.util.find_spec('flask'), 'Requires LM service dependencies')
class TestLMService(unittest.TestCase):
    def test_api_restart_preserves_live_lease_and_pause_then_marks_dead_worker(self):
        import fcntl
        from acan.lm.service import create_app
        from acan.lm.store import Store, owner_key
        token='internal-test-token-'+'x'*32
        headers={'Authorization':'Bearer '+token,'X-ACAN-Workspace':'a'*64}
        with tempfile.TemporaryDirectory() as root:
            store=Store(root);owner=owner_key('a'*64)
            corpus=store.create_corpus(owner,'sample.txt',1)
            store.append_corpus(corpus['id'],owner,0,b'x');store.finish_corpus(corpus['id'],owner)
            job=store.create_job(owner,dict(corpus_id=corpus['id']))
            store.update(job['id'],status='running',checkpoint='last-good')
            lease=store.resource();fcntl.flock(lease,fcntl.LOCK_EX)
            try:
                client=create_app(root,token).test_client()
                self.assertEqual(client.get('/state',headers=headers).get_json()['jobs'][0]['status'],'running')
                self.assertEqual(client.post(f"/jobs/{job['id']}/pause",headers=headers).get_json()['status'],'pausing')
            finally:
                lease.close()
            restarted=create_app(root,token).test_client()
            restored=restarted.get('/state',headers=headers).get_json()['jobs'][0]
            self.assertEqual(restored['status'],'interrupted')
            self.assertEqual(restored['checkpoint'],'last-good')

    def test_api_isolation_no_implicit_training_and_persistent_restart(self):
        from unittest.mock import patch
        from acan.lm.service import create_app
        token='internal-test-token-'+'x'*32
        headers={'Authorization':'Bearer '+token,'X-ACAN-Workspace':'a'*64}
        with tempfile.TemporaryDirectory() as root:
            app=create_app(root,token); client=app.test_client()
            self.assertEqual(client.get('/state').status_code,401)
            corpus=client.post('/corpora',headers=headers,json=dict(name='sample.txt',size=6)).get_json()
            cid=corpus['id']
            self.assertEqual(client.post(f'/corpora/{cid}/chunks',headers=dict(headers,**{'X-Offset':'0'}),data=b'hello ').status_code,200)
            client.post(f'/corpora/{cid}/finish',headers=headers)
            other=dict(headers,**{'X-ACAN-Workspace':'b'*64})
            self.assertEqual(client.post('/jobs',headers=other,json=dict(corpus_id=cid)).status_code,404)
            with patch('acan.lm.service.launch') as launch:
                created=client.post('/jobs',headers=headers,json=dict(corpus_id=cid,total_steps=2)).get_json()
                launch.assert_not_called()
                self.assertEqual(client.post(f"/jobs/{created['id']}/start",headers=headers).status_code,200)
                launch.assert_called_once()
            # A requested max token count must override defaults, not raise a
            # duplicate-keyword error before the worker can be queued.
            store=app.store
            snapshot=store.directory('jobs',created['id'])/'checkpoints'/'step-000000000000-fixture'
            snapshot.mkdir(parents=True)
            (snapshot/'manifest.json').write_text(json.dumps(dict(step=0)))
            store.update(created['id'],status='paused')
            with patch('acan.lm.manager.launch') as generation_launch:
                response=client.post(f"/jobs/{created['id']}/generate",headers=headers,
                    json=dict(checkpoint=snapshot.name,prompt='The river',max_new_tokens=4))
                self.assertEqual(response.status_code,200,response.get_data(as_text=True))
                generation_launch.assert_called_once()
                generation_id=response.get_json()['id']
            self.assertEqual(client.get('/generations/'+generation_id,headers=other).status_code,404)
            self.assertEqual(client.get('/state',headers=other).get_json()['jobs'],[])
            fresh=create_app(root,token).test_client()
            self.assertEqual(fresh.get('/state',headers=headers).get_json()['jobs'][0]['id'],created['id'])


@unittest.skipUnless(LM and importlib.util.find_spec('flask'), 'Requires LM service dependencies')
class TestPublicExperiments(unittest.TestCase):
    def fixture(self):
        import hashlib
        raw = b'The river flows through the valley.\n'*100
        spec = dict(title='Fixture', language='en', url='https://example.invalid/text',
                    source='https://example.invalid', license='Test only', license_url='https://example.invalid/license',
                    bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), format='text',
                    note='Fixture only', prompt='The river')
        return raw, spec

    def test_explicit_download_start_reuse_provenance_and_isolation(self):
        from unittest.mock import patch
        from acan.lm import public_corpus as public
        from acan.lm.service import create_app
        raw, spec = self.fixture()
        token = 'internal-test-token-'+'x'*32
        headers = {'Authorization':'Bearer '+token, 'X-ACAN-Workspace':'a'*64}
        other = dict(headers, **{'X-ACAN-Workspace':'b'*64})
        with tempfile.TemporaryDirectory() as root, patch.dict(public.CATALOG, fixture=spec):
            app = create_app(root, token); client = app.test_client()
            with patch.object(public, 'download', return_value=raw) as download, patch.object(public, 'launch') as launch:
                self.assertEqual(client.get('/public-corpora', headers=headers).status_code, 200)
                client.get('/state', headers=headers)
                download.assert_not_called(); launch.assert_not_called()
                result = client.post('/public-experiments', headers=headers, json=dict(dataset='fixture', preset='check'))
                self.assertEqual(result.status_code, 200, result.get_data(as_text=True))
                data = result.get_json(); job = data['job']
                self.assertEqual((job['config']['architecture'], job['config']['routing_profile']), ('tabular-next', 'concept-pairs-v1'))
                self.assertEqual(job['config']['concept_piece'], 50_000)
                download.assert_called_once(); launch.assert_called_once()
                self.assertEqual(client.get('/state', headers=other).get_json()['corpora'], [])
                self.assertEqual(client.post('/jobs/'+job['id']+'/pause', headers=other).status_code, 404)
                second = client.post('/public-experiments', headers=headers, json=dict(dataset='fixture', preset='practice')).get_json()
                self.assertEqual(second['corpus']['id'], data['corpus']['id'])
                self.assertEqual(second['job']['config']['concept_piece'], 10_000)
                self.assertEqual(download.call_count, 1)
                self.assertEqual(data['source']['source_sha256'], spec['sha256'])
                metadata = app.store.directory('jobs', job['id'])/'public-source.json'
                self.assertTrue(metadata.exists())
                fresh = create_app(root, token).test_client()
                self.assertEqual(len(fresh.get('/state', headers=headers).get_json()['jobs']), 2)
                self.assertEqual(client.post('/jobs/'+job['id']+'/dense-control', headers=headers).status_code, 404)   # no networks to compare with

    def test_bad_hash_unknown_source_and_busy_worker_cannot_start(self):
        import fcntl
        from unittest.mock import patch
        from acan.lm import public_corpus as public
        from acan.lm.service import create_app
        raw, spec = self.fixture()
        headers = {'Authorization':'Bearer '+'x'*40, 'X-ACAN-Workspace':'a'*64}
        with tempfile.TemporaryDirectory() as root, patch.dict(public.CATALOG, fixture=spec):
            app = create_app(root, 'x'*40); client = app.test_client()
            with patch.object(public, 'download', return_value=raw+b'corrupt') as download, patch.object(public, 'launch') as launch:
                result = client.post('/public-experiments', headers=headers, json=dict(dataset='fixture', preset='check'))
                self.assertEqual(result.status_code, 400)
                self.assertIn('checksum', result.get_json()['error'])
                self.assertEqual(client.get('/state', headers=headers).get_json()['jobs'], [])
                for dataset in ('https://example.invalid/custom', [], None):
                    self.assertEqual(client.post('/public-experiments', headers=headers,
                        json=dict(dataset=dataset, preset='check')).status_code, 400)
                lease = app.store.resource(); fcntl.flock(lease, fcntl.LOCK_EX)
                try:
                    self.assertEqual(client.post('/public-experiments', headers=headers,
                        json=dict(dataset='fixture', preset='check')).status_code, 400)
                    self.assertEqual(download.call_count, 1)
                finally:
                    lease.close()
                launch.assert_not_called()

    def test_worker_race_keeps_a_resumable_project(self):
        from unittest.mock import patch
        from acan.lm import public_corpus as public
        from acan.lm.store import Store, owner_key
        raw, spec = self.fixture()
        with tempfile.TemporaryDirectory() as root, patch.dict(public.CATALOG, fixture=spec), \
                patch.object(public, 'download', return_value=raw), \
                patch.object(public, 'launch', side_effect=ValueError('Worker occupato')):
            store = Store(root)
            result = public.experiment(store, owner_key('a'*64), 'fixture', 'check')
            self.assertEqual(result['job']['status'], 'created')
            self.assertIn('Training non avviato', result['message'])
            self.assertEqual(result['corpus']['status'], 'ready')


if __name__=='__main__':
    unittest.main()


@unittest.skipUnless(LM and importlib.util.find_spec('flask'), 'Requires LM service dependencies')
class TestProjectManagementAndSeries(unittest.TestCase):
    """Rename, delete, verifications of a project, and series run one after the other."""

    def setUp(self):
        import hashlib
        from unittest.mock import patch
        from acan.lm import public_corpus as public
        from acan.lm.service import create_app
        raw = b'The river flows through the valley.\n'*100
        spec = dict(title='Fixture', language='en', url='https://example.invalid/text', source='https://example.invalid',
                    license='Test only', license_url='https://example.invalid/license', bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(), format='text', note='Fixture only', prompt='The river')
        self.root = tempfile.TemporaryDirectory()
        self.headers = {'Authorization': 'Bearer '+'x'*40, 'X-ACAN-Workspace': 'a'*64}
        self.patches = [patch.dict(public.CATALOG, fixture=spec), patch.object(public, 'download', return_value=raw),
                        patch.object(public, 'launch')]
        for item in self.patches:
            item.start()
        self.app = create_app(self.root.name, 'x'*40)
        self.client = self.app.test_client()
        self.job = self.client.post('/public-experiments', headers=self.headers, json=dict(dataset='fixture', preset='check')).get_json()['job']

    def tearDown(self):
        for item in self.patches:
            item.stop()
        self.root.cleanup()

    def test_public_text_is_imported_once_without_a_project(self):
        first = self.client.post('/public-corpora/fixture/import', headers=self.headers)
        self.assertEqual(first.status_code, 200, first.get_data(as_text=True))
        again = self.client.post('/public-corpora/fixture/import', headers=self.headers).get_json()
        self.assertEqual(first.get_json()['corpus']['id'], again['corpus']['id'])       # reused, not downloaded again
        self.assertEqual(len(self.client.get('/state', headers=self.headers).get_json()['jobs']), 1)   # no new project
        self.assertEqual(self.client.post('/public-corpora/unknown/import', headers=self.headers).status_code, 400)

    def test_the_summary_tells_that_the_model_is_the_tabular_one(self):
        from unittest.mock import patch
        from acan.lm.service import create_app
        token = 'internal-test-token-' + 'x'*32
        headers = {'Authorization': 'Bearer ' + token, 'X-ACAN-Workspace': 'a'*64}
        with tempfile.TemporaryDirectory() as root:
            app = create_app(root, token)
            client = app.test_client()
            corpus = client.post('/corpora', headers=headers, json=dict(name='sample.txt', size=6)).get_json()
            cid = corpus['id']
            client.post(f'/corpora/{cid}/chunks', headers=dict(headers, **{'X-Offset': '0'}), data=b'hello ')
            client.post(f'/corpora/{cid}/finish', headers=headers)
            with patch('acan.lm.service.launch'):
                created = client.post('/jobs', headers=headers, json=dict(corpus_id=cid, total_steps=2)).get_json()
            store = app.store
            progress = dict(store.job(created['id'])['progress'] or {})
            progress.update(tabular_next=True, structure=dict(phase='learn', done=10, piece=100, label='lettura'))
            store.update(created['id'], progress=progress, status='running')
            job = client.get('/state?summary=1', headers=headers).get_json()['jobs'][0]
            self.assertTrue(job['progress'].get('tabular_next'))
            if job['status'] in ('queued', 'preparing', 'running', 'pausing'):
                self.assertEqual(job['progress']['structure']['phase'], 'learn')
            detailed = client.get('/state', headers=headers).get_json()['jobs'][0]['progress']
            self.assertEqual(detailed['structure']['done'], 10)

    def test_rename_and_delete(self):
        other = {**self.headers, 'X-ACAN-Workspace': 'b'*64}
        renamed = self.client.post(f"/jobs/{self.job['id']}/rename", headers=self.headers, json=dict(name='Dante, prima prova'))
        self.assertEqual(renamed.get_json()['config']['name'], 'Dante, prima prova')
        self.assertEqual(self.client.post(f"/jobs/{self.job['id']}/rename", headers=self.headers, json=dict(name='')).status_code, 400)
        self.assertEqual(self.client.post(f"/jobs/{self.job['id']}/delete", headers=other).status_code, 404)
        self.app.store.update(self.job['id'], status='running')
        self.assertEqual(self.client.post(f"/jobs/{self.job['id']}/delete", headers=self.headers).status_code, 400)   # not while running
        self.app.store.update(self.job['id'], status='paused')
        folder = self.app.store.directory('jobs', self.job['id'])
        self.assertEqual(self.client.post(f"/jobs/{self.job['id']}/delete", headers=self.headers).status_code, 200)
        self.assertFalse(folder.exists())
        self.assertEqual(self.client.get('/state', headers=self.headers).get_json()['jobs'], [])

    def test_storage_and_cleaning_the_old_copies(self):
        other = {**self.headers, 'X-ACAN-Workspace': 'b'*64}
        store = self.app.store
        folder = store.directory('jobs', self.job['id'])
        for name in ('step-000000000010-x', 'step-000000000020-y', 'milestone-step-000000000100-z', 'best-abc'):
            path = folder / 'checkpoints' / name
            path.mkdir(parents=True, exist_ok=True)
            (path / 'manifest.json').write_text('{}')
            (path / 'state.json').write_text('{}')
            (path / 'model.pkl').write_bytes(b'x' * 64)
        store.update(self.job['id'], status='running', progress=dict(step=20, validation_nll=3.5))
        listing = self.client.get('/storage', headers=self.headers).get_json()
        self.assertGreater(listing['disk_total'], 0)
        self.assertGreaterEqual(listing['disk_free'], 0)
        entry = listing['jobs'][0]
        self.assertEqual(entry['id'], self.job['id'])
        self.assertGreaterEqual(entry['bytes'], 4 * 64)
        self.assertEqual(entry['checkpoints']['milestone']['count'], 1)
        self.assertEqual(self.client.get('/storage', headers=other).get_json()['jobs'], [])
        # a project at work is never pruned nor deleted in bulk
        self.assertEqual(self.client.post(f"/jobs/{self.job['id']}/prune", headers=self.headers).status_code, 400)
        bulk = self.client.post('/storage/prune', headers=self.headers, json=dict(job_ids=[self.job['id']])).get_json()
        self.assertEqual(bulk['pruned'], [])
        self.assertEqual(bulk['skipped'], [self.job['id']])
        # paused: the old copies and the milestones give their space back, the best and the last stay
        store.update(self.job['id'], status='paused')
        pruned = self.client.post(f"/jobs/{self.job['id']}/prune", headers=self.headers).get_json()
        self.assertGreater(pruned['bytes'], 0)
        self.assertEqual(sorted(path.name for path in (folder / 'checkpoints').iterdir()),
                         ['best-abc', 'step-000000000020-y'])
        # and a paused project goes whole; nobody else can delete it
        self.assertEqual(self.client.post('/storage/delete', headers=other, json=dict(job_ids=[self.job['id']])).status_code, 404)
        gone = self.client.post('/storage/delete', headers=self.headers, json=dict(job_ids=[self.job['id']])).get_json()
        self.assertEqual(gone['deleted'], [self.job['id']])
        self.assertGreater(gone['bytes'], 0)
        self.assertFalse(folder.exists())

    def test_verifications_of_a_project_are_listed(self):
        import json
        with self.app.store.db() as db:
            db.execute("INSERT INTO evaluations(id,job,owner,status,request,result) VALUES('e1',?,?,'completed','{}',?)",
                       (self.job['id'], self.job['owner'] if 'owner' in self.job else self.app.store.job(self.job['id'])['owner'],
                        json.dumps(dict(step=20, records=dict(selected_checkpoint=dict(quality=dict(nll=3.2)))))))
        listed = self.client.get(f"/jobs/{self.job['id']}/evaluations", headers=self.headers).get_json()
        self.assertEqual(listed[0]['records']['selected_checkpoint']['quality']['nll'], 3.2)


    def test_requests_accept_full_length_and_long_contexts(self):
        from unittest.mock import patch
        from acan.lm import manager
        job = self.app.store.job(self.job['id'])
        with patch.object(manager, 'snapshots', return_value=[dict(name='step-1')]), patch.object(manager, 'launch'):
            manager.request_generation(self.app.store, dict(job, status='paused'), job['owner'],
                                       dict(prompt='The river', checkpoint='step-1', full_length=True))
            with self.assertRaises(ValueError):
                manager.request_generation(self.app.store, dict(job, status='paused'), job['owner'],
                                           dict(prompt='The river', checkpoint='step-1', full_length='yes'))
            manager.request_evaluation(self.app.store, dict(job, status='paused'), job['owner'],
                                       dict(checkpoint='step-1', max_batches=1, context_lengths=[512, 2048, 4096]))
            with self.assertRaises(ValueError):
                manager.request_evaluation(self.app.store, dict(job, status='paused'), job['owner'],
                                           dict(checkpoint='step-1', context_lengths=[9000]))
