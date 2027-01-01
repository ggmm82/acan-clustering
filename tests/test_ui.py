"""Exercise Dash callback requests through Flask, without a running web server."""
import base64
import importlib.util
import unittest
import threading

import pandas as pd

from acan import AlgebraicClusterLearner


def find_tab(node):
    if isinstance(node, dict):
        props = node.get('props', {})
        if props.get('id') == 'tab-session':
            return props['data']
        return find_tab(props.get('children'))
    if isinstance(node, list):
        return next((token for child in node if (token := find_tab(child))), None)


@unittest.skipUnless(importlib.util.find_spec('dash'), 'Install the ui extra')
class TestUICallbacks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from acan.vis.render import app
        cls.app = app
        cls.model = AlgebraicClusterLearner.learn(pd.DataFrame({
            'x': [0., .1, .9, 1.] * 5, 'label': ['A', 'A', 'B', 'B'] * 5,
        }), labels=['label'], max_epochs=40, device='numpy').to_json()

    def setUp(self):
        self.client = self.app.server.test_client()
        response = self.client.get('/_dash-layout')
        self.assertEqual(response.status_code, 200)
        self.tab_id = find_tab(response.get_json())

    def invoke(self, output_prefix, inputs, states=(), changed=None):
        key = next(key for key, callback in self.app.callback_map.items()
                   if key.startswith(output_prefix) and
                   [(item['id'], item['property']) for item in callback['inputs']] ==
                   [(item[0], item[1]) for item in inputs])
        outputs = self.app.callback_map[key]['output']
        if isinstance(outputs, list):
            outputs = [dict(id=o.component_id, property=o.component_property) for o in outputs]
        else:
            outputs = dict(id=outputs.component_id, property=outputs.component_property)
        def fields(items):
            return [dict(id=i, property=p, value=v) for i, p, v in items]
        response = self.client.post('/_dash-update-component', json={
            'output': key, 'outputs': outputs, 'inputs': fields(inputs),
            'state': fields(states),
            'changedPropIds': [changed or f'{inputs[0][0]}.{inputs[0][1]}'],
        })
        self.assertEqual(response.status_code, 200, response.get_data(as_text=True))
        return response.get_json()['response']

    def test_training_waits_for_target_and_filter_synchronization(self):
        inputs=[('data-store','data',{'x':[0,1],'class':['a','b']}),('label-store','data',[]),
            ('dpdnLabel','value',['class']),('dpdnLabel','options',[dict(label='class',value='class')]),
            ('dpdnFilter','value',[]),('dpdnFilter','options',[dict(label='x',value='x')])]
        result=self.invoke('button-learn.disabled',inputs)
        self.assertTrue(result['button-learn']['disabled'])
        inputs[1]=('label-store','data',['class'])
        self.assertFalse(self.invoke('button-learn.disabled',inputs)['button-learn']['disabled'])
        # Explicitly clearing the target still permits unsupervised discovery.
        inputs[1]=('label-store','data',[]);inputs[2]=('dpdnLabel','value',[])
        inputs[-1]=('dpdnFilter','options',[dict(label=x,value=x) for x in ('x','class')])
        self.assertFalse(self.invoke('button-learn.disabled',inputs)['button-learn']['disabled'])

    def test_arff_upload_returns_json_strings_and_can_start_native_training(self):
        raw=b"""@relation fixture
@attribute feature { a , b }
@attribute flag { Y }
@attribute class { yes , no }
@data
a,Y,yes
b,?,no
a,Y,yes
b,?,no
a,Y,yes
b,?,no
a,Y,yes
b,?,no
a,Y,yes
b,?,no
"""
        result=self.invoke('..data-store.data',[('upload-data','contents','data:;base64,'+base64.b64encode(raw).decode())],
            [('upload-data','filename','fixture.ARFF'),('upload-data','last_modified',0),('label-store','data',[]),('tab-session','data','t'*32)])
        data=result['data-store']['data']
        self.assertEqual(data['feature'][0],'a')
        self.assertIsNone(data['flag'][1])
        from acan.vis.datasets import target_and_filters,split_for_training
        from acan.vis.training import train_native
        labels,filters=target_and_filters(pd.DataFrame(data))
        self.assertNotIn('flag',filters)
        train,_,_=split_for_training(data,labels,filters)
        graph=train_native(train,labels,dict(max_depth=1,max_epochs=25,min_samples_split=5,similarity_threshold=.92,lr=.08,tau=.2,alpha=.5,device='numpy',batch_size=300))
        self.assertIn(graph.rootId,graph.clusterModel)

    def test_generation_request_asks_for_the_full_length(self):
        from unittest.mock import patch
        with patch('acan.vis.generative.backend',return_value={'id':'request'}) as backend:
            result=self.invoke('..lm-generation-id.data',[('lm-generate','n_clicks',1)],
                [('lm-workspace','data','a'*64),('lm-job','value','b'*32),('lm-checkpoint','value','step-1'),
                 ('lm-prompt','value','The cat'),('lm-new-tokens','value',3),
                 ('lm-full-length','value',True),('lm-chat','value',False)])
            self.assertEqual(result['lm-generation-id']['data'],'request')
            self.assertNotIn('inspect_layers',backend.call_args.args[3])
            self.assertTrue(backend.call_args.args[3]['full_length'])            # writes up to the requested length

    def test_load_restores_labels_and_invalid_model_preserves_state(self):
        contents = 'data:application/json;base64,' + base64.b64encode(self.model.encode()).decode()
        result = self.invoke('..model-store.data', [('upload-model', 'contents', contents)],
                             [('upload-model', 'filename', 'model.json'),
                              ('tab-session', 'data', self.tab_id)])
        self.assertEqual(result['dpdnLabel']['value'], ['label'])
        result = self.invoke('..model-store.data', [('upload-model', 'contents', 'data:;base64,e30=')],
                             [('upload-model', 'filename', 'bad.json'),
                              ('tab-session', 'data', self.tab_id)])
        self.assertNotIn('model-store', result)
        self.assertIn('❌', result['learning-status']['children'])

    def test_inference_callback_and_stale_results_clear(self):
        inputs = [('inference-run', 'n_clicks', 1), ('model-store', 'data', self.model),
                  ('inference-input', 'data', 'x\n0.1\n0.9\n'),
                  ('inference-mode', 'value', 'predict')]
        result = self.invoke('..inference-result.data', inputs)
        self.assertFalse(result['inference-export']['disabled'])
        self.assertIn('label', result['inference-result']['data'])
        cleared = self.invoke('..inference-result.data', inputs, changed='model-store.data')
        self.assertIsNone(cleared['inference-result']['data'])
        self.assertTrue(cleared['inference-export']['disabled'])

    def test_upload_keeps_row_order_and_reports_suggested_target(self):
        frame = pd.DataFrame({'PassengerId': range(120), 'Survived': [0, 1]*60,
                              'measurement': [i/120 for i in range(120)]})
        contents = 'data:text/csv;base64,' + base64.b64encode(frame.to_csv(index=False).encode()).decode()
        result = self.invoke('..data-store.data', [('upload-data', 'contents', contents)],
                             [('upload-data', 'filename', 'sample.csv'),
                              ('upload-data', 'last_modified', 0), ('label-store', 'data', []), ('tab-session', 'data', 't'*32)])
        data = result['data-store']['data']
        self.assertEqual(data['PassengerId'], list(range(120)))
        result = self.invoke('..dpdnLabel.options', [('data-store', 'data', data)],
                             [('label-store', 'data', [])])
        self.assertEqual(result['dpdnLabel']['value'], ['Survived'])
        self.assertEqual(result['dpdnFilter']['value'], ['PassengerId'])

    def test_loaded_model_target_options_keep_uploaded_feature_filters(self):
        # Loading a JSON model restores only its target dropdown options.
        data = {'Name':['A','B'], 'Ticket':['X','Y'], 'Cabin':['C1','C2'],
                'PassengerId':[1,2], 'Age':[20,30], 'Survived':[0,1]}
        result = self.invoke('..label-store.data', [('dpdnLabel', 'value', ['Survived'])],
            [('dpdnLabel', 'options', [{'label':'Survived', 'value':'Survived'}]),
             ('data-store', 'data', data)])
        self.assertEqual({item['value'] for item in result['dpdnFilter']['options']},
                         {'Name','Ticket','Cabin','PassengerId','Age'})
        self.assertNotIn('value', result['dpdnFilter'])

    def test_upload_sends_filter_options_and_values_together(self):
        data = {'PassengerId':list(range(100)), 'Name':[f'person{i}' for i in range(100)],
                'Ticket':[f'ticket{i}' for i in range(100)], 'Age':list(range(100)),
                'Survived':[0,1]*50}
        result = self.invoke('..dpdnLabel.options', [('data-store', 'data', data)],
                             [('label-store', 'data', [])])
        options = {item['value'] for item in result['dpdnFilter']['options']}
        self.assertTrue(set(result['dpdnFilter']['value']).issubset(options))
        self.assertEqual(set(result['dpdnFilter']['value']), {'PassengerId','Name','Ticket'})
        self.assertNotIn('Survived', options)

    def test_restore_suggested_filters_after_clearing(self):
        data = {'PassengerId':list(range(100)), 'Name':[f'person{i}' for i in range(100)],
                'Ticket':[f'ticket{i}' for i in range(100)], 'Age':list(range(100)), 'Survived':[0,1]*50}
        result = self.invoke('dpdnFilter.value', [('btn-suggest-filter', 'n_clicks', 1)],
                             [('data-store', 'data', data), ('label-store', 'data', ['Survived'])])
        self.assertEqual(set(result['dpdnFilter']['value']), {'PassengerId','Name','Ticket'})

    def test_public_experiment_requires_explicit_click_and_passes_only_preset(self):
        from unittest.mock import patch
        with patch('acan.vis.generative.backend', return_value=dict(job={'id':'new-public-job'},
                message='Training avviato', prompt='Nel mezzo del cammin')) as backend:
            result = self.invoke('..lm-active-job.data', [('lm-public-start', 'n_clicks', 1)],
                [('lm-workspace', 'data', 'a'*64), ('lm-public-dataset', 'value', 'dante-it'),
                 ('lm-public-preset', 'value', 'check')])
        backend.assert_called_once_with('a'*64, '/public-experiments', 'POST', dict(dataset='dante-it', preset='check'), timeout=90)
        self.assertEqual(result['lm-active-job']['data'], 'new-public-job')
        self.assertEqual(result['lm-prompt']['value'], 'Nel mezzo del cammin')

    def test_live_validation_displays_only_measured_points(self):
        from acan.vis.generative import _trace_segments, inside_figure

        # Reproduce a sparse trace resumed at step 10 with no point between 5% and completion.
        trace = [[10.0, 6.0], [10.05, 6.01], [11.0, 5.985]]
        figure = inside_figure(trace)
        self.assertEqual(figure.data[0].mode, 'lines+markers')
        self.assertEqual(tuple(figure.layout.xaxis.range), (0, 100))
        self.assertAlmostEqual(figure.data[0].x[1], 5.0)
        self.assertEqual(figure.data[0].x[-1], 100.0)
        self.assertEqual(list(figure.data[0].y), [6.0, 6.01, 5.985])
        # Multi-step gaps insert a None break instead of bridging unmeasured steps.
        xs, ys = _trace_segments([[0.0, 10.3], [1.0, 6.1], [5.2, 5.4], [6.0, 5.3]])
        self.assertEqual(xs, [0.0, 1.0, None, 5.2, 6.0])
        self.assertEqual(ys, [10.3, 6.1, None, 5.4, 5.3])

        figure = inside_figure([[10.0, 6.0], [10.25, 5.92], [10.5, 5.86], [10.75, 5.81], [11.0, 5.78]])
        self.assertEqual(len(figure.data), 1)
        self.assertEqual(figure.data[0].name, 'Validazione lungo il pezzo')
        self.assertEqual(list(figure.data[0].x), [0.0, 25.0, 50.0, 75.0, 100.0])
        self.assertEqual(list(figure.data[0].y), [6.0, 5.92, 5.86, 5.81, 5.78])
        self.assertNotIn('gara', figure.layout.title.text.lower())

    def test_legacy_dict_trace_is_normalized_and_charted(self):
        from acan.vis.generative import _normalize_trace, inside_figure

        # Older tabular jobs stored {'tokens', 'nll'} dicts, which crashed the chart callbacks.
        job = dict(config=dict(architecture='tabular-next', tabular_step_rows=200_000), progress={})
        trace = [dict(tokens=0, nll=10.37), dict(tokens=200_000, nll=8.1),
                 dict(tokens=300_000, nll=8.0), dict(tokens=400_000, nll=7.9), [2.0, 7.9]]
        cleaned = _normalize_trace(trace, job=job)
        self.assertEqual(cleaned[:4], [[0.0, 10.37], [1.0, 8.1], [1.5, 8.0], [2.0, 7.9]])
        self.assertTrue(all(isinstance(p, list) and len(p) == 2 for p in cleaned))
        figure = inside_figure(trace, job=job)
        self.assertIsNotNone(figure)
        self.assertEqual(list(figure.data[0].y)[-1], 7.9)

    def test_lm_chart_explains_baseline_and_repeated_validation(self):
        job = dict(id='job', progress=dict(step=12, tokens_trained=12288, baseline_nll=4.683,
                   validation_nll=6.62, network_trace=[[11.05, 6.64], [12.0, 6.62]]),
                   history=[dict(step=12, training_nll=6.69, validation_nll=6.62)],
                   snapshots=[dict(step=7, name='saved'), dict(step=0, name='s0', best=True, validation_nll=4.683)],
                   status='running', config=dict(total_steps=1000, architecture='concepts'), checkpoint='saved', error=None)
        stale_view = {'job:overview:0': [-0.09, 1.8]}
        result = self.invoke('..lm-progress.children', [('lm-state', 'data', {'jobs':[job]}),
                             ('lm-job', 'value', 'job'),('lm-history-mode','value','overview'),
                             ('lm-history-start','value',0)], [('lm-checkpoint', 'value', None),('lm-workspace','data','a'*64),('lm-chart-view','data',stale_view)])
        figure = result['lm-loss']['figure']
        # Equal baseline and step-0 best snapshot must not draw two overlapping horizontal annotations.
        self.assertEqual(len(figure['layout']['shapes']), 1)
        self.assertEqual(figure['layout']['shapes'][0]['y0'], 4.683)
        # Stale initial rangeslider bounds must not lock autorange=False while the job is running past them.
        self.assertNotEqual(figure['layout']['xaxis'].get('autorange'), False)
        live = next(t for t in figure['data'] if t['name'] == 'Validazione mentre impara')
        self.assertEqual(live['mode'], 'lines+markers')
        text = str(result['lm-progress']['children'])
        self.assertIn('ancora peggiore', text)
        self.assertNotIn('uguale o migliore', text)
        self.assertIn('checkpoint passo 7', text)
        self.assertIn('token elaborati', text)

    def test_active_calibration_does_not_claim_a_validation_or_a_checkpoint(self):
        from acan.vis.generative import project_label
        job = dict(id='job', progress=dict(step=0, tokens_trained=1200, baseline_nll=10.37,
                   validation_nll=6.1, live_calibration_nll=6.1, trace_kind='calibration',
                   network_trace=[[0., 10.37], [1., 6.4], [2., 6.1]]),
                   history=[dict(step=0, validation_nll=10.37)], snapshots=[], status='running',
                   config=dict(total_steps=225, architecture='tabular-next'), checkpoint=None, error=None)
        result = self.invoke('..lm-progress.children', [('lm-state', 'data', {'jobs': [job]}),
                             ('lm-job', 'value', 'job'), ('lm-history-mode', 'value', 'overview'),
                             ('lm-history-start', 'value', 0)], [('lm-checkpoint', 'value', None),
                             ('lm-workspace', 'data', 'a'*64), ('lm-chart-view', 'data', {})])
        chart = {t['name']: t['y'] for t in result['lm-loss']['figure']['data']}
        self.assertEqual(chart['Calibrazione durante la crescita'], [6.4, 6.1])
        self.assertEqual(chart['Concetti · validazione'], [])
        self.assertIn('NLL · calibrazione', str(result['lm-progress']))
        self.assertNotIn('passo 0', project_label(job, [job]))
        self.assertIn('1,200 token letti', project_label(job, [job]))

    def test_project_names_stay_distinct(self):
        from acan.vis.generative import project_label, unique_name
        base = dict(corpus_id='dante', total_steps=1000, protocol='controlled-v1', architecture='concepts')
        concepts = dict(id='acan', status='paused', checkpoint='s', error=None, progress=dict(step=363),
                        config=dict(base, name='Modello a concetti'))
        twin = dict(concepts, id='twin')
        self.assertNotEqual(project_label(concepts, [concepts, twin]), project_label(twin, [concepts, twin]))
        self.assertTrue(unique_name('Modello a concetti', [concepts]).startswith('Modello a concetti · '))
        self.assertEqual(unique_name('Nuovo', [concepts]), 'Nuovo')

    def test_rename_and_delete_from_the_page(self):
        from unittest.mock import patch
        with patch('acan.vis.generative.backend', return_value={'config': {'name': 'Dante, prova'}}) as backend:
            result = self.invoke('..lm-manage-status.children', [('lm-rename', 'n_clicks', 1)],
                                 [('lm-rename-value', 'value', 'Dante, prova'), ('lm-workspace', 'data', 'a'*64), ('lm-job', 'value', 'job'),
                                  ('lm-refresh', 'n_clicks', 2)])
            backend.assert_called_once_with('a'*64, '/jobs/job/rename', 'POST', {'name': 'Dante, prova'})
        self.assertIn('Dante, prova', result['lm-manage-status']['children'])
        self.assertEqual(result['lm-refresh']['n_clicks'], 3)                    # the list is reloaded
        with patch('acan.vis.generative.backend', return_value={'deleted': 'job'}) as backend:
            result = self.invoke('..lm-manage-status.children', [('lm-delete-confirm', 'submit_n_clicks', 1)],
                                 [('lm-workspace', 'data', 'a'*64), ('lm-job', 'value', 'job'), ('lm-refresh', 'n_clicks', 0)])
            backend.assert_called_once_with('a'*64, '/jobs/job/delete', 'POST', {})
        self.assertIsNone(result['lm-job']['value'])

    def test_the_old_copies_are_freed_from_the_page(self):
        from unittest.mock import patch
        storage = dict(disk_free=2 * 1024**3, disk_total=10 * 1024**3, jobs_bytes=1024**3, corpora_bytes=1024**2,
                       jobs=[dict(id='job', name='Prova', status='paused', step=104, validation_nll=6.9377,
                                  bytes=900 * 1024**2, checkpoints=dict(milestone=dict(count=2, bytes=1),
                                                                        step=dict(count=3, bytes=1), best=dict(count=1, bytes=1))),
                             dict(id='live', name='In corso', status='running', step=3, validation_nll=7.5,
                                  bytes=1, checkpoints={})])
        with patch('acan.vis.generative.backend', return_value=storage) as backend:
            result = self.invoke('..lm-storage-summary.children...lm-clean-jobs.options', [('lm-state', 'data', None)],
                                 [('lm-workspace', 'data', 'a'*64)])
            backend.assert_called_once_with('a'*64, '/storage')
        self.assertIn('Spazio libero', str(result['lm-storage-summary']['children']))
        self.assertEqual([item['value'] for item in result['lm-clean-jobs']['options']], ['job'])
        self.assertIn('NLL 6.9377', result['lm-clean-jobs']['options'][0]['label'])
        with patch('acan.vis.generative.backend', return_value=dict(pruned=[dict(id='job', bytes=1)], skipped=[],
                                                                    bytes=512 * 1024**2)) as backend:
            result = self.invoke('..lm-clean-status.children...lm-clean-jobs.value...lm-clean-confirm.displayed',
                                 [('lm-clean-prune', 'n_clicks', 1), ('lm-clean-delete', 'n_clicks', 0),
                                  ('lm-clean-confirm', 'submit_n_clicks', 0)],
                                 [('lm-workspace', 'data', 'a'*64), ('lm-clean-jobs', 'value', ['job'])],
                                 changed='lm-clean-prune.n_clicks')
            backend.assert_called_once_with('a'*64, '/storage/prune', 'POST',
                                            dict(job_ids=['job'], keep=1, milestones=False), timeout=120)
        self.assertIn('Spazio restituito', result['lm-clean-status']['children'])
        self.assertFalse(result['lm-clean-confirm']['displayed'])
        with patch('acan.vis.generative.backend', return_value=dict(deleted=['job'], skipped=[], bytes=1)) as backend:
            result = self.invoke('..lm-clean-status.children...lm-clean-jobs.value...lm-clean-confirm.displayed',
                                 [('lm-clean-prune', 'n_clicks', 0), ('lm-clean-delete', 'n_clicks', 1),
                                  ('lm-clean-confirm', 'submit_n_clicks', 0)],
                                 [('lm-workspace', 'data', 'a'*64), ('lm-clean-jobs', 'value', ['job'])],
                                 changed='lm-clean-delete.n_clicks')
            backend.assert_not_called()                                # asks first: nothing is deleted at once
        self.assertTrue(result['lm-clean-confirm']['displayed'])
        with patch('acan.vis.generative.backend', return_value=dict(deleted=['job'], skipped=[], bytes=1024)) as backend:
            result = self.invoke('..lm-clean-status.children...lm-clean-jobs.value...lm-clean-confirm.displayed',
                                 [('lm-clean-prune', 'n_clicks', 0), ('lm-clean-delete', 'n_clicks', 0),
                                  ('lm-clean-confirm', 'submit_n_clicks', 1)],
                                 [('lm-workspace', 'data', 'a'*64), ('lm-clean-jobs', 'value', ['job'])],
                                 changed='lm-clean-confirm.submit_n_clicks')
            backend.assert_called_once_with('a'*64, '/storage/delete', 'POST', dict(job_ids=['job']), timeout=120)
        self.assertIn('Progetti eliminati: 1', result['lm-clean-status']['children'])
        self.assertFalse(result['lm-clean-confirm']['displayed'])

    def test_public_defaults_survive_worker_catalog_loading(self):
        result = self.invoke('..lm-public-dataset.options', [('lm-state', 'data', None),
                             ('lm-public-dataset', 'value', 'dante-it')])
        self.assertNotIn('lm-public-dataset', result)
        self.assertNotIn('lm-public-preset', result)
        self.assertTrue(result['lm-public-start']['disabled'])

    def test_switching_projects_fetches_only_the_matching_plot(self):
        from unittest.mock import patch
        first=dict(id='first',progress={},history=[dict(step=1,training_nll=9.)],snapshots=[],
                   config=dict(total_steps=1000),status='paused',checkpoint=None,error=None)
        second={**first,'id':'second','history':[]}
        view={**second,'history':[dict(step=1,training_nll=2.)],'history_view':'full_overview'}
        with patch('acan.vis.generative.backend',return_value=view) as backend:
            result=self.invoke('..lm-progress.children',[
                ('lm-state','data',dict(jobs=[first,second],detail_job='first')),
                ('lm-job','value','second'),('lm-history-mode','value','overview'),
                ('lm-history-start','value',0)],
                [('lm-checkpoint','value',None),('lm-workspace','data','a'*64),('lm-chart-view','data',None)])
            backend.assert_called_once_with('a'*64,'/jobs/second/view')
        self.assertEqual(result['lm-loss']['figure']['data'][0]['y'],[2.])

    def test_new_public_project_is_selected_over_previous_project(self):
        state = dict(jobs=[dict(id='old', config={'name':'Old'}, status='paused', progress={}),
                           dict(id='new', config={'name':'New'}, status='created', progress={})],
                     corpora=[], select_job='new')
        result = self.invoke('..lm-corpus.options', [('lm-state', 'data', state)],
            [('lm-active-job', 'data', 'new'), ('lm-upload-state', 'data', None),
             ('lm-corpus', 'value', None), ('lm-job', 'value', 'old')])
        self.assertEqual(result['lm-job']['value'], 'new')

    def test_web_dataset_diagnostics_shows_actual_received_filters_without_rows(self):
        data={'PassengerId':list(range(100)),'Name':[f'person{i}' for i in range(100)],
              'Age':list(range(100)),'Survived':[0,1]*50}
        result=self.invoke('..dataset-debug-view.children', [('data-store','data',data),
            ('label-store','data',['Survived']),('dpdnFilter','value',['PassengerId','Name']),
            ('dpdnCategory','value',[]),('target-task','value','auto')])
        report=result['dataset-debug-data']['data']
        self.assertEqual(report['received_filters'],['PassengerId','Name'])
        self.assertEqual(report['budget'],'ok')
        self.assertNotIn('person0',str(report))

    def test_completed_lm_disables_resume_and_allows_explicit_test_comparison(self):
        state={'jobs':[dict(id='job',status='completed',config={'protocol':'controlled-v1'},snapshots=[{'name':'saved'}])], 'busy':False}
        result=self.invoke('..lm-pause.disabled',[('lm-state','data',state),('lm-job','value','job')])
        self.assertTrue(result['lm-pause']['disabled']);self.assertTrue(result['lm-resume']['disabled'])
        self.assertFalse(result['lm-evaluate']['disabled'])

    def test_explicit_lm_evaluation_uses_selected_cpu_budget(self):
        from unittest.mock import patch
        with patch('acan.vis.generative.backend',return_value={'id':'evaluation'}) as backend:
            result=self.invoke('..lm-evaluation-id.data',[('lm-evaluate','n_clicks',1)],
                [('lm-workspace','data','a'*64),('lm-job','value','job'),('lm-checkpoint','value','best-saved'),('lm-eval-profile','value','long')])
        backend.assert_called_once_with('a'*64,'/jobs/job/evaluate','POST',
            dict(checkpoint='best-saved',max_batches=1,context_lengths=[128,1024],new_tokens=4))
        self.assertEqual(result['lm-evaluation-id']['data'],'evaluation')

    def test_manual_lm_creation_makes_the_tabular_model(self):
        from unittest.mock import patch
        states=[('lm-workspace','data','a'*64),('lm-job','value',None),('lm-corpus','value','corpus'),
            ('lm-name','value','experiment'),('lm-steps','value',20),('lm-length','value',64),('lm-save','value',5),
            ('lm-state','data',{'jobs':[]}),('lm-validation','value',32)]
        with patch('acan.vis.generative.backend',side_effect=[{'id':'new-job'},{}]) as backend:
            result=self.invoke('..lm-active-job.data',[('lm-start','n_clicks',1),('lm-pause','n_clicks',0),('lm-resume','n_clicks',0)],states)
        options=backend.call_args_list[0].args[3]
        self.assertEqual(options['protocol'],'controlled-v1')
        self.assertEqual((options['architecture'],options['routing_profile']),('tabular-next','concept-pairs-v1'))
        self.assertEqual((options['tabular_context'], options['tabular_start_dim'], options['tabular_feature_segments']), (1_048_576, 32, 32))
        self.assertEqual((options['sequence_length'],options['save_steps'],options['validation_batches']),(64,5,32))
        self.assertEqual(result['lm-active-job']['data'],'new-job')

    def test_sessions_receive_distinct_server_identifiers(self):
        other = self.app.server.test_client()
        other.get('/_dash-layout')
        with self.client.session_transaction() as first:
            first_id = first['acan_session']
        with other.session_transaction() as second:
            self.assertNotEqual(first_id, second['acan_session'])

    def test_model_change_never_starts_benchmark(self):
        from unittest.mock import patch
        from acan.vis.render import benchmark_jobs
        with patch.object(benchmark_jobs, 'start') as start:
            result = self.invoke('..benchmark-status.children', [
                ('benchmark-run', 'n_clicks', 0), ('benchmark-stop', 'n_clicks', 0),
                ('model-store', 'data', self.model)], [('tab-session', 'data', self.tab_id)],
                changed='model-store.data')
        start.assert_not_called()
        self.assertTrue(result['benchmark-monitor']['disabled'])
        self.assertIsNone(result['benchmark-report']['data'])

    def test_same_browser_tabs_do_not_share_training_or_stop(self):
        from acan.vis.render import training_jobs
        second_tab = find_tab(self.client.get('/_dash-layout').get_json())
        self.assertNotEqual(self.tab_id, second_tab)
        with self.client.session_transaction() as session:
            owner = session['acan_session']

        class Learner:
            iteration = 0
            def __init__(self):
                self.stop = threading.Event()
            def nLearn(self, **kwargs):
                self.stop.wait(5)
            def request_stop(self):
                self.stop.set()

        a, b = Learner(), Learner()
        first = training_jobs.start((owner, self.tab_id), a, {}, ['target_a'])
        second = training_jobs.start((owner, second_tab), b, {}, ['target_b'])
        try:
            self.invoke('..learning-monitor.disabled', [('btn-stop-learn', 'n_clicks', 1)],
                        [('tab-session', 'data', self.tab_id)])
            self.assertTrue(first['done'].wait(2))
            self.assertFalse(second['done'].is_set())
            self.assertFalse(b.stop.is_set())
            response = self.invoke('..model-store.data', [('learning-monitor', 'n_intervals', 1)],
                                   [('tab-session', 'data', second_tab)])
            self.assertNotIn('model-store', response)
            self.assertFalse(response['learning-monitor']['disabled'])
        finally:
            a.request_stop()
            b.request_stop()
            second['done'].wait(2)


class QueueRowTest(unittest.TestCase):
    """The row of the queue names the phase of the block fit while the job runs."""

    def job(self, phase, piece=5000):
        return dict(status="running", checkpoint=None,
                    progress=dict(tabular_next=True, step=0, tokens_trained=1000,
                                  structure=dict(phase=phase, done=1000, piece=piece)),
                    config=dict(total_steps=10, series=dict(order=0, label="prosa.txt", variant="queue")))

    def test_the_queue_row_names_every_phase_of_the_block_fit(self):
        from acan.vis.long_training import queue_table
        for phase, piece, expected in (("scale", 5000, "scala"), ("levels", 0, "strati del grafo"),
                                       ("learn", 5000, "lettura e statistiche"), ("head", 0, "conteggio della testa")):
            table = queue_table([self.job(phase, piece)])
            row = table.children[1].children[0]
            label = row.children[3].children[1].children
            self.assertIn(expected, label)

    def test_the_page_knows_the_tabular_model_from_its_structure_too(self):
        from acan.vis.long_training import concept_summary, queue_table
        job = self.job("learn", 5000)
        job["progress"].pop("tabular_next", None)          # a summary without the flag, as the worker sent it
        job["progress"]["structure"]["label"] = "lettura e statistiche"
        table = queue_table([job])
        row = table.children[1].children[0]
        label = row.children[3].children[1].children
        self.assertIn("lettura e statistiche", label)
        summary = concept_summary(job["progress"], job["config"], status="running")
        texts = []
        def walk(node):
            if isinstance(node, str):
                texts.append(node)
            elif isinstance(node, (list, tuple)):
                for item in node:
                    walk(item)
            elif hasattr(node, "children"):
                walk(node.children)
        walk(summary)
        self.assertIn("lettura e statistiche", " ".join(texts))

    def test_the_queue_row_shows_the_rows_when_the_total_is_not_known(self):
        from acan.vis.long_training import queue_table
        table = queue_table([self.job("head", 0)])
        row = table.children[1].children[0]
        label = row.children[3].children[1].children
        self.assertIn("conteggio della testa", label)
        self.assertIn("1,000 righe", label)
