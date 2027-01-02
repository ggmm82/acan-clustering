"""Long training: documents as text, permanent milestones, learning queue, restart after maintenance."""
import importlib.util
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

SERVICE = all(importlib.util.find_spec(name) for name in ('flask', 'torch', 'transformers'))
UI = importlib.util.find_spec('dash') is not None          # the page: not in the image of the worker


class DocumentsTest(unittest.TestCase):
    def convert(self, name, raw):
        from acan.lm.documents import convert
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'corpus'
            path.write_bytes(raw)
            count = convert(path, name)
            records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(count, len(records))
        return records

    def test_text_markdown_and_python(self):
        self.assertEqual(self.convert('note.md', '# Titolo\n\nUn paragrafo.'.encode())[0]['text'], '# Titolo\n\nUn paragrafo.')
        self.assertIn('def saluta', self.convert('codice.py', b'def saluta():\n    return "ciao"\n')[0]['text'])

    def test_docx_epub_and_zip(self):
        docx = io.BytesIO()
        with zipfile.ZipFile(docx, 'w') as archive:
            archive.writestr('word/document.xml', '<w:document><w:body><w:p><w:r><w:t>Primo</w:t></w:r><w:r><w:t xml:space="preserve"> paragrafo</w:t></w:r></w:p>'
                                                  '<w:p><w:r><w:t>Secondo &amp; ultimo</w:t></w:r></w:p></w:body></w:document>')
        self.assertEqual(self.convert('lettera.docx', docx.getvalue())[0]['text'], 'Primo paragrafo\n\nSecondo & ultimo')
        epub = io.BytesIO()
        with zipfile.ZipFile(epub, 'w') as archive:
            archive.writestr('META-INF/container.xml', '<container><rootfiles><rootfile full-path="OEBPS/book.opf"/></rootfiles></container>')
            archive.writestr('OEBPS/book.opf', '<package><manifest><item id="b" href="b.xhtml"/><item id="a" href="a.xhtml"/></manifest>'
                                               '<spine><itemref idref="a"/><itemref idref="b"/></spine></package>')
            archive.writestr('OEBPS/a.xhtml', '<html><head><style>x{}</style></head><body><h1>Capitolo uno</h1><p>Era una notte.</p></body></html>')
            archive.writestr('OEBPS/b.xhtml', '<html><body><p>Fine.</p></body></html>')
        text = self.convert('libro.epub', epub.getvalue())[0]['text']
        self.assertLess(text.index('Capitolo uno'), text.index('Fine.'))           # reading order from the spine
        self.assertNotIn('x{}', text)
        bundle = io.BytesIO()
        with zipfile.ZipFile(bundle, 'w') as archive:
            archive.writestr('a.txt', 'uno')
            archive.writestr('dir/b.md', 'due')
            archive.writestr('libro.epub', epub.getvalue())
            archive.writestr('immagine.png', b'\x89PNG')
            archive.writestr('__MACOSX/a.txt', 'spazzatura')
        sources = [record['source'] for record in self.convert('tutto.zip', bundle.getvalue())]
        self.assertEqual(sources, ['a.txt', 'dir/b.md', 'libro.epub'])

    @unittest.skipUnless(importlib.util.find_spec('pypdf'), 'Requires pypdf')
    def test_pdf_without_text_is_refused(self):
        from pypdf import PdfWriter
        stream = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(100, 100)
        writer.write(stream)
        with self.assertRaisesRegex(ValueError, 'Nessun testo'):
            self.convert('scansione.pdf', stream.getvalue())

    def test_long_text_is_cut_at_paragraphs(self):
        from acan.lm.documents import PIECE, pieces
        text = '\n\n'.join(['parola '*1000]*400)
        cut = list(pieces(text))
        self.assertTrue(all(len(piece) <= PIECE for piece in cut))
        self.assertEqual(' '.join(cut).split(), text.split())                    # nothing lost or repeated


class MilestoneTest(unittest.TestCase):
    def test_old_checkpoints_on_a_milestone_are_kept(self):
        from acan.lm.retention import retain_with_milestones as retain
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for step in (500, 1000, 1500, 2000, 2500, 3000):
                (root/f'step-{step:012d}-0-x').mkdir()
            retain(root, keep=3, milestone=1000)
            self.assertEqual(sorted(path.name for path in root.iterdir()),
                             ['milestone-000000001000-0-x', 'step-000000002000-0-x', 'step-000000002500-0-x', 'step-000000003000-0-x'])
            retain(root, keep=1)
            self.assertEqual(sorted(path.name for path in root.iterdir()), ['milestone-000000001000-0-x', 'step-000000003000-0-x'])


@unittest.skipUnless(SERVICE, 'Requires LM service dependencies')
class QueueTest(unittest.TestCase):
    def setUp(self):
        from acan.lm.service import create_app
        self.folder = tempfile.TemporaryDirectory()
        self.root = self.folder.name
        self.client = create_app(self.root, 'x'*40).test_client()
        self.headers = {'Authorization': 'Bearer '+'x'*40, 'X-ACAN-Workspace': 'd'*64}

    def tearDown(self):
        self.folder.cleanup()

    def corpus(self, name, content):
        created = self.client.post('/corpora', headers=self.headers, json=dict(name=name, size=len(content))).get_json()
        self.client.post(f"/corpora/{created['id']}/chunks", headers={**self.headers, 'X-Offset': '0'}, data=content)
        return self.client.post(f"/corpora/{created['id']}/finish", headers=self.headers).get_json()

    def test_documents_upload_becomes_jsonl(self):
        corpus = self.corpus('appunti.md', '# Appunti\n\nTesto.'.encode())
        self.assertEqual((corpus['status'], corpus['name']), ('ready', 'appunti.md.jsonl'))
        refused = self.client.post('/corpora', headers=self.headers, json=dict(name='programma.exe', size=10))
        self.assertEqual(refused.status_code, 400)


    def test_interrupted_long_training_resumes_by_itself_but_not_forever(self):
        from acan.lm.service import resume_after_restart
        from acan.lm.store import Store
        corpus = self.corpus('uno.txt', ('testo '*500).encode())
        store = Store(self.root)
        create = lambda **extra: self.client.post('/jobs', headers=self.headers, json=dict(
            corpus_id=corpus['id'], protocol='controlled-v1', device='cpu', sequence_length=64, **extra)).get_json()
        job = create(auto_resume=True)
        store.update(job['id'], status='interrupted', progress=dict(step=40))
        with mock.patch('acan.lm.manager.launch') as launch:
            for _ in range(5):
                resume_after_restart(store)
        self.assertEqual(launch.call_count, 3)                               # three tries at the same step, then it waits
        manual = create()
        store.update(manual['id'], status='interrupted', progress=dict(step=1))
        with mock.patch('acan.lm.manager.launch') as launch:
            resume_after_restart(store)
        self.assertEqual(launch.call_count, 0)


class ProbesTest(unittest.TestCase):
    def test_chat_prompt_and_answers_file(self):
        from acan.lm.probes import chat_prompt, read_answers
        self.assertEqual(chat_prompt(' Ciao '), '<|im_start|>user\nCiao<|im_end|>\n<|im_start|>assistant\n')
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(read_answers(folder), [])
            path = Path(folder)/'answers.jsonl'
            path.write_text('\n'.join(json.dumps(dict(step=step, answers=[])) for step in range(60))+'\n')
            self.assertEqual([item['step'] for item in read_answers(folder, limit=3)], [57, 58, 59])


if __name__ == '__main__':
    unittest.main()


@unittest.skipUnless(importlib.util.find_spec('dash_bootstrap_components'), 'Requires the ui extra')
class LongTrainingPageTest(unittest.TestCase):
    def job(self, order, status, step=0, checkpoint='step-1', **progress):
        return dict(id=f'j{order}', status=status, checkpoint=checkpoint if status != 'created' else None, error=None,
                    progress=dict(step=step, **progress),
                    config=dict(name='Modello a concetti · x', total_steps=1000, passes=1, sequence_length=64, architecture='concepts',
                                routing_profile='concept-pairs-v1', series=dict(id='q1', order=order, variant='queue', label=f't{order}.txt')))

    def test_queue_status_and_current_item(self):
        from acan.vis.long_training import current_item, queue_table, queues
        jobs = [self.job(1, 'running', 400, validation_nll=3.1, best_validation_nll=3.05), self.job(0, 'completed', 1000), self.job(2, 'created'),
                dict(id='other', status='paused', checkpoint=None, progress={}, config=dict(name='altro'))]
        found = queues(jobs)
        self.assertEqual([job['id'] for job in found['q1']], ['j0', 'j1', 'j2'])
        self.assertEqual(current_item(found['q1'])['id'], 'j1')
        page = str(queue_table(found['q1']))
        for text in ('appreso', 'sta imparando', 'in attesa', '40%', 'passo 400 di 1,000', '3.100 (migliore 3.050)'):
            self.assertIn(text, page)
        self.assertEqual(current_item([self.job(0, 'completed'), self.job(1, 'created')])['id'], 'j1')

    def test_sizes_and_answers(self):
        from acan.vis.long_training import answers_view, footprint_view
        progress = dict(step=200, tokens_trained=102400, tokens_per_second=24., validation_nll=3.2, best_validation_nll=3.1,
                        baseline_nll=3.6, process_peak_rss_kib=1_500_000, reading=dict(vocabulary=32000))
        item = dict(progress=progress, config=self.job(0, 'running')['config'], status='running', checkpoint_bytes=30*1024**2,
                    checkpoints=dict(step=dict(count=3, bytes=90*1024**2), milestone=dict(count=1, bytes=30*1024**2), best=dict(count=1, bytes=30*1024**2)),
                    token_bytes=4*1024**2, corpus_bytes=10*1024**2, disk_free=3*1024**3, disk_total=100*1024**3)
        page = str(footprint_view(item))
        for text in ('32,000 token', '200 di 1,000', '24 token al secondo', '3.200', '3 recenti, 1 permanenti, 1 migliore'):
            self.assertIn(text, page)
        self.assertIn('Ancora nessuna risposta', str(answers_view([])))
        entries = [dict(step=100, validation_nll=3.4, answers=[dict(question='Ciao!', answer='ciao ciao ciao')]),
                   dict(step=200, seconds=17.5, validation_nll=3.2, answers=[dict(question='Ciao!', answer='Ciao! Come posso aiutarti?')])]
        page = str(answers_view(entries))
        self.assertIn('ciao ciao ciao', page)
        self.assertIn('Come posso aiutarti?', page)
        self.assertIn('confronto con il passo 100', page)
        self.assertIn('17.5 secondi per generare le risposte', page)


class ContractTest(unittest.TestCase):
    """Saved projects must stay readable after an update."""

    def test_the_checkpoint_contract_is_the_one_of_every_saved_project(self):
        # Every checkpoint is verified against this value: changing it makes every saved project unreadable.
        # Update it only together with a migration.
        from acan.lm import checkpoints
        self.assertEqual(checkpoints.contract(), 'b43c8db4a1027a352ab8bf8a3b896116247b6a784e9989b18dfc7d00d17b2365')


@unittest.skipUnless(importlib.util.find_spec('PIL') and importlib.util.find_spec('numpy'), 'Requires Pillow')
class MediaTest(unittest.TestCase):
    """Pictures, sounds and animations as tokens, and back."""

    def picture(self=None, colour=(255, 0, 0), size=(64, 48), mode='PNG', **extra):
        from PIL import Image
        stream = io.BytesIO()
        Image.new('RGB', size, colour).save(stream, mode, **extra)
        return stream.getvalue()

    def test_image_round_trip(self):
        from PIL import Image
        from acan.lm.media import IMAGE_SIZE, encode, parts
        text = encode('foto.png', self.picture())
        self.assertEqual((text.count('<|row|>'), len(text.split('<|row|>')[3].split('|><|'))), (IMAGE_SIZE, IMAGE_SIZE))
        self.assertIn('<|p224|>', text)                                   # pure red: 3 bits red, nothing else
        kind, data = parts('Ecco: '+text+' fine')[1]
        self.assertEqual(kind, 'image')
        image = Image.open(io.BytesIO(data)).convert('RGB')
        self.assertEqual(image.getpixel((image.width//2, image.height//2)), (255, 0, 0))

    def test_sound_round_trip(self):
        import numpy as np
        import wave
        from acan.lm.media import AUDIO_RATE, encode, parts
        rate = 16000
        tone = (np.sin(2*np.pi*440*np.arange(rate//2)/rate)*20000).astype('<i2')
        stream = io.BytesIO()
        with wave.open(stream, 'wb') as file:
            file.setnchannels(1); file.setsampwidth(2); file.setframerate(rate); file.writeframes(tone.tobytes())
        text = encode('la.wav', stream.getvalue())
        self.assertEqual(len(__import__('re').findall(r'<\|a\d+\|>', text)), AUDIO_RATE//2)   # half a second at 8 kHz
        kind, data = parts(text)[0]
        with wave.open(io.BytesIO(data)) as file:
            back = np.frombuffer(file.readframes(file.getnframes()), dtype='<i2').astype(float)
        spectrum = np.abs(np.fft.rfft(back))
        self.assertAlmostEqual(np.argmax(spectrum)*AUDIO_RATE/len(back), 440, delta=5)   # still an A

    def test_animation_and_documents(self):
        from PIL import Image
        from acan.lm.media import VIDEO_FPS, encode, parts
        frames = [Image.new('RGB', (20, 20), colour) for colour in ((255, 0, 0), (0, 255, 0), (0, 0, 255))]
        stream = io.BytesIO()
        frames[0].save(stream, 'GIF', save_all=True, append_images=frames[1:], duration=int(1000/VIDEO_FPS), loop=0)
        text = encode('anim.gif', stream.getvalue())
        self.assertEqual(text.count('<|frame|>'), 3)
        self.assertEqual(parts(text)[0][0], 'video')
        bundle = io.BytesIO()
        with zipfile.ZipFile(bundle, 'w') as archive:
            archive.writestr('a.png', self.picture())
            archive.writestr('nota.txt', 'una nota')
        from acan.lm.documents import convert
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'corpus'
            path.write_bytes(bundle.getvalue())
            convert(path, 'tutto.zip')
            records = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertTrue(records[0]['text'].startswith('<|image|>') and records[0]['text'].endswith('<|/image|>'))   # one whole record


class WorkerArchitectureTest(unittest.TestCase):
    def test_worker_trains_tabular_and_saved_concept_projects(self):
        from acan.lm.worker import training_architecture
        self.assertTrue(training_architecture('tabular-next'))
        self.assertFalse(training_architecture('concepts'))
        self.assertFalse(training_architecture('native'))


@unittest.skipUnless(SERVICE, 'Requires LM service dependencies')
class QueueOptionsTest(unittest.TestCase):
    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_the_page_learns_the_concept_network_and_other_models_are_refused(self):
        from acan.lm.queue_options import validate_options
        from acan.vis.long_training import profile
        for cuda in (False, True):
            config = validate_options(dict(profile(cuda), corpus_id='a'*32))
            self.assertEqual(config['device'], 'auto')
            self.assertEqual((config['architecture'], config['routing_profile']), ('tabular-next', 'concept-pairs-v1'))
            self.assertEqual((config['tabular_context'], config['tabular_start_dim'], config['tabular_feature_segments']), (1_048_576, 32, 32))
            self.assertNotIn('concept_start_dim', config)
        for other in (dict(architecture='native', routing_profile='concept-graph-v2'), dict(architecture='hybrid')):
            with self.assertRaisesRegex(ValueError, 'non fanno più parte del prodotto'):
                validate_options(dict(profile(False), corpus_id='a'*32, **other))
        # a project saved with the settings of the networks of before still reads: those settings are ignored
        saved = validate_options(dict(profile(False), corpus_id='a'*32, batch_size=1, slots=16, lora_rank=8, graft_fraction=1.))
        self.assertNotIn('slots', saved)


@unittest.skipUnless(importlib.util.find_spec('PIL') and importlib.util.find_spec('numpy'), 'Requires Pillow')
class FfmpegOnDemandTest(unittest.TestCase):
    """ffmpeg is not part of the worker: fetched, verified and kept only when a file needs it."""

    def test_only_compressed_media_ask_for_it_and_it_is_kept(self):
        import hashlib, platform
        from acan.lm import media
        with mock.patch.object(media, 'ffmpeg', side_effect=AssertionError('not needed')):
            media.encode('a.png', MediaTest.picture(None))                    # pictures, WAV and GIF never ask for it
        with tempfile.TemporaryDirectory() as folder:
            wheel = io.BytesIO()
            with zipfile.ZipFile(wheel, 'w') as archive:
                archive.writestr('imageio_ffmpeg/binaries/ffmpeg-linux-test', '#!/bin/sh\necho ffmpeg')
            raw = wheel.getvalue()
            pinned = {platform.machine().lower(): dict(url='x', bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())}
            def download(file, target, check=lambda: None, attempts=5):
                Path(target).write_bytes(raw)
                return Path(target)
            with mock.patch('shutil.which', return_value=None), mock.patch.object(media, 'FFMPEG_WHEELS', {**pinned, 'x86_64': pinned[platform.machine().lower()],
                                                                                                          'aarch64': pinned[platform.machine().lower()]}), \
                    mock.patch('acan.lm.dialogue_data.download', side_effect=download) as fetched:
                first = media.ffmpeg(Path(folder)/'tools')
                second = media.ffmpeg(Path(folder)/'tools')
            self.assertEqual(first, second)
            self.assertEqual(fetched.call_count, 1)                            # downloaded once, then kept
            self.assertTrue(Path(first).read_text().startswith('#!/bin/sh'))
            self.assertEqual(sorted(path.name for path in (Path(folder)/'tools').iterdir() if not path.name.endswith('.lock')),
                             [Path(first).name])                               # the package itself is removed


class StructureProgressTest(unittest.TestCase):
    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_the_structure_shows_how_far_it_is_and_what_is_left(self):
        from acan.vis.long_training import concept_summary, structure_progress
        start = dict(phase='tokens', width=1, seconds=0., step=1, steps=4)
        self.assertEqual(structure_progress(start), (0., None))
        half, left = structure_progress(dict(phase='scale', width=4, seconds=60., step=3, steps=4, inside_permille=0))
        self.assertAlmostEqual(half, .5)
        self.assertAlmostEqual(left, 60.)
        self.assertEqual(structure_progress(dict(phase='subconcepts', width=8, seconds=120., step=4, steps=4))[0], 1.)
        self.assertAlmostEqual(structure_progress(dict(phase='topics', width=0, seconds=60., step=4, steps=4,
                                                       part_permille=750))[0], .75)   # as learned, never back
        progress = dict(reading=dict(vocabulary=8), step=0,
                        structure=dict(phase='scale', width=4, seconds=60., step=3, steps=4, concepts=10, start=100))
        text = str(concept_summary(progress, dict(total_steps=45), status='running'))
        self.assertIn('inizializzazione', text)
        self.assertIn('fase 3 di 4', text)
        progress['structure'] = dict(phase='network', sub_step=2, sub_total=4, done=500, piece=1000,
                                     live_nll=5.842, morph_note='+4 concetti nello strato 2')
        running_txt = str(concept_summary(progress, dict(total_steps=45), status='running'))
        self.assertIn('500 di 1,000 token (50%, blocco 2/4)', running_txt)
        self.assertIn('adattamento: +4 concetti nello strato 2', running_txt)
        self.assertIn('5.842', running_txt)
        self.assertNotIn('gara di crescita', running_txt.lower())
        self.assertNotIn('tornata', running_txt.lower())
        self.assertNotIn('blocco 2/4', str(concept_summary(progress, dict(total_steps=45), status='paused')))
        # Perplexity and the concepts each level really uses, out of those it has.
        measured = dict(reading=dict(vocabulary=8), step=20, validation_nll=4.95, validation_perplexity=141.2, baseline_nll=10.37,
                        network=dict(dim=64, layers=3, groups=[[1, 32], [1, 64], [1, 64]], parameters=2318542, bytes=9_000_000),
                        concepts_used=[19.3, 44.1, 25.0], layer_gates=[0.85, 0.78, 0.29])
        text = str(concept_summary(measured, dict(total_steps=45), status='running'))
        self.assertIn('Perplessità', text)
        self.assertIn('141', text)
        self.assertIn('19 di 32 · 44 di 64 · 25 di 64', text)
        self.assertIn('0.85 · 0.78 · 0.29', text)
        self.assertIn("l'ultimo è al 36% della media degli altri", text)
        self.assertIn('32 → 64 → 64', text)
        measured['nll_by_kind'] = {'testo': dict(nll=3.4, share=.6), 'segni del dialogo': dict(nll=.3, share=.02),
                                   'audio': dict(nll=1.9, share=.38)}                # the error of each kind of token
        self.assertIn('per tipo: testo 3.40 (60% dei token), audio 1.90 (38% dei token)',
                      str(concept_summary(measured, dict(total_steps=45), status='running')))
        del measured['concepts_used'], measured['layer_gates']   # saved before: read from its description of the concepts
        measured['network_concepts'] = [dict(layer=1, active=[9., 10.], in_use=[18., 20.], tied=None, concepts=[]),
                                        dict(layer=2, active=[20., 24.], in_use=[40., 48.], tied=None, concepts=[])]
        self.assertIn('19 di 32 · 44 di 64', str(concept_summary(measured, dict(total_steps=45), status='paused')))

    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_context_reach_translates_columns_into_past_tokens(self):
        from acan.vis.long_training import context_panel, context_reach
        shape = dict(dim=80, lag_offsets=[0, 1, 2], decays=[0.8364, 0.9677],
                     embed_dim=16, max_channels=8, max_lag=5)
        reach = context_reach(shape, {})
        self.assertEqual(reach['exact'], 2)
        self.assertEqual(reach['channels'], 5)
        self.assertEqual(reach['per_channel'], 16)
        self.assertEqual(reach['max_width'], 128)
        self.assertEqual(reach['remaining'], 3)
        self.assertAlmostEqual(reach['longest'], 30.457, places=2)
        text = str(context_panel(shape, {}))
        for phrase in ('2 token indietro', '80 colonne', '128 colonne',
                       'non la lunghezza del passato', 't-5'):
            self.assertIn(phrase, text)
        self.assertFalse(context_reach(None, {})['ready'])

    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_live_subblock_progress_and_adaptation_log_have_no_legacy_races(self):
        from acan.vis.long_training import concept_footprint_view, concept_summary, graph_section

        network = dict(
            phase='network', sub_step=6, sub_total=8, done=196608, piece=262144,
            live_nll=5.412, speed=4200, morph_note='+3 concetti nello strato 3',
            network=dict(dim=192, layers=3, groups=[[1, 25], [1, 64], [1, 80]], parameters=412000, bytes=12_500_000),
        )
        progress = dict(
            step=5, tokens_trained=1_310_720, validation_nll=5.480, baseline_nll=10.37,
            reading=dict(vocabulary=32000), structure=network,
            network_races=[
                dict(tokens=262144, choice='strato', layer=2, layers=2, dim=192,
                     concepts=[25, 32], reference_nll=6.210, held_out=6.050),
                dict(tokens=1310720, choice='concetti', layer=3, split_count=3, layers=3, dim=192,
                     concepts=[25, 64, 80], reference_nll=5.445, held_out=5.412),
            ],
        )
        config = dict(architecture='concepts', total_steps=45)
        text = str(concept_summary(progress, config, status='running'))
        for detail in ('196,608 di 262,144 token (75%, blocco 6/8)', '5.412', 'fine passo 5: 5.480',
                       '25 → 64 → 80', '192 coordinate multi-scala'):
            self.assertIn(detail, text)
        for banned in ('tornata', 'gara di crescita', 'il doppio delle teste', 'in attesa'):
            self.assertNotIn(banned, text.lower())

        item = dict(progress=progress, config=config, status='running', checkpoint_bytes=1024,
                    checkpoints={k: dict(count=0, bytes=0) for k in ('step', 'milestone', 'best')},
                    token_bytes=1024, corpus_bytes=2048, disk_free=10 * 1024 ** 3, disk_total=20 * 1024 ** 3)
        footprint_txt = str(concept_footprint_view(item))
        self.assertIn('split selettivo nello strato 3 (+3 concetti)', footprint_txt)
        self.assertIn('aggiunto livello residuo 2', footprint_txt)
        self.assertNotIn('gara', footprint_txt.lower())
        self.assertNotIn('lm-network-graph', footprint_txt)

        empty_item = dict(progress=dict(step=0, reading=dict(vocabulary=8)),
                          config=dict(architecture='concepts', total_steps=10),
                          status='running', checkpoint_bytes=1024,
                          checkpoints={k: dict(count=0, bytes=0) for k in ('step', 'milestone', 'best')},
                          token_bytes=1024, corpus_bytes=2048, disk_free=10 * 1024 ** 3, disk_total=20 * 1024 ** 3)
        self.assertIn('si sta popolando sul testo di validazione', str(graph_section(empty_item)))
        empty_item['progress']['network_graph'] = dict(
            nodes=[dict(id='1.1.1', layer=1, group=1, concept=1, role='concetto', mass=1.,
                        enters=['ciao'], follows=['mondo'])],
            edges=[])
        self.assertIn('lm-network-graph', str(graph_section(empty_item)))
        self.assertNotIn('lm-network-graph', str(concept_footprint_view(empty_item)))

    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_tabular_13_1_gui_progress_and_footprint_alignment(self):
        from acan.vis.long_training import footprint_view, profile, queue_table

        cfg = dict(profile(False), total_steps=100, tabular_max_concepts=0,
                   series=dict(id='q1', order=0, variant='queue', label='corpus.txt'))
        progress = dict(
            step=0, tokens_trained=1_000_000, tokens_per_second=8500.0,
            validation_nll=5.42, best_validation_nll=5.42, baseline_nll=10.37,
            budget_bytes=1400 * 1024 ** 2, memory_peak_bytes=980 * 1024 ** 2,
            reading=dict(profile='concept-pairs-v1', vocabulary=32000),
            concepts_per_level=[4, 10, 23, 56, 81, 117, 170, 246, 357],
            network=dict(layers=9, groups=[[1, 4], [1, 357]], dim=128, table_columns=580,
                         cond_concepts=357, disc_concepts=23, disc_level=2),
            structure=dict(phase='learn', done=1_000_000, piece=2_000_000, learned=1_000_000,
                           speed=8500.0, live_nll=5.42, cond_concepts=357, disc_concepts=23, disc_level=2,
                           label='lettura e statistiche'),
            tabular_next=True,
        )
        job = dict(id='j0', status='running', checkpoint=None, error=None, progress=progress, config=cfg)
        q_html = str(queue_table([job]))
        self.assertIn('50%', q_html)
        self.assertIn('lettura e statistiche: 1,000,000 di 2,000,000 righe', q_html)
        item = dict(progress=progress, config=cfg, status='running', checkpoint_bytes=0,
                    checkpoints=None, token_bytes=1024, corpus_bytes=2048,
                    disk_free=10 * 1024 ** 3, disk_total=20 * 1024 ** 3)
        fp_html = str(footprint_view(item))
        self.assertIn('ConceptModel · lettura precedente', fp_html)
        self.assertIn('357 concetti nel sottospazio predittivo', fp_html)
        self.assertIn('23 concetti (livello 3)', fp_html)
        self.assertIn('automatico dalla RAM', fp_html)
        self.assertNotIn('L²(π)', fp_html)
        self.assertNotIn('predecessori discreti', fp_html)
        progress['network'].update(pure_concepts=True, disc_concepts=0, bank_slots=3,
                                   perspectives=[dict(name='local', leaves=10, alpha=.25, conditional=True)])
        progress['structure']['disc_concepts'] = 0
        updated = str(footprint_view(item))
        self.assertIn('lettura multi-concetto', updated)
        self.assertIn('Gruppi lessicali', updated)
        self.assertIn('contesto locale · 10 foglie · α = 0.25 · condizionamento', updated)
        self.assertNotIn('Modulazione', updated)

    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_tabular_live_weights_keep_their_measurement_time_and_score_label(self):
        from acan.lm.tabular_trainer import _update_view_report
        from acan.vis.long_training import footprint_view, guide, queue_table
        shape = dict(dim=128, predictor_columns=887, table_columns=1015, bank_slots=16,
                     horizon_names=['lag_0..3', 'ema_64', 'banca_concetti(16)'], pure_concepts=True)
        measured = [dict(name='bank', leaves=64, alpha=.25, conditional=False),
                    dict(name='relation', leaves=32, alpha=0., conditional=True)]
        _update_view_report(shape, measured, 1000)
        _update_view_report(shape, [dict(v, leaves=70, alpha=None, conditional=False) for v in measured], 1200)
        self.assertEqual(shape['perspectives'][0]['leaves'], 70)
        cfg = dict(total_steps=20, series=dict(id='q1', variant='queue', order=0, label='Testo'))
        progress = dict(network=shape, step=0, reading=dict(vocabulary=32000), concepts_per_level=[4, 17],
                        tabular_next=True, validation_nll=6.1, live_calibration_nll=6.1, trace_kind='calibration',
                        network_trace=[[0., 10.37], [1., 6.4], [2., 6.1]], calibration_rows=1200,
                        structure=dict(phase='learn', done=1200, piece=12000, label='risposte di prova'))
        job = dict(config=cfg, status='running', checkpoint=None, progress=progress)
        page = str(footprint_view(job))
        for expected in ('Ultima misura a 1,000 righe', 'Viste che contribuiscono direttamente · 1 su 2', 'Peso diretto zero · relazioni',
                         '887 colonne', '16 gruppi lessicali', 'limite di 16 gruppi', '4 token più recenti', 'genera le risposte',
                         'variazione -0.300', 'NLL · calibrazione', 'Nessun salvataggio finale'):
            self.assertIn(expected, page)
        for wrong in ('banca_concetti', 'lag_0', 'Concetti attivi', 'testo mai visto', 'Dimensione checkpoint'):
            self.assertNotIn(wrong, page)
        self.assertIn('6.100 · calibrazione', str(queue_table([job])))
        self.assertIn('200.000 righe', page)
        message = str(guide(dict(jobs=[job]), []))
        self.assertNotIn('passo 0', message)
        self.assertIn('La lettura riprenderà', message)
        job.update(status='completed', checkpoint='step-20')
        progress.update(validation_nll=6.3, step=20)
        progress.pop('structure')
        self.assertIn('6.300 · validazione', str(queue_table([job])))
        self.assertIn('NLL · validazione', str(footprint_view(job)))
        _update_view_report(shape, [], 1300)
        self.assertNotIn('measured_rows', shape)
        self.assertNotIn('measured_views', shape)

    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_contextual_encoding_explains_the_row_without_fixed_groups(self):
        from acan.vis.long_training import footprint_view
        shape = dict(dim=64, predictor_columns=400, table_columns=464, bank_slots=0,
                     horizon_names=['lag_0..3', 'simboli_informativi'], pure_concepts=True,
                     perspectives=[dict(name='content', leaves=7, alpha=.3, conditional=False)])
        progress = dict(network=shape, step=1, tabular_next=True, concepts_per_level=[2, 4])
        page = str(footprint_view(dict(config=dict(total_steps=2), progress=progress, status='running')))
        self.assertIn('identità nel contesto', page)
        self.assertIn('all’intera riga', page)
        self.assertNotIn('gruppi lessicali', page.lower())
        self.assertNotIn('simboli_informativi', page)

    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_multi_concept_answer_uses_actual_layer_ids_and_memberships(self):
        from acan.vis.long_training import answer_walk_view
        step = dict(position=1, logp=-.5, active_slots=[dict(slot=1, word='cane')],
                    perspectives=[dict(name='local', concept=10, alpha=.3, membership=.82)],
                    levels=[dict(level=4, effect=.4, says=[('abbaia', .61)],
                                 lit=[dict(id='L4_C3', membership=.73), dict(id='L4_C8', membership=.27)])])
        path = dict(words=['cane', 'abbaia'], steps=[step], concept_reading=True)
        data = dict(paths=[path], questions=['cane'], step=5)
        body, figure, detail = answer_walk_view(data, dict(trail=['token:1']))
        self.assertIn('G1 «cane»', str(body))
        self.assertIn('contesto locale', str(body))
        self.assertEqual(list(figure.data[0].x), [.73, .27])
        self.assertIn('L4_C8', str(detail))
        self.assertNotIn('memoria del documento', str(body))

    def test_cap_trace_preserves_full_long_training_horizon(self):
        from acan.lm.tabular_trainer import _cap_trace

        raw = [[float(i), 6.0 - 0.001 * i] for i in range(1500)]
        capped = _cap_trace(raw, limit=512)
        self.assertEqual(len(capped), 512)
        self.assertEqual(capped[0], raw[0])
        self.assertEqual(capped[-1], raw[-1])
        xs = [pt[0] for pt in capped]
        self.assertEqual(xs, sorted(xs))
        self.assertEqual(len(set(xs)), len(xs))

