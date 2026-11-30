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
        first = self.job(0, 'running', 0, tokens_trained=0, structure=dict(phase='network', learned=500_000))
        first['config']['total_steps'], first['config']['concept_piece'] = 2, 1_000_000
        self.assertIn('25%', str(queue_table([first])))          # half of the first step, not a bar still at zero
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
                   dict(step=200, validation_nll=3.2, answers=[dict(question='Ciao!', answer='Ciao! Come posso aiutarti?')])]
        page = str(answers_view(entries))
        self.assertIn('ciao ciao ciao', page)
        self.assertIn('Come posso aiutarti?', page)
        self.assertIn('confronto con il passo 100', page)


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


@unittest.skipUnless(SERVICE, 'Requires LM service dependencies')
class QueueOptionsTest(unittest.TestCase):
    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_the_page_learns_the_concept_network_and_other_models_are_refused(self):
        from acan.lm.queue_options import validate_options
        from acan.vis.long_training import profile
        for cuda in (False, True):
            config = validate_options(dict(profile(cuda), corpus_id='a'*32))
            self.assertEqual(config['device'], 'auto')
            self.assertEqual((config['architecture'], config['routing_profile']), ('concepts', 'concept-pairs-v1'))
        for other in (dict(architecture='native', routing_profile='concept-graph-v2'), dict(architecture='hybrid')):
            with self.assertRaisesRegex(ValueError, 'non fanno più parte del prodotto'):
                validate_options(dict(profile(False), corpus_id='a'*32, **other))
        # a project saved with the settings of the networks of before still reads: those settings are ignored
        saved = validate_options(dict(profile(False), corpus_id='a'*32, batch_size=1, slots=16, lora_rank=8,
                                      graft_fraction=1., concept_start_dim=16, concept_max_dim=64,
                                      concept_start_heads=4, concept_max_heads=8, concept_split_usage=95,
                                      concept_layer_usage=50))
        for gone in ('slots', 'concept_start_dim', 'concept_max_dim', 'concept_start_heads', 'concept_max_heads',
                     'concept_split_usage', 'concept_layer_usage'):
            self.assertNotIn(gone, saved)                    # the width, the heads and the gates are not read any more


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


class ProgressPanelTest(unittest.TestCase):
    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_the_learning_shows_the_step_the_error_and_the_concepts_it_uses(self):
        from acan.vis.long_training import concept_summary
        waiting = str(concept_summary(dict(step=0), dict(total_steps=45), status='running'))
        self.assertIn('prepara i token', waiting)
        self.assertIn('il totale si conosce quando i token sono pronti', waiting)
        # Perplexity, the concepts each level really uses out of those it has, and what the step is doing.
        progress = dict(reading=dict(vocabulary=8), step=20, tokens_trained=20_000_000, tokens_per_second=50_000.,
                        validation_nll=4.95, validation_perplexity=141.2, baseline_nll=10.37,
                        network=dict(dim=64, layers=2, groups=[32, 64], parameters=2_318_542, bytes=9_000_000),
                        concepts_used=[19.3, 44.1])
        text = str(concept_summary(progress, dict(total_steps=45, concept_piece=1_000_000), status='running'))
        for detail in ('44%', 'passo 20 di 45', '20,000,000 token letti', '8 minuti', '50,000 token/s', '4.950',
                       'prima di leggere 10.370', 'Perplessità', '141', '19 di 32 · 44 di 64', '8.6 MB', '2 strati',
                       '64 numeri di stato · concetti per livello 32 · 64 · 2,318,542 parametri'):
            self.assertIn(detail, text)
        progress['nll_by_kind'] = {'testo': dict(nll=3.4, share=.6), 'segni del dialogo': dict(nll=.3, share=.02),
                                   'audio': dict(nll=1.9, share=.38)}                # the error of each kind of token
        self.assertIn('per tipo: testo 3.40 (60% dei token), audio 1.90 (38% dei token)',
                      str(concept_summary(progress, dict(total_steps=45), status='running')))
        # Inside the step: the held-out validation, whether the text is read again, how long it has been going.
        progress.pop('tokens_per_second')                     # not saved yet: the page shows the speed of the step
        progress['structure'] = dict(phase='network', held_milli=4945, again=1, seconds=600., speed=48_000)
        inside = str(concept_summary(progress, dict(total_steps=45), status='running'))
        self.assertIn('validazione del pezzo in corso 4.945', inside)
        self.assertIn('rilegge il testo', inside)
        self.assertIn('da 10 minuti', inside)
        self.assertIn('48,000 token/s', inside)                                  # measured while the step runs
        self.assertIn('nel passo in corso', inside)
        self.assertNotIn('gara', inside)                                         # nothing of the network of before
        # The step is minutes of counting: the page shows the piece being read, not a bar still at the step before.
        progress['structure'] = dict(phase='network', seconds=600., speed=48_000, learned=20_400_000)
        moving = str(concept_summary(progress, dict(total_steps=45, concept_piece=1_000_000), status='running'))
        self.assertIn('45%', moving)                                             # 20 steps + 400,000 of this one
        self.assertIn('400,000 token del passo', moving)
        progress['structure'] = dict(phase='network', seconds=600., speed=48_000)
        self.assertIn('44%', str(concept_summary(progress, dict(total_steps=45, concept_piece=1_000_000), status='running')))
        self.assertNotIn('in corso', str(concept_summary(progress, dict(total_steps=45), status='paused')))
        del progress['concepts_used']                             # saved before: read from its description of the concepts
        progress['network_concepts'] = [dict(layer=1, active=[9., 10.], in_use=[18., 20.], tied=None, concepts=[]),
                                        dict(layer=2, active=[20., 24.], in_use=[40., 48.], tied=None, concepts=[])]
        self.assertIn('19 di 32 · 44 di 64', str(concept_summary(progress, dict(total_steps=45), status='paused')))

    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_a_growth_is_reported_with_the_concepts_it_gained_and_its_held_out_error(self):
        from acan.vis.long_training import concept_footprint_view, graph_section
        raced = dict(tokens=1_000_000, round=2, choice='concetti', layer=2, retained=False, reference_nll=6.02,
                     concepts=[32, 40], held_out=5.993,
                     candidates=[dict(choice='concetti', layer=2, concepts=[32, 40], held_out=5.993, parameters=2304),
                                 dict(choice='strato', layer=3, concepts=[32, 40, 16], held_out=6.01, parameters=2560)])
        kept = dict(tokens=2_000_000, round=3, choice='concetti', layer=1, retained=True, reference_nll=5.98,
                    concepts=[32, 48], held_out=5.98, usage=[.4, .9],
                    candidates=[dict(choice='concetti', layer=1, concepts=[32, 48], held_out=5.98)])
        item = dict(progress=dict(step=3, reading=dict(vocabulary=8), network_races=[raced, kept],
                                  network_concepts=[dict(layer=1, active=[2., 3.], in_use=[9., 12.], tied=None,
                                                         concepts=[dict(concept=2, mass=.4, examples=['ciao', 'mondo'])])]),
                    config=dict(architecture='concepts', total_steps=10, concept_piece=1_000_000,
                                concept_network_growth=True, concept_growth_kinds=['concetti', 'strato'],
                                concept_start_concepts=16, concept_start_dim=16,
                                concept_max_layers=4, concept_max_concepts=256),
                    status='paused', checkpoint_bytes=1024,
                    checkpoints={k: dict(count=0, bytes=0) for k in ('step', 'milestone', 'best')},
                    token_bytes=1024, corpus_bytes=2048, disk_free=10 * 1024 ** 3, disk_total=20 * 1024 ** 3)
        details = str(concept_footprint_view(item))
        self.assertIn('Crescita a 1,000,000 token · tornata 2', details)
        self.assertIn('concetti nello strato 2 · concetti per livello 32 · 40 · NLL sul testo mai visto 5.993 · prima 6.020',
                      details)
        self.assertIn('concetti 2 5.993 (2,304 parametri) · strato 3 6.010 (2,560 parametri)', details)
        self.assertIn('concetti nello strato 1 · concetti per livello 32 · 48 · NLL sul testo mai visto 5.980 · '
                      'conservata la rete di partenza · prima 5.980 · concetti usati per livello 40%, 90%', details)
        self.assertIn('crescite ammesse: concetti, strato', details)              # no width, heads or gates any more
        for gone in ('larghezza', 'teste', '1×16', 'soglia', 'In attesa'):
            self.assertNotIn(gone, details)
        self.assertIn('passo 3 di 10', details)
        self.assertIn('si sta popolando sul testo di validazione', str(graph_section(item)))
        self.assertNotIn('lm-network-graph', details)        # the summary, redrawn at every poll, has no graph
        item['progress']['network_graph'] = dict(
            nodes=[dict(id='1.1.1', layer=1, group=1, concept=1, role='concetto', mass=1.,
                        enters=['ciao'], follows=['mondo'])],
            edges=[])
        self.assertIn('lm-network-graph', str(graph_section(item)))
        self.assertNotIn('lm-network-graph', str(concept_footprint_view(item)))

    @unittest.skipUnless(UI, 'Requires the ui extra')
    def test_the_page_asks_for_no_ceiling_and_one_group_of_tokens_only(self):
        """La pagina propone zero nei due massimi — nessun tetto — e, con un solo gruppo di token, non nomina il gruppo
        nel grafo: è un residuo del modello di prima, non una scelta da fare."""
        from acan.vis.long_training import concept_footprint_view, network_graph_figure, profile
        guess = profile(False)
        self.assertEqual((guess['concept_max_layers'], guess['concept_max_concepts']), (0, 0))
        self.assertEqual((guess['concept_start_layers'], guess['concept_start_concepts']), (1, 16))
        item = dict(progress=dict(step=1, reading=dict(vocabulary=8)),
                    config=dict(architecture='concepts', total_steps=10, concept_piece=1_000_000,
                                concept_network_growth=True, concept_growth_kinds=['concetti', 'strato'],
                                concept_start_concepts=16, concept_max_layers=0, concept_max_concepts=0),
                    status='paused', checkpoint_bytes=1024,
                    checkpoints={k: dict(count=0, bytes=0) for k in ('step', 'milestone', 'best')},
                    token_bytes=1024, corpus_bytes=2048, disk_free=10 * 1024 ** 3, disk_total=20 * 1024 ** 3)
        details = str(concept_footprint_view(item))
        self.assertIn('strati al massimo nessun tetto', details)
        self.assertIn('concetti per livello al massimo nessun tetto', details)
        node = dict(id='1.1.1', layer=1, group=1, concept=1, role='concetto', mass=1., enters=['ciao'], follows=['mondo'])
        one = network_graph_figure(dict(nodes=[node], edges=[]))
        self.assertEqual(one.layout.title.text, 'Gerarchia dei concetti')
        self.assertIn('C1', one.data[0].text[0])                     # no group in the badge either
        self.assertNotIn('gruppo 1', one.data[0].hovertext[0])
        # Due gruppi: la scelta resta e il grafo dice quale si sta guardando.
        two = network_graph_figure(dict(nodes=[node, dict(node, id='2.1.1', group=2)], edges=[]), head=0)
        self.assertIn('Tutti i gruppi di token', two.layout.title.text)
        self.assertIn('gruppo 2', two.data[0].hovertext[1])

    def test_a_project_saved_with_the_growths_of_before_asks_for_the_ones_the_model_reads(self):
        # The names are read where the worker reads them, which is also the image without the page: no dash needed.
        from acan.lm.queue_options import GROWTH_KINDS, growth_kinds
        self.assertEqual(GROWTH_KINDS, ('concetti', 'strato'))
        self.assertEqual(growth_kinds(['larghezza', 'teste']), ['concetti', 'strato'])   # nothing read: both
        self.assertEqual(growth_kinds(['concetti', 'larghezza', 'teste']), ['concetti'])
        self.assertEqual(growth_kinds(['strato', 'concetti']), ['strato', 'concetti'])
        self.assertEqual(growth_kinds(None), ['concetti', 'strato'])
        self.assertEqual(growth_kinds([]), ['concetti', 'strato'])
        if UI:                                    # the form of the page asks for the same two growths, in the same words
            from acan.vis.long_training import GROWTH_KINDS as form_kinds, growth_kinds as form_growths
            self.assertEqual(form_kinds, GROWTH_KINDS)
            self.assertEqual(form_growths(['larghezza', 'teste']), ['concetti', 'strato'])
