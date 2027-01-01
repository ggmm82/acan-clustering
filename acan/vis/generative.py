"""Lightweight Dash client for the separate, persistent generative worker."""
import json
import math
import os
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlencode

import dash
from . import long_training
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from flask import request as flask_request, jsonify, Response, stream_with_context


TRAINING_HELP = {'lm-length': 'Quanto testo il modello legge in una volta (in token, circa pezzi di parola). Più lungo = più memoria.',
 'lm-save': 'Ogni quanti passi salvare una copia del modello da cui provare a generare.',
 'lm-validation': "Su quanti pezzi di testo mai visto si controllano i progressi. Più pezzi = confronti più affidabili, controlli più lenti. Per confrontare due progetti usa almeno 32."}


def backend(workspace, path, method='GET', data=None, raw=False, headers=None, timeout=30):
    endpoint = os.environ.get('ACAN_LM_URL', '').rstrip('/')
    token = os.environ.get('ACAN_LM_SERVICE_TOKEN', '')
    if not endpoint or not token:
        raise ValueError('Il servizio che addestra i modelli linguistici non è collegato a questa installazione: questa scheda non può avviare né mostrare progetti. Per chi gestisce il server: avviare il servizio dedicato e impostare ACAN_LM_URL e ACAN_LM_SERVICE_TOKEN.')
    if not isinstance(workspace, str) or not re.fullmatch('[0-9a-f]{64}', workspace):
        raise ValueError('Workspace non ancora pronto: attendi il caricamento della pagina.')
    body = data if raw else json.dumps(data).encode() if data is not None else None
    fields = {'Authorization':'Bearer '+token, 'X-ACAN-Workspace':workspace,
              'Content-Type':'application/octet-stream' if raw else 'application/json'}
    fields.update(headers or {})
    try:
        with urlopen(Request(endpoint+path, data=body, headers=fields, method=method), timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        try:
            message = json.load(exc).get('error', str(exc))
        except (ValueError, KeyError):
            message = str(exc)
        raise ValueError(message) from None
    except URLError:
        raise ValueError('Worker generativo non raggiungibile.') from None


def _trace_segments(points, max_gap=1.05):
    """Connect contiguous measurements while inserting None breaks across unmeasured multi-step gaps or separate rounds."""
    xs, ys = [], []
    prev_x, prev_group = None, None
    for point in points:
        x, y = point[0], point[1]
        kind = point[2] if len(point) > 2 else None
        rnd = point[3] if len(point) > 3 else None
        group = (None, None) if kind is None else (math.floor(x - 1e-9), rnd)
        if prev_x is not None and (group != prev_group or x < prev_x or (x - prev_x) > max_gap):
            xs.append(None); ys.append(None)
        xs.append(x); ys.append(y)
        prev_x, prev_group = x, group
    return xs, ys


def _normalize_trace(trace, job=None):
    """Normalize ``network_trace`` entries to ``[step_float, nll, ...]`` sequences."""
    if not trace:
        return []
    piece = 0
    if isinstance(job, dict):
        cfg = job.get('config') or {}
        prog = job.get('progress') or {}
        from acan.lm.queue_options import piece_tokens
        piece = int(piece_tokens(cfg, prog.get('budget_bytes')) or 0)
        if cfg.get('architecture') == 'tabular-next':
            piece = min(piece or 200_000, int(cfg.get('tabular_step_rows') or 200_000))
    piece = max(piece, 1)
    cleaned = []
    for item in trace:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            x, y = item[0], item[1]
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and math.isfinite(x) and math.isfinite(y):
                cleaned.append(list(item))
        elif isinstance(item, dict) and item.get('nll') is not None:
            y = float(item['nll'])
            x = float(item['step']) if item.get('step') is not None else float(item.get('tokens') or 0) / float(piece)
            if math.isfinite(x) and math.isfinite(y):
                cleaned.append([x, y])
    return cleaned


def inside_figure(trace, uirevision=None, job=None):
    """The last step learned, opened up: its real-time validation NLL as the network reads the piece across
    sequential sub-blocks from 0% to 100%."""
    trace = _normalize_trace(trace, job=job)
    if ((job or {}).get('progress') or {}).get('trace_kind') == 'calibration':
        trace = [p for p in trace if p[0] > 0]
    if not trace:
        return None
    base_points = [point for point in trace if len(point) == 2]
    source = base_points if len(base_points) >= 2 else trace
    step = math.floor(max(point[0] for point in source) - 1e-9)
    points = [point for point in source if step <= point[0] <= step + 1]
    if len(points) < 2:
        return None
    measure = ('calibrazione' if ((job or {}).get('progress') or {}).get('trace_kind') == 'calibration'
               else 'validazione')
    figure = go.Figure()
    figure.add_scatter(
        x=[100 * (point[0] - step) for point in points],
        y=[point[1] for point in points],
        mode='lines+markers',
        marker=dict(size=6),
        line=dict(width=2.2),
        name=measure.capitalize() + ' lungo il pezzo',
    )
    figure.update_layout(
        title=f'Dentro il passo {step + 1}: la {measure} durante la lettura (0% → 100%)',
        xaxis=dict(title='Pezzo letto (%)', range=[0, 100]),
        yaxis_title='NLL',
        uirevision=uirevision or f'inside:{step}',
        margin=dict(t=50, b=40),
        height=360,
    )
    return figure


layout = dbc.Container([
    html.H4('Il modello a concetti che scrive', className='mt-3'),
    html.P("Ogni posizione del testo diventa una riga. Il grafo riconosce più concetti dal prefisso letto "
           "e combina le loro previsioni sul simbolo successivo. Nella coda puoi seguire la NLL, esplorare "
           "i livelli e aprire i token delle risposte di prova. Le schede Matematica e Informatica spiegano "
           "come si formano le colonne e come si leggono le probabilità.", className='small'),
    dcc.Store(id='lm-workspace', storage_type='local'), dcc.Store(id='lm-state'),
    dcc.Store(id='lm-chart-view',storage_type='session'),
    dcc.Store(id='lm-active-job', storage_type='session'),
    dcc.Store(id='lm-upload-state'), dcc.Store(id='lm-generation-id'), dcc.Store(id='lm-browser-ready'), dcc.Store(id='lm-evaluation-id'), dcc.Store(id='lm-evaluation-report'),
    html.Div(id='lm-connection', role='status'),
    dcc.Interval(id='lm-poll', interval=5000, disabled=True),
    long_training.layout,
    dbc.Card(dbc.CardBody([
    html.H4('4 · Prova il modello e scaricalo'),
    html.P("Ogni testo della coda è un progetto: il suo modello contiene tutto ciò che la coda ha imparato fino a lui. "
           "Scegli il progetto (di solito l'ultimo che ha finito) e qui vedi il suo grafico, lo fai scrivere e lo scarichi.",
           className='small'),
    dbc.Label('Progetto'),
    dcc.Dropdown(id='lm-job', placeholder='Scegli un progetto: un testo della coda'),
    dbc.Button("Aggiorna l'elenco dei progetti", id='lm-refresh', outline=True, color='primary', size='sm', className='my-2 me-2'),
    html.Div(id='lm-action-status', role='status'), html.Div(id='lm-progress'),
    dbc.Row([
        dbc.Col([dbc.Label('Grafico'),dcc.Dropdown(id='lm-history-mode',value='overview',clearable=False,
            options=[{'label':'Tutto il percorso','value':'overview'},{'label':'500 passi alla volta, punto per punto','value':'window'}])],md=6),
        dbc.Col([dbc.Label('Dal passo'),dbc.Input(id='lm-history-start',type='number',min=0,value=0,step=1),
            dbc.Button('← 500 passi prima',id='lm-history-prev',size='sm',outline=True,color='primary',className='me-1 mt-1'),
            dbc.Button('500 passi dopo →',id='lm-history-next',size='sm',outline=True,color='primary',className='mt-1')],md=6),
    ]),
    html.P("La NLL scende quando il modello assegna più probabilità ai token corretti. La calibrazione serve a regolare il grafo durante la lettura. La validazione misura il modello salvato. Per le domande, controlla anche le risposte di prova.",className='small text-muted'),
    dcc.Graph(id='lm-loss'),
    html.Div(dcc.Graph(id='lm-inside'), id='lm-inside-box', style={'display': 'none'}),
    html.H5('Fai scrivere il modello', className='mt-3'),
            html.P("Scegli una copia salvata (la migliore è indicata) e scrivi l'inizio di una frase, oppure una domanda con la casella «Conversazione»: il modello continua. La prova non cambia il modello. Il server fa una cosa alla volta: se una coda sta imparando, la scrittura non parte; aspetta che finisca o metti in pausa la coda al passo 3, e dopo premi «Riprendi»."),
            dcc.Dropdown(id='lm-checkpoint', placeholder='Copia salvata del modello: la migliore e le ultime tre'),
            dbc.Textarea(id='lm-prompt', value='', placeholder="Scrivi l'inizio di una frase, nella lingua del testo di addestramento", rows=3),
            dbc.Label('Quanto testo scrivere (token, circa pezzi di parola; fino a 4.096: un\'immagine sono circa 1.060 token, iniziando con <|image|>)'), dbc.Input(id='lm-new-tokens', type='number', value=64, min=1, max=256),
            dbc.Checkbox(id='lm-full-length', value=True, label='Scrivi sempre fino alla lunghezza richiesta (senza fermarsi a fine paragrafo)'),
            dbc.Checkbox(id='lm-chat', value=False, label='Conversazione: il testo è una domanda e il modello risponde fino a fine turno (per i modelli addestrati sui dialoghi)'),
            dbc.Button('Continua la frase', id='lm-generate', className='my-2'),
            html.Div(id='lm-generation-status', role='status'), html.Div(id='lm-output'),
            html.Div(id='lm-generation-metrics'),
            dbc.Button('Scarica questa copia del modello', id='lm-export-model', outline=True, color='primary', className='my-2 me-2'),
            dbc.Button('Scarica per Hugging Face', id='lm-export-hf', outline=True, color='secondary', className='my-2'),
            html.Small(' Una cartella da caricare su Hugging Face: pesi, tokenizer, il codice per usarlo con solo numpy e la scheda '
                       'del modello con fonti, licenze, errore sul test (anche per tipo: testo, immagini e video, audio) e limiti. '
                       'Rileggi la scheda prima di pubblicare.', className='text-muted'),
            html.Div(id='lm-export-hf-status', role='status'),
            html.Small('Contiene i concetti e il tokenizer: si ricarica senza altri file (istruzioni nel README del pacchetto).', className='text-muted d-block'),
            html.Div(id='lm-export-status', role='status'),
    dbc.Accordion([dbc.AccordionItem([
        html.P('Per continuare su un altro server, esporta il progetto in pausa. Il file contiene anche il corpus.'),
        dbc.Button('Esporta progetto', id='lm-project-export', outline=True, color='primary', className='mb-2'),
        html.Div(id='lm-project-export-status', role='status'),
        html.Div(id='lm-project-import'),
    ], title='Trasferisci il progetto su un altro server')], start_collapsed=True, className='my-2'),
    dbc.Accordion([dbc.AccordionItem([
    dbc.Button('Pausa e salva', id='lm-pause', color='warning', className='m-1'),
    dbc.Button('Riprendi', id='lm-resume', className='m-1'),
    dbc.Row([
        dbc.Col(dbc.Input(id='lm-rename-value', placeholder='Nuovo nome del progetto scelto'), md=5, className='mt-1'),
        dbc.Col([dbc.Button('Rinomina', id='lm-rename', outline=True, color='primary', className='me-2 mt-1'),
                 dbc.Button('Elimina il progetto', id='lm-delete', outline=True, color='danger', className='mt-1')], md=7),
    ], className='my-1'),
    dcc.ConfirmDialog(id='lm-delete-confirm', message='Eliminare il progetto scelto con tutte le sue copie salvate? Non si può annullare.'),
    html.Div(id='lm-manage-status', role='status', className='small'),
    ], title='Gestisci il progetto: pausa, ripresa, nome, eliminazione')], start_collapsed=True, className='my-2'),
    dbc.Accordion([dbc.AccordionItem([
        html.P("Ogni progetto tiene la copia migliore, le ultime tre e una ogni cento passi. Qui vedi lo spazio del server: "
               "«Tieni solo la migliore» restituisce quello delle copie vecchie (restano la migliore e l'ultima), "
               "«Elimina i progetti scelti» toglie i progetti interi con tutte le loro copie. Un progetto in corso non si tocca."),
        html.Div(id='lm-storage-summary', className='small'),
        dcc.Dropdown(id='lm-clean-jobs', multi=True, placeholder='Progetti da ripulire o eliminare'),
        dbc.Row([
            dbc.Col(dbc.Button('Tieni solo la migliore', id='lm-clean-prune', outline=True, color='primary'), md=4),
            dbc.Col(dbc.Button('Elimina i progetti scelti', id='lm-clean-delete', outline=True, color='danger'), md=4),
        ], className='my-1'),
        dcc.ConfirmDialog(id='lm-clean-confirm', message='Eliminare i progetti scelti con tutte le loro copie salvate? Non si può annullare.'),
        html.Div(id='lm-clean-status', role='status', className='small'),
    ], title='Spazio su disco: pulisci i progetti vecchi')], start_collapsed=True, className='my-2'),
]), className='my-3', color='primary', outline=True),
    dbc.Card(dbc.CardBody([
    html.H4('5 · Usalo da altri programmi (API compatibile OpenAI)'),
            html.P("Ogni programma scritto per l'API di OpenAI (la libreria «openai», LangChain, Open WebUI, curl) può usare i "
                   "modelli a concetti di questo spazio di lavoro: basta cambiare indirizzo e chiave. Il modello è l'id del progetto; "
                   "risponde con l'ultimo salvataggio, anche mentre continua a imparare.", className='small'),
            dbc.Row([dbc.Col(dbc.Input(id='lm-api-name', placeholder='Nome della chiave (per esempio: Open WebUI)', maxLength=80), md=8),
                     dbc.Col(dbc.Button('Crea una chiave', id='lm-api-create', color='primary'), md=4)], className='mb-2'),
            html.Div(id='lm-api-created', role='status'),
            html.Div(id='lm-api-keys'),
            dbc.Row([dbc.Col(dcc.Dropdown(id='lm-api-revoke-key', placeholder='Chiave da revocare'), md=8),
                     dbc.Col(dbc.Button('Revoca', id='lm-api-revoke', outline=True, color='danger'), md=4)], className='my-2'),
            html.Div(id='lm-api-status', role='status', className='small'),
            dcc.Markdown('''
**Indirizzi** (sullo stesso dominio di questa pagina): `GET /v1/models` · `POST /v1/chat/completions` · `POST /v1/completions`

```python
from openai import OpenAI
client = OpenAI(base_url="https://<questo sito>/v1", api_key="acan-…")
print([m.id for m in client.models.list()])
risposta = client.chat.completions.create(
    model="<id del progetto>",
    messages=[{"role": "user", "content": "Ciao! Chi sei?"}],
    temperature=0.7, max_tokens=128)
print(risposta.choices[0].message.content)
```

Parametri: `temperature`, `top_p`, `max_tokens`, `stop`, `seed`, `stream` (le risposte arrivano un pezzo alla volta).
Un modello è un progetto (`<id>`), oppure un suo salvataggio preciso (`<id>:<nome del checkpoint>`).
La chiave si vede solo quando la crei: conservala; se la perdi, revocala e creane un'altra.
''', className='small'),
            dcc.Store(id='lm-api-refresh'),
]), className='my-3', color='primary', outline=True),
    html.Hr(), html.H5('Strumenti avanzati'),
    html.P('Non servono per usare il modello: restano per esperimenti, confronti e debug.', className='small text-muted'),
    dbc.Accordion([
    dbc.AccordionItem([
            dbc.Card(dbc.CardBody([
                html.H5('Avvio guidato · dati pubblici'),
                html.P("Il modo più semplice per provare: scegli un testo pubblico e quanto a lungo addestrare. L'app scarica il testo, fa nascere da zero un modello a concetti micro (tokenizer imparato dal testo, concetti in ogni layer) e lo addestra. I progetti già esistenti non vengono toccati."),
                dbc.Row([
                    dbc.Col([dbc.Label('Testo pubblico'), dcc.Dropdown(id='lm-public-dataset', value='dante-it', clearable=False, options=[{'label':'Divina Commedia · italiano letterario', 'value':'dante-it'}, {'label':'Tiny Shakespeare · inglese', 'value':'tiny-shakespeare'}, {'label':'WikiText-2 · inglese · split ufficiali', 'value':'wikitext-2'}])], md=6),
                    dbc.Col([dbc.Label('Quanto addestrare'), dcc.Dropdown(id='lm-public-preset', value='check', clearable=False, options=[{'label':'Prova breve · 20 passi', 'value':'check'}, {'label':'Esercizio · 200 passi', 'value':'practice'}])], md=6),
                ]),
                html.Div(id='lm-public-info', className='my-2'),
                dbc.Button('Scarica e avvia la prova', id='lm-public-start', disabled=True),
                html.Div(id='lm-public-status', role='status', className='my-2'),
                html.P('Il primo avvio impara anche il tokenizer dal testo: qualche decina di secondi in più.', className='small text-muted'),
                html.Ol([
                    html.Li('Durante la lettura il modello aggiorna i concetti e le loro previsioni.'),
                    html.Li("Segui la NLL di calibrazione durante la lettura e controlla la validazione alla fine."),
                    html.Li('Quando il modello è pronto, scegli la copia salvata e fagli continuare una frase.'),
                    html.Li('Apri il grafo ispezionabile e il percorso delle risposte («Come l\'ha scritta») per verificare come i concetti guidano la generazione.'),
                ]),
            ]), className='my-3'),
    ], title='Avvio guidato su un testo pubblico (prova rapida di funzionamento)'),
    dbc.AccordionItem([
            dbc.Row([
                dbc.Col([html.H5('1 · Il tuo testo (facoltativo)'), html.Small('Carica i tuoi documenti al passo 1 della pagina, «I tuoi documenti».', className='text-muted d-block'), html.P('Testo (.txt, .md, .py), .jsonl con un campo «text» per riga, documenti e archivi (.docx, .pdf, .epub, .zip), immagini (.png, .jpg, .webp, .bmp), suoni (.wav, .mp3, .ogg, .flac, .m4a) e video (.gif, .mp4, .webm, .mov): tutto diventa token da solo; per audio e video compressi il worker scarica ffmpeg la prima volta che serve. Le immagini diventano 32×32 a 256 colori, i suoni 8 kHz, le animazioni 16×16 a 4 fotogrammi al secondo.', className='small text-muted'), dcc.Dropdown(id='lm-corpus', placeholder='Scegli un testo già caricato')], md=6),
                dbc.Col([html.H5('2 · Il progetto'),
                         html.Small('Il grafo multi-concetto legge una riga di contesto per prevedere il token successivo.', className='text-muted d-block mb-2'),
                         dbc.Label('Nome del progetto'), dbc.Input(id='lm-name', value='Modello tabellare'),
                         html.Div(dbc.Input(id='lm-steps', type='number', value=1000), style={'display': 'none'})], md=6),
            ]),
            dbc.Accordion([dbc.AccordionItem([
                html.P("I valori predefiniti vanno bene per una prova. Non si possono cambiare dopo l'avvio del progetto.", className='small text-muted'),
                dbc.Row([dbc.Col([dbc.Label(label), dbc.Input(id=id, type='number', value=value, min=lo, max=hi),html.Small(TRAINING_HELP.get(id,''),className='text-muted')], md=4, className='mb-2')
                         for label,id,value,lo,hi in [('Lunghezza dei pezzi di prova (token)','lm-length',256,16,2048),
                             ('Salva il modello ogni … passi','lm-save',100,1,10000),('Pezzi di testo per ogni controllo','lm-validation',8,1,64)]]),
                html.P("Ogni riga descrive il testo già letto. Contiene i profili dei simboli vicini, "
                       "le appartenenze ai concetti, i residui e le medie del prefisso. "
                       "Il grafo stima le probabilità del prossimo simbolo.", className='small text-muted'),
                html.P("Il testo viene diviso in tre parti che non si mescolano: una per imparare, una per controllare i progressi e scegliere i pesi, una per la verifica finale. Viene conservata sempre la copia migliore.", className='small text-muted'),
                html.P("Il lavoro viene salvato ogni 5 minuti e a ogni pausa: un arresto improvviso fa perdere al massimo i passi dall'ultimo salvataggio.", className='small text-muted'),
            ], title='Impostazioni avanzate')], start_collapsed=True, className='my-3'),
            dbc.Button("Crea e avvia l'addestramento", id='lm-start', className='m-1'),
    ], title='Crea un progetto a mano, con tutte le impostazioni'),
    dbc.AccordionItem([
            html.Hr(),html.H5('6 · Verifica finale su testo mai visto'),
            html.P("Con l'apprendimento in pausa: misura la copia scelta sul testo di verifica, mai usato per imparare né per scegliere i pesi: errore, velocità di scrittura e memoria."),
            dbc.Label('Ampiezza della verifica'),
            dcc.Dropdown(id='lm-eval-profile',value='quick',clearable=False,options=[{'label':'Rapida (CPU): 4 pezzi di testo, contesti di 32 e 128 token','value':'quick'},{'label':'Contesto lungo (CPU, lenta): 1 pezzo, contesti di 128 e 1.024 token','value':'long'},{'label':'Memoria e velocità su testi lunghi (CPU, molto lenta): 512, 2.048 e 4.096 token','value':'memory'},{'label':'Ampia: richiede una GPU','value':'wide','disabled':True}]),
            html.Small('«Testi lunghi» verifica che costo e memoria di generazione restino O(1) rispetto alla lunghezza del prefisso. Oltre la lunghezza del testo di verifica il testo viene ripetuto, perché lì si misurano solo velocità e memoria.', className='text-muted d-block mb-2'),
            dbc.Button('Avvia la verifica', id='lm-evaluate', className='m-1'),
            dbc.Button('Ferma la verifica',id='lm-eval-stop',outline=True,color='warning',className='m-1'),
            dbc.Button('Scarica i risultati della verifica', id='lm-eval-download', outline=True, color='primary', className='m-1'),dcc.Download(id='lm-eval-file'),
            html.Div(id='lm-eval-status',role='status'),html.Div(id='lm-eval-view'),
    ], title='Verifica finale e memoria su testi lunghi'),
    dbc.AccordionItem([
            dbc.Accordion(id='lm-debug-accordion', children=[dbc.AccordionItem(item_id='debug', children=[html.Pre(id='lm-debug-view', style={'whiteSpace':'pre-wrap'}),
                dbc.Button('Scarica la diagnostica', id='lm-debug-download', outline=True, color='primary'), dcc.Download(id='lm-debug-file'),
                dcc.Store(id='lm-debug-data')], title='Per esperti · configurazione e registro del progetto')], start_collapsed=True),
    ], title='Per esperti: configurazione e registro'),
    dbc.AccordionItem([
            dbc.Button('Salva la chiave di recupero', id='lm-export-key', outline=True, color='secondary', className='my-2'),
            html.Div(id='lm-recovery-input'), dcc.Download(id='lm-key-download'),
            html.P('I tuoi progetti restano legati a questo browser. Per ritrovarli da un altro browser o computer salva la chiave di recupero: chi la possiede può gestirli. Non serve un account.', className='small text-muted'),
    ], title='Ritrovare i progetti da un altro browser'),
    ], start_collapsed=True, always_open=True, className='my-3', id='lm-advanced'),
])


def manual_config(corpus, name, steps, length, save_steps, validation):
    """A project of the manual form: the unified ACAN 15 tabular model."""
    return dict(corpus_id=corpus, name=name, sequence_length=int(length or 256), save_steps=int(save_steps or 100),
                protocol='controlled-v1', architecture='tabular-next', routing_profile='concept-pairs-v1', vocabulary=32000,
                validation_batches=int(validation or 8), device='auto', chat_probes=True,
                tabular_context=1_048_576, tabular_start_dim=32, tabular_feature_segments=32,
                tabular_max_concepts=0, tabular_max_tokens=0, tabular_step_rows=200_000, tabular_max_rows=0,
                tabular_decode_temperature=1.0, concept_piece=200_000)


def media_view(text, small=False):
    """Generated text with its images, sounds and animations shown, not as tokens."""
    import base64
    try:
        from acan.lm.media import parts
        pieces = parts(text or '')
    except Exception:                                   # a broken medium is still shown as text
        pieces = [('text', text or '')]
    shown = []
    for kind, value in pieces:
        if kind == 'text':
            if value.strip():
                shown.append(html.Pre(value, className='small mb-1' if small else 'mb-1', style={'whiteSpace': 'pre-wrap'}))
            continue
        data = base64.b64encode(value).decode()
        if kind == 'audio':
            shown.append(html.Audio(src='data:audio/wav;base64,'+data, controls=True, className='d-block my-1'))
        else:
            shown.append(html.Img(src=('data:image/png;base64,' if kind == 'image' else 'data:image/gif;base64,')+data,
                                  style={'imageRendering': 'pixelated', 'width': '128px' if small else '256px'}, className='d-block my-1'))
    return html.Div(shown)


def unique_name(name, jobs):
    """A new project never takes the name of an existing one: the date and time are added."""
    import datetime
    name = (name or 'Progetto').strip()
    if any(job['config'].get('name') == name for job in jobs):
        name = f"{name} · {datetime.datetime.now().strftime('%d/%m %H:%M')}"
    return name


def project_label(job, jobs):
    """Name, state and step; projects with the same name are told apart by a short code."""
    name = job['config'].get('name', 'Progetto')
    if job['progress'].get('trace_kind') == 'calibration':
        status = long_training.STATUS.get(job['status'], job['status'])
        label = f"{name} · {status} · {job['progress'].get('tokens_trained', 0):,} token letti"
    else:
        label = f"{name} · {job['status']} · passo {job['progress'].get('step', 0)}"
    if sum(other['config'].get('name') == name for other in jobs) > 1:
        label += f" · #{job['id'][:4]}"
    return label


def _verdict(gap):
    if abs(gap) <= .15:
        return 'i concetti non costano qualità a questa scala: è il risultato a favore dell\'idea', 'success'
    if gap > .15:
        return f'la compressione costa {gap:.2f} di errore rispetto all\'attenzione normale', 'warning'
    return 'i concetti risultano migliori dell\'attenzione normale: sorprendente, va ripetuto con un altro seme prima di crederci', 'info'


def openai_proxy(path):
    """The OpenAI-compatible API of the service (acan/lm/openai_api.py) at /v1 of this site.

    The request goes to the service with the client's own key (Authorization: Bearer acan-...); the service
    token of the installation is never used here. Answers are passed on as they arrive (streaming).
    """
    endpoint = os.environ.get('ACAN_LM_URL', '').rstrip('/')
    if not endpoint:
        return jsonify(error=dict(message='Il servizio dei modelli linguistici non è collegato a questa installazione.',
                                  type='server_error', param=None, code=None)), 503
    if flask_request.content_length and flask_request.content_length > 1024*1024:
        return jsonify(error=dict(message='Richiesta troppo grande.', type='invalid_request_error', param=None, code=None)), 413
    headers = {'Authorization': flask_request.headers.get('Authorization', ''), 'Content-Type': 'application/json'}
    query = ('?'+flask_request.query_string.decode()) if flask_request.query_string else ''
    body = flask_request.get_data() if flask_request.method == 'POST' else None
    try:
        upstream = urlopen(Request(f'{endpoint}/v1/{path}{query}', data=body, headers=headers, method=flask_request.method),
                           timeout=600)
    except HTTPError as exc:
        return Response(exc.read(), status=exc.code, mimetype='application/json')
    except URLError:
        return jsonify(error=dict(message='Servizio dei modelli linguistici non raggiungibile.', type='server_error',
                                  param=None, code=None)), 502
    kind = upstream.headers.get('Content-Type', 'application/json')
    if kind.startswith('text/event-stream'):
        def relay():
            with upstream:
                for line in upstream:
                    yield line
        response = Response(stream_with_context(relay()), mimetype='text/event-stream')
        response.headers['Cache-Control'] = 'no-cache'
        response.headers['X-Accel-Buffering'] = 'no'
        return response
    with upstream:
        return Response(upstream.read(), status=upstream.status, mimetype=kind.split(';')[0])


def register(app):
    long_training.register(app)
    app.server.add_url_rule('/v1/<path:path>', 'openai_proxy', openai_proxy, methods=['GET', 'POST'])

    @app.callback(Output('lm-api-created', 'children'), Output('lm-api-refresh', 'data', allow_duplicate=True),
                  Input('lm-api-create', 'n_clicks'), State('lm-workspace', 'data'), State('lm-api-name', 'value'),
                  prevent_initial_call=True)
    def create_api_key(clicks, workspace, name):
        try:
            made = backend(workspace, '/api-keys', 'POST', dict(name=name or ''))
        except ValueError as exc:
            return dbc.Alert(str(exc), color='warning'), dash.no_update
        return dbc.Alert([html.Div(f"Chiave «{made['name']}» creata. Copiala adesso: non verrà più mostrata."),
                          html.Code(made['key'], className='user-select-all')], color='success'), made['id']

    @app.callback(Output('lm-api-status', 'children'), Output('lm-api-refresh', 'data', allow_duplicate=True),
                  Input('lm-api-revoke', 'n_clicks'), State('lm-workspace', 'data'), State('lm-api-revoke-key', 'value'),
                  prevent_initial_call=True)
    def revoke_api_key(clicks, workspace, key):
        try:
            if not key:
                raise ValueError('Scegli la chiave da revocare.')
            backend(workspace, f'/api-keys/{key}/revoke', 'POST', {})
        except ValueError as exc:
            return dbc.Alert(str(exc), color='warning'), dash.no_update
        return 'Chiave revocata: i programmi che la usano non hanno più accesso.', key+':revoked'

    @app.callback(Output('lm-api-keys', 'children'), Output('lm-api-revoke-key', 'options'),
                  Input('lm-api-refresh', 'data'), Input('lm-workspace', 'data'))
    def show_api_keys(refresh, workspace):
        import datetime
        try:
            keys = backend(workspace, '/api-keys')['keys']
        except ValueError:
            return html.Small('Le chiavi compaiono quando il servizio dei modelli è collegato.', className='text-muted'), []
        if not keys:
            return html.Small('Nessuna chiave ancora.', className='text-muted'), []
        when = lambda value: datetime.datetime.fromtimestamp(value).strftime('%d/%m/%Y %H:%M') if value else '—'
        rows = [html.Tr([html.Td(item['name']), html.Td(when(item['created'])), html.Td(when(item.get('last_used'))),
                         html.Td('revocata' if item['revoked'] else 'attiva')]) for item in keys]
        table = dbc.Table([html.Thead(html.Tr([html.Th('Nome'), html.Th('Creata'), html.Th('Ultimo uso'), html.Th('Stato')])),
                           html.Tbody(rows)], size='sm', bordered=True)
        options = [dict(label=item['name'], value=item['id']) for item in keys if not item['revoked']]
        return table, options
    @app.server.post('/generative-upload/<action>')
    def upload_proxy(action):
        try:
            workspace = flask_request.headers.get('X-ACAN-Workspace')
            if action == 'begin':
                result = backend(workspace, '/corpora', 'POST', flask_request.get_json())
            elif action in ('chunk','finish'):
                identifier = flask_request.headers.get('X-Corpus-ID', '')
                if not re.fullmatch('[0-9a-f]{32}', identifier):
                    raise ValueError('Identificatore corpus non valido.')
                if action == 'chunk':
                    if flask_request.content_length is None or flask_request.content_length > 2*1024*1024:
                        raise ValueError('Chunk troppo grande.')
                    result = backend(workspace, f'/corpora/{identifier}/chunks', 'POST', flask_request.get_data(), True,
                                     {'X-Offset':flask_request.headers.get('X-Offset','0')})
                else:
                    result = backend(workspace, f'/corpora/{identifier}/finish', 'POST')
            else:
                raise ValueError('Operazione non valida.')
            return jsonify(result)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.server.post('/generative-project-export/<identifier>')
    def project_export_proxy(identifier):
        workspace = flask_request.form.get('workspace', '')
        if not re.fullmatch('[0-9a-f]{32}', identifier) or not re.fullmatch('[0-9a-f]{64}', workspace):
            return jsonify(error='Progetto o workspace non valido.'), 400
        endpoint = os.environ.get('ACAN_LM_URL', '').rstrip('/')
        token = os.environ.get('ACAN_LM_SERVICE_TOKEN', '')
        if not endpoint or not token:
            return jsonify(error='Worker non configurato.'), 400
        try:
            upstream = urlopen(Request(endpoint+f'/jobs/{identifier}/project-archive',
                headers={'Authorization':'Bearer '+token, 'X-ACAN-Workspace':workspace}), timeout=300)
        except HTTPError as exc:
            try:
                error = json.load(exc).get('error')
            except ValueError:
                error = None
            return jsonify(error=error or 'Esportazione non disponibile.'), exc.code
        except (URLError, TimeoutError):
            return jsonify(error='Worker non raggiungibile durante l’esportazione.'), 502

        def chunks():
            with upstream:
                while chunk := upstream.read(1024*1024):
                    yield chunk

        return Response(stream_with_context(chunks()), mimetype='application/zip',
                        headers={'Cache-Control':'no-store', 'Content-Disposition':'attachment; filename="acan-project.zip"'})

    @app.server.post('/generative-project-import/<action>')
    def project_import_proxy(action):
        workspace = flask_request.headers.get('X-ACAN-Workspace')
        try:
            if action == 'begin':
                return jsonify(backend(workspace, '/project-imports', 'POST', flask_request.get_json()))
            identifier = flask_request.headers.get('X-Import-ID', '')
            if action not in ('chunk', 'finish', 'cancel') or not re.fullmatch('[0-9a-f]{32}', identifier):
                raise ValueError('Trasferimento non valido.')
            path = f'/project-imports/{identifier}/{action}'
            if action == 'chunk':
                if flask_request.content_length is None or not 0 < flask_request.content_length <= 2*1024**2:
                    raise ValueError('Chunk non valido.')
                return jsonify(backend(workspace, path, 'POST', flask_request.get_data(), True,
                                       {'X-Offset':flask_request.headers.get('X-Offset', '')}))
            return jsonify(backend(workspace, path, 'POST', {}, timeout=300 if action == 'finish' else 30))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except TimeoutError:
            return jsonify(error='Tempo scaduto durante il trasferimento.'), 504

    app.clientside_callback("""function(click, workspace, job) {
        if (!click) return window.dash_clientside.no_update;
        if (!workspace || !job) return 'Scegli il progetto da esportare.';
        const frame = document.createElement('iframe');
        frame.hidden = true;
        frame.name = 'acan-project-download-'+click;
        frame.addEventListener('load', () => {
            if (frame.contentWindow.location.href === 'about:blank') return;
            try {
                const error = JSON.parse(frame.contentDocument.body.textContent).error;
                window.dash_clientside.set_props('lm-project-export-status', {children: error});
            } catch (_) {}
            frame.remove();
        });
        document.body.appendChild(frame);
        const form = document.createElement('form');
        form.hidden = true;
        form.method = 'POST';
        form.action = '/generative-project-export/'+encodeURIComponent(job);
        form.target = frame.name;
        const key = document.createElement('input');
        key.type = 'hidden'; key.name = 'workspace'; key.value = workspace;
        form.appendChild(key);
        document.body.appendChild(form);
        form.submit();
        form.remove();
        return 'Esportazione richiesta. Il file comparirà nei download del browser.';
    }""", Output('lm-project-export-status','children'), Input('lm-project-export','n_clicks'),
       State('lm-workspace','data'), State('lm-job','value'), prevent_initial_call=True)

    @app.server.get('/generative-export/<identifier>/<checkpoint>')
    def export_proxy(identifier, checkpoint):
        form = 'huggingface' if flask_request.args.get('format') == 'huggingface' else ''
        if not re.fullmatch('[0-9a-f]{32}', identifier) or not re.fullmatch('[a-z0-9-]{1,128}', checkpoint):
            return jsonify(error='Identificatore non valido.'), 400
        workspace = flask_request.headers.get('X-ACAN-Workspace', '')
        if not re.fullmatch('[0-9a-f]{64}', workspace):
            return jsonify(error='Workspace non pronto.'), 400
        endpoint = os.environ.get('ACAN_LM_URL', '').rstrip('/')
        token = os.environ.get('ACAN_LM_SERVICE_TOKEN', '')
        if not endpoint or not token:
            return jsonify(error='Worker non configurato.'), 400
        try:
            upstream = urlopen(Request(endpoint+f'/jobs/{identifier}/export?checkpoint={checkpoint}'+(f'&format={form}' if form else ''),
                headers={'Authorization':'Bearer '+token, 'X-ACAN-Workspace':workspace}), timeout=300)
        except (HTTPError, URLError):
            return jsonify(error='Export non disponibile: aggiorna il worker e verifica il checkpoint.'), 400
        def chunks():
            try:
                while True:
                    chunk = upstream.read(65536)
                    if not chunk:
                        break
                    yield chunk
            finally:
                upstream.close()
        return Response(stream_with_context(chunks()), mimetype='application/zip',
                        headers={'Cache-Control':'no-store', 'Content-Disposition':'attachment; filename="acan-model.zip"'})

    app.clientside_callback("""async function(click, workspace, job, checkpoint) {
        if (!click) return window.dash_clientside.no_update;
        if (!workspace || !job || !checkpoint) return 'Scegli un progetto e un checkpoint.';
        try {
            const response = await fetch('/generative-export/'+encodeURIComponent(job)+'/'+encodeURIComponent(checkpoint),
                {headers:{'X-ACAN-Workspace':workspace}});
            if (!response.ok) throw new Error((await response.json()).error);
            const url = URL.createObjectURL(await response.blob());
            const link = document.createElement('a'); link.href=url; link.download='acan-model-'+checkpoint+'.zip';
            document.body.appendChild(link); link.click(); link.remove(); setTimeout(()=>URL.revokeObjectURL(url),60000);
            return 'Scaricato: pesi appresi, struttura e riferimento esatto alla base. I pesi originali saranno scaricati al primo caricamento.';
        } catch(error) {return 'Export non disponibile: '+error.message;}
    }""", Output('lm-export-status','children'), Input('lm-export-model','n_clicks'),
       State('lm-workspace','data'), State('lm-job','value'), State('lm-checkpoint','value'), prevent_initial_call=True)

    app.clientside_callback("""async function(click, workspace, job, checkpoint) {
        if (!click) return window.dash_clientside.no_update;
        if (!workspace || !job || !checkpoint) return 'Scegli un progetto e un checkpoint.';
        try {
            const response = await fetch('/generative-export/'+encodeURIComponent(job)+'/'+encodeURIComponent(checkpoint)+'?format=huggingface',
                {headers:{'X-ACAN-Workspace':workspace}});
            if (!response.ok) throw new Error((await response.json()).error);
            const url = URL.createObjectURL(await response.blob());
            const link = document.createElement('a'); link.href=url; link.download='acan-huggingface-'+checkpoint+'.zip';
            document.body.appendChild(link); link.click(); link.remove(); setTimeout(()=>URL.revokeObjectURL(url),60000);
            return 'Scaricato: estrai la cartella, rileggi README.md (fonti, licenze, misure) e caricala su Hugging Face.';
        } catch(error) {return 'Export non disponibile: '+error.message;}
    }""", Output('lm-export-hf-status','children'), Input('lm-export-hf','n_clicks'),
       State('lm-workspace','data'), State('lm-job','value'), State('lm-checkpoint','value'), prevent_initial_call=True)

    app.clientside_callback('''function(tab, workspace) {
        if (tab !== 'Generative') return [window.dash_clientside.no_update, true, window.dash_clientside.no_update];
        if (!workspace) {
            const bytes = new Uint8Array(32); crypto.getRandomValues(bytes);
            workspace = Array.from(bytes, x=>x.toString(16).padStart(2,'0')).join('');
        }
        window.acanLmWorkspace = workspace;
        return [workspace, false, Date.now()];
    }''', Output('lm-workspace','data'), Output('lm-poll','disabled'), Output('lm-browser-ready','data'),
       Input('tabs','value'), State('lm-workspace','data'))

    @app.callback(Output('lm-state','data'), Output('lm-connection','children'),
                  Input('lm-poll','n_intervals'), Input('lm-refresh','n_clicks'), Input('lm-workspace','data'), Input('lm-upload-state','data'), Input('lm-active-job','data'),
                  State('lm-job','value'),
                  State('tabs','value'))
    def poll(interval, refresh, workspace, upload, active, selected, tab):
        if tab != 'Generative' or not workspace:
            return dash.no_update, dash.no_update
        try:
            state = backend(workspace, '/state?'+urlencode(dict(summary=1,selected=selected or '')))
            try:
                state['public_catalog'] = backend(workspace, '/public-corpora')
            except ValueError:
                state['public_catalog'] = {}
            if dash.ctx.triggered_id == 'lm-active-job':
                state['select_job'] = active
            capabilities = backend(workspace, '/capabilities')
            state['capabilities']=capabilities
            hardware = 'CUDA disponibile' if capabilities['cuda'] else 'CPU'
            upgrade=' Per il caricamento rapido dei progetti aggiorna anche il worker.' if 'detail_job' not in state else ''
            return state, f'Worker collegato · {hardware} · persistenza attiva · una sola operazione alla volta.'+upgrade
        except ValueError as exc:
            return None, dbc.Alert(str(exc), color='warning')

    @app.callback(Output('lm-corpus','options'), Output('lm-job','options'),
                  Output('lm-corpus','value'), Output('lm-job','value'),
                  Input('lm-state','data'), State('lm-active-job','data'),
                  State('lm-upload-state','data'), State('lm-corpus','value'), State('lm-job','value'))
    def options(state, active, upload, corpus, selected):
        if not state:
            return [], [], None, None
        corpora = [item for item in state['corpora'] if item['status']=='ready']
        corpus_ids = {item['id'] for item in corpora}
        uploaded = (upload or {}).get('id')
        chosen_corpus = corpus if corpus in corpus_ids else uploaded if uploaded in corpus_ids else None
        job_ids = {item['id'] for item in state['jobs']}
        running = next((item['id'] for item in state['jobs'] if item.get('status') in ('running', 'preparing')), None)
        chosen_job = state.get('select_job')
        if chosen_job not in job_ids:
            chosen_job = selected if selected in job_ids else (active if active in job_ids else running)
        return ([dict(label=f"{item['name']} ({item['received']/1048576:.1f} MiB)", value=item['id']) for item in corpora],
                [dict(label=project_label(item, state['jobs']),value=item['id']) for item in state['jobs']],
                chosen_corpus, chosen_job if chosen_job!=selected else dash.no_update)

    @app.callback(Output('lm-eval-profile','options'), Input('lm-state','data'))
    def available_models(state):
        cuda=(state or {}).get('capabilities',{}).get('cuda',False)
        return ([dict(label='Rapida (CPU): 4 pezzi di testo, contesti di 32 e 128 token',value='quick'),dict(label='Contesto lungo (CPU, lenta): 1 pezzo, contesti di 128 e 1.024 token',value='long'),
                 dict(label='Memoria e velocità su testi lunghi (CPU, molto lenta): 512, 2.048 e 4.096 token',value='memory'),dict(label='Ampia: 64 pezzi, contesti fino a 2.048 token' + ('' if cuda else ' · richiede una GPU'),value='wide',disabled=not cuda)])

    @app.callback(Output('lm-pause','disabled'),Output('lm-resume','disabled'),
                  Output('lm-evaluate','disabled'),
                  Input('lm-state','data'),Input('lm-job','value'))
    def allowed_actions(state,selected):
        job=next((item for item in (state or {}).get('jobs',[]) if item['id']==selected),None)
        if not job:return True,True,True
        active=job['status'] in ('queued','preparing','running','pausing')
        busy=(state or {}).get('busy',False)
        controlled=job['config'].get('protocol')=='controlled-v1'
        return (not active,active or job['status']=='completed' or busy,
                not controlled or active or busy or not job.get('snapshots'))

    @app.callback(Output('lm-public-dataset', 'options'), Output('lm-public-preset', 'options'),
                  Output('lm-public-info', 'children'), Output('lm-public-start', 'disabled'),
                  Input('lm-state', 'data'), Input('lm-public-dataset', 'value'))
    def public_info(state, selected):
        catalog = (state or {}).get('public_catalog', {})
        datasets, presets = catalog.get('datasets', []), catalog.get('presets', [])
        item = next((item for item in datasets if item['id'] == selected), None)
        description = 'Il servizio di addestramento non è collegato o va aggiornato: i testi pubblici non sono disponibili.'
        if item:
            description = html.Div([html.P(item['note']),
                html.A('Fonte del testo', href=item['source'], target='_blank', rel='noopener noreferrer'),
                html.Span(' · '), html.A(item['license'], href=item['license_url'], target='_blank', rel='noopener noreferrer'),
                html.P(f"Download: {item['bytes']/1048576:.2f} MiB; integrità verificata con SHA-256. La prova breve verifica il percorso, non certifica la qualità linguistica."),
                html.P('Worker occupato: metti in pausa il progetto attivo prima di avviare questa prova.') if state.get('busy') else None])
        return ([dict(label=item['title'], value=item['id']) for item in datasets] if datasets else dash.no_update,
                [dict(label=item['title'], value=item['id']) for item in presets] if presets else dash.no_update,
                description, not item or bool((state or {}).get('busy')))

    @app.callback(Output('lm-active-job', 'data', allow_duplicate=True),
                  Output('lm-public-status', 'children'), Output('lm-prompt', 'value'),
                  Input('lm-public-start', 'n_clicks'), State('lm-workspace', 'data'),
                  State('lm-public-dataset', 'value'), State('lm-public-preset', 'value'),
                  prevent_initial_call=True)
    def public_start(clicks, workspace, dataset, preset):
        if not clicks:
            return dash.no_update, dash.no_update, dash.no_update
        try:
            result = backend(workspace, '/public-experiments', 'POST', dict(dataset=dataset, preset=preset), timeout=90)
            return result['job']['id'], result['message'], result['prompt']
        except ValueError as exc:
            return dash.no_update, dbc.Alert(str(exc), color='warning'), dash.no_update

    @app.callback(Output('lm-active-job','data'), Output('lm-action-status','children'),
                  Input('lm-start','n_clicks'), Input('lm-pause','n_clicks'), Input('lm-resume','n_clicks'),
                  State('lm-workspace','data'), State('lm-job','value'), State('lm-corpus','value'),
                  State('lm-name','value'), State('lm-steps','value'), State('lm-length','value'), State('lm-save','value'),
                  State('lm-state','data'), State('lm-validation','value'), prevent_initial_call=True)
    def control(start, pause, resume, workspace, job, corpus, name, steps, length, save_steps, state=None, validation=8):
        try:
            action = dash.ctx.triggered_id
            if action == 'lm-start':
                name = unique_name(name, (state or {}).get('jobs', []))
                config = manual_config(corpus, name, steps, length, save_steps, validation)
                job = backend(workspace, '/jobs', 'POST', config)['id']
                backend(workspace, f'/jobs/{job}/start', 'POST')
                return job, f'Addestramento di «{name}» avviato; puoi chiudere la pagina.'
            if not job:
                raise ValueError('Seleziona un progetto.')
            backend(workspace, f"/jobs/{job}/{'pause' if action=='lm-pause' else 'start'}", 'POST')
            return job, 'Pausa richiesta: salvataggio al confine del prossimo passo completo.' if action=='lm-pause' else 'Ripresa richiesta: verrà verificato il checkpoint prima di continuare.'
        except ValueError as exc:
            return dash.no_update, str(exc)

    app.clientside_callback("""function(change, figure, previous) {
        if (!change || !figure || !figure.layout || !figure.layout.uirevision) return window.dash_clientside.no_update;
        let range = change['xaxis.range'] || [change['xaxis.range[0]'],change['xaxis.range[1]']];
        if (change['xaxis.autorange'] === true) range = null;
        else if (!range.every(Number.isFinite)) return window.dash_clientside.no_update;
        const views = Object.assign({},previous || {});
        views[figure.layout.uirevision] = range;
        while (Object.keys(views).length > 32) delete views[Object.keys(views)[0]];
        return views;
    }""",Output('lm-chart-view','data'),Input('lm-loss','relayoutData'),
       State('lm-loss','figure'),State('lm-chart-view','data'))

    @app.callback(Output('lm-history-start','value'),Input('lm-history-prev','n_clicks'),
                  Input('lm-history-next','n_clicks'),Input('lm-job','value'),State('lm-history-start','value'),prevent_initial_call=True)
    def history_navigation(previous,next_,job,start):
        if dash.ctx.triggered_id=='lm-job':return 0
        return max(0,int(start or 0)+(500 if dash.ctx.triggered_id=='lm-history-next' else -500))

    @app.callback(Output('lm-history-start','disabled'),Output('lm-history-prev','disabled'),
                  Output('lm-history-next','disabled'),Input('lm-history-mode','value'))
    def history_controls(mode):
        return (mode!='window',)*3

    @app.callback(Output('lm-inside','figure'), Output('lm-inside-box','style'),
                  Input('lm-state','data'), Input('lm-job','value'), State('lm-workspace','data'))
    def inside(state, selected, workspace):
        job = next((j for j in (state or {}).get('jobs', []) if j['id'] == selected), None)
        if job and 'detail_job' in (state or {}) and state['detail_job'] != selected:
            try:
                job = backend(workspace, f'/jobs/{selected}/view')
            except ValueError:
                pass
        trace = _normalize_trace(((job or {}).get('progress') or {}).get('network_trace') or [], job=job)
        step = math.floor(max(point[0] for point in trace) - 1e-9) if trace else 0
        figure = inside_figure(trace, uirevision=f'inside:{selected}:{step}', job=job)
        return (figure, {'display': 'block'}) if figure is not None else (go.Figure(), {'display': 'none'})

    @app.callback(Output('lm-progress','children'), Output('lm-loss','figure'),
                  Output('lm-checkpoint','options'), Output('lm-checkpoint','value'),
                  Input('lm-state','data'), Input('lm-job','value'), State('lm-checkpoint','value'),
                  Input('lm-history-mode','value'),Input('lm-history-start','value'),State('lm-workspace','data'),State('lm-chart-view','data'))
    def progress(state, selected, checkpoint, history_mode, history_start, workspace, chart_view):
        job = next((j for j in (state or {}).get('jobs',[]) if j['id']==selected), None)
        if not job:
            return 'Seleziona un progetto.', go.Figure(), [], None
        if 'detail_job' in (state or {}) and state['detail_job']!=selected:
            try:job=backend(workspace,f'/jobs/{selected}/view')
            except ValueError as exc:return dbc.Alert(str(exc),color='warning'),go.Figure(),[],None
        metrics = job['progress']
        calibration_trace = metrics.get('trace_kind') == 'calibration'
        score_label = long_training.score_label(metrics, job['status'])
        figure = go.Figure()
        history=job['history']
        history_error=None
        if history_mode=='overview' and job.get('history_view')!='full_overview':
            history_error='Il worker collegato fornisce lo storico precedente: aggiornalo per accedere all’intero percorso.'
        if history_mode=='window':
            try:history=backend(workspace,f'/jobs/{selected}/history?start={max(0,int(history_start or 0))}&end={max(0,int(history_start or 0))+499}&limit=500&plot=1')['rows']
            except ValueError as exc:history=[];history_error=str(exc)
        for key, label in [('training_nll', 'prossimo pezzo'), ('validation_nll', 'validazione')]:
            rows = [row for row in history if row.get(key) is not None
                    and (not calibration_trace or row.get('step', 0) > 0)]
            # the next piece is a different text each time: its points are not a path, so no line joins them
            mode = 'markers' if key == 'training_nll' else 'lines+markers'
            figure.add_scatter(x=[row['step'] for row in rows], y=[row[key] for row in rows], mode=mode,
                               name=f'Concetti · {label}', **({'marker': dict(size=5, opacity=.6)} if mode == 'markers' else {}))
        trace = _normalize_trace(metrics.get('network_trace') or [], job=job)
        points = [point for point in trace if len(point) <= 2 or point[2] is None]
        if calibration_trace:
            points = [point for point in points if point[0] > 0]
        if history_mode == 'window':
            start = max(0, int(history_start or 0))
            points = [point for point in points if start <= point[0] < start + 500]
        if points:
            xs, ys = _trace_segments(points)
            label = ('Calibrazione durante la crescita' if metrics.get('trace_kind') == 'calibration'
                     else 'Validazione mentre impara')
            figure.add_scatter(x=xs, y=ys, mode='lines+markers', name=label,
                               marker=dict(size=5), line=dict(width=1.5))
        figure.update_layout(title='Errore di previsione · più basso è meglio', xaxis_title='Passi', yaxis_title='NLL',uirevision=f'{selected}:{history_mode}:{history_start if history_mode=="window" else 0}',xaxis={'rangeslider':{'visible':True}})
        max_x = max([row['step'] for row in history if 'step' in row] + [point[0] for point in trace] + [0.])
        saved_range=(chart_view or {}).get(figure.layout.uirevision) if isinstance(chart_view,dict) else None
        if (isinstance(saved_range,list) and len(saved_range)==2
                and all(isinstance(v,(int,float)) and math.isfinite(v) for v in saved_range)
                and not (job.get('status') in ('running', 'preparing') and saved_range[0] <= 0.05 and max_x > saved_range[1])):
            figure.update_xaxes(range=saved_range,autorange=False)
        protected=next((item for item in job['snapshots'] if item.get('best')),None)
        baseline = metrics.get('baseline_nll')
        if protected and protected.get('validation_nll') is not None and (baseline is None or abs(protected['validation_nll'] - baseline) > 1e-6):
            figure.add_hline(y=protected['validation_nll'],line_dash='dot',line_color='purple',annotation_text='Migliore conservato',annotation_position='bottom right')
        if baseline is not None:
            figure.add_hline(y=baseline, line_dash='dash', line_color='green', annotation_text='Prima di leggere il testo', annotation_position='top left')
        position = (f"{metrics.get('tokens_trained', 0):,} token letti" if calibration_trace else
                    f"passo {metrics.get('step', 0):,} di {job['config'].get('total_steps') or 0:,}")
        text = position + ('' if calibration_trace else f" · token elaborati {metrics.get('tokens_trained', 0):,}")
        text += f" · ultimo checkpoint {job['checkpoint'] or 'ancora nessuno'}"
        detail = [dbc.Alert(history_error,color='warning') if history_error else None,html.P(text), html.P(job['error'], className='text-danger') if job['error'] else None]
        for key,label in [('training_nll','Errore sul prossimo pezzo prima di leggerlo (NLL)'),('validation_nll','NLL · ' + score_label.lower()),
                          ('validation_perplexity','Perplessità sul prossimo token'),
                          ('baseline_nll',"NLL all’inizio di questo testo"),('tokens_per_second','Velocità (token al secondo)'),
                          ('process_peak_rss_kib','Memoria massima usata (KiB)')]:
            if key == 'process_peak_rss_kib' and metrics.get(key) is not None:
                detail.append(html.P(f"Memoria massima usata: {metrics[key]/1024:,.0f} MB"))
                continue
            if metrics.get(key) is not None:
                detail.append(html.P(f"{label}: {metrics[key]:,.5g}"))
        from acan.lm.queue_options import piece_tokens
        piece = piece_tokens(job['config'], metrics.get('budget_bytes'))
        validation = metrics.get('validation_nll')
        if calibration_trace:
            detail.append(html.P('La curva segue il campione usato per scegliere i concetti e i pesi delle viste. '
                                 'La validazione del checkpoint è un punto separato.'))
        elif validation is not None and baseline is not None:
            best = protected.get('validation_nll') if protected else None
            parts = [f'Validazione ultimo passo {validation:.3f}']
            if best is not None:
                parts.append(f"migliore conservato {best:.3f}" + (f" al passo {protected['step']}" if protected.get('step') is not None else ''))
            parts.append(f'prima di leggere questo testo {baseline:.3f}')
            if validation > baseline:
                parts.append('ancora peggiore di prima di leggerlo')
            detail.append(dbc.Alert('; '.join(parts)+f'. Ogni passo legge fino a {piece:,} token del testo; l\'errore è misurato sul '
                                    'testo di validazione, che la rete non usa mai per imparare.', color='info'))
            if best is not None and validation > best + .05:
                detail.append(dbc.Alert(f'La validazione è risalita di {validation-best:.3f} rispetto al migliore mentre il training continua a scendere: '
                                        'il modello sta memorizzando il corpus. Usa il checkpoint migliore conservato.', color='warning'))
        if metrics.get('dataset'):
            data=metrics['dataset'];unique=data['tokens']['train']
            validation_tokens=min(data['tokens']['validation']//(job['config']['sequence_length']+1),job['config'].get('validation_batches',8))*job['config']['sequence_length']
            detail.append(html.P(f'Campione di validazione per controllo: {validation_tokens} token.'))
            if validation_tokens < 10000:
                detail.append(html.P('Con un campione così piccolo differenze di NLL inferiori a circa 0,15 fra progetti non sono distinguibili dal caso: '
                                     'per confrontare due modelli usare «Confronta sul test», che misura l’intero insieme di test.', className='small text-muted'))
            detail.append(html.P(f"Documenti distinti: {data['documents']}; duplicati rimossi: {data['duplicates']}; passaggi equivalenti sul training: {metrics.get('tokens_trained',0)/max(1,unique):.2f}. Il test è escluso dalla scelta dei checkpoint."))
        if metrics.get('gradient_norm') is not None:
            detail.append(html.P(f"Ampiezza dell'ultima correzione (norma del gradiente): {metrics['gradient_norm']:.5g}"))
        last_step = max((s['step'] for s in job['snapshots']), default=0)
        if not calibration_trace:
            detail.append(html.P(f'Un passo legge fino a {piece:,} token. Ultimo checkpoint passo {last_step}.',
                                 className='small text-muted'))
        available = [dict(label=("Migliore conservato · " if s.get('best') else "")+f"Passo {s['step']}"+(f" · validazione {s['validation_nll']:.3f}" if s.get('validation_nll') is not None else ""), value=s['name']) for s in job['snapshots']]
        selected_snapshot = checkpoint if checkpoint in {s['value'] for s in available} else available[0]['value'] if available else None
        # The concept model: the main numbers as tiles, its concept graph directly visible, everything else folded.
        status = {'completed': 'ha finito', 'running': 'sta imparando', 'preparing': 'prepara i token', 'paused': 'in pausa',
                  'queued': 'in partenza', 'failed': 'errore', 'created': 'in attesa'}.get(job['status'], job['status'])
        # one line: the tiles with these numbers are at step 3, for the queue that is learning
        shape = metrics.get('network') or {}
        numbers = [position]
        if metrics.get('validation_nll') is not None:
            numbers.append(f"NLL · {score_label.lower()} {metrics['validation_nll']:.3f}")
        if shape.get('layers'):
            numbers.append(f"{shape['layers']} livelli")
        head = [html.P([html.B(job['config'].get('name', 'Progetto')), f' · {status} · ' + ' · '.join(numbers)], className='mb-1'),
                html.P(job['error'], className='text-danger') if job['error'] else None]
        fold = long_training.folded('Tutti i dettagli del progetto', [item for item in detail if item is not None],
                                    'lm-project-details', 'mb-2')
        return [h for h in head if h is not None]+[fold], figure, available, selected_snapshot

    @app.callback(Output('lm-manage-status','children'),Output('lm-refresh','n_clicks',allow_duplicate=True),
                  Input('lm-rename','n_clicks'),State('lm-rename-value','value'),State('lm-workspace','data'),State('lm-job','value'),
                  State('lm-refresh','n_clicks'),prevent_initial_call=True)
    def rename_project(clicks,name,workspace,job,refresh):
        try:
            if not job:raise ValueError('Scegli prima un progetto.')
            renamed=backend(workspace,f'/jobs/{job}/rename','POST',dict(name=name or ''))
            return f"Progetto rinominato in «{renamed['config']['name']}».",(refresh or 0)+1
        except ValueError as exc:
            return str(exc),dash.no_update

    @app.callback(Output('lm-delete-confirm','displayed'),Input('lm-delete','n_clicks'),State('lm-job','value'),prevent_initial_call=True)
    def ask_delete(clicks,job):
        return bool(job)

    @app.callback(Output('lm-manage-status','children',allow_duplicate=True),Output('lm-refresh','n_clicks',allow_duplicate=True),
                  Output('lm-job','value',allow_duplicate=True),
                  Input('lm-delete-confirm','submit_n_clicks'),State('lm-workspace','data'),State('lm-job','value'),
                  State('lm-refresh','n_clicks'),prevent_initial_call=True)
    def delete_project(confirmed,workspace,job,refresh):
        try:
            if not job:raise ValueError('Scegli prima un progetto.')
            backend(workspace,f'/jobs/{job}/delete','POST',{})
            return 'Progetto eliminato.',(refresh or 0)+1,None
        except ValueError as exc:
            return str(exc),dash.no_update,dash.no_update

    @app.callback(Output('lm-storage-summary','children'),Output('lm-clean-jobs','options'),
                  Input('lm-state','data'),State('lm-workspace','data'))
    def storage_panel(state,workspace):
        if not workspace:return dash.no_update,dash.no_update
        size=long_training._bytes
        try:
            data=backend(workspace,'/storage')
        except ValueError as exc:
            return str(exc),dash.no_update
        summary=[html.B('Spazio libero sul server: '),
                 f"{size(data.get('disk_free') or 0)} di {size(data.get('disk_total') or 0)} · "
                 f"progetti {size(data.get('jobs_bytes') or 0)} · testi {size(data.get('corpora_bytes') or 0)}"]
        if (data.get('disk_free') or 0) < 1024**3:
            summary.append(html.Span(' · quasi pieno: ripulisci o elimina qualche progetto',className='text-danger'))
        options=[]
        for job in data.get('jobs') or []:
            if job['status'] in ('queued','preparing','running','pausing'):continue
            nll=job.get('validation_nll')
            copies=job.get('checkpoints') or {}
            step=f"passo {job['step']}" if job.get('step') is not None else 'non avviato'
            label=(f"{job.get('name') or job['id']} · {long_training.STATUS.get(job['status'],job['status'])} · {step}"
                   f"{'' if nll is None else f' · NLL {nll:.4f}'} · {size(job.get('bytes') or 0)}"
                   f" ({copies.get('milestone',{}).get('count',0)} milestone)")
            options.append(dict(label=label,value=job['id']))
        return html.Div(summary),options

    @app.callback(Output('lm-clean-status','children'),Output('lm-clean-jobs','value'),
                  Output('lm-clean-confirm','displayed'),
                  Input('lm-clean-prune','n_clicks'),Input('lm-clean-delete','n_clicks'),
                  Input('lm-clean-confirm','submit_n_clicks'),
                  State('lm-workspace','data'),State('lm-clean-jobs','value'),prevent_initial_call=True)
    def clean_storage(prune_clicks,delete_clicks,confirmed,workspace,chosen):
        action=dash.ctx.triggered_id
        size=long_training._bytes
        if action=='lm-clean-delete':
            if not chosen:return 'Scegli prima i progetti da eliminare.',dash.no_update,False
            return dash.no_update,dash.no_update,True
        try:
            if action=='lm-clean-prune':
                if not chosen:raise ValueError('Scegli prima i progetti da ripulire.')
                result=backend(workspace,'/storage/prune','POST',dict(job_ids=chosen,keep=1,milestones=False),timeout=120)
                skipped=f" · saltati perché in corso: {len(result['skipped'])}" if result.get('skipped') else ''
                return (f"Spazio restituito: {size(result.get('bytes') or 0)}; restano la copia migliore e l'ultima "
                        f"di ogni progetto{skipped}.",None,False)
            if action=='lm-clean-confirm' and confirmed:
                result=backend(workspace,'/storage/delete','POST',dict(job_ids=chosen or []),timeout=120)
                skipped=f" · saltati perché in corso: {len(result['skipped'])}" if result.get('skipped') else ''
                return (f"Progetti eliminati: {len(result.get('deleted') or [])} "
                        f"({size(result.get('bytes') or 0)} liberati){skipped}.",None,False)
        except ValueError as exc:
            return str(exc),dash.no_update,False
        return dash.no_update,dash.no_update,False

    @app.callback(Output('lm-evaluation-id','data'),Output('lm-eval-status','children'),
                  Input('lm-evaluate','n_clicks'),State('lm-workspace','data'),State('lm-job','value'),
                  State('lm-checkpoint','value'),State('lm-eval-profile','value'),prevent_initial_call=True)
    def start_evaluation(clicks,workspace,job,checkpoint,profile):
        try:
            if not job or not checkpoint:raise ValueError('Seleziona progetto e checkpoint.')
            budgets={'quick':dict(max_batches=4,context_lengths=[32,128],new_tokens=8),'long':dict(max_batches=1,context_lengths=[128,1024],new_tokens=4),
                     'memory':dict(max_batches=1,context_lengths=[512,2048,4096],new_tokens=8),'wide':dict(max_batches=64,context_lengths=[128,512,2048],new_tokens=16)}
            if profile not in budgets:raise ValueError('Budget del confronto non valido.')
            result=backend(workspace,f'/jobs/{job}/evaluate','POST',dict(checkpoint=checkpoint,**budgets[profile]))
            return result['id'],'Confronto avviato nel worker: nessun peso viene aggiornato.'
        except ValueError as exc:
            return None,str(exc)

    @app.callback(Output('lm-eval-status','children',allow_duplicate=True),Input('lm-eval-stop','n_clicks'),
                  State('lm-evaluation-id','data'),State('lm-workspace','data'),prevent_initial_call=True)
    def stop_evaluation(clicks,identifier,workspace):
        if not identifier:return 'Nessun confronto selezionato.'
        try:
            backend(workspace,f'/evaluations/{identifier}/cancel','POST',{})
            return 'Arresto richiesto: attendo la fine del calcolo corrente, senza modificare i pesi.'
        except ValueError as exc:return str(exc)

    @app.callback(Output('lm-eval-view','children'),Output('lm-evaluation-report','data'),
                  Input('lm-poll','n_intervals'),Input('lm-evaluation-id','data'),Input('lm-job','value'),
                  State('lm-workspace','data'))
    def evaluation_status(interval,identifier,job,workspace):
        if not identifier or not workspace:return '',None
        try:
            value=backend(workspace,'/evaluations/'+identifier)
            if value['job']!=job:return '',None
            if value['status']=='cancelled':return 'Confronto annullato.',None
            if value['status']=='failed':return dbc.Alert(value['error'],color='warning'),None
            if value['status']!='completed':return 'Confronto in corso…',None
            report=value['result'];rows=[]
            q=report['records']['selected_checkpoint']['quality']
            rows.append(html.Tr([html.Td('Checkpoint selezionato'),html.Td(f"{q['nll']:.4f}"),html.Td(f"{q['perplexity']:.2f}" if q['perplexity'] is not None else 'non finita'),
                html.Td(f"{q['token_accuracy']:.1%}" if q.get('token_accuracy') is not None else '—'),html.Td(q['tokens'])]))
            for kind,value in (q.get('by_kind') or {}).items():      # the error of text, images and videos, audio apart
                rows.append(html.Tr([html.Td(f'   di cui {kind} ({value["share"]:.0%} dei token)',className='small'),
                    html.Td(f"{value['nll']:.4f}",className='small'),html.Td(f"{math.exp(value['nll']):.2f}" if value['nll']<700 else '—',className='small'),
                    html.Td(''),html.Td('')]))
            table=dbc.Table([html.Thead(html.Tr([html.Th(x) for x in ['Modello','Errore (NLL) ↓','Perplessità ↓','Parola successiva indovinata ↑','Token di verifica']])),html.Tbody(rows)],responsive=True,bordered=True,size='sm')
            speed=[html.Li(f"Testo di {item['prompt_tokens']} token: lettura {item['prefill_tokens_per_second']:,.0f} token al secondo, "
                           f"scrittura {item['decode_tokens_per_second']:,.1f}; memoria di lettura {item['cache']['total']/1024:,.0f} KB")
                   for item in report['records']['selected_checkpoint']['performance']]
            return [table,html.P('Velocità e memoria della rete a concetti:', className='mb-1'),html.Ul(speed)],report
        except ValueError as exc:return str(exc),None

    @app.callback(Output('lm-eval-file','data'),Input('lm-eval-download','n_clicks'),
                  State('lm-evaluation-report','data'),prevent_initial_call=True)
    def download_evaluation(clicks,report):
        return dict(content=json.dumps(report,indent=2),filename='acan-lm-comparison.json') if report else dash.no_update

    @app.callback(Output('lm-debug-view','children'),Output('lm-debug-data','data'),
                  Input('lm-debug-accordion','active_item'),Input('lm-job','value'),State('lm-workspace','data'))
    def debug_project(opened,job,workspace):
        if opened != 'debug':                                # read only when opened: the report can be megabytes
            return '',None
        if not job or not workspace:
            return 'Seleziona un progetto.',None
        try:
            report=backend(workspace,f'/jobs/{job}/diagnostics')
            return json.dumps(report,indent=2,ensure_ascii=False),report
        except ValueError as exc:
            return str(exc),None

    @app.callback(Output('lm-debug-file','data'),Input('lm-debug-download','n_clicks'),
                  State('lm-debug-data','data'),prevent_initial_call=True)
    def download_debug(clicks,report):
        return dict(content=json.dumps(report,indent=2,ensure_ascii=False),filename='acan-lm-diagnostics.json') if report else dash.no_update

    @app.callback(Output('lm-generation-id','data'), Output('lm-generation-status','children'),
                  Input('lm-generate','n_clicks'), State('lm-workspace','data'), State('lm-job','value'),
                  State('lm-checkpoint','value'), State('lm-prompt','value'), State('lm-new-tokens','value'),
                  State('lm-full-length','value'), State('lm-chat','value'), prevent_initial_call=True)
    def start_generation(click, workspace, job, checkpoint, prompt, count, full_length=True, chat=False):
        try:
            if not job or not checkpoint:
                raise ValueError('Seleziona progetto e checkpoint, poi metti in pausa il training.')
            request = dict(checkpoint=checkpoint,prompt=prompt,max_new_tokens=count)
            if chat:
                request['chat'] = True
            elif full_length:
                request['full_length'] = True
            result = backend(workspace, f'/jobs/{job}/generate', 'POST', request)
            return result['id'], 'Generazione avviata dal checkpoint selezionato.'
        except ValueError as exc:
            return None, str(exc)

    @app.callback(Output('lm-output','children'), Output('lm-generation-metrics','children'),
                  Input('lm-poll','n_intervals'), Input('lm-generation-id','data'), Input('lm-job','value'), State('lm-workspace','data'))
    def generation_status(interval, generation, selected, workspace):
        if not generation or not workspace:
            return '', []
        try:
            item = backend(workspace, '/generations/'+generation)
            if item['job'] != selected:
                return '', []
            if item['status'] == 'failed':
                return item['error'], []
            if item['status'] != 'completed':
                return 'Generazione in corso…', []
            result = item['result']
            description = f"Copia del passo {result['step']} · {result['generated_tokens']} token scritti · {result['tokens_per_second']:.1f} token al secondo"
            levels = result.get('concepts_per_level') or []
            memory = ("Concetti per livello: " + ' · '.join(f'{count:,}' for count in levels) + ". "
                      "Le appartenenze descrivono il contesto prima della scelta del token.")
            detail = []
            for step in result.get('explanations') or ():
                level = step['levels'][0]
                lit = ', '.join(f"{v['id']} {v['membership']:.1%}" for v in level.get('lit', ()))
                detail.append(html.Li(f"«{step.get('word', step['token'])}» · {lit}"))
            return media_view(result['text']), [html.P(description), html.P(memory),
                html.Details([html.Summary('Appartenenze per token'), html.Ol(detail)]) if detail else None]
        except ValueError as exc:
            return str(exc), []

    @app.callback(Output('lm-key-download','data'), Input('lm-export-key','n_clicks'), State('lm-workspace','data'), prevent_initial_call=True)
    def export_key(click, workspace):
        if not workspace:
            return dash.no_update
        return dict(content=json.dumps({'acan_lm_workspace':workspace}), filename='acan-lm-recovery-key.json')
