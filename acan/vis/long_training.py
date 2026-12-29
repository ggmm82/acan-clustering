"""The long training of the concept language model: data, learning queue, answers while it learns.

The page drives the generative worker
through the same ``backend`` helper as the rest of the generative tab, and reads the projects from
``lm-state``, which that tab refreshes every five seconds.
"""
import math

import dash
import numpy as np
from dash import Input, Output, State, dcc, html
import dash_bootstrap_components as dbc



from acan.lm.queue_options import piece_tokens


def _effective_piece(config, progress=None):
    return piece_tokens(config, (progress or {}).get('budget_bytes'))


def backend(*args, **kwargs):
    """The generative tab's connection to the worker (looked up at call time, so tests can replace it)."""
    from . import generative
    return generative.backend(*args, **kwargs)

STATUS = {'created': 'in attesa', 'queued': 'in partenza', 'preparing': 'prepara i token', 'running': 'sta imparando',
          'pausing': 'si sta fermando', 'paused': 'in pausa', 'completed': 'appreso', 'failed': 'errore',
          'interrupted': 'interrotto (riprende da solo se previsto)'}
QUEUE_NAME = 'Modello tabellare'
TABULAR_CONTEXTS = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)
TABULAR_DIMS = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
TABULAR_SEGMENTS = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def profile(cuda, size=None):
    """The settings of the tabular language model: text windows as rows, next-token prediction.
    ``size`` is accepted for earlier callers and ignored."""
    return dict(protocol='controlled-v1', architecture='tabular-next', routing_profile='concept-pairs-v1', vocabulary=32000,
                validation_batches=16, save_seconds=300, device='auto',
                chat_probes=True, auto_resume=True, sequence_length=256,
                tabular_context=1_048_576, tabular_start_dim=32, tabular_feature_segments=32,
                tabular_max_concepts=0, tabular_max_tokens=0, tabular_step_rows=200_000, tabular_max_rows=0,
                tabular_decode_temperature=1.0, concept_piece=200_000)


def reading(progress):
    """What the queue knows of the tokens of its text once they are ready (profile and vocabulary); empty before.
    Saved projects of earlier versions kept it under another name."""
    progress = progress or {}
    return progress.get('reading') or progress.get('graft') or {}


def queues(jobs):
    """Learning queues of the workspace: {id: items in order}."""
    found = {}
    for job in jobs:
        series = job['config'].get('series') or {}
        if series.get('variant') == 'queue':
            found.setdefault(series['id'], []).append(job)
    return {key: sorted(items, key=lambda job: job['config']['series']['order']) for key, items in found.items()}


def current_item(items):
    """The item that is learning now, or the next one to learn, or the last learned."""
    for wanted in (('queued', 'preparing', 'running', 'pausing'), ('paused', 'interrupted', 'failed'), ('created',)):
        found = [job for job in items if job['status'] in wanted]
        if found:
            return found[0]
    return items[-1] if items else None


def queue_table(items):
    rows = []
    for job in items:
        progress = job['progress'] or {}
        total = job['config']['total_steps'] if job['config'].get('passes') is None or job['checkpoint'] else None
        step = progress.get('step', 0)
        if job['status'] == 'completed':
            share = 100
        elif job['status'] == 'created' or not job['checkpoint']:
            share = 0
        else:
            share = 100*step/max(job['config']['total_steps'], 1)
        label = '—' if job['status'] == 'created' else f"passo {step:,} di {job['config']['total_steps']:,}" if total else f'passo {step:,}'
        structure = progress.get('structure') or {}
        if tabular_progress(progress) and structure and job['status'] in ('queued', 'preparing', 'running', 'pausing'):
            phase = structure.get('phase')
            done, piece = int(structure.get('done') or 0), int(structure.get('piece') or 0)
            if phase == 'tokens':
                label = f"tokenizzazione: {done:,} token · letti {int(structure.get('read_offset') or 0)/1048576:,.1f} MB"
            elif phase == 'reading':
                label = f'lettura testo: {int(structure.get("read_offset") or 0)/1048576:,.1f} MB'
            elif phase == 'document':
                label = f"documento letto ({int(structure.get('document_bytes') or 0)/1048576:,.1f} MB): tokenizzazione"
            elif phase == 'network' and piece > 0:
                sub_frac = min(1.0, max(0.0, done / piece))
                if total:
                    share = 100 * min(float(total), step + sub_frac) / max(total, 1)
                sub_txt = (f", blocco {structure['sub_step']}/{structure['sub_total']}"
                           if structure.get('sub_total') and int(structure['sub_total']) > 1 else '')
                label = f"passo {step + 1:,} di {total:,}: {done:,} di {piece:,} token ({100 * sub_frac:.0f}%{sub_txt})" if total else f"{done:,} di {piece:,} token"
            elif phase == 'profiles':
                label = f'profili dei simboli · {done:,} di {piece:,} token letti'
            elif phase in ('scale', 'levels', 'learn', 'head'):
                names = {'scale': 'scala', 'levels': 'strati del grafo', 'learn': 'lettura e statistiche',
                         'head': 'conteggio della testa'}
                frac = min(1.0, max(0.0, done / max(piece, 1))) if piece else 0.0
                if phase == 'scale':
                    share = 2.0 * frac
                elif phase == 'levels':
                    share = 2.0
                elif phase == 'learn':
                    share = 2.0 + 96.0 * frac
                else:
                    share = 98.0 + 1.5 * frac
                if piece:
                    label = f"{names[phase]}: {done:,} di {piece:,} righe"
                elif done:
                    label = f"{names[phase]}: {done:,} righe"
                else:
                    label = names[phase]
            else:
                label = f"{phase or 'addestramento'}: {done:,} di {piece:,} righe"
        best = progress.get('best_validation_nll')
        error = progress.get('validation_nll')
        rows.append(html.Tr([
            html.Td(job['config']['series']['order']+1), html.Td(job['config']['series'].get('label', '')),
            html.Td(STATUS.get(job['status'], job['status']), className='text-danger' if job['status'] == 'failed' else ''),
            html.Td([dbc.Progress(value=share, label=f'{share:.0f}%', style={'height': '18px'}, className='mb-1'), html.Small(label)]),
            html.Td('—' if error is None else f"{error:.3f}" + ('' if best is None else f" (migliore {best:.3f})")),
        ]))
    return dbc.Table([html.Thead(html.Tr([html.Th('#'), html.Th('Testo'), html.Th('Stato'), html.Th('Avanzamento'),
                                          html.Th('Errore su testo mai visto ↓')])), html.Tbody(rows)],
                     bordered=True, size='sm', responsive=True)


def folded(title, children, key, class_name='mt-2'):
    """A fold the page redraws every few seconds: it stays open or closed as the reader left it."""
    return dbc.Accordion([dbc.AccordionItem(children, title=title, item_id=key+'-item')], id=key, start_collapsed=True,
                         persistence=True, persistence_type='session', className=class_name)


def answers_view(entries, job=None):
    if not entries:
        return html.P('Ancora nessuna risposta: compaiono dal primo rilevamento live e si aggiornano ogni 1M di token (oltre che al salvataggio finale).', className='small text-muted')
    first, last = entries[0], entries[-1]
    def when(entry, lead=''):
        return f"righe {entry['rows']:,}" if entry.get('rows') else f"{lead}passo {entry.get('step', 0):,}"
    header = (f"Ultimo salvataggio: {when(last)}"
              + ('' if last.get('validation_nll') is None else f" · errore sul riferimento {last['validation_nll']:.3f}")
              + (f" · confronto con {when(first, 'il ')}" if len(entries) > 1 else ''))
    rows = []
    for index, item in enumerate(last['answers']):
        before = first['answers'][index]['answer'] if len(entries) > 1 and index < len(first['answers']) else None
        from .generative import media_view
        how = (dbc.Button('Come l\'ha scritta', id={'type': 'lm-answer-open', 'index': f'{job}|{index}'}, size='sm',
                          outline=True, color='primary') if job else None)
        rows.append(html.Tr([html.Td(item['question']),
                             html.Td(media_view(before or '—', small=True)),
                             html.Td([media_view(item['answer'] or '(nessuna risposta)', small=True), how])]))
    history = [html.Li(when(entry) + ('' if entry.get('validation_nll') is None else f": {entry['validation_nll']:.3f}"))
               for entry in entries[-10:]]
    return html.Div([html.P(header, className='small'),
                     dbc.Table([html.Thead(html.Tr([html.Th('Domanda'), html.Th('Prima'), html.Th('Adesso')])), html.Tbody(rows)],
                               bordered=True, size='sm', responsive=True),
                     folded('Errore sul riferimento agli ultimi salvataggi', html.Ul(history, className='small'),
                            'lm-long-answers-history')])


def _word(words, j):
    return (words[j].replace('\n', '⏎') if 0 <= j < len(words) else '?').strip() or '·'


def answer_node(path, key):
    """A node of the walk through how an answer was written: its title, what was measured there and the nodes it
    leads to, each (key, label, weight 0-1). Keys: token:p, level:p:l, view:p:l:h, concept:id, word:j, memory:p."""
    words, steps = path['words'], {step['position']: step for step in path['steps']}
    names = path.get('names') or {}
    kind, _, rest = key.partition(':')
    parts = rest.split(':')
    if kind == 'token':
        step = steps[int(parts[0])]; pos = step['position']
        near = [(f"level:{pos}:{level['level']}", f"strato {level['level']}: direbbe «{(level.get('says') or [('?', 0)])[0][0].strip()}»",
                 min(1., abs(level.get('effect') or 0) / 5)) for level in step['levels']]
        near.append((f'memory:{pos}', 'memoria del documento', step['memory']['weight']))
        text = (f"«{_word(words, pos)}», scritto con probabilità {math.exp(step['logp']):.0%}. Viene dagli strati della rete e dalla "
                f"memoria del documento: il peso accanto a ogni strato è quanto la probabilità scende chiudendolo.")
        return f"«{_word(words, pos)}»", text, near
    if kind == 'level':
        pos, l = int(parts[0]), int(parts[1]); level = steps[pos]['levels'][l - 1]
        says = ', '.join(f"«{t.strip() or t}» {q:.0%}" for t, q in level.get('says', []))
        effect = level.get('effect')
        near = [(f"view:{pos}:{l}:{n + 1}", f"vista {n + 1} → concetto {view['id']}", view['membership'])
                for n, view in enumerate(level.get('lit', []))]
        text = (f"Dopo lo strato {l} la rete direbbe: {says}. "
                + ('' if effect is None else f"Chiudendolo, la probabilità del token {'scende' if effect >= 0 else 'sale'} di "
                   f"{abs(effect):.2f} in log. ")
                + 'Ogni vista dello strato cade in un concetto e guarda alcune parole.')
        return f'Strato {l}', text, near
    if kind == 'view':
        pos, l, h = int(parts[0]), int(parts[1]), int(parts[2]); view = steps[pos]['levels'][l - 1]['lit'][h - 1]
        near = [(f"concept:{view['id']}", f"concetto {view['id']}", view['membership'])]
        near += [(f'word:{j}', f'«{_word(words, j)}»', weight) for j, weight in view.get('looked', [])]
        text = (f"La posizione cade nel concetto {view['id']} ({view['membership']:.0%}) e guarda le parole: "
                + (', '.join(f"«{_word(words, j)}» {w:.0%}" for j, w in view.get('looked', [])) or 'nessuna in particolare') + '.')
        return f'Vista {h} dello strato {l}', text, near
    if kind == 'concept':
        cid = rest
        held = next(([j for j, _ in view.get('held', [])] for step in path['steps'] for level in step['levels']
                     for view in level.get('lit', []) if view['id'] == cid), [])
        lit = [step['position'] for step in path['steps'] if any(view['id'] == cid for level in step['levels']
                                                                 for view in level.get('lit', []))]
        near = [(f'token:{p}', f'token «{_word(words, p)}»', 1.) for p in lit if p in steps]
        name = names.get(cid)
        text = ((f'Nel grafo dei concetti: {name}. ' if name else '')
                + (f"Le parole di questo testo che gli appartengono di più: {', '.join(f'«{_word(words, j)}»' for j in held)}. " if held else '')
                + 'Qui accanto i token della risposta in cui si accende.')
        return f'Concetto {cid}', text, near
    if kind == 'word':
        j = int(parts[0]); near = []
        for step in path['steps']:
            used = max([w for level in step['levels'] for view in level.get('lit', []) for jj, w in view.get('looked', []) if jj == j]
                       + [w for jj, w in step['memory']['sources'] if jj == j] + [0])
            if used > .05:
                near.append((f"token:{step['position']}", f"token «{_word(words, step['position'])}»", used))
        where = 'della domanda' if j < path['prompt_length'] else 'della risposta'
        return f'Parola «{_word(words, j)}»', f'Una parola {where}. Qui accanto i token che l\'hanno letta o copiata.', near
    if kind == 'memory':
        pos = int(parts[0]); memory = steps[pos]['memory']
        near = [(f'word:{j}', f'«{_word(words, j)}»', w) for j, w in memory['sources']]
        text = (f"La memoria del documento pesa {memory['weight']:.0%} su questo token: copia la parola che seguiva i punti del "
                'testo più simili a quello attuale. Qui accanto le parole da cui copia.')
        return 'Memoria', text, near
    raise KeyError(key)


def token_graph(path, pos, current=None):
    """The way to one written token, left to right: the words read (of the question and of the answer so far), the
    concept each view of every layer falls into, and the token; the document memory beside. A click on a node opens it."""
    import plotly.graph_objects as go
    words, step = path['words'], next(s for s in path['steps'] if s['position'] == pos)
    levels = step['levels']
    read = {}
    for level in levels:
        for view in level.get('lit', []):
            for j, w in view.get('looked', []):
                read[j] = max(read.get(j, 0.), w)
    for j, w in step['memory']['sources']:
        read[j] = max(read.get(j, 0.), w)
    shown = sorted(sorted(read, key=lambda j: -read[j])[:12])            # in the order of the text
    nodes, edges = {}, []                                                 # key -> (x, y, label, hover, kind)
    for n, j in enumerate(shown):
        where = 'domanda' if j < path['prompt_length'] else 'risposta'
        nodes[f'word:{j}'] = (0, 1 - 2 * (n + .5) / max(len(shown), 1), f'«{_word(words, j)}»', f'parola della {where}', 'word')
    names = path.get('names') or {}
    for l, level in enumerate(levels, 1):
        lit = level.get('lit', [])
        for h, view in enumerate(lit, 1):
            key = f'view:{pos}:{l}:{h}'
            nodes[key] = (l, 1 - 2 * (h - .5) / max(len(lit), 1), view['id'],
                          f"strato {l}, vista {h}: concetto {view['id']} ({view['membership']:.0%})"
                          + (f"<br>{names[view['id']]}" if view['id'] in names else ''), 'concept')
            for j, w in view.get('looked', []):
                if f'word:{j}' in nodes:
                    edges.append((f'word:{j}', key, w, 'read'))
            if l > 1 and h <= len(levels[l - 2].get('lit', [])):
                edges.append((f'view:{pos}:{l - 1}:{h}', key, view['membership'], 'down'))
    last = len(levels) + 1
    nodes[f'token:{pos}'] = (last, 0., f'«{_word(words, pos)}»', f"token scritto, probabilità {math.exp(step['logp']):.0%}", 'token')
    nodes[f'memory:{pos}'] = (last - .5, -.9, 'memoria', f"memoria del documento: pesa {step['memory']['weight']:.0%}", 'memory')
    for h, view in enumerate(levels[-1].get('lit', []) if levels else [], 1):
        edges.append((f'view:{pos}:{len(levels)}:{h}', f'token:{pos}', view['membership'] * (1 - step['memory']['weight']), 'out'))
    edges.append((f'memory:{pos}', f'token:{pos}', step['memory']['weight'], 'out'))
    for j, w in step['memory']['sources']:
        if f'word:{j}' in nodes:
            edges.append((f'word:{j}', f'memory:{pos}', w, 'copy'))
    colors = dict(read='rgba(44,111,187,.45)', down='rgba(120,120,120,.45)', out='rgba(231,111,81,.6)', copy='rgba(42,157,143,.6)')
    figure = go.Figure()
    for a, b, w, kind in edges:
        (xa, ya), (xb, yb) = nodes[a][:2], nodes[b][:2]
        figure.add_scatter(x=[xa, xb], y=[ya, yb], mode='lines', hoverinfo='skip', showlegend=False,
                           line=dict(width=.5 + 6 * max(0., min(1., w)), color=colors[kind]))
    fill = dict(word='#2c6fbb', concept='#6c757d', token='#e76f51', memory='#2a9d8f')
    keys = list(nodes)
    figure.add_scatter(x=[nodes[k][0] for k in keys], y=[nodes[k][1] for k in keys], mode='markers+text', showlegend=False,
                       text=[nodes[k][2] for k in keys], hovertext=[nodes[k][3] for k in keys], hoverinfo='text', customdata=keys,
                       textposition=['middle left' if nodes[k][4] == 'word' else 'middle right' if nodes[k][4] == 'token'
                                     else 'top center' for k in keys],
                       marker=dict(size=[22 if k == current else 14 for k in keys],
                                   color=[fill[nodes[k][4]] for k in keys],
                                   line=dict(width=[3 if k == current else 0 for k in keys], color='#000')))
    ticks = ['parole lette'] + [f'strato {l}' for l in range(1, len(levels) + 1)] + ['token scritto']
    figure.update_layout(height=460, margin=dict(l=90, r=90, t=30, b=10), clickmode='event', plot_bgcolor='white',
                         xaxis=dict(tickvals=list(range(len(ticks))), ticktext=ticks, side='top', showgrid=False, zeroline=False,
                                    range=[-.6, len(ticks) - .4]),
                         yaxis=dict(visible=False, range=[-1.1, 1.1]), uirevision=f'{pos}')
    return figure


def answer_walk_view(data, walk):
    """How an answer was written, as a walk: (the answer's tokens above, the graph from the question to the token
    or None, the trail and the open node below)."""
    if not data or not walk:
        return None, None, None
    paths = data.get('paths') or []
    index = walk.get('question', 0)
    if index >= len(paths) or not paths[index]:
        return dbc.Alert('Questo modello non ha il percorso delle risposte: compare al prossimo salvataggio.', color='info',
                         className='small py-2'), None, None
    path, trail = paths[index], walk.get('trail') or []
    words = path['words']
    current = trail[-1] if trail else None
    tokens = [dbc.Button(_word(words, step['position']), id={'type': 'lm-walk-go', 'index': f"token:{step['position']}"},
                         size='sm', className='me-1 mb-1', color='primary',
                         outline=current != f"token:{step['position']}") for step in path['steps']]
    body = [html.Div([html.B(f"Domanda: {data['questions'][index]}"), html.Span(f" · salvataggio del passo {data['step']:,}", className='text-muted'),
                      dbc.Button('Chiudi', id={'type': 'lm-walk-go', 'index': 'close'}, size='sm', color='link', className='ms-2')]),
            html.Div('Risposta, token per token: clicca un token per vedere da dove viene.', className='small text-muted mt-1'),
            html.Div(tokens, className='mb-2')]
    figure, detail = None, None
    if current:
        crumbs = []
        for n, key in enumerate(trail):
            crumbs.append(dbc.Button(answer_node(path, key)[0], id={'type': 'lm-walk-back', 'index': n}, size='sm', color='secondary',
                                     outline=n != len(trail) - 1, className='me-1 mb-1'))
            if n < len(trail) - 1:
                crumbs.append(html.Span('›', className='me-1'))
        title, text, near = answer_node(path, current)
        links = [dbc.Button(f'{label} · {weight:.0%}', id={'type': 'lm-walk-go', 'index': key}, size='sm', outline=True,
                            color='secondary', className='me-1 mb-1') for key, label, weight in near]
        pos = int(trail[0].split(':')[1])
        body.append(html.Div('Dalla domanda al token: le parole lette (blu), il concetto in cui cade ogni vista di ogni strato '
                             '(grigio), la memoria del documento (verde) e il token scritto (arancio). Lo spessore è quanto ha '
                             'pesato; un clic su un nodo lo apre qui sotto.', className='small text-muted'))
        figure = token_graph(path, pos, current)
        detail = html.Div([html.Div(crumbs), dbc.Card(dbc.CardBody([html.H6(title), html.P(text, className='small mb-2'),
                                                                    html.Div(links or html.Span('Nessun passo oltre.', className='small text-muted'))]),
                                                      className='mb-2')])
    return html.Div(body, className='mt-2'), figure, detail


def _bytes(value):
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if abs(value) < 1024 or unit == 'TB':
            return f'{value:,.1f} {unit}' if unit != 'B' else f'{value:,.0f} B'
        value /= 1024


def _tile(title, value, note=None):
    return dbc.Col(dbc.Card(dbc.CardBody([html.Div(title, className='small text-muted'), html.Div(value, className='fs-5 fw-semibold'),
                                          html.Div(note, className='small text-muted') if note else None], className='py-2')),
                   xs=6, md=4, className='mb-2')


def structure_progress(learning):
    """How far the structure is (0 to 1) and the seconds left, estimated from the time so far.

    The scales are the steps; inside a scale the concepts are joined from ``start`` down to one, each
    round joining a share of them, so the part done is the share of the way on a logarithmic scale.
    """
    if 'part_permille' in learning:                      # computed where it is learned, never going back
        part = min(max(learning['part_permille']/1000, 0.), 1.)
        seconds = learning.get('seconds') or 0.
        return part, (seconds*(1-part)/part if part > .02 else None)
    steps, done = max(learning.get('steps') or 1, 1), max((learning.get('step') or 1)-1, 0)
    inside = 0.
    if learning.get('phase') in ('subconcepts', 'readings'):
        inside = 1.
    elif 'inside_permille' in learning:
        inside = learning['inside_permille']/1000
    elif learning.get('start', 0) > 1:
        inside = 1-np.log(max(learning.get('concepts', 1), 1))/np.log(learning['start'])
    part = min(max((done+inside)/steps, 0.), 1.)
    seconds = learning.get('seconds') or 0.
    return part, (seconds*(1-part)/part if part > .02 else None)


def _by_kind(by_kind):
    """The error of each kind of token, when there is more than one: text apart from images, videos and audio."""
    shown = {kind: value for kind, value in (by_kind or {}).items() if kind != 'segni del dialogo'}
    if len(shown) < 2:
        return ''
    return ' · per tipo: ' + ', '.join(f"{kind} {value['nll']:.2f} ({value['share']:.0%} dei token)" for kind, value in shown.items())


def _concepts_used_tile(used, shape, threshold=0):
    """How many of its concepts each layer actively uses (holding at least a tenth of a uniform share)."""
    if not used:
        return _tile('Concetti usati', '—', 'si misura sui dati elaborati, livello per livello')
    have = [concepts for _, concepts in (shape or {}).get('groups', [])]
    parts = [f'{u:.0f} di {have[i]}' if i < len(have) else f'{u:.0f}' for i, u in enumerate(used)]
    note = 'concetti con massa attiva per livello (almeno un decimo della quota uniforme)'
    return _tile('Concetti usati', ' · '.join(parts), note)


def _layers_tile(gates, threshold=0):
    """Effective entropic coverage exp(H)/K of every level in the residual hierarchy."""
    if not gates:
        return _tile('Strati', '—', 'copertura entropica dei livelli, aggiornata mentre impara')
    note = 'copertura entropica effettiva exp(H)/K per livello (1.00 = piena distribuzione)'
    if len(gates) > 1:
        before = sum(gates[:-1]) / len(gates[:-1])
        share = 100 * gates[-1] / before if before > 0 else 100.
        note += f" · l'ultimo è al {share:.0f}% della media degli altri"
    return _tile('Strati', ' · '.join(f'{g:.2f}' for g in gates), note)


def _network_details(shape):
    if all(heads == 1 for heads, _ in shape['groups']):
        levels_txt = ' → '.join(f'{concepts:,}' for _, concepts in shape['groups']) or '—'
        return f"{shape['dim']} coordinate multi-scala · concetti per livello: {levels_txt} · {shape['parameters']:,} parametri"
    groups = ', '.join(f'{heads}×{concepts}' for heads, concepts in shape['groups'])
    return f"{shape['dim']} coordinate · {groups} · {shape['parameters']:,} parametri"


def _ema_span(lam):
    lam = float(lam)
    if not 0.0 < lam < 1.0:
        return 0.0, 0.0
    rate = -math.log(lam)
    return 1.0 / rate, math.log(2.0) / rate


def context_reach(shape, config):
    """Translate the encoder's columns into how far back it reads and how wide it is."""
    config = config or {}
    if not shape or not shape.get('dim'):
        return dict(ready=False)
    dim = int(shape.get('dim') or 0)
    lags = sorted({int(x) for x in (shape.get('lag_offsets') or []) if int(x) >= 0})
    decays = [float(x) for x in (shape.get('decays') or [])]
    channels = len(lags) + len(decays)
    if channels <= 0:
        return dict(ready=False)
    per_channel = int(shape.get('embed_dim') or 0)
    if per_channel <= 0:
        per_channel = int(dim // channels) if channels else int(config.get('concept_start_dim') or 0)
    per_channel = max(1, per_channel)
    max_channels = int(shape.get('max_channels') or 0)
    if max_channels <= 0:
        max_dim = int(config.get('concept_max_dim') or 0)
        max_channels = max(1, max_dim // per_channel) if max_dim > per_channel else 8
    spans = [(lam,) + _ema_span(lam) for lam in decays]
    longest = max([span[1] for span in spans] or [0.0])
    return dict(
        ready=True, dim=dim, lags=lags, decays=decays, channels=channels, per_channel=per_channel,
        exact=max(lags) if lags else 0, spans=spans, longest=longest,
        max_channels=max_channels, max_width=max_channels * per_channel,
        max_lag=int(shape.get('max_lag') or 5), remaining=max(0, max_channels - channels),
        lex_orders=int(shape.get('lex_orders') or 0), lex_bytes=int(shape.get('lex_bytes') or 0),
        lex_caps=list(shape.get('lex_caps') or []), lex_top_m=list(shape.get('lex_top_m') or []),
        episodic_orders=list(shape.get('episodic_orders') or []), sparse_cap=int(shape.get('sparse_cap') or 0),
        min_gain=float(shape.get('min_structural_gain') or 0.0),
    )


def context_panel(shape, config):
    """The readable answer to «how much past does it read?»: lag tokens, EMA horizons, width and envelope."""
    reach = context_reach(shape, config)
    title = html.H6('Come legge il passato (contesto)', className='mt-3 mb-1')
    if not reach.get('ready'):
        return html.Div([title, html.P('Il contesto si popola appena la rete legge il primo brano.',
                                       className='small text-muted')], className='border rounded p-3 my-2')
    lags = ', '.join('t' if o == 0 else f't-{o}' for o in reach['lags']) or 'solo il token corrente'
    spans = '; '.join(f"λ={lam:.3f} → orizzonte ~{ef:.0f} token (metà del peso ~{half:.0f})"
                      for lam, ef, half in reach['spans']) or 'nessuna scala EMA'
    horizon = f"~{reach['longest']:.0f} token" if reach['longest'] else 'solo i lag'
    exact = f"{reach['exact']} token indietro" if reach['exact'] else 'nessun lag passato'
    room = f"restano {reach['remaining']} canali" if reach['remaining'] else 'al tetto'
    lex = ''
    if reach['lex_orders']:
        caps = '/'.join(f"{c:,}".replace(',', '.') for c in reach['lex_caps']) or '—'
        lex = (f"Memoria lessicale locale: {reach['lex_orders']} ordini (1..{reach['lex_orders']}), "
               f"{_bytes(reach['lex_bytes'])}; cap {caps} contesti. ")
    episodic = ', '.join(str(o) for o in reach['episodic_orders']) or '—'
    current = f"gli ultimi {reach['exact']} token" if reach['exact'] else 'il token corrente'
    simple = (f"legge {current} in modo esatto e riassume il resto su {len(reach['spans'])} scale, "
              f"fino a {horizon}. Gli {reach['dim']} numeri sono la larghezza del vettore, non la lunghezza del passato.")
    details = [f"canali contestuali: {reach['max_channels']} (larghezza massima {reach['max_width']} colonne)",
               f"lag massimo: t-{reach['max_lag']} (scelto dal modello, non configurabile)",
               f"larghezza base: {reach['per_channel']} (16 o 32; fissa alla creazione)"]
    if reach['lex_orders']:
        details.append(f"memoria lessicale: {reach['lex_orders']} ordini, {reach['lex_bytes']:,} byte".replace(',', '.'))
    if reach['lex_top_m']:
        details.append(f"seguaci per contesto: {'/'.join(str(m) for m in reach['lex_top_m'])}")
    if reach['sparse_cap']:
        details.append(f"seguaci per concetto: {reach['sparse_cap']}")
    if reach['episodic_orders']:
        details.append(f"cue episodici: {', '.join(str(o) for o in reach['episodic_orders'])} simboli")
    if reach['min_gain']:
        details.append(f"guadagno strutturale minimo: {reach['min_gain']:.1e} nat + 1 errore standard")
    return html.Div([
        title,
        html.Ul([
            html.Li([html.B('Guarda indietro: '), f"{exact} ({lags}); {spans}."]),
            html.Li([html.B('Larghezza: '), f"{reach['dim']} colonne = {reach['channels']} canali × {reach['per_channel']}. "
                     f"Cresce di {reach['per_channel']} colonne per ogni lag o EMA accettato; qui il tetto è "
                     f"{reach['max_channels']} canali = {reach['max_width']} colonne."]),
            html.Li([html.B('Spazio rimasto: '), f"{room}. Può provare lag fino a t-{reach['max_lag']} e altre EMA; "
                     "un candidato entra solo se migliora la NLL di validazione, altrimenti viene rifiutato."]),
            *([html.Li([html.B('Memoria: '), f"{lex}Cue episodici: {episodic}."])] if lex else []),
            html.Li([html.B('In parole semplici: '), simple]),
        ], className='small mb-1'),
        dbc.Accordion([dbc.AccordionItem([
            html.Ul([html.Li(x) for x in details], className='small'),
            html.P('Sono limiti di memoria e di decisione, non parametri appresi: il contenuto è scelto dai dati; '
                   'l’envelope dice solo quanto spazio ha.', className='small text-muted mb-0')],
            title='Perché questi numeri? (limiti tecnici)')], start_collapsed=True),
    ], className='border rounded p-3 my-2', style={'backgroundColor': '#f8f9fa'})


def _tabular_summary(progress, config, checkpoint_bytes=None, status=None):
    """Real-time tiles for the unified ConceptModel tabular next-token language model."""
    step, total = int(progress.get('step') or 0), int(config.get('total_steps') or 0)
    ready = bool(reading(progress))
    piece = max(1, int(config.get('concept_piece') or config.get('tabular_step_rows') or 200_000))
    structure = (progress.get('structure') or {}) if status in ('running', 'pausing') else {}
    fit_phases = ('network', 'profiles', 'scale', 'levels', 'learn', 'head')
    network_live = structure if structure.get('phase') in fit_phases else None
    speed = progress.get('tokens_per_second')
    live_speed = (network_live.get('speed') if network_live and network_live.get('speed') else None) or speed
    sub_part = (min(1.0, max(0.0, float(network_live.get('done') or 0) / max(int(network_live.get('piece') or piece), 1)))
                if network_live and ('done' in network_live) else 0.0)
    eff_step = min(float(total), step + sub_part) if total else float(step)
    phase_live = network_live.get('phase') if network_live else None
    if status == 'completed':
        share = 100.0
        remaining = 0.0
    elif phase_live == 'profiles':
        share = 0.
        remaining = None
    elif phase_live in ('scale', 'levels', 'learn', 'head'):
        done_r = int(network_live.get('done') or 0)
        piece_r = max(int(network_live.get('piece') or 0), 1)
        frac = min(1.0, max(0.0, float(done_r) / float(piece_r)))
        if phase_live == 'scale':
            share = 2.0 * frac
            rem_rows = max(0, piece_r - done_r) + int(config.get('total_steps') or 0) * piece
        elif phase_live == 'levels':
            share = 2.0
            rem_rows = piece_r
        elif phase_live == 'learn':
            share = 2.0 + 96.0 * frac
            rem_rows = max(0, piece_r - done_r)
        else:
            share = 98.0 + 1.5 * frac
            rem_rows = max(0, piece_r - done_r)
        remaining = (rem_rows / live_speed) if (live_speed and piece_r > 1) else None
    else:
        share = 100.0 * eff_step / max(total, 1) if total and ready else 0.0
        remaining = (max(0.0, total - eff_step) * piece / live_speed
                     if live_speed and total else None)
    when = lambda s: '—' if s is None else f'{s / 3600:,.1f} ore' if s > 3600 else f'{max(s, 0) / 60:,.0f} minuti'

    nll = progress.get('validation_nll')
    live_nll = network_live.get('live_nll') if network_live else None
    shown_nll = live_nll if live_nll is not None else nll
    before = progress.get('baseline_nll')
    perplexity = math.exp(shown_nll) if shown_nll is not None and shown_nll < 700 else None
    shape = (network_live.get('network') if network_live and network_live.get('network') else None) or progress.get('network') or {}
    size = shape.get('bytes') or progress.get('statistics_bytes')
    layer_gates = progress.get('layer_gates') or []
    c_levels = progress.get('concepts_per_level') or [c for _, c in (shape.get('groups') or [])]
    c_used = progress.get('concepts_used') or []
    target_dim = shape.get('dim') or config.get('tabular_start_dim', 32)
    table_cols = shape.get('table_columns')

    if status == 'completed':
        adv_val = '100%'
        adv_note = f"finito · passo {step:,} di {total:,} · {progress.get('tokens_trained', 0):,} token letti"
    elif structure and structure.get('phase') in ('tokens', 'reading', 'document'):
        ph = structure.get('phase')
        adv_val = 'preparazione'
        if ph == 'tokens':
            adv_note = f"{int(structure.get('done') or 0):,} token preparati · {int(structure.get('read_offset') or 0)/1048576:,.1f} MB letti"
        elif ph == 'reading':
            adv_note = f"lettura testo: {int(structure.get('read_offset') or 0)/1048576:,.1f} MB"
        else:
            adv_note = f"documento ({int(structure.get('document_bytes') or 0)/1048576:,.1f} MB): tokenizzazione"
    elif phase_live == 'profiles':
        adv_val = 'Profili dei simboli'
        adv_note = f"{int(structure.get('done') or 0):,} di {int(structure.get('piece') or 0):,} token letti"
    elif structure and structure.get('phase') in ('scale', 'levels', 'learn', 'head'):
        adv_val = structure.get('label') or structure.get('phase')
        if structure.get('piece'):
            adv_note = f"{int(structure.get('done') or 0):,} di {int(structure.get('piece') or 0):,} righe"
        elif structure.get('done'):
            adv_note = f"{int(structure.get('done') or 0):,} righe"
        else:
            adv_note = 'in corso'
    else:
        adv_val = f'{share:.1f}%' if 0 < share < 10 else f'{share:.0f}%'
        live_toks = int(network_live.get('learned') if network_live and network_live.get('learned') is not None else progress.get('tokens_trained', 0))
        inside = ''
        if network_live:
            d_tok = int(network_live.get('done') or 0)
            p_tok = max(int(network_live.get('piece') or piece), 1)
            sub_txt = (f", blocco {network_live['sub_step']}/{network_live['sub_total']}"
                       if network_live.get('sub_total') and int(network_live['sub_total']) > 1 else '')
            inside = f" · nel passo {step + 1:,}: {d_tok:,} di {p_tok:,} token ({100 * d_tok / p_tok:.0f}%{sub_txt})"
            if network_live.get('morph_note'):
                inside += f" · adattamento: {network_live['morph_note']}"
        adv_note = f"passo {step:,} di {total:,} · {live_toks:,} token letti{inside}" if total else f"passo {step:,} · {live_toks:,} token letti{inside}"

    err_note = ('NLL di validazione in tempo reale' + (f' · fine passo {step:,}: {nll:.3f}' if nll is not None and step > 0 else '')
                if live_nll is not None else 'NLL di validazione')
    err_note += (f' · prima di leggere {before:.3f}' if before is not None else '') + _by_kind(progress.get('nll_by_kind'))

    if progress.get('trace_kind') == 'calibration' and live_nll is not None:
        err_note = 'NLL provvisoria sul campione di calibrazione'
    n_layers = len(c_levels)
    layers_val = f"{n_layers} {'strato' if n_layers == 1 else 'strati'}" if n_layers else 'in scoperta'
    layers_note = (
        'concetti per livello: ' + ' → '.join(f'{c:,}' for c in c_levels)
        + (f" · copertura {' · '.join(f'{g:.2f}' for g in layer_gates)}" if layer_gates else '')
    ) if c_levels else 'livelli gerarchici crescenti scoperti dai dati (paired 1-SE)'
    used_val = (
        ' · '.join(f'{u:.0f}/{c}' for u, c in zip(c_used, c_levels))
        if c_used and len(c_used) == len(c_levels)
        else (f'{sum(c_levels):,}' if c_levels else '—')
    )
    used_note = 'concetti attivi per livello nel grafo DAG multi-genitore'
    live_concepts = (network_live.get('concepts') if network_live else None)
    concepts_val = (f'{sum(c_levels):,}' if c_levels else
                    (f"{int(live_concepts):,}" if live_concepts else '—'))
    concepts_note = 'morfogenesi online di strati e concetti validata fuori campione (paired 1-SE)'
    bank_slots = int(shape.get('bank_slots') or 0)
    col_note = (f"spazio del bersaglio (L={target_dim})"
                + (f" su {table_cols:,} colonne causali" if table_cols else '')
                + (f" · {bank_slots:,} slot multi-concetto" if bank_slots else ''))

    bar = dbc.Progress(value=share, className='mb-2', style={'height': '8px'}) if ready else None
    return html.Div([bar, dbc.Row([
        _tile('Avanzamento', adv_val, adv_note),
        _tile('Tempo che manca', 'finito' if status == 'completed' else when(remaining), 'stima dalla velocità effettiva'),
        _tile('Velocità', f'{live_speed:,.0f} token/s' if live_speed else '—', f'un passo elabora fino a {piece:,} token'),
        _tile('Errore su testo mai visto', '—' if shown_nll is None else f'{shown_nll:.3f}', err_note),
        _tile('Perplessità', '—' if perplexity is None else f'{perplexity:,.0f}',
              'fra quanti token esita sul testo mai visto' + (f' · iniziale {math.exp(before):,.0f}' if before is not None and before < 700 else '')),
        _tile('Strati del grafo', layers_val, layers_note),
        _tile('Concetti attivi', used_val, used_note),
        _tile('Concetti tabellari', concepts_val, concepts_note),
        _tile('Dimensione e tabella', _bytes(size) if size else '—',
              col_note + (f' · checkpoint {_bytes(checkpoint_bytes)}' if checkpoint_bytes else '')),
    ])])


FIT_PHASES = ('levels', 'learn', 'head')


def tabular_progress(progress):
    """The model is the tabular one: it says so, or its structure is in a phase of the block fit.

    The old concept network also had a ``scale`` phase, with the width of the pieces: that one is not
    this model.
    """
    progress = progress or {}
    structure = progress.get('structure') or {}
    phase = structure.get('phase')
    return (bool(progress.get('tabular_next')) or phase in FIT_PHASES
            or (phase == 'scale' and 'width' not in structure))


def concept_summary(progress, config, checkpoint_bytes=None, status=None):
    if tabular_progress(progress):
        return _tabular_summary(progress, config, checkpoint_bytes, status)


    """The main real-time numbers of the unified concept model, as tiles: progress, ETA, speed, live validation NLL, perplexity, concepts, layers, size."""
    step, total = progress.get('step', 0), config.get('total_steps') or 0
    ready = bool(reading(progress))
    speed = progress.get('tokens_per_second')
    piece = _effective_piece(config, progress)
    structure = (progress.get('structure') or {}) if status in ('running', 'pausing') else {}
    learning = structure if ready and step == 0 else None
    network = structure if structure.get('phase') in ('network', 'scale', 'levels', 'learn', 'head') else None
    live_speed = (network.get('speed') if network and network.get('speed') else None) or speed
    sub_part = (min(1., max(0., network.get('done', 0) / max(network.get('piece') or piece, 1)))
                if network and ('done' in network) else 0.)
    eff_step = min(float(total), step + sub_part) if total else float(step)
    remaining = max(0., total - eff_step) * piece / live_speed if live_speed and ready and status not in ('completed',) else None
    share = 100 * eff_step / max(total, 1) if ready else 0
    error, before = progress.get('validation_nll'), progress.get('baseline_nll')
    perplexity = progress.get('validation_perplexity')
    live_nll = network.get('live_nll') if network else None
    shown_error = live_nll if live_nll is not None else error
    shown_perplexity = (math.exp(shown_error) if shown_error is not None and shown_error < 700 else perplexity)
    when = lambda seconds: '—' if seconds is None else f'{seconds/3600:,.1f} ore' if seconds > 3600 else f'{max(seconds, 0)/60:,.0f} minuti'
    shape = (network or {}).get('network') or progress.get('network')
    size = shape.get('bytes', progress.get('statistics_bytes')) if shape else None
    if learning and learning.get('phase') not in ('done', 'network'):
        part, left = structure_progress(learning)
        doing = {'tokens': 'spazio semantico dei token e normalizzazione multi-scala',
                 'scale': f"concetti dei tratti di {learning['width']:,} token",
                 'subconcepts': f"sotto-concetti dei tratti di {learning['width']:,} token",
                 'readings': f"quali letture usare fino a {learning['width']:,} token",
                 'topics': (f"di cosa parlano gli ultimi {learning['width']:,} token" if learning['width']
                            else "di cosa parla il documento")}.get(learning['phase'], 'struttura iniziale')
        if learning.get('start') and learning['phase'] in ('tokens', 'scale', 'topics'):
            doing += f" ({learning['concepts']:,} concetti da unire, partiti da {learning['start']:,})"
        where = f"fase {learning['step']} di {learning['steps']} · " if learning.get('steps') else ''
        secs_init = float(learning.get('seconds') or 0.)
        elapsed_init = f"{secs_init:.0f} s" if secs_init < 60 else f"{secs_init / 60:,.1f} min"
        first = _tile('Avanzamento', f'inizializzazione {100*part:.0f}%',
                      f"prima del primo passo: {where}{doing} · da {elapsed_init}")
        tiles = [first, _tile('Tempo che manca', when(left), 'per la preparazione iniziale dello spazio dei token')]
        bar = dbc.Progress(value=100*part, className='mb-2', style={'height': '8px'}, color='info')
        return html.Div([bar, dbc.Row(tiles)])
    else:
        inside = ''
        live_tokens = progress.get('tokens_trained', 0)
        if network:
            done_toks = int(network.get('done') or 0)
            piece_toks = max(int(network.get('piece') or piece), 1)
            part = min(done_toks / piece_toks, 1.)
            live_tokens = int(network.get('learned') if network.get('learned') is not None else (live_tokens + done_toks))
            sub_info = (f", blocco {network['sub_step']}/{network['sub_total']}"
                        if network.get('sub_total') and network['sub_total'] > 1 else '')
            inside = f" · nel passo {step + 1:,}: {done_toks:,} di {piece_toks:,} token ({100 * part:.0f}%{sub_info})"
            if network.get('morph_note'):
                inside += f" · adattamento: {network['morph_note']}"
            if network.get('seconds'):
                secs = float(network['seconds'])
                inside += f" · da {secs:.0f} s" if secs < 60 else f" · da {secs / 60:,.1f} min"
        share_label = 'prepara i token' if not ready else (f'{share:.1f}%' if 0 < share < 10 else f'{share:.0f}%')
        first = _tile('Avanzamento', share_label,
                      (f'passo {step:,} di {total:,} · {live_tokens:,} token letti' + inside) if ready else 'il totale si conosce quando i token sono pronti')
    err_note = ('NLL di validazione in tempo reale' + (f' · fine passo {step:,}: {error:.3f}' if error is not None and step > 0 else '')
                if live_nll is not None else 'NLL di validazione')
    err_note += (f' · prima di leggere {before:.3f}' if before is not None else '') + _by_kind(progress.get('nll_by_kind'))
    tiles = [
        first,
        _tile('Tempo che manca', 'finito' if status == 'completed' else when(remaining), 'stima dalla velocità effettiva'),
        _tile('Velocità', f'{live_speed:,.0f} token/s' if live_speed else '—',
              f'un passo è {piece:,} token' + (' · velocità effettiva nel passo in corso' if network and network.get('speed')
                                               else '' if speed else ' · si misura mentre la rete impara')),
        _tile('Errore su testo mai visto', '—' if shown_error is None else f'{shown_error:.3f}', err_note),
        _tile('Perplessità', '—' if not shown_perplexity else f'{shown_perplexity:,.0f}',
              'fra quanti token il modello esita in media, sul testo mai visto'
              + (f' · prima di leggere {math.exp(before):,.0f}' if before is not None and before < 700 else '')),
        _concepts_used_tile(progress.get('concepts_used') if progress.get('layer_gates') is not None else
                            [sum(layer['in_use']) / max(len(layer['in_use']), 1) for layer in progress.get('network_concepts') or []
                             if 'in_use' in layer], shape),
        _layers_tile(progress.get('layer_gates')),
        _tile('Dimensione del modello', _bytes(size) if size else '—',
              'i parametri della rete' + (f' · file scaricabile {_bytes(checkpoint_bytes)}' if checkpoint_bytes else '')),
        _tile('Rete corrente', f"{shape['layers']} {'strato' if shape['layers'] == 1 else 'strati'}" if shape else '—',
              _network_details(shape) if shape else 'in attesa della configurazione del worker'),
    ]
    bar = dbc.Progress(value=share, className='mb-2', style={'height': '8px'}) if ready else None
    return html.Div([bar, dbc.Row(tiles)])


def _adaptation_summary(event):
    if event.get('choice') == 'strato':
        action = f"aggiunto livello residuo {event.get('layer') or event.get('layers', '')}"
    elif event.get('choice') == 'concetti':
        split_txt = f" (+{event['split_count']} concetti)" if event.get('split_count') else ''
        action = f"split selettivo nello strato {event.get('layer') or 1}{split_txt}"
    else:
        action = str(event.get('choice') or 'adattamento')
    concepts_list = event.get('concepts') or []
    concepts_txt = ' → '.join(str(k) for k in concepts_list) if isinstance(concepts_list, list) else str(concepts_list)
    nll_txt = (f"NLL {event['reference_nll']:.3f} → {event['held_out']:.3f}"
               if event.get('reference_nll') is not None and event.get('held_out') is not None
               else f"NLL {event['held_out']:.3f}" if event.get('held_out') is not None else '')
    parts = [action, f"larghezza {event['dim']}", f"concetti per livello: {concepts_txt}"]
    if nll_txt:
        parts.append(nll_txt)
    return ' · '.join(parts)


def _tabular_footprint_view(item):
    progress, config = item['progress'] or {}, item['config']
    step, total = int(progress.get('step') or 0), int(config.get('total_steps') or 0)
    piece = max(1, int(config.get('concept_piece') or config.get('tabular_step_rows') or 200_000))
    live = (progress.get('structure') or {}) if item.get('status') in ('running', 'pausing') else {}
    phase_live = live.get('phase')
    speed = (live.get('speed') if live.get('speed') else None) or progress.get('tokens_per_second')
    if phase_live in ('scale', 'levels', 'learn', 'head') and int(live.get('piece') or 0) > 1:
        done_r, piece_r = int(live.get('done') or 0), int(live.get('piece') or 1)
        remaining = max(0, piece_r - done_r) / speed if speed else None
    else:
        sub_part = (min(1.0, max(0.0, float(live.get('done') or 0) / max(int(live.get('piece') or piece), 1)))
                    if phase_live == 'network' and ('done' in live) else 0.0)
        remaining = max(0.0, total - min(float(total), step + sub_part)) * piece / speed if speed and total else None
    shape = (live.get('network') if phase_live == 'network' and live.get('network') else None) or progress.get('network') or {}
    horizons = shape.get('horizon_names') or progress.get('horizon_names') or []
    layer_gates = progress.get('layer_gates') or []
    c_levels = progress.get('concepts_per_level') or [c for _, c in (shape.get('groups') or [])]
    cond_concepts = live.get('cond_concepts') if live.get('cond_concepts') is not None else shape.get('cond_concepts')
    disc_concepts = live.get('disc_concepts') if live.get('disc_concepts') is not None else shape.get('disc_concepts')
    disc_level = live.get('disc_level') if live.get('disc_level') is not None else shape.get('disc_level')
    use_swiglu = bool(shape.get('use_swiglu'))
    sal_horizons = shape.get('sal_horizons') or []
    state_layers = int(shape.get('state_layers') or 0)
    state_heads = int(shape.get('state_heads') or 0)
    win_size = int(shape.get('win_size') or 0)
    bank_slots = int(shape.get('bank_slots') or 0)
    bank_width = int(shape.get('bank_width') or 0)
    relation_width = int(shape.get('relation_width') or 0)
    bank_examples = shape.get('bank_examples') or []
    ckpt_fmt = shape.get('checkpoint_format') or ''
    target_dim = shape.get('dim') or config.get('tabular_start_dim', 32)
    table_cols = shape.get('table_columns')
    size = shape.get('bytes') or progress.get('statistics_bytes')
    budget_bytes = progress.get('budget_bytes')
    req_cap = int(config.get('tabular_max_concepts') or 0)
    cap_txt = f'automatico dalla RAM ({_bytes(budget_bytes)})' if req_cap <= 0 and budget_bytes else (
        'automatico dalla RAM' if req_cap <= 0 else f'limite manuale {req_cap:,}')
    number = lambda value, digits=3: '—' if value is None else f'{value:.{digits}f}'

    horizons_txt = ', '.join(horizons) if horizons else 'lag locali (0..2), tracce esponenziali pesate per salienza (8, 64, 512), prefisso intero, relazioni congelate e banca multi-concetto'
    levels_txt = ' → '.join(f'{c:,}' for c in c_levels) if c_levels else 'in scoperta dal primo brano'
    gates_txt = ' · '.join(f'{g:.2f}' for g in layer_gates) if layer_gates else '—'
    phase_txt = (f"{live.get('label') or phase_live} ({int(live.get('done') or 0):,} di {int(live.get('piece') or 0):,} righe)"
                 if phase_live in ('profiles', 'scale', 'levels', 'learn', 'head') and live.get('piece')
                 else (f'{step:,} di {total:,}' if total else f'{step:,}'))
    disc_txt = (f"{int(disc_concepts):,} concetti (livello {int(disc_level) + 1})"
                if disc_concepts and int(disc_concepts) > 0 and disc_level is not None and int(disc_level) >= 0
                else (f"{int(disc_concepts):,} concetti" if disc_concepts and int(disc_concepts) > 0 else '—'))
    if disc_txt != '—':
        extras_disc = []
        if use_swiglu:
            extras_disc.append('SwiGLU')
        if sal_horizons:
            extras_disc.append(f"tracce salienti congelate ({', '.join(str(h) for h in sal_horizons)})")
        if extras_disc:
            disc_txt += ' · ' + ' · '.join(extras_disc)
    state_txt = (f'{state_layers} strati · {state_heads} teste (finestra locale W={win_size} + stato ricorrente illimitato O(1))'
                 if state_layers > 0 else '—')
    bank_txt = (f'{bank_slots:,} slot coesivi ({bank_width:,} col.) · decadimento incrociato nullo'
                if bank_slots > 0 else '—')
    rel_txt = f'{relation_width:,} col. ortogonali (lettura congelata)' if relation_width > 0 else '—'

    panel = html.Div([
        html.H6('Come il testo diventa una tabella multi-concetto con stato ibrido lineare (ACAN 15.0)', className='mt-3 mb-1'),
        html.Ul([
            html.Li([html.B('Una riga per posizione. '),
                     f"Il grafo legge le informazioni causali già disponibili ({horizons_txt}). "
                     f"Il simbolo successivo è il bersaglio (L = {target_dim}"
                     + (f", {table_cols:,} colonne complessive per riga)." if table_cols else ').')]),
            html.Li("La CP sui profili lessicali scopre autonomamente slot concettuali coesivi e ortogonali (banca multi-concetto "
                    "a decadimento incrociato nullo) e relazioni soggetto–attributo a lettura congelata su contesti lunghi."),
            html.Li("Il grafo confronta divisioni e fusioni sui dati di calibrazione e combina gerarchia a concetti, "
                    "operatore condizionale, prospettive ortogonali e strati di attenzione a stato concettuale ibrido O(T)/O(1) "
                    "(finestra causale locale + stato lineare ricorrente illimitato) modulati da SwiGLU Concept-FiLM."),
        ], className='small mb-0'),
    ], className='border rounded p-3 my-2', style={'backgroundColor': '#f8f9fa'})

    rows = [
        ('Modello e tabella', [
            ('Architettura', 'ACAN 15.0 · unico ConceptModel tabellare con attenzione a stato ibrido O(T)/O(1) (zero attenzione quadratica, zero n-gram, zero ontologie manuali)'),
            ('Vocabolario', f"{reading(progress).get('vocabulary', config.get('vocabulary', 32000)):,} token"),
            ('Colonne del bersaglio (L)', f"{target_dim}" + (f" (tabella causale: {table_cols:,} colonne per riga)" if table_cols else '')),
            ('Blocchi causali della riga', horizons_txt),
            ('Banca multi-concetto (CP)', bank_txt),
            ('Associazioni relazionali', rel_txt),
            ('Attenzione a stato ibrido', state_txt),
            ('Concetti per livello', levels_txt),
            ('Operatore condizionale (K_cond)', f'{int(cond_concepts):,} concetti nel sottospazio predittivo' if cond_concepts else '—'),
            ('Modulazione Concept-FiLM', disc_txt),
            ('Capacità concetti e strati', cap_txt),
            ('Copertura entropica livelli', gates_txt),
            ('Concetti totali nel grafo', f'{sum(c_levels):,}' if c_levels else '—'),
            *([('Formato checkpoint', f"{ckpt_fmt.rsplit('/', 1)[-1]} (safetensors puro)")] if ckpt_fmt else []),
            ('Dimensione checkpoint', _bytes(size) if size else '—'),
        ]),
        *([('Banca multi-concetto scoperta dalla CP (slot ortogonali)', [
            (f"Slot {slot['slot']} ({slot['members']:,} simboli, {slot['dim']} col.)", ', '.join(slot.get('words') or ()) or '—')
            for slot in bank_examples[:16]
        ])] if bank_examples else []),
        ('Avanzamento e velocità', [
            ('Dispositivo', (progress.get('device') or 'cpu').upper()),
            ('Fase / passo', phase_txt),
            ('Token letti', f"{int(live.get('learned') if live.get('learned') is not None else progress.get('tokens_trained', 0)):,}"),
            ('Velocità', f'{speed:,.0f} token al secondo' if speed else '—'),
            ('Tempo stimato rimanente', '—' if remaining is None else f'{remaining / 3600:,.1f} ore' if remaining > 3600 else f'{remaining / 60:,.0f} minuti'),
            ('Revisione morfogenetica', f'ogni {piece:,} token, con accumulo additivo esatto in singolo passaggio'),
        ]),
        ('Qualità', [
            ('Errore sul brano successivo prima della lettura', number(progress.get('training_nll'))),
            ('Errore su testo mai visto (ultimo rilevamento)', number(progress.get('validation_nll'))),
            *([('Errore su testo mai visto (live)', number(live.get('live_nll')))] if live.get('live_nll') is not None else []),
            ('Migliore finora', number(progress.get('best_validation_nll'))),
            ('Prima di leggere il testo', number(progress.get('baseline_nll'))),
        ]),
        *([('Morfogenesi incrementale del grafo (livelli e concetti)', [
            (f"A {ev['tokens']:,} token", _adaptation_summary(ev)) for ev in (progress.get('network_races') or [])
        ])] if progress.get('network_races') else []),
        ('Memoria e disco', [
            ('Budget adattivo RAM', _bytes(budget_bytes) if budget_bytes else '—'),
            ('Memoria del processo (picco)', _bytes(progress['memory_peak_bytes']) if progress.get('memory_peak_bytes') else '—'),
            ('Un checkpoint', _bytes(item.get('checkpoint_bytes') or 0)),
            *([('Checkpoint tenuti', ', '.join(f"{value['count']} {name}" for name, value in
                                               zip(('recenti', 'permanenti', 'migliore'),
                                                   (item['checkpoints'][k] for k in ('step', 'milestone', 'best'))))
                + f" · {_bytes(sum(v['bytes'] for v in item['checkpoints'].values()))}")] if item.get('checkpoints') else []),
            ('Testo e token', f"{_bytes(item.get('corpus_bytes') or 0)} di testo, {_bytes(item.get('token_bytes') or 0)} di token"),
            ('Spazio libero sul server', f"{_bytes(item.get('disk_free') or 0)} di {_bytes(item.get('disk_total') or 0)}"),
        ]),
    ]
    tables = [html.Div([html.H6(title, className='mt-2'),
                        dbc.Table(html.Tbody([html.Tr([html.Td(k), html.Td(v)]) for k, v in vals]), size='sm', bordered=True)])
              for title, vals in rows]
    details = folded('Tutti i dettagli: banca multi-concetto, livelli del grafo, colonne causali, qualità, memoria e disco',
                     [dbc.Row([dbc.Col(t, md=6) for t in tables])], 'lm-long-details')
    return html.Div([concept_summary(progress, config, item.get('checkpoint_bytes'), item.get('status')), panel, details])


def concept_footprint_view(item):
    """The quantities of the concept language model while it learns."""
    progress, config = item['progress'] or {}, item['config']
    if progress.get('tabular_next'):
        return _tabular_footprint_view(item)
    step, total = progress.get('step', 0), config['total_steps']
    speed = progress.get('tokens_per_second')
    piece = _effective_piece(config, progress)
    live = (progress.get('structure') or {}) if item.get('status') in ('running', 'pausing') else {}
    live_speed = (live.get('speed') if live.get('phase') == 'network' and live.get('speed') else None) or speed
    sub_part = (min(1., max(0., live.get('done', 0) / max(live.get('piece') or piece, 1)))
                if live.get('phase') == 'network' and ('done' in live) else 0.)
    remaining = max(0., total - min(float(total), step + sub_part)) * piece / live_speed if live_speed else None
    shape = live.get('network') or progress.get('network')
    levels = [heads * concepts for heads, concepts in shape['groups']] if shape else progress.get('concepts_per_level') or []
    size = shape.get('bytes', progress.get('statistics_bytes')) if shape else None
    number = lambda value, digits=3: '—' if value is None else f'{value:.{digits}f}'
    kinds = config.get('concept_growth_kinds')
    explicit_caps = [f"{label} iniziale {int(config[key])}" for label, key in (
        ('larghezza', 'concept_start_dim'), ('strati', 'concept_start_layers'), ('concetti', 'concept_start_concepts'))
        if config.get(key)] + [
        f"{label} max {int(config[key])}" for label, key in (
        ('larghezza', 'concept_max_dim'), ('livelli', 'concept_max_layers'), ('concetti/livello', 'concept_max_concepts'))
        if int(config.get(key) or 0) > 0]
    cap_parts = ([f"adattamenti attivi: {', '.join(kinds) or 'nessuno'}"] if kinds is not None else []) + (
        ['contesto temporale: lag + scale EMA scoperti dai dati'
         if config.get('concept_network_growth', True) and config.get('concept_receptive_growth', True)
         else 'contesto temporale fisso (solo il token corrente)']
        + (explicit_caps or ['automatico dai dati (regola 1-SE su validazione, nel solo limite della memoria disponibile)']))
    context_text = ('codifica causale multi-scala (lag locali e scale EMA scoperte dai dati, con persistenza e '
                    'potatura automatiche delle ridondanze), livelli residui gerarchici, memoria lessicale limitata '
                    'per salienza e memoria episodica esatta del documento (cue → seguaci)')
    if shape and shape.get('lag_offsets') is not None:
        n_lags, n_emas = len(shape.get('lag_offsets') or []), len(shape.get('decays') or [])
        if n_lags + n_emas:
            per_channel = int(shape.get('dim', 0)) // (n_lags + n_emas)
            context_text += (f" Canali attivi: {n_lags} lag + {n_emas} scale EMA = "
                             f"{shape.get('dim', 0)} colonne ({per_channel} per canale); la larghezza cresce con i canali scoperti.")
    layer_p = (shape or {}).get('layer_parameters') or 0
    concept_p = (shape or {}).get('layer_concept_parameters') or 0
    concept_share = (f"{100 * concept_p / layer_p:.0f}% ({concept_p:,} su {layer_p:,} parametri degli strati)"
                     if layer_p > 0 else None)
    rows = [
        ('Modello', [
            ('Tipo', 'modello algebrico unificato a concetti in NumPy puro: statistiche sufficienti estensive additive (massa, centro, varianza e seguaci), apprese a blocchi sequenziali con EM naturale supervisionato e morfogenesi locale'),
            ('Vocabolario', f"{reading(progress).get('vocabulary', 0):,} token" if reading(progress) else
             (f"{config.get('vocabulary', 32000):,} token, lo stesso del testo precedente della coda (si stanno preparando i token di questo testo)"
              if config.get('warm_start') else f"{config.get('vocabulary', 32000):,} token (raggruppati in concetti lessicali semantici)")),
            ('Contesto letto', context_text),
            ('Concetti per livello', ' → '.join(f'{count:,}' for count in levels) if levels else '—'),
            ('Concetti in tutto', f'{sum(levels):,}' if levels else '—'),
            *([('Quota concetti negli strati', concept_share)] if concept_share else []),
            *([('Adattamento strutturale', ' · '.join(cap_parts))] if config.get('concept_network_growth', True) else [('Taglia fissa', 'adattamento strutturale disattivato')]),
            ('Dimensione dei parametri', _bytes(size) if size else '—')]),
        ('Avanzamento e velocità', [
            ('Dispositivo di addestramento', (progress.get('device') or '—').upper()),
            ('Passo', f'{step:,} di {total:,}' if reading(progress) else '— (il totale si conosce quando i token del testo sono pronti)'),
            ('Token letti', f"{(live.get('learned') if live.get('phase') == 'network' and live.get('learned') is not None else progress.get('tokens_trained', 0)):,}"),
            ('Velocità', f'{live_speed:,.0f} token al secondo' if live_speed else '—'),
            ('Tempo che manca, stima', '—' if remaining is None else f'{remaining/3600:,.1f} ore' if remaining > 3600 else f'{remaining/60:,.0f} minuti'),
            ('Token per passo', f'{piece:,} nuovi al massimo, elaborati in sotto-blocchi sequenziali bilanciati con accumulo additivo esatto delle statistiche sufficienti da un passo al successivo.')]),
        ('Qualità', [
            ('Errore sul testo che sta per leggere', number(progress.get('training_nll'))),
            ('Errore su testo mai visto (ultimo passo chiuso)', number(progress.get('validation_nll'))),
            *([('Errore su testo mai visto (live nel passo)', number(live.get('live_nll')))] if live.get('live_nll') is not None else []),
            ('Migliore finora', number(progress.get('best_validation_nll'))),
            ('Prima di leggere questo testo', number(progress.get('baseline_nll')))]),
        *([('Grafo dei concetti', [
            ('Apprendimento', 'si è fermato: la validazione non migliorava più' if progress.get('network_stopped') else 'accumula statistiche sufficienti e adatta concetti e livelli residui blocco per blocco'),
            *[(f"Adattamento a {event['tokens']:,} token", _adaptation_summary(event))
              for event in progress.get('network_races') or []],
            *[(f"Livello {layer['layer']}",
               f"{' · '.join(f'{a:.0f}' for a in layer['active'])} concetti attivi effettivi; "
               + (f"in un concetto il token più frequente pesa il {layer['tied']:.0%}. " if layer['tied'] is not None else '')
               + ' '.join(f"Concetto {c['concept']} ({c['mass']:.0%}): " + ' | '.join(c['examples']) for c in layer['concepts']))
              for layer in (progress.get('network_concepts') or [])]])] if (progress.get('network_concepts') or progress.get('network_races')) else []),
        ('Memoria e disco', [
            ('Memoria del processo (picco)', _bytes(progress['memory_peak_bytes']) if progress.get('memory_peak_bytes') else '—'),
            ('Un checkpoint', _bytes(item['checkpoint_bytes'])),
            ('Checkpoint tenuti', ', '.join(f"{value['count']} {name}" for name, value in
                                            zip(('recenti', 'permanenti', 'migliore'), (item['checkpoints'][key] for key in ('step', 'milestone', 'best'))))
             + f" · {_bytes(sum(value['bytes'] for value in item['checkpoints'].values()))}"),
            ('Testo e token', f"{_bytes(item['corpus_bytes'])} di testo, {_bytes(item['token_bytes'])} di token"),
            ('Spazio libero sul server', f"{_bytes(item['disk_free'])} di {_bytes(item['disk_total'])}")]),
    ]
    tables = [html.Div([html.H6(title, className='mt-2'),
                        dbc.Table(html.Tbody([html.Tr([html.Td(name), html.Td(value)]) for name, value in values]), size='sm', bordered=True)])
              for title, values in rows]
    note = html.P("Gli errori sono in nat per token: e elevato all'errore è fra quanti token, in media, il modello è incerto. "
                  "Si misurano sempre sullo stesso insieme disgiunto di validazione mai usato per apprendere le statistiche.", className='small text-muted')
    details = folded('Tutti i dettagli: vocabolario, concetti, contesto, memoria e disco',
                     [dbc.Row([dbc.Col(table, md=6) for table in tables]), note],
                     'lm-long-details')
    return html.Div([concept_summary(progress, config, item.get('checkpoint_bytes'), item.get('status')),
                     context_panel(shape, config), details])


def graph_section(item):
    """The inspectable graph of the concept network, or what it is waiting for."""
    progress = item['progress'] or {}
    if item['config'].get('architecture') == 'tabular-next':
        graph = network_graph_view(progress.get('network_graph'))
        if graph is None:
            return html.Div([html.P('Il grafo dei concetti compare appena il modello completa il bootstrap iniziale: mostra i concetti più pesanti per strato e i loro legami gerarchici, aggiornandosi durante la lettura.', className='small text-muted')])
        return graph
    graph = network_graph_view(progress.get('network_graph'))
    if graph is None:
        waiting = ('Il grafo dei concetti, strato per strato, compare appena i token sono pronti e la rete legge il primo brano.'
                   if item.get('status') in ('queued', 'preparing') or not reading(progress) else
                   'Il grafo dei concetti, strato per strato, si sta popolando sul testo di validazione…')
        return html.Div([html.H6('Il grafo ispezionabile dei concetti, strato per strato', className='mt-3'),
                         html.P(waiting, className='small text-muted')])
    return graph


MAX_GRAPH_CONCEPTS_PER_LEVEL = 8


def _level_label(layer, total, is_bank=False):
    if is_bank:
        return {1: 'Contesto (ingresso)', 2: 'Slot Concettuali Ortogonali (CP)', 3: 'Composizione Multi-Concetto'}.get(layer, f'Livello {layer}')
    if layer == 1:
        return 'Livello 1 · concetti generali'
    return f'Livello {layer}' + (' · foglie predittive' if layer == total else ' · specializzazione')


def _short_word(words, limit=2):
    picked = []
    for w in (words or []):
        s = str(w).strip()
        if s and s not in picked:
            picked.append(s[:12] + ('…' if len(s) > 12 else ''))
            if len(picked) >= limit:
                break
    return ', '.join(picked) if picked else '—'


def _concept_name(n):
    if n.get('kind') == 'bank_slot':
        return ', '.join((n.get('enters') or ())[:4]) or f"Slot {n.get('concept', 0)}"
    if n.get('kind') in ('bank_root', 'bank_compose'):
        return n.get('role') or n.get('id')
    return f"{', '.join((n.get('enters') or [])[:2])} → {', '.join((n.get('follows') or [])[:2])}"


def _node_badge(n, show_head=False):
    kind = n.get('kind')
    if kind == 'bank_root':
        return '<b>Contesto</b><br>tutti i simboli'
    if kind == 'bank_compose':
        return '<b>Composizione</b><br>stato multi-concetto'
    if kind == 'bank_slot':
        m_cnt = int(n.get('members') or 0)
        dim_s = int(n.get('dim') or 0)
        head_lbl = f"Slot {n['concept']} ({m_cnt} sim · {dim_s}d)" if m_cnt else f"Slot {n['concept']}"
        return f"<b>{head_lbl}</b><br>{_short_word(n.get('enters'), limit=3)}"
    prefix = f"V{n['group']}·C{n['concept']}" if show_head else f"C{n['concept']}"
    mass = f"{n['mass']:.2%}" if n['mass'] < .01 else f"{n['mass']:.1%}"
    ent = _short_word(n.get('enters'), limit=1)
    fol = _short_word(n.get('follows'), limit=2)
    return f"<b>{prefix}</b> ({mass})<br>{ent} → {fol}"


def _network_graph_legend(has_bank=False):
    swatch = lambda style: html.Span(style={**dict(display='inline-block', width='18px', height='12px',
                                                   marginRight='6px', verticalAlign='middle'), **style})
    items = [
        (swatch(dict(background='#1c7ed6', borderRadius='50%')), 'Concetto generale (Livello 1)'),
        (swatch(dict(background='#5c7cfa', borderRadius='50%')), 'Specializzazione intermedia'),
        (swatch(dict(background='#0ca678', borderRadius='50%')), 'Foglia predittiva'),
        *([(swatch(dict(background='#e67700', borderRadius='3px')),
            'Slot Concettuale Ortogonale (Banca CP · vista «Concetti multipli ortogonali»)')] if has_bank else []),
        (swatch(dict(borderTop='3px solid #2c6fbb', height='0', marginTop='5px')), 'Eredità gerarchica / flusso multi-concetto (spessore = peso)'),
        (swatch(dict(borderTop='3px dashed #d9480f', height='0', marginTop='5px')), 'Confine / co-attivazione sullo stesso livello'),
    ]
    return html.Div(
        [html.Span([mark, html.Span(text)], className='small me-3 d-inline-block') for mark, text in items],
        className='border rounded px-2 py-1 mt-1 bg-white',
    )


def network_graph_view(graph):
    """The inspectable, self-explanatory multi-concept graph (hierarchical CP DAG + orthogonal concept views)."""
    if not graph or not graph.get('nodes'):
        return None
    heads = sorted({int(n.get('group', 1)) for n in graph['nodes']})
    group_labels = {int(k): str(v) for k, v in (graph.get('group_labels') or {}).items()}
    bank_head = next((int(n.get('group', 2)) for n in graph['nodes'] if n.get('kind') == 'bank_slot'), None)
    has_bank = bank_head is not None
    default_head = bank_head if has_bank else (heads[0] if heads else 1)
    head_options = ([dict(label=group_labels.get(h, f'Punto di vista {h}'), value=h) for h in heads]
                    + ([dict(label='Tutte le viste (mappa multi-concetto)', value=0)] if len(heads) > 1 else []))
    selector = (dbc.Row([
        dbc.Col(html.Small('Dimensione / Vista:', className='text-muted fw-semibold'), width='auto'),
        dbc.Col(dbc.RadioItems(id='lm-network-head', options=head_options, value=default_head, inline=True,
                               persistence=True, persistence_type='session', className='small')),
    ], className='align-items-center mb-1') if len(heads) > 1 else
        html.Div(dbc.RadioItems(id='lm-network-head', options=[dict(label=group_labels.get(default_head, 'Vista 1'), value=default_head)],
                                value=default_head, style={'display': 'none'})))
    note = html.P(
        f"Sono visibili {len(graph['nodes'])} nodi su {graph.get('total', len(graph['nodes']))}. "
        "Ogni nodo mostra le parole distintive rispetto alla media del corpus (contesto in ingresso → esiti predetti) "
        "oppure gli slot concettuali ortogonali scoperti dalla CP. "
        "Seleziona un nodo per leggere i legami, la quota ereditata dai genitori e i simboli rappresentativi.",
        className='small text-muted mt-1 mb-1',
    )
    return html.Div([html.H6('Grafo multi-concetto autoesplicativo (gerarchia CP e dimensioni ortogonali)', className='mt-3'),
                     selector,
                     dcc.Graph(id='lm-network-graph', figure=network_graph_figure(graph, head=default_head),
                               config={'displayModeBar': False}),
                     _network_graph_legend(has_bank=has_bank),
                     dcc.Store(id='lm-network-data', data=graph), html.Div(id='lm-network-info'), note])


def network_graph_figure(graph, selected=None, head=1):
    import plotly.graph_objects as go
    all_nodes = graph.get('nodes') or []
    if not all_nodes:
        return go.Figure()
    heads = sorted({int(n.get('group', 1)) for n in all_nodes})
    group_labels = {int(k): str(v) for k, v in (graph.get('group_labels') or {}).items()}
    chosen_head = int(head) if head is not None else (heads[0] if heads else 1)
    if chosen_head > 0 and chosen_head not in heads:
        chosen_head = heads[0]
    by_id = {n['id']: n for n in all_nodes}
    if selected not in by_id or (chosen_head > 0 and by_id[selected].get('group') != chosen_head):
        selected = None
    pool = [n for n in all_nodes if chosen_head == 0 or n.get('group') == chosen_head]
    layers = sorted({n['layer'] for n in pool})
    total_layers = max(layers) if layers else 1
    is_bank_view = chosen_head > 0 and any(n.get('kind') == 'bank_slot' for n in pool)

    # Keep any neighbor of the selected concept visible even if outside top-8 mass.
    pinned = set()
    if selected:
        pinned.add(selected)
        for e in graph.get('edges') or ():
            if e['source'] == selected and e['target'] in by_id:
                if chosen_head == 0 or by_id[e['target']].get('group') == chosen_head:
                    pinned.add(e['target'])
            elif e['target'] == selected and e['source'] in by_id:
                if chosen_head == 0 or by_id[e['source']].get('group') == chosen_head:
                    pinned.add(e['source'])

    visible_nodes, omitted = [], 0
    place = {}
    for lyr in layers:
        in_layer = [n for n in pool if n['layer'] == lyr]
        if chosen_head == 0 and len(heads) > 1:
            # Cap per group so bank_slot nodes are never evicted by primary hierarchy nodes in "Tutte le viste".
            row_nodes = []
            by_grp = {}
            for n in in_layer:
                by_grp.setdefault(int(n.get('group', 1)), []).append(n)
            for grp_id in sorted(by_grp):
                grp_list = sorted(by_grp[grp_id], key=lambda n: (-n['mass'], n['concept']))
                g_cap = 16 if any(n.get('kind') == 'bank_slot' for n in grp_list) else MAX_GRAPH_CONCEPTS_PER_LEVEL
                top = grp_list[:g_cap]
                top_ids = {n['id'] for n in top}
                extra = [n for n in grp_list[g_cap:] if n['id'] in pinned and n['id'] not in top_ids]
                row_nodes.extend(top + extra)
            omitted += max(0, len(in_layer) - len(row_nodes))
        else:
            in_layer = sorted(in_layer, key=lambda n: (-n['mass'], n['group'], n['concept']))
            cap_per_layer = 16 if is_bank_view else MAX_GRAPH_CONCEPTS_PER_LEVEL
            top = in_layer[:cap_per_layer]
            top_ids = {n['id'] for n in top}
            extra = [n for n in in_layer[cap_per_layer:] if n['id'] in pinned and n['id'] not in top_ids]
            row_nodes = sorted(top + extra, key=lambda n: (n['group'], -n['mass'], n['concept']))
            omitted += max(0, len(in_layer) - len(row_nodes))
        count = len(row_nodes)
        spacing = 1.55 if is_bank_view else 1.45
        for idx, n in enumerate(row_nodes):
            x_pos = (idx - (count - 1) / 2.) * spacing
            place[n['id']] = (x_pos, float(lyr))
            visible_nodes.append(n)

    vis_ids = set(place)
    edges_pool = [e for e in (graph.get('edges') or ()) if e['source'] in vis_ids and e['target'] in vis_ids]
    if selected in place:
        shown = [e for e in edges_pool if selected in (e['source'], e['target'])]
        near = {selected} | {e['source'] for e in shown} | {e['target'] for e in shown}
    elif is_bank_view:
        shown = list(edges_pool)
        near = None
    else:
        strongest, by_child, slot_edges = {}, {}, []
        for e in edges_pool:
            if e.get('kind') == 'slot':
                slot_edges.append(e)
            elif e['kind'] == 'porta a':
                if e.get('lift', 0) > strongest.get(e['source'], {}).get('lift', 0):
                    strongest[e['source']] = e
                by_child.setdefault(e['target'], []).append(e)
        multi_parents = []
        for child_edges in by_child.values():
            ranked = sorted(child_edges, key=lambda e: -(e.get('parent_share', e['weight'])))
            multi_parents.extend(ranked[:2])
        seen_pairs, shown = set(), []
        for e in list(strongest.values()) + multi_parents + slot_edges:
            pair = (e['source'], e['target'])
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                shown.append(e)
        near = None

    figure = go.Figure()
    for e in shown:
        (x0, y0), (x1, y1) = place[e['source']], place[e['target']]
        inside = e['kind'] == 'legge'
        xs = [x0, (x0 + x1) / 2., x1]
        ys = [y0, y0 - .22, y1] if inside else [y0, (y0 + y1) / 2., y1]
        rel = ('legge nel contesto' if inside else
               'slot ortogonale' if e.get('kind') == 'slot' else
               'continuità' if e.get('continuation') else 'specializza in')
        pshare = f" · quota padre {e['parent_share']:.0%}" if not inside and 'parent_share' in e else ''
        strength = e.get('parent_share', e['weight']) if not inside else e['weight']
        edge_color = ('rgba(217,72,15,.65)' if inside else
                      'rgba(230,119,0,.58)' if e.get('kind') == 'slot' else
                      '#adb5bd' if e.get('continuation') else 'rgba(44,111,187,.52)')
        figure.add_scatter(x=xs, y=ys, mode='lines', showlegend=False, hoverinfo='text',
                           hovertext=f"{e['source']} → {e['target']} ({rel}) · peso {e['weight']:.2f}{pshare}",
                           line=dict(width=1.4 + 3.8 * min(float(strength), 1.),
                                     dash='dot' if inside else 'solid',
                                     color=edge_color))

    faded = lambda n: near is not None and n['id'] not in near
    level_palette = {1: '#1c7ed6', total_layers: '#0ca678'}
    def _node_color(n):
        if faded(n):
            return '#dee2e6'
        if n['id'] == selected:
            return '#d9480f'
        k = n.get('kind')
        if k == 'bank_slot':
            return '#e67700'
        if k == 'bank_root':
            return '#1c7ed6'
        if k == 'bank_compose':
            return '#0ca678'
        return level_palette.get(n['layer'], '#5c7cfa')

    def _node_symbol(n):
        k = n.get('kind')
        if k == 'bank_slot':
            return 'square'
        if k == 'bank_compose':
            return 'diamond'
        return 'circle'

    def _node_hover(n):
        k = n.get('kind')
        if k == 'bank_slot':
            return (f"<b>Slot Concettuale Ortogonale {n['concept']}</b> "
                    f"({int(n.get('members') or 0):,} simboli · {int(n.get('dim') or 0)} col. ortogonali)<br>"
                    f"Parole tipiche scoperte dalla CP: {', '.join(n.get('enters') or ())}<br>"
                    "Decadimento incrociato nullo: gli altri slot restano intatti.")
        if k in ('bank_root', 'bank_compose'):
            return f"<b>{n.get('role', n['id'])}</b><br>{', '.join(n.get('enters') or ())}"
        g_idx = int(n.get('group', 1))
        g_name = group_labels.get(g_idx, f'vista {g_idx}')
        return (f"<b>{n.get('role', 'concetto').capitalize()} {n['id']}</b> "
                f"({g_name} · {n['mass']:.1%})<br>"
                f"Contesto distintivo: {', '.join(n.get('enters') or ())}<br>"
                f"Token distintivi predetti: {', '.join(n.get('follows') or ())}")

    show_head = chosen_head == 0 and len(heads) > 1
    figure.add_scatter(
        x=[place[n['id']][0] for n in visible_nodes],
        y=[place[n['id']][1] for n in visible_nodes],
        mode='markers+text',
        text=[_node_badge(n, show_head=show_head) for n in visible_nodes],
        textposition='bottom center',
        showlegend=False,
        customdata=[n['id'] for n in visible_nodes],
        textfont=dict(size=10.5, color=['#adb5bd' if faded(n) else '#212529' for n in visible_nodes]),
        marker=dict(
            size=[20 + 26 * min(float(n['mass']), 1.) for n in visible_nodes],
            color=[_node_color(n) for n in visible_nodes],
            symbol=[_node_symbol(n) for n in visible_nodes],
            line=dict(width=2, color='#ffffff'),
        ),
        hovertext=[_node_hover(n) for n in visible_nodes],
        hoverinfo='text',
    )
    max_cols = max(1, max(sum(1 for n in visible_nodes if n['layer'] == lyr) for lyr in layers))
    spacing = 1.55 if is_bank_view else 1.45
    half_span = max(2.4, (max_cols * spacing) / 2. + .8)
    view_title = group_labels.get(chosen_head, f'Punto di vista {chosen_head}') if chosen_head > 0 else 'Tutte le viste (mappa multi-concetto)'
    extra_note = f' · principali su +{omitted} concetti minori' if omitted > 0 else ''
    figure.update_layout(
        height=max(290, 160 * len(layers) + 95),
        margin=dict(l=215, r=30, t=48, b=50),
        plot_bgcolor='#f8f9fa',
        title=f'Grafo dei concetti · {view_title}{extra_note}',
        uirevision=f'network-graph:{chosen_head}',
        clickmode='event',
        hovermode='closest',
        xaxis=dict(visible=False, range=[-half_span, half_span]),
        yaxis=dict(
            tickvals=[float(lyr) for lyr in layers],
            ticktext=[_level_label(lyr, total_layers, is_bank=is_bank_view) for lyr in layers],
            range=[max(layers) + .6, min(layers) - .45],
            gridcolor='rgba(0,0,0,0.06)',
            zeroline=False,
        ),
    )
    return figure


def network_graph_info(graph, selected):
    """Self-explanatory inspector card for any selected hierarchical concept or orthogonal multi-concept slot."""
    by = {n['id']: n for n in graph['nodes']}
    if selected not in by:
        return None
    n = by[selected]
    group_labels = {int(k): str(v) for k, v in (graph.get('group_labels') or {}).items()}
    v_label = group_labels.get(int(n.get('group', 1)), f"vista {n.get('group', 1)}")
    if n.get('kind') == 'bank_slot':
        return dbc.Alert([
            html.Div([html.B(f"Slot Concettuale Ortogonale {n['concept']}"),
                      f" ({v_label}) · {int(n.get('members') or 0):,} simboli · {int(n.get('dim') or 0)} coordinate ortogonali"]),
            html.Div([html.B('Parole distintive scoperte dalla CP: '), ', '.join(n.get('enters') or ()) or '—'], className='small mt-1'),
            html.Div('Questo slot si aggiorna solo quando compare un simbolo della sua famiglia semantica, '
                     'mantenendo intatti tutti gli altri concetti estratti dal contesto.', className='small text-muted mt-1'),
        ], color='warning', className='py-2 px-3 my-2 small')
    out = sorted([e for e in graph['edges'] if e['source'] == selected], key=lambda e: -e['weight'])
    into = sorted([e for e in graph['edges'] if e['target'] == selected],
                  key=lambda e: -(e.get('parent_share', e['weight'])))
    out_label = lambda e: ('contribuisce a' if e['kind'] == 'slot' else
                           'si specializza nello strato successivo in' if e['kind'] == 'porta a' else
                           'confine condiviso con')
    in_label = lambda e: ('riceve da' if e['kind'] == 'slot' else
                          'eredita dallo strato superiore da' if e['kind'] == 'porta a' else
                          'confine condiviso con')
    in_metric = lambda e: (f"{e['parent_share']:.0%} delle posizioni" if e['kind'] == 'porta a' and 'parent_share' in e
                           else f"{e['weight']:.2f}")
    rows = [html.Tr([html.Td(in_label(e)), html.Td(f"{e['source']} · {_concept_name(by[e['source']])}"), html.Td(in_metric(e))])
            for e in into if e['source'] in by] + \
           [html.Tr([html.Td(out_label(e)), html.Td(f"{e['target']} · {_concept_name(by[e['target']])}"), html.Td(f"{e['weight']:.3%}")])
            for e in out if e['target'] in by]
    role_title = n.get('role', 'concetto').capitalize()
    coverage = (f" · {n['parent_count']} genitori, quota visibile {n['displayed_share']:.1%}"
                if n.get('parent_count') else '')
    return html.Div([html.P([html.B(f"{role_title} {n['id']}"), coverage,
                             f" (livello {n['layer']}, {v_label}, massa {n['mass']:.1%}) · ",
                             html.B('contesto distintivo: '), ', '.join(n.get('enters') or ()) or '—', ' · ',
                             html.B('esiti distintivi predetti: '), ', '.join(n.get('follows') or ()) or '—'],
                            className='small mb-1 mt-2'),
                     dbc.Table(html.Tbody(rows), size='sm', bordered=True, className='small') if rows else
                     html.P('Nessun altro collegamento nel campione visibile.', className='small text-muted')])


def footprint_view(item):
    """The main sizes of the model while it learns, grouped by what they help to tune."""
    return concept_footprint_view(item)


def build_view(build):
    if not build:
        return html.P('Nessuna preparazione ancora.', className='small text-muted')
    result = build.get('result') or {}
    progress = result.get('progress') or {}
    share = 100*progress.get('written_mb', 0)/max(progress.get('target_mb', 1), 1)
    status = {'queued': 'in partenza', 'running': 'in corso', 'pausing': 'si sta fermando', 'paused': 'in pausa',
              'interrupted': 'interrotta da un riavvio (riparte da sola)', 'completed': 'pronta', 'failed': 'errore'}.get(build['status'], build['status'])
    extras = build['request'].get('extras') or []
    lines = [html.P(f"Miscela «{build['request']['mixture']}»" + (f" + {', '.join(extras)}" if extras else '') + f" · {status} · {build.get('phase') or ''}",
                    className='small mb-1'),
             dbc.Progress(value=min(share, 100), label=f"{progress.get('written_mb', 0):,.0f} di circa {progress.get('target_mb', 0):,} MB",
                          style={'height': '20px'}, className='mb-1')]
    if progress:
        records = progress.get('records', {})
        lines.append(html.Small(f"File letti {progress.get('files_done', 0)} di {progress.get('files', 0)} · documenti: "
                                f"{records.get('train', 0):,} per imparare, {records.get('validation', 0):,} di validazione, "
                                f"{records.get('test', 0):,} di test", className='text-muted'))
    if build.get('error'):
        lines.append(dbc.Alert(build['error'], color='danger', className='mt-2'))
    if result.get('corpus_name'):
        lines.append(html.P(f"Testo pronto: {result['corpus_name']}. Ora puoi metterlo in coda.", className='small text-success mt-1'))
    return html.Div(lines)


FORMATS = 'testo, Markdown, Python, ZIP, EPUB, DOCX, PDF'


def step(number, title, *children, folding=False):
    """A step of the page. A folding step (preparing texts, creating a queue) closes by itself once a queue exists:
    it is needed rarely then, and its heading stays, with the button that opens it."""
    if not folding:
        return dbc.Card(dbc.CardBody([html.H4(f'{number} · {title}'), *children]), className='my-3', color='primary', outline=True)
    head = html.Div([html.H4(f'{number} · {title}', className='mb-0 me-3'),
                     dbc.Button('Apri', id=f'lm-step{number}-toggle', size='sm', outline=True, color='primary')],
                    className='d-flex align-items-center')
    return dbc.Card(dbc.CardBody([head, dbc.Collapse(html.Div(list(children), className='mt-2'), id=f'lm-step{number}-body',
                                                     is_open=True)]), className='my-3', color='primary', outline=True)


layout = html.Div([
    dbc.Alert(id='lm-guide', color='info', className='my-3'),
    step(1, 'Prepara i testi',
         html.P("Il modello impara dai testi che prepari qui. Puoi usare una miscela pubblica (italiano e inglese, più codice, comandi, "
                "musica, immagini, suoni e video a scelta) oppure i tuoi documenti, o entrambi.", className='small'),
         html.H6('Una miscela pubblica'),
         html.P("Il server scarica le fonti una alla volta da versioni fissate, verifica ogni file, tiene solo il testo e cancella il resto. "
                "Si mette in pausa e riprende senza perdere nulla.", className='small text-muted mb-1'),
         dbc.Row([dbc.Col(dcc.Dropdown(id='lm-long-mixture', placeholder='Scegli la quantità di dati', clearable=False), md=6),
                  dbc.Col([dbc.Button('Prepara i dati', id='lm-long-build', color='primary', className='me-2'),
                           dbc.Button('Pausa', id='lm-long-build-pause', outline=True, color='warning', className='me-2'),
                           dbc.Button('Riprendi', id='lm-long-build-resume', outline=True, color='primary')], md=6)], className='mb-2'),
         html.Div(id='lm-long-mixture-info', className='small text-muted'),
         dbc.Label('Altri dati da aggiungere (facoltativi)', className='mt-2 mb-0'),
         dbc.Checklist(id='lm-long-extras', value=[], inline=True, className='small'),
         html.Div(id='lm-long-extras-info', className='small text-muted mb-2'),
         html.Div(id='lm-long-build-status', role='status', className='small'), html.Div(id='lm-long-build-view'),
         dbc.Accordion([dbc.AccordionItem(html.Div(id='lm-long-sources'), title='Fonti, licenze e riferimento fisso')],
                       start_collapsed=True, className='my-2'),
         html.H6('I tuoi documenti', className='mt-3'),
         html.P(f"Scegli un file ({FORMATS}, oppure .jsonl con un campo «text» per riga) e premi il pulsante: viene caricato a pezzi e "
                "convertito in testo. Quando è pronto compare fra i testi del passo 2.", className='small text-muted mb-1'),
         html.Div(id='lm-file-upload'), html.Div(id='lm-upload-status', role='status', className='small'), folding=True),
    step(2, 'Crea la coda e avvia',
         html.P("La coda impara i testi uno dopo l'altro: ognuno parte da ciò che hanno imparato i precedenti e aggiunge il suo, senza "
                "dimenticare nulla. Il vocabolario (32.000 token) si impara una volta, all'avvio, dai testi che sono in coda in quel momento: "
                "metti subito tutti quelli che vuoi.", className='small'),
         dbc.Label('Testi da imparare, in ordine'),
         dcc.Dropdown(id='lm-long-corpora', multi=True, placeholder='Scegli uno o più testi preparati al passo 1', className='mb-2'),
         html.Div(id='lm-long-size-info', className='small text-muted mb-2'),
         dbc.Label('Domande di prova (una per riga, al massimo 6; vuoto = domande predefinite in italiano e inglese)'),
         dbc.Textarea(id='lm-long-questions', rows=3, placeholder='Ciao! Chi sei?\nQual è la capitale della Francia?'),
         dbc.Accordion([dbc.AccordionItem([
             dbc.Label('Modello generativo'),
             dcc.Dropdown(id='lm-long-architecture', clearable=False, value='tabular-next',
                          options=[dict(label='ACAN 15.0 · tabellare unificato a grafo di concetti e stato ibrido', value='tabular-next')]),
             html.Small("Il testo diventa una tabella di profili, appartenenze, residui, banca multi-concetto (CP), "
                        "associazioni relazionali congelate e tracce del prefisso. Lo stesso ConceptModel delle tabelle "
                        "combina il grafo gerarchico con l'attenzione a stato concettuale ibrido O(T)/O(1) per predire il prossimo simbolo.", className='text-muted d-block mb-2'),
             dbc.Row([dbc.Col(dbc.InputGroup([dbc.InputGroupText('Salva ogni'), dbc.Input(id='lm-long-save', type='number', value=10, min=1, max=10000), dbc.InputGroupText('passi')]), md=6),
                      dbc.Col(dbc.InputGroup([dbc.InputGroupText('Tieni per sempre ogni'), dbc.Input(id='lm-long-milestone', type='number', value=100, min=0, max=10000000), dbc.InputGroupText('passi')]), md=6)],
                     className='mb-1'),
             html.Small("Ogni corpus viene letto in streaming additivo (una o più passate configurabili) con continuità esatta fra testi della stessa coda (warm-start da checkpoint v11, retrocompatibile v4–v10) e revisione morfogenetica periodica (validata paired 1-SE). "
                        "Si salva periodicamente, a ogni pausa e alla fine; «0» non tiene salvataggi permanenti.", className='text-muted d-block mb-2'),
             dbc.Label('Profilo del modello'),
             dcc.Dropdown(id='lm-long-tabular-profile', clearable=False, value='auto', options=[
                 dict(label='Automatico (consigliato): strati, concetti e operatore condizionale scalati automaticamente dalla RAM', value='auto'),
                 dict(label='Prova rapida: 100k token in tutto, verifica immediata', value='quick'),
                 dict(label='Corpus intero: tutti i token, capacità automatica dalla RAM', value='full'),
                 dict(label='Personalizzato: mostra i parametri avanzati', value='custom')]),
             html.Small('In modalità Automatico concetti, strati e operatore condizionale si adattano dinamicamente ai dati e alla RAM della macchina, senza tetti fissi.', className='text-muted d-block mb-2'),
             html.Div([
                 dbc.Row([
                     dbc.Col([dbc.Label('Contesto documento (token)'),
                              dbc.Input(id='lm-long-tabular-context', type='number', value=1_048_576, min=1),
                              html.Small('Massima lunghezza di un singolo documento tra due EOS; le colonne di prefisso leggono l’intero documento in O(1).', className='text-muted d-block')], md=4),
                     dbc.Col([dbc.Label('Base rango semantico L'),
                              dbc.Input(id='lm-long-tabular-dim', type='number', value=32, min=1),
                              html.Small('Larghezza base dello spazio del bersaglio (si espande fino a L=128 su vocabolari grandi).', className='text-muted d-block')], md=4),
                     dbc.Col([dbc.Label('Orizzonte compatibilità'),
                              dbc.Input(id='lm-long-tabular-segments', type='number', value=32, min=1),
                              html.Small('Mantenuto per compatibilità con le configurazioni salvate precedenti.', className='text-muted d-block')], md=4),
                 ], className='mb-2'),
                 dbc.Row([
                     dbc.Col([dbc.Label('Limite concetti (0 = automatico dalla RAM)'),
                              dbc.Input(id='lm-long-tabular-concepts', type='number', value=0, min=0),
                              html.Small('0 = nessun tetto fisso, scala automaticamente con la RAM disponibile (concetti, strati e K_cond); imposta >= 2 per limitare manualmente.', className='text-muted d-block')], md=3),
                     dbc.Col([dbc.Label('Token massimi (0 = tutti)'),
                              dbc.Input(id='lm-long-tabular-max-tokens', type='number', value=0, min=0),
                              html.Small('Token usati in totale; 0 = intero corpus letto in streaming.', className='text-muted d-block')], md=3),
                     dbc.Col([dbc.Label('Intervallo revisione (token)'),
                              dbc.Input(id='lm-long-tabular-step-rows', type='number', value=200000, min=1),
                              html.Small('Frequenza dei checkpoint e della scala di avanzamento.', className='text-muted d-block')], md=3),
                     dbc.Col([dbc.Label('Temperatura di decodifica'),
                              dbc.Input(id='lm-long-tabular-temperature', type='number', value=1.0, min=0.01, step=0.05),
                              html.Small('Più bassa = più deterministico; più alta = più vario.', className='text-muted d-block')], md=3),
                 ], className='mb-2'),
                  dbc.Row([
                     dbc.Col([dbc.Label('Righe di bootstrap iniziale del grafo'),
                               dbc.Input(id='lm-long-tabular-refine', type='number', value=20000, min=2),
                               html.Small('Prefisso su cui il grafo scopre i primi strati; oltre questo numero le statistiche si sommano in streaming e il grafo cresce online in strati e concetti con split bayesiani e fusioni paired 1-SE.', className='text-muted d-block')], md=6),
                     dbc.Col([dbc.Label('Passate sul testo (epoche)'),
                               dbc.Input(id='lm-long-tabular-passes', type='number', value=1, min=1, max=20, step=1),
                               html.Small('1 = singola passata streaming (consigliato sui corpus grandi); >= 2 rilegge i documenti in ordine rimescolato per affinare ulteriormente la NLL.', className='text-muted d-block')], md=6),
                  ], className='mb-2'),
             ], id='lm-long-tabular-advanced', style={'display': 'none'}),
         ], title='Impostazioni (facoltative: i valori proposti vanno bene)')], start_collapsed=True, className='my-2'),
         dbc.Button('Crea la coda e avvia', id='lm-long-start', color='primary', className='mt-2'),
         html.Div(id='lm-long-start-status', role='status', className='small mt-1'), folding=True),
    step(3, 'Segui la coda',
         html.P("Qui vedi in tempo reale a che punto è ogni passo, come si adatta la gerarchia dei concetti e cosa risponde il modello. "
                "Il server esegue un'operazione pesante alla volta: mentre la coda impara, la preparazione di nuovi dati e la scrittura libera attendono la pausa o il completamento.", className='small'),
         dbc.Row([dbc.Col(dcc.Dropdown(id='lm-long-queue', placeholder='Scegli la coda', clearable=False), md=6),
                  dbc.Col([dbc.Button('Pausa e salva', id='lm-long-pause', color='warning', className='me-2'),
                           dbc.Button('Riprendi', id='lm-long-resume', color='primary', className='me-2'),
                           dbc.Button('Apri nel passo 4', id='lm-long-chart', outline=True, color='primary', className='me-2')], md=6)], className='mb-2'),
         html.Div(id='lm-long-queue-view'),
         html.Div(id='lm-long-queue-status', role='status', className='small'),
         dbc.Accordion([dbc.AccordionItem([
             dbc.Row([dbc.Col(dcc.Dropdown(id='lm-long-add-corpus', placeholder='Un testo già preparato'), md=8),
                      dbc.Col(dbc.Button('Aggiungi in fondo alla coda', id='lm-long-add', outline=True, color='primary'), md=4)], className='mb-2'),
             html.Small(f'Oppure un documento dal computer ({FORMATS}): viene caricato, convertito in testo e aggiunto in fondo alla coda scelta. '
                        'Usa il vocabolario della coda, imparato all\'avvio.', className='text-muted d-block'),
             html.Div(id='lm-long-file-upload'), html.Div(id='lm-long-upload-status', role='status', className='small'),
             dcc.Store(id='lm-long-upload-state'),
         ], title='Aggiungi un testo alla coda')], start_collapsed=True, className='my-2'),
         html.H5('Il modello mentre impara', className='mt-3'),
         html.Div(id='lm-long-footprint'), html.Div(id='lm-long-graph'), dcc.Store(id='lm-long-graph-key'),
         html.H5('Cosa risponde', className='mt-3'),
         html.P("Le stesse domande a ogni salvataggio, con la stessa estrazione casuale: le differenze vengono solo da ciò che il modello ha "
                "imparato. Per fargli domande libere e scaricarlo: passo 4.", className='small'),
         html.Div(id='lm-long-answers'),
         html.Div(id='lm-answer-walk'),
         html.Div(dcc.Graph(id='lm-answer-graph', config={'displaylogo': False}), id='lm-answer-graph-box', style={'display': 'none'}),
         html.Div(id='lm-answer-walk-detail'),
         dcc.Store(id='lm-answer-paths', storage_type='session'), dcc.Store(id='lm-answer-walk-state', storage_type='session')),
    dcc.Store(id='lm-long-catalog'), dcc.Store(id='lm-long-builds'), dcc.Store(id='lm-steps-folded'), dcc.Store(id='lm-network-selected', storage_type='session'), dcc.Interval(id='lm-long-poll', interval=5000),
])


def guide(state, builds):
    """What to do now, from the state of the workspace: one sentence and the step to go to."""
    if not state:
        return 'Collegamento al server in corso…'
    running = next((item for item in builds or [] if item['status'] in ('queued', 'running', 'pausing')), None)
    paused = next((item for item in builds or [] if item['status'] in ('paused', 'interrupted')), None)
    corpora = [item for item in state.get('corpora', []) if item['status'] == 'ready']
    found = queues(state.get('jobs', []))
    active = [items for items in found.values() if any(job['status'] in ('queued', 'preparing', 'running', 'pausing') for job in items)]
    if active:
        items = active[0]
        job = current_item(items)
        order = (job['config'].get('series') or {}).get('order', 0)+1
        progress = job['progress'] or {}
        if job['status'] in ('queued', 'preparing') or not reading(progress):
            now = f"La coda sta preparando i token del testo {order} di {len(items)} ({job['config']['series'].get('label', '')}): poi comincia a imparare da sola."
        else:
            now = f"La coda sta imparando il testo {order} di {len(items)}: passo {progress.get('step', 0):,} di {job['config']['total_steps']:,}."
        learned = [item for item in items if item['status'] == 'completed']
        tail = (' Puoi seguirla al passo 3; un testo che ha finito si prova e si scarica al passo 4.' if learned else
                ' Seguila al passo 3. Per provarlo e scaricarlo aspetta che un testo finisca (passo 4).')
        return [html.B('Adesso: '), now, tail]
    if running:
        return [html.B('Adesso: '), 'si stanno preparando i dati (passo 1). Quando sono pronti, crea la coda al passo 2.']
    waiting = [job for items in found.values() for job in items if job['status'] in ('paused', 'interrupted')]
    if waiting:                                                 # which queue is waiting, among the others
        job = max(waiting, key=lambda job: job.get('updated') or 0)
        label = (job['config'].get('series') or {}).get('label') or job['config'].get('name', '')
        where = f"passo {(job['progress'] or {}).get('step', 0):,} di {job['config'].get('total_steps') or 0:,}"
        return [html.B('Adesso: '), f"la coda «{label}» (#{job['id'][:4]}, {where}) è in pausa. Per continuare "
                "sceglila e premi «Riprendi» al passo 3."]
    if paused:
        return [html.B('Adesso: '), 'la preparazione dei dati è in pausa: premi «Riprendi» al passo 1.']
    if found and all(job['status'] == 'completed' for items in found.values() for job in items):
        return [html.B('Adesso: '), "la coda ha finito. Prova il modello e scaricalo al passo 4 (scegli l'ultimo testo), "
                "aggiungi altri testi al passo 3, oppure crea una coda nuova al passo 2."]
    if not corpora:
        return [html.B('Per cominciare: '), 'prepara una miscela pubblica o carica i tuoi documenti al passo 1.']
    return [html.B('Prossimo passo: '), 'scegli i testi al passo 2 e premi «Crea la coda e avvia».']


def register(app):
    @app.callback(Output('lm-step1-body', 'is_open'), Output('lm-step2-body', 'is_open'),
                  Output('lm-step1-toggle', 'children'), Output('lm-step2-toggle', 'children'), Output('lm-steps-folded', 'data'),
                  Input('lm-step1-toggle', 'n_clicks'), Input('lm-step2-toggle', 'n_clicks'), Input('lm-state', 'data'),
                  State('lm-step1-body', 'is_open'), State('lm-step2-body', 'is_open'), State('lm-steps-folded', 'data'))
    def fold_steps(first, second, state, open1, open2, decided):
        # Once, when the projects arrive: steps 1 and 2 close if a queue exists. Then only the buttons change them.
        trigger = dash.ctx.triggered_id
        if trigger == 'lm-step1-toggle':
            open1 = not open1
        elif trigger == 'lm-step2-toggle':
            open2 = not open2
        elif state and not decided:
            open1 = open2 = not (state.get('jobs') or [])
            decided = True
        else:
            return (dash.no_update,) * 5
        label = lambda shown: 'Chiudi' if shown else 'Apri'
        return open1, open2, label(open1), label(open2), decided

    @app.callback(Output('lm-network-graph', 'figure'), Output('lm-network-info', 'children'), Output('lm-network-selected', 'data'),
                  Input('lm-network-graph', 'clickData'), Input('lm-network-data', 'data'), Input('lm-network-head', 'value'),
                  State('lm-network-selected', 'data'), prevent_initial_call=True)
    def explore(click, graph, head, selected):
        # A click chooses a concept (a second click on it lets it go); switching head clears an out-of-view selection.
        if not graph:
            return dash.no_update, None, selected
        if dash.ctx.triggered_id == 'lm-network-head' and head and selected:
            by_id = {n['id']: n for n in graph.get('nodes') or ()}
            if selected in by_id and by_id[selected].get('group') != int(head):
                selected = None
        elif dash.ctx.triggered_id == 'lm-network-graph' and click:
            chosen = (click.get('points') or [{}])[0].get('customdata')
            if chosen:
                selected = None if chosen == selected else chosen
        return network_graph_figure(graph, selected, head=head), network_graph_info(graph, selected), selected

    @app.callback(Output('lm-long-catalog', 'data'), Output('lm-long-builds', 'data'),
                  Input('lm-long-poll', 'n_intervals'), Input('lm-workspace', 'data'), State('tabs', 'value'),
                  State('lm-long-catalog', 'data'))
    def refresh(interval, workspace, tab, catalog):
        if tab != 'Generative' or not workspace:
            return dash.no_update, dash.no_update
        try:
            return catalog or backend(workspace, '/dialogue-data'), backend(workspace, '/builds')
        except ValueError:
            return dash.no_update, dash.no_update

    @app.callback(Output('lm-long-mixture', 'options'), Output('lm-long-mixture', 'value'), Output('lm-long-sources', 'children'),
                  Input('lm-long-catalog', 'data'), State('lm-long-mixture', 'value'))
    def mixtures(catalog, current):
        if not catalog:
            return [], None, 'Il servizio di addestramento non è collegato o va aggiornato.'
        options = [dict(label=item['title'], value=item['id']) for item in catalog['mixtures']]
        sources = html.Div([html.Ul([html.Li([html.A(item['title'], href=item['page'], target='_blank', rel='noopener noreferrer'),
                                              f" · {item['license']} · lingue: {', '.join(item['languages'])}"]) for item in catalog['sources']],
                                    className='small'),
                            html.P(catalog['reference'], className='small')])
        return options, current or options[0]['value'], sources

    @app.callback(Output('lm-long-extras', 'options'), Input('lm-long-catalog', 'data'))
    def extras(catalog):
        return [dict(label=item['title'], value=item['id']) for item in (catalog or {}).get('domains', [])]

    @app.callback(Output('lm-long-extras-info', 'children'), Input('lm-long-extras', 'value'), State('lm-long-catalog', 'data'))
    def extras_info(chosen, catalog):
        items = [item for item in (catalog or {}).get('domains', []) if item['id'] in (chosen or [])]
        if not items:
            return ("Il testo italiano e inglese è il punto di partenza. Si possono aggiungere codice, comandi bash, musica (ABC), "
                    "immagini, suoni e video: il tokenizer impara da tutto insieme.")
        lines = [html.Li(f"{item['title']}: circa {item['corpus_mb']:,} MB di dati, {item['download_mb']:,} MB da scaricare · {'; '.join(item['sources'])}")
                 for item in items]
        hint = []
        if any(item['id'] in ('images', 'audio', 'video') for item in items):
            hint.append(html.Li("Per imparare immagini, suoni o video interi alza «Token letti per pezzo» (un'immagine circa 1.060 token, "
                                "una cifra pronunciata e un video di cifre meno di 2.048: con «Token letti per pezzo» a 2.048 entrano interi) e metti fra le domande di prova, per esempio, "
                                "«Disegna la cifra 7.»."))
        return html.Ul(lines + hint)

    @app.callback(Output('lm-long-mixture-info', 'children'), Input('lm-long-mixture', 'value'), State('lm-long-catalog', 'data'))
    def mixture_info(mixture, catalog):
        item = next((item for item in (catalog or {}).get('mixtures', []) if item['id'] == mixture), None)
        if not item:
            return None
        return (f"Testo finale circa {item['corpus_mb']:,} MB (italiano {item['languages']['it']:,} MB, inglese {item['languages']['en']:,} MB); "
                f"si scaricano circa {item['download_mb']/1024:,.1f} GB, un file alla volta. Le conversazioni in italiano sono la parte "
                "più scarsa: l'italiano viene soprattutto da Wikipedia e FineWeb-2.")

    @app.callback(Output('lm-long-build-view', 'children'), Input('lm-long-builds', 'data'))
    def builds(items):
        return build_view((items or [None])[0])

    @app.callback(Output('lm-long-build-status', 'children'),
                  Input('lm-long-build', 'n_clicks'), Input('lm-long-build-pause', 'n_clicks'), Input('lm-long-build-resume', 'n_clicks'),
                  State('lm-workspace', 'data'), State('lm-long-mixture', 'value'), State('lm-long-builds', 'data'),
                  State('lm-long-extras', 'value'), prevent_initial_call=True)
    def build_action(start, pause, resume, workspace, mixture, items, extras=None):
        latest = (items or [None])[0]
        try:
            if dash.ctx.triggered_id == 'lm-long-build':
                backend(workspace, '/builds', 'POST', dict(mixture=mixture, extras=list(extras or [])))
                return 'Preparazione avviata: il primo file è in download.'
            if not latest:
                raise ValueError('Nessuna preparazione da mettere in pausa o riprendere.')
            action = 'pause' if dash.ctx.triggered_id == 'lm-long-build-pause' else 'resume'
            backend(workspace, f"/builds/{latest['id']}/{action}", 'POST', {})
            return 'Pausa richiesta: il punto raggiunto viene salvato.' if action == 'pause' else 'Preparazione ripresa.'
        except ValueError as exc:
            return dbc.Alert(str(exc), color='warning')

    @app.callback(Output('lm-long-corpora', 'options'), Output('lm-long-add-corpus', 'options'),
                  Output('lm-long-queue', 'options'), Output('lm-long-queue', 'value'),
                  Input('lm-state', 'data'), State('lm-long-queue', 'value'))
    def queue_options(state, current):
        if not state:
            return [], [], [], None
        corpora = [dict(label=f"{item['name']} ({item['received']/1048576:,.1f} MB)", value=item['id'])
                   for item in state.get('corpora', []) if item['status'] == 'ready']
        found = queues(state.get('jobs', []))
        options = [dict(label=f"{items[0]['config']['name'].split(' · ')[0]} · {len(items)} testi · #{key[:4]}", value=key) for key, items in found.items()]
        value = current if current in found else (options[0]['value'] if options else None)
        return corpora, corpora, options, value

    @app.callback(Output('lm-long-queue-view', 'children'), Input('lm-state', 'data'), Input('lm-long-queue', 'value'))
    def queue_view(state, queue):
        items = queues((state or {}).get('jobs', [])).get(queue)
        if not items:
            return html.P('Nessuna coda ancora.', className='small text-muted')
        job = current_item(items)
        note = None
        if job and job.get('error'):
            note = dbc.Alert(f"Testo {job['config']['series']['order']+1}: {job['error']}", color='danger')
        return html.Div([queue_table(items), note])

    @app.callback(Output('lm-long-tabular-advanced', 'style'), Output('lm-long-tabular-context', 'value'),
                  Output('lm-long-tabular-dim', 'value'), Output('lm-long-tabular-segments', 'value'),
                  Output('lm-long-tabular-concepts', 'value'), Output('lm-long-tabular-max-tokens', 'value'),
                  Output('lm-long-tabular-step-rows', 'value'), Output('lm-long-tabular-temperature', 'value'),
                  Input('lm-long-tabular-profile', 'value'), State('lm-state', 'data'))
    def tabular_profile(choice, state):
        capabilities = (state or {}).get('capabilities') or {}
        memory = int(capabilities.get('memory_mb') or 0) or 4096
        auto_step = max(50_000, memory * 64)             # scales with machine RAM
        presets = {
            'auto': (1_048_576, 32, 32, 0, 0, auto_step, 1.0),
            'full': (1_048_576, 32, 32, 0, 0, 200000, 1.0),
            'quick': (1024, 16, 16, 0, 100000, 100000, 1.0),
        }
        if choice == 'custom' or choice not in presets:
            return {'display': 'block'}, *(dash.no_update,) * 7
        values = presets[choice]
        return {'display': 'none'}, *values

    @app.callback(Output('lm-long-start-status', 'children'), Output('lm-long-queue', 'value', allow_duplicate=True),
                  Output('lm-active-job', 'data', allow_duplicate=True),
                  Input('lm-long-start', 'n_clicks'), State('lm-workspace', 'data'), State('lm-long-corpora', 'value'),
                  State('lm-long-save', 'value'), State('lm-long-milestone', 'value'), State('lm-long-questions', 'value'),
                  State('lm-state', 'data'), State('lm-long-tabular-context', 'value'), State('lm-long-tabular-dim', 'value'),
                  State('lm-long-tabular-segments', 'value'), State('lm-long-tabular-concepts', 'value'),
                  State('lm-long-tabular-max-tokens', 'value'), State('lm-long-tabular-step-rows', 'value'),
                  State('lm-long-tabular-temperature', 'value'), State('lm-long-tabular-refine', 'value'),
                  State('lm-long-tabular-passes', 'value'),
                  State('lm-long-architecture', 'value'), prevent_initial_call=True)
    def start(clicks, workspace, corpora, save, milestone, questions, state, context=1_048_576, start_dim=32, segments=32,
              max_concepts=0, max_tokens=0, step_rows=200000, temperature=1.0, refine=20000, passes=1, architecture='tabular-next'):
        try:
            if not corpora:
                raise ValueError('Scegli almeno un testo da imparare.')
            cuda = ((state or {}).get('capabilities') or {}).get('cuda', False)
            req_concepts = 0 if max_concepts in (None, '') else int(max_concepts)
            req_passes = max(1.0, float(passes or 1.0))
            base = dict(profile(cuda), name=QUEUE_NAME, passes=req_passes, save_steps=int(save or 10),
                        architecture=architecture or 'tabular-next', milestone_steps=int(milestone or 0),
                        tabular_context=int(context or 1_048_576), tabular_start_dim=int(start_dim or 32),
                        tabular_feature_segments=int(segments or 32), tabular_max_concepts=req_concepts,
                        tabular_max_tokens=int(max_tokens or 0), tabular_step_rows=int(step_rows or 200000),
                        tabular_decode_temperature=float(temperature or 1.0),
                        tabular_refine_rows=int(refine or 20000),
                        probe_prompts=[line.strip() for line in (questions or '').splitlines() if line.strip()][:6])
            result = backend(workspace, '/queues', 'POST', dict(base=base, corpora=list(corpora)), timeout=120)
            first_job = (result.get('jobs') or [{}])[0].get('id', dash.no_update)
            return result.get('message', 'Coda creata.'), result['queue'], first_job
        except ValueError as exc:
            return dbc.Alert(str(exc), color='warning'), dash.no_update, dash.no_update

    @app.callback(Output('lm-long-queue-status', 'children'), Output('lm-active-job', 'data', allow_duplicate=True),
                  Input('lm-long-add', 'n_clicks'), Input('lm-long-pause', 'n_clicks'), Input('lm-long-resume', 'n_clicks'),
                  State('lm-workspace', 'data'), State('lm-long-queue', 'value'), State('lm-long-add-corpus', 'value'),
                  State('lm-state', 'data'), prevent_initial_call=True)
    def queue_action(add, pause, resume, workspace, queue, corpus, state):
        items = queues((state or {}).get('jobs', [])).get(queue)
        try:
            if not items:
                raise ValueError('Crea o scegli prima una coda.')
            if dash.ctx.triggered_id == 'lm-long-add':
                if not corpus:
                    raise ValueError('Scegli il testo da aggiungere.')
                job = backend(workspace, f'/queues/{queue}/add', 'POST', dict(corpus_id=corpus))
                return f"Aggiunto come testo {job['config']['series']['order']+1}.", dash.no_update
            job = current_item(items)
            if dash.ctx.triggered_id == 'lm-long-pause':
                backend(workspace, f"/jobs/{job['id']}/pause", 'POST')
                return 'Pausa richiesta: salva il punto raggiunto e si ferma. Puoi aggiornare il server tranquillamente.', dash.no_update
            backend(workspace, f"/jobs/{job['id']}/start", 'POST')
            return 'Ripreso dall\'ultimo salvataggio.', job['id']
        except ValueError as exc:
            return dbc.Alert(str(exc), color='warning'), dash.no_update


    @app.callback(Output('lm-long-queue-status', 'children', allow_duplicate=True), Input('lm-long-upload-state', 'data'),
                  State('lm-workspace', 'data'), State('lm-long-queue', 'value'), State('lm-state', 'data'),
                  prevent_initial_call=True)
    def add_uploaded(uploaded, workspace, queue, state):
        """A document just uploaded from the queue section goes to the end of the chosen queue."""
        try:
            if not uploaded or not uploaded.get('id'):
                raise ValueError('Caricamento non riuscito.')
            if not queues((state or {}).get('jobs', [])).get(queue):
                raise ValueError(f"«{uploaded.get('name', 'Il documento')}» è caricato: scegli una coda e aggiungilo dal menu qui sopra.")
            job = backend(workspace, f'/queues/{queue}/add', 'POST', dict(corpus_id=uploaded['id']))
            return f"«{uploaded.get('name', 'Documento')}» aggiunto come testo {job['config']['series']['order']+1} della coda."
        except ValueError as exc:
            return dbc.Alert(str(exc), color='warning')

    @app.callback(Output('lm-job', 'value', allow_duplicate=True), Input('lm-long-chart', 'n_clicks'),
                  State('lm-long-queue', 'value'), State('lm-state', 'data'), prevent_initial_call=True)
    def chart(clicks, queue, state):
        job = current_item(queues((state or {}).get('jobs', [])).get(queue) or [])
        return job['id'] if job else dash.no_update

    @app.callback(Output('lm-guide', 'children'), Input('lm-state', 'data'), Input('lm-long-builds', 'data'))
    def show_guide(state, builds):
        return guide(state, builds)

    @app.callback(Output('lm-job', 'value', allow_duplicate=True), Input('lm-long-queue', 'value'), State('lm-job', 'value'),
                  State('lm-state', 'data'), prevent_initial_call=True)
    def follow_queue(queue, job, state):
        """Step 4 starts on the active or last saved text of the chosen queue."""
        items = queues((state or {}).get('jobs', [])).get(queue) or []
        if not items or (job and any(item['id'] == job for item in items)):
            return dash.no_update
        active = next((item for item in items if item.get('status') in ('running', 'preparing')), None)
        if active is not None:
            return active['id']
        saved = [item for item in items if item['checkpoint']]
        return (saved[-1] if saved else current_item(items))['id']

    def shown_item(items, workspace):
        # The model of the queue to show: the one learning, or the last learned while the next prepares its tokens.
        current = current_item(items)
        learned = [job for job in items if job['checkpoint'] and reading(job['progress'])]
        if not reading(current['progress']) and learned:
            return current, learned[-1], backend(workspace, f"/jobs/{learned[-1]['id']}/footprint?graph=1")
        return current, None, backend(workspace, f"/jobs/{current['id']}/footprint?graph=1")

    @app.callback(Output('lm-long-graph', 'children'), Output('lm-long-graph-key', 'data'),
                  Input('lm-state', 'data'), Input('lm-long-queue', 'value'),
                  State('lm-workspace', 'data'), State('lm-long-graph-key', 'data'))
    def network_graph(state, queue, workspace, shown):
        # The graph of concepts weighs megabytes: drawn again when the hierarchy grows or every 500k tokens.
        items = [job for job in queues((state or {}).get('jobs', [])).get(queue) or [] if job['status'] != 'created']
        if not items:
            return None, None
        current = current_item(items)
        progress = current['progress'] or {}
        live_shape = ((progress.get('structure') or {}).get('network') or progress.get('network') or {}).get('groups')
        c_levels = progress.get('concepts_per_level') or (progress.get('structure') or {}).get('levels') or []
        graph_bucket = int(progress.get('tokens_trained') or (progress.get('structure') or {}).get('done') or 0) // 500_000
        has_graph = bool(progress.get('has_graph') or (progress.get('network_graph') or {}).get('nodes'))
        key = [current['id'], current['status'], current.get('checkpoint'), progress.get('step'),
               bool(reading(progress)), has_graph, live_shape, c_levels, graph_bucket]
        if key == shown:
            return dash.no_update, dash.no_update
        try:
            return graph_section(shown_item(items, workspace)[2]), key
        except ValueError as exc:
            return html.P(str(exc), className='small text-muted'), None

    @app.callback(Output('lm-long-footprint', 'children'), Input('lm-state', 'data'), Input('lm-long-queue', 'value'),
                  State('lm-workspace', 'data'))
    def footprint(state, queue, workspace):
        items = [job for job in queues((state or {}).get('jobs', [])).get(queue) or [] if job['status'] != 'created']
        if not items:
            return html.P('Compaiono quando il primo testo comincia a imparare.', className='small text-muted')
        current = current_item(items)
        try:
            learned = [job for job in items if job['checkpoint'] and reading(job['progress'])]
            if not reading(current['progress']) and learned:
                # The next text is still preparing its tokens: the model is the one learned so far.
                previous = learned[-1]
                order = lambda job: (job['config'].get('series') or {}).get('order', 0)+1
                note = dbc.Alert(f"Il testo {order(current)} sta preparando i token: qui sotto il modello appreso fino al testo "
                                 f"{order(previous)}, da cui il testo {order(current)} ripartirà.", color='info', className='small py-2')
                return html.Div([note, footprint_view(backend(workspace, f"/jobs/{previous['id']}/footprint"))])
            return footprint_view(backend(workspace, f"/jobs/{current['id']}/footprint"))
        except ValueError as exc:
            return html.P(str(exc), className='small text-muted')

    @app.callback(Output('lm-long-answers', 'children'), Input('lm-state', 'data'), Input('lm-long-queue', 'value'),
                  State('lm-workspace', 'data'))
    def answers(state, queue, workspace):
        items = queues((state or {}).get('jobs', [])).get(queue) or []
        learned = [job for job in items if job['status'] != 'created']
        if not learned:
            return answers_view([])
        current = current_item(learned)
        # The text learning now first, then the earlier ones: the answers are those of the last save that has them.
        candidates = [current]+[job for job in reversed(learned) if job is not current and job['checkpoint']]
        try:
            for job in candidates:
                found = backend(workspace, f"/jobs/{job['id']}/answers")
                if found:
                    if job is not current:
                        order = lambda item: (item['config'].get('series') or {}).get('order', 0)+1
                        return html.Div([dbc.Alert(f"Il testo {order(current)} non ha ancora salvato: qui sotto le risposte del modello "
                                                   f"appreso fino al testo {order(job)}.", color='info', className='small py-2'),
                                         answers_view(found, job['id'])])
                    return answers_view(found, job['id'])
            return answers_view([])
        except ValueError as exc:
            return html.P(str(exc), className='small text-muted')

    @app.callback(Output('lm-answer-paths', 'data'), Output('lm-answer-walk-state', 'data'),
                  Input({'type': 'lm-answer-open', 'index': dash.ALL}, 'n_clicks'), State('lm-workspace', 'data'),
                  prevent_initial_call=True)
    def open_answer_walk(clicks, workspace):
        if not isinstance(dash.ctx.triggered_id, dict) or not dash.ctx.triggered[0].get('value'):
            return dash.no_update, dash.no_update             # the table redrawn, not a click
        job, index = dash.ctx.triggered_id['index'].rsplit('|', 1)
        try:
            data = backend(workspace, f'/jobs/{job}/answer-paths') or {}
        except ValueError:
            data = {}
        return dict(data, job=job), dict(question=int(index), trail=[])

    @app.callback(Output('lm-answer-walk-state', 'data', allow_duplicate=True),
                  Input({'type': 'lm-walk-go', 'index': dash.ALL}, 'n_clicks'),
                  Input({'type': 'lm-walk-back', 'index': dash.ALL}, 'n_clicks'), Input('lm-answer-graph', 'clickData'),
                  State('lm-answer-walk-state', 'data'), prevent_initial_call=True)
    def walk_answer(go, back, click, walk):
        if not walk:
            return dash.no_update
        trail = list(walk.get('trail') or [])
        if dash.ctx.triggered_id == 'lm-answer-graph':      # a node of the graph: opened below it, on the same token
            key = ((click or {}).get('points') or [{}])[0].get('customdata')
            if not key or not trail or trail[-1] == key:
                return dash.no_update
            return dict(walk, trail=trail + [key]) if not key.startswith('token:') else dash.no_update
        if not isinstance(dash.ctx.triggered_id, dict) or not dash.ctx.triggered[0].get('value'):
            return dash.no_update
        if dash.ctx.triggered_id['type'] == 'lm-walk-back':
            return dict(walk, trail=trail[:dash.ctx.triggered_id['index'] + 1])
        key = dash.ctx.triggered_id['index']
        if key == 'close':
            return None
        if key.startswith('token:'):                         # a token of the answer: the walk starts again from it
            return dict(walk, trail=[key])
        return dict(walk, trail=trail + [key]) if not trail or trail[-1] != key else dash.no_update

    @app.callback(Output('lm-answer-walk', 'children'), Output('lm-answer-graph', 'figure'), Output('lm-answer-graph-box', 'style'),
                  Output('lm-answer-walk-detail', 'children'), Input('lm-answer-paths', 'data'), Input('lm-answer-walk-state', 'data'))
    def show_answer_walk(data, walk):
        try:
            head, figure, detail = answer_walk_view(data, walk)
        except (KeyError, IndexError, ValueError, TypeError, StopIteration):
            head, figure, detail = None, None, None
        hidden = {'display': 'none'}
        return head, figure if figure is not None else {}, hidden if figure is None else {}, detail
