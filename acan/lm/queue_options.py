"""The options of a queue of the concept network, checked before it starts (no hidden range)."""

BASE=dict(total_steps=1000, sequence_length=128, save_steps=100, save_seconds=300, seed=42, device='auto')
# A step is a piece of new text, and the page sees the step move only when the piece is read: a quarter of a million
# tokens read in minutes, not a million read in a quarter of an hour.
EXTRA=dict(protocol='controlled-v1',routing_profile='concept-pairs-v1',architecture='concepts',
           validation_batches=8,
           milestone_steps=0,chat_probes=False,probe_prompts=[],auto_resume=False,passes=0,warm_start=False,vocabulary=32000,
           concept_memory_mb=0,concept_piece=250_000,concept_context=512,concept_network_growth=True,
           concept_max_layers=0,concept_max_concepts=0,concept_start_layers=0,concept_start_concepts=0,
           concept_growth_kinds=['concetti','strato'])
# Options of the earlier generative models and of the retired networks grafted into language models: accepted from
# older clients and saved projects, and ignored.
RETIRED=('context_refinement','concept_depth','concept_document','concept_paths','graft_fraction','distillation_weight',
         'distillation_temperature','cp_weight','native_size','native_attention','base_model','batch_size','accumulation',
         'learning_rate','slots','window','lora_rank','gradient_checkpointing','control_of','concept_network',
         'concept_network_only','early_stop_patience','early_stop_min_delta')
# The width, the heads and the gates of the network of before said how THAT network grew and mean nothing here: they
# are read from a saved project and dropped, never refused, so a project of before keeps working.
IGNORED=('concept_max_dim','concept_max_heads','concept_start_dim','concept_start_heads','concept_split_usage',
         'concept_layer_usage')
# The growths the unified concept model reads. A project that still asks for the growths of before asks for these.
GROWTH_KINDS=('concetti','strato')
LEGACY_GROWTHS=('larghezza','teste')
ALLOWED_GROWTHS=frozenset(GROWTH_KINDS+LEGACY_GROWTHS)   # what a project or a client may name: the old ones are read


def growth_kinds(kinds):
    """The growths the model reads, out of those a client or a saved project asks for: what it does not know is dropped,
    and a list left with nothing — which would grow nothing — falls back to both."""
    chosen=[kind for kind in (kinds or []) if kind in GROWTH_KINDS]
    return chosen or list(GROWTH_KINDS)


def validate_options(options):
    options = dict(options)
    for key in RETIRED+IGNORED:
        options.pop(key, None)
    extra={key:options.get(key,value) for key,value in EXTRA.items()}
    if extra['architecture']!='concepts' or extra['routing_profile']!='concept-pairs-v1':
        raise ValueError('Il modello generativo è la rete a concetti (architettura «concepts», profilo concept-pairs-v1): '
                         'i progetti con un modello linguistico innestato non fanno più parte del prodotto.')
    if extra['protocol']!='controlled-v1':
        raise ValueError('Protocollo di training non supportato.')
    for key,lo,hi in [('validation_batches',1,64)]:
        value=extra[key]
        if isinstance(value,bool) or not isinstance(value,int) or not lo<=value<=hi:
            raise ValueError('Parametro non valido: '+key)
    if isinstance(extra['milestone_steps'],bool) or not isinstance(extra['milestone_steps'],int) or not 0<=extra['milestone_steps']<=10_000_000:
        raise ValueError('Parametro non valido: milestone_steps')
    if isinstance(extra['vocabulary'],bool) or not isinstance(extra['vocabulary'],int) or not 4000<=extra['vocabulary']<=65536:
        raise ValueError('Vocabolario: da 4.000 a 65.536 token.')
    if extra['concept_context'] not in tuple(1<<k for k in range(3,21)):
        raise ValueError('Contesto massimo dei concetti: una potenza di 2 da 8 a 1.048.576 token.')
    for key,lo,hi in [('concept_memory_mb',0,262144),('concept_piece',10_000,50_000_000)]:
        value=extra[key]
        if isinstance(value,bool) or not isinstance(value,int) or not lo<=value<=hi:
            raise ValueError('Parametro non valido: '+key)
    # Ceilings: only those chosen (0: none), no hidden range; a whole number not below zero.
    for key in ('concept_max_layers','concept_max_concepts'):
        value=extra[key]
        if isinstance(value,bool) or not isinstance(value,int) or value<0:
            raise ValueError('Parametro non valido: '+key+' (un numero intero, 0 = nessun limite).')
    kinds=extra['concept_growth_kinds']
    if not isinstance(kinds,list) or any(kind not in ALLOWED_GROWTHS for kind in kinds):
        raise ValueError('Crescite ammesse: ' + ', '.join(GROWTH_KINDS) + '.')
    extra['concept_growth_kinds']=growth_kinds(kinds)   # what a project of before asked for, as the model reads it
    for key,lo,ceiling,label in [('concept_start_layers',1,'concept_max_layers','Strati iniziali'),
                                 ('concept_start_concepts',2,'concept_max_concepts','Concetti iniziali')]:
        value=extra[key]                                # two concepts at least: with one a concept tells nothing apart
        if isinstance(value,bool) or not isinstance(value,int) or (value!=0 and value<lo):
            raise ValueError(f'{label}: 0 (automatico) oppure almeno {lo}.')
        if value and extra[ceiling] and value>extra[ceiling]:
            raise ValueError(f'{label}: non può superare il massimo.')
    if any(not isinstance(extra[key],bool) for key in ('chat_probes','auto_resume','warm_start','concept_network_growth')):
        raise ValueError('Parametro non valido: chat_probes, auto_resume, warm_start o concept_network_growth')
    if isinstance(extra['passes'],bool) or not isinstance(extra['passes'],(int,float)) or not 0<=extra['passes']<=1000:
        raise ValueError('Giri sul testo: da 0 (usa i passi) a 1000.')
    prompts=extra['probe_prompts']
    if not isinstance(prompts,list) or len(prompts)>6 or any(not isinstance(item,str) or not 0<len(item.strip())<=300 for item in prompts):
        raise ValueError('Domande di prova: al massimo 6, ciascuna fino a 300 caratteri.')
    extra['probe_prompts']=[item.strip() for item in prompts]
    if set(options) - set(EXTRA) - set(BASE) - {'corpus_id', 'name', 'series'}:
        raise ValueError('Opzioni generative non riconosciute.')
    result = dict(BASE, **{key: value for key, value in options.items() if key in BASE or key in ('corpus_id', 'name')})
    if result['device'] not in ('auto', 'cpu', 'cuda'):
        raise ValueError('Dispositivo non supportato.')
    for key, lo, hi in [('total_steps',1,10_000_000),('sequence_length',16,2048),('save_steps',1,10000),('save_seconds',10,3600),
                        ('seed',0,2**31-1)]:
        if isinstance(result[key], bool) or not isinstance(result[key], int) or not lo <= result[key] <= hi:
            raise ValueError(f'{key}: atteso intero tra {lo} e {hi}.')
    result['name'] = str(result.get('name') or 'Modello a concetti')[:120]
    result.update(extra)
    return result
