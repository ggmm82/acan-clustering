"""Opt-in controlled protocol; legacy projects keep their exact trainer."""
import math
from .trainer import validate_options as legacy_options

EXTRA=dict(protocol='controlled-v1',routing_profile='shared-algebra-v1',architecture='hybrid',graft_fraction=.5,distillation_weight=0.,distillation_temperature=2.,
           early_stop_patience=3,early_stop_min_delta=.01,validation_batches=8,cp_weight=0.,
           milestone_steps=0,chat_probes=False,probe_prompts=[],auto_resume=False,passes=0,warm_start=False,native_size='micro',vocabulary=32000,native_attention='concepts',
           concept_memory_mb=0,concept_piece=1_000_000,concept_context=512,concept_network=False,concept_network_only=False,concept_network_growth=True,
           concept_max_dim=0,concept_max_layers=0,concept_max_heads=0,concept_max_concepts=0,concept_start_dim=0,concept_start_layers=0,concept_start_heads=0,concept_start_concepts=0,concept_split_usage=0,concept_layer_usage=0,concept_growth_kinds=['larghezza','strato','concetti','teste'])
# Options of the earlier generative models: accepted from older clients and ignored.
RETIRED=('context_refinement','concept_depth','concept_document','concept_paths')


def validate_options(options):
    options = dict(options)
    for key in RETIRED:
        options.pop(key, None)
    extra={key:options.get(key,value) for key,value in EXTRA.items()}
    if isinstance(extra['graft_fraction'],bool) or extra['graft_fraction'] not in (.5,1.):
        raise ValueError('Frazione ACAN ammessa: 0.5 oppure 1.0.')
    if extra['routing_profile'] not in ('legacy-causal-v1','shared-algebra-v1','cp-routing-v1','cp-joint-v1','cp-v9','concept-graph-v1','concept-graph-v2','concept-pairs-v1'):
        if extra['routing_profile'] in ('concept-lm-v1','concept-table-v1'):
            raise ValueError(f"Il modello generativo «{extra['routing_profile']}» non fa più parte del prodotto: usa concept-pairs-v1.")
        raise ValueError('Profilo algebrico non valido.')
    if extra['architecture'] not in ('hybrid','dense-control','native','concepts'):
        raise ValueError('Architettura non supportata.')
    if extra['protocol']!='controlled-v1':
        raise ValueError('Protocollo di training non supportato.')
    for key,lo,hi in [('distillation_weight',0.,1.),('distillation_temperature',.5,5.),('early_stop_min_delta',0.,1.),('cp_weight',0.,1.)]:
        value=extra[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo<=value<=hi:
            raise ValueError('Parametro non valido: '+key)
    for key,lo,hi in [('early_stop_patience',0,20),('validation_batches',1,64)]:
        value=extra[key]
        if isinstance(value,bool) or not isinstance(value,int) or not lo<=value<=hi:
            raise ValueError('Parametro non valido: '+key)
    if isinstance(extra['milestone_steps'],bool) or not isinstance(extra['milestone_steps'],int) or not 0<=extra['milestone_steps']<=10_000_000:
        raise ValueError('Parametro non valido: milestone_steps')
    from .native import SIZES
    if extra['native_size'] not in SIZES:
        raise ValueError('Dimensione del modello nativo non valida.')
    if isinstance(extra['vocabulary'],bool) or not isinstance(extra['vocabulary'],int) or not 4000<=extra['vocabulary']<=65536:
        raise ValueError('Vocabolario: da 4.000 a 65.536 token.')
    if extra['native_attention'] not in ('concepts','dense'):
        raise ValueError('Attenzione del modello nativo: concepts oppure dense (il controllo).')
    if extra['architecture']=='native' and extra['routing_profile'] not in ('concept-graph-v1','concept-graph-v2'):
        raise ValueError('Il modello nativo usa il grafo dei concetti (concept-graph-v1).')
    if (extra['architecture']=='concepts')!=(extra['routing_profile']=='concept-pairs-v1'):
        raise ValueError('Il modello a concetti (architettura «concepts») usa il profilo concept-pairs-v1.')
    if extra['concept_context'] not in tuple(1<<k for k in range(3,21)):
        raise ValueError('Contesto massimo dei concetti: una potenza di 2 da 8 a 1.048.576 token.')
    for key,lo,hi in [('concept_memory_mb',0,262144),('concept_piece',10_000,50_000_000)]:
        value=extra[key]
        if isinstance(value,bool) or not isinstance(value,int) or not lo<=value<=hi:
            raise ValueError('Parametro non valido: '+key)
    # Ceilings: only those chosen (0: none), no hidden range; a whole number not below zero.
    for key in ('concept_max_dim','concept_max_layers','concept_max_heads','concept_max_concepts'):
        value=extra[key]
        if isinstance(value,bool) or not isinstance(value,int) or value<0:
            raise ValueError('Parametro non valido: '+key+' (un numero intero, 0 = nessun limite).')
    kinds=extra['concept_growth_kinds']
    if not isinstance(kinds,list) or any(kind not in ('larghezza','strato','concetti','teste') for kind in kinds):
        raise ValueError('Crescite ammesse: larghezza, strato, concetti, teste.')
    for key,label in [('concept_split_usage','Concetti usati per la gara'),('concept_layer_usage','Porta dell\'ultimo strato per la gara')]:
        usage=extra[key]                               # a percentage (0: the race is always open)
        if isinstance(usage,bool) or not isinstance(usage,int) or not 0<=usage<=100:
            raise ValueError(label+': una percentuale da 0 a 100.')
    start=extra['concept_start_dim']                    # the width the network starts from (0: automatic, 32)
    if isinstance(start,bool) or not isinstance(start,int) or start<0:
        raise ValueError('Larghezza iniziale: un numero intero (0 = automatica).')
    if start and extra['concept_max_dim'] and start>extra['concept_max_dim']:
        raise ValueError('La larghezza iniziale non può superare la larghezza massima.')
    for key,lo,ceiling,label in [('concept_start_layers',1,'concept_max_layers','Strati iniziali'),
                                 ('concept_start_heads',1,'concept_max_heads','Teste iniziali'),
                                 ('concept_start_concepts',2,'concept_max_concepts','Concetti iniziali')]:
        value=extra[key]                                # two concepts at least: with one a head tells nothing apart
        if isinstance(value,bool) or not isinstance(value,int) or (value!=0 and value<lo):
            raise ValueError(f'{label}: 0 (automatico) oppure almeno {lo}.')
        if value and extra[ceiling] and value>extra[ceiling]:
            raise ValueError(f'{label}: non può superare il massimo.')
    heads=extra['concept_start_heads'] or 4
    if (start or 32)%heads:
        raise ValueError('La larghezza iniziale deve essere divisibile per le teste iniziali.')
    if any(not isinstance(extra[key],bool) for key in ('chat_probes','auto_resume','warm_start','concept_network','concept_network_only','concept_network_growth')):
        raise ValueError('Parametro non valido: chat_probes, auto_resume, warm_start, concept_network, concept_network_only o concept_network_growth')
    if isinstance(extra['passes'],bool) or not isinstance(extra['passes'],(int,float)) or not 0<=extra['passes']<=1000:
        raise ValueError('Giri sul testo: da 0 (usa i passi) a 1000.')
    prompts=extra['probe_prompts']
    if not isinstance(prompts,list) or len(prompts)>6 or any(not isinstance(item,str) or not 0<len(item.strip())<=300 for item in prompts):
        raise ValueError('Domande di prova: al massimo 6, ciascuna fino a 300 caratteri.')
    extra['probe_prompts']=[item.strip() for item in prompts]
    result=legacy_options({key:value for key,value in options.items() if key not in EXTRA})
    if extra['routing_profile'] in ('cp-routing-v1','cp-joint-v1') and result['device']!='cuda' and (result['sequence_length']>32 or result['slots']>8):
        raise ValueError('CP diretta su CPU: massimo 32 token per blocco e 8 slot. La GUI applica questo budget ai nuovi progetti.')
    result.update(extra)
    if extra['cp_weight'] and (extra['routing_profile'] not in ('cp-routing-v1','cp-joint-v1') or extra['architecture']!='hybrid'):
        raise ValueError('Il peso CP richiede il routing CP diretta e l’architettura ibrida.')
    return result
