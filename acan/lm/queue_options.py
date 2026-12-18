"""The options of a queue: the tabular model for new projects, the old concept model for reading saved checkpoints."""

# One token of a piece costs about 3.5 kB while it is learned: its row of the multi-scale encoder, the float64 copy of
# its target embedding and the candidates of the morphogenesis. Measured from 50k to 400k tokens on one thread (262 MB,
# 789 MB, 1503 MB). The step is capped with this estimate so that a piece fits the memory the worker really has.
PIECE_BYTES_PER_TOKEN = 4096


def piece_tokens(config, budget=None):
    """Tokens read by one step: the configured piece, limited by what the memory budget can hold."""
    piece = int(config.get('concept_piece', 1_000_000))
    if budget:
        piece = min(piece, max(10_000, int(budget) // PIECE_BYTES_PER_TOKEN))
    return piece


BASE = dict(total_steps=1000, sequence_length=128, save_steps=100, save_seconds=300, seed=42, device='auto')
COMMON = dict(protocol='controlled-v1', routing_profile='concept-pairs-v1', architecture='tabular-next',
              validation_batches=8, milestone_steps=0, chat_probes=False, probe_prompts=[], auto_resume=False,
              passes=0, warm_start=False, vocabulary=32000, concept_piece=1_000_000)
TABULAR = dict(tabular_context=1_048_576, tabular_start_dim=32, tabular_feature_segments=32,
               tabular_max_concepts=4096, tabular_max_tokens=0, tabular_step_rows=200_000, tabular_max_rows=0,
               tabular_decode_temperature=1.0, tabular_growth_every=200_000, tabular_symbol_keys=3,
               tabular_seed_keys=512, tabular_seed_step=64, tabular_seed_least=48)
# The old concept model is read-only for saved checkpoints: these options stay accepted for projects created before
# the switch, but the GUI and the profile of new projects never send them.
LEGACY = dict(concept_memory_mb=0, concept_context=512, concept_network_growth=True,
              concept_receptive_growth=True, concept_max_dim=0, concept_max_layers=0, concept_max_heads=0,
              concept_max_concepts=0, concept_start_dim=0, concept_start_layers=0, concept_start_heads=0,
              concept_start_concepts=0, concept_split_usage=0, concept_layer_usage=0,
              concept_growth_kinds=['concetti', 'strato'])
EXTRA = {**COMMON, **TABULAR, **LEGACY}
# Options of the earlier generative models and of the retired networks grafted into language models: accepted from
# older clients and saved projects, and ignored.
RETIRED = ('context_refinement', 'concept_depth', 'concept_document', 'concept_paths', 'graft_fraction', 'distillation_weight',
           'distillation_temperature', 'cp_weight', 'native_size', 'native_attention', 'base_model', 'batch_size', 'accumulation',
           'learning_rate', 'slots', 'window', 'lora_rank', 'gradient_checkpointing', 'control_of', 'concept_network',
           'concept_network_only', 'early_stop_patience', 'early_stop_min_delta')


def validate_options(options, legacy=False):
    options = dict(options)
    for key in RETIRED:
        options.pop(key, None)
    extra = {key: options.get(key, value) for key, value in EXTRA.items()}
    architecture = extra['architecture']
    if architecture not in ('concepts', 'tabular-next') or extra['routing_profile'] != 'concept-pairs-v1':
        raise ValueError('Il modello generativo è il tabellare puro («tabular-next») o la rete a concetti («concepts») '
                         'per i progetti salvati, profilo concept-pairs-v1: i modelli linguistici innestati non fanno più parte del prodotto.')
    if architecture == 'concepts' and not legacy:
        raise ValueError('I nuovi progetti usano il modello tabellare puro («tabular-next»): «concepts» resta solo per leggere e generare dai checkpoint esistenti.')
    if extra['protocol'] != 'controlled-v1':
        raise ValueError('Protocollo di training non supportato.')
    if isinstance(extra['validation_batches'], bool) or not isinstance(extra['validation_batches'], int) or not 1 <= extra['validation_batches'] <= 64:
        raise ValueError('Parametro non valido: validation_batches')
    if isinstance(extra['milestone_steps'], bool) or not isinstance(extra['milestone_steps'], int) or not 0 <= extra['milestone_steps'] <= 10_000_000:
        raise ValueError('Parametro non valido: milestone_steps')
    if isinstance(extra['vocabulary'], bool) or not isinstance(extra['vocabulary'], int) or not 4000 <= extra['vocabulary'] <= 65536:
        raise ValueError('Vocabolario: da 4.000 a 65.536 token.')
    if architecture == 'tabular-next':
        for key, lo, label in [('tabular_context', 1, 'Contesto'),
                               ('tabular_start_dim', 0, 'Dimensione embedding'),
                               ('tabular_feature_segments', 1, 'Segmenti di contesto'),
                               ('tabular_max_concepts', 2, 'Concetti massimi'),
                               ('tabular_max_tokens', 0, 'Token massimi'),
                               ('tabular_step_rows', 1, 'Token per passo'),
                               ('tabular_max_rows', 0, 'Righe di addestramento'),
                               ('tabular_growth_every', 0, 'Token tra due proposte di crescita'),
                               ('tabular_symbol_keys', 0, 'Colonne della chiave del simbolo precedente'),
                               ('tabular_seed_keys', 0, 'Concetti per i simboli più frequenti'),
                               ('tabular_seed_step', 0, 'Concetti nuovi per blocco dai simboli del flusso'),
                               ('tabular_seed_least', 1, 'Righe minime di un simbolo nel blocco')]:
            value = extra[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < lo:
                raise ValueError(f'{label}: un intero maggiore o uguale a {lo}.')
        temperature = extra['tabular_decode_temperature']
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature <= 0:
            raise ValueError('Temperatura di decodifica: un numero positivo.')
        selected = {**COMMON, **TABULAR}
    else:

        if extra['concept_context'] not in tuple(1 << k for k in range(3, 21)):
            raise ValueError('Contesto massimo dei concetti: una potenza di 2 da 8 a 1.048.576 token.')
        for key, lo, hi in [('concept_memory_mb', 0, 262144), ('concept_piece', 10_000, 50_000_000)]:
            value = extra[key]
            if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
                raise ValueError('Parametro non valido: ' + key)
        for key in ('concept_max_dim', 'concept_max_layers', 'concept_max_heads', 'concept_max_concepts'):
            value = extra[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError('Parametro non valido: ' + key + ' (un numero intero, 0 = nessun limite).')
        kinds = extra['concept_growth_kinds']
        if not isinstance(kinds, list) or any(kind not in ('larghezza', 'strato', 'concetti', 'teste') for kind in kinds):
            raise ValueError('Crescite ammesse: larghezza, strato, concetti, teste.')
        for key, label in [('concept_split_usage', 'Concetti usati per la gara'), ('concept_layer_usage', "Porta dell'ultimo strato per la gara")]:
            usage = extra[key]
            if isinstance(usage, bool) or not isinstance(usage, int) or not 0 <= usage <= 100:
                raise ValueError(label + ': una percentuale da 0 a 100.')
        start = extra['concept_start_dim']
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise ValueError('Larghezza iniziale: un numero intero (0 = automatica).')
        if start and extra['concept_max_dim'] and start > extra['concept_max_dim']:
            raise ValueError('La larghezza iniziale non può superare la larghezza massima.')
        for key, lo, ceiling, label in [('concept_start_layers', 1, 'concept_max_layers', 'Strati iniziali'),
                                        ('concept_start_heads', 1, 'concept_max_heads', 'Teste iniziali'),
                                        ('concept_start_concepts', 2, 'concept_max_concepts', 'Concetti iniziali')]:
            value = extra[key]
            if isinstance(value, bool) or not isinstance(value, int) or (value != 0 and value < lo):
                raise ValueError(f'{label}: 0 (automatico) oppure almeno {lo}.')
            if value and extra[ceiling] and value > extra[ceiling]:
                raise ValueError(f'{label}: non può superare il massimo.')
        heads = extra['concept_start_heads'] or 1
        if (start or 32) % heads:
            raise ValueError('La larghezza iniziale deve essere divisibile per le teste iniziali.')
        if any(not isinstance(extra[key], bool) for key in ('concept_network_growth', 'concept_receptive_growth')):
            raise ValueError('Parametro non valido: concept_network_growth o concept_receptive_growth')
        selected = {**COMMON, **TABULAR, **LEGACY}
    if any(not isinstance(extra[key], bool) for key in ('chat_probes', 'auto_resume', 'warm_start')):
        raise ValueError('Parametro non valido: chat_probes, auto_resume o warm_start')
    if isinstance(extra['passes'], bool) or not isinstance(extra['passes'], (int, float)) or not 0 <= extra['passes'] <= 1000:
        raise ValueError('Giri sul testo: da 0 (usa i passi) a 1000.')
    prompts = extra['probe_prompts']
    if not isinstance(prompts, list) or len(prompts) > 6 or any(not isinstance(item, str) or not 0 < len(item.strip()) <= 300 for item in prompts):
        raise ValueError('Domande di prova: al massimo 6, ciascuna fino a 300 caratteri.')
    extra['probe_prompts'] = [item.strip() for item in prompts]
    if set(options) - set(EXTRA) - set(BASE) - {'corpus_id', 'name', 'series'}:
        raise ValueError('Opzioni generative non riconosciute.')
    result = dict(BASE, **{key: value for key, value in options.items() if key in BASE or key in ('corpus_id', 'name')})
    if result['device'] not in ('auto', 'cpu', 'cuda'):
        raise ValueError('Dispositivo non supportato.')
    for key, lo, hi in [('total_steps', 1, 10_000_000), ('sequence_length', 16, 2048), ('save_steps', 1, 10000), ('save_seconds', 10, 3600),
                        ('seed', 0, 2**31-1)]:
        if isinstance(result[key], bool) or not isinstance(result[key], int) or not lo <= result[key] <= hi:
            raise ValueError(f'{key}: atteso intero tra {lo} e {hi}.')
    result['name'] = str(result.get('name') or 'Modello tabellare')[:120]
    result.update({key: extra[key] for key in selected})
    return result
