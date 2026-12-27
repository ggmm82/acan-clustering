"""The options of a queue for the unified ACAN 15.0 tabular next-token model."""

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
               tabular_max_concepts=0, tabular_max_tokens=0, tabular_step_rows=200_000, tabular_max_rows=0,
               tabular_refine_rows=20_000, tabular_decode_temperature=1.0, tabular_covariance=False)
EXTRA = {**COMMON, **TABULAR}
# Retired options from earlier versions: accepted from older saved projects and ignored.
RETIRED = ('context_refinement', 'concept_depth', 'concept_document', 'concept_paths', 'graft_fraction',
           'distillation_weight', 'distillation_temperature', 'cp_weight', 'native_size', 'native_attention',
           'base_model', 'batch_size', 'accumulation', 'learning_rate', 'slots', 'window', 'lora_rank',
           'gradient_checkpointing', 'control_of', 'concept_network', 'concept_network_only',
           'early_stop_patience', 'early_stop_min_delta', 'tabular_seed_keys', 'tabular_seed_step',
           'tabular_seed_least', 'tabular_growth_every', 'tabular_symbol_keys', 'tabular_episodic',
           'concept_memory_mb', 'concept_context', 'concept_network_growth', 'concept_receptive_growth',
           'concept_max_dim', 'concept_max_layers', 'concept_max_heads', 'concept_max_concepts',
           'concept_start_dim', 'concept_start_layers', 'concept_start_heads', 'concept_start_concepts',
           'concept_split_usage', 'concept_layer_usage', 'concept_growth_kinds')


def validate_options(options, legacy=False):
    options = dict(options)
    for key in RETIRED:
        options.pop(key, None)
    extra = {key: options.get(key, value) for key, value in EXTRA.items()}
    architecture = extra['architecture']
    if architecture != 'tabular-next' or extra['routing_profile'] != 'concept-pairs-v1':
        raise ValueError('ACAN 15.0 usa esclusivamente il modello tabellare unificato («tabular-next», '
                         'profilo concept-pairs-v1): i modelli precedenti non fanno più parte del prodotto.')
    if extra['protocol'] != 'controlled-v1':
        raise ValueError('Protocollo di training non supportato.')
    if isinstance(extra['validation_batches'], bool) or not isinstance(extra['validation_batches'], int) or not 1 <= extra['validation_batches'] <= 64:
        raise ValueError('Parametro non valido: validation_batches')
    if isinstance(extra['milestone_steps'], bool) or not isinstance(extra['milestone_steps'], int) or not 0 <= extra['milestone_steps'] <= 10_000_000:
        raise ValueError('Parametro non valido: milestone_steps')
    if isinstance(extra['vocabulary'], bool) or not isinstance(extra['vocabulary'], int) or not 4000 <= extra['vocabulary'] <= 65536:
        raise ValueError('Vocabolario: da 4.000 a 65.536 token.')
    for key, lo, label in [('tabular_context', 1, 'Contesto'),
                           ('tabular_start_dim', 0, 'Dimensione embedding'),
                           ('tabular_feature_segments', 1, 'Segmenti di contesto'),
                           ('tabular_max_concepts', 0, 'Concetti massimi (0 = automatico dalla RAM)'),
                           ('tabular_max_tokens', 0, 'Token massimi'),
                           ('tabular_step_rows', 1, 'Token per passo'),
                           ('tabular_max_rows', 0, 'Righe di addestramento'),
                           ('tabular_refine_rows', 2, 'Righe su cui il grafo impara crescendo')]:
        value = extra[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < lo or (key == 'tabular_max_concepts' and value == 1):
            raise ValueError(f'{label}: un intero maggiore o uguale a {lo}' + (' (oppure >= 2).' if key == 'tabular_max_concepts' else '.'))
    temperature = extra['tabular_decode_temperature']
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature <= 0:
        raise ValueError('Temperatura di decodifica: un numero positivo.')
    if any(not isinstance(extra[key], bool) for key in ('chat_probes', 'auto_resume', 'warm_start', 'tabular_covariance')):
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
    for key, lo, hi in [('total_steps', 1, 10_000_000), ('sequence_length', 16, 2048), ('save_steps', 1, 10000),
                        ('save_seconds', 10, 3600), ('seed', 0, 2**31 - 1)]:
        if isinstance(result[key], bool) or not isinstance(result[key], int) or not lo <= result[key] <= hi:
            raise ValueError(f'{key}: atteso intero tra {lo} e {hi}.')
    result['name'] = str(result.get('name') or 'Modello tabellare')[:120]
    result.update({key: extra[key] for key in EXTRA})
    return result
