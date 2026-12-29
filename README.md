# ACAN clustering (ACAN 15.0)

ACAN (Algebraic Concept Attention Network) scopre gerarchie di concetti in una
tabella, prevede e completa valori mancanti, e unifica l'algoritmo tabulare con
la modellazione linguistica generativa attraverso **due soli pilastri**: una sola
codifica causale testo-tabella (`tabular-next`) e un unico motore algoritmico
integrato multi-concetto (`ConceptModel`), senza motori separati, senza tabelle
di n-grammi, senza memorie associative esterne e senza attenzione quadratica.
Accelerazione automatica agnostica all'hardware: PyTorch su GPU CUDA quando disponibile oppure kernel multi-core fusi su CPU a copia nulla (con fallback analitico esatto in puro NumPy/SciPy). Richiede Python 3.12 o successivo.

## Il modello unico (ACAN 15.0)

Nel dominio tabulare e nel dominio generativo ACAN 15.0 esegue **un solo
algoritmo integrato** ([`ConceptModel`](acan/core/concepts.py)) affiancato, sul
solo testo, dal codec causale testo-tabella (`acan/lm/tabular_text.py`):

1. **Grafo gerarchico CP e prospettive ortogonali (nucleo tabulare e generativo):**
   - concetti descritti da statistiche sufficienti estensive additive (equivalenti
     al gradiente naturale di Fisher $S_k' = (1 - \rho)\,S_k + \rho\,\widehat{S}_k$
     senza dimenticanza);
   - DAG gerarchico multi-strato e multi-genitore con crescita morfogenetica
     online validata dal criterio dell'errore standard accoppiato 1-SE,
     compattazione geometrica ritardata degli strati ridondanti, conteggi sparsi
     CSR per vocabolari estesi e capacità derivata automaticamente dalla RAM
     disponibile (`tabular_max_concepts=0`);
   - lettura categoriale gerarchica adattiva alla diversità combinata con
     operatore condizionale lineare intra-concetto in forma chiusa
     empirico-bayesiana nel sottospazio canonico esteso $B$;
   - sulle tabelle ampie ($D \ge 48$), scoperta agnostica al dominio di
     **prospettive concettuali ortogonali complementari** tramite separazione
     $R^2$ di Otsu sulle colonne residue (`acan/core/perspectives.py`), combinate
     in un prodotto di esperti log-lineare convesso a singola normalizzazione.
2. **Operatore discriminativo integrato con Attenzione a Stato Concettuale Ibrido $\mathcal{O}(T)/\mathcal{O}(1)$ e SwiGLU Concept-FiLM (`acan/core/discriminative.py`):**
   - sulle tabelle prive di ordine temporale ($L_s = 0$), opera direttamente sugli
     attributi standardizzati e resta rigorosamente inattivo ($s_2 = 0$) se il
     grafo gerarchico raggiunge già la precisione ottimale;
   - sulle tabelle causali del linguaggio naturale ($L_s = 2$ strati residui),
     combina convoluzione causale breve mascherata ai confini $\langle\mathrm{eos}\rangle$
     ($K = 4$), teste locali di attenzione softmax esatta su finestra scorrevole
     ($W = 64$) con pendenze geometriche ALiBi e teste ricorrenti a stato
     concettuale lineare con porte adattive $S_t = \alpha_t S_{t-1} + (\beta_t \hat{k}_t)v_t^\top$
     a orizzonte illimitato — **complessità $\mathcal{O}(T)$ in tempo e $\mathcal{O}(1)$ in memoria**;
   - lo stato sequenziale $h_t^{(L_s)}$ si fonde **a parità di energia $L_2$** con
     il collegamento residuo diretto sui 3 ritardi locali e sulle 2 tracce
     esponenziali topiche e con la coda limitata della banca multi-concetto
     $\sigma_{\mathrm{mem}}\tanh(0{,}5\,x_{\mathrm{mem},t})$, modulato nello
     strato bilineare SwiGLU dalle responsabilità concettuali del grafo
     ($q^{(\ell)}(x_t)\,G$) e fuso al grafo in un'unica normalizzazione tramite
     passi convessi di Newton-Fisher (`v11`, retrocompatibile in lettura con
     `v4`–`v10`).
   - Sui vocabolari estesi ($V > 512$) i passaggi ausiliari ridondanti delle
     versioni precedenti (`PairLayer`, tabella residua `innovation` e ricalcolo
     post-hoc del §4.4) sono esclusi dal percorso attivo: meno complessità,
     avvio 3,5× più rapido e nessuna perdita di NLL.

### Codifica causale testo-tabella (`ConceptBank` multi-concetto ortogonale)

Sul testo il codec (`acan/lm/tabular_text.py` + `acan/core/composition.py`)
trasforma una sequenza di qualsiasi lunghezza in righe tabellari causali:

1. **Scoperta coesiva CP senza ontologia (`cohesive_concept_partition`):**
   sui profili distribuzionali doppi isotropi campionati in modo bilanciato per
   tipi ($\propto \sqrt{m_w}$, filtrando frammenti UTF-8 incompleti e spaziature),
   lo stesso `ConceptModel` isola autonomamente fino a 16 dimensioni semantiche
   coesive.
2. **Banca multi-concetto ortogonale a decadimento incrociato nullo (`ConceptBank`):**
   ogni concetto coesivo ha uno slot ortogonale dedicato; a ogni token si
   aggiorna **solo** lo slot del concetto vincente, mantenendo intatti tutti gli
   altri concetti estratti dal contesto (argomento, tono, luogo, persona, colore,
   ecc.) anche attraverso centinaia di migliaia di token di riempimento.
3. **Associazioni relazionali congelate:** la matrice del secondo momento
   $B_t = B_{t-1} + h_{t-1} v_t^\top$ lega entità e attributi su coordinate
   ortogonali doppie con lettura congelata su punteggiatura e riempimento.

### Risultati verificati (ACAN 15.0 · `v11`)

#### 1. Dominio tabulare (5-fold CV stratificata, unico `ConceptModel`)

| Dataset | Accuratezza 5-fold CV | NLL |
|---|---:|---:|
| Iris | 98,00% ± 4,00% | 0,0728 |
| Wine | 98,89% ± 1,36% | 0,0296 |
| BreastCancer | 94,73% ± 1,35% | 0,1703 |
| Digits | 97,00% ± 1,39% | 0,2674 |
| Gioco-XOR discreto (`irr=0` / `irr=3`) | **100,00% ± 0,00%** | 0,0000 |
| Gioco-XOR continuo uniforme (`irr=0` / `irr=3`) | 98,00% ± 1,00% / 97,83% ± 1,13% | — |

#### 2. Linguaggio naturale (WikiText-2, $V = 31.998$, CPU 2 vCPU, validazione disgiunta)

**Confronto diretto a parità di configurazione (`d=64`, 250k token singola passata, stessa validazione disgiunta):**

| Configurazione | Tempo fit | `eval_20k@1920` | `DISC ONLY` | `UNIFIED` (`eval_head@3840`) |
|---|---:|---:|---:|---:|
| Solo grafo gerarchico + prospettive | — | — | — | 6,0217 (`PPL 412,3`) |
| Solo operatore discriminativo (`state_layers=2`) | — | — | — | 6,0196 (`PPL 411,4`) |
| ACAN `v10` (`state_layers=0`, lag piatti) | 177,6 s | 6,0425 | 6,0795 | 5,7672 |
| **ACAN 15.0 (`v11`, Grafo + Prospettive + Hybrid Concept-State + Skip)** | **145,2 s** | **6,0353** | **6,0619** | **5,7963** |

**Scaling incrementale con continuazione additiva esatta (1M → 2M token, `d=64`, 2 vCPU):**

| Modello | Token | Strati / Concetti | Checkpoint | `eval_head` (`@1920` / `@3840`) | `eval_20k` (`@1920` / `@3840`) |
|---|---:|---|---:|---:|---:|
| ACAN 14.1 (`v9`, `d=128` storico) | 2M | 9 / 2.435 | 204,0 MB | 5,1802 / 5,0876 (`PPL 177,7 / 162,0`) | 5,1048 / 5,1263 (`PPL 164,8 / 168,4`) |
| **ACAN 15.0 (`v11`, `d=64`, 2.684 tok/s)** | **1M** | 7 / 384 | 81,6 MB | **5,0741 / 5,1025** (`PPL 159,8 / 164,4`) | 5,4960 / 5,4675 |
| **ACAN 15.0 (`v11`, `d=64`, continuazione 1M→2M)** | **2M** | 9 / 1.339 | **121,4 MB** | **4,8688 / 4,9306** (`PPL 130,2 / 138,5`) | 5,2967 / 5,3027 |

- Su 3 passate consecutive su WikiText-2 (`500k × 3 = 1,5M` token, `val@8192`), ACAN 15.0 migliora `v10` a ogni passata di **−0,095 / −0,107 / −0,202 nat** (`5,7685 → 5,6959 → 5,8080` contro `5,8638 → 5,8028 → 6,0098`).
- Parità numerica sul checkpoint `v11` da 2M: `save/load max_diff = 0,00`, `bulk vs cursore O(1) max_diff = 2,15e-6`, compatibilità di lettura confermata sui checkpoint `v4`–`v10`.
- **Contesto a 300.000 token (`d=128`, `L=2`):** prefill in **15,87 s** su 2 vCPU con accelerazione automatica PyTorch CPU (`18.898 tok/s`, **+33%** rispetto ai `21,08 s` in puro NumPy; memoria di stato strettamente costante $\mathcal{O}(1)$).
- **Accelerazione automatica su 250k token WikiText-2 (`d=128`, `V=31.998`, 2 vCPU):** `193,6 s` (`eval_nll = 6,0001`) contro `222,7 s` (`eval_nll = 5,9996`) in puro NumPy — parità numerica esatta (`< 1e-4` su tutti i parametri) e scalabilità automatica su più core CPU (fino a 32 thread) e GPU CUDA.

#### 3. Dialogo ChatML, concetti simultanei, relazioni e lungo contesto

1. **Dialogo ChatML su parafrasi mai viste (`benchmarks/qa_dialogue.py`, seme 42, calibrazione rigorosamente disgiunta):**
   - **16/16 (100,0%)** risposte corrette su formulazioni di domanda mai viste nel training (contro `12/16` su `v10`), `first_token_nll = 0,3575`, `answer_nll = 0,1109` (`PPL = 1,12`), `question_swap_gain = +0,3863 nat`.
2. **Relazioni entità–attributo (`benchmarks/role_binding.py`, seme 42, $V = 29$):**
   - ordine originale: **192/192 (100,0%)**, `NLL = 0,0835`, `swap_gain = +3,958 nat`;
   - ordine invertito: **192/192 (100,0%)**, `NLL = 0,0976`, `swap_gain = +3,752 nat`
   (miglioramento netto rispetto a `v10`: `0,1060`/`+3,763` e `0,1213`/`+3,609`; `main`: `48/192`).
3. **Estrazione simultanea di più concetti e composizione (`benchmarks/multi_concept_context.py`, seme 42, $V = 108$, nessuna ontologia fornita):**
   - **93/120 (77,5%)** complessive (`place 38/40 = 95,0%`, `binding 36/40 = 90,0%`, `compositional 19/40 = 47,5%`, contro `29/120 = 24,2%` prima della banca multi-concetto).
4. **Recupero a lunga distanza fino a 100.000 token (`benchmarks/dialogue_context.py`, seme 42):**
   - `gap = 0`: `17/20` (`swap_gain = +3,63 nat`), `gap = 64..4.096`: `16/20` (`+2,72..+2,95 nat`), **`gap = 100.000`: `15/20 (75%)`, `swap_gain = +2,94 nat`** (contro `1/20` prima della banca multi-concetto).

Da una copia del repository con le dipendenze installate si possono ripetere
tutte le prove con questi comandi:

```bash
PYTHONPATH=. python benchmarks/role_binding.py --seed 42
PYTHONPATH=. python benchmarks/multi_concept_context.py --seed 42 --extra-filler 0
PYTHONPATH=. python benchmarks/qa_dialogue.py --seed 42 --repeats 16
PYTHONPATH=. python benchmarks/dialogue_context.py --seed 42 --distance 100000
python scripts/check_paper.py --require-torch --output reports/paper-audit.json
python scripts/check_lm.py --output reports/lm-audit.json
```

Per confrontare la lettura su WikiText-2, usare una cartella con `train.txt`,
`valid.txt` e `test.txt` (oppure `train.bin`, `validation.bin` e `test.bin` in
uint32 little-endian con fine documento `0`):

```bash
PYTHONPATH=. python benchmarks/context_nll.py /percorso/wikitext-2
PYTHONPATH=. python benchmarks/context_nll.py /percorso/id --binary --train-size 500000
```

### Grafo multi-concetto autoesplicativo nella GUI

Sia nel dominio tabulare sia nel dominio generativo il grafo interattivo rende
immediatamente leggibile la struttura appresa:

- **Generativo (`acan/vis/long_training.py`):**
  - selettore viste nominativo con legenda cromatica integrata: **Vista 1**
    (*Gerarchia primaria CP* con parole distintive ordinate per guadagno
    d'informazione $p(w \mid c)\log\frac{p(w \mid c)}{\pi_w}$ anziché parole
    funzionali banali), **Vista 2** (*Concetti multipli ortogonali · S slot CP*
    con flusso `Contesto → Slot 1..S → Composizione Multi-Concetto`) e **Viste 3+**
    (*Prospettiva ortogonale m* con peso $\alpha_m$ e archi grossolano → foglia);
  - pannello *«Come l'ha scritta»*: oltre ai nodi della gerarchia CP evidenzia
    gli slot ortogonali attivi della banca e la parola esatta del prompt che ha
    attivato ciascuno slot.
- **Tabulare (`acan/vis/graph_view.py`):** ogni scheda concetto mostra il target
  prevalente e l'attributo predittivo più distintivo (`attributo ≈ valore`)
  direttamente sul nodo.

### Come leggere la NLL e riprendere una coda

La curva durante l’addestramento misura la perdita di calibrazione; la
validazione del checkpoint usa blocchi separati quando disponibili. Riprendere
una coda conserva la codifica, le somme additive del grafo, le prospettive
ortogonali e i pesi completi degli strati di attenzione a stato concettuale
ibrido e SwiGLU Concept-FiLM. Per beneficiare dell'intera architettura ACAN 15.0
(`v11`) fin dalla prima divisione si avvia una coda nuova; i checkpoint
precedenti (`v4`–`v10`) restano pienamente caricabili.

La [guida del modello](acan/MODEL.md) alimenta le schede Matematica e
Informatica dell’applicazione.

## Requisiti hardware e modalità di esecuzione consigliate

ACAN 15.0 usa **un solo algoritmo e un solo formato checkpoint (`v11` `.safetensors`)** su qualunque macchina, accelerando automaticamente in base all'hardware disponibile (nessuna configurazione manuale richiesta):

- **GPU NVIDIA CUDA:** rileva automaticamente CUDA ed esegue gli strati `HybridConceptStateBlock`, `SwiGLU Concept-FiLM`, il campionamento softmax sparso sulle sole righe attive e `_foreach` AdamW direttamente su GPU (con blocchi estesi `C=128, B=8`).
- **CPU multi-core (AVX2 / AVX-512 / Apple Silicon):** utilizza kernel PyTorch fusi (`SDPA`, `F.rms_norm`, `_foreach` AdamW) **a copia nulla** sui buffer NumPy (zero RAM duplicata) scalando automaticamente fino a **32 thread** in base ai core o alla quota cgroup (`ACAN_LM_THREADS` opzionale).
- **Fallback puro NumPy/SciPy:** in assenza di PyTorch (o con `ACAN_BACKEND=numpy`) esegue il riferimento analitico esatto con parità numerica `< 1e-4`. I checkpoint e gli stati di pausa sono 100% portabili fra GPU, CPU e puro NumPy.

| Profilo macchina | Risorse | Corpus consigliato | Configurazione Docker |
|---|---|---|---|
| **VPS leggero / prototipi** | 2–4 vCPU, 4–8 GB RAM | 1–10M token | `ACAN_LM_CPUS=2..4`, `ACAN_LM_MEMORY=4g..6g` |
| **Workstation / server multi-core** | 8–32 core CPU, 16–64 GB RAM | 10–100M+ token | `ACAN_LM_CPUS=8..32`, `ACAN_LM_MEMORY=16g..48g` |
| **Nodo con GPU NVIDIA CUDA** | GPU CUDA (8–24+ GB VRAM) + 4–16 CPU | 50M–1B+ token | Esporre runtime NVIDIA/CUDA al contenitore worker |

## Installazione per lo sviluppo

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
```

Il backend PyTorch opzionale si installa con `python -m pip install -e '.[torch]'`.

## Applicazione interattiva

```sh
python -m pip install -e '.[ui]'
python -m acan.vis.render
```

Aprire `http://localhost:4000`.

1. **Dati**: caricare un file (CSV, Excel, JSON, Parquet o ARFF).
2. **Modello**: scegliere la colonna da prevedere, oppure lasciarla vuota per
   scoprire gruppi senza target, e avviare la scoperta dei concetti. Il grafo
   mostra la radice, i livelli di concetti generali e i gruppi con attributo
   distintivo direttamente sulle schede; le frecce indicano i genitori e le linee
   tratteggiate le esitazioni fra concetti. Un clic ispeziona il prototipo; un
   doppio clic approfondisce un concetto. Il modello si salva come JSON o si
   scarica come pacchetto autonomo Python (`modello_concetti.zip`).
3. **Valutazione**: misura il modello sul 20% di righe tenute da parte e, su
   richiesta, lo confronta con KNN, alberi, foreste e boosting sulle stesse righe.
4. **Previsione**: predice attributi target oppure completa campi mancanti su
   nuovi dati CSV.
5. **Matematica / Informatica**: documentazione integrata ([acan/MODEL.md](acan/MODEL.md)).
6. **Generativo**: addestra su CPU multi-core il modello unificato ACAN 15.0
   (`tabular-next`) su code di corpus testuali con banca multi-concetto
   ortogonale scoperta dalla CP (`ConceptBank`), associazioni relazionali
   congelate, crescita morfogenetica multi-strato adattiva alla RAM, prospettive
   ortogonali complementari, strati di attenzione a stato concettuale ibrido
   $\mathcal{O}(T)/\mathcal{O}(1)$ con SwiGLU Concept-FiLM a parità di energia,
   grafo multi-concetto autoesplicativo con legenda e tracciamento degli slot
   attivi, checkpoint atomici `.safetensors` (`v11`, retrocompatibile `v4`–`v10`),
   pausa/ripresa continua e generazione tramite cursore causale in memoria costante.

Per avviarla senza il debugger di Dash:

```sh
python -c "from acan.vis.render import app; app.run(debug=False, port=4000)"
```

## Rilascio e installazione sul server

Docker, CI e rilasci: [docs/RELEASING.md](docs/RELEASING.md) e
[CONTRIBUTING.md](CONTRIBUTING.md). Per il VPS si usa il file
`compose.generative.hostinger.yaml` (o `compose.hostinger.yaml` per il solo
tabulare) allegato a un rilascio verificato: [docs/HOSTINGER.md](docs/HOSTINGER.md).

## Contenuto del repository

- `acan/core/`: motore concettuale unificato (`concepts.py`, `discriminative.py`, `perspectives.py`, `composition.py`, `scan.py`, `innovation.py` per retrocompatibilità) e moduli della suite tabulare
- `acan/concept_algebra.py`: algebra condivisa delle statistiche sufficienti, lettura categoriale e passo EM naturale
- `acan/lm/`: codec causale testo-tabella (`tabular_text.py`), modello unificato (`tabular_lm.py`, `tabular_trainer.py`), servizio persistente (`service.py`, `worker.py`, `openai_api.py`, `exporting.py`)
- `acan/vis/`: applicazione interattiva Dash (grafo autoesplicativo tabulare e generativo)
- `tests/`: test unitari, di regressione qualitativa tabulare, del modello linguistico e nel browser
- `scripts/`: verifiche di rilascio (`check_paper.py`, `check_lm.py`, `check_http.py`)
- `benchmarks/`: suite sintetica, relazioni, multi-concetto, dialogo ChatML (`qa_dialogue.py`) e lungo contesto

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/run_benchmarks.py --output-dir .runs/paper-benchmark
```

## Licenza

MIT; vedere [LICENSE](LICENSE).
