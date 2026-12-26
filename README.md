# ACAN clustering (ACAN 13.3)

ACAN (Algebraic Concept Attention Network) scopre gerarchie di concetti in una
tabella, prevede e completa valori mancanti, e unifica l'algoritmo tabulare con
la modellazione linguistica generativa attraverso una sola codifica causale
testo-tabella (`tabular-next`), senza motori separati, senza tabelle di n-grammi
e senza memorie associative esterne. Motore algebrico su CPU (NumPy/SciPy +
OpenBLAS multi-thread), PyTorch opzionale. Richiede Python 3.12 o successivo.

## Il modello unico (ACAN 13.3)

Nel dominio tabulare e nel dominio generativo ACAN 13.3 esegue **un solo algoritmo**
([`ConceptModel`](acan/core/concepts.py)):

- concetti descritti da statistiche sufficienti estensive additive (equivalenti al
  gradiente naturale di Fisher $S_k' = (1 - \rho)\,S_k + \rho\,\widehat{S}_k$ in
  forma estensiva senza dimenticanza);
- grafo gerarchico aciclico diretto (DAG) multi-strato e multi-genitore, con
  crescita morfogenetica online validata dal criterio dell'errore standard
  accoppiato 1-SE, archiviazione geometrica degli strati (~1,75× per livello),
  instradamento a blocchi in singola precisione con propagazione d'albero
  $\mathcal{O}(N)$, conteggi sparsi compressi (CSR) per vocabolari estesi e
  capacità di concetti, strati e operatori condizionali derivata automaticamente
  dalla RAM disponibile (`tabular_max_concepts=0`, limite automatico);
- lettura categoriale gerarchica adattiva alla diversità (`categorical_reading`)
  combinata con un operatore condizionale lineare intra-concetto in forma chiusa
  empirico-bayesiana nel sottospazio canonico predittivo $B = U_W$, che scala
  congiuntamente ai concetti del grafo conservando i momenti dei concetti non
  divisi;
- sulle tabelle numeriche ampie ($D \ge 48$), scoperta agnostica al dominio di
  fino a 3 **prospettive concettuali ortogonali complementari** tramite
  separazione $R^2$ di Otsu sulle colonne non spiegate dalla partizione primaria
  (`acan/core/perspectives.py`), accumulate in CSR e combinate in un prodotto di
  esperti log-lineare convesso a singola normalizzazione solo quando accettate
  dal test accoppiato 1-SE + penalità AIC (inattive con zero overhead sulle
  tabelle relazionali compatte).

### Dal testo al prossimo simbolo

Nei nuovi addestramenti il codec legge tutto il testo di apprendimento
prima di fissare le coordinate. Conta ogni simbolo e campiona le posizioni
lungo il corpus, conservando almeno un esempio per ogni simbolo osservato.
La devianza misura quanto le associazioni superano quelle
attese sotto indipendenza. La SVD ne ricava coordinate compatte.
`ConceptModel` raggruppa questi profili senza bersagli. Per ogni simbolo
il codec conserva sia le appartenenze ai gruppi sia il residuo, cioè la
parte del profilo che la media dei gruppi non spiega.

Ogni riga combina queste coordinate con una traccia delle precedenti,
i profili vicini e le medie del prefisso. Il grafo impara a prevedere la
colonna mancante, il simbolo successivo. In generazione si aggiorna la
stessa riga via via che il testo cresce. C'è un solo grafo predittivo.
Le tabelle senza ordine continuano a usare i propri attributi.

### Quando il grafo cresce

Dentro ogni concetto il modello cerca differenze tra le righe che aiutino a
distinguere gli esiti. Sottrae la separazione attesa per caso. Un gruppo
molto eterogeneo può restare intero se gli attributi disponibili spiegano
poco della sua variabilità.

Durante la valutazione, il grafo corrente e la divisione proposta aggiornano
centri, dispersioni e conteggi sugli stessi blocchi di apprendimento. I figli
possono condividere più genitori in proporzione alle righe riconosciute in
comune. Al limite di capacità il grafo può unire fratelli simili per liberare
un posto. Una continuazione del ramo conserva un concetto già appreso.

Il modello calibra insieme il peso dei genitori e quello dei concetti vicini.
Usa le stesse probabilità per leggere i conteggi e correggerli in base al
contesto. Se la proiezione comprime la tabella e la memoria lo consente,
anche le direzioni complementari possono contribuire alla previsione.

La scelta tra le strutture usa altre righe riservate. Si confrontano le
probabilità assegnate all’esito corretto, incluse le correzioni locali. Il
guadagno medio deve superare un errore standard delle differenze. Il numero
di concetti misura la capacità del grafo. L’utilità di un nuovo livello
dipende dall’informazione che aggiunge alla previsione.

### Come leggere la NLL e riprendere una coda

La curva durante l’addestramento misura la perdita di calibrazione. La
validazione del checkpoint usa blocchi separati quando disponibili.
Per confrontare code diverse servono lo stesso vocabolario, gli stessi
prefissi e le stesse posizioni di valutazione. Una NLL più bassa indica
una probabilità media geometrica maggiore per gli esiti osservati.

Riprendere una coda conserva la sua codifica e le somme accumulate. Per
applicare il procedimento fin dalla prima divisione si avvia una coda nuova.
Il checkpoint completato conserva i parametri necessari a generare testo.

La [guida del modello](acan/MODEL.md) alimenta le schede Matematica e
Informatica dell’applicazione.

## Requisiti hardware e modalità di esecuzione consigliate

ACAN 13.3 è un motore algebrico **interamente su CPU** (algebra lineare densa e
sparsa OpenBLAS/NumPy/SciPy, senza backpropagation né grafo autodiff): **una GPU
non accelera il motore unificato**; le prestazioni e la capacità del modello
dipendono da **core CPU** (con istruzioni AVX2/AVX-512) e **RAM disponibile**.
Il worker adatta automaticamente thread BLAS (`OPENBLAS_NUM_THREADS`, fino a 8
thread per processo in base alla quota cgroup CPU o a `ACAN_LM_THREADS`) e
capacità concettuale al budget di memoria (`ACAN_LM_MEMORY`).

| Profilo macchina | Risorse consigliate | Corpus consigliato | Configurazione Docker |
|---|---|---|---|
| **VPS leggero / prototipi** | 2–4 vCPU, 4–8 GB RAM | 1–10M token | `ACAN_LM_CPUS=2..4`, `ACAN_LM_MEMORY=4g..6g` |
| **Workstation / server medio (consigliato)** | 8–16 core CPU, 16–32 GB RAM | 10–100M token | `ACAN_LM_CPUS=8`, `ACAN_LM_MEMORY=16g..24g` |
| **Server dedicato** | 16–32 core CPU, 64+ GB RAM | 100M+ token | `ACAN_LM_CPUS=8..16`, `ACAN_LM_MEMORY=48g+` |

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
   mostra la radice, i livelli di concetti generali e i gruppi che fanno le
   previsioni; le frecce indicano i genitori di ciascun concetto e le linee
   tratteggiate mostrano le esitazioni fra concetti. Un clic ispeziona il
   prototipo; un doppio clic approfondisce un concetto. Il modello si salva come
   JSON o si scarica come pacchetto autonomo Python (`modello_concetti.zip`).
3. **Valutazione**: misura il modello sul 20% di righe tenute da parte e, su
   richiesta, lo confronta con KNN, alberi, foreste e boosting sulle stesse righe.
4. **Previsione**: predice attributi target oppure completa campi mancanti su
   nuovi dati CSV.
5. **Matematica / Informatica**: documentazione integrata ([acan/MODEL.md](acan/MODEL.md)).
6. **Generativo**: addestra su CPU multi-core il modello unificato ACAN 13.3
   (`tabular-next`) su code di corpus testuali con warmup incrementale della
   scala, crescita morfogenetica multi-strato adattiva alla RAM, telemetria e
   aggiornamento live di grafo e domande/risposte, checkpoint atomici
   `.safetensors` con coordinate e conteggi sparsi CSR, pausa/ripresa continua
   con conservazione della curva NLL e generazione tramite cursore causale in
   memoria costante.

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

- `acan/core/`: motore concettuale unificato (`concepts.py`, `perspectives.py`, `innovation.py`, `scan.py`) e moduli di supporto della suite tabulare
- `acan/concept_algebra.py`: algebra condivisa delle statistiche sufficienti, lettura categoriale e passo EM naturale
- `acan/lm/`: codec causale testo-tabella (`tabular_text.py`), modello unificato (`tabular_lm.py`, `tabular_trainer.py`), servizio persistente (`service.py`, `worker.py`, `openai_api.py`, `exporting.py`)
- `acan/vis/`: applicazione interattiva Dash (tabulare e generativo)
- `tests/`: test unitari, di regressione qualitativa tabulare, del modello linguistico e nel browser
- `scripts/`: verifiche di rilascio (`check_paper.py`, `check_lm.py`, `check_http.py`)
- `benchmarks/`: suite sintetica storica

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/run_benchmarks.py --output-dir .runs/paper-benchmark
```

## Licenza

MIT; vedere [LICENSE](LICENSE).
