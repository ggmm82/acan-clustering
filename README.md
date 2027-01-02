# ACAN clustering (ACAN 15)

ACAN (Algebraic Concept Attention Network) scopre gerarchie di concetti in una
tabella, prevede e completa valori mancanti, e unifica l'algoritmo tabulare con
la modellazione linguistica generativa attraverso una sola codifica causale
testo-tabella (`tabular-next`), senza motori separati, senza tabelle di n-grammi
e senza memorie associative esterne. Motore algebrico su CPU (NumPy/SciPy +
OpenBLAS multi-thread), PyTorch opzionale. Richiede Python 3.12 o successivo.

## Un grafo, più concetti per previsione

Il modello tabellare `ConceptModel` scopre gruppi di osservazioni, ne conserva le statistiche e può prevedere una colonna mancante. Per il testo ogni prefisso diventa una riga e il token successivo è l’esito categoriale. La [guida del modello](acan/MODEL.md) alimenta le schede **Matematica** e **Informatica**.

- **Dal testo alla tabella.** Il testo di addestramento determina i profili dei simboli e il peso delle loro identità. L’ordine locale, le tracce su scale diverse e le relazioni ordinate descrivono il prefisso. Il grafo assegna i concetti a ogni riga, così la stessa parola può attivare concetti diversi in frasi diverse. Il simbolo da predire resta fuori dalle colonne di riconoscimento.
- **Dalla tabella ai concetti.** Il grafo principale collega concetti generali e specifici, anche con più genitori. Le viste considerano gruppi di colonne e possono riconoscere concetti diversi per la stessa riga. I loro conteggi riguardano il medesimo esito.
- **Dai concetti alla previsione.** Il grafo combina la distribuzione principale, le viste informative e il condizionamento locale in una distribuzione normalizzata. La calibrazione può assegnare peso zero a una vista. Per i nuovi addestramenti non entrano in gioco predittori neurali, indici di suffissi o archivi di risposte.

### Avviare e leggere una coda

In **Generativo**, prepara i testi e crea una coda nuova. Il primo testo fissa i profili dei simboli. I testi successivi riusano le colonne, aggiornano i conteggi del grafo e delle viste e ricalibrano la lettura. Una pausa conserva lo stato parziale. Un checkpoint completato in formato v11 può essere esportato con il tokenizzatore e il codice necessario alla generazione. I checkpoint precedenti mantengono la loro lettura originale.

La scheda del modello distingue livelli del grafo e foglie delle viste. I gruppi lessicali fissi compaiono solo nei modelli precedenti che li usano. Nelle risposte di prova, seleziona un token per vedere le appartenenze principali, le viste attive e la probabilità assegnata. I coefficienti delle viste sono pesi di calibrazione, non percentuali.

La NLL è la media del logaritmo negativo della probabilità assegnata al simbolo corretto. A parità di tokenizzatore e dati, un valore più basso è migliore. Il grafico durante la lettura mostra le misure di calibrazione. La valutazione finale usa posizioni riservate. Un maggior numero di concetti è utile solo se distingue esiti diversi anche fuori dal campione.

### Verifiche riproducibili

Eseguire dalla radice dopo l’installazione. La seconda prova scambia gli attributi di due persone lasciando invariata la domanda. Le coppie del test sono escluse da addestramento e calibrazione. La terza verifica le città associate a venti nomi, cambiando la formulazione della domanda e la distanza dalla risposta. La quarta richiede i file di WikiText-2 `train.txt`, `valid.txt` e `test.txt` con token separati da spazi.

```sh
python -m unittest discover -s tests -v
python benchmarks/role_binding.py --seed 42
python benchmarks/dialogue_context.py --seed 42
python benchmarks/context_nll.py /percorso/wikitext-2 --train-size 250000 --blocks 2 --seed 42
```

La prova sulle associazioni misura un’abilità circoscritta. La NLL su testo naturale e la qualità delle risposte aperte richiedono valutazioni distinte.

## Risorse

Il motore usa NumPy e SciPy sulla CPU. A modello fisso la memoria del cursore è indipendente dalla lunghezza del prefisso. Le relazioni occupano una matrice nella dimensione delle chiavi. Il costo cresce linearmente con la lunghezza letta. La compressione può perdere dettagli. In addestramento la RAM dipende anche da vocabolario, centri, momenti e conteggi osservati. Il worker usa il budget del contenitore e la quota CPU per dimensionare il lavoro.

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
6. **Generativo** permette di gestire la coda, controllare il grafo e le risposte,
   generare testo e scaricare il modello.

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

- `acan/core/`: motore concettuale unificato (`concepts.py`, `composition.py`, `perspectives.py`, `innovation.py`, `scan.py`) e moduli di supporto della suite tabulare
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
