# ACAN clustering

ACAN (Algebraic Concept Attention Network) scopre concetti in una tabella, li
usa per prevedere e completare valori mancanti, e unifica l'algoritmo tabulare
con quello generativo tramite una codifica tabellare multi-vista del testo per i
nuovi progetti (`tabular-next`), mantenendo la lettura dei checkpoint precedenti
(`concepts`). Backend NumPy/SciPy, PyTorch opzionale. Richiede Python 3.12 o successivo.

## Il modello

Nel tabulare e nel generativo ACAN 12 usa gli stessi oggetti — concetti descritti da
statistiche sufficienti additive, appartenenza a posteriori, lettura gerarchica
calibrata (`categorical_reading`) e una sola regola di apprendimento (`natural_em_step`):
il gradiente naturale di Fisher $S_k' = (1 - \rho)\,S_k + \rho\,\widehat{S}_k$.
Per i nuovi progetti generativi (`acan/lm/tabular_text.py`, `acan/lm/tabular_lm.py`), un
testo di lunghezza qualsiasi viene codificato in una tabella con una riga per posizione
in cui **le ultime $\ell$ colonne** sono il vettore semantico ortonormale in $L^2(\pi)$
del prossimo token da predire, mentre le colonne precedenti articolano il passato
attraverso più punti di vista causali — ordine locale esatto ($h=1,2,3$), tracce
temporali pesate per salienza ($h=8,64,256$), intero prefisso illimitato ($h=\infty$) e
recupero episodico nel prefisso — combinati da un **Meta-Modello («modello di modelli»)**
pesato per certezza campionaria e dinamico nella scoperta di viste e concetti.
Il modello `UnifiedConceptLM` (`acan/lm/unified_concept_lm.py`) resta leggibile e
generabile dai checkpoint esistenti. [Guida matematica e informatica](acan/MODEL.md).

I concetti sono disposti in **livelli**: sotto la radice i concetti generali,
poi i comportamenti particolari. Ogni livello toglie alle osservazioni il
centro del proprio concetto e dà loro la sua scala, come la radice fa con media
e deviazione della tabella; due livelli consecutivi sono uniti da una matrice
densa, quindi un comportamento che compare in più concetti generali è un solo
nodo con più genitori, non un frammento per ramo. A ricerca finita, il livello
che fa le previsioni può descrivere insieme gli attributi che variano insieme,
se così legge meglio righe non viste.

La documentazione del modello è una sola: [acan/MODEL.md](acan/MODEL.md), la stessa
delle schede Matematica e Informatica.

Stato, in breve:

- **Tabelle.** Letter 97,9%, Sonar 85,5%, Titanic 81,7% (venti split per gli
  ultimi due), confrontati con KNN, Random Forest e HistGradientBoosting nello
  stesso protocollo.
- **Linguaggio.** Codifica tabellare multi-vista con ultime $\ell$ colonne semantiche in
  $L^2(\pi)$ e Meta-Modello dinamico (`6,08` NLL su WikiText-2 BPE 32k con soli 524k token,
  oltre 10.000 token/s in valutazione su CPU); i progetti `concepts` precedenti restano leggibili.

## Installazione per lo sviluppo

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
```

Il backend PyTorch si installa con `python -m pip install -e '.[torch]'`.

## Applicazione interattiva

```sh
python -m pip install -e '.[ui]'
python -m acan.vis.render
```

Aprire `http://localhost:4000`.

1. **Dati**: caricare un file (CSV, Excel o ARFF).
2. **Modello**: scegliere la colonna da prevedere, oppure lasciarla vuota per
   scoprire gruppi senza target, e avviare la scoperta dei concetti. Il grafo
   mostra la radice, i livelli di concetti generali e i gruppi che fanno le
   previsioni; le frecce dicono da quali concetti generali discende ciascun
   gruppo, le linee tratteggiate dove le righe esitano fra due gruppi. Un clic
   su un concetto o su un gruppo mostra il suo prototipo; un doppio clic su un
   gruppo lo approfondisce a mano. Il modello si salva e si
   ricarica come JSON. Da «Ispeziona il modello» si scarica anche il modello
   come progetto Python (`modello_concetti.zip`, solo numpy e pandas): si usa
   senza installare, `python modello_concetti.zip prevedi righe.csv`, oppure da
   Python per previsioni, completamento, aggiornamento con righe nuove e nuova
   scoperta dei concetti.
3. **Valutazione**: misura il modello sul 20% di righe tenute da parte e, su
   richiesta, lo confronta con altri metodi (KNN, alberi, foreste, boosting)
   sulle stesse righe. Se si scelgono i rami guardando queste righe, esse
   diventano validazione, non un test indipendente.
4. **Previsione**: caricare un CSV nuovo e scegliere **Predici Labels** oppure
   **Completa campi vuoti**; nessun addestramento avviene in questa scheda.
5. **Matematica**: le formule del modello, gli esempi e i limiti misurati.

Le celle numeriche vuote sono trattate come mancanti; ogni riga da completare
deve avere almeno un attributo noto. I lavori di addestramento sono separati
per sessione del browser e restano in memoria: un riavvio del server li perde.
È un'applicazione di ricerca locale, senza account.

Per avviarla senza il debugger di Dash:

```sh
python -c "from acan.vis.render import app; app.run(debug=False, port=4000)"
```

## Generativo

La scheda **Generativo** allena sui nuovi progetti il modello tabellare multi-vista unificato (`acan/lm/tabular_text.py`, `acan/lm/tabular_lm.py`, `acan/lm/tabular_trainer.py`): ogni sequenza diventa una tabella le cui ultime $\ell$ colonne rappresentano il vettore semantico in $L^2(\pi)$ del prossimo token, predetto da viste causali locali, intermedie, globali ($h=\infty$) ed episodiche combinate da un Meta-Modello pesato per certezza (i progetti precedenti `UnifiedConceptLM` in `acan/lm/unified_concept_lm.py` restano leggibili e generabili). Prepara una miscela di dati italiani e inglesi per conversare da dataset
pubblici con licenze aperte (verificati e scaricati dal worker, con pausa e
ripresa), impara una coda di testi uno dopo l'altro (anche file propri:
Markdown, Python, ZIP, EPUB, DOCX, PDF), salva in modo permanente, riprende da
solo dopo un riavvio, risponde a domande di prova a ogni salvataggio e mostra le
grandezze del modello mentre impara. Il modello si scarica come pacchetto autonomo
o cartella per Hugging Face. La scheda **Informatica** spiega in parole semplici obiettivo,
apprendimento e generazione dei token.

## Rilascio e installazione sul server

Docker, CI e rilasci: [docs/RELEASING.md](docs/RELEASING.md) e
[CONTRIBUTING.md](CONTRIBUTING.md). Per il VPS si usa il file
`compose.hostinger.yaml` allegato a un rilascio verificato:
[docs/HOSTINGER.md](docs/HOSTINGER.md). Ogni rilascio richiede i controlli
del software (gradienti, parità fra backend, algebra condivisa), le ricevute dei benchmark
sintetici e le prove HTTP dell'immagine.

## Contenuto del repository

- `acan/`: libreria (`acan/core/concepts.py` nucleo tabulare, `acan/core/scan.py` passata a blocchi sulle righe,
  `acan/lm/tabular_text.py` codifica tabellare multi-vista e base canonica $L^2(\pi)$,
  `acan/lm/tabular_lm.py` e `acan/lm/tabular_trainer.py` Meta-Modello tabellare per il prossimo token,
  `acan/concept_algebra.py` algebra e regola `natural_em_step` condivisa; `acan/lm/unified_concept_lm.py`, `concept_net.py` e `net_text.py` mantenuti per lettura checkpoint esistenti)
- `tests/`: test unitari e, in `tests/browser/`, test nel browser
- `scripts/`: controlli del rilascio (software, benchmark, modello linguistico, prova HTTP)
- `benchmarks/`: suite sintetica storica, eseguita dai controlli del rilascio

La suite sintetica storica si esegue senza toccare i risultati archiviati:

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/run_benchmarks.py --output-dir .runs/paper-benchmark
```

I casi «tipo UCI» di quella suite sono sintetici, non i dataset UCI reali.

I modelli salvati con i profili precedenti (`cp-v9`, `cp-joint-v1`, `legacy-v8`) restano caricabili.

## Licenza

MIT; vedere [LICENSE](LICENSE).
