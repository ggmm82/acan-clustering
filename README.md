# ACAN clustering (ACAN 14.1)

ACAN (Algebraic Concept Attention Network) scopre gerarchie di concetti in una
tabella, prevede e completa valori mancanti, e unifica l'algoritmo tabulare con
la modellazione linguistica generativa attraverso una sola codifica causale
testo-tabella (`tabular-next`), senza motori separati, senza tabelle di n-grammi
e senza memorie associative esterne. Motore algebrico su CPU (NumPy/SciPy +
OpenBLAS multi-thread), PyTorch opzionale. Richiede Python 3.12 o successivo.

## Il modello unico (ACAN 14.1)

Nel dominio tabulare e nel dominio generativo ACAN 14.1 esegue **un solo algoritmo**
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
  empirico-bayesiana nel sottospazio canonico predittivo $B = U_W$ e coordinate
  residue ortogonali di innovazione (`acan/core/innovation.py`);
- sulle tabelle numeriche ampie ($D \ge 48$), scoperta agnostica al dominio di
  fino a 2 **prospettive concettuali ortogonali complementari** tramite
  separazione $R^2$ di Otsu sulle colonne non spiegate dalla partizione primaria
  (`acan/core/perspectives.py`), accumulate in CSR e combinate in un prodotto di
  esperti log-lineare convesso a singola normalizzazione;
- **operatore discriminativo unificato a famiglia esponenziale modulato dai concetti**
  (`acan/core/discriminative.py`): co-adatta in puro NumPy/SciPy una base canonica
  condivisa $E \in \mathbb{R}^{V \times d}$ (inizializzata dalla SVD iniziale sul
  testo o dal simplesso regolare sulle tabelle numeriche) modulata dalle
  responsabilità del livello concettuale stabile più ricco (2–64 concetti) tramite
  Concept-FiLM, addestrata con
  softmax esatto ($V \le 512$) o campionamento d'importanza non distorto di
  Bengio–Senécal con riduzione sparsa CSR ($V > 512$), fusa al grafo in un'unica
  normalizzazione tramite passi convessi di Newton-Fisher e accettata solo oltre
  la soglia accoppiata 1-SE + penalità AIC $3/n$.

### Risultati di riferimento (ACAN 14.1, prima della composizione temporale)

**Dominio tabulare (5-fold CV stratificata, unico `ConceptModel`):**

| Dataset | Accuratezza 5-fold CV | NLL |
|---|---|---|
| Iris | 98.67% ± 2.67% | 0.0770 |
| Wine | 98.89% ± 1.36% | 0.0296 |
| BreastCancer | 94.56% ± 2.37% | 0.1866 |
| Digits | 97.55% ± 1.70% | 0.2106 |
| Gioco-XOR (`irr=0`) | **100.00% ± 0.00%** | 0.0001 |
| Gioco-XOR (`irr=3`) | **100.00% ± 0.00%** | 0.0000 |

**Dominio generativo (WikiText-2, vocabolario $V = 32.000$, singola passata streaming su CPU, stessa validazione disgiunta da 1.920 posizioni):**

| Modello | Token letti | Val NLL (nat/tok) | Perplessità (PPL) |
|---|---|---|---|
| Unigramma | 2M | 7.4933 | 1796.0 |
| Bigramma esatto | 2M | 5.4194 | 225.7 |
| Trigramma esatto | 2M | 5.2005 | 181.4 |
| ACAN 13.3 (`v8`, solo coordinate SVD statiche) | 2M | 5.1618 | 174.5 |
| GRU-1L neurale (PyTorch, riferimento classico) | 2M / 4M / 6M | 5.1199 / 4.9647 / 4.8607 | 167.3 / 143.3 / 129.1 |
| ACAN 14.1 (ablazione: solo grafo gerarchico + prospettive) | 2M | 5.1134 | 166.2 |
| ACAN 14.1 (ablazione: solo operatore discriminativo) | 2M | 5.0921 | 162.7 |
| **ACAN 14.1 unificato (`v9`, grafo + prospettive + Concept-FiLM)** | **1M** | **4.8771** | **131.2** |
| **ACAN 14.1 unificato (`v9`, 9 strati, 2.435 concetti, 204 MB)** | **2M** | **4.7715** | **118.1** |

Su validazione disgiunta estesa (3.840 posizioni) lo stesso checkpoint `v9` da 2M token ottiene **4.8317 nat/token** (`PPL 125.4`), con parità esatta bulk vs cursore causale `O(D+d)` (`max |diff| = 5.45e-5`). Su corpus misto reale da 45M token (italiano + inglese + Python + Bash, `L = 128`, 2 vCPU) la valutazione riportata è **4.6107 nat/token** (`PPL 100.55`, 11 strati, 4.427 concetti, **−0.99 nat** rispetto ad ACAN 13.3 sullo stesso corpus), e in ACAN 14.1 supporta continuazione additiva esatta tra testi in coda (`warm_start` da checkpoint `v9`), passate multiple opzionali, sottocampionamento uniforme della curva NLL e lettura/scrittura `safetensors` a copia nulla.

### Dal testo al prossimo simbolo (banca multi-concetto ortogonale e associazioni congelate)

Nei nuovi addestramenti il codec legge il testo di apprendimento per fissare le
coordinate semantiche: conta ogni simbolo, campiona le posizioni lungo il corpus
conservando almeno un esempio per ogni simbolo osservato e applica la SVD sulla
devianza rispetto all'indipendenza.

1. **Scoperta autonoma coesiva multi-livello (`cohesive_concept_partition`):**
   sui profili distribuzionali doppi isotropi $[\hat{e}_x(w), \tfrac{1}{2}\hat{e}_y(w)]$
   (campionati in modo bilanciato per tipi, senza saturare i concetti con parole
   funzionali), lo stesso `ConceptModel` scopre la gerarchia CP fino a 64 concetti;
   un taglio coesivo dall'alto verso il basso isola autonomamente le dimensioni
   semantiche (senza alcuna ontologia predefinita) e scarta i termini isolati o
   di raccordo.
2. **Banca multi-concetto ortogonale a decadimento incrociato nullo (`ConceptBank`):**
   ciascun concetto coesivo dispone di uno slot dedicato con coordinate interne
   ortogonali (simplesso centrato di Helmert per concetti compatti, SVD troncata
   per gruppi estesi). A ogni token si aggiorna **solo** lo slot del concetto
   vincente: tutti gli altri concetti estratti dal contesto (argomento, tono,
   luogo, persona, colore, ecc.) restano intatti senza decadimento incrociato
   anche attraverso centinaia di migliaia di token di riempimento.
3. **Associazioni relazionali a coordinate ortogonali doppie e lettura congelata:**
   la matrice del secondo momento ordinato $B_t = B_{t-1} + h_{t-1} v_t^\top$
   usa le stesse coordinate ortogonali intra-concetto come chiavi e valori anche
   su vocabolari estesi ($V = 32.000$), evitando il collasso distribuzionale fra
   sinonimi; il vettore richiamato $a_t$ si aggiorna solo su contrasti attivi con
   richiamo non nullo e resta congelato su punteggiatura, connettivi e testo di
   riempimento.
4. **Composizione bilineare SwiGLU Concept-FiLM e tracce salienti congelate:**
   l'operatore discriminativo unificato (`v10`, retrocompatibile con `v4`–`v9`)
   combina un blocco moltiplicativo bilineare SwiGLU modulato dai concetti del
   grafo (per comporre più dimensioni simultanee come argomento $\times$ tono)
   con due **tracce salienti congelate** $(4, 16)$ affiancate alle tracce regolari
   $(12, 64)$, mentre la base condizionale $B$ preserva esplicitamente la coda di
   memoria (`[relazione, banca]`). La metrica di compatibilità del §4.4 si calibra
   congiuntamente su tutte e quattro le scale.

La [guida al modello](acan/MODEL.md) descrive apprendimento, limiti
della compressione e inferenza. Per provare la nuova codifica serve un
addestramento da zero. Le riprese mantengono le coordinate del checkpoint.
Le tabelle prive di ordine conservano i propri attributi.

### Verifica dei concetti simultanei, delle relazioni e del contesto lungo

1. **Relazioni entità–attributo (`benchmarks/role_binding.py`, seme 42):**
   scambia i colori fra due persone mantenendo identiche frequenze e domanda, su
   coppie di persone escluse dal training (vocabolario di 29 simboli):
   - ordine originale: **192/192 (100,0%)**, `NLL = 0,1060`, `swap_gain = +3,763 nat`;
   - ordine invertito: **192/192 (100,0%)**, `NLL = 0,1213`, `swap_gain = +3,609 nat`
   (sul ramo principale `e3df18d`: 48/192).
2. **Estrazione simultanea di più concetti e composizione (`benchmarks/multi_concept_context.py`, seme 42, $V = 108$, nessuna ontologia fornita):**
   ogni documento contiene 5 concetti ortogonali in ordine mescolato (argomento,
   tono, luogo, 2 persone e 2 colori) separati da frasi di riempimento; si
   valutano 120 domande controfattuali su composizione moltiplicativa
   (argomento $\times$ tono $\to$ 12 esiti), recupero di luogo e legame
   persona $\to$ colore:

| Configurazione | Composizione (`topic × tone`) | Luogo | Legame (`persona → colore`) | Totale |
|---|---:|---:|---:|---:|
| PR #51 precedente (`01c18a2`), 0 blocchi extra | 6/40 (15,0%) | 11/40 (27,5%) | 12/40 (30,0%) | 29/120 (24,2%) |
| **Banca multi-concetto + SwiGLU (`v10`), 0 blocchi extra** | **22/40 (55,0%)** | **38/40 (95,0%)** | **39/40 (97,5%)** | **99/120 (82,5%)** |
| PR #51 precedente (`01c18a2`), 15 blocchi extra (~180 tok) | 4/40 (10,0%) | 1/40 (2,5%) | 8/40 (20,0%) | 13/120 (10,8%) |
| **Banca multi-concetto + SwiGLU (`v10`), 15 blocchi extra** | **16/40 (40,0%)** | **18/40 (45,0%)** | **40/40 (100,0%)** | **74/120 (61,7%)** |

3. **Recupero a lunga distanza fino a 100.000 token (`benchmarks/dialogue_context.py`, seme 42):**
   recupero delle città di 20 persone con domande riformulate in italiano e
   inglese e fino a 100.000 token interposti prima della risposta, con stato
   causale di dimensione costante:

| Distanza in token | Condizione | PR #51 precedente (`01c18a2`) | **Banca multi-concetto + SwiGLU (`v10`)** |
|---:|---|---:|---:|
| 0 | riempimento comune | 16/20 | **20/20 (100%)** |
| 8 | riempimento comune | 0/20 | **20/20 (100%)** |
| 24 | riempimento comune | 7/20 | **20/20 (100%)** |
| 64 | riempimento comune | 3/20 | **20/20 (100%)** |
| 512 | riempimento comune | 4/20 | **19/20 (95%)** |
| 4.096 | riempimento comune | 7/20 | **18/20 (90%)** |
| 100.000 | riempimento comune | 1/20 | **20/20 (100%)**, `swap_gain = +3,54 nat` |
| 100.000 | termini ortogonali (120 numeri) | — | **18/20 (90%)**, `swap_gain = +2,93 nat` |
| 100.000 | altre persone (stesso slot) | — | 2/20 (`swap_gain = +1,13 nat`, aggiornamento atteso dello slot) |

4. **Dominio tabulare (5-fold CV stratificata, unico `ConceptModel`):**
   verificata la piena preservazione con `Iris 96,67%`, `Wine 98,87%`,
   `Breast Cancer 94,20%`, `Gioco-XOR (irr=0) 100,00%`, `Gioco-XOR (irr=3) 100,00%`.

5. **Linguaggio naturale ($V = 31.998$, 250.000 token di training, due blocchi di test da 8.192 token):**
   la banca multi-concetto scopre 16 slot coesivi attivi (`bank_w = 64`), le
   tracce salienti congelate $(4, 16)$ ricevono pesi elevati dalla calibrazione
   congiunta della metrica di ruolo, la parità bulk vs cursore causale è esatta
   (`max |diff| = 0,00`), la parità di salvataggio/caricamento `v10` è `8,18e-8`
   e i checkpoint `v9` esistenti restano pienamente caricabili.

Da una copia del repository con le dipendenze installate si possono ripetere
tutte le prove con questi comandi:

```bash
PYTHONPATH=. python benchmarks/role_binding.py --seed 42
PYTHONPATH=. python benchmarks/multi_concept_context.py --seed 42 --extra-filler 0
PYTHONPATH=. python benchmarks/multi_concept_context.py --seed 42 --extra-filler 15
PYTHONPATH=. python benchmarks/dialogue_context.py --seed 42 --distance 100000
python -m unittest discover -s tests -p test_level_evidence.py -v
python -m unittest discover -s tests -p test_composition.py -v
python -m unittest discover -s tests -p test_discriminative.py -v
```

Per confrontare la lettura su WikiText-2, usare una cartella con
`train.txt`, `valid.txt` e `test.txt`. Il vocabolario è costruito
solo sul training. Per gli ID binari usare `train.bin`, `validation.bin`
e `test.bin` (interi a 32 bit senza segno, little-endian, fine
documento con ID 0).

```bash
PYTHONPATH=. python benchmarks/context_nll.py /percorso/wikitext-2
PYTHONPATH=. python benchmarks/context_nll.py /percorso/id --binary --train-size 500000
```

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
anche le direzioni complementari, le prospettive ortogonali e l'operatore
discriminativo contribuiscono alla previsione in un'unica normalizzazione.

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

Riprendere una coda conserva la sua codifica, le somme accumulate e lo stato
dell'operatore discriminativo. Per applicare il procedimento fin dalla prima
divisione si avvia una coda nuova. Il checkpoint completato (`v10`,
retrocompatibile `v4`–`v9`) conserva i parametri di inferenza necessari a
generare testo senza stato dell'ottimizzatore.

La [guida del modello](acan/MODEL.md) alimenta le schede Matematica e
Informatica dell’applicazione.

## Requisiti hardware e modalità di esecuzione consigliate

ACAN 14.1 è un motore algebrico **interamente su CPU** (algebra lineare densa e
sparsa OpenBLAS/NumPy/SciPy, senza dipendenza da PyTorch né framework autodiff):
**una GPU non accelera il motore unificato**; le prestazioni e la capacità del
modello dipendono da **core CPU** (con istruzioni AVX2/AVX-512) e **RAM
disponibile**. Il worker adatta automaticamente thread BLAS
(`OPENBLAS_NUM_THREADS`, fino a 8 thread per processo in base alla quota cgroup
CPU o a `ACAN_LM_THREADS`) e capacità concettuale al budget di memoria
(`ACAN_LM_MEMORY`).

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
6. **Generativo**: addestra su CPU multi-core il modello unificato ACAN 14.1
   (`tabular-next`) su code di corpus testuali con warmup incrementale della
   scala, banca multi-concetto ortogonale scoperta dalla CP (`ConceptBank`),
   associazioni relazionali congelate, crescita morfogenetica multi-strato
   adattiva alla RAM, operatore discriminativo SwiGLU Concept-FiLM con tracce
   salienti congelate, telemetria e aggiornamento live di grafo, slot
   multi-concetto e domande/risposte, checkpoint atomici `.safetensors` (`v10`,
   retrocompatibile `v4`–`v9`), pausa/ripresa continua con conservazione della
   curva NLL e generazione tramite cursore causale in memoria costante.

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

- `acan/core/`: motore concettuale unificato (`concepts.py`, `discriminative.py`, `perspectives.py`, `innovation.py`, `scan.py`) e moduli di supporto della suite tabulare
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
