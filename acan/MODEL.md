# ACAN 12 · Unificazione Tabellare-Generativa Multi-Vista

Versione **12.2.0**.

> Il modello generativo per i nuovi progetti è il **tabellare multi-vista unificato** (`architecture='tabular-next'`): ogni posizione di un testo di lunghezza qualsiasi diventa una riga tabellare le cui ultime $\ell$ colonne sono il vettore semantico ortonormale in $L^2(\pi)$ del prossimo token, predetto da più punti di vista causali (locale, scale intermedie, prefisso intero ed episodico) combinati da un Meta-Modello pesato per certezza. I checkpoint precedenti (`concepts`) restano interamente leggibili e generabili.

## Matematica

ACAN 12 formula l'apprendimento non supervisionato, predittivo e generativo — tanto su tabelle relazionali eterogenee quanto su sequenze simboliche di lunghezza arbitraria — all'interno di un'unica teoria probabilistica e geometrica fondata sulle **statistiche sufficienti additive di miscele esponenziali fattorizzate** e sul **gradiente naturale d'informazione di Fisher**.

---

### 1 · Formulazione probabilistica unificata: tabelle relazionali e sequenze simboliche

Sia $\mathcal{X} = \mathcal{X}_1 \times \dots \times \mathcal{X}_m$ uno spazio di osservazione composto da $m$ attributi eterogenei:
- per ogni coordinata continua $j \in \mathcal{J}_{\mathrm{num}}$, $\mathcal{X}_j = \mathbb{R}$;
- per ogni coordinata discreta o simbolica $j \in \mathcal{J}_{\mathrm{cat}}$, $\mathcal{X}_j = \{1, \dots, V_j\}$ è un alfabeto finito di cardinalità $V_j$.

Ogni osservazione $r \in \{1, \dots, n\}$ è una coppia $(x_r, \Omega_r)$, dove $\Omega_r \subseteq \{1, \dots, m\}$ indica il sottoinsieme delle coordinate effettivamente osservate e $x_{r,\Omega_r} = (x_{rj})_{j \in \Omega_r}$ i rispettivi valori misurati, assumendo che il meccanismo di omissione sia non informativo condizionatamente alle variabili osservate (ipotesi di mancanza a caso, MAR).

Questa singola struttura matematica comprende come casi particolari entrambi i domini operativi del modello:

1. **Dominio tabulare relazionale:** ogni riga costituisce un'osservazione $(x_r, \Omega_r)$. Durante l'apprendimento la distribuzione congiunta $p(x_r)$ modella simultaneamente attributi esplicativi e attributi bersaglio; in fase di interrogazione qualunque sottoinsieme $\Omega \subset \{1, \dots, m\}$ può essere fornito come evidenza nota per dedurre la distribuzione condizionata esatta $p(x_{\bar{\Omega}} \mid x_\Omega)$ sulle coordinate incognite $\bar{\Omega} = \{1, \dots, m\} \setminus \Omega$.
2. **Dominio sequenziale e linguistico:** un documento di simboli $(w_1, w_2, \dots, w_T) \in \{1, \dots, V\}^T$, preceduto e seguito dal delimitatore strutturale di fine documento $\langle\mathrm{eos}\rangle$, definisce per fattorizzazione causale esatta una successione di osservazioni condizionate:
   $$p(w_1, \dots, w_T \mid w_0 = \langle\mathrm{eos}\rangle) = \prod_{t=1}^{T} p(w_t \mid w_0, w_1, \dots, w_{t-1})$$
   Alla posizione $t$, il prefisso osservato $(w_0, \dots, w_{t-1})$ svolge il ruolo dell'evidenza nota $x_\Omega$, mentre il simbolo futuro $w_t \in \{1, \dots, V\}$ costituisce l'unica coordinata incognita da prevedere. Una tabella codificata in forma seriale $[a_1, \dots, a_{m-1}, y, \langle\mathrm{eos}\rangle]$ diventa così un documento finito su cui il predittore causale valuta direttamente $p(y \mid a_1, \dots, a_{m-1})$.

---

### 2 · Algebra delle statistiche sufficienti, geometria dei concetti ed embedding dei token

#### 2.1 · Famiglia esponenziale fattorizzata e statistiche sufficienti additive

Un livello concettuale è una miscela finita di $K$ componenti latenti (detti **concetti**) indicizzati da $k \in \{1, \dots, K\}$, con pesi a priori $\pi_k > 0$ tali che $\sum_{k=1}^K \pi_k = 1$. Condizionatamente al concetto $k$, le coordinate osservate sono indipendenti:
$$p(x_{r,\Omega_r} \mid z_r = k) = \prod_{j \in \Omega_r \cap \mathcal{J}_{\mathrm{num}}} \mathcal{N}\!\left(x_{rj} \;\middle|\; \mu_{kj},\, \sigma_{kj}^2\right) \prod_{j \in \Omega_r \cap \mathcal{J}_{\mathrm{cat}}} \mathrm{Cat}\!\left(x_{rj} \;\middle|\; \theta_{kj}\right)$$
dove $\mu_{kj} \in \mathbb{R}$ e $\sigma_{kj}^2 > 0$ sono il centro e la varianza della coordinata continua $j$ nel concetto $k$, mentre $\theta_{kj} = (\theta_{kjv})_{v=1}^{V_j}$ sul simplesso $\Delta^{V_j - 1}$ è la distribuzione categoriale della coordinata discreta $j$.

Assegnata a ogni osservazione $r$ con peso campionario $w_r > 0$ una distribuzione di responsabilità $T_{rk} \ge 0$ ($\sum_{k=1}^K T_{rk} = 1$), l'intera informazione necessaria a stimare il concetto $k$ su un insieme o sotto-insieme di dati $B$ è racchiusa nella quadrupla di **statistiche sufficienti estensive**:
$$C_k(B) = \sum_{r \in B} w_r\,T_{rk}, \qquad U_{kj}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,x_{rj}, \qquad Q_{kj}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,x_{rj}^2$$
$$N_{kjv}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,\mathbb{I}[x_{rj} = v]$$
accompagnate dalla massa effettivamente osservata per ciascuna colonna $C_{kj}^{\mathrm{obs}}(B) = \sum_{r \in B:\, j \in \Omega_r} w_r\,T_{rk}$.

Per qualunque coppia di blocchi disgiunti $B_1 \cap B_2 = \emptyset$, l'operatore di aggregazione è un omomorfismo esatto di monoidi commutativi:
$$\Sigma_k(B_1 \cup B_2) = \Sigma_k(B_1) + \Sigma_k(B_2), \qquad \Sigma_k = \big(C_k,\, C_k^{\mathrm{obs}},\, U_k,\, Q_k,\, N_k\big)$$
Questa proprietà algebrica rende la stima invariante rispetto alla decomposizione dei dati in blocchi di memoria, flussi incrementali o prefissi causali di un documento.

Per impedire degenerazioni singolari ($\sigma_{kj}^2 \to 0$) o probabilità nulle su simboli rari, i parametri canonici vengono ricavati dalle statistiche sufficienti mediante regolarizzazione coniugata empirica verso la dispersione globale $\sigma_{0,j}^2$ del livello radice (con intensità $\kappa > 0$) e lisciamento simmetrico di Dirichlet $\alpha_0 > 0$:
$$\mu_{kj} = \frac{U_{kj}}{C_{kj}^{\mathrm{obs}} + \varepsilon}, \qquad \sigma_{kj}^2 = \frac{\max\!\big(0,\; Q_{kj} - C_{kj}^{\mathrm{obs}}\,\mu_{kj}^2\big) + \kappa\,\sigma_{0,j}^2}{C_{kj}^{\mathrm{obs}} + \kappa}, \qquad \theta_{kjv} = \frac{N_{kjv} + \alpha_0}{C_{kj}^{\mathrm{obs}} + \alpha_0\,V_j}$$

#### 2.2 · Spazio di immersione dei simboli come concetti gaussiani e fattorizzazione gerarchica

Nel modulo linguistico e sequenziale, ogni simbolo del vocabolario $v \in \{1, \dots, V\}$ non è rappresentato da un vettore arbitrario separato dal classificatore finale, bensì è esso stesso un **concetto gaussiano isotropo** nello spazio degli stati $\mathbb{R}^D$, caratterizzato da:
- centro semantico-sintattico $e_v \in \mathbb{R}^D$;
- parametro logaritmico di massa a priori $\ell_v \in \mathbb{R}$, con $\pi_v = \frac{\exp(\ell_v)}{\sum_{u=1}^V \exp(\ell_u)}$ inizializzato dalla distribuzione empirica delle frequenze del corpus;
- scala metrica globale apprendibile $\tau = \exp(\alpha) > 0$.

Dato lo stato contestuale normalizzato $h_t \in \mathbb{R}^D$ prodotto dalla rete alla posizione $t$, la distribuzione predittiva sul simbolo successivo coincide esattamente con la probabilità a posteriori di appartenenza dello stato $h_t$ ai concetti del vocabolario:
$$\log p(w_{t+1} = v \mid h_t) = \ell_v - \frac{\tau^2}{2}\,\|h_t - e_v\|_2^2 - \log Z(h_t) = \underbrace{\left(\ell_v - \frac{\tau^2}{2}\,\|e_v\|_2^2\right)}_{b_v} + \tau^2\,\langle h_t,\, e_v\rangle - \frac{\tau^2}{2}\,\|h_t\|_2^2 - \log Z(h_t)$$
Poiché il termine $-\frac{\tau^2}{2}\|h_t\|_2^2$ è indipendente da $v$, esso si semplifica con la costante di normalizzazione $\log Z(h_t)$, unificando in un'unica identità geometrica l'immersione d'ingresso $e_v$ e la verosimiglianza generativa d'uscita.

Quando il vocabolario $V$ è ampio (ad esempio $V = 32.000$), la valutazione diretta dei $V$ concetti richiederebbe $\mathcal{O}(V D)$ operazioni per posizione. A partire dai profili di informazione mutua puntuale positiva sulle co-occorrenze contestuali destre e sinistre, ACAN 12 ricava le coordinate distributive iniziali dei simboli e li raggruppa mediante iterazioni chiuse di Fisher-EM in **concetti lessicali semantici** (eventualmente suddivisi per fascia di frequenza quando superano la capienza massima per blocco), formando $G$ gruppi $\mathcal{G}_1, \dots, \mathcal{G}_G$ semanticamente omogenei. Ogni gruppo possiede una massa aggregata $\bar{\ell}_g = \log \sum_{v \in \mathcal{G}_g} \exp(\ell_v)$ e un baricentro ponderato:
$$\bar{e}_g = \sum_{v \in \mathcal{G}_g} \frac{\exp(\ell_v)}{\exp(\bar{\ell}_g)}\,e_v \in \mathbb{R}^D$$
La probabilità del simbolo successivo si fattorizza in modo esatto in due scelte di complessità $\mathcal{O}(\sqrt{V}\,D)$ ciascuna — prima il concetto lessicale $g(v)$, poi il simbolo specifico all'interno del solo gruppo osservato:
$$\log p(v \mid h_t) = \log p\big(g(v) \mid h_t\big) + \log p\big(v \;\big|\; g(v),\, h_t\big)$$
riducendo il costo computazionale e di memoria da $\mathcal{O}(V D)$ a $\mathcal{O}(2\sqrt{V}\,D)$ senza alcuna approssimazione campionaria e conservando una distribuzione normalizzata esatta sull'intero vocabolario.

---

### 3 · Appartenenza a posteriori, gerarchia di astrazioni e sotto-concetti e memoria causale

#### 3.1 · Operatore di appartenenza bayesiana ed espansione quadratica

Dato un vettore continuo $q \in \mathbb{R}^d$ (una riga tabulare proiettata o un'interrogazione nello spazio di un gruppo concettuale) e una famiglia di $K$ concetti gaussiani diagonali $\{(\pi_k, g_k, s_k)\}_{k=1}^K$ con $s_k = \exp(\eta_k) \in \mathbb{R}_+^d$, il logaritmo non normalizzato della responsabilità a posteriori vale:
$$\Phi_k(q) = \log \pi_k - \sum_{m=1}^d \eta_{km} - \frac{1}{2}\sum_{m=1}^d \frac{(q_m - g_{km})^2}{s_{km}^2}, \qquad T_k(q) = \frac{\exp\!\big(\Phi_k(q) - \max_j \Phi_j(q)\big)}{\sum_{j=1}^K \exp\!\big(\Phi_j(q) - \max_{j'} \Phi_{j'}(q)\big)}$$
Sviluppando il quadrato con le precisioni $\lambda_{km} = s_{km}^{-2} = \exp(-2\eta_{km})$:
$$\sum_{m=1}^d \frac{(q_m - g_{km})^2}{s_{km}^2} = \langle q \odot q,\, \lambda_k\rangle - 2\,\langle q,\, g_k \odot \lambda_k\rangle + \langle g_k \odot g_k,\, \lambda_k\rangle$$
il calcolo simultaneo su tutte le posizioni di una sequenza si riduce a prodotti matriciali densi tra matrici $(T \times d)$ e $(d \times K)$, evitando la materializzazione di tensori tridimensionali intermedi $(T \times K \times d)$.

#### 3.2 · Codifica contestuale multi-scala pesata per salienza e gerarchia residua

Nel dominio linguistico, l'architettura unificata (`acan/lm/unified_concept_lm.py`) elimina sia l'attenzione QKV parallela sia le gare globali di raddoppio: ogni posizione $t$ di un documento $(w_0 = \langle\mathrm{eos}\rangle, w_1, \dots, w_T)$ viene codificata in tempo lineare $\mathcal{O}(T \cdot D_x)$ come una **riga tabulare continua multi-scala** $x_t \in \mathbb{R}^{D_x}$, con $D_x = (W + M)\,d_e$. Né $W$ né $M$ sono iperparametri fissati dal progettista: l'encoder parte dal contesto immediato minimo ($W = 1$, nessun lag passato; $M = 0$, nessuna traccia EMA) e la **morfogenesi ricettiva** descritta qui sotto aggiunge lag e scale solo quando la previsione fuori campione migliora di oltre un errore standard, adattandone la persistenza e potando i canali ridondanti. La selezione avviene però **entro l'envelope ingegneristico** di §3.4 (al massimo 8 canali, lag fino a 5, $d_e \le 32$): l'envelope limita la capacità della macchina, non il valore scelto dai dati.

1. **Colonne sintattiche a lag esatto ($W$ ritardi scoperti):** concatenazione degli embedding distribuzionali dei simboli agli offset $\mathcal{D} = \{\delta_1 = 0 < \delta_2 < \dots\}$, inizialmente $\mathcal{D} = \{0\}$; ogni nuovo offset $\delta$ (fino a $5$, entro la lunghezza mediana dei documenti) viene accettato solo se migliora la NLL appaiata di validazione di oltre un errore standard rispetto alla permutazione del canale. Già dal livello $\ell = 0$ i concetti distinguono l'ordine sintattico esatto dei token recenti pur generalizzando in spazio continuo.
2. **Colonne ricorrenti multi-scala pesate per salienza informativa (EMA causali, $M$ scale scoperte):** $M$ tracce esponenziali parallele con persistenze $\Lambda = (\lambda_1, \dots, \lambda_M)$ proposte dai dati (e-folding stimato dalla correlazione empirica a lag crescenti e dai gap nello spettro delle persistenze già presenti) e modulate dal peso di salienza lessicale $g(v) \in [0{,}05,\, 1]$ (basso su punteggiatura, a-capo e marcatori strutturali, alto sui termini portatori di contenuto):
   $$s_t^{(m)} = \big(1 - \alpha_{m,t}\big)\,s_{t-1}^{(m)} + \alpha_{m,t}\,e_{w_t}, \qquad \alpha_{m,t} = (1 - \lambda_m)\Big((1 - \lambda_m) + \lambda_m\,g(w_t)\Big), \qquad s_{-1}^{(m)} = 0$$
   Il peso dipende dalla persistenza (le scale lunghe seguono la salienza, quelle corte restano vicine alla media non pesata), senza la soglia arbitraria $\lambda \ge 0{,}7$ usata dai checkpoint precedenti; ciò impedisce ai delimitatori di turno e alla punteggiatura di sovrascrivere il contenuto semantico della domanda lungo la frase e il documento, mantenendo stato costante nella lunghezza $T$.

**Morfogenesi ricettiva (lag, scale e ridondanza).** Un candidato (offset $\delta$ o persistenza $\lambda$) viene valutato estendendo esattamente le statistiche sufficienti dei livelli (`ConceptLevel.insert_channel`) e misurando la NLL appaiata su validazione; viene accettato solo se batte il riferimento di oltre un errore standard e supera il controllo contro la permutazione del canale. Le persistenze già presenti vengono rifinite ($\lambda \mapsto 1 - e^{-\log h \pm 0{,}4}$) solo se il guadagno supera ancora un errore standard. Infine i canali con correlazione media $|\rho| \ge 0{,}92$ verso un canale più informativo, o con rapporto segnale/rumore sotto l'$8\%$ del massimo, vengono rimossi se la NLL non peggiora oltre $0{,}15$ errori standard: il numero di scale temporali, la loro persistenza e la loro ridondanza sono quindi una conclusione dell'apprendimento, non un'ipotesi iniziale.

La morfogenesi ricettiva è controllata dall'opzione di coda `concept_receptive_growth`, **attiva per impostazione predefinita**, ed è indipendente dalle crescite strutturali «concetti»/«strato»: una coda impostata solo su split e livelli residui scopre comunque lag e scale EMA. I progetti salvati prima di questa opzione la ereditano attiva, così il contesto temporale non resta congelato al solo token corrente. Sui modelli multi-livello già maturi ogni canale candidato viene rifittato con un piccolo passo di EM naturale su tutti i livelli prima del giudizio, non solo sui modelli a un livello.

3. **Standardizzazione alla radice e residualizzazione gerarchica:** la riga concatenata $x_t^{(0)} = (x_t - \mu_0) / \sigma_0$ entra nel livello $\ell = 0$. Ogni livello successivo $\ell \ge 1$ riceve esattamente lo **scarto standardizzato** non spiegato dal livello superiore, identico al dominio tabulare:
   $$x_t^{(\ell)} = \frac{x_t^{(\ell-1)} - \bar{\mu}_t^{(\ell-1)}}{\bar{\sigma}_t^{(\ell-1)}}, \qquad \bar{\mu}_t^{(\ell-1)} = \sum_{k} T_{tk}^{(\ell-1)}\,\mu_k^{(x)}, \qquad \bar{\sigma}_t^{(\ell-1)} = \sqrt{\sum_{k} T_{tk}^{(\ell-1)}\,v_k^{(x)} + \varepsilon}$$
4. **Statistiche sufficienti congiunte contesto + bersaglio e tabelle sparse a capacità fissa:** ogni concetto $k$ del livello $\ell$ conserva statistiche additive sia sul contesto $x_t^{(\ell)}$ sia sul token successivo $w_{t+1}$ (embedding continuo $y_t = e_{w_{t+1}}$, conteggi sui gruppi lessicali $N_{k,g}$ e, per $V \le 4.096$, conteggi esatti $N_{k,v}$, oppure per $V > 4.096$ i top-$B$ seguaci sparsi $S_{k,v}$ con $B = 1.024$ e conservazione esatta della massa residua), affiancati da concetti lessicali sparsi a capacità limitata sulle transizioni corte $w_{t-1} \to w_t$ e $(w_{t-2}, w_{t-1}) \to w_t$:
   $$\Sigma_k^{(\ell)} = \Big(C_k,\; U_k^{(x)},\; Q_k^{(x)},\; U_k^{(y)},\; Q_k^{(y)},\; N_{k,g},\; S_{k,v}\Big)$$
   In addestramento la responsabilità a posteriori $T_{tk}^{\mathrm{train}}$ è **pesata sul bersaglio** ($w_y > 0$, come in `ConceptModel`), separando contesti simili che predicono simboli diversi; in inferenza il simbolo futuro è incognito ($\bar{\Omega}$) e viene marginalizzato analiticamente con bilanciamento delle viste gaussiane, instradando solo su $x_t^{(\ell)}$.

#### 3.3 · Memoria episodica del documento: tabella esatta cue → seguace

La memoria temporale (EMA) riassume il passato e serve a instradare i concetti; non garantisce il ricordo esatto di un evento remoto. Per questo la memoria episodica è tenuta rigorosamente separata: per ogni documento si costruisce in modo incrementale una **tabella esatta** che associa ogni span locale di $1..3$ simboli (*cue*) ai simboli che lo hanno seguito in occorrenze precedenti e non sovrapposte. Alla posizione $t$, sia $\ell$ l'ordine del cue più lungo con almeno un'occorrenza precedente; se le occorrenze hanno conteggi $n_v$ per il simbolo $v$ e $N = \sum_v n_v$, la memoria propone $q_t(v) = n_v / N$ e la previsione è la mistura convessa
$$p(w_{t+1} = v \mid w_{0:t}) = \big(1 - \omega_\ell\big)\,p_{\mathrm{concetti}}(v \mid x_t) + \omega_\ell\,q_t(v), \qquad \omega_\ell = \omega\,\min\!\Big(1,\, \frac{\ell}{2}\Big)$$
dove $\omega \in [0,\,1]$ è selezionato sulla griglia finita di validazione (se nessun valore migliora la NLL, $\omega = 0$ e la memoria resta spenta). La tabella non usa EMA, non dipende dalla distanza temporale (lo stesso cue recupera lo stesso evento a 10 o a 10.000 token), non ha prodotti scalari appresi e costa $\mathcal{O}(T \cdot 3)$ per documento. In generazione i token autogenerati aggiornano lo stato multi-scala ma non vengono indicizzati (`remember=False`), evitando loop auto-rinforzanti. I checkpoint della versione 3 mantengono la vecchia cache coseno di stato solo per riprodurne esattamente le probabilità.
#### 3.4 · Envelope ingegneristico: ciò che la morfogenesi non decide

La morfogenesi decide **quali** lag, scale e concetti esistono, non **quanta** memoria o larghezza la macchina può sostenere. I limiti seguenti sono vincoli di risorsa introdotti nel codice (`acan/lm/unified_concept_lm.py`), non parametri appresi dalla distribuzione. Il contenuto (quali contesti, quali concetti, quali seguaci) è invece appreso; il limite è solo la capacità massima. La tabella dichiara anche i valori che il modello **non** ha scelto da sé:

| Limite | Valore attuale | Dove | Appreso? | Perché |
|---|---|---|---|---|
| Canali contestuali | 8 (oppure `concept_max_dim // embed_dim` se l'utente imposta un tetto di larghezza) | `_run_receptive_morphogenesis` | No: envelope | la riga contestuale è $D_x = (\text{canali}) \cdot d_e$; 8 canali × 16 = 128 colonne. Il run usa 5 canali = 80 |
| Lag massimo | $\min(5,\ \text{mediana dei documenti}-1)$ | `_run_receptive_morphogenesis` | No: envelope; i lag effettivi sono scelti | evita righe troppo lunghe; un lag oltre la mediana del documento non ha storia da leggere. Il run usa 0, 1, 2 |
| Larghezza base $d_e$ | 16 (fino a 1024 con `tabular_start_dim`) | `for_queue` | No: inizializzazione | è la larghezza dell'embedding dei token; il contesto cresce moltiplicando per i canali |
| Contesto massimo | 512 token | `tabular_context` | No: opzione di coda | limite di lettura del documento, non un parametro del modello |
| Memoria lessicale | 524.288 / 1.048.576 / 524.288 contesti su budget 1 GiB | `_ensure_lex_layers` | No: capacità; i contesti sono appresi | il run reale usa 57,7 MB, non 400 MB: il tetto è una capacità, non un obiettivo |
| Seguaci per contesto | 24 / 12 / 8 | `_ensure_lex_layers` | No: capacità | tabella sparsa; il resto della massa resta nel prior |
| Seguaci per concetto | 1024 | `ConceptLevel.sparse_cap` | No: capacità | per $V > 4096$; la massa residua è conservata esattamente |
| Cue episodici | 1..3 simboli | `EPISODIC_ORDERS` | No: ordine esatto; il contenuto è appreso | memoria episodica del documento, senza distanza temporale |
| Guadagno strutturale minimo | $3\cdot10^{-3}$ nat **e** 1 errore standard | `MIN_STRUCTURAL_GAIN` | No: soglia di decisione | ferma gli split da $\sim2\cdot10^{-3}$ che non generalizzano |
| Guadagno ricettivo minimo | $10^{-3}$ nat **e** 1 errore standard **e** controllo di permutazione a 1,5 errori standard | `_run_receptive_morphogenesis` | No: soglia di decisione | accetta un lag/EMA solo se batte il riferimento |
| Griglie di calibrazione | `cache_mix` 0,1..0,9; `lex_mix` 0..0,85; `inv_scale` 0..8; `group_kappa` 0,125..32; `level_mix` 0..1 | `unified_concept_lm.py` | No: griglie; il valore scelto è appreso | calibrazione discreta su validazione, non gradiente |

**Cosa è davvero appreso o selezionato dai dati:** gli offset dei lag, le persistenze EMA, i centri/varianze/masse dei concetti, la struttura dei livelli, il contenuto delle tabelle lessicali e dei cue episodici, e gli scalari di calibrazione (`cache_mix`, `lex_mix`, `kappa`, `inv_scale`, `level_mix`). I tetti sopra sono l'involucro entro cui questa selezione avviene.

**Perché non compare una EMA a 0,99.** `_propose_ema_candidates` calcola $h_{\max} = \min(200, 1{,}25\,p_{75})$ e propone solo i gap dello spettro delle persistenze esistenti. Con documenti brevi non c'è un gap sopra 0,968, quindi il candidato lungo non viene nemmeno proposto. Non è il tetto degli 8 canali: il run ha 5 canali su 8; il lag 4 è stato provato e rifiutato perché non migliorava la NLL appaiata.

**Perché 524.288/1.048.576/524.288.** Sono una frazione del budget dichiarato della coda (1 GiB), non un numero scelto dal modello. Il vecchio `NetText` da 4,89 usava 562 MB di memoria, ma comprendeva contesti di ordine superiore che qui non vengono reintrodotti. Il tetto attuale è una costante di sicurezza; può essere reso una frazione pura del budget (senza ceiling) se si vuole usare più memoria.

**Chi li ha messi.** Sono scelte di ingegneria del codice, fissate in questo PR o ereditate dall'architettura precedente (`sparse_cap = 1024`, `top_m` iniziale 16). Non discendono dal teorema di §4: la matematica descrive le distribuzioni e l'EM; l'informatica fissa l'envelope. La UI mostra i parametri `tabular_*`; i limiti interni restano diagnostic read-only.

#### 3.5 · Codifica tabellare multi-vista di sequenze di lunghezza arbitraria (`MultiViewTabularEncoder`)

Per ridurre in modo esatto la modellazione generativa a un problema tabellare senza perdere né la sintassi locale né le dipendenze a lungo raggio, `acan/lm/tabular_text.py` rappresenta qualunque sequenza $(w_0, w_1, \dots, w_{T-1})$ di lunghezza arbitraria $T \ge 2$ come una tabella di $T - 1$ righe (una per posizione $t \in \{0, \dots, T-2\}$):
$$R_t = \Big[\, X_t^{(1)} \;\Big|\; \dots \;\Big|\; X_t^{(M)} \;\Big|\; \underbrace{e_{w_{t+1}}}_{Y_t \in \mathbb{R}^\ell} \,\Big]$$
dove **le ultime $\ell$ colonne $Y_t = e_{w_{t+1}} \in \mathbb{R}^\ell$ sono il vettore semantico del prossimo token da predire**, costruito nello spazio delle corrispondenze canoniche pesate per divergenza di Kullback-Leibler in $L^2(\pi)$:
$$\sum_{v=0}^{V-1} \pi_v\,e_v = 0, \qquad \sum_{v=0}^{V-1} \pi_v\,e_v\,e_v^\top = I_\ell$$
Accorpare l'intero passato in un unico vettore medio cancella l'ordine sintattico e diluisce la varianza; guardare solo gli ultimi pochi token perde l'argomento del testo e i riferimenti remoti. Per questo i blocchi causali $X_t^{(m)}$ articolano ciò che precede $t$ attraverso **punti di vista complementari**, dal locale fino all'intero prefisso:

1. **Viste locali a ordine esatto ($h \in \{1, 2, 3\}$):** chiavi intere prive di collisione e vettori di ritardo $[x_{w_{t-h+1}}, \dots, x_{w_t}]$ con maschera esplicita di assenza MAR per $t < h - 1$.
2. **Viste temporali diadiche pesate per salienza ($h \in \{8, 64, 256, \dots\}$):** medie esponenziali causali pesate dalla salienza informativa $g(v) \in [0{,}05,\,1]$ ($g(\langle\mathrm{eos}\rangle) = 0$), calcolate in blocco tramite filtri IIR lineari in $\mathcal{O}(T d_x)$ e in generazione con stato ricorsivo $\mathcal{O}(1)$ per token:
   $$u_t^{(h)} = \frac{\sum_{i=0}^{t-1} (1 - \alpha_h)^{t-1-i}\,g(w_i)\,x_{w_i}}{\max\!\big(\sum_{i=0}^{t-1} (1 - \alpha_h)^{t-1-i}\,g(w_i),\; \varepsilon\big)}, \qquad \alpha_h = \frac{1}{h}$$
3. **Vista globale sull'intero prefisso ($h = \infty$, «fino a tutto»):** media cumulativa pesata per salienza sull'intero prefisso $w_{0:t-1}$ dall'inizio del documento, senza troncamenti di finestra e con stato costante $(S_t, W_t)$ per sequenze da $10$ a $10^7$ token:
   $$u_t^{(\infty)} = \frac{\sum_{i=0}^{t-1} g(w_i)\,x_{w_i}}{\max\!\big(\sum_{i=0}^{t-1} g(w_i),\; \varepsilon\big)}$$
4. **Vista episodica causale nel prefisso in $\mathbb{R}^\ell$:** media empirica regolarizzata $\hat{y}_t^{(\mathrm{ep})} \in \mathbb{R}^\ell$ dei vettori semantici $e_{w_i}$ che hanno seguito precedenti occorrenze dello stesso cue $(w_{t-1}, w_t)$ o di un termine saliente $w_t$ nel prefisso $w_{0:t}$, accompagnata dal supporto campionario $c_t^{(\mathrm{ep})} \ge 0$ ($0$ quando assente, ipotesi MAR). Anche la memoria episodica esatta diventa così un predittore semantico a $\ell$ colonne omogeneo a $Y_t$.

#### 3.6 · Teorema di ricostruzione in $L^2(\pi)$ e Meta-Modello («modello di modelli»)

In ciascuna vista $m \in \{1, \dots, M\}$, il modello concettuale tabulare su $[X^{(m)} \;\|\; Y]$ accumula **esclusivamente statistiche sufficienti estensive additive** $(C_{m,k}, U_{m,k}^{(x)}, Q_{m,k}^{(x)}, U_{m,k}^{(y)})$, dove $U_{m,k}^{(y)} = \sum_t T_{t,k}^{(m)}\,e_{w_{t+1}} \in \mathbb{R}^\ell$ somma le sole ultime $\ell$ colonne semantiche senza memorizzare istogrammi di cardinalità $V$.

Grazie all'ortonormalità canonica $E^\top \operatorname{diag}(\pi)\,E = I_\ell$ e $\sum_v \pi_v e_v = 0$, per qualunque distribuzione $P_{m,k}$ appartenente al sottospazio canonico $P_{m,k}(v) = \pi_v\big(1 + \langle \alpha_{m,k}, e_v\rangle\big)$ il momento atteso sulle ultime $\ell$ colonne coincide identicamente con i coefficienti di Fourier in $L^2(\pi)$:
$$\mu_{m,k}^{(y)} = \mathbb{E}_{v \sim P_{m,k}}[e_v] = \sum_{v=0}^{V-1} \pi_v\big(1 + \langle \alpha_{m,k}, e_v\rangle\big)e_v = \alpha_{m,k}$$
Con restringimento empirico di Bayes $\mu_{m,k}^{(y)} = U_{m,k}^{(y)} / (C_{m,k} + \kappa_m)$ e link positivo razionale/lineare inferiore $\phi_\varepsilon(1 + z) = \max(1 + z, \varepsilon)$, la distribuzione predittiva di ciascun concetto su tutti i $V$ token si ottiene in forma chiusa senza iterazioni numeriche né esplosioni esponenziali sui token rari:
$$P_{m,k}(v) = \frac{\pi_v\,\phi_\varepsilon\!\big(1 + \langle \mu_{m,k}^{(y)},\, e_v\rangle\big)}{Z_{m,k}}, \qquad Z_{m,k} = \sum_{u=0}^{V-1} \pi_u\,\phi_\varepsilon\!\big(1 + \langle \mu_{m,k}^{(y)},\, e_u\rangle\big)$$

Il **Meta-Modello («modello di modelli»)** (`acan/lm/tabular_lm.py`) fonde tutte le viste attive pesando ciascuna vista $m$ alla posizione $t$ sia per la sua affidabilità globale appresa $\alpha_m \ge 0$, sia per la **certezza campionaria effettiva** $\gamma_{t,m} = \frac{C_{t,m}}{C_{t,m} + \tau_m} \in [0, 1]$ del concetto attivato in quella posizione:
$$p(w_{t+1} = v \mid w_{0:t}) = \sum_{m=1}^{M} w_{t,m}\,P_m\!\big(v \;\big|\; X_t^{(m)}\big) + w_{t,0}\,\pi_v, \qquad w_{t,m} = \frac{\alpha_m\,\gamma_{t,m}}{\sum_{j=0}^{M} \alpha_j\,\gamma_{t,j}}$$
dove i parametri $(\alpha_0, \dots, \alpha_M)$ sono stimati tramite Expectation-Maximization esatto su transizioni fuori campione. Quando un contesto locale raro o un cue episodico non è osservato ($C_{t,m} = 0 \implies \gamma_{t,m} = 0$), la vista si spegne analiticamente in quella posizione lasciando il peso alle scale intermedie e globali; quando invece un pattern locale o un riferimento episodico nel documento ha supporto elevato, esso prende il controllo senza diluire le altre posizioni.

**Dinamicità strutturale:** né il numero di scale attive né il numero di concetti sono congelati all'avvio. Gli ordini locali ($h = 2, 3$) e gli orizzonti temporali ($h = 8, 64, 256, \infty$) si attivano autonomamente in funzione del supporto empirico e della distribuzione di lunghezza dei documenti; a ogni passo di streaming le statistiche sufficienti si sommano in modo esatto ($\Sigma_k \leftarrow \Sigma_k + \widehat{\Sigma}_k$, senza dimenticanza esponenziale), fondendo i concetti ridondanti e suddividendo i concetti ad alta massa e alta varianza residua.

#### 3.7 · Parametri operativi ed esportazione (`architecture='tabular-next'`)

| Parametro | Default | Significato nel modello multi-vista |
|---|---|---|
| `tabular_context` | 1.048.576 | ampiezza massima di un singolo documento tra delimitatori $\langle\mathrm{eos}\rangle$; la vista $h=\infty$ legge l'intero prefisso in $\mathcal{O}(1)$ |
| `tabular_start_dim` | 32 | soglia inferiore per il rango semantico $\ell$ delle ultime colonne target (in automatico scala fino a $\ell = 192$ su vocabolari da $32.000$ token) |
| `tabular_max_concepts` | 4.096 | scala di capacità per la promozione, fusione e suddivisione dinamica dei concetti nelle singole viste |
| `tabular_max_tokens` | 0 | limite opzionale di token totali da leggere (`0` = intero corpus percorso passo dopo passo) |
| `tabular_step_rows` | 200.000 | dimensione di ciascun passo di streaming additivo (suddiviso in sotto-blocchi con telemetria live) |
| `tabular_decode_temperature` | 1,0 | temperatura di decodifica in generazione |

I checkpoint vengono salvati in formato sicuro `safetensors` (`tabular_multiview.*`), supportano esportazione e re-importazione completa dell'archivio di progetto e generano pacchetti autonomi eseguibili con NumPy, SciPy e Pandas senza classi Transformer esterne. L'architettura precedente `concepts` (`UnifiedConceptLM`) resta integralmente supportata per la lettura e la generazione dai checkpoint esistenti.




---

### 4 · Teorema di unificazione dell'apprendimento: gradiente naturale di Fisher ed EM

Sia $\eta = (\eta_1, \dots, \eta_K)$ la parametrizzazione canonica di una famiglia esponenziale regolare di miscela $p(x, z \mid \eta) = h(x)\exp\{\langle \eta_z, t(x)\rangle - A(\eta_z) + \log \pi_z\}$, e sia $S_k = \nabla A(\eta_k)$ la corrispondente parametrizzazione nei **momenti attesi** (statistiche sufficienti normalizzate per unità di osservazione: massa relativa $c_k = C_k / n$, primo momento $u_k = U_k / n$ e secondo momento $q_k = Q_k / n$).

Fissate al passo $t$ le responsabilità a posteriori $T_{rk}^{(t)} = p(z_r = k \mid x_r, \theta^{(t)})$ su un insieme (o mini-lotto) $B_t$ di massa totale $W(B_t) = \sum_{r \in B_t} w_r$, il funzionale inferiore variazionale di evidenza per osservazione è:
$$\mathcal{F}(S;\, \theta^{(t)}) = \frac{1}{W(B_t)} \sum_{r \in B_t} w_r \sum_{k=1}^K T_{rk}^{(t)} \log p(x_r, z_r = k \mid S) + \mathcal{H}(T^{(t)})$$

**Teorema (Equivalenza tra gradiente naturale sui dati completi ed EM online/esatto).** *Equipaggiando la varietà statistica con la metrica riemanniana d'informazione di Fisher sui dati completi $\mathcal{I}_c(S)$, il gradiente naturale $\widetilde{\nabla}_S \mathcal{F} = \mathcal{I}_c(S)^{-1}\,\nabla_S \mathcal{F}$ valutato in $S^{(t)}$ coincide identicamente con lo scarto lineare tra le statistiche sufficienti empiriche del lotto $\widehat{S}_k(B_t)$ e le statistiche correnti $S_k^{(t)}$:*
$$\widetilde{\nabla}_{S_k} \mathcal{F}\big(S^{(t)};\, \theta^{(t)}\big) = \widehat{S}_k(B_t) - S_k^{(t)}$$
*Pertanto il passo di ascesa lungo il gradiente naturale con passo $\rho_t \in (0, 1]$ assume la forma universale convessa:*
$$S_k^{(t+1)} = (1 - \rho_t)\,S_k^{(t)} + \rho_t\,\widehat{S}_k(B_t)$$

*Dimostrazione.* Nella parametrizzazione duale $(\eta_k, S_k)$ legata dalla trasformata di Legendre $S_k = \nabla A(\eta_k)$, lo jacobiano del cambio di coordinate è l'hessiano della funzione di partizione $\frac{\partial S_k}{\partial \eta_k} = \nabla^2 A(\eta_k)$, che per una famiglia esponenziale coincide con l'informazione di Fisher per singola osservazione completa. Pesando per la frazione a priori $c_k$, il gradiente euclideo rispetto a $\eta_k$ vale $\nabla_{\eta_k}\mathcal{F} = \widehat{S}_k(B_t) - S_k^{(t)}$; applicando l'inversa della metrica di Fisher e trasformando nella coordinata duale $S_k$ mediante la regola della catena $\delta S_k = \frac{\partial S_k}{\partial \eta_k}\,\delta\eta_k$, le matrici di curvatura $\nabla^2 A(\eta_k)$ si cancellano esattamente, restituendo $\widetilde{\nabla}_{S_k}\mathcal{F} = \widehat{S}_k(B_t) - S_k^{(t)}$. Per convessità del dominio dei momenti validi ($q_{kj} \ge u_{kj}^2 / c_k > 0$, $c_k > 0$, $\sum_k c_k = 1$), per ogni $\rho_t \in (0, 1]$ l'interpolazione convessa $S_k^{(t+1)}$ appartiene strettamente all'interno del dominio ammissibile senza bisogno di proiezioni vincolate. $\square$

Questa unica legge governa l'intero sistema:
- **Regime batch esatto ($\rho_t = 1$, apprendimento tabulare e lessicale):** sostituendo $\rho_t = 1$ si ottiene $S_k^{(t+1)} = \widehat{S}_k(X)$, ossia il passo di massimizzazione esatta di Expectation-Maximization su tabelle intere o suddivise in blocchi additivi e sulla formazione dei concetti lessicali, con aumento monotono garantito della log-verosimiglianza marginale $\mathcal{L}(\theta^{(t+1)}) \ge \mathcal{L}(\theta^{(t)})$.
- **Regime incrementale additivo a sotto-blocchi (`UnifiedConceptLM`):** ogni pezzo della coda viene percorso sequenzialmente in $M$ sotto-blocchi bilanciati ($0\% \to 100\%$), accumulando in modo additivo esatto le statistiche sufficienti estensive $\Sigma_k^{(\ell)} \leftarrow \Sigma_k^{(\ell)} + \widehat{\Sigma}_k^{(\ell)}(B_{t,m})$ tramite `natural_em_step` con riscalatura di massa storica, senza alcun ottimizzatore euclideo esterno. Dopo ciascun sotto-blocco i parametri di lisciamento gerarchico ($\kappa_\ell$, scala metrica $\tau_\ell$ e peso di livello $\eta_\ell$) vengono **selezionati sulla griglia finita di validazione** tramite `categorical_reading` (l'EM è la parte analitica; la calibrazione è una ricerca discreta, non un gradiente), producendo una discesa continua e verificabile della NLL lungo l'intero pezzo.

---

### 5 · Morfogenesi strutturale automatica: agglomerazione tabulare e raffinamento locale conservativo

ACAN 12 non richiede di fissare il numero di concetti né esegue gare globali a tornate tra copie intere della rete: in entrambi i domini la gerarchia concettuale emerge automaticamente dai dati tramite operatori locali che conservano le statistiche sufficienti accumulate.

1. **Riduzione gerarchica e convalida analitica leave-one-out (dominio tabulare):**
   - A partire da una sovra-partizione fine, ad ogni scala vengono fusi i concetti affini sommando direttamente le loro statistiche sufficienti ($\Sigma_{a \cup b} = \Sigma_a + \Sigma_b$) e rifinendo la partizione con $\rho = 1$.
   - Per scegliere la scala ottima senza addestramenti ripetuti, la verosimiglianza fuori campione della riga $r$ si valuta in tempo costante $\mathcal{O}(1)$ **sottraendo algebricamente** il contributo della riga stessa dalle statistiche sufficienti accumulate:
     $$\Sigma_k^{(-r)} = \Sigma_k - w_r\,T_{rk}\,\sigma(x_r)$$
     selezionando il livello che massimizza la densità predittiva incrociata.

2. **Morfogenesi locale conservativa senza gare globali (dominio linguistico unificato):**
   - **Selezione imparziale per eccesso di perdita:** ogni concetto $k$ misura sulla validazione la propria massa effettiva $M_k^{\mathrm{val}}$ e la propria perdita media $\bar{\mathcal{L}}_k$; la priorità di raffinamento pesa l'eccesso di errore rispetto al riferimento del modello $M_k^{\mathrm{val}} \cdot \max(\bar{\mathcal{L}}_k - 0{,}80\,\mathcal{L}_{\mathrm{ref}},\, 0{,}05)$, evitando distorsioni legate a $1/K_\ell$ fra livelli di ampiezza diversa.
   - **Split locale con conservazione esatta della storia multi-passo:** il concetto selezionato si divide in due figli lungo l'asse principale di varianza congiunta contesto+bersaglio. I baricentri figli si ancorano al baricentro storico del padre ($\mu_a = \mu_p + (\mu_{a,\mathrm{loc}} - \bar{\mu}_{\mathrm{loc}})$) e l'intera storia multi-passo dei conteggi categoriali $N_{p,g}$ e dei seguaci sparsi $S_{p,v}$ viene ripartita con restringimento empirico di Bayes ($\hat{r}_0 = \frac{n_0 + \tau f_0}{n_0 + n_1 + \tau}$, $\hat{r}_1 = 1 - \hat{r}_0$), preservando il $100\%$ della massa accumulata nei passi precedenti ($N_{0,g} + N_{1,g} = N_{p,g}$). Lo split è trattenuto solo se la log-verosimiglianza appaiata fuori campione migliora di oltre un errore standard ($\bar{\Delta} > s_\Delta / \sqrt{N_{\mathrm{val}} - 1}$) **e di almeno $3 \cdot 10^{-3}$ nat**, perché la sola regola 1-SE accetta guadagni di $\sim 10^{-4}$–$10^{-3}$ nat che non generalizzano.
   - **Stabilità dei riferimenti residui e merge di ridondanza:** una volta che i livelli profondi $\ell + 1$ hanno accumulato massa multi-passo, i livelli antenati $\ell$ mantengono fisso il proprio sistema di coordinate residue $(x - \bar{\mu}) / \bar{\sigma}$, concentrando il raffinamento sulla frontiera attiva; i concetti inattivi o ridondanti ($\cos \ge 0{,}92$, $\mathrm{JS} \le 0{,}05$) vengono fusi sommando esattamente $\Sigma_a + \Sigma_b$.
   - **Profondità residua con arresto per saturazione:** un nuovo livello $\ell + 1$ viene aggiunto sui residui standardizzati solo finché il livello più profondo contribuisce effettivamente alla predizione ($\eta_L > 0{,}05$) e il nuovo livello migliora la NLL fuori campione di oltre un errore standard **e di almeno $3 \cdot 10^{-3}$ nat**, arrestandosi automaticamente quando i residui sono ormai rumore non informativo.

---

### 6 · Predizione

#### 6.1 · Completamento universale su dati tabulari e bilanciamento dell'attributo bersaglio

Dato un vettore parzialmente osservato $x_\Omega$, la probabilità a posteriori di ciascun concetto $k$ si ottiene per **marginalizzazione analitica immediata** delle coordinate non osservate $\bar{\Omega}$ (il cui integrale su ciascun fattore indipendente vale esattamente $1$):
$$p(z = k \mid x_\Omega) = \frac{\pi_k \prod_{j \in \Omega} p_j(x_j \mid z = k)}{\sum_{k'=1}^K \pi_{k'} \prod_{j \in \Omega} p_j(x_j \mid z = k')}$$
Da questa responsabilità condizionata discende la distribuzione predittiva completa di qualsiasi attributo incognito $u \notin \Omega$:
- **per un attributo continuo $u \in \mathcal{J}_{\mathrm{num}}$**, la densità predittiva è la mistura gaussiana $\sum_k p(z=k \mid x_\Omega)\,\mathcal{N}(x_u \mid \mu_{ku}, \sigma_{ku}^2)$, con valore atteso ottimo in norma quadratica $\hat{x}_u = \sum_{k=1}^K p(z=k \mid x_\Omega)\,\mu_{ku}$ e varianza predittiva totale (aleatoria più epistemica) $\mathrm{Var}(x_u \mid x_\Omega) = \sum_k p(z=k \mid x_\Omega)\big(\sigma_{ku}^2 + (\mu_{ku} - \hat{x}_u)^2\big)$;
- **per un attributo categoriale $u \in \mathcal{J}_{\mathrm{cat}}$**, la distribuzione di classe è $p(x_u = v \mid x_\Omega) = \sum_{k=1}^K p(z=k \mid x_\Omega)\,\theta_{kuv}$ con decisione di Bayes $\hat{x}_u = \arg\max_v p(x_u = v \mid x_\Omega)$.

Quando uno specifico attributo $y$ svolge il ruolo di bersaglio supervisionato accanto a $m - 1$ attributi esplicativi, nella log-verosimiglianza congiunta ad esso viene attribuito peso $w_y = m - 1$ (pari alla somma di tutte le variabili esplicative), impedendo che molte colonne rumorose o ridondanti mettano in ombra la struttura discriminativa del bersaglio — sia nella formulazione tabulare diretta sia nella codifica sequenziale generativa.

#### 6.2 · Decodifica autoregressiva causale sul testo

In generazione testuale, il cursore incrementale `UnifiedCursor` mantiene esclusivamente gli ultimi embedding di ritardo agli offset $\mathcal{D}$ scoperti, i $M$ vettori EMA $s_t^{(m)} \in \mathbb{R}^{d_e}$ e la tabella dei cue episodici $(1..3 \text{ simboli}) \mapsto$ seguaci del documento corrente — con identità numerica esatta rispetto alla valutazione a blocchi. Ad ogni passo $t$, la distribuzione predittiva concatena tutti i livelli gerarchici tramite `categorical_reading` (dalla distribuzione unigramma fino al livello più profondo, fattorizzata in gruppi lessicali + lettura metrica intra-gruppo per $V > 4.096$) e la fonde con la memoria episodica tramite il peso $\omega_\ell$ del cue più specifico. I token autogenerati aggiornano lo stato multi-scala ma non entrano nella memoria episodica (`remember=False`), evitando loop auto-rinforzanti.

#### 6.3 · Misure d'informazione, leggi di scala e limiti strutturali

La qualità predittiva su un insieme di verifica disgiunto di $N_{\mathrm{test}}$ posizioni è misurata dalla **log-verosimiglianza negativa media (NLL)** in nat per simbolo e dalla corrispondente **perplessità**:
$$\mathrm{NLL} = -\frac{1}{N_{\mathrm{test}}} \sum_{t=1}^{N_{\mathrm{test}}} \log p(w_t \mid w_{<t}), \qquad \mathrm{PPL} = \exp(\mathrm{NLL})$$
dove $\mathrm{PPL}$ indica il fattore di ramificazione effettivo medio fra cui il modello rimane incerto ad ogni passo (con valore iniziale $\mathrm{NLL}_0 \approx \log V$, pari a $10{,}37$ nat per $V = 32.000$).

Lungo l'addestramento su grandi corpus testuali, la discesa dell'errore segue due regimi distinti:
1. **Fase iniziale rapida:** nei primi milioni di token la rete assorbe la distribuzione marginale delle frequenze e le regolarità sintattiche corte, abbattendo la NLL di oltre $4{,}5$ nat (la perplessità scende di due ordini di grandezza, da $32.000$ a circa $250$).
2. **Regime asintotico a legge di potenza:** una volta apprese le statistiche locali frequenti, l'affinamento delle dipendenze semantiche rare e a lungo raggio obbedisce alla legge di scala universale dei modelli di linguaggio:
   $$\mathrm{NLL}(N) \approx \mathrm{NLL}_\infty + A\,N^{-\alpha} \qquad (\alpha > 0)$$
   per cui riduzioni successive uguali in nat corrispondono a riduzioni moltiplicative costanti della perplessità ma richiedono volumi crescenti di testo; su un asse verticale lineare che include il punto iniziale $\log V \approx 10{,}37$, tale curva convessa appare visivamente compressa pur continuando a ridurre la perplessità passo dopo passo.

Infine, quando il numero di esempi disponibili $n$ è piccolo rispetto a un elevato numero di coordinate continue $m$ ($n \ll 8\,m$), la stima gaussiana continua diretta conserva l'ordinamento metrico esatto sull'asse reale e presenta efficienza campionaria superiore rispetto alla discretizzazione simbolica in intervalli quantilici, la quale trasforma ogni coordinata continua in simboli categoriali privi di continuità metrica tra intervalli adiacenti.

---

## Informatica

ACAN 12 realizza la teoria matematica precedente in un'architettura software modulare progettata per operare in modo affidabile sia su normali processori multicore (CPU) sia su acceleratori vettoriali (GPU), garantendo riprendibilità transazionale, memoria controllata e inferenza autonoma leggera.

---

### 1 · Architettura distribuita del sistema e rappresentazione dei dati

Il sistema è articolato in due processi disaccoppiati che comunicano tramite protocollo HTTP autenticato:
- **Ambiente analitico interattivo:** gestisce le sessioni utente indipendenti per ciascuna scheda del browser nelle viste dedicate a caricamento e pulizia dei dati, addestramento del grafo concettuale tabulare, analisi diagnostica, previsione interattiva, gestione delle code linguistiche e consultazione dei riferimenti matematici e architetturali. Supporta tabelle fino a un milione di righe mantenendo lo stato isolato per sessione.
- **Servizio persistente di calcolo generativo:** processo autonomo in background che governa l'ingestione a blocchi dei corpus, la preparazione deterministica dei vocabolari, l'esecuzione sequenziale delle code di addestramento, la rotazione transazionale dei salvataggi su disco (registro relazionale con journal write-ahead sincronizzato e archivi binari immutabili dei tensori) e l'esposizione di interfacce standardizzate di completamento e conversazione in streaming (Server-Sent Events), protette da chiavi di spazio di lavoro a 256 bit.

#### Codifica dei dati tabulari e dei flussi testuali

1. **Rappresentazione tabulare:** i formati strutturati (CSV, fogli elettronici, JSON, Parquet, ARFF) vengono tipizzati distinguendo colonne numeriche continue, colonne categoriali e identificatori ad alta cardinalità esclusi automaticamente come chiavi non predittive. Tutte le trasformazioni statistiche (centratura, normalizzazione di scala, dizionari categoriali, quantili) vengono calcolate **esclusivamente sulla partizione di addestramento** e applicate invariate a validazione e test. I valori assenti non vengono sostituiti con medie fittizie, ma rappresentati tramite maschere booleane esplicite che azzerano il loro peso nei prodotti matriciali delle statistiche sufficienti.
2. **Rappresentazione testuale e multimodale:** documenti di testo libero, archivi di dialogo strutturato, codice sorgente, libri elettronici e contenuti multimediali (immagini quantizzate su tavolozza percettiva ed estratti acustici spettrali racchiusi da marcatori dedicati) vengono convertiti in una sequenza di interi tramite un vocabolario sub-lessicale Byte-Pair Encoding (tipicamente $V = 32.000$ simboli) addestrato sul solo testo di training, con inserimento sistematico del delimitatore $\langle\mathrm{eos}\rangle$ ai confini di documento.
3. **Mescolamento deterministico per fasci documentali a taglia limitata:** nei corpus composti dalla concatenazione sequenziale di fonti eterogenee (ad esempio dialoghi, voci enciclopediche, codice e comandi di sistema), la lettura lineare causerebbe forti derive cicliche di dominio tra un passo e l'altro. Il flusso di addestramento viene perciò suddiviso ai confini di $\langle\mathrm{eos}\rangle$ in fasci documentali compresi fra $4.096$ e $16.384$ simboli (imponendo il taglio massimo di $16.384$ simboli anche all'interno di lunghe sequenze prive di delimitatori), permutati una sola volta tramite seme pseudocasuale fisso. In tal modo ogni singolo passo e ogni sotto-blocco sequenziale osservano la medesima miscela bilanciata di domini della validazione, pur conservando conteggi esatti e ripresa deterministica da qualunque passo salvato.

---

### 2 · Pipeline algoritmica per dati tabulari

L'addestramento di un modello concettuale tabulare procede attraverso quattro fasi interamente vettorizzate:

1. **Inizializzazione e scansione a blocchi:** i dati numerici e le codifiche binarie delle categorie vengono letti a blocchi di righe di dimensione prefissata. Le somme di massa, primo momento, secondo momento e frequenze categoriali vengono accumulate con complessità lineare nel numero di righe $n$ e di attributi $m$.
2. **Iterazione a punto fisso ($\rho = 1$):** ad ogni passo le responsabilità a posteriori $T \in \mathbb{R}^{n \times K}$ vengono valutate tramite l'espansione quadratica matriciale stabilizzata in log-spazio; la moltiplicazione matriciale $T^\top X$ e $T^\top (X \odot X)$ produce direttamente le nuove statistiche sufficienti $\widehat{S}_k$, da cui si aggiornano in forma chiusa masse, centri, varianze regolarizzate e probabilità categoriali fino a convergenza della log-verosimiglianza.
3. **Selezione gerarchica multi-scala:** partendo da una griglia fine di concetti, coppie di concetti affini vengono progressivamente unite sommando i rispettivi accumulatori sufficienti; a ciascuna scala la verosimiglianza incrociata leave-one-out viene calcolata algebricamente per sottrazione diretta dalle somme, individuando la risoluzione ottimale senza ricalcolare l'addestramento per singola riga.
4. **Calibrazione ed esportazione autonoma:** sulle attività di classificazione le soglie di decisione vengono calibrate sulla distribuzione predittiva fuori campione; l'intero grafo multi-scala di concetti (centri, varianze, tabelle categoriali e relazioni padre-figlio) viene serializzato in un documento autosufficiente pronto per l'inferenza istantanea.

---

### 3 · Addestramento su un testo

La coda generativa (`acan/lm/tabular_trainer.py`, `acan/lm/tabular_lm.py` per i nuovi progetti `tabular-next`; `acan/lm/concept_trainer.py`, `acan/lm/unified_concept_lm.py` per la lettura dei progetti `concepts` esistenti) opera su CPU mediante operazioni matriciali BLAS a blocchi senza PyTorch né differenziazione automatica:

1. **Partizione tripartita rigorosa del corpus:** prima dell'avvio il corpus viene diviso in flusso di addestramento (percorso sequenzialmente a passi), insieme di calibrazione strutturale (`tune`, per stimare i pesi del Meta-Modello senza mai contaminare i concetti base) e insieme di verifica indipendente (`judge`, per misurare `validation_nll` e perplessità fuori campione).
2. **Spazio semantico canonico in $L^2(\pi)$ e codifica tabellare multi-vista:** sul primo blocco `build_canonical_semantic_space` costruisce tramite matrice sparsa CSR e decomposizione ai valori singolari pesata per divergenza KL la base $\pi$-ortonormale $E_y \in \mathbb{R}^{V \times \ell}$ ($\sum_v \pi_v e_v = 0$, $E_y^\top \operatorname{diag}(\pi)\,E_y = I_\ell$) e le proiezioni contestuali $E_x \in \mathbb{R}^{V \times d_x}$. `MultiViewTabularEncoder` estrae in modo vettorizzato (senza cicli Python sui filtri temporali) le viste causali da $h = 1, 2, 3$ fino a $h = 8, 64, 256, \infty$ e il vettore episodico semantico nel prefisso.
3. **Accumulazione additiva a sotto-blocchi e morfogenesi dinamica:** ogni passo viene suddiviso in sotto-blocchi sequenziali con telemetria live (`network_trace`, velocità effettiva, ETA e NLL in corso). Le viste locali promuovono collision-free i contesti ricorrenti sommando esattamente $U_k^{(y)} \in \mathbb{R}^\ell$; le viste continue accumulano statistiche sufficienti estensive $\Sigma_k \leftarrow \Sigma_k + \widehat{\Sigma}_k$, attivano nuovi orizzonti in base alla lunghezza dei documenti, fondono i concetti ridondanti e suddividono i concetti ad alta massa e varianza residua. Il Meta-Modello ricalibra con EM i pesi certezza-dipendenti $(\alpha_0, \dots, \alpha_M)$.
4. **Salvataggio sicuro, ritenzione e sonde di dialogo:** i checkpoint vengono salvati atomicamente in formato `safetensors` (`model.pkl` + `state.json` + `manifest.json`), protetti da `retain_with_milestones` (`best.json` e milestone permanenti), accompagnati dal grafo multi-vista decodificato (`graph()`), dalle risposte di prova (`answers.jsonl`) e dal cammino causale interattivo token per token (`answer_paths.json`).

---

### 4 · Inferenza

In generazione interattiva, negli export autonomi e tramite API OpenAI-compatibile (`acan/lm/openai_api.py`), `_MultiViewCursor` avanza lo stato di tutte le viste in tempo costante $\mathcal{O}(1)$ per token (ultimi token locali, accumulatori numeratore/denominatore delle tracce EMA, somma cumulativa dell'intero prefisso $h=\infty$ e dizionario episodico del documento corrente, congelando l'auto-inserimento episodico con `remember=False` sulle parole autogenerate). A ciascun passo i soli momenti $\mu_{m,k}^{(y)} \in \mathbb{R}^\ell$ effettivamente attivi vengono moltiplicati in un unico prodotto matriciale denso `float32` con $E_y \in \mathbb{R}^{V \times \ell}$ (`< 1 ms` per token su $V = 32.000$), garantendo corrispondenza numerica esatta con la codifica tabellare a blocchi. Su valutazione `logp()` di target noti il modello calcola i prodotti scalari sulle sole colonne del simbolo osservato in $\mathcal{O}(K_{\mathrm{top}}\,\ell)$, superando i $10.000$ token/s su CPU senza materializzare matrici $(T \times V)$.

---

### 5 · Complessità computazionale e di memoria

Indicando con $n$ il numero di righe e $m$ il numero di colonne di una tabella, e per il modello sequenziale con $T$ la lunghezza del documento, $\ell$ il rango delle ultime colonne semantiche ($\ell \le 192$), $d_x$ la larghezza contestuale per vista, $M$ il numero di viste attive, $K_{\mathrm{cont}}$ i concetti delle viste continue e $N_b$ il numero di simboli in un blocco:

| Operazione | Dominio tabulare ($n$ righe, $m$ attributi) | Tabellare multi-vista unificato (`tabular-next`) | Attenzione densa quadratica standard |
|---|---|---|---|
| Apprendimento per blocco $N_b$ | $\mathcal{O}(n K m)$ (somme sufficienti esatte) | $\mathcal{O}\!\big(N_b(M d_x + K_{\mathrm{cont}}(d_x + \ell))\big) + \mathcal{O}(V \ell K_{\Delta})$ | $\mathcal{O}\!\big(N_b(L D_{\mathrm{llm}}^2 + L T D_{\mathrm{llm}} + V D_{\mathrm{llm}})\big)$ |
| Valutazione `logp` per simbolo | $\mathcal{O}(K m)$ | $\mathcal{O}(M K_{\mathrm{top}}\,\ell)$ (**indipendente da $V$ e da $T$**) | $\mathcal{O}(L D_{\mathrm{llm}}^2 + L T D_{\mathrm{llm}} + V D_{\mathrm{llm}})$ |
| Generazione distribuzione intera $V$ | $\mathcal{O}(K m)$ | $\mathcal{O}(M_{\mathrm{act}}\,V\,\ell)$ in singolo SGEMM (`< 1 ms` a $V=32\text{k}$) | $\mathcal{O}(L D_{\mathrm{llm}}^2 + L T D_{\mathrm{llm}} + V D_{\mathrm{llm}})$ |
| Stato per posizione lungo $T$ | $\mathcal{O}(K m)$ | $\mathcal{O}(M d_x)$ per le viste continue (**costante per $T = 10$ o $10^7$**) + cue del documento | $\mathcal{O}(L T D_{\mathrm{llm}})$ (crescente linearmente con $T$) |

---

### 6 · Caratterizzazione sperimentale della versione 12

#### 6.1 · Apprendimento tabulare continuo, graduale e generativo sequenziale

La tabella seguente riassume l'accuratezza predittiva fuori campione (media su partizioni indipendenti 80/20) ottenuta da ACAN 12 sui benchmark relazionali classici in tre regimi della medesima algebra: aggiornamento esatto $\rho = 1$, aggiornamento graduale $\rho = 0{,}5$ e codifica sequenziale simbolica letta dalla rete generativa a concetti con pesatura bilanciata del bersaglio ($w_y = m - 1$):

| Dataset | Osservazioni / attributi | Valutazione multi-split standard ($\rho = 1$) | Regime continuo esatto ($\rho = 1$) | Regime continuo graduale ($\rho = 0{,}5$) | Regime generativo sequenziale |
|---|---:|---:|---:|---:|---:|
| **Gioco sintetico** (interazione XOR + rumore) | 300 / 5 | — | **100,0%** | **100,0%** | **100,0%** (`NLL 0,000`) |
| **Iris** | 150 / 4 | **98,0%** (10 split) | **98,9%** | **98,9%** | **94,4%** |
| **Wine** | 178 / 13 | **97,8%** (10 split) | **96,3%** | **96,3%** | **95,4%** |
| **Vote** (attributi categoriali con omissioni) | 435 / 16 | **96,1%** (5 split) | **96,6%** | **96,9%** | **96,9%** |
| **Breast Cancer** | 569 / 30 | **94,7%** (2 split) | **95,6%** | **95,9%** | **96,2%** |
| **Sonar** (60 bande spettrali continue) | 208 / 60 | **90,5%** (5 split) | **90,5%** | **90,5%** | **59,5%** |
| **Vehicle** (18 descrittori geometrici continui) | 846 / 18 | **79,6%** (3 split) | **79,6%** | **77,8%** | **67,1%** |

I risultati confermano empiricamente tutte le proprietà della teoria unificata:
- nel dominio tabulare i regimi $\rho = 1$ e $\rho = 0{,}5$ convergono al medesimo equilibrio statistico;
- su tabelle categoriali, miste o con numero adeguato di esempi per attributo (*Gioco*, *Iris*, *Wine*, *Vote*, *Breast Cancer*), la rete generativa sequenziale eguaglia o supera il modello tabulare risolvendo interazioni non lineari pure (XOR al **100,0%** con incertezza residua nulla) e scartando le variabili di disturbo;
- in presenza di decine di variabili continue con poche centinaia di righe (*Sonar*: 60 coordinate continue per 166 esempi di training), la densità gaussiana continua diretta (**90,5%**) sfrutta appieno la metrica euclidea reale rispetto alla quantizzazione simbolica per ottili.

#### 6.2 · Caratterizzazione sperimentale del modello linguistico a concetti (`UnifiedConceptLM`)

Risultati riproducibili in NumPy puro (`python3 scripts/benchmark_unified_lm.py`) senza attenzione QKV classica:

| Benchmark | Unigram NLL (PPL) | Baseline / Init NLL (PPL) | Unified cresciuto NLL (PPL) | Struttura appresa | Utilizzo / Max cos medio |
|---|---:|---:|---:|---|---|
| **Multi-scala** (ordine + topic + entità, $V=24$) | 2,627 (13,8) | 1,596 (4,9) lag-1 · 2,071 (7,9) init | **0,572 (1,77)** | **`[12, 25]`** (2 livelli) | L0: 82,5% (0,447) · L1: 87,5% (0,477) |
| **Prosa italiana reale** (`acan/MODEL.md`, split 85/15, $V=512$) | 5,132 (169,3) | 5,073 (159,6) init ($K=8$) | **3,587 (36,13)** | **`[10, 20, 20]`** (3 livelli, 6 crescite) | L0: 94,2% (0,542) · L1: 89,5% (0,389) · L2: 76,7% (0,427) |

#### 6.3 · Verifica su WikiText-2 (vocabolario BPE $V = 32.000$) del Meta-Modello tabellare multi-vista (`tabular-next`)

Su WikiText-2 tokenizzato con vocabolario BPE reale da $V = 32.000$ simboli ($524.288$ token di addestramento, valutazione su $20.000$ token disgiunti mai visti, target costituito **esclusivamente** dalle ultime $\ell = 192$ colonne semantiche ortonormali in $L^2(\pi)$ senza istogrammi sul vocabolario):

| Configurazione | NLL fuori campione (nat/token) | Perplessità | Note |
|---|---:|---:|---|
| Uniforme a priori ($\log V$) | 10,3735 | 32.000 | prima della lettura del testo |
| Precedente prototipo `WindowFeatureEncoder` + distanza euclidea non pesata | 18,8308 | $> 10^8$ | collasso sulla media puntuale senza prior $\pi_v$ |
| Unigramma empirico ($\pi_v$) | 7,3661 | 1.581 | nessuna dipendenza dal contesto |
| Singola vista locale $h=1$ ($L^2(\pi)$, $\ell=192$) | 6,3253 | 559 | solo l'ultimo token |
| Singola vista media/globale $h=64$ o $h=\infty$ | 6,9509 | 1.044 | argomento senza sintassi locale |
| Singola vista episodica nel prefisso ($\hat{y}_t^{(\mathrm{ep})} \in \mathbb{R}^{192}$) | 6,8473 | 941 | attiva sul $35\%$ delle posizioni |
| **Meta-Modello multi-vista completo (7 viste certezza-pesate)** | **6,0763** | **435** | $> 10.000$ token/s in `logp` su CPU; tutte le scale contribuiscono con peso positivo |
