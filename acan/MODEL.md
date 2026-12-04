# ACAN 12 · Modello tabellare del testo

Versione **12.2.0**.

> Il modello del prodotto per i nuovi progetti è il **tabellare puro** (`architecture='tabular-next'`): una riga per posizione, predizione del vettore semantico del prossimo token e decodifica con gli embedding. Il modello a concetti descritto sotto resta per i progetti e i checkpoint esistenti.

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

#### 3.5 · Codifica tabellare di una sequenza variabile (prototipo)

Il dominio tabulare riceve righe di feature già pronte; il testo è una sequenza. `acan/lm/tabular_text.py` costruisce una **riga fissa** da una sequenza di lunghezza qualsiasi, così il `ConceptModel` tabulare può imparare $p(y \mid \text{riga})$ senza cambiare la sua algebra:

| Parte della riga | Cosa cattura | Come |
|---|---|---|
| conteggi di token e gruppi | contenuto globale | `bincount` o hash deterministico |
| conteggi di n-grammi **scelti** | ordine locale | vocabolario esplicito o hash |
| $S$ segmenti, in ordine | ordine strutturato | conteggi dei token scelti, media embedding, media stato locale, responsabilità dei concetti |
| medie globali | contenuto | embedding, stato locale, concetti |
| statistiche | forma del documento | lunghezza, unicità, entropia, quota di `eos` |

La lunghezza della riga è la stessa per 10 o 1.000.000 di token; cambia solo il contenuto dei conteggi e delle medie. Se si passa un modello `UnifiedConceptLM` a `TextFeatureEncoder.from_model`, i suoi embedding, gruppi, stato locale e concetti diventano l'estrattore: ogni segmento riceve lo stato locale e le responsabilità dei concetti, mentre la riga conserva anche le medie globali.

**La selezione delle feature è necessaria.** Con n-grammi espliciti `A B` / `B A` e un token globale `C`, il modello passa da **0,707** (soli conteggi di token) a **1,000**; l'ordine dei segmenti con i token di segmento scelti supera **0,85**. Dare invece tutti gli n-grammi hash in 256 colonne non basta: con 1.000 righe il `ConceptModel` non seleziona le feature rare e resta al livello dei soli conteggi. Per un corpus reale la selezione va fatta con il dominio, i top-$K$ del lessico o i contesti del modello; l'hash resta per le feature non selezionate.

**Limiti.** La riga è una compressione: conserva contenuto globale, ordine locale e ordine dei segmenti, non la posizione arbitraria di ogni token. Una $X$ = una riga: il tabulare impara da molte righe; con una sola coppia $(X,y)$ memorizza, non generalizza. Per una dipendenza su una posizione arbitraria dentro il milione di token serve un encoder sequenziale (attention/SSM/retrieval); per contenuto globale e ordine locale/strutturato questa codifica è la strada. La scansione di 1M token va fatta in streaming; le feature scelte determinano il tetto di ciò che il modello può imparare.

#### 3.6 · Modello tabulare puro per il prossimo token

`acan/lm/tabular_lm.py` realizza la sostituzione pura: per **ogni posizione** `WindowFeatureEncoder` costruisce la riga dal prefisso e il `ConceptModel` tabulare impara $p(\text{prossimo token} \mid \text{riga})$. Non c'è encoder locale, né EMA, né lessico/episodico, né `ConceptLevel`/morfogenesi: solo testo→tabella e learner tabulare. Il target da 32.000 token può essere fattorizzato in **gruppo + token** (`factorized=True`), così il learner resta lo stesso `ConceptModel` ma su due tabelle.

È il modello dei nuovi progetti. Il vecchio `concepts` resta leggibile e generabile dai checkpoint esistenti, ma non è più selezionabile nella GUI.

**Runtime.** Il modello del prodotto per i nuovi progetti è il **tabellare puro** (`architecture='tabular-next'`): il trainer usa `TabularNextTokenModel`, salva un checkpoint `model.pkl`+`state.json` e `generate` risponde dal modello puro. La GUI non offre più la scelta: i nuovi progetti partono dal tabellare puro. L’architettura `concepts` resta solo per leggere e generare dai checkpoint esistenti: `validate_options` rifiuta una nuova coda `concepts` senza `legacy=True`, che serve solo all’import/archivio e alle code già salvate.

#### 3.7 · Parametri del modello tabellare

| Parametro | Default | Intervallo | Cosa cambia |
|---|---|---|---|
| `tabular_context` | 1.048.576 | potenza di 2, 8…1.048.576 | ampiezza temporale usata per definire i segmenti; non è un taglio rigido del prefisso |
| `tabular_start_dim` | 32 | 0 (automatico) o 4…4.096 | coordinate dell'embedding e del target semantico |
| `tabular_feature_segments` | 32 | 2…4.096 | numero di fasce temporali; la riga usa la fascia corrente e i conteggi globali del prefisso |
| `tabular_max_concepts` | 4.096 | 2…1.048.576 | celle del `ConceptModel` per posizione |
| `tabular_max_tokens` | 0 | 0…1.000.000.000 | token usati in totale; 0 = tutti, letti a passi |
| `tabular_step_rows` | 200.000 | 1…50.000.000 | token per passo; ogni passo usa tutte le sue righe, senza campionamento |
| `tabular_max_rows` | 0 | 0…50.000.000 | riservato: 0 = nessuna riduzione (il trainer usa tutte le righe del passo) |
| `tabular_decode_temperature` | 1,0 | 0,01…100 | temperatura della distanza usata per decodificare il vettore in un token |

Con un contesto da 1M il trainer legge il testo a passi: `features_document` accetta le posizioni da calcolare, `tabular_step_rows` fissa la dimensione del passo (default 200.000 token, circa una riga per token) e ogni passo usa **tutte** le righe del pezzo, senza campionamento; `ConceptModel.partial_fit` aggiorna le statistiche con natural EM online e i checkpoint si salvano ogni `save_steps`. La generazione usa `WindowFeatureEncoder.step` e non rilegge il prefisso a ogni token. Il modello resta dell'ordine di pochi GB; il costo è lineare nelle righe del passo, non quadratico nel contesto.

**Export.** L'export di un checkpoint tabellare è un pacchetto autonomo: `model.pkl`, i file del tokenizer, i moduli `acan/` che il pickle importa, `generate.py` e `requirements.txt`. `python generate.py "..." --tokens 64` funziona senza installare ACAN e senza una classe `transformers`; non è un modello `pipeline`, è il runtime del modello tabellare.

Questi sono gli unici parametri del modello esposti dalla GUI. I vecchi `concept_*` restano accettati solo per i progetti e i checkpoint creati prima del passaggio e non vengono più mostrati né inviati dai nuovi progetti; `concept_piece` resta interno alla coda come dimensione del pezzo, non è un parametro del modello.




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

La coda generativa (`acan/lm/concept_trainer.py`, `acan/lm/unified_concept_lm.py`) opera interamente in **NumPy puro** su CPU mediante prodotti matriciali BLAS a blocchi compatibili con la cache L3, senza dipendenza da PyTorch né differenziazione automatica:

1. **Partizione tripartita rigorosa del corpus:** prima dell'avvio il corpus viene separato in flusso di addestramento (a pezzi), insieme di decisione strutturale (per la morfogenesi locale e la calibrazione analitica) e insieme di misura indipendente (per certificare NLL e perplessità fuori campione).
2. **Spazio lessicale e codifica multi-scala pesata per salienza:** sul primo pezzo vengono ricavati gli embedding distribuzionali PPMI-SVD con base identitaria, i pesi di salienza informativa dei token e i gruppi lessicali tramite Fisher-EM (`build_token_space`), insieme a media e deviazione radice delle colonne multi-scala (`ContextEncoder`).
3. **Apprendimento sequenziale a sotto-blocchi e morfogenesi conservativa:** ogni pezzo viene letto in $M$ sotto-blocchi bilanciati ($0\% \to 100\%$), accumulando le statistiche sufficienti congiunte contesto+target tramite `natural_em_step`, aggiornando i concetti lessicali a capacità fissa, eseguendo morfogenesi ricettiva (nuovi lag locali, nuove scale EMA, persistenza e potatura dei canali ridondanti) e strutturale (split locali che conservano il $100\%$ della storia multi-passo di $N_{k,g}$ e $S_{k,v}$, più eventuale crescita di livello residuo con regola appaiata 1-SE), e ricalibrando ad ogni sotto-blocco la curva continua di validazione in tempo reale.
4. **Salvataggio atomico, grafo e tracciabilità:** i checkpoint salvano direttamente gli array `unified_lm.*` in `safetensors` (mantenendo la leggibilità in sola lettura dei checkpoint precedenti tramite `concept_lm.from_checkpoint_arrays`), accompagnati dal grafo multi-padre (`graph()`) e dalla spiegazione causale token per token (`explain()`).

---

### 4 · Inferenza

In generazione e tramite API OpenAI-compatibile (`acan/lm/openai_api.py`), `UnifiedCursor` opera in NumPy puro con stato costante per i livelli concettuali (i vettori di lag agli offset scoperti + $M$ stati EMA in $\mathbb{R}^{d_e}$) più la sola tabella esatta dei cue episodici del documento corrente. La pre-lettura del prompt e la generazione token per token producono probabilità numericamente identiche alla valutazione bulk `logp()`, e il pacchetto esportato (`concepts.safetensors` + `scrivi.py`) funziona senza PyTorch.

---

### 5 · Complessità computazionale e di memoria

Indicando con $n$ il numero di righe e $m$ il numero di colonne di una tabella, e per il modello sequenziale con $T$ la lunghezza del documento, $d_e$ la dimensione degli embedding ($16 \le d_e \le 32$), $D_x = (W + M)\,d_e$ la larghezza della riga contestuale multi-scala, $L$ il numero di livelli residui, $K_{\mathrm{tot}} = \sum_{\ell=1}^L K_\ell$ il totale dei concetti, $G \approx \lceil\sqrt{V}\rceil$ i gruppi lessicali, $B = 1.024$ la capienza dei seguaci sparsi per concetto e $N_b$ il numero di simboli in un sotto-blocco:

| Operazione | Dominio tabulare ($n$ righe, $m$ attributi) | Dominio generativo unificato ACAN 12 (`UnifiedConceptLM`) | Attenzione densa quadratica standard |
|---|---|---|---|
| Apprendimento per epoca / sotto-blocco | $\mathcal{O}(n K m)$ (somme sufficienti esatte, $\rho = 1$) | $\mathcal{O}\!\big(N_b(K_{\mathrm{tot}}\,D_x + K_{\mathrm{tot}}\,G + K_{\mathrm{tot}}\,B)\big)$ | $\mathcal{O}\!\big(N_b(L D_{\mathrm{llm}}^2 + L T D_{\mathrm{llm}} + V D_{\mathrm{llm}})\big)$ |
| Adattamento della struttura | Convalida leave-one-out analitica in $\mathcal{O}(n K m)$ | Split locale conservativo su singolo livello (zero copie globali) | Ricerca esterna con riaddestramenti completi |
| Inferenza per nuovo simbolo / riga | $\mathcal{O}(K m)$ | $\mathcal{O}\!\big(K_{\mathrm{tot}}\,D_x + K_{\mathrm{tot}}\,G + L\,V + |\mathcal{M}_t|\,D_x\big)$ (o $\mathcal{O}(K_{\mathrm{tot}}(D_x + G) + G d_e)$ su target noto) | $\mathcal{O}(L D_{\mathrm{llm}}^2 + L T D_{\mathrm{llm}} + V D_{\mathrm{llm}})$ |
| Stato dei livelli concettuali in inferenza | $\mathcal{O}(K m)$ (indipendente da $n$) | $\mathcal{O}(D_x)$ per lo stato ricorrente (**costante in $T$, $L$ e $K_{\mathrm{tot}}$**) + $\mathcal{O}(K_{\mathrm{tot}}(D_x + G + B))$ per il modello | $\mathcal{O}(L T D_{\mathrm{llm}})$ (crescente linearmente con $T$ su tutti gli $L$ livelli) |

Questa tabella descrive il costo **dentro l'envelope** di §3.4: $B = 1.024$ è il tetto dei seguaci per concetto, i contesti lessicali sono limitati dai cap derivati dal budget (524.288/1.048.576/524.288 su 1 GiB), e ogni contesto conserva al più 24/12/8 seguaci. Sono limiti di memoria, non parametri appresi: il numero effettivo di concetti, contesti e seguaci è quello che i dati riescono a riempire.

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

#### 6.2 · Caratterizzazione sperimentale del modello linguistico unificato (`UnifiedConceptLM`)

Risultati riproducibili in NumPy puro (`python3 scripts/benchmark_unified_lm.py`) senza attenzione QKV classica:

| Benchmark | Unigram NLL (PPL) | Baseline / Init NLL (PPL) | Unified cresciuto NLL (PPL) | Struttura appresa | Utilizzo / Max cos medio |
|---|---:|---:|---:|---|---|
| **Multi-scala** (ordine + topic + entità, $V=24$) | 2,627 (13,8) | 1,596 (4,9) lag-1 · 2,071 (7,9) init | **0,572 (1,77)** | **`[12, 25]`** (2 livelli) | L0: 82,5% (0,447) · L1: 87,5% (0,477) |
| **Prosa italiana reale** (`acan/MODEL.md`, split 85/15, $V=512$) | 5,132 (169,3) | 5,073 (159,6) init ($K=8$) | **3,587 (36,13)** | **`[10, 20, 20]`** (3 livelli, 6 crescite) | L0: 94,2% (0,542) · L1: 89,5% (0,389) · L2: 76,7% (0,427) |

L'utilizzo effettivo supera il 76–94% su tutti i livelli gerarchici con similarità coseno contenuta, eliminando il collasso e mantenendo il modello compatto in pochi megabyte senza tabelle hash di n-grammi grezzi.

Nota: questa tabella è il **benchmark riproducibile** `scripts/benchmark_unified_lm.py` ($V=24$ e prosa $V=512$), non il run 32k della coda. I risultati del run live dipendono dal corpus, dal budget e dall'envelope di §3.4; per esempio il run `713ffa67` a 5,77 M token ha NLL 5,47 con 611 concetti, 80 colonne e 57,7 MB di rete, contro i 562 MB del vecchio `NetText` da 4,89. Le due misure non sono confrontabili senza uguagliare memoria e contesto.
