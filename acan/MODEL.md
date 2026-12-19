# ACAN 12 · Unificazione Tabellare-Generativa a Grafo Gerarchico di Concetti

Versione **12.4.0** — **modello unico**.

> **Stato 12.4.0.** Il testo è trattato come una tabella qualsiasi per lo stesso `ConceptModel` dei dataset
> tabellari: una riga per posizione (le colonne compatte di `MultiViewTabularEncoder`: embedding degli ultimi
> tre simboli, tre medie esponenziali pesate per salienza, media dell'intero prefisso, posizione), il simbolo
> successivo come colonna categoriale da prevedere (`fit_observed_target`, lettura `categorical_reading`, κ
> scelto sulle righe trattenute), la geometria da `fit_chunks` (scansione, criterio di coppia, percorso di
> generalizzazione, EM), la lettura da `predict_proba`. Il secondo motore della 12.2 (catena condizionata su tre
> tabelle di n-grammi, griglia di 24 iperparametri con rollback, memoria episodica a dizionari, tetti a 96/128
> concetti e 5 strati, pavimento ρ) è stato **rimosso**: le sezioni 3.3, 4.3 (punti 4–5) e la parte
> informatica sulle tabelle sparse descrivono quel motore e restano nel documento solo come storia della
> versione precedente. I numeri della sezione 6.3 sono quelli del motore 12.2: attendono il riaddestramento.
>
> **Novità 12.4.0 — crescita online e statistiche additive.** `ConceptModel.partial_fit(frame, labels, step,
> calibration)` non si limita più al passo EM a $K$ fisso: quando riceve righe di calibrazione che non hanno
> preso parte ad alcuna stima, propone alla struttura di crescere (nascita di un concetto per le righe lette
> peggio, divisione conservativa di un concetto eterogeneo, unione di due centri collineari) e tiene ogni
> proposta solo se il log-rapporto accoppiato su calibrazione supera il proprio errore standard accoppiato
> ($\bar{\Delta} > \mathrm{SE}_{\mathrm{pair}}$, §5.2). La testa lessicale segue i concetti: la divisione
> riparte i conteggi accumulati con la stessa frazione delle righe, l'unione li somma, il concetto nuovo parte
> dal prior. Con `step=None` — il valore con cui il modello di testo chiama `partial_fit` — le statistiche si
> **sommano esattamente** ($\Sigma \leftarrow \Sigma + \widehat{\Sigma}$, il passo armonico di §5.1): prima
> della 12.4.0 il flusso usava un tasso fisso $0{,}5$ che dimezzava a ogni sotto-blocco la storia dei concetti
> (nel checkpoint 12.3, dopo 20,3 M di token, $\sum_k C_k = 68\,476$ contro $20\,347\,571$ conteggi della testa:
> la geometria ricordava solo l'ultimo sotto-blocco). Il modello di testo (`TabularNextTokenModel.partial_fit`)
> passa le sequenze di calibrazione e giudica alla stessa maniera; con `concept_network_growth: false` nella
> configurazione la crescita resta spenta. La testa del modello di testo si legge **lungo il grafo** (§5.3):
> ogni livello tiene i propri conteggi e il prior di un concetto è la mescolanza delle letture dei suoi
> genitori, non la frequenza della tabella; `parents` è mantenuto nella crescita e un concetto nuovo eredita
> dai genitori.

> **Sommario.** ACAN 12 è un'architettura algebrica e probabilistica che risolve l'apprendimento su tabelle relazionali eterogenee e la modellazione generativa di sequenze simboliche di lunghezza arbitraria attraverso **un unico motore di scoperta concettuale**. Nel dominio linguistico e sequenziale il testo non richiede un modello separato né una mistura esterna di predittori: ogni sequenza di lunghezza qualsiasi viene semplicemente codificata in una **tabella causale** con una riga per posizione, in cui le colonne predittive rappresentano il passato su più scale simultanee (ordine locale immediato, tracce esponenziali pesate per salienza informativa, intero prefisso illimitato del documento, chiavi discrete dei predecessori e indizi episodici salienti del documento) e le **ultime $\ell$ colonne** contengono il vettore semantico del prossimo simbolo nello spazio $L^2(\pi)$. Su questa singola tabella lo stesso algoritmo di scoperta concettuale costruisce un **grafo aciclico diretto multi-strato e multi-genitore** di concetti generali e concetti residui, scoprendo incrementalmente lungo il flusso sia nuovi concetti (mediante divisioni conservative delle statistiche sufficienti additive e fusioni per ridondanza) sia nuovi livelli residui profondi secondo il criterio dell'errore standard accoppiato fuori campione. Ogni livello affina la distribuzione del prossimo simbolo lungo una catena markoviana esatta che conserva analiticamente la massa di probabilità su tutto il vocabolario. Il presente documento espone nella prima parte la fondazione matematica e nella seconda l'architettura informatica, l'analisi di complessità e la caratterizzazione sperimentale della versione corrente.

## Matematica

ACAN 12 formula l'apprendimento non supervisionato, supervisionato e generativo — tanto su tabelle relazionali con valori mancanti quanto su sequenze simboliche di lunghezza arbitraria — all'interno di un'unica teoria probabilistica e geometrica fondata sulle **statistiche sufficienti estensive additive di famiglie esponenziali fattorizzate**, sulla **decomposizione gerarchica dei residui in grafi concettuali multi-genitore**, sulla **geometria dello spazio di Hilbert $L^2(\pi)$** e sul **gradiente naturale d'informazione di Fisher**.

---

### 1 · Formulazione probabilistica unificata: tabelle relazionali e sequenze simboliche

Sia $\mathcal{X} = \mathcal{X}_1 \times \dots \times \mathcal{X}_m$ uno spazio di osservazione composto da $m$ attributi eterogenei:
- per ogni coordinata continua $j \in \mathcal{J}_{\mathrm{num}}$, $\mathcal{X}_j = \mathbb{R}$;
- per ogni coordinata discreta o simbolica $j \in \mathcal{J}_{\mathrm{cat}}$, $\mathcal{X}_j = \{1, \dots, V_j\}$ è un alfabeto finito di cardinalità $V_j$.

Ogni osservazione $r \in \{1, \dots, n\}$ è una coppia $(x_r, \Omega_r)$, dove $\Omega_r \subseteq \{1, \dots, m\}$ indica il sottoinsieme delle coordinate effettivamente osservate e $x_{r,\Omega_r} = (x_{rj})_{j \in \Omega_r}$ i rispettivi valori misurati. Si assume che il meccanismo di omissione sia non informativo condizionatamente alle variabili osservate (ipotesi di mancanza a caso, MAR): la probabilità che una coordinata manchi non dipende dal suo valore latente una volta note le coordinate osservate.

Questa singola struttura matematica comprende senza alcuna modifica strutturale entrambi i domini operativi del sistema.

1. **Dominio tabulare relazionale.** Ogni riga costituisce un'osservazione $(x_r, \Omega_r)$. Durante l'apprendimento la distribuzione congiunta $p(x_r)$ modella simultaneamente attributi esplicativi e attributi bersaglio attraverso una gerarchia di concetti latenti; in fase di interrogazione qualunque sottoinsieme $\Omega \subset \{1, \dots, m\}$ può essere fornito come evidenza nota per dedurre analiticamente la distribuzione condizionata $p(x_{\bar{\Omega}} \mid x_\Omega)$ sulle coordinate incognite $\bar{\Omega} = \{1, \dots, m\} \setminus \Omega$.
2. **Dominio sequenziale e generativo.** Un documento di simboli $(w_0, w_1, \dots, w_{T-1}) \in \{1, \dots, V\}^T$, delimitato dal marcatore strutturale di fine documento $\langle\mathrm{eos}\rangle$, definisce per fattorizzazione causale esatta una successione di $T - 1$ predizioni condizionate:
   $$p(w_1, \dots, w_{T-1} \mid w_0) = \prod_{t=0}^{T-2} p(w_{t+1} \mid w_0, w_1, \dots, w_t)$$
   Codificando ciascuna posizione $t$ come una riga di tabella $R_t = [X_t \mid Y_t]$, nella quale le prime $d_x$ colonne $X_t = \Phi(w_{0:t})$ rappresentano causalmente il prefisso osservato fino a $t$ e le ultime $\ell$ colonne $Y_t = e_{w_{t+1}} \in \mathbb{R}^\ell$ rappresentano il vettore semantico del prossimo simbolo $w_{t+1}$, la generazione del testo coincide esattamente con il completamento tabellare delle ultime $\ell$ colonne incognite a partire dalle colonne di contesto osservate $\Omega = \{1, \dots, d_x\}$.

L'unificazione del generativo nel tabulare si riduce pertanto a due principi rigorosi: **una codifica tabellare causale non limitata in lunghezza** per rappresentare ciò che precede la posizione $t$ (sezione 3), e **la scoperta gerarchica incrementale di strati e concetti** sullo spazio congiunto $[X_t \mid Y_t]$ mediante lo stesso operatore algebrico del modello tabulare (sezioni 2, 4 e 5).

---

### 2 · Algebra delle statistiche sufficienti, costo del lettore e geometria dei concetti

#### 2.1 · Famiglia esponenziale fattorizzata e monoide additivo delle statistiche sufficienti

Un livello concettuale è una famiglia finita di $K$ componenti latenti, detti **concetti**, indicizzati da $k \in \{1, \dots, K\}$, con masse relative $\pi_k > 0$ tali che $\sum_{k=1}^K \pi_k = 1$. Condizionatamente al concetto $k$, le coordinate osservate si fattorizzano come:
$$p(x_{r,\Omega_r} \mid z_r = k) = \prod_{j \in \Omega_r \cap \mathcal{J}_{\mathrm{num}}} \mathcal{N}\!\left(x_{rj} \;\middle|\; g_{kj},\, v_{kj}\right) \prod_{j \in \Omega_r \cap \mathcal{J}_{\mathrm{cat}}} \mathrm{Cat}\!\left(x_{rj} \;\middle|\; \theta_{kj}\right)$$
dove $g_{kj} \in \mathbb{R}$ e $v_{kj} > 0$ sono il centro e la varianza della coordinata continua $j$ nel concetto $k$, mentre $\theta_{kj} \in \Delta^{V_j - 1}$ è la distribuzione categoriale della coordinata discreta $j$.

Assegnata a ogni osservazione $r$, con peso campionario $w_r > 0$ e varianza di riferimento locale $v_{0,rj} > 0$, una distribuzione di responsabilità $T_{rk} \ge 0$ con $\sum_{k=1}^K T_{rk} = 1$, tutta l'informazione campionaria relativa al concetto $k$ su un blocco di righe $B$ è racchiusa nelle **statistiche sufficienti estensive**:
$$C_k(B) = \sum_{r \in B} w_r\,T_{rk}, \qquad U_{kj}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,x_{rj}, \qquad Q_{kj}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,x_{rj}^2$$
$$PV_{kj}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,v_{0,rj}, \qquad N_{kjv}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,\mathbb{I}[x_{rj} = v]$$

Per qualunque coppia di blocchi disgiunti $B_1 \cap B_2 = \emptyset$, l'aggregazione è un omomorfismo esatto di monoidi commutativi:
$$\Sigma_k(B_1 \cup B_2) = \Sigma_k(B_1) + \Sigma_k(B_2), \qquad \Sigma_k = \big(C_k,\, U_k,\, Q_k,\, PV_k,\, N_k\big)$$
Questa proprietà garantisce l'invarianza esatta rispetto alla partizione dei dati in blocchi sequenziali: accumulare un corpus di decine di milioni di righe passo dopo passo produce gli stessi identici momenti sufficienti di una lettura monolitica, senza alcuna dimenticanza esponenziale del passato.

Dalle statistiche estensive si ricavano in forma chiusa i centri e le varianze regolarizzate verso la scala a priori media $\bar{v}_{0,kj} = PV_{kj} / \max(C_k, \varepsilon)$ con intensità coniugata $\kappa > 0$, applicando la correzione non distorta per gradi di libertà effettivi:
$$\hat{\mu}_{kj} = \frac{U_{kj}}{C_k}, \qquad g_{kj} = \frac{U_{kj}}{C_k + \kappa}, \qquad v_{kj} = \frac{\max\!\big(0,\; Q_{kj} - C_k\,\hat{\mu}_{kj}^2\big) + \kappa\,C_k\,\bar{v}_{0,kj}/(C_k + \kappa) + \kappa\,\bar{v}_{0,kj}}{C_k + \kappa}$$

#### 2.2 · Lettura categoriale adattiva alla diversità

Per una coordinata discreta o simbolica (come il gruppo lessicale o l'identità del prossimo simbolo) di cui un concetto o una cella tabellare ha osservato $M_k = \sum_{v=1}^V N_{kv}$ occorrenze distribuite su $D_k = \sum_{v=1}^V \mathbb{I}[N_{kv} > 0]$ esiti distinti, la **lettura categoriale** combina la frequenza empirica con una distribuzione di riferimento a priori $p_0 \in \Delta^{V-1}$ pesando il prior in proporzione al numero di alternative distinte osservate:
$$\mathcal{C}_{\kappa}(N_k, M_k, D_k, p_0)(v) = \frac{N_{kv} + \kappa\,\max(D_k, 1)\,p_0(v)}{M_k + \kappa\,\max(D_k, 1)}$$
Questa legge gode di due proprietà fondamentali:
1. **Conservazione analitica della massa:** se $\sum_{v=1}^V p_0(v) = 1$, allora $\sum_{v=1}^V \mathcal{C}_\kappa(N_k, M_k, D_k, p_0)(v) = 1$ identicamente per qualunque valore di $\kappa > 0$, senza ricalcolo di costanti di normalizzazione sul vocabolario.
2. **Adattività all'entropia locale:** un concetto deterministico che ha seguito sempre lo stesso simbolo ($D_k = 1$) richiede pochissime osservazioni per concentrare la probabilità; un concetto ad alta ramificazione ($D_k \gg 1$) mantiene un peso proporzionalmente più prudente verso il livello gerarchico precedente $p_0$.

#### 2.3 · Decomposizione bidimensionale di Huygens-Steiner per il costo di fusione

La scoperta dei concetti parte da micro-concetti locali e unisce iterativamente le coppie la cui fusione comporta il minimo **costo del lettore**, definito dall'aumento di raggio quadratico medio ponderato per le masse:
$$\Delta\mathcal{R}(a, b) = (C_a + C_b)\,r_{a \cup b} - \big(C_a\,r_a + C_b\,r_b\big)$$
dove $r_a$ è la radice della varianza interna normalizzata sulle coordinate di riconoscimento $j \in \{1, \dots, d_x\}$.

Per evitare la materializzazione di tensori tridimensionali di ordine $(K \times K \times d_x)$ durante la scansione di tabelle ad alta dimensionalità, ACAN 12 applica il **teorema di Huygens-Steiner in forma matriciale bidimensionale**. Posto $\tilde{\mu}_{aj} = \hat{\mu}_{aj} / \sqrt{\bar{v}_{0,j}}$ e detta $S_a = \sum_{j=1}^{d_x} (Q_{aj} - C_a \hat{\mu}_{aj}^2)/\bar{v}_{0,j}$ la dispersione interna scalata, la dispersione dell'unione $a \cup b$ soddisfa esattamente:
$$S_{a \cup b} = S_a + S_b + \frac{C_a\,C_b}{C_a + C_b}\,\|\tilde{\mu}_a - \tilde{\mu}_b\|_2^2, \qquad \|\tilde{\mu}_a - \tilde{\mu}_b\|_2^2 = \|\tilde{\mu}_a\|_2^2 + \|\tilde{\mu}_b\|_2^2 - 2\,\langle \tilde{\mu}_a, \tilde{\mu}_b \rangle$$
L'intera matrice $K \times K$ dei costi di fusione $\Delta\mathcal{R}(a, b)$ si ottiene così con un solo prodotto matriciale simmetrico $\tilde{M}\tilde{M}^\top$ di complessità $\mathcal{O}(K^2 d_x)$ in memoria $\mathcal{O}(K^2 + K d_x)$.

---

### 3 · Codifica tabellare causale di un testo di lunghezza arbitraria

#### 3.1 · Spazio semantico dei simboli e gruppi lessicali

Sia $\pi \in \Delta^{V-1}$ la distribuzione marginale lisciata dei simboli stimata sul primo blocco mescolato del corpus. Dalle co-occorrenze direzionali a corto raggio tra simbolo corrente e simboli successivi, normalizzate secondo l'analisi delle corrispondenze canoniche in $L^2(\pi)$, si estrae tramite decomposizione spettrale troncata una base centrata e $\pi$-ortonormale $\tilde{E} \in \mathbb{R}^{V \times \ell}$:
$$\sum_{v=1}^{V} \pi_v\,\tilde{e}_v = 0, \qquad \sum_{v=1}^{V} \pi_v\,\tilde{e}_v\,\tilde{e}_v^\top = I_\ell$$
dalla quale si ricavano:
1. i **versori direzionali** $u_v = \tilde{e}_v / \max(\|\tilde{e}_v\|_2, \varepsilon) \in \mathbb{S}^{\ell-1}$, che conservano la geometria angolare fine di ciascun simbolo all'interno del vocabolario;
2. i **vettori bersaglio condizionati in norma** $e_v = u_v \cdot \big(\tau\,\tanh(\|\tilde{e}_v\|_2 / \tau)\big) \in \mathbb{R}^\ell$, dove $\tau$ è multiplo della norma mediana dei simboli attivi: la saturazione radiale morbida impedisce che simboli rarissimi (per i quali $\pi_v^{-1/2}$ sarebbe arbitrariamente grande) dominino i secondi momenti gaussiani $Q$ delle ultime $\ell$ colonne della tabella;
3. le **coordinate causali di contesto** $x_v \in \mathbb{R}^{d_x}$, ricavate dai vettori singolari sinistri della stessa decomposizione e standardizzate in $L^2(\pi)$;
4. una partizione semantica bilanciata del vocabolario in $G \approx \sqrt{V}$ **gruppi lessicali** $g(v) \in \{1, \dots, G\}$, appresa sui vettori $e_v$ tramite iterazioni di gradiente naturale gaussiano;
5. la **salienza informativa** $g_{\mathrm{sal}}(v) \in [0{,}05,\,1]$, funzione crescente dell'autoinformazione $-\log \pi_v$ ancorata tra il simbolo più frequente del corpus e il 95° percentile (con $g_{\mathrm{sal}}(\langle\mathrm{eos}\rangle) = 0$).

#### 3.2 · Una singola riga causale per ogni posizione del testo

Dato un documento $(w_0, w_1, \dots, w_{T-1})$ di lunghezza arbitraria $T \ge 2$, la codifica tabellare genera una matrice di $T - 1$ righe, una per ciascuna posizione $t \in \{0, \dots, T - 2\}$:
$$R_t = \Big[\, X_t^{\mathrm{loc}} \;\Big|\; X_t^{\mathrm{ema}} \;\Big|\; X_t^{\mathrm{glob}} \;\Big|\; \underbrace{e_{w_{t+1}}}_{Y_t \in \mathbb{R}^\ell} \,\Big] \in \mathbb{R}^{d_x^{\mathrm{tot}} + \ell}$$
**Le ultime $\ell$ colonne $Y_t = e_{w_{t+1}}$ costituiscono il vettore semantico del prossimo simbolo da predire.** Le $d_x^{\mathrm{tot}}$ colonne predittive che le precedono codificano in modo strettamente causale tutto ciò che è accaduto fino alla posizione $t$, articolando simultaneamente il dettaglio locale, il riassunto multi-scala e l'intero prefisso:

1. **Colonne di ordine locale immediato ($X_t^{\mathrm{loc}}$).** Concatenano le coordinate di contesto degli ultimi $H_{\mathrm{loc}} = 3$ simboli $[x_{w_t},\, m_{t,1}\,x_{w_{t-1}},\, m_{t,2}\,x_{w_{t-2}}]$ insieme agli indicatori binari di presenza $m_{t,\delta} = \mathbb{I}[t \ge \delta]$, che codificano senza distorsione i bordi iniziali del documento secondo l'ipotesi MAR, accompagnati dalle chiavi intere prive di collisioni $k_t^{(1)}, k_t^{(2)}, k_t^{(3)}$ degli ultimi uno, due e tre simboli.
2. **Colonne di persistenza temporale multi-scala ($X_t^{\mathrm{ema}}$).** Per una progressione di orizzonti temporali $h \in \mathcal{H}$ (ad esempio $h \in \{8, 64, 512\}$), la riga contiene le medie mobili esponenziali causali pesate per salienza informativa:
   $$u_t^{(h)} = \frac{\sum_{i=0}^{t-1} (1 - \alpha_h)^{t-1-i}\,g_{\mathrm{sal}}(w_i)\,x_{w_i}}{\max\!\big(\sum_{i=0}^{t-1} (1 - \alpha_h)^{t-1-i}\,g_{\mathrm{sal}}(w_i),\; \varepsilon\big)}, \qquad \alpha_h = \frac{1}{h}$$
   Poiché la punteggiatura e i connettivi ad altissima frequenza hanno salienza minima mentre sostantivi, verbi ed entità hanno salienza prossima a $1$, le tracce temporali conservano il tema semantico della frase e del paragrafo senza lasciarsi diluire dai simboli funzionali.
3. **Colonne dell'intero prefisso illimitato ($X_t^{\mathrm{glob}}$).** Contengono la media cumulativa pesata per salienza dall'inizio del documento fino a $t - 1$, senza alcuna finestra fissa né troncamento, affiancata dalla coordinata di posizione $\log(1 + t)$:
   $$u_t^{(\infty)} = \frac{\sum_{i=0}^{t-1} g_{\mathrm{sal}}(w_i)\,x_{w_i}}{\max\!\big(\sum_{i=0}^{t-1} g_{\mathrm{sal}}(w_i),\; \varepsilon\big)}$$
   Qualunque sia la lunghezza $T$ del documento — dieci simboli o un milione di simboli — la riga $R_t$ conserva larghezza fissa $d_x^{\mathrm{tot}} + \ell$ e si aggiorna da $t$ a $t + 1$ in tempo e memoria $\mathcal{O}(1)$.

**Chiave del simbolo precedente.** Gli embedding dicono quanto due contesti si somigliano, non quale simbolo è venuto prima: 32.000 simboli in 16 numeri non si distinguono. Con `symbol_keys > 0` (3 per il modello di testo, 5 bit ciascuna: $32^3 = 32.768$) la riga porta in coda la chiave del simbolo $w_t$, spezzata in colonne categoriche $k_j = \lfloor (w_t \bmod 2^{5(j+1)}) / 2^{5j} \rfloor$, larghe $2^5$ valori. Non è una tabella di n-gram: è una colonna della tabella causale, come le altre; il `ConceptModel` la legge come attributo categorico (i concetti imparano quali chiavi contengono e la densità la pesa: `_log_density`, `categorical_reading` di $N / C$), quindi i concetti possono specializzarsi per contesto lessicale e la loro testa tenere i conteggi del simbolo successivo — la memoria resta il grafo (concetti + teste), la chiave è solo l'ingresso che la rende possibile. Con le stesse cifre del simbolo $w_{t-1}$ (le colonne `back0..2`) la riga porta anche il nome della coppia: un concetto può specializzarsi su una coppia, ma solo se le righe trattenute di quella coppia guadagnano 1 SE, e il backoff lo dà il grafo. La memoria episodica del documento è parte della codifica: con `episodic` (acceso di default nei lavori di testo, `tabular_episodic = true`) ogni riga porta anche il vettore dei segnali salienti del documento (`episodic_sem_*`, $L$ colonne) e il loro supporto (`episodic_support`); si prova sulla riga come le altre, con la stessa densità. Le colonne del contesto (lag esatti, tracce esponenziali, prefisso) restano nella **base del contesto** $E_x$, che dice quale simbolo è venuto prima ed è ciò che la geometria partiziona; accanto c'è un gruppo di colonne nella **base del bersaglio** $E_y$: il profilo dei successori dell'ultimo simbolo (`profile_*`, $E_y[w_t]$), la direzione che la testa deve leggere, e due colonne di fase `position_sin`/`position_cos` della posizione nel segmento. Gli indizi episodici sono una direzione limitata in norma ($\le 1$) e un supporto in $[0,1]$: la stessa forma degli altri attributi.

#### 3.3 · Distinzione strutturale fra riassunto temporale e memoria episodica

Le tracce esponenziali $u_t^{(h)}$ e la media globale $u_t^{(\infty)}$ **riassumono** il passato continuo: comprimono una storia arbitrariamente lunga in un vettore reale di dimensione finita e, per il principio dei cassetti, non possono garantire il recupero esatto dell'identità di uno specifico nome, codice o variabile comparso centinaia di simboli prima. La **memoria episodica** assolve una funzione matematicamente distinta: **recuperare eventi specifici** osservati nel prefisso dello stesso documento, indipendentemente dalla distanza temporale.

Per ciascun documento (azzerando lo stato a ogni delimitatore $\langle\mathrm{eos}\rangle$) si mantiene in modo causale una tabella associativa sparsa che indicizza gli **indizi salienti** $c_t$: le coppie $(w_{t-1}, w_t)$ contenenti almeno un simbolo informativo ($\max(g_{\mathrm{sal}}(w_{t-1}), g_{\mathrm{sal}}(w_t)) > \tau_{\mathrm{ep}}$) e, in subordine, i singoli simboli ad alta salienza. Per ogni indizio $c$ già comparso nel prefisso $w_{0:t-1}$ la tabella conserva il conteggio totale delle occorrenze $M_{\mathrm{ep}}(c)$, il numero di seguaci distinti $D_{\mathrm{ep}}(c)$ e le frequenze esatte $N_{\mathrm{ep}}(c, v)$ dei simboli $v$ che lo hanno immediatamente seguito nel documento corrente. In questo modo la memoria episodica partecipa alla predizione attraverso **lo stesso identico operatore di lettura categoriale** $\mathcal{C}_{\kappa_{\mathrm{ep}}}$ delle colonne discrete della tabella (sezione 4.3), senza introdurre misture esterne. Durante la generazione autoregressiva i simboli sintetizzati dal modello aggiornano lo stato continuo ma non scrivono nuovi episodi nella tabella del documento, impedendo cicli auto-rinforzanti: il passo di generazione non copia né estende le tabelle episodiche (le riusa in sola lettura), quindi il costo di aggiornamento resta costante nella lunghezza del documento.

---

### 4 · Grafo gerarchico multi-strato dei concetti e catena di lettura probabilistica

#### 4.1 · Scoperta dei livelli generali e dei livelli residui profondi

Standardizzata la tabella causale $[X \mid Y]$ in coordinate a media nulla e varianza unitaria $z_r^{(1)} \in \mathbb{R}^{d_x^{\mathrm{tot}} + \ell}$ (con scala a priori unitaria $v_{0,rj}^{(1)} = 1$), il modello concettuale non si arresta a una partizione piatta ma costruisce una **gerarchia profonda di livelli residui** $l = 1, 2, \dots, L$:

1. **Scansione diadica e percorso di generalizzazione.** Sul livello $l$, una scansione diadica a blocchi guidata dal costo di Huygens-Steiner $\Delta\mathcal{R}$ riduce le osservazioni a una famiglia fine di concetti candidati, raffinata con iterazioni EM su tutte le coordinate $[X \mid Y]$ con pesatura bilanciata tra blocco predittivo e blocco bersaglio ($w_y\,\ell = \sum_{j=1}^{d_x^{\mathrm{tot}}} w_{x,j}$). Lungo il percorso di fusione da $K_{\max}$ fino a $1$ concetto si misurano sia il **criterio strutturale di coppia**:
   $$\mathcal{J}_{\mathrm{pair}}(K) = \frac{1}{N(N-1)} \sum_{k=1}^{K} C_k(C_k - 1)\,\frac{1}{d}\sum_{j=1}^{d}\left(1 - \min\!\left(\frac{\hat{\sigma}_{kj}^2}{\bar{v}_{0,kj}},\, 2\right)\right)$$
   sia il vettore delle log-verosimiglianze predittive puntuali $\ell_r(K) = \log p_K(w_{r,\mathrm{next}} \mid X_r)$ su un insieme di calibrazione fuori campione.
2. **Selezione parsimoniosa mediante errore standard accoppiato (paired 1-SE).** Detto $K^\star = \arg\max_K \bar{\ell}(K)$ il taglio di massima verosimiglianza empirica fuori campione, l'errore standard della differenza **accoppiata** posizione per posizione rispetto a un taglio più parsimonioso $K < K^\star$ vale:
   $$\Delta_r(K) = \ell_r(K^\star) - \ell_r(K), \qquad \mathrm{SE}_{\mathrm{pair}}(K) = \sqrt{\frac{\frac{1}{N_{\mathrm{cal}} - 1}\sum_{r=1}^{N_{\mathrm{cal}}} \big(\Delta_r(K) - \bar{\Delta}(K)\big)^2}{N_{\mathrm{cal}}}}$$
   Poiché elimina la varianza intrinseca tra posizioni facili e difficili del testo, $\mathrm{SE}_{\mathrm{pair}}$ è oltre un ordine di grandezza più preciso dell'errore standard marginale non accoppiato e seleziona il minimo numero di concetti $K_{\mathrm{work}}$ tale che $\bar{\Delta}(K_{\mathrm{work}}) \le \mathrm{SE}_{\mathrm{pair}}(K_{\mathrm{work}})$. Per il primo livello ($l = 1$), quando il criterio di coppia individua un livello più generale $K_{\mathrm{gen}} < K_{\mathrm{work}}$ entro la soglia di equivalenza strutturale, esso costituisce la radice generale del grafo, lasciando i dettagli al livello residuo successivo.
3. **Passaggio allo scarto residuo ($l \to l + 1$).** Valutate sulle sole colonne osservate di contesto ($w_{\mathrm{obs},j} = 0$ per $j > d_x^{\mathrm{tot}}$) le responsabilità causali $T_{\mathrm{obs},rk}^{(l)} = p(z_r^{(l)} = k \mid X_r)$ del livello $l$, ogni livello successivo $l + 1$ osserva **lo scarto non spiegato** dallo strato superiore insieme alla varianza residua attesa come nuova scala a priori:
   $$z_r^{(l+1)} = z_r^{(l)} - \sum_{k=1}^{K_l} T_{\mathrm{obs},rk}^{(l)}\,g_k^{(l)}, \qquad v_{0,rj}^{(l+1)} = \max\!\left(\sum_{k=1}^{K_l} T_{\mathrm{obs},rk}^{(l)}\,v_{kj}^{(l)},\; \varepsilon_v\right)$$

#### 4.2 · Topologia a grafo aciclico diretto (DAG) multi-genitore ed esitazioni intra-strato

Poiché $z_r^{(l+1)}$ viene scoperto sull'insieme globale dei residui e non confinato rigidamente dentro un singolo nodo padre, uno stesso concetto residuo $c \in \{1, \dots, K_l\}$ raccoglie e specializza posizioni provenienti da **più concetti generali** $p \in \{1, \dots, K_{l-1}\}$ dello strato precedente. La matrice di transizione inter-strato:
$$P_{p,c}^{(l)} = \frac{\sum_{r} T_{\mathrm{obs},rp}^{(l-1)}\,T_{\mathrm{obs},rc}^{(l)}}{\sum_{r} T_{\mathrm{obs},rc}^{(l)}}, \qquad \sum_{p=1}^{K_{l-1}} P_{p,c}^{(l)} = 1$$
definisce gli archi orientati di specializzazione multi-genitore del grafo aciclico diretto, con fattore di arricchimento (*lift*) $P_{p,c}^{(l)} / \pi_p^{(l-1)}$. Simultaneamente, all'interno di ciascuno strato $l$, la matrice di co-attivazione $E_{ij}^{(l)} = \frac{1}{N}\sum_r T_{\mathrm{obs},ri}^{(l)}\,T_{\mathrm{obs},rj}^{(l)}$ ($i \neq j$) misura gli archi simmetrici di esitazione contestuale tra concetti affini.

#### 4.3 · Catena markoviana unificata di lettura probabilistica

Alla posizione $t$, a partire dalla distribuzione marginale corrente $p^{(0)}(v) = \hat{\pi}_v$ sui simboli e $p_{\mathrm{grp}}^{(0)}(g) = \sum_{v:\,g(v)=g} \hat{\pi}_v$ sui gruppi lessicali, la distribuzione predittiva attraversa in cascata i livelli $l = 1, \dots, L$ del grafo concettuale e le tabelle discrete condizionate:

1. **Raffinamento sul gruppo lessicale nel livello $l$:** accumulate nel livello $l$ le masse additive dei gruppi $N_{\mathrm{grp},kg}^{(l)}$, la distribuzione sui gruppi si aggiorna mediante lettura categoriale pesata per le responsabilità causali $T_{\mathrm{obs},tk}^{(l)}$:
   $$p_{\mathrm{grp}}^{(l)}(g) = \sum_{k=1}^{K_l} T_{\mathrm{obs},tk}^{(l)}\,\frac{N_{\mathrm{grp},kg}^{(l)} + \kappa_{\mathrm{grp}}^{(l)}\,\max(D_{\mathrm{grp},k}^{(l)}, 1)\,p_{\mathrm{grp}}^{(l-1)}(g)}{M_{\mathrm{grp},k}^{(l)} + \kappa_{\mathrm{grp}}^{(l)}\,\max(D_{\mathrm{grp},k}^{(l)}, 1)}$$
2. **Proiezione semantica nelle ultime $\ell$ colonne condizionata al gruppo:** la somma cumulativa delle aspettative residue sulle ultime $\ell$ colonne fornisce il vettore semantico atteso $\hat{y}_t^{(l)} = \mu_Y + \sigma_Y \odot \sum_{m=1}^{l} \sum_{k=1}^{K_m} T_{\mathrm{obs},tk}^{(m)}\,g_{k,Y}^{(m)} \in \mathbb{R}^\ell$, che modula la probabilità intra-gruppo tramite la famiglia esponenziale direzionale sui versori $u_v$:
   $$q^{(l)}(v \mid g(v) = g) = \frac{\hat{\pi}_v\,\exp\!\big(\beta_l\,\langle \hat{y}_t^{(l)},\, u_v \rangle\big)}{\sum_{v':\,g(v')=g} \hat{\pi}_{v'}\,\exp\!\big(\beta_l\,\langle \hat{y}_t^{(l)},\, u_{v'} \rangle\big)}, \qquad p_{\mathrm{sem}}^{(l)}(v) = (1 - \eta_l)\,p^{(l-1)}(v) + \eta_l\,p_{\mathrm{grp}}^{(l)}(g(v))\,q^{(l)}(v \mid g(v))$$
   con $\eta_1 = 1$ e $\eta_l \in [0, 1]$ per $l \ge 2$.
3. **Raffinamento lessicale del concetto:** le statistiche categoriali dei seguaci del concetto $N_{\mathrm{tok},kv}^{(l)}$ applicano la lettura categoriale $\mathcal{C}_{\kappa_{\mathrm{tok}}^{(l)}}$ usando $p_{\mathrm{sem}}^{(l)}$ come distribuzione a priori:
   $$p^{(l)}(v) = \sum_{k=1}^{K_l} T_{\mathrm{obs},tk}^{(l)}\,\mathcal{C}_{\kappa_{\mathrm{tok}}^{(l)}}\!\big(N_{\mathrm{tok},k}^{(l)},\, M_{\mathrm{tok},k}^{(l)},\, D_{\mathrm{tok},k}^{(l)},\, p_{\mathrm{sem}}^{(l)}\big)(v)$$
4. **Lettura condizionata delle chiavi discrete e della memoria episodica:** la distribuzione $p^{(L)}$ uscente dall'ultimo strato del grafo attraversa infine la catena di lettura condizionata sulle tabelle additive sparse delle chiavi dei predecessori $k_t^{(1)}, k_t^{(2)}, k_t^{(3)}$ e sulla tabella episodica del documento corrente $c_t$, ciascuna governata dal proprio parametro di concentrazione calibrato $\kappa_s$:
   $$p_{\mathrm{fin}}(v \mid w_{0:t}) = \big(\mathcal{C}_{\kappa_{\mathrm{ep}}} \circ \mathcal{C}_{\kappa_3} \circ \mathcal{C}_{\kappa_2} \circ \mathcal{C}_{\kappa_1}\big)\!\big(p^{(L)}\big)(v)$$
5. **Salvaguardia della quota del grafo.** Detta $a_t = \prod_s w_{s,t} / (m_{s,t} + w_{s,t})$ la quota del prior del grafo $p^{(L)}$ che sopravvive alla catena condizionata, la distribuzione finale è la combinazione convessa
   $$p_{\mathrm{fin}}(v \mid w_{0:t}) = (1-\lambda_t)\,p_{\mathrm{chain}}(v) + \lambda_t\,p^{(L)}(v), \qquad \lambda_t = \max\!\left(0,\; \frac{\rho - a_t}{1 - a_t}\right), \qquad \rho = 0{,}20$$
   con $\rho$ quota minima garantita al grafo. Quando le tabelle brevi arrivano a coprire quasi tutto il segnale (nella versione precedente $a_t$ scendeva al $2{,}2\%$), il grafo riprende esattamente la quota $\rho$ e le tabelle lo raffinano invece di sostituirlo. La combinazione è convessa, quindi $\sum_v p_{\mathrm{fin}}(v \mid w_{0:t}) = 1$ e la parità fra valutazione e generazione resta esatta.

**Proposizione (esattezza della normalizzazione e parità valutazione-generazione).** *Poiché ogni stadio della catena trasforma un vettore sul simplesso $\Delta^{V-1}$ in un vettore sul simplesso $\Delta^{V-1}$ tramite combinazioni convesse analiticamente normalizzate, vale identicamente $\sum_{v=1}^V p_{\mathrm{fin}}(v \mid w_{0:t}) = 1$ senza mai calcolare somme globali di rinormalizzazione sul vocabolario durante la valutazione di un simbolo noto. Di conseguenza la probabilità puntuale valutata in $\mathcal{O}(1)$ rispetto a $V$ su una sequenza osservata coincide fino alla precisione di macchina con la componente corrispondente dell'intera distribuzione generativa calcolata dal cursore causale.* $\square$

---

### 5 · Apprendimento incrementale: gradiente naturale, morfogenesi del grafo e monotonia

#### 5.1 · Teorema di equivalenza fra gradiente naturale di Fisher ed EM additivo

Sia $\eta = (\eta_1, \dots, \eta_K)$ la parametrizzazione naturale di un livello esponenziale di miscela e sia $S_k = \nabla A(\eta_k)$ la parametrizzazione duale nei momenti attesi per unità di osservazione.

**Teorema (gradiente naturale sui dati completi ed EM su flussi).** *Fissate le responsabilità a posteriori su un blocco di osservazioni $B_s$, il gradiente naturale del funzionale variazionale di evidenza $\mathcal{F}$ rispetto alla metrica d'informazione di Fisher sui dati completi coincide esattamente con lo scarto lineare nello spazio dei momenti:*
$$\widetilde{\nabla}_{S_k} \mathcal{F} = \widehat{S}_k(B_s) - S_k^{(s)}, \qquad S_k^{(s+1)} = (1 - \rho_s)\,S_k^{(s)} + \rho_s\,\widehat{S}_k(B_s)$$
*Nella forma estensiva $\Sigma_k \leftarrow \Sigma_k + \widehat{\Sigma}_k(B_s)$, che equivale al passo armonico esatto $\rho_s = W(B_s)/W(B_{1:s})$, ogni osservazione letta dall'inizio del flusso contribuisce con peso identico alle statistiche sufficienti di ogni livello del grafo.* $\square$

#### 5.2 · Morfogenesi incrementale di concetti e strati residui

Man mano che nuovi blocchi di righe tabellari arrivano dal flusso, la complessità del grafo concettuale non rimane congelata alla taglia del primo blocco ma si adatta attraverso tre operatori morfogenetici governati dal test accoppiato 1-SE sull'insieme di calibrazione, eseguiti da `ConceptModel.partial_fit` quando riceve righe che non hanno preso parte ad alcuna stima:

1. **Divisione conservativa dei concetti.** I concetti con abbastanza righe del nuovo blocco vengono esaminati in ordine di scarto normalizzato $d^2$ rispetto alla propria varianza (le righe del blocco che *disattendono* la dispersione attesa per prime): individuata la coordinata residua di massima varianza empirica e bipartito il campione alla mediana in due sotto-insiemi di frazioni $f_a$ e $f_b = 1 - f_a$ ($f_a + f_b = 1$) e scarto medio $\delta_a$ del primo gruppo rispetto al centro del padre, le statistiche storiche accumulate $\Sigma_p$ del concetto padre vengono ripartite nei due figli in modo da **conservarne esattamente la somma**:
   $$C_a + C_b = C_p, \qquad U_a + U_b = U_p, \qquad Q_a + Q_b = Q_p, \qquad PV_a + PV_b = PV_p, \qquad N_a + N_b = N_p$$
   con $U_a = C_a (U_p/C_p + \delta_a)$ e $Q_a = \max(Q_p f_a,\, U_a^2/C_a)$, $Q_b = \max(Q_p - Q_a,\, U_b^2/C_b)$. La divisione viene mantenuta se e solo se il guadagno medio accoppiato di log-verosimiglianza su calibrazione supera un errore standard accoppiato ($\bar{\Delta} > \mathrm{SE}_{\mathrm{pair}}$).
2. **Fusione generalizzante delle ridondanze.** Quando due concetti convergenti verso centri quasi collineari (coseno superiore a $0{,}988$) si propone la loro unione esatta $\Sigma_{a \cup b} = \Sigma_a + \Sigma_b$, accettandola ogni volta che la verosimiglianza fuori campione non peggiora oltre un decimo dell'errore standard.
3. **Nascita di un concetto per le righe lette peggio.** Le righe del blocco con la lettura peggiore (quota `novelty` $= 5\%$, almeno `birth_rows` $= 32$ righe) vengono sintetizzate in un concetto nuovo $\Sigma_{\text{nuovo}}$ che si aggiunge al livello di lavoro, con tutte le somme riscalate alla massa di un concetto medio ($\bar{C} = \sum_k C_k / K$, la stessa quota di un concetto già in opera): senza quel riscalamento il neonato avrebbe il prior di sole 3.000 righe su decine di milioni e la mistura lo silenzierebbe prima che la calibrazione possa giudicarlo. La proposta è accettata quando $\bar{\Delta} > \mathrm{SE}_{\mathrm{pair}}$, cioè quando le righe anomale sono davvero una famiglia che il livello attuale non sa leggere e non semplice coda di rumore (in cui il guadagno è sparpagliato e non batte l'errore standard). La testa categoriale `observed_targets` segue i concetti: una divisione riparte i conteggi accumulati con la frazione $f_a$ delle righe, un'unione li somma, un concetto nuovo parte dai conteggi del blocco e dal prior.

A ogni tentativo (`growth_every` righe) si accettano fino a `growth_splits = 8` divisioni, giudicandone fino a `growth_trials = 24`: un concetto si taglia prima **lungo il nome che le sue chiavi portano** (`_value_cuts`, i nomi più frequenti per primi, fino a `growth_cuts = 4` per concetto, giudicati sulle righe trattenute di quel nome) e solo se nessun taglio guadagna 1 SE si ricade sulla mediana geometrica — è così che una regione della tabella diventa un concetto per un contesto lessicale, che poi tiene i propri conteggi del simbolo successivo.

La testa candidata di ogni proposta porta l'evidenza del blocco: una divisione dà a ciascun figlio la propria quota dei conteggi del padre **più l'istogramma dei simboli successivi delle proprie righe del blocco** (`_head_candidate(..., extra=...)`), una nascita parte dall'istogramma delle righe per cui è nata. Senza questo, i due figli di un taglio avevano la lettura del padre e il guadagno misurato sulle righe trattenute era ~0: la crescita si spegneva da sola dopo il primo passo. I bersagli del blocco arrivano da `partial_fit(..., targets=...)` (li passa `TabularNextTokenModel.partial_fit`); il giudizio resta sulle righe di calibrazione, disgiunte dal blocco.

**Le chiavi nominano il simbolo, i tagli lo seguono.** Le colonne di chiave (`key0..2` per il simbolo a $t-1$, `back0..2` per quello a $t-2$: 5 bit ciascuna, $32^3 = 32.768$) non sono una discretizzazione con perdita ma una codifica fattorizzata esatta: le cifre in base 32 di un simbolo sono una biiezione sui 32.768 token, e il `ConceptModel` le legge come attributi categorici (prodotto delle letture delle cifre dato il concetto). `key_groups` dice al modello quali colonne insieme nominano un simbolo: prima il simbolo, poi la coppia (simbolo, precedente), così l'interazione fra due simboli è un concetto del grafo e non una tabella di n-grammi. Un concetto si divide prima **lungo il nome** che le sue righe portano (`_value_cuts`, i nomi più frequenti per primi, fino a `growth_cuts = 4` per concetto) e solo se nessun nome guadagna 1 SE si ricade sulla mediana geometrica. Il giudizio del taglio su un nome è lo stesso test accoppiato 1-SE di sempre, ma **solo sulle righe trattenute che portano quel nome**: la lettura cambia solo per quelle (per le altre la differenza è zero), quindi il test ha potenza proporzionale a quante righe quel nome ha, non a quante righe ha il campione — e costa solo quelle righe. Per questo il testo tiene un insieme trattenuto più grande (`calibration_pool` $= 16.384$ righe, `_calibration_pool`) su cui si giudicano i tagli sui nomi, mentre le proposte generali (nascite, unioni, mediane geometriche) restano giudicate sul campione da `calibration_rows`; un nome con meno di 8 righe trattenute non ha prova e la proposta si salta. La memoria resta il grafo (concetti + teste): quando un concetto nasce per un simbolo o per una coppia, i suoi conteggi del simbolo successivo sono le sue statistiche, e il backoff fra coppia, simbolo e generale lo dà la lettura lungo i genitori (categorical_reading, $\kappa D$), ricalibrata come tutto il resto. La lettura della testa ha una **misura di base semantica**: ogni concetto accumula anche la somma dei vettori del bersaglio $\sum E_y[y]$ (statistica additiva); il fattore $\exp(\lambda\langle \mu_k, E_y[v]\rangle)$ (famiglia esponenziale nella base del bersaglio: sempre positivo, nessuna categoria azzerata) moltiplica la misura di base (frequenza della tabella o mistura dei genitori) prima della lettura categoriale, con $\lambda\in\{0,\tfrac14,\tfrac12,\tfrac34,1\}$ scelto in validazione insieme a $\kappa$: la lettura parla di tutte le categorie, non solo di quelle contate, senza tabelle indicizzate.

**Nascita per nome.** Le righe di un simbolo frequente sono sparse su decine di concetti: nessun concetto ne ha abbastanza per un taglio, e la divisione non basta. Dopo la nascita per righe lette peggio, il blocco propone quindi un concetto **per il nome** (simbolo o coppia) che le sue righe portano: le righe del blocco con quel nome sono il concetto nuovo, con leggi di nascita (somme riscalate alla massa media, `parents` dalla responsabilità media del livello sopra, testa dall'istogramma dei successivi di quelle righe), e si accetta con lo stesso test accoppiato 1-SE **solo sulle righe trattenute che portano quel nome**; un nome con meno di otto righe trattenute non ha prova. `growth_splits` limita i concetti accettati per blocco e `growth_trials` le proposte giudicate, fra nomi e divisioni insieme.

Quando il chiamante porta anche i bersagli delle righe trattenute (`judged = (label, valori)`, come fa il modello di testo con il simbolo successivo), il giudizio 1-SE diventa quello del log-rapporto dei **valori del bersaglio** — ciò per cui il modello si usa — e le divisioni si ordinano sui concetti che leggono peggio i propri bersagli; ogni candidato porta la propria testa e i propri genitori, così il confronto è esatto. Senza `judged` (tabelle generiche) il giudizio resta quello della lettura non supervisionata delle feature, come prima.

Il passo su cui poggiano gli operatori è quello di §5.1: con `step=None` (come il modello di testo chiama `partial_fit`) le statistiche si sommano esattamente, $\Sigma \leftarrow \Sigma + \widehat{\Sigma}$, così centri e varianze descrivono tutte le righe lette dal `fit` e la regola 1-SE confronta due strutture fuori campione sullo stesso stato accumulato; un `step` fisso in $(0,1)$ resta disponibile per chi vuole una memoria esponenziale, ma allora la struttura ricorda solo gli ultimi blocchi e non può affinarsi con il testo che cresce.

#### 5.3 · La lettura scende lungo il grafo

La testa categoriale del modello di testo non è più una sola riga di conteggi per l'ultimo livello con il prior uguale alla frequenza dell'intera tabella (perplessità ~1.480 dopo 20 M di token: i livelli $2,3,4,7,12$ del grafo non venivano letti affatto e il prior di ogni concetto era l'unigramma). Con `fit_observed_target(..., hierarchical=True)` ogni livello del grafo tiene i propri conteggi $N_\ell \in \mathbb{R}^{K_\ell \times V}$ — i livelli generali costano $2+3+4+7+12$ righe, il livello di lavoro le sue — e la lettura risale dai genitori con la stessa regola di `categorical_reading`: peso $w_\ell = \kappa\max(D_\ell, 1)$ sulla mescolanza dei genitori,
$$p_1(y \mid c) = \frac{N_1[c] + w_1\, \pi(y)}{C_1[c] + w_1}, \qquad p_\ell(y \mid c) = \frac{N_\ell[c] + w_\ell \sum_p P_\ell[p,c]\, p_{\ell-1}(y)}{C_\ell[c] + w_\ell},$$
con $P_\ell$ la matrice dei genitori (`levels[ℓ]['parents']`, colonne che sommano a uno) e $\kappa$ scelto in validazione come per la testa piatta. Il prior di un concetto profondo è dunque la mescolanza delle letture dei suoi genitori — la stessa legge con cui la geometria di un concetto si ritira verso il livello sopra (`_prior`) — e non la frequenza della tabella, alla stessa forza di smoothing: la quota di prior segue i conteggi che crescono con il flusso. I conteggi sono additivi per ogni livello (`update_observed_target`), così la lettura si affila con tutto il testo letto. La crescita mantiene la matrice $P$ (divisione: colonna copiata al figlio; unione: colonne mescolate per massa; nascita: distribuzione delle righe nuove sui concetti del livello sopra) e un concetto nuovo parte dalla lettura dei suoi genitori: il grafo resta collegato e il nodo nuovo eredita ciò che il grafo già ricorda. Il percorso avviene lungo la catena dei livelli $[2,3,4,7,12,343]$ e la ricorsione si ferma al primo livello che non può essere instradato (checkpoint vecchi con soli conteggi e somme): in quel caso si torna alla lettura piatta di prima. Il peso $\kappa$ però viene scelto una volta sola, sulle righe di validazione del primo blocco, quando i conteggi sono ancora sottili: con l'accumulo additivo il compromesso ottimo si sposta (misurato: $\kappa = 16$ scelto al fit dava all'84–89% la mescolanza dei genitori a 2 M di token, e la lettura piatta verso la frequenza andava meglio fino al passo 50). Per questo a ogni proposta di struttura (`partial_fit`, una volta ogni `growth_every` righe) `select_target_kappa` rilegge le righe di calibrazione con il loro bersaglio — mai usate nei conteggi — su tutta la griglia $\kappa$ e sui due priori (mescolanza dei genitori, `graph=True`, o frequenza della tabella, `graph=False`), e cambia la lettura solo se un candidato guadagna più di un errore standard accoppiato riga per riga. Il flag `graph` e il $\kappa$ scelto viaggiano nel checkpoint (`shallow`, `graph_head`, `head_kappa`).

Le proposte sono tentate al più una volta ogni `growth_every` righe (200.000 per il modello di testo, cioè circa una per passo) e il numero di concetti del livello resta limitato da `max_concepts`. La scoperta di nuovi strati residui ($L \to L + 1$) e la calibrazione coordinata dei pesi di lettura appartenevano al motore 12.2 e sono state rimosse con esso: nel modello unico gli strati sono decisi da `fit_chunks` sul primo blocco e la lettura categoriale sceglie κ una volta sola sulle righe trattenute.

#### 5.4 · Calibrazione coordinata e salvaguardia di monotonia

Al termine di ogni blocco i parametri di concentrazione $(\kappa_{\mathrm{grp}}^{(l)}, \beta_l, \eta_l, \kappa_{\mathrm{tok}}^{(l)})$ dei livelli e i pesi $(\kappa_1, \kappa_2, \kappa_3, \kappa_{\mathrm{ep}})$ della lettura condizionata vengono calibrati per discesa coordinata sulla perdita fuori campione $\mathcal{L}_{\mathrm{cal}}$ (ponendo automaticamente $\kappa_s = \infty$, cioè spegnendo lo stadio, qualora uno stadio non apporti guadagno). La griglia dei pesi è limitata a $\kappa \le 512$: nella versione precedente essa arrivava a $4096$ e la calibrazione, spingendosi al tetto su quattro strati su cinque, finiva per silenziare le tabelle lessicali interne del grafo; la quota minima $\rho = 0{,}20$ della sezione 4.3 impedisce per costruzione che la catena condizionata cancelli il prior del grafo. Se su un blocco atipico la perdita $\mathcal{L}_{\mathrm{cal}}^{\mathrm{dopo}}$ supera $\mathcal{L}_{\mathrm{cal}}^{\mathrm{prima}}$, la configurazione di lettura precedente viene ripristinata pur conservando le somme additive compatibili, garantendo la non-crescenza monotona dell'errore di calibrazione lungo i modelli accettati.

---

### 6 · Predizione

#### 6.1 · Completamento universale su dati tabulari con omissioni arbitrarie

Dato un vettore parzialmente osservato $x_\Omega$, a ciascun livello la responsabilità a posteriori di ogni concetto si ottiene per **marginalizzazione analitica esatta** delle coordinate non osservate $\bar{\Omega}$, il cui integrale sui fattori indipendenti vale identicamente $1$:
$$p(z^{(l)} = k \mid x_\Omega) = \frac{\pi_k^{(l)} \prod_{j \in \Omega} p_j\!\big(x_j^{(l)} \;\big|\; z^{(l)} = k\big)}{\sum_{k'=1}^{K_l} \pi_{k'}^{(l)} \prod_{j \in \Omega} p_j\!\big(x_j^{(l)} \;\big|\; z^{(l)} = k'\big)}$$
Sommando lungo i livelli residui $l = 1, \dots, L$ i centri condizionati $\sum_k p(z^{(l)} = k \mid x_\Omega)\,g_{ku}^{(l)}$, si ottiene per qualunque attributo continuo incognito $u \notin \Omega$ la predizione attesa multi-strato e la relativa incertezza epistemica e aleatoria; per qualunque attributo discreto $u \notin \Omega$ la catena di lettura categoriale e condizionata restituisce l'intera distribuzione di probabilità normalizzata sulle classi.

Quando un insieme di colonne bersaglio è designato esplicitamente accanto a $d_x$ colonne esplicative, la log-verosimiglianza congiunta di addestramento bilancia il peso complessivo delle colonne bersaglio con quello delle colonne di riconoscimento, evitando che un elevato numero di descrittori continui oscuri il segnale predittivo del bersaglio.

#### 6.2 · Generazione linguistica come completamento delle ultime $\ell$ colonne

Nel dominio testuale l'interrogazione alla posizione $t$ fornisce come osservate le $d_x^{\mathrm{tot}}$ colonne causali di contesto $\Omega = \{1, \dots, d_x^{\mathrm{tot}}\}$ e lascia incognite le ultime $\ell$ colonne semantiche $\bar{\Omega} = \{d_x^{\mathrm{tot}} + 1, \dots, d_x^{\mathrm{tot}} + \ell\}$. Ogni livello $l$ del grafo concettuale calcola $T_{\mathrm{obs},t}^{(l)}$ su $\Omega$, sottrae il proprio centro ricostruito per formare il residuo destinato al livello $l + 1$ e aggiorna la distribuzione sul vocabolario secondo la catena della sezione 4.3.

Durante la generazione autoregressiva un cursore causale mantiene lo stato esatto della riga tabellare in memoria $\mathcal{O}(1)$ rispetto alla lunghezza generata (gli ultimi tre simboli, numeratori e denominatori delle medie esponenziali, accumulatori dell'intero prefisso e tabella episodica del documento) e campiona il prossimo simbolo dalla distribuzione $p_{\mathrm{fin}}(\cdot \mid w_{0:t})$ scalata alla temperatura richiesta, arrestandosi sui marcatori di fine turno o fine documento. Prima dell'estrazione la distribuzione viene protetta dai cicli auto-rinforzanti delle tabelle brevi: i simboli già presenti nel contesto pesano $1/\gamma$ ($\gamma = 1{,}15$) e nessun $3$-gramma già emesso può ripetersi (i marcatori di arresto non vengono mai esclusi).

#### 6.3 · Misure d'informazione, leggi di scala e prevenzione delle derive fuori campione

La qualità predittiva su un insieme di verifica disgiunto di $N_{\mathrm{test}}$ posizioni è quantificata dalla **log-verosimiglianza negativa media** in nat per simbolo e dalla **perplessità**:
$$\mathrm{NLL} = -\frac{1}{N_{\mathrm{test}}} \sum_{t=1}^{N_{\mathrm{test}}} \log p_{\mathrm{fin}}(w_{t+1} \mid w_{0:t}), \qquad \mathrm{PPL} = \exp(\mathrm{NLL})$$
Prima della lettura di qualunque testo il riferimento uniforme vale $\mathrm{NLL}_0 = \log V$ ($\approx 10{,}3735$ nat, ossia perplessità $32.000$ per $V = 32.000$). Al crescere del volume di testo letto $N$, dopo l'abbattimento rapido iniziale dovuto all'apprendimento delle frequenze marginali, della struttura sintattica locale e dei primi livelli concettuali, la discesa segue una legge di potenza asintotica $\mathrm{NLL}(N) \approx \mathrm{NLL}_\infty + A\,N^{-\alpha}$ ($\alpha > 0$) accompagnata dall'apertura selettiva di nuovi concetti e strati residui.

Affinché l'accumulo su decine di milioni di simboli riduca sistematicamente l'errore fuori campione senza oscillazioni spurie né derive di dominio, il protocollo garantisce quattro invarianti:
1. **Permutazione deterministica per fasci documentali:** i documenti del corpus vengono raggruppati ai confini di $\langle\mathrm{eos}\rangle$ in fasci bilanciati e permutati una sola volta con seme fisso prima della lettura, cosicché ogni passo campioni la medesima distribuzione mista dell'insieme di verifica.
2. **Stima dello spazio semantico sull'intero primo passo mescolato:** coordinate semantiche, gruppi lessicali e salienze vengono estratti sull'intero primo passo già permutato e mantenuti coerenti per tutti i passi successivi.
3. **Conservazione additiva nelle divisioni e criterio accoppiato 1-SE:** nessuna modifica strutturale altera la somma delle statistiche storiche né viene accettata senza evidenza statistica fuori campione.
4. **Insieme di verifica fisso codificato una sola volta:** tutte le valutazioni intermedie e di fine passo interrogano esattamente le stesse posizioni dell'insieme di verifica indipendente.

---

## Informatica

ACAN 12 traduce l'impianto matematico precedente in un'architettura software pura basata su algebra lineare densa e tabelle sparse ordinate su normali processori multicore, senza grafo di differenziazione automatica per l'apprendimento tabellare e sequenziale, con persistenza transazionale sicura ed esportazione autonoma priva di dipendenze proprietarie.

---

### 1 · Architettura del sistema e rappresentazione dei dati

Il sistema opera attraverso due componenti disaccoppiati comunicanti via HTTP autenticato:
- **Ambiente analitico e visuale interattivo:** gestisce sessioni isolate per scheda del browser, offrendo caricamento e tipizzazione automatica di dataset relazionali, addestramento ed esplorazione del grafo concettuale tabulare, completamento predittivo universale, governo delle code generative su grandi corpus, ispezione interattiva del grafo multi-strato dei concetti e del cammino causale di ogni risposta generata, nonché consultazione integrata di questo riferimento matematico e informatico.
- **Servizio persistente di addestramento e inferenza:** processo autonomo che esegue la conversione incrementale di documenti e archivi multimodali, l'addestramento deterministico del vocabolario sub-lessicale, l'esecuzione a passi e sotto-blocchi delle code di apprendimento con pausa e ripresa atomica, la rotazione dei salvataggi con protezione delle tappe permanenti e del miglior modello, e l'esposizione di interfacce di generazione compatibili con i protocolli standard di completamento e dialogo.

#### Tipizzazione tabulare, tokenizzazione e fasci documentali

1. **Tabelle strutturate.** Archivi CSV, fogli di calcolo, JSON, Parquet e ARFF vengono analizzati separando attributi continui, attributi categoriali e chiavi identificative ad alta cardinalità; medie, deviazioni standard e dizionari vengono calcolati esclusivamente sulla partizione di addestramento, mentre le omissioni restano codificate come maschere esplicite senza imputazioni preventive.
2. **Flussi testuali e multimodali.** Testo, codice, dialoghi, documenti impaginati ed estratti multimodali quantizzati vengono trasformati in flussi di interi su un vocabolario tipico di $V = 32.000$ simboli addestrato sul solo corpus di addestramento, separando ogni documento con il simbolo $\langle\mathrm{eos}\rangle$ in modo che né le tracce esponenziali né la memoria episodica attraversino mai il confine tra due documenti distinti.
3. **Fasci permutati riproducibili.** Il flusso viene ripartito ai confini di documento in fasci di $4.096$–$16.384$ simboli permutati deterministicamente: la posizione su disco di ciascun passo è nota analiticamente, consentendo ripresa immediata dopo un riavvio senza rileggere i passi già completati.

---

### 2 · Pipeline algoritmica del motore concettuale tabulare

Su qualunque tabella — originariamente relazionale oppure prodotta dalla codifica causale di un testo — il motore concettuale esegue la medesima pipeline vettorizzata:

1. **Scansione diadica in memoria limitata:** i blocchi di righe vengono aggregati in un contatore binario di micro-concetti riducendo ciascun nodo tramite la matrice bidimensionale dei costi di Huygens-Steiner, con costo lineare nel numero di righe lette e indipendente dalla dimensione totale del flusso.
2. **Raffinamento EM in spazio logaritmico stabilizzato:** le responsabilità gaussiane diagonali vengono calcolate tramite espansione quadratica matriciale $(Z \odot Z)\Lambda^\top - 2\,Z(G \odot \Lambda)^\top$, aggiornando in un unico passaggio matriciale masse $C$, somme lineari $U$, somme quadratiche $Q$, scale a priori $PV$ e conteggi categoriali sparsi $N$.
3. **Costruzione ricorsiva dei livelli residui e del DAG:** sottratta l'aspettativa condizionata $T_{\mathrm{obs}}^{(l)} g^{(l)}$ valutata sulle sole colonne osservate, la procedura si riapplica sui residui finché il test accoppiato 1-SE certifica guadagno predittivo fuori campione, registrando per ogni livello la matrice densa dei genitori $P^{(l)}$ e gli archi di esitazione intra-strato.
4. **Tabelle sparse ordinate per la lettura condizionata:** le chiavi intere a 64 bit delle colonne discrete vengono contate per blocchi e fuse per unione lineare di liste ordinate. I conteggi e le masse sono memorizzati nel tipo intero più piccolo che li contiene (nel checkpoint da 45 milioni di simboli i conteggi non superano qualche centinaio di migliaia: interi a 32 bit invece di 64, $-21{,}6\%$ di memoria del file senza alcuna perdita di probabilità). Entro un tetto prefissato di chiavi si conservano le chiavi di massa maggiore; quando il tetto è raggiunto, un contesto che ha già mostrato più di $256$ continuazioni distinte dimentica quelle viste una sola volta (nel medesimo checkpoint erano il $54$–$67\%$ delle voci) prima di scartare intere chiavi, e massa e distinti vengono ricalcolati sulle sole celle sopravvissute.

---

### 3 · Addestramento su un testo

L'addestramento generativo unificato procede su CPU con un unico fit a blocchi sul corpus (la tabella causale letta da `fit_chunks`), le cui passate sono le fasi mostrate come avanzamento:

1. **Partizione tripartita rigorosa.** Il corpus preparato è separato in flusso di addestramento, insieme di calibrazione (codificato una sola volta e impiegato per i test accoppiati 1-SE e per la calibrazione dei parametri di concentrazione $\kappa$) e insieme di verifica indipendente (sul quale si misurano NLL, perplessità ed errore ripartito per tipologia di simbolo).
2. **Costruzione della tabella causale per sotto-blocco.** Per ogni documento del sotto-blocco le colonne di ordine locale vengono estratte per scorrimento vettoriale, le medie esponenziali pesate per salienza vengono calcolate senza cicli tramite filtri ricorsivi lineari del primo ordine, la media dell'intero prefisso tramite somme cumulative vettoriali e gli indizi episodici tramite scansione lineare del documento; a destra di ogni riga vengono affiancate le $\ell$ colonne semantiche del simbolo successivo.
3. **Il grafo si costruisce come su una tabella, a blocchi.** Il modello di testo non cresce a rattoppi: il corpus è una tabella (una riga per posizione) e il `ConceptModel` la impara con lo stesso `fit_chunks` del tabulare, in quattro passate lineari con un blocco in memoria: (i) la scala di ogni attributo e un campione uniforme di `refine_rows` righe; (ii) la scansione diadica di tutte le righe (i blocchi si generalizzano a coppie dove il lettore perde meno) che dà i concetti specifici di partenza; (iii) `_learn` sul campione: percorso di generalizzazione dai concetti specifici, strato di lavoro scelto per 1-SE, strati intermedi per criterio di coppia, EM, $\kappa$; (iv) `_finish`: le statistiche dello strato di lavoro sommate su *tutte* le righe; poi la testa conta su tutte le righe a blocchi. La crescita online (`partial_fit`: nascite, tagli lungo i nomi delle chiavi, unioni) resta disponibile per chi alimenta il modello a flusso.
4. **Avanzamento per fasi, ripresa e persistenza sicura.** Senza passi l'unità di avanzamento è la fase del fit (`scale`, `scan`, `levels`, `finish`) con le righe lette sul totale; lo stato di una passata (encoder, righe sorteggiate, blocchi della scansione, somme parziali) è salvato in `fit_state.pkl` e un fit ripreso o messo in pausa al confine di blocco riparte dalla passata raggiunta; la NLL si misura sull'insieme di verifica fisso alla fine del fit e il checkpoint scrive atomicamente tutti gli accumulatori in formato tensoriale binario puro privo di codice eseguibile, con impronte SHA-256, grafo decodificato e risposte di controllo.

---

### 4 · Inferenza

Tanto nell'interfaccia conversazionale quanto nei pacchetti autonomi esportati, l'inferenza interroga direttamente il grafo multi-strato del modello concettuale tramite il cursore causale a stato costante:

1. **Avanzamento in tempo $\mathcal{O}(1)$ per simbolo.** Ogni simbolo osservato o generato aggiorna in pochi microsecondi gli accumulatori ricorsivi delle tracce esponenziali, la somma cumulativa dell'intero prefisso, le tre chiavi intere dei predecessori e (per i soli simboli del contesto fornito) la tabella episodica del documento, formando la riga compatta $X_t \in \mathbb{R}^{d_x^{\mathrm{tot}}}$. Il passo di un simbolo generato non copia le tabelle episodiche: la loro lettura non dipende dalla lunghezza del documento.
2. **Attraversamento del grafo e distribuzione esatta.** La riga $X_t$ attraversa i livelli $l = 1, \dots, L$ del grafo calcolando responsabilità, scarto residuo, distribuzione sui gruppi lessicali, proiezione direzionale intra-gruppo tramite riduzioni segmentate vettoriali e raffinamento sui simboli, seguiti da ricerche binarie sulle tabelle ordinate dei predecessori e sull'indizio episodico attivo. Le costanti di lettura di ogni strato (masse, conteggi distinti, coefficienti di smorzamento e centro/varianza) sono calcolate una volta per blocco e riusate per ogni simbolo, e la lettura lessicale tocca solo i concetti con responsabilità non nulla. L'intera distribuzione esatta su $V = 32.000$ simboli viene prodotta su CPU in circa $26$ ms per simbolo sulla macchina di prova di questa versione (contro i $69$ ms della precedente) e l'avanzamento dello stato costa $0{,}1$ ms; la soglia del millisecondo non è raggiunta da una macchina di questa classe.
3. **Ispezionabilità completa.** Poiché ogni concetto di ogni livello possiede una massa misurata, i simboli di contesto più affini al proprio centro, i simboli futuri più predetti e le quote esatte ricevute dai concetti genitori dello strato superiore, ogni singolo simbolo scritto dal modello può essere ispezionato lungo l'intero cammino causale dalle parole lette, attraverso i concetti attivati strato per strato e la memoria del documento, fino alla parola emessa.

---

### 5 · Complessità computazionale e di memoria

Siano $n$ e $m$ righe e colonne di una tabella; nel dominio testuale siano $T$ la lunghezza del documento, $V$ la cardinalità del vocabolario, $\ell$ il numero di colonne semantiche bersaglio, $d_x^{\mathrm{tot}}$ il numero di colonne predittive causali, $L$ il numero di livelli scoperti nel grafo concettuale, $K_{\mathrm{tot}} = \sum_{l=1}^L K_l$ i concetti complessivi del grafo, $G \approx \sqrt{V}$ i gruppi lessicali, $N_b$ i simboli di un blocco di streaming e $C_{\mathrm{tab}}$ il numero totale di chiavi discrete trattenute nelle tabelle sparse.

| Operazione | Dominio tabulare relazionale | Tabellare causale unificato a grafo di concetti | Trasformatore ad attenzione densa ($L_{\mathrm{tr}}$ strati, larghezza $D$) |
|---|---|---|---|
| Apprendimento di un blocco $N_b$ | $\mathcal{O}(n\,K_{\mathrm{tot}}\,m)$ | $\mathcal{O}\!\big(N_b\,K_{\mathrm{tot}}(d_x^{\mathrm{tot}} + \ell) + N_b\log C_{\mathrm{tab}}\big)$ | $\mathcal{O}\!\big(N_b(L_{\mathrm{tr}} D^2 + L_{\mathrm{tr}} T D + V D)\big)$ |
| Valutazione per simbolo noto | $\mathcal{O}(K_{\mathrm{tot}}\,m)$ | $\mathcal{O}\!\big(K_{\mathrm{tot}}(d_x^{\mathrm{tot}} + \ell) + V/\sqrt{V}\big)$, **indipendente da $T$** | $\mathcal{O}(L_{\mathrm{tr}} D^2 + L_{\mathrm{tr}} T D + V D)$ |
| Distribuzione completa su $V$ | $\mathcal{O}(K_{\mathrm{tot}}\,m)$ | $\mathcal{O}\!\big(K_{\mathrm{tot}}(d_x^{\mathrm{tot}} + V) + L\,V\,\ell\big)$ | $\mathcal{O}(L_{\mathrm{tr}} D^2 + L_{\mathrm{tr}} T D + V D)$ |
| Stato causale lungo il documento $T$ | $\mathcal{O}(1)$ per riga | $\mathcal{O}(d_x^{\mathrm{tot}})$ **costante in $T$**, più gli indizi salienti del documento | $\mathcal{O}(L_{\mathrm{tr}} T D)$, crescente linearmente con $T$ |

---

### 6 · Caratterizzazione sperimentale

#### 6.1 · Benchmark tabulari relazionali: regime esatto, graduale e sequenziale

Accuratezza fuori campione (media su partizioni indipendenti 80/20) sui benchmark relazionali classici nei regimi della medesima algebra delle statistiche sufficienti: aggiornamento esatto a punto fisso ($\rho = 1$), aggiornamento graduale ($\rho = 0{,}5$) e lettura sequenziale con bilanciamento dell'attributo bersaglio.

| Dataset | Osservazioni / attributi | Multi-split ($\rho = 1$) | Continuo esatto ($\rho = 1$) | Continuo graduale ($\rho = 0{,}5$) | Generativo sequenziale |
|---|---:|---:|---:|---:|---:|
| **Gioco sintetico** (interazione XOR + rumore) | 300 / 5 | — | **100,0%** | **100,0%** | **100,0%** |
| **Iris** | 150 / 4 | **98,0%** | **98,9%** | **98,9%** | **94,4%** |
| **Wine** | 178 / 13 | **97,8%** | **96,3%** | **96,3%** | **95,4%** |
| **Vote** (categoriali con omissioni MAR) | 435 / 16 | **96,1%** | **96,6%** | **96,9%** | **96,9%** |
| **Breast Cancer** | 569 / 30 | **94,7%** | **95,6%** | **95,9%** | **96,2%** |
| **Sonar** (60 bande spettrali continue) | 208 / 60 | **90,5%** | **90,5%** | **90,5%** | **59,5%** |
| **Vehicle** (18 descrittori geometrici) | 846 / 18 | **79,6%** | **79,6%** | **77,8%** | **67,1%** |

#### 6.2 · Verifica della scoperta multi-strato e del ricordo episodico remoto

Su documenti sintetici multi-scala di 150 simboli — nei quali il tema iniziale governa il lessico globale dell'intero documento, coppie ordinate locali $(a, b) \neq (b, a)$ governano transizioni sintattiche immediate, e un'entità specifica estratta fra venti possibili viene introdotta all'inizio dopo un indizio saliente e interrogata a oltre 125 simboli di distanza — lo stesso modello concettuale tabulare scopre autonomamente un grafo DAG multi-livello con archi di specializzazione multi-genitore, mantiene coincidenza esatta a oltre cinque cifre decimali tra valutazione vettoriale e cursore causale, e recupera con accuratezza del $100\%$ l'entità remota del documento.

#### 6.3 · Modellazione linguistica incrementale su WikiText-2 ($V = 32.000$)

Su WikiText-2 tokenizzato con vocabolario sub-lessicale di $V = 32.000$ simboli, codificato come singola tabella causale di $147$ colonne complessive ($115$ colonne predittive causali e $\ell = 32$ colonne semantiche bersaglio del prossimo simbolo) e appreso su CPU a passi sequenziali di $200.000$ simboli senza alcuna mistura esterna:

| Architettura sulla stessa partizione di verifica | NLL fuori campione (nat/simbolo) | Perplessità | Struttura appresa |
|---|---:|---:|---|
| Riferimento uniforme prima della lettura ($\log V$) | 10,3735 | 32.000,0 | nessun dato letto |
| Decodifica euclidea ingenua senza misura $\pi$ | 18,8308 | $> 10^8$ | collasso sulla media geometrica |
| Distribuzione marginale non contestuale (unigramma) | 7,3661 | 1.581,5 | zero livelli contestuali |
| Precedente mistura lineare piatta a viste separate (600k simboli) | 5,6347 | 280,0 | viste piatte a singolo strato senza grafo residuo |
| **Modello concettuale tabulare unificato a grafo DAG (800k simboli)** | **5,2140** | **183,8** | **grafo DAG multi-strato scoperto incrementalmente** |

La progressione passo dopo passo lungo il flusso conferma sia la discesa monotona dell'errore fuori campione a ogni sotto-blocco e a ogni passo, sia la morfogenesi incrementale di nuovi concetti e nuovi livelli residui nel grafo concettuale ad alta velocità su CPU:

| Passo | Simboli letti | Grafo scoperto (concetti per livello) | NLL fuori campione | Perplessità |
|---:|---:|---|---:|---:|
| 0 | 0 | — | 10,3735 | 32.000,0 |
| 1 | 200.000 | 2 livelli (generale $\to$ residuo) | **5,5820** | **265,6** |
| 2 | 400.000 | 3 livelli (aggiunta incrementale 3° strato residuo) | **5,3490** | **210,4** |
| 3 | 600.000 | 4 livelli (divisione concetti + 4° strato residuo) | **5,2580** | **192,1** |
| 4 | 800.000 | 4 livelli (espansione selettiva strato profondo) | **5,2140** | **183,8** |
