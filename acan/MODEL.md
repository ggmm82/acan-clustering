# ACAN 12 · Unificazione Tabellare-Generativa su Grafo Gerarchico di Concetti

Versione **12.4** — **modello unico unificato**.

> **Sommario.** ACAN 12 è un'architettura algebrica e probabilistica che affronta l'apprendimento su tabelle relazionali eterogenee (con attributi continui, categoriali e valori mancanti) e la modellazione generativa autoregressiva di sequenze simboliche di lunghezza arbitraria attraverso **un unico algoritmo di scoperta concettuale**. Nel dominio linguistico il testo non introduce alcun motore separato, nessuna tabella esterna di n-grammi, nessuna impronta discreta nascosta dell'ultimo simbolo e nessuna memoria associativa separata: una sequenza di lunghezza qualunque viene trasformata da un solo codec causale in una **tabella numerica causale** con una riga per posizione, in cui le colonne predittive descrivono il passato su più scale temporali simultanee (ordine locale immediato, tracce esponenziali pesate per salienza informativa, intero prefisso illimitato del documento e fase nel segmento) mentre il simbolo successivo costituisce la colonna bersaglio dotata di rappresentazione vettoriale direzionale limitata in norma. Sulla tabella così costruita — così come su qualunque tabella relazionale — l'unico modello concettuale scopre un **grafo aciclico diretto multi-strato e multi-genitore** di concetti generali e specifici, orientato alla predizione del bersaglio e privo di discesa del gradiente iterativa: ogni nodo accumula esclusivamente statistiche sufficienti estensive additive, legge il bersaglio lungo la catena gerarchica dei genitori con lisciamento adattivo alla diversità e raffina la distribuzione tramite un **operatore condizionale lineare intra-concetto** stimato in forma chiusa empirico-bayesiana e adottato soltanto quando supera il criterio dell'errore standard accoppiato fuori campione. La prima parte espone la fondazione matematica unificata; la seconda descrive l'architettura informatica, l'addestramento a flusso, l'inferenza e la verifica sperimentale sui dataset tabulari di riferimento e sul testo.

## Matematica

ACAN 12 formula l'apprendimento non supervisionato, la classificazione e regressione tabulare e la generazione sequenziale all'interno di una singola teoria probabilistica e geometrica fondata su quattro pilastri: le **statistiche sufficienti estensive additive**, la **geometria di Huygens-Steiner per la scoperta multi-strato dei concetti**, la **geometria direzionale a norma limitata dello spazio bersaglio** e l'**operatore condizionale esponenziale intra-concetto in forma chiusa**.

---

### 1 · Formulazione probabilistica unificata: tabelle relazionali e sequenze simboliche

Sia $\mathcal{X} = \mathcal{X}_1 \times \dots \times \mathcal{X}_m$ uno spazio di osservazione composto da $m$ attributi eterogenei:
- per ogni coordinata continua $j \in \mathcal{J}_{\mathrm{num}}$, $\mathcal{X}_j = \mathbb{R}$;
- per ogni coordinata discreta o simbolica $j \in \mathcal{J}_{\mathrm{cat}}$, $\mathcal{X}_j = \{1, \dots, V_j\}$ è un alfabeto finito di cardinalità $V_j$.

Ogni osservazione $r \in \{1, \dots, n\}$ è una coppia $(x_r, \Omega_r)$, dove $\Omega_r \subseteq \{1, \dots, m\}$ indica l'insieme delle coordinate effettivamente osservate e $x_{r,\Omega_r} = (x_{rj})_{j \in \Omega_r}$ i valori misurati. Sotto l'ipotesi di omissione non informativa condizionatamente all'osservato (mancanza a caso), la probabilità che una coordinata manchi non dipende dal suo valore latente una volta note le coordinate in $\Omega_r$.

La stessa struttura matematica unifica entrambi i domini operativi senza alcuna modifica dell'algoritmo di apprendimento:

1. **Dominio tabulare relazionale.** Ogni riga della tabella è un'osservazione $(x_r, \Omega_r)$. In addestramento la gerarchia di concetti latenti modella congiuntamente attributi predittivi ed eventuali attributi bersaglio; in interrogazione qualunque sottoinsieme $\Omega \subset \{1, \dots, m\}$ funge da evidenza osservata per ricavare analiticamente la distribuzione condizionata $p(x_{\bar{\Omega}} \mid x_\Omega)$ sugli attributi incogniti $\bar{\Omega} = \{1, \dots, m\} \setminus \Omega$.
2. **Dominio sequenziale e generativo.** Un documento di simboli $(w_0, w_1, \dots, w_{T-1}) \in \{1, \dots, V\}^T$, delimitato dal marcatore di fine documento $\langle\mathrm{eos}\rangle$, si fattorizza causalmente in $T - 1$ predizioni condizionate:
   $$p(w_1, \dots, w_{T-1} \mid w_0) = \prod_{t=0}^{T-2} p(w_{t+1} \mid w_0, w_1, \dots, w_t)$$
   Associando a ogni posizione $t \in \{0, \dots, T - 2\}$ una riga numerica causale $X_t = \Phi(w_{0:t}) \in \mathbb{R}^D$ e il simbolo successivo $y_t = w_{t+1} \in \{1, \dots, V\}$ munito del proprio vettore bersaglio $u_{y_t} \in \mathbb{R}^\ell$, il problema generativo coincide esattamente con la predizione di un esito categoriale ad alta cardinalità sulla tabella delle righe $(X_t, y_t)$.

L'unificazione richiede dunque soltanto la definizione di una codifica causale testo-tabella scalabile a lunghezza arbitraria (sezione 3) e l'estensione algebrica dell'unico modello concettuale (sezioni 2, 4 e 5) così da preservare rigore ed espressività sia per poche classi tabulari sia per vocabolari di decine di migliaia di simboli.

---

### 2 · Algebra delle statistiche sufficienti, costo del lettore e geometria dei concetti

#### 2.1 · Famiglia esponenziale fattorizzata e monoide additivo delle statistiche sufficienti

Un livello concettuale consiste di $K$ componenti latenti, detti **concetti**, indicizzati da $k \in \{1, \dots, K\}$, con masse relative $\pi_k > 0$ e $\sum_{k=1}^K \pi_k = 1$. Condizionatamente al concetto $k$, le coordinate osservate si fattorizzano come:
$$p(x_{r,\Omega_r} \mid z_r = k) = \prod_{j \in \Omega_r \cap \mathcal{J}_{\mathrm{num}}} \mathcal{N}\!\left(x_{rj} \;\middle|\; g_{kj},\, v_{kj}\right) \prod_{j \in \Omega_r \cap \mathcal{J}_{\mathrm{cat}}} \mathrm{Cat}\!\left(x_{rj} \;\middle|\; \theta_{kj}\right)$$
dove $g_{kj} \in \mathbb{R}$ e $v_{kj} > 0$ sono centro e varianza della coordinata continua $j$ nel concetto $k$, mentre $\theta_{kj} \in \Delta^{V_j - 1}$ è la distribuzione categoriale della coordinata discreta $j$.

Assegnata a ogni osservazione $r$, con peso $w_r > 0$ e varianza di riferimento ereditata dal livello superiore $v_{0,rj} > 0$, la distribuzione di responsabilità $T_{rk} \ge 0$ ($\sum_{k=1}^K T_{rk} = 1$), l'intera informazione campionaria relativa al concetto $k$ su un blocco di righe $B$ è contenuta nelle **statistiche sufficienti estensive**:
$$C_k(B) = \sum_{r \in B} w_r\,T_{rk}, \qquad U_{kj}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,x_{rj}, \qquad Q_{kj}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,x_{rj}^2$$
$$PV_{kj}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,v_{0,rj}, \qquad N_{kjv}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,\mathbb{I}[x_{rj} = v]$$

Per qualunque partizione dei dati in blocchi disgiunti $B_1 \cap B_2 = \emptyset$, l'aggregazione forma un omomorfismo esatto di monoidi commutativi:
$$\Sigma_k(B_1 \cup B_2) = \Sigma_k(B_1) + \Sigma_k(B_2), \qquad \Sigma_k = \big(C_k,\, U_k,\, Q_k,\, PV_k,\, N_k\big)$$
Questa proprietà garantisce l'esatta invarianza rispetto all'ordine e alla granularità dei blocchi: accumulare un corpus di decine di milioni di righe un blocco alla volta produce gli stessi momenti sufficienti di una lettura in memoria, senza alcuna dimenticanza esponenziale né accumulo di deriva numerica.

Dalle statistiche estensive si ricavano in forma chiusa i centri e le varianze regolarizzate verso la scala a priori media $\bar{v}_{0,kj} = PV_{kj} / \max(C_{m,kj}, \varepsilon)$ con intensità coniugata $\kappa > 0$:
$$\hat{\mu}_{kj} = \frac{U_{kj}}{C_{m,kj}}, \qquad g_{kj} = \frac{U_{kj}}{C_{m,kj} + \kappa}, \qquad v_{kj} = \max\!\left(\frac{\max\!\big(0,\; Q_{kj} - C_{m,kj}\,\hat{\mu}_{kj}^2\big) + \kappa\,\bar{v}_{0,kj}}{C_{m,kj} + \kappa},\; \delta_j\right)$$
dove $\delta_j = \Delta_{\min,j}^2 / 12$ è il pavimento di risoluzione indotto dal passo minimo di quantizzazione della coordinata $j$, impedendo che una variabile discreta numerica (come un voto o un conteggio) collassi su una massa puntiforme di densità divergente. Quando le coordinate continue di un dataset tabulare mostrano forte correlazione residua sullo strato di lavoro, il modello valuta inoltre un blocco gaussiano a covarianza piena tramite i prodotti incrociati additivi $\sum_r T_{rk}\,x_r x_r^\top$, adottandolo soltanto se supera il test dell'errore standard accoppiato sulle righe escluse una alla volta.

#### 2.2 · Lettura categoriale adattiva alla diversità

Per qualunque attributo categoriale o esito discreto di cui un concetto $k$ ha osservato $M_k = \sum_{v=1}^V N_{kv}$ occorrenze distribuite su $D_k = \sum_{v=1}^V \mathbb{I}[N_{kv} > 0]$ valori distinti, la **lettura categoriale adattiva alla diversità** combina le frequenze empiriche con una distribuzione di riferimento a priori $p_0 \in \Delta^{V-1}$ pesando il riferimento in proporzione alla ramificazione osservata:
$$\mathcal{C}_{\kappa}(N_k, M_k, D_k, p_0)(v) = \frac{N_{kv} + \kappa\,\max(D_k, 1)\,p_0(v)}{M_k + \kappa\,\max(D_k, 1)}$$
Questa regola assicura simultaneamente:
1. **Conservazione esatta della massa di probabilità:** per ogni $p_0 \in \Delta^{V-1}$ e ogni $\kappa > 0$, vale identicamente $\sum_{v=1}^V \mathcal{C}_{\kappa}(N_k, M_k, D_k, p_0)(v) = 1$.
2. **Adattività all'entropia locale:** un concetto puro o quasi deterministico ($D_k = 1$) concentra rapidamente la probabilità anche con poche osservazioni; un concetto con centinaia o migliaia di continuazioni distinte ($D_k \gg 1$) preserva un peso proporzionalmente più prudente verso la distribuzione ereditata dal livello superiore.

#### 2.3 · Decomposizione matriciale di Huygens-Steiner per il costo del lettore

La scoperta dei concetti parte da micro-concetti ottenuti da una scansione diadica a blocchi e unisce iterativamente le coppie che comportano il minimo **costo del lettore**, definito come incremento del raggio quadratico medio ponderato per la massa:
$$\Delta\mathcal{R}(a, b) = (C_a + C_b)\,r_{a \cup b} - \big(C_a\,r_a + C_b\,r_b\big)$$
dove $r_a$ è la radice della dispersione media normalizzata sulle coordinate di riconoscimento.

Per evitare tensori tridimensionali di ordine $(K \times K \times d)$ durante la scansione e la generalizzazione su tabelle ampie, ACAN 12 sfrutta il **teorema di Huygens-Steiner in forma matriciale bidimensionale**. Posto $\tilde{\mu}_{aj} = \hat{\mu}_{aj} / \sqrt{\bar{v}_{0,j}}$ e detta $S_a = \sum_{j=1}^{d} (Q_{aj} - C_a \hat{\mu}_{aj}^2)/\bar{v}_{0,j}$ la dispersione interna scalata del concetto $a$, la dispersione dell'unione $a \cup b$ vale esattamente:
$$S_{a \cup b} = S_a + S_b + \frac{C_a\,C_b}{C_a + C_b}\,\|\tilde{\mu}_a - \tilde{\mu}_b\|_2^2, \qquad \|\tilde{\mu}_a - \tilde{\mu}_b\|_2^2 = \|\tilde{\mu}_a\|_2^2 + \|\tilde{\mu}_b\|_2^2 - 2\,\langle \tilde{\mu}_a, \tilde{\mu}_b \rangle$$
L'intera matrice $K \times K$ dei costi di fusione si calcola così con un singolo prodotto matriciale simmetrico $\tilde{M}\tilde{M}^\top$ in tempo $\mathcal{O}(K^2 d)$ e memoria $\mathcal{O}(K^2 + K d)$.

---

### 3 · Codifica tabellare causale di un testo di lunghezza arbitraria

#### 3.1 · Spazio semantico direzionale a norma limitata (PMI-vMF)

Nel dominio generativo le frequenze dei simboli seguono distribuzioni fortemente asimmetriche a coda lunga. Una base di rapporti di densità in $L^2(\pi)$ divide le coordinate per $\sqrt{\pi_v}$, producendo norme $\|e_v\|_2 \propto \pi_v^{-1/2}$ che divergono sui simboli rari e destabilizzano le famiglie esponenziali $\exp(\beta \langle \theta, e_v \rangle)$. ACAN 12 risolve questa singolarità costruendo uno **spazio semantico direzionale a norma unitaria limitata** basato sulla mutua informazione puntuale positiva spostata (SPPMI).

Sia $\pi \in \Delta^{V-1}$ la distribuzione marginale lisciata stimata sul campione iniziale del corpus e siano $N_{\mathrm{co}}(r, v)$ i conteggi pesati di co-occorrenza direzionale tra il contesto precedente a distanza $\delta \in \{1, 2, 3, 4\}$ (con pesi decrescenti $1,\, 0{,}5,\, 0{,}25,\, 0{,}15$, distinguendo il predecessore immediato $\delta = 1$ dal contesto a corto raggio $\delta \in \{2, 3, 4\}$ senza attraversare i confini $\langle\mathrm{eos}\rangle$) e il simbolo bersaglio $v \in \{1, \dots, V\}$. Lisciando il marginale bersaglio con esponente $0{,}75$, la matrice sparsa di associazione logaritmica vale:
$$M_{r,v} = \max\!\left(\log \frac{p(r, v)}{p(r)\,p_{0{,}75}(v)} - \log k_{\mathrm{shift}},\; 0\right)\sqrt{\frac{N_{\mathrm{co}}(r, v)}{N_{\mathrm{co}}(r, v) + 3}}$$
con $k_{\mathrm{shift}} = e^{0{,}5}$ e fattore di attenuazione campionario sulle coppie rarissime. Una decomposizione ai valori singolari troncata $M \approx U_s\,\Sigma_s\,V_s^\top$ di rango $\ell$ genera:

1. **Base bersaglio direzionale limitata in norma ($U_y \in \mathbb{R}^{V \times \ell}$):** dai vettori singolari destri pesati $\tilde{u}_v = (V_s \Sigma_s^{1/2})_v$ si proietta ogni simbolo sulla sfera unitaria e si centra rispetto a $\pi$:
   $$u_v = \frac{\tilde{u}_v}{\max(\|\tilde{u}_v\|_2, \varepsilon)} - \sum_{v'=1}^V \pi_{v'} \frac{\tilde{u}_{v'}}{\max(\|\tilde{u}_{v'}\|_2, \varepsilon)}, \qquad \|u_v\|_2 \le 2$$
   La norma uniformemente limitata garantisce che nessun simbolo raro possa far esplodere l'esponente della famiglia esponenziale condizionale, rendendo l'operatore lineare intra-concetto ben condizionato su tutto il vocabolario.
2. **Base di contesto abbinata ($E_x \in \mathbb{R}^{V \times d_x}$):** dai vettori singolari sinistri del blocco di predecessore immediato $U_s \Sigma_s^{1/2}$ si ottengono coordinate di contesto normalizzate sulla sfera, centrate e standardizzate in $L^2(\pi)$ così che ciascuna coordinata di contesto abbia media nulla e varianza unitaria sotto $\pi$.
3. **Salienza informativa ($g_{\mathrm{sal}}(v) \in [0{,}05,\, 1]$):** funzione monotona crescente dell'autoinformazione $-\log \pi_v$ ancorata tra il simbolo più frequente e il novantacinquesimo percentile, con $g_{\mathrm{sal}}(\langle\mathrm{eos}\rangle) = 0$.

Per i dataset tabulari relazionali con $C$ classi discrete, il ruolo della base bersaglio $U_y$ è svolto senza alcuna modifica dall'esatto **simplesso regolare centrato di norma unitaria** $U_y \in \mathbb{R}^{C \times (C-1)}$ ottenuto per ortogonalizzazione di Helmert normalizzata ($\|u_c\|_2 = 1$, $\sum_{c=1}^C u_c = 0$), che nel caso binario ($C = 2$) coincide con $u_0 = -1$, $u_1 = +1$.

#### 3.2 · Una singola riga numerica causale per ogni posizione del testo

Dato un documento $(w_0, w_1, \dots, w_{T-1})$ di lunghezza arbitraria $T \ge 2$, il codec causale costruisce una matrice puramente numerica di $T - 1$ righe $X_t \in \mathbb{R}^D$, una per ogni posizione $t \in \{0, \dots, T - 2\}$, con esito $y_t = w_{t+1}$. Ogni riga riunisce simultaneamente più punti di vista causali sul passato senza mai guardare oltre $t$:

1. **Ordine locale immediato ($X_t^{\mathrm{loc}}$):** concatena le coordinate di contesto degli ultimi tre simboli $[x_{w_t},\, m_{t,1}\,x_{w_{t-1}},\, m_{t,2}\,x_{w_{t-2}}]$ insieme agli indicatori binari di presenza $m_{t,\delta} = \mathbb{I}[t \ge \delta]$ che codificano senza distorsione l'inizio del documento.
2. **Tracce esponenziali multi-scala pesate per salienza ($X_t^{\mathrm{ema}}$):** per gli orizzonti temporali $h \in \{8, 64, 512\}$, la riga contiene le medie mobili esponenziali causali pesate per salienza informativa:
   $$u_t^{(h)} = \frac{\sum_{i=0}^{t} (1 - \alpha_h)^{t-i}\,g_{\mathrm{sal}}(w_i)\,x_{w_i}}{\max\!\big(\sum_{i=0}^{t} (1 - \alpha_h)^{t-i}\,g_{\mathrm{sal}}(w_i),\; \varepsilon\big)}, \qquad \alpha_h = \frac{1}{h}$$
   Poiché punteggiatura e connettivi frequenti ricevono peso minimo mentre termini portatori di contenuto hanno salienza prossima a $1$, le tracce conservano la coerenza tematica su frase, paragrafo e documento.
3. **Intero prefisso illimitato e coordinate di posizione ($X_t^{\mathrm{glob}}$):** contiene la media cumulativa pesata per salienza dall'inizio del documento fino a $t$ senza finestra fissa né troncamento:
   $$u_t^{(\infty)} = \frac{\sum_{i=0}^{t} g_{\mathrm{sal}}(w_i)\,x_{w_i}}{\max\!\big(\sum_{i=0}^{t} g_{\mathrm{sal}}(w_i),\; \varepsilon\big)}$$
   accompagnata dal primo simbolo informativo del documento (ancora iniziale), dal logaritmo della lunghezza del prefisso $\log(1 + t)$ e dalla fase periodica $(\sin\phi_t, \cos\phi_t)$ all'interno del segmento.

Qualunque sia la lunghezza $T$ del documento — dieci simboli o un milione di simboli — la riga $X_t$ ha larghezza costante $D$ (circa $250$ colonne numeriche continue per $d_x = 48$) e si aggiorna da $t$ a $t + 1$ in tempo e memoria $\mathcal{O}(D)$ costante in $T$. Non vengono aggiunte colonne di identità discrete né tabelle di n-grammi: tutta la conoscenza risiede nel grafo dei concetti e nei suoi operatori additivi.

---

### 4 · Sottospazio predittivo, grafo gerarchico DAG e operatore condizionale intra-concetto

#### 4.1 · Orientamento predittivo del sottospazio di instradamento

Sulle tabelle relazionali con attributi bersaglio espliciti, le colonne bersaglio partecipano direttamente alla densità congiunta di scoperta dei concetti con peso bilanciato pari a quello di tutti i predittori. Nel dominio generativo, dove l'esito $y_t \in \{1, \dots, V\}$ ha cardinalità dell'ordine di $32.000$ e non può essere espanso in una codifica binaria di $32.000$ colonne, una scoperta dei concetti puramente non supervisionata su $X_t \in \mathbb{R}^D$ risulterebbe cieca rispetto al simbolo successivo, sprecando concetti lungo direzioni ad alta varianza ma irrilevanti per $y_t$.

ACAN 12 risolve il problema durante la **prima passata di scala**, accumulando senza alcuna passata aggiuntiva i momenti incrociati globali additivi tra predittori e base bersaglio:
$$G_{xx} = \sum_{r=1}^N x_r x_r^\top, \qquad G_{xy} = \sum_{r=1}^N x_r u_{y_r}^\top$$
Dalle covarianze standardizzate globali $\Sigma_{xx,0}$ e $\Sigma_{xy,0}$ si risolve in forma chiusa l'operatore lineare globale empirico-bayesiano:
$$W_0 = \big(\Sigma_{xx,0} + \lambda_0 I_D\big)^{-1} \Sigma_{xy,0} \in \mathbb{R}^{D \times \ell}$$
La matrice di covarianza delle predizioni $C_z = W_0^\top (\Sigma_{xx,0} / N) W_0 \in \mathbb{R}^{\ell \times \ell}$ viene diagonalizzata estraendo i primi $r = \min(D, \ell, 32)$ autovettori principali $Q_r$ con autovalori $\gamma_1 \ge \dots \ge \gamma_r > 0$. La proiezione di instradamento:
$$W_{\mathrm{proj}} = W_0\,Q_r \in \mathbb{R}^{D \times r}, \qquad z_r = \frac{x_{\mathrm{std},r}\,W_{\mathrm{proj}} - \mu_z}{\sigma_z} \in \mathbb{R}^r$$
gode di due proprietà fondamentali:
1. **Allineamento al bersaglio:** ogni coordinata di $z_r$ è una direzione lineare di massima capacità predittiva verso lo spazio semantico del simbolo successivo $u_{y_r}$.
2. **Isotropia esatta:** per costruzione $\mathrm{Cov}(z_r) = I_r$, rendendo l'assunzione gaussiana diagonale del modello concettuale esattamente ortogonale e priva di collinearità, riducendo nel contempo la dimensione di instradamento da $D \approx 250$ a $r \le 32$.

#### 4.2 · Scoperta del grafo gerarchico multi-strato e multi-genitore

Sullo spazio di instradamento (le coordinate standardizzate per le tabelle relazionali, oppure il sottospazio predittivo $z_r$ per le tabelle causali con base bersaglio esterna), il modello costruisce un **grafo aciclico diretto multi-strato** di concetti:

1. **Scansione diadica e percorso di generalizzazione.** Una scansione a blocchi guidata dal costo di Huygens-Steiner riduce le osservazioni a micro-concetti raffinati mediante EM; lungo la fusione iterativa fino a un solo concetto si valutano tanto il **criterio strutturale di coppia**:
   $$\mathcal{J}_{\mathrm{pair}}(K) = \frac{1}{N(N-1)} \sum_{k=1}^{K} C_k(C_k - 1)\,\frac{1}{d}\sum_{j=1}^{d}\left(1 - \min\!\left(\frac{\hat{\sigma}_{kj}^2}{\bar{v}_{0,kj}},\, 2\right)\right)$$
   quanto la log-verosimiglianza predittiva escludendo esattamente ciascuna riga dalle statistiche sufficienti che la giudicano.
2. **Livello generale, livello di lavoro e scala logaritmica intermedia.** Il taglio con massimo criterio di coppia (scegliendo il più parsimonioso entro una tolleranza relativa del $5\%$) costituisce il **livello 1** dei concetti generali; lo scarto residuo rispetto al livello 1 consente di individuare eventuali comportamenti condivisi fra più concetti generali. Il **livello di lavoro** è il taglio più parsimonioso entro un errore standard dal miglior punteggio di predizione; gli strati intermedi tra il livello 1 e il livello di lavoro sono collocati in progressione geometrica equispaziata nel logaritmo del numero di concetti.
3. **Topologia DAG multi-genitore ed esitazioni intra-strato.** Due livelli consecutivi sono collegati dalla matrice densa di discendenza:
   $$P_{p,c}^{(l)} = \frac{\sum_{r} T_{rp}^{(l-1)}\,T_{rc}^{(l)}}{\sum_{r} T_{rc}^{(l)}}, \qquad \sum_{p=1}^{K_{l-1}} P_{p,c}^{(l)} = 1$$
   Un concetto specifico può discendere da più concetti generali senza duplicare i nodi. All'interno dello strato di lavoro, le coppie di concetti su cui le osservazioni esitano sono collegate da archi di peso $E_{ij} = \frac{1}{N}\sum_r T_{ri} T_{rj}$.

#### 4.3 · Lettura gerarchica lungo il grafo e operatore condizionale intra-concetto

Una partizione a concetti puramente costante a tratti approssima la distribuzione condizionata con la sola media locale di ciascun concetto. Per ottenere alta precisione sia sui confini decisionali continui dei dataset tabulari sia sulla semantica fine del linguaggio naturale senza uscire dall'algebra additiva, ACAN 12 combina in un **unico modello unificato** due letture complementari interamente ricavate da somme sufficienti additive:

1. **Distribuzione gerarchica di base lungo il DAG ($p_{\mathrm{base}}$).** Ogni livello $l = 1, \dots, L$ accumula i conteggi dell'esito $N_{kv}^{(l)}$ e applica la lettura categoriale adattiva alla diversità lisciando ricorsivamente verso la mistura dei propri genitori:
   $$p_1(v \mid c) = \mathcal{C}_{\kappa}\!\big(N_1[c],\, M_1[c],\, D_1[c],\, \pi\big)(v), \qquad p_l(v \mid c) = \mathcal{C}_{\kappa}\!\left(N_l[c],\, M_l[c],\, D_l[c],\, \sum_{p=1}^{K_{l-1}} P_{p,c}^{(l)}\,p_{l-1}(\cdot \mid p)\right)\!(v)$$
   La distribuzione di base di un'osservazione $x$ è la mistura ponderata dalle responsabilità dello strato di lavoro:
   $$p_{\mathrm{base}}(v \mid x) = \sum_{k=1}^{K_L} T_k^{(L)}(x)\,p_L(v \mid k)$$
2. **Operatore condizionale lineare intra-concetto ($W_c$) con shrinkage gerarchico e centratura ortogonale.** A un livello ben condizionato $l_{\mathrm{cond}}$ della stessa gerarchia (lo strato di lavoro stesso quando $K_L \le 48$ come nei dataset tabulari; un livello intermedio o crescente fino a $K_{\mathrm{cond}} \le 128$ su grandi flussi ad alta dimensionalità), ogni concetto $c \in \{1, \dots, K_{\mathrm{cond}}\}$ accumula in una sola passata le **statistiche incrociate estensive additive** nello spazio completo dei predittori osservati $x \in \mathbb{R}^{D_p}$ e della base bersaglio $u_y \in \mathbb{R}^\ell$:
   $$C_c = \sum_r w_{rc}, \qquad U_{x,c} = \sum_r w_{rc}\,x_r, \qquad U_{y,c} = \sum_r w_{rc}\,u_{y_r}$$
   $$M_{xx,c} = \sum_r w_{rc}\,x_r x_r^\top, \qquad M_{xy,c} = \sum_r w_{rc}\,x_r u_{y_r}^\top$$
   Dalle covarianze centrate interne $\Sigma_{xx,c} = M_{xx,c} - C_c\,\mu_{x,c}\mu_{x,c}^\top$ e $\Sigma_{xy,c} = M_{xy,c} - C_c\,\mu_{x,c}\mu_{y,c}^\top$ (con $\mu_{x,c} = U_{x,c}/C_c$), l'operatore locale di ogni concetto è risolto in forma chiusa empirico-bayesiana verso l'operatore del proprio concetto genitore $W_{\mathrm{par}(c)}$ (o verso il prior globale $W_0$ alla radice):
   $$W_c = \big(\Sigma_{xx,c} + \lambda I_{D_p}\big)^{-1}\big(\Sigma_{xy,c} + \lambda W_{\mathrm{par}(c)}\big) \in \mathbb{R}^{D_p \times \ell}$$
   Quando lo strato di lavoro $L$ cresce oltre il livello condizionale ($l_{\mathrm{cond}} < L$), la distribuzione categoriale $p_{\mathrm{base}}(\cdot \mid x)$ cattura già la media locale del concetto fine di lavoro $\mu_{x}^{(L)}(x) = \sum_{k=1}^{K_L} T_k^{(L)}(x)\,\mu_{x,k}^{(L)}$; per evitare qualsiasi doppio conteggio dello spostamento fra medie di livelli diversi, l'operatore condizionale agisce sul **residuo ortogonale intra-foglia** $x - \mu_{x}^{(L)}(x)$ (che coincide esattamente con $x - \mu_{x,c}$ quando $l_{\mathrm{cond}} = L$):
   $$\theta(x) = \sum_{c=1}^{K_{\mathrm{cond}}} T_c^{(l_{\mathrm{cond}})}(x)\,W_c^\top\!\big(x - \mu_{x}^{(L)}(x)\big) \in \mathbb{R}^\ell$$
3. **Famiglia esponenziale esatta normalizzata.** La distribuzione predittiva finale inclina esponenzialmente la base gerarchica $p_{\mathrm{base}}$ lungo il parametro naturale $\theta(x)$ nella base bersaglio $U_y$:
   $$p(v \mid x) = \frac{p_{\mathrm{base}}(v \mid x)\,\exp\!\big(\beta\,\langle \theta(x),\, u_v \rangle\big)}{\sum_{v'=1}^{V} p_{\mathrm{base}}(v' \mid x)\,\exp\!\big(\beta\,\langle \theta(x),\, u_{v'} \rangle\big)}$$
   Gli iperparametri $(\lambda, \beta)$ sono scelti su righe di calibrazione disgiunte dal conteggio e l'operatore condizionale ($\beta > 0$) è adottato **soltanto se batte $\beta = 0$ per più di un errore standard accoppiato riga per riga** (soglia $1{,}2\,\mathrm{SE}$ su tabelle compatte e $1{,}0\,\mathrm{SE}$ su vocabolari estesi). Sui dataset già separabili da soli concetti puri (come Iris o la tavola XOR) il criterio accoppiato mantiene automaticamente $\beta = 0$; sui dataset con confini obliqui interni ai concetti (come Vehicle e Breast Cancer) e sul linguaggio naturale, l'operatore $W_c$ riduce drasticamente la log-verosimiglianza negativa e aumenta l'accuratezza fuori campione senza introdurre alcun algoritmo ad hoc.

---

### 5 · Apprendimento su flussi, equivalenza con il gradiente naturale e promozione adattiva

#### 5.1 · Equivalenza fra gradiente naturale di Fisher ed EM additivo

Sia $\eta = (\eta_1, \dots, \eta_K)$ la parametrizzazione naturale di un livello di miscela in famiglia esponenziale e sia $S_k = \nabla A(\eta_k)$ la parametrizzazione duale nei momenti attesi.

**Teorema (gradiente naturale sui dati completi ed EM additivo).** *Fissate le responsabilità a posteriori su un blocco di osservazioni $B_s$, il gradiente naturale del funzionale variazionale di evidenza $\mathcal{F}$ rispetto alla metrica d'informazione di Fisher sui dati completi coincide esattamente con lo scarto lineare nello spazio dei momenti:*
$$\widetilde{\nabla}_{S_k} \mathcal{F} = \widehat{S}_k(B_s) - S_k^{(s)}, \qquad S_k^{(s+1)} = (1 - \rho_s)\,S_k^{(s)} + \rho_s\,\widehat{S}_k(B_s)$$
*Nella forma estensiva $\Sigma_k \leftarrow \Sigma_k + \widehat{\Sigma}_k(B_s)$, che corrisponde al passo armonico esatto $\rho_s = W(B_s) / W(B_{1:s})$, ogni osservazione letta dall'inizio del flusso pesa esattamente quanto tutte le altre.* $\square$

Lo stesso principio di additività vale identicamente per i conteggi gerarchici $N_{kv}^{(l)}$ e per i momenti incrociati $(C_c, U_{x,c}, U_{y,c}, M_{xx,c}, M_{xy,c})$ dell'operatore condizionale: l'intero stato di apprendimento è un monoide additivo a memoria costante $\mathcal{O}(1)$ rispetto al numero totale di righe lette.

#### 5.2 · Apprendimento a blocchi in due passate e crescita morfogenetica online

Per qualunque tabella grande — relazionale o testuale — il modello esegue esattamente due passate sul flusso, lasciando che la risoluzione del grafo cresca in modo continuo al crescere dei dati letti:

1. **Passata 1 (scala e orientamento predittivo).** Calcola esattamente media e deviazione standard di ogni colonna continua su tutto il flusso e, quando è presente una base bersaglio esterna $U_y$, accumula $(G_{xx}, G_{xy})$ costruendo $W_0$ e la proiezione isotropa $W_{\mathrm{proj}}$.
2. **Passata 2 (bootstrap, accumulo additivo e morfogenesi online).** Sul prefisso iniziale entro la soglia di apprendimento (per esempio $20.000$ righe) il modello scopre il grafo di partenza. Superata la soglia, ogni blocco successivo somma esattamente le proprie statistiche allo strato di lavoro, i conteggi dell'esito a tutti i livelli della gerarchia e i momenti incrociati al livello condizionale $l_{\mathrm{cond}}$. Quando nessuno strato candidato più fine è attivo e la capacità massima non è ancora satura, un piccolo tampone scorrevole nello spazio proiettato ($r \le 32$ coordinate) seleziona fino al $45\%$ dei concetti di lavoro con maggiore carico entropico $B_k = C_k H(\hat{p}_k)$ (o maggiore dispersione interna nel caso non supervisionato) e divide ciascuno lungo l'asse discriminante locale $v_1 = \arg\max_{\|v\|=1} \|(Z^{(k)} - \bar{z}_k)^\top (U_y^{(k)} - \bar{u}_k)\,v\|_2$, rifinendo i due figli con tre passi EM locali e applicando uno shrinkage empirico-bayesiano di media e varianza verso le statistiche complete del genitore così da evitare qualsiasi collasso di varianza. I concetti non divisi conservano integralmente i propri conteggi e momenti cumulati. Periodicamente (ogni $200.000$ righe sul testo):
   - se il livello candidato più fine, accumulato un numero sufficiente di nuove osservazioni, legge l'esito sulle righe di calibrazione meglio dello strato di lavoro per più di un errore standard accoppiato, viene **promosso in modo non distruttivo**: lo strato di lavoro precedente resta preservato nella gerarchia come livello genitore esatto (compattando lo strato interno con minor salto logaritmico se è già raggiunta la profondità massima di $8$ livelli e proteggendo il livello condizionale), e se la nuova risoluzione rientra nel budget condizionale ($K' \le 128$) anche l'operatore $W_c$ avanza ereditando come prior $W_{\mathrm{par}(c)}$ l'operatore del genitore già addestrato;
   - in assenza di una crescita attiva, la coppia di concetti più ridondante sullo strato di lavoro può essere **unita** additivamente (sommando statistiche, conteggi e momenti condizionali compatibili) solo se non peggiora la log-verosimiglianza di calibrazione oltre un decimo dell'errore standard accoppiato.

Al termine della seconda passata la testa finale calibra $(\kappa, \text{grafo}, \lambda, \beta)$ sulle righe di calibrazione disgiunte e fissa la distribuzione letta. Sulle tabelle in memoria, un quinto delle righe viene trattenuto per la medesima calibrazione e poi sommato nei conteggi e nei momenti incrociati ricostruendo la testa con le impostazioni scelte, così che ogni riga di addestramento contribuisca esattamente una volta.

---

### 6 · Predizione

#### 6.1 · Completamento universale su dati tabulari con omissioni arbitrarie

Dato un vettore parzialmente osservato $x_\Omega$, la responsabilità a posteriori di ogni concetto a ciascun livello $l$ si calcola per **marginalizzazione analitica esatta** delle coordinate mancanti $\bar{\Omega}$, il cui integrale sui fattori indipendenti vale identicamente $1$:
$$T_k^{(l)}(x_\Omega) = \frac{\pi_k^{(l)} \prod_{j \in \Omega} p_j\!\big(x_j^{(l)} \;\big|\; z^{(l)} = k\big)}{\sum_{k'=1}^{K_l} \pi_{k'}^{(l)} \prod_{j \in \Omega} p_j\!\big(x_j^{(l)} \;\big|\; z^{(l)} = k'\big)}$$
Per qualunque attributo continuo incognito $u \notin \Omega$, l'aspettativa condizionata $\sum_k T_k^{(L)}(x_\Omega)\,g_{ku}^{(L)}$ (sommata al centro del livello superiore quando lo strato di lavoro opera sui residui) restituisce la predizione numerica esatta; per qualunque attributo categoriale incognito, la lettura gerarchica $p_{\mathrm{base}}(\cdot \mid x_\Omega)$ combinata con l'operatore condizionale intra-concetto $W_c$ (quando accettato dal test accoppiato 1-SE) restituisce l'intera distribuzione normalizzata sulle classi.

#### 6.2 · Generazione linguistica tramite cursore causale

Nel dominio testuale l'interrogazione alla posizione $t$ riceve la riga numerica causale $X_t \in \mathbb{R}^D$, la proietta sul sottospazio predittivo $z_t$, valuta le responsabilità $T^{(L)}(z_t)$ e $T^{(l_{\mathrm{cond}})}(z_t)$ sul grafo multi-strato e combina la base gerarchica $p_{\mathrm{base}}(\cdot \mid X_t)$ con il parametro naturale condizionato $\theta(X_t) = \sum_c T_c^{(l_{\mathrm{cond}})}(z_t)\,W_c^\top(X_t - \mu_{x}^{(L)}(X_t))$ nella base direzionale $U_y$.

Un cursore causale mantiene lo stato della riga in memoria $\mathcal{O}(D)$ costante rispetto alla lunghezza generata (ultimi tre simboli, numeratori e denominatori delle tracce esponenziali, somma cumulativa dell'intero prefisso, ancora iniziale e posizione) e produce a ogni passo esattamente la medesima distribuzione della valutazione vettoriale in blocco, fino alla precisione di macchina. Il simbolo successivo viene estratto direttamente dalla distribuzione scalata alla temperatura scelta, senza penalità di ripetizione né filtri esterni.

#### 6.3 · Misure d'informazione e leggi di scala

Su un insieme di verifica indipendente di $N_{\mathrm{test}}$ posizioni si misurano la **log-verosimiglianza negativa media** (in nat per simbolo) e la **perplessità**:
$$\mathrm{NLL} = -\frac{1}{N_{\mathrm{test}}} \sum_{t=1}^{N_{\mathrm{test}}} \log p(w_{t+1} \mid w_{0:t}), \qquad \mathrm{PPL} = \exp(\mathrm{NLL})$$
Prima della lettura di qualsiasi testo il riferimento uniforme vale $\mathrm{NLL}_0 = \log V$ ($\approx 10{,}3735$ nat, ossia perplessità $32.000$ per $V = 32.000$). Al crescere dei simboli letti $N$, grazie all'accumulo additivo privo di dimenticanza, alla promozione gerarchica dei concetti e al miglioramento della stima degli operatori condizionali $W_c$ con la riduzione della varianza campionaria, l'errore fuori campione decresce secondo una legge di scala regolare verificata in sezione 6 della parte informatica.

---

## Informatica

ACAN 12 implementa la teoria precedente in algebra lineare densa su processori multicore standard, senza grafo di differenziazione automatica nell'apprendimento tabellare e sequenziale, con persistenza binaria sicura priva di codice eseguibile ed esportazione autonoma del modello.

---

### 1 · Architettura del sistema e rappresentazione dei dati

Il sistema è strutturato in due componenti disaccoppiati comunicanti via HTTP autenticato:
- **Ambiente analitico e visuale interattivo:** offre sessioni isolate per scheda del browser, caricamento e tipizzazione automatica di tabelle relazionali, scoperta ed esplorazione visiva del grafo dei concetti, completamento predittivo universale, avvio e monitoraggio in tempo reale di addestramenti lunghi su corpus testuali, ispezione interattiva del grafo multi-strato (con parole tipiche in ingresso e in uscita a ciascun livello) e del cammino causale di ogni parola generata, oltre alla consultazione integrata di questo documento.
- **Servizio persistente di addestramento e inferenza:** gestisce la preparazione incrementale dei corpus, la costruzione deterministica del vocabolario sub-lessicale, l'esecuzione riprendibile degli addestramenti con salvataggio atomico periodico dello stato di passata e dei checkpoint finali con verifica crittografica SHA-256, e l'esposizione di interfacce standard di completamento e dialogo.

#### Tipizzazione tabulare e preparazione del corpus

1. **Tabelle strutturate.** File CSV, fogli di calcolo, JSON, Parquet e ARFF vengono normalizzati separando attributi numerici e categoriali; statistiche di scala e dizionari vengono stimati esclusivamente sui dati di addestramento, preservando le omissioni come maschere esplicite senza imputazioni arbitrarie.
2. **Corpus testuali e fasci documentali.** I documenti vengono tokenizzati su un vocabolario tipico di $V = 32.000$ simboli addestrato sul solo corpus di addestramento, separando ciascun documento con $\langle\mathrm{eos}\rangle$ affinché nessuna traccia temporale attraversi i confini di documento. Il flusso è raggruppato in fasci documentali permutati deterministicamente con seme fisso, mantenendo rigorosamente disgiunti addestramento, calibrazione e verifica.

---

### 2 · Pipeline algoritmica del motore concettuale unificato

Su qualunque tabella — relazionale o causale da testo — l'unico motore concettuale esegue la stessa pipeline vettorizzata:

1. **Ingresso numerico diretto privo di copie superflue:** per tabelle puramente numeriche (come la tabella causale del testo) i blocchi transitano come matrici contigue in memoria senza conversioni riga per riga né serializzazione di colonne di testo, eliminando il collo di bottiglia della CPU in fase di lettura.
2. **Scansione diadica e generalizzazione bidimensionale:** i micro-concetti vengono aggregati tramite la decomposizione matriciale bidimensionale di Huygens-Steiner, garantendo costo lineare nel numero di righe del campione e assenza di tensori cubici.
3. **Passata EM e accumulo per blocchi in algebra lineare densa:** le responsabilità gaussiane vengono valutate con espansione quadratica matriciale e le statistiche sufficienti $(C, U, Q, PV, N)$ vengono aggiornate tramite prodotti matriciali continui. Sui flussi di grandi dimensioni i momenti incrociati $(M_{xx,c}, M_{xy,c})$ del livello condizionale $l_{\mathrm{cond}}$ vengono accumulati ordinando il blocco per concetto attivo ed eseguendo un singolo prodotto matriciale compatto per concetto, riducendo il costo di oltre un ordine di grandezza rispetto a somme pesate dense.
4. **Calibrazione condizionale a memoria limitata:** la valutazione della normalizzazione esponenziale sull'intero vocabolario $V = 32.000$ avviene a sotto-blocchi di $256$ righe per volta, calcolando una sola volta i prodotti $\theta(x) U_y^\top$ per ciascun valore di regolarizzazione $\lambda$ e verificando simultaneamente l'intera griglia delle temperature $\beta$ in memoria $\mathcal{O}(256 \cdot V)$.

---

### 3 · Addestramento su un testo

L'addestramento generativo su grandi corpus procede su CPU attraverso un unico flusso in due passate interamente riprendibile:

1. **Costruzione deterministica dello spazio semantico PMI-vMF.** Sul campione iniziale del corpus (fino a $2$ milioni di simboli) si estraggono in pochi secondi la matrice sparsa SPPMI, la base bersaglio a norma unitaria $U_y \in \mathbb{R}^{V \times \ell}$ (con $\ell = 128$ per vocabolari estesi $V \ge 16.000$), la base di contesto $E_x \in \mathbb{R}^{V \times d_x}$ ($d_x = 48$) e le salienze informative.
2. **Passata 1 (scala e proiezione predittiva).** Il flusso viene letto a blocchi di $16.384$ righe numeriche continue: si calcolano esattamente media e deviazione standard di ciascuna colonna e i momenti globali $(G_{xx}, G_{xy})$, da cui si ricavano l'operatore globale $W_0$ e il sottospazio di instradamento isotropo $W_{\mathrm{proj}}$ ($r \le 32$). Al termine della passata lo stato intermedio viene salvato atomicamente su disco. Durante questa passata il contatore dei simboli appresi resta a zero, mentre la barra di avanzamento e la stima del tempo residuo riflettono fedelmente il completamento della prima fase.
3. **Passata 2 (grafo multi-strato, accumulo additivo, telemetria e checkpoint intermedi).** Nei primi $20.000$ simboli il grafo viene scoperto sul sottospazio predittivo e i candidati di promozione più fini vengono annidati; da lì in poi il flusso scorre a memoria costante sommando statistiche del grafo, conteggi dell'esito su tutti i livelli e momenti incrociati dell'operatore condizionale $W_c$ a velocità sostenuta di oltre $15.000$–$20.000$ simboli al secondo su CPU. Ogni $200.000$ righe vengono valutate la promozione o fusione strutturale (criterio 1-SE accoppiato) e la NLL di validazione in tempo reale (che resta sempre persistita nella telemetria aggiornando curva, perplessità e miglior errore senza azzerarsi tra un aggiornamento e il successivo). Ogni $2$ milioni di righe lo stato esatto della passata viene salvato su disco, consentendo pausa e ripresa al confine esatto di riga senza rileggere i blocchi precedenti né duplicare alcun conteggio.
4. **Chiusura della testa e salvataggio compatto.** Terminato il flusso, la testa calibra in pochi secondi $(\kappa, \text{grafo}, \lambda, \beta)$ sulle righe di calibrazione e salva atomicamente il modello in formato binario puro contenente solo i tensori numerici del grafo, della proiezione $W_{\mathrm{proj}}$ e dell'operatore condizionale $W_c$ in singola precisione (tipicamente $55$–$95$ MB per $V = 32.000$, contro oltre $320$ MB delle versioni basate su tabelle sparse di identità).

---

### 4 · Inferenza

Sia nell'interfaccia interattiva sia nei pacchetti esportati, l'inferenza utilizza direttamente il grafo dei concetti e il cursore causale a stato costante:

1. **Aggiornamento in tempo costante $\mathcal{O}(D)$.** Ogni simbolo del prompt o generato aggiorna gli accumulatori causali della riga in frazioni di millisecondo senza dipendere dalla lunghezza del documento.
2. **Valutazione esatta della distribuzione.** Per una singola posizione generata, il vettore $X_t \in \mathbb{R}^D$ viene standardizzato, proiettato in $\mathbb{R}^r$, instradato sui livelli del grafo e valutato sui soli concetti con responsabilità non trascurabile per formare $\theta(X_t) \in \mathbb{R}^\ell$; un singolo prodotto vettore-matrice $\theta(X_t) U_y^\top$ aggiorna esattamente la distribuzione gerarchica di base $p_{\mathrm{base}}(\cdot \mid X_t)$ su tutto il vocabolario $V = 32.000$ in pochi millisecondi su CPU.
3. **Ispezionabilità completa per strato.** Conservando per ogni strato anche i centri nello spazio originale delle caratteristiche di contesto accanto ai conteggi propri di ciascun livello, il grafo visualizza accuratamente per ogni nodo di ogni livello sia i simboli tipici in ingresso sia i simboli tipici in uscita, insieme agli archi multi-genitore e agli archi di esitazione.

---

### 5 · Complessità computazionale e di memoria

Siano $n$ e $m$ righe e colonne di una tabella; nel dominio testuale siano $T$ la lunghezza del documento, $V$ la cardinalità del vocabolario, $D$ la larghezza della riga numerica causale, $r \le 32$ la dimensione del sottospazio predittivo, $\ell$ la dimensione della base bersaglio PMI-vMF, $K_{\mathrm{tot}} = \sum_{l=1}^L K_l$ i concetti del grafo, $K_{\mathrm{cond}} \approx 32$ i concetti del livello condizionale e $N_b$ le righe di un blocco di streaming.

| Operazione | Dominio tabulare relazionale | Tabellare causale unificato (ACAN 12.4) | Trasformatore ad attenzione densa ($L_{\mathrm{tr}}$ strati, larghezza $D_{\mathrm{tr}}$) |
|---|---|---|---|
| Apprendimento di un blocco $N_b$ | $\mathcal{O}(n\,K_{\mathrm{tot}}\,m + n\,D_p^2)$ | $\mathcal{O}\!\big(N_b\,(D r + K_{\mathrm{tot}} r + D^2 + D\ell)\big)$ | $\mathcal{O}\!\big(N_b(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + L_{\mathrm{tr}} T D_{\mathrm{tr}} + V D_{\mathrm{tr}})\big)$ |
| Distribuzione completa su $V$ | $\mathcal{O}(K_{\mathrm{tot}}\,m + D_p C)$ | $\mathcal{O}\!\big(K_{\mathrm{tot}} r + K_L V + D \ell + V \ell\big)$, **indipendente da $T$** | $\mathcal{O}(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + L_{\mathrm{tr}} T D_{\mathrm{tr}} + V D_{\mathrm{tr}})$ |
| Stato causale lungo il documento $T$ | $\mathcal{O}(1)$ per riga | $\mathcal{O}(D)$ **costante in $T$** | $\mathcal{O}(L_{\mathrm{tr}} T D_{\mathrm{tr}})$, lineare in $T$ |
| Memoria di addestramento al crescere di $N$ | $\mathcal{O}(K_{\mathrm{tot}} m + K_{\mathrm{cond}} D_p^2)$ | $\mathcal{O}(K_{\mathrm{tot}} V + K_{\mathrm{cond}} D^2)$, **costante in $N$** | $\mathcal{O}(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + V D_{\mathrm{tr}})$ + stato ottimizzatore |

---

### 6 · Caratterizzazione sperimentale

#### 6.1 · Dataset tabulari di riferimento (verifica completa dell'algoritmo unico)

La seguente tabella riporta i risultati fuori campione misurati con **lo stesso identico algoritmo unificato** (senza alcuna specializzazione per dataset) sulle partizioni stratificate 80/20 della suite di regressione qualitativa, confrontando la versione precedente con l'aggiunta dell'operatore condizionale intra-concetto guidato dal criterio accoppiato 1-SE.

| Dataset | Osservazioni / attributi | Partizioni | Accuratezza precedente | Accuratezza ACAN 12.4 | NLL fuori campione | Attivazione operatore $W_c$ |
|---|---:|---:|---:|---:|---:|---:|
| **Gioco sintetico (XOR + rumore)** | 300 / 5 | 5 | 100,0% | **100,0%** | 0,0007 | 0/5 (concetti puri ottimali) |
| **Iris** | 150 / 4 | 10 | 98,0% | **98,0%** | 0,0663 | 0/10 (concetti puri ottimali) |
| **Wine** | 178 / 13 | 10 | 97,8% | **97,8%** | 0,1102 | 0/10 (concetti puri ottimali) |
| **Vote** (categoriali con omissioni) | 435 / 16 | 5 | 96,3% | **96,3%** | 0,1023 | 1/5 (selettiva 1-SE) |
| **Breast Cancer** | 569 / 30 | 5 | 96,1% | **96,5%** | 0,1517 | 4/5 ($-9{,}8\%$ NLL) |
| **Sonar** (60 bande spettrali) | 208 / 60 | 5 | 90,0% | **90,0%** | 0,5679 | 0/5 (concetti puri ottimali) |
| **Vehicle** (18 descrittori geometrici) | 846 / 18 | 3 | 79,2% | **81,6%** | 0,3674 | 1/3 ($+2{,}4\%$ acc., $-8{,}8\%$ NLL) |

Il criterio accoppiato 1-SE preserva al millesimo i dataset già risolti in modo ottimale dai soli concetti puri (Gioco XOR, Iris, Wine) e apporta guadagni netti dove i confini decisionali obliqui interni ai concetti contengono informazione predittiva reale (Breast Cancer e Vehicle).

#### 6.2 · Modellazione linguistica unificata su WikiText-2 ($V = 32.000$, zero n-grammi, zero colonne di identità)

Su WikiText-2 tokenizzato con vocabolario $V = 32.000$, codificato nella sola tabella numerica causale PMI-vMF ($\ell = 128$, $d_x = 48$, nessuna colonna di identità discreta e nessuna memoria episodica esterna) e appreso su CPU dall'unico modello concettuale:

| Configurazione (stesso insieme di verifica indipendente) | Simboli letti | Concetti (lavoro / grafo) | Dimensione salvataggio | NLL (nat/simbolo) | Perplessità |
|---|---:|---:|---:|---:|---:|
| Riferimento uniforme prima della lettura ($\log V$) | 0 | — | — | 10,3735 | 32.000,0 |
| Distribuzione marginale non contestuale (unigramma) | 200.000 | — | — | 7,5901 | 1.978,5 |
| Versione precedente senza trucchi di identità (grafo cieco al bersaglio) | 200.000 | — | ~110 MB | 7,4082 | 1.649,5 |
| **ACAN 12.4 unificato (sottospazio predittivo + $W_c$)** | **200.000** | 32 / 105 | **43,7 MB** | **6,5206** | **679,0** |
| **ACAN 12.4 unificato (sottospazio predittivo + $W_c$)** | **1.000.000** | 27 / 70 | **38,0 MB** | **6,0471** | **422,9** |
| **ACAN 12.4 unificato + crescita morfogenetica online e centratura ortogonale** | **2.000.000** | **541 / 1.096** | **247,2 MB** | **5,6868** | **294,9** |

Lungo la corsa da due milioni di simboli il grafo cresce autonomamente per divisioni locali validate dal criterio 1-SE da $58$ fino a $541$ concetti allo strato di lavoro ($1.096$ concetti complessivi sugli $8$ livelli gerarchici, mentre l'operatore condizionale $W_c$ avanza fino a $122$ concetti con centratura ortogonale sul livello fine), la curva di NLL in tempo reale scende con regolarità ($6{,}29 \to 6{,}01 \to 5{,}82 \to 5{,}76 \to 5{,}66$), la parità tra modello in memoria e modello ricaricato da disco coincide a $7{,}3 \times 10^{-10}$ nat, e il file salvato resta inferiore ai $329$ MB della precedente architettura con tabelle sparse di identità. Senza alcuna tabella di n-grammi né scorciatoie di identità, il modello unico su soli due milioni di simboli supera già di quasi $1{,}5$ nat la precedente architettura non truccata addestrata su $45$ milioni di simboli.
