# ACAN 13.1 · Unificazione Tabellare-Generativa su Grafo Gerarchico di Concetti

Versione **13.1** — **modello unico unificato con operatore condizionale nel sottospazio canonico e scalatura adattiva alla memoria**.

> **Sommario.** ACAN 13.1 è un'architettura algebrica e probabilistica che affronta l'apprendimento su tabelle relazionali eterogenee (con attributi continui, categoriali e valori mancanti) e la modellazione generativa autoregressiva di sequenze simboliche di lunghezza arbitraria attraverso **un unico algoritmo di scoperta concettuale**. Nel dominio linguistico il testo non introduce alcun motore separato, nessuna tabella esterna di n-grammi, nessuna impronta discreta nascosta dell'ultimo simbolo e nessuna memoria associativa separata: una sequenza di lunghezza qualunque viene trasformata da un solo codec causale in una **tabella numerica causale** con una riga per posizione, in cui uno spazio semantico PMI-vMF esatto a doppio ruolo e privo di collisioni di hash descrive il passato su più scale temporali simultanee (ordine locale immediato con doppio ruolo uscente ed entrante, tracce esponenziali pesate per salienza informativa, intero prefisso illimitato del documento e lunghezza logaritmica) mentre il simbolo successivo costituisce la colonna bersaglio dotata di rappresentazione vettoriale direzionale limitata in norma. Sulla tabella così costruita — così come su qualunque tabella relazionale — l'unico modello concettuale scopre un **grafo aciclico diretto multi-strato e multi-genitore** di concetti generali e specifici, privo di discesa del gradiente iterativa: dopo un breve warmup incrementale della scala, il grafo fa crescere organicamente sia il numero di strati sia il numero di concetti lungo il flusso tramite divisioni locali validate dal criterio dell'errore standard accoppiato 1-SE, scala automaticamente la capacità di concetti, strati e operatori condizionali rispetto alla memoria fisica disponibile senza tetti fissi arbitrari, memorizza i conteggi gerarchici su vocabolari estesi in formato sparso compresso esatto (CSR), legge il bersaglio lungo la catena dei genitori con lisciamento adattivo alla diversità e raffina la distribuzione tramite un **operatore condizionale lineare intra-concetto** stimato in forma chiusa empirico-bayesiana nel **sottospazio canonico predittivo** $B = U_W$ (conservando integralmente i momenti dei concetti non divisi lungo la crescita online). La prima parte espone la fondazione matematica unificata; la seconda descrive l'architettura informatica, l'addestramento a flusso, l'inferenza e la verifica sperimentale sui dataset tabulari di riferimento e sul testo.

## Matematica

ACAN 13.1 formula l'apprendimento non supervisionato, la classificazione e regressione tabulare e la generazione sequenziale all'interno di una singola teoria probabilistica e geometrica fondata su quattro pilastri: le **statistiche sufficienti estensive additive**, la **geometria di Huygens-Steiner per la scoperta e la crescita morfogenetica multi-strato dei concetti**, la **geometria direzionale a norma limitata a doppio ruolo dello spazio bersaglio** e l'**operatore condizionale esponenziale intra-concetto in forma chiusa nel sottospazio canonico**.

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

L'unificazione richiede dunque soltanto la definizione di una codifica causale testo-tabella scalabile a lunghezza arbitraria (sezione 3) e l'estensione algebrica dell'unico modello concettuale (sezioni 2, 4 e 5) così da preservare rigore, parsimonia di memoria ed espressività sia per poche classi tabulari sia per vocabolari di decine di migliaia di simboli.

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

Per evitare tensori tridimensionali di ordine $(K \times K \times d)$ durante la scansione e la generalizzazione su tabelle ampie, ACAN 13 sfrutta il **teorema di Huygens-Steiner in forma matriciale bidimensionale**. Posto $\tilde{\mu}_{aj} = \hat{\mu}_{aj} / \sqrt{\bar{v}_{0,j}}$ e detta $S_a = \sum_{j=1}^{d} (Q_{aj} - C_a \hat{\mu}_{aj}^2)/\bar{v}_{0,j}$ la dispersione interna scalata del concetto $a$, la dispersione dell'unione $a \cup b$ vale esattamente:
$$S_{a \cup b} = S_a + S_b + \frac{C_a\,C_b}{C_a + C_b}\,\|\tilde{\mu}_a - \tilde{\mu}_b\|_2^2, \qquad \|\tilde{\mu}_a - \tilde{\mu}_b\|_2^2 = \|\tilde{\mu}_a\|_2^2 + \|\tilde{\mu}_b\|_2^2 - 2\,\langle \tilde{\mu}_a, \tilde{\mu}_b \rangle$$
L'intera matrice $K \times K$ dei costi di fusione si calcola così con un singolo prodotto matriciale simmetrico $\tilde{M}\tilde{M}^\top$ in tempo $\mathcal{O}(K^2 d)$ e memoria $\mathcal{O}(K^2 + K d)$.

---

### 3 · Codifica tabellare causale di un testo di lunghezza arbitraria

#### 3.1 · Spazio semantico direzionale esatto a doppio ruolo (PMI-vMF)

Nel dominio generativo le frequenze dei simboli seguono distribuzioni fortemente asimmetriche a coda lunga. Una base di rapporti di densità in $L^2(\pi)$ divide le coordinate per $\sqrt{\pi_v}$, producendo norme $\|e_v\|_2 \propto \pi_v^{-1/2}$ che divergono sui simboli rari e destabilizzano le famiglie esponenziali $\exp(\beta \langle \theta, e_v \rangle)$. Inoltre, comprimere i simboli meno frequenti in contenitori di hash genera collisioni semantiche che confondono oltre l'ottanta per cento del vocabolario. ACAN 13 risolve entrambi i problemi costruendo uno **spazio semantico direzionale esatto a doppio ruolo e privo di collisioni** su tutti i $V$ simboli del vocabolario.

Sia $\pi \in \Delta^{V-1}$ la distribuzione marginale lisciata stimata sul campione iniziale del corpus e siano $N_{\mathrm{co}}^{(1)}(u, v)$ e $N_{\mathrm{co}}^{(2)}(u, v)$ i conteggi pesati di co-occorrenza direzionale rispettivamente tra il **predecessore immediato** ($\delta = 1$, peso $1$) e il **contesto a corto-medio raggio** ($\delta \in \{2, 3, 4\}$, pesi $0{,}5,\, 0{,}25,\, 0{,}15$, senza mai attraversare i confini $\langle\mathrm{eos}\rangle$) rispetto al simbolo bersaglio $v \in \{1, \dots, V\}$. Impilando i due blocchi in una sola matrice sparsa $M \in \mathbb{R}^{2V \times V}$ di mutua informazione puntuale positiva spostata (SPPMI) con esponente di lisciamento $0{,}75$ sul marginale bersaglio:
$$M_{r,v} = \max\!\left(\log \frac{p(r, v)}{p(r)\,p_{0{,}75}(v)} - \log k_{\mathrm{shift}},\; 0\right)\sqrt{\frac{N_{\mathrm{co}}(r, v)}{N_{\mathrm{co}}(r, v) + 3}}$$
con $k_{\mathrm{shift}} = e^{0{,}5}$, una decomposizione ai valori singolari troncata $M \approx U_s\,\Sigma_s\,V_s^\top$ di rango $\ell$ — calcolata esattamente sull'intero vocabolario $V$ senza hash mediante consolidamento sparso CSR, iterazione di sottospazio sul lato $V$ e autodecomposizione della matrice di Gram di ordine $(\ell + p) \times (\ell + p)$ — produce simultaneamente quattro quantità co-allineate:

1. **Base bersaglio direzionale limitata in norma ($U_y \in \mathbb{R}^{V \times \ell}$):** dai vettori singolari destri pesati $\tilde{u}_v = (V_s \Sigma_s^{1/2})_v$ si proietta ogni simbolo sulla sfera unitaria e si centra rispetto a $\pi$:
   $$u_v = \frac{\tilde{u}_v}{\max(\|\tilde{u}_v\|_2, \varepsilon)} - \sum_{v'=1}^V \pi_{v'} \frac{\tilde{u}_{v'}}{\max(\|\tilde{u}_{v'}\|_2, \varepsilon)}, \qquad \|u_v\|_2 \le 2$$
   La norma uniformemente limitata garantisce che nessun simbolo raro possa far esplodere l'esponente della famiglia esponenziale condizionale, rendendo l'operatore lineare intra-concetto ben condizionato su tutto il vocabolario.
2. **Base di contesto immediato ($E_x^{(1)} \in \mathbb{R}^{V \times d_x}$):** estratta dalle prime $V$ righe dei vettori singolari sinistri $U_s \Sigma_s^{1/2}$, proiettata sulla sfera, centrata e standardizzata in $L^2(\pi)$. Cattura il ruolo sintattico e lessicale di transizione immediata del simbolo $w_t$ verso $w_{t+1}$.
3. **Base di contesto ampio ($E_x^{(2)} \in \mathbb{R}^{V \times d_x}$):** estratta dalle seconde $V$ righe dei vettori singolari sinistri $U_s \Sigma_s^{1/2}$, normalizzata e standardizzata allo stesso modo. Cattura l'informazione contestuale e tematica dei simboli precedenti a distanza $\delta \ge 2$ e delle tracce di lungo raggio.
4. **Salienza informativa ($g_{\mathrm{sal}}(v) \in [0{,}05,\, 1]$):** funzione monotona crescente dell'autoinformazione $-\log \pi_v$ ancorata tra il simbolo più frequente e il novantacinquesimo percentile, con $g_{\mathrm{sal}}(\langle\mathrm{eos}\rangle) = 0$.

Per i dataset tabulari relazionali con $C$ classi discrete, il ruolo della base bersaglio $U_y$ è svolto senza alcuna modifica dall'esatto **simplesso regolare centrato di norma unitaria** $U_y \in \mathbb{R}^{C \times (C-1)}$ ottenuto per ortogonalizzazione di Helmert normalizzata ($\|u_c\|_2 = 1$, $\sum_{c=1}^C u_c = 0$), che nel caso binario ($C = 2$) coincide con $u_0 = -1$, $u_1 = +1$.

#### 3.2 · Una singola riga numerica causale per ogni posizione del testo

Dato un documento $(w_0, w_1, \dots, w_{T-1})$ di lunghezza arbitraria $T \ge 2$, il codec causale costruisce una matrice puramente numerica di $T - 1$ righe $X_t \in \mathbb{R}^D$, una per ogni posizione $t \in \{0, \dots, T - 2\}$, con esito $y_t = w_{t+1}$. Ogni riga riunisce simultaneamente più punti di vista causali sul passato senza mai guardare oltre $t$, eliminando le coordinate periodiche spurie di fase:

1. **Ordine locale immediato a doppio ruolo ($X_t^{\mathrm{loc}}$):** per il simbolo corrente $w_t$ affianca il profilo di transizione uscente $E_x^{(1)}[w_t]$ e il profilo semantico entrante $U_y[w_t]_{1:d_x}$ (permettendo al modello di distinguere contemporaneamente cosa segue tipicamente $w_t$ e quale classe semantica $w_t$ stesso rappresenta), seguiti dai due predecessori $[m_{t,1}\,E_x^{(2)}[w_{t-1}],\, m_{t,2}\,E_x^{(2)}[w_{t-2}]]$ e dagli indicatori binari di presenza $m_{t,\delta} = \mathbb{I}[t \ge \delta]$ che codificano senza distorsione l'inizio del documento.
2. **Tracce esponenziali multi-scala pesate per salienza ($X_t^{\mathrm{ema}}$):** per gli orizzonti temporali $h \in \{8, 64, 512\}$, la riga contiene le medie mobili esponenziali causali nella base di contesto ampio $E_x^{(2)}$ pesate per salienza informativa:
   $$u_t^{(h)} = \frac{\sum_{i=0}^{t} (1 - \alpha_h)^{t-i}\,g_{\mathrm{sal}}(w_i)\,E_x^{(2)}[w_i]}{\max\!\big(\sum_{i=0}^{t} (1 - \alpha_h)^{t-i}\,g_{\mathrm{sal}}(w_i),\; \varepsilon\big)}, \qquad \alpha_h = \frac{1}{h}$$
   Poiché punteggiatura e connettivi frequenti ricevono peso minimo mentre termini portatori di contenuto hanno salienza prossima a $1$, le tracce conservano la coerenza tematica su frase, paragrafo e documento.
3. **Intero prefisso illimitato e scalari causali ($X_t^{\mathrm{glob}}$):** contiene la media cumulativa pesata per salienza dall'inizio del documento fino a $t$ senza finestra fissa né troncamento:
   $$u_t^{(\infty)} = \frac{\sum_{i=0}^{t} g_{\mathrm{sal}}(w_i)\,E_x^{(2)}[w_i]}{\max\!\big(\sum_{i=0}^{t} g_{\mathrm{sal}}(w_i),\; \varepsilon\big)}$$
   accompagnata dal logaritmo della lunghezza del prefisso $\log(1 + t)$ e dalla salienza istantanea del simbolo corrente $g_{\mathrm{sal}}(w_t)$.

Qualunque sia la lunghezza $T$ del documento — dieci simboli o un milione di simboli — la riga $X_t$ ha larghezza costante $D = 8 d_x + 4$ ($D = 452$ colonne numeriche continue per $\ell = 128, d_x = 56$) e si aggiorna da $t$ a $t + 1$ in tempo e memoria $\mathcal{O}(D)$ costante in $T$. Non vengono aggiunte colonne di identità discrete né tabelle di n-grammi: tutta la conoscenza risiede nel grafo dei concetti e nei suoi operatori additivi.

---

### 4 · Sottospazio predittivo, grafo gerarchico DAG e operatore condizionale intra-concetto

#### 4.1 · Orientamento predittivo del sottospazio di instradamento

Sulle tabelle relazionali con attributi bersaglio espliciti, le colonne bersaglio partecipano direttamente alla densità congiunta di scoperta dei concetti con peso bilanciato pari a quello di tutti i predittori. Nel dominio generativo, dove l'esito $y_t \in \{1, \dots, V\}$ ha cardinalità dell'ordine di $32.000$ e non può essere espanso in una codifica binaria di $32.000$ colonne, una scoperta dei concetti puramente non supervisionata su $X_t \in \mathbb{R}^D$ risulterebbe cieca rispetto al simbolo successivo, sprecando concetti lungo direzioni ad alta varianza ma irrilevanti per $y_t$.

ACAN 13 risolve il problema durante un **breve warmup incrementale della scala** (limitato per impostazione predefinita a $N_{\mathrm{warm}} = 262.144$ righe sui flussi numerici con base bersaglio esterna, anziché rileggere decine di milioni di righe prima di iniziare ad apprendere), accumulando i momenti incrociati globali additivi tra predittori e base bersaglio:
$$G_{xx} = \sum_{r=1}^{N_{\mathrm{warm}}} x_r x_r^\top, \qquad G_{xy} = \sum_{r=1}^{N_{\mathrm{warm}}} x_r u_{y_r}^\top$$
Poiché media, deviazione standard e proiezione lineare di rango $r \le 32$ su $D = 452$ colonne hanno errore statistico di ordine $\mathcal{O}(1/\sqrt{N_{\mathrm{warm}}}) \approx 2 \times 10^{-3}$, la stima su $262.144$ righe è già indistinguibile da quella sull'intero corpus ma elimina oltre il $99\%$ del tempo speso nella prima passata su corpus da $45$ milioni di simboli. Dalle covarianze standardizzate globali $\Sigma_{xx,0}$ e $\Sigma_{xy,0}$ si risolve in forma chiusa l'operatore lineare globale empirico-bayesiano:
$$W_0 = \big(\Sigma_{xx,0} + \lambda_0 I_D\big)^{-1} \Sigma_{xy,0} \in \mathbb{R}^{D \times \ell}$$
La matrice di covarianza delle predizioni $C_z = W_0^\top (\Sigma_{xx,0} / N_{\mathrm{warm}}) W_0 \in \mathbb{R}^{\ell \times \ell}$ viene diagonalizzata estraendo i primi $r = \min(D, \ell, 32)$ autovettori principali $Q_r$ con autovalori $\gamma_1 \ge \dots \ge \gamma_r > 0$. La proiezione di instradamento:
$$W_{\mathrm{proj}} = W_0\,Q_r \in \mathbb{R}^{D \times r}, \qquad z_r = \frac{x_{\mathrm{std},r}\,W_{\mathrm{proj}} - \mu_z}{\sigma_z} \in \mathbb{R}^r$$
gode di due proprietà fondamentali:
1. **Allineamento al bersaglio:** ogni coordinata di $z_r$ è una direzione lineare di massima capacità predittiva verso lo spazio semantico del simbolo successivo $u_{y_r}$.
2. **Isotropia esatta:** per costruzione $\mathrm{Cov}(z_r) = I_r$, rendendo l'assunzione gaussiana diagonale del modello concettuale esattamente ortogonale e priva di collinearità, riducendo nel contempo la dimensione di instradamento da $D = 452$ a $r \le 32$.

#### 4.2 · Scoperta del grafo gerarchico multi-strato e multi-genitore

Sullo spazio di instradamento (le coordinate standardizzate per le tabelle relazionali, oppure il sottospazio predittivo $z_r$ per le tabelle causali con base bersaglio esterna), il modello costruisce un **grafo aciclico diretto multi-strato** di concetti:

1. **Scansione diadica e percorso di generalizzazione.** Una scansione a blocchi guidata dal costo di Huygens-Steiner riduce le osservazioni a micro-concetti raffinati mediante EM; lungo la fusione iterativa fino a un solo concetto si valutano tanto il **criterio strutturale di coppia**:
   $$\mathcal{J}_{\mathrm{pair}}(K) = \frac{1}{N(N-1)} \sum_{k=1}^{K} C_k(C_k - 1)\,\frac{1}{d}\sum_{j=1}^{d}\left(1 - \min\!\left(\frac{\hat{\sigma}_{kj}^2}{\bar{v}_{0,kj}},\, 2\right)\right)$$
   quanto la log-verosimiglianza predittiva escludendo esattamente ciascuna riga dalle statistiche sufficienti che la giudicano.
2. **Livello generale, livello di lavoro e spaziatura reale di risoluzione.** Il taglio con massimo criterio di coppia (scegliendo il più parsimonioso entro una tolleranza relativa del $5\%$) costituisce il **livello 1** dei concetti generali; lo scarto residuo rispetto al livello 1 consente di individuare eventuali comportamenti condivisi fra più concetti generali. Il **livello di lavoro** è il taglio più parsimonioso entro un errore standard dal miglior punteggio di predizione. Gli strati intermedi iniziali tra il livello 1 e il livello di lavoro sono collocati in progressione geometrica con passi reali di almeno un fattore $\approx 2\times$ ($\lfloor \log_2(K_{\mathrm{lav}} / K_1) \rfloor - 1$ livelli intermedi), così da non saturare la profondità sul piccolo campione iniziale e lasciare spazio alla crescita organica di nuovi strati durante il flusso.
3. **Topologia DAG multi-genitore ed esitazioni intra-strato.** Due livelli consecutivi sono collegati dalla matrice di discendenza:
   $$P_{p,c}^{(l)} = \frac{\sum_{r} T_{rp}^{(l-1)}\,T_{rc}^{(l)}}{\sum_{r} T_{rc}^{(l)}}, \qquad \sum_{p=1}^{K_{l-1}} P_{p,c}^{(l)} = 1$$
   Un concetto specifico può discendere da più concetti generali senza duplicare i nodi. All'interno dello strato di lavoro, le coppie di concetti su cui le osservazioni esitano sono collegate da archi di peso $E_{ij} = \frac{1}{N}\sum_r T_{ri} T_{rj}$.

#### 4.3 · Lettura gerarchica lungo il grafo e operatore condizionale intra-concetto

Una partizione a concetti puramente costante a tratti approssima la distribuzione condizionata con la sola media locale di ciascun concetto. Per ottenere alta precisione sia sui confini decisionali continui dei dataset tabulari sia sulla semantica fine del linguaggio naturale senza uscire dall'algebra additiva, ACAN 13 combina in un **unico modello unificato** due letture complementari interamente ricavate da somme sufficienti additive:

1. **Distribuzione gerarchica di base lungo il DAG ($p_{\mathrm{base}}$).** Ogni livello $l = 1, \dots, L$ accumula i conteggi dell'esito $N_{kv}^{(l)}$ (memorizzati come matrici dense sui dataset tabulari $V \le 256$ e come matrici sparse compresse per righe CSR esatte sui vocabolari estesi $V > 256$) e applica la lettura categoriale adattiva alla diversità lisciando ricorsivamente verso la mistura dei propri genitori:
   $$p_1(v \mid c) = \mathcal{C}_{\kappa}\!\big(N_1[c],\, M_1[c],\, D_1[c],\, \pi\big)(v), \qquad p_l(v \mid c) = \mathcal{C}_{\kappa}\!\left(N_l[c],\, M_l[c],\, D_l[c],\, \sum_{p=1}^{K_{l-1}} P_{p,c}^{(l)}\,p_{l-1}(\cdot \mid p)\right)\!(v)$$
   Quando è presente una base semantica bersaglio $U_y$, il profilo semantico medio dei simboli osservati nel concetto di lavoro inclina esponenzialmente la misura di base prima dell'aggiornamento con i conteggi empirici, estendendo la generalizzazione anche ai simboli non ancora occorsi in quel concetto. La distribuzione di base di un'osservazione $x$ è la mistura ponderata dalle responsabilità dello strato di lavoro:
   $$p_{\mathrm{base}}(v \mid x) = \sum_{k=1}^{K_L} T_k^{(L)}(x)\,p_L(v \mid k)$$
2. **Operatore condizionale lineare intra-concetto ($W_c$) nel sottospazio canonico predittivo con shrinkage gerarchico e centratura ortogonale.** Nelle tabelle a bassa dimensionalità (come i dataset tabulari classici) l'operatore opera direttamente nello spazio completo dei predittori osservati ($d_c = D_p$, matrice di proiezione $B = I_{D_p}$). Sulle tabelle causali ad alta dimensionalità con base bersaglio esterna ($D_p > \ell$, ad esempio $D_p = 452$ e $\ell = 128$), ACAN 13.1 estrae durante il warmup la decomposizione ai valori singolari troncata dell'operatore globale $W_0 = U_W \Sigma_W V_W^\top$ e definisce la base ortonormale esatta del **sottospazio canonico predittivo** $B = U_W \in \mathbb{R}^{D_p \times d_c}$ ($d_c = \ell = 128$, $B^\top B = I_{d_c}$), entro cui $W_0$ giace integralmente senza errore di approssimazione ($B B^\top W_0 = W_0$). Poiché la dimensione quadratica delle matrici dei momenti si riduce di un fattore $(D_p / d_c)^2 \approx 12{,}5\times$ (e il costo di risoluzione di oltre $40\times$), il livello condizionale $l_{\mathrm{cond}}$ può scalare congiuntamente allo strato di lavoro fino a centinaia o migliaia di concetti ($K_{\mathrm{cond}}$ proporzionale alla RAM disponibile, senza tetti fissi arbitrari). Posto $\tilde{x}_r = B^\top x_r \in \mathbb{R}^{d_c}$, ogni concetto $c \in \{1, \dots, K_{\mathrm{cond}}\}$ accumula in una sola passata le **statistiche incrociate estensive additive**:
   $$C_c = \sum_r w_{rc}, \qquad U_{x,c} = \sum_r w_{rc}\,\tilde{x}_r, \qquad U_{y,c} = \sum_r w_{rc}\,u_{y_r}$$
   $$M_{xx,c} = \sum_r w_{rc}\,\tilde{x}_r \tilde{x}_r^\top, \qquad M_{xy,c} = \sum_r w_{rc}\,\tilde{x}_r u_{y_r}^\top$$
   Dalle covarianze centrate interne $\Sigma_{xx,c} = M_{xx,c} - C_c\,\mu_{x,c}\mu_{x,c}^\top$ e $\Sigma_{xy,c} = M_{xy,c} - C_c\,\mu_{x,c}\mu_{y,c}^\top$ (con $\mu_{x,c} = U_{x,c}/C_c$), l'operatore locale di ogni concetto è risolto in forma chiusa empirico-bayesiana verso l'operatore del proprio concetto genitore $W_{\mathrm{par}(c)}$ (o verso il prior globale esatto $B^\top W_0$ alla radice):
   $$W_c = \big(\Sigma_{xx,c} + \lambda I_{d_c}\big)^{-1}\big(\Sigma_{xy,c} + \lambda W_{\mathrm{par}(c)}\big) \in \mathbb{R}^{d_c \times \ell}$$
   Quando lo strato di lavoro $L$ cresce oltre il livello condizionale ($l_{\mathrm{cond}} < L$), la distribuzione categoriale $p_{\mathrm{base}}(\cdot \mid x)$ cattura già la media locale del concetto fine di lavoro $\tilde{\mu}_{x}^{(L)}(x) = B^\top \sum_{k=1}^{K_L} T_k^{(L)}(x)\,\mu_{x,k}^{(L)}$; per evitare qualsiasi doppio conteggio dello spostamento fra medie di livelli diversi, l'operatore condizionale agisce sul **residuo ortogonale intra-foglia** $\tilde{x} - \tilde{\mu}_{x}^{(L)}(x)$ (che coincide esattamente con $\tilde{x} - \mu_{x,c}$ quando $l_{\mathrm{cond}} = L$):
   $$\theta(x) = \sum_{c=1}^{K_{\mathrm{cond}}} T_c^{(l_{\mathrm{cond}})}(x)\,W_c^\top\!\big(\tilde{x} - \tilde{\mu}_{x}^{(L)}(x)\big) \in \mathbb{R}^\ell$$
3. **Famiglia esponenziale esatta normalizzata.** La distribuzione predittiva finale inclina esponenzialmente la base gerarchica $p_{\mathrm{base}}$ lungo il parametro naturale $\theta(x)$ nella base bersaglio $U_y$:
   $$p(v \mid x) = \frac{p_{\mathrm{base}}(v \mid x)\,\exp\!\big(\beta\,\langle \theta(x),\, u_v \rangle\big)}{\sum_{v'=1}^{V} p_{\mathrm{base}}(v' \mid x)\,\exp\!\big(\beta\,\langle \theta(x),\, u_{v'} \rangle\big)}$$
   Gli iperparametri $(\lambda, \beta)$ sono scelti su righe di calibrazione disgiunte dal conteggio e l'operatore condizionale ($\beta > 0$) è adottato **soltanto se batte $\beta = 0$ per più di un errore standard accoppiato riga per riga** (soglia $1{,}2\,\mathrm{SE}$ su tabelle compatte e $1{,}0\,\mathrm{SE}$ su vocabolari estesi). Sui dataset già separabili da soli concetti puri (come Iris o la tavola XOR) il criterio accoppiato mantiene automaticamente $\beta = 0$; sui dataset con confini obliqui interni ai concetti (come Vehicle e Breast Cancer) e sul linguaggio naturale, l'operatore $W_c$ riduce drasticamente la log-verosimiglianza negativa e aumenta l'accuratezza fuori campione senza introdurre alcun algoritmo ad hoc.

---

### 5 · Apprendimento su flussi, equivalenza con il gradiente naturale e crescita morfogenetica multi-strato

#### 5.1 · Equivalenza fra gradiente naturale di Fisher ed EM additivo

Sia $\eta = (\eta_1, \dots, \eta_K)$ la parametrizzazione naturale di un livello di miscela in famiglia esponenziale e sia $S_k = \nabla A(\eta_k)$ la parametrizzazione duale nei momenti attesi.

**Teorema (gradiente naturale sui dati completi ed EM additivo).** *Fissate le responsabilità a posteriori su un blocco di osservazioni $B_s$, il gradiente naturale del funzionale variazionale di evidenza $\mathcal{F}$ rispetto alla metrica d'informazione di Fisher sui dati completi coincide esattamente con lo scarto lineare nello spazio dei momenti:*
$$\widetilde{\nabla}_{S_k} \mathcal{F} = \widehat{S}_k(B_s) - S_k^{(s)}, \qquad S_k^{(s+1)} = (1 - \rho_s)\,S_k^{(s)} + \rho_s\,\widehat{S}_k(B_s)$$
*Nella forma estensiva $\Sigma_k \leftarrow \Sigma_k + \widehat{\Sigma}_k(B_s)$, che corrisponde al passo armonico esatto $\rho_s = W(B_s) / W(B_{1:s})$, ogni osservazione letta dall'inizio del flusso pesa esattamente quanto tutte le altre.* $\square$

Lo stesso principio di additività vale identicamente per i conteggi gerarchici sparsi $N_{kv}^{(l)}$ e per i momenti incrociati $(C_c, U_{x,c}, U_{y,c}, M_{xx,c}, M_{xy,c})$ dell'operatore condizionale: l'intero stato di apprendimento è un monoide additivo privo di dimenticanza.

#### 5.2 · Warmup incrementale, scalatura adattiva alla memoria e crescita morfogenetica multi-strato

Per qualunque tabella grande — relazionale o testuale — il modello esegue un breve warmup seguito da una sola passata di apprendimento incrementale sul flusso, adattando automaticamente la capacità massima di concetti ($K_{\max}$), di operatori condizionali ($K_{\mathrm{cond},\max}$) e di strati ($L_{\max} \approx \lceil \log(K_{\max})/\log(1{,}30) \rceil + 2$) al budget di memoria fisica della macchina senza alcun tetto fisso arbitrario:

1. **Warmup incrementale di scala, sottospazio di instradamento e sottospazio condizionale.** Sulle tabelle numeriche con base bersaglio esterna (come il testo), media, deviazione standard e momenti incrociati globali $(G_{xx}, G_{xy})$ vengono accumulati sui primi $262.144$ campioni anziché sull'intero corpus, costruendo immediatamente $W_0$, la proiezione isotropa di instradamento $W_{\mathrm{proj}}$ ($r \le 32$) e la base ortonormale canonica $B = U_W$ ($d_c = \ell$) dell'operatore condizionale (per le tabelle miste con attributi categoriali si mantiene la scansione completa del dizionario).
2. **Bootstrap, accumulo additivo e morfogenesi online multi-strato.** Sul prefisso iniziale entro la soglia di apprendimento (per esempio $20.000$ righe) il modello scopre il grafo di partenza disposto su $4$–$5$ strati ben spaziati. Superata la soglia, ogni blocco successivo somma esattamente le proprie statistiche allo strato di lavoro, i conteggi dell'esito (in formato sparso CSR consolidato periodicamente per $V > 256$) a tutti i livelli della gerarchia e i momenti incrociati al livello condizionale $l_{\mathrm{cond}}$. Quando nessuno strato candidato più fine è attivo e la capacità adattiva alla RAM non è ancora raggiunta ($K_L < K_{\max}$), un piccolo tampone scorrevole nello spazio proiettato ($r \le 32$ coordinate) propone una nuova generazione di concetti:
   - seleziona fino al $45\%$ dei concetti di lavoro con maggiore carico entropico $B_k = C_k H(\hat{p}_k)$ (richiedendo un salto geometrico minimo del $20\%$ così da impedire strati degeneri da $+1$ concetto) e divide ciascuno lungo l'asse discriminante locale $v_1 = \arg\max_{\|v\|=1} \|(Z^{(k)} - \bar{z}_k)^\top (U_y^{(k)} - \bar{u}_k)\,v\|_2$, rifinendo i due figli con tre passi EM locali e applicando uno shrinkage empirico-bayesiano di media e varianza verso le statistiche complete del genitore;
   - i concetti non divisi conservano integralmente sia i propri conteggi sparsi sia i propri momenti incrociati condizionali $(C_c, U_{x,c}, U_{y,c}, M_{xx,c}, M_{xy,c})$, mentre i figli ereditano come prior l'operatore $W_{\mathrm{par}(c)}$ del genitore stimato sull'intero flusso precedente;
   - periodicamente (ogni $200.000$ righe sul testo), se il livello candidato più fine, accumulato un numero sufficiente di nuove osservazioni, legge l'esito sulle righe di calibrazione meglio dello strato di lavoro per più di un errore standard accoppiato, viene **promosso in modo non distruttivo**: lo strato precedente resta preservato come livello genitore esatto e la gerarchia cresce sia in strati sia in risoluzione condizionale $K_{\mathrm{cond}}$. Se una proposta viene rifiutata perché la risoluzione è prematura per i dati letti fino a quel punto, un meccanismo di **raffreddamento esponenziale** rimanda il tentativo successivo invece di bloccare permanentemente la crescita;
   - in assenza di una crescita attiva, la coppia di concetti più ridondante sullo strato di lavoro può essere **unita** additivamente solo se non peggiora la log-verosimiglianza di calibrazione oltre un decimo dell'errore standard accoppiato.

Al termine della lettura la testa finale calibra $(\kappa, \text{grafo}, \lambda, \beta)$ sulle righe di calibrazione disgiunte e fissa la distribuzione letta. Durante il flusso la stessa calibrazione su griglia multi-$\kappa$ e multi-$\lambda$ (con regolarizzazione fissa del sottospazio, mai crescente artificialmente con $N$) fornisce sia la curva live priva di salti spuri sia una lettura transitoria esatta per la generazione e la spiegazione in tempo reale, rilasciata immediatamente al termine di ciascun rilevamento. Sulle tabelle in memoria, un quinto delle righe viene trattenuto per la medesima calibrazione e poi sommato nei conteggi e nei momenti incrociati ricostruendo la testa con le impostazioni scelte, così che ogni riga di addestramento contribuisca esattamente una volta.

---

### 6 · Predizione

#### 6.1 · Completamento universale su dati tabulari con omissioni arbitrarie

Dato un vettore parzialmente osservato $x_\Omega$, la responsabilità a posteriori di ogni concetto a ciascun livello $l$ si calcola per **marginalizzazione analitica esatta** delle coordinate mancanti $\bar{\Omega}$, il cui integrale sui fattori indipendenti vale identicamente $1$:
$$T_k^{(l)}(x_\Omega) = \frac{\pi_k^{(l)} \prod_{j \in \Omega} p_j\!\big(x_j^{(l)} \;\big|\; z^{(l)} = k\big)}{\sum_{k'=1}^{K_l} \pi_{k'}^{(l)} \prod_{j \in \Omega} p_j\!\big(x_j^{(l)} \;\big|\; z^{(l)} = k'\big)}$$
Per qualunque attributo continuo incognito $u \notin \Omega$, l'aspettativa condizionata $\sum_k T_k^{(L)}(x_\Omega)\,g_{ku}^{(L)}$ (sommata al centro del livello superiore quando lo strato di lavoro opera sui residui) restituisce la predizione numerica esatta; per qualunque attributo categoriale incognito, la lettura gerarchica $p_{\mathrm{base}}(\cdot \mid x_\Omega)$ combinata con l'operatore condizionale intra-concetto $W_c$ (quando accettato dal test accoppiato 1-SE) restituisce l'intera distribuzione normalizzata sulle classi.

#### 6.2 · Generazione linguistica tramite cursore causale

Nel dominio testuale l'interrogazione alla posizione $t$ riceve la riga numerica causale $X_t \in \mathbb{R}^D$, la proietta sul sottospazio predittivo $z_t$, valuta le responsabilità $T^{(L)}(z_t)$ e $T^{(l_{\mathrm{cond}})}(z_t)$ sul grafo multi-strato e combina la base gerarchica $p_{\mathrm{base}}(\cdot \mid X_t)$ con il parametro naturale condizionato $\theta(X_t) = \sum_c T_c^{(l_{\mathrm{cond}})}(z_t)\,W_c^\top(X_t - \mu_{x}^{(L)}(X_t))$ nella base direzionale $U_y$.

Un cursore causale mantiene lo stato della riga in memoria $\mathcal{O}(D)$ costante rispetto alla lunghezza generata (ultimi tre simboli, numeratori e denominatori delle tracce esponenziali, somma cumulativa dell'intero prefisso e lunghezza) e produce a ogni passo esattamente la medesima distribuzione della valutazione vettoriale in blocco, fino alla precisione di macchina. Il simbolo successivo viene estratto direttamente dalla distribuzione scalata alla temperatura scelta, senza penalità di ripetizione né filtri esterni.

#### 6.3 · Misure d'informazione e leggi di scala

Su un insieme di verifica indipendente di $N_{\mathrm{test}}$ posizioni si misurano la **log-verosimiglianza negativa media** (in nat per simbolo) e la **perplessità**:
$$\mathrm{NLL} = -\frac{1}{N_{\mathrm{test}}} \sum_{t=1}^{N_{\mathrm{test}}} \log p(w_{t+1} \mid w_{0:t}), \qquad \mathrm{PPL} = \exp(\mathrm{NLL})$$
Prima della lettura di qualsiasi testo il riferimento uniforme vale $\mathrm{NLL}_0 = \log V$ ($\approx 10{,}3735$ nat, ossia perplessità $32.000$ per $V = 32.000$). Al crescere dei simboli letti $N$, grazie all'accumulo additivo privo di dimenticanza, alla crescita morfogenetica multi-strato dei concetti e al miglioramento della stima degli operatori condizionali $W_c$ con la riduzione della varianza campionaria, l'errore fuori campione decresce regolarmente lungo la curva di scala documentata in sezione 6 della parte informatica.

---

## Informatica

ACAN 13 implementa la teoria precedente in algebra lineare densa e sparsa compressa (CSR) su processori multicore standard, senza grafo di differenziazione automatica nell'apprendimento tabellare e sequenziale, con un solo motore unificato (eliminati i motori generativi separati delle generazioni precedenti), persistenza binaria sicura priva di codice eseguibile ed esportazione autonoma del modello.

---

### 1 · Architettura del sistema e rappresentazione dei dati

Il sistema è strutturato in due componenti disaccoppiati comunicanti via HTTP autenticato:
- **Ambiente analitico e visuale interattivo:** offre sessioni isolate per scheda del browser, caricamento e tipizzazione automatica di tabelle relazionali, scoperta ed esplorazione visiva del grafo dei concetti, completamento predittivo universale, avvio e monitoraggio in tempo reale di addestramenti lunghi su corpus testuali, ispezione interattiva del grafo multi-strato (con parole tipiche in ingresso e in uscita a ciascun livello) e del cammino causale di ogni parola generata, oltre alla consultazione integrata di questo documento.
- **Servizio persistente di addestramento e inferenza:** gestisce la preparazione incrementale dei corpus, la costruzione deterministica del vocabolario sub-lessicale, l'esecuzione riprendibile degli addestramenti con salvataggio atomico periodico dello stato e dei checkpoint finali con verifica crittografica SHA-256, e l'esposizione di interfacce standard di completamento e dialogo.

#### Tipizzazione tabulare e preparazione del corpus

1. **Tabelle strutturate.** File CSV, fogli di calcolo, JSON, Parquet e ARFF vengono normalizzati separando attributi numerici e categoriali; statistiche di scala e dizionari vengono stimati esclusivamente sui dati di addestramento, preservando le omissioni come maschere esplicite senza imputazioni arbitrarie.
2. **Corpus testuali e fasci documentali.** I documenti vengono tokenizzati su un vocabolario tipico di $V = 32.000$ simboli addestrato sul solo corpus di addestramento, separando ciascun documento con $\langle\mathrm{eos}\rangle$ affinché nessuna traccia temporale attraversi i confini di documento. Il flusso è raggruppato in fasci documentali permutati deterministicamente con seme fisso, mantenendo rigorosamente disgiunti addestramento, calibrazione e verifica.

---

### 2 · Pipeline algoritmica del motore concettuale unificato

Su qualunque tabella — relazionale o causale da testo — l'unico motore concettuale esegue la stessa pipeline vettorizzata:

1. **Ingresso numerico diretto privo di copie superflue:** per tabelle puramente numeriche (come la tabella causale del testo) i blocchi transitano come matrici contigue in memoria senza conversioni riga per riga né serializzazione di colonne di testo.
2. **Scansione diadica e generalizzazione bidimensionale:** i micro-concetti vengono aggregati tramite la decomposizione matriciale bidimensionale di Huygens-Steiner, garantendo costo lineare nel numero di righe del campione e assenza di tensori cubici.
3. **Passata EM, accumulo sparso CSR e momenti incrociati nel sottospazio canonico:** le responsabilità gaussiane vengono valutate con espansione quadratica matriciale; sui vocabolari estesi ($V > 256$) i conteggi gerarchici $N_{kv}^{(l)}$ vengono accumulati in un tampone compatto e consolidati periodicamente in matrici sparse CSR in singola precisione (riducendo di oltre dieci volte la memoria rispetto a matrici dense su gerarchie profonde), mentre la propagazione gerarchica tra strati promossi online sfrutta l'indicizzazione diretta del genitore unico in tempo lineare anziché prodotti matriciali densi. I momenti incrociati $(M_{xx,c}, M_{xy,c})$ del livello condizionale $l_{\mathrm{cond}}$ vengono accumulati nel sottospazio ortonormale canonico $B = U_W$ ($d_c = \ell = 128$ invece di $D = 452$), ordinando il blocco per concetto attivo ed eseguendo un singolo prodotto matriciale compatto per concetto; la risoluzione empirico-bayesiana è vettorizzata a blocchi e la valutazione di $\theta(x)$ è sparsa sui soli concetti con responsabilità non trascurabile, eliminando qualsiasi tensore intermedio tridimensionale.
4. **Calibrazione condizionale a memoria limitata:** la valutazione della normalizzazione esponenziale sull'intero vocabolario $V = 32.000$ avviene a sotto-blocchi di $256$ righe per volta su un insieme di calibrazione limitato, pre-calcolando una sola volta i logaritmi della base gerarchica e verificando simultaneamente l'intera griglia delle regolarizzazioni $\lambda$ e delle temperature $\beta$.

---

### 3 · Addestramento su un testo

L'addestramento generativo su grandi corpus procede su CPU attraverso un unico flusso riprendibile con capacità automaticamente proporzionale alla memoria fisica disponibile della macchina (senza tetti fissi arbitrari su memoria, concetti o strati):

1. **Costruzione deterministica dello spazio semantico esatto PMI-vMF.** Sul campione iniziale del corpus (fino a $2$ milioni di simboli) si estraggono in circa $10$ secondi su CPU la matrice sparsa SPPMI consolidata senza collisioni di hash su tutti i $V = 32.000$ simboli, la base bersaglio a norma unitaria $U_y \in \mathbb{R}^{V \times \ell}$ ($\ell = 128$), le due basi di contesto $E_x^{(1)}, E_x^{(2)} \in \mathbb{R}^{V \times d_x}$ ($d_x = 56$) e le salienze informative.
2. **Warmup incrementale di scala, proiezione predittiva e sottospazio condizionale.** Sui primi $262.144$ simboli il flusso calcola media, deviazione standard e momenti globali $(G_{xx}, G_{xy})$, ricavando immediatamente $W_0$, il sottospazio isotropo di instradamento $W_{\mathrm{proj}}$ ($r \le 32$) e la base ortonormale canonica $B = U_W$ ($d_c = \ell = 128$) in meno di $25$ secondi, eliminando l'attesa di lettura completa del corpus prima dell'avvio dell'apprendimento.
3. **Apprendimento incrementale, crescita multi-strato e telemetria live completa.** Nei primi $20.000$ simboli il grafo di partenza viene scoperto sul sottospazio predittivo su $4$–$5$ strati ben spaziati; da lì in poi il flusso somma statistiche del grafo, conteggi sparsi CSR su tutti i livelli e momenti incrociati dell'operatore condizionale $W_c$ nel sottospazio $B$. Ogni $200.000$ righe vengono valutate la crescita morfogenetica (che fa avanzare congiuntamente strati, concetti e risoluzione condizionale $K_{\mathrm{cond}}$ conservando i momenti dei concetti non divisi) e la NLL di validazione in tempo reale sull'intera griglia di lisciamento e regolarizzazione. Sia il grafo ispezionabile (comprensivo dei simboli in ingresso e in uscita letti direttamente dai conteggi CSR vivi) sia le risposte di prova con il relativo cammino causale vengono aggiornati durante il flusso tramite la lettura transitoria della testa calibrata live, rilasciata subito dopo l'emissione per mantenere costante l'impronta di memoria. Periodicamente lo stato esatto viene salvato atomicamente su disco per pausa e ripresa senza rileggere blocchi precedenti né duplicare conteggi.
4. **Chiusura della testa e salvataggio compatto in streaming.** Terminato il flusso, la testa calibra $(\kappa, \text{grafo}, \lambda, \beta)$ sulle righe di calibrazione e scrive in streaming su disco il formato binario v4 con i soli tensori numerici del grafo, della proiezione $W_{\mathrm{proj}}$, della base condizionale $B$, dell'operatore condizionale $W_c$ e dei conteggi sparsi CSR, evitando di duplicare la matrice densa di probabilità su disco (ricostruita esattamente al caricamento).

---

### 4 · Inferenza

Sia nell'interfaccia interattiva sia nei pacchetti esportati, l'inferenza utilizza direttamente il grafo dei concetti e il cursore causale a stato costante:

1. **Aggiornamento in tempo costante $\mathcal{O}(D)$.** Ogni simbolo del prompt o generato aggiorna gli accumulatori causali della riga in frazioni di millisecondo senza dipendere dalla lunghezza del documento.
2. **Valutazione esatta della distribuzione.** Per una singola posizione generata, il vettore $X_t \in \mathbb{R}^D$ viene standardizzato, proiettato in $\mathbb{R}^r$ e nel sottospazio canonico $\mathbb{R}^{d_c}$, instradato sui livelli del grafo e valutato sui soli concetti con responsabilità non trascurabile per formare $\theta(X_t) \in \mathbb{R}^\ell$; un singolo prodotto vettore-matrice $\theta(X_t) U_y^\top$ aggiorna esattamente la distribuzione gerarchica di base $p_{\mathrm{base}}(\cdot \mid X_t)$ su tutto il vocabolario $V = 32.000$ in pochi millisecondi su CPU.
3. **Ispezionabilità completa per strato.** Conservando per ogni strato anche i centri nello spazio originale delle caratteristiche di contesto accanto ai conteggi propri di ciascun livello, il grafo visualizza accuratamente per ogni nodo di ogni livello sia i simboli tipici in ingresso sia i simboli tipici in uscita, insieme agli archi multi-genitore e agli archi di esitazione.

---

### 5 · Complessità computazionale e di memoria

Siano $n$ e $m$ righe e colonne di una tabella; nel dominio testuale siano $T$ la lunghezza del documento, $V$ la cardinalità del vocabolario, $D$ la larghezza della riga numerica causale, $r \le 32$ la dimensione del sottospazio di instradamento, $d_c = \min(D, \ell)$ la dimensione del sottospazio canonico condizionale, $\ell$ la dimensione della base bersaglio PMI-vMF, $K_{\mathrm{tot}} = \sum_{l=1}^L K_l$ i concetti del grafo, $\mathrm{nnz}_{\mathrm{tot}} \ll K_{\mathrm{tot}} V$ gli elementi non nulli dei conteggi sparsi CSR, $K_{\mathrm{cond}}$ i concetti del livello condizionale e $N_b$ le righe di un blocco di streaming.

| Operazione | Dominio tabulare relazionale | Tabellare causale unificato (ACAN 13.1) | Trasformatore ad attenzione densa ($L_{\mathrm{tr}}$ strati, larghezza $D_{\mathrm{tr}}$) |
|---|---|---|---|
| Apprendimento di un blocco $N_b$ | $\mathcal{O}(n\,K_{\mathrm{tot}}\,m + n\,D_p^2)$ | $\mathcal{O}\!\big(N_b\,(D d_c + K_{\mathrm{tot}} r + d_c^2 + d_c\ell)\big)$ | $\mathcal{O}\!\big(N_b(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + L_{\mathrm{tr}} T D_{\mathrm{tr}} + V D_{\mathrm{tr}})\big)$ |
| Distribuzione completa su $V$ | $\mathcal{O}(K_{\mathrm{tot}}\,m + D_p C)$ | $\mathcal{O}\!\big(K_{\mathrm{tot}} r + K_L V + D d_c + d_c \ell + V \ell\big)$, **indipendente da $T$** | $\mathcal{O}(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + L_{\mathrm{tr}} T D_{\mathrm{tr}} + V D_{\mathrm{tr}})$ |
| Stato causale lungo il documento $T$ | $\mathcal{O}(1)$ per riga | $\mathcal{O}(D)$ **costante in $T$** | $\mathcal{O}(L_{\mathrm{tr}} T D_{\mathrm{tr}})$, lineare in $T$ |
| Memoria di addestramento al crescere di $N$ | $\mathcal{O}(K_{\mathrm{tot}} m + K_{\mathrm{cond}} D_p^2)$ | $\mathcal{O}(\mathrm{nnz}_{\mathrm{tot}} + K_{\mathrm{cond}} d_c^2)$, **12,5× più compatta in $W_c$** | $\mathcal{O}(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + V D_{\mathrm{tr}})$ + stato ottimizzatore |

---

### 6 · Caratterizzazione sperimentale

#### 6.1 · Dataset tabulari di riferimento (verifica completa dell'algoritmo unico)

La seguente tabella riporta i risultati fuori campione misurati con **lo stesso identico algoritmo unificato** (senza alcuna specializzazione per dataset) sulle partizioni stratificate 80/20 della suite di regressione qualitativa, confrontando la versione precedente con l'aggiunta dell'operatore condizionale intra-concetto guidato dal criterio accoppiato 1-SE.

| Dataset | Osservazioni / attributi | Partizioni | Accuratezza precedente | Accuratezza ACAN 13 | NLL fuori campione | Attivazione operatore $W_c$ |
|---|---:|---:|---:|---:|---:|---:|
| **Gioco sintetico (XOR + rumore)** | 300 / 5 | 5 | 100,0% | **100,0%** | 0,0007 | 0/5 (concetti puri ottimali) |
| **Iris** | 150 / 4 | 10 | 98,0% | **98,0%** | 0,0663 | 0/10 (concetti puri ottimali) |
| **Wine** | 178 / 13 | 10 | 97,8% | **97,8%** | 0,1102 | 0/10 (concetti puri ottimali) |
| **Vote** (categoriali con omissioni) | 435 / 16 | 5 | 96,3% | **96,3%** | 0,1023 | 1/5 (selettiva 1-SE) |
| **Breast Cancer** | 569 / 30 | 5 | 96,1% | **96,5%** | 0,1517 | 4/5 ($-9{,}8\%$ NLL) |
| **Digits** (64 descrittori, 10 classi) | 1.797 / 64 | 3 | 97,6% | **97,7%** | 0,2489 | selettiva 1-SE |
| **Sonar** (60 bande spettrali) | 208 / 60 | 5 | 90,0% | **90,0%** | 0,5679 | 0/5 (concetti puri ottimali) |
| **Vehicle** (18 descrittori geometrici) | 846 / 18 | 3 | 79,2% | **81,6%** | 0,3674 | 1/3 ($+2{,}4\%$ acc., $-8{,}8\%$ NLL) |

Il criterio accoppiato 1-SE preserva al millesimo i dataset già risolti in modo ottimale dai soli concetti puri (Gioco XOR, Iris, Wine) e apporta guadagni netti dove i confini decisionali obliqui interni ai concetti contengono informazione predittiva reale (Breast Cancer, Digits e Vehicle).

#### 6.2 · Modellazione linguistica unificata su WikiText-2 ($V = 32.000$, zero n-grammi, zero colonne di identità)

Su WikiText-2 tokenizzato con vocabolario $V = 32.000$, codificato nella sola tabella numerica causale PMI-vMF esatta a doppio ruolo ($\ell = 128$, $d_x = 56$, $D = 452$, zero collisioni di hash, nessuna colonna di identità discreta e nessuna memoria episodica esterna) e appreso su CPU dall'unico modello concettuale con warmup incrementale della scala e conteggi gerarchici sparsi CSR:

| Configurazione (stesso insieme di verifica indipendente) | Simboli letti | Strati / concetti (lavoro / grafo / $K_{\mathrm{cond}}$) | Dimensione salvataggio | NLL (nat/simbolo) | Perplessità |
|---|---:|---:|---:|---:|---:|
| Riferimento uniforme prima della lettura ($\log V$) | 0 | — | — | 10,3735 | 32.000,0 |
| Distribuzione marginale non contestuale (unigramma) | 200.000 | — | — | 7,5901 | 1.978,5 |
| Versione precedente senza trucchi di identità (grafo cieco al bersaglio) | 200.000 | — | ~110 MB | 7,4082 | 1.649,5 |
| ACAN 12.4 unificato (sottospazio predittivo + $W_c$, crescita online) | 2.000.000 | 8 / 541 / 1.096 / 61 | 247,2 MB | 5,6868 | 294,9 |
| ACAN 13.0 unificato (doppio ruolo esatto, warmup, crescita multi-strato, CSR) | 2.000.000 | 11 / 751 / 2.333 / 81 | 75,6 MB | 5,4924 | 242,8 |
| **ACAN 13.1 unificato (sottospazio canonico $B = U_W$, $K_{\mathrm{cond}}$ scalabile, RAM adattiva)** | **2.000.000** | **11 / 751 / 2.333 / 751** | **104,3 MB** | **5,4129** | **224,3** |

Lungo la corsa da due milioni di simboli il grafo parte dal bootstrap su $4$ strati ($[4, 10, 23, 56]$, $93$ concetti) e cresce autonomamente per divisioni locali validate dal criterio 1-SE fino a **$11$ strati e $2.333$ concetti complessivi** ($[4, 10, 23, 56, 81, 117, 170, 246, 357, 518, 751]$). Grazie al sottospazio canonico condizionale $B = U_W$ ($d_c = 128$ anziché $D = 452$, riduzione di $12{,}5\times$ della memoria quadratica) e alla conservazione dei momenti dei concetti non divisi, la risoluzione dell'operatore condizionale $K_{\mathrm{cond}}$ non si arresta più a $81$ concetti ma cresce congiuntamente allo strato di lavoro fino a **$K_{\mathrm{cond}} = 751$** ($+9{,}3\times$ sullo stesso budget di memoria). La NLL live decresce con continuità lungo l'intera corsa ($5{,}875 \to 5{,}732 \to 5{,}631 \to 5{,}588 \to 5{,}538 \to 5{,}512 \to 5{,}417$), raggiungendo alla verifica finale **$5{,}4129$ nat/simbolo** (**perplessità $224{,}3$**, ovvero **$-0{,}080$ nat / $-18{,}5$ punti di perplessità** rispetto ad ACAN 13.0 e **$-0{,}274$ nat / $-70{,}6$ punti** rispetto ad ACAN 12.4) con parità numerica esatta **$0{,}00 \times 10^{0}$** al ricaricamento da disco e zero n-grammi o scorciatoie di identità. Rimosso ogni tetto fisso su budget di memoria, concetti massimi e profondità massima degli strati, il medesimo codice scala automaticamente con la RAM disponibile della macchina ospite.
