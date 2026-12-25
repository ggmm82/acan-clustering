# ACAN 13.3 · Unificazione Tabellare-Generativa su Grafo Gerarchico di Concetti

Versione **13.3** — **modello unico unificato con operatore condizionale nel sottospazio canonico, esecuzione streaming compatta su CPU multi-core e scalatura adattiva alla memoria**.

> **Un solo grafo.** Una riga contiene ciò che si conosce quando si deve fare una previsione. Su una tabella può essere una misura con una classe da prevedere. Su un testo è il prefisso già letto con il prossimo simbolo come esito. Il codec converte il prefisso in numeri. Il grafo raggruppa le righe simili, accumula evidenza e legge gli esiti dal generale al particolare. Lo stesso criterio decide se una nuova distinzione aiuta a prevedere dati esclusi dai conteggi.

## Matematica

ACAN 13.3 formula l'apprendimento non supervisionato, la classificazione e regressione tabulare e la generazione sequenziale all'interno di una singola teoria probabilistica e geometrica fondata su quattro pilastri: le **statistiche sufficienti estensive additive**, la **geometria di Huygens-Steiner per la scoperta e la crescita morfogenetica multi-strato dei concetti**, la **geometria direzionale a norma limitata a doppio ruolo dello spazio bersaglio** e l'**operatore condizionale esponenziale intra-concetto in forma chiusa nel sottospazio canonico**.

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

#### 3.1 · Quanto conta una co-occorrenza

Due parole rare comparse insieme una sola volta possono avere un rapporto osservato/atteso molto alto. Per decidere quali associazioni rappresentare nello spazio limitato delle colonne, conta anche quante volte le osserviamo. Usiamo due blocchi di righe, uno per il predecessore immediato (peso 1) e uno per le distanze 2, 3 e 4 (pesi 0,5, 0,25 e 0,15). Le colonne corrispondono ai possibili simboli successivi. Un fine documento interrompe le coppie.

**Come rappresentare anche i simboli che compaiono tardi.** Prima di fissare gli assi contiamo le $N$ posizioni di addestramento e le $n_v$ occorrenze di ciascun simbolo. Assegniamo a ogni posizione una priorità casuale indipendente, con seme riproducibile. Teniamo i due milioni di valori più bassi o tutte le posizioni se sono meno. Per ogni simbolo mancante aggiungiamo la sua posizione di priorità minima. Ogni esempio conserva i propri predecessori reali nel documento. La vicinanza nel campione non crea associazioni.

Se restano $S$ esempi, di cui $s_v$ con simbolo finale $v$, il peso di ciascuno, prima del fattore di distanza, è

$$w_v=\frac{S}{N}\frac{n_v}{s_v},\qquad s_v w_v=S\frac{n_v}{N}.$$

A parità di $s_v$ le occorrenze di $v$ hanno la stessa probabilità di entrare. La seconda uguaglianza spiega perché garantire un esempio anche ai simboli rari conserva le proporzioni originali. Se $S=N$ ogni esempio pesa uno. Le frequenze di base provengono sempre dal conteggio completo. L'approssimazione riguarda la distribuzione dei contesti di ciascun simbolo.

Chiamiamo $n_{rv}$ il conteggio pesato. Se riga e simbolo fossero indipendenti ci aspetteremmo $e_{rv}=n_{r\cdot}n_{\cdot v}/n_{\cdot\cdot}$. Per le celle con $n_{rv}>e_{rv}$ calcoliamo la radice della devianza di Poisson
$$M_{rv}=\sqrt{2\left[n_{rv}\log(n_{rv}/e_{rv})-n_{rv}+e_{rv}\right]}.$$
Tutte le altre celle valgono zero, incluse quelle assenti. A parità di rapporto, moltiplicare entrambi i conteggi per nove triplica il peso. Con frequenze frazionarie questa quantità misura una divergenza e non dà un valore di significatività. La matrice resta sparsa. Una SVD troncata approssimata per iterazione di sottospazio, $M\approx U_s\Sigma_sV_s^\top$, fornisce tre rappresentazioni. Indichiamo con $\pi$ le frequenze dei simboli regolarizzate con mezzo conteggio per simbolo.

1. **Base bersaglio direzionale limitata in norma ($U_y \in \mathbb{R}^{V \times \ell}$):** dai vettori singolari destri pesati $\tilde{u}_v = (V_s \Sigma_s^{1/2})_v$ si proietta ogni simbolo sulla sfera unitaria e si centra rispetto a $\pi$:
   $$u_v = \frac{\tilde{u}_v}{\max(\|\tilde{u}_v\|_2, \varepsilon)} - \sum_{v'=1}^V \pi_{v'} \frac{\tilde{u}_{v'}}{\max(\|\tilde{u}_{v'}\|_2, \varepsilon)}, \qquad \|u_v\|_2 \le 2$$
   La norma uniformemente limitata garantisce che nessun simbolo raro possa far esplodere l'esponente della famiglia esponenziale condizionale, rendendo l'operatore lineare intra-concetto ben condizionato su tutto il vocabolario.
2. **Base di contesto immediato ($E_x^{(1)} \in \mathbb{R}^{V \times d_x}$):** estratta dalle prime $V$ righe dei vettori singolari sinistri $U_s \Sigma_s^{1/2}$, proiettata sulla sfera, centrata e standardizzata in $L^2(\pi)$. Cattura il ruolo sintattico e lessicale di transizione immediata del simbolo $w_t$ verso $w_{t+1}$.
3. **Base di contesto ampio ($E_x^{(2)} \in \mathbb{R}^{V \times d_x}$):** estratta dalle seconde $V$ righe dei vettori singolari sinistri $U_s \Sigma_s^{1/2}$, normalizzata e standardizzata allo stesso modo. Cattura l'informazione contestuale e tematica dei simboli precedenti a distanza $\delta \ge 2$ e delle tracce di lungo raggio.
4. **Salienza informativa ($g_{\mathrm{sal}}(v) \in [0{,}05,\, 1]$):** funzione monotona crescente dell'autoinformazione $-\log \pi_v$ ancorata tra il simbolo più frequente e il novantacinquesimo percentile, con $g_{\mathrm{sal}}(\langle\mathrm{eos}\rangle) = 0$.

Se tutte le direzioni di un simbolo sono vuote, il codec ne distingue l'identità in ingresso con un vettore unitario ottenuto da una proiezione gaussiana a seme fisso. Un simbolo assente dal training ha la stessa coordinata bersaglio degli altri simboli assenti. La proiezione serve a distinguere ingressi privi di evidenza e non assegna loro una continuazione preferita.

Per i dataset tabulari relazionali con $C$ classi discrete, il ruolo della base bersaglio $U_y$ è svolto senza alcuna modifica dall'esatto **simplesso regolare centrato di norma unitaria** $U_y \in \mathbb{R}^{C \times (C-1)}$ ottenuto per ortogonalizzazione di Helmert normalizzata ($\|u_c\|_2 = 1$, $\sum_{c=1}^C u_c = 0$), che nel caso binario ($C = 2$) coincide con $u_0 = -1$, $u_1 = +1$.

#### 3.2 · Dal profilo al concetto e al dettaglio

Due simboli possono svolgere lo stesso ruolo e avere continuazioni diverse. Usare soltanto il centro del gruppo li renderebbe indistinguibili. Usare soltanto le coordinate della SVD lascerebbe al grafo il compito di riscoprire lo stesso ruolo in molte frasi. Per questo la riga contiene entrambe le informazioni.

Prepariamo una tabella di profili osservati $a_v=[E_x^{(1)}[v],u_v[1:d_x]]$. Il primo livello di concetti si impara con la stessa regola delle tabelle, senza etichetta. Dato il profilo $a_v$, il peso di un concetto $k$ è proporzionale alla sua massa $M_k$ e alla verosimiglianza del profilo secondo quel concetto. Le appartenenze morbide $T_{vk}$ sommano a uno. Per descrivere i dettagli usiamo la seconda vista $f_v=E_x^{(2)}[v]$ e la frequenza di addestramento $n_v$.

$$T_{vk}=\frac{M_k\,p(a_v\mid k)}{\sum_j M_j\,p(a_v\mid j)}.$$

$$\mu_k=\frac{\sum_v n_v T_{vk} f_v}{\sum_v n_v T_{vk}},\qquad R_v=f_v-\sum_k T_{vk}\mu_k.$$

Il centro è la media che minimizza la somma degli scarti quadratici pesati per quel gruppo. Una massa nulla dà centro zero. A centri fissati vale $F=T\mu+R$. Un simbolo può appartenere a più gruppi e conserva lo scarto dalla loro media. Questa identità riguarda il profilo compresso $F$. Non implica che la SVD sia invertibile o che il grafo conservi ogni dettaglio del testo.

Il codec conserva $z_v=[T_v,R_v]$. Le righe di un documento hanno un ordine, quindi possiamo anche riassumere le coordinate già viste. L'aggiornamento usa l'orizzonte breve di otto passi.

$$h_0=0,\qquad h_{t+1}=\frac{7}{8} h_t+\frac{1}{8} z_{w_t}.$$

La riga contiene $[z_{w_t},h_t]$ e osserva la traccia **prima** di inserirvi il simbolo corrente. Per esempio, alla seconda posizione la traccia contiene un ottavo delle coordinate della prima. Il bersaglio è ancora assente. Le medie più lunghe usano i profili descritti sotto. Una tabella senza ordine non riceve tracce temporali.

#### 3.3 · Una singola riga numerica causale per ogni posizione del testo

Dato un documento $(w_0, w_1, \dots, w_{T-1})$ di lunghezza arbitraria $T \ge 2$, il codec causale costruisce una matrice puramente numerica di $T - 1$ righe $X_t \in \mathbb{R}^D$, una per ogni posizione $t \in \{0, \dots, T - 2\}$, con esito $y_t = w_{t+1}$. Ogni riga riunisce simultaneamente più punti di vista causali sul passato senza mai guardare oltre $t$, eliminando le coordinate periodiche spurie di fase:

1. **Ordine locale immediato a doppio ruolo ($X_t^{\mathrm{loc}}$):** per il simbolo corrente $w_t$ affianca il profilo di transizione uscente $E_x^{(1)}[w_t]$ e il profilo semantico entrante $U_y[w_t]_{1:d_x}$ (permettendo al modello di distinguere contemporaneamente cosa segue tipicamente $w_t$ e quale classe semantica $w_t$ stesso rappresenta), seguiti dai due predecessori $[m_{t,1}\,E_x^{(2)}[w_{t-1}],\, m_{t,2}\,E_x^{(2)}[w_{t-2}]]$ e dagli indicatori binari di presenza $m_{t,\delta} = \mathbb{I}[t \ge \delta]$ che codificano senza distorsione l'inizio del documento.
2. **Tracce esponenziali multi-scala pesate per salienza ($X_t^{\mathrm{ema}}$):** per gli orizzonti temporali $h \in \{8, 64, 512\}$, la riga contiene le medie mobili esponenziali causali nella base di contesto ampio $E_x^{(2)}$ pesate per salienza informativa:
   $$u_t^{(h)} = \frac{\sum_{i=0}^{t-1} (1 - \alpha_h)^{t-1-i}\,g_{\mathrm{sal}}(w_i)\,E_x^{(2)}[w_i]}{\max\!\big(\sum_{i=0}^{t-1} (1 - \alpha_h)^{t-1-i}\,g_{\mathrm{sal}}(w_i),\; \varepsilon\big)}, \qquad \alpha_h = \frac{1}{h}$$
   Poiché punteggiatura e connettivi frequenti ricevono peso minimo mentre termini portatori di contenuto hanno salienza prossima a $1$, le tracce conservano la coerenza tematica su frase, paragrafo e documento.
3. **Prefisso e scalari causali.** Le medie cumulative ed esponenziali arrivano fino a $t-1$. Il simbolo in posizione $t$ è già presente nelle colonne locali. Al primo simbolo le medie sono nulle e dopo la fine del documento ripartono da zero.
   $$u_t^{(\infty)} = \frac{\sum_{i=0}^{t-1} g_{\mathrm{sal}}(w_i)\,E_x^{(2)}[w_i]}{\max\!\big(\sum_{i=0}^{t-1} g_{\mathrm{sal}}(w_i),\; \varepsilon\big)}$$
   accompagnata dal logaritmo della lunghezza del prefisso $\log(1 + t)$ e dalla salienza istantanea del simbolo corrente $g_{\mathrm{sal}}(w_t)$.

Con $K_0$ appartenenze, due predecessori e tre medie esponenziali, la larghezza dei predittori è $D=8d_x+4+2(K_0+d_x)$ nella configurazione standard. La larghezza dipende dal dizionario appreso e rimane fissa lungo il documento. Il cursore aggiorna lo stato in tempo e memoria $\mathcal O(D)$ per simbolo. La previsione completa comprende anche il costo del grafo e della distribuzione sul vocabolario.


---

### 4 · Sottospazio predittivo, grafo gerarchico DAG e operatore condizionale intra-concetto

#### 4.1 · Orientamento predittivo del sottospazio di instradamento

Sulle tabelle relazionali con attributi bersaglio espliciti, le colonne bersaglio partecipano direttamente alla densità congiunta di scoperta dei concetti con peso bilanciato pari a quello di tutti i predittori. Nel dominio generativo, dove l'esito $y_t \in \{1, \dots, V\}$ ha cardinalità dell'ordine di $32.000$ e non può essere espanso in una codifica binaria di $32.000$ colonne, una scoperta dei concetti puramente non supervisionata su $X_t \in \mathbb{R}^D$ risulterebbe cieca rispetto al simbolo successivo, sprecando concetti lungo direzioni ad alta varianza ma irrilevanti per $y_t$.

ACAN 13 risolve il problema durante un **breve warmup incrementale della scala** (limitato per impostazione predefinita a $N_{\mathrm{warm}} = 262.144$ righe sui flussi numerici con base bersaglio esterna, anziché rileggere decine di milioni di righe prima di iniziare ad apprendere), accumulando i momenti incrociati globali additivi tra predittori e base bersaglio:
$$G_{xx} = \sum_{r=1}^{N_{\mathrm{warm}}} x_r x_r^\top, \qquad G_{xy} = \sum_{r=1}^{N_{\mathrm{warm}}} x_r u_{y_r}^\top$$
Il prefisso iniziale determina la scala della tabella e le direzioni predittive. Se cambia la distribuzione del corpus, le statistiche del prefisso possono essere poco rappresentative. Dalle covarianze standardizzate globali $\Sigma_{xx,0}$ e $\Sigma_{xy,0}$ si risolve in forma chiusa l'operatore lineare globale empirico-bayesiano:
$$W_0 = \big(\Sigma_{xx,0} + \lambda_0 I_D\big)^{-1} \Sigma_{xy,0} \in \mathbb{R}^{D \times \ell}$$
La matrice di covarianza delle predizioni $C_z = W_0^\top (\Sigma_{xx,0} / N_{\mathrm{warm}}) W_0 \in \mathbb{R}^{\ell \times \ell}$ viene diagonalizzata estraendo i primi $r = \min(D, \ell, 32)$ autovettori principali $Q_r$ con autovalori $\gamma_1 \ge \dots \ge \gamma_r > 0$. La proiezione di instradamento:
$$W_{\mathrm{proj}} = W_0\,Q_r \in \mathbb{R}^{D \times r}, \qquad z_r = \frac{x_{\mathrm{std},r}\,W_{\mathrm{proj}} - \mu_z}{\sigma_z} \in \mathbb{R}^r$$
gode di due proprietà fondamentali:
1. **Allineamento al bersaglio:** ogni coordinata di $z_r$ è una direzione lineare di massima capacità predittiva verso lo spazio semantico del simbolo successivo $u_{y_r}$.
2. **Scala delle direzioni.** Sul prefisso di stima, la normalizzazione degli autovettori rende la covarianza empirica delle coordinate proiettate prossima all'identità. Questo riduce la collinearità globale. All'interno di un singolo concetto possono restare correlazioni.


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
   $$q_k(x)=\frac{T_k^{(L)}(x)^a}{\sum_j T_j^{(L)}(x)^a},\qquad p_{\mathrm{base}}(v\mid x)=\sum_k q_k(x)\,p_L(v\mid k).$$
   In uno spazio predittivo proiettato, più coordinate possono ripetere la stessa informazione. Il prodotto delle densità diagonali può allora assegnare quasi tutta la probabilità a un solo concetto. Sulle righe di calibrazione confrontiamo $a=1,1/2,1/4$. Manteniamo $a=1$ se non c'è proiezione o il guadagno medio di log-probabilità della base non supera un errore standard accoppiato. Con $a<1$ anche i concetti vicini contribuiscono di più. Questa calibrazione riguarda soltanto la lettura categoriale. Appartenenze di training, CP, conteggi e temperatura di generazione restano invariati.
2. **Operatore condizionale lineare intra-concetto ($W_c$) nel sottospazio canonico predittivo con shrinkage gerarchico e centratura ortogonale.** Nelle tabelle a bassa dimensionalità (come i dataset tabulari classici) l'operatore opera direttamente nello spazio completo dei predittori osservati ($d_c = D_p$, matrice di proiezione $B = I_{D_p}$). Sulle tabelle causali ad alta dimensionalità con base bersaglio esterna ($D_p > \ell$, ad esempio $D_p = 606$ e $\ell = 128$), ACAN 13.3 estrae durante il warmup la decomposizione ai valori singolari troncata dell'operatore globale $W_0 = U_W \Sigma_W V_W^\top$ e definisce la base ortonormale esatta del **sottospazio canonico predittivo** $B = U_W \in \mathbb{R}^{D_p \times d_c}$ ($d_c = \ell = 128$, $B^\top B = I_{d_c}$), entro cui $W_0$ giace integralmente senza errore di approssimazione ($B B^\top W_0 = W_0$). Poiché la dimensione quadratica delle matrici dei momenti si riduce di un fattore $(D_p / d_c)^2 \approx 12{,}5\times$ (e il costo di risoluzione di oltre $40\times$), il livello condizionale $l_{\mathrm{cond}}$ può scalare congiuntamente allo strato di lavoro fino a centinaia o migliaia di concetti ($K_{\mathrm{cond}}$ proporzionale alla RAM disponibile, senza tetti fissi arbitrari). Posto $\tilde{x}_r = B^\top x_r \in \mathbb{R}^{d_c}$, ogni concetto $c \in \{1, \dots, K_{\mathrm{cond}}\}$ accumula in una sola passata le **statistiche incrociate estensive additive**:
   $$C_c = \sum_r w_{rc}, \qquad U_{x,c} = \sum_r w_{rc}\,\tilde{x}_r, \qquad U_{y,c} = \sum_r w_{rc}\,u_{y_r}$$
   $$M_{xx,c} = \sum_r w_{rc}\,\tilde{x}_r \tilde{x}_r^\top, \qquad M_{xy,c} = \sum_r w_{rc}\,\tilde{x}_r u_{y_r}^\top$$
   Dalle covarianze centrate interne $\Sigma_{xx,c} = M_{xx,c} - C_c\,\mu_{x,c}\mu_{x,c}^\top$ e $\Sigma_{xy,c} = M_{xy,c} - C_c\,\mu_{x,c}\mu_{y,c}^\top$ (con $\mu_{x,c} = U_{x,c}/C_c$), l'operatore locale di ogni concetto è risolto in forma chiusa empirico-bayesiana verso l'operatore del proprio concetto genitore $W_{\mathrm{par}(c)}$ (o verso il prior globale esatto $B^\top W_0$ alla radice):
   $$W_c = \big(\Sigma_{xx,c} + \lambda I_{d_c}\big)^{-1}\big(\Sigma_{xy,c} + \lambda W_{\mathrm{par}(c)}\big) \in \mathbb{R}^{d_c \times \ell}$$
   **Come il contesto risale dai particolari al generale.** Una riga può appartenere per il 70% a una foglia e per il 30% a un'altra. Se entrambe hanno lo stesso unico padre, quel padre riceve il 100%. Se la seconda ha due padri in parti uguali, ne trasmette il 15% a ciascuno. Con $q^{(L)}=q$ e con le colonne della matrice dei legami $P$ normalizzate, la legge della probabilità totale dà
   $$q^{(l-1)}=P^{(l)}q^{(l)},\qquad \sum_c q_c^{(l-1)}=1.$$
   Così i conteggi della foglia e gli operatori dei suoi antenati interpretano la stessa riga. Quando gli operatori risiedono a un livello più generale $h<L$, si sottrae al predittore la media delle foglie, pesata con le stesse probabilità. Per un operatore nella foglia stessa si usano la sua media e la responsabilità locale $T_c^{(L)}$ con cui viene riconosciuta la riga. In quel caso non occorre risalire il grafo.
   $$m_c(x)=\begin{cases}\sum_k q_k^{(L)}(x)\,\tilde\mu_k^{(L)} & h<L,\\ \mu_{x,c} & h=L,\end{cases}\qquad r_c=\begin{cases}q_c^{(h)} & h<L,\\T_c^{(L)} & h=L,\end{cases}\qquad \theta(x)=\sum_c r_c(x) W_c^\top\big(\tilde x-m_c(x)\big).$$
   In assenza di legami fra due livelli si conserva la lettura indipendente. Anche i checkpoint precedenti mantengono le probabilità con cui erano stati calibrati.
3. **Famiglia esponenziale esatta normalizzata.** La prima stima inclina esponenzialmente la base gerarchica $p_{\mathrm{base}}$ lungo il parametro naturale $\theta(x)$ nella base bersaglio $U_y$:
   $$p(v \mid x) = \frac{p_{\mathrm{base}}(v \mid x)\,\exp\!\big(\beta\,\langle \theta(x),\, u_v \rangle\big)}{\sum_{v'=1}^{V} p_{\mathrm{base}}(v' \mid x)\,\exp\!\big(\beta\,\langle \theta(x),\, u_{v'} \rangle\big)}$$
   Nella calibrazione finale si confrontano tutte le coppie $(\lambda,\beta)$ sulle stesse righe escluse dai conteggi. Si conserva per ciascun $\lambda$ la direzione a bassa dimensione $\theta$, calcolando la normalizzazione sull'intero vocabolario per blocchi di 256 righe. Così la memoria delle probabilità temporanee cresce con $256 V$ anche quando le righe di calibrazione sono migliaia. Si ricostruisce solo l'operatore vincente. La correzione deve superare la base $\beta=0$ di più di un errore standard accoppiato (1,2 sulle tabelle con al massimo 256 classi).

4. **Quanto fidarsi del contesto.** Un simbolo può essere probabile perché è frequente in tutta la tabella, perché ricorre più del solito nei concetti riconosciuti, oppure perché la posizione della riga nel concetto lo favorisce. I tre contributi possono essere correlati. Se due di essi raccontano la stessa cosa, sommarli con peso pieno può rendere la previsione troppo sicura.

   Sia $p_0(v)$ la frequenza della categoria regolarizzata con un conteggio per esito. Quando la correzione locale supera il controllo precedente, poniamo

   $$f_v=\left(\log\frac{p_{\mathrm{base}}(v\mid x)}{p_0(v)},\quad\beta\,\langle\theta(x),u_v\rangle,\quad\log p_0(v)\right),\qquad p_s(v\mid x)=\frac{\exp(s^\top f_v)}{\sum_j\exp(s^\top f_j)}.$$

   Con $s=(1,1,1)$ si recupera esattamente la prima stima. Il primo termine è positivo quando il grafo rende una categoria più probabile rispetto alla sua frequenza. Il secondo descrive la differenza tra righe nello stesso concetto. Il terzo conserva la frequenza generale. Per la NLL a grafo fisso il gradiente è lo scarto tra le caratteristiche attese e quelle dell’esito osservato. La curvatura è la loro covarianza, quindi è semidefinita positiva.

   $$g=\sum_i\big(\mathbb E_{p_s}[f]-f_{y_i}\big),\qquad H=\sum_i\operatorname{Cov}_{p_s}(f),\qquad H\Delta=-g.$$

   Si prova un solo passo di Newton sulle righe di calibrazione. Si conserva la lettura iniziale se le tre direzioni sono indistinguibili, se un peso proposto è negativo o nullo, oppure se il guadagno medio non supera la soglia accoppiata precedente più $3/n$ nat. Quest’ultimo termine è una stima di primo ordine dell’ottimismo dovuto ai tre coefficienti stimati su $n$ righe. La verifica indipendente resta necessaria. Non si aggiungono concetti né predittori. Si memorizzano due esponenti e si incorpora il peso della seconda componente in $\beta$. La stessa lettura vale per ogni tabella con questo operatore.

5. **Come continuare a imparare fuori dalla proiezione iniziale.** Due righe possono essere quasi uguali nelle coordinate scelte sul primo campione e differire in una colonna che diventa utile più tardi. Suddividere ulteriormente le stesse coordinate non recupera quella differenza. Per ogni tabella numerica compressa nella base $B$ dell’operatore locale si raccolgono tre statistiche comuni all’intera gerarchia. Per la categoria $v$ si conservano il numero di esempi $n_v$ e la somma delle loro righe standardizzate $s_v$. Per tutte le righe insieme si sommano i prodotti $xx^\top$. Queste somme sopravvivono alle divisioni e alle fusioni.

   Indicando con $N$ il numero di righe, con $d$ il numero di attributi e con $\mu$ la media, si ottengono la covarianza empirica $C$ e una metrica regolarizzata $A$. La correzione diagonale, proporzionale a $\sqrt{d/N}$, stabilizza l’inversione quando i dati sono pochi. È una scelta di regolarizzazione.

   $$C=\frac{1}{N}\sum_i x_i x_i^\top-\mu\mu^\top,\qquad A=C+\frac{\operatorname{tr}C}{d}\sqrt{\frac{d}{N}}I,\qquad F^\top A F=I,\qquad B^\top A F=0.$$

   Per costruire $F$ si fattorizza $A=LL^\top$. Si prende una base ortonormale $Q$ del complemento di $L^\top B$ e si risolve $L^\top F=Q$. Le coordinate così ottenute distinguono variazioni che la base iniziale non descrive nella metrica regolarizzata. Il contesto si confronta con la direzione media di ciascun esito in questo spazio.

   $$r=F^\top(x-\mu),\quad m_v=F^\top(s_v-n_v\mu),\quad f_{v,4}=\frac{r^\top m_v}{\lVert r\rVert\sqrt{\lVert m_v\rVert^2+n_v\operatorname{tr}(F^\top C F)}}.$$

   Un vettore nullo dà contributo zero. Sotto indipendenza e per righe indipendenti centrate, la norma quadratica attesa della somma di $n_v$ vettori è $n_v\operatorname{tr}(F^\top C F)$. Questo riferimento attenua le direzioni sostenute da poche osservazioni. Il valore resta tra −1 e 1. Nelle sequenze le righe possono essere correlate, quindi si verifica il risultato fuori campione.

   Si aggiunge questa quarta coordinata allo stesso esponente del punto 4, partendo dal peso zero. Il passo a quattro coefficienti deve migliorare la lettura iniziale oltre la soglia accoppiata più $4/n$ e, se accettato anche il passo a tre, superare quest’ultimo oltre la soglia più $1/n$. Rimangono un’unica normalizzazione e un unico grafo. Con $V$ categorie, lo spazio aggiuntivo è $O(Vd+d^2)$, indipendente dalla lunghezza del testo. Si attiva se la stima di spazio per somme, fattori e matrici temporanee rientra in un quarto del budget interno. Il prodotto fra colonne costa $O(d^2)$ per riga. L’applicazione delle nuove coordinate a tutti gli esiti costa $O(V(d-\dim B))$ per previsione, oltre alla proiezione della riga. Si evita di memorizzare tutte le righe o le loro interazioni a coppie.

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
2. **Bootstrap, accumulo additivo e morfogenesi online multi-strato.** Sul prefisso iniziale entro la soglia di apprendimento (per esempio $20.000$ righe) il modello scopre il grafo di partenza disposto su $4$–$5$ strati ben spaziati. Superata la soglia, ogni blocco successivo somma esattamente le proprie statistiche allo strato di lavoro, i conteggi dell'esito (in formato sparso CSR consolidato periodicamente per $V > 256$) a tutti i livelli della gerarchia e i momenti incrociati al livello condizionale $l_{\mathrm{cond}}$. Quando nessun candidato è in valutazione, anche se il livello ha raggiunto la capacità stimata dalla RAM, un piccolo tampone scorrevole nello spazio proiettato ($r \le 32$ coordinate) propone una nuova generazione di concetti:
   - ordina i concetti per carico entropico $B_k=M_k H(\hat p_k)$, alto quando un concetto è frequente e lascia incerto l'esito. Una divisione richiede almeno 24 esempi locali e massa storica sufficiente. Una sola regione informativa può candidarsi. Richiedere contemporaneamente una frazione fissa dei $K$ concetti renderebbe la crescita impossibile quando il campione locale è limitato. L'asse di divisione è stimato dalla prima direzione sinistra della covarianza incrociata tra coordinate ed esiti locali, oppure dalla variabilità locale quando manca una direzione predittiva. Dopo la stima dei due figli si limita la contrazione delle varianze per contenere il picco di densità rispetto al genitore.
   - i concetti non divisi conservano integralmente sia i propri conteggi sparsi sia i propri momenti incrociati condizionali $(C_c, U_{x,c}, U_{y,c}, M_{xx,c}, M_{xy,c})$, mentre i figli ereditano come prior l'operatore $W_{\mathrm{par}(c)}$ del genitore stimato sull'intero flusso precedente;
   - quando le divisioni proposte richiedono più posti di quelli disponibili, due foglie con lo stesso genitore principale possono cedere un posto. I pesi sugli antenati si combinano in proporzione alle masse. Per ogni coordinata si ordinano le medie nella famiglia. Fra i vicini così individuati si conserva per ogni foglia il vicino a minor costo geometrico di lettura. Escluse le foglie da dividere, si ordinano le fusioni per perdita di informazione predittiva. Con $p_i,p_j$ distribuzioni degli esiti e $p_{ij}$ distribuzione sui conteggi riuniti, il costo in nat è
     $$\Delta_{ij}=(M_i+M_j)H(p_{ij})-M_i H(p_i)-M_j H(p_j)\ge 0.$$
     È la divergenza di Jensen–Shannon pesata per le masse e moltiplicata per la massa totale. Vale zero per distribuzioni identiche. Il criterio aiuta a evitare che due gruppi vicini ma con esiti diversi vengano sacrificati insieme. Si provano al massimo $\lfloor\sqrt{K_L}\rfloor$ scambi disgiunti per proposta. Questo limite regola il lavoro di ricerca. Il numero di concetti effettivo dipende dalla verifica predittiva.
   - lo scambio somma i conteggi e i momenti dei fratelli. I due nuovi figli raccolgono esiti dalle righe successive, senza attribuire arbitrariamente a un figlio gli esiti storici del concetto diviso. I livelli superiori conservano i propri conteggi. Il candidato sostituisce il livello corrente solo se vince, mantenendo gli stessi antenati e senza aggiungere uno strato duplicato.
   - per apprendere i genitori si classificano le stesse nuove righe di training alla risoluzione superiore e a quella candidata. Se $a_i$ e $b_i$ identificano i due concetti prevalenti, ogni osservazione incrementa una cella della matrice sparsa delle sovrapposizioni. Prima del giudizio si normalizza per figlio.
     $$J_{pc}=\sum_i\mathbf{1}\{a_i=p,b_i=c\},\qquad P(p\mid c)=\frac{J_{pc}}{\sum_jJ_{jc}}.$$
     Per esempio, se su 100 righe del figlio 70 provengono dal primo padre e 30 dal secondo, i pesi valgono 0,7 e 0,3. Con un solo padre osservato il suo peso vale uno. Una colonna ancora vuota conserva il legame di inizializzazione. In uno scambio il confronto usa il livello che rimane sopra quello sostituito. Le osservazioni di calibrazione non entrano in $J$. I pesi vengono fissati alla promozione e servono anche alla lettura. Il grafico mostra un campione di rami, mantiene visibile il padre principale di ciascun nodo e segnala quanta massa dei genitori è visibile. La continuità indica un legame esclusivo con un padre per cui quel nodo è l’unico figlio principale. Le parole più frequenti sono esempi e non identificano univocamente un concetto.
   - confronta il grafo corrente e il candidato sulle stesse righe escluse dai conteggi. Per ciascun grafo si cerca un singolo $\kappa$ per tutta la catena, sulla stessa griglia. Con $g_i=\log p_{\mathrm{cand}}(y_i\mid x_i)-\log p_{\mathrm{corr}}(y_i\mid x_i)$ si promuove il candidato solo se $\bar g$ supera un errore standard accoppiato. Il confronto riguarda la lettura categoriale gerarchica prima del raffinamento condizionale. La regola è un criterio di selezione, non una garanzia sul test futuro.
   - in assenza di una crescita attiva, la coppia di concetti più ridondante sullo strato di lavoro può essere **unita** additivamente solo se non peggiora la log-verosimiglianza di calibrazione oltre un decimo dell'errore standard accoppiato.

Sul testo si riservano fino a 4.096 righe equidistanti lungo la sequenza di calibrazione. Ogni riga viene calcolata sul proprio prefisso originale. Nella coda standard si fissano prima i blocchi della validazione finale, poi si estraggono a intervalli regolari fino a 128 blocchi tra quelli rimasti. Con un unico blocco lo si divide in due segmenti disgiunti. I prefissi di blocchi diversi rimangono separati. Questo distribuisce il giudizio su più brani a parità di numero di righe, riducendo il peso di un singolo argomento. Con più di 256 esiti la lettura live usa al massimo 512 posizioni equidistanti tra quelle valide, scelte prima di confrontare le alternative. A parità di rilevamento tutte predicono gli stessi esiti. La lettura finale usa una griglia più ampia. Il grafico distingue la curva provvisoria di calibrazione dalla validazione del checkpoint. Se manca una partizione di validazione separata la misura finale riusa il campione riservato. La NLL di test richiede un ulteriore insieme disgiunto. Sulle piccole tabelle il quinto riservato per calibrare la lettura rientra nei conteggi finali dopo la scelta dei parametri.

---

### 6 · Predizione

#### 6.1 · Completamento universale su dati tabulari con omissioni arbitrarie

Dato un vettore parzialmente osservato $x_\Omega$, la responsabilità a posteriori di ogni concetto a ciascun livello $l$ si calcola per **marginalizzazione analitica esatta** delle coordinate mancanti $\bar{\Omega}$, il cui integrale sui fattori indipendenti vale identicamente $1$:
$$T_k^{(l)}(x_\Omega) = \frac{\pi_k^{(l)} \prod_{j \in \Omega} p_j\!\big(x_j^{(l)} \;\big|\; z^{(l)} = k\big)}{\sum_{k'=1}^{K_l} \pi_{k'}^{(l)} \prod_{j \in \Omega} p_j\!\big(x_j^{(l)} \;\big|\; z^{(l)} = k'\big)}$$
Per qualunque attributo continuo incognito $u \notin \Omega$, l'aspettativa condizionata $\sum_k T_k^{(L)}(x_\Omega)\,g_{ku}^{(L)}$ (sommata al centro del livello superiore quando lo strato di lavoro opera sui residui) restituisce la predizione numerica esatta; per qualunque attributo categoriale incognito, la lettura gerarchica $p_{\mathrm{base}}(\cdot \mid x_\Omega)$ combinata con l'operatore condizionale intra-concetto $W_c$ (quando accettato dal test accoppiato 1-SE) restituisce l'intera distribuzione normalizzata sulle classi.

#### 6.2 · Generazione linguistica tramite cursore causale

Nel dominio testuale, per prevedere il simbolo successivo si costruisce la riga causale $X_t$ dal prefisso, la si proietta e si calcolano una sola volta le responsabilità delle foglie. I pesi calibrati $q$ combinano le distribuzioni dei simboli e risalgono gli archi fino al livello degli operatori. Il residuo del contesto corregge le probabilità e il risultato viene normalizzato sull'intero vocabolario. Le matrici sparse dei legami vengono riutilizzate per i token successivi. Non si crea una matrice di confronti fra posizioni del testo.

Un cursore causale mantiene lo stato della riga in memoria $\mathcal{O}(D)$ costante rispetto alla lunghezza generata (ultimi tre simboli, numeratori e denominatori delle tracce esponenziali, somma cumulativa dell'intero prefisso e lunghezza) e produce a ogni passo esattamente la medesima distribuzione della valutazione vettoriale in blocco, fino alla precisione di macchina. Il simbolo successivo viene estratto direttamente dalla distribuzione scalata alla temperatura scelta, senza penalità di ripetizione né filtri esterni.

#### 6.3 · Misure d'informazione e leggi di scala

Su un insieme di verifica indipendente di $N_{\mathrm{test}}$ posizioni si misurano la **log-verosimiglianza negativa media** (in nat per simbolo) e la **perplessità**:
$$\mathrm{NLL} = -\frac{1}{N_{\mathrm{test}}} \sum_{t=1}^{N_{\mathrm{test}}} \log p(w_{t+1} \mid w_{0:t}), \qquad \mathrm{PPL} = \exp(\mathrm{NLL})$$
Il riferimento uniforme è $\log V$, circa 10,3735 nat per $V=32.000$. A parità di concetti, se la distribuzione osservata è stabile, ogni nuovo conteggio modifica sempre meno la previsione. La NLL può appiattirsi o risalire. Per separare l'effetto della codifica dalla crescita del grafo, si confrontano le varianti sullo stesso test, mantenendo fissi vocabolario, posizioni, training e budget.

---

## Informatica

ACAN 13.3 implementa la teoria precedente in algebra lineare densa e sparsa compressa (CSR) su processori multicore standard, senza grafo di differenziazione automatica nell'apprendimento tabellare e sequenziale, con un solo motore unificato, persistenza binaria sicura priva di codice eseguibile ed esportazione autonoma del modello.

---

### 1 · Architettura del sistema e rappresentazione dei dati

Il sistema è strutturato in due componenti disaccoppiati comunicanti via HTTP autenticato:
- **Ambiente analitico e visuale interattivo:** offre sessioni isolate per scheda del browser, caricamento e tipizzazione automatica di tabelle relazionali, scoperta ed esplorazione visiva del grafo dei concetti, completamento predittivo universale, avvio e monitoraggio in tempo reale di addestramenti lunghi su corpus testuali, ispezione interattiva del grafo multi-strato (con parole tipiche in ingresso e in uscita a ciascun livello) e del cammino causale di ogni parola generata, oltre alla consultazione integrata di questo documento.
- **Servizio persistente di addestramento e inferenza:** gestisce la preparazione incrementale dei corpus, la costruzione deterministica del vocabolario sub-lessicale, l'esecuzione riprendibile degli addestramenti con salvataggio atomico periodico dello stato e dei checkpoint finali con verifica crittografica SHA-256, la conservazione continua della curva di validazione attraverso pause e riprese, e l'esposizione di interfacce standard di completamento e dialogo.

#### Tipizzazione tabulare e preparazione del corpus

1. **Tabelle strutturate.** File CSV, fogli di calcolo, JSON, Parquet e ARFF vengono normalizzati separando attributi numerici e categoriali; statistiche di scala e dizionari vengono stimati esclusivamente sui dati di addestramento, preservando le omissioni come maschere esplicite senza imputazioni arbitrarie.
2. **Corpus testuali e fasci documentali.** I documenti vengono tokenizzati su un vocabolario tipico di $V = 32.000$ simboli addestrato sul solo corpus di addestramento, separando ciascun documento con $\langle\mathrm{eos}\rangle$ affinché nessuna traccia temporale attraversi i confini di documento. La coda mescola con seme fisso gli intervalli originali del training. Ogni intervallo viene letto una sola volta per passata. Un documento che rientra nel limite di contesto rimane intero anche se supera il normale blocco di lettura. I blocchi numerici trasferiscono lo stato del prefisso al blocco successivo. Oltre il limite configurato il documento viene suddiviso.

---

### 2 · Pipeline algoritmica del motore concettuale unificato
Le due applicazioni usano la stessa procedura. La memoria di lavoro dipende anche dal numero di concetti e dai conteggi distinti.
Su qualunque tabella — relazionale o causale da testo — l'unico motore concettuale esegue la stessa pipeline vettorizzata progettata per mantenere costante la banda di memoria al crescere di strati e concetti:

1. **Ingresso numerico diretto in singola precisione senza allocazioni ridondanti:** per tabelle numeriche complete in singola precisione (come la tabella causale del testo) la standardizzazione opera sul posto senza conversioni in doppia precisione e impiega una maschera di presenza virtuale a zero byte, eliminando centinaia di megabyte di copie transitorie per blocco.
2. **Scansione diadica e generalizzazione bidimensionale:** i micro-concetti vengono aggregati tramite la decomposizione matriciale bidimensionale di Huygens-Steiner, garantendo costo lineare nel numero di righe del campione e assenza di tensori cubici.
3. **Instradamento a tasselli in cache, propagazione d'albero e compattazione geometrica ritardata:** sul flusso di addestramento il calcolo delle responsabilità sullo strato di lavoro procede a tasselli da $2.048$ righe residenti nella cache di terzo livello in singola precisione (riducendo l'impronta temporanea di oltre quaranta volte rispetto a matrici dense di blocco intero) con accumulo esatto delle statistiche sufficienti in doppia precisione. Per tutti gli strati gerarchici a genitore unico, l'appartenenza dei livelli superiori viene propagata verso la radice in tempo lineare $\mathcal{O}(N)$ per indicizzazione diretta invece di ripetere l'instradamento matriciale su ogni livello. Quando la morfogenesi online promuove un nuovo strato, il genitore immediato viene sempre conservato intatto per sostenere i concetti appena divisi, mentre eventuali strati intermedi più vecchi con rapporto inferiore a $1{,}75\times$ vengono compattati ritardatamente una volta consolidato lo strato figlio, impedendo l'accumulo di strati quasi duplicati e mantenendo compatti sia i conteggi sparsi CSR sia i salvataggi su disco.
4. **Revisione e lettura a blocchi.** Per scegliere una fusione online si esaminano tutte le $K(K-1)/2$ coppie nell'ordine del triangolo superiore. Si conserva il primo minimo tra blocchi dimensionati sui byte delle statistiche. A larghezza $d$ il lavoro rimane $O(K^2d)$, la memoria temporanea per le coppie è $O(K+Bd)$ con $B$ coppie per blocco. La fusione dei conteggi è il prodotto per una matrice sparsa che somma le due righe. Durante le letture live ogni osservazione normalizza i propri pesi dopo il taglio delle responsabilità trascurabili. La miscela accumula al massimo 256 foglie per volta. Restano da dimensionare le matrici dei genitori, i momenti, i conteggi sparsi e la probabilità finale $K\times V$.

---

### 3 · Addestramento su un testo

1. **Dal corpus al dizionario.** Una passata iniziale raccoglie i conteggi esatti e un campione distribuito su tutto il training. Con budget $B=2.000.000$ e vocabolario di dimensione $V$, il campione ha al massimo $B+V$ posizioni. Le priorità vengono confrontate a blocchi. Lo spazio per il campionamento è $O(B+V)$, indipendente dalla lunghezza del testo. Le coppie rispettano anche i confini dei documenti privi di marcatore finale. Dal dizionario estrae con reinserimento fino a 1.024 profili, con probabilità proporzionali alle frequenze. Applica la scoperta tabulare con un budget di 32 concetti per questa rappresentazione. Il criterio di generalizzazione determina il taglio entro il budget. Il grafo predittivo ha capacità separata e può apprendere molte più foglie.
2. **Dal dizionario alle righe.** Le appartenenze del livello generale e i residui sono calcolati una volta per tutto il vocabolario. Il codec conserva la matrice delle coordinate. Il grafo temporaneo dei profili può essere liberato. Per ogni documento si producono a blocchi le righe del §3, con il prossimo simbolo come esito categoriale. Il prefisso iniziale stima scala e proiezioni predittive. Le somme, le tracce e i pochi predecessori attraversano i confini dei blocchi. Un nuovo documento azzera lo stato.
3. **Dalle righe al grafo.** Il prefisso iniziale, di norma 20.000 righe, definisce la prima gerarchia. I blocchi successivi aggiornano statistiche, conteggi e momenti. A intervalli di circa 200.000 righe si valutano le modifiche della struttura e la lettura live. Lo stato parziale viene scritto con sostituzione atomica. Un'interruzione può richiedere la rilettura dei blocchi successivi all'ultimo salvataggio.
4. **Dal grafo al checkpoint.** Sulle righe di calibrazione il modello sceglie quanto affidarsi ai genitori, come pesare le foglie e quanto correggere la distribuzione in funzione della posizione nella foglia. Il checkpoint conserva coordinate, proiezioni, grafo, conteggi e operatori. Se la calibrazione congiunta è accettata, il formato v6 ne registra anche gli esponenti per impedire ai vecchi lettori di ignorarli. Il formato v7 conserva anche la media, la trasformazione e le direzioni complementari selezionate. Il lettore apre le versioni da v4 a v7 mantenendo la distribuzione salvata. Dalla fine della fase di scala i nuovi stati parziali conservano anche il dizionario già calcolato. Uno stato parziale precedente mantiene la propria codifica in ogni ripresa, perché le somme già raccolte dipendono dalle vecchie colonne. Per usare i nuovi attributi si avvia una coda nuova.


---

### 4 · Inferenza

Il tokenizer dell'addestramento converte il prompt in identificatori. Il cursore legge i simboli nell'ordine, recupera i loro vettori dal checkpoint e aggiorna le tracce. Il prompt può contenere anche un solo simbolo. Per la prossima previsione basta l'ultima riga. Il cursore conserva i pochi predecessori necessari, senza accumulare una copia del prompt.

La riga standardizzata attraversa le proiezioni apprese. I concetti generali danno una distribuzione iniziale. I figli la affinano con i propri conteggi. L'operatore locale usa la posizione della riga rispetto al centro per correggere le probabilità. Se selezionata, la componente complementare confronta la stessa riga con le direzioni per esito salvate. La normalizzazione considera tutti i simboli. La generazione sceglie il massimo oppure campiona dalla distribuzione secondo la temperatura e immette il simbolo scelto nel cursore.

Quando la matrice delle probabilità delle foglie supererebbe il minore tra 64 MiB e un sedicesimo del budget interno, la lettura finale dei conteggi sparsi procede per gruppi di colonne. Se la correzione semantica è attiva, una prima passata somma per ogni foglia $k$ i contributi di **tutto** il vocabolario al denominatore $Z_k=\sum_v p_{\mathrm{sopra}}(v\mid k)\exp(s_{kv})$. Ogni blocco usa lo stesso $Z_k$. Con poche foglie attive si può leggere direttamente la loro ascendenza. In validazione ed esportazione, più righe condividono la stessa lettura di ciascun blocco di colonne. Per ogni riga sommiamo in scala logaritmica i contributi di tutti i blocchi e conserviamo il punteggio del simbolo atteso. In questo modo la NLL usa la stessa probabilità della generazione senza tenere in memoria tutte le distribuzioni. I documenti mantengono prefissi separati. I conteggi sparsi, gli archi e i momenti locali continuano a occupare memoria.

---

### 5 · Complessità computazionale e di memoria

Siano $n$ e $m$ righe e colonne di una tabella; nel dominio testuale siano $T$ la lunghezza del documento, $V$ la cardinalità del vocabolario, $D$ la larghezza della riga numerica causale, $r \le 32$ la dimensione del sottospazio di instradamento, $d_c = \min(D, \ell)$ la dimensione del sottospazio canonico condizionale, $\ell$ la dimensione della base bersaglio direzionale, $K_L$ i concetti dello strato di lavoro, $K_{\mathrm{tot}} = \sum_{l=1}^L K_l \approx 2{,}3\,K_L$ i concetti complessivi della gerarchia compattata geometricamente, $\mathrm{nnz}_{\mathrm{tot}} \ll K_{\mathrm{tot}} V$ gli elementi non nulli dei conteggi sparsi CSR, $K_{\mathrm{cond}}$ i concetti del livello condizionale e $N_b$ le righe di un blocco di streaming.

| Operazione | Dominio tabulare relazionale | Tabellare causale unificato (ACAN 13.3) | Trasformatore ad attenzione densa ($L_{\mathrm{tr}}$ strati, larghezza $D_{\mathrm{tr}}$) |
|---|---|---|---|
| Apprendimento di un blocco $N_b$ | $\mathcal{O}(n\,K_{\mathrm{tot}}\,m + n\,D_p^2)$ | $\mathcal{O}\!\big(N_b\,(D d_c + K_L r + d_c^2 + d_c\ell)\big)$ | $\mathcal{O}\!\big(N_b(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + L_{\mathrm{tr}} T D_{\mathrm{tr}} + V D_{\mathrm{tr}})\big)$ |
| Distribuzione completa su $V$ | $\mathcal{O}(K_{\mathrm{tot}}\,m + D_p C)$ | $\mathcal{O}\!\big(K_L r + K_L V + D d_c + d_c \ell + V \ell\big)$, **indipendente da $T$** | $\mathcal{O}(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + L_{\mathrm{tr}} T D_{\mathrm{tr}} + V D_{\mathrm{tr}})$ |
| Stato causale lungo il documento $T$ | $\mathcal{O}(1)$ per riga | $\mathcal{O}(D)$ **costante in $T$** | $\mathcal{O}(L_{\mathrm{tr}} T D_{\mathrm{tr}})$, lineare in $T$ |
| Memoria di addestramento al crescere di $N$ | $\mathcal{O}(K_{\mathrm{tot}} m + K_{\mathrm{cond}} D_p^2)$ | $\mathcal{O}(\mathrm{nnz}_{\mathrm{tot}} + K_{\mathrm{cond}} d_c^2)$, più dizionario, archi, statistiche del grafo e blocchi di lavoro | $\mathcal{O}(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + V D_{\mathrm{tr}})$ + stato ottimizzatore |

---

### 6 · Modalità di esecuzione consigliate e dimensionamento hardware

#### 6.1 · Ruolo di CPU, RAM e GPU

Il motore unificato di ACAN 13.3 esegue **esclusivamente algebra lineare esatta su CPU** (prodotti matriciali in singola precisione, accumulo additivo in doppia precisione, matrici sparse CSR e sistemi lineari empirico-bayesiani via librerie BLAS/LAPACK), senza grafi di differenziazione automatica né discesa del gradiente:

1. **GPU non richiesta:** una scheda GPU non accelera l'apprendimento né l'inferenza del motore concettuale unificato. Investire in una GPU dedicata non produce benefici rispetto a una macchina con più core CPU e più RAM.
2. **CPU (velocità di apprendimento):** il throughput (simboli al secondo) scala con il numero di core fisici e con il supporto vettoriale della CPU (AVX2 o AVX-512). Il worker rileva automaticamente la quota CPU del contenitore o dell'host e regola i thread BLAS fino a $8$ thread per processo (il punto ottimale per i blocchi matriciali di ACAN; oltre $8$–$16$ thread prevale l'overhead di sincronizzazione sui tasselli da $2.048$ righe).
3. **RAM (capacità e precisione del modello):** la memoria fisica disponibile determina direttamente la risoluzione massima raggiungibile dal grafo ($K_{\max}$), la profondità gerarchica e soprattutto il numero di operatori condizionali locali $K_{\mathrm{cond}}$ (ciascun concetto condizionale nel sottospazio $d_c = 128$ richiede circa $260\text{ KB}$ per i momenti incrociati $(M_{xx,c}, M_{xy,c})$). Il budget interno viene derivato automaticamente come un quarto della memoria del contenitore, lasciando ampio margine per i conteggi sparsi CSR, il sistema operativo e i salvataggi atomici periodici.
4. **Disco (stabilità su addestramenti lunghi):** è consigliato un disco SSD/NVMe con almeno $5$–$10\text{ GB}$ liberi sul volume dati per i salvataggi periodici dello stato e dei checkpoint verificati.

#### 6.2 · Profili macchina e configurazioni consigliate

| Profilo macchina | CPU consigliata | RAM consigliata | Corpus adeguato | Capacità attesa ($K_L$ / $K_{\mathrm{cond}}$) | Throughput indicativo |
|---|---|---|---|---|---|
| **VPS leggero / prototipi** | 2–4 vCPU (AVX2) | 4–8 GB (almeno 4 GB dedicati al worker) | 1–10 milioni di simboli | fino a 1.000–2.500 / 500–1.000 | 7.000–16.000 simboli/s |
| **Workstation / server medio (raccomandato)** | 8–16 core fisici (AVX2 / AVX-512) | 16–32 GB (12–24 GB al worker) | 10–100 milioni di simboli | fino a 4.000–8.000 / 2.000–4.000 | 20.000–45.000 simboli/s |
| **Server dedicato grande** | 16–32 core fisici | 64+ GB (48+ GB al worker) | Oltre 100 milioni di simboli | oltre 10.000 / 5.000+ | 35.000–60.000+ simboli/s |

Questi profili sono stime. Il budget interno guida il dimensionamento, mentre il limite del contenitore riguarda l'intero processo. La dimensione del checkpoint non misura la RAM di picco. Verificare anche la revisione delle fusioni e la costruzione della testa finale sul vocabolario previsto.

#### 6.3 · Modalità operative raccomandate

1. **Stack Docker isolato con volume persistente (produzione / VPS / server dedicato):** distribuire il file Compose sigillato del rilascio verificato con frontend leggero e servizio worker dedicato su volume persistente, assegnando al worker tutti i core dedicabili (idealmente da $4$ a $8$ core) e la quota massima di RAM libera sul nodo; evitare di limitare il worker a $1$ singolo core quando l'host dispone di più core.
2. **Esecuzione nativa locale su workstation Linux/macOS:** per addestramenti esplorativi o dataset molto grandi in ambiente controllato, l'esecuzione diretta in ambiente virtuale Python 3.12 elimina l'overhead di virtualizzazione e sfrutta direttamente la banda di memoria della workstation e lo storage NVMe locale.
3. **Ripresa.** Prima di aggiornare il nodo usare la pausa con salvataggio. Per trasferire il modello verificare sul destinatario la versione del lettore e la RAM richiesta dai conteggi, dai momenti e dalla distribuzione sul vocabolario.


---

### 7 · Verifiche sperimentali

Le sezioni 7.1–7.4 conservano i riferimenti storici della serie 13.2. La sezione 7.5 confronta la versione 13.3 con il commit di partenza sulle stesse partizioni.


#### 7.1 · Dataset tabulari di riferimento

Misure fuori campione sulle partizioni stratificate 80/20 della suite tabulare di riferimento, con scoperta automatica del grafo gerarchico e attivazione selettiva dell'operatore condizionale $W_c$ guidata dal criterio dell'errore standard accoppiato 1-SE:

| Dataset | Osservazioni / attributi | Partizioni | Accuratezza ACAN 13.2 | NLL fuori campione | Attivazione operatore $W_c$ |
|---|---:|---:|---:|---:|---:|
| **Gioco sintetico (XOR + 3 irrilevanti)** | 300 / 5 | 5 | **100,0%** | 0,0000 | 0/5 (concetti puri ottimali) |
| **Iris** | 150 / 4 | 10 | **98,0%** | 0,0663 | 0/10 (concetti puri ottimali) |
| **Wine** | 178 / 13 | 10 | **97,8%** | 0,0974 | 0/10 (concetti puri ottimali) |
| **Vote** (categoriali con omissioni) | 435 / 16 | 5 | **96,3%** | 0,1023 | 1/5 (selettiva 1-SE) |
| **Breast Cancer** | 569 / 30 | 5 | **96,5%** | 0,1509 | 4/5 (selettiva 1-SE) |
| **Digits** (64 descrittori, 10 classi) | 1.797 / 64 | 3 | **97,9%** | 0,1770 | 1/3 (selettiva 1-SE) |
| **Sonar** (60 bande spettrali) | 208 / 60 | 5 | **90,0%** | 0,4777 | 0/5 (concetti puri ottimali) |
| **Vehicle** (18 descrittori geometrici) | 846 / 18 | 3 | **81,6%** | 0,3654 | 1/3 (selettiva 1-SE) |

Il criterio accoppiato 1-SE preserva integralmente i dataset già separati in modo ottimale dai soli concetti puri (Gioco XOR, Iris, Wine, Sonar) e attiva l'operatore condizionale intra-concetto solo quando i confini decisionali obliqui interni ai concetti migliorano significativamente la log-verosimiglianza fuori campione (Vote, Breast Cancer, Digits, Vehicle).

#### 7.2 · Riferimento storico su WikiText-2 con la codifica PMI di ACAN 13.2

Su WikiText-2 tokenizzato con vocabolario $V = 32.000$, codificato nella sola tabella numerica causale PMI-vMF esatta a doppio ruolo ($\ell = 128$, $d_x = 56$, $D = 452$, zero collisioni di hash, nessuna colonna di identità discreta e nessuna memoria episodica esterna) e appreso su CPU ($2$ vCPU, budget adattivo da VPS $4\text{ GB}$, capacità automatica senza tetti fissi) dall'unico modello concettuale di ACAN 13.2:

| Configurazione (stesso insieme di verifica indipendente) | Simboli letti | Strati / concetti (lavoro / grafo / $K_{\mathrm{cond}}$) | Dimensione salvataggio | NLL (nat/simbolo) | Perplessità |
|---|---:|---:|---:|---:|---:|
| Riferimento teorico uniforme prima della lettura ($\log V$) | 0 | — | — | 10,3735 | 32.000,0 |
| Riferimento marginale non contestuale (unigramma) | 200.000 | — | — | 7,5901 | 1.978,5 |
| **ACAN 13.2 unificato (tasselli float32, compattazione geometrica, $B = U_W$)** | **2.000.000** | **8 / 751 / 1.725 / 751** | **96,5 MB** | **5,4336** | **229,0** |

Lungo la corsa da due milioni di simboli il grafo parte dal bootstrap su $4$ strati ($[4, 10, 23, 56]$, $93$ concetti) e cresce autonomamente per divisioni locali validate 1-SE (con legge della varianza totale, vincolo sul log-determinante e compattazione geometrica ritardata) fino a **$8$ strati ben spaziati e $1.725$ concetti complessivi** ($[4, 10, 23, 56, 117, 246, 518, 751]$), portando contemporaneamente la risoluzione dell'operatore condizionale fino a **$K_{\mathrm{cond}} = 751$** nel sottospazio canonico $B = U_W$ ($d_c = 128$). La velocità sostenuta durante lo streaming raggiunge **$7.500$–$9.500$ simboli/s su $2$ vCPU** fino a $K_L = 751$ (senza rallentamento al crescere degli strati), con emissione continua di grafi ispezionabili (100% dei nodi con simboli tipici in ingresso e in uscita) e risposte live dotate di cammino causale, dimensione compatta su disco di **$96{,}5\text{ MB}$** e parità numerica esatta **$0{,}00 \times 10^{0}$** al ricaricamento da disco.

#### 7.3 · Verifica della revisione del grafo e della codifica

Confronto locale con il commit `f90549a`, su CPU con un thread BLAS. Questa prima misura si riferisce alla revisione `1e8e925`. Per ogni riga della tabella il vocabolario, le posizioni di previsione e i dati di apprendimento sono identici tra le versioni. Il vocabolario viene costruito solo sul training. Valori più bassi di NLL sono migliori.

| Test | Simboli di training | Posizioni di test | NLL iniziale | NLL nuova |
|---|---:|---:|---:|---:|
| WikiText-2, parole | 450.000 | 8.192 | 5,9444 | 5,9317 |
| Tiny Shakespeare, caratteri | 50.000 | 8.192 | 2,2521 | 2,1945 |

Su WikiText-2 la sola sostituzione della matrice di associazione porta la NLL a 5,9363. Con la revisione delle divisioni si ottiene ancora 5,9363 su questo campione. La calibrazione dei pesi di lettura sceglie $a=1/4$ e porta il valore a 5,9317. Il grafo finale ha 128 concetti di lavoro contro 117. Il guadagno medio complessivo è di 0,0127 nat. Raggruppando le differenze per posizione in 64 blocchi contigui da 128 simboli, il guadagno è positivo in 40 blocchi. L'intervallo percentile descrittivo al 95% da 10.000 ricampionamenti dei blocchi con seme 42 va da −0,0047 a +0,0298 nat. Include lo zero. È una misura su un solo prefisso e non consente di concludere che la curva continuerà a scendere su un corpus lungo. Il riferimento storico del §7.2 ha tokenizzazione e dimensioni diverse.

Sul tabulare, con suddivisione stratificata 80/20 dell'applicazione e semi 0, 1, 2, le medie di accuratezza e NLL coincidono fra le versioni alla precisione indicata.

| Tabella | Accuratezza | NLL |
|---|---:|---:|
| Iris | 100,00% | 0,0375 |
| Wine | 97,22% | 0,0993 |
| Breast Cancer Wisconsin | 96,20% | 0,1464 |
| Vote | 96,17% | 0,1184 |
| Sonar | 89,68% | 0,3590 |

I primi tre dataset provengono da scikit-learn, gli ultimi due da UCI. Il test di comportamento del Gioco sintetico verifica anche la scoperta dei quattro gruppi senza fornire le classi.

**Memoria della revisione online.** Una prova sintetica Linux con limite di spazio virtuale di 4 GiB mantiene residenti dodici matrici CSR di conteggi su 4.194.304 eventi e 32.000 classi, più lo spazio dei momenti di 500 concetti. La ricerca riguarda 1.751 concetti in 32 dimensioni. Il calcolo simultaneo delle 1.532.125 coppie fallisce su una richiesta di altri 374 MiB. La versione a blocchi completa la revisione con 759 MiB di picco RSS, mantenendo il totale dei conteggi. La prova misura questa operazione con le altre matrici residenti, senza simulare l'intero addestramento. L'esecuzione completa di WikiText-2 qui sopra ha raggiunto 1.307 MiB di picco RSS.

#### 7.4 · Cosa cambia a capacità esaurita

La prova controllata usa dodici regioni, dodici posti e nessun posto aggiuntivo. Due regioni hanno lo stesso esito. In una terza il segno di una coordinata distingue due esiti. La proposta unisce le due regioni ridondanti e divide quella ambigua. Invertendo gli esiti di calibrazione la modifica viene respinta integralmente. Con gli esiti corretti viene accettata, mantenendo dodici foglie e la stessa profondità. Una seconda prova verifica anche che la fusione conservi i momenti dell'operatore locale e i legami con i genitori.

Un confronto distinto isola la lettura di un checkpoint già addestrato su circa 45 milioni di token. Il grafo ha 2.011 foglie e 566 operatori a un livello superiore. Restano fissi i vettori, le statistiche, gli operatori, i parametri di calibrazione e le posizioni. Varia soltanto il modo di ottenere i pesi dei genitori e il centro del residuo.

| Insieme | Posizioni | Lettura indipendente | Pesi lungo gli archi |
|---|---:|---:|---:|
| Validazione finale | 2.048 | 5,5998 | 5,5663 |
| Test separato | 16.384 | 5,7101 | 5,6899 |

Sul test migliorano 50 dei 64 blocchi da 256 token. La riduzione media della NLL è 0,0202 nat per token. L'intervallo percentile descrittivo al 95% è [0,0088, 0,0309] su 10.000 ricampionamenti accoppiati dei blocchi, con seme 42. La misura riguarda la lettura del checkpoint. Per isolare l'effetto degli scambi sulla dinamica dell'apprendimento occorre confrontare due addestramenti dall'inizio. Il corpus di questa misura è privato.

Per portare il grafo al limite in una prova pubblica breve, il caso `saturated` usa WikiText-2 con 1,2 milioni di parole, 4.096 simboli, 32 posti, prefisso iniziale di 4.096 righe e budget interno di 1 GiB. La versione `1e8e925` ottiene 4,4228 nat sulle 8.192 posizioni di test. La sola possibilità di scambiare foglie lascia la misura invariata. Con la calibrazione su tutte le righe riservate si arriva a 4,4026 nat. Cambia il peso scelto per l'operatore locale, da 8 a 12. Il numero di foglie finali resta 32. Il limite ridotto serve solo in questo esperimento. Il confronto non è diretto con il vocabolario da 32.000 simboli del §7.3.

**Riproduzione.** Usare i file [WikiText-2 di PyTorch](https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2) train.txt, valid.txt e test.txt e [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) salvato come shakespeare.txt nella cartella dati. Eseguire ogni caso in un processo nuovo, dalla radice del progetto. Per il confronto si usa lo stesso script puntando PYTHONPATH alla copia del commit di partenza.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
python benchmarks/streaming_review.py pressure
python benchmarks/streaming_review.py language --data dati
python benchmarks/streaming_review.py saturated --data dati
python benchmarks/streaming_review.py characters --data dati
```


#### 7.5 · Verifica di ACAN 13.3

Il confronto usa come riferimento il commit `72a64b8`. Si mantengono vocabolario, partizioni, seme 42, budget e configurazione del grafo. L'errore è la media di $-\log p(y_t\mid X_t)$ in nat, più bassa quando il modello assegna maggiore probabilità ai simboli effettivamente osservati. Le righe di calibrazione scelgono la lettura. Le righe di test sono escluse dal calcolo dei profili, dalle statistiche del grafo e dalla calibrazione.

| Corpus | Vocabolario | Addestramento | Posizioni di test | 13.2 | 13.3 |
|---|---:|---:|---:|---:|---:|
| WikiText-2, parole | 32.000 | 450.000 | 8.192 | 5,9317 | 5,8357 |
| WikiText-2, seconda porzione | 32.000 | 450.000 | 16.384 | 5,9029 | 5,8396 |
| WikiText-2, massimo 32 foglie | 4.096 | 1.200.000 | 8.192 | 4,4026 | 4,3197 |
| Tiny Shakespeare, caratteri | 61 | 50.000 | 8.192 | 2,1945 | 2,1396 |

In una prova separata su un corpus privato, con i primi 4.194.304 token in ordine cronologico, 32.000 voci, seme 42 e budget interno di 1 GiB, la NLL sulle stesse 8.192 posizioni di test passa da 6,4130 sul riferimento a 6,3945 con la nuova codifica e a 6,3450 dopo il passo congiunto sullo stesso grafo salvato. La revisione precedente, con i profili fissati sui primi due milioni di simboli, otteneva 6,4260. La preparazione sul flusso intero distingue tutti i 6.727 simboli tardivi che prima condividevano la stessa rappresentazione. Il confronto include la selezione delle righe di calibrazione su 8.192 posizioni riservate. Le prove usano un limite di spazio virtuale di 4 GiB per processo. L’ordine cronologico serve a misurare la sensibilità ai simboli tardivi. La coda dell’app mescola invece i documenti.

Su WikiText-2 con 32.000 voci entrambe le versioni finiscono con 128 foglie. Il miglioramento medio di 0,0960 nat corrisponde a circa il 9,2% in meno di perplessità. La differenza a favore della 13.3 compare in 48 blocchi su 64 di 128 posizioni contigue. L'intervallo descrittivo al 95% da 10.000 ricampionamenti dei blocchi con seme 42 è [0,0612, 0,1359] nat. Il confronto include la correzione dei confini fra documenti. È una misura dell'intera modifica. La NLL live può ancora salire tra due revisioni e usa una lettura diversa da quella calibrata a fine coda.

Per una verifica successiva alla scelta delle colonne, il caso `extra` ripete l'addestramento e legge una porzione disgiunta del file di test. Scarta le prime 8.193 parole e legge le 16.385 successive in quattro blocchi da 4.096 previsioni. Il vantaggio è di 0,0633 nat e compare in 97 blocchi su 128. Con lo stesso ricampionamento l'intervallo descrittivo va da 0,0486 a 0,0785 nat. I due campioni appartengono allo stesso corpus.

**Da dove viene il miglioramento.** Su WikiText-2 a 32.000 voci la calibrazione a tre pesi dava 5,8962 e 5,8750. Aggiungendo le direzioni complementari si misurano 5,8358 e 5,8403. Con la revisione dei legami e l’accumulo delle somme in doppia precisione si ottengono 5,8357 e 5,8396. Il guadagno principale viene dalle direzioni complementari. Su 128 foglie, 126 ricevono contributi da più genitori e per 81 il peso del padre principale è inferiore al 95%. Nessuna quota di genitori è imposta.

**Coda da circa 45 milioni di token.** Il controllo usa lo stesso dizionario di tokenizzazione e le stesse partizioni nelle tre esecuzioni. Confrontando i checkpoint sugli stessi 64 blocchi di test da 256 posizioni, la NLL vale 5,6580 sul riferimento, 5,6854 nella revisione intermedia e 5,6201 dopo la correzione dei profili, dei confini e del campionamento. In quest’ultima esecuzione la massa del livello generale coincide con le 44.994.377 righe di apprendimento. Tutte le 2.013 foglie sono utilizzate. Il numero di foglie raggiunge il tetto consentito dal budget interno per 32.000 categorie. Questo dato da solo non indica il guadagno ottenibile aumentando la capacità.

Tenendo fermo l’ultimo checkpoint, si stimano i tre pesi su 4.096 posizioni distribuite su 128 blocchi di calibrazione. Le due verifiche seguenti usano blocchi di test disgiunti, senza ristimare i pesi. Gli intervalli descrittivi del guadagno in nat derivano da 10.000 ricampionamenti accoppiati dei blocchi, con seme 42.

| Test | Prima | Dopo | Blocchi migliorati | Intervallo al 95% |
|---|---:|---:|---:|---:|
| 16.384 posizioni già misurate | 5,6201 | 5,6071 | 50 su 64 | [0,0092, 0,0169] |
| Altre 16.384 posizioni | 5,6104 | 5,5970 | 48 su 64 | [0,0090, 0,0179] |

La calibrazione migliora la distribuzione finale a struttura fissa. Non cambia la crescita del grafo durante l’apprendimento. Tra i passi 201 e 225 la curva provvisoria passa da 5,3597 a 5,3582 su un altro campione. Una curva quasi piatta resta compatibile con un miglioramento del checkpoint rispetto alla coda precedente. Per confrontare due code occorre usare la stessa lettura e le stesse posizioni.

**Controllo sul flusso intero.** A struttura e operatori locali fissi, si sono ricostruite le somme complementari ripercorrendo le 44.994.377 righe di training nell’ordine della coda. La calibrazione a quattro pesi porta la validazione finale sulle stesse 2.048 posizioni da 5,5118 a 5,3629. Sul primo test si passa da 5,6201 a 5,5401, con miglioramento in 52 blocchi su 64 e intervallo descrittivo del guadagno [0,0604, 0,1003]. Sul secondo si passa da 5,6104 a 5,5336. Sul sottocampione fisso di 4.096 posizioni del primo test il valore scende da 5,5455 usando le somme di 12 milioni di righe a 5,5361 usando l’intero flusso. Il grafo in entrambe le letture aveva già visto tutto il training. Questa prova isola il contributo delle somme aggiuntive, senza riaddestrare i legami della gerarchia.

**Quanto conta il dettaglio del grafo.** Sull’ultimo checkpoint, prima della calibrazione congiunta, si prende una posizione ogni quattro nel primo test, per un totale di 4.096. Le frequenze generali danno 7,9433 nat, la base del grafo 5,8799 e la lettura completa 5,6206. Si può isolare l’informazione che distingue i figli dello stesso genitore. Si sommano le probabilità delle foglie lungo gli archi verso i genitori e si ridistribuisce la massa ai figli in proporzione alle frequenze di apprendimento pesate per gli stessi archi. Il termine locale resta fisso. Con questo passaggio su un livello la NLL sale a 5,6304 e peggiora in 57 blocchi su 64. Su tre livelli sale a 5,7496 e peggiora in 63 blocchi su 64. La prova misura il valore delle distinzioni già apprese. Per stimare il beneficio di ulteriori divisioni servirebbe confrontare grafi riaddestrati a budget diversi.

**Verifica tabulare.** Con la ripartizione stratificata 80/20 dell'applicazione e i semi 0, 1 e 2 si ritrovano le accuratezze e le NLL di Iris, Wine, Breast Cancer Wisconsin, Vote e Sonar del §7.3. Su Letter UCI, seme 0, 16.000 righe di addestramento e 4.000 di test, entrambe le versioni danno 97,75% di accuratezza, NLL 0,09565 e 342 concetti di lavoro. Per Gioco si usa la ricostruzione sintetica dei test. Variando il seme dei dati da 0 a 7 con seme del modello 0 si ottengono 4, 4, 4, 4, 3, 4, 4, 4 concetti al primo livello in entrambe le versioni.

**Memoria.** Ciascuna prova sintetica gira in un processo Linux distinto con limite dello spazio virtuale di 4 GiB. La colonna finale riporta il picco di memoria residente del processo.

| Caso | Verifica | Picco RSS |
|---|---|---:|
| `prefix` | 300.000 righe da un documento, 32.000 voci, 606 colonne, blocco più grande di 16.384 righe | 820 MiB |
| `pressure` | Revisione con 4.194.304 eventi e 12 livelli di conteggi, conservazione della massa | 714 MiB |
| `reading` | 4.194.304 eventi, 2.013 foglie e 32.000 voci, normalizzazione su colonne in blocchi da 2.083 | 457 MiB |

La prima prova misura la codifica e la continuità del prefisso. Il recupero semantico di un fatto a 300.000 simboli richiede una misura dedicata. Le altre due isolano singole fasi della coda. La somma dei conteggi sparsi e il costo delle nuove colonne dipendono dal corpus. Sulla prova linguistica a 32.000 voci il picco RSS è passato da circa 1.125 a 1.691 MiB. Il risparmio della lettura a blocchi interviene quando la matrice delle foglie è grande.

**Riproduzione.** Impostare `DATA` alla cartella contenente `train.txt`, `valid.txt`, `test.txt` di WikiText-2 e `shakespeare.txt`. Per confrontare due revisioni usare lo stesso script con `PYTHONPATH` impostato sulla radice di ciascuna revisione. Le prove `prefix` e `reading` usano l'API 13.3.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD"
for caso in language extra saturated characters prefix pressure reading
do
    python benchmarks/streaming_review.py "$caso" --data "$DATA"
done
```
