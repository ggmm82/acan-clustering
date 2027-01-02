# ACAN 15 · Un grafo di concetti per le tabelle e il testo

Una riga contiene ciò che conosciamo quando dobbiamo fare una previsione. Su una tabella può essere una misura con una classe da prevedere. Su un testo è il prefisso già letto con il prossimo simbolo come esito. Il modello raggruppa le righe simili in concetti, ne accumula le statistiche e legge gli esiti dal generale al particolare.

## Matematica

Un concetto descrive le proprietà comuni di un insieme di righe. Le differenze residue possono motivare una suddivisione. Nella scoperta senza esito si valuta quanto bene la struttura descrive gli attributi osservati. Quando si conosce un esito categoriale, la crescita sul flusso richiede anche un miglioramento predittivo sulle righe riservate.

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
A responsabilità fissate, sommare i blocchi restituisce gli stessi momenti di una lettura unica, entro gli arrotondamenti. Durante l’apprendimento possono cambiare i centri e quindi le assegnazioni delle righe successive. L’ordine può allora influire sul risultato.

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

Per evitare tensori tridimensionali di ordine $(K \times K \times d)$ durante la scansione e la generalizzazione su tabelle ampie, ACAN sfrutta il **teorema di Huygens-Steiner in forma matriciale bidimensionale**. Posto $\tilde{\mu}_{aj} = \hat{\mu}_{aj} / \sqrt{\bar{v}_{0,j}}$ e detta $S_a = \sum_{j=1}^{d} (Q_{aj} - C_a \hat{\mu}_{aj}^2)/\bar{v}_{0,j}$ la dispersione interna scalata del concetto $a$, la dispersione dell'unione $a \cup b$ vale esattamente:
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

#### 3.3 · Come il contesto diventa una riga

In «Ada ha un’auto rossa. Bruno ha un’auto blu. Di che colore è l’auto di Ada?» l’ultimo nome indica chi ci interessa. La risposta dipende anche da un legame precedente. Una media del documento può conservare entrambi i colori e perdere l’abbinamento. Per questo la riga descrive aspetti diversi dello stesso prefisso.

**Ordine e durata.** Il simbolo corrente entra con i suoi due profili e le coordinate di concetto. Entrano anche i profili dei tre predecessori, quattro con vocabolari fino a 512 simboli, e indicatori delle posizioni disponibili. La media del prefisso e le tracce su 8, 64 e 512 posizioni riassumono i simboli precedenti con peso di salienza $g_i$. Scrivendo $f_i$ per il profilo e $a=1-1/h$ per il fattore di persistenza, la traccia vale

$$u_t^{(h)}=\frac{\sum_{i<t} a^{t-1-i} g_i f_i}{\sum_{i<t}a^{t-1-i} g_i}.$$

La media dell’intero prefisso corrisponde ad $a=1$. Una traccia vuota vale zero. Altre due tracce, su 4 e 16 eventi, si aggiornano solo quando la salienza raggiunge la soglia stimata sul corpus. Comprendono il simbolo corrente se supera la soglia. La riga include anche la salienza corrente e il logaritmo di uno più il numero di posizioni precedenti.

**Quali parole distinguere.** Nella frase “Ada abita a Roma”, sostituire Ada con Berto può cambiare la risposta anche se i due nomi hanno profili quasi uguali. Per capire dove serve conservare questa distinzione, si misura quanto sia difficile ricostruire ogni simbolo $v$ conoscendo il vicino a sinistra oppure quello a destra. Per ciascun verso si usano le frequenze $n(v,u)$ del solo testo di addestramento, corrette per il campionamento dei profili.

$$I(v)=\frac{1}{n(v)}\sum_{u:n(v,u)>0} n(v,u)\log\frac{n(u)}{n(v,u)}.$$

Qui $n(v)$ e $n(u)$ sono le due somme marginali della stessa tabella. Quando un vicino determina sempre il simbolo, il contributo è zero. Se in quella posizione sono equiprobabili venti nomi, ciascuno contribuisce con $\log 20$. La codifica seleziona i simboli che superano la media ponderata in entrambi i versi. Esclude il confine di documento e applica il filtro di forma quando il decodificatore è disponibile. Il vicino di destra serve solo per stimare il dizionario sul corpus. Quando si prepara una riga bastano i simboli già letti.

**Gruppi lessicali.** La somiglianza tra i profili normalizzati e il centro individua nuclei di almeno due simboli. Fra questi si conservano fino a 16 gruppi, in funzione di salienza, numerosità e frequenza. Un gruppo può raccogliere colori o nomi senza che nessuno gli abbia fornito questa etichetta.

All’interno di un gruppo $g$, il codice $c_v$ distingue i membri con un simplesso centrato se lo spazio basta. Altrimenti si combinano le direzioni principali dei profili centrati e una proiezione riproducibile degli indicatori di appartenenza dei singoli simboli. Si normalizzano i due vettori prima di sommarli e si normalizza il risultato. Così anche due profili uguali possono avere coordinate diverse. Solo quando si incontra un membro si aggiornano le sue somme

$$A_g\leftarrow (1-\eta)A_g+\eta c_v,\qquad b_g\leftarrow(1-\eta)b_g+\eta,\qquad x_g=A_g/b_g.$$

Con $\eta=0{,}9$ il membro recente pesa molto. Un altro gruppo lascia invariate queste coordinate. Nei vocabolari piccoli con almeno tre gruppi entrano anche prodotti fra coordinate di gruppi diversi. Il grafo può così distinguere combinazioni che hanno le stesse medie marginali.

**Relazioni ordinate.** Quando esistono gruppi lessicali si calcolano anche le relazioni. Se i simboli selezionati entrano nei 32 assi disponibili, ciascuno riceve un vettore unitario $k_t$ su un asse distinto, anche se non ha compagni di gruppo. Il prodotto scalare di due chiavi diverse vale allora zero. Con più simboli si usano i contrasti dei gruppi lessicali, compressi quando necessario. In questo caso chiavi diverse possono interferire e i simboli senza gruppo hanno chiave nulla. Partendo da somme nulle si calcolano in quest’ordine

$$r_t=k_t^\top M_{t-1},\qquad M_t=M_{t-1}+h_{t-1}k_t^\top,\qquad h_t=\tfrac78 h_{t-1}+k_t.$$

Qui $h$ è la traccia delle chiavi. Il prodotto legge il momento **prima** che il simbolo corrente vi contribuisca. Una corrispondenza aggiorna la colonna di relazione con $r_t/\max(1,\lVert r_t\rVert)$, altrimenti resta l’ultima lettura. Questa somma conserva l’ordine statistico delle associazioni. Se le stesse chiavi ricorrono con attributi diversi, i contributi si sovrappongono. Tutte queste quantità sono colonne della riga. L’unico esito è il simbolo successivo e lo stima il grafo.

Il confine di documento azzera lo stato per la riga seguente. Un confine di blocco del calcolo conserva lo stato.

---

### 4 · Sottospazio predittivo, grafo gerarchico DAG e operatore condizionale intra-concetto

#### 4.1 · Orientamento predittivo del sottospazio di instradamento

Sulle tabelle relazionali con attributi bersaglio espliciti, le colonne bersaglio partecipano direttamente alla densità congiunta di scoperta dei concetti con peso bilanciato pari a quello di tutti i predittori. Nel dominio generativo, dove l'esito $y_t \in \{1, \dots, V\}$ ha cardinalità dell'ordine di $32.000$ e non può essere espanso in una codifica binaria di $32.000$ colonne, una scoperta dei concetti puramente non supervisionata su $X_t \in \mathbb{R}^D$ risulterebbe cieca rispetto al simbolo successivo, sprecando concetti lungo direzioni ad alta varianza ma irrilevanti per $y_t$.

ACAN risolve il problema durante un **breve warmup incrementale della scala** (limitato per impostazione predefinita a $N_{\mathrm{warm}} = 262.144$ righe sui flussi numerici con base bersaglio esterna, anziché rileggere decine di milioni di righe prima di iniziare ad apprendere), accumulando i momenti incrociati globali additivi tra predittori e base bersaglio:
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

Una partizione a concetti puramente costante a tratti approssima la distribuzione condizionata con la sola media locale di ciascun concetto. Per ottenere alta precisione sia sui confini decisionali continui dei dataset tabulari sia sulla semantica fine del linguaggio naturale senza uscire dall'algebra additiva, ACAN combina in un **unico modello unificato** due letture complementari interamente ricavate da somme sufficienti additive:

1. **Distribuzione gerarchica di base lungo il DAG ($p_{\mathrm{base}}$).** Ogni livello $l = 1, \dots, L$ accumula i conteggi dell'esito $N_{kv}^{(l)}$ (memorizzati come matrici dense sui dataset tabulari $V \le 256$ e come matrici sparse compresse per righe CSR esatte sui vocabolari estesi $V > 256$) e applica la lettura categoriale adattiva alla diversità lisciando ricorsivamente verso la mistura dei propri genitori:
   $$p_1(v \mid c) = \mathcal{C}_{\kappa}\!\big(N_1[c],\, M_1[c],\, D_1[c],\, \pi\big)(v), \qquad p_l(v \mid c) = \mathcal{C}_{\kappa}\!\left(N_l[c],\, M_l[c],\, D_l[c],\, \sum_{p=1}^{K_{l-1}} P_{p,c}^{(l)}\,p_{l-1}(\cdot \mid p)\right)\!(v)$$
   Quando è presente una base semantica bersaglio $U_y$, il profilo semantico medio dei simboli osservati nel concetto di lavoro inclina esponenzialmente la misura di base prima dell'aggiornamento con i conteggi empirici, estendendo la generalizzazione anche ai simboli non ancora occorsi in quel concetto. La distribuzione di base di un'osservazione $x$ è la mistura ponderata dalle responsabilità dello strato di lavoro:
   $$q_k(x)=\frac{T_k^{(L)}(x)^a}{\sum_j T_j^{(L)}(x)^a},\qquad p_{\mathrm{base}}(v\mid x)=\sum_k q_k(x)\,p_L(v\mid k).$$
   Due quantità regolano la generalizzazione. Aumentare $\kappa$ dà più peso al genitore. Ridurre $a$ distribuisce il peso della riga fra più foglie, utile quando attributi correlati rendono il riconoscimento troppo sicuro. Entrambe le scelte attenuano il contributo di una singola foglia. Per evitare un’attenuazione eccessiva si ottimizza $\kappa$ per ogni $a$ sulla stessa perdita dei conteggi gerarchici.
   $$\hat\kappa(a)=\arg\min_\kappa -\sum_i\log\sum_k q_k(x_i;a)\,p_L(y_i\mid k;\kappa).$$
   Con proiezione si provano $a\in\{1,1/2,1/4\}$. La lettura più diffusa deve superare quella con $a=1$ di un errore standard accoppiato. Senza proiezione vale $a=1$. Questa scelta lascia invariati i conteggi di addestramento e la temperatura di generazione.
2. **Operatore condizionale lineare intra-concetto ($W_c$) nel sottospazio canonico predittivo con shrinkage gerarchico e centratura ortogonale.** Nelle tabelle a bassa dimensionalità (come i dataset tabulari classici) l'operatore opera direttamente nello spazio completo dei predittori osservati ($d_c = D_p$, matrice di proiezione $B = I_{D_p}$). Sulle tabelle causali ad alta dimensionalità con base bersaglio esterna ($D_p > \ell$, ad esempio $D_p = 606$ e $\ell = 128$), ACAN estrae durante il warmup la decomposizione ai valori singolari troncata dell'operatore globale $W_0 = U_W \Sigma_W V_W^\top$ e definisce la base ortonormale esatta del **sottospazio canonico predittivo** $B = U_W \in \mathbb{R}^{D_p \times d_c}$ ($d_c = \ell = 128$, $B^\top B = I_{d_c}$), entro cui $W_0$ giace integralmente senza errore di approssimazione ($B B^\top W_0 = W_0$). Poiché la dimensione quadratica delle matrici dei momenti si riduce di un fattore $(D_p / d_c)^2 \approx 12{,}5\times$ (e il costo di risoluzione di oltre $40\times$), il livello condizionale $l_{\mathrm{cond}}$ può scalare congiuntamente allo strato di lavoro fino a centinaia o migliaia di concetti ($K_{\mathrm{cond}}$ proporzionale alla RAM disponibile, senza tetti fissi arbitrari). Posto $\tilde{x}_r = B^\top x_r \in \mathbb{R}^{d_c}$, ogni concetto $c \in \{1, \dots, K_{\mathrm{cond}}\}$ accumula in una sola passata le **statistiche incrociate estensive additive**:
   $$C_c = \sum_r w_{rc}, \qquad U_{x,c} = \sum_r w_{rc}\,\tilde{x}_r, \qquad U_{y,c} = \sum_r w_{rc}\,u_{y_r}$$
   $$M_{xx,c} = \sum_r w_{rc}\,\tilde{x}_r \tilde{x}_r^\top, \qquad M_{xy,c} = \sum_r w_{rc}\,\tilde{x}_r u_{y_r}^\top$$
   Dalle covarianze centrate interne $\Sigma_{xx,c} = M_{xx,c} - C_c\,\mu_{x,c}\mu_{x,c}^\top$ e $\Sigma_{xy,c} = M_{xy,c} - C_c\,\mu_{x,c}\mu_{y,c}^\top$ (con $\mu_{x,c} = U_{x,c}/C_c$), l'operatore locale di ogni concetto è risolto in forma chiusa empirico-bayesiana verso l'operatore del proprio concetto genitore $W_{\mathrm{par}(c)}$ (o verso il prior globale esatto $B^\top W_0$ alla radice):
   $$W_c = \big(\Sigma_{xx,c} + \lambda I_{d_c}\big)^{-1}\big(\Sigma_{xy,c} + \lambda W_{\mathrm{par}(c)}\big) \in \mathbb{R}^{d_c \times \ell}$$
   **Come il contesto risale dai particolari al generale.** Una riga può appartenere per il 70% a una foglia e per il 30% a un'altra. Se entrambe hanno lo stesso unico padre, quel padre riceve il 100%. Se la seconda ha due padri in parti uguali, ne trasmette il 15% a ciascuno. Con $q^{(L)}=q$ e con le colonne della matrice dei legami $P$ normalizzate, la legge della probabilità totale dà
   $$q^{(l-1)}=P^{(l)}q^{(l)},\qquad \sum_c q_c^{(l-1)}=1.$$
   La stessa distribuzione calibrata $q$ alimenta i conteggi e la correzione locale. Se gli operatori sono nelle foglie, ciascuno misura lo scarto dal proprio centro. Se sono più in alto, si sottrae la media dei centri delle foglie riconosciute e si risale con i pesi $P$. Al livello $h$ degli operatori si ottiene
   $$m_c(x)=\begin{cases}\sum_k q_k^{(L)}(x)\,\tilde\mu_k^{(L)} & h<L,\\ \mu_{x,c} & h=L,\end{cases}\qquad \theta(x)=\sum_c q_c^{(h)}(x) W_c^\top\big(\tilde x-m_c(x)\big).$$
   Anche l’operatore iniziale di un nuovo figlio segue le quote osservate. Per un solo passaggio $W_{\mathrm{par}(c)}=\sum_p P_{pc} W_p$. Per più passaggi si ripete la media lungo i livelli. In uno scambio allo stesso livello i figli prendono come riferimento il concetto diviso e gli operatori dei fratelli uniti si combinano in proporzione alle masse.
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

6. **Più concetti per una singola previsione.** Il grafo principale descrive la riga nel suo insieme. Una vista considera un sottoinsieme di colonne. Due situazioni possono assomigliarsi per argomento e differire per ordine delle parole. Perciò ogni vista ha le proprie appartenenze e i propri conteggi. Le colonne delle viste possono sovrapporsi.

   Nelle tabelle numeriche ampie le viste possono essere ricavate dai gruppi di colonne con capacità predittiva complementare. Nel testo i gruppi provengono dallo schema della riga, per esempio ordine locale, prefisso, relazioni e gruppi lessicali. Una proiezione conserva direzioni predittive e di variabilità dei dati. Le direzioni con varianza numericamente indistinguibile da zero vengono scartate. Le righe proiettate sono raggruppate per distanza dai centri e poi suddivise entro i gruppi. Le gerarchie delle viste hanno un padre per figlio. Il grafo principale può avere più padri.

   In addestramento la foglia più vicina e i suoi antenati ricevono il conteggio dell’esito. In previsione ciascuna vista combina fino a otto foglie vicine. Il peso di una foglia è proporzionale a $\exp(-\tau\lVert z-c\rVert^2/2)$ per riga proiettata $z$ e centro $c$. Il condizionamento locale può invece scegliere una singola regione della vista locale o un suo antenato. I rispettivi coefficienti sono stimati dalle statistiche interne, con regolarizzazione verso i coefficienti del padre.

   Un token ha due profili. Uno descrive cosa tende a seguirlo, l’altro i contesti in cui compare. Se insieme superano le 32 direzioni della proiezione della vista, dalla proiezione congiunta possono sparire differenze importanti. Il grafo può allora leggere separatamente le due parti e confrontare il primo profilo con quello del simbolo precedente nella stessa vista di ordine. Si usano le colonne numeriche già disponibili. Gli stessi centri possono riconoscere parole diverse.

   Le viste di relazione e dei gruppi lessicali includono anche il profilo del simbolo corrente. La stessa persona può quindi contribuire in modo diverso mentre si legge la domanda e quando inizia la risposta. Per calibrare ogni vista si provano $\tau\in\{0{,}25,0{,}5,1,4,16,64\}$ e $\kappa\in\{1,4,16\}$ sulle righe riservate. Cambiare $\tau>0$ modifica i pesi e conserva l’ordine delle distanze. Per ogni esempio si percorrono una sola volta le otto foglie più vicine, o tutte se sono meno di otto, e i rispettivi antenati. Per confrontare le coppie basta la probabilità dell’esito osservato.

   Siano $p_0$ la frequenza regolarizzata, $p_G$ la lettura principale e $p_j$ quella della vista $j$. Nella calibrazione congiunta il punteggio di un esito $v$ è

   $$s_v=b\log p_0(v)+a\log\frac{p_G(v\mid x)}{p_0(v)}+\sum_j\alpha_j\log\frac{p_j(v\mid x)}{p_0(v)}+c\langle\theta(x),u_v\rangle.$$

   $$p(v\mid x)=\frac{\exp(s_v)}{\sum_w\exp(s_w)}.$$

   La calibrazione congiunta richiede invece la normalizzazione su tutti gli esiti. Ad ogni passo si minimizza l’approssimazione quadratica della NLL rispettando insieme i limiti dei pesi. Quando due viste spiegano gli stessi dati e una arriva a peso zero, anche il peso dell’altra può cambiare. Il grafo verifica sulla NLL effettiva sia il passo intero sia quello dimezzato prima di accettare un miglioramento.

   Il termine locale entra una sola volta. Se la correzione è già compresa nella lettura principale si omette l’ultimo addendo. I coefficienti si scelgono sulle righe riservate alla calibrazione. Se una vista riproduce la sola frequenza di base, il suo rapporto vale uno e il logaritmo vale zero. Se più viste ripetono la stessa informazione, la calibrazione può ridurne i pesi. Un coefficiente $\alpha_j$ misura l’intensità della correzione e può superare uno. L’appartenenza a una foglia è invece una probabilità. Senza viste accettate resta la lettura principale.

---

### 5 · Apprendimento su flussi, equivalenza con il gradiente naturale e crescita morfogenetica multi-strato

#### 5.1 · Equivalenza fra gradiente naturale di Fisher ed EM additivo

Sia $\eta = (\eta_1, \dots, \eta_K)$ la parametrizzazione naturale di un livello di miscela in famiglia esponenziale e sia $S_k = \nabla A(\eta_k)$ la parametrizzazione duale nei momenti attesi.

**Teorema (gradiente naturale sui dati completi ed EM additivo).** *Fissate le responsabilità a posteriori su un blocco di osservazioni $B_s$, il gradiente naturale del funzionale variazionale di evidenza $\mathcal{F}$ rispetto alla metrica d'informazione di Fisher sui dati completi coincide esattamente con lo scarto lineare nello spazio dei momenti:*
$$\widetilde{\nabla}_{S_k} \mathcal{F} = \widehat{S}_k(B_s) - S_k^{(s)}, \qquad S_k^{(s+1)} = (1 - \rho_s)\,S_k^{(s)} + \rho_s\,\widehat{S}_k(B_s)$$
*Nella forma estensiva $\Sigma_k \leftarrow \Sigma_k + \widehat{\Sigma}_k(B_s)$, che corrisponde al passo armonico esatto $\rho_s = W(B_s) / W(B_{1:s})$, ogni osservazione letta dall'inizio del flusso pesa esattamente quanto tutte le altre.* $\square$

Lo stesso principio di additività vale identicamente per i conteggi gerarchici sparsi $N_{kv}^{(l)}$ e per i momenti incrociati $(C_c, U_{x,c}, U_{y,c}, M_{xx,c}, M_{xy,c})$ dell'operatore condizionale: l'intero stato di apprendimento è un monoide additivo privo di dimenticanza.

#### 5.2 · Come scegliere dove crescere

Per il testo un prefisso di circa 262.144 righe fissa la scala e le direzioni predittive. Il grafo iniziale viene scoperto su un prefisso. Il budget di memoria limita il numero di foglie, di livelli e di operatori locali. La decisione di utilizzare lo spazio disponibile dipende dalle righe osservate.

**Dove cercare una divisione.** Consideriamo un concetto con $n$ righe recenti e $q$ esiti distinti. Indichiamo con $z_i$ le coordinate usate per riconoscere la riga, con $\bar z$ il centro e con $\bar z_v$ il centro delle $n_v$ righe che hanno esito $v$. La dispersione totale e quella tra gli esiti sono
$$S=\sum_i\lVert z_i-\bar z\rVert^2,\qquad B=\sum_v n_v\lVert\bar z_v-\bar z\rVert^2.$$
Se i centri per esito sono lontani, le coordinate possono distinguere gruppi con comportamenti diversi. Tuttavia, se ogni esito compare una sola volta, $B=S$ anche con etichette casuali. Permutando gli esiti a frequenze fisse, la quota media spiegata per caso è $(q-1)/(n-1)$. Si ordinano quindi i concetti per massa storica $C_k$ moltiplicata per l’eccesso di separazione.
$$R_k=C_k\max\left(0,\frac{B}{S}-\frac{q-1}{n-1}\right).$$
Con dispersione nulla, un solo esito o tutti esiti distinti il punteggio è zero. È un criterio per proporre divisioni. Il confronto predittivo decide se conservarle.

**Come si formano i figli.** Servono almeno 24 esempi locali e massa storica sufficiente. Si cerca la direzione di massima covarianza tra coordinate e rappresentazione dell’esito, oppure una direzione di variabilità locale quando manca una direzione predittiva. La mediana inizializza due gruppi che si affinano usando le appartenenze. Il vincolo sulla contrazione delle varianze limita il picco di densità dei figli. Le foglie rimaste intere conservano i conteggi. I nuovi figli raccolgono gli esiti dalle righe successive. Durante l’attesa anche i centri e le dispersioni della proposta si aggiornano, con la stessa regola del grafo corrente.

**Capacità e legami.**

- Quando le divisioni proposte richiedono più posti di quelli disponibili, due foglie con lo stesso genitore principale possono cedere un posto. I pesi sugli antenati si combinano in proporzione alle masse. Per ogni coordinata si ordinano le medie nella famiglia. Fra i vicini così individuati si conserva per ogni foglia il vicino a minor costo geometrico di lettura. Escluse le foglie da dividere, si ordinano le fusioni per perdita di informazione predittiva. Con $p_i,p_j$ distribuzioni degli esiti e $p_{ij}$ distribuzione sui conteggi riuniti, il costo in nat è
  $$\Delta_{ij}=(M_i+M_j)H(p_{ij})-M_i H(p_i)-M_j H(p_j)\ge 0.$$
  È la divergenza di Jensen–Shannon pesata per le masse e moltiplicata per la massa totale. Vale zero per distribuzioni identiche. Il criterio aiuta a evitare che due gruppi vicini ma con esiti diversi vengano sacrificati insieme. Si provano al massimo $\lfloor\sqrt{K_L}\rfloor$ scambi disgiunti per proposta. Questo limite regola il lavoro di ricerca. Il numero di concetti effettivo dipende dalla verifica predittiva.
- Lo scambio somma i conteggi e i momenti dei fratelli. I due nuovi figli raccolgono esiti dalle righe successive, senza attribuire arbitrariamente a un figlio gli esiti storici del concetto diviso. I livelli superiori conservano i propri conteggi. Il candidato sostituisce il livello corrente solo se vince, mantenendo gli stessi antenati e senza aggiungere uno strato duplicato.
- Per apprendere i genitori si classificano le stesse nuove righe di training alla risoluzione superiore e a quella candidata. Se $a_i$ e $b_i$ identificano i due concetti prevalenti, ogni osservazione incrementa una cella della matrice sparsa delle sovrapposizioni. Prima del giudizio si normalizza per figlio.
  $$J_{pc}=\sum_i\mathbf{1}\{a_i=p,b_i=c\},\qquad P(p\mid c)=\frac{J_{pc}}{\sum_jJ_{jc}}.$$
  Per esempio, se su 100 righe del figlio 70 provengono dal primo padre e 30 dal secondo, i pesi valgono 0,7 e 0,3. Con un solo padre osservato il suo peso vale uno. Una colonna ancora vuota conserva il legame di inizializzazione. In uno scambio il confronto usa il livello che rimane sopra quello sostituito. Le osservazioni di calibrazione non entrano in $J$. I pesi vengono fissati alla promozione e servono anche alla lettura. Quando la gerarchia supera quattro livelli e uno strato intermedio archiviato rimane troppo vicino al proprio antenato rispetto alla spaziatura geometrica di risoluzione, la **compattazione geometrica ritardata** elimina lo strato ridondante componendo esattamente le matrici di discendenza tramite il prodotto $P^{(l-1)} P^{(l)}$, che preserva la normalizzazione unitaria di ogni colonna tanto per genitori esclusivi quanto per genitori frazionari misurati, evitando l'accumulo di livelli densi. Il grafico mostra un campione di rami, mantiene visibile il padre principale di ciascun nodo e segnala quanta massa dei genitori è visibile. La continuità indica un legame esclusivo con un padre per cui quel nodo è l’unico figlio principale. Le parole più frequenti sono esempi e non identificano univocamente un concetto.

#### 5.3 · Come si decide se una crescita aiuta

Per scegliere la struttura si riservano righe escluse dai conteggi di apprendimento. Con $n\ge10$ esiti validi, la revisione ne seleziona $\min(b,\max(8,\lfloor n/2\rfloor))$ a intervalli regolari per calibrare i pesi del grafo. Le restanti righe servono solo a confrontare le proposte. Per più di 256 categorie si usa $b=2048$, altrimenti $b=512$.

Con 4.096 posizioni e un vocabolario ampio, 2.048 posizioni consentono di stimare insieme il peso dei genitori e quello dei concetti vicini. Per ogni posizione basta leggere la colonna dell’esito atteso. Le correzioni che richiedono l’intero vocabolario si calibrano su 512 posizioni distribuite fra le 2.048. Le altre 2.048 posizioni, tenute da parte fin dall’inizio, giudicano entrambe le strutture.

Prima del confronto si prepara il grafo come sarebbe dopo l’eventuale promozione, incluse fusioni, quote dei genitori e compattazione. Su ogni posizione di giudizio $i$ si confrontano le distribuzioni normalizzate della lettura in corso, comprese le correzioni semantiche, locali e complementari selezionate.
$$g_i=\log p_{\mathrm{proposta}}(y_i\mid x_i)-\log p_{\mathrm{corrente}}(y_i\mid x_i).$$
Con $m$ differenze e deviazione campionaria $s_g$, la proposta entra nel grafo quando $\bar g>s_g/\sqrt{m-1}$. Se la decisione è negativa il grafo corrente continua ad apprendere. Le fusioni basate soltanto sulla densità restano disponibili nella revisione senza esito. Le stesse righe possono partecipare a revisioni successive. La soglia è una regola di selezione e la generalizzazione va valutata su dati separati.

Sul testo si riservano fino a 4.096 righe equidistanti lungo la sequenza di calibrazione. Ogni riga viene calcolata sul proprio prefisso originale. Nella coda standard si fissano prima i blocchi della validazione finale, poi si estraggono a intervalli regolari fino a 128 blocchi tra quelli rimasti. Con un unico blocco lo si divide in due segmenti disgiunti. I prefissi di blocchi diversi rimangono separati. Questo distribuisce il giudizio su più brani a parità di numero di righe, riducendo il peso di un singolo argomento. Con più di 256 esiti la NLL in corso viene calcolata sulle posizioni usate per calibrare le correzioni, al massimo 512. A parità di rilevamento tutte predicono gli stessi esiti. La lettura finale può utilizzare tutte le righe di calibrazione e confrontare più pesi semantici. Il grafico distingue la curva provvisoria di calibrazione dalla validazione del checkpoint. Se manca una partizione di validazione separata la misura finale riusa il campione riservato. La NLL di test richiede un ulteriore insieme disgiunto. Sulle piccole tabelle il quinto riservato per calibrare la lettura rientra nei conteggi finali dopo la scelta dei parametri.

---

### 6 · Predizione

#### 6.1 · Completamento universale su dati tabulari con omissioni arbitrarie

Dato un vettore parzialmente osservato $x_\Omega$, la responsabilità a posteriori di ogni concetto a ciascun livello $l$ si calcola per **marginalizzazione analitica esatta** delle coordinate mancanti $\bar{\Omega}$, il cui integrale sui fattori indipendenti vale identicamente $1$:
$$T_k^{(l)}(x_\Omega) = \frac{\pi_k^{(l)} \prod_{j \in \Omega} p_j\!\big(x_j^{(l)} \;\big|\; z^{(l)} = k\big)}{\sum_{k'=1}^{K_l} \pi_{k'}^{(l)} \prod_{j \in \Omega} p_j\!\big(x_j^{(l)} \;\big|\; z^{(l)} = k'\big)}$$
Per qualunque attributo continuo incognito $u \notin \Omega$, l'aspettativa condizionata $\sum_k T_k^{(L)}(x_\Omega)\,g_{ku}^{(L)}$ (sommata al centro del livello superiore quando lo strato di lavoro opera sui residui) restituisce la predizione numerica esatta; per qualunque attributo categoriale incognito, la lettura gerarchica $p_{\mathrm{base}}(\cdot \mid x_\Omega)$ combinata con l'operatore condizionale intra-concetto $W_c$ (quando accettato dal test accoppiato 1-SE) restituisce l'intera distribuzione normalizzata sulle classi.

#### 6.2 · Generazione linguistica tramite cursore causale

Il cursore trasforma il prefisso in una riga. Il grafo stima le probabilità dei simboli esattamente come per una colonna categoriale. A temperatura zero si sceglie il massimo. Con temperatura positiva si campiona dalla distribuzione modificata per la generazione. La probabilità mostrata nelle spiegazioni è quella del modello prima del campionamento. Il simbolo scelto aggiorna il cursore per la previsione seguente.

#### 6.3 · Misure d'informazione e leggi di scala

Su un insieme di verifica indipendente di $N_{\mathrm{test}}$ posizioni si misurano la **log-verosimiglianza negativa media** (in nat per simbolo) e la **perplessità**:
$$\mathrm{NLL} = -\frac{1}{N_{\mathrm{test}}} \sum_{t=1}^{N_{\mathrm{test}}} \log p(w_{t+1} \mid w_{0:t}), \qquad \mathrm{PPL} = \exp(\mathrm{NLL})$$
**Perché più concetti possono lasciare la NLL invariata.** Supponiamo che due figli assegnino entrambi probabilità 0,7 allo stesso esito. Qualunque media pesata dei due dà ancora 0,7. Invece, se un figlio assegna 0,9 e l’altro 0,5, riconoscere il figlio giusto può essere utile. Il guadagno ideale nel passaggio da un genitore $C$ a una distinzione $F$, a parità di informazioni già usate $Z$, è
$$H(Y\mid C,Z)-H(Y\mid C,F,Z)=I(Y;F\mid C,Z).$$
Questa identità vale per le distribuzioni vere. Con dati finiti, stimare più probabilità su gruppi più piccoli può aumentare l’errore. Una volta apprese proporzioni stabili, altre osservazioni simili spostano poco le stime. La verifica decisiva riguarda dati esclusi sia dai conteggi sia dalla calibrazione.

---

## Informatica

### 1 · Che cosa entra nel modello

Una tabella fornisce direttamente colonne numeriche e categoriali. Un testo arriva come documenti. Il tokenizzatore converte ciascun documento in identificativi e ne segna la fine. La codifica assegna a ogni prefisso una riga numerica e tiene a parte l’identificativo del simbolo successivo. Lo stesso motore a concetti riceve in entrambi i casi osservazioni ed eventuali bersagli.

### 2 · Come il grafo elabora le righe

Il modello stima scale, centri, dispersioni e appartenenze. Nella scoperta senza bersaglio le somiglianze fra osservazioni guidano la formazione dei concetti. Con un esito noto, il modello può anche orientare le proiezioni e valutare quanto le distinzioni aiutino a prevederlo. L’esito della riga interrogata rimane escluso dal riconoscimento.

La gerarchia principale va dal generale al particolare. Il grafo conserva le quote dei genitori, i conteggi degli esiti e le statistiche per stimare l’effetto delle coordinate interne ai concetti. Le viste rileggono gruppi di colonne della stessa riga. Le distribuzioni vengono calibrate insieme. Per un bersaglio numerico la stima deriva dai valori numerici osservati nei concetti.

### 3 · Addestramento su un testo

1. **Separare i dati.** La coda prepara il testo di addestramento e le porzioni riservate alla calibrazione, al giudizio finale e al test. Il grafico durante la lettura rappresenta la calibrazione. La NLL finale del checkpoint appartiene a un campione diverso.
2. **Imparare il dizionario.** Una prima lettura del testo di addestramento raccoglie frequenze e un campione limitato di contesti. Dalle co-occorrenze si ottengono i profili dei simboli. Il grafo raggruppa i profili e la codifica fissa le coordinate, i gruppi lessicali e le tracce da aggiornare.
3. **Creare le righe mentre il testo scorre.** Per ogni documento il cursore parte vuoto. Dopo aver letto un simbolo si conoscono tutte le colonne della sua riga. Quando arriva il simbolo seguente si conosce anche l’esito. Blocchi consecutivi dello stesso documento condividono lo stato. Il limite configurato per il contesto può suddividere documenti più lunghi.
4. **Imparare e calibrare.** Una porzione iniziale determina le scale e le proiezioni. Durante la lettura il grafo accumula statistiche e conteggi, riesamina le suddivisioni e aggiorna le viste. Le prove su righe riservate determinano quali letture contribuiscono alla previsione. Aumentare il numero di concetti da solo non garantisce una NLL inferiore.
5. **Salvare.** Durante una pausa si conserva lo stato parziale. Il checkpoint completato in formato v10 contiene codifica, grafo, viste, conteggi, coefficienti e basi per riprodurre le probabilità. Un testo successivo nella stessa coda riusa le coordinate e i conteggi, anche delle viste con peso zero. I momenti locali ripartono usando i coefficienti compatibili come riferimento. Questo proseguimento differisce dal ricalcolo del dizionario sull’unione dei testi.

### 4 · Inferenza

Il prompt usa il tokenizzatore e le coordinate del checkpoint. Il cursore lo legge a blocchi, conserva solo lo stato necessario a costruire la prossima riga e passa la riga al grafo. La distribuzione risultante assegna una probabilità a ogni voce del vocabolario. Dopo la scelta del token il cursore avanza di una posizione. La generazione termina al marcatore di arresto o al limite richiesto.

Nella scheda Generativo il grafo mostra un campione dei collegamenti appresi. I gruppi lessicali appartengono alla codifica e si consultano separatamente. Aprendo una risposta si possono selezionare i token e confrontare le appartenenze principali, le viste attive e la probabilità del token. Le parole mostrate accanto ai concetti sono esempi statistici. Una forte appartenenza non quantifica da sola l’effetto di rimuovere una parola.

### 5 · Costo e limiti

Con architettura fissata e chiavi di dimensione $d$, il momento ordinato occupa $d^2$ numeri. Il suo aggiornamento e la sua lettura richiedono $O(d^2)$ operazioni per simbolo. Il resto della codifica conserva una finestra di ampiezza fissata, somme e tracce. Il costo di lettura di un prefisso di lunghezza $T$ cresce linearmente in $T$. Non si costruisce una matrice posizione per posizione. La compressione può perdere un fatto anche quando il cursore accetta un prefisso molto lungo.

Il costo del grafo dipende dalla larghezza delle righe, dal numero di centri per vista e dalla dimensione del vocabolario. La normalizzazione considera tutti gli esiti. La lettura a blocchi e i conteggi sparsi riducono i picchi di memoria. In addestramento possono crescere il numero di concetti e le coppie concetto-esito osservate. La memoria del cursore da sola non stima la RAM necessaria alla coda.
