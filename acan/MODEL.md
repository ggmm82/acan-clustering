# ACAN 15.0 · Un grafo di concetti per le tabelle e il testo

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

#### 3.3 · Come si impara il significato di una coppia

In «la bici rossa supera la bici blu» e «la bici blu supera la bici rossa» i simboli hanno la stessa frequenza. Una media globale è uguale nei due casi. La tabella può invece distinguere ciò che appare a sinistra da ciò che appare a destra. Le parole *colore* e *veicolo* sono interpretazioni che possiamo dare ai gruppi dopo averli esaminati. Il modello non riceve un elenco di questi significati.

Il primo attributo composto deriva da due simboli adiacenti. Per ciascuno servono sia le appartenenze $T_v$ sia il residuo $R_v$. Due termini che svolgono lo stesso ruolo possono differire proprio nel residuo. Partendo da $b^{(0)}_j=z_{w_j}$, costruiamo una tabella di coppie ordinate disgiunte per ogni scala $\ell$.

$$a^{(\ell)}_j=[b^{(\ell-1)}_{2j},b^{(\ell-1)}_{2j+1}]$$

$$b^{(\ell)}_{jk}=\frac{M_{\ell k}\,p(a^{(\ell)}_j\mid k)}{\sum_h M_{\ell h}\,p(a^{(\ell)}_j\mid h)}.$$

Ogni tabella usa la stessa scoperta tabulare senza bersagli, con il criterio di coppia e il giudizio sulle righe escluse. Usiamo le appartenenze del livello generale. Ogni blocco di quattro simboli combina quindi i due vettori appresi per le sue due metà. Invertendo le metà cambia l'ingresso. Il modello può comunque giudicarle equivalenti.

Le coppie si allineano all'inizio del documento. Dopo aver letto sette simboli, sono disponibili la coppia 5–6 e il blocco 1–4. Il settimo simbolo compare subito nelle colonne locali. All'ottavo si completano la coppia 7–8, il blocco 5–8 e, se quella scala è stata appresa, il blocco 1–8. Ogni scala selezionata espone l'ultimo blocco completo, con zeri fino al primo completamento. Un confine di calcolo conserva il figlio in attesa. La fine del documento azzera lo stato.

**Quando conservare il particolare.** La composizione può riunire nomi diversi in un solo ruolo. Per misurare se distinguerli serve, nel campione di addestramento associamo a ogni occorrenza idonea un esito futuro estratto uniformemente oltre le cinque posizioni locali. Con $L$ scale apprese e posizione $i$ scegliamo fra $i+6$ e $i+5+2^L$, fermandoci alla fine del segmento. Il contrasto confronta la lettura del concetto dominante $c$ con la lettura del suo membro $v$.

$$g_i=\log p_{-i}(y_i\mid c,v)-\log p_{-i}(y_i\mid c).$$

Le due probabilità usano la regola del §2.2, con $\kappa=1$ e riferimento iniziale dato dalle frequenze degli esiti con mezza osservazione per categoria. Sottraiamo la riga dai conteggi, anche dal numero di esiti distinti se era l'unica occorrenza. I profili e le appartenenze restano fissi. La media del guadagno è una stima predittiva della riduzione di incertezza, soggetta alla regolarizzazione e alle dipendenze fra righe. Non è una misura esatta dell'informazione mutua.

Per un concetto con più membri manteniamo la media se supera il criterio accoppiato di un errore standard del grafo. Altrimenti la rilevanza è zero. I conteggi usati nel confronto vengono liberati. Quando esiste una rilevanza positiva, una colonna categoriale conserva il primo simbolo con rilevanza massima fra quelli già usciti dalle posizioni locali. Il lettore usa la stessa base $E$ dei simboli vicini. Un valore mancante dà contributo nullo. Questa compressione può perdere riferimenti successivi dello stesso tipo.

**Scelta delle scale.** Un blocco completo di ampiezza $w$ si estende al massimo fino a $2w-1$ posizioni nel passato, contando la posizione corrente. Se rientra sempre nei cinque simboli locali, lo usiamo per comporre i blocchi superiori e lo omettiamo dalla riga. Per ogni altra scala confrontiamo due previsioni del simbolo successivo sulle posizioni del campione in cui il blocco è completo. La prima conosce il simbolo attuale. La seconda distingue anche il concetto dominante del blocco. Applichiamo la stessa regola di esclusione della singola osservazione e di un errore standard descritta sopra. Il confronto riguarda il logaritmo della probabilità effettiva, con tutte le altre osservazioni disponibili. Il controllo è marginale rispetto all'ultimo simbolo. Le scale accettate espongono l'intero vettore di appartenenze, incluse quelle minoritarie.

**Scoperta coesiva multi-livello e banca multi-concetto ortogonale.** Un singolo vettore di media esponenziale somma tutte le parole del contesto in uno stesso spazio: quando si alternano dimensioni indipendenti (ad esempio argomento, tono, luogo, persona e colore, categorie che emergono senza alcuna ontologia predefinita), ogni nuova parola attenua tutte le dimensioni precedenti. Per estrarre simultaneamente più concetti distinti dal contesto senza decadimento incrociato, il modello costruisce anzitutto per ogni tipo lessicale osservato il profilo distribuzionale doppio isotropo $p(w) = [\hat{e}_x(w),\; \tfrac{1}{2}\hat{e}_y(w)]$ (con scala globale isotropa che preserva lo spettro SVD) e vi applica la stessa scoperta gerarchica tabulare CP. Si esegue poi un taglio coesivo dall'alto verso il basso lungo i livelli del grafo del dizionario: un concetto $c$ viene fissato come dimensione semantica autonoma appena tutti i suoi membri presentano coesione angolare elevata ($\min_{w \in c} \cos(p(w), \bar{p}_c) \ge 0{,}90$), scendendo altrimenti ai concetti figli più fini fino al livello foglia, dove si conserva soltanto il nucleo coerente e si escludono i termini isolati o di raccordo.

Per ciascuno degli $S$ concetti coesivi selezionati, ai suoi $m_s$ membri vengono assegnate coordinate ortogonali interne al concetto $c_s(w) \in \mathbb{R}^{d_s}$: il simplesso regolare centrato di Helmert quando $m_s \le d_s + 1$ (che mantiene ortogonali anche entità o attributi con distribuzione identica), oppure la proiezione SVD troncata dei residui intra-concetto per gruppi estesi. Lungo la sequenza, lo stato della **banca multi-concetto** conserva $S$ slot indipendenti e, all'osservazione del simbolo $w_t$, aggiorna esclusivamente lo slot del concetto vincente $s(w_t)$:

$$N_{t, s} = (1 - \alpha)\,N_{t-1, s} + \alpha\,c_s(w_t), \qquad D_{t, s} = (1 - \alpha)\,D_{t-1, s} + \alpha \qquad \text{per } s = s(w_t),$$

$$S_{t, s} = \begin{cases} \dfrac{N_{t, s}}{\max(D_{t, s}, \varepsilon)} & \text{se } s = s(w_t), \\[6pt] S_{t-1, s} & \text{se } s \neq s(w_t). \end{cases}$$

Poiché gli slot inattivi non vengono mai toccati, ogni concetto estratto dal contesto conserva il proprio valore con decadimento incrociato rigorosamente nullo anche attraverso centinaia di migliaia di simboli di riempimento interposti, azzerandosi esattamente alla fine del documento.

**Chi possiede quale oggetto.** Consideriamo «Ada ha un'auto rossa. Bruno ha un'auto blu». Scambiando i colori le frequenze rimangono identiche. Per distinguere le due frasi anche su vocabolari estesi in cui sinonimi distribuzionali (come nomi propri diversi o colori diversi) presentano profili SVD quasi coincidenti, associamo a ogni membro di un concetto coesivo un vettore ortogonale di contrasto $z_t \in \mathbb{R}^{r_a}$ costruito a blocchi ortogonali dalla banca multi-concetto (oppure tramite proiezioni ortogonali di Helmert e di Johnson–Lindenstrauss per concetti numerosi), mentre i termini di raccordo e la punteggiatura ricevono vettore rigorosamente nullo. Per alfabeti piccoli ($V \le d_x + 1$) i valori associati $v_t$ restano gli indicatori centrati del simplesso completo; per alfabeti più ampi con banca multi-concetto attiva, i valori usano le stesse coordinate ortogonali intra-concetto $v_t = z_t$, garantendo separabilità anche fra attributi distribuzionalmente equivalenti.

All'inizio del documento poniamo $h, B, a$ a zero e usiamo $\rho = 7/8$ per la finestra locale delle chiavi. Leggiamo il momento accumulato rigorosamente prima di scrivere, aggiornando il vettore di risposta $a_t$ solo quando occorre un simbolo di contrasto con richiamo non nullo ($\|z_t\|_2 > 0$ e $\|u_t\|_2 > 10^{-8}$):

$$u_t = B_{t-1}^{\top} z_t, \qquad a_t = \begin{cases} \dfrac{u_t}{\max(1, \lVert u_t \rVert_2)} & \text{se } \lVert z_t \rVert_2 > 0 \text{ e } \lVert u_t \rVert_2 > 10^{-8}, \\[6pt] a_{t-1} & \text{altrimenti.} \end{cases}$$

Poi registriamo come il simbolo corrente si associa a quelli che lo precedono:

$$B_t = B_{t-1} + h_{t-1} v_t^\top, \qquad h_t = \rho h_{t-1} + z_t.$$

Poiché i simboli di punteggiatura, i connettivi e il testo di riempimento hanno $z_t = 0$, il vettore richiamato $a_t$ resta congelato senza attenuazione dal momento in cui compare l'entità interrogata fino al punto di predizione della risposta. Riferimenti sovrapposti sulla stessa entità possono ancora interferire entro una matrice di dimensione fissa $r_a \times r_v$.

#### 3.4 · Una singola riga numerica causale per ogni posizione del testo

Dato un documento $(w_0, w_1, \dots, w_{T-1})$ di lunghezza arbitraria $T \ge 2$, il codec causale costruisce una matrice puramente numerica di $T - 1$ righe $X_t \in \mathbb{R}^D$, una per ogni posizione $t \in \{0, \dots, T - 2\}$, con esito $y_t = w_{t+1}$. Ogni riga riunisce simultaneamente più punti di vista causali sul passato senza mai guardare oltre $t$.

1. **Ordine locale immediato a doppio ruolo ($X_t^{\mathrm{loc}}$):** per il simbolo corrente $w_t$ affianca il profilo di transizione uscente $E_x^{(1)}[w_t]$ e il profilo semantico entrante $U_y[w_t]_{1:d_x}$ (permettendo al modello di distinguere contemporaneamente cosa segue tipicamente $w_t$ e quale classe semantica $w_t$ stesso rappresenta), seguiti dai due predecessori $[m_{t,1}\,E_x^{(2)}[w_{t-1}],\, m_{t,2}\,E_x^{(2)}[w_{t-2}]]$ e dagli indicatori binari di presenza $m_{t,\delta} = \mathbb{I}[t \ge \delta]$ che codificano senza distorsione l'inizio del documento.
2. **Tracce esponenziali multi-scala pesate per salienza ($X_t^{\mathrm{ema}}$):** per gli orizzonti temporali $h \in \{8, 64, 512\}$, la riga contiene le medie mobili esponenziali causali nella base di contesto ampio $E_x^{(2)}$ pesate per salienza informativa:
   $$u_t^{(h)} = \frac{\sum_{i=0}^{t-1} (1 - \alpha_h)^{t-1-i}\,g_{\mathrm{sal}}(w_i)\,E_x^{(2)}[w_i]}{\max\!\big(\sum_{i=0}^{t-1} (1 - \alpha_h)^{t-1-i}\,g_{\mathrm{sal}}(w_i),\; \varepsilon\big)}, \qquad \alpha_h = \frac{1}{h}$$
   Poiché punteggiatura e connettivi frequenti ricevono peso minimo mentre termini portatori di contenuto hanno salienza prossima a $1$, le tracce conservano la coerenza tematica su frase, paragrafo e documento.
3. **Prefisso e scalari causali.** Le medie cumulative ed esponenziali arrivano fino a $t-1$. Il simbolo in posizione $t$ è già presente nelle colonne locali. Al primo simbolo le medie sono nulle e dopo la fine del documento ripartono da zero.
   $$u_t^{(\infty)} = \frac{\sum_{i=0}^{t-1} g_{\mathrm{sal}}(w_i)\,E_x^{(2)}[w_i]}{\max\!\big(\sum_{i=0}^{t-1} g_{\mathrm{sal}}(w_i),\; \varepsilon\big)}$$
   accompagnata dal logaritmo della lunghezza del prefisso $\log(1 + t)$ e dalla salienza istantanea del simbolo corrente $g_{\mathrm{sal}}(w_t)$.

4. **Composizioni, associazioni e banca multi-concetto.** Se $S$ è l'insieme delle scale di coppia selezionate, $r_v$ la larghezza del vettore di relazione $a_t$ e $W_{\mathrm{banca}} = \sum_{s=1}^{S_{\mathrm{banca}}} d_s$ la larghezza complessiva della banca multi-concetto, le ultime $P = W_{\mathrm{banca}} + r_v + \sum_{\ell\in S} K_\ell$ colonne contengono le appartenenze dei blocchi di coppia, il vettore di relazione congelato $a_t$ e gli stati simultanei di tutti gli slot concettuali $S_t$. I cinque simboli locali e l'eventuale rappresentante del prefisso sono attributi categoriali separati per la lettura discriminativa, che riceve come coda numerica dedicata i $P_{\mathrm{mem}} = r_v + W_{\mathrm{banca}}$ segnali di relazione e banca multi-concetto.

Ogni blocco di $2^\ell$ simboli richiede una sola composizione alla scala $\ell$, mentre ogni simbolo aggiorna un solo slot della banca multi-concetto in tempo $\mathcal{O}(d_s)$. A dizionario fissato, costruire le righe richiede tempo lineare in $T$ con stato causale di dimensione costante rispetto alla lunghezza del documento.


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
2. **Operatore condizionale lineare intra-concetto ($W_c$) nel sottospazio canonico predittivo esteso con shrinkage gerarchico e centratura ortogonale.** Nelle tabelle a bassa dimensionalità (come i dataset tabulari classici) l'operatore opera direttamente nello spazio completo dei predittori osservati ($d_c = D_p$, matrice di proiezione $B = I_{D_p}$). Sulle tabelle causali ad alta dimensionalità con base bersaglio esterna ($D_p > \ell$), ACAN estrae durante il warmup la decomposizione ai valori singolari troncata dell'operatore globale $W_0 = U_W \Sigma_W V_W^\top$ e integra $U_W$ tramite ortonormalizzazione QR con le principali direzioni ortogonali della coda numerica di memoria (banca multi-concetto e associazioni relazionali), impedendo che la media globale cancelli segnali attivi solo sulle posizioni di interrogazione. Ne deriva la base ortonormale $B \in \mathbb{R}^{D_p \times d_c}$ ($B^\top B = I_{d_c}$), entro cui $W_0$ giace integralmente senza errore di approssimazione ($B B^\top W_0 = W_0$). Poiché la dimensione quadratica delle matrici dei momenti resta contenuta, il livello condizionale $l_{\mathrm{cond}}$ scala congiuntamente allo strato di lavoro proporzionalmente alla RAM disponibile, senza tetti fissi arbitrari. Posto $\tilde{x}_r = B^\top x_r \in \mathbb{R}^{d_c}$, ogni concetto $c \in \{1, \dots, K_{\mathrm{cond}}\}$ accumula in una sola passata le **statistiche incrociate estensive additive**:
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

6. **Prospettive concettuali ortogonali complementari tramite separazione della varianza spiegata ($R^2$).** Su qualunque tabella numerica ampia ($D \ge 48$, sia essa una tabella relazionale ad alta dimensionalità oppure una tabella causale di testo), una singola partizione di instradamento di dimensione ridotta ($r \le 32$) tende a concentrare i propri concetti sul blocco di colonne con la correlazione immediata più intensa (nel testo, il simbolo corrente e il suo ruolo locale), lasciando sottorappresentati nei conteggi discreti i blocchi complementari a scala più ampia o a correlazione più debole. Senza utilizzare nomi di colonne né ipotesi specifiche di dominio, il modello estrae durante il campione iniziale di riscaldamento fino a $M \le 4$ **prospettive concettuali complementari** su sottoinsiemi disgiunti di colonne:
   - Data la partizione concettuale corrente $C$, si misura per ogni colonna residua $j$ la frazione di varianza non lineare spiegata dal centro del proprio concetto:
     $$R_j^2 = 1 - \frac{\mathrm{Var}\!\big(X_j - \mathbb{E}[X_j \mid C]\big)}{\mathrm{Var}(X_j)} \in [0, 1].$$
   - Un taglio esatto di Otsu monodimensionale su $\{R_j^2\}$ massimizza la varianza fra le due classi, separando le colonne già spiegate da quelle ancora residue. Il processo prosegue soltanto in presenza di una reale separazione bimodale ($\bar{R}^2_{\mathrm{sup}} \ge 1{,}35\,\bar{R}^2_{\mathrm{inf}}$) con supporto sufficiente su entrambi i lati; sulle tabelle relazionali compatte o omogenee non viene quindi creata alcuna prospettiva aggiuntiva.
   - Si deflaziona la rappresentazione del bersaglio sottraendo la media condizionata dalla partizione appena rimossa ($u_y \leftarrow u_y - \mathbb{E}[u_y \mid C]$), si stima una proiezione predittiva pulita sul solo blocco residuo separato e vi si costruisce un albero concettuale annidato a tre risoluzioni (grossolano $\to$ intermedio $\to$ foglia) con puntatori esatti a genitore singolo.

   Durante l'apprendimento incrementale, ogni prospettiva $m \in \{1, \dots, M\}$ accumula conteggi additivi sparsi CSR esatti alle foglie e li propaga verso i livelli antenati in tempo $\mathcal{O}(\mathrm{nnz})$ lungo i puntatori a genitore singolo. In lettura, la distribuzione gerarchica $p^{(m)}(v \mid x)$ di ciascuna prospettiva (calibrata in $(\kappa_m, \tau_m)$ sulle sole colonne osservate) si combina con la lettura primaria calibrata $p_{\mathrm{prim}}(v \mid x)$ in un unico **prodotto di esperti log-lineare convesso** a singola normalizzazione:
   $$p_{\mathrm{PoE}}(v \mid x) = \frac{p_0(v)^{s_0}\,\left(\dfrac{p_{\mathrm{prim}}(v \mid x)}{p_0(v)}\right)^{s_1} \prod_{m=1}^{M} \left(\dfrac{p^{(m)}(v \mid x)}{p_0(v)}\right)^{\alpha_m}}{\sum_{v'=1}^{V} p_0(v')^{s_0}\,\left(\dfrac{p_{\mathrm{prim}}(v' \mid x)}{p_0(v')}\right)^{s_1} \prod_{m=1}^{M} \left(\dfrac{p^{(m)}(v' \mid x)}{p_0(v')}\right)^{\alpha_m}}$$
   con $s_0, s_1 > 0$ e $\alpha_m \ge 0$. I coefficienti sono ottimizzati mediante passi esatti di Newton-Fisher calcolati in una sola passata a blocchi di vocabolario (softmax in flusso e momenti del primo e secondo ordine esatti); le prospettive con peso trascurabile ($\alpha_m < 0{,}02$) vengono potate e l'intera lettura multi-prospettiva è accettata solo se batte la lettura primaria calibrata oltre la soglia dell'errore standard accoppiato sommata alla penalità di ottimismo $(2 + M_{\mathrm{att}})/n$.

7. **Operatore discriminativo unificato con strati di attenzione a stato concettuale ibrido e SwiGLU Concept-FiLM.** La base canonica condivisa $E \in \mathbb{R}^{V \times d}$ parte dalle coordinate semantiche del testo o dal simplesso regolare delle classi tabulari, mentre il grafo gerarchico determina le responsabilità concettuali che modulano la lettura finale.
   - **Strati di attenzione a stato concettuale ibrido a complessità lineare $\mathcal{O}(T)$ e stato costante $\mathcal{O}(1)$ (dominio sequenziale).** Sulle tabelle prive di ordine temporale la rappresentazione in ingresso coincide direttamente con gli attributi standardizzati $u_t = x_t/\sqrt{D_p}$ ($L_s = 0$ strati sequenziali). Sulle tabelle causali del linguaggio naturale, invece di limitarsi a una finestra piatta di pochi simboli precedenti, la sequenza dei simboli entra attraverso $L_s = 2$ strati causali residui di attenzione a stato concettuale ibrido che operano sulla base adattiva $E$ (scalata per $\sqrt{d}$), azzerando esattamente gli stati ai confini di documento $\langle\mathrm{eos}\rangle$:
     1. *Convoluzione causale breve mascherata ai confini di documento ($K = 4$):* dopo una normalizzazione quadratica media (Pre-RMSNorm), una convoluzione profonda per canale cattura n-grammi locali e confini di turno senza mescolare documenti distinti.
     2. *Attenzione locale esatta su finestra scorrevole ($H_w$ teste, finestra $W = 64$) con pendenze geometriche ALiBi:* ciascuna testa locale calcola pesi softmax esatti esclusivamente sugli ultimi $W$ simboli dello stesso documento, con decadimento posizionale lineare $-m_h (t - s)$ a pendenze geometriche $m_h$ diversificate, garantendo una lettura precisa di domande, sintassi, punteggiatura e confini di dialogo in tempo $\mathcal{O}(W d_h)$ per simbolo e memoria costante $\mathcal{O}(W d_h)$ tramite buffer circolare.
     3. *Stato concettuale lineare ricorrente con porte adattive ($H_r$ teste, orizzonte illimitato):* in parallelo alle teste locali, le teste ricorrenti mantengono una matrice di memoria associativa $S_t^{(h)} \in \mathbb{R}^{d_h \times d_h}$ a dimensione fissa indipendente dalla lunghezza del documento $T$, aggiornata a ogni passo mediante chiave e interrogazione normalizzate ($\hat{k}_t^{(h)}, \hat{q}_t^{(h)}$) e porte di ritenzione e scrittura apprese $\alpha_t^{(h)}, \beta_t^{(h)} \in (0, 1)$:
        $$S_t^{(h)} = \alpha_t^{(h)}\,S_{t-1}^{(h)} + \big(\beta_t^{(h)}\,\hat{k}_t^{(h)}\big)\,{v_t^{(h)}}^\top, \qquad y_t^{(h)} = {S_t^{(h)}}^\top \hat{q}_t^{(h)}$$
        Un ramo di controllo SiLU modula la concatenazione delle teste locali e ricorrenti prima della proiezione residua, seguita da un sotto-blocco Pre-RMSNorm SwiGLU e da una normalizzazione finale RMSNorm che produce lo stato causale multi-scala $h_t^{(L_s)} \in \mathbb{R}^d$.
   - **Fusione a parità di energia con la memoria simbolica e composizione bilineare SwiGLU Concept-FiLM.** Lo stato sequenziale $h_t^{(L_s)}$ si concatena a parità di energia $L_2$ con un collegamento residuo diretto sui tre ritardi locali e sulle due tracce esponenziali topiche (scalato per $\sqrt{d / K_{\mathrm{skip}}}$ così da condividere la stessa energia complessiva di $h_t^{(L_s)}$ e permettere agli strati ibridi di apprendere il residuo contestuale a lungo raggio senza dover memorizzare i n-grammi immediati) e con la coda numerica di memoria $P_{\mathrm{mem}}$ (associazioni relazionali congelate e banca multi-concetto ortogonale) compressa con non linearità limitata $\sigma_{\mathrm{mem}}\tanh(0{,}5\,x_{\mathrm{mem},t})$, dove $\sigma_{\mathrm{mem}} = \min\!\big(1{,}5,\, 1{,}5\sqrt{d/P_{\mathrm{mem}}}\big)$, così che gli slot della banca conservino piena visibilità senza che picchi di standardizzazione su colonne sparse sommergano lo stato sequenziale. Lo strato nascosto bilineare SwiGLU combina moltiplicativamente più concetti simultanei (come argomento $\times$ tono o selettore di domanda $\times$ slot concettuale) sotto la modulazione affine delle responsabilità concettuali del grafo $q^{(\ell)}(x_t)$:
     $$h(u_t) = \Big(\psi(u_t W_1 + b_1) \odot (u_t W_v + b_v)\Big) \odot \big(q^{(\ell)}(x_t)\,G\big), \qquad r(u_t, x_t) = u_t W_{\mathrm{lin}} + h(u_t)\,W_2 + q^{(\ell)}(x_t)\,B_{\mathrm{conc}}$$
     $$\theta_{\mathrm{disc}}(u_t, x_t) = \gamma \odot \frac{r(u_t, x_t)}{\sqrt{\frac{1}{d}\,\|r(u_t, x_t)\|_2^2 + \varepsilon}}$$
     L'inizializzazione a piccola norma della proiezione lineare $W_{\mathrm{lin}}$ evita l'auto-ripetizione spuria dovuta alla condivisione della base $E$ all'avvio dell'apprendimento, mentre la normalizzazione quadratica media mantiene i parametri naturali ben condizionati lungo flussi di decine di milioni di righe.
   - **Stima di massima verosimiglianza su blocchi causali contigui.** L'addestramento procede per blocchi contigui lungo il documento con retropropagazione esatta attraverso gli strati ibridi (mantenendo lo stato ricorrente e il buffer circolare fra blocchi consecutivi dello stesso documento). Per $V \le 512$ il gradiente della log-verosimiglianza è esatto sull'intero insieme delle classi; per vocabolari estesi ($V > 512$) si estrae a ogni blocco un campione indipendente di $K_{\mathrm{neg}} = 512$ simboli negativi da $q(v) \propto \pi_v^{0{,}75}$ con correzione esatta di Bengio e Senécal ($s_v^{\mathrm{corr}} = \langle\theta_{\mathrm{disc}}, E_v\rangle + b_v - \log q(v)$, non distorta al punto di massima verosimiglianza), aggiornando le sole righe attive di $E$ e del bias $b$ mediante passo adattivo sparso smorzato che previene derive sui simboli rari.
   - **Fusione convessa a singola normalizzazione.** Sui dati di calibrazione riservati si fondono in una sola normalizzazione la distribuzione base calibrata del grafo (inclusi operatore condizionale, innovazione e prospettive complementari) e il rapporto di verosimiglianza discriminativo:
     $$p_{\mathrm{ACAN}}(v \mid x, u) \propto p_0(v)^{s_0}\left(\frac{p_{\mathrm{grafo}}(v \mid x)}{p_0(v)}\right)^{s_1}\left(\frac{\exp\!\big(\langle \theta_{\mathrm{disc}}(u, x), E_v\rangle + b_v\big)}{p_0(v)}\right)^{s_2}$$
     ottimizzando $(s_0, s_1, s_2)$ fino a sei passi convessi di Newton-Fisher su rapporti logaritmici precalcolati in forma compatta, con vincolo di accettazione accoppiato 1-SE sommato alla penalità di ottimismo $3/n$. Quando non migliora in modo statisticamente significativo la lettura del grafo (come sulle piccole tabelle dove il grafo gerarchico raggiunge già la precisione ottimale), il contributo resta rigorosamente nullo ($s_2 = 0$).

#### 4.4 · Quanto aggiunge ogni livello alla predizione

Se un figlio ripete la distribuzione dei genitori, contarlo come conferma indipendente renderebbe il modello troppo sicuro. Per un esito categoriale confrontiamo quindi la lettura del figlio $p_{lc}$, stimata con i conteggi regolarizzati del §4.3, con la distribuzione $b_{lc}$ che riceve dai genitori. Alla radice usiamo le frequenze generali. Seguiamo tutti gli archi con i loro pesi, anche quando il figlio ha più padri.

$$b_{lc}(y)=\sum_p P^{(l)}_{pc} p_{l-1,p}(y),\qquad f_l(x,y)=\sum_c q^{(l)}_c(x)\log\frac{p_{lc}(y)}{b_{lc}(y)}.$$

Le responsabilità delle foglie risalgono gli stessi archi. Il rapporto vale uno per un figlio senza osservazioni proprie, quindi il suo contributo logaritmico è zero. Se ad esempio il genitore assegna probabilità 0,1 al blu e il figlio 0,3, lo scarto è $\log 3$. Un'appartenenza di 0,4 apporta $0{,}4\log 3$ al livello.

**Quanto conta l'argomento della riga.** Immaginiamo una domanda sui colori di un'auto. Dopo le parole «il colore è», molti completamenti sono grammaticalmente plausibili. Per distinguerli possiamo confrontare il ruolo di ciascun possibile esito con il ruolo medio dei simboli già osservati. La riga contiene quattro tracce nella base adattiva $E$: le due medie esponenziali pesate per salienza con orizzonti 12 e 64 e le due tracce salienti congelate con orizzonti 4 e 16, immuni al testo di riempimento. Queste colonne sono disponibili quando gli attributi osservati e l'esito usano lo stesso dizionario.

Le direzioni più frequenti nello spazio dei ruoli rischiano di dominare la somiglianza. Usiamo il secondo momento delle coordinate per ridurre il peso di queste direzioni. Siano $V$ il numero di categorie, $d$ la larghezza della base, $e_y$ il vettore colonna della categoria $y$, $\pi$ le frequenze regolarizzate della radice e $\mu=E^\top\pi$. Il secondo momento è calcolato dando lo stesso peso alle categorie. Il centro tiene conto delle loro frequenze.

$$G=E^\top E/V+10^{-6}I,\qquad G=LL^\top,\qquad z(x)=L^{-1}(x-\mu).$$

Per ciascuna traccia $t_h$ misuriamo la parte della sua direzione che si proietta nel verso del candidato.

$$r_h(y)=\sqrt d\left[\max\left(0,\frac{z(t_h)^\top z(e_y)}{\max(10^{-6},\lVert z(t_h)\rVert_2)\max(10^{-6},\lVert z(e_y)\rVert_2)}\right)\right]^2.$$

Il quadrato misura la frazione di energia della proiezione positiva, prima del fattore di scala $\sqrt d$. Per una traccia vuota il contributo è zero. Due simboli distinti possono ricevere contributi simili se i ruoli appresi sono vicini. Il simbolo da predire non entra nelle tracce. Il confronto usa le coordinate di ogni candidato nel dizionario.

**Calibrazione congiunta.** Indichiamo con $p_*$ la previsione del grafo con le correzioni già accettate. Riuniamo in $F$ gli scarti dei livelli $f_l$ e, quando disponibili, le proiezioni $r_h$. Ogni livello condivide un coefficiente fra tutti i suoi concetti. Ogni orizzonte ne condivide uno fra tutte le categorie.

$$p(y\mid x)=\frac{p_*(y\mid x)\exp(\alpha^\top F(x,y))}{\sum_v p_*(v\mid x)\exp(\alpha^\top F(x,v))}.$$

Per stimare i coefficienti centriamo $g_i(y)=F(x_i,y)-\mathbb E_{p_*}[F(x_i,Y)]$. Un passo di Fisher regolarizzato usa anche la covarianza tra livelli e tracce.

$$s=\sum_i g_i(y_i),\qquad J=\sum_i\mathbb E_{p_*}[g_i(Y)g_i(Y)^\top],\qquad u=(J+I)^{-1}s,\qquad \alpha=\frac{u}{\max(1,\lVert u\rVert_\infty)}.$$

Un peso negativo può ridurre un segnale già presente. Per esempio, un coefficiente positivo sulla traccia lenta e uno negativo su quella rapida favoriscono un tema persistente rispetto a una ripetizione recente.

Se ci sono $m$ direzioni disponibili servono almeno $4(m+1)$ righe. Ne usiamo al massimo 512 per i livelli da soli e 1.024 quando sono disponibili anche le tracce. Le distribuiamo lungo il campione di calibrazione e le dividiamo in due metà a posizioni alterne. Ogni metà valuta i coefficienti stimati sull'altra.

Confrontiamo il contributo dei livelli, quello delle tracce e il loro contributo congiunto sulla stessa previsione iniziale. Per ciascun insieme con $k$ coefficienti, calcoliamo il guadagno totale $A$ di log-verosimiglianza sulle $n$ righe. Richiediamo un miglioramento superiore a un errore standard in entrambe le metà. Fra gli insiemi ammessi scegliamo il maggiore valore positivo di $2A-k\log n$ e ristimiamo i coefficienti su entrambe le metà. Se nessuno supera il controllo resta $p_*$. La penalità è ispirata al criterio di Schwarz. Le righe di testo possono dipendere tra loro e la verifica finale richiede testi separati.

La correzione riguarda gli esiti categoriali senza una lettura separata delle identità delle colonne. Per le tabelle prive di tracce nello spazio dell'esito sono disponibili i soli scarti dei livelli. La scoperta senza bersaglio, le tabelle con lettura separata delle identità e la previsione di valori numerici conservano le proprie regole.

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

Nel dominio testuale, per prevedere il simbolo successivo si costruisce la riga causale $X_t$ dal prefisso, la si proietta e si calcolano una sola volta le responsabilità delle foglie. I pesi calibrati $q$ combinano le distribuzioni dei simboli e risalgono gli archi fino al livello degli operatori. Il residuo del contesto corregge le probabilità e il risultato viene normalizzato sull'intero vocabolario. Le matrici sparse dei legami vengono riutilizzate per i token successivi. Non si crea una matrice di confronti fra posizioni del testo.

Un cursore causale mantiene lo stato della riga in memoria $\mathcal{O}(D+r_a r_v+\sum_\ell K_\ell)$ costante rispetto alla lunghezza generata (ultimi cinque simboli, eventuale rappresentante più lontano, figli in attesa, ultime coppie complete, numeratori e denominatori delle tracce esponenziali sia sulle coordinate della codifica sia sulla base adattiva $E$, somma cumulativa dell'intero prefisso e lunghezza) e produce a ogni passo la distribuzione della valutazione vettoriale in blocco, entro la tolleranza numerica. Il simbolo successivo viene estratto direttamente dalla distribuzione scalata alla temperatura scelta, senza penalità di ripetizione né filtri esterni.

#### 6.3 · Misure d'informazione e leggi di scala

Su un insieme di verifica indipendente di $N_{\mathrm{test}}$ posizioni si misurano la **log-verosimiglianza negativa media** (in nat per simbolo) e la **perplessità**:
$$\mathrm{NLL} = -\frac{1}{N_{\mathrm{test}}} \sum_{t=1}^{N_{\mathrm{test}}} \log p(w_{t+1} \mid w_{0:t}), \qquad \mathrm{PPL} = \exp(\mathrm{NLL})$$
**Perché più concetti possono lasciare la NLL invariata.** Supponiamo che due figli assegnino entrambi probabilità 0,7 allo stesso esito. Qualunque media pesata dei due dà ancora 0,7. Invece, se un figlio assegna 0,9 e l’altro 0,5, riconoscere il figlio giusto può essere utile. Il guadagno ideale nel passaggio da un genitore $C$ a una distinzione $F$, a parità di informazioni già usate $Z$, è
$$H(Y\mid C,Z)-H(Y\mid C,F,Z)=I(Y;F\mid C,Z).$$
Questa identità vale per le distribuzioni vere. Con dati finiti, stimare più probabilità su gruppi più piccoli può aumentare l’errore. Se la riga ha perso l'associazione fra soggetto e attributo, aumentare il numero di foglie non può ricostruirla. La base adattiva può continuare a cambiare con i dati. Un calo della perdita rimane da misurare su osservazioni esterne.

#### 6.4 · Come verificare concetti simultanei e relazioni

In una prima prova sintetica usiamo dodici persone, quattro colori e una domanda su una delle due persone presentate. Distribuiamo le 66 coppie di persone in 50 per l'apprendimento, 8 per la calibrazione e 8 per il test. Ogni esempio ha un gemello con i colori scambiati. I due esempi hanno esattamente le stesse frequenze e la stessa domanda. Per rispondere correttamente a entrambi occorre distinguere a chi è associato ciascun colore. Ripetiamo il test invertendo l'ordine delle due affermazioni.

In una seconda prova controllata con più dimensioni indipendenti nello stesso documento (argomento, tono, luogo, due persone e i relativi colori, inseriti in ordine casuale e separati da testo di riempimento variabile, con un vocabolario di 108 simboli e nessuna ontologia fornita al modello) si valutano simultaneamente tre capacità su coppie controfattuali: la composizione moltiplicativa di due concetti ortogonali (argomento $\times$ tono $\to$ 12 esiti), il recupero di un concetto singolo persistente (luogo) e l'associazione selettiva entità–attributo (persona $\to$ colore), verificando la tenuta anche dopo centinaia di simboli di riempimento. Una terza prova valuta il recupero di associazioni apprese fino a $100.000$ simboli interposti fra la domanda e la risposta, confrontando testo comune, termini appartenenti a dimensioni ortogonali e distrattori che aggiornano la stessa dimensione concettuale.

Il controllo complementare misura la NLL su testi naturali con il vocabolario completo, verifica la qualità delle risposte in dialoghi strutturati su formulazioni di domanda mai viste in addestramento (attraverso i marcatori di turno e con insiemi di calibrazione rigorosamente disgiunti) e controlla la conservazione delle prestazioni sui dataset tabulari classici (incluso il problema non lineare XOR con attributi irrilevanti). Le verifiche rispondono a domande distinte: le prime isolano l'estrazione parallela dei concetti, le relazioni e la tenuta a lungo contesto, le seconde misurano l'effetto sul linguaggio reale, sulla coerenza dialogica e sull'unificazione con il dominio tabulare.


---

## Informatica

ACAN 15.0 implementa la teoria descritta nella sezione matematica con un unico motore unificato ad accelerazione automatica agnostica all'hardware: utilizza automaticamente PyTorch su GPU CUDA quando disponibile oppure kernel multi-core fusi su CPU (attenzione su finestra scalata, normalizzazione RMS fusa, riduzione sparsa sulle sole righe attive del vocabolario e ottimizzatore multi-tensore a copia nulla sui buffer NumPy), ricadendo in modo trasparente sul riferimento analitico puro NumPy/SciPy in algebra lineare densa e sparsa compressa (CSR) con parità numerica garantita entro la singola precisione, persistenza binaria sicura portabile fra CPU e GPU ed esportazione autonoma del modello.

---

### 1 · Architettura del sistema e rappresentazione dei dati

Il sistema è strutturato in due componenti disaccoppiati comunicanti via HTTP autenticato:
- **Ambiente analitico e visuale interattivo:** offre sessioni isolate per scheda del browser, caricamento e tipizzazione automatica di tabelle relazionali, scoperta ed esplorazione visiva del grafo dei concetti, completamento predittivo universale, avvio e monitoraggio in tempo reale di addestramenti lunghi su corpus testuali, ispezione interattiva del grafo multi-strato (con parole tipiche in ingresso e in uscita a ciascun livello), degli strati di attenzione a stato concettuale ibrido e del cammino causale di ogni parola generata, oltre alla consultazione integrata di questo documento.
- **Servizio persistente di addestramento e inferenza:** gestisce la preparazione incrementale dei corpus, la costruzione deterministica del vocabolario sub-lessicale, l'esecuzione riprendibile degli addestramenti (su una o più passate e in coda multi-corpus con continuazione additiva esatta da checkpoint precedenti), la scrittura e lettura a copia nulla dei tensori su disco con verifica crittografica SHA-256, la conservazione dell'intera curva di validazione tramite sottocampionamento uniforme anche oltre i cento milioni di simboli, e l'esposizione di interfacce standard di completamento e dialogo.

#### Tipizzazione tabulare e preparazione del corpus

1. **Tabelle strutturate.** File CSV, fogli di calcolo, JSON, Parquet e ARFF vengono normalizzati separando attributi numerici e categoriali; statistiche di scala e dizionari vengono stimati esclusivamente sui dati di addestramento, preservando le omissioni come maschere esplicite senza imputazioni arbitrarie.
2. **Corpus testuali e fasci documentali.** I documenti vengono tokenizzati su un vocabolario tipico di $V = 32.000$ simboli addestrato sul solo corpus di addestramento, separando ciascun documento con $\langle\mathrm{eos}\rangle$ affinché nessuna traccia temporale né alcuno stato ricorrente attraversi i confini di documento. La coda mescola con seme fisso gli intervalli originali del training. Ogni intervallo viene letto una sola volta per passata. Un documento che rientra nel limite di contesto rimane intero anche se supera il normale blocco di lettura. I blocchi numerici trasferiscono lo stato del prefisso al blocco successivo. Oltre il limite configurato il documento viene suddiviso.

---

### 2 · Come il grafo elabora le righe

La tabella viene standardizzata a blocchi. Sui dati numerici completi il calcolo delle appartenenze può procedere in gruppi di 2.048 righe. Per ogni concetto si sommano masse, valori e quadrati. Per le categorie si conservano i conteggi, in forma sparsa con più di 256 esiti.

Un collegamento esclusivo permette di risalire al genitore per indice; sugli strati antenati archiviati con genitore dominante concentrato la propagazione risale in tempo lineare senza rieseguire il routing su ogni livello intermedio. Con più genitori si usano le quote di appartenenza. La revisione prepara una vista temporanea della struttura proposta, condivide le statistiche immutate e mantiene separati gli aggiornamenti dei candidati. La calibrazione dei pesi del grafo e delle singole prospettive complementari usa solo le colonne degli esiti osservati. La correzione esponenziale, la calibrazione Newton-Fisher del prodotto di esperti e la fusione convessa con l'operatore discriminativo richiedono invece il denominatore sull’intero vocabolario, calcolato in una sola passata a blocchi di colonne con lettori sparsi compressi per colonna (CSC) e precalcolo compatto dei rapporti logaritmici così da mantenere limitata la memoria temporanea.

---

### 3 · Addestramento su un testo

1. **Dal corpus al dizionario.** Una passata iniziale raccoglie i conteggi esatti e un campione distribuito su tutto il training. Con budget $B=2.000.000$ e vocabolario di dimensione $V$, il campione ha al massimo $B+V$ posizioni. Le priorità vengono confrontate a blocchi. Lo spazio per il campionamento è $O(B+V)$, indipendente dalla lunghezza del testo. Le coppie rispettano anche i confini dei documenti privi di marcatore finale. Per evitare che i simboli grammaticali ad altissima frequenza saturino il dizionario, dal vocabolario osservato si selezionano tutti i tipi se sono al più $1.024$, oppure $1.024$ tipi distinti senza reinserimento con probabilità proporzionale a $\sqrt{m_w}$, filtrando eventuali frammenti di codifica incompleti o soli caratteri di spaziatura. Sui profili doppi isotropi si applica la scoperta gerarchica tabulare CP (fino a 64 concetti) e il taglio coesivo dall'alto verso il basso costruisce la banca multi-concetto ortogonale fino a 16 slot e 64 colonne complessive. Il grafo predittivo ha capacità separata e può apprendere molte più foglie.
2. **Dal dizionario alle righe.** Durante la stessa passata si campionano uniformemente fino a 16 pagine di 4.096 simboli lungo il training. Ogni pagina campionata inizia un segmento e conserva i confini interni dei documenti. Su vocabolari estesi ($V > 512$), dove gli strati di attenzione a stato concettuale ibrido e la banca multi-concetto ortogonale gestiscono nativamente la composizione multi-scala, la scansione ricorsiva delle coppie di scala, la tabella residua d'innovazione e il ricalcolo post-hoc del §4.4 vengono omessi dal percorso attivo (restando pienamente leggibili nei checkpoint delle versioni precedenti). Ogni riga presenta al grafo i valori disponibili in quel punto del testo; il simbolo successivo resta separato.
3. **Dalle righe al grafo e agli strati di stato ibrido.** Il prefisso iniziale, di norma 20.000 righe, definisce la prima gerarchia e inizializza la base canonica adattiva $E$ dall'orientamento SVD iniziale e gli strati causali di attenzione a stato concettuale ibrido. I blocchi successivi aggiornano simultaneamente statistiche, conteggi sparsi del grafo e delle prospettive complementari, momenti condizionali nel sottospazio canonico esteso $B$, pesi degli strati di stato ibrido su blocchi causali contigui e parametri dello strato SwiGLU Concept-FiLM mediante riduzione sparsa CSR in singola precisione. A intervalli di circa 200.000 righe si valutano le modifiche della struttura (con compattazione geometrica ritardata degli strati ridondanti) e la lettura live comprensiva della fusione convessa calibrata. Lo stato parziale viene scritto con sostituzione atomica. Un'interruzione può richiedere la rilettura dei blocchi successivi all'ultimo salvataggio.
4. **Dal grafo al checkpoint.** La calibrazione finale usa l’insieme riservato per scegliere il peso dei genitori, delle foglie, delle correzioni locali, delle prospettive complementari e della fusione convessa con l'operatore discriminativo (fino a sei passi Newton-Fisher con precalcolo compatto). Il checkpoint (formato binario sicuro all'undicesima revisione, retrocompatibile in lettura dalla quarta alla decima) salva la banca multi-concetto, i contrasti ortogonali, dizionario, coordinate, proiezioni, grafo, prospettive complementari con i relativi conteggi sparsi, operatori locali, i pesi di inferenza degli strati di attenzione a stato concettuale ibrido (normalizzazioni, convoluzioni causali, proiezioni delle teste locali e ricorrenti, rami SwiGLU) e dello strato finale SwiGLU Concept-FiLM (senza stato dell'ottimizzatore). La validazione successiva misura la distribuzione salvata su blocchi separati quando disponibili.
5. **Ripresa.** Lo stato di lavoro conserva le somme, le prospettive complementari, la codifica e i pesi completi degli strati di stato ibrido con cui sono stati calcolati. Riprendendo si prosegue dal punto salvato con continuità esatta. Una coda nuova applica la procedura dall’inizio, comprese la costruzione del dizionario e le prime decisioni sulla gerarchia.

---

### 4 · Inferenza

Il tokenizer dell'addestramento converte il prompt in identificatori. Il cursore elabora il prompt in blocchi di al massimo 8.192 simboli. Conserva fra i blocchi gli stati degli slot della banca multi-concetto, la finestra causale della convoluzione breve ($K = 4$), il buffer circolare di chiavi e valori della finestra locale ($W = 64$) e le matrici ricorrenti $S_t^{(h)}$ di ciascuno degli $L_s$ strati di stato ibrido, le tracce regolari e salienti congelate, gli eventuali contrasti e il momento delle associazioni, le coppie in attesa e il rappresentante del prefisso. Dopo otto simboli, per esempio, la coppia 7–8 partecipa alla costruzione del blocco 5–8. Soltanto le scale che hanno superato la selezione entrano nella riga. Lo stato complessivo ha dimensione rigorosamente costante rispetto alla lunghezza del documento e produce una distribuzione identica (entro l'arrotondamento in singola precisione) rispetto alla valutazione in blocco, consentendo di elaborare prompt di centinaia di migliaia di simboli mantenendo intatti gli slot ortogonali, le associazioni richiamate e gli stati ricorrenti.

La riga standardizzata attraversa le proiezioni apprese. I concetti generali danno una distribuzione iniziale e modulano l'operatore discriminativo tramite SwiGLU Concept-FiLM alimentato dallo stato sequenziale degli strati ibridi e dalla coda di memoria limitata. I figli affinano la distribuzione con i propri conteggi. L'operatore locale usa la posizione della riga rispetto al centro nel sottospazio esteso $B$ per correggere le probabilità. Se selezionata, la componente complementare confronta la stessa riga con le direzioni per esito salvate. Se accettate in calibrazione, le prospettive concettuali complementari e l'operatore discriminativo contribuiscono in spazio logaritmico in un'unica normalizzazione sull'intero vocabolario. Quando la calibrazione lo giustifica, il lettore aggiunge gli scarti dei figli dai genitori e la compatibilità dei candidati con le quattro tracce del contesto secondo il §4.4. Il cursore e la valutazione in blocco mantengono tutte le appartenenze positive nella correzione locale, comprese quelle molto piccole. La generazione sceglie il massimo oppure campiona dalla distribuzione secondo la temperatura e immette il simbolo scelto nel cursore.

Quando la matrice delle probabilità delle foglie supererebbe il minore tra 64 MiB e un sedicesimo del budget interno, oppure quando sono attive prospettive complementari o l'operatore discriminativo su vocabolari estesi, la lettura finale dei conteggi sparsi procede per gruppi di colonne. Se la correzione semantica è attiva, una prima passata somma per ogni foglia $k$ i contributi di **tutto** il vocabolario al denominatore $Z_k=\sum_v p_{\mathrm{sopra}}(v\mid k)\exp(s_{kv})$. Ogni blocco usa lo stesso $Z_k$. Con poche foglie attive si può leggere direttamente la loro ascendenza. In validazione ed esportazione, più righe condividono la stessa lettura di ciascun blocco di colonne (con i conteggi delle prospettive pre-indicizzati per colonna in formato CSC). Per ogni riga sommiamo in scala logaritmica i contributi di tutti i blocchi e conserviamo il punteggio del simbolo atteso. In questo modo la NLL usa la stessa probabilità della generazione senza tenere in memoria tutte le distribuzioni. I documenti mantengono prefissi separati. I conteggi sparsi, gli archi e i momenti locali continuano a occupare memoria.

---

### 5 · Complessità computazionale e di memoria

Indichiamo qui con $r_a$ la larghezza dei contrasti del §3.3, distinta dal rango della proiezione. Le associazioni richiedono $O(r_a r_v)$ spazio e operazioni per simbolo, con $r_a \le 32$ sui vocabolari estesi ($V > 512$), anche su un testo di 300.000 simboli. La banca multi-concetto aggiorna un solo slot per simbolo in tempo $O(d_s)$ e occupa stato $O(W_{\mathrm{banca}})$. Gli $L_s$ strati di attenzione a stato concettuale ibrido con $H_w$ teste su finestra $W$, $H_r$ teste ricorrenti di dimensione $d_h$ per testa e convoluzione causale $K$ richiedono $\mathcal{O}\!\big(L_s(d^2 + H_w W d_h + H_r d_h^2 + K d)\big)$ operazioni per simbolo e uno stato di dimensione $\mathcal{O}\!\big(L_s(H_w W d_h + H_r d_h^2 + K d)\big)$, entrambi indipendenti dalla lunghezza del documento $T$. Quando la correzione del §4.4 è attiva, la lettura completa aggiunge $O(V(K_{\mathrm{tot}}+E_g))$ per riga con $E_g$ archi elaborati. Il calcolo suddivide il vocabolario in blocchi e conserva un'unica normalizzazione. Per una singola riga i contributi fissi dei livelli si possono preparare una volta per tutte le foglie e gli esiti. La matrice viene riutilizzata solo quando occupa al massimo 16 MiB e un sessantaquattresimo del budget. Contiene pesi del grafo indipendenti dal prompt. Se sono attive le proiezioni delle tracce, la fattorizzazione iniziale costa $O(Vd^2+d^3)$. Il lettore conserva la trasformazione, il centro e una norma inversa per candidato in $O(d^2+V)$ spazio aggiuntivo. Per $H_t = 4$ tracce si aggiungono $O(H_t(d^2+Vd))$ operazioni per riga. I blocchi riusano la base e richiedono buffer temporanei. Non si forma mai una matrice di attenzione fra tutte le posizioni del documento.

Siano $n$ e $m$ righe e colonne di una tabella; nel dominio testuale siano $T$ la lunghezza del documento, $V$ la cardinalità del vocabolario, $D$ la larghezza della riga numerica causale, $r \le 32$ la dimensione del sottospazio di instradamento, $d_c$ la dimensione del sottospazio canonico condizionale esteso $B$, $\ell = d$ la dimensione della base bersaglio e della base adattiva condivisa $E$, $L_s$ gli strati di attenzione a stato concettuale ibrido ($H_w$ teste su finestra $W$, $H_r$ teste ricorrenti, dimensione $d_h$ per testa), $H \le 384$ la larghezza nascosta dello strato SwiGLU Concept-FiLM con $D_u = (1 + K_{\mathrm{skip}})\,d + P_{\mathrm{mem}}$ ingressi ($L_s > 0$) e $K_{\mathrm{neg}}$ campioni negativi per passo, $K_L$ i concetti dello strato di lavoro, $K_{\mathrm{tot}} = \sum_{l=1}^L K_l$ i concetti complessivi della gerarchia compattata geometricamente, $M \le 4$ le prospettive concettuali complementari con fino a $K_{\mathrm{persp}}$ foglie ciascuna e $k_{\mathrm{top}} \le 8$ foglie attive per riga, $\mathrm{nnz}_{\mathrm{tot}} \ll (K_{\mathrm{tot}} + M K_{\mathrm{persp}}) V$ gli elementi non nulli complessivi dei conteggi sparsi CSR, $K_{\mathrm{cond}}$ i concetti del livello condizionale e $N_b$ le righe di un blocco di streaming.

| Operazione | Dominio tabulare relazionale | Tabellare causale unificato (ACAN 15.0) | Trasformatore ad attenzione densa ($L_{\mathrm{tr}}$ strati, larghezza $D_{\mathrm{tr}}$) |
|---|---|---|---|
| Apprendimento di un blocco $N_b$ | $\mathcal{O}(n\,K_{\mathrm{tot}}\,m + n\,D_p^2)$ | $\mathcal{O}\!\big(N_b\,(D^2 + (K_L + M K_{\mathrm{persp}}) r + d_c^2 + L_s(d^2 + H_w W d_h + H_r d_h^2) + D_u H + K_{\mathrm{neg}} d)\big)$ | $\mathcal{O}\!\big(N_b(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + L_{\mathrm{tr}} T D_{\mathrm{tr}} + V D_{\mathrm{tr}})\big)$ |
| Distribuzione completa su $V$ | $\mathcal{O}(K_{\mathrm{tot}}\,m + D_p C)$ | $\mathcal{O}\!\big((K_L + M K_{\mathrm{persp}}) r + (K_L + M k_{\mathrm{top}}) V + L_s(d^2 + H_w W d_h + H_r d_h^2) + D_u H + K_{\mathrm{cond}} d_c \ell + V(D + d)\big)$, **indipendente da $T$** | $\mathcal{O}(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + L_{\mathrm{tr}} T D_{\mathrm{tr}} + V D_{\mathrm{tr}})$ |
| Stato causale lungo il documento $T$ | $\mathcal{O}(1)$ per riga | $\mathcal{O}\!\big(L_s(H_w W d_h + H_r d_h^2 + K d) + D + d + W_{\mathrm{banca}} + r_a r_v + \sum_\ell K_\ell\big)$ **costante in $T$** | $\mathcal{O}(L_{\mathrm{tr}} T D_{\mathrm{tr}})$, lineare in $T$ |
| Memoria di addestramento al crescere di $N$ | $\mathcal{O}(K_{\mathrm{tot}} m + K_{\mathrm{cond}} D_p^2)$ | $\mathcal{O}(\mathrm{nnz}_{\mathrm{tot}} + K_{\mathrm{cond}} d_c (d_c+\ell) + M K_{\mathrm{persp}} r + V(D + d) + L_s d^2 + D_u H)$, più stato sparso dell'ottimizzatore su $E$ | $\mathcal{O}(L_{\mathrm{tr}} D_{\mathrm{tr}}^2 + V D_{\mathrm{tr}})$ + stato ottimizzatore |

---

### 6 · Modalità di esecuzione consigliate e dimensionamento hardware

#### 6.1 · Risorse del processo e accelerazione automatica

Il motore si adatta automaticamente all'hardware disponibile senza modificare l'algoritmo né il formato dei checkpoint:
- su **GPU CUDA** esegue gli strati di attenzione a stato concettuale ibrido, lo strato SwiGLU Concept-FiLM e l'aggiornamento sparso sui soli simboli attivi direttamente su dispositivo (con blocchi estesi per saturare il parallelismo GPU) e sincronizza i pesi solo al salvataggio o alla calibrazione;
- su **CPU multi-core** utilizza PyTorch fuso a copia nulla sui buffer NumPy/SciPy/BLAS scalando automaticamente fino a 32 thread in base ai core o alla quota cgroup del contenitore, senza raddoppiare l'impronta in RAM;
- in assenza di PyTorch ricade automaticamente sul motore analitico puro NumPy/SciPy con parità numerica entro la singola precisione.

Il costo cresce con le dimensioni delle righe, i concetti attivi, le connessioni e il vocabolario. La memoria di picco comprende anche la proposta di crescita, le matrici temporanee di calibrazione e la scrittura dello stato. Il limite del contenitore riguarda l’intero processo e il budget interno guida il dimensionamento del grafo. I checkpoint e gli stati di pausa sono sempre serializzati in forma portabile indipendente dal dispositivo: è possibile mettere in pausa un addestramento su GPU e riprenderlo su CPU o viceversa senza perdita di continuità.

#### 6.2 · Interpretare la curva

Confrontare perdite ottenute sullo stesso vocabolario e sulle stesse posizioni. Il dato in corso è una misura provvisoria di calibrazione. La validazione separata del checkpoint misura come il modello usa contesti esclusi dalla scelta della struttura. Per valutare l’utilità di continuare servono checkpoint a quantità crescenti di dati, valutati sulle stesse righe riservate.

#### 6.3 · Modalità operative raccomandate

1. **Stack Docker isolato con volume persistente (VPS / server dedicato / nodo GPU):** distribuire il file Compose del rilascio verificato con frontend leggero e servizio worker dedicato su volume persistente, assegnando al worker tutti i core dedicabili (fino a $32$ thread automatici) e la quota massima di RAM libera; se il nodo dispone di una GPU NVIDIA con runtime CUDA esposto al contenitore, il motore la rileva e la utilizza automaticamente.
2. **Esecuzione nativa locale su workstation Linux/macOS (CPU o GPU):** per addestramenti esplorativi o dataset molto grandi in ambiente controllato, l'esecuzione diretta in ambiente virtuale Python 3.12 elimina l'overhead di virtualizzazione e sfrutta direttamente tutti i core CPU, l'eventuale GPU CUDA e lo storage NVMe locale.
3. **Ripresa portabile.** Prima di aggiornare o migrare il nodo usare la pausa con salvataggio. Lo stato salvato e il checkpoint binario sono identici su CPU multi-core, GPU CUDA e puro NumPy: per trasferire il modello è sufficiente verificare sul destinatario la versione del lettore e la RAM richiesta dai conteggi, dai momenti e dalla distribuzione sul vocabolario.
