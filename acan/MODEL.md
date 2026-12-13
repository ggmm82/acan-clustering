# ACAN 12 · Unificazione Tabellare-Generativa Multi-Vista

Versione **12.2.0**.

> **Sommario.** ACAN 12 è un sistema di apprendimento che tratta tabelle relazionali e testi di lunghezza arbitraria come un unico problema: stimare distribuzioni condizionate di coordinate incognite a partire da coordinate osservate, usando soltanto statistiche sufficienti additive di miscele esponenziali. Nel dominio generativo ogni posizione di un testo diventa una riga di tabella: le colonne iniziali descrivono il passato da più punti di vista causali (locale, intermedio, intero prefisso ed episodico), le ultime $\ell$ colonne contengono il vettore semantico del prossimo token in una base ortonormale dello spazio $L^2(\pi)$. Un teorema di ricostruzione mostra che il momento medio di queste colonne determina in forma chiusa una distribuzione su tutto il vocabolario; un Meta-Modello pesato per certezza combina i punti di vista con pesi stimati per massima verosimiglianza su dati mai usati per apprendere i concetti. La struttura (quanti punti di vista, quanti concetti, quando dividerli o fonderli) non è fissata dal progettista ma decisa da test di verosimiglianza fuori campione, con una salvaguardia che rende la sequenza dei modelli accettati monotona sui dati di calibrazione. Il documento descrive nella prima parte la teoria matematica e nella seconda la sua realizzazione informatica, con complessità e risultati sperimentali della versione corrente.

## Matematica

ACAN 12 formula l'apprendimento non supervisionato, predittivo e generativo — tanto su tabelle relazionali eterogenee quanto su sequenze simboliche di lunghezza arbitraria — all'interno di un'unica teoria probabilistica e geometrica fondata sulle **statistiche sufficienti additive di miscele esponenziali fattorizzate**, sulla **geometria dello spazio di Hilbert $L^2(\pi)$** e sul **gradiente naturale d'informazione di Fisher**.

---

### 1 · Formulazione probabilistica unificata: tabelle relazionali e sequenze simboliche

Sia $\mathcal{X} = \mathcal{X}_1 \times \dots \times \mathcal{X}_m$ uno spazio di osservazione composto da $m$ attributi eterogenei:
- per ogni coordinata continua $j \in \mathcal{J}_{\mathrm{num}}$, $\mathcal{X}_j = \mathbb{R}$;
- per ogni coordinata discreta o simbolica $j \in \mathcal{J}_{\mathrm{cat}}$, $\mathcal{X}_j = \{1, \dots, V_j\}$ è un alfabeto finito di cardinalità $V_j$.

Ogni osservazione $r \in \{1, \dots, n\}$ è una coppia $(x_r, \Omega_r)$, dove $\Omega_r \subseteq \{1, \dots, m\}$ indica il sottoinsieme delle coordinate effettivamente osservate e $x_{r,\Omega_r} = (x_{rj})_{j \in \Omega_r}$ i rispettivi valori misurati. Si assume che il meccanismo di omissione sia non informativo condizionatamente alle variabili osservate (ipotesi di mancanza a caso, MAR): l'assenza di un valore non dice nulla sul valore stesso una volta noti gli altri.

Questa singola struttura matematica comprende come casi particolari entrambi i domini operativi del modello.

1. **Dominio tabulare relazionale.** Ogni riga costituisce un'osservazione $(x_r, \Omega_r)$. Durante l'apprendimento la distribuzione congiunta $p(x_r)$ modella simultaneamente attributi esplicativi e attributi bersaglio; in fase di interrogazione qualunque sottoinsieme $\Omega \subset \{1, \dots, m\}$ può essere fornito come evidenza nota per dedurre la distribuzione condizionata esatta $p(x_{\bar{\Omega}} \mid x_\Omega)$ sulle coordinate incognite $\bar{\Omega} = \{1, \dots, m\} \setminus \Omega$.
2. **Dominio sequenziale e linguistico.** Un documento di simboli $(w_1, w_2, \dots, w_T) \in \{1, \dots, V\}^T$, preceduto e seguito dal delimitatore strutturale di fine documento $\langle\mathrm{eos}\rangle$, definisce per fattorizzazione causale esatta una successione di osservazioni condizionate:
   $$p(w_1, \dots, w_T \mid w_0 = \langle\mathrm{eos}\rangle) = \prod_{t=1}^{T} p(w_t \mid w_0, w_1, \dots, w_{t-1})$$
   Alla posizione $t$ il prefisso osservato $(w_0, \dots, w_{t-1})$ svolge il ruolo dell'evidenza nota $x_\Omega$, mentre il simbolo futuro $w_t$ è l'unica coordinata incognita. Una riga di tabella scritta in forma seriale $[a_1, \dots, a_{m-1}, y, \langle\mathrm{eos}\rangle]$ diventa così un documento finito sul quale il predittore causale valuta direttamente $p(y \mid a_1, \dots, a_{m-1})$.

Il problema centrale dell'unificazione è dunque il seguente: **come scrivere un prefisso di lunghezza qualsiasi come un insieme finito di colonne**, senza perdere né l'ordine locale né le informazioni remote, in modo che lo stesso apprendimento tabulare stimi la distribuzione del prossimo simbolo. Le sezioni 2–5 costruiscono la risposta.

---

### 2 · Algebra delle statistiche sufficienti e geometria dei concetti

#### 2.1 · Famiglia esponenziale fattorizzata e statistiche sufficienti additive

Un livello concettuale è una miscela finita di $K$ componenti latenti, detti **concetti**, indicizzati da $k \in \{1, \dots, K\}$, con pesi a priori $\pi_k > 0$ tali che $\sum_{k=1}^K \pi_k = 1$. Condizionatamente al concetto $k$, le coordinate osservate sono indipendenti:
$$p(x_{r,\Omega_r} \mid z_r = k) = \prod_{j \in \Omega_r \cap \mathcal{J}_{\mathrm{num}}} \mathcal{N}\!\left(x_{rj} \;\middle|\; \mu_{kj},\, \sigma_{kj}^2\right) \prod_{j \in \Omega_r \cap \mathcal{J}_{\mathrm{cat}}} \mathrm{Cat}\!\left(x_{rj} \;\middle|\; \theta_{kj}\right)$$
dove $\mu_{kj} \in \mathbb{R}$ e $\sigma_{kj}^2 > 0$ sono il centro e la varianza della coordinata continua $j$ nel concetto $k$, mentre $\theta_{kj}$, appartenente al simplesso $\Delta^{V_j - 1}$, è la distribuzione categoriale della coordinata discreta $j$.

Assegnata a ogni osservazione $r$, con peso campionario $w_r > 0$, una distribuzione di responsabilità $T_{rk} \ge 0$ con $\sum_{k=1}^K T_{rk} = 1$, l'intera informazione necessaria a stimare il concetto $k$ su un insieme di dati $B$ è racchiusa nelle **statistiche sufficienti estensive**:
$$C_k(B) = \sum_{r \in B} w_r\,T_{rk}, \qquad U_{kj}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,x_{rj}, \qquad Q_{kj}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,x_{rj}^2$$
$$N_{kjv}(B) = \sum_{\substack{r \in B \\ j \in \Omega_r}} w_r\,T_{rk}\,\mathbb{I}[x_{rj} = v]$$
accompagnate dalla massa effettivamente osservata per ciascuna colonna $C_{kj}^{\mathrm{obs}}(B) = \sum_{r \in B:\, j \in \Omega_r} w_r\,T_{rk}$.

Per qualunque coppia di blocchi disgiunti $B_1 \cap B_2 = \emptyset$ l'aggregazione è un omomorfismo esatto di monoidi commutativi:
$$\Sigma_k(B_1 \cup B_2) = \Sigma_k(B_1) + \Sigma_k(B_2), \qquad \Sigma_k = \big(C_k,\, C_k^{\mathrm{obs}},\, U_k,\, Q_k,\, N_k\big)$$
Questa proprietà rende la stima invariante rispetto alla decomposizione dei dati in blocchi di memoria, flussi incrementali o prefissi causali di un documento: leggere un corpus in dieci passi o in uno solo produce esattamente le stesse somme. È la base della scalabilità dell'intero sistema.

Per impedire degenerazioni singolari ($\sigma_{kj}^2 \to 0$) o probabilità nulle su simboli rari, i parametri vengono ricavati dalle statistiche sufficienti mediante regolarizzazione coniugata verso la dispersione globale $\sigma_{0,j}^2$ (intensità $\kappa > 0$) e lisciamento simmetrico di Dirichlet $\alpha_0 > 0$:
$$\mu_{kj} = \frac{U_{kj}}{C_{kj}^{\mathrm{obs}} + \varepsilon}, \qquad \sigma_{kj}^2 = \frac{\max\!\big(0,\; Q_{kj} - C_{kj}^{\mathrm{obs}}\,\mu_{kj}^2\big) + \kappa\,\sigma_{0,j}^2}{C_{kj}^{\mathrm{obs}} + \kappa}, \qquad \theta_{kjv} = \frac{N_{kjv} + \alpha_0}{C_{kj}^{\mathrm{obs}} + \alpha_0\,V_j}$$

#### 2.2 · Operatore di appartenenza bayesiana ed espansione quadratica

Dato un vettore continuo $q \in \mathbb{R}^d$ e una famiglia di $K$ concetti gaussiani diagonali $\{(\pi_k, g_k, s_k)\}_{k=1}^K$ con $s_k = \exp(\eta_k) \in \mathbb{R}_+^d$, il logaritmo non normalizzato della responsabilità a posteriori vale:
$$\Phi_k(q) = \log \pi_k - \sum_{m=1}^d \eta_{km} - \frac{1}{2}\sum_{m=1}^d \frac{(q_m - g_{km})^2}{s_{km}^2}, \qquad T_k(q) = \frac{\exp\!\big(\Phi_k(q) - \max_j \Phi_j(q)\big)}{\sum_{j=1}^K \exp\!\big(\Phi_j(q) - \max_{j'} \Phi_{j'}(q)\big)}$$
Sviluppando il quadrato con le precisioni $\lambda_{km} = s_{km}^{-2}$:
$$\sum_{m=1}^d \frac{(q_m - g_{km})^2}{s_{km}^2} = \langle q \odot q,\, \lambda_k\rangle - 2\,\langle q,\, g_k \odot \lambda_k\rangle + \langle g_k \odot g_k,\, \lambda_k\rangle$$
il calcolo simultaneo su tutte le posizioni di una sequenza si riduce a due prodotti matriciali densi tra matrici $(T \times d)$ e $(d \times K)$, senza materializzare tensori intermedi $(T \times K \times d)$. La stessa espressione serve sia alle tabelle sia alle righe testuali.

---

### 3 · Spazio semantico $L^2(\pi)$ e codifica tabellare multi-vista di un testo

#### 3.1 · Base canonica ortonormale dei simboli

Sia $\pi \in \Delta^{V-1}$ la distribuzione di riferimento dei simboli (le frequenze lisciate del corpus di avvio). Lo spazio $L^2(\pi)$ delle funzioni $f : \{1, \dots, V\} \to \mathbb{R}$ con prodotto scalare $\langle f, g \rangle_\pi = \sum_v \pi_v f(v) g(v)$ contiene le densità di qualunque distribuzione $P$ rispetto a $\pi$, cioè $f_P(v) = P(v)/\pi_v$. ACAN 12 costruisce una matrice $E \in \mathbb{R}^{V \times \ell}$ le cui colonne sono funzioni centrate e ortonormali in $L^2(\pi)$:
$$\sum_{v=1}^{V} \pi_v\,e_v = 0, \qquad \sum_{v=1}^{V} \pi_v\,e_v\,e_v^\top = I_\ell$$
dove $e_v \in \mathbb{R}^\ell$ è la riga di $E$ relativa al simbolo $v$. Le colonne sono i primi $\ell$ vettori singolari della matrice di co-occorrenza «simbolo corrente → simbolo successivo» normalizzata secondo l'analisi delle corrispondenze, $D_\pi^{-1/2}(P_{\mathrm{joint}} - \pi\pi^\top)D_\pi^{-1/2}$: tra tutte le basi di rango $\ell$ sono quelle che conservano la massima parte della dipendenza statistica (in divergenza $\chi^2$, approssimazione di secondo ordine della divergenza di Kullback-Leibler) tra un simbolo e il successivo. Insieme alla costante $1$ esse formano un sistema ortonormale di dimensione $\ell + 1$.

Una seconda proiezione $x_v \in \mathbb{R}^{d_x}$, ricavata dai vettori singolari sinistri della stessa decomposizione e standardizzata, descrive i simboli **come contesto**. La separazione tra immersione di contesto ($x_v$) e immersione di bersaglio ($e_v$) è essenziale: la prima deve distinguere i passati che portano a futuri diversi, la seconda deve permettere di ricostruire distribuzioni.

Il riferimento $\pi$ con cui $E$ è ortonormale viene **fissato** al momento della costruzione della base e non cambia più, anche se le frequenze stimate dei simboli continuano ad aggiornarsi con la lettura. La ragione è matematica: le identità di questa sezione e della sezione 4 valgono soltanto rispetto alla misura sotto cui la base è ortonormale. Usare frequenze aggiornate dentro la ricostruzione introdurrebbe un errore sistematico che cresce con il numero di passi. Le frequenze aggiornate $\hat{\pi}$ restano invece corrette come distribuzione di ripiego per la massa non spiegata dalle viste (sezione 4.2).

#### 3.2 · La tabella del testo: una riga per posizione

Un testo $(w_0, w_1, \dots, w_{T-1})$ di lunghezza arbitraria $T \ge 2$ diventa una tabella di $T - 1$ righe, una per posizione $t$:
$$R_t = \Big[\, X_t^{(1)} \;\Big|\; X_t^{(2)} \;\Big|\; \dots \;\Big|\; X_t^{(M)} \;\Big|\; \underbrace{e_{w_{t+1}}}_{Y_t \in \mathbb{R}^\ell} \,\Big]$$
**Le ultime $\ell$ colonne $Y_t = e_{w_{t+1}}$ sono il vettore semantico del prossimo token da predire.** I blocchi $X_t^{(m)}$ descrivono ciò che precede $t$ e costituiscono i **punti di vista**.

Il problema di codificare «cosa viene prima» ha due soluzioni ingenue, entrambe sbagliate. Accorpare tutto il passato in un unico vettore medio cancella l'ordine sintattico e diluisce la varianza: la frase «il cane morde l'uomo» e «l'uomo morde il cane» diventano indistinguibili. Guardare solo gli ultimi pochi token conserva la sintassi ma perde l'argomento del testo e i riferimenti remoti. La predizione corretta deve invece tenere conto **contemporaneamente** di più orizzonti, dal più vicino al più lontano, e decidere in ogni posizione quale orizzonte è affidabile. ACAN 12 realizza questa idea con quattro famiglie di punti di vista causali:

1. **Viste locali a ordine esatto ($h \in \{1, 2, 3\}$).** L'identità degli ultimi $h$ simboli, rappresentata da una chiave intera priva di collisioni, e i corrispondenti vettori di contesto $[x_{w_{t-h+1}}, \dots, x_{w_t}]$, con maschera esplicita di assenza per $t < h - 1$. Catturano la sintassi e le espressioni fisse.
2. **Viste temporali intermedie ($h \in \{8, 64, 256\}$).** Medie esponenziali causali pesate dalla salienza informativa $g(v) \in [0{,}05,\,1]$, con $g(\langle\mathrm{eos}\rangle) = 0$:
   $$u_t^{(h)} = \frac{\sum_{i=0}^{t} (1 - \alpha_h)^{t-i}\,g(w_i)\,x_{w_i}}{\max\!\big(\sum_{i=0}^{t} (1 - \alpha_h)^{t-i}\,g(w_i),\; \varepsilon\big)}, \qquad \alpha_h = \frac{1}{h}$$
   La salienza $g(v)$ è una funzione crescente dell'informazione $-\log \pi_v$, normalizzata fra il 5° e il 95° percentile del vocabolario: la punteggiatura e le parole funzionali pesano poco, i termini portatori di contenuto pesano molto. Così un a-capo o una virgola non sovrascrivono l'argomento della frase.
3. **Vista globale sull'intero prefisso ($h = \infty$).** Media cumulativa pesata per salienza dall'inizio del documento, senza finestre né troncamenti, con stato costante per sequenze da dieci a dieci milioni di simboli:
   $$u_t^{(\infty)} = \frac{\sum_{i=0}^{t} g(w_i)\,x_{w_i}}{\max\!\big(\sum_{i=0}^{t} g(w_i),\; \varepsilon\big)}$$
   accompagnata dal logaritmo della posizione nel documento, che permette di distinguere l'inizio dalla parte centrale di un testo.
4. **Vista episodica causale.** Una memoria esatta del documento corrente che associa a ogni *cue* — la coppia degli ultimi due simboli, oppure un singolo simbolo saliente — l'insieme dei simboli che lo hanno seguito nelle occorrenze precedenti dello stesso documento (sezione 3.3).

Ogni vista intermedia e globale porta con sé anche un'**ancora**, cioè le prime coordinate del contesto del simbolo corrente, così che il riassunto del passato venga sempre letto alla luce del simbolo appena osservato.

#### 3.3 · Memoria temporale e memoria episodica sono oggetti diversi

Le medie esponenziali **riassumono** il passato: comprimono un numero illimitato di simboli in un vettore di dimensione fissa e quindi, per il principio dei cassetti, non possono restituire l'identità esatta di un evento remoto. Nessuna quantità di tracce temporali garantisce il ricordo esatto. La memoria episodica serve invece a **recuperare** informazione specifica e per questo conserva identità, non proiezioni.

Per ogni documento si costruisce in modo incrementale una tabella che associa a ogni cue $c$ i conteggi $n_v(c)$ dei simboli $v$ che lo hanno seguito, con totale $n(c) = \sum_v n_v(c)$. Alla posizione $t$ il cue attivo è la coppia $(w_{t-1}, w_t)$ se già osservata nel documento, altrimenti il singolo simbolo $w_t$ se saliente. La distribuzione episodica è
$$P_{\mathrm{ep}}(v \mid c) = \frac{n_v(c) + \kappa_c\,\hat{\pi}_v}{n(c) + \kappa_c}$$
con $\kappa_c = 1$ per un cue di due simboli e $\kappa_c = 2$ per un cue di un solo simbolo. Questa espressione è esattamente il limite a rango pieno della ricostruzione in $L^2(\pi)$ (sezione 4.1) del vettore semantico medio dei seguaci $\hat{y}(c) = \sum_v n_v(c)\,e_v / (n(c) + \kappa_c)$: quando la base comprende tutte le funzioni indicatrici dei simboli, ricostruire la media semantica restituisce i conteggi stessi. La memoria episodica usa dunque la rappresentazione esatta perché, a differenza dei concetti, non deve generalizzare ma ricordare.

La memoria non dipende dalla distanza temporale: lo stesso cue recupera lo stesso evento a dieci o a diecimila simboli di distanza. Il suo **supporto informativo** è
$$s(c) = n(c)\,\sqrt{g(w_{t-1})\,g(w_t)} \quad \text{(cue di due simboli)}, \qquad s(c) = 0{,}4\;n(c)\,g(w_t) \quad \text{(cue di un simbolo)}$$
La ripetizione di una coppia di parole funzionali frequenti è in gran parte casuale e porta poca informazione; la ripetizione di una coppia di termini rari, come un nome proprio, è quasi sempre un riferimento allo stesso episodio. Pesare il conteggio per la salienza dei simboli del cue separa le due situazioni senza parametri aggiuntivi. In generazione i simboli prodotti dal modello aggiornano tutte le altre viste ma non vengono inseriti nella memoria episodica, per evitare cicli auto-rinforzanti.

---

### 4 · Teorema di ricostruzione e Meta-Modello

#### 4.1 · Teorema di ricostruzione in $L^2(\pi)$

In ciascuna vista $m$ il modello concettuale sulla tabella $[X^{(m)} \,\|\, Y]$ accumula statistiche sufficienti estensive $(C_{m,k}, U_{m,k}^{(x)}, Q_{m,k}^{(x)}, U_{m,k}^{(y)})$, dove $U_{m,k}^{(y)} = \sum_t T_{t,k}^{(m)}\,e_{w_{t+1}} \in \mathbb{R}^\ell$ somma soltanto le ultime $\ell$ colonne, senza istogrammi di cardinalità $V$.

**Teorema.** *Sia $P$ una distribuzione sui simboli appartenente al sottospazio canonico $P(v) = \pi_v\,(1 + \langle a, e_v \rangle)$ con $a \in \mathbb{R}^\ell$. Allora il momento atteso delle ultime $\ell$ colonne coincide con il vettore dei coefficienti:*
$$\mathbb{E}_{v \sim P}[e_v] = \sum_{v=1}^{V} \pi_v\,\big(1 + \langle a, e_v\rangle\big)\,e_v = \underbrace{\sum_v \pi_v e_v}_{=\,0} + \underbrace{\Big(\sum_v \pi_v e_v e_v^\top\Big)}_{=\,I_\ell}\,a = a$$
*Di conseguenza la media empirica $\mu^{(y)}$ delle colonne bersaglio di un concetto è uno stimatore non distorto dei coefficienti della proiezione ortogonale, in $L^2(\pi)$, della densità $P/\pi$ sul sottospazio generato da $\{1, e_{\cdot,1}, \dots, e_{\cdot,\ell}\}$.* $\square$

La distribuzione predittiva di un concetto si ottiene quindi in forma chiusa, con restringimento empirico di Bayes $\mu_{m,k}^{(y)} = U_{m,k}^{(y)}/(C_{m,k} + \kappa_m)$ verso il riferimento e link positivo $\phi_\varepsilon(z) = \max(z, \varepsilon)$ che garantisce probabilità strettamente positive:
$$P_{m,k}(v) = \frac{\pi_v\,\phi_\varepsilon\!\big(1 + \langle \mu_{m,k}^{(y)},\, e_v\rangle\big)}{Z_{m,k}}, \qquad Z_{m,k} = \sum_{u=1}^{V} \pi_u\,\phi_\varepsilon\!\big(1 + \langle \mu_{m,k}^{(y)},\, e_u\rangle\big)$$
**Corollario (normalizzazione esatta).** Se $\|\mu_{m,k}^{(y)}\|\,\max_u \|e_u\| < 1 - \varepsilon$, per la disuguaglianza di Cauchy-Schwarz $1 + \langle \mu, e_u \rangle > \varepsilon$ per ogni $u$, il link è lineare e
$$Z_{m,k} = \sum_u \pi_u + \Big\langle \mu,\, \sum_u \pi_u e_u \Big\rangle = 1$$
esattamente, senza alcuna somma sul vocabolario. Solo i concetti molto concentrati richiedono il calcolo esplicito di $Z$, eseguito una volta per concetto al momento dell'aggiornamento.

Il teorema spiega perché la sola regressione sulle ultime $\ell$ colonne basta a produrre un modello generativo: imparare la media di $Y$ in ogni concetto equivale a imparare la migliore approssimazione di rango $\ell$ della distribuzione del prossimo simbolo. I modelli che invece decodificano il vettore predetto per vicinanza euclidea al simbolo più prossimo, ignorando la misura $\pi$, collassano sul centro dello spazio e producono perdite superiori a quelle della distribuzione uniforme.

#### 4.2 · Il Meta-Modello: un modello di modelli pesato per certezza

Ogni vista produce in ogni posizione una propria distribuzione $P_m(\cdot \mid X_t^{(m)})$ e una propria **certezza campionaria** $\gamma_{t,m} \in [0, 1]$:
- per le viste locali $\gamma_{t,m} = C_{t,m}/(C_{t,m} + \tau_m)$, dove $C_{t,m}$ è il numero di volte in cui il contesto esatto è stato osservato;
- per le viste continue $\gamma_{t,m} = \bar{C}_{t,m}/(\bar{C}_{t,m} + \tau)$, con $\bar{C}_{t,m}$ massa effettiva dei concetti più responsabili per la riga, e $\gamma = 0$ se non esiste ancora storia nel documento;
- per la vista episodica $\gamma_{t,\mathrm{ep}} = s(c)/(s(c) + 1{,}5)$, e $\gamma = 0$ se il cue non è mai comparso.

Il **Meta-Modello** combina le viste come miscela convessa:
$$p(w_{t+1} = v \mid w_{0:t}) = \sum_{m=1}^{M} \omega_{t,m}\,P_m\!\big(v \mid X_t^{(m)}\big) + \omega_{t,0}\,\hat{\pi}_v, \qquad \omega_{t,m} = \frac{\alpha_m\,\gamma_{t,m}}{\sum_{j=0}^{M} \alpha_j\,\gamma_{t,j}}$$
dove la componente $0$ è la distribuzione di ripiego $\hat{\pi}$ con $\gamma_{t,0} = 1$, che garantisce un denominatore strettamente positivo e probabilità non nulle su ogni simbolo. Le affidabilità globali $\alpha_m \ge 0$, $\sum_m \alpha_m = 1$, sono stimate per **massima verosimiglianza** su un insieme di calibrazione disgiunto dai dati che formano i concetti, con l'algoritmo EM per misture a pesi modulati:
$$r_{t,m} = \frac{\omega_{t,m}\,P_m(w_{t+1})}{\sum_j \omega_{t,j}\,P_j(w_{t+1})}, \qquad \alpha_m \leftarrow \frac{\sum_t r_{t,m}}{\sum_t \gamma_{t,m}\big/\sum_j \alpha_j \gamma_{t,j}}$$
seguito dalla normalizzazione $\sum_m \alpha_m = 1$. Ogni iterazione non diminuisce la log-verosimiglianza di calibrazione.

Il comportamento risultante è quello di un modello di modelli: quando un contesto locale raro o un cue episodico non è mai stato osservato la vista si spegne analiticamente in quella posizione e il peso passa alle scale intermedie e globali; quando un pattern locale frequente o un riferimento episodico specifico ha supporto elevato, esso prende il controllo senza diluire le altre posizioni. Nessuna scala è privilegiata a priori.

---

### 5 · Apprendimento: gradiente naturale, morfogenesi convalidata e monotonia

#### 5.1 · Teorema di unificazione: gradiente naturale di Fisher ed EM

Sia $\eta = (\eta_1, \dots, \eta_K)$ la parametrizzazione canonica di una famiglia esponenziale regolare di miscela e sia $S_k = \nabla A(\eta_k)$ la corrispondente parametrizzazione nei **momenti attesi** (massa relativa, primo e secondo momento per unità di osservazione).

**Teorema (gradiente naturale sui dati completi ed EM).** *Fissate le responsabilità su un blocco $B_t$, il gradiente naturale del funzionale variazionale di evidenza $\mathcal{F}$ rispetto alla metrica di Fisher sui dati completi coincide con lo scarto fra le statistiche sufficienti empiriche del blocco e quelle correnti:*
$$\widetilde{\nabla}_{S_k} \mathcal{F} = \widehat{S}_k(B_t) - S_k^{(t)}, \qquad S_k^{(t+1)} = (1 - \rho_t)\,S_k^{(t)} + \rho_t\,\widehat{S}_k(B_t)$$

*Dimostrazione.* Nella coppia duale $(\eta_k, S_k)$ legata dalla trasformata di Legendre, lo jacobiano $\partial S_k/\partial \eta_k = \nabla^2 A(\eta_k)$ coincide con l'informazione di Fisher per osservazione completa. Il gradiente euclideo rispetto a $\eta_k$ vale $\widehat{S}_k(B_t) - S_k^{(t)}$; applicando l'inversa della metrica e trasformando nella coordinata duale, le matrici di curvatura si cancellano. Per convessità del dominio dei momenti validi, ogni interpolazione con $\rho_t \in (0, 1]$ resta ammissibile senza proiezioni. $\square$

Con $\rho_t = 1$ si ottiene il passo di massimizzazione esatta di EM, con aumento monotono della verosimiglianza. Nel regime di streaming il sistema usa la forma additiva equivalente, in cui le statistiche estensive dei blocchi successivi si sommano senza dimenticanza:
$$\Sigma_k \leftarrow \Sigma_k + \widehat{\Sigma}_k(B_t)$$
che corrisponde a un passo $\rho_t = W(B_t)/W(B_{1:t})$ decrescente come l'inverso della quantità di dati letti: ogni simbolo del corpus pesa esattamente quanto gli altri, indipendentemente dal passo in cui è stato letto.

#### 5.2 · Morfogenesi strutturale convalidata

Né il numero di viste attive né il numero di concetti in ciascuna vista sono fissati all'avvio.

1. **Attivazione delle viste.** Gli ordini locali $h = 2, 3$ si attivano quando esistono abbastanza contesti distinti ripetuti; gli orizzonti $h = 8, 64, 256, \infty$ si attivano quando il 90° percentile della lunghezza dei documenti supera la scala corrispondente, cioè quando esiste un passato da riassumere a quella distanza; la vista episodica si attiva quando almeno lo $0{,}5\%$ delle posizioni dispone di un cue già osservato. Le affidabilità $\alpha_m$ stabiliscono poi quanto ciascuna vista conta: una scala ridondante riceve peso prossimo a zero e diventa inerte.
2. **Promozione nelle viste locali.** Un contesto esatto entra nella tabella della vista quando raggiunge il conteggio minimo dell'ordine, entro una capacità proporzionale al budget di memoria; al raggiungimento della capacità restano i contesti con massa maggiore. Le somme $U^{(y)}$ dei contesti già presenti si aggiornano in modo esatto.
3. **Divisione guidata dai dati nelle viste continue.** Ogni riga di un blocco viene assegnata al concetto di massima responsabilità. Per un concetto con massa e varianza residua elevate si considerano le righe che gli appartengono, si individua l'asse di contesto di massima varianza e le si divide alla mediana di quell'asse. La divisione è proposta solo se le due metà predicono futuri realmente diversi: le medie dei loro vettori bersaglio devono avere coseno non superiore a $0{,}96$ e distanza almeno $0{,}05$. Le statistiche dei figli sono costruite in modo da **conservare esattamente** quelle del padre,
   $$\Sigma_a + \Sigma_b = \Sigma_p$$
   ripartendo la storia accumulata nei passi precedenti in proporzione alla frazione di massa osservata nel blocco corrente; nessun conteggio viene creato o perso.
4. **Fusione delle ridondanze.** Due concetti della stessa vista i cui centri di contesto e di bersaglio sono quasi coincidenti (coseno oltre $0{,}992$) vengono fusi sommando le loro statistiche, $\Sigma_{a \cup b} = \Sigma_a + \Sigma_b$.
5. **Convalida fuori campione.** Ogni insieme di divisioni o fusioni proposte su un blocco viene accettato soltanto se la log-verosimiglianza della singola vista sull'insieme di calibrazione migliora di oltre $5 \cdot 10^{-4}$ nat per simbolo; altrimenti le statistiche restano quelle precedenti alla proposta, aggiornate con la sola somma additiva del blocco.

#### 5.3 · Salvaguardia di monotonia sulla calibrazione

L'accumulo additivo è esatto, ma la lettura che se ne ricava (le medie dei concetti, la struttura accettata, le affidabilità del Meta-Modello) può, su un singolo blocco poco rappresentativo, peggiorare la predizione fuori campione. Per questo prima di ogni blocco si fotografa la lettura corrente e se ne misura la perdita $\mathcal{L}_{\mathrm{cal}}^{\mathrm{prima}}$ sull'insieme di calibrazione. Dopo l'apprendimento del blocco e la ricalibrazione EM si misura $\mathcal{L}_{\mathrm{cal}}^{\mathrm{dopo}}$. Se
$$\mathcal{L}_{\mathrm{cal}}^{\mathrm{dopo}} > \mathcal{L}_{\mathrm{cal}}^{\mathrm{prima}}$$
la lettura precedente viene ripristinata **mantenendo le statistiche sufficienti accumulate**: il blocco non è perso, ma non può peggiorare il modello in uso finché ulteriori dati non ne rendono la lettura vantaggiosa. Per costruzione la successione delle perdite di calibrazione dei modelli accettati è non crescente.

La perdita misurata su un insieme di verifica indipendente non è identica a quella di calibrazione e può oscillare di qualche millesimo di nat; tuttavia, se calibrazione e verifica sono campioni della stessa distribuzione, la salvaguardia impedisce le derive sistematiche verso l'alto. La sezione 6.4 discute le cause di tali derive e come il protocollo di addestramento le elimina.

---

### 6 · Predizione

#### 6.1 · Completamento universale su dati tabulari e bilanciamento dell'attributo bersaglio

Dato un vettore parzialmente osservato $x_\Omega$, la probabilità a posteriori di ciascun concetto si ottiene per **marginalizzazione analitica** delle coordinate non osservate, il cui integrale su ciascun fattore indipendente vale esattamente $1$:
$$p(z = k \mid x_\Omega) = \frac{\pi_k \prod_{j \in \Omega} p_j(x_j \mid z = k)}{\sum_{k'=1}^K \pi_{k'} \prod_{j \in \Omega} p_j(x_j \mid z = k')}$$
Da questa responsabilità discende la distribuzione predittiva di qualsiasi attributo incognito $u \notin \Omega$:
- **per un attributo continuo**, la mistura gaussiana $\sum_k p(z=k \mid x_\Omega)\,\mathcal{N}(x_u \mid \mu_{ku}, \sigma_{ku}^2)$, con valore atteso $\hat{x}_u = \sum_k p(z=k \mid x_\Omega)\,\mu_{ku}$ e varianza predittiva totale, aleatoria più epistemica, $\mathrm{Var}(x_u \mid x_\Omega) = \sum_k p(z=k \mid x_\Omega)\big(\sigma_{ku}^2 + (\mu_{ku} - \hat{x}_u)^2\big)$;
- **per un attributo categoriale**, $p(x_u = v \mid x_\Omega) = \sum_k p(z=k \mid x_\Omega)\,\theta_{kuv}$ con decisione di Bayes $\hat{x}_u = \arg\max_v p(x_u = v \mid x_\Omega)$.

Quando un attributo $y$ è il bersaglio supervisionato accanto a $m - 1$ attributi esplicativi, nella log-verosimiglianza congiunta gli si attribuisce peso $w_y = m - 1$, pari alla somma delle variabili esplicative, così che molte colonne rumorose non mettano in ombra la struttura discriminativa del bersaglio.

#### 6.2 · Predizione del prossimo simbolo come completamento tabellare

Nel dominio testuale la predizione è lo stesso completamento: la riga $R_t$ ha osservate le colonne di contesto e incognite le ultime $\ell$. Per ogni vista la responsabilità dei concetti si calcola sul solo contesto, marginalizzando il bersaglio; la media ponderata dei momenti $\mu^{(y)}$ dei concetti responsabili, ricostruita con il teorema della sezione 4.1, fornisce la distribuzione della vista; il Meta-Modello combina le viste. Poiché ogni componente è una distribuzione normalizzata e la combinazione è convessa, il risultato è una distribuzione esatta su tutto il vocabolario.

In generazione lo stato di tutte le viste avanza in tempo costante per simbolo: ultimi simboli per le viste locali, numeratore e denominatore delle medie esponenziali, somma cumulativa dell'intero prefisso, tabella episodica del documento corrente. I momenti dei concetti attivi vengono moltiplicati per $E$ in un unico prodotto matrice-vettore, e la distribuzione prodotta in streaming coincide numericamente con quella calcolata a blocchi sulla stessa sequenza. Il campionamento avviene con temperatura $T_{\mathrm{dec}}$ sulla distribuzione così ottenuta, e la generazione si interrompe sul delimitatore di fine documento.

#### 6.3 · Misure d'informazione e leggi di scala

La qualità predittiva su un insieme di verifica disgiunto di $N_{\mathrm{test}}$ posizioni è misurata dalla **log-verosimiglianza negativa media** in nat per simbolo e dalla **perplessità**:
$$\mathrm{NLL} = -\frac{1}{N_{\mathrm{test}}} \sum_{t=1}^{N_{\mathrm{test}}} \log p(w_t \mid w_{<t}), \qquad \mathrm{PPL} = \exp(\mathrm{NLL})$$
La perplessità è il numero effettivo di alternative equiprobabili fra cui il modello resta incerto a ogni passo; prima della lettura vale $V$, cioè $\mathrm{NLL}_0 = \log V \approx 10{,}37$ nat per $V = 32.000$.

Lungo l'addestramento su grandi corpus la discesa dell'errore segue due regimi:
1. **Fase iniziale rapida:** nei primi milioni di simboli il modello assorbe le frequenze marginali e le regolarità sintattiche corte, abbattendo la NLL di oltre quattro nat.
2. **Regime asintotico a legge di potenza:** l'affinamento delle dipendenze rare e a lungo raggio segue la legge di scala
   $$\mathrm{NLL}(N) \approx \mathrm{NLL}_\infty + A\,N^{-\alpha} \qquad (\alpha > 0)$$
   per cui riduzioni uguali in nat corrispondono a riduzioni moltiplicative costanti della perplessità ma richiedono volumi crescenti di testo. Su un asse lineare che include il punto iniziale $\log V$ la curva appare compressa pur continuando a scendere.

#### 6.4 · Perché la perdita fuori campione può risalire e come lo si impedisce

In un modello che somma statistiche esatte la perdita di verifica dovrebbe scendere al crescere dei dati. Se invece risale lungo i passi, la causa non è il volume di dati ma una delle seguenti incoerenze, ciascuna delle quali ACAN 12 elimina in modo esplicito.

1. **Deriva di dominio nella lettura.** Un corpus formato dalla concatenazione di fonti diverse letto in ordine fa vedere al modello, passo dopo passo, distribuzioni diverse da quella di verifica, che invece le mescola tutte. La perdita di verifica sale ogni volta che il modello si specializza su una fonte. Il rimedio è leggere il corpus in **fasci di documenti permutati** una volta per tutte con seme fisso: ogni passo vede la stessa miscela della verifica.
2. **Base costruita su un campione troppo piccolo.** Se la base $E$ viene stimata su un frammento del primo passo, essa rappresenta male i simboli che compaiono dopo. La base viene perciò costruita sull'intero primo passo, già mescolato.
3. **Misura di riferimento incoerente.** Usare nella ricostruzione una misura diversa da quella sotto cui $E$ è ortonormale introduce un errore che cresce con i passi (sezione 3.1). La misura di riferimento è fissata; le frequenze aggiornate entrano solo nel ripiego.
4. **Divisioni non convalidate.** Una divisione che dà ai figli lo stesso bersaglio aumenta il numero di concetti senza aumentare l'informazione e frammenta la massa. Le divisioni sono proposte solo se i figli predicono futuri diversi e accettate solo se migliorano la calibrazione (sezione 5.2).
5. **Misura su campioni diversi.** Confrontare punti misurati su sottoinsiemi diversi della verifica produce oscillazioni apparenti. Tutti i punti, intermedi e finali, sono misurati sullo stesso insieme di verifica codificato una sola volta.

Con queste condizioni e con la salvaguardia della sezione 5.3, la perdita di verifica decresce lungo i passi salvo fluttuazioni statistiche dell'ordine dell'errore standard della stima.

#### 6.5 · Limiti strutturali

Quando il numero di esempi $n$ è piccolo rispetto a un elevato numero di coordinate continue $m$ ($n \ll 8\,m$), la stima gaussiana continua diretta conserva l'ordinamento metrico dell'asse reale e ha efficienza campionaria superiore alla discretizzazione in intervalli quantilici, che trasforma ogni coordinata in simboli privi di continuità fra intervalli adiacenti. Nel dominio testuale il rango $\ell$ limita la nitidezza delle distribuzioni ricostruibili dai concetti: una distribuzione concentrata su un solo simbolo raro non appartiene al sottospazio di rango $\ell$ e viene approssimata in modo smussato. Questa è la ragione per cui le viste locali esatte e la memoria episodica a rango pieno sono indispensabili accanto alle viste continue.

---

## Informatica

ACAN 12 realizza la teoria precedente in un'architettura software modulare che opera su normali processori multicore con operazioni matriciali a blocchi, senza differenziazione automatica né ottimizzatori a gradiente, garantendo riprendibilità transazionale, memoria controllata e inferenza autonoma leggera.

---

### 1 · Architettura del sistema e rappresentazione dei dati

Il sistema è articolato in due processi disaccoppiati che comunicano tramite protocollo HTTP autenticato.
- **Ambiente analitico interattivo:** gestisce sessioni indipendenti per ciascuna scheda del browser, con viste dedicate al caricamento e alla pulizia dei dati, all'addestramento del grafo concettuale tabulare, all'analisi diagnostica, alla previsione interattiva, alla gestione delle code generative e alla consultazione di questo documento. Supporta tabelle fino a un milione di righe mantenendo lo stato isolato per sessione.
- **Servizio persistente di calcolo generativo:** processo autonomo che governa l'ingestione a blocchi dei corpus, la preparazione deterministica dei vocabolari, l'esecuzione sequenziale delle code di addestramento, la rotazione transazionale dei salvataggi su disco (registro relazionale con journal write-ahead e archivi binari immutabili dei tensori) e l'esposizione di interfacce standard di completamento e conversazione in streaming, protette da chiavi di spazio di lavoro a 256 bit.

#### Codifica dei dati tabulari e dei flussi testuali

1. **Rappresentazione tabulare.** I formati strutturati (CSV, fogli elettronici, JSON, Parquet, ARFF) vengono tipizzati distinguendo colonne numeriche continue, colonne categoriali e identificatori ad alta cardinalità, esclusi automaticamente come chiavi non predittive. Tutte le trasformazioni statistiche (centratura, scala, dizionari categoriali, quantili) sono calcolate **esclusivamente sulla partizione di addestramento** e applicate invariate a validazione e verifica. I valori assenti non vengono sostituiti con medie fittizie ma rappresentati da maschere esplicite che azzerano il loro peso nelle statistiche sufficienti.
2. **Rappresentazione testuale e multimodale.** Testo libero, dialoghi strutturati, codice sorgente, libri elettronici e contenuti multimediali (immagini quantizzate su tavolozza percettiva ed estratti acustici spettrali racchiusi da marcatori dedicati) vengono convertiti in sequenze di interi tramite un vocabolario sub-lessicale a coppie di byte, tipicamente di $V = 32.000$ simboli, addestrato sul solo testo di addestramento, con inserimento sistematico del delimitatore $\langle\mathrm{eos}\rangle$ ai confini di documento.
3. **Mescolamento deterministico per fasci documentali.** Il flusso di addestramento viene suddiviso ai confini di $\langle\mathrm{eos}\rangle$ in fasci compresi fra $4.096$ e $16.384$ simboli (con taglio massimo anche all'interno di sequenze prive di delimitatori) e i fasci vengono permutati una sola volta con seme fisso. Ogni passo e ogni sotto-blocco osservano così la stessa miscela di domini della verifica, pur conservando conteggi esatti e ripresa deterministica da qualunque passo salvato.

---

### 2 · Pipeline algoritmica per dati tabulari

L'addestramento di un modello concettuale tabulare procede in quattro fasi vettorizzate.

1. **Scansione a blocchi:** i dati numerici e le codifiche delle categorie vengono letti a blocchi di righe; masse, primi e secondi momenti e frequenze categoriali si accumulano con complessità lineare in $n$ e $m$.
2. **Iterazione a punto fisso ($\rho = 1$):** a ogni passo le responsabilità $T \in \mathbb{R}^{n \times K}$ vengono valutate con l'espansione quadratica stabilizzata in log-spazio; i prodotti $T^\top X$ e $T^\top (X \odot X)$ producono direttamente le nuove statistiche, da cui si aggiornano in forma chiusa masse, centri, varianze regolarizzate e probabilità categoriali fino a convergenza.
3. **Selezione gerarchica multi-scala:** partendo da una griglia fine di concetti, le coppie affini vengono unite sommando gli accumulatori; a ciascuna scala la verosimiglianza incrociata leave-one-out si calcola sottraendo dalle somme il contributo della riga stessa, $\Sigma_k^{(-r)} = \Sigma_k - w_r\,T_{rk}\,\sigma(x_r)$, e si sceglie la risoluzione migliore senza riaddestrare.
4. **Calibrazione ed esportazione:** sulle attività di classificazione le soglie vengono calibrate sulla distribuzione predittiva fuori campione; il grafo multi-scala dei concetti viene serializzato in un documento autosufficiente pronto per l'inferenza.

---

### 3 · Addestramento su un testo

La coda generativa opera su CPU mediante operazioni matriciali a blocchi in precisione singola e doppia, secondo il protocollo seguente.

1. **Partizione tripartita del corpus.** Prima dell'avvio il corpus viene diviso in flusso di addestramento, percorso a passi; insieme di calibrazione, usato solo per stimare le affidabilità del Meta-Modello e per convalidare le modifiche strutturali, mai per formare i concetti; insieme di verifica indipendente, usato solo per misurare NLL e perplessità.
2. **Permutazione dei fasci.** Il flusso di addestramento viene letto nell'ordine permutato dei fasci documentali descritto nella sezione 1, in passi di dimensione costante; ogni passo è un insieme di documenti completi.
3. **Base semantica sul primo passo completo.** Sul primo passo, già mescolato, si costruisce la matrice di co-occorrenza sparsa simbolo corrente → simbolo successivo e se ne calcola la decomposizione ai valori singolari troncata pesata secondo l'analisi delle corrispondenze, ottenendo la base $\pi$-ortonormale $E$, le proiezioni di contesto e la salienza dei simboli. La misura di riferimento della base resta fissa per tutto l'addestramento.
4. **Sotto-blocchi e accumulo additivo.** Ogni passo viene diviso in sotto-blocchi bilanciati di documenti. Per ciascun sotto-blocco si estraggono in modo vettorizzato le viste di tutte le posizioni (filtri ricorsivi lineari per le medie esponenziali, somme cumulative per l'intero prefisso, scansione lineare per la memoria episodica); si sommano esattamente le statistiche delle viste locali e continue; si propongono e convalidano divisioni e fusioni; si ricalibra il Meta-Modello e si applica la salvaguardia di monotonia.
5. **Verifica fissa e telemetria.** L'insieme di verifica viene codificato una sola volta all'inizio (fino a 2.048 posizioni per documento, distribuite uniformemente) e riutilizzato per ogni misura. Dopo ogni sotto-blocco intermedio si registra un punto intermedio sulla curva di apprendimento, alla posizione frazionaria del passo raggiunta; a fine passo si registra il punto del passo. Tutti i punti sono quindi confrontabili fra loro e la curva mostrata nell'interfaccia corrisponde esattamente a ciò che accade.
6. **Salvataggio sicuro e ritenzione.** I checkpoint vengono scritti atomicamente in un formato tensoriale sicuro, privo di codice eseguibile, insieme allo stato dell'addestramento e a un manifesto; la politica di ritenzione conserva il miglior modello e le tappe permanenti. Ogni checkpoint è accompagnato dal grafo multi-vista decodificato, da risposte di prova e dal cammino causale token per token che mostra quali viste hanno determinato ciascuna predizione.

---

### 4 · Inferenza

In generazione interattiva, negli export autonomi e tramite l'interfaccia compatibile con i servizi di completamento standard, un cursore causale mantiene lo stato di tutte le viste e lo aggiorna in tempo costante per simbolo: gli ultimi tre simboli, numeratore e denominatore di ciascuna media esponenziale, somma cumulativa dell'intero prefisso e tabella episodica del documento corrente. I simboli generati dal modello non vengono inseriti nella memoria episodica.

A ogni passo i soli momenti dei concetti attivi vengono raccolti in una matrice e moltiplicati per $E$ in un unico prodotto denso, a cui si aggiungono la componente episodica esatta e il ripiego; la distribuzione completa su $V = 32.000$ simboli richiede meno di un millisecondo. Nella valutazione di sequenze note il modello calcola le probabilità soltanto sulle colonne dei simboli osservati, senza materializzare matrici posizioni × vocabolario, e supera i diecimila simboli al secondo su CPU.

---

### 5 · Complessità computazionale e di memoria

Siano $n$ e $m$ righe e colonne di una tabella; per il testo, $T$ la lunghezza del documento, $\ell$ il rango semantico, $d_x$ la larghezza di contesto per vista, $M$ il numero di viste attive, $K_{\mathrm{cont}}$ i concetti delle viste continue, $K_{\mathrm{top}}$ i concetti più responsabili valutati per riga, $N_b$ i simboli di un blocco e $K_\Delta$ i concetti modificati nel blocco.

| Operazione | Dominio tabulare | Tabellare multi-vista unificato | Attenzione densa standard |
|---|---|---|---|
| Apprendimento per blocco | $\mathcal{O}(n K m)$ | $\mathcal{O}\!\big(N_b(M d_x + K_{\mathrm{cont}}(d_x + \ell))\big) + \mathcal{O}(V \ell K_{\Delta})$ | $\mathcal{O}\!\big(N_b(L D^2 + L T D + V D)\big)$ |
| Valutazione per simbolo noto | $\mathcal{O}(K m)$ | $\mathcal{O}(M K_{\mathrm{top}}\,\ell)$, **indipendente da $V$ e da $T$** | $\mathcal{O}(L D^2 + L T D + V D)$ |
| Distribuzione completa su $V$ | $\mathcal{O}(K m)$ | $\mathcal{O}(M K_{\mathrm{top}}\,V\,\ell)$ in un solo prodotto | $\mathcal{O}(L D^2 + L T D + V D)$ |
| Stato per posizione lungo $T$ | $\mathcal{O}(K m)$ | $\mathcal{O}(M d_x)$ **costante in $T$**, più la tabella episodica del documento | $\mathcal{O}(L T D)$, lineare in $T$ |

Nella tabella $L$ e $D$ indicano numero di strati e larghezza di un modello ad attenzione. La memoria del modello multi-vista è dominata dalle tabelle delle viste locali, la cui capacità è proporzionale al budget dichiarato, e dai momenti $\ell$-dimensionali dei concetti; non contiene istogrammi di dimensione $V$ per concetto.

---

### 6 · Caratterizzazione sperimentale

#### 6.1 · Apprendimento tabulare continuo, graduale e generativo sequenziale

Accuratezza fuori campione (media su partizioni indipendenti 80/20) sui benchmark relazionali classici in tre regimi della stessa algebra: aggiornamento esatto $\rho = 1$, aggiornamento graduale $\rho = 0{,}5$ e codifica sequenziale letta dal modello generativo con pesatura bilanciata del bersaglio ($w_y = m - 1$).

| Dataset | Osservazioni / attributi | Multi-split ($\rho = 1$) | Continuo esatto ($\rho = 1$) | Continuo graduale ($\rho = 0{,}5$) | Generativo sequenziale |
|---|---:|---:|---:|---:|---:|
| **Gioco sintetico** (interazione XOR + rumore) | 300 / 5 | — | **100,0%** | **100,0%** | **100,0%** |
| **Iris** | 150 / 4 | **98,0%** | **98,9%** | **98,9%** | **94,4%** |
| **Wine** | 178 / 13 | **97,8%** | **96,3%** | **96,3%** | **95,4%** |
| **Vote** (categoriali con omissioni) | 435 / 16 | **96,1%** | **96,6%** | **96,9%** | **96,9%** |
| **Breast Cancer** | 569 / 30 | **94,7%** | **95,6%** | **95,9%** | **96,2%** |
| **Sonar** (60 bande spettrali continue) | 208 / 60 | **90,5%** | **90,5%** | **90,5%** | **59,5%** |
| **Vehicle** (18 descrittori geometrici) | 846 / 18 | **79,6%** | **79,6%** | **77,8%** | **67,1%** |

I risultati confermano le proprietà della teoria: nel dominio tabulare i regimi $\rho = 1$ e $\rho = 0{,}5$ convergono allo stesso equilibrio; su tabelle categoriali, miste o con esempi sufficienti per attributo la lettura sequenziale eguaglia o supera il modello tabulare diretto, risolvendo interazioni non lineari pure; con decine di variabili continue e poche centinaia di righe la densità gaussiana diretta sfrutta la metrica reale meglio della quantizzazione simbolica, in accordo con la sezione 6.5 della parte matematica.

#### 6.2 · Memoria episodica a lunga distanza

Su documenti sintetici di 150 simboli in cui un'entità casuale fra venti viene introdotta dopo un cue raro all'inizio e richiamata dallo stesso cue a oltre 125 simboli di distanza, mentre il resto del documento è generato da un argomento globale e da coppie locali ordinate, il Meta-Modello assegna alla vista episodica un'affidabilità di circa un terzo della massa totale e predice l'entità corretta come simbolo più probabile. La distribuzione episodica esatta assegna all'entità probabilità $0{,}5$, contro $0{,}08$ della ricostruzione semantica di rango $\ell = 20$ della stessa memoria: è la verifica empirica della distinzione fra riassunto temporale e ricordo episodico della sezione 3.3.

#### 6.3 · Modello linguistico su WikiText-2 ($V = 32.000$)

Su WikiText-2 tokenizzato con vocabolario a coppie di byte di $V = 32.000$ simboli, con bersaglio costituito **esclusivamente** dalle ultime $\ell$ colonne semantiche in $L^2(\pi)$:

| Configurazione | NLL fuori campione (nat/simbolo) | Perplessità | Note |
|---|---:|---:|---|
| Uniforme a priori ($\log V$) | 10,3735 | 32.000 | prima della lettura |
| Decodifica per vicinanza euclidea senza misura $\pi$ | 18,8308 | $> 10^8$ | collasso sulla media |
| Unigramma empirico | 7,3661 | 1.581 | nessun contesto |
| Sola vista locale $h=1$ | 6,3866 | 594 | solo l'ultimo simbolo |
| Sola vista intermedia o globale | 6,9509 | 1.044 | argomento senza sintassi |
| **Meta-Modello multi-vista, primo passo (200.000 simboli)** | **5,7452** | **313** | tutte le viste con peso positivo, inclusa la vista episodica esatta |

La tabella seguente riporta la curva di apprendimento misurata con il protocollo della sezione 3, su passi da 200.000 simboli suddivisi in tre sotto-blocchi e valutati sullo stesso insieme di verifica fisso:

| Passo | Simboli letti | Sotto-blocchi (NLL intermedia) | NLL di verifica | Perplessità |
|---:|---:|---|---:|---:|
| 0 | 0 | — | 10,3735 | 32.000 |
| 1 | 200.000 | 5,8513 → 5,7851 | **5,7452** | **312,7** |
| 2 | 400.000 | 5,7081 → 5,6867 | **5,6693** | **289,8** |
| 3 | 600.000 | 5,6578 → 5,6461 | **5,6347** | **280,0** |

La perdita decresce strettamente a ogni sotto-blocco e a ogni passo, senza oscillazioni né risalite.

Il link lineare in $L^2(\pi)$ è stato confrontato con alternative non lineari (link esponenziale di von Mises-Fisher e sviluppi polinomiali di grado elevato): le prime peggiorano la perdita di $0{,}07$–$0{,}15$ nat, le seconde la migliorano di meno di $0{,}01$ nat a costo computazionale molto maggiore, e sono state quindi scartate.
