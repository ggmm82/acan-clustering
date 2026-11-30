# ACAN 12 · Modello Algebrico Unificato a Concetti per Dati Tabulari e Linguaggio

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

#### 3.2 · Codifica contestuale multi-scala come riga tabulare e gerarchia residua

Nel dominio linguistico, l'architettura unificata (`acan/lm/unified_concept_lm.py`) elimina sia l'attenzione QKV classica parallela sia la dipendenza unigramma dello strato iniziale: ogni posizione $t$ di un documento $(w_0 = \langle\mathrm{eos}\rangle, w_1, \dots, w_T)$ viene codificata in tempo lineare $\mathcal{O}(T \cdot D_x)$ come una **riga tabulare continua multi-scala** $x_t \in \mathbb{R}^{D_x}$:

1. **Colonne sintattiche a lag esatto ($W$ ritardi, predefinito $W = 3$):** concatenazione degli embedding distribuzionali degli ultimi $W$ simboli $[e_{w_t};\, e_{w_{t-1}};\, \dots;\, e_{w_{t-W+1}}]$ (con $e_{w_j} = 0$ per $j < 0$). Già dal livello $\ell = 0$ i concetti distinguono l'ordine sintattico esatto dei token recenti pur generalizzando in spazio continuo.
2. **Colonne ricorrenti multi-scala (EMA causali):** $M$ tracce esponenziali parallele con costanti di decadimento $\Lambda = (0{,}5,\; 0{,}85,\; 0{,}98)$:
   $$s_t^{(m)} = \lambda_m\,s_{t-1}^{(m)} + (1 - \lambda_m)\,e_{w_t}, \qquad s_{-1}^{(m)} = 0$$
   che catturano rispettivamente sintagma, frase e argomento del documento con stato costante nella lunghezza $T$.
3. **Standardizzazione alla radice e residualizzazione gerarchica:** la riga concatenata $x_t^{(0)} = (x_t - \mu_0) / \sigma_0$ entra nel livello $\ell = 0$. Ogni livello successivo $\ell \ge 1$ riceve esattamente lo **scarto standardizzato** non spiegato dal livello superiore, identico al dominio tabulare:
   $$x_t^{(\ell)} = \frac{x_t^{(\ell-1)} - \bar{\mu}_t^{(\ell-1)}}{\bar{\sigma}_t^{(\ell-1)}}, \qquad \bar{\mu}_t^{(\ell-1)} = \sum_{k} T_{tk}^{(\ell-1)}\,\mu_k^{(x)}, \qquad \bar{\sigma}_t^{(\ell-1)} = \sqrt{\sum_{k} T_{tk}^{(\ell-1)}\,v_k^{(x)} + \varepsilon}$$
4. **Statistiche sufficienti congiunte contesto + bersaglio:** ogni concetto $k$ del livello $\ell$ conserva statistiche additive sia sul contesto $x_t^{(\ell)}$ sia sul token successivo $w_{t+1}$ (embedding continuo $y_t = e_{w_{t+1}}$, conteggi sui gruppi lessicali $N_{k,g}$ e conteggi esatti per simbolo $N_{k,v}$ sui **tipi che portano il testo** — i più frequenti, fino a 4.096 colonne; i tipi rari si leggono attraverso il loro gruppo, così un vocabolario da 32.000 non perde la lettura per token e continua a crescere):
   $$\Sigma_k^{(\ell)} = \Big(C_k,\; U_k^{(x)},\; Q_k^{(x)},\; U_k^{(y)},\; Q_k^{(y)},\; N_{k,g},\; N_{k,v}\Big)$$
   In addestramento la responsabilità a posteriori $T_{tk}^{\mathrm{train}}$ è **pesata sul bersaglio** ($w_y > 0$, come in `ConceptModel`), separando contesti simili che predicono simboli diversi; in inferenza il simbolo futuro è incognito ($\bar{\Omega}$) e viene marginalizzato analiticamente, instradando solo su $x_t^{(\ell)}$.

#### 3.3 · Memoria episodica del documento con indirizzo sentinella

Accanto alla memoria astratta compressa nelle statistiche sufficienti $(M_{t,h,c}, S_{t,h,c})$ e ai concetti gaussiani per ciascun simbolo da predire, una memoria episodica leggera ($D_{\mathrm{mem}} \le D$) preserva l'ancoraggio esatto alle entità, ai numeri e ai termini specifici comparsi nella domanda o nel documento corrente. Ad ogni posizione $\tau \ge 1$ lo stato finale $h_\tau \in \mathbb{R}^D$ deposita un indirizzo chiave $k_\tau = \frac{1}{\sqrt{D_{\mathrm{mem}}}}\,W_{\mathrm{key}}\,h_\tau \in \mathbb{R}^{D_{\mathrm{mem}}}$ associato al simbolo effettivamente seguito $y_\tau = w_{\tau+1}$. Alla posizione $t > 1$, l'interrogazione $q_t^{\mathrm{mem}} = W_{\mathrm{query}}\,h_t$ confronta le affinità $a_{t,\tau} = \langle q_t^{\mathrm{mem}},\, k_\tau\rangle$ ($\tau < t$) con un **indirizzo sentinella** $a_{t,0} = \langle w_{\mathrm{sent}},\, h_t\rangle + b_{\mathrm{sent}}$ (*«predici tramite i concetti generali e lessicali senza copia puntuale»*):
$$\alpha_{t,0} = \frac{\exp(a_{t,0})}{\exp(a_{t,0}) + \sum_{\tau'=1}^{t-1} \exp(a_{t,\tau'})}, \qquad \alpha_{t,\tau} = \frac{\exp(a_{t,\tau})}{\exp(a_{t,0}) + \sum_{\tau'=1}^{t-1} \exp(a_{t,\tau'})} \quad (\tau = 1, \dots, t-1)$$
producendo la mistura convessa $p(w_{t+1} = v \mid h_{1:t}) = \alpha_{t,0}\,p_{\mathrm{concetti}}(v \mid h_t) + \sum_{\tau=1}^{t-1} \alpha_{t,\tau}\,\mathbb{I}[y_\tau = v]$.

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
- **Regime incrementale unificato ($0 < \rho_t \le 1$, modello linguistico unificato):** sul primo pezzo del corpus `UnifiedConceptLM` esegue aggiornamenti EM naturali esatti ($\rho = 1$) sulle statistiche congiunte contesto+bersaglio $\Sigma_k^{(\ell)}$; sui pezzi successivi della coda applica il passo online di Robbins-Monro $\rho_t = \min(0{,}35,\, \max(0{,}05,\, |B_t| / N_{\mathrm{visti}}))$ esclusivamente tramite `natural_em_step`, eliminando il conflitto tra gradiente euclideo (AdamW) ed EM non supervisionato che nella versione 11 causava il collasso coseno dei concetti. La calibrazione dei parametri di lisciamento gerarchico $\kappa_\ell \in \texttt{KAPPA\_GRID}$ avviene analiticamente sulla validazione tramite `categorical_reading`.

---

### 5 · Morfogenesi strutturale guidata dai dati: agglomerazione e raffinamento concettuale

ACAN 12 non richiede di fissare arbitrariamente il numero di concetti: in entrambi i domini la gerarchia concettuale emerge dai dati tramite operatori che rispettano la geometria della verosimiglianza.

1. **Riduzione gerarchica e convalida analitica leave-one-out (dominio tabulare):**
   - A partire da una sovra-partizione fine, ad ogni scala vengono fusi i concetti affini sommando direttamente le loro statistiche sufficienti ($\Sigma_{a \cup b} = \Sigma_a + \Sigma_b$) e rifinendo la partizione con $\rho = 1$.
   - Per scegliere la scala ottima senza addestramenti ripetuti, la verosimiglianza fuori campione della riga $r$ si valuta in tempo costante $\mathcal{O}(1)$ **sottraendo algebricamente** il contributo della riga stessa dalle statistiche sufficienti accumulate:
     $$\Sigma_k^{(-r)} = \Sigma_k - w_r\,T_{rk}\,\sigma(x_r)$$
     selezionando il livello che massimizza la densità predittiva incrociata.

2. **Morfogenesi selettiva locale (split per errore predittivo, merge di ridondanza e profondità residua):**
   - Al posto del raddoppio cieco dell'intero strato ($K \to 2K$) e delle soglie rigide di utilizzo al $90\%$, ogni concetto $k$ traccia la propria massa $C_k$ e la propria NLL predittiva media $\mathcal{L}_k$ su validazione.
   - **Split selettivo mirato:** vengono candidati solo i concetti con maggiore massa d'errore riducibile $C_k \cdot \mathcal{L}_k$. Ciascun concetto selezionato si divide in due figli lungo l'**asse principale di varianza del bersaglio** $e_{w_{t+1}}$ (autovettore dominante della covarianza pesata del target), seguito da affinamento locale con Natural-EM supervisionato. Lo split è accettato solo se la log-verosimiglianza appaiata fuori campione migliora di oltre un errore standard ($\bar{\Delta} > s_\Delta / \sqrt{M - 1}$).
   - **Merge per ridondanza (anti-collasso):** i concetti inattivi ($C_k / \sum_j C_j < 10^{-4}$) o le coppie con alta similarità coseno nel contesto ($\cos \ge 0{,}92$) e bassa divergenza di Jensen-Shannon sulle distribuzioni target ($\mathrm{JS} \le 0{,}05$) vengono fusi sommando esattamente le rispettive statistiche sufficienti ($\Sigma_a + \Sigma_b$), prevenendo il collasso dei prototipi.
   - **Crescita di profondità sui residui:** quando gli split selettivi sul livello corrente non producono ulteriore guadagno significativo, viene inizializzato un nuovo livello $\ell + 1$ sui residui standardizzati $x_t^{(\ell+1)}$, trattenuto solo se la lettura gerarchica calibrata migliora la NLL fuori campione di oltre un errore standard.
   - **Nessun tetto richiesto:** né il numero di concetti per strato né il numero di strati si fissano in anticipo: le due gare si fermano da sole quando non vincono più sul testo mai letto, quindi una coda lunga continua a raffinare la struttura per tutto il testo che legge. I due massimi che la coda può chiedere (`concept_max_concepts`, `concept_max_layers`) valgono zero — nessun tetto — e servono soltanto a fermarsi prima per la capacità della macchina: un tetto esplicito non scende mai sotto la struttura già appresa e sopravvive a un salvataggio e a una ripresa, così un progetto vecchio con i suoi massimi continua a rispettarli.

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

In generazione testuale, il cursore incrementale `UnifiedCursor` mantiene esclusivamente gli ultimi $W - 1$ embedding di ritardo, i $M$ vettori EMA $s_t^{(m)} \in \mathbb{R}^{d_e}$ e gli indirizzi normalizzati $(k_\tau, y_\tau)$ della memoria episodica sentinella del documento corrente — con identità numerica esatta rispetto alla valutazione a blocchi. Ad ogni passo $t$, la distribuzione predittiva concatena tutti i livelli gerarchici tramite `categorical_reading` (dalla distribuzione unigramma fino al livello più profondo, fattorizzata in gruppi lessicali + lettura metrica intra-gruppo per $V > 4.096$) e la fonde con la memoria episodica tramite l'indirizzo sentinella. I token autogenerati aggiornano lo stato multi-scala ma non entrano nella memoria episodica (`remember=False`), evitando loop auto-rinforzanti.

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
3. **Mescolamento deterministico per fasci documentali a taglia limitata:** nei corpus composti dalla concatenazione sequenziale di fonti eterogenee (ad esempio dialoghi, voci enciclopediche, codice e comandi di sistema), la lettura lineare causerebbe forti derive cicliche di dominio tra un passo e l'altro. Il flusso di addestramento viene perciò suddiviso ai confini di $\langle\mathrm{eos}\rangle$ in fasci documentali compresi fra $4.096$ e $16.384$ simboli (imponendo il taglio massimo di $16.384$ simboli anche all'interno di lunghe sequenze prive di delimitatori), permutati una sola volta tramite seme pseudocasuale fisso. In tal modo ogni singolo passo e ogni finestra di gara osservano la medesima miscela bilanciata di domini della validazione, pur conservando conteggi esatti e ripresa deterministica da qualunque passo salvato.

---

### 2 · Pipeline algoritmica per dati tabulari

L'addestramento di un modello concettuale tabulare procede attraverso quattro fasi interamente vettorizzate:

1. **Inizializzazione e scansione a blocchi:** i dati numerici e le codifiche binarie delle categorie vengono letti a blocchi di righe di dimensione prefissata. Le somme di massa, primo momento, secondo momento e frequenze categoriali vengono accumulate con complessità lineare nel numero di righe $n$ e di attributi $m$.
2. **Iterazione a punto fisso ($\rho = 1$):** ad ogni passo le responsabilità a posteriori $T \in \mathbb{R}^{n \times K}$ vengono valutate tramite l'espansione quadratica matriciale stabilizzata in log-spazio; la moltiplicazione matriciale $T^\top X$ e $T^\top (X \odot X)$ produce direttamente le nuove statistiche sufficienti $\widehat{S}_k$, da cui si aggiornano in forma chiusa masse, centri, varianze regolarizzate e probabilità categoriali fino a convergenza della log-verosimiglianza.
3. **Selezione gerarchica multi-scala:** partendo da una griglia fine di concetti, coppie di concetti affini vengono progressivamente unite sommando i rispettivi accumulatori sufficienti; a ciascuna scala la verosimiglianza incrociata leave-one-out viene calcolata algebricamente per sottrazione diretta dalle somme, individuando la risoluzione ottimale senza ricalcolare l'addestramento per singola riga.
4. **Calibrazione ed esportazione autonoma:** sulle attività di classificazione le soglie di decisione vengono calibrate sulla distribuzione predittiva fuori campione; l'intero grafo multi-scala di concetti (centri, varianze, tabelle categoriali e relazioni padre-figlio) viene serializzato in un documento autosufficiente pronto per l'inferenza istantanea.

---

### 3 · Addestramento su un testo

La coda generativa (`acan/lm/concept_trainer.py`, `acan/lm/unified_concept_lm.py`) opera interamente in **NumPy puro** su CPU, senza dipendenza da PyTorch né differenziazione automatica:

1. **Partizione tripartita rigorosa del corpus:** prima dell'avvio il corpus viene separato in flusso di addestramento (a pezzi), insieme di decisione strutturale (per la morfogenesi selettiva e la calibrazione dei $\kappa_\ell$) e insieme di misura indipendente (per certificare NLL e perplessità fuori campione).
2. **Spazio lessicale e codifica multi-scala:** sul primo pezzo vengono ricavati gli embedding distribuzionali PPMI-SVD con base identitaria e i gruppi lessicali tramite Fisher-EM (`build_token_space`), insieme a media e deviazione radice delle colonne multi-scala (`ContextEncoder`). La tabella esatta dei token viene assegnata ai tipi più frequenti del testo (`_choose_hot`); un progetto salvato da una versione che la perdeva sopra 4.096 tipi se la vede ricostruire al caricamento (`_restore_table`), vuota, e i pezzi successivi la riempiono. I checkpoint scritti da questa versione non sono leggibili da quella precedente (la tabella ha meno colonne del vocabolario): frontend e worker si aggiornano insieme.
3. **Apprendimento incrementale e morfogenesi selettiva:** ogni pezzo aggiorna le statistiche sufficienti congiunte contesto+target tramite `natural_em_step` (passo esatto $\rho = 1$ sul primo pezzo, passo Robbins-Monro sui pezzi successivi), esegue il merge dei concetti ridondanti, tenta split mirati sui concetti ad alto $C_k \mathcal{L}_k$ ed eventuale aggiunta di un livello residuo (regola appaiata 1-SE), quindi calibra i $\kappa_\ell$ e la sentinella della memoria episodica. Se la coda chiede una gerarchia iniziale (`concept_start_layers`), è il primo pezzo ad aprirla, uno strato alla volta sul residuo di quello sotto, e la tiene finché il testo mai visto non legge peggio di più di un errore standard accoppiato. La curva dell'errore che il passo disegna è la stessa della validazione — nats per token, sentinella compresa, su testo non contato — così le due si leggono su un solo asse.
4. **Salvataggio atomico, grafo e tracciabilità:** i checkpoint salvano direttamente gli array `unified_lm.*` in `safetensors` (mantenendo la leggibilità in sola lettura dei checkpoint legacy `net_text` tramite `concept_lm.from_checkpoint_arrays`), accompagnati dal grafo multi-padre (`graph()`) e dalla spiegazione token per token (`explain()`). Quando la rete ha un solo strato il grafo ha comunque archi: un arco `segue` unisce i concetti che nel testo si seguono, con peso $P(k' \mid k)$ — un livello solo disegnava punti isolati, non un grafo.

---

### 4 · Inferenza

In generazione e tramite API OpenAI-compatibile (`acan/lm/openai_api.py`), `UnifiedCursor` opera in NumPy puro con stato costante per i livelli concettuali ($W - 1$ vettori di lag + $M$ stati EMA) più gli indirizzi della memoria episodica del documento corrente. La pre-lettura del prompt e la generazione token per token producono probabilità numericamente identiche alla valutazione bulk `targets()`, e il pacchetto esportato (`concepts.safetensors` + `scrivi.py`) funziona senza PyTorch.

Due regole tengono la risposta attaccata alla domanda. Un token di arresto non può aprire la risposta: un modello che non ha ancora imparato a iniziare il turno propone `<|im_start|>` come primo token, e fermarsi lì restituiva una risposta vuota; quel token è escluso dalla prima estrazione, mentre dalla seconda chiude la risposta come prima. E un prompt che termina con `<|im_end|>` non è un prompt vuoto: il cursore legge la domanda che quel token chiude, invece di saltare al testo che la segue.

---

### 5 · Complessità computazionale e di memoria

Indicando con $n$ il numero di righe e $m$ il numero di colonne di una tabella, e per il modello sequenziale con $T$ la lunghezza del documento, $D$ la dimensione compatta delle coordinate ($32 \le D \le 64$), $L$ il numero di livelli concettuali, $H$ il numero di teste di attenzione ($d$ coordinate per testa), $K$ i concetti per testa ($F \le 32$ famiglie della memoria), $W_{\mathrm{vista}}$ la finestra prospettica locale, $V$ la cardinalità del vocabolario ($S \approx \lceil\sqrt{V}\rceil$) e $N_b$ il numero di simboli in un mini-lotto:

| Operazione | Dominio tabulare ($n$ righe, $m$ attributi) | Dominio generativo a concetti ACAN 12 (zero $K^2$) | Attenzione densa quadratica standard |
|---|---|---|---|
| Apprendimento per epoca / lotto | $\mathcal{O}(n K m)$ (somme sufficienti esatte, $\rho = 1$) | $\mathcal{O}\!\big(N_b(L D^2 + L W_{\mathrm{vista}} D + L H K\,d + S D) + G_{\mathrm{attivi}} S D\big)$ | $\mathcal{O}\!\big(N_b(L D_{\mathrm{llm}}^2 + L T D_{\mathrm{llm}} + V D_{\mathrm{llm}})\big)$ |
| Selezione della struttura | Convalida leave-one-out analitica in $\mathcal{O}(n K m)$ | Candidati quasi-isometrici sull'intero pezzo nuovo (regola 1-SE) | Ricerca esterna con riaddestramenti completi |
| Inferenza per nuovo simbolo / riga | $\mathcal{O}(K m)$ | $\mathcal{O}(L D^2 + L W_{\mathrm{vista}} D + L H K\,d + 2\sqrt{V}\,D + T D_{\mathrm{mem}})$ | $\mathcal{O}(L D_{\mathrm{llm}}^2 + L T D_{\mathrm{llm}} + V D_{\mathrm{llm}})$ |
| Stato dei livelli concettuali in inferenza | $\mathcal{O}(K m)$ (indipendente da $n$) | $\mathcal{O}(L H F d + L W_{\mathrm{vista}} D)$ (**costante in $T$ e in $K$**) | $\mathcal{O}(L T D_{\mathrm{llm}})$ (crescente linearmente con $T$ su tutti gli $L$ livelli) |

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

Risultati riproducibili in NumPy puro (`python3 scripts/benchmark_unified_lm.py`) senza attenzione QKV classica; la prosa del secondo banco è congelata in `scripts/corpus_italiano.txt` (questo stesso documento, nella versione precedente a questa sezione), così aggiornare i numeri qui non sposta il corpus che li misura:

| Benchmark | Unigram NLL (PPL) | Baseline / Init NLL (PPL) | Unified cresciuto NLL (PPL) | Struttura appresa | Utilizzo / Max cos medio |
|---|---:|---:|---:|---|---|
| **Multi-scala** (ordine + topic + entità, $V=24$) | 2,627 (13,8) | 1,621 (5,1) lag-1 · 1,682 (5,4) init | **0,850 (2,34)** | `[17]` | 92,4% / 0,680 |
| **Prosa italiana reale** (snapshot di `acan/MODEL.md`, split 85/15, $V=512$) | 4,742 (114,7) | 4,611 (100,6) init ($K=8$) | **2,974 (19,57)** | **`[8, 8]`** (2 livelli, 1 crescita) | L0: 92,0% (0,792) · L1: 79,5% (0,306) |

I valori sono identici, cifra per cifra, su ogni compilazione di NumPy/BLAS: gli assi dello spazio dei token nascono dalla Gram di PPMI in una base canonica (`canonical_eigenbasis`), così né il segno scelto da LAPACK né le rotazioni arbitrarie dentro un autospazio degenere possono cambiare le coordinate, la struttura di concetti o la NLL.

L'utilizzo effettivo resta alto (`92,0%` al primo livello) e la similarità coseno contenuta anche al secondo livello cresciuto (`79,5%`, cos medio `0,306`), eliminando il collasso osservato nel precedente modello generativo.

Le crescite che la coda prova sono due, le stesse della scheda *Addestramento lungo*: `concetti` (dividere in due un concetto) e `strato` (aggiungere un livello). La validazione le mette in gara su ogni pezzo di testo e tiene la variante che sbaglia meno sui brani mai letti; **non c'è alcun numero di concetti o di strati da fissare**, e su una coda lunga la crescita si ferma quando nessuna delle due gare vince più, non quando un contatore raggiunge una cifra scelta a mano. Restano due soli numeri, il massimo di strati e il massimo di concetti per livello, e valgono *zero* — nessun tetto — perché sono la capacità della macchina e non una scelta dell'algoritmo: un valore scritto lì chiede soltanto di fermarsi prima, non scende mai sotto la struttura già appresa e viene conservato da un salvataggio all'altro, così un progetto vecchio con i suoi massimi continua a rispettarli. I nomi di crescita di una versione precedente sono accettati e letti come questi due, così un progetto salvato non resta fermo.
