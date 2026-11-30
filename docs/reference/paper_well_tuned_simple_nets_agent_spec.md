# SPEC PER AGENTE AI — "Well-tuned Simple Nets Excel on Tabular Datasets"

> Estrazione completa del contenuto del paper (testo, tabelle, figure, appendice).
> Destinatario: agente AI che esegue il progetto. Formato: sezioni numerate, ID stabili (es. `H1`, `E1`, `R-T2`), tabelle e blocchi di config machine-readable.

## 0. Come usare questo documento

**Convenzioni di provenienza** (importante per non confondere fatti e supposizioni):

| Tag | Significato |
|---|---|
| `[PAPER]` | Informazione dichiarata esplicitamente nel paper (testo, tabelle, appendice). |
| `[FIG]` | Valore letto da una figura (approssimato a vista, non da testo). |
| `[AMBIGUO]` | Il paper è ambiguo/incoerente: va verificato nel codice ufficiale. |
| `[VERIFICATO]` | Controllato aritmeticamente sui numeri del paper (es. conteggio iperparametri, somma epoche). |

**Ordine di lettura consigliato**: §1 riassunto → §2 ipotesi/esperimenti → §3 formulazione → §4 spazio di ricerca → §5 setup → §6 baseline → §7 protocollo statistico → §8 risultati, limitazioni, lavoro futuro → §9 ambiguità → §10 appendice dati → §11 bibliografia.

**Risorse esterne citate dal paper**: codice ufficiale `https://github.com/releaunifreiburg/WellTunedSimpleNets` `[PAPER]`; framework base Auto-PyTorch (Zimmer et al., TPAMI 2021) `[PAPER]`; HPO: BOHB via HpBandSter `https://github.com/automl/HpBandSter` `[PAPER]`; dataset da OpenML via `openml-python` `[PAPER]`; NODE: `https://github.com/Qwicen/node` `[PAPER]`.

---

## 1. Riassunto del paper (TL;DR)

- **Titolo**: Well-tuned Simple Nets Excel on Tabular Datasets. **Autori**: A. Kadra, M. Lindauer, F. Hutter, J. Grabocka. **Venue**: NeurIPS 2021. arXiv:2106.11189v2.
- **Tesi**: un MLP semplice (nessuna architettura speciale), se regolarizzato con una *combinazione ("cocktail") dataset-specifica* di 13 tecniche di regolarizzazione moderne, scelta da HPO, batte (i) architetture neurali specializzate per tabulare (TabNet, NODE, AutoGluon-NN) e (ii) i GBDT (XGBoost, CatBoost, GBDT di auto-sklearn), con differenze statisticamente significative (Wilcoxon).
- **Cocktail**: 13 regolarizzatori, 19 iperparametri, ognuno con un booleano condizionale on/off; ottimizzati congiuntamente con BOHB (multi-fidelity BO) per ogni dataset.
- **Valutazione**: 40 dataset di classificazione (OpenML), split 60/20/20 singolo, metrica **balanced accuracy**, tuning di tutti i metodi con lo stesso budget (4 giorni, 20 core CPU, 128GB RAM).
- **Limitazioni dichiarate**: solo classificazione, solo dataset abbastanza bilanciati (minoranza/maggioranza > 0.05), un solo split, dataset tra 452 e 416 188 istanze.

---

## 2. Ipotesi ed esperimenti (mappa H → E → risultato)

| ID | Ipotesi `[PAPER]` | Esperimento | Esito dichiarato |
|---|---|---|---|
| **H0** (tesi generale) | La chiave per migliorare le NN su tabulare è l'applicazione *congiunta e simultanea* di molte tecniche di regolarizzazione moderne, con combinazione scelta per dataset. | Intero studio + ablazioni C.1–C.3 | Supportata |
| **H1** | I regularization cocktails battono le architetture DL SOTA per tabulare. | **E1**: MLP+C vs NODE, TabNet, AutoGluon-Tabular (stacking; HPO), MLP non regolarizzato, MLP+Dropout (tuned), MLP+SELU (stessa backbone). | Validata: CD diagram (Fig. 2a), MLP+C rank medio 2.2125 |
| **H2** | I cocktails battono i GBDT (SOTA de-facto). | **E2**: MLP+C vs GBDT di auto-sklearn (ASK-GBDT), XGBoost, CatBoost. | Validata: Fig. 2b, rank 2.075 vs XGB 2.7875 |
| **H3** | I cocktails sono efficienti in tempo e hanno forti risultati *anytime*. | **E3**: confronto MLP+C vs XGBoost lungo il tempo di HPO (0.25h → 96h). | Validata: significativo (p<0.05) già a 0.5h (Tab. 3, Fig. 4) |
| Ablazione A1 (App. C.1) | Il cocktail è migliore di un singolo regolarizzatore alla volta. | MLP + 1 regolarizzatore (tuned) vs cocktail, 13+PN, test di Wilcoxon a coppie (Fig. 5, Tab. 11). | Cocktail significativamente migliore di tutti (p ≤ 0.001) |
| Ablazione A2 (App. C.2) | Servono cocktails *dataset-specifici* (nessun regolarizzatore sempre scelto). | Frequenze di attivazione (Fig. 6) + confronto con Top-5 Most Frequent / Top-5 Highest-Rank (Tab. 10). | Cocktail > entrambe le varianti Top-5 |
| Ablazione A3 (App. C.3) | Il learning rate fisso non limita il cocktail. | LR come iperparametro aggiuntivo per-dataset (Tab. 12). | 21 vittorie, 1 pareggio, 18 sconfitte per LR dinamico; p=0.7 (non significativo) |

---

## 3. Formulazione formale `[PAPER]`

**Notazione**: train `X^(Train), y^(Train)`; test `X^(Test), y^(Test)`; rete `f(X; θ)`; loss differenziabile `L`; regolarizzatore `Ω(·; λ)` con iperparametri `λ ∈ Λ`.

**Eq. (1) — HPO per un solo regolarizzatore**
```
λ* ∈ argmin_{λ∈Λ}  L( y^(Val), f(X^(Val); θ*_λ) )
s.t. θ*_λ ∈ argmin_θ  L( y^(Train), f(X^(Train); Ω(θ; λ)) )
```
Dopo aver trovato `λ*`: **refit** di θ su `Train ∪ Val` con la configurazione migliore.

**Eq. (2) — Cocktail di K regolarizzatori**
```
λ* ∈ argmin_{λ := (λ^(1),...,λ^(K)) ∈ (Λ^(1),...,Λ^(K))}  L( y^(Val), f(X^(Val); θ*_λ) )
s.t. θ*_λ ∈ argmin_θ  L( y^(Train), f(X^(Train); { Ω^(k)(θ, λ^(k)) }_{k=1..K} ) )
```
- Per ogni regolarizzatore `k`, `λ^(k)` include un **iperparametro condizionale booleano** (applica / salta). Il miglior cocktail può essere un sottoinsieme.
- `K = 13`. Spazio totale: **19 iperparametri** `[PAPER]`.

**Pseudocodice dell'intera pipeline** `[PAPER: struttura; dettagli implementativi nel codice ufficiale]`
```
for dataset in 40 datasets:
    split = 60% train / 20% val / 20% test   # un solo split, seed=11
    standardize features con statistiche calcolate sul TRAIN
    BOHB(search_space=COCKTAIL, budget=min(4 giorni, 40*D config), D=19 -> 760 config, 10 worker x 2 core x 12GB):
        per ogni config λ: costruisci MLP fisso + regolarizzatori attivi; addestra 105 epoche
                           (AdamW lr=1e-3, cosine annealing con restart: T0=15, mult=2);
                           obiettivo = loss/accuracy di validazione
    λ* = config con miglior validazione
    refit MLP(λ*) su train ∪ val (105 epoche)
    report: balanced accuracy su TEST
```

---

## 4. Spazio di ricerca del cocktail

### 4.1 I 13 regolarizzatori (Tabella 1 del paper) `[PAPER]`

| Gruppo | Regolarizzatore (sigla) | Iperparametro | Tipo | Range | Condizionalità |
|---|---|---|---|---|---|
| Implicit | Batch Normalization (BN) | `BN-active` | Bool | {True, False} | — |
| Implicit | Stochastic Weight Averaging (SWA) | `SWA-active` | Bool | {True, False} | — |
| Implicit | Lookahead optimizer (LA) | `LA-active` | Bool | {True, False} | — |
| Implicit | LA | `LA step size` | Continuo | [0.5, 0.8] | LA-active |
| Implicit | LA | `LA num. steps` | Intero | [5, 10] | LA-active |
| Weight decay | Weight Decay (WD, decoupled via AdamW) | `WD-active` | Bool | {True, False} | — |
| Weight decay | WD | `Decay factor` | Continuo | [1e-5, 0.1] | WD-active |
| Ensemble | Dropout (DO) | `DO-active` | Bool | {True, False} | — |
| Ensemble | DO | `Dropout shape` | Nominale | {funnel, long funnel, diamond, hexagon, brick, triangle, stairs} | DO-active |
| Ensemble | DO | `Drop rate` | Continuo | [0.0, 0.8] | DO-active |
| Ensemble | Snapshot Ensembles (SE) | `SE-active` | Bool | {True, False} | — |
| Structural | Skip Connections (SC) | `SC-active` | Bool | {True, False} | — |
| Structural | SC | `MB choice` (multi-branch) | Nominale | {SS, SD, Standard} | SC-active |
| Structural | ShakeDrop (SD) | `Max. probability` | Continuo | [0.0, 1.0] | SC-active ∧ MB choice = SD |
| Structural | Shake-Shake (SS) | — (nessun iperparametro) | — | — | SC-active ∧ MB choice = SS |
| Data augmentation | (selettore) | `Augment` | Nominale | {MU, CM, CO, AT, None} | — |
| Data augmentation | Mix-Up (MU) | `Mixing magnitude` | Continuo | [0.0, 1.0] | Augment = MU |
| Data augmentation | Cut-Mix (CM) | `Probability` | Continuo | [0.0, 1.0] | Augment = CM |
| Data augmentation | Cut-Out (CO) | `Probability` | Continuo | [0.0, 1.0] | Augment = CO |
| Data augmentation | CO | `Patch ratio` | Continuo | [0.0, 1.0] | Augment = CO |
| Data augmentation | FGSM Adversarial Training (AT) | — (nessun iperparametro) | — | — | Augment = AT |

Conteggio iperparametri: BN-active, SWA-active, LA-active, LA step size, LA num steps, WD-active, Decay factor, DO-active, Dropout shape, Drop rate, SE-active, SC-active, MB choice, SD max prob, Augment, MU magnitude, CM prob, CO prob, CO patch ratio = **19** `[VERIFICATO]`.

> Nota `[AMBIGUO]`: nell'estrazione testuale la lista delle forme di dropout è corrotta; la lista sopra (funnel, long funnel, diamond, hexagon, brick, triangle, stairs) è la ricostruzione leggibile dal paper. Verificare nel codice (Auto-PyTorch: `shape` delle reti con dropout).

### 4.2 Vincoli di compatibilità `[PAPER]`
1. **Shake-Shake e Shake-Drop non sono mai attivi insieme** (SD è costruito su SS) — implementato dal selettore `MB choice`.
2. **Una sola tecnica di data augmentation attiva alla volta** tra Mix-Up, Cut-Mix, Cut-Out, FGSM (limitazione tecnica di Auto-PyTorch) — implementato dal selettore `Augment`.

### 4.3 Panoramica dei metodi di regolarizzazione (Sez. 3 del paper) `[PAPER]`
- **Weight decay**: L1 (Tibshirani 1996), L2 (Tikhonov 1943), Elastic Net (Zou & Hastie 2005); AdamW (Loshchilov & Hutter 2019) corregge la pratica di aggiungere il termine di decay prima dei passi adattivi basati su momentum (es. Adam), disaccoppiando la regolarizzazione dalla loss e applicandola dopo il calcolo del learning rate.
- **Data augmentation**: Cut-Out (maschera un sottoinsieme di feature in input); Mix-Up (nuove istanze come combinazione lineare di coppie); Cut-Mix (sovrapposizione di coppie con maschere mutuamente esclusive); Aug-Mix (catene di operazioni di augmentation); Auto-Augment (policy via RL) e Fast AutoAugment; RandAugment e TrivialAugment (alternative semplici ed economiche); attacchi avversari (FGSM) per generare esempi con perturbazioni minime usati per training robusto (Madry et al.).
- **Ensemble**: ensemble come riduzione di varianza/regolarizzatori; Dropout (ensemble con pesi condivisi), Variational Dropout, Mix-Out (fusione statistica dei parametri di due modelli base); Snapshot Ensembles (modelli da punti di convergenza intermedi di SGD con restart); deep ensembles (seed diversi), hyperdeep ensembles (iperparametri diversi), neural ensemble search (architetture diverse).
- **Strutturali e linearizzazione**: ResNet (skip connection), Inception (aggregazione di filtri di dimensioni diverse), DenseNet-style (embedding da strati meno non lineari), Shake-Shake (rami paralleli aggregati con combinazioni affini), Shake-Drop (estensione di Shake-Shake a più architetture CNN).
- **Implicita**: Early Stopping (Yao et al. 2007); Batch Normalization (riduce l'internal covariate shift); SELU (attivazioni auto-normalizzanti, alternativa a BN); scheduling del learning rate; Stochastic Weight Averaging (media dei pesi lungo i minimi locali incontrati); Lookahead (aggiornamenti nella direzione di alcuni passi "in avanti").

### 4.4 Lavori correlati sul DL per tabulare (Sez. 2 del paper) `[PAPER]`
TabNet (attenzione sequenziale per selezione di feature); NODE (decisioni gerarchiche/ensemble di alberi oblivious differenziabili); Self-Normalizing Networks (attivazioni che convergono a media 0 e varianza 1); Regularization Learning Networks (forza di regolarizzazione per ogni peso, posta come tuning su larga scala); NET-DNF (bias induttivo con formule booleane in forma normale disgiuntiva); AutoGluon-Tabular (non è DL "puro": ensemble/stacking di NN con altri metodi ML). Alcuni lavori sostengono di battere i GBDT (TabNet, NODE), altri (RLN, NET-DNF) dichiarano esplicitamente che le NN non li battono. Il paper non propone una nuova architettura ma un paradigma per apprendere una combinazione di regolarizzatori.

---

## 5. Setup sperimentale

### 5.1 Dataset `[PAPER]`
- **40 dataset di classificazione** da OpenML; **31** dall'OpenML AutoML Benchmark (Gijsbers et al. 2019) + **9** da UCI/Kaggle con ~100K+ istanze. Gli altri 8 del benchmark AutoML sono stati esclusi perché troppo grandi per il cluster.
- Istanze: da **452 a 416 188**; feature: da **4 a 2 001**; mix di feature numeriche/categoriche.
- Recupero via `openml-python` con i **task id** della Tabella 9 (§10.1).
- **Split**: 60% train / 20% val / 20% test, **un solo split** (seed 11). Test mai usato per HPO.
- **Preprocessing**: standardizzazione (media 0, var 1) con statistiche calcolate sul **train**; imputazione mediana (Tab. 4); categoriche con one-hot (embedding = "One-Hot encoding", Tab. 4); nessun preprocessor aggiuntivo.
- Dataset "abbastanza bilanciati": rapporto minoranza/maggioranza > 0.05 `[PAPER, Limitazioni]` — ma nota `[AMBIGUO]`: in Tab. 9 compaiono dataset con rapporto molto inferiore (es. shuttle 0.02% minoranza, helena 0.17%, ccfraud 0.17%, aloi 0.10%, dionis 0.21%); la dichiarazione va verificata/interpretata (potrebbe riferirsi alla distribuzione totale/ad altro criterio).

### 5.2 Metrica e loss `[PAPER]`
- **Balanced accuracy** (Brodersen et al. 2010) come metrica di valutazione (media della recall per classe).
- **Weighted categorical cross-entropy** come loss (per dataset sbilanciati).

### 5.3 Architettura fissa e ottimizzazione fissa (Tabella 4) `[PAPER]`
Tutti gli iperparametri di architettura/training sono **fissi** per isolare l'effetto della regolarizzazione. Sono stati tarati per massimizzare la prestazione di una rete *non regolarizzata* sulla collezione di dataset (grid search sul LR).

```yaml
architecture:
  type: Shaped-Resnet          # MLP con Auto-PyTorch ShapedResNet (i blocchi residui si attivano solo con SC-active)
  resnet_shape: brick
  number_of_groups: 2
  blocks_in_group: 2
  units_per_layer: 512
  activation: ReLU
  bias_init: yes
  embeddings: one-hot
  preprocessor: none
  # testo: "9-layer feed-forward, 512 unità per strato"   [AMBIGUO: relazione esatta tra 2 gruppi x 2 blocchi e "9 strati"]
training:
  batch_size: 128
  optimizer: AdamW                 # weight decay decoupled
  learning_rate: 1.0e-3            # fisso; scelto con grid search tra dataset
  scheduler: cosine annealing with warm restarts (COS)
  cosine_T0_epochs: 15             # "Max. iterations" = 15
  cosine_T_mult: 2.0               # "Iterations multiplier" = 2
  total_epochs_per_config: 105     # 15 + 30 + 60 (3 cicli) [VERIFICATO: 15+30+60=105]
  loss: weighted cross-entropy
  imputation: median
  normalization: standardize
  weight_init: default
  seed: 11
```

### 5.4 HPO: BOHB `[PAPER]`
- **Algoritmo**: BOHB (Falkner et al. 2018) = Hyperband + Bayesian Optimization (modelli TPE-like) con supporto a iperparametri categorici e condizionali. Implementazione originale: **HpBandSter**.
- Funzionamento (App. A): inizia con random search (esplorazione); poi costruisce modelli per fedeltà; campiona dal modello della fedeltà più alta con probabilità `p`, casualmente con `1-p`; il modello per una fedeltà è costruito solo dopo `S+1` osservazioni (S = dimensione dello spazio).
- **Scelta degli autori**: usato con **un'unica fedeltà** ("effectively as a black-box optimizer"); l'uso multi-fidelity è lasciato come lavoro futuro.
- **Risorse**: 10 worker BOHB in parallelo, **2 core CPU + 12GB RAM** per worker (testo), una config alla volta per worker. Nodo cluster: 2× Intel Xeon E5-2630v4 (20 core totali), 2.2GHz, 128GB. Didascalia Tab. 2 cita limite di 24GB/processo `[AMBIGUO: 12GB vs 24GB]`.
- **Stop**: max **4 giorni** oppure max **40 × D** configurazioni (D = dimensione dello spazio di configurazione; per il cocktail D = 19 → 760 config), qualunque venga prima.
- **Selezione finale**: config con miglior validazione; **refit su train+val**; si riporta la balanced accuracy di test.
- Framework: PyTorch + Auto-PyTorch esteso con le implementazioni dei regolarizzatori di Tab. 1.

### 5.5 Baseline reference-MLP `[PAPER]`
- **MLP (PN, plain network)**: stessa architettura/pipeline, nessuna regolarizzazione, nessun iperparametro.
- **MLP+D**: MLP con solo Dropout (forma e rate tarati per dataset).
- **MLP+SELU (MLP+S)**: stessa backbone MLP con SELU (self-normalizing, Klambauer 2017).
- **Singoli regolarizzatori (App. C.1)**: PN, BN, LA, SE, SWA, SC, AT, SS, SD, MU, CO, CM, WD, DO — ciascuno attivato da solo con i propri iperparametri tarati sulla validazione.

---

## 6. Baseline competitivi (configurazione esatta)

**Regola comune** `[PAPER]`: stessi split, stesso seed (11), stesse risorse HPO (4 giorni, 20 core, 128GB); poi refit su train+val e valutazione su test.

### 6.1 TabNet (Arik & Pfister, AAAI 2021)
- HPO con **BOHB** (la libreria non ha HPO); range raccomandati dagli autori (Tabella 7).
- Varianti: TabNet e TabNet+ES (early stopping aggiunto; rank non migliorato).
- Imputazione valori mancanti: strategia *most frequent*.

| Iperparametro | Tipo | Valori |
|---|---|---|
| na | Intero | {8, 16, 24, 32, 64, 128} |
| learning_rate | Continuo | {0.005, 0.01, 0.02, 0.025} |
| gamma | Continuo | {1.0, 1.2, 1.5, 2.0} |
| nsteps | Intero | {3, 4, 5, 6, 7, 8, 9, 10} |
| λ_sparse | Continuo | {0, 1e-6, 1e-4, 1e-3, 0.01, 0.1} |
| batch_size | Intero | {256, 512, 1024, 2048, 4096, 8192, 16384, 32768} |
| virtual_batch_size | Intero | {256, 512, 1024, 2048, 4096} |
| decay_rate | Continuo | {0.4, 0.8, 0.9, 0.95} |
| decay_iterations | Intero | {500, 2000, 8000, 10000, 20000} |
| momentum | Continuo | {0.6, 0.7, 0.8, 0.9, 0.95, 0.98} |

### 6.2 NODE (Popov et al., ICLR 2020)
- Implementazione ufficiale (`github.com/Qwicen/node`).
- Grid search proposta dagli autori **non fattibile** (memoria/tempo) → usata la **configurazione di default** dell'esempio ufficiale: `num_layers = 2`, `total_tree_count = 1024`, `tree_depth = 6`. Stesso seed per gli split.
- Fallisce (N/A) su molti dataset per memoria/tempo (vedi Tab. 2).

### 6.3 AutoGluon-Tabular (Erickson et al. 2020), versione 0.2.0
- Restretto a **sole reti neurali** come base learner (per studiarlo come metodo DL "puro").
- Preset `'Best Quality'`; stacking con bagging; early stopping e preprocessing delle feature permessi; stesso seed; altri parametri di default.
- Due varianti: **AutoGL. S** (stacking, HPO off, default della libreria) e **AutoGL. HPO** (HPO attivo; "performa un po' meglio").

### 6.4 ASK-GBDT (GBDT di scikit-learn via Auto-sklearn 0.10.0)
- Stimatore ristretto al solo GBDT; **nessun preprocessing**; ensemble size = 1; seed 11; **nessun warm-start/meta-learning**; 10 worker paralleli; HPO con **SMAC**; tempo residuo scelto in base al tempo impiegato da BOHB per trovare la miglior config; spazio = default della libreria (Tab. 5).

| Iperparametro | Tipo | Range |
|---|---|---|
| early_stopping | Nominale | {Off, Train, Valid} |
| l2_regularization | Continuo | [1e-10, 1] |
| learning_rate | Continuo | [0.01, 1] |
| max_leaf_nodes | Intero | [3, 2047] |
| min_samples_leaf | Intero | [1, 200] |
| nr_iterations_no_change | Intero | [1, 20] |
| validation_fraction | Continuo | [0.01, 0.4] |

### 6.5 XGBoost (Chen & Guestrin 2016)
- HPO con **BOHB**; spazio = default di Auto-sklearn (v0.4.2 `xgradient_boosting`) arricchito con range raccomandati da Amazon SageMaker (ridotti perché troppo ampi). Categoriche **ordinal-encoded** (meglio che one-hot nei test degli autori); imputazione *most frequent*.
- Ablazioni riportate in Tab. 13: `+ES` (early stopping, `num_round` portato a 4000), `+ENC` (encoding come iperparametro categorico one-hot vs ordinal). Nessuna ha migliorato il rank.

| Iperparametro | Tipo | Range | Log |
|---|---|---|---|
| eta | Continuo | [0.001, 1] | sì |
| lambda | Continuo | [1e-10, 1] | sì |
| alpha | Continuo | [1e-10, 1] | sì |
| num_round | Intero | [1, 1000] | no |
| gamma | Continuo | [0.1, 1] | sì |
| colsample_bylevel | Continuo | [0.1, 1] | no |
| colsample_bynode | Continuo | [0.1, 1] | no |
| colsample_bytree | Continuo | [0.5, 1] | no |
| max_depth | Intero | [1, 20] | no |
| max_delta_step | Intero | [0, 10] | no |
| min_child_weight | Continuo | [0.1, 20] | sì |
| subsample | Continuo | [0.01, 1] | no |

### 6.6 CatBoost (Prokhorenkova et al. 2018), versione 0.26
- HPO con **BOHB**, spazio raccomandato dagli autori (Tab. 8).

| Iperparametro | Tipo | Range | Log |
|---|---|---|---|
| learning_rate | Continuo | [e^-7, 1] | sì |
| random_strength | Intero | [1, 20] | no |
| one_hot_max_size | Intero | [0, 25] | no |
| num_round | Intero | [1, 4000] | no |
| l2_leaf_reg | Continuo | [1, 10] | sì |
| bagging_temperature | Continuo | [0, 1] | no |
| gradient_iterations | Intero | [1, 10] | no |

---

## 7. Protocollo di analisi statistica `[PAPER]`

- Metrica per-dataset: balanced accuracy (%) sul test dopo refit.
- **Confronto a coppie**: conteggio **Wins/Ties/Losses** + **test dei ranghi con segno di Wilcoxon** a livello di dataset (n=40; n=21 vs NODE per i N/A).
- **Critical Difference (CD) diagram** (Demšar 2006) con rank medi e barre per differenze non significative (p>0.05), basato su Wilcoxon.
- **Anytime (E3)**: per ogni budget di tempo, si prende la config con miglior validazione tra quelle valutate entro quel budget e si confronta il **test** con XGBoost; un dataset è incluso solo se almeno una config è stata valutata entro il budget per entrambi i metodi.
- **Pairwise 14×14 (Fig. 5)**: wins/draws/losses + p-value di Wilcoxon per ogni coppia fra Cocktail, i 13 singoli regolarizzatori e PN.

---|---|---|---|---|
| MLP | 5.3e-7 | 5.34e-7 ✔ | 35/5/0 | 35/5/0 |
| TabNet | 4.5e-8 | 4.48e-8 ✔ | 38/2/0 | 38/2/0 |
| XGBoost | 6e-4 | 5.8e-4 (approx, zero_method="pratt") / 4.3e-4 (wilcox) ✔≈ | 26/11/3 | 26/12/2 |
| ASK-GBDT | 2.8e-4 | 2.7e-4 ✔ | 28/11/1 | 29/11/0 |
| MLP+D | 8.9e-6 | 7.7e-6 ✔≈ | 30/8/2 | 30/8/2 |
| NODE (n=21) | 8.2e-8 | 5.2e-5 ✘ | 19/2/0 | 19/2/0 |
| AutoGluon S | 4e-5 | 3.8e-5 ✔ | 30/9/1 | 30/9/1 |

Le piccole differenze nei W/L/T dipendono dalla soglia di tie.

---

## 8. Risultati del paper

### 8.1 Risultati principali
- **Fig. 2a — rank medi (reti neurali)**: TabNet+ES 7.0128; TabNet 6.7000; NODE 6.1905; MLP 5.5375; MLP+SELU 4.7000; MLP+D 4.1750; AutoGluon S 3.6750; AutoGluon HPO 3.4375; **MLP+C 2.2125** (significativamente migliore di tutti).
- **Fig. 2b — rank medi (vs GBDT)**: XGB+ES 3.8000; CatBoost 3.2051; ASK-GBDT 3.0875; XGBoost 2.7875; **MLP+C 2.0750**. XGBoost senza ES: differenza non significativa rispetto ad ASK-GBDT e CatBoost.
- **Fig. 2c — rank medi (tutti)**: TabNet 6.7000; NODE 6.1905; CatBoost 4.3590; ASK-GBDT 4.0875; XGBoost 3.9250; AutoGluon S 3.9000; AutoGluon HPO 3.4500; **MLP+C 2.4625**. Nessuna delle architetture DL precedenti batte significativamente i GBDT.
- **Tab. 2 — W/L/T di MLP+C e p-value Wilcoxon** (da §8.2/§10.2): vs MLP 35/5/0 (5.3e-7); vs MLP+D 30/8/2 (8.9e-6); vs XGBoost 26/12/2 (6e-4); vs ASK-G 29/11/0 (2.8e-4); vs TabNet 38/2/0 (4.5e-8); vs NODE 19/2/0 (8.2e-8); vs AutoGluon S 30/9/1 (4e-5).
- Fig. 1: scatter degli error rate di MLP+C vs i 3 migliori baseline (AutoGL. S, XGB, ASK-G) per dataset `[FIG]`.

### 8.2 Tab. 3 — Efficienza (MLP+C vs XGBoost nel tempo di HPO)

| Ore | Wins | Ties | Losses | p-value |
|---|---|---|---|---|
| 0.25 | 21 | 1 | 17 | 0.8561 |
| 0.5 | 25 | 1 | 13 | 0.0145 |
| 1 | 24 | 1 | 14 | 0.0120 |
| 2 | 27 | 1 | 11 | 0.0006 |
| 4 | 28 | 1 | 11 | 0.0006 |
| 8 | 28 | 1 | 11 | 0.0004 |
| 16 | 28 | 1 | 11 | 0.0005 |
| 32 | 29 | 1 | 10 | 0.0003 |
| 64 | 30 | 1 | 9 | 0.0002 |
| 96 | 30 | 1 | 9 | 0.0002 |

Fig. 4 `[FIG]`: rank medio (asse y ~1.25–1.75; 2 metodi ⇒ range [1,2]) vs tempo (log, 0.25h–~100h). MLP+C parte ≈1.45 a 0.25h, ≈1.35 a ~0.5h, ≈1.36, poi ≈1.29 da ~2h, scende a ≈1.25 verso 96h; XGBoost sale da ≈1.55 a ≈1.75.

### 8.3 Frequenze degli ingredienti (Fig. 3, Fig. 6)
- **Fig. 3 sinistra `[PAPER]`** (ingredienti presenti in ≥30% dei dataset): SE 72.5%, BN 62.5%, WD 57.5%, CM 40%, DO 35%, LA 32.5%, CO 30%; coppie: BN&SE 50%, SE&WD 40%, BN&WD 37.5%.
- **Fig. 3 destra `[FIG]`** (unione per famiglia, %): Implicit ≈82, Weight Decay ≈58, Model Averaging ≈88, Structural ≈48, Data Augmentation ≈96. Conclusione: spesso c'è ≥1 ingrediente per ogni famiglia ⇒ serve l'applicazione congiunta.
- **Fig. 6 `[FIG]`** — occorrenze su 40 dataset (conteggi approx.): BN ≈25, DO ≈14, SC ≈4, SS ≈11, SD ≈4, LA ≈13, SWA ≈9, **SE ≈29**, WD ≈23, CO ≈12, CM ≈16, MU ≈9, AT ≈1. (Coerente con Fig. 3: SE 29/40=72.5%, BN 25/40=62.5%, WD 23/40=57.5%, CM 16/40=40%, DO 14/40=35%, LA 13/40=32.5%, CO 12/40=30%.) Nessun regolarizzatore o combinazione è scelto sempre.

### 8.4 Ablazioni (appendice)
- **C.1 / Fig. 5 / Tab. 11**: il cocktail è l'unico metodo con miglioramento significativo su *tutti* gli altri (p ≤ 0.001 in tutti i confronti). Dettaglio per-dataset in §10.5.
- **C.2 / Tab. 10**: cocktail > Top-5 Most Frequent (F) e > Top-5 Highest Rank (R) (§10.4). *Top-5*: i 5 regolarizzatori più frequentemente scelti (o i 5 con rank migliore) vengono attivati insieme e i loro iperparametri tarati sulla validazione `[AMBIGUO: composizione esatta dei top-5]`.
- **C.3 / Tab. 12**: LR come iperparametro per-dataset: 21 W / 1 T / 18 L (LR dinamico vs fisso), p = 0.7; nessuna regione chiara in cui aiuta (§10.6).
- **Tab. 13**: ulteriori baseline per dataset (MLP+SELU, XGB+ES, XGB+ES+ENC, XGB+ENC, CatBoost, TabNet+ES, AutoGluon+HPO) (§10.7).

### 8.5 Conclusioni dichiarate dagli autori
(i) i regolarizzatori DL moderni (nati per visione/voce/testo) migliorano sostanzialmente le NN su tabulare; (ii) i cocktails battono significativamente le architetture neurali recenti; (iii) battono i GBDT (primo studio a mostrarlo con margine significativo, tuning accurato per tutti i metodi). Le architetture baseline potrebbero a loro volta beneficiare dei cocktails (richiede sforzo di integrazione).

---

### 8.6 Limitazioni dichiarate dal paper `[PAPER]`
Solo classificazione (non regressione); solo dataset abbastanza bilanciati (rapporto minoranza/maggioranza > 0.05); non studiati i regimi con pochissimi o moltissimi dati (min 452, max 416 188 istanze); non studiati dataset con outlier estremi, label mancanti, dati semi-supervisionati, streaming o altre modalità tabulari. Le architetture baseline potrebbero beneficiare dei cocktails, ma integrare i regolarizzatori nelle loro librerie richiede molto lavoro di codifica.

### 8.7 Lavoro futuro dichiarato dal paper `[PAPER]`
(1) Accelerare l'ottimizzazione per-dataset dei cocktails con meta-learning tra dataset; (2) ottimizzare congiuntamente architettura e iperparametri (qui l'architettura è fissa); (3) testare i cocktails sulle modalità elencate nelle limitazioni; (4) validare l'integrazione degli MLP ben regolarizzati in librerie AutoML, con feature preprocessing avanzato ed ensembling; (5) rivedere l'uso di BOHB a singola fedeltà (App. A).

### 8.8 Implicazioni sociali `[PAPER]`
Possibili benefici in clima, medicina, manifattura, recommender system, fair ML (dati tabulari); svantaggio: le NN sono meno interpretabili dei metodi ML semplici (anche i GBDT complessi sono difficili da interpretare) — si incoraggia ricerca su DL interpretabile per tabulare.

---

## 9. Ambiguità, incoerenze e punti da verificare nel codice

1. **Numero di strati**: testo "9-layer, 512 unità" vs Tab. 4 (Shaped-ResNet, 2 gruppi × 2 blocchi, brick) — verificare come Auto-PyTorch costruisce la rete e dove entrano le skip connection.
2. **RAM per worker**: testo 12GB vs didascalia Tab. 2 "24GB per processo".
3. **Dataset "bilanciati"** (rapporto > 0.05) vs Tab. 9 con minoranze 0.02–0.2%.
4. **Dropout shapes**: lista corrotta nell'estrazione del PDF; ricostruita.
5. **Mapping esatto** di "mixing magnitude" (Mix-Up), "probability" (CutMix/CutOut) e "patch ratio" sui dati tabulari (cosa significa una "patch" di feature) — leggere il codice.
6. **Split**: stratificato? Il paper non lo dice. Un solo split (seed 11) — i risultati hanno varianza non quantificata.
7. **Metrica di ottimizzazione HPO**: il testo dice "validation loss"; la valutazione è balanced accuracy. Verificare cosa minimizza esattamente BOHB.
8. **Snapshot ensembles**: quali snapshot/quante; ponderazione.
9. **SWA**: quando inizia la media, come si gestisce BN con SWA.
10. **Tab. 2 / 10 / 11 / 12 / 13**: la colonna MLP+C coincide fra le tabelle (Cocktail in Tab. 11, Fixed LR in Tab. 12); Tab. 11 e 10 riportano 2 decimali, le altre 3. In Tab. 11 `233104` con SWA = 2.57 (collasso), non commentato nel testo.
11. **Tab. 13 header**: la colonna è etichettata `MLP + S` (= SELU) nel PDF.
12. **NaN** in Tab. 13: TabNet+ES su Devnagari (233121) e CatBoost su dionis (233137).
13. **Cocktail di Tab. 10**: la colonna "Cockt." coincide con MLP+C di Tab. 2 tranne piccole differenze di arrotondamento/riga (es. `aloi`: Tab. 2 = 97.175, Tab. 10 = 97.17).
14. Il paper usa **un solo fidelity** in BOHB; "multi-fidelity" è nel nome dell'algoritmo ma non sfruttato.
15. Early stopping non è nel cocktail ma i 105 epoche con cosine/restart sono fissi.

---

## 10. Appendice dati (tutte le tabelle, estratte programmaticamente dal PDF)

Formato: CSV in blocchi di codice. `N/A` = fallimento (memoria >24GB o tempo >4 giorni). `NaN` = come nel paper. Valori = balanced accuracy (%) su test dopo refit. `task_id` = id OpenML (Tab. 9).

### 10.1 Tabella 9 — Dataset (OpenML task id e statistiche)
```csv
task_id,dataset,n_instances,n_features,majority_pct,minority_pct
233090,anneal,898,39,76.17,0.89
233091,kr-vs-kp,3196,37,52.22,47.78
233092,arrhythmia,452,280,54.20,0.44
233093,mfeat-factors,2000,217,10.00,10.00
233088,credit-g,1000,21,70.00,30.00
233094,vehicle,846,19,25.77,23.52
233096,kc1,2109,22,84.54,15.46
233099,adult,48842,15,76.07,23.93
233102,walking-activity,149332,5,14.73,0.61
233103,phoneme,5404,6,70.65,29.35
233104,skin-segmentation,245057,4,79.25,20.75
233106,ldpa,164860,8,33.05,0.84
233107,nomao,34465,119,71.44,28.56
233108,cnae-9,1080,857,11.11,11.11
233109,blood-transfusion,748,5,76.20,23.80
233110,bank-marketing,45211,17,88.30,11.70
233112,connect-4,67557,43,65.83,9.55
233113,shuttle,58000,10,78.60,0.02
233114,higgs,98050,29,52.86,47.14
233115,Australian,690,15,55.51,44.49
233116,car,1728,7,70.02,3.76
233117,segment,2310,20,14.29,14.29
233118,Fashion-MNIST,70000,785,10.00,10.00
233119,Jungle-Chess-2pcs,44819,7,51.46,9.67
233120,numerai28.6,96320,22,50.52,49.48
233121,Devnagari-Script,92000,1025,2.17,2.17
233122,helena,65196,28,6.14,0.17
233123,jannis,83733,55,46.01,2.01
233124,volkert,58310,181,21.96,2.33
233126,MiniBooNE,130064,51,71.94,28.06
233130,APSFailure,76000,171,98.19,1.81
233131,christine,5418,1637,50.00,50.00
233132,dilbert,10000,2001,20.49,19.13
233133,fabert,8237,801,23.39,6.09
233134,jasmine,2984,145,50.00,50.00
233135,sylvine,5124,21,50.00,50.00
233137,dionis,416188,61,0.59,0.21
233142,aloi,108000,129,0.10,0.10
233143,C.C.FraudD.,284807,31,99.83,0.17
233146,Click prediction,399482,12,83.21,16.79
```

### 10.2 Tabella 2 — Confronto MLP+C vs baseline (balanced accuracy)
Colonne: MLP (non regolarizzato), MLP+D (Dropout), XGB (XGBoost), ASK-G (auto-sklearn GBDT), TabNet, NODE, AutoGluon-S (stacking), MLP+C (cocktail). Ordine righe = ordine Tab. 9. I nomi dataset sono abbreviati come nel paper.
```csv
task_id,dataset,n_instances,n_features,MLP,MLP+D,XGB,ASK-G,TabNet,NODE,AutoGluon-S,MLP+C
233090,anneal,898,39,84.131,86.916,85.416,90.000,84.248,20.000,80.000,89.270
233091,kr-vs-kp,3196,37,99.701,99.850,99.850,99.850,93.250,97.264,99.687,99.850
233092,arrhythmia,452,280,37.991,38.704,48.779,46.850,43.562,N/A,48.934,61.461
233093,mfeat.,2000,217,97.750,98.000,98.000,97.500,97.250,97.250,98.000,98.000
233088,credit-g,1000,21,69.405,68.095,68.929,71.191,61.190,73.095,69.643,74.643
233094,vehicle,846,19,83.766,82.603,74.973,80.165,79.654,75.541,83.793,82.576
233096,kc1,2109,22,70.274,72.980,66.846,63.353,52.517,55.803,67.270,74.381
233099,adult,48842,15,76.893,78.520,79.824,79.830,77.155,78.168,80.557,82.443
233102,walking.,149332,5,60.997,63.754,61.616,62.764,56.801,N/A,60.800,63.923
233103,phoneme,5404,6,87.514,88.387,87.972,88.341,86.824,82.720,83.943,86.619
233104,skin-seg.,245057,4,99.971,99.962,99.968,99.967,99.961,N/A,99.973,99.953
233106,ldpa,164860,8,62.831,67.035,99.008,68.947,54.815,N/A,53.023,68.107
233107,nomao,34465,119,95.917,96.232,96.872,97.217,95.425,96.217,96.420,96.826
233108,cnae,1080,857,87.500,90.741,94.907,93.519,89.352,96.759,92.593,95.833
233109,blood.,748,5,67.836,68.421,62.281,64.985,64.327,50.000,67.251,67.617
233110,bank.,45211,17,78.076,83.145,72.658,72.283,70.639,74.607,79.483,85.993
233112,connect.,67557,43,73.627,76.345,72.374,72.645,72.045,N/A,75.622,80.073
233113,shuttle,58000,10,99.475,99.892,98.563,98.571,88.017,42.805,83.433,99.948
233114,higgs,98050,29,67.752,66.873,72.944,72.926,72.036,N/A,73.798,73.546
233115,australian,690,15,86.268,86.268,89.717,88.589,85.278,83.468,88.248,87.088
233116,car,1728,7,97.442,99.690,92.376,100.000,98.701,46.119,99.675,99.587
233117,segment,2310,20,94.805,94.589,93.723,93.074,91.775,90.043,91.991,93.723
233118,fashion.,70000,785,90.464,90.507,91.243,90.457,89.793,N/A,91.336,91.950
233119,jungle.,44819,7,97.061,97.237,87.325,83.070,73.425,N/A,93.017,97.471
233120,numerai,96320,22,50.262,50.301,52.363,52.421,51.599,52.364,51.706,52.668
233121,devnagari,92000,1025,96.125,97.000,93.310,77.897,94.179,N/A,97.734,98.370
233122,helena,65196,28,16.836,23.983,21.994,21.144,19.032,N/A,27.115,27.701
233123,jannis,83733,55,51.505,55.118,55.225,55.593,56.214,N/A,58.526,65.287
233124,volkert,58310,181,65.081,66.996,64.170,63.428,59.409,N/A,70.195,71.667
233126,miniboone,130064,51,90.639,94.099,94.024,94.137,62.173,N/A,94.978,94.015
233130,apsfailure,76000,171,87.759,91.194,88.825,91.797,51.444,N/A,88.890,92.535
233131,christine,5418,1637,70.941,70.756,74.815,74.447,69.649,73.247,74.170,74.262
233132,dilbert,10000,2001,96.930,96.733,99.106,98.704,97.608,N/A,98.758,99.049
233133,fabert,8237,801,63.707,64.814,70.098,70.120,62.277,66.097,68.142,69.183
233134,jasmine,2984,145,78.048,76.211,80.546,78.878,76.690,80.053,80.046,79.217
233135,sylvine,5124,21,93.070,93.363,95.509,95.119,83.595,93.852,93.753,94.045
233137,dionis,416188,61,91.905,92.724,91.222,74.620,83.960,N/A,94.127,94.010
233142,aloi,108000,129,92.331,93.852,95.338,13.534,93.589,N/A,97.423,97.175
233143,ccfraud,284807,31,50.000,50.000,90.303,92.514,85.705,N/A,91.831,92.531
233146,clickpred.,399482,12,63.125,64.367,58.361,58.201,50.163,N/A,54.410,64.280
```
Riga riassuntiva del paper (MLP+C vs …): Wins/Losses/Ties = MLP 35/5/0; MLP+D 30/8/2; XGB 26/12/2; ASK-G 29/11/0; TabNet 38/2/0; NODE 19/2/0; AutoGluon-S 30/9/1. Wilcoxon p = 5.3e-7; 8.9e-6; 6e-4; 2.8e-4; 4.5e-8; 8.2e-8; 4e-5.

### 10.3 Tabella 3 — vedi §8.2.

### 10.4 Tabella 10 — Cocktail vs Top-5 (F = più frequenti, R = miglior rank)
```csv
task_id,Cocktail,Top5_Frequent,Top5_Rank
233090,89.27,89.71,88.54
233091,99.85,99.85,98.20
233092,61.46,59.94,57.21
233093,98.00,98.75,98.75
233088,74.64,71.43,74.76
233094,82.58,82.01,80.33
233096,74.38,78.03,73.96
233099,82.44,82.35,82.24
233102,63.92,62.21,54.10
233103,86.62,85.90,82.33
233104,99.95,99.96,99.85
233106,68.11,68.81,55.45
233107,96.83,96.67,96.59
233108,95.83,95.83,95.83
233109,67.62,67.32,68.20
233110,85.99,86.35,86.06
233112,80.07,79.57,77.49
233113,99.95,97.95,85.34
233114,73.55,73.25,72.06
233115,87.09,88.11,87.60
233116,99.59,100.00,98.20
233117,93.72,93.94,90.69
233118,91.95,91.83,91.59
233119,97.47,92.66,85.53
233120,52.67,52.49,51.70
233121,98.37,98.41,96.93
233122,27.70,28.82,28.09
233123,65.29,65.13,62.11
233124,71.67,70.87,66.06
233126,94.02,88.13,93.16
233130,92.53,96.24,95.89
233131,74.26,71.86,74.63
233132,99.05,98.95,98.55
233133,69.18,68.75,69.03
233134,79.22,78.21,77.71
233135,94.05,94.43,93.95
233137,94.01,94.33,92.43
233142,97.17,97.06,96.06
233143,92.53,92.13,92.59
233146,64.28,64.53,63.28
```

### 10.5 Tabella 11 — Singoli regolarizzatori vs cocktail (PN = plain network)
```csv
task_id,PN,BN,LA,SE,SWA,SC,AT,SS,SD,MU,CO,CM,WD,DO,Cocktail
233090,84.13,86.78,83.99,86.48,87.96,87.21,86.92,84.28,87.21,89.27,85.60,86.77,87.06,86.92,89.27
233091,99.70,99.85,99.70,99.70,99.55,100.00,99.85,99.85,99.69,99.85,99.55,99.85,99.85,99.85,99.85
233092,37.99,41.91,36.14,37.31,25.94,53.42,38.79,55.61,53.26,42.19,32.48,42.22,35.76,38.70,61.46
233093,97.75,98.50,96.00,97.75,69.25,98.25,97.25,97.25,98.25,98.00,98.00,97.75,98.00,98.00,98.00
233088,69.40,68.69,70.83,69.76,69.40,66.43,69.29,66.43,67.14,70.00,70.36,64.29,69.29,68.10,74.64
233094,83.77,83.17,84.36,84.39,83.36,80.82,83.17,83.20,81.98,83.77,81.47,78.65,83.20,82.60,82.58
233096,70.27,66.56,71.95,76.43,75.44,77.40,71.95,65.31,78.31,72.43,76.84,74.94,67.33,72.98,74.38
233099,76.89,77.92,75.95,78.23,76.38,78.38,76.75,75.56,78.61,78.67,82.56,82.23,76.99,78.52,82.44
233102,61.00,62.89,61.32,63.57,56.67,60.79,59.99,43.04,60.77,61.95,63.30,63.49,64.03,63.75,63.92
233103,87.51,87.02,88.25,87.03,87.22,85.90,87.99,87.64,85.90,87.12,87.26,86.59,86.74,88.39,86.62
233104,99.97,99.96,99.96,99.94,2.57,99.97,99.95,92.77,99.97,99.95,99.96,99.97,99.96,99.96,99.95
233106,62.83,68.90,62.46,65.70,62.16,61.85,61.89,44.63,62.05,66.29,65.43,64.99,66.50,67.04,68.11
233107,95.92,95.93,96.01,96.36,95.23,95.76,95.77,95.37,96.22,96.52,96.10,96.55,95.98,96.23,96.83
233108,87.50,91.20,85.65,87.96,50.00,93.98,92.59,94.91,94.44,94.44,93.06,95.37,91.67,90.74,95.83
233109,67.84,73.68,66.52,68.20,66.45,65.20,66.89,66.74,67.03,68.64,67.32,70.18,66.23,68.42,67.62
233110,78.08,72.58,72.70,83.40,66.93,72.74,74.12,70.16,74.76,74.09,85.71,85.76,72.34,83.14,85.99
233112,73.63,74.68,73.37,74.33,77.36,73.86,72.91,72.06,74.35,72.08,76.23,75.74,72.48,76.35,80.07
233113,99.47,99.89,99.92,99.87,55.86,98.11,99.46,90.60,98.11,99.94,99.92,99.91,99.88,99.89,99.95
233114,67.75,68.90,68.81,69.11,67.36,68.08,67.44,67.70,68.56,68.59,71.93,73.13,67.80,66.87,73.55
233115,86.27,85.79,88.73,86.44,87.26,87.74,88.39,87.74,88.39,88.73,88.25,88.90,87.91,86.27,87.09
233116,97.44,100.00,96.79,97.44,87.35,99.47,99.14,97.46,99.69,99.37,97.64,99.04,97.44,99.69,99.59
233117,94.81,92.86,93.51,93.51,90.48,93.72,92.86,92.64,93.72,93.51,93.07,93.72,93.94,94.59,93.72
233118,90.46,90.86,90.73,90.75,81.72,89.91,90.69,86.69,90.06,91.11,91.09,91.88,90.70,90.51,91.95
233119,97.06,93.76,97.79,96.08,92.15,87.83,97.16,87.08,87.68,98.14,96.50,97.51,97.33,97.24,97.47
233120,50.26,50.95,51.29,50.50,51.63,50.92,50.17,50.23,51.00,50.72,52.35,52.10,50.41,50.30,52.67
233121,96.12,97.83,96.45,96.74,92.40,95.31,96.34,91.38,95.15,97.52,97.88,97.80,96.88,97.00,98.37
233122,16.84,22.26,17.20,19.65,20.90,24.53,16.77,18.71,24.35,23.62,23.43,24.10,17.52,23.98,27.70
233123,51.51,51.74,50.86,53.16,56.11,53.58,49.65,49.88,51.94,51.22,60.98,61.67,51.13,55.12,65.29
233124,65.08,66.82,65.57,66.56,66.15,57.71,65.26,64.97,58.04,67.24,70.03,68.84,66.86,67.00,71.67
233126,90.64,58.17,90.42,92.94,92.60,93.99,90.45,88.55,93.98,93.58,93.86,93.87,92.97,94.10,94.02
233130,87.76,87.81,88.98,88.99,70.72,87.99,50.00,85.25,88.35,92.43,50.00,95.81,94.92,91.19,92.53
233131,70.94,69.28,71.59,70.94,71.31,72.14,71.59,71.59,72.32,70.94,72.69,72.42,70.76,70.76,74.26
233132,96.93,98.62,97.52,97.14,94.58,96.85,97.00,97.27,96.90,98.66,98.14,99.15,96.81,96.73,99.05
233133,63.71,65.11,65.00,66.05,64.57,66.21,62.82,64.33,65.98,68.75,66.58,66.28,64.36,64.81,69.18
233134,78.05,75.87,79.05,78.22,80.38,78.38,76.88,78.38,78.38,76.88,77.38,76.54,76.88,76.21,79.22
233135,93.07,92.49,92.10,93.17,93.17,92.10,93.17,93.27,92.10,92.58,92.68,94.53,93.75,93.36,94.05
233137,91.91,93.71,92.16,92.56,90.38,91.58,91.36,88.09,91.60,92.72,92.48,92.39,92.95,92.72,94.01
233142,92.33,96.70,92.90,92.35,63.59,95.47,91.43,93.60,95.56,93.47,93.81,93.25,92.60,93.85,97.17
233143,50.00,92.30,92.76,50.00,70.81,90.28,50.00,50.31,89.26,50.00,50.00,50.00,92.26,50.00,92.53
233146,63.12,60.06,62.79,64.16,63.39,64.42,63.52,54.64,64.21,64.26,64.05,64.57,64.41,64.37,64.28
```

### 10.6 Tabella 12 — LR fisso vs LR come iperparametro nel cocktail
```csv
task_id,Fixed_LR_Cocktail,Dynamic_LR_Cocktail
233090,89.270,90.000
233091,99.850,99.850
233092,61.461,56.518
233093,98.000,98.250
233088,74.643,64.881
233094,82.576,79.654
233096,74.381,70.058
233099,82.443,82.551
233102,63.923,63.884
233103,86.619,87.854
233104,99.953,99.967
233106,68.107,69.081
233107,96.826,96.446
233108,95.833,95.370
233109,67.617,67.836
233110,85.993,86.596
233112,80.073,78.985
233113,99.948,83.263
233114,73.546,73.276
233115,87.088,88.077
233116,99.587,99.690
233117,93.723,93.939
233118,91.950,91.964
233119,97.471,98.039
233120,52.668,52.204
233121,98.370,98.522
233122,27.701,28.008
233123,65.287,63.293
233124,71.667,72.243
233126,94.015,93.930
233130,92.535,94.894
233131,74.262,72.140
233132,99.049,99.404
233133,69.183,68.877
233134,79.217,78.887
233135,94.045,94.435
233137,94.010,93.961
233142,97.175,97.106
233143,92.531,92.592
233146,64.280,64.362
```

### 10.7 Tabella 13 — Ulteriori baseline (MLP+SELU, XGB varianti, CatBoost, TabNet+ES, AutoGluon+HPO)
```csv
task_id,MLP,MLP+D,MLP+SELU,XGB+ES,XGB+ES+ENC,XGB+ENC,CatBoost,TabNet+ES,AutoGluon+HPO,MLP+C
233090,84.131,86.916,87.354,90.000,89.000,89.000,90.000,66.678,78.854,89.270
233091,99.701,99.850,99.687,99.701,99.687,99.701,99.197,99.687,99.238,99.850
233092,37.991,38.704,51.321,50.631,48.841,48.779,51.882,30.447,51.943,61.461
233093,97.750,98.000,97.000,96.750,98.000,98.250,97.250,97.250,97.500,98.000
233088,69.405,68.095,66.429,66.786,65.595,68.214,67.976,63.571,77.738,74.643
233094,83.766,82.603,85.444,75.081,73.241,74.405,79.732,66.061,82.624,82.576
233096,70.274,72.980,79.429,50.000,62.713,65.027,65.660,60.065,72.219,74.381
233099,76.893,78.520,81.354,78.790,78.917,79.529,81.045,76.715,82.768,82.443
233102,60.997,63.754,62.709,60.312,61.734,60.703,61.001,54.327,61.119,63.923
233103,87.514,88.387,87.886,87.079,87.841,87.553,87.579,79.027,87.975,86.619
233104,99.971,99.962,99.962,99.962,99.977,99.967,99.968,99.958,99.971,99.953
233106,62.831,67.035,63.560,98.668,98.850,98.721,69.889,53.774,56.662,68.107
233107,95.917,96.232,96.273,96.460,96.785,97.263,97.049,96.232,96.212,96.826
233108,87.500,90.741,93.519,95.370,93.519,93.519,95.370,85.648,94.907,95.833
233109,67.836,68.421,69.956,57.237,57.456,62.427,59.576,64.547,69.152,67.617
233110,78.076,83.145,86.137,73.329,72.087,72.252,74.152,67.893,83.097,85.993
233112,73.627,76.345,75.809,72.849,72.875,73.730,71.578,60.440,76.312,80.073
233113,99.475,99.892,99.494,97.143,98.571,98.571,98.571,63.273,83.851,99.948
233114,67.752,66.873,67.985,72.781,72.779,72.800,72.809,72.431,73.167,73.546
233115,86.268,86.268,83.159,91.186,50.000,89.376,91.016,87.428,86.300,87.088
233116,97.442,99.690,97.757,96.085,93.512,97.870,100.000,88.195,97.565,99.587
233117,94.805,94.589,93.723,93.723,91.991,93.290,92.424,91.126,91.126,93.723
233118,90.464,90.507,89.007,91.064,91.136,91.093,90.893,89.171,90.964,91.950
233119,97.061,97.237,90.997,90.938,90.085,90.748,82.150,88.403,99.270,97.471
233120,50.262,50.301,51.917,51.708,52.257,52.190,52.083,51.340,52.452,52.668
233121,96.125,97.000,2.174,91.967,93.082,92.533,95.777,NaN,97.299,98.370
233122,16.836,23.983,18.618,19.004,22.969,23.190,23.213,20.945,26.466,27.701
233123,51.505,55.118,56.543,54.858,54.705,55.295,55.453,55.212,60.209,65.287
233124,65.081,66.996,63.064,61.342,63.472,64.717,62.660,63.458,67.986,71.667
233126,90.639,94.099,93.701,93.880,94.055,93.979,93.932,49.790,95.172,94.015
233130,87.759,91.194,93.720,89.546,87.304,86.607,87.910,90.012,91.776,92.535
233131,70.941,70.756,69.926,74.815,74.170,75.738,73.708,69.649,73.801,74.262
233132,96.930,96.733,96.462,97.107,96.467,96.519,99.259,97.266,98.856,99.049
233133,63.707,64.814,64.877,68.952,68.911,70.331,71.708,63.811,66.074,69.183
233134,78.048,76.211,75.539,77.867,77.197,78.370,80.052,75.527,80.211,79.217
233135,93.070,93.363,95.217,95.119,94.827,94.924,95.119,92.681,93.364,94.045
233137,91.905,92.724,91.513,89.141,90.793,89.026,NaN,91.334,93.551,94.010
233142,92.331,93.852,92.707,95.019,93.870,94.047,85.379,89.384,96.207,97.175
233143,50.000,50.000,50.000,88.263,87.749,89.791,92.345,85.701,92.829,92.531
233146,63.125,64.367,50.000,57.866,58.143,58.324,56.563,50.340,59.203,64.280
```

### 10.8 Tabella 4 — Configurazione fissa architettura/training
Vedi blocco YAML in §5.3 (tutti i valori hanno un solo elemento nel range = fissi): Cosine Annealing {mult 2.0, max iter 15}; Network {ReLU, bias init Yes, blocks in group 2, one-hot embeddings, groups 2, brick, Shaped-Resnet, units 512}; Preprocessing {None}; Training {batch 128, imputation median, default init, lr 1e-3, weighted CE, standardize, AdamW, COS, seed 11}.

---

## 11. Bibliografia essenziale (riferimenti del paper utili all'implementazione)

- Regolarizzatori: AdamW/decoupled WD (Loshchilov & Hutter, ICLR 2019); SGDR cosine restarts (Loshchilov & Hutter, ICLR 2017); Dropout (Srivastava 2014); BatchNorm (Ioffe & Szegedy 2015); SWA (Izmailov 2018); Lookahead (Zhang 2019); Snapshot Ensembles (Huang 2017); Mix-Up (Zhang 2018); Cut-Mix (Yun 2019); Cut-Out (DeVries & Taylor 2017); FGSM (Goodfellow 2015); Shake-Shake (Gastaldi 2017); ShakeDrop (Yamada 2018); ResNet (He 2016); SELU (Klambauer 2017).
- HPO: BOHB (Falkner 2018), Hyperband (Li 2017), Auto-PyTorch Tabular (Zimmer 2021), Auto-sklearn (Feurer 2015), SMAC.
- Baseline: TabNet (Arik & Pfister 2021), NODE (Popov 2020), AutoGluon-Tabular (Erickson 2020), XGBoost (Chen & Guestrin 2016), CatBoost (Prokhorenkova 2018), Net-DNF (Katzir 2021), Regularization Learning Networks (Shavitt & Segal 2018).
- Statistica/dati: Demšar 2006 (confronto di classificatori, CD diagram), Brodersen 2010 (balanced accuracy), OpenML (Vanschoren 2014), OpenML-Python (Feurer 2021), OpenML AutoML Benchmark (Gijsbers 2019).
