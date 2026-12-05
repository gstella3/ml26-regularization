# Protocollo di un turno ed esecuzione

Codice: `src/regabl/search.py`, `src/regabl/xgb.py`, `scripts/run_experiments.py`,
`src/regabl/hyperparameters.py`, `scripts/write_hyperparameters.py`. Test:
`tests/test_search.py`, `tests/test_xgb.py`, `tests/test_hyperparameters.py`. Ultimo
aggiornamento: 05/12/2026.

Il protocollo (ricerca, riesecuzione, stima finale) è fissato in [proposal.md](proposal.md),
sezione "Protocollo", e in [decisions.md](decisions.md); un addestramento è descritto in
[model.md](model.md); il formato dei file in [results.md](results.md).

## 1. Scopo

Eseguire, o riprendere dopo un'interruzione, l'intero protocollo di un turno di un dataset,
per tutte le configurazioni, senza che il test entri in nessuna scelta.

## 2. Come si lancia

Comandi e opzioni: [README](../README.md), sezioni 2 (in locale) e 3 (Colab).

- Un compito per dataset e turno (20 in tutto), eseguito da un processo con un thread. I
  compiti più lunghi (phoneme) partono per primi. Un dataset o un turno ripetuto nelle
  opzioni conta una volta.
- Ogni compito esegue prima XGBoost (sezione 8), poi l'MLP; con `--models xgb` o
  `--models mlp` ne esegue uno solo.
- Esperimenti veri solo da codice salvato con commit: con modifiche non salvate o file non
  tracciati (commit `-dirty`) lo script si ferma. Senza Git (lo zip della consegna) parte solo
  con `--no-git`, e le righe portano il commit `unknown`.
- Pilota: `--fake` usa `fake_fold` (dati casuali con le dimensioni reali) e scrive in
  `results/pilot`. Ogni cartella dei risultati è marcata (`DATA_KIND`: `real <commit>` o
  `fake`) e non accetta l'altro tipo; una cartella di risultati veri non accetta un altro
  commit.
- Con i dati veri, i dataset si scaricano da OpenML una volta, prima di avviare i processi.
- Ctrl-C ferma subito tutti i processi (i worker ignorano il segnale, il processo principale
  li termina); i turni interrotti si riprendono rilanciando lo stesso comando.
- Dispositivo: CPU ([decisions.md](decisions.md), 05/12); `--device` accetta `cpu`, `cuda`,
  `mps`.

## 3. Interfaccia

| Funzione | Cosa fa |
| --- | --- |
| `run_fold(root, dataset, fold, configs, load, train, device, commit, log)` | protocollo di un turno; restituisce vincenti e conteggi (`FoldSummary`) |
| `search_plan(configs)` | addestramenti della ricerca, ciascuno una volta, con le configurazioni che servono |
| `top_combinations(rows, config)` | le `RERUN_TOP` migliori della ricerca |
| `select_winner(rows, config)` | la vincente sulla media dei 4 seed |
| `check_commit(commit, fake, no_git)`, `claim_root(root, kind, commit)` | i due controlli dello script |
| `check_saved_rows(root, dataset, fold)` | ferma la ripresa se una riga salvata è fuori dalla griglia attuale |
| `hyperparameters.describe()` | contenuto di `hyperparameters-setting.yaml` |

## 4. Procedura (`run_fold`)

1. **Ricerca** (seed 100), sul training, valutata sulla validazione. Un addestramento serve
   tutte le configurazioni con lo stesso training (`same_training`): per esempio B1, B1+SE e
   B1+SWA, ciascuna con il proprio predittore. Le configurazioni di `SEARCH_FROM` (B0, B0+L2,
   B0+X) non hanno ricerca propria: usano le righe del genitore. In tutto 768 addestramenti per
   turno.
2. **Riesecuzione** delle `RERUN_TOP` = 3 migliori di ogni configurazione con i seed 101-103.
3. **Scelta** della vincente di ogni configurazione, separata per configurazione anche quando
   gli addestramenti sono condivisi.
4. **Stima finale**: la vincente si riaddestra su training + validazione con i seed 0-4 e si
   valuta sul test. Il test si carica qui, una volta sola, dopo tutte le scelte del turno.

Regole di scelta (da [decisions.md](decisions.md)):

- ordine: balanced accuracy di validazione (confrontata a 10 decimali, `BACC_DIGITS`: la
  stessa frazione di esempi corretti può dare float diversi nell'ultima cifra), poi loss pesata
  di validazione più bassa, poi l'ordine della griglia;
- un run divergente non si sceglie mai; una combinazione con un seed divergente tra 100 e 103
  nemmeno; se nella ricerca ci sono meno di 3 combinazioni valide si riaddestrano quelle che ci
  sono; se non ce n'è nessuna, o se ognuna delle migliori ha un seed divergente nella
  riesecuzione, la configurazione non ha vincente in quel turno (il log dice quale dei due);
- un run finale divergente resta registrato con le metriche vuote.

Altro:

- **Addestramenti identici** (stessi regolarizzatori del training, parametri, seed e dati) si
  fanno una volta per turno: per esempio la riesecuzione di B0 e di B1 quando scelgono la
  stessa combinazione. Ogni addestramento calcola i predittori di tutte le configurazioni con
  quel training.
- **Ripresa**: un run già salvato non si rifà; le scelte si ricalcolano dai file e sono
  sempre le stesse. La curva si scrive prima della riga, che segna il run come fatto: un
  arresto tra le due fa rifare il run, curva compresa. Se una riga salvata non appartiene
  alla griglia attuale (il disegno è cambiato) la ripresa si ferma: serve una cartella nuova.
- **Curve** solo per B1 e CT, nella ricerca e nella riesecuzione (servono al poster).
- **Durata** (`seconds`): sulla prima riga di un addestramento, 0 sulle altre righe dello
  stesso addestramento; la somma è il tempo di calcolo.
- **Versione del codice**: il commit si legge una volta e va in ogni riga, con la versione di
  PyTorch.

## 5. Scelte e motivazioni

| Scelta | Motivazione |
| --- | --- |
| Un compito per dataset e turno | file diversi per ogni processo: due processi non scrivono mai nello stesso file |
| Test caricato solo dopo tutte le scelte del turno, e solo se servono run finali | il test non può entrare in nessuna scelta, nemmeno per errore di ordine |
| Addestramenti identici fatti una volta | stesso risultato (stesso seed, stesso training), meno tempo |
| Controllo del commit e cartelle marcate | la regola del congelamento diventa un controllo; dati casuali e veri, o versioni diverse del codice, non si mescolano |
| Balanced accuracy confrontata a 10 decimali | i pareggi veri arrivano allo spareggio fissato |
| Curva prima della riga | un'interruzione non lascia un run senza curva |
| `hyperparameters-setting.yaml` generato dal codice, con un test | il file richiesto dalla consegna non può divergere dal codice |

## 6. Verifiche e risultati

`tests/test_search.py`, quasi tutto con un addestramento finto (metriche inventate ma
deterministiche, senza training):

- 768 addestramenti di ricerca, unici, ognuno con le configurazioni giuste; il genitore di
  B0 viene cercato anche se si chiede solo B0;
- regole di scelta: ordine e spareggi, run divergenti esclusi, media dei 4 seed, seed
  divergente nella riesecuzione, riesecuzione mancante;
- turno intero: righe per configurazione (ricerca, 9 riesecuzioni, 5 finali con i parametri
  della vincente), B0 con λ = 0 e B0+L2 con λ > 0, test caricato una volta dopo tutti gli
  addestramenti sul training, curve solo per B1 e CT;
- ogni configurazione sceglie con il proprio predittore, anche con gli addestramenti condivisi;
- ripresa: un secondo avvio non addestra nulla e non carica il test; un turno interrotto
  durante la riesecuzione o durante la stima finale finisce uguale a uno senza interruzioni;
- run divergenti salvati con metriche vuote e mai scelti; nessuna vincente → nessun run
  finale e test mai caricato; le 3 migliori tutte con un seed divergente → nessuna vincente;
- pareggi: due balanced accuracy uguali (392/400 corretti su 10 classi × 40) che differiscono
  nell'ultima cifra del float vanno allo spareggio sulla loss;
- arresto durante la scrittura di una curva o della riga che la segue: la ripresa finisce
  uguale a un turno senza interruzioni, curve comprese; la somma dei `seconds` è il tempo di
  tutti gli addestramenti;
- dopo una modifica della griglia la ripresa si ferma con un errore chiaro;
- controlli del commit (file non tracciati compresi, su un repository temporaneo; copia senza
  Git solo con `--no-git`) e delle cartelle (tipo e commit);
- prova con il training vero su un disegno ridotto (B1 e CT, 3 combinazioni).

Prova dei test (04/12, script fuori dal repository): 10 errori introdotti apposta in
`search.py`, uno alla volta (test caricato prima della scelta, spareggio invertito, scelta sul
solo seed 100, run divergenti accettati, genitore di B0 non cercato, curve per tutte le
configurazioni, predittore sbagliato, 4 seed finali invece di 5, ...). I test ne trovano 9. Il
decimo, la chiave degli addestramenti identici senza la distinzione training / training +
validazione, non cambia nulla: i seed finali (0-4) sono diversi da quelli della scelta
(100-103) e gli addestramenti salvati si svuotano prima della stima finale.

Seconda prova dei test (05/12, script fuori dal repository): i 10 errori corretti dopo la code
review (spareggio senza arrotondamento, riga prima della curva, `seconds` ripetuto, nessun
controllo delle righe fuori griglia, commit della cartella non controllato, copia senza Git
accettata, `--no-git` accettato con Git, file non tracciati ignorati, curve a 4 decimali, testo
di SE+SWA nel YAML), reintrodotti uno alla volta: i test li trovano tutti.

Prove a mano (05/12, script fuori dal repository): Ctrl-C con lo script vero su Python 3.14 e
con lo stesso schema su Python 3.12 e 3.13, uscita in meno di un secondo con codice 130 e
nessun processo rimasto; un addestramento con tutti i predittori su `mps` (GPU del Mac).

Divergenze su `digits` (05/12, script fuori dal repository, turno 0 di `digits`): i 768
addestramenti della ricerca, ciascuno con i seed 100-103 (3072 run, 16 minuti con 8 processi).
**Nessun run diverge**, anche con learning rate 0,1 e momentum 0,9; tutte le 20 configurazioni
hanno una vincente. Le 3 migliori usano learning rate 0,1 e momentum 0,9 in 42 casi su 60: le
combinazioni scelte stanno vicino al limite di stabilità. Nei piloti su `fake_fold` diverge 1
addestramento su 128 con quei parametri e senza BN, nessuno nella riesecuzione. Con quel tasso,
e supponendo i run indipendenti, il caso "le 3 migliori hanno tutte un seed divergente" ha una
probabilità di circa lo 0,5% di capitare almeno una volta nei 400 casi (configurazione, turno)
dell'esperimento (stima, non misura). I dati veri possono comportarsi diversamente (cnae-9 ha
856 feature sparse) e non si provano prima del congelamento.

`tests/test_hyperparameters.py`: il file YAML coincide con il codice e riporta i valori della
proposta (6 livelli, Dropout dopo il 2° e il 4°, combinazioni di B0, B1, CT e CT-L2, epoche di
SE e SE+SWA, validazione nella parte (i + 1) mod 5), scritti a mano nel test.

### Pilota (04/12/2026, Apple M2, un processo)

`python scripts/run_experiments.py --fake --datasets credit-g --folds 0`, disegno completo su
dati casuali con le dimensioni di credit-g; codice della fase 3 non ancora salvato (`-dirty`,
ammesso solo per il pilota).

- **8,6 minuti**, 990 addestramenti: 768 di ricerca, 132 riesecuzioni, 90 finali. Sono 58 in
  meno dei 1048 previsti per turno, perché gli addestramenti identici tra configurazioni si
  fanno una volta.
- 1432 righe: 1152 di ricerca, 180 di riesecuzione (9 per configurazione), 100 finali (5 per
  configurazione). Tutte le 20 configurazioni hanno una vincente.
- Un addestramento della ricerca diverge (lr 0,1, momentum 0,9, λ = 0, 256 unità, senza
  regolarizzatori): 3 righe con metriche vuote (B1, B1+SE, B1+SWA), mai scelte.
- Balanced accuracy di test tra 0,47 e 0,52 per tutte le configurazioni: con etichette casuali
  è quella di un classificatore a caso, come deve essere.
- Spazio: 0,6 MB di righe e 0,7 MB di curve per questo turno; per i 20 turni circa 13 e 14 MB
  non compressi (stima). Da controllare per lo zip della consegna (di solito al massimo 5 MB).

### Pilota dopo le correzioni della code review (05/12/2026, Apple M2, 2 processi)

`python scripts/run_experiments.py --fake --datasets credit-g credit-g --folds 0 1 --jobs 2`
(il dataset ripetuto apposta: i compiti sono 2, non 4); codice non ancora salvato (`-dirty`).

- **10,4 minuti** per i due turni in parallelo (10,2 e 10,3 minuti ciascuno, contro 8,6 da solo
  il 04/12); 996 e 978 addestramenti, 1432 righe per turno, tutte le 20 configurazioni con una
  vincente in entrambi i turni.
- Somma dei `seconds` per turno: 10,2 e 10,3 minuti, cioè il tempo vero; le righe con
  `seconds` > 0 sono tante quanti gli addestramenti.
- Curve: una per ogni riga di ricerca e riesecuzione di B1 e CT. In ogni riga: commit, `cpu`,
  PyTorch 2.15.0.
- Lo stesso comando rilanciato non addestra nulla (3,7 secondi). Senza `--fake` lo script si
  ferma per il codice `-dirty`; `--no-git` è rifiutato dove c'è Git; `--device gpu` è rifiutato.
- Spazio: 0,64 MB di righe e 0,71 MB di curve per turno, come il 04/12.

## 7. Limiti e punti aperti

- Su GPU alcuni risultati non sono deterministici: un run ripreso su un'altra macchina può
  differire di poco. Il dispositivo è scritto in ogni riga.
- Il controllo del commit per cartella vale per i risultati veri; nel pilota (`--fake`) un run
  già salvato non si rifà anche se il codice è cambiato.
- Il ramo `feature/analysis` (`selection.py`) ha una regola di scelta propria, diversa da
  `select_winner`: media solo sui seed non divergenti, una vincente sempre, spareggio
  sull'ordine delle stringhe. Al merge l'analisi deve usare `search.select_winner` sulle righe
  di `results.load_selection_rows` (una sola regola) e accettare i turni senza vincente e i run
  finali divergenti previsti da [decisions.md](decisions.md).

## 8. XGBoost (`xgb.py`)

Riferimento per il confronto con il nostro MLP sugli stessi test ([proposal.md](proposal.md),
"XGBoost con il nostro protocollo"; scelte in [decisions.md](decisions.md), 04/12 e 05/12).

### Procedura (`xgb.run_fold`)

1. **Ricerca** (seed 100): le 18 combinazioni di `learning_rate` {0,03; 0,1; 0,3} ×
   `max_depth` {3; 6; 10} × `n_estimators` {100; 300}, sul training, valutate sulla
   validazione.
2. **Scelta**: balanced accuracy di validazione (a 10 decimali), poi log-loss pesata minore,
   poi ordine della griglia. Nessuna riesecuzione: senza campionamento il risultato non
   dipende dal seed.
3. **Stima finale** (seed 0): la vincente su training + validazione, valutata sul test, che si
   carica solo dopo la scelta.

Righe in `raw/<dataset>/XGB/fold<k>.jsonl` ([results.md](results.md)), senza curve. Ripresa e
controllo della griglia come per l'MLP. Parametri fissi e griglia anche in
`hyperparameters-setting.yaml`.

| Funzione | Cosa fa |
| --- | --- |
| `run_fold(root, dataset, fold, load, train, commit, log)` | protocollo di un turno; restituisce un `FoldSummary` |
| `train_run(data, params, seed)` | un addestramento, valutato su training e su `X_eval` |
| `select_winner(rows)` | la vincente della ricerca |
| `sample_weights(data)`, `log_probabilities(model, X, n_classes)`, `evaluate(...)` | pesi degli esempi, log-probabilità dai margini, metriche dell'MLP |
| `check_run`, `make_record`, `check_saved_rows` | controllo e scrittura delle righe |

### Scelte e motivazioni

| Scelta | Motivazione |
| --- | --- |
| Un run per combinazione e uno finale per turno | XGBoost senza campionamento è deterministico (verifica qui sotto) |
| Pesi degli esempi = pesi di classe N / (K · n_c) del training | come la cross-entropy pesata dell'MLP; sommano a N, quindi `reg_lambda` e `min_child_weight` restano sulla loro scala |
| Metriche con `train.metrics`, log-probabilità dai margini (log-softmax in float64) | stessa balanced accuracy e stessa loss dell'MLP; `log(predict_proba)` darebbe una loss infinita per una probabilità arrotondata a 0 |
| `tree_method="hist"`, un thread; campionamento e regolarizzazione degli alberi scritti in `FIXED` con i valori di default di XGBoost 3.4.1; gli altri parametri al default | un thread per processo come l'MLP; nessun campionamento di righe o colonne, nessun early stopping (come l'XGBoost principale del paper); una nuova versione di XGBoost non può cambiare i valori scritti, e un test li confronta con i default |
| XGBoost prima dell'MLP nello stesso compito | stesso processo e stessa cartella; l'ordine non cambia i risultati (file diversi) |
| XGBoost caricato prima di PyTorch; XGBoost solo con PyTorch su un thread | sul Mac le due librerie usano OpenMP diversi: con PyTorch caricato prima XGBoost va in segmentation fault; con PyTorch su più thread la prima operazione parallela dopo XGBoost si blocca. `regabl/__init__.py` carica XGBoost per primo (se manca, il resto del pacchetto funziona); `xgb.py` rifiuta di partire se in `sys.modules`, che conserva l'ordine degli import, PyTorch viene prima di XGBoost; `train_run` controlla i thread |

### Verifiche e risultati

`tests/test_xgb.py`:

- griglia e controllo delle righe (valori, ordine, fasi, seed);
- con seed e thread diversi le predizioni sono identiche bit per bit (binario e
  multiclasse); con `subsample` 0,5 il seed le cambia (controllo del test); nessun
  campionamento nella configurazione di XGBoost;
- pesi = pesi di classe, somma N; log-probabilità uguali a `predict_proba` e finite anche con
  margini estremi; loss e balanced accuracy uguali alle definizioni dell'MLP; senza pesi le
  metriche cambiano;
- spareggi (loss, ordine della griglia, rumore nell'ultima cifra);
- turno intero con un addestramento finto: 18 run di ricerca, test caricato una volta dopo la
  scelta, una riga finale con la vincente; ripresa senza nuovi addestramenti e senza righe
  perse dopo un'interruzione; riga fuori griglia; nessuna vincente se nessun run è valido;
- righe lette da `load_all` insieme a quelle dell'MLP, senza effetto sulla selezione dell'MLP;
- turno intero con XGBoost vero (griglia ridotta); `--models xgb` dello script;
- parametri di `FIXED` usati davvero e uguali ai default della libreria;
- ordine degli import letto da `sys.modules`; sul Mac `xgb.py` rifiutato dopo PyTorch (anche
  con `import torch, xgboost` prima di `regabl`), accettato nell'ordine inverso; senza XGBoost
  `data`, `results` e `search` si importano e `xgb.py` no; addestramento rifiutato con PyTorch
  su più thread.

Prova dei test con 17 errori introdotti apposta in `xgb.py`, uno alla volta (script fuori dal
repository): 16 presi. Quello mancato (scegliere tra tutte le righe invece che tra quelle di
ricerca) non cambia il comportamento, perché le righe finali non hanno validazione.

Prove fuori dal repository (05/12/2026, Apple M2, xgboost 3.4.1, torch 2.15.0):

- **Determinismo su `digits`** (learning rate 0,1, profondità 6, 300 alberi, pesi di classe):
  seed 0 e 123, 1 e 8 thread, probabilità di test identiche bit per bit; con `subsample` 0,8 i
  due seed danno probabilità diverse fino a 0,24.
- **XGBoost impara su `digits`**: balanced accuracy di validazione tra 0,914 e 0,961 sulle 18
  combinazioni, di training almeno 0,985.
- **MLP invariato**: un run di B1 e uno di CT su `fake_fold` danno metriche e curve identiche
  bit per bit con il codice del commit 2baaef1 (senza XGBoost) e con quello attuale (XGBoost
  caricato per primo).
- **Crash e blocco sul Mac**, riprodotti: `import torch, xgboost` e un addestramento danno
  segmentation fault; con PyTorch su più thread, `torch.log_softmax` dopo un addestramento di
  XGBoost resta bloccato. Nell'ordine inverso e con un thread nessun problema.

### Pilota (05/12/2026, Apple M2, 4 processi)

`python scripts/run_experiments.py --fake --models xgb --folds 0 --jobs 4`, codice non ancora
salvato (`-dirty`).

| Dataset | Forma del training | Ricerca (18 run) | Run finale | Test |
| --- | --- | --- | --- | --- |
| credit-g | 600 × 20, 2 classi | 3 s | < 1 s | 0,465 |
| phoneme | 3242 × 5, 2 classi | 2 s | < 1 s | 0,510 |
| mfeat-factors | 1200 × 216, 10 classi | 5,1 min | 10 s | 0,098 |
| cnae-9 | 648 × 856, 9 classi | 10,8 min | 37 s | 0,130 |

- 11,5 minuti in tutto (il turno più lungo, cnae-9); 19 righe per turno, una vincente in
  ognuno; 30 kB di righe per i 4 turni.
- Balanced accuracy di test al livello del caso (1/2, 1/10, 1/9): con etichette casuali è
  quella giusta.
- Stessi tempi con un processo solo (misura precedente: 2,7 s, 1,8 s, 299 s, 642 s per la
  ricerca).
- Per i 5 turni, con un processo: circa 0,4 ore su mfeat-factors e 1 ora su cnae-9, contro
  1,7 e 1,2 ore dell'MLP ([model.md](model.md), "Tempi"); in tutto circa +1,4 ore di calcolo
  sulle 7,9 dell'MLP (stima dai tempi qui sopra).

**Con l'MLP negli stessi processi** (05/12/2026, Apple M2, 2 processi):
`python scripts/run_experiments.py --fake --datasets credit-g --folds 0 1 --jobs 2`, entrambi
i modelli.

- 9,8 minuti; in ogni turno prima XGBoost (19 righe, 3 s), poi l'MLP (1432 righe; 996 e 978
  addestramenti, come nel pilota del 05/12 della sezione 6), senza blocchi.
- Le 2864 righe dell'MLP hanno metriche identiche a quelle di quel pilota (codice del commit
  f29403d con le correzioni della code review, senza XGBoost).
- Lo stesso comando rilanciato non addestra nulla (3,9 secondi).

### Limiti

- Tempi misurati con etichette casuali: gli alberi crescono fino alla profondità massima, e
  le feature continue usano tutti i 256 bin. Con i dati veri (cnae-9 ha feature sparse) il
  tempo è probabilmente minore; non verificato prima del congelamento.
- Crash e blocco con OpenMP visti solo sul Mac; su Linux (Colab) non provato: va controllato
  con il pilota su Colab prima dei run veri.
- Griglia molto più piccola dello spazio cercato dal paper e codifica one-hot invece di
  quella ordinale: il confronto vale per questa configurazione di XGBoost
  ([proposal.md](proposal.md), "XGBoost con il nostro protocollo" e "Limiti").
