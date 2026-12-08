# Formato dei risultati

Codice: `src/regabl/results.py` (file e metriche), `src/regabl/experiments.py` (disegno degli
esperimenti), `src/regabl/xgb.py` (righe di XGBoost). Test: `tests/test_results.py`,
`tests/test_experiments.py`, `tests/test_xgb.py`. Ultimo aggiornamento: 05/12/2026.

## 1. Scopo

Formato unico con cui il codice di training scrive i risultati e quello di analisi li legge.
Si usa JSON Lines: pochi file, una riga per run, ripresa dopo un'interruzione.

## 2. File

    <root>/raw/<dataset>/<config>/fold<k>.jsonl      metriche
    <root>/curves/<dataset>/<config>/fold<k>.jsonl   curve di apprendimento
    <root>/raw/<dataset>/XGB/fold<k>.jsonl           metriche di XGBoost (nessuna curva)

`<root>` è `results` in locale o la cartella su Drive in Colab. Il file `<root>/DATA_KIND` dice
se i risultati sono veri (con il commit) o del pilota ([search.md](search.md)).
**Un solo processo alla volta può scrivere in un file.**

## 3. Interfaccia

    from regabl import results as res

    done = res.done_keys(root, dataset, config, fold)
    if res.run_key(phase, seed, params) not in done:
        ...  # training
        record = res.make_record(dataset, config, fold, phase, seed, params,
                                 train={"bacc": ..., "loss": ...},
                                 val={"bacc": ..., "loss": ...},
                                 seconds=..., device=...)
        res.append_record(root, record)
        res.append_curve(root, record, history)   # solo B1 e CT, search e rerun

| Funzione | Uso |
| --- | --- |
| `make_record` | crea e controlla una riga; aggiunge il commit |
| `append_record` | la aggiunge al file |
| `done_keys`, `run_key` | saltare i run già fatti |
| `load_selection_rows` | righe `search` e `rerun` di una configurazione (mai il test) |
| `load_all` | tutti i risultati in un DataFrame, MLP e XGBoost, con le colonne trovate nei file (i parametri di un modello sono vuoti nelle righe dell'altro) |
| `check_metrics`, `plain` | controllo delle metriche e valori Python semplici, usati anche da `xgb.make_record` |
| `append_curve`, `read_curves` | curve per epoca |

## 4. Campi

| Campo | Contenuto |
| --- | --- |
| `schema` | versione del formato (1) |
| `dataset`, `config`, `fold` | posizione del run |
| `phase`, `seed` | vedi sotto |
| `params` | MLP: `lr`, `momentum`, `weight_decay`, `units`, `dropout`, `mixup_alpha` (`null` se non usato); XGBoost: `learning_rate`, `max_depth`, `n_estimators` |
| `train`, `val`, `test` | almeno `bacc` e `loss` (ammesse altre metriche), oppure `null` |
| `seconds` | durata dell'addestramento, contata una volta: 0 nelle altre righe dello stesso addestramento (configurazioni con lo stesso training); la somma dà il tempo di calcolo |
| `commit`, `device`, `torch` | versione del codice (`-dirty` con modifiche non salvate o file non tracciati, `unknown` senza Git), dispositivo, versione di PyTorch (assente nelle righe del 04/12) |
| `xgboost` | solo nelle righe di XGBoost (`config` = `XGB`, `device` = `cpu`), al posto di `torch`: versione di XGBoost |

| `phase` | Seed | Addestrato su | `train` | `val` | `test` |
| --- | --- | --- | --- | --- | --- |
| `search` | 100 | training | sì | sì | `null` |
| `rerun` (3 migliori) | 101-103 | training | sì | sì | `null` |
| `final` | 0-4 | training + validazione | sì | `null` | sì |

XGBoost ha solo `search` (seed 100, le 18 combinazioni) e `final` (seed 0, una riga per
turno): senza campionamento il seed non cambia il risultato ([search.md](search.md), sezione 8).

Curve: `train_loss`, `train_bacc`, `val_loss`, `val_bacc`, un valore per epoca, con 4 cifre
significative (`CURVE_DIGITS`): servono solo per i grafici, e le loss piccole non diventano 0.

## 5. Regole per il training

- **Configurazioni** (definite in `experiments.py`): `B0`, `B0+L2`, `B1`, `B1+DO`, `B1+BN`,
  `B1+SE`, `B1+SWA`, `B1+MU`, `B0+DO`, `B0+BN`, `B0+SE`, `B0+SWA`, `B0+MU`, `CT`, `CT-DO`,
  `CT-BN`, `CT-SE`, `CT-SWA`, `CT-MU`, `CT-L2`.
- **Parametri:** solo valori di `GRID`, o della griglia del dataset (`DATASET_GRIDS`, `EXCLUDED`:
  credit-g e phoneme, [decisions.md](decisions.md), 08/12); `grid(config, dataset)` dà le
  combinazioni di una configurazione in un ordine fisso, che decide gli spareggi esatti nella
  selezione.
- **B0, B0+L2 e B0+X** (`SEARCH_FROM`): i run `search` non si ripetono. Sono quelli di B1 e
  B1+X con i parametri ammessi dalla propria griglia (`weight_decay` 0 per B0 e B0+X, > 0 per
  B0+L2). `rerun` e `final` si scrivono sotto il proprio nome.
- **Metriche:** balanced accuracy come frazione; `loss` = cross-entropy pesata, calcolata
  a fine training senza Dropout né Mix-Up.
- **SE e SWA:** metriche del predittore finale. Due configurazioni che differiscono solo per
  SE e SWA si addestrano allo stesso modo (`same_training`): un addestramento scrive la riga
  di ciascuna, sotto la propria configurazione.

### Se cambiano gli esperimenti

Si modifica solo `experiments.py`; `results.py` e il formato dei file restano uguali. Un
parametro nuovo manca nelle righe salvate prima: in lettura vale `None`, o il valore in
`PARAM_DEFAULTS` (`numeric` = `standard`, [decisions.md](decisions.md), 08/12).

| Cambiamento | Dove |
| --- | --- |
| nuovo regolarizzatore | `REGULARIZERS` (nome e parametro, o `None`) e `GRID` per il parametro; entra in `B0+X`, `B1+X`, `CT`, `CT-X` |
| nuova o diversa configurazione | `CONFIGS` (e `SEARCH_FROM` se riusa run di un'altra) |
| valori delle griglie | `GRID` |
| altri seed, quante combinazioni si ripetono | `PHASE_SEEDS`, `RERUN_TOP` |
| nuovo iperparametro comune | `BASE_PARAMS` |
| nuova metrica | niente da cambiare: basta aggiungerla a `train`, `val`, `test` |
| nuovo dataset | `data.py` (`TASK_IDS`, `EXPECTED_SHAPES`) e `scripts/make_splits.py` |

Attenzione:

- aggiungere un regolarizzatore a `REGULARIZERS` cambia il cocktail: i run `CT` già fatti
  non sarebbero più confrontabili e andrebbero in una cartella diversa;
- un run è riconosciuto dai parametri usati: rinominare un parametro, o dare un valore a
  uno prima assente (anche un default), fa considerare nuovi i run già fatti;
- dopo un cambiamento al disegno i run già fatti vanno in un'altra cartella: `search.py` si
  ferma se trova righe fuori dalla griglia attuale ([search.md](search.md));
- i cambiamenti al disegno vanno registrati in [decisions.md](decisions.md); dopo il
  congelamento vanno anche dichiarati.

## 6. Scelte

| Scelta | Motivazione |
| --- | --- |
| JSON Lines | meno file di un JSON per run; campi annidati; un'interruzione perde al massimo una riga |
| Disegno in `experiments.py`, file in `results.py` | gli esperimenti possono cambiare senza toccare il formato |
| Controlli in `make_record` | errori di nomi, fasi, percentuali o parametri emergono subito |
| Chiave del run: `phase`, `seed`, parametri non `null` | ripresa; se duplicata vale l'ultima riga |
| Righe non valide saltate con avviso | un file interrotto resta leggibile |
| `loss` e `bacc` non finite salvate come `null` | JSON non ammette NaN; un run divergente resta registrato ([model.md](model.md)) |

## 7. Verifiche e risultati

`tests/test_results.py` copre: scrittura e rilettura, duplicati, riga troncata, parametri
incoerenti con la configurazione o fuori griglia, regole delle fasi, riuso di B1 per B0 e
B0+L2, tabella complessiva, curve e cifre significative (una loss piccola non diventa 0),
versione di PyTorch nella riga, aggiunta di un regolarizzatore e metriche
extra.

`tests/test_experiments.py` controlla il disegno contro `proposal.md`: combinazioni per
configurazione, totale di 28.640 addestramenti (20.960 condividendo quelli che differiscono
solo per SE e SWA), le griglie di credit-g e phoneme (35.880 addestramenti in tutto), validità e ordine delle griglie, regole di `weight_decay`, valori fuori
griglia, errore chiaro per un parametro senza valori in `GRID`, riuso delle ricerche,
`same_training`.

Versione attuale (05/12/2026, Apple M2, macOS, Python 3.14.4, versioni in
`requirements.txt`): `pytest` 160 superati e 4 saltati (tutta la suite, fasi 1-4, dopo la code review della fase 4); `RUN_OPENML_TESTS=1 pytest tests/test_data.py` 19 superati
(04/12). Prova a mano: con un valore di learning rate in più, i test
dei conteggi falliscono come atteso.

Versione precedente (30/11/2026, portatile Linux, Python 3.12.3): `pytest` 32 superati e
4 saltati; prova di integrazione con dati reali di credit-g riuscita (riga salvata,
riletta e saltata al secondo avvio).

## 8. Limiti e punti aperti

- Nessun blocco contro due processi che scrivono nello stesso file.
- Provato con il training del progetto solo nel pilota su `fake_fold` ([search.md](search.md),
  sezione "Pilota"); non ancora con i dati veri né su Google Drive.
