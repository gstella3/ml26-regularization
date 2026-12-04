# Formato dei risultati

Codice: `src/regabl/results.py` (file e metriche), `src/regabl/experiments.py` (disegno degli
esperimenti). Test: `tests/test_results.py`, `tests/test_experiments.py`. Ultimo aggiornamento:
04/12/2026.

## 1. Scopo

Formato unico con cui il codice di training scrive i risultati e quello di analisi li legge.
Si usa JSON Lines: pochi file, una riga per run, ripresa dopo un'interruzione.

## 2. File

    <root>/raw/<dataset>/<config>/fold<k>.jsonl      metriche
    <root>/curves/<dataset>/<config>/fold<k>.jsonl   curve di apprendimento

`<root>` è `results` in locale o la cartella su Drive in Colab.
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
| `load_all` | tutti i risultati in un DataFrame, con le colonne trovate nei file |
| `append_curve`, `read_curves` | curve per epoca |

## 4. Campi

| Campo | Contenuto |
| --- | --- |
| `schema` | versione del formato (1) |
| `dataset`, `config`, `fold` | posizione del run |
| `phase`, `seed` | vedi sotto |
| `params` | oggi `lr`, `momentum`, `weight_decay`, `units`, `dropout`, `mixup_alpha` (`null` se non usato) |
| `train`, `val`, `test` | almeno `bacc` e `loss` (ammesse altre metriche), oppure `null` |
| `seconds`, `commit`, `device` | durata, versione del codice (`-dirty` se ci sono modifiche non salvate), dispositivo |

| `phase` | Seed | Addestrato su | `train` | `val` | `test` |
| --- | --- | --- | --- | --- | --- |
| `search` | 100 | training | sì | sì | `null` |
| `rerun` (3 migliori) | 101-103 | training | sì | sì | `null` |
| `final` | 0-4 | training + validazione | sì | `null` | sì |

Curve: `train_loss`, `train_bacc`, `val_loss`, `val_bacc`, un valore per epoca, arrotondato a
4 decimali (`CURVE_DECIMALS`): servono solo per i grafici.

## 5. Regole per il training

- **Configurazioni** (definite in `experiments.py`): `B0`, `B0+L2`, `B1`, `B1+DO`, `B1+BN`,
  `B1+SE`, `B1+SWA`, `B1+MU`, `B0+DO`, `B0+BN`, `B0+SE`, `B0+SWA`, `B0+MU`, `CT`, `CT-DO`,
  `CT-BN`, `CT-SE`, `CT-SWA`, `CT-MU`, `CT-L2`.
- **Parametri:** solo valori di `GRID`; `grid(config)` dà le combinazioni di una
  configurazione in un ordine fisso, che decide gli spareggi esatti nella selezione.
- **B0, B0+L2 e B0+X** (`SEARCH_FROM`): i run `search` non si ripetono. Sono quelli di B1 e
  B1+X con i parametri ammessi dalla propria griglia (`weight_decay` 0 per B0 e B0+X, > 0 per
  B0+L2). `rerun` e `final` si scrivono sotto il proprio nome.
- **Metriche:** balanced accuracy come frazione; `loss` = cross-entropy pesata, calcolata
  a fine training senza Dropout né Mix-Up.
- **SE e SWA:** metriche del predittore finale. Due configurazioni che differiscono solo per
  SE e SWA si addestrano allo stesso modo (`same_training`): un addestramento scrive la riga
  di ciascuna, sotto la propria configurazione.

### Se cambiano gli esperimenti

Si modifica solo `experiments.py`; `results.py` e il formato dei file restano uguali.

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
- i cambiamenti al disegno vanno registrati in [decisions.md](decisions.md); dopo il
  congelamento vanno anche dichiarati.

## 6. Scelte

| Scelta | Motivazione |
| --- | --- |
| JSON Lines | meno file di un JSON per run; campi annidati; un'interruzione perde al massimo una riga |
| Disegno in `experiments.py`, file in `results.py` | gli esperimenti possono cambiare senza toccare il formato |
| Controlli in `make_record` | errori di nomi, fasi, percentuali o parametri emergono subito |
| Chiave del run: `phase`, `seed`, parametri non `null` | ripresa; un parametro nuovo non invalida i run vecchi; se duplicata vale l'ultima riga |
| Righe non valide saltate con avviso | un file interrotto resta leggibile |
| `loss` e `bacc` non finite salvate come `null` | JSON non ammette NaN; un run divergente resta registrato ([model.md](model.md)) |

## 7. Verifiche e risultati

`tests/test_results.py` copre: scrittura e rilettura, duplicati, riga troncata, parametri
incoerenti con la configurazione o fuori griglia, regole delle fasi, riuso di B1 per B0 e
B0+L2, tabella complessiva, curve e arrotondamento, aggiunta di un regolarizzatore e metriche
extra.

`tests/test_experiments.py` controlla il disegno contro `proposal.md`: combinazioni per
configurazione, totale di 28.640 addestramenti (20.960 condividendo quelli che differiscono
solo per SE e SWA), validità e ordine delle griglie, regole di `weight_decay`, valori fuori
griglia, errore chiaro per un parametro senza valori in `GRID`, riuso delle ricerche,
`same_training`.

Versione attuale (04/12/2026, Apple M2, macOS, Python 3.14.4, versioni in
`requirements.txt`): `pytest` 95 superati e 4 saltati (tutta la suite, con la fase 2); `RUN_OPENML_TESTS=1 pytest
tests/test_data.py` 19 superati. Prova a mano: con un valore di learning rate in più, i test
dei conteggi falliscono come atteso.

Versione precedente (30/11/2026, portatile Linux, Python 3.12.3): `pytest` 32 superati e
4 saltati; prova di integrazione con dati reali di credit-g riuscita (riga salvata,
riletta e saltata al secondo avvio).

## 8. Limiti e punti aperti

- Nessun blocco contro due processi che scrivono nello stesso file.
- Non ancora provato con il training del progetto né su Google Drive.
- La demo (`run_experiments.py`) non usa questo formato.
