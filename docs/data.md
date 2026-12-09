# Dati, split e preprocessing

Codice: `src/regabl/data.py`. Test: `tests/test_data.py`. Ultimo aggiornamento: 29/11/2026.

## 1. Scopo

Fornire al training i dati di un turno, già divisi e preprocessati, senza passaggio di
informazione da validazione o test verso l'addestramento attraverso le statistiche.

## 2. Dataset

| Dataset | Task OpenML | Istanze | Feature in ingresso | Classi | Distribuzione |
| --- | --- | --- | --- | --- | --- |
| credit-g | 233088 | 1000 | 20 | 2 | 700 / 300 |
| phoneme | 233103 | 5404 | 5 | 2 | 3818 / 1586 |
| mfeat-factors | 233093 | 2000 | 216 | 10 | 200 per classe |
| cnae-9 | 233108 | 1080 | 856 | 9 | 120 per classe |
| adult | 233099 | 48842 | 14 | 2 | 37155 / 11687 |
| bank-marketing | 233110 | 45211 | 16 | 2 | 39922 / 5289 |

I task ID sono quelli della Tabella 9 di Kadra et al. (2021). La distribuzione delle
classi è quella riportata nella proposta di progetto.
I dataset sono stati scelti conoscendo i risultati del paper; adult e bank-marketing sono
stati aggiunti il 09/12 ([decisions.md](decisions.md)).

## 3. Interfaccia

    load_fold(dataset, fold, final=False, numeric="standard") -> FoldData
    fake_fold(dataset="credit-g", fold=0, final=False, numeric="standard") -> FoldData

| Argomento | Valori |
| --- | --- |
| `dataset` | `credit-g`, `phoneme`, `mfeat-factors`, `cnae-9`, `adult`, `bank-marketing` |
| `fold` | 0-4 |
| `final` | `False`: training / validazione. `True`: training + validazione / test |
| `numeric` | trasformazione delle numeriche (`NUMERIC`): `standard` o `quantile` (sezione 4.3) |

| Campo di `FoldData` | Tipo e forma |
| --- | --- |
| `X_train` | float32, (n_train, n_features) |
| `y_train` | int64, valori 0..K-1 |
| `X_eval` | float32, (n_eval, n_features) |
| `y_eval` | int64 |
| `class_weights` | float32, (K,) |
| `n_features`, `n_classes` | int |

Il preprocessing di ogni (`dataset`, `fold`, `final`, `numeric`) viene calcolato una volta per processo
e tenuto in memoria; ogni chiamata restituisce copie nuove dei tensori, quindi le modifiche
sul posto non si propagano. La grid search deve comunque chiamare `load_fold` una volta per
turno e riusare il risultato (anche per il trasferimento su GPU).

I tensori sono su CPU. `n_features` può cambiare tra turni e tra i due valori di `final`.

`fake_fold` usa feature gaussiane ed etichette casuali bilanciate, con le dimensioni del
dataset indicato. Serve a sviluppare il training senza rete: le accuratezze non hanno significato.

## 4. Procedura

### 4.1 Caricamento (`load_raw`)

- Target: `default_target_attribute` del dataset OpenML, come nel codice degli autori.
- Etichette codificate in 0..K-1, nell'ordine delle loro rappresentazioni testuali.
- Controllo di istanze, feature e classi contro i valori attesi; errore se differiscono.
- Risultato tenuto in memoria (`lru_cache`): non va modificato dal chiamante.

### 4.2 Split (`assign_parts`, `load_splits`, `split_indices`)

Ogni esempio è assegnato una volta sola a una di 5 parti con
`StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`, tramite
`python scripts/make_splits.py`. L'assegnazione è salvata in `splits/<dataset>.csv`
(colonne `part`, `label`; una riga per esempio) e le versioni usate in `splits/info.json`.
I file vanno in Git: `load_fold` li legge e non li rigenera, e si ferma se mancano o se le
etichette non coincidono con i dati scaricati. Il controllo sulle etichette non rileva
uno scambio di righe della stessa classe. Nel turno *i*:
test = parte *i*, validazione = parte (*i* + 1) mod 5, training = le altre tre
(circa 60/20/20). Ogni esempio è nel test in un solo turno. Gli split non dipendono dal
seed di addestramento.

### 4.3 Preprocessing (`preprocess`)

Le statistiche si calcolano solo su `X_train` (con `final=True`: training + validazione)
e si applicano a entrambi gli insiemi.

1. Numeriche: imputazione con la mediana (0 se la colonna è tutta mancante), rimozione
   delle colonne costanti, poi secondo `numeric`: standardizzazione (`standard`, deviazione
   standard con `ddof=0`) oppure trasformazione nei quantili di una normale (`quantile`:
   `QuantileTransformer` di scikit-learn, al più 1000 quantili, senza sottocampionamento).
   `numeric` è un parametro della griglia di credit-g e phoneme, scelto sulla validazione
   ([decisions.md](decisions.md), 08/12); negli altri casi `standard`.
2. Categoriche: mancanti come categoria `!missing!`, poi one-hot; una categoria non vista
   in addestramento diventa un vettore di zeri; rimozione delle colonne costanti.
   **I valori restano 0/1.**
3. Concatenazione (prima le numeriche, poi le one-hot) e conversione in float32.

### 4.4 Pesi di classe

`w_k = N / (K * N_k)`, calcolati su `y_train`. Con classi bilanciate valgono 1.
L'uso nella loss spetta al codice di training.

## 5. Scelte e motivazioni

| Scelta | Motivazione | Rispetto al paper / codice autori |
| --- | --- | --- |
| 5 turni a rotazione | stimare la variabilita' tra split | paper: una sola split, seed 11 |
| Stratificazione | proporzioni delle classi in ogni parte | il codice autori stratifica il test |
| Mediana per le numeriche | come il paper | uguale |
| `!missing!` + one-hot | come il codice autori | uguale come principio |
| Rimozione delle costanti | non portano informazione; evita divisioni per zero | non trovata in paper o file esaminato |
| Standardizzare solo le numeriche | evita valori grandi per categorie rare; one-hot leggibili | comportamento interno degli autori non verificato |
| Split salvati in file | stessi split per tutti, indipendenti dalla versione di scikit-learn | non applicabile |

Date delle scelte fissate: [decisions.md](decisions.md).

Del codice degli autori è stato esaminato solo il file con `get_data` e gli aggiornamenti
dello spazio di ricerca, non l'implementazione interna di Auto-PyTorch.

## 6. Verifiche e risultati

### Test automatici

Coprono: partizione e stratificazione degli split; ogni esempio testato una volta;
salvataggio e controllo dei file di split; standardizzazione delle numeriche, one-hot
binarie e assenza di NaN; nessuna influenza di validazione e test sui dati di
addestramento; composizione del caso `final`; categorie non viste; pesi di classe;
argomenti non validi; interfaccia di `fake_fold`. Con `RUN_OPENML_TESTS=1` anche il
caricamento reale dei sei dataset.

    pytest tests/test_data.py
    RUN_OPENML_TESTS=1 pytest tests/test_data.py

### Esito (29 novembre 2026, versione attuale)

Portatile Linux, Python 3.12.3, pytest 9.2.0. Split creati con scikit-learn
1.9.1 e numpy 2.5.4 (`split_seed` = 0).

- `pytest`: 16 superati (15 su `data.py`, 1 sulla demo), 4 saltati;
- `RUN_OPENML_TESTS=1 pytest tests/test_data.py`: 19 su 19 superati.

Sui dati reali il test automatico copre il turno 0, con `final` falso e vero: numero di
classi atteso e nessun valore mancante o infinito.

### Dimensioni dopo il preprocessing (turno 0, `final=False`)

| Dataset | Feature in ingresso | X_train | X_eval | Pesi di classe |
| --- | --- | --- | --- | --- |
| credit-g | 20 | (600, 61) | (200, 61) | 1,67 / 0,71 |
| phoneme | 5 | (3242, 5) | (1081, 5) | 0,71 / 1,70 |
| mfeat-factors | 216 | (1200, 216) | (400, 216) | 1 (tutte le classi) |
| cnae-9 | 856 | (648, 679) | (216, 679) | 1 (tutte le classi) |

- credit-g: l'aumento da 20 a 61 colonne è dovuto al one-hot.
- cnae-9: 177 colonne risultano costanti nel training del turno 0 e vengono rimosse.
  Il numero può cambiare in altri turni e con `final=True`.
- Pesi di classe coerenti con le distribuzioni (per credit-g: 600 / (2 * 180) = 1,67).

Comando:

    python -c "
    from regabl.data import load_fold, DATASETS
    for d in DATASETS:
        f = load_fold(d, 0)
        print(d, tuple(f.X_train.shape), tuple(f.X_eval.shape), f.class_weights.numpy().round(2))
    "

## 7. Limiti e punti aperti

- Rigenerare i file di split (`--force`) invalida tutti i risultati precedenti.
- `splits/` è cercata nella radice del repository: richiede `pip install -e .`.
- Test non ancora eseguiti su Colab.
- La memoria cache vale solo dentro un processo; dopo aver cambiato codice o file di split
  in una sessione interattiva bisogna riavviarla.
- Il test è accessibile con `final=True`: usarlo solo nella stima finale.
