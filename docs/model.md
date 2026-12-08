# Rete e training

Codice: `src/regabl/model.py`, `src/regabl/train.py`. Test: `tests/test_model.py`,
`tests/test_train.py`. Controlli una tantum: `scripts/check_model.py`. Ultimo aggiornamento:
04/12/2026.

Regolarizzatori e predittori (SE, SWA): [regularizers.md](regularizers.md). Definizioni e
motivazioni del disegno: [proposal.md](proposal.md), sezione "Modello e regolarizzatori".

## 1. Scopo

Eseguire **un** addestramento: dai dati di un turno, una combinazione di iperparametri e un
seed, fino alle metriche dei predittori richiesti e alle curve per epoca. La grid search, la
selezione e il salvataggio sono fuori da questo codice.

## 2. Interfaccia

```python
from regabl.data import load_fold
from regabl import experiments as exp, train as tr

data = load_fold("credit-g", fold=0)                 # final=True solo nella stima finale
params = exp.grid("CT")[0]
run = tr.train_run(data, exp.CONFIGS["CT"][0], params, seed=100,
                   predictors=tr.PREDICTORS,         # default: quello della configurazione
                   curves=True)                      # obbligatorio: False nella stima finale
run.metrics["SE+SWA"]["eval"]   # {"bacc": ..., "loss": ...} su validazione (o test)
run.history["val_loss"]         # un valore per epoca
run.diverged, run.epochs, run.seconds
```

| Funzione | Cosa fa |
| --- | --- |
| `model.build_mlp(n_features, n_classes, units, batch_norm, dropout, generator)` | la rete |
| `model.decayed_parameters(model)` | parametri penalizzati da L2: solo i pesi dei livelli lineari |
| `train.train_run(data, active, params, seed, predictors, curves, device)` | un addestramento e le metriche dei predittori |
| `train.fit(...)` | solo l'addestramento: rete finale, snapshot, modello SWA, curve |
| `train.predictor_of(active)` | predittore di una configurazione: `last`, `SE`, `SWA`, `SE+SWA` |

- `n_features` e `n_classes` si leggono da `data`.
- `metrics[predittore]["train"]` è calcolato su `data.X_train`, `["eval"]` su `data.X_eval`
  (validazione, oppure test se `final=True`). Chi salva le chiama `val` o `test`.
- `curves` va sempre indicato: `True` per ricerca e riesecuzioni, `False` per la stima finale,
  dove `X_eval` è il test.

## 3. Procedura

Valori e definizioni (livelli, inizializzazione, L2, epoche, batch, scheduler, loss) sono nella
proposta, sezione "Modello e regolarizzatori"; qui come li realizza il codice.

1. **Seed.** `random_streams(seed)`: 4 seed indipendenti (`numpy.random.SeedSequence`) per
   inizializzazione, ordine dei batch, Mix-Up e Dropout.
2. **Rete.** `build_mlp`, con i pesi estratti da un `torch.Generator` dedicato
   (`init_weights`).
3. **Ottimizzatore e scheduler.** `make_optimizer` (due gruppi: pesi dei livelli lineari con
   λ, tutto il resto con 0) e `make_scheduler`, con un passo alla fine di ogni epoca.
4. **Epoca.** Batch da `torch.randperm` con il generatore dei batch; l'ultimo batch, più
   piccolo, si tiene. Loss: `F.cross_entropy(..., weight=data.class_weights)` con la
   riduzione di default, oppure `mixup_loss`.
5. **Fine dei cicli** (`SNAPSHOT_EPOCHS`): copia dei pesi per SE e media per SWA
   ([regularizers.md](regularizers.md)).
6. **Curve** (`curves=True`), a fine epoca, sui pesi correnti in modalità di valutazione
   (senza Dropout né Mix-Up; BN con le statistiche accumulate): loss pesata e balanced accuracy
   su `X_train` e `X_eval`.
7. **Run divergente** (`finite`). Se a fine epoca la somma delle loss di training o uno dei
   pesi non è finito, il run si ferma: tutte le metriche dei predittori valgono NaN, salvate
   come `null` da `results.py`; le curve arrivano fino a quell'epoca.
8. **Metriche** (`metrics`, `log_probabilities`): balanced accuracy (media dei recall delle
   classi presenti, come scikit-learn; calcolata in float64 sulla CPU, quindi uguale su ogni
   dispositivo, `mps` compreso) e loss pesata, sulla media delle probabilità dei modelli del
   predittore.

## 4. Scelte e motivazioni

| Scelta | Motivazione |
| --- | --- |
| Seed separati per inizializzazione, batch, Mix-Up e Dropout | con lo stesso seed tutte le configurazioni partono dagli stessi pesi e vedono gli stessi batch: le differenze vengono dai regolarizzatori, non dalle estrazioni |
| Livello d'uscita con l'inizializzazione di default | He è pensata per i livelli seguiti da una ReLU; è la rete provata su `digits` il 04/12 |
| Scheduler a fine epoca | come nel codice degli autori (`base_trainer.py`, `scheduler.step()` dopo l'epoca) |
| Ultimo batch tenuto | come gli autori (`drop_last=False`); su tutti i turni dei 4 dataset il batch più piccolo ha 8 esempi (cnae-9), quindi la BN non riceve mai un batch da 1 |
| Arresto alla prima epoca non finita | un run divergente non si sceglie mai: continuare costa tempo e non cambia nulla |
| Controllo a fine epoca su somma delle loss e pesi | un controllo per epoca, anche senza curve; i pesi coprono anche l'ultimo passo dell'epoca |
| `curves` senza valore di default | nella stima finale `X_eval` è il test: le curve per epoca si chiedono apposta, mai per sbaglio |
| Curve sui pesi correnti, in modalità di valutazione | come chiede il poster: loss di training senza Dropout né Mix-Up |
| Dati interi in un passaggio per curve e metriche | i dataset sono piccoli; costa poco rispetto ai passi di training |

## 5. Verifiche e risultati

### Test automatici

`tests/test_model.py`: ordine dei livelli, posizione del Dropout (anche sulla rete a 9 livelli
degli autori), dimensioni lette dagli argomenti, stessa inizializzazione con o senza BN e
Dropout, deviazione standard di He, L2 solo sui pesi.

`tests/test_train.py`, su `fake_fold` (dati casuali): predittore di ogni configurazione,
restart dello scheduler esattamente a fine ciclo, gruppi dell'ottimizzatore, loss pesata e
Mix-Up, balanced accuracy contro scikit-learn, media delle probabilità, curve e metriche di
un run, stesso seed → stesso run, predittori richiesti che non cambiano il training,
snapshot e media SWA, ricalcolo della BN su batch rimescolati (anche con il training ordinato
per classe), pesi non finiti contati come divergenza, parametri incoerenti rifiutati, `curves`
obbligatorio, overfitting di 32 esempi, run divergente salvato come `null`, run del cocktail
salvato con `results.py`.

Esito (04/12/2026, Apple M2, Python 3.14.4): `pytest` 95 superati e 4 saltati (tutta la
suite). Controllo per mutazione (script fuori dal repository): 12 errori introdotti apposta
fanno fallire almeno un test (epoche degli snapshot, L2 su tutti i parametri, niente ricalcolo
della BN, BN ricalcolata sui batch in ordine, niente controllo di divergenza, pesi non
controllati, `bacc` nulla accettata con loss finita, SE+SWA con 4 modelli, Dropout senza seed,
seed ignorato, Dropout anche dopo l'ultimo livello, L2 sui bias). Un tredicesimo (He anche sul
livello d'uscita, che viene subito reinizializzato) non cambia la rete, e infatti nessun test
fallisce.

### Confronto con `MLPClassifier` su `digits` (04/12/2026, Apple M2, CPU)

`python scripts/check_model.py sklearn`. B0 semplificato (learning rate costante, senza pesi
di classe), stessi livelli, unità, SGD con momentum, batch ed epoche di `MLPClassifier`; turno
0 di `digits` (1077 esempi di training, 360 di validazione), seed 0-5. Balanced accuracy di
training e validazione in %, e run falliti (rimasti al livello del caso):

| lr | momentum | unità | nostro, He | nostro, Glorot | `MLPClassifier` |
| --- | --- | --- | --- | --- | --- |
| 0,01 | 0,5 | 64 | 100,0 · 92,0 · 0/6 | 100,0 · 92,8 · 0/6 | 99,9 · 93,8 · 0/6 |
| 0,1 | 0,9 | 64 | 70,0 · 66,5 · **2/6** | 100,0 · 95,3 · 0/6 | 100,0 · 95,6 · 0/6 |
| 0,03 | 0,9 | 256 | 100,0 · 95,9 · 0/6 | 100,0 · 96,4 · 0/6 | 100,0 · 96,3 · 0/6 |
| 0,01 | 0,9 | 256 | 100,0 · 94,8 · 0/6 | 100,0 · 96,0 · 0/6 | 100,0 · 96,0 · 0/6 |

- Con la stessa inizializzazione di scikit-learn (Glorot) la nostra rete arriva entro 1 punto
  da `MLPClassifier` in validazione: rete, loss e SGD con momentum si comportano come
  un'implementazione indipendente.
- Con He e learning rate **costante** 0,1 e momentum 0,9, 2 run su 6 divergono (loss NaN tra
  l'epoca 10 e la 30, prova fuori dal repository). La differenza viene dall'inizializzazione
  (nei livelli nascosti He ha varianza circa doppia di Glorot), non dal codice.

### Training vero della griglia di B0 su `digits`

`python scripts/check_model.py b0grid`: `train_run` con cosine annealing e pesi di classe,
tutte le 12 combinazioni di B0, seed 100-105 (72 run). **Nessun run diverge**, anche con
learning rate 0,1 e momentum 0,9: lo scheduler abbassa il learning rate entro 15 epoche.
Balanced accuracy di validazione tra 89 e 97%.

### Tempi (04/12/2026, Apple M2, CPU, un thread, un processo)

`python scripts/check_model.py timing`: un run per ogni combinazione di regolarizzatori del
training e unità che compare nel disegno, su `fake_fold` con le dimensioni reali, con tutti i
predittori e le curve; poi si sommano i tempi sui 20.960 addestramenti del disegno (per
riesecuzioni e stima finale le unità contano metà 64 e metà 256; la stima finale si allunga
in proporzione agli esempi). Dal 08/12 misura anche le reti a 2 livelli (griglia `layers`) e
somma sugli addestramenti delle griglie attuali.

| Dataset | Passi per run | Secondi per run | ms per passo | Ore per 5 turni |
| --- | --- | --- | --- | --- |
| credit-g | 525 | 0,26-0,97 | 1,09 | 0,87 |
| phoneme | 2730 | 1,18-4,69 | 1,00 | 4,13 |
| mfeat-factors | 1050 | 0,47-1,98 | 1,07 | 1,71 |
| cnae-9 | 630 | 0,35-1,31 | 1,21 | 1,15 |

**Totale con un processo: 7,9 ore**, meno della stima della proposta (sezione "Tempi"), fatta
con un ciclo semplificato. Con più processi in parallelo il tempo non è misurato: applicando il
guadagno misurato il 04/12 sul ciclo semplificato (circa un terzo del tempo con 8 processi)
sarebbero circa 2,7 ore.

## 6. Limiti e punti aperti

- Determinismo verificato su CPU (stesso seed → stessi numeri). Su GPU alcune operazioni non
  sono deterministiche: i run sono riproducibili solo a meno di piccole differenze.
- Il Dropout usa il generatore globale di PyTorch: `fit` ne imposta il seed.
