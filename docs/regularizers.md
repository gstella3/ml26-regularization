# Regolarizzatori e predittori

Codice: `src/regabl/model.py` (Dropout, BN), `src/regabl/train.py` (L2, Mix-Up, SE, SWA).
Test: `tests/test_model.py`, `tests/test_train.py`. Ultimo aggiornamento: 04/12/2026.

Le definizioni seguono il codice degli autori e sono fissate in [proposal.md](proposal.md)
(sezione "Definizioni") e in [decisions.md](decisions.md). Qui: dove stanno nel codice e come
si usano. Rete e ciclo di training: [model.md](model.md).

## 1. Scopo

Applicare i 6 regolarizzatori del disegno e ottenere da un solo addestramento i quattro
predittori che servono alle configurazioni.

## 2. Dove agisce ciascuno

| Regolarizzatore | Parametro | Dove | Cambia il training? |
| --- | --- | --- | --- |
| L2 (WD) | `weight_decay` | `make_optimizer`: `weight_decay` di SGD sui pesi dei livelli lineari | sì |
| Dropout (DO) | `dropout` | `build_mlp`: dopo la ReLU dei livelli nascosti 2 e 4 (con 2 livelli: dopo il 1°) | sì |
| Batch norm (BN) | nessuno | `build_mlp`: tra lineare e ReLU in ogni livello nascosto | sì |
| Mix-Up (MU) | `mixup_alpha` | `fit`, su ogni batch; loss in `mixup_loss` | sì |
| Snapshot ensembles (SE) | nessuno | `fit` copia i pesi alle `SNAPSHOT_EPOCHS` | no: sceglie il predittore |
| SWA | nessuno | `fit` media i pesi alle `SNAPSHOT_EPOCHS` (`AveragedModel`) | no: sceglie il predittore |

## 3. Predittori

| Predittore | Modelli (media delle probabilità) | Configurazioni |
| --- | --- | --- |
| `last` | pesi all'epoca 105 | senza SE né SWA |
| `SE` | snapshot delle epoche 15, 45, 105 | con SE, senza SWA |
| `SWA` | media dei pesi delle epoche 15, 45, 105; BN ricalcolata | con SWA, senza SE |
| `SE+SWA` | snapshot 15 e 45, più il modello SWA | con entrambi (cocktail) |

- **BN del modello SWA.** Con la BN attiva, `torch.optim.swa_utils.update_bn` ricalcola le
  statistiche su tutto il training, senza Mix-Up e in modalità training (quindi con il Dropout
  acceso), in batch da 128 **rimescolati** con il generatore dei batch (`bn_batches`). Come gli
  autori: passano a `update_bn` il loro data loader di training, che ha `shuffle=True`
  (`base_trainer_choice.py`, `base_data_loader.py`). Senza BN non c'è nulla da ricalcolare.
- **Un training, più configurazioni.** SE e SWA non cambiano i passi di ottimizzazione: con
  `predictors=train.PREDICTORS` un solo run dà le righe, per esempio, di B1, B1+SE e B1+SWA,
  oppure di CT, CT-SE e CT-SWA. Quali configurazioni possono condividere un training lo dice
  `experiments.same_training`.

## 4. Verifiche

Nei test di `tests/test_train.py`:

- chiedere tutti i predittori invece di uno non cambia le curve né il predittore `last`;
  togliere SE e SWA dalla configurazione nemmeno;
- l'ultimo snapshot coincide con i pesi finali; i pesi SWA sono la media dei 3 snapshot;
- `SE+SWA` usa i primi due snapshot e il modello SWA;
- con la BN, il modello SWA ha le statistiche ricalcolate (un aggiornamento per batch del
  training) e diverse da quelle dell'ultimo snapshot;
- con il training ordinato per classe, i batch passati a `update_bn` contengono tutti gli
  esempi una volta sola e non nell'ordine del file;
- la loss di Mix-Up con γ = 1 è la loss pesata normale, e con γ qualsiasi è la combinazione
  delle due loss.

Prova su `digits` (04/12, script fuori dal repository): stesso modello SWA (B1+BN+SWA, seed
100-102), BN ricalcolata con batch rimescolati oppure ordinati per classe. Con i batch ordinati
la varianza media del primo livello scende di circa il 25% (da 2,1-2,4 a 1,6-1,8), la loss di
validazione sale del 20-50% e la balanced accuracy scende fino a 1,4 punti. mfeat-factors è
ordinato per classe (blocchi di 200): senza rimescolare, SWA ne sarebbe penalizzato.

## 5. Limiti

- La media SWA usa solo 3 punti (fine dei cicli), come gli autori.
- Il ricalcolo della BN dipende dal Dropout acceso: è la scelta degli autori, non la più
  comune.
