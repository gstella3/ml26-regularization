# Registro delle decisioni

Scelte del progetto e uso di LLM. Ultimo aggiornamento: 03/12/2026.

Per ogni scelta: data, cosa, perché. Non cancellare le voci superate: aggiungerne una nuova.
In caso di conflitto con `proposal.md` vale questo registro.

## Fissate

| Data | Decisione | Motivo |
| --- | --- | --- |
| 29/11 | Standardizzare solo le feature numeriche; one-hot in 0/1 | evita valori grandi per categorie rare |
| 29/11 | Categoriche mancanti come `!missing!`; numeriche mancanti con la mediana | come il setup degli autori |
| 29/11 | Rimozione delle colonne costanti nell'addestramento | non portano informazione |
| 29/11 | Split in 5 parti salvati in `splits/` (seed 0) | stessi split per tutti |
| 29/11 | `load_fold` con cache e copie dei tensori | evita ricalcoli e modifiche condivise |
| 30/11 | Risultati in JSON Lines, un file per (dataset, config, turno): [results.md](results.md) | meno file di un JSON per run, ripresa semplice |
| 30/11 | Deadline: 14 dicembre 2026 alle 9:00 | data aggiornata dal corso |
| 01/12 | Disegno degli esperimenti in `experiments.py`, separato dal formato dei risultati | poter cambiare gli esperimenti senza toccare `results.py` |
| 03/12 | Margine ±2 punti di balanced accuracy, uguale per tutti i dataset: differenza trascurabile se l'intervallo al 95% sta in ±2, rilevante se sta tutto fuori da ±2 sullo stesso lato, altrimenti inconcludente | soglia fissata prima di vedere i risultati; vale per H2, H3 e per le etichette dei confronti (H1 ha soglie proprie) |
| 03/12 | Se mancano run l'analisi si ferma e li elenca | niente calcoli su dati parziali |
| 03/12 | `CT-L2` confrontato con `CT`: misura il contributo della L2 nel cocktail (sesto confronto di H3) | coerente con le 24 coppie della proposta |
| 03/12 | Scelta della vincitrice in `selection.py`: validazione media sui 4 seed, a parità loss | stessa regola per ricerca e analisi |
| 03/12 | Numeri del paper verificati sul PDF (Tabelle 2, 9, 11; Figure 3 e 6) e `paper.VERIFIED = True` | servivano per H1, confronto e figure |
| 03/12 | Paper di partenza: Kadra et al., NeurIPS 34, 2021, pp. 23928-23941; si usa la versione arXiv v2 (5/11/2021, con intestazione NeurIPS), non la v1 (titolo diverso) | la Tabella 2 coincide con quella degli atti; la Tabella 11 sta nell'appendice e non è stata confrontata con la versione degli atti |

## Da confermare insieme (prima di congelare)

| Punto | Proposta attuale |
| --- | --- |
| Strumento | PyTorch (già usato in `data.py` e demo) |
| SWA | media dei pesi a fine epoca dall'epoca 46; BN ricalcolata (non verificato sul codice autori) |
| SE + SWA insieme | media dei 3 snapshot, il terzo con i pesi SWA |
| Dropout | solo sui livelli nascosti |
| Calendario | nuova proposta in `proposal.md`, sezione "Tempi" |
| Divisione del lavoro | Persona 1: dati, analisi, grafici. Persona 2: modello, regolarizzatori, grid search |

## Uso di LLM

Claude (Anthropic) è stato usato per:

- configurazione del repository, README, notebook Colab;
- codice della demo (`demo.py`, `run_experiments.py`, `test_split.py`);
- `data.py`, `make_splits.py`, `test_data.py`;
- `results.py`, `experiments.py`, `selection.py`, `paper.py`, `analysis.py`, `figures.py`, `run_analysis.py` e relativi test (le figure del poster sono generate dal codice; impaginazione e testi del poster sono degli studenti);
- documentazione in `docs/` e `CLAUDE.md`, compreso il riordino del 29/11.

Aggiornare l'elenco a ogni nuovo uso, indicando cosa è stato rivisto dagli studenti.
