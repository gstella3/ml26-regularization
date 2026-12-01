# Registro delle decisioni

Scelte del progetto e uso di LLM. Ultimo aggiornamento: 01/12/2026.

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

## Da confermare insieme (prima di congelare)

| Punto | Proposta attuale |
| --- | --- |
| Margine per "trascurabile / rilevante" | ±2 punti |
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
- `results.py`, `experiments.py`, `test_results.py`;
- documentazione in `docs/` e `CLAUDE.md`, compreso il riordino del 29/11.

Aggiornare l'elenco a ogni nuovo uso, indicando cosa è stato rivisto dagli studenti.
