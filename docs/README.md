# Documentazione tecnica

Indice e stato dei lavori. Ultimo aggiornamento: 05/12/2026.

| Documento | Contenuto | Stato |
| --- | --- | --- |
| [proposal.md](proposal.md) | disegno sperimentale, ipotesi, protocollo | proposta, con punti da confermare |
| [decisions.md](decisions.md) | scelte, punti aperti, uso di LLM | da tenere aggiornato |
| [data.md](data.md) | `src/regabl/data.py` | implementato e testato |
| [results.md](results.md) | `results.py`, `experiments.py`: formato dei risultati e disegno (griglie comprese) | implementato e testato |
| [model.md](model.md) | `model.py`, `train.py`: rete, un addestramento, curve, tempi | implementato e testato |
| [regularizers.md](regularizers.md) | regolarizzatori e predittori (SE, SWA) | implementato e testato |
| [search.md](search.md) | `search.py`, `xgb.py`, `run_experiments.py`: protocollo di un turno (MLP e XGBoost), esecuzione in parallelo, pilota | implementato e testato |
| [analysis.md](analysis.md) | `selection.py`, `paper.py`, `analysis.py`, `figures.py`, `run_analysis.py`: confronti, ipotesi, figure | scritto il 03/12 (test passati anche sul Mac il 05/12); regole da aggiornare alle decisioni del 04-05/12 (fase 5) |

Da fare nella fase 5: aggiornare l'analisi alle decisioni del 04-05/12 e usare per la
scelta della vincente la regola di `search.py` ([search.md](search.md), sezione 7).

`reference/` contiene la specifica di consegna e l'estratto del paper: non si modificano.

## Convenzioni

- Schema dei documenti tecnici: scopo, interfaccia, procedura, scelte e motivazioni,
  verifiche e risultati, limiti e punti aperti.
- Ogni informazione sta in un solo documento; gli altri vi rimandano.
- Distinguere ciò che è **verificato** da ciò che è previsto o ipotizzato.
