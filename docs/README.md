# Documentazione tecnica

Indice e stato dei lavori. Ultimo aggiornamento: 08/12/2026.

| Documento | Contenuto | Stato |
| --- | --- | --- |
| [proposal.md](proposal.md) | disegno sperimentale, ipotesi, protocollo | proposta |
| [decisions.md](decisions.md) | scelte, punti aperti, uso di LLM | da tenere aggiornato |
| [data.md](data.md) | `src/regabl/data.py` | implementato e testato |
| [results.md](results.md) | `results.py`, `experiments.py`: formato dei risultati e disegno (griglie comprese) | implementato e testato |
| [model.md](model.md) | `model.py`, `train.py`: rete, un addestramento, curve, tempi | implementato e testato |
| [regularizers.md](regularizers.md) | regolarizzatori e predittori (SE, SWA) | implementato e testato |
| [search.md](search.md) | `search.py`, `xgb.py`, `run_experiments.py`: protocollo di un turno (MLP e XGBoost), esecuzione in parallelo, pilota | implementato e testato |
| [analysis.md](analysis.md) | `analysis.py`, `figures.py`, `paper.py`, `retrain.py`, `run_analysis.py`, `retrain_curves.py`: controlli, confronti, ipotesi, tempi, figure, curve di tutte le configurazioni | implementato e testato |

Primo e secondo run in `results/old` (il secondo in `results/old/real2`), superati; terzo run, con la profondità
della rete nella griglia, in `results/real`, completo il 09/12 ([decisions.md](decisions.md), 08/12).

`reference/` contiene la specifica di consegna e l'estratto del paper: non si modificano.

## Convenzioni

- Schema dei documenti tecnici: scopo, interfaccia, procedura, scelte e motivazioni,
  verifiche e risultati, limiti e punti aperti.
- Ogni informazione sta in un solo documento; gli altri vi rimandano.
- Distinguere ciò che è **verificato** da ciò che è previsto o ipotizzato.
