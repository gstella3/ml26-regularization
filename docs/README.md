# Documentazione tecnica

Indice e stato dei lavori. Ultimo aggiornamento: 04/12/2026.

| Documento | Contenuto | Stato |
| --- | --- | --- |
| [proposal.md](proposal.md) | disegno sperimentale, ipotesi, protocollo | proposta, con punti da confermare |
| [decisions.md](decisions.md) | scelte, punti aperti, uso di LLM | da tenere aggiornato |
| [data.md](data.md) | `src/regabl/data.py` | implementato e testato |
| [results.md](results.md) | `results.py`, `experiments.py`: formato dei risultati e disegno (griglie comprese) | implementato e testato |
| [model.md](model.md) | `model.py`, `train.py`: rete, un addestramento, curve, tempi | implementato e testato |
| [regularizers.md](regularizers.md) | regolarizzatori e predittori (SE, SWA) | implementato e testato |
| search.md | grid search e protocollo dei run | da scrivere (codice mancante) |
| analysis.md | metriche, intervalli, confronti, grafici | da scrivere (codice mancante) |

`reference/` contiene la specifica di consegna e l'estratto del paper: non si modificano.

## Convenzioni

- Schema dei documenti tecnici: scopo, interfaccia, procedura, scelte e motivazioni,
  verifiche e risultati, limiti e punti aperti.
- Ogni informazione sta in un solo documento; gli altri vi rimandano.
- Distinguere ciò che è **verificato** da ciò che è previsto o ipotizzato.
