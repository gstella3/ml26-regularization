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
| [search.md](search.md) | `search.py`, `run_experiments.py`: protocollo di un turno, esecuzione in parallelo, pilota | implementato e testato |
| analysis.md | metriche, intervalli, confronti, grafici | da scrivere (codice mancante) |

Codice ancora da scrivere: XGBoost con il nostro protocollo (fase 4, voce del 04/12 in
[decisions.md](decisions.md); griglia in [proposal.md](proposal.md), da aggiungere poi a
`hyperparameters-setting.yaml`) e analisi (fase 5).

`reference/` contiene la specifica di consegna e l'estratto del paper: non si modificano.

## Convenzioni

- Schema dei documenti tecnici: scopo, interfaccia, procedura, scelte e motivazioni,
  verifiche e risultati, limiti e punti aperti.
- Ogni informazione sta in un solo documento; gli altri vi rimandano.
- Distinguere ciò che è **verificato** da ciò che è previsto o ipotizzato.
