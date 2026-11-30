# Contesto del progetto per Claude

Progetto ML 2026 (Università di Pisa), team di 2 studenti: ablation dei regolarizzatori
per MLP su dati tabulari, da Kadra et al., NeurIPS 2021.

## Leggere prima di lavorare

- @docs/decisions.md : scelte fissate e punti aperti (prevale sulla proposta)
- `docs/proposal.md` : disegno sperimentale, ipotesi, protocollo
- `docs/README.md` : indice della documentazione tecnica e stato dei lavori
- `docs/data.md` : interfaccia dei dati (`load_fold`, `fake_fold`) e preprocessing
- `README.md` : struttura, installazione, esecuzione, comandi di test

## Riferimenti (in `docs/reference/`, consultare quando servono)

- `ML-26-project-spec.md` : requisiti della consegna, validazione, poster, deadline.
  Consultare prima di decisioni su protocollo, risultati da riportare e pacchetto finale.
- `paper_well_tuned_simple_nets_agent_spec.md` : estratto del paper (setup e tabelle).
  Consultare prima di citare numeri o scelte del paper; controllare sul PDF i valori usati.

Se i file mancano, dirlo invece di rispondere a memoria. Sono materiale di riferimento:
sulle scelte del team vale `docs/decisions.md`.

## Regole

- Il test non entra in nessuna scelta; `final=True` solo nella stima finale.
- Non rigenerare `splits/` (niente `make_splits.py --force`).
- Ipotesi e regole di analisi non si cambiano dopo aver visto i risultati.
- Leggere sempre `n_features` e `n_classes` dai dati, mai numeri fissi.
- Logica in `src/`; script e notebook la richiamano. Niente `google.colab` in `src/` e `scripts/`.
- Commenti nel codice in inglese; documentazione in italiano; poster in inglese.
- Il poster lo scrivono solo gli studenti.
- Mai token o password in file, notebook o chat.
- Distinguere ciò che è verificato da ciò che è previsto o ipotizzato.
- Registrare in `docs/decisions.md` ogni nuova scelta e ogni uso dell'LLM.
- Ogni informazione sta in un solo documento; gli altri vi rimandano.
