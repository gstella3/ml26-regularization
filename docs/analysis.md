# Analisi dei risultati

Codice: `src/regabl/selection.py`, `paper.py`, `analysis.py`, `figures.py`; script `scripts/run_analysis.py`.
Test: `tests/test_selection.py`, `tests/test_analysis.py`, `tests/test_figures.py`. Ultimo aggiornamento: 03/12/2026.

> **Da aggiornare (fase 5).** Questo documento e il codice seguono le regole del 03/12
> (margine ±2, ipotesi H3, effetto della L2 come B1 − B0, scelta della vincente propria).
> Valgono le decisioni del 04-05/12 in [decisions.md](decisions.md).

## 1. Scopo

Trasformare i file dei risultati ([results.md](results.md)) in tabelle, confronti ed esito delle
ipotesi. Tutti i valori sono in **punti di balanced accuracy** (percentuale). Le figure
sono in `figures.py` (sezione 7).

## 2. Uso

    python scripts/run_analysis.py --root results

Si ferma con l'elenco dei problemi se mancano run o sono incoerenti. Scrive in `results/analysis/`:
`results.csv` (tutti i run), `winners.csv`, `summary.csv`, `comparisons.csv`,
`paper_comparison.csv`, `hypotheses.md`, e in `figures/` tabelle e grafici (`--no-figures` per
saltarli, `--fold` per il turno delle curve, 1 per default, numerato da 0).

## 3. Procedura

1. **Controlli** (`check_completeness`): per ogni dataset, configurazione e turno ci sono i 5 seed
   `final`, la combinazione vincente ha i 4 run di selezione (seed 100-103) e i run `final` usano
   proprio i suoi iperparametri. Avvisi se i run vengono da versioni diverse del codice o da codice
   con modifiche non salvate.
2. **Vincitrice** (`selection.winner`): tra le combinazioni con run `rerun`, media di validazione sui
   4 seed; a parità, loss di validazione più bassa. `selection.top_k` sceglie le 3 da ripetere e
   serve anche al codice di ricerca.
3. **Riepilogo** (`summarize`): test dai run `final` (media sui seed in ogni turno, poi media e
   deviazione standard tra turni; deviazione tra seed come media dei turni). Training e
   validazione dai 4 run della vincitrice, perché in `final` il training include la validazione.
4. **Confronti** (`compare_all`): differenza di test per turno, poi
   `se = sqrt((1/5 + 0,25) · var(d, ddof=1))` e intervallo `media ± t(0,975; 4) · se`
   (Nadeau e Bengio, 2003). Esito con margine ±2 punti: *trascurabile* se l'intervallo sta in ±2,
   *rilevante* se sta tutto fuori da ±2 sullo stesso lato, altrimenti *inconcludente*.
5. **Ipotesi** (`hypotheses`): regole di `proposal.md`.
6. **Paper** (`paper_comparison`): segno e ampiezza contro la Tabella 11.

## 4. Le 19 coppie per dataset

La differenza è `a − b`.

| Gruppo | Coppie | Numero |
| --- | --- | --- |
| single | `B1`−`B0` (WD), `B0+X`−`B0` | 6 |
| vs_B1 | `B1+X`−`B1` | 5 |
| cocktail | `CT`−`B0`, `CT`−`B1` | 2 |
| loo | `CT-X`−`CT` per X in DO, BN, SE, SWA, MU, e `CT-L2`−`CT` | 6 |

Nel gruppo `loo` un valore **negativo** significa che il componente aiutava. `CT-L2`−`CT` misura il
contributo della L2 dentro il cocktail. Le 24 coppie `loo` (6 per 4 dataset) sono quelle di H3.

## 5. Regole delle ipotesi

| Ipotesi | Confermata se |
| --- | --- |
| H1 | SWA: differenza ≤ −10 con intervallo sotto zero, su mfeat-factors e cnae-9; Mix-Up su cnae-9: intervallo sopra zero |
| H2 | `CT`−`B0` rilevante e positiva su cnae-9, trascurabile su phoneme |
| H3 | sulle 24 coppie `loo`: ≥ 13 trascurabili; smentita se ≥ 12 rilevanti; altrimenti inconcludente |

Se mancano dati l'esito è "non valutabile".

## 6. Scelte

| Scelta | Motivazione |
| --- | --- |
| Margine ±2 punti per tutti i dataset | fissato il 03/12 prima dei risultati ([decisions.md](decisions.md)) |
| Fermarsi se mancano run | niente calcoli su dati parziali; se si taglia un esperimento si filtra esplicitamente |
| Regola di scelta in `selection.py`, unica | stessa regola per ricerca e analisi |
| Valori del paper in `paper.py` | controllati sul PDF il 03/12/2026 (sezione 8); `VERIFIED` segnala se è stato fatto |

## 7. Figure e tabelle (`figures.py`)

Testi in inglese, PNG e PDF. Blu = noi, grigio = paper. Nei grafici a intervalli ogni valore è
mostrato con il suo intervallo (nostro: 95% di Nadeau-Bengio; paper: ± 2 errori standard della
differenza), invece delle due barre della proposta, perché con effetti da −37 a +8 punti i
punti con intervallo si leggono meglio.

| File | Contenuto | Dove |
| --- | --- | --- |
| `main_table.md/.csv` | configurazioni e riferimenti del paper; per dataset Train, Val, Test (media ± dev. standard tra turni) e valore del paper dove esiste | poster |
| `effects` | un pannello per dataset: effetto di WD, DO, BN, SE, SWA, MU, noi e paper; evidenziati i tre effetti di H1 | poster |
| `cocktail_loo` | sopra il guadagno del cocktail su B0 (paper 13, noi 6); sotto la variazione togliendo ogni componente, banda ±2 punti e frequenza di scelta nel paper | poster |
| `curves_<dataset>` | loss e balanced accuracy per epoca di B1 e cocktail, media ± dev. standard sui 4 seed della vincitrice, restart alle epoche 15 e 45, punto del predittore finale | poster: phoneme, cnae-9; altri: solo codice |
| `agreement` | effetto nostro contro quello del paper, con la diagonale | solo codice |
| `effects_vs_B1` | effetti degli esperimenti 2-6 rispetto a B1 | solo codice |

Il valore del paper nella tabella è la rete senza regolarizzazione (Tabella 2) più l'effetto della
Tabella 11. Le curve richiedono che il training le salvi con `append_curve` per `B1` e `CT`; se
mancano la figura è saltata con un avviso. Il predittore finale nelle curve è la validazione
media della vincitrice.

Il poster va impaginato e scritto dagli studenti: queste figure sono materiale generato da
codice e vanno dichiarate.

## 8. Verifiche e risultati

I test usano risultati finti con effetti noti (SWA −30 punti, Mix-Up +6, cocktail +8 su cnae-9, un
confronto rumoroso): coprono la formula di Nadeau-Bengio contro un calcolo a mano, i tre esiti,
i controlli di completezza, la scelta della vincitrice, le tre ipotesi, il confronto con il paper,
la tabella principale e la generazione dei file delle figure.

**Numeri del paper** (controllati sul PDF, arXiv 2106.11189v2, il 03/12/2026): Tabella 2
(MLP, XGB., MLP+C dei 4 dataset), Tabella 11 (tutte le colonne usate: 28 effetti, tutti
coincidenti), Figura 3 e Figura 6 (frequenze di scelta), Tabella 9 (classi e numero di istanze).
Il conteggio delle feature in Tabella 9 comprende il target (credit-g 21, phoneme 6, mfeat 217,
cnae-9 857): nel progetto sono 20, 5, 216, 856 in ingresso.

Il 03/12/2026 i test di `selection` e `analysis` sono passati sul portatile; quelli di `figures`
(41 in tutto con gli altri) solo nell'ambiente di Claude con un sostituto di `torch`: **da eseguire
sul portatile**. Le figure sono state guardate a occhio su dati finti, non su risultati veri.

## 9. Limiti e punti aperti

- Gli errori standard delle differenze (`SE_DIFFERENCE`) non sono del paper: sono una nostra approssimazione binomiale, ricontrollata a mano il 03/12.
- Le frequenze di SWA e Mix-Up sono lette dalle barre della Figura 6.
- Manca la frequenza con cui il valore vincente cade al bordo della griglia.
- Le curve dipendono dal formato scelto per `append_curve`, non ancora usato dal training.
- Con 5 turni gli intervalli sono larghi (t con 4 gradi di libertà) e la correzione di Nadeau-Bengio
  è un'approssimazione: molti confronti possono restare inconcludenti.
- Non provata su risultati veri: il training non è ancora scritto.
