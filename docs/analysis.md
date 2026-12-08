# Analisi dei risultati

Codice: `src/regabl/analysis.py`, `figures.py`, `paper.py`; script `scripts/run_analysis.py`.
Test: `tests/test_analysis.py`, `tests/test_figures.py`, risultati finti in `tests/fake_results.py`.
Ultimo aggiornamento: 05/12/2026.

## 1. Scopo

Trasformare i file dei risultati ([results.md](results.md)) in tabelle, confronti, esito delle
ipotesi H1 e H2 e figure. Tutti i valori sono in **punti di balanced accuracy** (percentuale).
Le regole sono quelle fissate prima degli esperimenti in [decisions.md](decisions.md); ipotesi e
confronti sono descritti in [proposal.md](proposal.md). I valori scritti nei file (esiti,
etichette, figure) sono in inglese, come il poster.

## 2. Uso

    python scripts/run_analysis.py --root results
    python scripts/run_analysis.py --root <pilota> --datasets credit-g --folds 0 1

Opzioni: `--out` (default `<root>/analysis`; dentro `results/` o fuori dal repository, come
spiegato nel [README](../README.md), sezione 2), `--datasets` e `--folds` (per analizzare solo una
parte, per esempio il pilota; le curve sono la media sui turni analizzati), `--compact-configs`
(righe della tabella compatta, in ordine; default `figures.COMPACT_ROWS`, fissate prima degli
esperimenti: [decisions.md](decisions.md), 06/12), `--no-figures`.

Se manca un run l'analisi si ferma, stampa l'elenco dei problemi, esce con codice 1 e non scrive
nulla. Stampa un avviso se i risultati sono finti (pilota), vengono da più commit o da codice con
modifiche non salvate, o da più versioni di PyTorch o XGBoost.

File scritti in `<out>`:

| File | Contenuto |
| --- | --- |
| `results.csv` | tutti i run analizzati, una riga per run |
| `winners.csv` | vincente di ogni (dataset, configurazione, turno), con training e validazione dei suoi run di selezione |
| `summary.csv` | per (dataset, configurazione): training, validazione e test (media e deviazione standard tra turni), deviazione standard tra seed, errori (100 − accuratezza), turni con un valore, turni senza vincente, run finali divergenti |
| `comparisons.csv` | i 22 confronti per dataset (sezione 4): differenza, errore standard, intervallo al 95%, turni appaiati; la colonna `hypothesis` segna i 5 di H1 e H2 |
| `hypotheses.csv`, `hypotheses.md` | i 5 confronti di H1 e H2: valore del paper, nostra differenza, intervallo, verdetto ed esito |
| `paper_comparison.csv` | effetti dei singoli regolarizzatori contro la Tabella 11: segno e ampiezza |
| `chosen_values.csv` | quante volte vince ogni valore della griglia, per configurazione e dataset (e `all`) |
| `grid_boundary.csv` | quante volte la vincente sta al valore più basso o più alto della griglia |
| `divergence.csv` | run divergenti per fase (ricerca, riesecuzione, finali), turni senza vincente, turni senza valore di test |
| `times_per_training.csv` | durata media di un addestramento della ricerca, per configurazione e dataset |
| `times_total.csv` | tempo di calcolo e numero di addestramenti per dataset, modello e fase, con le versioni di PyTorch e XGBoost |
| `figures/` | tabelle e figure (sezione 7) |

## 3. Procedura

1. **Controlli** (`fold_report`, `check_completeness`), per ogni dataset, configurazione (XGBoost
   compreso) e turno:
   - nessun run fuori dalla griglia attuale;
   - ci sono tutti i run di ricerca della griglia (per B0, B0+L2 e B0+X quelli del genitore,
     [search.md](search.md));
   - la vincente si sceglie con la regola dei run: `search.select_winner` per l'MLP,
     `xgb.select_winner` per XGBoost; se manca una riesecuzione di una delle migliori
     combinazioni è un problema;
   - se c'è una vincente, ci sono tutti i seed finali (0-4; per XGBoost 0) e usano i suoi
     iperparametri;
   - se non c'è una vincente, non ci sono run finali.

   Un run mancante o incoerente è un **problema**: l'analisi si ferma. Run divergenti e turni senza
   vincente sono previsti dal protocollo: si contano e si riportano.
2. **Vincenti** (`winners`): training e validazione sono la media dei run che hanno scelto la
   vincente, addestrati sul solo training: seed 100-103 per l'MLP, il run di ricerca per XGBoost
   (deterministico).
3. **Riepilogo** (`summarize`): in ogni turno, media del test sui seed finali non divergenti; poi
   media e deviazione standard tra turni. La deviazione standard tra seed è la media sui turni
   (per XGBoost non c'è: un solo seed).
4. **Confronti** (`compare_all`): per ogni turno, differenza del test medio `a − b`, solo sui
   turni in cui entrambe le configurazioni hanno un valore. Con almeno 2 turni,
   `se = sqrt((1/n + 0,25) · var(d, ddof=1))` e intervallo `media ± t(0,975; n − 1) · se`
   (Nadeau e Bengio, 2003). Con meno di 2 turni si riporta solo la differenza, senza intervallo.
   Nessun verdetto in questa tabella.
5. **Ipotesi** (`hypotheses`): verdetto con il margine di ±1 punto, solo per i 5 confronti di H1 e
   H2 (sezione 5).
6. **Paper** (`paper_comparison`): segno e ampiezza contro la Tabella 11; ampiezza compatibile se
   `|nostro − paper| ≤ 2 · sqrt(se² + se_paper²)`, con `se` di Nadeau-Bengio e `se_paper` la
   nostra approssimazione dell'errore del paper ([proposal.md](proposal.md)).
7. **Scelta degli iperparametri** (`chosen_values`, `grid_boundary`, `divergence`): conteggi sulle
   vincenti e sui run divergenti.
8. **Tempi** (`times_per_training`, `times_total`): un addestramento condiviso da più
   configurazioni (stessi regolarizzatori del training, stessi parametri e seed) ha la durata su
   una sola riga e 0 sulle altre ([results.md](results.md)). Il tempo per addestramento la prende
   dalla riga che ce l'ha; il totale conta ogni addestramento una volta.

## 4. I 22 confronti per dataset

La differenza è `a − b`.

| Gruppo | Confronti | Numero |
| --- | --- | --- |
| `baseline` | `B1` − `B0` (baseline del corso contro rete senza regolarizzazione) | 1 |
| `single` | `B0+L2` − `B0` (WD, come la colonna del paper), `B0+X` − `B0` | 6 |
| `vs_B1` | `B1+X` − `B1` | 5 |
| `cocktail` | `CT` − `B0`, `CT` − `B1` | 2 |
| `loo` | `CT-X` − `CT` per X in DO, BN, SE, SWA, MU, e `CT-L2` − `CT` | 6 |
| `xgb` | `CT` − `XGB`, `B1` − `XGB` (stessi turni e stessi test) | 2 |

Nel gruppo `loo` un valore **negativo** significa che il componente aiutava.

## 5. Regole delle ipotesi

Verdetto di un intervallo, con margine ±1: **negligible** se sta tutto in [−1, +1], **relevant**
se sta tutto sopra +1 o tutto sotto −1, altrimenti **inconclusive**.

| Ipotesi | Confronto | Confermata (`confirmed`) | Smentita (`refuted`) |
| --- | --- | --- | --- |
| H1 | `B0+SWA` − `B0` su mfeat-factors e cnae-9, `B0+MU` − `B0` su cnae-9, un esito ciascuno | relevant con il segno del paper | negligible, o relevant con il segno opposto |
| H2, cnae-9 | `CT` − `B0` | relevant e positiva | negligible, o relevant e negativa |
| H2, phoneme | `CT` − `B0` | negligible | relevant |

Negli altri casi l'esito è `inconclusive`; con meno di 2 turni appaiati, o senza il dataset,
`not evaluable`.

## 6. Scelte

| Scelta | Motivazione |
| --- | --- |
| Vincente con la regola dei run (`search.select_winner`, `xgb.select_winner`); tolto `selection.py` | una sola regola: l'analisi usa la vincente dei run finali |
| Si ferma solo se un run manca; divergenze e turni senza vincente si contano | regole del 04/12 e del 05/12 in [decisions.md](decisions.md) |
| Turni appaiati; con meno di 2 l'esito è `not evaluable` | scelta della fase 5 ([decisions.md](decisions.md)) |
| Verdetto solo per H1 e H2, anche nei file e nelle figure (niente colonna di verdetto in `comparisons.csv`, niente banda ±1 nel leave-one-out) | gli altri 17 confronti per dataset sono esplorativi |
| Bordo della griglia solo per i parametri con almeno 3 valori nella griglia della configurazione: `lr` e `weight_decay` (MLP), `learning_rate` e `max_depth` (XGBoost) | con 2 valori ogni scelta sta al bordo; per gli altri si riporta solo la frequenza |
| Tempo di un addestramento: media sui run di ricerca (seed 100) | il retraining finale usa più dati; SE e SWA condividono l'addestramento della configurazione senza di loro, quindi il loro costo in più non si misura a parte |
| Tempi confrontabili solo tra run della stessa macchina; in `times_total.csv` le versioni delle librerie | le righe non registrano la macchina; le configurazioni di uno stesso turno girano sempre nello stesso processo |
| Valori del paper in `paper.py` | controllati sul PDF (sezione 8) |
| L'analisi richiede XGBoost installato | legge le regole di scelta di `xgb.py` |

## 7. Figure e tabelle (`figures.py`)

Testi in inglese, PNG (200 dpi) e PDF (vettoriale, per la stampa). Tranne che in `effects_matrix`
e `overview`: blu = noi, grigio = paper, e ogni valore è un punto con il suo intervallo: nostro al
95% di Nadeau-Bengio, paper ± 2 errori standard della differenza.

Tutto sta in una sola cartella, `figures/`. Gli elementi elencati nella proposta per il poster
sono le due tabelle, `effects_matrix`, `cocktail_loo` e le curve di phoneme e cnae-9; quali
mettere nel poster lo decidono gli studenti.

| File | Contenuto |
| --- | --- |
| `main_table.md/.csv` | configurazioni e righe del paper; per dataset Train, Val, Test (media ± dev. standard tra turni) e Paper; `[n/N]` se solo n turni su N hanno un valore |
| `main_table_compact.md/.csv` | come sopra, solo Test e Paper; righe di `COMPACT_ROWS` (o di `--compact-configs`) |
| `effects_matrix` | effetti su B0, come differenza, per le stesse coppie regolarizzatore × dataset della Tabella 11 (righe B0+L2 … B0+MU e CT): per cella effetto nostro, intervallo al 95% ed effetto del paper; colore arancione (peggio di B0) o blu (meglio); incorniciate H1 e H2 con l'esito |
| `cocktail_loo` | sopra il guadagno del cocktail su B0 (paper 13, noi 6); sotto la variazione togliendo ogni componente, con la frequenza di scelta nel paper |
| `curves_<dataset>` | uno per dataset: loss e balanced accuracy per epoca delle vincenti di B1 e CT: media ± dev. standard sui 4 seed di selezione delle vincenti di tutti i turni, cioè 20 run (banda limitata ai valori possibili), restart alle epoche 15 e 45, punto del predittore finale |
| `overview` | tutti i 22 confronti per dataset in una matrice. Sopra, ogni regolarizzatore aggiunto a B0, aggiunto a B1 e dentro il cocktail come CT − (CT senza X), cioè con il segno opposto a `cocktail_loo`, così il blu vuol dire sempre "aiuta"; sotto, B1 − B0, CT − B0, CT − B1, CT − XGB, B1 − XGB. Per cella differenza e intervallo al 95%, valore del paper dove esiste (Tabella 11; per CT − XGB, MLP + cocktail − XGBoost della Tabella 2); H1 e H2 incorniciati con l'esito |
| `scores` | balanced accuracy di test di tutte le configurazioni e di XGBoost (media ± dev. standard tra turni), con in grigio il valore del paper della stessa riga e le tre righe del paper; la scala segue i nostri valori, un valore del paper molto lontano (SWA su mfeat-factors e cnae-9) è segnato sul bordo con il suo numero |
| `curves_all_<dataset>`, `curves_all_folds.pdf` | curve delle vincenti di tutte le configurazioni (sezione 9): una figura per dataset con la media sui turni, come `curves_<dataset>` (un pannello con meno turni lo dice nel titolo), e un PDF con una pagina per dataset e turno. In alto balanced accuracy, in basso loss; una riga per famiglia (B0 + X, B1 + X, CT − X), training e validazione, media ± dev. standard sui run, in grigio la validazione della base della riga |

`effects`, `xgb`, `agreement` ed `effects_vs_B1` (stessi effetti come punti con intervallo, una
figura ciascuno) restano in `figures.py` ma non vengono più scritte: il loro contenuto sta in
`overview`.

Nella tabella, il valore del paper per `B0` è la rete senza regolarizzazione della Tabella 2, per
`B0+X` lo stesso valore più l'effetto di X nella Tabella 11 (per `B0+L2`, la colonna WD). Il
predittore finale nelle curve è la validazione della vincente, in media sui turni.

## 8. Verifiche e risultati

**Test** (`tests/test_analysis.py`, `tests/test_figures.py`). I risultati finti
(`tests/fake_results.py`) sono scritti dal protocollo vero (`search.run_fold` e `xgb.run_fold`)
con addestramenti finti, sull'intero disegno: 4 dataset, 5 turni, 21 configurazioni e XGBoost.
Effetti noti: SWA −30 su mfeat-factors e cnae-9, Mix-Up +6 e cocktail +8 su cnae-9, XGBoost +5 su
cnae-9, un confronto rumoroso su credit-g. Su credit-g ci sono anche run divergenti: tutti i run di
una configurazione in un turno, le riesecuzioni con un seed, un seed finale, tutti i seed finali
di un turno. I test controllano:

- la formula di Nadeau-Bengio contro un calcolo a mano, i verdetti con il margine di ±1, i 22
  confronti, gli esiti di H1 e H2 in tutti i casi;
- che le vincenti dell'analisi siano quelle di `run_fold` in tutti i 440 casi
  (dataset × configurazione × turno);
- riepilogo, turni appaiati, conteggi delle divergenze e dei turni senza vincente;
- frequenze dei valori scelti, bordo della griglia, tempi (anche con addestramenti condivisi; il
  totale coincide con quello degli addestramenti finti);
- che un run mancante (di ricerca, riesecuzione o finale, anche di XGBoost), un run fuori griglia
  o run finali incoerenti fermino l'analisi;
- tabelle, figure e script completo.

**Errori introdotti apposta** (05/12, script fuori dal repository): 33 errori in `analysis.py`
e `figures.py`, uno alla volta. I test ne prendono 31. Dei due mancati, uno (un turno con un
solo seed finale divergente contato come turno senza test) ora è coperto da un controllo
nuovo; l'altro (seed fisso nella chiave dei tempi) non cambia il comportamento, perché i tempi
si leggono solo dai run di ricerca, che hanno tutti seed 100.

**Pilota** (05/12): lo script sul pilota su dati casuali (credit-g, turni 0 e 1, MLP e XGBoost) e
sui risultati finti dell'intero disegno produce tutti i file; le figure sono state guardate una per
una. Sui dati casuali le accuratezze sono vicine al 50%, come atteso.

**Numeri del paper** (controllati sul PDF, arXiv 2106.11189v2, il 03/12/2026): Tabella 2 (MLP,
XGB., MLP+C dei 4 dataset), Tabella 11 (tutte le colonne usate: 28 effetti, tutti coincidenti),
Figura 3 e Figura 6 (frequenze di scelta), Tabella 9 (classi e numero di istanze). Il 05/12 i 40
valori di `paper.py` (Tabella 2 e Tabella 11) sono stati ricontrollati anche sull'estratto in
`docs/reference/`: coincidono. Il conteggio delle feature in Tabella 9 comprende il target
(credit-g 21, phoneme 6, mfeat 217, cnae-9 857): nel progetto sono 20, 5, 216, 856 in ingresso.

## 9. Limiti e punti aperti

- Gli errori standard del paper (`SE_DIFFERENCE`) sono una nostra approssimazione binomiale.
- Le frequenze di SWA e Mix-Up sono lette dalle barre della Figura 6.
- Con 5 turni gli intervalli sono larghi (t con 4 gradi di libertà); la correzione di
  Nadeau-Bengio è pensata per ricampionamenti ripetuti e qui è un'approssimazione.
- Le righe non registrano la macchina: se i run sono divisi tra Mac e Colab, i tempi si
  confrontano solo all'interno di uno stesso turno.
- Le curve sono salvate solo per B1 e CT.
- Non ancora provata su risultati veri.

## 9. Curve di tutte le configurazioni (`retrain.py`)

I run salvano le curve per epoca solo di B1 e CT (`search.CURVE_CONFIGS`). Per le altre
configurazioni `scripts/retrain_curves.py` riaddestra i 4 run di selezione della vincente (seed
100-103) con gli stessi argomenti di `search.run_fold`, e scrive le curve in
`<root>/retrained/curves/`. Il test non viene mai caricato. Lo script si rifiuta di partire se il
codice di training è cambiato rispetto al commit in `DATA_KIND`. I turni già fatti si saltano.

Su CPU il training è deterministico sulla stessa macchina. Per questo `retrain_check.csv` riporta,
per ogni turno, la differenza massima tra i run riaddestrati e quelli salvati: metriche di
training e validazione, e curve di B1 e CT. Sulla macchina dei run è 0 e le curve sono quelle dei
run. Su un'altra macchina i run divergono: le curve sono dello stesso protocollo ma non degli
stessi run, e la figura lo scrive con la differenza massima.
