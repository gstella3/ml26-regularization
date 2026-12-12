# Registro delle decisioni

Scelte del progetto e uso di LLM. Ultimo aggiornamento: 12/12/2026.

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
| 04/12 | Tolta l'ipotesi H3: gli esperimenti 8-13 (leave-one-out) restano e si riportano come stime con intervallo al 95%, senza verdetto | con test di circa 200 esempi (credit-g, cnae-9) l'intervallo è più largo del margine di ±2: H3 sarebbe risultata quasi sempre inconcludente |
| 04/12 | H1 su SWA: si prevede che il crollo del paper **non** si ripeta; esito separato per ciascun effetto | nel paper SWA dà 2,57 su un dataset binario (sotto il 50% di un classificatore costante); con la previsione precedente H1 contraddiceva H2, perché il cocktail ha sempre SWA acceso |
| 04/12 | MLP con 6 livelli nascosti (invece di 3) e inizializzazione He | capacità più vicina al paper; con l'inizializzazione di default e SGD una rete a 6 livelli non impara (prova su `digits`) |
| 04/12 | Nuova configurazione B0+WD (λ > 0): l'effetto di L2 è (B0+WD) − B0 | come per gli altri regolarizzatori e per la colonna WD del paper; riusa la ricerca di B1, +280 addestramenti. Da implementare in `experiments.py` e `results.py` |
| 04/12 | XGBoost rieseguito con il nostro protocollo (18 combinazioni, stessi turni) | confronto con il nostro MLP sugli stessi test; quello del paper usa un'altra split |
| 04/12 | Disegno completo, eseguito in parallelo; nessun taglio che tolga la model selection a una configurazione | ogni modello confrontato ha la propria selezione sulla validazione, come nel paper; con più processi il tempo stimato è 3-5 h |
| 04/12 | Ipotesi riformulate come risultati del paper da verificare (Tabelle 2 e 11), senza previsioni nostre. H1: i tre effetti forti della Tabella 11 (Mix-Up su cnae-9, SWA su mfeat-factors e su cnae-9) risultano rilevanti con lo stesso segno. H2: il guadagno del cocktail su B0 è rilevante e positivo su cnae-9 e trascurabile su phoneme, come nel paper. Sostituisce la voce su H1 qui sopra | gli studenti non vogliono previsioni prima di misurare; la specifica del corso chiede comunque di formulare un'ipotesi; fissare affermazione e regola prima dei risultati evita di scegliere dopo cosa riportare |
| 04/12 | Verdetto solo per H1 e H2; gli altri confronti sono esplorativi (stime con intervallo al 95%) | 22 intervalli per dataset: circa uno può escludere lo zero per caso |
| 04/12 | Pilota e controlli di correttezza solo su `fake_fold` e `digits`; niente MONK | prima del congelamento non si guarda nessun risultato sui 4 dataset, perché la validazione di un turno è il test di un altro |
| 04/12 | Loss pesata: peso di classe × cross-entropy per esempio, media sul numero di esempi; spareggio di XGBoost con la log-loss pesata; i run divergenti non si scelgono mai | definizioni che mancavano; stessa regola per tutti i modelli |
| 04/12 | Strumento: PyTorch | già usato in `data.py` e nella demo |
| 04/12 | Definizioni come nel codice degli autori (Auto-PyTorch, branch `regularization_cocktails`, letto il 04/12). Livelli nascosti: lineare → BN → ReLU → Dropout. Dropout dopo ogni ReLU nascosta, stesso rate, mai sull'input. SWA: media dei pesi a fine ciclo (epoche 15, 45, 105), BN ricalcolata con `update_bn` sul training. SE: 3 snapshot a fine ciclo, media delle probabilità. SE+SWA: il terzo snapshot è il modello SWA. Mix-Up: γ ~ Beta(α, α) per batch, su ogni batch. Sostituisce le proposte su SWA, SE+SWA e Dropout | gli studenti vogliono le definizioni del paper; così H1 confronta la stessa implementazione |
| 04/12 | Loss pesata come gli autori: `nn.CrossEntropyLoss(weight=w)` con la riduzione di default (divide per la somma dei pesi); pesi N / (K · n_c), uguali ai loro. Sostituisce la definizione della loss nella voce qui sopra | come nel codice degli autori |
| 04/12 | Margine per "trascurabile / rilevante": ±1 punto di balanced accuracy (prima proposto ±2) | è la "region of practical equivalence" per il confronto tra classificatori in Benavoli et al. (JMLR 2017), che usano la stessa correzione di Nadeau e Bengio; scelto prima degli esperimenti |
| 04/12 | Dropout dopo la ReLU dei livelli nascosti pari, escluso l'ultimo (con 6 livelli: dopo il 2° e il 4°). Sostituisce "Dropout dopo ogni ReLU nascosta" nella voce sulle definizioni | nel codice degli autori il Dropout è uno per blocco (dopo i livelli 2, 4, 6 e 8 su 9): la lettura precedente era sbagliata. Prova su `digits` in `proposal.md` |
| 04/12 | L2 solo sui pesi, dichiarata come differenza dal paper (gli autori applicano il weight decay di AdamW a tutti i parametri) | è la L2 classica della baseline del corso |
| 04/12 | La configurazione B0+WD (voce del 04/12 qui sopra, "da implementare") è implementata in `experiments.py` e `results.py` con il nome `B0+L2` (λ > 0, ricerca presa da B1) | stesso nome del regolarizzatore usato in `CT-L2` |
| 04/12 | Griglie in `experiments.py` (`GRID`, `grid()`): le combinazioni hanno un ordine fisso, che decide gli spareggi esatti nella selezione; `check_run` rifiuta i valori fuori griglia; un test controlla le combinazioni per configurazione e i totali della proposta (28.640, 20.960) | una sola definizione delle griglie, verificata contro la proposta |
| 04/12 | Versioni esatte in `requirements.txt` (`pip freeze` del `.venv`, macOS, Python 3.14.4; serve Python ≥ 3.12, verificato anche per Linux); in `pyproject.toml` solo i nomi, con `xgboost` aggiunto | la specifica chiede che i risultati siano replicabili |
| 04/12 | Curve per epoca arrotondate a 4 decimali | servono solo per i grafici; file più piccoli per lo zip |
| 04/12 | Run divergente: il training si ferma alla fine della prima epoca in cui la somma delle loss di training o uno dei pesi non è finito; `bacc` e `loss` di tutti i predittori diventano `null` (`results.py` accetta `bacc` nulla solo se anche la loss non è finita) | un run divergente non si sceglie mai: continuare fino a 105 epoche costa tempo e non cambia nulla |
| 04/12 | Dal seed del run si ricavano 4 seed indipendenti: inizializzazione, ordine dei batch, Mix-Up, Dropout | con lo stesso seed tutte le configurazioni partono dagli stessi pesi e vedono gli stessi batch: le differenze vengono dai regolarizzatori |
| 04/12 | Run divergenti nella riesecuzione e nella stima finale (proposta del 04/12, confermata dagli studenti): una combinazione con un seed divergente tra 100 e 103 non si sceglie; un run finale divergente si conta e si riporta, la media del turno si fa sui seed rimasti; se divergono tutti e 5 i seed, il turno manca e l'intervallo si calcola sulle differenze rimaste | stessa regola dei run divergenti nella ricerca; nessun dato si scarta senza dirlo |
| 04/12 | Meno di 3 combinazioni valide (non divergenti) nella ricerca: si riaddestrano quelle che ci sono; se nessuna è valida, la configurazione non ha vincente in quel turno e si riporta come mancante | regola che mancava; non si sceglie mai un run divergente |
| 04/12 | Esperimenti veri solo da codice salvato con commit: `run_experiments.py` rifiuta di partire con modifiche non salvate (commit `-dirty`) o senza Git. Il pilota usa `fake_fold` e scrive in una cartella marcata come "fake", che non si può mescolare con i risultati veri | la regola del congelamento diventa un controllo; ogni riga dei risultati porta il commit esatto del codice |
| 04/12 | Inizializzazione He solo sui livelli nascosti; livello d'uscita con il default di PyTorch. Precisa la voce su He | He è pensata per i livelli seguiti da una ReLU; è la rete della prova su `digits` del 04/12 |
| 05/12 | Anche i file non tracciati da Git rendono il codice `-dirty`: con un file nuovo non aggiunto al commit gli esperimenti veri non partono. Precisa la voce del 04/12 sul codice salvato con commit | un file di codice mai aggiunto a Git resterebbe fuori dal commit scritto nelle righe (code review del 05/12) |
| 05/12 | Copia del codice senza Git (lo zip della consegna): gli esperimenti veri partono solo con l'opzione `--no-git` e le righe portano il commit `unknown`; dove Git c'è, l'opzione è rifiutata | la consegna deve essere replicabile dallo zip, che non contiene `.git`; nel nostro repository il controllo del commit resta com'è |
| 05/12 | Una cartella di risultati veri accetta un solo commit: il primo run lo scrive nel marcatore `DATA_KIND`, una ripresa con un altro commit si ferma. Nel notebook il commit si fissa (`COMMIT`) invece di prendere sempre l'ultimo | una ripresa dopo un `git pull` mescolerebbe due versioni del codice nella stessa scelta del modello |
| 05/12 | Spareggi: la balanced accuracy di validazione si confronta arrotondata a 10 decimali, nella ricerca e nella media dei 4 seed; nei file resta il valore pieno. Precisa la voce del 04/12 sugli spareggi | la stessa frazione di esempi corretti per classe può dare float diversi nell'ultima cifra (0,9800000000000001 e 0,9799999999999999 con 10 classi × 40): lo spareggio fissato (loss, poi ordine della griglia) non verrebbe mai applicato |
| 05/12 | Esperimenti su CPU, anche su Colab (runtime CPU); `--device cpu` è il default. Sostituisce la T4 della proposta (sezione "Tempi") | con reti così piccole la GPU non accelera (misura sulla GPU dell'M2 in `proposal.md`); su CPU i run sono deterministici ([model.md](model.md)) |
| 05/12 | Se ognuna delle 3 migliori combinazioni ha un seed divergente nella riesecuzione, la configurazione non ha vincente in quel turno e si riporta come mancante (non si passa alla quarta). Precisa la voce del 04/12 sui run divergenti. Proposta di Claude, confermata dagli studenti il 05/12 dopo la prova su `digits` | stessa regola del caso "nessuna combinazione valida"; nessuna riesecuzione in più decisa durante gli esperimenti; su `digits` nessuno dei 3072 run della ricerca diverge e il caso stimato ha circa lo 0,5% di probabilità di capitare almeno una volta in tutto l'esperimento ([search.md](search.md), sezione 6) |
| 05/12 | Curve per epoca con 4 cifre significative. Sostituisce "arrotondate a 4 decimali" (04/12) | con 4 decimali le loss sotto 0,00005 diventano 0 e la coda delle curve sparisce in scala logaritmica |
| 05/12 | `seconds` di una riga: durata dell'addestramento sulla prima riga che lo usa, 0 sulle altre righe dello stesso addestramento (configurazioni con lo stesso training) | la somma dei `seconds` dà il tempo di calcolo; prima un addestramento condiviso era contato più volte |
| 05/12 | Ogni riga porta la versione di PyTorch (`torch`) | Mac e Colab possono avere versioni o build diverse: va saputo quale ha prodotto ogni run |
| 05/12 | Dopo una modifica del disegno (parametri o valori della griglia), la ripresa si ferma se trova righe fuori dalla griglia attuale: i nuovi run vanno in un'altra cartella | le righe già salvate appartengono a un altro esperimento |
| 05/12 | XGBoost rieseguito con il nostro protocollo: confermato dagli studenti dopo averne discusso il ruolo (non entra in H1 e H2; confronto esplorativo con B1 e con il cocktail sugli stessi test). Conferma la voce del 04/12 | i valori della Tabella 2 vengono da un altro test e non si possono confrontare con i nostri; il costo è basso |
| 05/12 | XGBoost: un run per combinazione nella ricerca (seed 100) e un run finale per turno (seed 0); nessuna riesecuzione con altri seed | senza campionamento di righe o colonne XGBoost è deterministico: seed e numero di thread non cambiano le predizioni (verificato su `digits`: [search.md](search.md), sezione 8) |
| 05/12 | XGBoost: spareggi come per l'MLP (balanced accuracy a 10 decimali, poi log-loss pesata di validazione, poi ordine della griglia `learning_rate`, `max_depth`, `n_estimators`); parametri fissi `tree_method="hist"`, un thread, nessun early stopping; i parametri di campionamento e regolarizzazione degli alberi scritti in `FIXED` con i valori di default di XGBoost 3.4.1 (niente campionamento), gli altri al default; pesi degli esempi = pesi di classe N / (K · n_c) del training | stessa regola di scelta e stessa loss pesata dell'MLP; i pesi sommano a N, quindi `reg_lambda` e `min_child_weight` restano sulla loro scala |
| 05/12 | XGBoost: balanced accuracy e log-loss calcolate con la funzione dell'MLP (`train.metrics`), con le log-probabilità ricavate dai margini (log-softmax in float64) | stessa definizione per i due modelli; `log(predict_proba)` dà una loss infinita se una probabilità è arrotondata a 0 |
| 05/12 | Righe di XGBoost nello stesso formato dell'MLP, configurazione `XGB`, in `raw/<dataset>/XGB/`, con la versione di XGBoost; stessa cartella e stesso commit dei run dell'MLP. In ogni compito (dataset, turno) XGBoost gira prima dell'MLP; `--models` ne sceglie uno. Precisa "risultati in un file separato" della proposta | `load_all` restituisce entrambi: l'analisi appaia MLP e XGBoost per turno |
| 05/12 | Sul Mac: il pacchetto carica XGBoost prima di PyTorch, `xgb.py` si rifiuta di partire se PyTorch è stato caricato prima, e XGBoost si addestra solo con PyTorch su un thread (anche nei test, `tests/conftest.py`) | XGBoost e PyTorch usano due librerie OpenMP diverse: con PyTorch caricato prima XGBoost va in segmentation fault, con PyTorch su più thread la prima operazione parallela dopo XGBoost si blocca (torch 2.15.0, xgboost 3.4.1). Con il nuovo ordine i risultati dell'MLP non cambiano ([search.md](search.md), sezione 8). Su Linux (Colab) non provato |
| 05/12 | Senza XGBoost (sul Mac: senza `libomp`) il pacchetto si importa lo stesso e solo `xgb.py` fallisce; l'ordine PyTorch/XGBoost si controlla sulle posizioni in `sys.modules`; i parametri di campionamento e regolarizzazione di XGBoost sono scritti in `FIXED` con i valori di default, controllati da un test. Precisa le due voci qui sopra | code review della fase 4: prima ogni `import regabl` richiedeva XGBoost, il controllo non vedeva `import torch, xgboost` prima di `regabl`, e i default nel file YAML erano scritti a mano |
| 05/12 | L'analisi sceglie la vincente con la regola dei run (`search.select_winner`, `xgb.select_winner`); `selection.py` è tolto. Si ferma solo se un run manca o è incoerente; run divergenti e turni senza vincente si contano. Sostituisce le voci del 03/12 su `selection.py` e sull'analisi che si ferma | una sola regola: l'analisi usa le vincenti dei run finali; i casi previsti dalle voci del 04/12 e del 05/12 sui run divergenti non fermano l'analisi |
| 05/12 | Un confronto usa solo i turni in cui entrambe le configurazioni hanno un valore di test; con meno di 2 turni appaiati non c'è intervallo e l'esito è "not evaluable" | regola che mancava per i turni senza vincente o senza test; decisa prima dei risultati (piano della fase 5, approvato dagli studenti) |
| 05/12 | Verdetto (margine ±1) solo nei 5 confronti di H1 e H2, anche nei file e nelle figure: niente verdetto negli altri confronti, niente banda ±1 nella figura del leave-one-out | applica la voce del 04/12 "verdetto solo per H1 e H2" |
| 05/12 | Bordo della griglia contato solo per i parametri con almeno 3 valori nella griglia della configurazione (MLP: `lr`, `weight_decay`; XGBoost: `learning_rate`, `max_depth`); per gli altri solo la frequenza dei valori scelti | con 2 valori ogni scelta sta al bordo |
| 05/12 | Tempo di un addestramento: media sui run di ricerca (seed 100); un addestramento condiviso (righe con `seconds` 0) prende la durata della riga che ce l'ha; il totale conta ogni addestramento una volta. Il costo in più di SE e SWA non si misura a parte | il retraining finale usa più dati; SE e SWA condividono l'addestramento della configurazione senza di loro |
| 05/12 | Tempi confrontabili solo tra run della stessa macchina: `times_total.csv` riporta le versioni di PyTorch e XGBoost e l'analisi avvisa se sono più di una | le righe non registrano la macchina; le configurazioni di uno stesso turno girano nello stesso processo |
| 05/12 | Output aggiunti all'analisi: tempi di calcolo, figura `xgb` (con MLP + cocktail − XGBoost della Tabella 2 in grigio), tabella dei verdetti, tabella compatta (righe scelte dagli studenti con `--compact-configs`), frequenze dei valori scelti, bordo della griglia, run divergenti. Nei file i valori sono in inglese; nelle curve la banda è limitata ai valori possibili (loss ≥ 0, accuratezza ≤ 1) | chiesti dagli studenti perché i risultati coprano tutto il lavoro, efficienza compresa (la specifica la chiede nella discussione) |
| 06/12 | Tutta la cartella `results/` è esclusa da Git (prima solo `raw/`, `curves/`, `pilot/` e `DATA_KIND`); le cartelle `--out` di esperimenti e analisi vanno dentro `results/` o fuori dal repository. Precisa la voce del 05/12 sui file non tracciati | l'analisi scrive per default in `results/analysis/`, che non era esclusa: un suo file non tracciato rende il codice `-dirty` e gli esperimenti veri non ripartono (revisione del codice del 06/12, riprodotto in una copia del repository) |
| 06/12 | Esperimenti veri tutti su Colab (runtime CPU), come nella proposta; prima, pilota su Colab con `--fake` (`PILOT = True` nel notebook, stesso comando misurato sul Mac) | scelta degli studenti (proposta alternativa di Claude: tutto sul Mac). XGBoost e PyTorch insieme su Linux non sono provati ([search.md](search.md), sezione 8) e il tempo su Colab non è misurato: il pilota controlla entrambi |
| 06/12 | Righe della tabella compatta del poster: B0, B1, B0+L2, B0+DO, B0+BN, B0+SE, B0+SWA, B0+MU, CT, XGB e le tre righe del paper (`figures.COMPACT_ROWS`, default di `--compact-configs`) | scelte dagli studenti prima degli esperimenti: baseline, ogni regolarizzatore su B0 come nella Tabella 11 del paper, cocktail e XGBoost; la tabella completa resta nei file consegnati |
| 06/12 | Sul poster la matrice degli effetti (`effects_matrix`, [analysis.md](analysis.md) sezione 7) al posto della figura a punti, che passa negli extra | scelta degli studenti prima degli esperimenti: nella figura a punti le barre del paper su credit-g (± 10) schiacciano le nostre |
| 06/12 | Riferimenti della proposta completati (autori, sede, volume, pagine, anno, collegamento), controllati sulle fonti ufficiali; le pagine dell'articolo su SWA (UAI 2018) restano da verificare | la specifica chiede la bibliografia completa (sezione 9); fonti in `proposal.md`, "Riferimenti" |
| 06/12 | Niente pilota su Colab (sostituisce "prima, pilota su Colab" nella voce del 06/12 sugli esperimenti): il primo run è quello vero, credit-g turni 0 e 1, che controlla XGBoost e PyTorch insieme su Linux e misura il tempo | scelta degli studenti: il pilota su dati casuali è già stato fatto sul Mac |
| 06/12 | Risultati di tutti e due in una cartella di Drive condivisa (`ml26_results`), dataset diversi per ognuno; il notebook (in inglese) non chiede niente: commit dei run già nella cartella (`DATA_KIND`), altrimenti l'ultimo di `feature/proposal`; una cella per persona (phoneme; credit-g, mfeat-factors, cnae-9); niente pilota né cartella locale di riserva. Sostituisce `COMMIT` da fissare a mano (voce del 05/12) | scelta degli studenti: ogni dataset ha i suoi file, quindi due persone non scrivono mai lo stesso file; il commit preso dalla cartella è lo stesso per tutti |
| 07/12 | credit-g, mfeat-factors e cnae-9 eseguiti sul Mac (M2, 4 processi, `mac_runner.ipynb`), stesso commit 2445aa7, risultati in `results/mac`; phoneme resta su Colab. I run di Colab su questi 3 dataset non si usano. Precisa la voce del 06/12 sugli esperimenti tutti su Colab | scelta degli studenti: su Colab l'MLP era 10-13 volte più lento che sul Mac (tempi ricavati dai file su Drive). Ogni dataset resta su una sola macchina; i tempi di phoneme non si confrontano con quelli degli altri dataset (voce del 05/12 sui tempi) |
| 08/12 | Tutti i risultati veri in una sola cartella, `results/real`, indicata in `mac_runner.ipynb` (`OUT`, ora con i 4 dataset): run, log, curve riaddestrate, analisi. phoneme copiato da `phoneme_results.zip` della cartella di Drive (stesso commit 2445aa7, run completi, nessuna divergenza); nei turni 0 e 1 di phoneme le righe vengono da due build di PyTorch (2.15.0+cpu e +cu132), sempre su CPU. Sostituisce `results/mac` della voce del 07/12 | chiesto dagli studenti: una cartella sola, scritta nel codice, perché tutto sia riproducibile; le cartelle fatte a mano fuori dal codice sono state tolte |
| 08/12 | Curve di tutte le configurazioni ottenute riaddestrando i 4 run di selezione delle vincenti (`retrain.py`, `scripts/retrain_curves.py`, [analysis.md](analysis.md) sezione 9), con il confronto con i run salvati in `retrain_check.csv`: identici per i 3 dataset eseguiti sul Mac; per phoneme (eseguito su Colab) non sono gli stessi run (validazione fino a 3 punti di differenza) e la figura lo dichiara. Sostituisce "se tenerle non è ancora deciso" (uso di LLM del 07/12) | chieste dagli studenti; i run salvano solo le curve di B1 e CT |
| 08/12 | In `figures/extra/` tre figure al posto di sei: `overview` (tutti i confronti), `scores` (tutti i punteggi di test), curve di tutte le configurazioni (una figura per dataset, più un PDF con tutti i turni). `effects`, `xgb`, `agreement`, `effects_vs_B1` restano in `figures.py` ma non vengono scritte. Precisa la voce del 05/12 sugli output aggiunti. Poster invariato | chiesto dagli studenti ("comprimere le figure e far vedere tutto"); la forma è una proposta di Claude, da confermare insieme |
| 08/12 | Tutte le tabelle e figure dell'analisi in una sola cartella, `analysis/figures/`, senza `poster/` ed `extra/`; le curve di B1 e CT per tutti e 4 i dataset. Sostituisce le due cartelle delle voci precedenti | chiesto dagli studenti: una cartella sola; quali figure vanno nel poster lo decidono loro |
| 08/12 | Curve di apprendimento (`curves_<dataset>`, `curves_all_<dataset>`) come media sui 5 turni: per epoca media ± dev. standard dei 4 run di selezione delle vincenti di ogni turno (20 run; in ogni turno la vincente può avere iperparametri diversi); un turno senza vincente è escluso e il titolo lo dice. Turno per turno in `curves_all_folds.pdf`. Sostituisce il turno 1 (`fold=1`) della proposta (sezione "Poster", curve di addestramento) e l'opzione `--fold` di `run_analysis.py` | scelta degli studenti dopo aver visto le curve del turno 1: usa tutti i run invece di uno solo dei 5 turni, come le curve medie sui fold della cross-validation (per esempio `learning_curve` di scikit-learn). Le curve non entrano in nessun numero né verdetto |
| 08/12 | Griglia propria per credit-g e phoneme (`DATASET_GRIDS` ed `EXCLUDED` in `experiments.py`): esclusa la coppia lr 0,1 con momentum 0,9; Dropout 0,1, 0,2, 0,5 e `mixup_alpha` 0,1, 0,2, 1,0; nuovo parametro `numeric`, la trasformazione delle feature numeriche: `standard` (standardizzazione, come nel primo run) o `quantile` (quantili di una normale), stimata sul solo training e scelta sulla validazione come gli altri parametri ([data.md](data.md), 4.3); a parità esatta vince `standard`. Gli altri valori come `GRID`. Per turno 2260 addestramenti di ricerca invece di 768; in tutto 35.880 addestramenti (prima 20.960). mfeat-factors e cnae-9 restano con `GRID` (`numeric` solo `standard`); XGBoost sempre con `standard`. Il paper non usa la trasformazione nei quantili: differenza da dichiarare. Decisa dopo aver visto i risultati del primo run, test compresi; il primo run resta in `results/real` | scelta degli studenti guardando le curve di apprendimento di credit-g e phoneme (oscillanti) e i run bloccati al caso, tutti con lr 0,1 e momentum 0,9 (24 run di credit-g); su phoneme le 40 vincenti con Dropout o Mix-Up hanno tutte il valore più basso della griglia. La trasformazione nei quantili è chiesta dagli studenti per migliorare i dati con una scelta fatta sulla validazione: alcune feature numeriche hanno code lunghe (asimmetria fino a 1,9 sul training del turno 0, circa 0 dopo la trasformazione). Weight decay 0,03 e 0,1 provati e scartati: sul solo training di credit-g (turno 0) la rete senza BN si blocca al caso. Con i valori nuovi nessun run divergente o bloccato in 108 prove sul solo training (credit-g e phoneme, turno 0, seed 100; script fuori dal repository). XGBoost: una trasformazione monotona non cambia l'ordine dei valori di una colonna, su cui gli alberi scelgono gli split |
| 08/12 | Secondo run in `results/real2` (`mac_runner.ipynb`): credit-g e phoneme sul Mac, al commit della griglia nuova; run e curve di mfeat-factors e cnae-9 copiati da `results/real` (`search.copy_runs`) con il loro commit 2445aa7, perché i loro risultati vanno bene (scelta degli studenti). Le righe salvate prima di `numeric` si leggono con `numeric` = `standard` (`PARAM_DEFAULTS` in `experiments.py`). Una cartella può avere un commit per dataset; l'analisi elenca i commit di ogni dataset. `results/real` si analizza solo con il commit d410c31: con il codice nuovo i run di credit-g e phoneme sono fuori griglia. Sostituisce `results/real` come cartella dei risultati (voce del 08/12) e precisa la voce del 05/12 su un commit per cartella | con la griglia invariata il codice nuovo dà gli stessi run: 12 run di ricerca di cnae-9 e mfeat-factors (turno 0) riaddestrati con differenze 0 (script fuori dal repository); il controllo completo è `retrain_check.csv` dopo il run. Tutti e 4 i dataset sul Mac: i tempi si possono confrontare |
| 08/12 | Curve di apprendimento (`curves_<dataset>`): la baseline B0 e, per ogni dataset, le 2 configurazioni dell'MLP con la balanced accuracy di validazione più alta, in media sui turni (solo configurazioni con una vincente in ogni turno; a parità, l'ordine di `CONFIGS`), dalle curve riaddestrate; senza curve riaddestrate la figura non c'è ([analysis.md](analysis.md), sezione 7). Sostituisce le curve di B1 e CT (voci del 08/12). B0 come baseline: proposta di Claude, confermata dagli studenti | scelta degli studenti dopo aver visto le curve del primo run: B1 e CT non sono tra le 2 migliori sulla validazione in nessuno dei 4 dataset. La scelta usa solo la validazione e le curve non entrano in nessun numero né verdetto; le prime configurazioni possono differire di pochi decimi, quindi la figura illustra e non classifica |
| 08/12 | L'analisi (`make_all`) scrive solo le due tabelle, `effects_matrix` (punti guadagnati su B0 da ogni regolarizzatore e dal cocktail, con H1 e H2) e `curves_<dataset>`. Tolte dal codice (`figures.py`) le altre figure: `cocktail_loo`, `overview`, `scores`, `curves_all_<dataset>`, `curves_all_folds.pdf` (curve turno per turno), `effects`, `xgb`, `agreement`, `effects_vs_B1`; i loro numeri restano in `comparisons.csv` e `summary.csv` ([analysis.md](analysis.md), sezione 7). Sostituisce le figure delle voci del 05/12 sugli output aggiunti e del 08/12 su `figures/extra/`, sulla cartella unica e sulle curve turno per turno | scelta degli studenti: solo le figure che useranno |
| 08/12 | Nomi delle cartelle: il secondo run, `results/real2`, diventa `results/real` (rinominata a run finito; `OUT` in `mac_runner.ipynb`, README); il primo run, prima `results/real`, è in `results/old` (`SOURCE` nel notebook) e si toglierà alla fine. Sostituisce i nomi delle cartelle nelle voci del 08/12 | scelta degli studenti: `results/real` sono i risultati veri, il primo run non serve più |
| 08/12 | Terzo run, su tutti e 4 i dataset, in `results/real` (`mac_runner.ipynb`): la profondità della rete entra nella griglia di tutti i dataset (`layers`: 6 o 2 livelli nascosti; a parità esatta 6, la rete dei run precedenti); con 2 livelli il Dropout va dopo il 1°. credit-g aggiunge weight decay 0,03; phoneme usa Dropout e `mixup_alpha` 0,05, 0,1, 0,2 (invece di 0,1, 0,2, 0,5 e 0,1, 0,2, 1,0). Gli altri valori come nella voce del 08/12 sulla griglia propria. In tutto 72.560 addestramenti (prima 35.880). Il primo e il secondo run non si usano: stanno in `results/old` (il secondo in `results/old/real2`, con le figure di prova in `results/old/preview`). Sostituisce la griglia e i nomi delle cartelle delle voci del 08/12. Il paper usa 9 livelli: differenza da dichiarare | scelta degli studenti dopo le curve di apprendimento del secondo run (credit-g: training circa 95%, validazione circa 70%; phoneme: zigzag e divario tra training e validazione); valori proposti da Claude dopo prove sulla validazione dei run (script fuori dal repository): su credit-g la rete a 2 livelli guadagna 3-6 punti di validazione con curve lisce; su phoneme le vincenti hanno quasi sempre il Dropout e il Mix-Up più bassi. Scartati 512 unità (su phoneme peggio e 2,3-4 volte più lento) e Mix-Up 2,0 (differenza nel rumore). Decisa dopo aver visto i risultati dei run precedenti, test del primo run compresi |
| 09/12 | `effects_matrix` senza le cornici e gli esiti di H1 e H2: i verdetti restano solo in `hypotheses.md`. Precisa la voce del 05/12 sul verdetto nelle figure | scelta degli studenti dopo aver visto i risultati: la figura mostra gli effetti, i verdetti stanno nella tabella delle ipotesi |
| 09/12 | Due dataset nuovi, adult (task 233099) e bank-marketing (233110), su un ramo a parte (`feature/new-datasets`). Split creati come gli altri (5 parti, seed 0): `make_splits.py` crea solo i file che mancano e non tocca quelli esistenti. Griglia propria (`DATASET_GRIDS`): momentum 0,9 e 256 unità fissi, gli altri valori come `GRID` (lr 0,01, 0,03, 0,1; weight decay 0, 1e-4, 1e-3, 1e-2; 6 o 2 livelli; Dropout 0,2, 0,5; `mixup_alpha` 0,2, 1,0; `numeric` standard): 384 addestramenti di ricerca per turno, 6640 in tutto per i due dataset. Gli altri 4 dataset non si rieseguono: i loro run si copiano da `results/real` (commit 4d5a191) in `results/real6` (`mac_runner.ipynb`). H1 e H2 non cambiano. Numeri del paper dei due dataset in `paper.py` dall'estratto, non ancora controllati sul PDF | scelta degli studenti dopo le curve del terzo run (credit-g in overfitting; su phoneme la loss di validazione sale): cercavano dataset con curve lisce, effetti visibili dei regolarizzatori e un confronto con XGBoost. Dataset proposti da Claude tra i 40 del paper, guardando le curve di LCBench (Zimmer et al., 2021) e la Tabella 11 (cocktail +5,55 e +7,91). Momentum e unità fissati per il tempo (circa 16 ore con 4 processi, stima): sui run di ricerca esistenti (solo validazione) fissarli costa al più 0,7 punti, mentre fissare i livelli costa fino a 2,2 punti. Decisa dopo prove sulla validazione del turno 0 dei due dataset, che è il test del turno 1 (script fuori dal repository): prove su singole combinazioni prima di fissare la griglia, poi una piccola ricerca (76 addestramenti, seed 100) dopo; la griglia non è cambiata dopo la ricerca |
| 10/12 | Curve di apprendimento (`curves_<dataset>`) dall'epoca 0: la rete di ogni run prima del training, con lo stesso seed di inizializzazione (`retrain.initial_point`), aggiunta alle curve riaddestrate; asse "epoch". Il training e le curve salvate dai run non cambiano ([analysis.md](analysis.md), sezione 9) | scelta degli studenti dopo le prime curve di adult e bank-marketing: dall'epoca 1 l'asse mostra solo la coda della discesa (nel turno 0 la loss scende già del 70-96% nella prima epoca) e ingrandisce il rumore tra un'epoca e l'altra; i denti alle epoche 15 e 45 sono i riavvii dello schedule del paper |
| 12/12 | `effects_matrix` solo con mfeat-factors, cnae-9, adult e bank-marketing (`figures.MATRIX_DATASETS`, opzione `--matrix-datasets` di `run_analysis.py`). credit-g e phoneme restano nelle tabelle, in `comparisons.csv` e in `hypotheses.md`; H2 su phoneme si riporta comunque. Precisa la voce del 06/12 sulla matrice degli effetti nel poster | scelta degli studenti dopo aver visto i risultati, test compresi: da dichiarare. Restano cnae-9 e mfeat-factors, su cui si valutano H1 e H2 (cnae-9) |
| 12/12 | Cartelle dei risultati: `results/real6` diventa `results/real`; il terzo run (prima `results/real`) va in `results/old/real3`, il pilota in `results/old/pilot`, le figure di prova in `results/old/preview6` e `results/old/preview_figures`. In `mac_runner.ipynb` `OUT` è `results/real` e `SOURCE` è `results/old/real3`. Sostituisce i nomi delle cartelle nelle voci del 08/12 e del 09/12 | scelta degli studenti: in `results/` restano solo i risultati da consegnare (`real`) e il materiale superato (`old`). Nessun file è stato cancellato |
| 12/12 | `results/real` entra in Git (`.gitignore`: `results/*` tranne `results/real/`); `results/old` e le altre cartelle di `results/` restano escluse. Precisa la voce del 06/12 su `results/` | chiesto dagli studenti: i risultati devono vederli tutti e due. Un file nuovo in `results/real` rende il codice `-dirty`: i nuovi run vanno in un'altra cartella (`local_runner.ipynb` usa `results/rerun`) |
| 12/12 | Stessa griglia su mfeat-factors, cnae-9, adult e bank-marketing: momentum 0,9 e 256 unità fissi anche su mfeat-factors e cnae-9 (`DATASET_GRIDS`); credit-g e phoneme restano con la loro griglia. Le righe di ricerca e di riesecuzione nella griglia nuova sono copiate dai run di prima (`search.copy_selection_runs`, commit 4d5a191); le riesecuzioni delle nuove 3 migliori e tutti i run finali sono rifatti al commit a61753c, con lo stesso codice di training (curve riaddestrate identiche ai run salvati in tutti i turni). Cambiano 57 vincenti su 100 su mfeat-factors e 73 su cnae-9. I risultati di prima sono in `results/old/real6`; `mac_runner.ipynb` costruisce la cartella nuova (`COMMIT` a61753c, `SOURCE` `results/old/real6`). Sostituisce `GRID` per mfeat-factors e cnae-9 (voce del 08/12 sul terzo run) e precisa la voce del 08/12 su un commit per dataset: mfeat-factors e cnae-9 hanno righe di due commit | scelta degli studenti dopo aver visto i risultati, test compresi: la griglia deve essere la stessa per i 4 dataset del poster. Da dichiarare |
| 12/12 | Tabelle e figure di `analysis/figures/` (tabella principale e compatta, `effects_matrix`, curve) solo con mfeat-factors, cnae-9, adult e bank-marketing (`figures.FIGURE_DATASETS`, opzione `--figure-datasets`; prima `MATRIX_DATASETS` e `--matrix-datasets`); credit-g e phoneme restano in `comparisons.csv`, `summary.csv` e `hypotheses.md`. Precisa la voce del 12/12 su `effects_matrix` | scelta degli studenti dopo aver visto i risultati: da dichiarare |
| 12/12 | Tabella 2 del paper per adult e bank-marketing (MLP, XGBoost, MLP+C) controllata sul testo di arXiv 2106.11189 (ar5iv): valori uguali a `paper.py`; la Tabella 11 di questi due dataset resta da controllare sul PDF. Precisa la voce del 09/12 | servono nella tabella dei risultati del README e del poster |
| 12/12 | `README.txt` della consegna in inglese (eccezione a "documentazione in italiano" di `CLAUDE.md`): struttura del progetto, istruzioni d'uso e risultati, al posto di un report; i file `.md` non entrano nello zip | scelta degli studenti |
| 12/12 | Tolta da `CLAUDE.md` la regola "Il poster lo scrivono solo gli studenti": Claude può proporre i testi del poster, che gli studenti rivedono; va scritto nella dichiarazione sull'uso dell'AI | scelta degli studenti dopo averne parlato con il docente (riferito dagli studenti) |
| 12/12 | credit-g e phoneme tolti dal progetto consegnato: codice (`TASK_IDS`, griglie, `EXCLUDED` ora vuoto, numeri del paper), H2 solo su cnae-9, test, `splits/`, run e curve di `results/real` (tolti con `git rm`: restano nella storia di Git e in `results/old`), analisi rigenerata, notebook (`colab_runner.ipynb` tolto), `README.txt`. `DATASETS` = mfeat-factors, cnae-9, adult, bank-marketing. Restano nel codice, senza uso, `EXCLUDED` e l'opzione `numeric` = `quantile`, nate per i due dataset. I `.md` (fuori dallo zip) li citano ancora come storia. Sostituisce la parte su phoneme di H2 (voce del 04/12) e le voci del 12/12 su `FIGURE_DATASETS` per i CSV | scelta degli studenti dopo aver visto i risultati, test compresi: da dichiarare. H2 su phoneme era fissata prima degli esperimenti |
| 12/12 | Ore di calcolo non citate nei testi consegnati (`README.txt`, notebook); `times_per_training.csv` e `times_total.csv` restano nell'analisi, con il loro codice | scelta degli studenti: i run non sono stati eseguiti tutti sulla stessa macchina |

## Da confermare insieme

| Punto | Proposta attuale |
| --- | --- |
| Divisione del lavoro | Persona 1: dati, analisi, grafici. Persona 2: modello, regolarizzatori, grid search |

## Uso di LLM

Claude (Anthropic) è stato usato per:

- configurazione del repository, README, notebook Colab;
- codice della demo (`demo.py`, `run_experiments.py`, `test_split.py`);
- `data.py`, `make_splits.py`, `test_data.py`;
- `results.py`, `experiments.py`, `selection.py`, `paper.py`, `analysis.py`, `figures.py`, `run_analysis.py` e relativi test (le figure del poster sono generate dal codice; impaginazione e testi del poster sono degli studenti);
- documentazione in `docs/` e `CLAUDE.md`, compreso il riordino del 29/11;
- revisione critica del disegno sperimentale e proposte di soluzione (04/12, in chat; codice
  solo come esempio: loss pesata e arrotondamento delle curve); trascrizione in `proposal.md`
  e qui della rimozione di H3, decisa dagli studenti; misura dei tempi e prova
  dell'inizializzazione a 6 livelli su un M2 (script fuori dal repository, dati casuali e
  `digits`); aggiornamento di `proposal.md` e di questo registro con le scelte del 04/12
  (H1, 6 livelli e He, B0+WD, XGBoost, disegno completo in parallelo), decise dagli studenti. Indicare quali osservazioni
  vengono adottate.
- rilettura dell'intera proposta (04/12, in chat) e applicazione delle correzioni scelte dagli
  studenti: ipotesi senza previsioni, verdetto solo per H1 e H2, pilota senza MONK, loss
  pesata, spareggi, run divergenti, riga PN/B0, riquadro di validazione nel poster, riferimenti
  a XGBoost e He; prova di `MLPClassifier` a 6 livelli su `digits` (script fuori dal repository).
- lettura del codice degli autori (Auto-PyTorch, branch `regularization_cocktails`) per SWA, SE,
  Dropout, BN, Mix-Up e loss pesata (04/12); trascrizione in `proposal.md` e qui delle
  definizioni scelte dagli studenti ("come nel paper") e di PyTorch come strumento.
- ricerca e verifica sul testo di Benavoli et al. (2017) del margine di 1 punto per il
  confronto tra classificatori (04/12); il margine di ±1 è stato scelto dagli studenti.
- verifica dei parametri fissi (04/12): rilettura del codice degli autori (rete, scheduler,
  AdamW, data loader, Mix-Up) e prova della griglia su `digits` (script fuori dal repository);
  correzioni applicate su richiesta degli studenti: posizione del Dropout, L2 solo sui pesi
  dichiarata come differenza, confronto tra λ e il weight decay del paper. Schemi del training e
  delle configurazioni mostrati in chat.
- verifica della pubblicazione del paper (04/12): atti di NeurIPS 2021 (vol. 34, pp. 23928-23941);
  confronto delle righe dei nostri 4 dataset nelle Tabelle 2 e 11 tra l'estratto in
  `docs/reference/` (arXiv v2) e la versione pubblicata: valori identici.
- fase 1 del codice (04/12), approvata dagli studenti prima di iniziare: ambiente `.venv` e
  `requirements.txt`; esecuzione dei test esistenti, anche con i dati OpenML; griglie,
  `B0+L2`, `fits`, `same_training` e `RERUN_TOP` in `experiments.py`; riuso delle ricerche
  generalizzato e curve arrotondate in `results.py`; `tests/test_experiments.py`;
  aggiornamento di README, `results.md` e `docs/README.md`. Poi code review del codice della
  fase 1 e correzioni richieste dagli studenti: errore chiaro per un parametro senza valori in
  `GRID`, verifica di `requirements.txt` per Linux con Python 3.12 e 3.13 (`pip install
  --dry-run`), rimandi nel registro e nel README.
- fase 2 del codice (04/12), piano approvato dagli studenti prima di iniziare (con le scelte
  su run divergenti e seed separati): `model.py`, `train.py`, `tests/test_model.py`,
  `tests/test_train.py`, `scripts/check_model.py` (confronto con `MLPClassifier`, griglia di
  B0 e prova di He contro Glorot su `digits`, misura dei tempi su `fake_fold`); `bacc` nulla
  accettata in `results.py`;
  `docs/model.md` e `docs/regularizers.md`; rilettura del codice degli autori per lo
  scheduler (passo a fine epoca) e per SE/SWA. Poi code review della fase 2 e correzioni
  richieste dagli studenti: BN del modello SWA ricalcolata su batch rimescolati come gli
  autori (con prova su `digits` ordinato per classe, fuori dal repository), divergenza
  controllata anche sui pesi, `bacc` nulla solo con loss non finita, `curves` obbligatorio,
  doppioni tolti dalla documentazione; proposta (da confermare) per i run divergenti nella
  riesecuzione e nella stima finale; prova dei test con 12 errori introdotti apposta in
  `model.py`, `train.py` e `results.py`, uno alla volta, e prova dell'epoca in cui diverge He
  con learning rate costante su `digits` (script fuori dal repository).
- fase 3 del codice (04/12), piano approvato dagli studenti prima di iniziare (con le scelte
  su run divergenti, meno di 3 combinazioni valide e codice salvato con commit): `search.py`,
  `run_experiments.py` riscritto, `hyperparameters.py` e `write_hyperparameters.py` (file
  `hyperparameters-setting.yaml` generato), notebook Colab, `tests/test_search.py`,
  `tests/test_hyperparameters.py`, `docs/search.md`, README; pilota su `fake_fold`; prova dei
  test con 10 errori introdotti apposta in `search.py` (script fuori dal repository).
- code review della fase 3 (05/12, tutto il ramo `feature/proposal` più le modifiche non
  salvate): 15 problemi verificati, più alcuni minori. Correzioni richieste dagli studenti
  ("sistema tutto"): controllo del commit con i file non tracciati, opzione `--no-git` per lo
  zip, un commit per cartella di risultati e `COMMIT` nel notebook, spareggi a 10 decimali,
  Ctrl-C che ferma tutti i processi, CPU come dispositivo, curva salvata prima della riga,
  testi di `hyperparameters-setting.yaml`, `seconds` contato una volta, regola per le 3
  migliori tutte divergenti (proposta da Claude, confermata dagli studenti dopo la prova su `digits`), errore chiaro dopo una modifica
  del disegno, dataset ripetuti, `balanced_accuracy` su `mps`, curve a 4 cifre significative,
  versione di PyTorch nelle righe, test nuovi, documenti allineati (README, `proposal.md`,
  `results.md`, `search.md`, notebook). Prove fuori dal repository: Ctrl-C con Python 3.12,
  3.13 e 3.14 e sullo script vero, un run su `mps`, pilota su `fake_fold` con due turni in
  parallelo, prova delle divergenze su `digits` (3072 run, nessuno divergente). Non corretto: la regola di scelta diversa nel ramo `feature/analysis` (va unificata
  al merge, [search.md](search.md), sezione 7).
- fase 4 del codice (05/12): spiegazione in chat del ruolo di XGBoost nel paper e nel progetto e
  dei motivi per rieseguirlo; prova del determinismo di XGBoost su `digits` e misura dei tempi
  su `fake_fold` (script fuori dal repository). Gli studenti hanno scelto di tenere XGBoost
  rieseguito e approvato il piano prima del codice: `xgb.py`, `--models` in
  `run_experiments.py`, sezione `xgboost` di `hyperparameters.py` (file YAML rigenerato),
  nomi pubblici per le funzioni condivise in `search.py` e `results.py`, `tests/test_xgb.py`.
  Durante il lavoro Claude ha trovato il crash e il blocco di XGBoost con PyTorch sul Mac e
  li ha corretti (`regabl/__init__.py`, controllo dei thread, `tests/conftest.py`), con il
  confronto dei risultati dell'MLP prima e dopo; prova dei test con 17 errori introdotti
  apposta in `xgb.py` (16 presi; quello mancato non cambia il comportamento); controllo su
  `digits`; pilota su `fake_fold`; documenti (README, `search.md`, `results.md`,
  `proposal.md`, `docs/README.md`).
- code review della fase 4 (05/12): 4 problemi; correzioni richieste dagli studenti ("correggi
  tutto"): XGBoost facoltativo nell'import del pacchetto, ordine degli import letto da
  `sys.modules`, default di XGBoost scritti in `FIXED` con un test (modelli identici bit per bit
  a prima), numeri tolti dai documenti dove erano ripetuti.
- unione del ramo `feature/analysis` in `feature/proposal` (05/12), chiesta dagli studenti
  ("se c'è già qualcosa di scritto in altri branch mettili nel mio"): codice e test
  dell'analisi presi senza modifiche; conflitti risolti solo nei documenti (README,
  `docs/README.md`, `proposal.md`, questo registro, dove le voci del 03/12 sono rimaste prima
  di quelle del 04/12); nota in `analysis.md` che le sue regole sono da aggiornare (fase 5).
  Gli altri rami non sono stati modificati.
- domanda sul poster (05/12, in chat): Claude non ha proposto impaginazione né testi, perché
  la specifica vuole il poster fatto interamente dagli studenti; ha solo confrontato la lista
  dei contenuti obbligatori della specifica con le figure e le tabelle prodotte dal codice, e
  ha elencato quale risultato del codice copre ciascuna parte del lavoro (la scelta di cosa
  mettere nel poster resta degli studenti).
- fase 5 del codice (05/12), piano approvato dagli studenti prima di iniziare, con le scelte su
  turni appaiati, verdetti, bordo della griglia e tempi, e gli output aggiunti su loro richiesta:
  `analysis.py` riscritto con le regole del 04-05/12, `figures.py` e `run_analysis.py`
  aggiornati, `selection.py` tolto, test riscritti su risultati finti scritti dal protocollo vero
  (`tests/fake_results.py`), `docs/analysis.md` riscritto, README; ricontrollo di `paper.py`
  sull'estratto del paper; prova sul pilota e sui risultati finti dell'intero disegno, con le
  figure guardate una per una; prova dei test con 33 errori introdotti apposta in `analysis.py`
  e `figures.py` (31 presi; uno coperto poi da un controllo nuovo, l'altro non cambia il
  comportamento; script fuori dal repository).
- revisione del codice dopo la fase 5 (06/12, `/ultrareview` chiesta dagli studenti):
  verifica dei 4 punti trovati. Un problema vero (voce del 06/12 su `results/`). Tre punti minori,
  lasciati come sono: le curve calcolate per tutte le configurazioni ma salvate solo per B1 e CT
  (circa +8-18% di tempo per addestramento su `fake_fold`, risultati identici bit per bit con
  le curve spente; script fuori dal repository), `same_training` che ripete
  `search.training_regs`, `_check_params` che ripete `_DECAY_RULES`. Correzione chiesta
  dagli studenti solo per il primo: `.gitignore`, README, `analysis.md`.
- punti aperti prima degli esperimenti (06/12): elenco in chat, domande agli studenti e
  trascrizione delle loro scelte (esperimenti su Colab, righe della tabella compatta; divisione
  del lavoro lasciata da parte dagli studenti). `COMPACT_ROWS` in `figures.py` con il suo test;
  opzione `PILOT`, tempo trascorso e commento su `COMMIT` vuoto nel notebook Colab; riferimenti
  completati.
- spiegazioni in chat (06/12), senza modifiche al codice: struttura del codice e pilota; figure
  del pilota (analisi rifatta fuori dal repository); come il paper presenta i risultati, con le
  sue figure mostrate dal sito ar5iv; anteprima di figure "in stile paper" con numeri inventati
  (script fuori dal repository, stile non ancora scelto dagli studenti); primo run su Colab,
  CPU o GPU, processi in parallelo e tempi stimati dalle misure sul Mac (su Colab non misurati).
- stile delle figure (06/12): confronto in chat; dopo la scelta degli studenti, `plot_matrix`
  in `figures.py` con i test. Poi revisione dei documenti modificati il 06/12 (`/code-review`) e
  correzioni chieste dagli studenti.
- notebook per la cartella condivisa e commenti del codice senza italiano né date (06/12),
  chiesti dagli studenti.
- stato dei run letto da Drive, tempi su Colab ricavati dai file, e `mac_runner.ipynb` (07/12),
  chiesto dagli studenti ed eseguito da loro; controllo dei run del Mac (righe complete,
  divergenze, curve; solo metriche di validazione, script fuori dal repository); ultima cella
  del notebook cambiata su richiesta: disegna le curve in locale invece di copiare su Drive,
  eseguita da Claude. Analisi completa (`run_analysis.py`) sui 3 dataset del Mac, chiesta dagli
  studenti ed eseguita da Claude, in `results/mac/analysis`; phoneme non ancora incluso.
  Curve di tutte le configurazioni, chieste dagli studenti: riaddestrati i 4 run di selezione
  delle vincenti (codice al commit 2445aa7, script fuori dal repository), identici ai run
  salvati; curve e figure in `results/mac_curves_all`. Se tenerle non è ancora deciso.
- risultati di phoneme e cartella unica (08/12), chiesti dagli studenti: `phoneme_results.zip`
  scaricato dalla cartella di Drive e controllato (righe complete, divergenze, versioni; solo
  metriche di validazione, script fuori dal repository); `retrain.py`,
  `scripts/retrain_curves.py` e `tests/test_retrain.py`; `plot_overview`, `plot_scores` e curve di
  tutte le configurazioni in `figures.py`, opzione `--curves-all` in `run_analysis.py`, test
  aggiornati; `mac_runner.ipynb` con phoneme, `results/real` e la cella di analisi (non eseguito);
  risultati spostati in `results/real` e cartelle fatte a mano (`results/mac`, `mac_curves_all`,
  `mac_figures`, `all`, `colab_phoneme`) spostate nel Cestino; curve riaddestrate e analisi
  eseguite da Claude con gli script del repository; documenti (README, `analysis.md`,
  `docs/README.md`). Prime figure compatte provate prima con script fuori dal repository.
  Analisi dei risultati dei 4 dataset in chat (verdetti, confronti esplorativi, limiti, come
  leggerli); figure in una sola cartella, chiesta dagli studenti; le conclusioni da riportare
  restano degli studenti. Controllo di riproducibilità chiesto dagli studenti: curve riaddestrate
  e analisi rifatte da zero, con gli script del repository, partendo solo da run, curve e
  `DATA_KIND` copiati in una cartella temporanea; tutti i 441 file identici a `results/real`
  (nei PDF esclusa la data di creazione; script di confronto fuori dal repository). Spiegazione in
  chat di turni, curve e media sui turni, con ricerca in letteratura; curve medie sui 5 turni in
  `figures.py` con i test, chieste dagli studenti, e analisi rigenerata.
- griglia propria per credit-g e phoneme (08/12), scelta dagli studenti: `DATASET_GRIDS`,
  `EXCLUDED` e `PARAM_DEFAULTS` in `experiments.py`, opzione `numeric` (standard o quantile)
  in `data.py`, griglia del dataset in `search.py`, `retrain.py`, `results.py`,
  `analysis.py`, `hyperparameters.py` (file YAML rigenerato) e `scripts/check_model.py`;
  `search.copy_runs`; test aggiornati e nuovi; `mac_runner.ipynb` per `results/real2` (non
  eseguito); `data.md`. Spiegazione in chat di cosa si può fare sui dati con scelte sulla
  validazione (la trasformazione nei quantili è stata scelta dagli studenti). Prove sul solo
  training di credit-g e phoneme e riaddestramento di 12 run del primo run (script fuori dal
  repository): il weight decay 0,03 e 0,1 della prima proposta di Claude bloccava la rete ed
  è stato tolto.
- curve delle configurazioni migliori sulla validazione (08/12), chieste dagli studenti:
  `best_on_validation` e `write_curves` in `figures.py`, `plot_curves` con legende e note,
  `make_all` senza l'argomento `root`, test; prova della figura sulle curve riaddestrate di
  mfeat-factors e cnae-9 (fuori dal repository); baseline B0 proposta da Claude e confermata
  dagli studenti. Poi, su loro richiesta, `make_all` ridotto a tabelle, `effects_matrix` e
  curve, e tolto da `figures.py` il codice delle altre figure, con i test e `analysis.md`; nomi
  delle cartelle (`real2` → `real`, `real` → `old`) nel notebook e nei README.
- controllo del secondo run in corso (08/12), chiesto dagli studenti: phoneme, turni 0-3, solo
  righe di ricerca (seed 100) e validazione, confronto con il primo run e confronti appaiati
  dei valori nuovi della griglia, curve delle 2 configurazioni migliori finora riaddestrate (seed
  100, identiche ai run) in `results/preview/` (script fuori dal repository); risultati in chat.

Aggiornare l'elenco a ogni nuovo uso, indicando cosa è stato rivisto dagli studenti.
