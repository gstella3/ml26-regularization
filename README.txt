REGULARIZING MLPs ON TABULAR DATA: AN ABLATION STUDY
====================================================

Progetto di Machine Learning 2026, Università di Pisa.
Autori: [Nome Cognome, email], [Nome Cognome, email]                [DA COMPLETARE]

Paper di partenza: A. Kadra, M. Lindauer, F. Hutter, J. Grabocka, "Well-tuned Simple
Nets Excel on Tabular Datasets", NeurIPS 34, 2021, pp. 23928-23941; versione arXiv v2
nello zip ([NOME DEL PDF]).                                         [DA COMPLETARE]
Uso dell'AI: [NOME DEL FILE].txt.                                   [DA COMPLETARE]


1. IL PROGETTO
--------------

Kadra et al. mostrano che un MLP semplice con un "cocktail" di 13 regolarizzatori, scelto
per dataset, batte XGBoost su 40 dataset tabulari. Noi prendiamo 6 di quei regolarizzatori
(L2, Dropout, BatchNorm, Snapshot Ensembles, SWA, Mix-Up) e misuriamo quanto conta
ciascuno: da solo sulla rete senza regolarizzazione, tutti insieme (cocktail) e togliendone
uno alla volta dal cocktail. Confrontiamo il cocktail con XGBoost eseguito con lo stesso
protocollo, sugli stessi test.

Dataset (OpenML, tutti tra i 40 del paper):

  dataset         task OpenML   esempi   feature   classi   classe più piccola
  mfeat-factors   233093         2.000       216       10   10%
  cnae-9          233108         1.080       856        9   11,1%
  adult           233099        48.842        14        2   23,9%
  bank-marketing  233110        45.211        16        2   11,7%

Anche credit-g e phoneme sono stati eseguiti: i loro risultati sono nei file CSV
dell'analisi, ma non nelle tabelle e nelle figure (sezione 7).


2. CONTENUTO DELLO ZIP                                  [DA ALLINEARE CON LA PULIZIA]
----------------------

  README.txt                    questo file
  [AI].txt                      dichiarazione sull'uso dell'AI
  [paper].pdf                   paper di partenza
  hyperparameters-setting.yaml  iperparametri e range esplorati (generato dal codice)
  requirements.txt              versioni esatte dei pacchetti
  pyproject.toml                pacchetto regabl e dipendenze
  src/regabl/                   tutta la logica
    data.py                     download da OpenML, split, preprocessing
    experiments.py              disegno: configurazioni, griglie, seed
    model.py                    la rete (MLP con 6 o 2 livelli nascosti)
    train.py                    un addestramento, regolarizzatori, predittori (SE, SWA)
    search.py                   protocollo di un turno: ricerca, scelta, run finali
    xgb.py                      XGBoost con lo stesso protocollo
    results.py                  scrittura e lettura dei run (JSON Lines)
    analysis.py                 controlli, confronti, intervalli, ipotesi, tempi
    figures.py                  tabelle e figure
    retrain.py                  curve di tutte le configurazioni (riaddestrando le vincenti)
    paper.py                    numeri del paper (Tabelle 2 e 11)
    hyperparameters.py          contenuto di hyperparameters-setting.yaml
  scripts/
    run_experiments.py          esegue i run (unico punto di ingresso)
    retrain_curves.py           curve di apprendimento di tutte le configurazioni
    run_analysis.py             analisi completa: tabelle, figure, file CSV
    make_splits.py              crea splits/ (già fatto: non rieseguire)
    write_hyperparameters.py    riscrive hyperparameters-setting.yaml
    check_model.py              controlli iniziali su digits e misura dei tempi
  notebooks/local_runner.ipynb  run, curve e analisi con più processi (macOS, Linux, Windows)
  splits/                       assegnazione fissa degli esempi alle 5 parti (seed 0)
  tests/                        test (pytest)
  results/real/analysis/        risultati: tabelle, figure, file CSV (sezione 6)


3. INSTALLAZIONE
----------------

Serve Python >= 3.12 (provato con 3.14 su macOS; requirements.txt verificato anche per
Linux e Windows). Dalla cartella dello zip:

  python3 -m venv .venv
  source .venv/bin/activate          (Windows: .venv\Scripts\activate)
  pip install -r requirements.txt
  pip install -e .

Su macOS XGBoost richiede OpenMP: brew install libomp.
Su Linux senza GPU: prima installare PyTorch 2.15.0 solo CPU (https://pytorch.org).
I dataset si scaricano da OpenML al primo uso.

Controllo dell'installazione: pytest (circa 2 minuti, nessun download).


4. ESECUZIONE
-------------

Lo zip non contiene Git: run_experiments.py richiede l'opzione --no-git (le righe
salvate avranno il commit "unknown").

Tutto il disegno (6 dataset, 20 configurazioni MLP + XGBoost, 5 turni):

  python scripts/run_experiments.py --no-git --out results/rerun --jobs 4
  python scripts/retrain_curves.py --root results/rerun --jobs 4
  python scripts/run_analysis.py --root results/rerun

Tempo: circa 97 ore di CPU per l'MLP (65.909 addestramenti; circa 30 ore con 4 processi
su un Apple M2), 13 minuti per XGBoost. adult e bank-marketing da soli valgono 67 ore.
I run salvati si saltano: dopo un'interruzione basta rilanciare lo stesso comando.

Una parte sola, per controllare la replicabilità (circa 20 minuti con un processo):

  python scripts/run_experiments.py --no-git --out results/check --datasets cnae-9 --folds 0

Le vincenti scelte (iperparametri e val_bacc) si confrontano con le righe di cnae-9,
turno 0, di results/real/analysis/winners.csv. Sulla CPU i run sono deterministici a
parità di macchina e versione di PyTorch: sul nostro Mac, riaddestrando le vincenti
si ottengono gli stessi valori con differenza 0. Su un'altra macchina (o un'altra build
di PyTorch) i run possono differire, e con loro qualche vincente.

Opzioni utili: --datasets, --folds, --models xgb|mlp, --jobs, --fake (pilota su dati
casuali, pochi minuti). Il notebook notebooks/local_runner.ipynb esegue gli stessi
passi, tiene sveglio il computer e riprende dopo un'interruzione.


5. PROTOCOLLO
-------------

Rete: MLP con 6 o 2 livelli nascosti (lineare -> [BatchNorm] -> ReLU -> [Dropout]),
inizializzazione He; SGD con momentum, batch 128, 105 epoche, cosine annealing con
riavvii (15 + 30 + 60 epoche); cross-entropy pesata per classe.

Configurazioni MLP (20):
  B0        rete senza regolarizzazione
  B1        B0 + L2 (la baseline del corso: MLP con momentum e L2)
  B0+X      B0 con un solo regolarizzatore X (X = L2, DO, BN, SE, SWA, MU)
  B1+X      B1 con un regolarizzatore in più
  CT        cocktail: tutti e 6 insieme
  CT-X      cocktail senza X (leave-one-out)

Validazione (per ogni dataset):
  - 5 turni a rotazione: nel turno i la parte i è il test, la parte i+1 la validazione,
    le altre 3 il training. Il test di un turno non entra in nessuna scelta di quel turno.
  - Model selection, separata per ogni configurazione: ricerca a griglia sulla
    validazione (seed 100); le 3 combinazioni migliori si rieseguono con altri 3 seed;
    vince la media più alta della balanced accuracy di validazione sui 4 seed.
  - Model assessment: la vincente si riaddestra su training + validazione con 5 seed e
    si valuta una sola volta sul test del turno.
  - Confronti: differenze appaiate turno per turno, intervallo al 95% con la correzione
    di Nadeau e Bengio.
  - Metrica: balanced accuracy (%).

Griglia (mfeat-factors, cnae-9, adult, bank-marketing): learning rate 0,01 / 0,03 / 0,1;
momentum 0,9; L2 0 / 1e-4 / 1e-3 / 1e-2; 256 unità; 6 o 2 livelli nascosti; Dropout
0,2 / 0,5; Mix-Up alpha 0,2 / 1,0. XGBoost: learning rate 0,03 / 0,1 / 0,3, profondità
3 / 6 / 10, 100 o 300 alberi. Elenco completo: hyperparameters-setting.yaml.


6. RISULTATI
------------

Tutti i numeri vengono da results/real/analysis/ (summary.csv, comparisons.csv,
hypotheses.csv, times_per_training.csv, times_total.csv). Figure: effects_matrix e
curves_<dataset> in results/real/analysis/figures/.

6.1 Balanced accuracy (%), training / validazione / test, media sui 5 turni

                   mfeat-factors        cnae-9               adult                bank-marketing
  B0               100,0/97,3/97,3      100,0/91,5/92,7      91,8/80,5/80,7       98,3/78,2/78,6
  B1               100,0/97,7/97,6      100,0/94,7/94,9      84,0/82,9/82,9       89,3/86,2/86,7
  CT               100,0/98,2/98,4       99,8/93,6/94,3      84,0/83,1/82,9       90,3/87,0/87,2
  XGBoost          100,0/96,7/96,7       97,7/91,9/91,1      86,3/84,5/84,5       88,6/86,8/86,8
  paper MLP+C (test)            98,0                 95,8                 82,4*                86,0*
  paper XGBoost (test)          98,0                 94,9                 79,8*                72,7*

  Training e validazione: run di selezione della vincente (addestrati sul solo training).
  Test: run finali. Paper: un solo split diverso dal nostro, solo confronto qualitativo.
  * valori dall'estratto del paper, da controllare sul PDF.          [DA VERIFICARE]

6.2 Effetto su B0 (punti di balanced accuracy di test, intervallo al 95%)

           mfeat-factors          cnae-9                 adult                  bank-marketing
  +L2      +0,29 [-0,11, +0,69]   +2,20 [-1,32, +5,73]   +2,13 [+1,51, +2,75]   +8,13 [+7,68, +8,58]
  +DO      +0,31 [-0,29, +0,91]   +0,96 [-0,88, +2,81]   +2,17 [+1,76, +2,58]   +7,89 [+7,28, +8,49]
  +BN      +0,34 [+0,04, +0,64]   +0,02 [-1,91, +1,95]   -1,69 [-2,38, -0,99]   -1,87 [-2,26, -1,48]
  +SE      +0,06 [-0,20, +0,32]   -0,07 [-0,88, +0,73]   +1,54 [+1,36, +1,72]   +4,99 [+4,69, +5,29]
  +SWA     +0,01 [-0,36, +0,38]   -0,33 [-1,13, +0,46]   +1,70 [+1,36, +2,03]   +5,56 [+5,22, +5,90]
  +MU      +0,98 [+0,63, +1,33]   +1,22 [-1,40, +3,84]   +1,91 [+1,53, +2,29]   +7,12 [+6,31, +7,94]
  CT       +1,03 [+0,58, +1,48]   +1,57 [-0,70, +3,85]   +2,19 [+1,78, +2,59]   +8,70 [+7,85, +9,54]

  - Dove B0 va in overfitting (adult e bank-marketing: training molto sopra la
    validazione) ogni regolarizzatore tranne BatchNorm aiuta, e L2 da sola recupera quasi
    tutto il guadagno del cocktail (cocktail - B1: +0,06 su adult, +0,57 su
    bank-marketing, intervalli che contengono 0).
  - BatchNorm peggiora adult e bank-marketing.
  - Su mfeat-factors il cocktail supera anche B1: +0,74 [+0,47, +1,01].
  - Togliendo un regolarizzatore dal cocktail, nessuna differenza esclude lo 0.

6.3 Cocktail - XGBoost (test)

  mfeat-factors    +1,67 [+0,30, +3,04]
  cnae-9           +3,15 [-0,57, +6,87]
  adult            -1,54 [-1,91, -1,17]
  bank-marketing   +0,45 [-0,13, +1,03]

6.4 Gli effetti più forti del paper, ripetuti (test, intervallo al 95%)

  effetto                      paper     nostro
  SWA su B0, mfeat-factors     -28,50    +0,01 [-0,36, +0,38]
  SWA su B0, cnae-9            -37,50    -0,33 [-1,13, +0,46]
  Mix-Up su B0, cnae-9          +6,94    +1,22 [-1,40, +3,84]
  cocktail su B0, cnae-9        +8,33    +1,57 [-0,70, +3,85]

  Sono le ipotesi H1 e H2, fissate prima degli esperimenti con la regola di decisione
  (margine di 1 punto): esiti in hypotheses.csv, insieme a H2 su phoneme.

6.5 Tempi (secondi per addestramento, Apple M2, un core)

                   B0       CT       XGBoost
  mfeat-factors    1,5      2,5      4,9
  cnae-9           1,1      1,9      1,3
  adult           35,3     57,1      1,0
  bank-marketing  30,1     45,4      0,9

  In tutto, sui 6 dataset: 97 ore di CPU per l'MLP, 13 minuti per XGBoost.


7. SCELTE FATTE DOPO AVER VISTO I RISULTATI
-------------------------------------------

Il disegno è stato cambiato più volte dopo aver visto i risultati, test compresi; le
stime possono quindi essere ottimistiche:
  - griglie e profondità della rete (2 livelli aggiunti) cambiate dopo il primo e il
    secondo run;
  - adult e bank-marketing aggiunti dopo i primi risultati, scelti tra i 40 dataset del
    paper perché lì il paper riporta grandi guadagni del cocktail (+5,55 e +7,91);
  - momentum e unità fissati su adult e bank-marketing per il tempo di calcolo, poi
    anche su mfeat-factors e cnae-9, per avere la stessa griglia sui 4 dataset;
  - tabelle e figure solo con 4 dataset su 6 (credit-g e phoneme restano nei CSV).
Le ipotesi H1 e H2 e la loro regola di decisione non sono cambiate.


8. DIFFERENZE DAL PAPER
-----------------------

  - ricerca a griglia invece di BOHB;
  - SGD con momentum e L2 invece di AdamW (L2 solo sui pesi);
  - rete con 6 o 2 livelli da 256 unità invece di 9 da 512;
  - 6 regolarizzatori su 13;
  - 5 turni x 5 seed con intervalli appaiati invece di un solo split 60/20/20;
  - XGBoost rieseguito con il nostro protocollo e con i pesi di classe; nel codice degli
    autori XGBoost è addestrato senza pesi di classe (letto, non provato), il che può
    spiegare il loro XGBoost debole su bank-marketing.
