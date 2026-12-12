# ml26-regularization

Ablation dei regolarizzatori per MLP su dati tabulari (progetto ML 2026), a partire da
Kadra et al., *Well-tuned Simple Nets Excel on Tabular Datasets*, NeurIPS 2021.

Stato dei lavori e documentazione tecnica: [docs/README.md](docs/README.md).
Esecuzione degli esperimenti: sezione 2 (in locale) e 3 (Colab); protocollo:
[docs/search.md](docs/search.md).

## 1. Struttura

    ml26-regularization/
    ├── pyproject.toml                nome del pacchetto e dipendenze
    ├── requirements.txt              versioni esatte dell'ambiente
    ├── hyperparameters-setting.yaml  iperparametri e range esplorati (generato dal codice)
    ├── src/regabl/                   codice importabile (la logica sta qui)
    │   ├── data.py                   OpenML, split, preprocessing
    │   ├── experiments.py            disegno degli esperimenti (si cambia qui)
    │   ├── results.py                scrittura e lettura dei risultati
    │   ├── model.py                  la rete (MLP a 6 o 2 livelli)
    │   ├── train.py                  un addestramento, regolarizzatori e predittori
    │   ├── search.py                 protocollo di un turno: ricerca, scelta, stima finale
    │   ├── xgb.py                    XGBoost con lo stesso protocollo (riferimento)
    │   ├── hyperparameters.py        contenuto di hyperparameters-setting.yaml
    │   ├── analysis.py               controlli, confronti, intervalli, ipotesi, tempi
    │   ├── figures.py                tabelle e figure
    │   ├── retrain.py                curve di tutte le configurazioni, riaddestrando le vincenti
    │   ├── paper.py                  numeri del paper (Tabelle 2 e 11, Figure 3 e 6)
    │   └── demo.py                   demo iniziale (non più usata)
    ├── scripts/
    │   ├── make_splits.py            crea splits/ (una volta sola)
    │   ├── check_model.py            controlli una tantum su digits e dati casuali
    │   ├── write_hyperparameters.py  riscrive hyperparameters-setting.yaml
    │   ├── run_experiments.py        unico punto di ingresso per i run
    │   ├── retrain_curves.py         curve di tutte le configurazioni (prima dell'analisi)
    │   └── run_analysis.py           analisi completa: tabelle, ipotesi, figure
    ├── splits/                       assegnazione degli esempi alle 5 parti (in Git)
    ├── docs/                         documentazione tecnica (reference/: consegna e paper)
    ├── notebooks/
    │   ├── local_runner.ipynb        run, curve e analisi su macOS, Windows o Linux
    │   ├── colab_runner.ipynb        solo per avviare i run su Colab
    │   └── mac_runner.ipynb          run sul Mac, curve e analisi dei 6 dataset in results/real
    ├── tests/                        test con pytest
    └── results/                      risultati e analisi (fuori da Git, tranne results/real)

Rete, training e regolarizzatori: [docs/model.md](docs/model.md) e
[docs/regularizers.md](docs/regularizers.md); analisi: [docs/analysis.md](docs/analysis.md).

Regole:

- la logica sta in `src/`; script e notebook la richiamano soltanto;
- nessun percorso personale nel codice: si passa tutto da argomenti;
- nessun `google.colab` in `src/` o `scripts/`.

### Risultati

Formato e funzioni: [docs/results.md](docs/results.md).

### Dati

Interfaccia e preprocessing: [docs/data.md](docs/data.md). `load_fold` richiede i file in
`splits/`. Se mancano: `python scripts/make_splits.py`, poi commit. Non rigenerarli dopo
l'inizio degli esperimenti.

## 2. Esecuzione in locale (macOS, Linux o Windows)

Prima volta:

    git clone https://github.com/gstella3/ml26-regularization.git
    cd ml26-regularization
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -e .

`requirements.txt` fissa le versioni esatte; nella sua intestazione: ambiente d'origine, versioni
di Python richieste e sistemi su cui è stato verificato. `pyproject.toml` elenca solo i nomi dei
pacchetti.

Su Linux senza GPU NVIDIA: prima di `pip install -r requirements.txt` installare PyTorch
solo CPU, della stessa versione, con il comando indicato su https://pytorch.org/get-started/locally/

Su Windows: `py -m venv .venv` e `.venv\Scripts\activate` al posto delle due righe con `python3` e
`source`. Per il notebook `notebooks/local_runner.ipynb` serve anche Jupyter (`pip install notebook`,
o VS Code con l'estensione Jupyter): esegue run, curve e analisi con più processi.

Su macOS XGBoost richiede OpenMP di Homebrew: `brew install libomp` (senza, il resto del
pacchetto funziona, XGBoost no). Ordine di caricamento e thread: [docs/search.md](docs/search.md),
sezione 8.

Ogni volta:

    source .venv/bin/activate
    pytest
    RUN_OPENML_TESTS=1 pytest tests/test_data.py    # dati veri, scarica da OpenML

Esperimenti (solo da codice salvato con commit; dettagli in [docs/search.md](docs/search.md)):

    python scripts/run_experiments.py --fake --datasets credit-g --folds 0   # pilota, dati casuali
    python scripts/run_experiments.py --jobs 8                               # tutto il disegno

| Opzione | Significato | Default |
| --- | --- | --- |
| `--datasets phoneme cnae-9` | quali dataset | tutti e 6 |
| `--folds 0 1` | quali turni | tutti (0-4) |
| `--models xgb` / `mlp` | quali modelli; in ogni turno XGBoost gira prima dell'MLP | entrambi |
| `--jobs 8` | processi in parallelo, uno per dataset e turno | 1 |
| `--out CARTELLA` | cartella dei risultati | `results` (`results/pilot` con `--fake`) |
| `--device cpu` / `cuda` / `mps` | dispositivo dell'MLP (XGBoost sempre su CPU); la GPU non serve ([decisions.md](docs/decisions.md), 05/12) | `cpu` |
| `--fake` | pilota su `fake_fold`, anche con modifiche non salvate | no |
| `--no-git` | solo in una copia senza Git (lo zip della consegna) | no |

I run già salvati vengono saltati: dopo un'interruzione (anche Ctrl-C, che ferma tutti i
processi) basta rilanciare lo stesso comando. Una cartella di risultati veri accetta **un solo
commit**: se il codice è cambiato lo script si ferma, e per i nuovi run serve un'altra cartella
`--out` (per esempio `results/v2`). Anche un file non aggiunto a Git conta come modifica non
salvata: per questo le cartelle `--out` di esperimenti e analisi vanno dentro `results/`, che Git
ignora (tranne `results/real`, che è in Git), o fuori dal repository.

Analisi (si ferma se manca un run; file scritti e opzioni in [docs/analysis.md](docs/analysis.md)):

    python scripts/run_analysis.py --root results/pilot --datasets credit-g --folds 0   # pilota
    python scripts/retrain_curves.py --root results/real --jobs 4                     # curve di tutte
    python scripts/run_analysis.py --root results/real                                # tutto

I risultati veri dei 6 dataset stanno in `results/real` (run, curve riaddestrate, analisi); i
run precedenti, il pilota e le figure di prova sono in `results/old`: vedi
`notebooks/mac_runner.ipynb` e [docs/decisions.md](docs/decisions.md) (09/12 e 12/12).

In VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`.

## 3. Colab

Colab scarica il codice **da GitHub**: prima fare commit e push.

### 3.1 Preparazione (una volta)

1. In `notebooks/colab_runner.ipynb`, `OWNER` è l'account o l'organizzazione che ospita il
   repository (privato); oggi `gstella3`.
2. Ognuno crea il **proprio** token: GitHub → Settings → Developer settings →
   Fine-grained tokens; *Resource owner* = `OWNER`, solo questo repository,
   *Contents: Read-only*, con scadenza.

Un token fine-grained non permette a un collaboratore di accedere al repository personale
di un altro: in quel caso serve spostare il repository in un'organizzazione.

Il token non va mai scritto in codice, notebook, file del repository o chat.

### 3.2 Colab nel browser (consigliato per i run lunghi)

1. https://colab.research.google.com → carica `colab_runner.ipynb`, oppure aprilo
   dalla scheda GitHub autorizzando l'accesso ai repository privati.
2. Icona a chiave (*Secrets*) → segreto `GH_TOKEN` → abilitare *Notebook access*.
3. *Runtime* → *Change runtime type* → CPU (la GPU non serve).
4. Eseguire la cella di preparazione e quella con i propri dataset (sezione 3.4).

### 3.3 Estensione Colab per VS Code

1. Installare l'estensione **Colab** (editore Google) e **Jupyter**.
2. Aprire `notebooks/colab_runner.ipynb`.
3. *Select Kernel* → *Colab* → accedere con il proprio account e scegliere il runtime.
4. Eseguire le celle come nella sezione 3.4. Se i Secrets non sono disponibili, incollare il
   token nel campo che compare.

Il codice gira sul server di Colab, non sul portatile. Il supporto a Google Drive
nell'estensione è recente: verificare con un file di prova.

### 3.4 Dove finiscono i risultati

In una cartella di Drive condivisa, `MyDrive/ml26_results`: uno dei due la crea e la condivide come
editor, l'altro la aggiunge a *Il mio Drive* come scorciatoia con lo stesso nome. Nel notebook non
si scrive niente: si esegue la cella di preparazione e poi quella con i propri dataset (una per
persona). Il commit è quello dei run già nella cartella (scritto in `DATA_KIND`),
altrimenti l'ultimo di `feature/proposal`. Il secondo parte quando nella cartella ci sono
`DATA_KIND`, `raw/` e `curves/`: su Drive due cartelle possono avere lo stesso nome, e due runtime
che le creano insieme ne farebbero due.

## 4. Lavorare in due

    git switch main && git pull
    git switch -c feature/nome
    # modifiche
    git add src scripts tests
    git commit -m "Descrizione"
    git push -u origin feature/nome

Poi pull request, controllata dall'altro.

Per i run sperimentali (quando ci saranno):

- ognuno esegue dataset diversi, con il proprio account;
- stesso commit per tutti i run (il notebook prende quello della cartella; lo script rifiuta
  un altro commit nella stessa cartella);
- un dataset resta sulla stessa persona e sullo stesso tipo di macchina;
- notebook senza output prima di ogni commit.