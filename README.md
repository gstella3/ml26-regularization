# ml26-regularization

Ablation dei regolarizzatori per MLP su dati tabulari (progetto ML 2026), a partire da
Kadra et al., *Well-tuned Simple Nets Excel on Tabular Datasets*, NeurIPS 2021.

> **Stato:** c'e' solo una demo per provare l'ambiente (MLP sul dataset `digits`).
> Il codice degli esperimenti non e' ancora scritto.

## 1. Struttura

    ml26-regularization/
    ├── pyproject.toml                nome del pacchetto e dipendenze
    ├── hyperparameters-setting.yaml  griglie e range esplorati (da compilare)
    ├── src/regabl/                   codice importabile (la logica sta qui)
    │   └── demo.py                   demo
    ├── scripts/
    │   └── run_experiments.py        unico punto di ingresso per i run
    ├── notebooks/
    │   └── colab_runner.ipynb        solo per avviare i run su Colab
    ├── tests/                        test con pytest
    └── results/                      risultati (results/raw/ non va in Git)

Moduli previsti in `src/regabl/` (non ancora creati): `data.py`, `model.py`,
`regularizers.py`, `train.py`, `search.py`, `analysis.py`.

Regole:

- la logica sta in `src/`; script e notebook la richiamano soltanto;
- nessun percorso personale nel codice: si passa tutto da argomenti;
- nessun `google.colab` in `src/` o `scripts/`.

## 2. Esecuzione in locale (Linux)

Prima volta:

    git clone https://github.com/ORGANIZZAZIONE/ml26-regularization.git
    cd ml26-regularization
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e .

Senza GPU NVIDIA: prima di `pip install -e .` installare PyTorch solo CPU con il
comando indicato su https://pytorch.org/get-started/locally/

Ogni volta:

    source .venv/bin/activate
    python scripts/run_experiments.py
    pytest

Opzioni dello script (demo):

| Opzione | Significato | Default |
| --- | --- | --- |
| `--folds 0 1` | quali turni eseguire | tutti (0-4) |
| `--epochs 20` | epoche | 20 |
| `--out CARTELLA` | dove salvare i JSON | `results/raw` |
| `--device cpu` / `cuda` | dispositivo | `cuda` se disponibile |

I turni gia' salvati vengono saltati, **anche se si cambiano opzioni o codice**.
Per rifarli usare un'altra cartella `--out` o cancellare i file.

In VS Code: `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv`.

## 3. Colab

Colab scarica il codice **da GitHub**: prima fare commit e push.

### 3.1 Preparazione (una volta)

1. Repository privato in un'organizzazione GitHub di cui entrambi sono membri.
2. In `notebooks/colab_runner.ipynb` impostare `OWNER` con il nome dell'organizzazione.
3. Ognuno crea il **proprio** token: GitHub → Settings → Developer settings →
   Fine-grained tokens; *Resource owner* = organizzazione, solo questo repository,
   *Contents: Read-only*, con scadenza.

Il token non va mai scritto in codice, notebook, file del repository o chat.

### 3.2 Colab nel browser (consigliato per i run lunghi)

1. https://colab.research.google.com → carica `colab_runner.ipynb`, oppure aprilo
   dalla scheda GitHub autorizzando l'accesso ai repository privati.
2. Icona a chiave (*Secrets*) → segreto `GH_TOKEN` → abilitare *Notebook access*.
3. *Runtime* → *Change runtime type* → GPU, se serve.
4. Eseguire le celle in ordine.

### 3.3 Estensione Colab per VS Code

1. Installare l'estensione **Colab** (editore Google) e **Jupyter**.
2. Aprire `notebooks/colab_runner.ipynb`.
3. *Select Kernel* → *Colab* → accedere con il proprio account e scegliere il runtime.
4. Eseguire le celle. Se i Secrets non sono disponibili, incollare il token nel campo
   che compare.

Il codice gira sul server di Colab, non sul portatile. Il supporto a Google Drive
nell'estensione e' recente: verificare con un file di prova.

### 3.4 Dove finiscono i risultati

- Drive montato: `MyDrive/ml26_results`.
- Drive non disponibile: `/content/results`, che **si perde alla chiusura della
  sessione**. Scaricare i file prima.

Nella demo la cella finale esegue tutti i turni. Per scegliere:

    !python scripts/run_experiments.py --folds 0 1 --out {OUT}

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
- stesso commit per i run finali;
- un dataset resta sulla stessa persona e sullo stesso tipo di macchina;
- notebook senza output prima di ogni commit.