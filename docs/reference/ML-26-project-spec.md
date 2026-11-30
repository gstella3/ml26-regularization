# ML-26 — Specifica del Progetto

> Fonte: slide "Applications: Project presentation", A. Micheli, Dip. Informatica, Univ. di Pisa, corso ML 2026 (v0.1, "Please don't circulate").
> Questo documento estrae solo le informazioni azionabili. Parole chiave: **MUST** = obbligatorio, **SHOULD** = fortemente raccomandato, **MAY** = facoltativo.
> Lingua del documento: italiano. Lingua dei deliverable (poster): **inglese**.

---

## 0. TL;DR

- Progetto **opzionale**, in **team di esattamente 2 studenti**, su un tema legato al corso di ML/NN.
- Output: **poster A1/A2 verticale in inglese (PDF)** + **codice riproducibile** + README + dichiarazione uso LLM + paper di riferimento, consegnati in **un unico .zip su Moodle**.
- Valutazione: rigore della validazione, correttezza dei concetti ML, profondità dell'analisi critica. **Non** conta il risultato assoluto (non serve SotA).
- Presentazione del poster in aula a **metà dicembre**; tutti i membri presenti.

---

## 1. Contesto e regole generali

| Voce             | Valore                                                                                                                                                 |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Obbligatorietà   | Opzionale. Non necessario per sostenere l'esame né per ottenere il massimo voto                                                                        |
| Effetto sul voto | Un ottimo progetto può dare un piccolo "plus" se l'esame è già buono. Il voto dell'esame è individuale                                                 |
| Team             | **2 studenti, nessuna eccezione. Mai da soli**                                                                                                         |
| Tempistica       | Solo a fine corso (una delle ultime lezioni, ~metà dicembre)                                                                                           |
| Consiglio        | Non iniziare prima di aver studiato bene i contenuti del corso                                                                                         |
| Esame            | Dopo la presentazione si può fare l'esame in qualsiasi sessione                                                                                        |
| Vincolo esame    | Per discutere il progetto, i membri del team devono sostenere l'esame **nella stessa sessione** (orale eventuale lo stesso giorno per tutto il gruppo) |
| Premio           | "Best poster award" (non influisce sul voto)                                                                                                           |

**Scopo reale** (da interiorizzare): non è ottenere risultati state-of-the-art. L'implementazione/uso del modello è un mezzo; l'obiettivo è dimostrare **comprensione** e **consapevolezza critica** nell'applicazione e valutazione di metodi ML/NN. Si valuta la *maturità* dell'approccio.

**Approccio empirico**: formulare un'ipotesi, misurare risultati sperimentali, confrontare e ragionare. Il risultato non è noto a priori.

---

## 2. Fasi del progetto

1. Scegliere il tema
2. Preparare il metodo (materiale, codice, metodo di indagine)
3. Esperimenti su benchmark + analisi
4. Scrivere il poster
5. Consegnare il package entro la deadline (What / Where / When)
6. Presentare il poster in aula

---

## 3. Scelta del tema

### 3.1 Libertà di scelta
- Tecnica/metodo e dataset sono **liberi**, ma il tema **MUST** essere correlato al corso di ML.
- Non serve autorizzazione preventiva.
- **Paper e benchmark vanno cercati autonomamente**; la scelta del tema e la qualità del materiale raccolto fanno parte della valutazione.
- Lista di temi indicativi (con articoli di riferimento): cartella **Moodle "PRJ"**, documento condiviso aggiornato dal docente.
- Due gruppi con lo stesso tema: nessun problema, purché indipendenti e autonomi.

### 3.2 Tipologie di progetto

**Tipo 1 — Ablation / analisi critica di una tecnica**
- Scegliere una tecnica dalla letteratura e confrontarla con l'approccio standard (baseline), evidenziando vantaggi/svantaggi.
- Oppure: riprodurre l'idea essenziale di una tecnica pubblicata e verificare se funziona meglio su un nuovo task/dataset.
- Si può partire da uno o più paper: ripetere il loro esperimento **in modo rigoroso**, aggiungere esperimenti e/o dataset, discutere.
- Ablation = rimuovere/modificare sistematicamente componenti per misurarne il contributo.

**Tipo 2 — Application**
- Usare un modello classico o avanzato per risolvere un problema applicativo (fornito dai docenti). Scopo: risolvere il problema, non confrontare con una tecnica base.

**Tipo 3 — Confronto sperimentale esteso di modelli/tool**
- Esempi: SVM/NN da libreria vs modelli base implementati da sé (linear, k-NN, naïve Bayes…); NN vs SVM vs altri nello stesso tool; ≥3 modelli anche da tool diversi; stesso modello in tool diversi.
- Richiede maggiore sforzo su validazione accurata e parte sperimentale.
- Può includere: sensibilità agli iperparametri, efficacia, efficienza, performance predittiva, usabilità del tool, ricchezza degli iperparametri.
- Benchmark scelti dal team (es. UCI).

**Tipo 4 — Analisi teorica** (parte sperimentale ridotta o assente)
- Universal approximation, Double Descent (può includere esperimenti), interpretazione Hamiltoniana, teoremi DL & regularization, Lottery Ticket Hypothesis (può includere esperimenti).

### 3.3 Baseline di riferimento
- Baseline tipica (NN): **MLP multistrato con backpropagation, momentum e regolarizzazione L2** (tecniche contrassegnate "(!)" nelle lezioni NN-part2, comunque necessarie).
- "Novità" = qualcosa oltre il setting base.

### 3.4 Esempi di temi (indicativi, non esaustivi)
- **NN, base-plus**: strategie di learning rate (ciclico, Schedule-Free, warmup), Nesterov momentum e varianti, confronto tra regolarizzazioni, architetture/modelli costruttivi (Cascade Correlation), funzioni di attivazione (anche recenti), ottimizzatori oltre SGD (Rprop, Quickprop, varianti Adam; CM: conjugate gradient, BFGS), ottimizzazione non differenziabile (PWL/ReLU, L1), implementazione SVM/SVR con approcci diversi. *Confronto sempre vs gradient descent con momentum e L2.*
- **Avanzati**: Dropout e varianti, Reservoir Computing, Randomized NN (ELM), Recursive NN (alberi/DPAG), Graph Neural Networks.
- **Hot topics (oltre il corso)**: PINN, feature selection, boosting, curriculum learning, efficient ML (quantization, distillation, LoRA), hyperparameter optimization, NAS, dati sbilanciati, dataset shift/OOD, fine-tuning/transfer learning, neuro-symbolic, unlearning, XAI.

---

## 4. Preparazione: letteratura, dati, codice, tool

### 4.1 Paper
- Motori: Google Scholar, Semantic Scholar, ResearchGate, Scopus, Web of Science, arXiv.
- **arXiv = preprint non peer-reviewed**: verificare se il paper è stato poi pubblicato in conferenza/rivista e citare il riferimento completo.
- **MUST** dichiarare il paper (o i paper) da cui si è partiti.

### 4.2 Dataset/benchmark
UCI ML Repository, Kaggle Datasets, Google Dataset Search, OpenML. Usare i dataset del paper originale e, preferibilmente, anche nuovi dataset.

### 4.3 Codice
- Se si implementa tutto in proprio (escluse le librerie numeriche): **qualsiasi linguaggio** (Python, C++, Matlab, R…).
- Librerie numeriche ammesse (NumPy/SciPy, Armadillo, Pandas…) e suggerite per codice proprio.
- Efficienza: per MLP, **preferire implementazione matriciale** (batch × layer con NumPy) rispetto a cicli `for` sulle singole unità.
- Se si usa un tool/simulatore: scegliere quello più utile, controllare documentazione e manutenzione, **riportare nel report il link completo alla fonte**. Si può usare un tool come "oracolo" per verificare la correttezza del proprio simulatore.
- Tool citati: PyTorch, TensorFlow/Keras, Scikit-learn (NN migliorate dalla v1.5), JAX, MXNet, Matlab/Octave, R, LIBSVM (per SVM), Weka (poco adatto: controllo iperparametri limitato), ecc.
- Testi suggeriti: Chollet *Deep Learning with Python*; Géron *Hands-on ML*; *Dive into Deep Learning* (open).

### 4.3.1 Uso di AI/LLM (REGOLA CRITICA PER UN AGENTE)
- Consentito per codice, immagini, grammar check, ecc., ma **ogni uso DEVE essere dichiarato esplicitamente**: cosa è fatto dall'LLM e cosa dagli studenti. Se non dichiarato si assume che sia tutto fatto dall'AI.
- Mancata dichiarazione ⇒ progetto fallito + grave violazione delle regole di condotta, possibile **bocciatura della sessione d'esame**.
- **Il poster MUST essere realizzato interamente dagli studenti.**
- Per altro materiale: uso libero degli strumenti, ma dichiararlo se parte della metodologia. Solo editing/grammar ⇒ non serve dichiarare nel poster.
- Gli autori sono responsabili di tutto il contenuto (testo, figure, riferimenti): falsità sostanziali, plagio o travisamenti prodotti da LLM = grave violazione.
- L'uso di LLM nell'implementazione va descritto nella sezione metodologica/setup sperimentale se è componente importante, originale o non standard.
- Vietato copiare da progetti precedenti, tesi triennali ecc. (anche indirettamente via LLM).

> **Nota operativa per l'agente**: non produrre il poster; supportare con codice/analisi solo se lo studente dichiarerà l'uso; mantenere un log di cosa è stato generato dall'AI per alimentare la dichiarazione LLM.

---

## 5. Requisiti sperimentali e di validazione

- **MUST** usare una procedura di validazione rigorosa: model selection + model assessment (hold-out / CV / …), adatta agli obiettivi.
- **MUST** fare model selection sugli iperparametri rilevanti (non valori di default). Grid search prima (serve a capire il significato degli iperparametri); random search o altro solo dopo.
- **MUST** riportare **errori finali di training, validation e internal test**.
- **MUST** documentare **come è stato selezionato il modello finale**.
- **SHOULD** mostrare le **learning curve**; una curva instabile indica un problema da risolvere (implementazione/setting corretti danno curve lisce).
- **SHOULD** usare i dataset del paper originale + nuovi dataset.
- **MUST** includere evidenze a supporto di analisi, claim e conclusioni.
- **MUST** includere baseline e risultati SotA di riferimento (anche se migliori dei propri) e risultati di altri metodi.
- Scala **piccola** accettabile (limiti di tempo/hardware); non serve GPU/server (laptop o Colab bastano).
- Se il modello non funziona: guardare la learning curve, confrontare con un tool noto nelle stesse condizioni, sfruttare Q&A e assistenti; **l'autonomia è valutata**.
- Riportare le metriche con **deviazione standard** dove serve a supportare i claim.

---

## 6. Specifica del Poster

| Voce | Requisito |
|---|---|
| Formato | **Verticale**, **A1 (594×841 mm)** oppure A2 (420×594 mm) |
| Lingua | **Inglese** |
| File | **PDF** |
| Stampa | A cura degli studenti (copisteria) oppure collage di A4 con stesse dimensioni globali |
| Stile | Meno testo possibile ("few words, more facts"); esempi demo forniti in Moodle solo a scopo illustrativo (i poster **meno densi** sono preferibili) |
| Notazione | Uniforme, coerente e in linea con il corso |

### Contenuti obbligatori (checklist)
- [ ] Titolo, autori, email
- [ ] Highlights/take-home messages **all'inizio**
- [ ] Motivazioni e obiettivi (introduzione)
- [ ] Metodo: tool/librerie usati, assunzioni
- [ ] Esperimenti: configurazioni dei modelli e risultati
- [ ] Procedura di validazione rigorosa (hold-out/CV…); sintesi del setting degli iperparametri sul poster
- [ ] Risultati training/validation **e** test degli approcci significativi
- [ ] Risultati del paper originale **e** risultati propri sugli stessi dataset (+ nuovi se possibile)
- [ ] Baseline e SotA di riferimento
- [ ] Novità introdotte, evidenziate esplicitamente (cosa si è indagato oltre le tecniche ordinarie)
- [ ] Evidenze in forma numerica e/o grafica (tabelle/plot)
- [ ] Discussione/analisi su modelli, iperparametri, efficacia, efficienza (solo ciò che è più significativo)
- [ ] Conclusioni (cosa si è dedotto e imparato)
- [ ] **Bibliografia** (vedi §9)

> Che i risultati siano migliorativi o no **non conta**: conta l'analisi critica con evidenze.

---

## 7. Criteri di valutazione (ordine non vincolante)

1. **Completezza** (aderenza ai requisiti, in particolare ai contenuti del poster)
2. **Correttezza** rispetto ai concetti ML — in particolare chiarezza e correttezza della procedura di validazione/assessment e della scelta del modello finale
3. **Profondità**: novità supportate da evidenze, qualità di analisi e discussione
4. **Sintesi e chiarezza**: focus sugli aspetti interessanti, niente ripetizioni
5. **Autonomia del gruppo**
6. **Qualità del codice** ed efficienza dell'implementazione
7. **Sforzo** per ottenere risultati significativi (non il risultato in sé)
8. **Qualità della presentazione orale** e della discussione al poster
- Anche: organizzazione, rigore, adeguatezza delle motivazioni, ampiezza e profondità dell'indagine sperimentale, difficoltà della sfida (se ben svolta).

---

## 8. Package di consegna

### 8.1 Checklist del contenuto
- [ ] **Poster** (PDF)
- [ ] **Codice** con tutti i dati/informazioni per **riprodurre i risultati** (setting, iperparametri, ecc.). La **replicabilità verrà verificata**
- [ ] File **`hyperparameters-setting`** (nel package di codice): descrizione completa degli iperparametri **inclusi i range esplorati**
- [ ] **README** con contenuto e istruzioni d'uso
- [ ] *(opzionale)* documentazione/appendice con evidenze del lavoro personale e dettagli sperimentali
- [ ] **Dichiarazione sull'uso di LLM**
- [ ] **Paper originali** usati come base del lavoro

### 8.2 Vincoli tecnici
- Solo **.zip**, caricato **solo su Moodle** (sezione "Prj Student Material").
- Dimensione tipica ≤ **5 MB**, massimo assoluto **20 MB**.
- **1 sola consegna per gruppo**, da 1 membro.
- Nome del file = **cognomi dei componenti** del gruppo.
- Includere il codice scritto in proprio; includere anche eventuali notebook/librerie usate.
- Notebook Jupyter: **cancellare gli output delle celle** prima della consegna (Cell → Output cells → Clear); rimuovere file nascosti.
- Portare il codice anche all'esame orale.

### 8.3 Email di notifica (OBBLIGATORIA)
Dopo l'ultimo upload e comunque entro la deadline, inviare una email a:
- `micheli@di.unipi.it`
- `domenico.tortorella@unipi.it`
- `alessandro.dipalma@phd.unipi.it`

con **CC a tutti i membri del gruppo**.

- **Subject (tag obbligatorio):** `[ML-2026] Report by <your names>`
- **Corpo:** nomi ed email dei membri, corso di laurea (master programme), nome del file zip caricato su Moodle.
- Non allegare file via email: tutto su Moodle.
- **Progetti non annunciati via email non vengono considerati.**

### 8.4 Deadline
- ~**1 settimana prima** della presentazione in aula. Data esatta comunicata via Teams e nella sezione Moodle "Prj Student Material". Nel Moodle la chiusura è automatica: **nessuna eccezione**.

---

## 9. Bibliografia (formato)

- **MUST** indicare da quale/i paper si è partiti.
- Riferimenti numerati, numero richiamato nel testo, stile uniforme.
- Per ogni paper: **Autori, Titolo, Rivista/Atti/Editore, Volume, Pagine, Anno (URL se serve)**.
- Controllare due volte la bibliografia.

---

## 10. Presentazione del poster

- In un'aula aperta, i poster sono appesi e discussi con docente, assistenti, ricercatori ML/AI, dottorandi, colleghi.
- Data: **circa metà dicembre** (una o più giornate, una delle ultime lezioni).
- Portare materiale per appendere il poster (scotch).
- **Tutti i membri DEVONO essere presenti e saper rispondere a domande.**
- Evento conclusivo informale ("ML party"): portare cibo e bevande, tovaglioli/piatti/bicchieri/posate di carta, sacchi, materiale per pulire.

---

## 11. Scadenze e azioni immediate

| Azione                                    | Scadenza                                                 | Dettaglio                                                                                                                   |
| ----------------------------------------- | -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| Consegna package su Moodle + email        | ~1 settimana prima della presentazione (data esatta TBD) | vedi §8                                                                                                                     |
| Presentazione poster                      | ~metà dicembre 2026                                      | vedi §10                                                                                                                    |
| Esame scritto (indicativo, da confermare) | 14 gennaio e 5 febbraio 2027                             | iscrizione su esami.unipi.it; il voto è valido solo per la sessione in cui si registra (nessuna conservazione tra sessioni) |

---

## 12. Comunicazione e supporto

- Assistenti: **Alessandro Dipalma** (alessandro.dipalma@phd.unipi.it) e **Domenico Tortorella** (domenico.tortorella@unipi.it): aiuto per lo sviluppo del progetto (non per domande sul corso). Disponibili via email, di persona o video-call **ogni mercoledì 16:30–17:30**, meglio su appuntamento concordato via email con il gruppo.
- Tutte le email **in CC a tutti i membri del gruppo**; nessuna risposta verrà data a un singolo membro.
- Tag email: domande `[ML-xx-Q]`, consegna progetto `[ML-2026]` (xx = anno del corso).
- Collaborazione tra gruppi: incoraggiato lo scambio di idee su problemi comuni (es. correttezza di una regola di update), ma i progetti devono restare completamente indipendenti e autonomi.
- Leggere le FAQ (slide e sezione FAQ su Moodle) prima di fare domande.
- Dopo la consegna si può fare lo scritto senza approvazione del progetto; i risultati si discutono all'orale se necessario. Ogni studente è valutato individualmente.

---

## 13. Checklist finale per l'agente (pre-consegna)

- [ ] Tema legato al corso; paper di partenza identificato e citato (con verifica pubblicazione se da arXiv)
- [ ] Baseline definita (es. MLP + backprop + momentum + L2) e confronto con la/e novità
- [ ] Schema di validazione esplicito (model selection + assessment); grid search eseguita; iperparametri non di default
- [ ] Riportati errori training / validation / internal test; metodo di scelta del modello finale
- [ ] Learning curve controllate e stabili
- [ ] Risultati del paper vs risultati propri; baseline e SotA riportati; std dove necessario
- [ ] Discussione critica con evidenze (anche se i risultati non migliorano)
- [ ] Codice riproducibile + `hyperparameters-setting` + README; notebook ripuliti dagli output
- [ ] Poster PDF in inglese, A1/A2 verticale, poco testo, fatto dagli studenti
- [ ] Dichiarazione LLM completa e onesta
- [ ] Bibliografia numerata con formato completo
- [ ] Zip nominato con i cognomi, ≤5 MB (max 20 MB), caricato su Moodle da un solo membro
- [ ] Email `[ML-2026] Report by <names>` inviata ai 3 destinatari con CC al team
- [ ] Poster stampato, scotch e presenza di entrambi i membri alla sessione poster

