# Ablation dei regolarizzatori per MLP su dati tabulari

> Ultimo aggiornamento: 30/11/2026. Scelte fissate successivamente: [decisions.md](decisions.md), che prevale.
>
> I punti marcati **[DA CONFERMARE]** o **[DA COMPLETARE]** vanno chiusi prima del commit che congela ipotesi e codice di analisi.

## Abstract

Il progetto è un ablation study del paper *Well-tuned Simple Nets Excel on Tabular Datasets* (Kadra et al., NeurIPS 2021). Secondo il paper, un MLP con un "cocktail" di regolarizzatori scelto per ogni dataset batte XGBoost: su 40 dataset vince 26 volte, pareggia 2 e perde 12. Studiamo 6 regolarizzatori del cocktail (L2/weight decay, Dropout, Batch norm, Snapshot ensembles, SWA, Mix-Up) in tre modi: aggiunti uno alla volta, tutti insieme, e tolti uno alla volta dal cocktail. Usiamo 4 dataset OpenML del paper, con 5 split a rotazione e 5 seed. Gli effetti dei singoli regolarizzatori si confrontano con quelli della Tabella 11 del paper. Il leave-one-out è il contributo nuovo. I risultati sono presentati in un poster.

## Contesto e motivazione

Sui dati tabulari i metodi ad alberi come XGBoost hanno a lungo battuto le reti neurali. Kadra et al. sostengono che la differenza dipenda dalla regolarizzazione: un MLP semplice, con una combinazione di 13 regolarizzatori scelta per ogni dataset, risulta significativamente migliore di XGBoost su una raccolta di 40 dataset.

Il paper misura già l'effetto di ogni regolarizzatore preso da solo (Appendice C.1, Tabella 11), ma lascia aperte due domande:

- **quanto conta ogni regolarizzatore dentro il cocktail:** il paper non toglie mai un componente per vedere quanto si perde (leave-one-out);
- **se i risultati reggono a più split e seed:** il paper usa una sola split 60/20/20 per dataset, quindi le differenze piccole della Tabella 11 possono essere rumore.

Il progetto rientra nel formato "ablation" del corso: ripetere in modo rigoroso parte della valutazione di un paper e aggiungere esperimenti nuovi.

## Obiettivo e domanda di ricerca

**Domanda:** quali regolarizzatori del cocktail contribuiscono davvero alla generalizzazione di un MLP su dati tabulari, e il loro contributo cambia da dataset a dataset?

Per rispondere misuriamo, sempre con la stessa procedura:

1. quanto cambia una rete aggiungendo **un** regolarizzatore alla volta (replica della Tabella 11);
2. quanto cambia con **tutti insieme** (il cocktail);
3. quanto cambia il cocktail **togliendone uno** alla volta (contributo nuovo).

## Ipotesi

Le ipotesi sono fissate prima degli esperimenti. Un'ipotesi smentita è un risultato valido.

Per ogni differenza di balanced accuracy, con il suo intervallo al 95%, si usa un margine di **±2 punti [DA CONFERMARE]**:

- **trascurabile:** l'intervallo sta tutto dentro ±2;
- **rilevante:** l'intervallo sta tutto sopra +2 o tutto sotto −2;
- **inconcludente:** tutti gli altri casi.

1. **H1 (replica).** Tra i regolarizzatori studiati, ritroviamo i tre effetti più forti della Tabella 11: SWA "crolla" su mfeat-factors e su cnae-9 (effetto ≤ −10 punti, intervallo che esclude lo zero) e Mix-Up migliora cnae-9 (effetto > 0, intervallo che esclude lo zero). La compatibilità dell'ampiezza si valuta a parte.
2. **H2.** Il guadagno del cocktail rispetto alla rete senza regolarizzazione dipende dal dataset: rilevante su cnae-9, trascurabile su phoneme.
3. **H3.** Togliere un solo regolarizzatore dal cocktail costa poco, perché gli altri compensano. Sulle 24 coppie dataset-componente: confermata se almeno 13 sono trascurabili, smentita se almeno 12 sono rilevanti, altrimenti inconcludente.

## Dataset

Quattro dei 40 dataset del paper, scaricati da OpenML con OpenML-Python tramite il task ID della Tabella 9, così che i risultati restino confrontabili.

| Dataset | Task ID | Istanze | Feature | Classi | Perché |
| :-- | :-- | :-- | :-- | :-- | :-- |
| credit-g | 233088 | 1000 | 20 | 2 (700 / 300) | piccolo, binario, feature miste |
| phoneme | 233103 | 5404 | 5 | 2 (3818 / 1586) | poche feature; nel paper il cocktail non aiuta |
| mfeat-factors | 233093 | 2000 | 216 | 10 (200 ciascuna) | multiclasse |
| cnae-9 | 233108 | 1080 | 856 | 9 (120 ciascuna) | molte feature, pochi esempi |

I dataset sono stati scelti conoscendo i risultati del paper: H1 riguarda quindi effetti selezionati perché grandi, e va letta come replica.

**Preprocessing**, calcolato solo sui dati di addestramento (training in model selection; training + validazione nel retraining finale) e poi applicato agli altri (dettagli in [data.md](data.md)):

- numeriche: imputazione con la mediana, poi standardizzazione;
- categoriche: i valori mancanti diventano la categoria `!missing!`, poi one-hot; le colonne one-hot restano 0/1 (non si standardizzano);
- rimozione delle feature costanti.

## Modello e regolarizzatori

### Modello e implementazione

MLP feed-forward con 3 livelli nascosti, ReLU, uscita softmax, addestrato con SGD a mini-batch e momentum.

- **Strumento [DA CONFERMARE]:** PyTorch, con l'inizializzazione di default.
- **L2:** `weight_decay` di `torch.optim.SGD`, solo sui pesi (esclusi bias e parametri della batch norm). La penalità entra nella memoria del momentum e **non** equivale al weight decay disaccoppiato di AdamW usato dal paper.
- **Controlli di correttezza:** overfitting su pochi esempi; confronto con `MLPClassifier` di scikit-learn a parità di impostazioni; benchmark MONK.

### Le due baseline

- **B0, senza regolarizzazione** (λ = 0): corrisponde alla rete "PN" del paper ed è il riferimento per il confronto con il paper.
- **B1, baseline del corso** (MLP + momentum + L2 con λ scelto in griglia): è il riferimento "standard".

B0 è un sottoinsieme della griglia di B1.

| Iperparametro | Valori |
| :-- | :-- |
| Learning rate η | 0,01 · 0,03 · 0,1 |
| Momentum α | 0,5 · 0,9 |
| L2 λ | 0 · 1e-4 · 1e-3 · 1e-2 |
| Unità per livello | 64 · 256 |

In totale 48 combinazioni per B1 e 12 per B0. Il paper cerca il weight decay fino a 0,1: il nostro intervallo è più stretto.

Fissi per tutte le configurazioni:

- **105 epoche con cosine annealing con restart** (cicli di 15, 30 e 60 epoche), come nel paper. È una deroga alla regola di non fissare le epoche in modo arbitrario: i cicli servono agli snapshot ensembles, e usarli per tutti evita di confondere lo scheduler con un regolarizzatore. Niente early stopping. La convergenza si controlla sulle curve; l'assenza di early stopping può far overfittare B0 e quindi gonfiare gli effetti dei regolarizzatori;
- **batch 128**, con shuffling a ogni epoca;
- **cross-entropy pesata** con l'inverso della frequenza delle classi, come nel paper.

### Regolarizzatori

| Regolarizzatore | Cosa fa | Griglia |
| :-- | :-- | :-- |
| L2 / weight decay (WD) | penalizza i pesi grandi | λ come sopra |
| Dropout (DO) | spegne neuroni a caso durante il training | drop rate 0,2 · 0,5 |
| Batch normalization (BN) | normalizza le attivazioni di ogni livello | nessuna |
| Snapshot ensembles (SE) | media le predizioni dei modelli a fine ciclo (epoche 15, 45, 105) | nessuna |
| Stochastic weight averaging (SWA) | media i pesi lungo l'addestramento | nessuna |
| Mix-Up (MU) | addestra su combinazioni di coppie di esempi e delle loro etichette | α 0,2 · 1,0 |

**Perché questi 6.** Coprono le famiglie principali; includono i tre più scelti dalla ricerca del paper (SE 72,5%, BN 62,5%, WD 57,5%) e quelli con effetti molto forti sui nostri dataset (SWA, Mix-Up). Cut-Mix (40%) è più scelto di Dropout (35%) ma resta fuori per limitare il costo; nel paper non può essere attivo insieme a Mix-Up. Restano fuori anche skip connection, Shake-Shake, ShakeDrop, Lookahead, Cut-Out e FGSM.

### Definizioni da fissare

Dove il paper lascia spazio a interpretazioni si segue il codice degli autori. Le definizioni qui sotto sono **proposte, non verificate su quel codice**: vanno controllate prima del commit, perché il risultato di H1 può dipendere da come è fatto SWA.

- **SWA [DA CONFERMARE]:** media di una copia dei pesi, presi a fine epoca dall'epoca 46 (inizio dell'ultimo ciclo); le statistiche della BN si ricalcolano con un passaggio sul training senza Mix-Up né Dropout.
- **SE + SWA insieme [DA CONFERMARE]:** media delle probabilità dei tre snapshot, usando per il terzo i pesi mediati da SWA.
- **Mix-Up:** γ ~ Beta(α, α); loss = γ · w(yᵢ) · CE(yᵢ) + (1 − γ) · w(yⱼ) · CE(yⱼ), con w il peso di classe.
- **Dropout [DA CONFERMARE]:** solo sui livelli nascosti, non sull'input.

## Esperimenti

Ogni configurazione usa la griglia comune (η, momentum, unità), λ come indicato e la griglia dei propri regolarizzatori.

| # | Configurazione | λ ammessi | Combinazioni | Addestramenti |
| :-- | :-- | :-- | :-- | :-- |
| 1 | B1 (baseline del corso) | tutti | 48 | 1.240 |
| 1b | B0 (senza regolarizzazione) | 0 | 12, già in 1 | 280 |
| 2 | B1 + Dropout | tutti | 96 | 2.200 |
| 3 | B1 + Batch norm | tutti | 48 | 1.240 |
| 4 | B1 + Snapshot ensembles | tutti | 48 | 1.240 |
| 5 | B1 + SWA | tutti | 48 | 1.240 |
| 6 | B1 + Mix-Up | tutti | 96 | 2.200 |
| 2b-6b | B0 + un regolarizzatore | 0 | già in 2-6 | 5 × 280 |
| 7 | Cocktail (tutti e 6) | > 0 | 144 | 3.160 |
| 8 | Cocktail − Dropout | > 0 | 72 | 1.720 |
| 9 | Cocktail − Batch norm | > 0 | 144 | 3.160 |
| 10 | Cocktail − Snapshot ensembles | > 0 | 144 | 3.160 |
| 11 | Cocktail − SWA | > 0 | 144 | 3.160 |
| 12 | Cocktail − Mix-Up | > 0 | 72 | 1.720 |
| 13 | Cocktail − L2 | 0 | 48 | 1.240 |

Totale: **28.360 addestramenti** da 105 epoche (4 dataset × 5 turni), al massimo.

**Riuso dei run.** SE e SWA, se SWA media solo una copia dei pesi, non cambiano l'ottimizzazione. La grid search degli esperimenti 4, 5, 10 e 11 può quindi leggere i run di 1 e 7: si scende a **20.680 addestramenti** (−27%).

## Protocollo

- **Split.** Ogni dataset si divide in 5 parti stratificate, assegnate una volta sola e salvate in file versionati. A turno, una parte fa da test, una da validazione e le altre 3 da training (60/20/20). Ogni esempio finisce nel test una sola volta.
- **Metrica di selezione.** Balanced accuracy sulla validazione; a parità, la cross-entropy pesata di validazione. Per SE e SWA si valuta il predittore finale (ensemble o pesi mediati).
- **Grid search (model selection).** In ogni turno:
  - si addestra ogni combinazione sul training (seed 100) e la si valuta sulla validazione;
  - le 3 migliori si riaddestrano con i seed 101-103;
  - vince quella con la media migliore sui 4 seed. Con validazioni piccole (200 esempi su credit-g), un seed solo farebbe scegliere in parte il rumore.
- **Griglie fisse.** Non si allargano guardando i risultati dei turni, perché la validazione di un turno è il test di un altro. Si riporta quante volte il valore vincente cade al bordo. Il pilota serve solo a controllare codice e tempi; usa dati che in altri turni sono test, e lo si dichiara.
- **Stima finale (model assessment).** La combinazione vincente si riaddestra su training + validazione con i seed 0-4 e si valuta sul test, una volta sola. Il test non entra in nessuna scelta. La stima riguarda la procedura di selezione, non un singolo modello finale: gli iperparametri possono cambiare tra i turni.
- **Cosa si riporta.** Balanced accuracy ed errore (1 − balanced accuracy) di:
  - **training** e **validazione** (run di selezione, addestrati sul solo training);
  - **test** (dopo il retraining finale).

  La variabilità si riporta separata: deviazione standard tra turni (sulle medie dei seed) e tra seed (media dei turni).
- **Confronti.**
  - Esperimenti 2b-6b e B1 contro B0 (confronto con il paper).
  - Esperimenti 2-6 contro B1.
  - Cocktail contro B0 e contro B1.
  - Esperimenti 8-13 contro il cocktail.
  - Per ogni turno si calcola la differenza di balanced accuracy di test, mediata sui seed; sulle 5 differenze si calcola un intervallo al 95% con il t corretto di Nadeau e Bengio (2003), con n_test / n_train = 0,25. La correzione è pensata per ricampionamenti ripetuti, e qui si usa come approssimazione.

Prima di lanciare gli esperimenti, ipotesi, definizioni e codice di analisi si congelano con un commit. Ogni run salva configurazione, turno, seed, iperparametri e metriche.

## Confronto con il paper

### Cosa è uguale e cosa no

|  | Paper | Noi |
| :-- | :-- | :-- |
| Dataset e metrica | task OpenML, balanced accuracy | uguale |
| Proporzioni e loss | 60/20/20, cross-entropy pesata | uguale |
| Rete | 9 livelli da 512 unità | 3 livelli da 64 o 256 unità |
| Ottimizzatore | AdamW, learning rate 1e-3 | SGD con momentum, learning rate in griglia |
| Tuning | BOHB | grid search |
| Split | una sola | 5 a rotazione, 5 seed |
| Cocktail | 13 regolarizzatori, scelti per dataset | 6, sempre tutti accesi |

Con rete, ottimizzatore e tuning diversi, i valori assoluti non devono coincidere. Si confrontano gli **effetti** rispetto alla rete senza regolarizzazione.

### Gli effetti nel paper

Differenza rispetto alla colonna "PN" della Tabella 11, in punti di balanced accuracy:

| Dataset | WD | DO | SE | BN | SWA | MU | Cocktail (13) |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| credit-g | −0,11 | −1,30 | +0,36 | −0,71 | 0,00 | +0,60 | +5,24 |
| phoneme | −0,77 | +0,88 | −0,48 | −0,49 | −0,29 | −0,39 | −0,89 |
| mfeat-factors | +0,25 | +0,25 | 0,00 | +0,75 | **−28,50** | +0,25 | +0,25 |
| cnae-9 | +4,17 | +3,24 | +0,46 | +3,70 | **−37,50** | **+6,94** | +8,33 |

Il paper usa una sola split, quindi anche i suoi numeri hanno un margine di errore. L'errore standard (e.s.) della balanced accuracy su un test del 20%, stimato con l'approssimazione binomiale per classe, e quello di una **differenza** tra due reti (× √2, supponendo errori indipendenti; è un limite prudente perché il test è lo stesso) sono circa:

|  | credit-g | phoneme | mfeat-factors | cnae-9 |
| :-- | :-- | :-- | :-- | :-- |
| e.s. di un valore | 3,6 | 1,1 | 0,7 | 2,3 |
| e.s. di una differenza | 5,1 | 1,6 | 1,0 | 3,3 |
| soglia (2 e.s. della differenza) | 10,2 | 3,1 | 2,0 | 6,5 |

Nella tabella degli effetti superano la soglia i tre di H1 (in grassetto; Mix-Up di poco) e il cocktail su cnae-9. Gli altri sono dentro il rumore del paper: non ritrovarli non lo smentisce, ritrovarli non lo conferma in modo forte.

Fuori dai regolarizzatori studiati ci sono effetti altrettanto grandi: su cnae-9, Cut-Mix (+7,87) e Shake-Shake (+7,41) superano Mix-Up.

### Come si confronta

Per ogni regolarizzatore e dataset:

1. **Effetto nostro:** (B0 + regolarizzatore) − B0, con il suo intervallo al 95%. Per WD è B1 − B0.
2. **Effetto del paper:** dalla tabella sopra.
3. **Segno:** stesso segno o no.
4. **Ampiezza:** compatibile se |effetto nostro − effetto del paper| ≤ 2·√(e.s.²_nostro + e.s.²_differenza del paper). Il nostro e.s. è la semiampiezza dell'intervallo al 95% divisa per 2,78 (t con 4 gradi di libertà).

Esempio: su cnae-9 il nostro SWA perde 30 punti con e.s. 2. La differenza dal paper è 7,5 e la soglia è 2·√(2² + 3,3²) ≈ 7,7: il segno torna e l'ampiezza è compatibile, per poco.

Il cocktail del paper ha 13 regolarizzatori e il nostro 6: su quella colonna il confronto resta qualitativo.

### Riferimenti esterni (Tabella 2 del paper, una sola split)

| Dataset | MLP senza reg. | XGBoost | MLP + cocktail (13) |
| :-- | :-- | :-- | :-- |
| credit-g | 69,41 | 68,93 | 74,64 |
| phoneme | 87,51 | 87,97 | 86,62 |
| mfeat-factors | 97,75 | 98,00 | 98,00 |
| cnae-9 | 87,50 | 94,91 | 95,83 |

Questi valori entrano nella tabella principale come riferimento allo stato dell'arte; non li rieseguiamo.

Il paper non misura il leave-one-out, quindi per gli esperimenti 8-13 non c'è un confronto diretto. Come riferimento si usa la frequenza con cui la ricerca del paper sceglie ciascun regolarizzatore: dalla Figura 3 SE 72,5%, BN 62,5%, WD 57,5%, DO 35%; SWA e Mix-Up non compaiono lì (solo ingredienti ≥ 30%): dalla Figura 6, 9 dataset su 40 ciascuno (22,5%, letti dalle barre).

## Grafici

**Regole:**

- Dove il paper ha un dato corrispondente, compare accanto al nostro (grigio il paper, a colori noi); dove non c'è, la didascalia lo dice.
- Sullo stesso asse si mettono gli effetti, non i valori assoluti.
- I numeri del paper si ridisegnano, non si incollano le sue figure; ogni didascalia cita la fonte.
- Testi in inglese.

**Nel poster:**

1. **Tabella principale.** Righe: configurazioni e riferimenti esterni; colonne: dataset. Test (media ± deviazione standard) con training e validazione accanto, e il valore della Tabella 11 dove esiste.
2. **Curve di addestramento** di B1 e cocktail per phoneme e cnae-9, sul turno 1 (fissato ora):
   - loss e balanced accuracy per epoca, su training e validazione, dai 4 run di selezione della combinazione vincente (seed 100-103);
   - linea = media, banda = ± deviazione standard tra seed;
   - loss di training ricalcolata senza Dropout né Mix-Up;
   - restart alle epoche 15 e 45 segnati;
   - le curve seguono i pesi correnti; il predittore finale SE/SWA compare come punto a fine curva.
3. **Effetti dei singoli regolarizzatori, paper e noi.** Un pannello per dataset; per WD, DO, BN, SE, SWA, MU due barre: paper (± 2 e.s. della differenza) e nostra (intervallo al 95%). Evidenziati i tre effetti di H1.
4. **Cocktail e leave-one-out.** Un pannello per dataset: in alto il guadagno del cocktail su B0 (paper 13, noi 6); sotto, la variazione togliendo ciascuno dei 6, con l'intervallo al 95%, il margine di ±2 punti e la frequenza di scelta nel paper.

**Solo nel codice consegnato:** curve degli altri due dataset; grafico di sintesi (effetto del paper contro effetto nostro, con diagonale y = x); effetti degli esperimenti 2-6 rispetto a B1.

## Tempi

In media un run fa circa 1.200 passi di ottimizzazione (da 525 su credit-g a 2.730 su phoneme). Assumendo 2-5 ms per passo (**stima da misurare** con un benchmark, script ancora da scrivere), un run dura circa 2,5-6 s.

| Voce | Ore su un solo processo |
| :-- | :-- |
| 28.360 addestramenti | ≈ 20-47 |
| 20.680 con riuso di SE/SWA | ≈ 14-34 |

Con due account Colab in parallelo il tempo si dimezza circa. Per reti così piccole conviene provare anche la CPU con più processi.

**Su Colab:** dati già sulla GPU, senza DataLoader; blocchi di 2-3 ore; ogni risultato salvato su Drive appena finito.

**Piano di tagli**, da decidere dopo il benchmark e prima di vedere risultati, in quest'ordine:

1. riuso dei run SE/SWA;
2. 3 seed finali invece di 5;
3. un solo valore di α per Mix-Up;
4. rinuncia agli esperimenti 2-6 rispetto a B1 (restano 2b-6b, con la griglia a λ = 0).

**Deadline: lunedì 14 dicembre 2026 alle 9:00.**

**Calendario proposto [DA CONFERMARE]:**

| Date | Lavoro |
| :-- | :-- |
| 30 novembre - 3 dicembre | modello, training, regolarizzatori, grid search; codice di analisi |
| 4 dicembre | controlli di correttezza, benchmark, pilota, eventuali tagli |
| 5 dicembre | verifica delle definizioni, commit di congelamento |
| 5-9 dicembre | esperimenti 1-7 (con 2b-6b), poi 8-13 |
| 9-10 dicembre | analisi e grafici |
| 10-12 dicembre | poster |
| 13 dicembre | pacchetto di consegna, dichiarazione LLM, controllo finale e invio |

## Limiti e lavoro futuro

- **Setup diverso dal paper:** si confrontano gli effetti, non i numeri; il cocktail ha 6 regolarizzatori invece di 13.
- **Griglie di dimensioni diverse:** il cocktail prova più combinazioni delle baseline.
- **Griglia a pochi valori:** l'ottimo può cadere tra due valori o fuori dall'intervallo.
- **Molti confronti:** fino a 19 intervalli per dataset; qualche risultato può risultare rilevante o diverso da zero per caso.
- **Poca potenza:** con 5 differenze e test piccoli, molti confronti possono restare inconcludenti. "Non si distingue da zero" non vuol dire "nullo".
- **Epoche fisse:** niente early stopping.
- **Generalità limitata:** 4 dataset, solo classificazione.
- **Lavoro futuro:** XGBoost eseguito con il nostro protocollo; altri regolarizzatori, a partire da Cut-Mix; la rete del paper; un dataset esterno al paper.

## Divisione del lavoro e consegna

|  | Persona 1 | Persona 2 |
| :-- | :-- | :-- |
| Codice | dati, split, preprocessing, valutazione, intervalli, grafici | MLP, regolarizzatori, grid search, controlli |
| Esperimenti | confronto con il paper | esecuzione su Colab |
| Insieme | pilota, analisi, poster | pilota, analisi, poster |

**Consegna:** poster, codice, risultati, file `hyperparameters-setting`, dichiarazione sull'uso di LLM (registro in [decisions.md](decisions.md)) e paper di partenza. Formato, contenuti del poster e modalità di invio: specifica di consegna del corso.

## Riferimenti

**[DA COMPLETARE]** Per la consegna servono anche volume e pagine di ogni voce, con numerazione richiamata nel testo.

1. Kadra, A., Lindauer, M., Hutter, F., Grabocka, J. *Well-tuned Simple Nets Excel on Tabular Datasets*. Advances in Neural Information Processing Systems 34 (NeurIPS 2021), pp. 23928-23941, 2021. Versione usata: arXiv:2106.11189v2 (5 novembre 2021). Codice: https://github.com/releaunifreiburg/WellTunedSimpleNets
2. Srivastava, N. et al. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. JMLR 15, 2014.
3. Ioffe, S., Szegedy, C. *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML 2015. arXiv:1502.03167.
4. Loshchilov, I., Hutter, F. *SGDR: Stochastic Gradient Descent with Warm Restarts*. ICLR 2017. arXiv:1608.03983.
5. Huang, G. et al. *Snapshot Ensembles: Train 1, Get M for Free*. ICLR 2017. arXiv:1704.00109.
6. Izmailov, P. et al. *Averaging Weights Leads to Wider Optima and Better Generalization*. UAI 2018. arXiv:1803.05407.
7. Zhang, H. et al. *mixup: Beyond Empirical Risk Minimization*. ICLR 2018. arXiv:1710.09412.
8. Nadeau, C., Bengio, Y. *Inference for the Generalization Error*. Machine Learning 52, 2003.
