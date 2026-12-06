# Ablation dei regolarizzatori per MLP su dati tabulari

> Ultimo aggiornamento: 06/12/2026 (riferimenti). Scelte fissate successivamente: [decisions.md](decisions.md), che prevale.
>
> I punti marcati **[DA CONFERMARE]** o **[DA COMPLETARE]** vanno chiusi prima del commit che congela ipotesi e codice di analisi.

## Abstract

Il progetto è un ablation study del paper *Well-tuned Simple Nets Excel on Tabular Datasets* (Kadra et al., NeurIPS 2021). Secondo il paper, un MLP con un "cocktail" di regolarizzatori scelto per ogni dataset batte XGBoost: su 40 dataset vince 26 volte, pareggia 2 e perde 12. Studiamo 6 regolarizzatori del cocktail (L2/weight decay, Dropout, Batch norm, Snapshot ensembles, SWA, Mix-Up) in tre modi: aggiunti uno alla volta, tutti insieme, e tolti uno alla volta dal cocktail. Usiamo 4 dataset OpenML del paper, con 5 split a rotazione e 5 seed. Gli effetti dei singoli regolarizzatori si confrontano con quelli della Tabella 11 del paper. Il leave-one-out è il contributo nuovo. Come riferimento, XGBoost si riesegue con lo stesso protocollo. I risultati sono presentati in un poster.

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

Le ipotesi sono **risultati del paper che verifichiamo** (Tabelle 2 e 11), non previsioni nostre: sull'esito non facciamo previsioni. Sono fissate prima degli esperimenti insieme alla regola per leggerle, così l'esito non si sceglie dopo aver visto i risultati. Confermata, smentita o inconcludente: ogni esito è un risultato valido.

Per ogni differenza di balanced accuracy, con il suo intervallo al 95%, si usa un margine di **±1 punto**: è la "region of practical equivalence" usata in letteratura per confrontare classificatori (Benavoli et al., 2017), che usano la stessa correzione di Nadeau e Bengio.

- **trascurabile:** l'intervallo sta tutto dentro ±1;
- **rilevante:** l'intervallo sta tutto sopra +1 o tutto sotto −1;
- **inconcludente:** tutti gli altri casi.

1. **H1 (replica degli effetti forti).** Tra i regolarizzatori studiati, la Tabella 11 ha tre effetti oltre il rumore del paper: Mix-Up su cnae-9 (+6,94), SWA su mfeat-factors (−28,50) e SWA su cnae-9 (−37,50). Per ciascuno: **confermato** se il nostro effetto è rilevante con lo stesso segno del paper, **smentito** se è trascurabile o rilevante con segno opposto, altrimenti inconcludente. Esito separato per i tre effetti; l'ampiezza si confronta a parte (sezione "Come si confronta").
2. **H2 (dipendenza dal dataset).** Nel paper il guadagno del cocktail sulla rete senza regolarizzazione è +8,33 su cnae-9 (oltre la soglia di rumore) e −0,89 su phoneme (dentro la soglia). Per il nostro cocktail rispetto a B0: su cnae-9 **confermata** se il guadagno è rilevante e positivo, **smentita** se è trascurabile o rilevante e negativo; su phoneme **confermata** se è trascurabile, **smentita** se è rilevante. Altrimenti inconcludente; esito separato per i due dataset.
3. ~~**H3.** Togliere un solo regolarizzatore dal cocktail costa poco, perché gli altri compensano. Sulle 24 coppie dataset-componente: confermata se almeno 13 sono trascurabili, smentita se almeno 12 sono rilevanti, altrimenti inconcludente.~~ **Tolta il 04/12** ([decisions.md](decisions.md)): il leave-one-out si riporta come stima con intervallo, senza verdetto.

Hanno un verdetto solo H1 e H2 (5 intervalli in tutto). Tutti gli altri confronti sono esplorativi: si riportano come stime con intervallo al 95%, senza verdetto. (Ipotesi riformulate il 04/12, prima degli esperimenti: [decisions.md](decisions.md).)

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

MLP feed-forward con 6 livelli nascosti, ReLU, uscita softmax, addestrato con SGD a mini-batch e momentum. Sei livelli avvicinano la capacità della rete a quella del paper (9 livelli).

- **Strumento:** PyTorch.
- **Inizializzazione:** He (Kaiming normale per ReLU) e bias a zero nei livelli nascosti; livello d'uscita con l'inizializzazione di default di PyTorch; uguale per tutte le configurazioni. Con l'inizializzazione di default di PyTorch e SGD, una rete a 6 livelli senza batch norm non impara: in una prova su `digits` (04/12) resta al 10% di balanced accuracy di training dopo 105 epoche, mentre con He arriva al 99,8-100%. Il paper usa l'inizializzazione di default con AdamW.
- **L2:** `weight_decay` di `torch.optim.SGD`, solo sui pesi (esclusi bias e parametri della batch norm). La penalità entra nella memoria del momentum e **non** equivale al weight decay disaccoppiato di AdamW usato dal paper. Gli autori applicano il weight decay a tutti i parametri (`AdamW(network.parameters())`), bias e batch norm compresi; noi solo ai pesi, come nella L2 classica.
- **Controlli di correttezza** (solo su `fake_fold` e su `digits` di scikit-learn, mai sui 4 dataset):
  - overfitting su pochi esempi;
  - B0 semplificato (learning rate costante, senza pesi di classe) contro `MLPClassifier` di scikit-learn su `digits`, con stessi livelli, unità, SGD con momentum, batch ed epoche: le balanced accuracy devono essere vicine (l'inizializzazione resta diversa). Prova del 04/12: `MLPClassifier` a 6 livelli su `digits` arriva al 100% sul training e al 96-98% sul test.

### Le due baseline

- **B0, senza regolarizzazione** (λ = 0): ha il ruolo della rete "PN" del paper ed è il riferimento per il confronto con il paper. A differenza della PN, che non ha iperparametri tarati, B0 sceglie learning rate, momentum e unità in griglia.
- **B1, baseline del corso** (MLP + momentum + L2 con λ scelto in griglia): è il riferimento "standard".

B0 è un sottoinsieme della griglia di B1.

| Iperparametro | Valori |
| :-- | :-- |
| Learning rate η | 0,01 · 0,03 · 0,1 |
| Momentum α | 0,5 · 0,9 |
| L2 λ | 0 · 1e-4 · 1e-3 · 1e-2 |
| Unità per livello | 64 · 256 |

In totale 48 combinazioni per B1 e 12 per B0. I valori di λ non si confrontano direttamente con quelli del paper (weight decay fino a 0,1), perché non sono sulla stessa scala. Con AdamW i pesi si accorciano di lr · wd a ogni passo: con lr = 1e-3, da 1e-8 a 1e-4. Con SGD e momentum l'accorciamento è circa η · λ / (1 − m): nella nostra griglia da 2e-6 a 1e-2. La griglia copre quindi anche valori più forti di quelli del paper.

Fissi per tutte le configurazioni:

- **105 epoche con cosine annealing con restart** (cicli di 15, 30 e 60 epoche), come nel paper. È una deroga alla regola di non fissare le epoche in modo arbitrario: i cicli servono agli snapshot ensembles, e usarli per tutti evita di confondere lo scheduler con un regolarizzatore. Niente early stopping: convergenza ed eventuale overfitting si controllano sulle curve;
- **batch 128**, con shuffling a ogni epoca;
- **cross-entropy pesata** come nel codice degli autori: `torch.nn.CrossEntropyLoss(weight=w)` con la riduzione di default, cioè la somma di peso × cross-entropy divisa per la somma dei pesi del batch. Pesi w_c = N / (K · n_c) (N esempi di training, K classi, n_c esempi della classe c), uguali a quelli degli autori. La stessa loss vale per training, Mix-Up, loss riportata e spareggi.

### Regolarizzatori

| Regolarizzatore | Cosa fa | Griglia |
| :-- | :-- | :-- |
| L2 / weight decay (WD) | penalizza i pesi grandi | λ come sopra |
| Dropout (DO) | spegne neuroni a caso durante il training | drop rate 0,2 · 0,5 |
| Batch normalization (BN) | normalizza le attivazioni di ogni livello | nessuna |
| Snapshot ensembles (SE) | media le predizioni dei modelli a fine ciclo (epoche 15, 45, 105) | nessuna |
| Stochastic weight averaging (SWA) | media i pesi di fine ciclo (epoche 15, 45, 105) | nessuna |
| Mix-Up (MU) | addestra su combinazioni di coppie di esempi e delle loro etichette | α 0,2 · 1,0 |

**Perché questi 6.** Coprono le famiglie principali; includono i tre più scelti dalla ricerca del paper (SE 72,5%, BN 62,5%, WD 57,5%) e quelli con gli effetti più forti nel paper sui nostri dataset (SWA, Mix-Up). Cut-Mix (40%) è più scelto di Dropout (35%) ma resta fuori per limitare il costo; nel paper non può essere attivo insieme a Mix-Up. Restano fuori anche skip connection, Shake-Shake, ShakeDrop, Lookahead, Cut-Out e FGSM.

### Definizioni (come nel codice degli autori)

Dove il paper lascia spazio a interpretazioni si segue il codice degli autori: Auto-PyTorch, branch `regularization_cocktails`, indicato nel loro repository e letto il 04/12. Così H1 confronta la stessa implementazione.

- **Ordine dei livelli nascosti:** lineare → BN → ReLU, come nella rete degli autori (9 livelli lineari da 512 unità: uno iniziale più 2 gruppi × 2 blocchi × 2 livelli). Il Dropout, dove c'è, segue la ReLU. BN e Dropout ci sono solo se la configurazione li prevede.
- **Dropout:** dopo la ReLU dei livelli nascosti pari, escluso l'ultimo: con 6 livelli, dopo il 2° e il 4°. Gli autori lo mettono una volta per blocco, tra i due livelli lineari: nella loro rete cade dopo il 2°, il 4°, il 6° e l'8° livello, mai sull'input e mai subito prima dell'uscita. La nostra regola, applicata a 9 livelli, dà le stesse posizioni. Il rate è lo stesso per tutti (forma "brick" degli autori). Il nostro drop rate {0,2; 0,5} sta dentro l'intervallo del paper [0; 0,8]. In una prova su `digits` (04/12, 600 esempi di training, griglia di B1+DO), con il Dropout dopo ogni livello solo 32 run su 96 imparano il training, contro 76 su 96 con questa regola.
- **SWA:** media a pesi uguali dei pesi presi alla fine di ciascun ciclo del cosine annealing (epoche 15, 45 e 105). Poi le statistiche della BN si ricalcolano con `torch.optim.swa_utils.update_bn` sul training, senza Mix-Up; questa funzione mette la rete in modalità training, quindi il Dropout resta attivo, come per gli autori. Si predice con i pesi mediati.
- **SE:** un modello alla fine di ciascun ciclo (epoche 15, 45 e 105); la predizione è la media delle probabilità (softmax) dei tre.
- **SE + SWA insieme:** i primi due snapshot sono i pesi alle epoche 15 e 45, il terzo è il modello SWA con la BN ricalcolata; media delle probabilità dei tre.
- **Mix-Up:** su ogni batch, γ ~ Beta(α, α) estratto una volta per batch e j una permutazione casuale del batch; la rete riceve x̃ = γ · xᵢ + (1 − γ) · xⱼ e la loss è γ · L(f(x̃), yᵢ) + (1 − γ) · L(f(x̃), yⱼ), con L la cross-entropy pesata. Il nostro α {0,2; 1,0} sta dentro l'intervallo del paper [0, 1].

## Esperimenti

Ogni configurazione usa la griglia comune (η, momentum, unità), λ come indicato e la griglia dei propri regolarizzatori.

| # | Configurazione | λ ammessi | Combinazioni | Addestramenti |
| :-- | :-- | :-- | :-- | :-- |
| 1 | B1 (baseline del corso) | tutti | 48 | 1.240 |
| 1b | B0 (senza regolarizzazione) | 0 | 12, già in 1 | 280 |
| 1c | B0 + L2 (λ sempre > 0) | > 0 | 36, già in 1 | 280 |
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

Totale: **28.640 addestramenti** da 105 epoche (4 dataset × 5 turni), al massimo.

**Riuso dei run.** SE e SWA prendono solo copie dei pesi a fine ciclo e non cambiano l'ottimizzazione. La grid search degli esperimenti 4, 5, 10 e 11 può quindi leggere i run di 1 e 7: si scende a **20.960 addestramenti** (−27%).

## Protocollo

- **Split.** Ogni dataset si divide in 5 parti stratificate, assegnate una volta sola e salvate in file versionati. A turno, una parte fa da test, una da validazione e le altre 3 da training (60/20/20). Ogni esempio finisce nel test una sola volta.
- **Metrica di selezione.** Balanced accuracy sulla validazione; a parità, la cross-entropy pesata di validazione. Per SE e SWA si valuta il predittore finale (ensemble o pesi mediati).
- **Run divergenti** (loss non finita): restano registrati, non vengono mai scelti e si riporta quanti sono. Una combinazione con un seed divergente nella riesecuzione non si sceglie; un run finale divergente si conta e la media del turno si fa sui seed rimasti (regole complete in [decisions.md](decisions.md)).
- **Grid search (model selection).** In ogni turno:
  - si addestra ogni combinazione sul training (seed 100) e la si valuta sulla validazione;
  - le 3 migliori si riaddestrano con i seed 101-103;
  - vince quella con la media migliore sui 4 seed. Con validazioni piccole (200 esempi su credit-g), un seed solo farebbe scegliere in parte il rumore;
  - ogni configurazione fa la propria selezione: il riuso dei run (B0 e B0 + L2 da B1; SE e SWA dagli stessi addestramenti) riguarda solo gli addestramenti, mai le scelte.
- **Griglie fisse.** Non si allargano guardando i risultati dei turni, perché la validazione di un turno è il test di un altro. Si riporta quante volte il valore vincente cade al bordo. Il pilota serve solo a controllare codice e tempi e non usa i 4 dataset: gira su `fake_fold` (dati casuali con le stesse dimensioni) e su `digits`. Così prima del congelamento non si guarda nessun risultato sui dati degli esperimenti.
- **Stima finale (model assessment).** La combinazione vincente si riaddestra su training + validazione con i seed 0-4 e si valuta sul test, una volta sola. Il test non entra in nessuna scelta. La stima riguarda la procedura di selezione, non un singolo modello finale: gli iperparametri possono cambiare tra i turni.
- **Cosa si riporta.** Balanced accuracy ed errore (1 − balanced accuracy) di:
  - **training** e **validazione** (run di selezione, addestrati sul solo training);
  - **test** (dopo il retraining finale).

  La variabilità si riporta separata: deviazione standard tra turni (sulle medie dei seed) e tra seed (media dei turni).
- **Confronti.**
  - Esperimenti 1c e 2b-6b contro B0 (confronto con il paper); B1 contro B0.
  - Esperimenti 2-6 contro B1.
  - Cocktail contro B0 e contro B1.
  - Cocktail e B1 contro XGBoost rieseguito con il nostro protocollo (stessi turni e stessi test).
  - Esperimenti 8-13 contro il cocktail.
  - Per ogni turno si calcola la differenza di balanced accuracy di test, mediata sui seed; sulle 5 differenze si calcola un intervallo al 95% con il t corretto di Nadeau e Bengio (2003), con n_test / n_train = 0,25. La correzione è pensata per ricampionamenti ripetuti, e qui si usa come approssimazione.

Prima di lanciare gli esperimenti, ipotesi, definizioni e codice di analisi si congelano con un commit. Ogni run salva configurazione, turno, seed, iperparametri e metriche.

## Confronto con il paper

### Cosa è uguale e cosa no

|  | Paper | Noi |
| :-- | :-- | :-- |
| Dataset e metrica | task OpenML, balanced accuracy | uguale |
| Proporzioni e loss | 60/20/20, cross-entropy pesata | uguale |
| Rete | 9 livelli da 512 unità | 6 livelli da 64 o 256 unità |
| Ottimizzatore | AdamW, learning rate 1e-3 | SGD con momentum, learning rate in griglia |
| Weight decay | disaccoppiato (AdamW), su tutti i parametri | L2 accoppiata (SGD), solo sui pesi |
| Inizializzazione | default | He (necessaria con SGD a 6 livelli) |
| Rete senza regolarizzazione | PN, nessun iperparametro tarato | B0, learning rate, momentum e unità in griglia |
| Definizioni di BN, Dropout, SE, SWA, Mix-Up e loss | codice Auto-PyTorch | uguali (rete senza blocchi residui; Dropout con la stessa regola di posizione) |
| Tuning | BOHB | grid search |
| Split | una sola | 5 a rotazione, 5 seed |
| Cocktail | 13 regolarizzatori, scelti per dataset | 6, sempre tutti accesi |

Con rete, ottimizzatore e tuning diversi, i valori assoluti non devono coincidere. Si confrontano gli **effetti** rispetto alla rete senza regolarizzazione.

| Cosa | Confrontabile con il paper? | Perché |
| :-- | :-- | :-- |
| Valori assoluti | no, solo come riferimento | rete, ottimizzatore, tuning e test diversi |
| Segno degli effetti dei singoli | sì | è il confronto principale |
| Ampiezza degli effetti | solo indicativa | rete diversa; il paper ha una sola split (vedi sotto) |
| Cocktail | solo qualitativo | 6 regolarizzatori invece di 13, sempre accesi invece che scelti per dataset |
| Leave-one-out | nessun dato nel paper | è il contributo nuovo |
| XGBoost rieseguito | sì, con il nostro MLP (non con il paper) | stessi turni e stessi test |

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

Nella tabella degli effetti superano la soglia i tre di H1 (in grassetto; Mix-Up di poco) e il cocktail su cnae-9 (H2). Gli altri sono dentro il rumore del paper: non ritrovarli non lo smentisce, ritrovarli non lo conferma in modo forte.

Fuori dai regolarizzatori studiati ci sono effetti altrettanto grandi: su cnae-9, Cut-Mix (+7,87) e Shake-Shake (+7,41) superano Mix-Up.

Nella Tabella 11 SWA dà anche 2,57 di balanced accuracy su skin-segmentation, che ha due classi: è sotto il 50% di un classificatore costante, e il testo del paper non lo commenta.

### Come si confronta

Per ogni regolarizzatore e dataset:

1. **Effetto nostro:** (B0 + regolarizzatore) − B0, con il suo intervallo al 95%. Per WD è (B0 + L2 con λ > 0) − B0 (esperimento 1c), come la colonna WD del paper, in cui il decay è sempre attivo; B1 − B0 resta il confronto tra la baseline del corso e la rete senza regolarizzazione.
2. **Effetto del paper:** dalla tabella sopra.
3. **Segno:** stesso segno o no.
4. **Ampiezza:** compatibile se |effetto nostro − effetto del paper| ≤ 2·√(e.s.²_nostro + e.s.²_differenza del paper). Il nostro e.s. è la semiampiezza dell'intervallo al 95% divisa per 2,78 (t con 4 gradi di libertà).

Esempio di calcolo (e.s. scelto solo per illustrare): con un nostro e.s. di 1,5 su cnae-9 la soglia è 2·√(1,5² + 3,3²) ≈ 7,2, quindi per Mix-Up (+6,94 nel paper) è compatibile un nostro effetto tra −0,3 e +14,2.

Il cocktail del paper ha 13 regolarizzatori e il nostro 6: su quella colonna il confronto resta qualitativo.

### Riferimenti esterni (Tabella 2 del paper, una sola split)

| Dataset | MLP senza reg. | XGBoost | MLP + cocktail (13) |
| :-- | :-- | :-- | :-- |
| credit-g | 69,41 | 68,93 | 74,64 |
| phoneme | 87,51 | 87,97 | 86,62 |
| mfeat-factors | 97,75 | 98,00 | 98,00 |
| cnae-9 | 87,50 | 94,91 | 95,83 |

Questi valori entrano nella tabella principale come riferimento allo stato dell'arte.

**XGBoost con il nostro protocollo.** Perché il confronto con il nostro MLP avvenga sugli stessi test, XGBoost si riesegue anche così:

- stessi 5 turni e stesso preprocessing (`load_fold`): categoriche in one-hot, mentre il paper per XGBoost usa la codifica ordinale (conta solo su credit-g, l'unico con feature categoriche);
- griglia: learning rate {0,03; 0,1; 0,3} × profondità massima {3; 6; 10} × alberi {100; 300}, cioè 18 combinazioni;
- pesi di classe come `sample_weight`, come la cross-entropy pesata;
- scelta sulla balanced accuracy di validazione (a parità, la log-loss pesata di validazione, come per l'MLP), riaddestramento su training + validazione, un run sul test per turno (senza sottocampionamento XGBoost è deterministico);
- risultati in un file separato, perché `results.py` descrive solo l'MLP.

Tempi misurati: [search.md](search.md), sezione 8. La griglia è molto più piccola dello spazio cercato dal paper con BOHB: lo si dichiara. In tabella compaiono due righe: XGBoost del paper (una sola split) e XGBoost nostro (5 turni).

Il paper non misura il leave-one-out, quindi per gli esperimenti 8-13 non c'è un confronto diretto. Come riferimento si usa la frequenza con cui la ricerca del paper sceglie ciascun regolarizzatore: dalla Figura 3 SE 72,5%, BN 62,5%, WD 57,5%, DO 35%; SWA e Mix-Up non compaiono lì (solo ingredienti ≥ 30%): dalla Figura 6, 9 dataset su 40 ciascuno (22,5%, letti dalle barre).

## Grafici

**Regole:**

- Dove il paper ha un dato corrispondente, compare accanto al nostro (grigio il paper, a colori noi); dove non c'è, la didascalia lo dice.
- Sullo stesso asse si mettono gli effetti, non i valori assoluti.
- I numeri del paper si ridisegnano, non si incollano le sue figure; ogni didascalia cita la fonte.
- Testi in inglese.

**Nel poster:**

1. **Tabella principale.** Righe: configurazioni e riferimenti esterni; colonne: dataset. Test (media ± deviazione standard) con training e validazione accanto, e il valore della Tabella 11 dove esiste.
2. **Curve di addestramento** di B1 e cocktail per phoneme e cnae-9, sul turno 1 (`fold=1`, fissato ora):
   - loss e balanced accuracy per epoca, su training e validazione, dai 4 run di selezione della combinazione vincente (seed 100-103);
   - linea = media, banda = ± deviazione standard tra seed;
   - loss di training ricalcolata senza Dropout né Mix-Up;
   - restart alle epoche 15 e 45 segnati;
   - le curve seguono i pesi correnti; il predittore finale SE/SWA compare come punto a fine curva.
3. **Effetti dei singoli regolarizzatori, paper e noi.** Un pannello per dataset; per WD, DO, BN, SE, SWA, MU due barre: paper (± 2 e.s. della differenza) e nostra (intervallo al 95%). Evidenziati i tre effetti di H1.
4. **Cocktail e leave-one-out.** Un pannello per dataset: in alto il guadagno del cocktail su B0 (paper 13, noi 6); sotto, la variazione togliendo ciascuno dei 6, con l'intervallo al 95% e la frequenza di scelta nel paper.
5. **Procedura di validazione e iperparametri** (richiesta dalla specifica del corso): schema dei 5 turni (training, validazione, test), selezione in due fasi (seed 100, poi le 3 migliori con 101-103), retraining finale; griglie e valori scelti più spesso.

**Solo nel codice consegnato:** curve degli altri due dataset; grafico di sintesi (effetto del paper contro effetto nostro, con diagonale y = x); effetti degli esperimenti 2-6 rispetto a B1.

## Tempi

In media un run fa circa 1.270 passi di ottimizzazione (da 525 su credit-g a 2.730 su phoneme; il retraining finale ne fa circa il 30% in più), in tutto circa 26 milioni di passi. Phoneme da solo pesa più della metà.

**Misura del 04/12** su un portatile Apple M2 (CPU, un thread per processo, dati casuali con le dimensioni reali, ciclo di training semplificato, +15% per valutazioni e salvataggi): 0,2-2 ms per passo. Tempo per i 20.960 addestramenti:

|  | 3 livelli | 6 livelli |
| :-- | :-- | :-- |
| 1 processo | ≈ 5,5 h | ≈ 9,8 h |
| 8 processi in parallelo | ≈ 1,8 h | ≈ 3,3 h |

**Misura con il codice vero (04/12, fase 2):** stesso portatile, un processo, con curve e predittori SE/SWA compresi; il tempo risulta più basso della stima con il ciclo semplificato. Numeri in [model.md](model.md), sezione "Tempi".

**GPU (non usata).** Con reti così piccole la GPU non accelera: il tempo va nel lanciare le operazioni, non nei calcoli (sulla GPU dell'M2: 1,3-3,4 ms per passo, uguale con 64 e 256 unità). Gli esperimenti girano su CPU, anche su Colab ([decisions.md](decisions.md), 05/12). Per misurare su Colab: ore totali con un processo ≈ 8,4 × ms medi per passo.

**Esecuzione: disegno completo, in parallelo.** Un processo per dataset e turno, con un thread ciascuno. Tempo con il codice vero: [model.md](model.md), sezione "Tempi" (misurato con un processo, stimato con più processi) e [search.md](search.md), sezione "Pilota". Su Colab (runtime CPU, 2 processi per runtime) il tempo non è misurato.

**Su Colab:** runtime CPU; blocchi di 2-3 ore; ogni risultato salvato su Drive appena finito; una ripresa usa lo stesso commit.

**Piano di tagli**, solo se servisse, da decidere prima di vedere risultati, in quest'ordine (il riuso dei run SE/SWA è già incluso nei conteggi):

1. rinuncia agli esperimenti 2-6 rispetto a B1 (restano 2b-6b, con la griglia a λ = 0): circa −20% del tempo;
2. un solo valore di α per Mix-Up, fissato prima con una motivazione.

Non si usano tagli che tolgono la model selection a una configurazione (per esempio un leave-one-out che riusa gli iperparametri scelti per il cocktail): ogni configurazione confrontata ha la propria selezione, come nel paper. Ridurre i seed finali da 5 a 3 farebbe risparmiare solo il 4% circa e non si usa.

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

- **Setup diverso dal paper:** si confrontano gli effetti, non i numeri; il cocktail ha 6 regolarizzatori invece di 13; la rete ha 6 livelli invece di 9, con inizializzazione He; la L2 è accoppiata e solo sui pesi; in B0 learning rate, momentum e unità sono tarati, nella PN del paper no. Per questo l'ampiezza degli effetti è solo indicativa.
- **XGBoost:** la nostra griglia è molto più piccola dello spazio cercato dal paper: il confronto vale per questa griglia.
- **Griglie di dimensioni diverse:** il cocktail prova più combinazioni delle baseline.
- **Griglia a pochi valori:** l'ottimo può cadere tra due valori o fuori dall'intervallo.
- **Molti confronti:** 22 intervalli per dataset; con intervalli al 95%, circa uno può escludere lo zero per caso anche se nessun effetto esistesse. Per questo hanno un verdetto solo H1 e H2.
- **Poca potenza:** con 5 differenze e test piccoli, molti confronti possono restare inconcludenti; con il margine di ±1, "trascurabile" richiede un intervallo largo meno di 2 punti. "Non si distingue da zero" non vuol dire "nullo".
- **Epoche fisse:** niente early stopping.
- **Generalità limitata:** 4 dataset, solo classificazione.
- **Lavoro futuro:** altri regolarizzatori, a partire da Cut-Mix; la rete del paper; un dataset esterno al paper.

## Divisione del lavoro e consegna

|  | Persona 1 | Persona 2 |
| :-- | :-- | :-- |
| Codice | dati, split, preprocessing, valutazione, intervalli, grafici | MLP, regolarizzatori, grid search, controlli |
| Esperimenti | confronto con il paper | esecuzione su Colab |
| Insieme | pilota, analisi, poster | pilota, analisi, poster |

**Consegna:** poster, codice, risultati, file `hyperparameters-setting`, dichiarazione sull'uso di LLM (registro in [decisions.md](decisions.md)) e paper di partenza. Formato, contenuti del poster e modalità di invio: specifica di consegna del corso.

## Riferimenti

Dati controllati il 06/12 sulle fonti ufficiali: pagine di NeurIPS, JMLR e PMLR; Crossref per ACM, IEEE e Springer; arXiv e sito di ICLR per gli articoli di ICLR, i cui atti sono solo online e non hanno volume né pagine. Le pagine di [6] **non sono verificate**: gli atti di UAI 2018 non hanno DOI e dblp blocca l'accesso automatico; vanno controllate a mano. Nel poster i numeri si richiamano nel testo (specifica del corso, sezione 9).

1. Kadra, A., Lindauer, M., Hutter, F., Grabocka, J. *Well-tuned Simple Nets Excel on Tabular Datasets*. Advances in Neural Information Processing Systems 34 (NeurIPS 2021), pp. 23928-23941, 2021. Versione pubblicata: https://proceedings.neurips.cc/paper_files/paper/2021/hash/c902b497eb972281fb5b4e206db38ee6-Abstract.html (l'appendice, con le Tabelle 4 e 9-13, è nel materiale supplementare). Preprint: arXiv:2106.11189. Codice: https://github.com/releaunifreiburg/WellTunedSimpleNets (implementazione in https://github.com/automl/Auto-PyTorch, branch `regularization_cocktails`)
2. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., Salakhutdinov, R. *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*. Journal of Machine Learning Research 15(56), pp. 1929-1958, 2014. https://jmlr.org/papers/v15/srivastava14a.html
3. Ioffe, S., Szegedy, C. *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. International Conference on Machine Learning (ICML 2015), PMLR 37, pp. 448-456, 2015. https://proceedings.mlr.press/v37/ioffe15.html
4. Loshchilov, I., Hutter, F. *SGDR: Stochastic Gradient Descent with Warm Restarts*. International Conference on Learning Representations (ICLR 2017), 2017. arXiv:1608.03983.
5. Huang, G., Li, Y., Pleiss, G., Liu, Z., Hopcroft, J. E., Weinberger, K. Q. *Snapshot Ensembles: Train 1, Get M for Free*. International Conference on Learning Representations (ICLR 2017), 2017. arXiv:1704.00109.
6. Izmailov, P., Podoprikhin, D., Garipov, T., Vetrov, D., Wilson, A. G. *Averaging Weights Leads to Wider Optima and Better Generalization*. Conference on Uncertainty in Artificial Intelligence (UAI 2018), pp. 876-885 [pagine da verificare], 2018. http://auai.org/uai2018/proceedings/papers/313.pdf
7. Zhang, H., Cisse, M., Dauphin, Y. N., Lopez-Paz, D. *mixup: Beyond Empirical Risk Minimization*. International Conference on Learning Representations (ICLR 2018), 2018. arXiv:1710.09412.
8. Nadeau, C., Bengio, Y. *Inference for the Generalization Error*. Machine Learning 52(3), pp. 239-281, 2003. https://doi.org/10.1023/A:1024068626366
9. Chen, T., Guestrin, C. *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD 2016), pp. 785-794, 2016. https://doi.org/10.1145/2939672.2939785
10. He, K., Zhang, X., Ren, S., Sun, J. *Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification*. IEEE International Conference on Computer Vision (ICCV 2015), pp. 1026-1034, 2015. https://doi.org/10.1109/ICCV.2015.123
11. Benavoli, A., Corani, G., Demšar, J., Zaffalon, M. *Time for a Change: a Tutorial for Comparing Multiple Classifiers Through Bayesian Analysis*. Journal of Machine Learning Research 18(77), pp. 1-36, 2017. https://jmlr.org/papers/v18/16-305.html
