# Shinkei Lab 0.36 · Italiano e continuità del dialogo

Aggiornamento Android ARM64, codice versione 39. La schermata Qwen 3.5 4B
usa gli stessi [file del modello](VISION.md). Il percorso 5B rimane invariato.

## Istruzioni

Il [prompt base](mobile/vision/kasumi-it.txt) è attivo nella chat Qwen.
Apri **Prompt** per leggerlo, modificarlo o ripristinare il testo originale.
Con **Salva** le modifiche valgono dal messaggio successivo. Il testo
personalizzato rimane nelle preferenze locali dell’app anche dopo una nuova chat.
Il limite è di 1.800 caratteri. Ripristina il testo originale e salva per eliminare
la personalizzazione.

**Scena** aggiunge un [modulo narrativo](mobile/vision/scena-it.txt).
Le note facoltative possono specificare chi interpreta chi, i dettagli della situazione
e il registro desiderato. Sono scritte a mano e restano disponibili anche se i
primi messaggi escono dal contesto. Correggile se la situazione cambia.
Disattivare Scena esclude il modulo e le note dai nuovi prompt. La cronologia
rimane visibile al modello entro i limiti di contesto. **Nuova chat** elimina
cronologia e note dalla sessione, senza modificare il prompt base.
L’app non salva le note nelle preferenze.

## Contesto e limiti

Il motore mantiene le indicazioni per le foto e i suggerimenti lessicali già
esistenti per alcune parole italiane. L’insieme delle istruzioni ha un limite
di 768 token, controllato dal tokenizer alla generazione. Le note hanno un limite
di 420 caratteri. Il contesto complessivo rimane di 2.048 token. Un prompt più
lungo richiede più lavoro iniziale e lascia meno spazio ai messaggi precedenti.
Le [regole di riuso](STARTUP.md) verificano tutti gli identificativi dei token.
Cambiare istruzioni o note può comportare un nuovo calcolo della cronologia.

I pesi del modello sono invariati. Il prompt orienta le risposte e non garantisce
precisione, continuità di ogni scena o assenza di rifiuti. I confronti di velocità
e il controllo con le due immagini sintetiche mantengono le istruzioni di riferimento
per evitare di confondere i cambiamenti del prompt con quelli del motore.

## Verifiche della 0.36

APK SHA-256 `c09957e95aac585bb2f568689626eeef3ba9a872ab9b568434c82ee62b98c23d`.
Verificati il certificato della 0.35, l’allineamento, le risorse dei due
prompt e l’identità dei componenti 5B. Le prove automatiche verificano le modifiche,
i limiti di lunghezza, il ripristino, la separazione delle note, l’inserimento
delle istruzioni nel messaggio di sistema e la composizione con il prompt visivo.
Mancano verifiche dell’interfaccia Android e della visione sul telefono.

Le [domande](mobile/vision/jni/Vision.java) sono state passate al modello
Q4_K_M tramite il collegamento Java e C++ su Linux x86-64, con cinque thread,
prima con calcolo denso e poi con impulsi. Ogni modalità usa le proprie risposte
come cronologia. Il [rapporto](mobile/vision/results/profile/chat.tsv) contiene
modalità, indice della domanda da 0 a 8, risposta, token in ingresso e token
riutilizzati. Alla domanda 4 inizia la scena con nuove note e cronologia vuota.
Il test limita ogni risposta a 12 token per controllare istruzioni brevi.
Il limite dell’app resta 768 token per risposta.

La richiesta «Scrivi solo 5.» usa 233 token in ingresso invece dei 51 registrati
nella [0.35](STARTUP.md). La prima domanda con scena e note usa 440 token in
ingresso. Il cambio di istruzioni lessicali dell’ultimo test invalida il prefisso
precedente. I test sono funzionali e non misurano il guadagno di velocità.
Il suggerimento lessicale per il termine gergale dell’ultimo caso contiene già
la definizione. Questa risposta da sola non misura il lessico del modello.

Per ripetere la verifica, usa la build statica per CPU di
[SESSION.md](SESSION.md), imposta BUILD, Q35 e JAVA_HOME con percorsi assoluti
e avvia `bash mobile/vision/test-profile.sh` dalla cartella kasumi-shinkei.

## Risultati

Le risposte coincidono nei primi 8 casi su 9. In entrambe le modalità i casi
0–3, 6 e 7 rispettano sia il contenuto sia il formato. Nei casi 4 e 5 il modello
identifica correttamente il passaggio della chiave da Teo a Lea e risponde con
frasi intere anziché con il solo nome richiesto.

Nel caso 8 il denso include il termine clinico corretto, ma prosegue fino al limite
di prova. Con gli impulsi il modello ripete parte della richiesta e non dà la
definizione. Un solo caso non permette di attribuire l’errore a una particolare
ottimizzazione. Per verificare la comprensione si consiglia di partire in modalità
densa, che rimane predefinita. Il test non valuta il comportamento su tutte le
richieste controverse o la qualità di scene lunghe.
