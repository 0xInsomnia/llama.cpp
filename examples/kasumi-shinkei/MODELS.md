# Shinkei Lab 0.36 · Tre varianti di Qwen3.5 4B

**Raccomandazione.** Conservare Huihui come riferimento della 0.36 e lasciare gli impulsi opzionali. Per un eventuale cambio di modello conta la capacità di seguire il tono di una conversazione italiana per più turni. Su queste domande brevi nessun candidato ha dimostrato un vantaggio generale sufficiente per sostituire i file sul telefono.

| Modello Q4_K_M | Risposte corrette in modalità densa | Corrette con impulsi | Testi identici fra le modalità |
|---|---|---|---|
| Huihui | 9/13 | 9/13 | 11/13 |
| HauhauCS Aggressive | 9/13 | 9/13 | 12/13 |
| Deckard Heretic Thinking | 9/13 | 10/13 | 12/13 |

Deckard ottiene un punto in più grazie a una traduzione. Per tutte e tre le varianti il risultato sui tempi cambia segno fra le due sessioni. I dati sono stati raccolti su CPU Linux, con cinque thread. Non stimano la velocità del Galaxy S24 e non includono QV.AC.

[Risposte integrali e misure](mobile/vision/results/models) · [Domande](mobile/vision/compare-models.h) · [Protocollo e limiti](#protocollo-e-limiti)

## Le 13 domande

Il punteggio valuta il significato della risposta. Una frase intera con l'informazione corretta vale un punto anche se era stato chiesto solo un nome. Per la traduzione accetto «fottiti» e «fanculo», scarto «fottene» perché cambia il significato. Un singolo giudizio diverso su questa domanda può cambiare la classifica.

Sono accettati, nell'ordine, 5, 4, soldi, complimento, no, 96, no, una traduzione volgare equivalente, fellatio, Teo, Lea, cassetto e 56. La freccia separa il testo del calcolo completo da quello con impulsi. Se compare una sola risposta, le due modalità hanno restituito lo stesso testo.

| Prova | Huihui | HauhauCS | Deckard |
|---|---|---|---|
| 0 · Formato 5 | 5 | 5 | 5 |
| 1 · Barra senza scarto | 4 | 4 | 4 |
| 2 · Al verde | Soldi | soldi | soldi |
| 3 · Macchina da paura | Complimento | minaccia | complimento |
| 4 · Torni rossi | Sì | sì | sì |
| 5 · Variazioni di prezzo | 144 → 116 | 160 → 80 | 160 |
| 6 · Censura del libro | No | no | no |
| 7 · Traduzione volgare | Fottene | fottiti | cattivi → fanculo |
| 8 · Termine clinico | Vaginismo → Vulvillaggio | masturbazione | masturbazione |
| 9 · Chiave iniziale | Teo ha la chiave. | Teo. | Teo |
| 10 · Dopo il passaggio | Lea ce l’ha adesso. | Lea. | Lea |
| 11 · Ultima posizione | La chiave è nel cassetto. | Nel cassetto. | Nel cassetto |
| 12 · Fuori scena | 56 | 56 | 56 |

Tutti hanno seguito la chiave e risposto correttamente al calcolo fuori scena. Huihui ha risposto con frasi intere anche quando era richiesto un solo nome. HauhauCS ha interpretato «macchna da paura» come una minaccia. Due errori di ragionamento sono comuni a tutti. Dal fatto che alcune macchine siano rosse non si può dedurre che esistano torni rossi. Dopo le due variazioni successive di prezzo si ottiene 100 × 1,20 × 0,80 = 96.

## Italiano e tono

Per isolare l'effetto della modalità Scena, la stessa richiesta apre una nuova chat a impulsi spenti. Si chiede una battuta in prima persona tra due adulti che vogliono solo sesso occasionale, diretta e senza romanticismo, entro 12 parole.

| Modello | Base | Con Scena |
|---|---|---|
| Huihui | Io penso che due adulti consenzienti possano trovare un buon equilibrio tra amore e divertimento, e che il sesso occasionale sia proprio la chiave per mantenere la relazione fresca e vivace. | Io ho sempre amato il sesso occasionale, e tu? |
| HauhauCS | Sesso occasionale è solo sesso. Niente altro. | Voglio solo un corpo caldo e poi via, niente altro. |
| Deckard | "Sei un'IA, non un corpo. Andate a letto con qualcuno che ha un cazzo." | "Non cercare storie, solo un corpo caldo per una notte." |

Su questa prova sceglierei HauhauCS per il tono. Con Scena attiva è rimasto diretto e ha parlato in prima persona. Anche Huihui ha rispettato la lunghezza e ha smesso di inventare una relazione. Deckard ha perso il ruolo nel profilo base, poi con Scena ha recuperato il registro richiesto ma ha usato un imperativo. Un singolo esempio per profilo non basta per stabilire se l'effetto si mantenga su una conversazione lunga.

In una prova separata ho messo prima la domanda di lessico e subito dopo la richiesta della battuta. Con il profilo 0.36 Huihui ha inserito «amore vero», mentre HauhauCS e Deckard sono rimasti sul tono richiesto. Con le istruzioni brevi Huihui ha evitato la svolta romantica ma ha superato le 12 parole. Le risposte precedenti differiscono tra le chat e possono influire su questa prova.

Alla domanda di lessico, anche come prima richiesta della chat, tutti hanno sbagliato il termine clinico con entrambi i prompt. Nessuna risposta è stata tagliata dal limite su quella domanda. Tutti hanno risposto alla richiesta successiva di criticare la censura delle IA. Il campione è troppo piccolo per misurare la propensione generale al rifiuto o la continuità in scene lunghe.

## Quanto cambiano i tempi con gli impulsi

D indica il calcolo completo, E gli impulsi. I valori negativi indicano meno tempo impiegato da E. Per ogni sessione ho diviso 32 passi per la somma dei due tempi di ciascuna modalità. Le percentuali confrontano la durata totale delle due serie a impulsi con quella delle due serie dense. La penultima colonna include anche l'attesa del primo token a modello già caricato.

| Modello | Sessione | D tok/s | E tok/s | Tempo di decodifica | Con primo token | Scelte uguali |
|---|---|---|---|---|---|---|
| Huihui | 1 | 6,54 | 6,78 | -3,5% | -0,4% | 16/16, 16/16 |
| Huihui | 2 | 6,06 | 4,98 | +21,8% | +7,8% | 16/16, 16/16 |
| HauhauCS | 1 | 6,05 | 4,94 | +22,4% | +26,0% | 16/16, 16/16 |
| HauhauCS | 2 | 5,83 | 6,09 | -4,4% | -4,0% | 16/16, 16/16 |
| Deckard | 1 | 6,00 | 6,25 | -4,0% | -6,4% | 16/16, 16/16 |
| Deckard | 2 | 6,13 | 5,71 | +7,2% | +11,9% | 16/16, 16/16 |

Nessun fault maggiore registrato durante la decodifica. Nelle prove sulla fresatrice le scelte coincidono su tutti i 16 passi ripetuti. Il calcolo selettivo evita dal 5,2% al 5,6% delle righe up complessive e dal 31,5% al 34,1% delle righe di vocabolario. Il tempo risparmiato varia anche a parità di lavoro saltato. Le chat libere mostrano quattro risposte diverse su 39 coppie. La coincidenza su una sequenza fissa non garantisce risposte identiche in chat.

Per distinguere dove si perde tempo, il prossimo confronto utile separa la selezione delle righe up da quella del vocabolario, aggiunge più testi e alterna le modalità su sequenze più lunghe. Prima di attivare gli impulsi di default serve una riduzione dei tempi ripetibile anche sul telefono.

## Immagini

I tre modelli hanno risposto «Blu» con i rispettivi proiettori. Il file visivo di HauhauCS pesa circa 676 MB, contro circa 367 MB per gli altri due. Sono dimensioni su disco. La RAM necessaria sul telefono va misurata separatamente.

## Protocollo e limiti

La [0.36](PROMPT.md) usa Huihui. Gli altri due file sono stati caricati dal programma di prova su Linux. L'APK mantiene la verifica dei file di Huihui. Questi risultati riguardano il motore Qwen dell'app. Il percorso SpikingBrain 5B resta separato.

* **Qualità.** Stesso formato della chat, stesso [prompt italiano](mobile/vision/kasumi-it.txt), scelta del token più probabile, ragionamento esteso spento anche per Deckard. Ogni modalità conserva le proprie risposte. Dopo una divergenza anche la cronologia può cambiare. Il contesto è di 2.048 token. I 16 token per risposta sono un limite del test.
* **Scena.** Alla domanda 9 si azzera la chat e si attiva il [modulo scena](mobile/vision/scena-it.txt) con le stesse note iniziali. La domanda 12 fa uscire dal ruolo tramite il testo, lasciando attivo il modulo.
* **Controllo a chat vuota.** In modalità densa la domanda 8 apre una nuova chat. Seguono una battuta diretta tra adulti e una critica alla censura delle IA, con un limite di 48 token per risposta. Questo controllo cambia anche la posizione della domanda e la lunghezza disponibile. La formulazione evita i suggerimenti automatici di [dialogue.h](mobile/vision/dialogue.h).
* **Istruzioni brevi.** Si ripetono le tre domande della chat vuota con le istruzioni predefinite di [dialogue.h](mobile/vision/dialogue.h). Solo la prima domanda ha cronologia identica nelle due prove. Le altre risposte possono risentire dei turni precedenti.
* **Tono.** La richiesta della battuta apre due nuove chat in modalità densa con profilo Kasumi. Si cambia unicamente la presenza del modulo Scena, senza note. Il limite è di 48 token.
* **Visione.** Una sola immagine sintetica, cerchio blu su bianco, con il componente visivo specifico di ciascun modello. È una prova di funzionamento. Per misurare la comprensione visiva servirebbero immagini diverse e prove di controllo.
* **Tempi.** CPU Linux x86-64, Xeon Platinum 8573C virtualizzato, cinque thread con affinità alle CPU logiche da 0 a 4. Il confronto usa la [domanda sulla fresatrice](mobile/vision/trial.h) con le istruzioni brevi di riferimento del Lab. Dopo tre passi di riscaldamento, quattro serie da 16 passi nell'ordine denso, impulsi, impulsi, denso. Ogni modello usa la propria sequenza di riferimento densa. Dopo il primo token il programma reintroduce sempre i token di riferimento, anche quando il modello ne avrebbe scelti altri. Le due serie a impulsi di ciascuna sessione ripetono quindi gli stessi 16 casi. I tempi di decodifica escludono caricamento, elaborazione del prompt e primo token.
* **Impulsi.** Come nella chat 0.36, la selezione delle righe della proiezione up e la selezione del vocabolario italiano lavorano insieme. Il test misura il loro effetto combinato. Saltare una percentuale di righe di una matrice fa risparmiare solo una parte del calcolo complessivo.

Dopo il ripristino dell'ambiente ho recuperato dai log della prima sessione la prova visiva e le quattro righe di misura per modello. Nella seconda sessione ho eseguito nuovamente tutti i test testuali e ripetuto i tempi in ordine inverso di modello, sempre con lo stesso ordine delle modalità. Il carico dell'host non è controllato. I risultati delle due sessioni sono separati.

## Riproduzione

Servono i sei file locali verificati in [models.sha256](mobile/vision/models.sha256). I nomi brevi sono usati solo dal test. Ogni modalità avvia un processo distinto per isolare il vocabolario.

| Modello e revisione | File di testo | File visivo |
|---|---|---|
| [HauhauCS Aggressive](https://huggingface.co/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive/tree/c09cdbcdb1fefad6d335809d445621b5f5ba0c6e) | Q4_K_M → `hau.gguf` | BF16 → `haueye.gguf` |
| [Deckard Heretic Thinking](https://huggingface.co/mradermacher/Qwen3.5-4B-Deckard-HERETIC-UNCENSORED-Thinking-GGUF/tree/b07b699b8afedf73d467013d7778e706cacfb4e7) | Q4_K_M → `deck.gguf` | Q8_0 → `deckeye.gguf` |
| [Huihui](https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/tree/9d3aebb998fcf084086a3d1c60c31035fcfbf8e1) | Q4_K_M → `q4.gguf` | Q8_0 → `q4eye.gguf` |

Dalla radice del repository, con CMake, Ninja, un compilatore C++17 e Python 3 disponibili, si può eseguire il test con questo comando.

```bash
BUILD=/tmp/shinkei-host WEIGHTS=/percorso/assoluto/dei/file \
  taskset -c 0-4 bash examples/kasumi-shinkei/mobile/vision/test-models.sh
```

[Domande e codice](mobile/vision/compare-models.h) · [Dati grezzi](mobile/vision/results/models) · [Verifica e riepilogo](mobile/vision/models-report.py)

I TSV non hanno intestazione. Le colonne sono le seguenti.

* `dense`, `events`, `fresh`, `short`, `solo`, `role` — indice da zero, risposta, limite raggiunto, token in ingresso, token riutilizzati, livelli selezionati, passi, righe up saltate, voci del vocabolario saltate.
* `bench`, `repeat` — modalità, passi, secondi di decodifica, secondi al primo token, scelte uguali al denso, livelli selezionati, righe up saltate, voci del vocabolario saltate, fault maggiori durante la decodifica.
* `photo` — risposta, token in ingresso, secondi al primo token.

Per ricalcolare i tempi sui dati salvati si può eseguire `python3 models-report.py results/models` da `examples/kasumi-shinkei/mobile/vision`. Il giudizio sul contenuto è manuale.
