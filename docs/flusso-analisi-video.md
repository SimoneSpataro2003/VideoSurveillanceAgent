# Flusso di analisi video

Questa guida descrive il percorso dei dati nella pipeline utilizzata dalla CLI.
Gli esempi concreti riguardano Burglary2 e lo scenario Guns con Guns4.

```text
Video
  -> YOLO-World / YOLO-Pose / ByteTrack
  -> metodi Python per geometria e postura
  -> fatti del frame
  -> DP-SR + rules.lp
  -> anomalie, sospetti e motivi
  -> fine scansione e raccolta dei risultati
  -> LIME sulle anomalie confermate
  -> video annotato
```

## 1. Avvio e configurazione

Da `agent.py`, la funzione `main()` in [agent/runtime/cli.py](../agent/runtime/cli.py)
risolve il percorso del video, delle regole e della configurazione della
percezione. Nel menu si possono scegliere scenario e video; ad esempio:

```bash
uv run python agent.py --scenario docs/examples/burglary --video-path docs/examples/burglary/Burglary2.mp4
```

Per Burglary vengono utilizzati
[rules.lp](examples/burglary/rules.lp) e
[perception.json](examples/burglary/perception.json). Il secondo file contiene,
tra l'altro, classi degli strumenti sospetti, posture sospette e soglie
temporali. [vocabulary.py](../agent/vision/vocabulary.py) legge la
configurazione e prepara le classi richieste a YOLO-World.

La CLI crea il percettore `ExperimentalPerception`, il ragionatore
`DpSrReasoner` e l'`Agent`. Avvia DP-SR in un processo Java e inizializza i
modelli YOLO. L'analisi usa tutti i frame, senza saltarne.

## 2. Lettura, rilevazioni e identità

Il ciclo `Agent.run()` in [application.py](../agent/runtime/application.py)
richiama `next_frame()` in [experimental.py](../agent/vision/experimental.py).
OpenCV legge un frame del video e lo passa a:

- **YOLO-World**, che restituisce classi, confidenze e bounding box;
- **YOLO-Pose**, che restituisce box e keypoint del corpo.

YOLO-World usa in Burglary e Robbery le stesse classi di copertura del volto e
una soglia di confidenza superiore a 0,20, configurabile con
`face_covering_min_confidence_percent`. In Robbery il candidato rimane
immediato: non si applica la soglia temporale di Burglary. Le altre classi e
YOLO-Pose mantengono la soglia 0,25, salvo una soglia dedicata alle armi
configurata per lo scenario. In Robbery questa è il 2%: rilevazioni così
incerte possono aumentare i falsi positivi. ByteTrack associa le
rilevazioni di persone tra frame. Il progetto assegna alle persone ID numerici
progressivi; oggetti e pose hanno ID distinti, come `object_1` e `pose_1`.
Un ID persona può cambiare se il tracciamento viene perso; una rilevazione non
ancora associata a una traccia confermata può ricevere un ID temporaneo.
Gli ID degli altri oggetti e delle pose non rappresentano identità persistenti.

## 3. Scelta della zona della porta

In Burglary, `ExperimentalPerception._select_areas()` sceglie per ogni frame:

1. le porte rilevate da YOLO-World, se presenti;
2. altrimenti un'area manuale, se configurata;
3. altrimenti il risultato Gemini già ottenuto oppure, se disponibile,
   una richiesta Gemini per localizzare la porta nel video.

Per Burglary2 la CLI può caricare automaticamente
[Burglary2.areas.json](examples/burglary/Burglary2.areas.json), che contiene
un poligono in coordinate pixel. Nell'esecuzione di esempio sotto, YOLO non
aveva rilevato la porta ed è stata usata quest'area: Gemini non è intervenuto.

Il fallback, implementato in [door.py](../agent/vision/door.py), è disponibile
solo per lo scenario Burglary del progetto, se non è stata fornita un'area
manuale e la chiave è configurata. Il video intero viene inviato a Gemini per
localizzare la porta; il risultato viene riutilizzato quando YOLO non la rileva.
Gemini **non classifica le anomalie**. Se non è possibile ottenere un'area
valida, l'errore viene segnalato.

## 4. Da coordinate a fatti atomici

`_detection_facts()` in [experimental.py](../agent/vision/experimental.py)
usa [geometry.py](../agent/vision/geometry.py) per calcolare, per esempio,
se la box di una persona interseca il poligono dell'ingresso. Produce fatti
come:

```prolog
area(door,entrance_zone)
person_bbox(2,832,427,1527,1439)
person_at_entrance(2,door)
```

`_pose_facts()` associa le pose alle persone e usa
[pose.py](../agent/vision/pose.py) per stimare `upright`, `leaning_forward`,
`lying`, `crouched` oppure `unknown`. Una postura è `unknown` anche quando i
keypoint necessari non sono sufficientemente affidabili. La stima usa
euristiche sul singolo frame; può inoltre associare più pose a una persona
quando le box si sovrappongono.

Per il calcio, il codice controlla la disposizione di anca, ginocchio e
caviglia e la posizione della caviglia rispetto alla box della porta. Produce,
se la posa è compatibile, `kicking_at_door(P)`: non dimostra movimento o
contatto.

Le coordinate delle box e dei keypoint sono interi: `coordinate_scale(2)`
indica che sono state moltiplicate per 2, quindi si dividono per 2 per ottenere
i pixel. Il centro in `object`, invece, è espresso in pixel. Le regole di
compatibilità Burglary possono anche ricavare alcune relazioni dalle box usando
il rettangolo che racchiude l'area: per un poligono non rettangolare il
risultato può differire dall'intersezione calcolata in Python.

## 5. Invio dei fatti e ragionamento

Il percettore restituisce un `PerceptionFrame`, definito in
[types.py](../agent/model/types.py), con numero del frame e fatti.
L'agente lo passa a `DpSrReasoner.reason()` in
[reasoner.py](../agent/reasoning/reasoner.py). Il modulo
[serialization.py](../agent/reasoning/serialization.py) lo trasforma in una
riga testuale; il ragionatore la invia tramite socket locale al processo DP-SR,
che applica [rules.lp](examples/burglary/rules.lp).

In Burglary le regole combinano i fatti. Per esempio, una persona all'ingresso
con una postura della classe sospetta produce:

```prolog
person_at_entrance(2,door)
has_posture(2,leaning_forward)
% insieme a suspicious_posture_class(leaning_forward)
% DP-SR deriva:
suspicious_posture_at_door(2)
```

Le regole mantengono l'inizio e l'ultima osservazione della sequenza per ID.
La sequenza inizia con una postura sospetta concreta oppure `unknown`
all'ingresso. Entrambe continuano la sequenza e azzerano l'eventuale
interruzione in corso. Anche la mancanza di un fatto di postura all'ingresso
è trattata dalle regole come postura sconosciuta.

Con la configurazione corrente, al 300° frame trascorso, contando anche il
primo, una postura sospetta oppure `unknown` all'ingresso produce
`prolonged_posture_at_door`, quindi `thief` e `anomaly`. La ragione
`suspicious_posture_at_door` non viene aggiunta anche quando la postura sospetta
è l'evidenza che ha superato la soglia. Se la postura è `unknown`, la ragione
specifica `unknown_posture_at_door` può accompagnare quella concreta.
`unknown_posture` può essere segnalata come candidata mentre la sequenza è in
verifica e restare nell'output anche se in seguito la condizione diventa
concreta. Gli eventi sono segnalati quando DP-SR li restituisce: una conferma
retroattiva può quindi riferirsi a un frame precedente a segnalazioni già
stampate.

Posture concrete non sospette, mancata rilevazione della persona e uscita
dall'ingresso costituiscono interruzioni: meno di 30 frame consecutivi sono
tollerati e contano nel tempo trascorso, mentre 30 azzerano la sequenza.
Un cambiamento di ID interrompe le osservazioni dell'ID precedente. Questi
30 frame sono distinti da quelli utilizzati per raggruppare gli eventi in
output. Se il percettore associa posture diverse alla stessa persona nello
stesso frame, basta una postura sospetta o ignota per continuare la sequenza.

Un calcio compatibile o una persona con uno strumento sospetto alla porta
possono invece produrre `thief` senza attendere la soglia temporale.

Anche una persona con volto coperto all'ingresso può produrre `thief` dopo
300 frame trascorsi. Il conteggio è separato per ID persona e indipendente da
quello della postura; usa le impostazioni proprie `prolonged_face_covering_frames`
e `face_covering_gap_frames`. Se non specificate, ereditano i corrispondenti
valori della postura per compatibilità con configurazioni precedenti.
Interruzioni inferiori a 30 frame, per esempio quando
la copertura non è rilevata o la persona lascia l'ingresso, sono tollerate e
contano nel tempo trascorso; a 30 la sequenza si azzera. Per far scattare
l'anomalia, la copertura associata e la persona all'ingresso devono essere
nuovamente rilevate nel frame che raggiunge la soglia.

Per associare una maschera alla persona, [geometry.py](../agent/vision/geometry.py)
confronta il centro della box della copertura con una regione stimata della
testa e sceglie la persona compatibile più vicina. La relazione
`person_face_covering(PersonID, Class)` passa a DP-SR; l'ID della maschera,
che può cambiare a ogni frame, non è usato per il conteggio. L'associazione è
un'euristica e non dimostra che la persona indossi realmente la copertura.
In Burglary anche `hood` è trattato come possibile copertura, ma un cappuccio
non dimostra da solo che il volto sia nascosto o che la persona stia scassinando.
L'anomalia riporta il motivo `prolonged_face_covering_at_door`.

`unknown_posture` resta una segnalazione sospetta solo se la sequenza non supera
la soglia dei 300 frame. La copertura del volto non genera un'anomalia
potenziale separata: identifica concretamente `thief` solo dopo almeno 300
frame associati alla stessa persona alla porta. In quel caso l'intervallo
dell'anomalia e l'analisi LIME partono dal primo frame sospetto della sequenza,
non dal frame in cui si raggiunge la soglia.
Le regole producono fatti `anomaly_reason` e `candidate_reason` per spiegare
simbolicamente gli eventi.

Quando una persona viene identificata come `thief`, le regole ricordano il
suo ID fino alla fine del video. Nei frame successivi in cui lo stesso ID è
rilevato, DP-SR continua a produrre `anomaly`, anche se la persona non è più
all'ingresso o non presenta nuove evidenze. In assenza di evidenze attuali, il
motivo è `previously_identified_thief`: la conferma deriva dal riconoscimento
precedente, non da una nuova azione osservata.

Se la persona non viene rilevata, in quei frame non c'è una box da colorare;
se ricompare con lo stesso ID, l'anomalia riprende. Un nuovo ID non eredita lo
stato. Un errore del tracker nell'assegnazione dell'ID può comunque attribuire
l'etichetta alla persona sbagliata. Anche Robbery mantiene l'ID del ladro fino
alla fine del video e lo segnala di nuovo quando viene rilevato, con il motivo
`previously_identified_thief` in assenza di nuove evidenze.

### Esempio: Burglary2

In una precedente esecuzione, prima delle modifiche alla gestione di `unknown`
e con l'area manuale, al frame 56 DP-SR ha
registrato l'inizio di una postura sospetta per l'ID 2. Al frame 355:

```text
355 - 56 + 1 = 300 frame
```

DP-SR ha prodotto `anomaly(2,thief,355)` con i motivi
`prolonged_posture_at_door` e `suspicious_posture_at_door`. Nel frame 56 il
log conteneva anche `has_posture(2,upright)`: l'associazione pose-persone può
essere ambigua e la regola considera sufficiente la presenza di una postura
sospetta. Questi numeri descrivono quella specifica esecuzione, non sono
garantiti per ogni configurazione o esecuzione.

### Esempio: Guns4

Per analizzare il video con la configurazione Guns:

```bash
uv run python agent.py --scenario docs/examples/guns --video-path docs/examples/guns/Guns4.mp4
```

La CLI carica [perception.json](examples/guns/perception.json) e
[rules.lp](examples/guns/rules.lp) di Guns. Le classi nell'elenco `firearms`
sono richieste a YOLO-World e diventano fatti `firearm_class`: non serve
duplicarle nelle regole. La soglia configurata per le armi è il 10%.
Guns non richiede una porta e non usa Gemini per classificare le anomalie.

Per ogni arma rilevata, la percezione verifica che la sua box intersechi quella
di **una sola persona**, anche solo parzialmente, e che la posa sia associabile
in modo univoco. Con keypoint affidabili, confronta il vettore spalla-polso con
il vettore tra i centri di spalle e anche: l'angolo deve essere tra **60° e
120°**, estremi inclusi. Il polso deve essere vicino alla box dell'arma, entro
il 25% della lunghezza del busto.

Se un solo polso è vicino, viene valutato il suo braccio; se entrambi sono
vicini, basta che entrambi i bracci siano perpendicolari. Quando l'associazione
è incerta, YOLO-Pose viene riprovato a una diversa risoluzione, mantenendo le
stesse verifiche. La stima è in 2D: vicinanza e postura non dimostrano che
l'arma sia impugnata o che sia stato sparato un colpo.

In una prova su frame campionati di Guns4 a 30 FPS, al frame 150 (5,0 s)
sono stati prodotti, tra gli altri, questi fatti:

```prolog
object(object_3,submachine_gun,675,188)
firearm_class(submachine_gun)
threat_object(object_3)
firearm_arm_unresolved(object_3)
```

DP-SR ha restituito la sospetta `possible_firearm_use`, con motivo
`firearm_arm_unresolved`: la sola rilevazione dell'arma non bastava a
confermare la posizione del braccio. Al frame 270 (9,0 s), nella stessa prova,
la percezione ha prodotto:

```prolog
object(object_6,firearm,712,164)
firearm_class(firearm)
threat_object(object_6)
firearm_held_perpendicular(object_6,1,right)
```

DP-SR ha quindi confermato `aiming` per `object_6`, con motivo
`firearm_held_perpendicular_to_torso`. Basta **un frame**: non è prevista una
soglia temporale come in Burglary. Se entrambi i bracci soddisfano la
condizione, il fatto è `firearm_both_arms_perpendicular` e il motivo è
`both_arms_perpendicular_to_torso`. Se invece il braccio associato è
identificato ma non è perpendicolare, non si produce né `aiming` né
`possible_firearm_use` per quell'arma.

Questi risultati e ID derivano da una prova su frame non consecutivi, non da
una scansione completa: gli ID degli oggetti sono locali al frame e possono
cambiare in un'altra esecuzione. Rilevazioni, associazioni e classificazione
del tipo di arma restano approssimative. Come negli altri scenari, solo gli
eventi confermati producono LIME, sul primo frame dell'intervallo aggregato;
l'immagine spiega la rilevazione YOLO dell'arma, non la posa o la regola.

## 6. Risposte, intervalli e fine della scansione

DP-SR scrive le risposte JSON sul proprio output.
[predicates.py](../agent/model/predicates.py) le converte in oggetti
`ReasoningResult`, anomalie, candidati e motivi. In
[application.py](../agent/runtime/application.py), l'agente riordina i
risultati ricevuti e raggruppa gli eventi per categoria e tipo: un intervallo
può quindi comprendere più persone e motivi.

Un intervallo si chiude dopo 30 frame senza nuove rilevazioni di quel tipo,
oppure alla fine del video: per tutti gli scenari, l'agente stampa una sola
volta l'intervallo definitivo con tutti i motivi. La segnalazione non è quindi
immediata. Per un'anomalia confermata accoda
il riferimento all'evento, senza eseguire LIME in quel momento. Le anomalie
sospette sono segnalate ma non vengono accodate.

Terminata la lettura, `drain()` in
[reasoner.py](../agent/reasoning/reasoner.py) raccoglie i risultati DP-SR
ancora in attesa. L'agente chiude anche gli intervalli rimasti aperti. Se
mancano risultati obbligatori, viene segnalato un errore anziché generare
spiegazioni su risultati incompleti.

## 7. Spiegazioni LIME dopo la scansione

Solo dopo la scansione e la raccolta dei risultati, l'agente elabora in ordine
gli eventi confermati accodati. Per ciascuno, `explain_event()` in
[experimental.py](../agent/vision/experimental.py) cerca la rilevazione
associata all'ID dell'evento nel suo primo frame. Il modulo
[video.py](../agent/vision/video.py) rilegge quel frame dal video originale:
non viene salvata una copia separata dell'immagine.

[explain.py](../agent/vision/explain.py) divide il frame in superpixel con
SLIC e usa LIME per generare 200 immagini perturbate, analizzate nuovamente
da YOLO-World. Per ogni immagine usa la massima confidenza della stessa classe
con IoU almeno 0,5 rispetto alla box originale, oppure zero se non c'è
corrispondenza.

Il PNG mostra fino a 10 superpixel influenti: verde a favore della confidenza,
rosso contro e rettangolo bianco per la box originale. Se non si trova una
rilevazione corrispondente, l'agente lo segnala; gli errori di elaborazione o
scrittura non vengono nascosti.

LIME spiega **la confidenza della rilevazione YOLO**, non YOLO-Pose, la postura,
la regola DP-SR o la causa dell'anomalia. Un intervallo aggregato può contenere
più persone e motivi, mentre l'immagine spiega soltanto la rilevazione scelta
nel primo frame dell'intervallo.

Questa fase non interrompe più la scansione, ma rimane computazionalmente
costosa e può allungare il tempo totale dopo l'ultimo frame.

## 8. Output

Infine `write_debug_video()` in
[experimental.py](../agent/vision/experimental.py) ricompone il video con
pose, box, aree e segnalazioni:

- le box delle coperture mostrano `persona=<ID>` quando associate a una
  persona, oppure `persona=non_associata`; l'ID interno della rilevazione
  resta distinto e può cambiare a ogni frame;
- la box della copertura associata diventa rossa quando la persona è
  identificata come ladro, qualunque sia il motivo dell'anomalia;
- `outputs/video/<nome>_yolo.mp4`: video annotato;
- `outputs/lime/`: PNG delle anomalie confermate;
- `outputs/agent.log`: fatti, risposte DP-SR, eventi e percorsi degli output.

Non vengono generati JSON LIME né frame separati in `outputs/frames`. Il
percorso degli output può essere cambiato con `--output-dir`; i file precedenti
non vengono automaticamente eliminati.
