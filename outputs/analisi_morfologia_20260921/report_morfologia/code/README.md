# Diagnostica dei burst della Demo 2 — primo passaggio

Pacchetto per misurare altezza e profilo dei risultati gia salvati dal job 142465.
Non esegue inferenza, simulazioni, training o selezione di nuovi circuiti.
Nessun dato UTSA viene letto. Occorre l'ambiente AutoMIND gia presente sull'HPC.

## Ingresso

Cartella completa originale:
`/scratch1/fmanisi/automind_sara_test/benchmark_riferimento/demo2_20260918T152400Z_n6wWa2`

Il report leggero ricevuto localmente non contiene analysis.pickle o simulation_raw.pickle.
Il programma legge questi file gia conservati sull'HPC, un candidato alla volta.
Controlla l'hash del codice di analisi rispetto al benchmark e quello dei pickle di simulazione.
Ricontrolla tutti i file letti alla fine. Scrive soltanto in una nuova cartella
`/scratch1/fmanisi/automind_sara_test/controlli_morfologia/`.

## Protocollo deciso prima dei nuovi risultati

- Finestra comune per le statistiche: 5.1 <= t < 200 s.
- Ramo `saved`: rate e picchi originariamente salvati, senza modificarne il rilevatore.
- Ramo `harmonized`: ricalcolo dagli spike con la stessa funzione ufficiale,
  popolazione exc, bin 1 ms, smoothing gaussiano sigma 5 ms, orizzonte 0-200 s;
  rilevatore ufficiale con i parametri del benchmark e seed 20260921.
- La demo originale usa due percorsi diversi: il target viene prima binnato a
  0.2 ms e ricampionato, le simulazioni a 1 ms. Il ramo armonizzato ne verifica
  l'effetto; non sostituisce le feature usate dal posterior nel benchmark.
- Profilo individuale: da -1 a +3 s rispetto al picco, esclusi bordi e finestre
  contenenti un altro picco rilevato. Baseline: mediana da -1 a -0.5 s.
- Confronto del profilo grezzo e del profilo normalizzato per baseline e altezza.
  Nessuna deformazione dell'asse temporale. Mediana e quartili descrittivi.
- Salita 10-90% e discesa 90-10%: attraversamenti piu vicini al picco;
  su burst con sottopicchi non equivalgono a una costante di decadimento.
  Attraversamenti mancanti restano nulli; non sono sostituiti con zero.
- Altezza mediana su tutti i picchi della finestra; metriche di forma sulle sole
  epoche utilizzabili. I conteggi separati sono nel report.
- Gli arresti anticipati sono esclusi. Anche candidati completi senza burst sono
  riportati, con profili mancanti. Il flag original_eligible conserva l'esito
  originale: la nuova detection non modifica la precedente classifica.
- Nessuna soglia di successo, nuova graduatoria o inferenza statistica da pochi burst.

Il rate e diviso per il numero di serie. Per il riferimento le serie sono
elettrodi, per le simulazioni neuroni registrati: un'altezza diversa puo dipendere
anche dal modello di osservazione. I conteggi di serie e di serie non vuote sono
esportati per verificare questa distinzione. Il confronto non dimostra da solo
un errore del modello biologico e non convalida la detection degli spike/burst.

## Lancio (dopo il trasferimento)

Caricare `diagnostica_burst_v1.zip` in `/scratch1/fmanisi/automind_sara_test/`.
Se la cartella diagnostica_burst_v1 esiste gia, fermarsi e verificare il pacchetto.

```bash
cd /scratch1/fmanisi/automind_sara_test/
unzip diagnostica_burst_v1.zip
bash diagnostica_burst_v1/avvia_diagnostica.sh
```

Il launcher richiede 1 CPU, 8 GB e un limite di 30 minuti (non una stima di durata).
Copie del codice e impronte vengono archiviate nella cartella del nuovo job.
Se un file necessario manca, il controllo si interrompe senza ricreare simulazioni.

## Output

- REPORT.md, status.json e protocol.json.
- summary.csv, events.csv e metrics.json con conteggi, esclusioni e metriche.
- profiles/: profili numerici compressi, senza pickle.
- figures/: confronti PNG e PDF, riferimenti e candidati sulla stessa scala.
- input_sha256.json e cartella code/ per la provenienza.
- report_morfologia_da_condividere.tar.gz: archivio da trasferire a Codex.

## Verifica locale

I test unitari verificano misure su triangoli di altezza e durata note,
indipendenza della forma normalizzata dalla scala, esclusioni dei bordi e degli
eventi vicini, assenza di burst, attraversamenti mancanti, input malformati e
protezione della cartella originale. Non validano nuovi risultati HPC.
L'esecuzione completa su pickle reali e il rendering delle figure saranno
verificati sull'HPC e sul successivo report ricevuto.
