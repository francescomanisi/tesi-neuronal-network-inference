# AutoMIND originale sul segnale Sara-CGP

Questa prova usa rilevatore, statistiche, posterior e simulatore originali. Non e una nuova versione del rilevatore: nessuna funzione AutoMIND o soglia viene modificata.

Stesso bersaglio del job146276: UTSA06/Sara-CGP, 800.4-1000.5 secondi. Il nome CGP e ricavato dai file, non dimostra un effetto farmacologico.

## Catena nuova

1. Legge gli stessi61fileSPK/meta verificati conSHA256 e controlla che i60array di spike nella finestra coincidano esattamente con la prova precedente.
2. Adatta solo il formato: campioni SpiQ -> funzione originale convert_spike_array_to_dict, etichetta exc_spikes per canali come in Demo2, t_end200.1s. Non afferma che tutti i canali contengano neuroni eccitatori.
3. Chiama compute_spike_burst_features installato con il dizionario MK1 originale verificato. Non usa default_configs o compute_summary_features. La soglia80% qui riguarda la prominenza; anche gate assoluto10, smoothing e altre opzioni restano originali.
4. Le quattro statistiche restituite dagli autori entrano nel vero posterior5065886 e nel suo scaler salvato. RicettaDemo2:20rappresentanti ad alta densita da4000proposte; primi4ranghi,2semi ciascuno, identici ai semi del job precedente. Nessun training o sostituzione del checkpoint.
5. Simula direttamente con runners.run_simulator e analizza i raw con la funzione originale. Nessuna vistaMEA60 o misura v4.x nel nuovo percorso.

Se il rilevatore originale non produce abbastanza kernel/statistiche valide, o il vettore cade fuori dal dominio della trasformazione salvata, il job salva target_not_conditionable e NON avvia inferenza/simulazioni. Non riduce soglie e non ripiega sulla v4.2. Un guasto tecnico ha invece stato failed_or_partial e codice diverso da zero. Tutti gli8slot rimangono nel censimento.

## Confronto e immagini

Il job legge e verifica i risultati gia esistenti del run146276:

`/scratch1/fmanisi/automind_sara_test/prova_posterior_ufficiale_v42/20261017T155814Z_mfn_h849`

Non cancellare quel run: il launcher si ferma se mancano o sono cambiati i14file di riferimento. Nessun vecchio risultato viene modificato.

Il report confronta i due vettori sperimentali e tutte le8simulazioni, usando in entrambi i bracci le misure native originali. I circuiti sono affiancati per rango del campionamento: NON hanno necessariamente gli stessi28parametri. Non si puo attribuire ogni differenza al solo conteggio dei burst; il condizionamento comprende l'intera procedura di misura.

Per ciascun caso: 20secondi ingranditi e primo evento con finestra completa da -1 a +1.5s rispetto alla propria ancora. Questa finestra fissa non garantisce di contenere tutta la durata di un eventuale burst molto lungo. Reale sopra, nuovo simulato al centro, simulato del precedente ingresso v4.2 sotto. Ampiezze su scale proprie non calibrate; nessun timewarp. Tutti gli esiti restano visibili, compresi stop precoci e assenza di burst. Non si scelgono i circuiti in base all'accordo finale. I20rappresentanti non sono campioni imparziali per stimare correlazioni o intervalli di credibilita.

## Avvio

Caricare prova_automind_originale_sara_v1.zip in /scratch1/fmanisi/automind_sara_test e incollare:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n prova_automind_originale_sara_v1.zip -d prova_automind_originale_sara_v1 && bash prova_automind_originale_sara_v1/avvia_prova.sh
```

Un job orig_sara, partizioneulow,3CPU,24GB, limite4ore. Nessuna inferenza sul login node o installazione. Snapshot nuovo sotto prova_automind_originale_sara. Non avvia duplicati se un orig_sara e gia attivo/in coda.

Stima20-60minuti piu coda, variabile; la prova precedente ha richiesto14minuti. Se il target non e condizionabile termina prima. Limite30minperinferenza,1orapersimulazione,3worker; softdeadline3h25perriservare tempo al report. Il limite4ore non e una stima.

Il launcher stampa il percorso esatto del report da scaricare:

`.../prova_automind_originale_sara/<run>/report_automind_originale_sara.tar.gz`

Contiene HTML/CSV/figure, tracce native nuove e precedenti, opzioni effettive, input e metadati del posterior, log e verifiche. I rawpickle rimangonoHPC. Checkpoint/librerie/input vengono verificati anche dopo il lavoro. Gli hash di rete prima/dopo inferenza devono coincidere.

## Verifica locale e limiti

Test locali con doppi delle API scientifiche per conversione, chiamata diretta, assenza di fallback, propagazione esatta delle feature, helperDemo2/scaler, identita fisica28campi/Quantity/semi, gestione degli errori e report. Non certificano l'esecuzione scientifica diTorch/Brian2/SciPy, verificata sul nodo con sorgenti e checkpoint pinnati. Nessuna percentuale di rilevazione corretta e dedotta dalla sola esecuzione del codice.

Il file riusato official_control.py contiene anche un vecchio helper factor1, coperto da test separati: il nuovo job non lo chiama per campionare. Usa classic_inference.classic_sample e l'helper installato della Demo2 con factor200, verificato nei test dedicati.
