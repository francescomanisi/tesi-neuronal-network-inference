# Ripresa AutoMIND v4.3 dopo diagnosi inh_spikes riuscita

Il job diagnostico 148569 ha completato riga_0833971 in 887,73 s (14 min 48 s), con gli stessi parametri e semi del caso fallito. Nessuna eccezione intercettata. La rete contiene 94 neuroni inibitori e ne registra 40: per questo caso il numero di neuroni non è insufficiente. Il test isolato cambia cache e concorrenza insieme; non dimostra quale fattore abbia causato il precedente errore e non garantisce tutti i circuiti futuri.

## Avvio

Caricare questo ZIP in `/scratch1/fmanisi/automind_sara_test`, senza cancellare la vecchia cartella del run né quella della diagnosi. Poi:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n ripresa_adattamento_v43_inh_fix1.zip
bash ripresa_adattamento_v43_inh_fix1/avvia_ripresa.sh
```

Il launcher invia un solo job `ft43_esteso`, ulow, 16 CPU, 64 GB, limite 72 ore; le simulazioni contemporanee sono al massimo 8. Le altre CPU restano disponibili per il training originale. Il limite di 72 ore non è una previsione della durata.

## Cosa riprende

Run scientifico originale: `/scratch1/fmanisi/automind_sara_test/adattamento_v43_esteso/20261022T085709Z_eh9y0040`.

Il piano rimane di 9.216 casi (1.024 da spike disponibili, fino a 8.192 nuovi). Nell'ultimo censimento erano misurati 7.863 casi, con 3 early stop legittimi e 1.350 casi ancora incompleti. Non erano ancora presenti il posterior adattato o le 80 simulazioni PPC. La diagnosi aggiunge un caso riuscito da riutilizzare: rimangono circa 1.349 casi del piano, salvo completamenti successivi.

1. Verifica integrità del pacchetto, 57 sorgenti originali, identità del run e SHA256 del piano. Rifiuta job correlati attivi e lock esistenti; non rimuove lock altrui.
2. Congela il codice di recupero; verifica 16 import reali paralleli ArviZ/SBI con cache private, poi esegue i controlli originali.
3. Verifica sul disco HPC tutti gli hash del caso diagnostico. Sposta il vecchio caso fallito in `recoveries/<ripresa>/quarantine/riga_0833971`, copia il caso riuscito e aggiorna soltanto i percorsi assoluti del suo `complete.json`. Se la sostituzione fallisce, ripristina il vecchio caso. Nessun raw viene cancellato.
4. Richiama il `driver_compare.main` originale. Un adattatore del solo scheduler limita i pool a 8 processi e avvolge i nuovi raw worker in interpreti separati. I comandi di training e PPC restano originali; i pool a 1/2 processi non vengono aumentati.
5. I casi completi e verificati vengono saltati. Per i nuovi casi le eventuali vecchie cache Cython vengono spostate in quarantena, non riutilizzate. Il runner AutoMIND è osservato con `sys.settrace` per salvare la catena completa di eventuali eccezioni, senza sostituire funzioni scientifiche.
6. Solo un ritorno tecnico vuoto, verificato dal parser originale e con identità fisica corretta e `early_stopped=False`, consente un secondo tentativo con gli stessi parametri/semi e un nuovo interprete/cache. Errori diversi e secondo fallimento fermano il job. Non si saltano circuiti falliti, non si trattano come assenza di burst e non si addestra su una coorte incompleta. Il timeout originale di 3.600 s vale complessivamente per il worker, compresi i tentativi.
7. Completata la coorte, la procedura originale ricrea i CSV, adatta il posterior v4.3, esegue il controllo ufficiale e le 80 simulazioni PPC, poi genera le quattro gallerie Top10 previste.

Questo esperimento condiziona sulle **quattro statistiche temporali** del contratto originale del run; l'altezza resta diagnostica. Non è il diverso esperimento CSV a cinque statistiche.

Equazioni, prior, opzioni MK1, 28 parametri, semi, durata, rilevatore v4.3, selezione, split, pesi e regole di inclusione non sono modificati. Non viene riformulato il dataset sulla base dell'esito reale.

## Output da scaricare

Il report finale conserva il nome originale:

`/scratch1/fmanisi/automind_sara_test/adattamento_v43_esteso/20261022T085709Z_eh9y0040/report_adattamento_v43_esteso.tar.gz`

La sezione `DIAGNOSTICA_RIPRESA_INH` contiene promozione, tentativi, traceback, controlli e stato finale. Le cache, i raw, i pesi e gli archivi annidati sono esclusi dal report leggero. Restano sull'HPC. I vecchi report e censimenti sono copiati nella directory `before` della ripresa.

Non cancellare le cartelle originali o della diagnosi prima del recupero. Se il job si ferma di nuovo, il report permette di distinguere un nuovo errore tecnico dall'esclusione scientifica legittima. Un fallimento durante la promozione non autorizza a cancellare i backup o forzare lock.

## Verifica locale

Test su promozione, rollback, integrità, idempotenza, scheduling, limiti dei tentativi, assenza di retry per altri errori, conservazione dei casi completi, cache, traceback e archivio. Controllo Python/Bash e manifest anche dopo estrazione ZIP. La simulazione Brian2 e il job remoto non vengono eseguiti dal computer locale.
