# Ripresa del job AutoMIND v4.3 esteso: cache ArviZ

L'errore nello screenshot e una contesa all'import di ArviZ sul temporaneo
comune daily_warning.tmp. Si verifica prima della simulazione. Il controllo
dell'avviso e giornaliero: un job puo funzionare a lungo prima che si manifesti.
Sorgente ufficiale del meccanismo: https://github.com/arviz-devs/arviz/blob/v0.23.4/arviz/__init__.py#L14-L55

## Avvio

Caricare ripresa_adattamento_v43_arviz_v1.zip in /scratch1/fmanisi/automind_sara_test:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n ripresa_adattamento_v43_arviz_v1.zip
bash ripresa_adattamento_v43_arviz_v1/avvia_ripresa.sh
```

Viene inviato UN job ulow16CPU64GB, limite72h. Il limite non e una stima.
La cartella scientifica rimane ESATTAMENTE quella del job148049:
/scratch1/fmanisi/automind_sara_test/adattamento_v43_esteso/20261022T085709Z_eh9y0040.
Una piccola cartella separata conserva solo avvio, cache e log della ripresa.
La procedura non si collega all'HPC da sola: il comando viene eseguito dall'utente.

Prima dell'invio si verificano manifest originale, run_identity, piano9216casi,
assenza di lock/job duplicati e che gli errori esportati dal pool siano quelli
ArviZ. Nessun lock viene rimosso. Se compare un altro guasto, il launcher si ferma.

## Correzione

La variabile XDG_CACHE_HOME viene impostata separatamente per ogni interprete
tramite un sitecustomize di solo avvio, attivo esclusivamente in questo job.
HOME non cambia. Non si modifica ArviZ/site-packages e non si ignorano errori
scientifici. Codice originale, prior, detector, semi e piano restano invariati.
Il pacchetto non contiene una nuova copia del codice scientifico.

Sul nodo si eseguono16importazioni REALI contemporanee di arviz e sbi.inference,
verificando16cache diverse, percorso corretto e HOME invariato. Solo se passano
viene eseguito il lancio_confronto.slurm originale del run.

La procedura originale verifica gli hash e riutilizza i casi completati. Deve
completare i casi mancanti prima di addestrare; poi esegue le80PPC e leTop10.
Nel report precedente7866casi erano conclusi e1350mancanti. Eventuali raw completi
di processi interrotti possono essere riusati dalla logica originale. Il tempo
residuo dipende dai circuiti, dal nodo e dai controlli di integrita: non e garantito.

## Risultati e limiti della verifica

Il launcher stampa jobID, directory log e percorso del solito
report_adattamento_v43_esteso.tar.gz. Scaricare quel report alla fine.
La diagnostica della ripresa e i pool_results.json vengono aggiunti al report.
Stato e report precedenti sono conservati nella directory esterna della ripresa.
Un fallimento resta dichiarato come tale; non si addestra su coorti incomplete.

Test locali: riproduzione controllata della race con16processi, verifica16/16
con cache private, propagazione ai figli, HOME e dati invariati, rifiuto di
identita/guasti diversi, gate che impedisce il driver su errore, launcher mock
senza scheduler e archivio senza backup annidati. Nessuna simulazione/training.
Gli import autentici nell'ambiente HPC sono un gate del job, non un test locale
eseguito qui. Non viene installata o aggiornata alcuna dipendenza.
