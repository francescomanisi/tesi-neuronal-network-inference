# Correzione del job 145491, 16 ottobre 2026

Il precedente job ha completato45/61 viste: tutte44 simulate e Demo2.
Otto UTSA, sei i23252 e due null falliscono nel controllo del rate non negativo.
I17 test originali e i45 controlli numerici effettivamente eseguiti sono passati.

Il backend ufficiale MK1 smussa i conteggi e applica scipy.signal.decimate.
Un filtro con risposta di segno variabile puo produrre lobi negativi nel segnale
numerico filtrato, senza spike negativi. Nei rate i23252 gia salvati dal precedente
confronto ufficiale (non dal job fallito) i minimi vanno da circa-0.0035 a-0.0110,
con picchi60-113. Il nuovo job registra minimi e masse del segnale realmente usato.

La correzione permette valori con segno SOLO al confine esplicito del backend
filtrato per dati reali/null. Nessun clipping, nessuna modifica a spike, rate
ufficiale, formule, soglie, filtri o raggruppamento. Simulazioni e Demo2 mantengono
il controllo originario non negativo. NaN, infiniti e input vuoti restano errori.

Si riusano45 viste del run esatto, verificando hash dei risultati e del codice,
configurazione, ingressi per-task e controlli numerici precedenti. Si copiano in
una NUOVA directory; nessun input viene spostato o cancellato. Ricalcolo16 prove.
L'archivio risultante contiene l'intero confronto, con etichetta computed/reused.

Caricare ibrido_v42_automind_fix_v1.zip e avviare:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n ibrido_v42_automind_fix_v1.zip && bash ibrido_v42_automind_fix_v1/avvia.sh
```

Default cache: /scratch1/fmanisi/automind_sara_test/ibrido_v42_automind/20261015T155507Z_Myh2wp
Default run sorgente simulazioni: verifica_v42/20261015T133454Z_2Rde55.
Non cancellare queste directory prima del completamento. Se la cache non coincide
con l'archivio revisionato, il job si ferma esplicitamente.

Output: report_ibrido_v42_automind_fix.tar.gz, nella nuova directory stampata.
8CPU48GB, limite6h; durata massima non e una stima del tempo di esecuzione.
Il guadagno scientifico del metodo resta da verificare sui reali e sui null.
La README originale e conservata come descrizione della prova: per il comando
di questa correzione usare questo FIX.md.
