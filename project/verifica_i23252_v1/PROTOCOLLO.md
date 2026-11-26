# Verifica i23252, v4 e v4.1 congelate

Sorgente HPC: /scratch1/fmanisi/automind_sara_test/nuovi_dati_i23252.
Sei cartelle .dat scaricate il 14 ottobre 2026 (nomi baseline DIV15,16,17,18,20,21).
Non si deducono identita, indipendenza biologica o tecnologia dai soli nomi.

Obiettivo: confronto dei due rilevatori sugli stessi spike, senza modificare soglie
o configurazioni. Non vengono eseguiti training, posterior, simulazioni o spike sorting.

QC: durata/frequenza da meta.toml, numero file SPK rispetto ai canali, due colonne,
timestamp finiti e in durata, ordinamento, numero spike/canali attivi. Dati incoerenti
esclusi e riportati, senza alterare le sorgenti. Canali vuoti ammessi; nessuna soglia
di almeno 8 canali attivi usata per selezionare registrazioni piu facili. Servono almeno
120 s e uno spike. Duplicati interni e contenuti gia presenti negli inventari precedenti
sono esclusi; identificativi di contenuto derivati dagli hash SPK, non dai nomi biologici.

Finestre: 3 di 20 s per registrazione, estratte indipendentemente dalle rilevazioni,
almeno 40 s tra gli inizi e 20 s dai bordi della traccia; seed 20261014. Codici N01-N18
in ordine casuale. Rate spike/s/canale (bin 1 ms, gauss 5 ms), raster spike, occupancy
100 ms. Il raster mantiene canali nell'ordine SPK, non una mappa spaziale della MEA.

Annotare DA_ANNOTARE prima di aprire SIGILLATO. Separare burst di rete evidenti,
eventi incerti, attivita su un solo canale e bordi. Dichiarare pannelli gia osservati.
Non convertire l'incertezza in conteggi certi e non scartare finestre dopo aver visto
le prestazioni. Matching successivo con lo stesso protocollo precedente; nessuna
accuracy generale da un solo campione/annotatore. Le prove March restano esplorative
escluse dalla valutazione principale, come deciso e documentato dopo le annotazioni.

I dati di questa prova sono nuove registrazioni per questo workflow, non necessariamente
nuovi organoidi indipendenti. Nessun confronto farmacologico e autorizzato dai soli nomi.

Output: inventario e QC; hash SPK/meta prima e dopo lettura; figure cieche PNG/SVG;
risultati e tracce dei due rilevatori sigillati; scheda CSV; codice e log; archivio
report_i23252_v4_v41_da_condividere.tar.gz. I raw non sono inclusi. Un esito completo
richiede sei registrazioni elaborate senza errori e 18 finestre generate. Errori o
duplicati producono un rapporto parziale per diagnosi. Limite 6 ore, 16 GB, 2 CPU.
