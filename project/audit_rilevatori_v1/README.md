# Audit mirato dei limiti dei rilevatori

Obiettivo: verificare con annotazioni senza marcatori se AutoMIND e v4.2 omettono
o aggiungono eventi in specifici regimi, e documentare la scelta sul nostro dataset.
Non e un tentativo di dimostrare in anticipo che il nostro metodo abbia ragione.

Il simulatore rimane AutoMIND. L'eventuale riaddestramento riguarderebbe il posterior,
usando le simulazioni rianalizzate con v4.2. Nessun training viene avviato qui.
Un rilevatore imperfetto puo definire statistiche utili, ma la stessa procedura va
usata su simulazioni e reali, e il posterior va verificato con simulazioni PPC.
Le omissioni rispetto a una definizione umana non rendono automaticamente invalido
tutto il training ufficiale: sono da interpretare rispetto all'obiettivo di misura.

## Tredici casi, in ordine mascherato

- Sei simulazioni native, dai task B033,B197,B293,B048,B091,B283 del campione di righe
  training accettate dal QC. Finestre interne20s scelte per discrepanza di conteggio
  o, a parita, per numero di proposte/hash. Sono esempi mirati, non campione casuale.
- Quattro reali: UTSA00/UTSA06 e I23252_01/I23252_04; finestra scelta con hash,
  senza leggere i conteggi, fuori dalle U/N gia note con margine10s.
- Una finestra del riferimento Demo2 e due controlli artificiali con nuovi semi.

I test artificiali sono diagnostiche senza coordinazione di rete costruita:
canali Poisson indipendenti, oppure burst su un solo canale con altri indipendenti.
Non sono nuove simulazioni dei circuiti. Le sorgenti sono gia state studiate:
nascondere i marcatori non crea una validazione indipendente su nuovi organoidi.
Un controesempio documenta un limite; non dimostra una regione continua dei28
parametri. Per quello servirebbero campioni locali e repliche con altri semi.
I raw sono RISIMULAZIONI di parametri provenienti da righe training, non i raw
originali archiviati dagli autori. Prima di affermare che una precisa statistica
del CSV originale ometta quei burst occorre verificarne la riproducibilita.
L'audit conserva parametri/semi disponibili come repr, ma non esegue quel controllo
sul CSV originale. Non si modifica l'osservazione convertendo in60 canali MEA.

## Procedura

Rilevazione e calibrazione sulle tracce INTERE. Solo dopo si ritaglia la finestra
centrale20s, piu2s di contesto per lato in grigio. Niente ricalibrazione sul ritaglio.
Rate ufficiale, raster di occupazione100ms, numero di canali attivi. I raster
mostrano coattivazione a questa risoluzione, non dimostrano sincronia millisecondica.
Si congelano entrambi i detector, ancoraggio v2 e formule delle quattro feature.
Controlli numerici e confronto con cache delle simulazioni sono obbligatori.

Prima aprire SOLTANTO DA_ANNOTARE.zip. Annotare episodi, tempi, massimi interni,
attivita sostenuta/tonica, incertezza e bordi. Non assumere che ogni picco sia un
episodio distinto; non forzare zero quando il numero non e determinabile.
Fissate le annotazioni, confrontare con DOPO_ANNOTAZIONE. Il rapporto di accuratezza
non viene calcolato prima: manca il riferimento umano.

Il confronto successivo usera matching temporale uno-a-uno(tolleranza0.5s), FP/min,
eventi persi e precision/recall sui casi annotabili, conservando ambiguita e censura.
Nessuna percentuale globale sul training verra ricavata da questa selezione mirata.
Un secondo annotatore indipendente sarebbe utile per misurare la soggettivita.

## Avvio

Caricare audit_rilevatori_v1.zip in /scratch1/fmanisi/automind_sara_test:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n audit_rilevatori_v1.zip && bash audit_rilevatori_v1/avvia.sh
```

Il comando stampa jobID e cartella nuova. Risorse8CPU48GB, limite6h, deadline330min.
Nessun file precedente viene modificato. Restano necessari i raw e il run sorgente
verifica_v42/20261015T133454Z_2Rde55. I test scientifici obbligatori precedono il run.

A fine job scaricare report_audit_rilevatori.tar.gz. Aprire DA_ANNOTARE.zip e il suo
APRI_QUI.html; compilare ANNOTAZIONI.csv, oppure fornire gli stessi campi in chat.
PLAN_PRIVATE.json, RESULTS_PRIVATE.json e DOPO_ANNOTAZIONE contengono identita e
risultati: aprirli dopo aver fissato le annotazioni. Nessuna conclusione favorevole
a un metodo e incorporata nella scheda. In caso di errore rimangono log, stato e
archivio parziale; un kill brusco puo impedire la finalizzazione.

## Formulazione per la tesi, subordinata alla verifica

"Le prestazioni dei rilevatori dipendono dal regime dinamico. La procedura adottata
e stata scelta per la concordanza con le annotazioni del dataset sperimentale in
esame, documentandone anche i limiti su simulazioni e controlli. Le statistiche
simulate e osservate vengono estratte con la stessa procedura prima di addestrare
e validare il posterior."

Prima dei risultati evitare "ottimo su tutti i reali", "gli autori hanno allenato
male" o "zone dei28 parametri dimostrate". L'audit deve poter smentire la nostra ipotesi.
