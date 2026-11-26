# Confronto v4.3 usata solo come filtro

Tre bracci sugli stessi segnali: **v4.2 congelata**, **v4.3 congelata** e
**v43_filtro**, che conserva soltanto gli eventi v4.2 presenti anche in v4.3.
L'identita nativa include scala, picco e intervallo; nessuna corrispondenza per
sola vicinanza. Non aggiunge eventi, non riapre il recupero lungo e conserva
le ancore dei proprietari v4.2 originali, anche in presenza di duplicati.

Non e un nuovo posterior e non esegue nuove simulazioni AdEx. Rimisura i raw
gia presenti, dopo averne verificato hash, durata e semi. Tutte le unita exc
native vengono osservate senza raggruppamento in canali artificiali.

## Avvio

Caricare `confronto_v43_filtro_v1.zip` in `/scratch1/fmanisi/automind_sara_test`, poi:

```bash
cd /scratch1/fmanisi/automind_sara_test
unzip -n confronto_v43_filtro_v1.zip
bash confronto_v43_filtro_v1/avvia.sh
```

Lo ZIP contiene gia la cartella `confronto_v43_filtro_v1/`: non aggiungere un
secondo `-d confronto_v43_filtro_v1`. Ogni avvio crea una nuova run e invia un
solo job Slurm. Sul login controlla integrita e presenza dei raw; analisi,
test e figure avvengono sul nodo compute. Non installa pacchetti e non cambia
l'ambiente. Risorse: 8 CPU, 16 GB, partizione ulow, limite massimo 4 ore.
Il limite richiesto non e una previsione della durata.

Al termine scaricare il percorso stampato, che finisce in
`report_confronto_v43_filtro.tar.gz`. Estrarlo e aprire `APRI_QUI.html`.

## Casi e risultati

- 50 task nativi del confronto precedente: 12 circuiti con originale e tre
  semi, Sara e iPSC. v4.2 e v4.3 devono riprodurre i riferimenti salvati;
  se non accade, il confronto viene segnalato come non valido e i controlli
  successivi non partono. Mai trattare un raw mancante come zero burst.
- 8 registrazioni UTSA: stesse occupazioni binarie originali, finestre annotate
  pregresse U e sviluppo separate. Non e un nuovo test cieco. Regioni incerte,
  eventi censurati e annotazioni di solo conteggio non diventano falsi certi.
- 40 controlli sintetici: cinque semi per ciascuna di otto famiglie (blocchi
  asincroni con burst noti, fondo tonico, singolo canale, fondo lentamente
  variabile, blocchi senza burst, burst brevi sul fondo, burst lunghi, coppie
  ravvicinate). I casi senza transitori inseriti hanno una definizione operativa
  dichiarata: non e una verita biologica universale sui cambiamenti di stato.

`RISULTATI.csv`: eventi nativi e ancore distinti, IBI/CV dopo 20 s e D legacy.
`CONTROLLI_NOTI.csv`: veri trovati, extra, persi, errori IBI/CV rispetto agli
eventi inseriti; abbinamento uno a uno. `ANNOTAZIONI_UTSA.csv`: finestre e
regioni escluse. `CANDIDATI.csv`: punteggi, rumori e soglie anche per i picchi
non selezionati, su entrambe le scale. `CENSIMENTO.csv`: tutti i task e guasti.

Nelle figure sono presenti rate lineare (solo dove realmente disponibile),
occupazione, raster binario e marcatori dei tre bracci. I tre casi richiesti
hanno anche ingrandimenti e un grafico dei punteggi/soglie. I conteggi binari
per unita e i rate calcolati sono inclusi nel report per future verifiche;
i file raw originali non vengono copiati o modificati.

## Limiti da ricordare

Il filtro puo mantenere falsi gia presenti in v4.2 e perdere eventi veri deboli.
Su 0831770 la promessa e **nessun nuovo evento rispetto a v4.2**, non zero
burst. Le tracce native senza annotazione non ricevono precisione/recall.
Non si seleziona il vincitore tramite CV alto o distanza piccola. Non viene
rifatto il ranking globale delle 1024 righe, ne vengono stimati parametri.

Sorgenti v4.2/v4.3, rate, rumore MK1, formule e semi restano congelati. Per le
statistiche del filtro si conservano le ancore gia assegnate a v4.2; nessuna
nuova ancora viene recuperata da un candidato prima respinto come duplicato.
