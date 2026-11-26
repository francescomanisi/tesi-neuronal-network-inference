# Riparazione v4.2: recupero del report del job 145463

v4.2 = v4.1 invariata per i burst brevi + seconda scala (smussamento 1 s, prominenza +-10 s,
0.025 falsi/min) che aggiunge solo burst lunghi che reclutano almeno il 15% dei canali attivi
e non si sovrappongono a eventi v4.1. Motivo: nel job 145246 il 30% delle simulazioni del
training (burst di circa 5 s) non aveva nessun evento v4.1.

In sviluppo locale, sulle 8 registrazioni UTSA, v4.2 da gli stessi eventi di v4.1 (142 trovati,
18 persi, 5 extra nelle finestre W/D/V/T/U); sui sintetici trova 4/4 burst lunghi (v4.1: 1).

Questo job: (S) 576 simulazioni gia salvate (256 del job 145197 + 320 del job 145246),
misurabilita e feature con v4.1 e v4.2; (R) colture i23252, v4.1 contro v4.2 e figure di ogni
evento aggiunto dalla scala lunga.

Il job ha salvato 576 task (1152 viste), poi il riepilogo ha cercato
`self_control_max_abs_diff`, mai prodotto da run.analyze_view. Non era un problema
di memoria o di ore. Tutti i dati del run restano conservati.

## Avvio consigliato: recupero leggero

Caricare questo ZIP in `/scratch1/fmanisi/automind_sara_test`, poi:

```bash
cd /scratch1/fmanisi/automind_sara_test && unzip -n -q rilevatore_v42_verifica_fix_v1.zip && bash rilevatore_v42_verifica_fix_v1/recupero.sh
```

Legge solo i JSON del vecchio run
`/scratch1/fmanisi/automind_sara_test/verifica_v42/20261015T133454Z_2Rde55`.
Non modifica gli input, non legge i raw pickle e non ripete detector o simulazioni.
Risorse: ulow, 1 CPU, 4 GB, limite 15 minuti; il calcolo e di pochi secondi, oltre alla coda.
Scaricare `report_verifica_v42_fix.tar.gz` dalla nuova directory stampata a video.
Se il run e stato spostato, usare `recupero.sh /percorso/del/run`.

Il controllo interno assente resta NON REGISTRATO, mai considerato superato.
`recovery_complete` significa report ricostruito, non validazione scientifica della v4.2.
Le finestre N e le simulazioni sono dati di sviluppo. La soglia 15% resta euristica.
R_figure era vuota perche nei sei dati reali non erano stati aggiunti eventi lunghi.

File: REPORT.md, S_summary.json, S_transitions.json, RECOVERY_PROVENANCE.json,
run_status.json, job_exit.json, copie dei JSON originali e codice usato.

## Ripetizione completa corretta (opzionale, non serve per recuperare)

```bash
bash rilevatore_v42_verifica_fix_v1/avvia.sh
```

Mantiene 8 CPU, 48 GB e 12 ore e ora registra il controllo interno prima del riepilogo.
Rianalizza i raw salvati, senza nuove simulazioni e senza cambiare i detector congelati.
La validazione completa scipy/brian2 richiede il runtime HPC; il recupero usa solo numpy.
La modalita completa produce `report_verifica_v42.tar.gz` nella propria nuova cartella.
