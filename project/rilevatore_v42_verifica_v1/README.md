# v4.2 a due scale: verifica di sviluppo (nessun training)

v4.2 = v4.1 invariata per i burst brevi + seconda scala (smussamento 1 s, prominenza +-10 s,
0.025 falsi/min) che aggiunge solo burst lunghi che reclutano almeno il 15% dei canali attivi
e non si sovrappongono a eventi v4.1. Motivo: nel job 145246 il 30% delle simulazioni del
training (burst di circa 5 s) non aveva nessun evento v4.1.

In sviluppo locale, sulle 8 registrazioni UTSA, v4.2 da gli stessi eventi di v4.1 (142 trovati,
18 persi, 5 extra nelle finestre W/D/V/T/U); sui sintetici trova 4/4 burst lunghi (v4.1: 1).

Questo job: (S) 576 simulazioni gia salvate (256 del job 145197 + 320 del job 145246),
misurabilita e feature con v4.1 e v4.2; (R) colture i23252, v4.1 contro v4.2 e figure di ogni
evento aggiunto dalla scala lunga.

```bash
cd /scratch1/fmanisi/automind_sara_test && rm -rf rilevatore_v42_verifica_v1 && unzip -q rilevatore_v42_verifica_v1.zip && bash rilevatore_v42_verifica_v1/avvia.sh
```

ulow, 8 CPU, 48 GB, 12 h (stimate circa 3-4 h). Scaricare `report_verifica_v42.tar.gz`.
Aprire `REPORT.md` e `R_figure/*.png`.
