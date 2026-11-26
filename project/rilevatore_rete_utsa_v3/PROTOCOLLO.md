# Protocollo v3: rilevatore ibrido a regime

Stato: ipotesi da verificare, non metodo validato. Tutto e' congelato prima del job:
`detector_v3.CONFIG`, `HYBRID` e `SECONDARY`.
Storia delle scelte: docs/agent-work/rilevatore_rete_utsa_v3/PIANO_VARIANTI.md e RISULTATO_VARIANTI.md.

## Da dove viene
v2 (job 144879) alla verifica cieca V01-V16: 26 trovati, 17 persi, 2 falsi; meglio di v1 e
AutoMIND. Perdeva pero' burst deboli e frequenti (Bicuculline, CGP). In locale, sui conteggi
per canale salvati da quel job (v2 riprodotto identico), 31/35 eventi persi risultano
episodi trovati e poi respinti. I canali si elevano in bin diversi entro 0.3-0.7 s, quindi
la coincidenza nello stesso bin da 100 ms resta bassa.

## Algoritmo
- Rilevatore rigoroso: v2 identico (`detector_v2.py`, congelato).
- Rilevatore sensibile: come v2, ma conta i canali con almeno un bin elevato entro 300 ms
  centrati (R). Lo stesso nullo a shift circolare, applicato alle righe trasformate. Inizio
  e fine ristretti di meta' finestra. Picco = bin con piu' canali elevati.
- Regime di burst: in ogni istante, almeno 2 eventi del rigoroso con picco entro +-60 s.
- v3 PRIMARIA (sostituzione): nel regime di burst valgono gli eventi sensibili, altrove
  quelli rigorosi. Ogni evento appartiene al regime del suo picco.
- v3 SECONDARIA (unione, riportata ma non decisiva): tutti gli eventi rigorosi, piu' i
  sensibili nel regime che non si sovrappongono. Budget di falsi diviso: 0.05/min ciascuno.
- Calibrazione: surrogate di controllo indipendenti (5), con lo stesso cancello calcolato
  dai dati reali. Per l'unione la stima e' esatta, perche' le surrogate dei due rilevatori
  coincidono e i doppioni sono contati una volta.

## Perche' il cancello
In AMPA+APV (quasi senza burst) il solo sensibile dava 0.18 falsi/min e 9 eventi contro 3.
La frequenza di popolazione non separa questi casi (AMPA 27 Hz, Base 26 Hz, GABA 21 Hz),
quindi il regime si riconosce dai burst che il rilevatore rigoroso trova davvero.

## Limiti noti, dichiarati prima della verifica
- La sostituzione puo' togliere eventi gia' accettati dal rigoroso (sviluppo: -1 in W01,
  V11, V15; un test sintetico lo mostra). L'unione non ha questo difetto.
- Il regime dipende da v2: se v2 non trova burst in una zona, il sensibile li' non viene
  usato (sviluppo: V10, CGP 1500 s, 0/4).
- Un singolo annotatore, finestre da 20 s, un solo organoide.
- Le durate restano segmentazioni operative a 100 ms, NON burst_width AutoMIND.

## Sviluppo e verifica
- Sviluppo: 37 finestre (W01-W16, D01-D05, V01-V16) in annotations_dev.json. Le V erano
  cieche per v2, ma per v3 sono sviluppo.
- Verifica: 2 finestre NUOVE da 20 s per registrazione, partenze in ordine fisso
  1000, 400, 1300, 700, 1600, 200, 1100, 500, 1400, 800 s, a >= 20 s da ogni finestra gia'
  vista (rapporto 144846, W, D, V). Ordine casuale con seed 20261014, etichette T01-T16,
  mappa sigillata. Pannelli senza uscite dei rilevatori.
- Matching e categorie come in v2 (tolleranze 0.3 s per intervalli, 0.5 s per punti),
  piu' un'analisi secondaria a 1 s.

## Criteri di lettura, fissati prima della verifica
v3 migliora v2 se sulle T ha meno missed interni con extra interni <= extra v2 + 2, e
calibrazione <= 0.15/min. Altrimenti si documenta; non si ritocca sulle T.

## Fuori ambito
Nessun training, inferenza, posterior, simulazione o rifacimento SpiQ. Nessuna conclusione
farmacologica o biologica. Rate negativi/morfologia: questione aperta separata, senza clipping.
