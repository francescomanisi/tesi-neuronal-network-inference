# Protocollo v4: rilevatore a inviluppo

Stato: ipotesi da verificare, non metodo validato. Parametri congelati in `detector_v4.CONFIG`.
Storia delle scelte: docs/agent-work/rilevatore_rete_utsa_v4/PIANO_V4.md.

## Da dove viene
- v3 alla verifica cieca T (job 144917): 15 trovati, 10 persi, 0 falsi. v2: 15/12/0.
  Fallimento su Bicuculline (T14 1/8).
- L'idea dell'utente: un burst e' una gobba di sottopicchi che sale fino a un massimo e poi
  scende; una fluttuazione costante non ha questa forma.
- Provata a posteriori sulle T, l'idea ritrovava tutti i burst annotati.

## Algoritmo
1. occ(k) = canali con almeno uno spike nel bin da 100 ms.
2. Inviluppo z = gauss(occ, 0.3 s) - gauss(occ, 10 s).
3. Rumore veloce: residuo occ - gauss(occ, 0.3 s); MAD locale su +-30 s.
4. Massimi locali di z. P = prominenza (entro +-2 s) / rumore. Fra picchi entro 0.4 s
   resta quello con P maggiore.
5. Soglia P* da 100 surrogate (righe canale spostate di [2, 30] s), a 0.1 picchi/min
   per registrazione. Controllo con 20 surrogate indipendenti.
6. Evento = P > P*. Intervallo = larghezza a meta' prominenza.

## Scelte di sviluppo (53 finestre: W, D, V, T)
Varianti dichiarate prima: sigma 0.3 s, sigma 0.5 s, sigma 0.3 s + forma.
- Con 20 surrogate nessuna variante era calibrata: CGP a 0.19/min, perche' il nullo ha code
  pesanti (alcune surrogate danno 20-27 falsi, la maggior parte 0-5).
- Con 100 surrogate (precisione, non soglia) tutte rientrano: massimo 0.12/min.

Esito per regola: sigma 0.3 s senza forma.

| | matched | missed | extra |
|---|---|---|---|
| v4 | 105 | 17 | 5 |
| v2 | 79 | 43 | 4 |

Il controllo di forma non aggiunge nulla: 104/17/5.

## Limiti noti, dichiarati prima della verifica
- Burst molto fitti su fondo tonico alto (NMDA, W06): v4 8/13 contro v2 12/13. Picchi a
  ~1.5 s con prominenza ridotta.
- Sensibilita': gobbe con prominenza sotto ~1.5-2 volte il rumore veloce non vengono
  rilevate (test sintetico; V10 in CGP 1/4).
- Usa solo "canale attivo si'/no" per bin, non l'aumento rispetto al fondo del canale.
- Un annotatore, finestre da 20 s, un organoide. Durate operative, NON burst_width AutoMIND.

## Variante secondaria, dichiarata prima della verifica
Unione v4 + v2, ciascuno a 0.05 falsi/min. Si aggiungono gli eventi v2 che non si
sovrappongono a eventi v4. Motivo: complementarita' osservata (v2 forte in NMDA, v4 in
Bicuculline). Il limite superiore dei falsi e' la somma dei due tassi di controllo.
Riportata, non decide.

## Verifica
2 finestre NUOVE da 20 s per registrazione. Partenze in ordine fisso:
800, 1100, 500, 1400, 200, 1650, 1350, 550, 1050, 250, 1700, 850 s.
Distanza >= 20 s da ogni finestra gia' vista (144846, W, D, V, T). Seed 20261015,
etichette U01-U16, mappa sigillata. Matching e categorie come prima; intervalli affidabili
dell'utente ammessi se indicati prima dei risultati.

Criterio fissato ora: v4 migliora v2 se sulle U ha meno missed interni, extra interni
<= extra v2 + 2, calibrazione <= 0.15/min.

## Fuori ambito
Nessun training, inferenza, posterior, simulazione o rifacimento SpiQ. Nessuna conclusione
farmacologica. Rate negativi/morfologia: questione aperta separata, senza clipping.
