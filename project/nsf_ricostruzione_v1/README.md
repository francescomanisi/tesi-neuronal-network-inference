# NSF6 ricostruito contro il posterior ufficiale 5065886 (pacchetto v1)

Confronto **armonizzato** fra due rami sullo stesso riferimento reale (registrazione
Demo 2, primi **200.1 s**):

- **controllo**: il posterior ufficiale `5065886_posterior.pickle`, caricato con
  hash obbligatorio e **mai addestrato ne modificato** in questo pacchetto;
- **esperimento**: una **NSF ricostruita a sei ingressi** addestrata **da zero**
  (nessun fine-tuning dei pesi ufficiali): le quattro feature temporali piu il
  rapporto medio/picco e il conteggio medio di sottopicchi.

L'architettura della NSF e ricavata dalla repr **reale** del checkpoint ufficiale
(`outputs/allineamento_v2_review/audit.json`), non dalla documentazione: cinque
trasformazioni di coupling razionale-quadratiche alternate a cinque `LULinear`,
hidden 50, due blocchi residui, embedding `Linear(4,100) ReLU Linear(100,25) ReLU`.
Il numero di bin (10) e **derivato** dal numero di uscite del livello finale
(`406 = 14 * (3*10 - 1)`) e la derivazione e verificata sui test locali sul file di
audit vero. La NSF6 sostituisce solo la dimensione di ingresso (6 al posto di 4).

## Primo passaggio

Copia `nsf_ricostruzione_v2.zip` in `/scratch1/fmanisi/automind_sara_test/`.

## Lancio (un solo comando manuale)

```bash
bash -c 'set -euo pipefail; cd /scratch1/fmanisi/automind_sara_test; p=$(mktemp -d nsf_pkg_XXXXXX); /scratch1/fmanisi/tesi_automind/env_automind/bin/python -m zipfile -e nsf_ricostruzione_v2.zip "$p"; bash "$p/nsf_ricostruzione_v1/avvia_nsf_ricostruzione.sh"'
```

Il launcher gira sul nodo di login solo il preflight (integrita SHA256/LF del
pacchetto, header del CSV di training letto dalla prima riga, hash di prior,
posterior ufficiale e dizionario di analisi, presenza del riferimento Demo 2,
import reali di AutoMIND/Brian2/torch/sbi/matplotlib). Subito dopo crea una
cartella di run **nuova** e sottomette **due job concatenati**:

| Job | Contenuto | Risorsa | Dipendenza |
|---|---|---|---|
| `NSF6_train` | selftest sbi -> staging con gate QC -> riferimento a 200.1 s -> campionamento del controllo ufficiale -> addestramento NSF6 -> campioni NSF6 | ulow, 1 nodo, 8 CPU, 40 GB, 12 h, `--signal=B:USR1@900` | nessuna |
| `NSF6_ppc` | 120 simulazioni (20 circuiti x 3 semi x 2 rami), analisi, figure, report | ulow, 1 nodo, 8 CPU, 40 GB, 12 h, `--signal=B:USR1@900` | `afterok` sul primo |

Il launcher stampa job ID, cartella del run e i percorsi dei report. Nessun
addestramento avviene sul nodo di login; nessuna installazione e nessuna chiamata
di rete sono richieste.

## Cosa scaricare

`CARTELLA_RUN/nsf_ricostruzione_da_condividere.tar.gz` (leggero: PNG, PDF, CSV,
JSON, config e provenance). I file pesanti restano sul cluster:
`models/nsf6_ricostruito/posterior.pickle`, `density_estimator*.pt/pickle`,
`staged/*.npz`, `ppc/candidates/*/simulation_raw.pickle`.

## Protocollo congelato: osservato, derivato, scelto

| Voce | Valore | Statuto |
|---|---|---|
| 5 coupling + 5 `LULinear`, hidden 50, 2 blocchi residui | dal checkpoint | osservato |
| embedding `4 -> 100 -> 25` con ReLU | dal checkpoint | osservato |
| `num_bins = 10` | `406 = 14*(3*10-1)` | derivato |
| `tail_bound = 3.0` | default di libreria, non leggibile dalla repr | ipotesi dichiarata |
| ingresso a 6 dimensioni | 4 temporali + 2 morfologiche | scelto |
| `z_score_theta = 'none'`, `z_score_x = 'none'` | standardizzazione esterna del contratto | scelto |
| `sigmoid_theta` | **non passato**: non osservabile dal checkpoint | scelto |
| prior di addestramento NSF6 | `BoxUniform([0,1]^28)`; il theta fisico e mappato a mano con i limiti del prior originale | scelto |
| feature | 4 log10 ufficiali + log10 del rapporto in `(1e-6, 1+1e-6]` + identita del conteggio sottopicchi | 4 osservate, 2 scelte |
| standardizzazione | media/deviazione standard **solo sul train** | vincolo |
| addestramento | NSF, batch 256, lr 5e-4, 200 epoche, pazienza 30, seed 2026093001 | scelto |
| addestramento | **una sola** chiamata reale a `sbi.train()`: `max_num_epochs` e un tetto assoluto su `self.epoch` cumulativo, quindi ripetere la chiamata non allunga il training | vincolo |
| snapshot | solo se la firma dichiara un `callback`: **soli pesi**, non ripartibili (`resumable_full_training: false`); il modello viene salvato **prima** di ogni diagnostico o campionamento | vincolo |
| campionamento | primi 20 campioni nell'**ordine di estrazione**, `oversample_factor` 1, nessun ranking | vincolo |
| PPC | 20 circuiti x 3 semi **accoppiati** x 2 rami = 120 simulazioni | vincolo |
| seme di campionamento / seme di analisi / semi di simulazione | 2026093002 / 2026093003 / 2026093011-13 | vincolo |
| target | `compute_summary_features` ufficiale sui primi 200.1 s; `analysis_window=[5.1,200.1]` e `do_pca=False` perche il riferimento ha 64 serie mentre il dizionario originale chiede 100 componenti PCA. Le sei feature sono calcolate prima della PCA. | modifiche dichiarate |

## Figure

Per **ogni** circuito e seme con dati: traccia completa del riferimento e traccia
della simulazione su **pannelli separati** con scale native dichiarate, zoom di
burst in unita native e profilo di burst normalizzato e allineato al picco. In
piu: galleria completa per ramo, confronto di gruppo, le sei feature, le metriche
di forma e la figura degli stati con i fallimenti contati. Nessuna figura del
"migliore": i picchi degli zoom sono scelti per rango (altezza mediana), mai per
somiglianza con il riferimento.

## Esiti e codici di uscita

| Codice | Significato |
|---:|---|
| 0 | `completed_for_review` |
| 2 | errore generico (`run_status.json`, `traceback.txt`) |
| 3 | un input protetto e cambiato durante il run |
| 4 | nessuna riga supera il gate QC |
| 5 | riferimento fuori dominio o ricalcolo non valido |
| 6 | selftest sbi fallito o oltre il limite |
| 7 | export dei campioni fallito o oltre il limite |
| 8 | stop richiesto, tempo residuo insufficiente, PPC non completo |
| 9 | addestramento NSF6 fallito / PPC con task non conclusi |
| 20 | run incompleto alla finalizzazione (riconciliazione) |

Un run incompleto **non puo** uscire con 0: `job_exit.json` (fase 1) e
`ppc/job_exit_ppc.json` (fase 2) sono riconciliati con lo stato durabile, e il
report viene scritto anche in caso di troncamento.

## Limiti dichiarati

- Non e la riproduzione bit-per-bit della ricetta degli autori ne del target a
  250 s del notebook: il confronto e armonizzato a 200.1 s.
- Il confronto ufficiale-contro-ricostruito non isola da solo l'effetto causale
  delle due feature aggiunte: un NSF4 riaddestrato con la stessa ricetta sarebbe
  l'ablazione secondaria.
- Ampiezze native non calibrate: si confrontano forma, distribuzione e metriche
  descrittive, non l'ampiezza assoluta.
- Le soglie morfologiche sono esplorative e non validate biologicamente.
- Un solo riferimento reale: nessuna generalizzazione ad altri organoidi.

## Verifica locale (questo ambiente)

`python -m unittest discover -s . -p 'test_*.py'` con Python 3.12 (numpy 2.3.5,
pandas 3.0.1). torch, sbi e matplotlib **non** sono installati qui: i test che li
richiedono sono esplicitamente saltati o usano doppi dichiarati (`testfakes.py`),
e il selftest reale gira sul nodo di calcolo. Lo smoke test di `sbi` e il controllo
strutturale dell'architettura sono il primo stadio del job, non un'assunzione.
