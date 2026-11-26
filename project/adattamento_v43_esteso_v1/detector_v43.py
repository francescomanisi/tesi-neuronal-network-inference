"""v4.3 (esplorativo): v4.2 congelata con UNA sola modifica, il pavimento del rumore di detector_v41b.

Modifica (dichiarata prima di questo job, prova locale outputs/analisi_eventi_asincroni/prova_pavimento.py):
    rumore = max(rumore MAD, max(1 canale, sqrt(fondo lento dell'occupazione)))
dove il fondo lento e' la stessa gaussiana lenta che v4.1/v4.2 sottrae per l'inviluppo (10 s nella scala
breve, 30 s in quella lunga). Le surrogate di calibrazione e di controllo passano per la stessa regola.
Tutto il resto e' identico a detector_v42.py: unione a due scale, regola del 15% per gli eventi lunghi,
semi, tassi di falsi, separazioni.

Testo originale di v4.2:
v4.2 (sviluppo): v4.1 invariata + seconda scala per i burst lunghi.

Difetto di v4/v4.1 (job 145246): la prominenza e misurata entro +-2 s dal massimo, con
smussamento 0.3 s. Un burst di ~5 s non scende entro la finestra: prominenza ~0, invisibile
(97/320 simulazioni del training senza alcun evento). Allargare la finestra di v4.1 lo
risolve ma alza la soglia surrogate e peggiora i burst fitti (prove di sviluppo).

v4.2 = unione a due scale, ciascuna calibrata sulle proprie surrogate:
- scala breve: v4.1 congelata, 0.1 falsi/min (identica sui burst gia validati);
- scala lunga: stesso algoritmo v4.1 con smussamento 1 s, fondo 30 s, prominenza +-10 s,
  separazione 3 s, calibrata a 0.025 falsi/min;
- un evento lungo viene AGGIUNTO solo se non si sovrappone a nessun evento breve e se la sua
  prominenza (canali sopra il fondo) e almeno il 15% dei canali attivi: un burst lungo e un evento
  di rete, non una lenta fluttuazione di 2-3 canali (osservate in sviluppo su Baclofen/NMDA UTSA).
Limite superiore dei falsi: somma dei due controlli (<= ~0.125/min attesi).
La segmentazione dei burst brevi resta quella di v4.1 (coerente con le annotazioni UTSA).
"""
import detector_v41b as detector_v41

LONG = dict(sigma_s=1.0, slow_sigma_s=30.0, prominence_window_s=10.0, min_separation_s=3.0,
            false_peak_rate_per_min=0.025, activity_halfwindow_s=1.0)
CONFIG = dict(short=dict(detector_v41.CONFIG), long=dict(detector_v41.CONFIG, **LONG), long_min_recruited_fraction=.15,
              version='4.3-esplorativo')


def overlaps(e, others):
    return any(e['start_s'] < o['end_s'] and e['end_s'] > o['start_s'] for o in others)


def detect_counts(counts, duration, config=None):
    c = CONFIG if config is None else config
    short = detector_v41.detect_counts(counts, duration, c['short'])
    long_ = detector_v41.detect_counts(counts, duration, c['long'])
    events = [dict(e, scale='breve') for e in short['events']]
    active = short['summary']['active_channels']
    minimum = c['long_min_recruited_fraction'] * active
    big = [e for e in long_['events'] if e['representative_P'] * e['noise'] >= minimum]
    added = [dict(e, scale='lunga', recruited_channels=e['representative_P'] * e['noise'])
             for e in big if not overlaps(e, short['events'])]
    events = sorted(events + added, key=lambda e: e['peak_s'])
    summary = dict(events=len(events), short_events=len(short['events']), long_added=len(added),
                   long_events_total=len(long_['events']), long_recruited=len(big),
                   P_threshold_short=short['summary']['P_threshold'], P_threshold_long=long_['summary']['P_threshold'],
                   check_false_rate_per_min=short['summary']['check_false_rate_per_min'] + long_['summary']['check_false_rate_per_min'],
                   check_short=short['summary']['check_false_rate_per_min'], check_long=long_['summary']['check_false_rate_per_min'],
                   active_channels=short['summary']['active_channels'], total_channels=short['summary']['total_channels'])
    return dict(t=short['t'], occ=short['occ'], z=short['z'], z_long=long_['z'], events=events,
                rejected=short['rejected'], summary=summary, config=c)


def detect(trains, duration, config=None):
    import detector_v2
    c = CONFIG if config is None else config
    return detect_counts(detector_v2.bin_counts(trains, duration, c['short']['bin_s']), duration, c)
