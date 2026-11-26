# Specifica finale (v2)

La specifica eseguibile e' PROTOCOL_FROZEN.json, con dettagli e limiti nel README.
Stessi split di circuiti per 4 vs 6, dati/scaler train-only, prior fisico verificato,
zero modifiche al modello ufficiale. Nessun heldout ufficiale nel fitting.
Sbi0.22 get_dataloaders utilizza gli indici esterni: singola train, niente resume.

Correzione v2 (solo ciclo di vita, nessun cambio scientifico): il selftest non
richiede piu' il rejection sampling e verifica invece addestramento, salvataggio,
ricaricamento e campionamento grezzo (proposal) a 28 dimensioni; selftest ed
export girano in processi figli con limite duro e log durabili; il diagnostico
normalizzato e' disattivato per default (sottoinsieme 0) e dichiarato
`not_computed`; `job_exit.json` e' riconciliato con `run_status.json`, quindi un
run incompleto non puo' uscire con codice 0.

Accettazione scientifica richiede il confronto predittivo, non solo successo job.
