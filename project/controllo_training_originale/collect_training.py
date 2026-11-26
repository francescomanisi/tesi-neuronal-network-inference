#!/usr/bin/env python3
"""Produce un rapporto piccolo, anche in caso di errore. Non include i dati originali."""
import json
from pathlib import Path
import sys
import tarfile
import legacy_core as old


def read(path,default):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def collect(run):
    state=read(run/'run_status.json',{})
    decision=read(run/'decision.json',{})
    tables=read(run/'table_results.json',[])
    lines=['# Verifica dei dati di training AutoMIND','',
           f"Stato esecuzione: {state.get('state','non completata')}",
           f"Esito operativo: {decision.get('decision','nessuna conclusione: leggere log e traceback')}",'',
           '**Nessuna nuova simulazione, inferenza o addestramento. Riferimento reale ufficiale Demo 2; nessun dato UTSA.**','',
           f"Tabelle analizzate: {decision.get('analyzed_tables',0)}; candidate training dal percorso: {decision.get('training_path_candidates',0)}.",
           f"Raw valutati: {decision.get('raw_evaluated',0)}; compatibili congiuntamente secondo criterio primary: {decision.get('raw_joint_primary',0)}.",'',
           '## Interpretazione','',
           '- Un file chiamato training non prova da solo che le sue righe abbiano addestrato questo posterior. Controllare documentazione, versione, parametri fissi, campionamento e filtri.',
           '- Il CSV caricato dalla Demo 2 puo contenere circuiti scoperti dal posterior: non usarlo automaticamente come training estratto dal prior.',
           '- Minimi/massimi e conteggi delle tabelle sono calcolati su tutte le righe lette. I quantili sono approssimati da un campione uniforme di massimo 5000 righe valutabili.',
           '- Screenable richiede early_stopped esplicitamente falso, durata >=200 s, almeno 3 burst e quattro feature temporali finite/valide. Conteggi di metadati mancanti ed esclusioni sono conservati.',
           '- Lo screening CSV usa le feature del riferimento a 250 s. Durata, finestra e detector delle simulazioni del CSV devono essere verificati prima di interpretare le distanze come confronti omogenei.',
           '- La shortlist serve a trovare raw da esaminare; non e una nuova inferenza, probabilita o prova di buon fit. Le medie non descrivono tutto il profilo.',
           '- onset_mean = width_mean - offset_mean nel codice verificato: aggiungere onset_mean da solo non aggiunge informazione indipendente.',
           '- burst_corr_mean misura somiglianza tra burst della stessa registrazione simulata, non somiglianza al riferimento.',
           '- burst_mean_fr_mean e una media di rapporti rate medio/altezza del picco nel codice verificato; non equivale al rate medio assoluto.',
           '- Ampiezze per elettrodo e per neurone simulato non sono direttamente equivalenti. Altezza riportata ma esclusa dalla scelta dei raw.',
           '- Se sono disponibili raw, si applicano gli stessi criteri congelati, QC e finestra [5.1,200) dell ultimo audit. I legami seed/batch restano da verificare con la provenienza del modello.',
           '- Un campione massimo di 40 raw non esaurisce il training. Assenza di esempi soddisfacenti non dimostra impossibilita del modello.',
           '- Assenza di training/raw nelle cartelle ispezionate significa dato non disponibile per questo controllo, non limite biologico dimostrato. I raw contenuti in ZIP sono solo inventariati.','',
           '## Tabelle','',
           '| Fonte | Tipo evidenziato | Righe | Valutabili per screening |','|---|---|---:|---:|']
    for row in tables:
        if row.get('state')=='analyzed':
            lines.append(f"| {row['label']} | {row['source_kind']} | {row['rows']} | {row['screenable']} |")
    lines+=['','## Passaggio successivo in base alle evidenze','',
            '1. Se il training originale manca: recuperare training_prior_samples/training.zip e la documentazione corrispondente; non sostituirlo con organoids.zip.',
            '2. Se ci sono solo riepiloghi: valutare le caratteristiche gia disponibili. Per ricostruire plateau, code e risalite occorrono raw o una rigenerazione documentata e separatamente pianificata.',
            '3. Se emergono profili congiuntamente promettenti: verificare provenienza, robustezza tra semi e copertura, poi progettare un posterior con feature aggiuntive, con training/validazione/test separati per configurazione e senza ottimizzare sul solo riferimento.',
            '4. Se il sostegno resta insufficiente: chiudere questa ricerca morfologica. Possibile tesi sui descrittori temporali UTSA, prima validando conversione, detection, non stazionarieta e posterior predictive checks. Se l inferenza non regge, resta valida l analisi descrittiva temporale.','',
            '## Integrita e limiti operativi','',
            f"File protetti con SHA256: {state.get('protected_files',0)}; cambiati: {state.get('changed_inputs',[])}.",
            'HDF5 di grandi dimensioni: accesso in sola lettura, confronto size/mtime e hash degli spike selezionati; non si dichiara hash integrale dei raw.',
            f"Problemi/gap di ispezione: {state.get('errors',[])}.",
            'Documentazione ufficiale: https://github.com/mackelab/automind/blob/main/datasets/README.md',
            'Il README distingue training_prior_samples/training.zip (parametri + summary features) da discovered_posterior_samples/organoids.zip. La voce raw va verificata nella versione/documentazione disponibile.']
    (run/'RAPPORTO.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    archive=run/'report_training_da_condividere.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(run.rglob('*')):
            if not p.is_file() or p.is_symlink() or p==archive:continue
            rel=p.relative_to(run)
            if any(part in ('__pycache__','matplotlib_cache') for part in rel.parts):continue
            if p.suffix not in ('.py','.json','.md','.csv','.png','.npz','.txt','.out','.err','.sh','.slurm') and p.name!='SHA256SUMS':continue
            if p.stat().st_size>30*1024**2:continue
            tar.add(p,arcname=str(Path('report_training')/rel),recursive=False)
    print('Report: '+str(archive),flush=True)


if __name__=='__main__':collect(Path(sys.argv[1]).resolve())
