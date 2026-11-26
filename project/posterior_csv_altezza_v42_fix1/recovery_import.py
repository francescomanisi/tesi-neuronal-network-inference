"""Copy verified completed fits into a new run. Never write to the old run."""
from pathlib import Path, PurePosixPath
import shutil
import native_core as core
import json_safe
import stage5


def checked_file(source, relative, expected=None):
    rel=PurePosixPath(relative)
    if rel.is_absolute() or '..' in rel.parts or '\\' in relative or ':' in relative:
        raise core.TrialError('Percorso di recupero non valido: '+relative)
    path=source/relative
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(source):
        raise core.TrialError('File di recupero mancante/non interno: '+str(path))
    return core.check(path,expected)


def validate_source(source, cfg, spec):
    import driver_compare as driver
    source=Path(source).resolve(strict=True)
    policy=cfg['recovery']
    if source!=Path(policy['source_run']).resolve(strict=True):
        raise core.TrialError('Il recupero e fissato al run del report147742')
    if (source/'execution.lock').exists():
        raise core.TrialError('Run sorgente bloccato: nessun lock viene rimosso')
    if (source/'LAUNCH_JOB_ID.txt').read_text().strip()!=policy['source_job']:
        raise core.TrialError('Job sorgente differente dal report')
    if core.read(source/'run_status.json',{}).get('state') not in ('complete','failed_or_partial'):
        raise core.TrialError('Run sorgente non concluso')
    for name,digest in policy['source_pins'].items():
        checked_file(source,name,digest)
    if core.read(source/'run_identity.json')!={'manifest_sha256':policy['source_manifest_sha256']}:
        raise core.TrialError('Identita del codice sorgente non corrispondente')
    if core.sha(source/'code/SHA256SUMS')!=policy['source_manifest_sha256']:
        raise core.TrialError('Manifest sorgente non corrispondente')
    staged=source/'staged'
    done=core.read(staged/'stage_complete.json')
    expected_identity={'source_sha256':cfg['training_table']['sha256'],
                       'member':cfg['training_table']['member'],
                       'feature_order':stage5.c5.FEATURES_5,'qc_id':stage5.QC_ID,
                       'minimum_splits':cfg['training']['minimum_splits'],
                       'analysis_contract':stage5.c5.ANALYSIS_CONTRACT}
    if (done.get('identity')!=expected_identity or
            set(done.get('files',{}))!={'train.npz','validation.npz','test.npz','stage_report.json'}):
        raise core.TrialError('Staging sorgente diverso dal contratto corrente')
    files={'staged/'+name:digest for name,digest in done['files'].items()}
    files['staged/stage_complete.json']=core.sha(staged/'stage_complete.json')
    for arm in cfg['arms']:
        folder=source/'models'/arm
        manifest=core.read(folder/'fit_complete.json')
        files.update({'models/'+arm+'/'+name:digest for name,digest in manifest['files'].items()})
        files['models/'+arm+'/fit_complete.json']=core.sha(folder/'fit_complete.json')
        # Learning curves are descriptive; large training checkpoints stay in the old run.
        if (folder/'learning_curve.png').is_file():
            files['models/'+arm+'/learning_curve.png']=core.sha(folder/'learning_curve.png')
    for name,digest in files.items():
        checked_file(source,name,digest)
    fit_cfg={'threads':cfg['training']['threads_per_arm'],'max_epochs':cfg['training']['max_epochs']}
    for arm in cfg['arms']:
        if not driver.complete_fit(source/'models'/arm,staged,arm,fit_cfg,spec['inputs']['prior']['sha256']):
            raise core.TrialError('Posterior sorgente incompleto: '+arm)
    return files


def import_completed(source, destination, cfg, spec, active_job_ids):
    source=Path(source).resolve(strict=True)
    destination=Path(destination).resolve(strict=True)
    if cfg['recovery']['source_job'] in set(active_job_ids):
        raise core.TrialError('Job sorgente ancora attivo/in coda: recupero non avviato')
    if (destination==source or destination.is_relative_to(source) or source.is_relative_to(destination)):
        raise core.TrialError('Sorgente e destinazione non sono run separati')
    if any((destination/n).exists() for n in ('staged','models','TRAINING_RECUPERATO.json')):
        raise core.TrialError('Destinazione gia popolata: nessuna sovrascrittura')
    files=validate_source(source,cfg,spec)
    for name,digest in files.items():
        src=source/name
        dest=destination/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
        core.check(dest,digest)
    # Recheck source after copying; any concurrent change refuses submission.
    if validate_source(source,cfg,spec)!=files:
        raise core.TrialError('Sorgente cambiata durante il recupero')
    report={'source_run':str(source),'source_job':cfg['recovery']['source_job'],
            'new_run':str(destination),'imported_utc':core.utc(),
            'training_repeated':False,'source_modified':False,
            'source_job_not_active_in_squeue':True,'files':files}
    json_safe.write_json(destination/'TRAINING_RECUPERATO.json',report)
    return report
