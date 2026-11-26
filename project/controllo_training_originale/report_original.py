import json,sys,tarfile
from pathlib import Path


def collect(root):
 def read(n):return json.loads((root/n).read_text()) if (root/n).exists() else {}
 status=read('run_status.json');joint=read('joint_results.json');decision=read('decision.json')
 lines=['# Controllo training originale','',f"Stato: {status.get('state','incompleto')}",f"Esito: {decision.get('state','nessuna conclusione')}",'',
  'Il confronto riguarda sei statistiche aggregate, non il profilo completo del burst. Nessuna simulazione o nuovo training. Heldout escluso dalla selezione.',
  'Il riferimento e analizzato a 200.1 s con compute_summary_features e configurazione di analisi fornita nel pacchetto heldout. La corrispondenza di questa configurazione con tutti i batch del training resta da documentare.',
  '', 'Conteggi: '+json.dumps(joint.get('counts',{})), '', '| Criterio | Timing | Morfologia | Insieme |','|---|---:|---:|---:|']
 for name,g in joint.get('gates',{}).items():lines.append(f"| {name} | {g['timing']} | {g['morphology']} | {g['joint']} |")
 lines+=['','I criteri sono tolleranze esplorative fissate prima del controllo, non test di equivalenza biologica. La shortlist include anche controlli e righe vicine che possono non superare i limiti.',
  'Se esistono corrispondenze congiunte: verificare modello, prior, parametri fissi e procedura originale, poi valutare una piccola risimulazione per controllare la forma. Non addestrare automaticamente un nuovo posterior.',
  'Se mancano corrispondenze: esaminare gli scostamenti, la sensibilita alle tolleranze e la provenienza. Non e una prova di impossibilita del modello.',
  'I campi legacy target_250s di training_statistics.json contengono qui il target a 200.1 s: il significato e dichiarato nel report e nel protocollo.',
  'Lettura streaming del CSV completo; quantili approssimati su reservoir di 5000 righe. Conteggi e min/max esatti sulle righe lette.',
  f"Input modificati: {status.get('changed_inputs',[])}",f"Errore: {status.get('exception','nessuno')}"]
 (root/'RAPPORTO.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 archive=root/'report_training_originale_da_condividere.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for f in sorted(root.rglob('*')):
   if f.is_file() and not f.is_symlink() and f!=archive and '__pycache__' not in f.parts and 'matplotlib_cache' not in f.parts and f.stat().st_size<30*1024**2:
    tar.add(f,arcname='report_training_originale/'+f.relative_to(root).as_posix())
 print('Report: '+str(archive))


if __name__=='__main__':collect(Path(sys.argv[1]))
