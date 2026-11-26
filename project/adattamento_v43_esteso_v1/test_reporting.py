"""Real report/launcher regression tests, no external scheduler calls."""
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import tempfile
import tarfile
import unittest
from unittest.mock import patch
import contratto5 as c5
import driver_compare as driver
import json_safe
import lancia_confronto
import native_core as core
import report5

class ReportContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='v43_report_',dir=os.environ.get('COMPARE_TEST_ROOT'))
        self.root=Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()

    def test_no_candidate_is_fabricated_in_paired_page(self):
        spec,cfg=driver.configuration()
        text=report5.paired_pages(self.root,spec,cfg)
        self.assertIn('AFFIANCATO_sara_glut_prima_dopo_v43.html',text)
        page=(self.root/'AFFIANCATO_sara_glut_prima_dopo_v43.html').read_text()
        self.assertIn('non necessariamente lo stesso circuito',page)
        self.assertIn('Nessun candidato valido',page)
        self.assertNotIn('<img',page)


    def test_resume_does_not_count_or_export_stale_rank_images(self):
        spec,cfg=driver.configuration()
        json_safe.write_json(self.root/'code/JOB_ALTEZZA.json',cfg)
        json_safe.write_json(self.root/'run_status.json',dict(state='failed_or_partial',exit_code=2))
        stale=self.root/'targets/sara_glut/arms/official_v43/GALLERIA_TOP10/rango_vecchio.png'
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b'TECHNICAL OLD FIXTURE'*100)
        with patch.object(report5,'comparison_figure',return_value=None):
            report5.generate(self.root,spec,cfg)
        figures=core.read(self.root/'figure_status.json')
        self.assertEqual(figures['errors'],[])
        self.assertEqual(figures['expected_gallery_png'],0)
        self.assertEqual(figures['unreferenced_old_gallery_png'],1)
        report5.archive(self.root,cfg)
        with tarfile.open(self.root/cfg['archive_name']) as archive:
            self.assertFalse(any(n.endswith('rango_vecchio.png') for n in archive.getnames()))
        self.assertTrue(stale.is_file())


    def test_silent_missing_figures_cannot_report_success(self):
        spec,cfg=driver.configuration()
        json_safe.write_json(self.root/'run_status.json',dict(state='complete',exit_code=0))
        real=dict(zip(c5.FEATURES_5,[10.,.3,.4,.2,4.]))
        row=dict(candidate=1,fit_rank=1,fit_rank_D5=1,state='analyzed',identity_ok=True,
            task='circuito01_seme1',D4=0.,D5=0.,height_ratio_sim_over_real=1.,
            sim_CV_after20=.3,real_CV_after20=.3,sim_n_after20=10,real_n_after20=10)
        row.update({'sim_'+n:v for n,v in real.items()})
        with patch.object(report5,'collect',return_value=([row],[row],real)), \
             patch.object(report5,'comparison_figure',return_value=None), \
             patch.object(report5,'render',return_value='<p>artificial missing-render fixture</p>'), \
             patch.object(report5,'cross_reference'):
            report5.generate(self.root,spec,cfg)
        self.assertEqual(core.read(self.root/'run_status.json')['exit_code'],2)
        self.assertEqual(core.read(self.root/'run_status.json')['state'],'failed_or_partial')
        self.assertIn('REPORT INCOMPLETO',(self.root/'APRI_QUI.html').read_text())
        self.assertNotIn('Stato job: complete',(self.root/'APRI_QUI.html').read_text())


    def test_launcher_submits_exactly_one_job_and_refuses_duplicate_name(self):
        spec,cfg=driver.configuration()
        spec,cfg=deepcopy(spec),deepcopy(cfg)
        cfg['base']=str(self.root/'base')
        cfg['source_run']=str(self.root/'source')
        for relative in cfg['source_pins']:
            path=Path(cfg['source_run'])/relative
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b'fixture source - not executed')
            cfg['source_pins'][relative]=core.sha(path)
        for name,item in spec['inputs'].items():
            path=self.root/(name+'.fixture')
            path.write_bytes(b'fixture input - not deserialized')
            item.update(path=str(path),sha256=core.sha(path))
        path=self.root/'training.zip'; path.write_bytes(b'TECHNICAL FIXTURE, NOT OPENED')
        cfg['training_table']['zip']=str(path)
        calls=[]
        def launch(command,**kwargs):
            calls.append(command)
            if command[0]=='squeue':return subprocess.CompletedProcess(command,0,'','')
            self.assertEqual(command[0],'sbatch')
            return subprocess.CompletedProcess(command,0,'900001\n','')
        with patch.object(driver,'configuration',return_value=(spec,cfg)), \
             patch.object(lancia_confronto.subprocess,'run',side_effect=launch):
            self.assertEqual(lancia_confronto.main([]),0)
        commands=[c for c in calls if c[0]=='sbatch']
        self.assertEqual(len(commands),1)
        self.assertIn('--cpus-per-task=16',commands[0])
        self.assertEqual(len(list((Path(cfg['base'])/cfg['run_parent']).glob('*/LAUNCH_JOB_ID.txt'))),1)
        with patch.object(driver,'configuration',return_value=(spec,cfg)), \
             patch.object(lancia_confronto.subprocess,'run',return_value=
                subprocess.CompletedProcess(['squeue'],0,cfg['job_name']+'\n','')) as run:
            self.assertEqual(lancia_confronto.main([]),2)
        self.assertEqual(run.call_count,1)

