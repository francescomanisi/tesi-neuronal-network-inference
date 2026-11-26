import copy
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import filtro_v43 as fv
import misura_filtro as mf
import run_confronto as rc
import report_filtro
import run_lock
import lancia
from controlli_sintetici import toy_blocks, generate


def event(t, scale='breve', start=None, end=None, p=3.):
    return dict(peak_s=t, scale=scale, start_s=t-.15 if start is None else start,
                end_s=t+.15 if end is None else end, P=p, marker='baseline_record')


def detection(events):
    return dict(events=events, summary=dict(events=len(events), short_events=sum(e['scale']=='breve' for e in events),
                                           long_added=sum(e['scale']=='lunga' for e in events)))


class TemporaryWorkspace:
    def temporary(self):
        root = os.environ.get('PILOTA_TEST_TMP')
        if root: Path(root).mkdir(parents=True, exist_ok=True)
        t = tempfile.TemporaryDirectory(prefix='v43_filter_', dir=root)
        self.addCleanup(t.cleanup)
        return Path(t.name)


class Contracts(TemporaryWorkspace,unittest.TestCase):
    def test_strict_subset_preserves_original_record(self):
        a, b, c = event(2.05), event(5.05), event(8.05)
        base = detection([a,b]);revised = detection([dict(b,P=.7),c])
        before = copy.deepcopy(base)
        out = fv.veto(base,revised)
        self.assertEqual(out['events'],[b]);self.assertEqual(out['veto']['n_new_ignored'],1)
        self.assertEqual(base,before)
        out['events'][0]['P']=99
        self.assertEqual(base,before)

    def test_overlap_close_time_different_support_or_scale_is_not_identity(self):
        a=event(2.05)
        for b in (event(2.15),event(2.05,scale='lunga'),event(2.05,start=1.7)):
            self.assertEqual(fv.veto(detection([a]),detection([b]))['events'],[])

    def test_removed_short_event_does_not_trigger_long_rescue(self):
        a=event(10.05);long=event(10.05,'lunga',8.,12.)
        out=fv.veto(detection([a]),detection([long]))
        self.assertEqual(out['summary']['events'],0)
        self.assertEqual(out['summary']['long_added'],0)

    def test_duplicate_identity_fails_closed(self):
        a=event(2.05)
        with self.assertRaises(ValueError):fv.veto(detection([a,a]),detection([a]))

    def test_duplicate_anchor_owner_is_not_reassigned(self):
        a,b,c=event(2.05),event(3.05),event(8.05)
        def anchor_fn(events,*_):return [50 if events[0]['peak_s']<4 else 80],[]
        owners,rejections=fv.baseline_owners([a,b,c],[50,80],[],1,1,[],anchor_fn)
        self.assertEqual(owners,{50:0,80:2});self.assertEqual(len(rejections),1)
        self.assertEqual(fv.filtered_anchor_indices([a,b,c],[b,c],owners),[80])
        with self.assertRaises(ValueError):fv.baseline_owners([a],[999],[],1,1,[],anchor_fn)

    def test_truth_matching_maximizes_one_to_one_hits(self):
        # Nearest-first would match .4 -> .3 and miss 0 -> .3.
        m=fv.match_one_to_one([0.,.4],[event(.3),event(.7)],.35)
        self.assertEqual((m['tp'],m['fp'],m['fn']),(2,0,0))
        m=fv.match_one_to_one([0.,.4],[event(.2,start=-.1,end=.5)],.1,True)
        self.assertEqual((m['tp'],m['fp'],m['fn']),(1,0,1))
        # Nested intervals require a crossing assignment, not chronological DP.
        m=fv.match_one_to_one([.3,.8],[event(.2,start=0.,end=1.),event(.5,start=.25,end=.55)],0.,True)
        self.assertEqual((m['tp'],m['fp'],m['fn']),(2,0,0))

    def test_empty_truth_and_empty_detections_are_not_hidden(self):
        self.assertEqual(fv.match_one_to_one([],[event(1.)])['fp'],1)
        self.assertEqual(fv.match_one_to_one([1.,2.],[])['fn'],2)
        self.assertIsNone(fv.match_one_to_one([],[])['precision'])

    def test_uncertain_and_count_only_annotations_not_false_zero(self):
        item=dict(task='test',windows=[dict(id='A',group='dev',a=0.,b=20.,truth=[],count_only=True),
                                      dict(id='B',group='dev',a=0.,b=20.,truth=[],count_only=False,uncertain_regions=[[5.,8.]])])
        rows=rc.score_windows(item,dict(v42=detection([event(6.05)])))
        self.assertFalse(rows[0]['scored']);self.assertNotIn('fp',rows[0])
        self.assertEqual(rows[1]['fp'],0)

    def test_reference_same_count_wrong_times_is_rejected(self):
        rec=dict(state='measured',burst=dict(anchored=2,times_s=[2.,4.],heights=[3.,4.]),
                 features=dict(burst_interval_cv=.2),detection=dict(P_threshold_short=1.,P_threshold_long=.8))
        tol=dict(rtol=1e-8,atol=1e-10,burst_times_atol_s=1e-9)
        self.assertTrue(mf.compare_reference(rec,copy.deepcopy(rec),tol)['ok'])
        ref=copy.deepcopy(rec);ref['burst']['times_s'][1]=5.
        self.assertFalse(mf.compare_reference(rec,ref,tol)['ok'])

    def test_analysis_file_cannot_hide_late_worker_failure(self):
        run=self.temporary();folder=run/'tasks'/'case';folder.mkdir(parents=True)
        rc.write(folder/'analysis.json',dict(reproduction_ok=True))
        rc.write(folder/'status.json',dict(state='technical_failure'))
        self.assertFalse(rc.successful_task(run,'case',dict(state='ok')))
        rc.write(folder/'status.json',dict(state='analyzed'))
        self.assertFalse(rc.successful_task(run,'case',dict(state='failed')))
        self.assertTrue(rc.successful_task(run,'case',dict(state='ok')))

    def test_long_and_nearby_control_generation_is_reproducible(self):
        for family,n in [('burst_long',5),('burst_close',10),('null_drift',0),('null_blocks',0),('null_single_channel',0)]:
            item=dict(family=family,seed=20261021,duration_s=200.1)
            a,t,_=generate(item);b,u,_=generate(item)
            self.assertTrue(np.array_equal(a,b));self.assertEqual(t,u);self.assertEqual(len(t),n)
            self.assertEqual(a.shape,(200,2001))

    def test_preflight_error_releases_lock_and_records_failure(self):
        run=self.temporary()
        with patch.object(rc,'code_checks',side_effect=ValueError('test failure')), patch.object(rc.traceback,'print_exc'), \
             patch.object(report_filtro,'generate'),patch.object(report_filtro,'archive'):
            self.assertEqual(rc.run_pipeline(run),2)
        self.assertFalse((run/'execution.lock').exists())
        self.assertEqual(rc.read(run/'run_status.json')['state'],'failed')

    def test_failed_preliminary_tests_are_explicit_in_report(self):
        run=self.temporary()
        with patch.object(rc.sys,'argv',['run_confronto.py','preflight-failed','--run',str(run),
                                         '--phase','tests','--exit-code','1']),patch.object(rc.sys,'stderr'):
            self.assertEqual(rc.main(),1)
        status=rc.read(run/'run_status.json')
        self.assertEqual(status['state'],'preflight_failed');self.assertEqual(status['phase'],'tests')
        report_filtro.generate(run,rc.read(Path(__file__).parent/'PROTOCOLLO.json'))
        self.assertIn('Test preliminari falliti: analisi non avviata',(run/'APRI_QUI.html').read_text(encoding='utf8'))

    def test_busy_run_cannot_be_finalized_or_changed(self):
        run=self.temporary();lock=run_lock.acquire(run,'test')
        try:
            # Frozen lock is used on POSIX HPC. On Windows os.kill(pid, 0) is a
            # console control event, so never use that liveness probe in QA.
            with patch.object(run_lock,'process_alive',return_value=True), patch.object(report_filtro,'generate') as report:
                self.assertEqual(rc.run_pipeline(run),75)
                report.assert_not_called()
            self.assertTrue(run_lock.owner(run,lock['token']))
        finally:run_lock.release(run,lock['token'])

    def run_stub_pipeline(self, fail_first=False,fail_calibration=False):
        root=self.temporary();package=root/'code';package.mkdir();run=root/'run';run.mkdir()
        spec=rc.read(Path(__file__).parent/'PROTOCOLLO.json')
        spec['tasks']=[next(t for t in spec['tasks'] if t['type']=='native'),
                       next(t for t in spec['tasks'] if t['type']=='synthetic')]
        spec['calibration_tasks']=spec['calibration_tasks'][:1]
        rc.write(package/'PROTOCOLLO.json',spec)
        calls=[]
        def pool(tasks,*args,**kwargs):
            calls.append([t[0] for t in tasks]);results=[]
            for task,item in tasks:
                folder=run/'tasks'/task;folder.mkdir(parents=True)
                if item['type']=='calibration':
                    if fail_calibration:
                        rc.write(folder/'status.json',dict(state='technical_failure'))
                        results.append(dict(task=task,state='failed',returncode=2));continue
                    rc.write(folder/'context_candidates.json',{})
                    rc.write(folder/'status.json',dict(state='calibrated_record'))
                    results.append(dict(task=task,state='ok',returncode=0));continue
                rc.write(folder/'analysis.json',dict(reproduction_ok=True))
                rc.write(folder/'status.json',dict(state='technical_failure' if fail_first else 'analyzed'))
                results.append(dict(task=task,state='failed' if fail_first else 'ok',returncode=2 if fail_first else 0))
            return results  # actual frozen task_pool interface
        import detector_contesto as dc
        with patch.object(rc,'HERE',package),patch.object(rc,'code_checks',return_value={}),patch.object(dc,'calibrate',return_value=spec['calibration_reference']), \
             patch.object(rc.task_pool,'run_pool',side_effect=pool), \
             patch.object(report_filtro,'generate'),patch.object(report_filtro,'archive'),patch.object(rc.traceback,'print_exc'):
            result=rc.run_pipeline(run)
        return result,calls,rc.read(run/'run_status.json')

    def test_controller_accepts_pool_list_and_runs_controls_after_native_gate(self):
        result,calls,status=self.run_stub_pipeline()
        self.assertEqual(result,0);self.assertEqual(len(calls),3)
        self.assertEqual(status['state'],'complete')

    def test_failed_native_gate_does_not_run_controls(self):
        result,calls,status=self.run_stub_pipeline(True)
        self.assertEqual(result,2);self.assertEqual(len(calls),2)
        self.assertEqual(status['state'],'failed')

    def test_failed_calibration_cannot_start_main_analysis(self):
        result,calls,status=self.run_stub_pipeline(fail_calibration=True)
        self.assertEqual(result,2);self.assertEqual(len(calls),1)
        self.assertEqual(status['state'],'failed')

    def test_empty_failure_report_contains_full_census_and_archive(self):
        run=self.temporary();spec=rc.read(Path(__file__).parent/'PROTOCOLLO.json')
        report_filtro.generate(run,spec)
        with (run/'CENSIMENTO.csv').open(encoding='utf8') as f:
            self.assertEqual(len(list(csv.DictReader(f))),165)
        self.assertFalse(rc.read(run/'summary.json')['reproduction_gate_ok'])
        self.assertIn('INCOMPLETO',(run/'APRI_QUI.html').read_text(encoding='utf8'))
        dest=report_filtro.archive(run,spec)
        self.assertGreater(dest.stat().st_size,100)

    def test_slurm_uses_single_compute_job_and_frozen_environment(self):
        spec=rc.read(Path(__file__).parent/'PROTOCOLLO.json')
        cmd=lancia.command(spec,Path('/scratch/run'))
        self.assertEqual(cmd[0],'sbatch');self.assertEqual(cmd.count('sbatch'),1)
        self.assertIn('--cpus-per-task=8',cmd)
        shell=(Path(__file__).parent/'lancio.slurm').read_text()
        self.assertIn('worker', (Path(__file__).parent/'run_confronto.py').read_text())
        self.assertIn('env_automind/bin/python',shell)
        self.assertNotIn('pip install',shell)


class FullNumpyRegression(TemporaryWorkspace,unittest.TestCase):
    def test_native_plot_duration_without_hpc_dependencies(self):
        from report_contesto import context_window
        self.assertEqual(context_window(dict(duration_s=200.1)),(0.,200.1))
        self.assertEqual(context_window(dict(duration_s=1800.),(800.,820.)),(800.,820.))
        with self.assertRaises(ValueError):context_window(dict(duration_s=200.1),(0,201))

    def test_real_plotting_without_mk1(self):
        # Keep graph coverage separate from the MK1/HPC-only test: otherwise
        # missing scientific dependencies hide ordinary Python/data-contract bugs.
        import importlib.util
        if importlib.util.find_spec('matplotlib') is None:self.skipTest('Matplotlib not available in this interpreter')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import detector_v2,detector_contesto as dc
        from report_contesto import context_figure
        spec=rc.read(Path(__file__).parent/'PROTOCOLLO.json')
        item=next(t for t in spec['tasks'] if t['task']=='reale_sara_glut')
        self.assertNotIn('duration_s',item)  # Actual native metadata contract.
        with np.load(Path(__file__).parent/spec['targets']['sara_glut']['spikes_file'],allow_pickle=False) as z:
            trains=[z[k] for k in z.files]
        duration=spec['targets']['sara_glut']['duration_s']
        counts=detector_v2.bin_counts(trains,duration,.1)
        detections,candidates,arrays=fv.detect_counts(counts,duration)
        raw=dc.inspect(counts,duration);context=dc.apply(raw,spec['calibration_reference'])
        run=self.temporary();folder=run/'tasks'/item['task'];folder.mkdir(parents=True);(run/'FIGURE').mkdir()
        arrays.update(raw['arrays'],fired=(counts>0).astype(np.uint8))
        np.savez_compressed(folder/'traces.npz',**arrays)
        rc.write(folder/'native_events.json',{v:dict(events=r['events']) for v,r in dict(detections,contesto_v1=context).items()})
        rc.write(folder/'candidate_scores.json',candidates)
        rc.write(folder/'context_candidates.json',{k:v for k,v in raw.items() if k!='arrays'})
        rc.write(run/'calibration_model.json',spec['calibration_reference'])
        names=[report_filtro.figure(run,item,dict(duration_s=duration,truth=None),plt),
               report_filtro.score_figure(run,item,plt),context_figure(run,item,plt)]
        for name in names:
            self.assertIsNotNone(name)
            self.assertGreater((run/'FIGURE'/name).stat().st_size,1000)
            self.assertEqual((run/'FIGURE'/name).read_bytes()[:8],b'\x89PNG\r\n\x1a\n')

    def test_workspace_available_before_hpc_dependencies(self):
        # This path must run on the PC too, before any HPC-only skip can hide
        # an absent helper. It exercises the failing setup from job147877.
        run=self.temporary();folder=run/'tasks'/'local';folder.mkdir(parents=True)
        (run/'FIGURE').mkdir()
        np.savez_compressed(folder/'traces.npz',fired=np.zeros((2,3),dtype=np.uint8))
        with np.load(folder/'traces.npz',allow_pickle=False) as z:
            self.assertEqual(z['fired'].shape,(2,3))
        self.assertTrue((run/'FIGURE').is_dir())

    def test_known_toy_and_no_new_native_events(self):
        counts,truth,_=toy_blocks(100)
        results,candidates,arrays=fv.detect_counts(counts,200.1)
        self.assertEqual(len(results['v42']['events']),28)
        self.assertEqual(len(results['v43']['events']),13)
        filtered=results['v43_filtro']['events']
        self.assertTrue(set(fv.index_events(filtered)).issubset(fv.index_events(results['v42']['events'])))
        self.assertEqual(fv.match_one_to_one(truth,filtered,.5)['tp'],len(truth))
        self.assertTrue(all(r['P43']<=r['P42']+1e-10 for r in candidates))
        self.assertTrue(all(not r['kept_by_filter'] or r['selected42'] for r in candidates))
        self.assertEqual(arrays['occ'].shape,(2001,))
        print('Known toy seed100: v42=%d, v43=%d, filtro=%d, known_found=%d/%d' % (
            len(results['v42']['events']),len(results['v43']['events']),len(filtered),
            fv.match_one_to_one(truth,filtered,.5)['tp'],len(truth)))

    def test_hpc_real_measurement_and_baseline_owned_anchors(self):
        spec=rc.read(Path(__file__).parent/'PROTOCOLLO.json')
        if not Path(spec['inputs']['mk1_options']['path']).is_file():
            self.skipTest('Integrazione MK1/SciPy/Brian2 eseguita nel job HPC, opzioni non presenti sul PC')
        item=next(t for t in spec['tasks'] if t['task']=='reale_sara_glut')
        trains,duration,_=rc.load_native(item,spec)
        import detector_v2
        counts=detector_v2.bin_counts(trains,duration,.1)
        detections,candidates,arrays=fv.detect_counts(counts,duration,diagnostics=True)
        records,traces,_,mapping=mf.measure(trains,spec['spike_fs_hz'],duration,
                                           spec['inputs']['mk1_options']['path'],detections,spec['targets'])
        for v in ('v42','v43'):
            self.assertTrue(mf.compare_reference(records[v],item['references'][v],spec['reproduction_tolerance'])['ok'])
        self.assertTrue(mapping['anchor_subset_verified'])
        self.assertTrue(set(traces['v43_filtro']['burst_times']).issubset(traces['v42']['burst_times']))
        self.assertTrue(np.array_equal(traces['v43_filtro']['rate'],traces['v42']['rate']))
        baseline=dict(zip(traces['v42']['burst_times'],traces['v42']['burst_heights']))
        for t,h in zip(traces['v43_filtro']['burst_times'],traces['v43_filtro']['burst_heights']):
            self.assertEqual(h,baseline[t])
        import detector_contesto as dc
        context=dc.apply(dc.inspect(counts,duration),spec['calibration_reference'])
        record,trace,_=mf.measure_context(trains,spec['spike_fs_hz'],duration,
            spec['inputs']['mk1_options']['path'],context,spec['targets'],(traces['v42']['t'],traces['v42']['rate']))
        self.assertTrue(np.array_equal(trace['rate'],traces['v42']['rate']))
        self.assertEqual(record['detection']['context_total'],len(context['events']))
        # Actual production plotting API is smoke-tested on compute before the
        # main run. Local PC lacks MK1/SciPy/Matplotlib: no fake success there.
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from report_contesto import context_figure
        run=self.temporary();folder=run/'tasks'/item['task'];folder.mkdir(parents=True);(run/'FIGURE').mkdir()
        raw=dc.inspect(counts,duration)
        arrays.update(raw['arrays'],fired=(counts>0).astype(np.uint8),rate_t=trace['t'],rate=trace['rate'])
        arrays.update({'anchors_'+v:traces[v]['burst_times'] for v in fv.VERSIONS})
        arrays['anchors_contesto_v1']=trace['burst_times']
        np.savez_compressed(folder/'traces.npz',**arrays)
        rc.write(folder/'native_events.json',dict(detections,contesto_v1=context))
        rc.write(folder/'candidate_scores.json',candidates)
        rc.write(folder/'context_candidates.json',{k:v for k,v in raw.items() if k!='arrays'})
        rc.write(run/'calibration_model.json',spec['calibration_reference'])
        names=[report_filtro.figure(run,item,dict(duration_s=duration,truth=None),plt),
               report_filtro.score_figure(run,item,plt),context_figure(run,item,plt)]
        for name in names:
            self.assertIsNotNone(name)
            self.assertGreater((run/'FIGURE'/name).stat().st_size,1000)
            self.assertEqual((run/'FIGURE'/name).read_bytes()[:8],b'\x89PNG\r\n\x1a\n')


if __name__=='__main__':unittest.main()
