from copy import deepcopy
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import signal
import sys
import tarfile
import time
import unittest
from unittest.mock import patch

import numpy as np

import cohort_task
import json_safe
import report_vicini
import task_pool
import testsupport
import verifica_vicini as v


class TargetedTest(unittest.TestCase):
    def setUp(self):
        self.root = testsupport.temporary_directory()
        self.output = self.root/"out"
        self.output.mkdir()
        self.spec = v.read(v.HERE/"PROTOCOLLO.json")

    def tearDown(self):
        testsupport.cleanup(self.root)

    def fixture(self):
        source = self.root/"source"
        source.mkdir()
        spec = deepcopy(self.spec)
        spec["source_run"] = str(source)
        spec["pinned_source_metadata"] = {}
        spec["source_frozen_sha256"] = {}
        spec["source_inputs"] = {}
        chosen, theta, seeds, batches = [], [], [], []
        for n, c in enumerate(spec["circuits"]):
            p = source/"cohort"/c["task"]
            p.mkdir(parents=True)
            identity = {"row_id": c["row_id"], "mode": c["source_mode"], "split": "train",
                "theta": [float(n+1)]*28, "random_seed": c["original_random_seed"],
                "batch_seed": c["original_batch_seed"]}
            raw, params = p/"simulation_raw.pickle", p/"params_input.pickle"
            if c["source_mode"] == "reuse":
                b = self.root/"B"/c["task"]
                b.mkdir(parents=True)
                raw, params = b/"simulation_raw.pickle", b/"params_input.pickle"
                c.update(raw_path=str(raw), params_path=str(params))
                identity.update(raw_path=str(raw), params_path=str(params))
            raw.write_bytes(b"rawfixture")
            params.write_bytes(b"paramsfixture")
            if c["source_mode"] == "reuse":
                c.update(raw_sha256=v.sha(raw), params_sha256=v.sha(params))
            analysis = {"state":"analyzed", "features": c["reference_features"],
                "feature_order":spec["feature_order"], "burst":{"anchored":c["reference_anchors"]}}
            json_safe.write_json(p/"analysis.json", analysis)
            json_safe.write_json(p/"identity_report.json", {"ok":True})
            json_safe.write_json(p/"identity.json", identity)
            json_safe.write_json(p/"status.json", {"state":"analyzed"})
            c["source_status_sha256"] = v.sha(p/"status.json")
            chosen.append({**identity, "task":c["task"], "features_csv":{"obsolete":999}})
            theta.append(identity["theta"]); seeds.append(identity["random_seed"]); batches.append(identity["batch_seed"])
            real = source/"real"/c["target"]["label"]
            real.mkdir(parents=True)
            json_safe.write_json(real/"block04.json", {"record":{"features":c["target"]["features"]}})
            np.savez_compressed(real/"block04_rate_trace.npz", t=np.arange(5.), rate=np.ones(5),
                                burst_times=np.array([1.]), burst_heights=np.array([1.]))
            c["real_block_sha256"] = v.sha(real/"block04.json")
        json_safe.write_json(source/"cohort/selection.json", {"chosen":chosen})
        staged = source/"staged_train.npz"
        np.savez_compressed(staged, theta=np.asarray(theta), row_id=[c["row_id"] for c in spec["circuits"]],
                            random_seed=seeds, batch_seed=batches)
        spec["source_inputs"]["staged/train.npz"] = {"path":str(staged), "sha256":v.sha(staged)}
        return spec

    def prepared(self):
        spec = self.fixture()
        return spec, v.prepare(self.output, spec, verify_science=False)

    def test_plan_exact_seeds_theta_and_pointer_origins(self):
        spec, plan = self.prepared()
        self.assertEqual(len(plan), 8)
        self.assertEqual(sum(x["identity"]["mode"] == "reuse" for x in plan), 2)
        for c in spec["circuits"]:
            rows = [x for x in plan if x["source_task"] == c["task"]]
            self.assertTrue(all(x["identity"]["theta"] == rows[0]["identity"]["theta"] for x in rows))
            self.assertEqual(rows[0]["identity"]["random_seed"], c["original_random_seed"])
            for i,row in enumerate(rows[1:]):
                self.assertEqual([row["identity"]["random_seed"],row["identity"]["batch_seed"]],spec["fresh_seed_pairs"][i])
                self.assertNotIn("raw_path", row["identity"])
        self.assertIn("source",plan[0]["identity"]["raw_path"])
        self.assertIn(str(self.root/"B"),plan[4]["identity"]["raw_path"])

    def test_changed_source_theta_seed_and_file_hash_are_rejected(self):
        spec = self.fixture()
        p = Path(spec["source_run"])/"cohort"/spec["circuits"][0]["task"] / "identity.json"
        original = v.read(p)
        for update in ({"theta":[99.]*28}, {"random_seed":3}, {"mode":"reuse"}):
            json_safe.write_json(p,{**original,**update})
            with self.assertRaises(v.ContractError):v.prepare(self.output,deepcopy(spec),False)
        json_safe.write_json(p, original)
        raw = Path(spec["circuits"][1]["raw_path"])
        raw.write_bytes(b"changed")
        with self.assertRaises(v.ContractError): v.prepare(self.output,deepcopy(spec),False)

    def test_reference_rejects_wrong_count_order_missing_and_drift(self):
        c = self.spec["circuits"][0]
        a = {"state":"analyzed", "features":c["reference_features"],
             "feature_order":self.spec["feature_order"],"burst":{"anchored":c["reference_anchors"]}}
        self.assertTrue(v.compare_reference(a,{"ok":True},c,self.spec)["ok"])
        for mode in ("count","order","missing","drift","identity"):
            b=deepcopy(a);identity={"ok":True}
            if mode=="count":b["burst"]["anchored"]+=1
            if mode=="order":b["feature_order"]=list(reversed(b["feature_order"]))
            if mode=="missing":b["features"].pop(self.spec["feature_order"][0])
            if mode=="drift":b["features"][self.spec["feature_order"][1]]*=1.01
            if mode=="identity":identity["ok"]=False
            self.assertFalse(v.compare_reference(b,identity,c,self.spec)["ok"],mode)

    def test_gate_failure_starts_no_fresh_task(self):
        spec, plan = self.prepared()
        groups=[]
        def group(output,tasks,*args):
            groups.append(tasks)
            return []
        with patch.object(v,"prepare",return_value=plan),patch.object(v,"run_group",side_effect=group):
            with self.assertRaises(v.ContractError):v.execute(self.output,spec,time.time()+100,lambda:False)
        self.assertEqual(len(groups),1)
        self.assertTrue(all(t["replica"]==0 for t in groups[0]))

    def test_execute_happy_path_includes_all_six_fresh_outcomes(self):
        spec,plan=self.prepared()
        def group(output,tasks,*args):
            for t in tasks:
                f=Path(output)/"tasks"/t["task"]
                c=next(c for c in spec["circuits"] if c["task"]==t["source_task"])
                state="analyzed" if t["replica"]==0 else "no_bursts_legitimate"
                json_safe.write_json(f/"status.json",{"state":state})
                json_safe.write_json(f/"analysis.json",{"state":state,"features":c["reference_features"],
                    "feature_order":spec["feature_order"],"burst":{"anchored":c["reference_anchors"]}})
                json_safe.write_json(f/"identity_report.json",{"ok":True})
        with patch.object(v,"prepare",return_value=plan),patch.object(v,"run_group",side_effect=group):
            self.assertEqual(v.execute(self.output,spec,time.time()+100,lambda:False),0)
        rows=report_vicini.collect(self.output,spec)
        self.assertEqual(len(rows),8)
        self.assertEqual(sum(r["state"]=="no_bursts_legitimate" for r in rows),6)

    def test_partial_report_keeps_eight_denominators_and_archives_on_plot_failure(self):
        json_safe.write_json(self.output/"plan.json",v.fallback_plan(self.spec))
        json_safe.write_json(self.output/"run_status.json",{"state":"failed_or_partial"})
        with patch.object(report_vicini,"plots",side_effect=RuntimeError("plotfixture")):
            rows=report_vicini.generate(self.output,self.spec)
        self.assertEqual(len(rows),8)
        self.assertTrue(all(r["state"]=="not_started" for r in rows))
        archive=report_vicini.archive(self.output)
        with tarfile.open(archive) as tar:
            names=tar.getnames()
        self.assertTrue(any(x.endswith("RISULTATI.csv") for x in names))
        self.assertTrue(any(x.endswith("figures_status.json") for x in names))
        self.assertFalse(any(x.endswith(".pickle") for x in names))

    def test_main_finalizes_preflight_error_and_preserves_exit_code(self):
        handlers={s:signal.getsignal(s) for s in (signal.SIGTERM,signal.SIGINT,getattr(signal,"SIGUSR1",signal.SIGTERM))}
        try:
            with redirect_stderr(io.StringIO()), \
                 patch.object(v,"execute",side_effect=v.ContractError("preflightfixture")), \
                 patch.object(report_vicini,"plots",return_value=[]):
                self.assertEqual(v.main(["--output",str(self.output)]),2)
        finally:
            for s,h in handlers.items():signal.signal(s,h)
        self.assertEqual(v.read(self.output/"run_status.json")["exit_code"],2)
        self.assertTrue((self.output/"report_verifica_vicini_pilota.tar.gz").is_file())
        self.assertFalse((self.output/"execution.lock").exists())

    def test_source_tree_untouched_by_prepare(self):
        spec=self.fixture();source=Path(spec["source_run"])
        before={str(p):v.sha(p) for p in source.rglob('*') if p.is_file()}
        v.prepare(self.output,spec,False)
        after={str(p):v.sha(p) for p in source.rglob('*') if p.is_file()}
        self.assertEqual(before,after)

    def test_timeout_and_stop_pool_are_explicit(self):
        command=lambda *args:[sys.executable,"-c","import time;time.sleep(10)"]
        result=task_pool.run_pool([("one",{})],command,self.output/"timeout",per_task_timeout=.2,
                                  poll_s=.03,grace_s=.05)
        self.assertEqual(result[0]["state"],"timeout")
        result=task_pool.run_pool([("two",{})],command,self.output/"stop",stop=lambda:True)
        self.assertEqual(result[0]["state"],"not_run_stop")

    def test_cooperative_stop_terminates_a_running_child(self):
        started=time.monotonic()
        command=lambda *args:[sys.executable,"-c","import time;time.sleep(10)"]
        result=task_pool.run_pool([("one",{})],command,self.output/"running_stop",
            stop=lambda:time.monotonic()-started>.2,poll_s=.03,grace_s=.05)
        self.assertEqual(result[0]["state"],"interrupted")
        self.assertLess(time.monotonic()-started,5.)

    def test_frozen_science_matches_manifest_and_original_pilot(self):
        for name,expected in self.spec["source_frozen_sha256"].items():
            self.assertEqual(v.sha(v.HERE/name),expected,name)


if __name__=="__main__":unittest.main(verbosity=2)
