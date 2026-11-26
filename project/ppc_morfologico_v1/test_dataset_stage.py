"""Test dello staging in streaming con un CSV sintetico piccolo in uno ZIP."""
import csv
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dataset_stage  # noqa: E402
import feature_contract as fc  # noqa: E402

MEMBER = "training/synthetic.csv"


def base_row():
    row = {"params_analysis.early_stopped": "False", "params_settings.sim_time": "200.1",
           "burst_num": "5", "params_settings.batch_seed": "1", "params_settings.random_seed": "11"}
    for index, name in enumerate(fc.THETA_NAMES):
        row[name] = str(0.5 + index * 0.25)
    row.update({"burst_interval_mean": "24.4", "burst_interval_cv": "0.2",
                "burst_width_mean": "1.5", "burst_offset_time_mean": "1.4",
                "burst_mean_fr_mean": "0.31", "burst_numsubpeaks_mean": "2.0"})
    return row


def build_csv(path):
    rows = []
    rows.append(base_row())                                  # accettata
    row = base_row(); row["params_analysis.early_stopped"] = "True"
    rows.append(row)                                         # early stop
    row = base_row(); row["params_settings.sim_time"] = "150.0"
    rows.append(row)                                         # durata
    row = base_row(); row["burst_num"] = "2"
    rows.append(row)                                         # pochi burst
    row = base_row(); row["params_Epop.C"] = "nan"
    rows.append(row)                                         # parametro non finito
    row = base_row(); row["burst_mean_fr_mean"] = "1.5"
    rows.append(row)                                         # fuori dominio
    row = base_row(); row["burst_numsubpeaks_mean"] = "nan"
    rows.append(row)                                         # feature non finita
    row = base_row(); row["params_analysis.early_stopped"] = ""
    rows.append(row)                                         # stato early stop ignoto
    rows.append(base_row())                                  # stesso circuito (stesso theta)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fc.REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


class TestStaging(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.csv = self.root / "synthetic.csv"
        build_csv(self.csv)
        self.zip = self.root / "training.zip"
        with zipfile.ZipFile(self.zip, "w") as archive:
            archive.write(self.csv, MEMBER)
        self.out = self.root / "staged"

    def tearDown(self):
        self.tmp.cleanup()

    def test_streaming_qc_and_grouping(self):
        report = dataset_stage.stage(self.zip, MEMBER, self.out)
        counts = report["counts"]
        self.assertEqual(counts["rows_total"], 9)
        self.assertEqual(counts["rows_accepted"], 2)
        for reason in dataset_stage.REASONS:
            self.assertEqual(counts[reason], 1, reason)
        self.assertTrue(report["target_used"] is False)
        self.assertTrue(report["split_rule"]["same_circuit_same_split"])
        self.assertEqual(report["split_rule"]["group_overlap"], 0)
        rows = sum(block["rows"] for block in report["splits"].values())
        self.assertEqual(rows, 2)
        populated = [name for name, block in report["splits"].items() if block["rows"]]
        self.assertEqual(len(populated), 1)
        self.assertEqual(report["splits"][populated[0]]["groups"], 1)
        with np.load(self.out / (populated[0] + ".npz")) as data:
            self.assertEqual(data["theta"].shape, (2, fc.THETA_DIM))
            self.assertEqual(data["features"].shape, (2, 6))
            self.assertEqual(len(set(data["group_id"].tolist())), 1)
            self.assertTrue(np.isfinite(data["theta"]).all())

    def test_schema_and_target_free_reports(self):
        with zipfile.ZipFile(self.root / "missing.zip", "w") as archive:
            archive.writestr(MEMBER, "burst_interval_mean,other\n1,2\n")
        with self.assertRaises(dataset_stage.StageError):
            dataset_stage.stage(self.root / "missing.zip", MEMBER, self.root / "staged2")

    def test_second_run_on_populated_directory_is_refused(self):
        dataset_stage.stage(self.zip, MEMBER, self.out)
        with self.assertRaises(dataset_stage.StageError):
            dataset_stage.stage(self.zip, MEMBER, self.out)
        header = json.loads((self.out / "header.json").read_text())
        self.assertEqual(header["columns_used"], fc.REQUIRED_COLUMNS)

    def test_expected_csv_bytes_mismatch(self):
        with self.assertRaises(dataset_stage.StageError):
            dataset_stage.stage(self.zip, MEMBER, self.root / "staged3",
                                expected_csv_bytes=1)


if __name__ == "__main__":
    unittest.main()
