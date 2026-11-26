"""Regressione del RecursionError nei report di identita Brian2 (fix2)."""
import json
from pathlib import Path
import unittest

import numpy as np

import json_safe
import testsupport


class QuantityLike(np.ndarray):
    """Riproduce il metodo che mantiene le unita anche per scalari 0-d."""
    def __new__(cls, values, dim="s"):
        result = np.asarray(values).view(cls)
        result.dim = dim
        return result

    def tolist(self):
        # Il serializzatore non deve mai invocare questo metodo.
        raise AssertionError("Chiamato tolist della sottoclasse con unita")


class ArrayLike(np.ndarray):
    def tolist(self):
        raise AssertionError("Chiamato tolist della sottoclasse NumPy")


class QuantityJsonTest(unittest.TestCase):
    def test_scalar_quantity_has_numeric_si_value_and_dimension(self):
        result = json.loads(json_safe.dumps({"sim_time": QuantityLike(200.1)}))
        self.assertEqual(result["sim_time"], {
            "kind": "quantity", "value": 200.1, "unit": "SI", "dim": "s"})

    def test_nested_vector_quantity_preserves_shape_and_dimension(self):
        result = json.loads(json_safe.dumps({"nested": [QuantityLike(
            [[0.001, 0.002], [0.003, 0.004]], "V")]}))
        quantity = result["nested"][0]
        self.assertEqual(quantity["value"], [[0.001, 0.002], [0.003, 0.004]])
        self.assertEqual(quantity["dim"], "V")

    def test_non_finite_quantity_values_are_missing_with_explicit_paths(self):
        result = json.loads(json_safe.dumps({"v": QuantityLike(
            [np.nan, np.inf, -np.inf], "V")}))
        self.assertEqual(result["v"]["value"], [None, None, None])
        fields = result["non_finite_fields"]
        self.assertEqual(fields["count"], 3)
        self.assertEqual(fields["by_kind"], {"nan": 1, "inf": 1, "-inf": 1})
        self.assertEqual([item["path"] for item in fields["paths"]],
                         ["$.v.value[0]", "$.v.value[1]", "$.v.value[2]"])

    def test_ordinary_arrays_and_scalars_keep_the_original_schema(self):
        result = json.loads(json_safe.dumps({
            "a": np.asarray([[1, 2]]), "s": np.asarray(3.5),
            "b": np.bool_(True), "i": np.int64(8),
            "subclass": np.asarray([4.0, 5.0]).view(ArrayLike)}))
        self.assertEqual(result, {"a": [[1, 2]], "s": 3.5, "b": True,
                                  "i": 8, "subclass": [4.0, 5.0]})

    def test_atomic_identity_report_roundtrip(self):
        root = testsupport.temporary_directory()
        try:
            path = Path(root) / "identity_report.json"
            json_safe.write_json(path, {"ok": True, "expected_seeds": {
                "sim_time": QuantityLike(200.1), "random_seed": np.int64(123)}})
            result = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(result["expected_seeds"]["sim_time"]["value"], 200.1)
            self.assertTrue(result["ok"])
            self.assertFalse(path.with_name(path.name + ".tmp").exists())
        finally:
            testsupport.cleanup(root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
