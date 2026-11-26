"""Doppi di test (nessun torch/sbi reale richiesto) usati dai test offline.

Non e un modulo di test: il nome non corrisponde al pattern `test_*.py` di
`unittest discover`. Serve a esercitare la logica reale (controllo ufficiale,
controllo dei campioni) senza installare torch in questo ambiente.
"""
import numpy as np


class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.array(self.array, dtype=float)

    def __array__(self, dtype=None):
        return np.asarray(self.array, dtype=dtype)


class FakeTorch:
    """Sottoinsieme minimo di torch usato da official_control/sample_export."""

    float32 = "float32"

    def __init__(self):
        self.calls = []

    def as_tensor(self, array, dtype=None):  # noqa: D401
        self.calls.append(("as_tensor", np.asarray(array).shape))
        return FakeTensor(array)

    def tensor(self, array, dtype=None):
        self.calls.append(("tensor", np.asarray(array).shape))
        return FakeTensor(array)

    def manual_seed(self, seed):
        np.random.seed(int(seed))

    def no_grad(self):
        class _Ctx:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False
        return _Ctx()

    def zeros(self, *shape):
        return FakeTensor(np.zeros(shape))

    def ones(self, *shape):
        return FakeTensor(np.ones(shape))

    def get_rng_state(self):
        return "fake-rng"


class RecordingStandardizer:
    """Standardizzatore finto che REGISTRA cosa riceve (nessuno standardizzatore nuovo)."""

    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=float)
        self.std = np.asarray(std, dtype=float)
        self.seen = []

    def __call__(self, tensor):
        values = np.asarray(tensor.detach().cpu().numpy(), dtype=float)
        self.seen.append(values.copy())
        return FakeTensor((values - self.mean) / self.std)


def official_transforms():
    return {
        "burst_interval_mean": [[0.01, None], True],
        "burst_interval_cv": [[0.0001, None], True],
        "burst_width_mean": [[0.0001, None], True],
        "burst_offset_time_mean": [[0.0001, None], True],
    }


class StubPosterior:
    """Posterior ufficiale finta: espone solo cio che il controllo usa davvero."""

    def __init__(self, names, x_bounds_and_transforms, mean, std, unit_samples):
        import feature_contract as fc
        self.names = list(names)
        self.x_bounds_and_transforms = x_bounds_and_transforms
        self.x_standardizing_func = RecordingStandardizer(mean, std)
        self.marginals = []
        for low, high in ((0.0, 1.0),) * len(names):
            marginal = type("M", (), {})()
            marginal.low, marginal.high = low, high
            self.marginals.append(marginal)
        self.prior_original = self
        self._unit = np.asarray(unit_samples, dtype=float)
        self.sample_calls = []
        self.as_dict = {name: {"unit": 1.0, "marginal": self.marginals[index]}
                        for index, name in enumerate(names)}
        self._fc = fc

    def sample(self, sample_shape=None, x=None, show_progress_bars=None, **kwargs):
        self.sample_calls.append({"sample_shape": sample_shape, "x": np.asarray(x).shape
                                  if x is not None else None})
        count = int(np.prod(sample_shape)) if sample_shape else len(self._unit)
        return FakeTensor(self._unit[:count])
