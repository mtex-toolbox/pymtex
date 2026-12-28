# the energy model of calcParentFromRegionEnergy: the compiled misfit against its NumPy form
import numpy as np
import pytest

from mtex.maps.energymodel import _fitNumpy
from mtex.maps.kernels import fitNumba
from test_energyreconstruction import cropJob


def test_fit_compiledEqualsNumpy():
  pytest.importorskip("numba")
  from mtex import CSL, degree
  from mtex.maps.energymodel import energyModel
  job = cropJob()
  model = energyModel(job, twin=CSL(3, job.csParent))
  rng = np.random.default_rng(3)
  i, h = rng.integers(0, model.n, 400), rng.integers(0, model.n, 30)
  K = model.copies(model.cand[h, 1], 7 * degree)
  g = rng.integers(0, 30, 400)
  for args in ((g, False), (g, True), (None, False)):
    assert np.allclose(fitNumba(model.candFR, i, K, *args), _fitNumpy(model.candFR, i, K, *args), rtol=0, atol=1e-15)
