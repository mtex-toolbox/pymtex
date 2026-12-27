# parent orientations by the neighbour energy on a crop of mtexdata martensite, against MATLAB's
# calcParentFromNeighborEnergy on the same crop
import numpy as np
import pytest

from mtex import CSL, calcGrains, degree, mtexdata, orientation, parentGrainReconstructor, setMTEXpref, getMTEXpref
from mtex.geometry.kernels import bestDot, qconj, qmul
from mtex.maps.consensus import agreementMatrix

_CROP = {}


# the job of the crop, 120 x 160 pixels and 932 grains, Kurdjumov-Sachs as the relationship
def cropJob():
  if not _CROP:
    e = mtexdata("martensite", verbose=False)[:120, :160]
    _CROP["map"] = e, calcGrains(e, angle=2 * degree, minPixel=2, alpha=12, straighten=False)
  e, g = _CROP["map"]
  job = parentGrainReconstructor(e, g)
  job.p2c = orientation.KurdjumovSachs(job.csParent, job.csChild)
  return job


@pytest.fixture(scope="module")
def fieldJob():
  job = cropJob()
  job.calcParentFromNeighborEnergy()
  return job


def test_calcParentFromNeighborEnergy_agreementAsMATLAB(fieldJob):
  assert np.nansum(fieldJob.grains.prop["agreement"]) == pytest.approx(378.8190315199, abs=1e-8)


def test_calcParentFromNeighborEnergy_parentGrainsAsMATLAB(fieldJob):
  pE = fieldJob.calcParentEBSD()
  assert calcGrains(pE[fieldJob.csParent.mineral], angle=5 * degree).size == 47


# the parent orientation of every grain id with the twin, the grains in the order given
def _twinParents(order=None):
  job = cropJob()
  if order is not None:
    job = parentGrainReconstructor(job.ebsdPrior, job.grainsPrior[order(job.grainsPrior.size)], job.p2c)
  job.calcParentFromNeighborEnergy(twin=CSL(3, job.csParent))
  return job, dict(zip(job.grains.id, job.grains.meanRotation.data.reshape(-1, 4)))


def test_calcParentFromNeighborEnergy_twinAgreementAsMATLAB():
  job, _ = _twinParents()
  assert np.nansum(job.grains.prop["agreement"]) == pytest.approx(377.4295571010, abs=1e-8)


def test_calcParentFromNeighborEnergy_twinIndependentOfGrainOrder():
  _, a = _twinParents()
  _, b = _twinParents(lambda n: np.arange(n)[::-1])
  assert all(abs(a[i] @ b[i]) > 1 - 1e-12 for i in a)


def test_calcParentFromNeighborEnergy_variantIsACandidateOfTheChild():
  job = cropJob()
  child = job.grains.meanRotation.data.reshape(-1, 4)[job.isChild].copy()
  isC = job.isChild.copy()
  job.calcParentFromNeighborEnergy(variant=True)
  cand = qmul(child[:, None, :], job._PV()[None])
  p = job.grains.meanRotation.data.reshape(-1, 4)[isC & job.isParent]
  G = job.csParent.sym.properGroup().rotations().data.reshape(-1, 4)
  best = bestDot(qmul(qconj(cand[job.isParent[isC]]), p[:, None, :]), G)[0].max(axis=1)
  assert np.all(best > 1 - 1e-12)


def test_agreementMatrix_compiledAsNumPy():
  rng = np.random.default_rng(1)
  q = rng.normal(size=(60, 4))
  q /= np.linalg.norm(q, axis=1, keepdims=True)
  job = cropJob()
  G = job.csParent.sym.properGroup().rotations().data.reshape(-1, 4)
  T = CSL(3, job.csParent).data.reshape(-1, 4)
  # 40 nodes with 20 candidates each, every fifth node with a single one
  Q = qmul(q[:40, None], q[None, 40:])
  Q[::5, 1:] = np.nan
  pairs = np.unique(np.sort(rng.integers(0, 40, (300, 2)), axis=1), axis=0)
  pairs = pairs[pairs[:, 0] < pairs[:, 1]]
  args = Q, pairs, rng.uniform(1, 5, len(pairs)), rng.uniform(0, np.pi, len(pairs)), G, 8 * degree, T
  compiled = agreementMatrix(*args)
  old = getMTEXpref("kernels", "numba")
  setMTEXpref("kernels", "numpy")
  try:
    dense = agreementMatrix(*args)
  finally:
    setMTEXpref("kernels", old)
  assert compiled.nnz == dense.nnz > 100 and abs(compiled - dense).max() < 1e-10


def test_regionMembers_hostTurnedToItsMemberIsTheParent():
  from mtex.maps.consensus import regionMembers, twinConjugates
  job = cropJob()
  G = job.csParent.sym.properGroup().rotations().data.reshape(-1, 4)
  M = np.r_[[[1.0, 0, 0, 0]], twinConjugates(CSL(3, job.csParent).data, G)]
  rng = np.random.default_rng(3)
  u = rng.normal(size=(40, 4))
  u /= np.linalg.norm(u, axis=1, keepdims=True)
  pairs = np.c_[np.arange(39), np.arange(1, 40)]
  z, lab, host, H = regionMembers(u, pairs, np.ones(39), np.ones(40), M, G, 5 * degree)
  best = bestDot(qmul(qconj(u), qmul(host, M[lab])), G)[0]
  assert np.all(best > 1 - 1e-12) and len(H) == z.max() + 1
