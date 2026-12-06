# the pixel step of calcParentFromConsensus on a crop of mtexdata martensite with the Sigma3 twin
import numpy as np
import pytest

from mtex import CSL, calcGrains, degree, mtexdata, orientation, parentGrainReconstructor
from mtex.geometry.kernels import bestDot, qconj, qmul


@pytest.fixture(scope="module")
def pixelJob():
  e = mtexdata("martensite", verbose=False)[:120, :160]
  g = calcGrains(e, angle=2 * degree, minPixel=2, alpha=12, straighten=False)
  job = parentGrainReconstructor(e, g)
  job.p2c = orientation.KurdjumovSachs(job.csParent, job.csChild)
  job.calcParentFromConsensus(twin=CSL(3, job.csParent), pixel=True)
  return job


def _G(job):
  return job.csParent.sym.properGroup().rotations().data.reshape(-1, 4)


def test_regionMembers_hostTurnedToItsMemberIsTheParent(pixelJob):
  from mtex.maps.consensuspixels import regionMembers
  fm = pixelJob.familyModel
  rng = np.random.default_rng(3)
  u = rng.normal(size=(40, 4))
  u /= np.linalg.norm(u, axis=1, keepdims=True)
  pairs = np.c_[np.arange(39), np.arange(1, 40)]
  z, lab, host = regionMembers(u, pairs, np.ones(39), np.ones(40), fm.model.members, _G(pixelJob), 5 * degree)
  best = bestDot(qmul(qconj(u), qmul(host, fm.model.members[lab])), _G(pixelJob))[0]
  assert np.all(best > 1 - 1e-12)


def test_calcParentFromConsensus_pixelOnTheMemberOfItsGrainTakesTheGrainParent(pixelJob):
  fm = pixelJob.familyModel
  child = fm.pixelInfo.child
  same = (fm.pixelMember > 0) & (child >= 0)
  same[same] = fm.pixelMember[same] - 1 == fm.member[child[same]]
  node = pixelJob.grains.id2ind(fm.model.id)[child[same]]
  # the grains of no agreement stay child grains
  same[same] = pixelJob.isParent[node]
  node = node[pixelJob.isParent[node]]
  parent = pixelJob.grains.meanRotation.data.reshape(-1, 4)[node]
  pixel = fm.pixelParent.data.reshape(-1, 4)[same]
  assert np.all(bestDot(qmul(qconj(parent), pixel), _G(pixelJob))[0] > 1 - 1e-9)


def test_calcParentFromConsensus_pixelNeedsATwin():
  e = mtexdata("martensite", verbose=False)[:20, :20]
  job = parentGrainReconstructor(e, calcGrains(e, angle=2 * degree))
  job.p2c = orientation.KurdjumovSachs(job.csParent, job.csChild)
  with pytest.raises(ValueError):
    job.calcParentFromConsensus(pixel=True)
