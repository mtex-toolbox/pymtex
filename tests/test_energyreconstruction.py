# the region energy and the pixel step of both energies on a crop of mtexdata martensite, the region
# energy at a fixed scale; the comparison with MATLAB is bench/energy_ops.py
import numpy as np
import pytest

from mtex import CSL, calcGrains, degree, mtexdata, orientation, parentGrainReconstructor
from mtex.geometry.kernels import bestDot, qconj, qmul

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
def pixelJob():
  job = cropJob()
  job.calcParentFromRegionEnergy(twin=CSL(3, job.csParent), scale=0.7, verbose=False)
  job.calcTwinPixels()
  return job


@pytest.fixture(scope="module")
def neighbourPixelJob():
  job = cropJob()
  job.calcParentFromNeighborEnergy(twin=CSL(3, job.csParent))
  job.calcTwinPixels()
  return job


def test_calcParentFromRegionEnergy_everyFamilyIsConnected(pixelJob):
  from mtex.maps.energymodel import _components
  fm = pixelJob.familyModel
  P = fm.model.pairs
  same = fm.z[P[:, 0]] == fm.z[P[:, 1]]
  comp = _components(len(fm.z), P[same, 0], P[same, 1])
  assert len(np.unique(comp)) == len(np.unique(fm.z))


def test_calcTwinPixels_mostPixelsTakeTheMemberOfTheirGrain(pixelJob):
  fm = pixelJob.familyModel
  child = fm.pixelInfo.child
  on = child >= 0
  assert np.mean(fm.pixelMember[on] == fm.member[child[on]] + 1) > 0.9


def test_calcParentGrainsPixel_givesEveryGrainTheFamilyOfMostOfItsPixels(pixelJob):
  grains, ebsd = pixelJob.calcParentGrainsPixel()
  g = np.asarray(ebsd.grainId).reshape(-1)
  f = ebsd.familyId.reshape(-1)
  k = np.argmax(grains.numPixel)
  vals, cnt = np.unique(f[(g == grains.id[k]) & (f > 0)], return_counts=True)
  assert grains.familyId[k] == vals[np.argmax(cnt)]


def test_calcTwinPixels_pixelOnTheMemberOfItsGrainTakesTheGrainParent(neighbourPixelJob):
  job = neighbourPixelJob
  fm = job.familyModel
  child = fm.pixelInfo.child
  same = (fm.pixelMember > 0) & (child >= 0)
  same[same] = fm.pixelMember[same] - 1 == fm.member[child[same]]
  node = job.grains.id2ind(fm.model.id)[child[same]]
  # the grains of no agreement stay child grains
  same[same] = job.isParent[node]
  node = node[job.isParent[node]]
  parent = job.grains.meanRotation.data.reshape(-1, 4)[node]
  pixel = fm.pixelParent.data.reshape(-1, 4)[same]
  G = job.csParent.sym.properGroup().rotations().data.reshape(-1, 4)
  assert np.all(bestDot(qmul(qconj(parent), pixel), G)[0] > 1 - 1e-9)


# the pixels without a member, on the host and on every twin after the neighbour energy, by MATLAB
def test_calcTwinPixels_pixelMembersAfterTheNeighbourEnergyAreMATLABs(neighbourPixelJob):
  assert np.bincount(neighbourPixelJob.familyModel.pixelMember, minlength=6).tolist() == [4386, 13504, 1181, 43, 0, 86]


def test_calcTwinPixels_needsATwin():
  job = cropJob()
  job.calcParentFromNeighborEnergy()
  with pytest.raises(ValueError):
    job.calcTwinPixels()
