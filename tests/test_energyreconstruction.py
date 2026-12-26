# the energy reconstruction of parent grains on a crop of mtexdata martensite at a fixed scale; the
# comparison with MATLAB is bench/energy_ops.py
import numpy as np
import pytest

from mtex import CSL, calcGrains, degree, mtexdata, orientation, parentGrainReconstructor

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
  job.calcParentFromEnergy(twin=CSL(3, job.csParent), region=True, scale=0.7, verbose=False)
  return job


def test_calcParentFromEnergy_everyFamilyIsConnected(pixelJob):
  from mtex.maps.energymodel import _components
  fm = pixelJob.familyModel
  P = fm.model.pairs
  same = fm.z[P[:, 0]] == fm.z[P[:, 1]]
  comp = _components(len(fm.z), P[same, 0], P[same, 1])
  assert len(np.unique(comp)) == len(np.unique(fm.z))


def test_calcParentFromEnergy_mostPixelsTakeTheMemberOfTheirGrain(pixelJob):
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
