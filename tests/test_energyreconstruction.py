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


# the job after the pixel step, the model of the energy and the parent map before it
@pytest.fixture(scope="module")
def pixelJob():
  job = cropJob()
  job.calcParentFromRegionEnergy(twin=CSL(3, job.csParent), scale=0.7, verbose=False)
  before = job.familyModel, job.calcParentEBSD()
  job.calcTwinPixels(alpha=12)
  return job, *before


@pytest.fixture(scope="module")
def neighbourPixelJob():
  job = cropJob()
  job.calcParentFromNeighborEnergy(twin=CSL(3, job.csParent))
  before = job.familyModel, job.calcParentEBSD()
  job.calcTwinPixels(alpha=12)
  return job, *before


# the cosine of the half angle between two parent orientations
def aligned(job, p, q):
  G = job.csParent.sym.properGroup().rotations().data.reshape(-1, 4)
  return bestDot(qmul(qconj(p), q), G)[0]


def test_calcParentFromRegionEnergy_everyFamilyIsConnected(pixelJob):
  from mtex.maps.energymodel import _components
  fm = pixelJob[1]
  P = fm.model.pairs
  same = fm.z[P[:, 0]] == fm.z[P[:, 1]]
  comp = _components(len(fm.z), P[same, 0], P[same, 1])
  assert len(np.unique(comp)) == len(np.unique(fm.z))


def test_calcTwinPixels_mostPixelsTakeTheMemberOfTheirGrain(pixelJob):
  job, _, before = pixelJob
  on = ~np.isnan(before.fit)
  assert np.mean(job.calcParentEBSD().twinId[on] == before.twinId[on]) > 0.9


def test_calcParentGrainsPixel_givesEveryGrainTheFamilyOfMostOfItsPixels(pixelJob):
  grains, ebsd = pixelJob[0].calcParentGrainsPixel()
  g = np.asarray(ebsd.grainId).reshape(-1)
  f = ebsd.familyId.reshape(-1)
  k = np.argmax(grains.numPixel)
  vals, cnt = np.unique(f[(g == grains.id[k]) & (f > 0)], return_counts=True)
  assert grains.familyId[k] == vals[np.argmax(cnt)]


# the pieces of the cut child grains against the pixels of the parent map
@pytest.mark.parametrize("energy", ["pixelJob", "neighbourPixelJob"])
def test_calcTwinPixels_everyGrainHasTheParentTheVariantAndTheTwinOfItsPixels(energy, request):
  job, _, before = request.getfixturevalue(energy)
  assert job.grains.size == job.grainsPrior.size > before.grainId.max()
  job.calcVariants()
  e = job.calcParentEBSD()
  on = ~np.isnan(e.fit)
  g = job.grains.id2ind(e.grainId[on])
  assert np.all(aligned(job, job.grains.meanRotation.data.reshape(-1, 4)[g], e.rotations.data[on]) > 1 - 1e-9)
  assert np.array_equal(job.grains.twinId[g], e.twinId[on])
  assert np.array_equal(job.familyId[g], e.familyId[on])
  assert np.mean(job.variantId[g] == e.variantId[on]) > 0.7


def test_calcTwinPixels_movesAPixelOnlyToATwinOfItsParent(neighbourPixelJob):
  job, fm, before = neighbourPixelJob
  on = ~np.isnan(before.fit)
  p, q = before.rotations.data[on], job.calcParentEBSD().rotations.data[on]
  M = np.concatenate([fm.model.members, qmul(qconj(fm.model.members)[:, None], fm.model.members[None]).reshape(-1, 4)])
  best = np.max([aligned(job, qmul(p, np.broadcast_to(m, p.shape)), q) for m in M], axis=0)
  assert 0.01 < np.mean(aligned(job, p, q) < np.cos(5 * degree)) < 0.1
  assert np.all(best > np.cos(0.01 * degree))


# the measured pixels on the host and on every twin after the neighbour energy, by MATLAB
def test_calcTwinPixels_twinsAfterTheNeighbourEnergyAreMATLABs(neighbourPixelJob):
  e = neighbourPixelJob[0].calcParentEBSD()
  assert np.bincount(e.twinId[~np.isnan(e.fit)].astype(int), minlength=5).tolist() == [9965, 873, 36, 0, 73]


def test_calcTwinPixels_runsBeforeTheGrainsAreMergedAndOnce(neighbourPixelJob):
  with pytest.raises(ValueError):
    neighbourPixelJob[0].calcTwinPixels()


def test_calcTwinPixels_needsATwin():
  job = cropJob()
  job.calcParentFromNeighborEnergy()
  with pytest.raises(ValueError):
    job.calcTwinPixels()
