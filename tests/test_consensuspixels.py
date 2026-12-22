# the pixel step of calcParentFromConsensus on a crop of mtexdata martensite with the Sigma3 twin
import numpy as np
import pytest

from mtex import CSL, calcGrains, degree, mtexdata, orientation, parentGrainReconstructor
from mtex.geometry.kernels import bestDot, qconj, qmul


def _job(**options):
  e = mtexdata("martensite", verbose=False)[:120, :160]
  g = calcGrains(e, angle=2 * degree, minPixel=2, alpha=12, straighten=False)
  job = parentGrainReconstructor(e, g)
  job.p2c = orientation.KurdjumovSachs(job.csParent, job.csChild)
  job.calcParentFromConsensus(twin=CSL(3, job.csParent), pixel=True, **options)
  return job


@pytest.fixture(scope="module")
def pixelJob():
  return _job()


@pytest.fixture(scope="module")
def shortestJob():
  return _job(shortest=True)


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


# the pixels without a member, on the host and on every twin, by MATLAB feature/parentConsensus 71548328f
@pytest.mark.parametrize("name, count", [("pixelJob", [4386, 14126, 428, 0, 88, 172]),
                                         ("shortestJob", [4386, 13990, 560, 0, 89, 175])])
def test_calcParentFromConsensus_pixelMembersAreMATLABs(name, count, request):
  assert np.bincount(request.getfixturevalue(name).familyModel.pixelMember, minlength=6).tolist() == count


def test_calcParentFromConsensus_shortestTakesAMemberOfTheGrainOrANeighbourWithinTheTolerance(shortestJob):
  fm = shortestJob.familyModel
  use = np.flatnonzero(fm.pixelMember > 0)
  child, taken = fm.pixelInfo.child[use], fm.pixelMember[use] - 1
  other = taken != fm.member[child]
  pairs = np.r_[fm.model.pairs, fm.model.pairs[:, ::-1]]
  carried = set(zip(pairs[:, 0], fm.z[pairs[:, 1]], fm.member[pairs[:, 1]]))
  assert other.any() and all((c, fm.z[c], m) in carried for c, m in zip(child[other], taken[other]))
  parent = fm.pixelParent.data.reshape(-1, 1, 4)[use]
  misfit = np.concatenate([fm.model.dist([c], p)[0] for c, p in zip(child[other], parent[other])])
  assert misfit.max() < 5 * degree


def test_calcParentFromConsensus_pixelNeedsATwin():
  e = mtexdata("martensite", verbose=False)[:20, :20]
  job = parentGrainReconstructor(e, calcGrains(e, angle=2 * degree))
  job.p2c = orientation.KurdjumovSachs(job.csParent, job.csChild)
  with pytest.raises(ValueError):
    job.calcParentFromConsensus(pixel=True)
