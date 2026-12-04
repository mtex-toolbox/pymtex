# M4: grain boundaries in walk order, the Julia B1 to B13
import numpy as np
import pytest

from mtex import (EBSD, phaseList, crystalFrame, orientation, rotation, vector3d, zvector, degree, angle, calcGrains, gbcAngle, decompose)
from mtex.maps.boundary import chainOrder, buildBoundary, orderWalk
from mtex.maps.segment import segment
from conftest import close

CS = crystalFrame("m-3m", mineral="test")
SQ4 = np.eye(2)
HEX4 = np.array([[1.0, 0.5], [0.0, np.sqrt(3) / 2]])


def _cross2(a, b):
  return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


# a map of nb x nb blocks of bs x bs pixels, each block one grain
def boundaryMap(A, nb, bs):
  n = nb * bs
  i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
  i, j = i.reshape(-1), j.reshape(-1)
  pos = np.stack([A[0, 0] * i + A[0, 1] * j, A[1, 0] * i + A[1, 1] * j, np.zeros(n * n)], axis=-1)
  rot = rotation.byAxisAngle(zvector, (i // bs + (j // bs) * nb) * 20 * degree)
  return EBSD(pos, rot, np.ones(n * n, dtype=np.int8), phaseList(CS))


def boundaryOf(e, theta=5 * degree):
  c = decompose(e)
  s = segment(c, e, gbcAngle(theta))
  return buildBoundary(c, s, e), c, s


# a round grain of radius R in a map of n x n pixels, its boundary a digital circle, the
# round grain to the left of the walk everywhere
def diskCircle(R, n):
  c = (n - 1) / 2
  i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
  i, j = i.reshape(-1), j.reshape(-1)
  inside = (i - c) ** 2 + (j - c) ** 2 <= R ** 2
  pos = np.stack([i, j, np.zeros(n * n)], axis=-1).astype(float)
  rot = rotation.byAxisAngle(zvector, np.where(inside, 0.0, 30 * degree))
  e = EBSD(pos, rot, np.ones(n * n, dtype=np.int8), phaseList(CS))
  gB, _, s = boundaryOf(e)
  d = s.grainId[np.flatnonzero(inside)[0]]
  cir = gB.selectByGrainId([d])
  return cir.flip(cir.grainId[:, 1] == d), np.array([c, c])


def twoPhaseMap(a, b):
  i, j = np.meshgrid(np.arange(20), np.arange(20), indexing="xy")
  i, j = i.reshape(-1), j.reshape(-1)
  pos = np.stack([i, j, np.zeros(400)], axis=-1).astype(float)
  return EBSD(pos, rotation.byAxisAngle(zvector, np.zeros(400)), np.where(i < 10, 1, 2).astype(np.int8), phaseList(a, b))


# the boundary of the four 10 x 10 blocks of a 20 x 20 map
def blockBoundary(A=SQ4):
  return boundaryOf(boundaryMap(A, 2, 10))[0]


# the edges of a walk in the order and direction chainOrder gives
def walked(F, perm, entry):
  return [(F[k, 0], F[k, 1]) if entry[k] == 1 else (F[k, 1], F[k, 0]) for k in perm]


def test_chainOrder_walksAnOpenChain():
  # an open chain of four edges given in scrambled order
  F = np.array([[2, 3], [0, 1], [3, 4], [1, 2]])
  perm, entry = chainOrder(F, 5)
  assert len(perm) == 4 and np.array_equal(np.sort(perm), np.arange(4))
  walk = walked(F, perm, entry)
  assert all(walk[i][1] == walk[i + 1][0] for i in range(3))


# a closed loop has no terminal and is cut at its lowest vertex
def test_chainOrder_walksAClosedLoopRound():
  G = np.array([[0, 1], [1, 2], [2, 0]])
  p2, e2 = chainOrder(G, 3)
  w2 = walked(G, p2, e2)
  assert all(w2[i][1] == w2[i + 1][0] for i in range(2)) and w2[-1][1] == w2[0][0]


def test_chainOrder_noEdgesGiveAnEmptyWalk():
  assert len(chainOrder(np.zeros((0, 2), dtype=int), 0)[0]) == 0


# a junction, an isolated vertex and a disconnected cycle: the adjacency keeps increasing
# edge order when several walks start at the junction
def test_chainOrder_walksFromAJunctionInIncreasingEdgeOrder():
  H = np.array([[1, 2], [1, 0], [1, 3], [5, 6], [6, 7], [7, 5]])
  p3, e3 = chainOrder(H, 10)
  assert np.array_equal(p3, [1, 0, 2, 3, 4, 5]) and np.array_equal(e3, [1, 2, 1, 1, 1, 1])


@pytest.mark.parametrize("A", (SQ4, HEX4), ids=("square", "hex"))
def test_grainBoundary_walkOrderIsAnInvariant(A):
  gB = blockBoundary(A)
  cid = gB.chainId
  same = cid[1:] == cid[:-1]
  # inside a chain, the head of one segment is the tail of the next, and no chain runs through a junction
  assert np.all(gB.F[1:, 0][same] == gB.F[:-1, 1][same])
  assert not np.any(gB.isJunction[gB.F[1:, 0][same]])
  assert gB.isChainStart.sum() == cid.max() + 1 == gB.isChainEnd.sum()
  cs = gB.chainSize
  assert all(cs[k] == np.sum(cid == cid[k]) for k in range(len(cid))) and np.sum(np.bincount(cid)) == len(gB)


def test_grainBoundary_firstGrainLiesLeftOfTheWalk():
  e = boundaryMap(SQ4, 2, 10)
  gB = boundaryOf(e)[0]
  P = gB.plane.to2d(e.pos.data)
  inner = np.flatnonzero(gB.ebsdId[:, 0] >= 0)
  assert len(inner)
  v1 = gB.V[gB.F[inner, 0]]
  assert np.all(_cross2(gB.V[gB.F[inner, 1]] - v1, P[gB.ebsdId[inner, 0]] - v1) > 0)


def test_grainBoundary_blockMapHasTheBoundariesItMust():
  # four grains of 10 x 10 on a 20 x 20 map: the outer border is 80 long and cut at four
  # triple points, the inner cross 40 and cut at the quadruple point
  gB = blockBoundary()
  assert close(gB.perimeter(), 120) and gB.chainId.max() == 7
  assert sorted(set(gB.chainSize.tolist())) == [10, 20] and gB.isJunction.sum() == 5
  tp = gB.triplePoints
  assert tp.isempty and tp.grainId.shape == (0, 3)
  assert np.all(gB.grainId[:, 1] > 0) and np.sum(gB.grainId[:, 0] == 0) == 80


def test_grainBoundary_reprNamesTheSidesAndTheLengthInTheScanUnit():
  gB = blockBoundary()
  assert "notIndexed" in repr(gB) and "segments" in repr(gB)
  # the length rounded in the scan unit, as MATLAB writes it
  assert " µm  " in repr(gB) and "e+" not in repr(gB)


def test_grainBoundary_segmentLengthsMidpointsAndDirections():
  e = boundaryMap(SQ4, 2, 10)
  gB = boundaryOf(e)[0]
  assert close(gB.segLength, 1) and close(gB.segLength.sum(), gB.perimeter())
  assert gB.midPoint.size == len(gB) and gB.midPoint.frame is e.frame and gB._mid2d.shape == (len(gB), 2)
  d = gB.direction
  assert len(d) == len(gB) and d.frame is e.frame and d.antipodal
  assert len(gB.allV) == len(gB.V) and gB.allV.frame is e.frame


# the arc length restarts with every chain and ends at the chain's length
def test_grainBoundary_arcLengthRestartsWithEveryChain():
  gB = blockBoundary()
  a = gB.arcLength
  assert close(a[gB.isChainStart], gB.segLength[gB.isChainStart]) and close(a[gB.isChainEnd], gB.chainSize[gB.isChainEnd])
  assert close(gB.chainLength, gB.chainSize)
  assert np.sum(gB.chainV == -1) == gB.chainId.max()


def test_grainBoundary_misorientationCarriesTheExchangeSymmetry():
  gB = blockBoundary()
  k = np.flatnonzero((gB.grainId[:, 0] > 0) & (gB.grainId[:, 1] > 0))[0]
  mo = gB[k].misorientation
  assert mo.antipodal and mo.frameA is CS and mo.frameB is CS and mo.angle() > 5 * degree
  b = np.flatnonzero(gB.grainId[:, 0] == 0)[0]
  with pytest.raises(ValueError):
    gB[b].misorientation


def test_buildBoundary_innerBoundariesAreTheLowAngleOnes():
  e = boundaryMap(SQ4, 2, 10)
  c = decompose(e)
  s = segment(c, e, gbcAngle([90 * degree, 5 * degree]))
  outer, inner = buildBoundary(c, s, e), buildBoundary(c, s, e, inner=True)
  assert s.nGrains == 1 and close(inner.perimeter(), 40) and close(outer.perimeter(), 80)
  assert np.all(inner.grainId[:, 0] == inner.grainId[:, 1])


def test_calcGrains_innerBoundaryIsTheLowAngleOne():
  g = calcGrains(boundaryMap(SQ4, 2, 10), angle=[90 * degree, 5 * degree])
  assert len(g) == 1 and close(g.innerBoundary.perimeter(), 40) and close(g.boundary.perimeter(), 80)


ALPHA, BETA = crystalFrame("m-3m", mineral="alpha"), crystalFrame("6/mmm", mineral="beta")


def test_grainBoundary_selectionByPhase():
  gB = boundaryOf(twoPhaseMap(ALPHA, BETA))[0]
  ab = gB.hasPhase("alpha", "beta")
  assert ab.sum() == 20 and close(gB.perimeter(), 100) and gB.hasPhase("alpha").sum() == 60 and len(gB["beta"]) == 60
  sub = gB[ab]
  assert len(sub) == 20 and sub.V is gB.V and close(sub.perimeter(), 20) and len(gB[3]) == 1
  assert len(gB[ALPHA, BETA]) == 20 and len(gB[BETA]) == 60


# the sides are listed by phase, so a selected pair comes in one order
def test_grainBoundary_sidesAreListedByPhase():
  gB = boundaryOf(twoPhaseMap(ALPHA, BETA))[0]
  sub = gB[gB.hasPhase("alpha", "beta")]
  assert np.all(sub.phaseId[:, 0] == 1) and np.all(sub.phaseId[:, 1] == 2)
  mo = sub.misorientation
  assert len(mo) == 20 and mo.frameA is ALPHA and mo.frameB is BETA and not mo.antipodal


def test_grainBoundary_misorientationRefusedOverSeveralPhasePairs():
  gB = boundaryOf(twoPhaseMap(ALPHA, BETA))[0]
  with pytest.raises(ValueError):
    gB.misorientation
  with pytest.raises(ValueError):
    gB[gB.phaseId[:, 0] < 0].misorientation


# selecting a pair names its order: the first phase lands on the first side
def test_grainBoundary_selectingAPhasePairNamesItsOrder():
  gB = boundaryOf(twoPhaseMap(ALPHA, BETA))[0]
  sel = gB["alpha", "beta"]
  rev = gB["beta", "alpha"]
  assert np.all(sel.phaseId[:, 0] == 1) and np.all(rev.phaseId[:, 0] == 2)
  assert np.array_equal(rev.grainId[:, 0], sel.grainId[:, 1]) and np.array_equal(rev.F[:, 0], sel.F[:, 1])
  assert close(rev.misrotation.data, (sel.misrotation.data * [1, -1, -1, -1]))


def test_isTwinning_findsTheSegmentsThatCarryTheTwin():
  cf = crystalFrame("m-3m", mineral="twinned")
  twin = rotation.byAxisAngle(vector3d(1, 1, 1), 60 * degree)
  i, j = np.meshgrid(np.arange(20), np.arange(20), indexing="xy")
  i = i.reshape(-1)
  pos = np.stack([i, j.reshape(-1), np.zeros(400)], axis=-1).astype(float)
  rot = rotation._fromData(np.where((i < 10)[:, None], [1.0, 0, 0, 0], twin.data))
  e = EBSD(pos, rot, np.ones(400, dtype=np.int8), phaseList(cf))
  gB = boundaryOf(e)[0]
  mori = orientation(twin, cf, cf, antipodal=True)
  ind = gB.isTwinning(mori)
  assert ind.sum() == 20 and np.all(gB.grainId[ind, 0] > 0)
  assert np.all(angle(gB[ind].misorientation, mori) < 1e-10)
  assert not gB.isTwinning(orientation(rotation.byAxisAngle(zvector, 40 * degree), cf, cf, antipodal=True)).any()


@pytest.mark.parametrize("R", (6, 12))
def test_curvature_ofADigitalCircle(R):
  cir, c = diskCircle(R, 4 * R + 9)
  assert cir.isClosed.all()
  k = cir.curvature()
  assert np.all(np.isfinite(k)) and np.all(k > 0)
  # the binomial filter conserves the total turning, eight for a convex digital curve
  assert close(k.sum(), cir.curvature(0).sum(), tol=1e-9) and close(k.sum(), 8, tol=1e-9)
  assert len(cir) == 8 * R + 4 and abs(k.sum() / len(cir) - 1 / R) < 0.1 / R
  assert close(np.sort(cir.flip().curvature()), np.sort(-k), tol=1e-9)


# a right angle of unit segments
def test_curvature_ofARightAngle():
  g1 = blockBoundary().selectByGrainId([1])
  k0 = g1.curvature(0)
  assert close(np.nanmax(k0), 2 / np.sqrt(5))


def test_curvature_isNanAtTheEndsOfAnOpenChain():
  gB = blockBoundary()
  open1 = gB[gB.chainId == 0]
  assert not open1.isClosed.any() and np.array_equal(np.flatnonzero(np.isnan(open1.curvature())), [0, len(open1) - 1])


def test_calcMeanDirection_ignoresTheStaircase():
  cir, c = diskCircle(12, 57)
  mp = cir._mid2d
  radial = mp - c
  radial /= np.linalg.norm(radial, axis=1, keepdims=True)
  tangent = lambda d: cir.plane.to2d(d.data)
  md = tangent(cir.calcMeanDirection(5))
  md /= np.linalg.norm(md, axis=1, keepdims=True)
  assert np.max(np.abs(np.sum(radial * md, axis=1))) < 0.2
  d1 = tangent(cir.direction)
  d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
  assert np.max(np.abs(np.sum(radial * d1, axis=1))) > 0.99
  assert np.all(cir.calcMeanDirection(0).angle(cir.direction, symmetry=False) < 1e-12)
  assert cir.calcMeanDirection(5).frame is cir.frame


def test_flip_swapsTheSidesAndReversesTheWalk():
  gB = blockBoundary()
  f = gB.flip()
  assert len(f) == len(gB) and close(f.perimeter(), gB.perimeter())
  assert np.array_equal(np.sort(f.grainId, axis=0), np.sort(gB.grainId[:, ::-1], axis=0))
  cid = f.chainId
  same = cid[1:] == cid[:-1]
  assert np.all(f.F[1:, 0][same] == f.F[:-1, 1][same])


def test_flip_twiceIsTheIdentity():
  gB = blockBoundary()
  ff = gB.flip().flip()
  assert np.array_equal(ff.F, gB.F) and np.array_equal(ff.grainId, gB.grainId) and np.array_equal(ff.ebsdId, gB.ebsdId)
  both = gB.ebsdId[:, 0] >= 0
  assert close(ff.misrotation.data[both], gB.misrotation.data[both])


# ordering an ordered boundary changes nothing
# pairs of a block map in either order, two of the three at many triple points, so that chains
# of the selection pass from one pair to another
@pytest.mark.parametrize("seed", range(4))
def test_selectByGrainId_ofPairsPutsTheSidesInTheirOrder(seed):
  e = boundaryMap(SQ4, 4, 5)
  gB = boundaryOf(e)[0]
  rng = np.random.default_rng(seed)
  pairs = np.unique(np.sort(gB.grainId[np.all(gB.grainId > 0, axis=1)], axis=1), axis=0)
  pairs = pairs[rng.random(len(pairs)) < 0.7]
  pairs = np.where(rng.random(len(pairs))[:, None] < 0.5, pairs, pairs[:, ::-1])
  sub, pairId, ind = gB.selectByGrainId(pairs)
  P = gB.plane.to2d(e.pos.data)
  cid = sub.chainId
  same = cid[1:] == cid[:-1]
  v1 = sub.V[sub.F[:, 0]]
  assert np.array_equal(sub.grainId, pairs[pairId])
  assert np.array_equal(np.sort(sub.F, axis=1), np.sort(gB.F[ind], axis=1))
  assert np.all(sub.F[1:, 0][same] == sub.F[:-1, 1][same])
  assert np.all(_cross2(sub.V[sub.F[:, 1]] - v1, P[sub.ebsdId[:, 0]] - v1) > 0)


def test_orderWalk_ofAnOrderedBoundaryChangesNothing():
  gB = blockBoundary()
  o = orderWalk(gB)
  assert np.array_equal(o.F, gB.F) and np.array_equal(o.grainId, gB.grainId)


# the neighbours along a chain are its rows, and its ends have none
def test_chainNeighbors_areTheRowsOfTheChain():
  gB = blockBoundary()
  prev, nxt, hasPrev, hasNext = gB.chainNeighbors()
  assert (~hasPrev).sum() == (~hasNext).sum() == gB.chainId.max() + 1
  cid = gB.chainId
  assert np.all(prev[1:][cid[1:] == cid[:-1]] == np.arange(1, len(gB))[cid[1:] == cid[:-1]] - 1)


def test_intersect_lineAcrossTheMap():
  gB = blockBoundary()
  # the map runs from -0.5 to 19.5 with the cross at 9.5
  # MATLAB's [x, y] = intersect(gB, xy1, xy2): per segment, NaN where it is not crossed
  x, y = gB.intersect([-2.0, 5.0], [22.0, 5.0])
  cut = ~np.isnan(x)
  assert x.shape == (len(gB),) and cut.sum() == 3 and close(np.sort(x[cut]), [-0.5, 9.5, 19.5]) and close(y[cut], 5)
  x2, _, seg = gB.intersect([22.0, 5.0], [-2.0, 5.0], segLength=True)
  assert np.array_equal(~np.isnan(x2), cut) and close(seg, [10, 10])
  assert np.all(np.isnan(gB.intersect([-2.0, 25.0], [22.0, 25.0])[0]))
  # a line along the cross cuts only the segments across it
  along = ~np.isnan(gB.intersect([9.5, -2.0], [9.5, 22.0])[0])
  assert np.all(gB.V[gB.F[along, 0], 0] != gB.V[gB.F[along, 1], 0])


# the segments of the lower left block, the cross excluded
def test_inpolygon_boxAroundABlockSelectsItsSegments():
  gB = blockBoundary()
  ind = gB.inpolygon([[-1.0, -1.0], [9.0, -1.0], [9.0, 9.0], [-1.0, 9.0]])
  mp = gB._mid2d[ind]
  assert ind.sum() == 18 and np.all((-1 < mp[:, 0]) & (mp[:, 0] < 9) & (-1 < mp[:, 1]) & (mp[:, 1] < 9))
  assert gB.inpolygon([-1, -1, 10, 10]).sum() == 20


# three regions of a square map meeting at one interior point
def threeRegionGrains():
  n = 12
  i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
  i, j = i.reshape(-1), j.reshape(-1)
  label = np.where(i < 6, 1, np.where(j < 6, 2, 3))
  pos = np.stack([i, j, np.zeros(n * n)], axis=-1).astype(float)
  e = EBSD(pos, rotation.byAxisAngle(zvector, label * 20 * degree), np.ones(n * n, dtype=np.int8), phaseList(CS))
  return calcGrains(e, angle=5 * degree)


def test_triplePoints_whereThreeGrainsMeet():
  g = threeRegionGrains()
  tp = g.triplePoints
  assert len(tp) == 1 and np.array_equal(tp.grainId[0], np.sort(g.id)) and np.all(tp.phaseId == 1)
  assert tp.boundaryId.shape == (1, 3) and close(tp.angles.sum(), 2 * np.pi) and close(np.sort(tp.angles[0]), [np.pi / 2, np.pi / 2, np.pi])
  assert tp.hasPhase("test")[0] and tp.hasPhase("test", "test", "test")[0] and len(tp["test"]) == 1 and tp[np.zeros(1, dtype=bool)].isempty
  assert "triplePointList" in repr(tp) and len(tp.allV) == 1
  assert "triple points: 1" in repr(g)


# the three chains between the grains meet at the point, so one component
def test_componentId_chainsMeetingAtATriplePointAreOneComponent():
  gB = threeRegionGrains().boundary
  inner = gB[np.all(gB.grainId > 0, axis=1)]
  assert np.all(inner.componentId == 1) and np.all(inner.componentSize == len(inner))


# the grains of a subset carry the segments they touch
def test_grain2d_subsetCarriesTheSegmentsItTouches():
  g = threeRegionGrains()
  g1 = g[0]
  assert len(g1.boundary) < len(g.boundary) and np.all(np.any(g1.boundary.grainId == g1.id[0], axis=1))


# a selection keeps the points of the whole network at its vertices, boundaryId into the whole
def test_triplePoints_ofASelectionAreThoseOfTheWholeNetwork():
  g = threeRegionGrains()
  gB = g.boundary
  tp = g.triplePoints
  inner = gB[np.all(gB.grainId > 0, axis=1)]
  assert len(g[0].triplePoints) == 1 and len(gB[:1].triplePoints) <= 1 and gB[np.zeros(len(gB), dtype=bool)].triplePoints.isempty
  arms = gB[tp.boundaryId]
  assert np.array_equal(np.sort(arms.grainId.reshape(-1)), np.sort(gB.grainId[tp.boundaryId.reshape(-1)].reshape(-1)))
  assert len(inner[inner.grainId[:, 0] == g.id[0]].triplePoints) == 1


# an index matrix, the three arms of each point, keeps its shape for the misorientations
def test_grainBoundary_indexMatrixKeepsItsShapeForTheMisorientations():
  g = threeRegionGrains()
  arms = g.boundary[g.triplePoints.boundaryId]
  assert arms.misorientation.shape == (1, 3) and len(arms) == 3


@pytest.mark.parametrize("A", (SQ4, HEX4), ids=("square", "hex"))
def test_buildBoundary_compiledIsTheNumpyOne(A):
  # square and hexagonal maps with holes and two phases: every field of the outer and the
  # inner boundary, the walk order and the orientation of every segment agree exactly
  from mtex import setMTEXpref, getMTEXpref
  CS2 = crystalFrame("6/mmm", mineral="other")
  e = boundaryMap(A, 5, 6)
  n = len(e)
  i = np.arange(n)
  ph = np.where(i % 7 == 0, 0, np.where((i // 30) % 3 == 0, 2, 1)).astype(np.int8)
  e = EBSD(e.pos, e.rotations, ph, phaseList(CS, CS2))
  c = decompose(e)
  s = segment(c, e, gbcAngle([60 * degree, 5 * degree]))
  before = getMTEXpref("kernels", "numba")
  try:
    out = {}
    for kernels in ("numba", "numpy"):
      setMTEXpref("kernels", kernels)
      out[kernels] = [buildBoundary(c, s, e), buildBoundary(c, s, e, inner=True)]
  finally:
    setMTEXpref("kernels", before)
  for a, b in zip(out["numba"], out["numpy"]):
    assert len(a) > 0 or len(b) == 0
    for f in ("F", "grainId", "ebsdId", "phaseId"):
      assert np.array_equal(getattr(a, f), getattr(b, f))
    assert np.array_equal(a.misrotation.data, b.misrotation.data, equal_nan=True) and a.V is b.V


def test_the_runs_of_a_chain_id_start_where_it_changes():
  from mtex.maps.boundary import _runStarts
  assert np.array_equal(_runStarts(np.array([0, 0, 1, 2, 2, 2])), [0, 2, 3])


def test_a_flipped_chain_takes_its_rows_in_reverse():
  from mtex.maps.boundary import _reversedOrder
  order, rows = _reversedOrder(np.array([0, 0, 0, 1, 1, 2, 2]), np.array([True, False, True]))
  assert np.array_equal(order, [2, 1, 0, 3, 4, 6, 5]) and np.array_equal(rows, [1, 1, 1, 0, 0, 1, 1])


def test_the_sides_swap_where_the_higher_phase_or_grain_comes_first():
  from mtex.maps.boundary import _sideSwap
  assert np.array_equal(_sideSwap(np.array([[1, 0], [1, 1], [1, 1], [-1, 1]]), np.array([[1, 2], [3, 2], [2, 3], [0, 4]])), [True, True, False, False])


def test_indexed_names_no_phase_unless_a_mineral_is_called_so():
  from mtex.maps.boundary import _namesNoPhase
  assert _namesNoPhase("indexed", phaseList(CS)) and not _namesNoPhase("notIndexed", phaseList("not indexed", CS))


def test_a_closed_chain_wraps_its_ends_onto_each_other():
  gB = diskCircle(5, 16)[0]
  prev, nxt, hasPrev, hasNext = gB.chainNeighbors()
  s, e = np.flatnonzero(gB.isChainStart), np.flatnonzero(gB.isChainEnd)
  closed = gB.isClosed[s]
  assert closed.any() and np.array_equal(prev[s], np.where(closed, e, s)) and np.array_equal(nxt[e], np.where(closed, s, e)) and np.array_equal(hasPrev[s], closed)


@pytest.mark.parametrize("seed", range(4))
def test_cat_ofPartsIsTheirUnionWalkedAgain(seed):
  # overlapping parts of one boundary join to the segments of their union, each once, in chains again
  from mtex import cat
  gB = blockBoundary()
  rng = np.random.default_rng(seed)
  a, b = rng.random(gB.size) < 0.5, rng.random(gB.size) < 0.5
  c, u = cat(gB[a], gB[b]), gB[a | b]
  key = lambda x: sorted(map(tuple, np.sort(x.F, axis=1)))
  assert key(c) == key(u) and len(set(map(tuple, np.sort(c.F, axis=1)))) == c.size
  assert np.array_equal(c.F, orderWalk(c).F)


def test_cat_refusesBoundariesOverOtherVertices():
  from mtex import cat
  with pytest.raises(ValueError):
    cat(blockBoundary(SQ4), blockBoundary(HEX4))
