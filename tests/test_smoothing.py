# M4: the staircase of a measured boundary turned into a smooth curve, the Julia SM1 to SM5
import numpy as np
import pytest

from mtex import EBSD, phaseList, crystalFrame, rotation, zvector, degree, calcGrains, smoothBoundary
from mtex import boundaryNetwork, laplaceFilter, taubinFilter, curvatureFilter, huberFilter, boundaryFilter
from mtex.maps.smoothing import restoreArea
from mtex.maps.polygon import signedArea2
from conftest import close
from test_boundary import boundaryMap, SQ4, HEX4


# a closed ring of n vertices, which is the network a filter's gain is stated on
def ringNetwork(n):
  nbr = np.array([[(i - 1) % n, (i + 1) % n] for i in range(n)]).reshape(-1)
  return boundaryNetwork.byArrays(np.arange(0, 2 * n + 1, 2), nbr, np.zeros(n, dtype=bool), np.arange(n))


def ringOf(n, R):
  t = 2 * np.pi * np.arange(n) / n
  return np.stack([R * np.cos(t), R * np.sin(t)], axis=1)


def meanRadius(V):
  return np.mean(np.linalg.norm(V, axis=1))


def test_SM1_the_network_is_what_may_move_and_what_may_not():
  g = calcGrains(boundaryMap(SQ4, 2, 10), angle=5 * degree)
  net = boundaryNetwork(g.boundary, g.innerBoundary)
  # every vertex of the boundary, and nothing else out of the pool of the map
  assert len(net) == len(np.unique(g.boundary.F)) and len(net) < len(g.boundary.V)
  assert np.all(net.degree >= 2) and all(net.numNeighbors(i) == len(net.neighbors(i)) for i in range(len(net)))
  # the border of the map is held; what is left to move is the cross between the blocks, its
  # four ends on the border apart
  assert np.count_nonzero(~net.fixed) == 37
  rim = np.unique(g.boundary.F[g.boundary.grainId.min(axis=1) == 0])
  assert np.all(net.fixed[np.isin(net.used, rim)])
  assert not boundaryNetwork(g.boundary, g.innerBoundary, moveOuterBoundary=True).fixed.any()
  # the Laplacian averages the neighbours and takes the vertex off
  L = net.laplacian()
  assert close(L.sum(axis=1), 0) and close(L.diagonal(), -1)
  assert "vertices" in repr(net)


def test_the_border_of_a_square_map_is_held_and_the_teeth_of_a_hexagonal_one_are_smoothed():
  rim = lambda gr: np.count_nonzero((gr.boundary.grainId == 0).any(axis=1))
  for A, held in ((SQ4, True), (HEX4, False)):
    g = calcGrains(boundaryMap(A, 2, 10), angle=5 * degree)
    net, h = boundaryNetwork(g.boundary, g.innerBoundary), g.smoothBoundary()
    onRim = np.isin(net.used, g.boundary.F[(g.boundary.grainId == 0).any(axis=1)])
    assert net.fixed[onRim].all() == held
    # what a straight border keeps is its corners and junctions; on the hexagonal one rounding decides
    # which of the equal teeth the simplification takes, 34 to 46 of 158 segments stay
    assert rim(h) == 8 if held else rim(h) < rim(g) / 2
    assert abs(h.area.sum() / g.area.sum() - 1) < 0.01


def test_SM2_the_smoothing_leaves_a_straight_boundary_where_it_is():
  g = calcGrains(boundaryMap(SQ4, 2, 10), angle=5 * degree)
  h = g.smoothBoundary(10)
  # the cross between the blocks is straight and its centre is symmetric, so there is nothing
  # for the smoothing to move, and the simplification leaves one segment per straight run
  assert close(h.area, g.area) and close(h.area.sum(), 400) and close(h.perimeter, g.perimeter)
  assert len(h.boundary) == 12 and len(smoothBoundary(g, 0).boundary) == 12
  # every pixel edge is recorded, the border of the map is none
  assert np.array_equal(np.unique(g.boundary.pixelDist), [0, 1]) and np.count_nonzero(g.boundary.pixelDist) == 40
  # the simplification can be left out
  assert len(g.smoothBoundary(1, simplify=False).boundary) == len(g.boundary)
  # the loops still index the one pool of vertices both boundaries share
  assert h.boundary.V is h.innerBoundary.V and np.array_equal(h.id, g.id)
  # a filter is the first argument as an iteration count is
  assert close(g.smoothBoundary(taubinFilter(3)).area.sum(), 400) and close(g.smoothBoundary(curvatureFilter()).area.sum(), 400)


def test_SM3_the_filters_have_the_gain_they_claim():
  n, R = 60, 10.0
  net, V = ringNetwork(n), ringOf(n, R)
  assert close(meanRadius(V), R)
  s2 = np.sin(np.pi / n) ** 2
  # a circle is the mode of the network at w = 2 pi / n, so every filter acts on it by its
  # gain there and nothing else happens
  for it in (1, 5, 25):
    assert close(meanRadius(laplaceFilter(it).smooth(V, net, 1)), R * (1 - 0.5 * s2) ** it, 1e-9)
    assert close(meanRadius(taubinFilter(it).smooth(V, net, 1)), R * ((1 - s2) * (1 + 1.06 * s2)) ** it, 1e-9)
  # the Laplacian shrinks without bound, Taubin gives the area back
  assert meanRadius(laplaceFilter(200).smooth(V, net, 1)) < 0.97 * R
  assert meanRadius(taubinFilter(200).smooth(V, net, 1)) > 0.999 * R
  # the variational filter is one solve, and its gain is 1 / (1 + 4 alpha sin^4(w/2))
  for alpha in (1.0, 100.0):
    assert close(meanRadius(curvatureFilter(alpha=alpha).smooth(V, net, 1)), R / (1 + 4 * alpha * s2 ** 2), 1e-9)
  assert np.array_equal(curvatureFilter(alpha=0).smooth(V, net, 1), V)
  with pytest.raises(ValueError):
    taubinFilter(mu=0.1).smooth(V, net, 1)
  with pytest.raises(NotImplementedError):
    boundaryFilter().smooth(V, net, 1)
  # a fixed vertex does not move
  net.fixed[0] = True
  assert np.array_equal(laplaceFilter(5).smooth(V, net, 1)[0], V[0]) and np.array_equal(curvatureFilter(5).smooth(V, net, 1)[0], V[0])


def test_SM4_a_smoothing_length_is_a_length_an_iteration_count_is_not():
  R = 10.0
  # the same circle sampled twice as densely: the wavelength damped to half amplitude is
  # stated in the units of the map, so the same length does the same thing to the same shape
  for n, m in ((60, 120), (100, 200)):
    h1, h2 = 2 * np.pi * R / n, 2 * np.pi * R / m
    V1, V2 = ringOf(n, R), ringOf(m, R)
    net1, net2 = ringNetwork(n), ringNetwork(m)
    # a wavelength of the whole circumference halves the circle itself
    F = curvatureFilter(2 * np.pi * R)
    assert close(F.weight(h1), 1 / (4 * np.sin(np.pi / n) ** 4), 1e-6)
    assert close(meanRadius(F.smooth(V1, net1, h1)), R / 2, 1e-9)
    assert close(meanRadius(F.smooth(V2, net2, h2)), R / 2, 1e-9)
    # a count of iterations at the same rate does not survive the resampling
    assert meanRadius(laplaceFilter(25).smooth(V1, net1, h1)) < meanRadius(laplaceFilter(25).smooth(V2, net2, h2)) - 0.05
  # and the smoothing length cannot be shorter than the sampling can represent
  assert curvatureFilter(0.1).weight(1.0) == curvatureFilter(2.0).weight(1.0)
  assert huberFilter(0.1).weight(1.0) == curvatureFilter(2.0).weight(1.0) and curvatureFilter(alpha=3).weight(1.0) == 3


def test_SM5_the_Huber_filter_leaves_a_facet_faceted():
  # a hexagon, each side sampled at ten vertices: the corners turn by 60 degrees and the
  # sides are straight
  R, m = 10.0, 10
  V = []
  for c in range(6):
    a = np.array([R * np.cos(np.pi * c / 3), R * np.sin(np.pi * c / 3)])
    b = np.array([R * np.cos(np.pi * (c + 1) / 3), R * np.sin(np.pi * (c + 1) / 3)])
    V += [a + (b - a) * k / m for k in range(m)]
  V = np.array(V)
  net = ringNetwork(6 * m)
  h = R / m
  # the quadratic penalty rounds the corner, the Huber one pays for it once and leaves it
  # where it is
  cv = curvatureFilter(4 * h).smooth(V, net, h)
  hb = huberFilter(4 * h).smooth(V, net, h)
  assert np.linalg.norm(cv[0]) < 0.985 * R and np.linalg.norm(hb[0]) > 0.995 * R
  # so the Huber result stays closer to the hexagon everywhere
  err = lambda W: np.sum(np.abs(np.linalg.norm(W, axis=1) - np.linalg.norm(V, axis=1)))
  assert err(hb) < err(cv) / 2
  # a threshold no corner reaches makes it the curvature filter again
  assert close(huberFilter(4 * h, threshold=np.pi).smooth(V, net, h), cv, 1e-8)
  assert "threshold" in repr(huberFilter()) and "mu" in repr(taubinFilter())


def test_SM6_a_subset_smooths_as_the_whole_does():
  # a two by two pixel grain at the junction of three neighbours; without the largest
  # neighbour the junction has degree two, and the chains meeting there have different
  # pairs of grains and so must not be welded into one walk
  n = 12
  i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
  i, j = i.reshape(-1), j.reshape(-1)
  block = np.where((5 <= i) & (i <= 6) & (5 <= j) & (j <= 6), 4, np.where(i < 6, 1, np.where(j < 6, 2, 3)))
  pos = np.stack([i, j, np.zeros(n * n)], axis=-1).astype(float)
  e = EBSD(pos, rotation.byAxisAngle(zvector, block * 20 * degree), np.ones(n * n, dtype=np.int8), phaseList(crystalFrame("m-3m", mineral="t")))
  g = calcGrains(e, angle=5 * degree)
  assert len(g) == 4
  sub = g[g.id != g.id[np.argmax(g.numPixel)]]
  assert len(sub) == 3
  for sm in (sub.simplifyBoundary(), sub.refineBoundary(), sub.smoothBoundary(5)):
    assert all(len(ls) > 0 for ls in sm.loops) and np.all(sm.area > 0)
  sm = sub.smoothBoundary(5)
  tiny = int(np.argmin(sm.numPixel))
  assert sm.numPixel[tiny] == 4 and 0.5 < sm.area[tiny] / sub.area[tiny] < 1.5


def test_SM6_the_pixels_next_to_a_pixel_edge_stay_in_their_grain():
  from scipy.spatial import cKDTree
  n = 40
  i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
  P = np.stack([i.reshape(-1), j.reshape(-1)], axis=1).astype(float)
  rng = np.random.default_rng(3)
  grain = cKDTree(rng.uniform(0, n, (12, 2))).query(P)[1]
  # notIndexed discs, which the fill model gives to the grains around them
  phase = (cKDTree(rng.uniform(5, n - 5, (3, 2))).query(P)[0] > 1.5).astype(np.int8)
  e = EBSD(np.column_stack([P, np.zeros(n * n)]), rotation.byAxisAngle(zvector, np.arange(12)[grain] * 7 * degree), phase,
           phaseList(crystalFrame("m-3m", mineral="t")))
  g = calcGrains(e, angle=5 * degree)
  b = g.boundary
  d = float(np.median(b.pixelDist[b.pixelDist > 0]))
  px = np.isin(np.asarray(e.id).reshape(-1), b.ebsdId[b.pixelDist > 0])
  xy, gid = P[px], np.asarray(e.grainId).reshape(-1)[px]
  jct = np.flatnonzero(b.vertexDegree() > 2)
  for F in (taubinFilter(20), laplaceFilter(3), curvatureFilter(), huberFilter()):
    for h in (smoothBoundary(g, F), smoothBoundary(g, F, simplify=False)):
      assert np.array_equal(h.id[h.findByLocation(xy)], gid), type(F).__name__
    # a junction moves no further than into the corner of its cell
    assert np.linalg.norm(h.boundary.V[jct] - b.V[jct], axis=1).max() < d / np.sqrt(2)


def test_the_adjacency_lists_both_ends_of_every_edge_by_vertex():
  from mtex.maps.smoothing import _adjacency
  ptr, nbr = _adjacency(np.array([[0, 1], [1, 2], [2, 0], [1, 3]]), 4)
  assert np.array_equal(ptr, [0, 2, 5, 7, 8]) and np.array_equal(nbr, [1, 2, 2, 3, 0, 0, 1, 1])


def test_every_row_of_the_laplacian_sums_to_zero():
  net = boundaryNetwork.byArrays([0, 2, 4, 6], [1, 2, 0, 2, 0, 1], [False] * 3, [0, 1, 2])
  L = net.laplacian().toarray()
  assert np.allclose(L.sum(axis=1), 0) and np.allclose(np.diag(L), -1)


# an 11 x 11 map of four quadrants 20 degrees apart with the pixels of mask, inside the first
# quadrant, turned by 80 degrees
def islandMap(mask):
  i, j = np.meshgrid(np.arange(11), np.arange(11), indexing="xy")
  i, j = i.reshape(-1), j.reshape(-1)
  pos = np.stack([i, j, np.zeros(121)], axis=-1).astype(float)
  rot = rotation.byAxisAngle(zvector, np.where(mask(i, j), 80.0, 20.0 * ((i >= 5) + 2 * (j >= 5))) * degree)
  return EBSD(pos, rot, np.ones(121, dtype=np.int8), phaseList(crystalFrame("1", mineral="test")))


def test_the_area_restoration_scales_a_shrunk_loop_back():
  V = 0.7 * np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
  W = restoreArea(V, [[np.arange(4)]], np.array([1.0]), np.zeros(4, dtype=bool), 1.0)
  assert close(signedArea2(W) / 2, 1.0, tol=1e-9) and close(W.mean(axis=0), V.mean(axis=0), tol=1e-12)


def test_a_grain_of_a_few_pixels_keeps_its_measured_area():
  for mask, area in ((lambda i, j: (i == 2) & (j == 2), 1.0), (lambda i, j: ((i == 2) & (j >= 1) & (j <= 3)) | ((i == 3) & (j == 2)), 4.0)):
    g = calcGrains(islandMap(mask), angle=10 * degree)
    small = np.argmin(g.numPixel)
    assert close(g.area[small], area, tol=1e-9)
    assert abs(g.smoothBoundary().area[small] - area) < 0.02 * area and abs(g.smoothBoundary(taubinFilter(5)).area[small] - area) < 0.02 * area


def test_a_grain_of_fewer_than_14_vertices_keeps_every_one_through_the_smoothing():
  g = calcGrains(islandMap(lambda i, j: (i >= 1) & (i <= 3) & (j >= 1) & (j <= 2)), angle=10 * degree)
  small = g.id[np.argmin(g.numPixel)]
  segments = lambda gr: np.count_nonzero((gr.boundary.grainId == small).any(axis=1))
  assert segments(g) == 10 and segments(g.smoothBoundary()) == 10
