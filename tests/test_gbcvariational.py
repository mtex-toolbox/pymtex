# the variational grain boundary criterion, gbcVariational and calcGrains(ebsd, variational=...)
import os

import numpy as np
import pytest

from mtex import EBSD, calcGrains, crystalFrame, degree, gbcVariational, gridify, orientation, phaseList, rotation, setMTEXpref, zvector
from mtex.maps.criteria import gbcvariational as V

CS = crystalFrame("m-3m", mineral="test")
LOCAL = os.path.join(os.path.dirname(__file__), "..", "..", "frameSymmetry", "data")


# three stripes of a lattice bent along y, the 3.6 degree steps between them smeared over three
# pairs of 1.2 degree, on a square or a hexagonal grid; MATLAB's check_calcGrainsCases
def stripes(hexagonal, n=24, seed=1):
  c, r = np.meshgrid(np.arange(n), np.arange(n))
  x, y = (c + (r % 2) / 2, r * np.sqrt(3) / 2) if hexagonal else (c, r)
  x, y = x.reshape(-1).astype(float), y.reshape(-1).astype(float)
  w = 1.2 * degree * (np.clip(x - 6.5, 0, 3) + np.clip(x - 14.5, 0, 3)) + 0.4 * degree * y
  w = w + 0.1 * degree * np.random.default_rng(seed).normal(size=n * n)
  o0 = orientation.byEuler(20 * degree, 35 * degree, 10 * degree, CS)
  rot = rotation.byAxisAngle(zvector, w) * rotation(o0)
  return gridify(EBSD(np.stack([x, y, 0 * x], axis=-1), rot, np.ones(n * n, dtype=np.int8), phaseList(CS)))


# the pair lists of a map, its rotations and plane positions, as the criterion gets them
def pairs(e):
  from mtex.maps.decomposition import decompose
  c = decompose(e)
  i, j = c.sites.pixel[c.cells[:, 0]], c.sites.pixel[c.cells[:, 1]]
  keep = (c.cells[:, 1] >= 0) & (i >= 0) & (j >= 0)
  xy = e.lattice.plane.to2d(e.pos.data.reshape(-1, 3).astype(float))
  return e.rotations.data.reshape(-1, 4).astype(float), xy, i[keep], j[keep]


@pytest.mark.parametrize("hexagonal", [False, True])
def test_a_step_smeared_below_delta_is_one_boundary(hexagonal):
  e = stripes(hexagonal)
  assert len(calcGrains(e.copy(), angle=1.5 * degree)) == 1
  g = calcGrains(e, variational=1.5 * degree)
  assert len(g) == 3 and np.all(np.abs(g.numPixel - 24**2 / 3) <= 24)


def test_the_grains_do_not_depend_on_the_symmetric_equivalent_a_pixel_stores():
  e = stripes(False)
  a = e.copy()
  calcGrains(a, variational=1.5 * degree)
  G = CS.sym.properGroup().rotations()
  g = G[np.random.default_rng(2).integers(len(G), size=len(e))]
  e.rotations = e.rotations * g.reshape(e.shape)
  calcGrains(e, variational=1.5 * degree)
  assert np.array_equal(a.grainId, e.grainId)


def test_the_grains_do_not_depend_on_the_order_of_the_pixels_and_the_pairs():
  q, xy, i, j = pairs(stripes(True))
  same = V.sameGrain(q, CS, xy, i, j, 1.5 * degree)
  rng = np.random.default_rng(3)
  perm, o = rng.permutation(len(q)), rng.permutation(len(i))
  inv = np.argsort(perm)
  flip = rng.random(len(i)) < 0.5
  a, b = np.where(flip, j, i)[o], np.where(flip, i, j)[o]
  assert np.array_equal(V.sameGrain(q[perm], CS, xy[perm], inv[a], inv[b], 1.5 * degree), same[o])


def test_the_minimal_cut_of_the_compiled_flow_is_scipys():
  # integer capacities on a grid of 30 x 30 nodes, so both flows are exact and the source side
  # of the minimal cut is one set
  rng = np.random.default_rng(4)
  n = 30
  k = np.arange(n * n).reshape(n, n)
  u = np.concatenate([k[:, :-1].ravel(), k[:-1, :].ravel()])
  v = np.concatenate([k[:, 1:].ravel(), k[1:, :].ravel()])
  cap = rng.integers(1, 20, size=len(u)).astype(float)
  source, sink = np.zeros(n * n), np.zeros(n * n)
  source[rng.choice(n * n, 40, replace=False)] = rng.integers(5, 60, size=40)
  sink[rng.choice(n * n, 40, replace=False)] = rng.integers(5, 60, size=40)
  assert np.array_equal(V.minCut(n * n, u, v, cap, source, sink), V.minCut(n * n, u, v, cap, source, sink, backend="numpy"))


@pytest.mark.parametrize("stage", ["removeSlope", "edgePreserving"])
def test_the_compiled_loops_and_their_fallbacks_agree(stage):
  q, xy, i, j = pairs(stripes(True))
  ids, ij = np.unique(np.concatenate([i, j]), return_inverse=True)
  i, j = ij[:len(i)], ij[len(i):]
  q, xy = q[ids], xy[ids]
  d = xy[j] - xy[i]
  h = np.min(np.hypot(d[:, 0], d[:, 1]))
  t = V.misorientationVector(q, CS, i, j)
  if stage == "edgePreserving":
    out = [V.edgePreserving(t, i, j, len(q), 1e-3, backend=b) for b in ("numba", "numpy")]
  else:
    e, k = V.gridDirections(d, h)
    e = np.concatenate([e, -e])
    nb, ps = V.neighbourTable(len(q), i, j, d, k, len(e) // 2)
    out = [V.removeSlope(t, 1e-3, d, e, h, i, k, nb, ps, backend=b) for b in ("numba", "numpy")]
  assert np.allclose(out[0], out[1], atol=1e-14)


def test_calcGrains_with_variational_is_the_criterion():
  e = stripes(False)
  a = calcGrains(e.copy(), variational=2 * degree, minPixel=5)
  b = calcGrains(e.copy(), gbcVariational(2 * degree), minPixel=5)
  assert np.array_equal(a.numPixel, b.numPixel)
  crit = gbcVariational(2 * degree, share=0.8)
  assert crit.handlesMinPixel and not crit.evaluatesPairs
  assert crit.setMinPixel(7).minPixel == 7 and crit.setMinPixel(7).share == 0.8 and crit.minPixel == 1
  with pytest.raises(ValueError):
    gbcVariational(share=0.5)


def test_the_kernels_preference_gives_the_same_grains():
  e = stripes(True)
  a = calcGrains(e.copy(), variational=1.5 * degree).numPixel
  setMTEXpref("kernels", "numpy")
  b = calcGrains(e.copy(), variational=1.5 * degree).numPixel
  assert np.array_equal(a, b)


@pytest.mark.skipif(not os.path.isdir(os.path.join(LOCAL, "EBSD")), reason="the MTEX data folder is not here")
def test_the_forsterite_crop_has_matlabs_grains():
  # MATLAB develop 4fa6900d3, ebsd(1:120,1:160) of the gridded forsterite map,
  # calcGrains(ebsd,'variational',1.5*degree): 266 grains, the pixels of every grain as here
  from mtex import mtexdata
  e = mtexdata("forsterite", root=LOCAL, download=False)[0:120, 0:160]
  g = calcGrains(e, variational=1.5 * degree)
  n = np.bincount(e.grainId.reshape(-1))[1:].astype(np.int64)
  assert len(g) == 266 and np.sort(n)[::-1][:4].tolist() == [2570, 978, 948, 896] and int((n**2).sum()) == 13070575
