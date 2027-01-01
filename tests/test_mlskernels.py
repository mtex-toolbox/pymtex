import numpy as np
import pytest
from scipy.spatial import cKDTree

from mtex import crystalFrame, getMTEXpref, setMTEXpref, specimenFrame
from mtex.functions import mlskernels as K
from mtex.geometry.kernels import qmul
from mtex.geometry.symreduce import functionGroups

rng = np.random.default_rng(7)


def _onSphere(n, D):
  x = rng.standard_normal((n, D))
  return x / np.linalg.norm(x, axis=1)[:, None]


# the result of a function with the compiled loops and with the NumPy forms
def _both(f):
  before, out = getMTEXpref("kernels", "numba"), []
  try:
    for kind in ("numba", "numpy"):
      setMTEXpref("kernels", kind)
      out.append(f())
  finally:
    setMTEXpref("kernels", before)
  return out


# the ansatz of degree L has the dimension of the polynomials of the degree in d variables, the constant last
def test_monomials_spanThePolynomialsOfTheDegree():
  tables, mu, basis, odd = K.monomials(3, 4)
  assert len(basis) == 35 and not basis[-1].any() and tables[4].shape == (35, 35) and np.all(np.diff(mu) >= 0)


# the compiled fits are those of the orthogonal decomposition, regularised or not
@pytest.mark.parametrize("D, L, rho", [(3, 4, 0.5), (3, 3, 0.45), (4, 4, 0.75), (4, 2, 0.5), (4, 0, 0.4)])
@pytest.mark.parametrize("tangent, limits", [(False, None), (True, None), (True, (3.0, 300.0, 3.0))])
def test_localFits_compiledIsTheNumpyForm(D, L, rho, tangent, limits):
  P, C, F = _onSphere(3000, D), _onSphere(40, D), rng.random((3000, 2))
  W, w = 0.5 + rng.random(3000), lambda t: (1 - t) ** 4 * (4 * t + 1)

  def fits():
    cloud = K.Cloud(P, np.arange(3000), 0.4 * rho)
    return K.localFits(cloud, C, np.full(40, rho), W[cloud.who], F, w, L, tangent=tangent, limits=limits if L else None, cap=250, need=1)

  (v, i, s), (v2, i2, s2) = _both(fits)
  assert np.allclose(v, v2, atol=1e-10) and np.allclose(i, i2, rtol=1e-7) and np.array_equal(s, s2)


# nor do they differ beside a cluster of nodes, where the Gram matrix is close to singular
@pytest.mark.parametrize("D, L", [(3, 4), (4, 2)])
def test_localFits_besideTheNodes(D, L):
  rng = np.random.default_rng(3)
  P = rng.standard_normal((4000, D))
  P /= np.linalg.norm(P, axis=1)[:, None]
  P, C = P[P[:, -1] > 0.9], np.eye(D)[-1:] * np.cos(0.6) + np.eye(D)[:2] * np.sin(0.6)
  F, w = rng.random((len(P), 1)), lambda t: (1 - t) ** 4 * (4 * t + 1)

  def fits():
    cloud = K.Cloud(P, np.arange(len(P)), 0.1)
    return K.localFits(cloud, C, np.full(2, 0.5), np.full(len(P), 0.01), F, w, L)

  (v, i, s), (v2, i2, s2) = _both(fits)
  assert i[:, K.AMPLIFICATION].min() > 1e3 and np.allclose(v, v2, rtol=1e-6) and np.allclose(i, i2, rtol=1e-6)


# the compiled search for the k-th nearest point is the k-d tree's, also where the points crowd
def test_Cloud_nthIsTheDistanceOfTheKDTree():
  P = _onSphere(4000, 4)
  P[:2000] = [1, 0, 0, 0] + 1e-4 * P[:2000]
  P /= np.linalg.norm(P, axis=1)[:, None]
  C = np.concatenate([P[:50], _onSphere(50, 4)])
  rho = K.Cloud(P, np.arange(4000), 0.1).nth(C, 30, 0.3, np.pi)
  assert np.allclose(2 * np.sin(rho / 2), cKDTree(P).query(C, k=[30])[0][:, 0], atol=1e-7)


# a neighbour beyond the reach is reported, not guessed
def test_Cloud_nthBeyondTheReachIsNaN():
  P = _onSphere(500, 3)
  assert np.isnan(K.Cloud(P, np.arange(500), 0.1).nth(P[:5], 400, 0.1, 0.2)).all()


# the Voronoi cells on the sphere of R^4 add up to it, and each is the one Qhull finds
def test_Cloud_volumesAreTheVoronoiCells():
  P = _onSphere(5000, 4)
  V, V2 = _both(lambda: K.Cloud(P, np.arange(5000), 0.1).volumes(P if getMTEXpref("kernels") == "numba" else P[:100], 0.3, np.pi))
  assert abs(V.sum() / (2 * np.pi ** 2) - 1) < (1e-4 if K.backend() == "numba" else 0.01) and np.abs(V[:100] / V2 - 1).max() < 0.01


# the cells of a lattice, whose corners lie on more planes than three
def test_Cloud_volumesOfALattice():
  x = np.stack(np.meshgrid(*[np.arange(-6, 7) * 0.01] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
  P = np.column_stack([np.ones(len(x)), x])
  P /= np.linalg.norm(P, axis=1)[:, None]
  inner = np.abs(x).max(axis=1) < 0.045
  assert np.allclose(K.Cloud(P, np.arange(len(P)), 0.01).volumes(P[inner], 0.02, np.pi), 1e-6, rtol=0.02)


# a centre that is its own point up to rounding keeps its whole cell, and the symmetric copies of a node have one volume
@pytest.mark.parametrize("D", [3, 4])
def test_Cloud_volumesOfCentresOffByRounding(D):
  P, rng = _onSphere(300, D), np.random.default_rng(1)
  if D == 4:
    G = crystalFrame("432").sym.rotations().data.reshape(-1, 1, 4)
    P = qmul(np.concatenate([G, -G]), P).reshape(-1, 4)
  cloud, C = K.Cloud(P, np.arange(len(P)), 0.1), P + 2e-15 * rng.standard_normal(P.shape)
  V = cloud.volumes(P, 0.3, np.pi)
  assert np.allclose(cloud.volumes(C, 0.3, np.pi), V, rtol=1e-6) and np.allclose(V.reshape(-1, 300), V[:300], rtol=1e-6)
  if D == 4:
    one, two = _both(lambda: cloud.volumes(C[::300], 0.3, np.pi))
    assert np.allclose(one, two, rtol=0.01)


# coinciding points share the cell of one of them, equally where they differ by rounding only, and the loop
# and Qhull agree on how
@pytest.mark.parametrize("spread", [0, 1e-15, 1e-10, 1e-7])
def test_Cloud_volumesOfCoincidingPoints(spread):
  P, rng = _onSphere(1000, 4), np.random.default_rng(2)
  Q = np.tile(P, (12, 1)) + spread * rng.standard_normal((12000, 4))
  Q /= np.linalg.norm(Q, axis=1)[:, None]
  V = K.Cloud(P, np.arange(1000), 0.1).volumes(P, 0.3, np.pi)
  cloud = K.Cloud(Q, np.arange(12000), 0.1)
  W = cloud.volumes(Q, 0.3, np.pi).reshape(12, 1000)
  assert np.allclose(W.sum(axis=0), V, rtol=0.02 if spread > 1e-12 else 1e-6) and (spread > 1e-12 or np.allclose(W, V / 12, rtol=1e-6))
  one, two = _both(lambda: cloud.volumes(Q[:20], 0.3, np.pi))
  assert np.allclose(one, two, rtol=0.01, atol=1e-3 * V.min())


# a cell with more faces than the loop keeps
def test_Cloud_volumesOfACellOfManyFaces():
  x = 0.05 * _onSphere(400, 3)
  P = np.vstack([[1, 0, 0, 0], np.column_stack([np.ones(400), x])])
  P /= np.linalg.norm(P, axis=1)[:, None]
  V = K.Cloud(P, np.arange(401), 0.05).volumes(P[:1], 0.2, np.pi)
  assert np.allclose(V, 4 / 3 * np.pi * 0.025 ** 3, rtol=0.03)


# the images of rotations under both groups, those a symmetry leaves as they are once
@pytest.mark.parametrize("a, b, exchange", [("432", "222", False), ("3", "3", True), ("1", "1", False)])
def test_orbit_compiledIsTheNumpyForm(a, b, exchange):
  q = _onSphere(60, 4)
  q[0] = [1, 0, 0, 0]
  L, R = functionGroups(crystalFrame(a), specimenFrame(b) if b == "222" else crystalFrame(b))
  one, two = _both(lambda: K.orbit(q, L, R, exchange, 0.3))
  order = [np.lexsort(np.column_stack([np.round(P, 6) + 0.0, w]).T) for P, w in (one, two)]
  assert len(one[0]) == len(two[0]) and np.allclose(one[0][order[0]], two[0][order[1]], atol=1e-12)
