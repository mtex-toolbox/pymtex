import warnings

import numpy as np
import pytest

from mtex import (Miller, S2FunHarmonic, S2FunMLS, SO3FunHarmonic, SO3FunMLS, angle, crystalFrame, degree, equispacedS2Grid, orientation,
                  rotation, specimenFrame, unimodalODF, vector3d)

rng = np.random.default_rng(11)

v, w = vector3d.rand(1500, rng=rng), vector3d.rand(60, rng=rng)
cs, ss = crystalFrame("432"), specimenFrame("222")
c1, s1 = crystalFrame("1"), specimenFrame()

# homogeneous polynomials of degree four and three, which the ansatz of the degree holds
quartic = lambda v: v.x ** 3 * v.y + v.z ** 2 - v.x * v.y + 1
cubic = lambda v: v.x ** 3 + v.x * v.y * v.z - v.z
# squares of matrix entries, of degree four in the quaternion and invariant under half turns on both sides
entries = lambda o: rotation(o).matrix()[..., 2, 2] ** 2 - 2 * rotation(o).matrix()[..., 0, 1] ** 2

MODES = [{}, {"useSmoothDelta": False}, {"useVoronoiWeights": False}, {"oF": 6}, {"weight": "wendlandC6"}, {"weight": "auto"},
         {"weight": lambda t: 1 - t}]


# without regularisation every way to choose nodes and weights reproduces the polynomials of the ansatz
@pytest.mark.parametrize("mode", MODES + [{"delta": 25 * degree}])
def test_S2FunMLS_reproducesPolynomials(mode):
  assert np.allclose(S2FunMLS(v, quartic(v), regularise=False, **mode).eval(w), quartic(w), atol=1e-10)


# an odd degree holds the odd polynomials
def test_S2FunMLS_reproducesOddPolynomials():
  assert np.allclose(S2FunMLS(v, cubic(v), regularise=False, degree=3).eval(w), cubic(w), atol=1e-10)


# the same on SO(3), the nodes with their images under both symmetries
@pytest.mark.parametrize("mode", MODES[:4] + [{"delta": 60 * degree}])
@pytest.mark.parametrize("frames", [(c1, s1), (crystalFrame("222"), s1), (crystalFrame("222"), ss)])
def test_SO3FunMLS_reproducesPolynomials(mode, frames):
  o, r = orientation.rand(1500, *frames, rng=rng), orientation.rand(40, *frames, rng=rng)
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    assert np.allclose(SO3FunMLS(o, entries(o), regularise=False, **mode).eval(r), entries(r), atol=1e-9)


# the default, regularised fit follows a smooth function
def test_SO3FunMLS_approximatesASmoothFunction():
  odf = unimodalODF(orientation.byEuler(10 * degree, 40 * degree, 20 * degree, cs, ss), halfwidth=30 * degree)
  o, r = orientation.rand(4000, cs, ss, rng=rng), orientation.rand(200, cs, ss, rng=rng)
  assert np.max(np.abs(SO3FunMLS(o, odf.eval(o)).eval(r) - odf.eval(r))) < 1e-3 * np.max(odf.eval(r))


# equivalent orientations have one value, whatever the values at the nodes are
def test_SO3FunMLS_hasTheSymmetriesOfItsFrames():
  f, r = SO3FunMLS(orientation.rand(2000, cs, ss, rng=rng), rng.random(2000)), rotation.rand(50, rng=rng)
  l, g = ss.sym.properGroup().rotations(), cs.sym.properGroup().rotations()
  assert np.allclose(f.eval(l[1] * r * g[7]), f.eval(r), atol=1e-9)


# with exchange symmetry a misorientation and its inverse are one point
def test_SO3FunMLS_antipodalNodesGiveAnExchangeSymmetricFunction():
  m = orientation.rand(1000, cs, cs, rng=rng)
  m.antipodal = True
  f, r = SO3FunMLS(m, rng.random(1000)), rotation.rand(50, rng=rng)
  assert f.antipodal and np.allclose(f.eval(r), f.eval(r.inv()), atol=1e-9)


# axes given on one side are found from the other
def test_S2FunMLS_antipodalNodesGiveAnEvenFunction():
  u = vector3d(v.data * np.sign(v.z)[:, None], antipodal=True)
  f = S2FunMLS(u, quartic(u), regularise=False)
  assert np.allclose(f.eval(w), quartic(w), atol=1e-10) and np.allclose(f.eval(-w), f.eval(w), atol=1e-12)


# crystal directions are fitted as the directions they are
def test_S2FunMLS_equivalentCrystalDirectionsStayApart():
  y = rng.random(v.size)
  f = S2FunMLS(vector3d(v.data, frame=cs), y)
  assert f.frame is cs and np.allclose(f.eval(vector3d(w.data, frame=cs)), S2FunMLS(v, y).eval(w), atol=1e-12)


# nodes in clusters and in between, whose supports differ by a factor of ten
def test_S2FunMLS_nodesOfVaryingDensity():
  near = vector3d(np.array([0, 0, 1.0]) + 0.02 * rng.standard_normal((1500, 3))).normalize()
  u = vector3d(np.concatenate([v.data, near.data]))
  x = vector3d(np.concatenate([w.data, near.data[:50]]))
  values, fits = S2FunMLS(u, quartic(u), regularise=False).eval(x, withInfo=True)
  assert np.allclose(values, quartic(x), atol=1e-9) and fits.delta.max() > 8 * fits.delta.min()


# a radius that leaves too few nodes grows until there are enough
def test_S2FunMLS_smallSupportsGrow():
  f = S2FunMLS(v, quartic(v), regularise=False, delta=3 * degree)
  with pytest.warns(UserWarning, match="too few nodes"):
    assert np.allclose(f.eval(w), quartic(w), atol=1e-6)


# nodes on one circle do not determine a polynomial beside it
def test_S2FunMLS_warnsOfUndeterminedFits():
  u = vector3d.byPolar(np.pi / 2, np.linspace(0, 2 * np.pi, 400, endpoint=False))
  with pytest.warns(UserWarning, match="do not determine"):
    S2FunMLS(u, u.x, regularise=False).eval(vector3d.byPolar(np.array([80.0]) * degree, 0.3))


# the damping bounds the amplification of the values at the edge of the data and leaves the inside alone
def test_S2FunMLS_regularisationBoundsTheAmplification():
  cap = v[np.asarray(v.z) > 0]
  x = vector3d.byPolar(np.array([20, 95, 100]) * degree, 0.3)
  _, fits = S2FunMLS(cap, quartic(cap)).eval(x, withInfo=True)
  assert fits.regularisedAmplification[0] == pytest.approx(fits.amplification[0]) and np.all(
    fits.regularisedAmplification[1:] < 0.5 * fits.amplification[1:])


# nodes given twice take the mean of their values
def test_S2FunMLS_coincidingNodesAreMerged():
  y = quartic(v)
  with pytest.warns(UserWarning, match="1 nodes coincide"):
    f = S2FunMLS(vector3d(np.concatenate([v.data, v.data[:1]])), np.concatenate([y, y[:1] + 1]))
  assert f.nodes.size == v.size and np.isclose(f.values[0], y[0] + 0.5)


# nodes without a direction or a value are left out
def test_S2FunMLS_leavesOutNaN():
  data, y = v.data.copy(), quartic(v)
  data[3], y[5] = np.nan, np.nan
  f = S2FunMLS(vector3d(data), y, regularise=False)
  assert f.nodes.size == v.size - 2 and np.allclose(f.eval(w), quartic(w), atol=1e-10)


# no value at a point without a direction
def test_S2FunMLS_isNaNAtNaN():
  assert np.array_equal(np.isnan(S2FunMLS(v, quartic(v)).eval(vector3d([[0, 0, 1.0], [np.nan, 0, 0]]))), [False, True])


# a single wrong value hardly shows when outliers are detected
def test_S2FunMLS_detectOutliersIgnoresAWrongValue():
  y = quartic(v)
  y[0] += 100
  assert abs(S2FunMLS(v, y, detectOutliers=True).eval(v[0]) - quartic(v[0])) < 0.01 < abs(S2FunMLS(v, y).eval(v[0]) - quartic(v[0]))


# the subsampled fit takes one node per unknown and still reproduces the ansatz
def test_S2FunMLS_subsampleTakesOneNodePerUnknown():
  f = S2FunMLS(v, quartic(v), subsample=True)
  values, fits = f.eval(w[:10], withInfo=True)
  assert np.allclose(values, quartic(w[:10]), atol=1e-6) and np.all(fits.numNodes <= f.dim)


# lists of functions and complex values, each as if alone
def test_S2FunMLS_listsAndComplexValues():
  a, b = rng.random(v.size), rng.random(v.size)
  f = S2FunMLS(v, np.stack([a + 1j * b, b], axis=1))
  A, B = S2FunMLS(v, a).eval(w), S2FunMLS(v, b).eval(w)
  assert len(f) == 2 and np.allclose(f.eval(w), np.stack([A + 1j * B, B], axis=1)) and np.allclose(f.conj()[0].eval(w), A - 1j * B)


# numbers and functions on the same nodes act on the values there, others on the values anywhere
def test_S2FunMLS_arithmetic():
  f, g = S2FunMLS(v, quartic(v)), S2FunMLS(w := vector3d.rand(1000, rng=rng), cubic(w))
  x, y = v[:30], f.eval(v[:30])
  assert np.allclose((2 * f - 1).eval(x), 2 * y - 1, atol=1e-5) and isinstance(f * f / 2, S2FunMLS) and np.allclose((f * f).values, f.values ** 2)
  assert np.allclose((f + g).eval(x), y + g.eval(x)) and np.allclose((f * g).eval(x), y * g.eval(x))


# rotating the function rotates its nodes
def test_S2FunMLS_rotate():
  f, r = S2FunMLS(v, rng.random(v.size)), rotation.byEuler(0.3, 0.8, 1.2)
  assert np.allclose(f.rotate(r).eval(r * w), f.eval(w), atol=1e-2) and isinstance(f.rotate(r), S2FunMLS)


# a rotation that breaks a symmetry leaves its values in place
@pytest.mark.parametrize("side", ["left", "right"])
def test_SO3FunMLS_rotate(side):
  o, r = orientation.rand(1500, crystalFrame("222"), ss, rng=rng), rotation.rand(30, rng=rng)
  f, q = SO3FunMLS(o, entries(o), regularise=False), rotation.byEuler(0.3, 0.8, 1.2)
  with pytest.warns(UserWarning, match="remove"):
    g = f.rotate(q, side=side)
  assert np.allclose(g.eval(q * r if side == "left" else r * q), entries(r), atol=1e-9)


# the copies of a node that a symmetry of the other side leaves in place are one
@pytest.mark.filterwarnings("ignore:Rotating a function")
def test_SO3FunMLS_rotateMergesCoincidingCopies():
  cs = crystalFrame("222")
  o = orientation(np.concatenate([[[1.0, 0, 0, 0]], rotation.rand(300, rng=rng).data]), cs, cs)
  f, q = SO3FunMLS(o, rng.random(301), degree=2, regularise=False, useSmoothDelta=False), rotation.byEuler(0.3, 0.8, 1.2)
  g = f.rotate(q)
  assert len(g.nodes) == 1 + 4 * 300 and np.allclose(g.eval(q * rotation(o)[:5]), f.eval(o[:5]), atol=1e-9)


# the function of the inverse exchanges the frames
def test_SO3FunMLS_inv():
  o, r = orientation.rand(1500, crystalFrame("222"), s1, rng=rng), rotation.rand(30, rng=rng)
  f = SO3FunMLS(o, entries(o), regularise=False).inv()
  assert f.SS is o.CS and np.allclose(f.eval(r.inv()), entries(r), atol=1e-9)


# the harmonic form and what is computed with it
def test_MLS_harmonicForm():
  f = S2FunMLS(v, quartic(v), regularise=False)
  assert np.isclose(f.mean(), S2FunHarmonic(quartic, bandwidth=8).mean()) and np.allclose(S2FunHarmonic(f).eval(w), quartic(w), atol=1e-5)


def test_SO3FunMLS_harmonicForm():
  o = orientation.rand(1500, c1, s1, rng=rng)
  f = SO3FunMLS(o, entries(o), regularise=False)
  assert np.isclose(SO3FunHarmonic(f, bandwidth=4).mean(), 1 / 3 - 2 / 3, atol=1e-6)


# another function sampled on a grid
def test_MLS_fromAFunction():
  odf = unimodalODF(orientation.byEuler(0.2, 0.4, 0.1, cs, s1), halfwidth=30 * degree)
  r = orientation.rand(50, cs, s1, rng=rng)
  assert np.allclose(S2FunMLS(quartic, resolution=6 * degree).eval(w), quartic(w), atol=1e-3)
  assert np.allclose(SO3FunMLS(odf, resolution=7.5 * degree).eval(r), odf.eval(r), atol=0.02 * np.max(odf.eval(r)))


# the Voronoi weights of the nodes add up to the region of the symmetries
def test_MLS_voronoiCellsFillTheRegion():
  f = SO3FunMLS(orientation.rand(1000, cs, ss, rng=rng), np.zeros(1000))
  assert np.isclose(S2FunMLS(v, v.x)._cells().sum(), 4 * np.pi) and np.isclose(f._cells().sum(), 2 * np.pi ** 2 / (2 * 24 * 4), rtol=0.01)


# nodes that coincide under a symmetry given to the function afterwards share the cell they have in common
def test_MLS_voronoiCellsOfNodesASymmetryMakesCoincide():
  o = rotation.rand(200, rng=np.random.default_rng(5))
  copies = (o[None] * cs.sym.rotations().flatten()[:, None]).flatten()
  f = SO3FunMLS(orientation(copies, cs.stripSym(), ss), np.zeros(copies.size), degree=2)
  f.CS = cs
  one = SO3FunMLS(orientation(o, cs, ss), np.zeros(200), degree=2)._cells()
  assert np.allclose(f._cells().reshape(-1, 200), one / cs.numSym(), rtol=1e-6)
  g = S2FunMLS(vector3d(np.concatenate([v.data, -v.data])), np.tile(v.x, 2))
  g.antipodal = True
  assert np.isclose(g._cells().sum(), 2 * np.pi) and np.allclose(*g._cells().reshape(2, -1))


# the cells turn with the nodes
def test_MLS_voronoiCellsOfTurnedNodes():
  rng = np.random.default_rng(1)
  u = vector3d.rand(20000, rng=rng)
  f = S2FunMLS(u, u.x)
  g = f
  for r in rotation.rand(5, rng=rng):
    g = g.rotate(r)
    assert np.allclose(g._cells(), f._cells(), rtol=1e-6)


# the distances that describe the nodes
def test_MLS_distances():
  grid = equispacedS2Grid(resolution=5 * degree)
  f = S2FunMLS(grid, grid.x)
  assert 2.5 * degree < f.fillDistance < 5 * degree and 3.5 * degree < f.separationDistance <= 5.1 * degree
  assert np.isclose(f.computeDelta(), np.arccos(1 - 2 * f.nn / grid.size))
  o = orientation.rand(500, c1, s1, rng=rng)
  D = angle(o[:, None], o[None])
  assert np.isclose(SO3FunMLS(o, np.zeros(500), degree=2).separationDistance, np.min(D[~np.eye(500, dtype=bool)]), atol=1e-7)


# vector3d.interp reaches it by name
def test_interp_MLS():
  assert np.array_equal(v.interp(quartic(v), w, "MLS", degree=3), S2FunMLS(v, quartic(v), degree=3).eval(w))


# what cannot be is said at once
def test_MLS_refuses():
  with pytest.raises(ValueError, match="too few"):
    S2FunMLS(v[:100], np.zeros(100))
  with pytest.raises(ValueError, match="as many values"):
    S2FunMLS(v, np.zeros(7))
  with pytest.raises(ValueError, match="unknown weight"):
    S2FunMLS(v, quartic(v), weight="tent").eval(w)
  with pytest.raises(ValueError, match="thresholds"):
    S2FunMLS(v, quartic(v), minCond=5, maxCond=3).eval(w)
  with pytest.raises(ValueError, match="frame"):
    S2FunMLS(vector3d(v.data, frame=cs), quartic(v)).eval(Miller(1, 0, 0, crystalFrame("622")))
