# S2FunHarmonic (docs/plans/functions.md F3d)
import numpy as np
import pytest

from mtex import (Miller, S2DeLaValleePoussinKernel, S2FunHarmonic, crystalFrame, degree, dot, mean, norm, quadratureS2Grid,
                  vector3d, zvector, symmetrise)

rng = np.random.default_rng(34)


def randomCoefficients(n):
  return rng.standard_normal(n) + 1j * rng.standard_normal(n)


def test_S2FunHarmonic_ofAKernelIsTheKernelAboutZ():
  psi = S2DeLaValleePoussinKernel(halfwidth=10 * degree)
  f = S2FunHarmonic(psi)
  assert f.frame is None and f.isReal and not f.antipodal and np.isclose(mean(f), 1)
  for v in vector3d.rand(5, rng=rng):
    assert abs(f.eval(v) - psi.eval(v.z)) < 1e-2 * psi.eval(1.0)


def test_S2FunHarmonic_evaluationKeepsTheShapeAndNormalises():
  f = S2FunHarmonic(S2DeLaValleePoussinKernel(halfwidth=10 * degree))
  vs = vector3d.rand(3, 4, rng=rng)
  assert f.eval(vs).shape == (3, 4) and np.allclose(f.eval(vs), [[f.eval(vs[i, j]) for j in range(4)] for i in range(3)])
  assert np.isclose(f.eval(vector3d(0, 0, 2)), f.eval(zvector))


def test_S2FunHarmonic_inAFrameRefusesAnotherAndSymmetrisationMakesItInvariant():
  # in a frame: framed arguments must match, symmetrisation makes it invariant
  cs = crystalFrame("6/mmm")
  g = S2FunHarmonic(randomCoefficients(49), cs)
  with pytest.raises(ValueError):
    g.eval(Miller(0, 0, 1, crystalFrame("m-3m")))
  m = Miller(1, 2, 3, cs)
  assert np.isclose(g.eval(m), g.eval(vector3d(m.data)))
  E = cs.sym.rot.flatten()
  for i in range(E.size):
    assert np.isclose(g.eval(E[i] * vector3d(m.data)), g.eval(vector3d(m.data)))
  assert symmetrise(g).isclose(g)


def test_symmetrise_overASubgroupTheFrameDoesNotName():
  # a subgroup the frame does not name
  rots = crystalFrame("6").sym.rotations().flatten()
  gs = S2FunHarmonic(randomCoefficients(49)).symmetrise(rots)
  v = vector3d.rand(rng=rng)
  assert np.isclose(gs.eval(rots[1] * v), gs.eval(v))


def test_S2FunHarmonic_antipodalHasEvenDegreesOnly():
  # axes: even degrees only, invariant under the antipode
  a = S2FunHarmonic(randomCoefficients(36), antipodal=True)
  assert a.antipodal and np.all(a.fhat[1:4] == 0) and np.all(a.fhat[9:16] == 0)
  for v in vector3d.rand(3, rng=rng):
    assert np.isclose(a.eval(-v), a.eval(v))


def test_even_isTheMeanWithTheAntipode():
  d = S2FunHarmonic(randomCoefficients(36))
  v = vector3d.rand(rng=rng)
  assert np.isclose(d.even().eval(v), (d.eval(v) + d.eval(-v)) / 2)


def test_S2FunHarmonic_fromACallableOrFromSamples():
  # from a callable and from samples
  cs = crystalFrame("6/mmm")
  g = S2FunHarmonic(randomCoefficients(49), cs)
  h = S2FunHarmonic(lambda v: g.eval(v), cs, bandwidth=6)
  assert h.isclose(g, 1e-6)
  q = quadratureS2Grid(6)
  assert S2FunHarmonic.quadrature(vector3d(q.nodes(), frame=cs), g.eval(q.nodes()), bandwidth=6, weights=q.weights).isclose(g, 1e-6)
  assert S2FunHarmonic.quadrature(q, g.eval(q.nodes()), cs, bandwidth=6).isclose(g, 1e-6)
  # a grid is a list of directions and brings its bandwidth, as in MATLAB
  assert S2FunHarmonic.quadrature(q, g.eval(q), cs).bandwidth == 6 and S2FunHarmonic.quadrature(q, g.eval(q), cs).isclose(g, 1e-6)
  assert "S2FunHarmonic" in repr(g)


def test_S2FunHarmonic_algebraAndMomentsAgreeWithQuadrature():
  # the algebra and the moments by quadrature
  f = S2FunHarmonic(S2DeLaValleePoussinKernel(halfwidth=10 * degree))
  f2 = S2FunHarmonic(randomCoefficients(25))
  q = quadratureS2Grid(6)
  ns, w = q.nodes(), q.weights
  assert np.allclose((f + f2).eval(ns), f.eval(ns) + f2.eval(ns))
  assert np.allclose((2 * f2 - 1).eval(ns), 2 * f2.eval(ns) - 1)
  assert abs(mean(f2) - np.sum(w * f2.eval(ns)) / (4 * np.pi)) < 1e-6 * abs(mean(f2))
  assert abs(norm(f2) ** 2 - np.sum(w * np.abs(f2.eval(ns)) ** 2) / (4 * np.pi)) < 1e-6 * norm(f2) ** 2
  qd = quadratureS2Grid(f.bandwidth + f2.bandwidth)
  assert abs(dot(f, f2) - np.sum(qd.weights * np.conj(f.eval(qd.nodes())) * f2.eval(qd.nodes())) / (4 * np.pi)) < 1e-6 * abs(dot(f, f2))
  assert np.allclose(f2.conj().eval(ns), np.conj(f2.eval(ns)))


def test_a_list_of_functions_is_one_container():
  from mtex import cat
  basis = S2FunHarmonic(np.eye(9))
  v = vector3d.rand(5, rng=np.random.default_rng(2))
  assert basis.shape == (9,) and basis.bandwidth == 2 and basis.eval(v).shape == (5, 9)
  # each function is the one its row selects
  assert np.allclose(basis[4].eval(v), S2FunHarmonic(np.eye(9)[4]).eval(v))
  B = basis.reshape(3, -1)
  assert B.shape == (3, 3) and B.T.shape == (3, 3) and np.allclose(B.T[0, 1].fhat, B[1, 0].fhat)
  # moments per function, sums and means along an axis are functions
  assert np.allclose(basis.norm(), 1 / np.sqrt(4 * np.pi)) and basis.mean().shape == (9,)
  assert np.allclose(B.sum(axis=1).eval(v), B.eval(v).sum(axis=-1))
  assert np.allclose(B.mean(axis=0).eval(v), B.eval(v).mean(axis=-2))
  # a callable with several components, and joining lists
  f = S2FunHarmonic(lambda w: np.stack([w.x, w.y, w.z], axis=-1), bandwidth=4)
  assert f.shape == (3,) and np.allclose(f.eval(v), v.data.reshape(-1, 3), atol=1e-10)
  assert cat(f, basis[:2]).shape == (5,)
  # a scalar times a function stays a function
  assert np.allclose((np.float64(2) * basis[0]).fhat, 2 * basis[0].fhat)


# the projection onto the symmetric functions is the mean of eps_s^l D_l(r_s) over every
# element, improper ones included, however the held projections compose it
def test_symmetrise_is_the_group_mean():
  from mtex.functions.harmonics import _WignerD
  rng = np.random.default_rng(3)
  L = 7
  for name in ("1", "-1", "2/m", "-4", "4/m", "3m", "-3m", "622", "-6m2", "-43m", "m-3m", "432"):
    cs = crystalFrame(name)
    fhat = rng.standard_normal((L + 1) ** 2) + 1j * rng.standard_normal((L + 1) ** 2)
    els = cs.sym.rot.flatten()
    D = _WignerD(els.rot, bandwidth=L)
    expected = fhat.copy()
    for l in range(L + 1):
      sign = np.where(els.isImproper & (l % 2 == 1), -1.0, 1.0)
      expected[l * l:(l + 1) ** 2] = fhat[l * l:(l + 1) ** 2] @ np.einsum("i,ikl->kl", sign, D[l]).T / els.size
    got = S2FunHarmonic(fhat, cs, symmetrise=False, _internal=True).symmetrise()._fhat
    assert np.max(np.abs(got - expected)) < 1e-12, name
