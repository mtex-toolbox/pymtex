# vector fields on the sphere (docs/plans/functions.md F7: V7, V8)
import numpy as np
import pytest

from mtex import (Miller, S2FunHarmonic, S2VectorFieldHandle, S2VectorFieldHarmonic, crystalFrame, cross, degree, dot, grad,
                  interpolate, laplace, mean, norm, orientation, quadratureS2Grid, rhoVector, rotate, rotation, specimenFrame,
                  symmetrise, thetaVector, vector3d, xvector, yvector, zvector)
from test_funops import TURNS, turnBy

rng = np.random.default_rng(77)


def randomS2(n, frame=None):
  return S2FunHarmonic(rng.standard_normal(n) + 1j * rng.standard_normal(n), frame, real=True)


# the largest length of the gradient of s at vs, the scale of the tolerances
def gradScale(s, vs):
  return np.max(np.linalg.norm(grad(s, vs).data, axis=-1))


def test_grad_isTangentialAndTheCentralDifference():
  s = randomS2(49)
  d = 1e-5
  for v in vector3d.rand(3, rng=rng):
    g = grad(s, v)
    assert abs(g.dot(v)) < 1e-10
    t = v.cross(xvector).normalize()
    fd = (s.eval((v + d * t).normalize()) - s.eval((v - d * t).normalize())) / (2 * d)
    assert abs(g.dot(t) - fd) < 1e-6 * (1 + abs(fd))


def test_grad_fieldHasBandwidthOneMoreAndEvaluatesAsThePointwiseGradient():
  s = randomS2(49)
  G = grad(s)
  assert isinstance(G, S2VectorFieldHarmonic) and G.bandwidth == s.bandwidth + 1
  vs = vector3d.rand(8, rng=rng)
  scale = gradScale(s, vs)
  assert np.max(np.abs(G.eval(vs).data - grad(s, vs).data)) < 1e-5 * scale
  assert np.max(np.abs(G.eval(vs).data - np.stack([G.eval(vs[i]).data for i in range(8)]))) < 1e-12


def test_grad_meanIsTwiceTheFirstMomentAndGreensIdentityHolds():
  # the mean of a surface gradient is twice the first moment of the function, and Green's
  # identity int |grad s|^2 = -int s Laplace s holds
  s = randomS2(49)
  G = grad(s)
  moment = np.array([mean(S2FunHarmonic(lambda v: s.eval(v) * v.data[..., i], bandwidth=s.bandwidth + 1)) for i in range(3)])
  assert np.allclose(G.mean().data, 2 * moment, atol=1e-5)
  assert np.isclose(mean(dot(G, G)), -dot(s, laplace(s)), rtol=1e-5)


def test_grad_ofASymmetricFunctionIsEquivariant():
  # a symmetric function has an equivariant gradient, including the improper elements
  cs = crystalFrame("-3m")
  sc = randomS2(49, cs)
  Gc = grad(sc)
  assert Gc.frame is cs
  vs = vector3d.rand(2, rng=rng)
  scale = gradScale(sc, vs)
  E = cs.sym.rot.flatten()
  for i in range(E.size):
    M = E[i].matrix()
    for j in range(2):
      v = vs[j].data
      assert np.linalg.norm(Gc.eval(vector3d(M @ v)).data - M @ Gc.eval(vector3d(v)).data) < 1e-5 * scale
  assert np.linalg.norm(symmetrise(Gc).fhat - Gc.fhat) < 1e-5 * np.linalg.norm(Gc.fhat)


def test_rotate_commutesWithGrad():
  s = randomS2(49)
  G = grad(s)
  vs = vector3d.rand(8, rng=rng)
  scale = gradScale(s, vs)
  q = rotation.byAxisAngle(vector3d(1, 2, 3).normalize(), 37 * degree)
  Gr = rotate(G, q)
  ref = grad(rotate(s, q))
  assert np.max(np.abs(Gr.eval(vs).data - ref.eval(vs).data)) < 1e-5 * scale
  assert np.max(np.abs(Gr.eval(vs).data - (q * vector3d(G.eval(q.inv() * vs).data)).data)) < 1e-12


def test_rotate_ofAFramedFieldTakesAnOrientationFromItsFrame():
  cs = crystalFrame("-3m")
  Gc = grad(randomS2(49, cs))
  q = rotation.byAxisAngle(vector3d(1, 2, 3).normalize(), 37 * degree)
  with pytest.raises(ValueError):
    rotate(Gc, orientation(q, specimenFrame("1"), specimenFrame("1")))
  # into the new frame, whose group is none of the field
  with pytest.warns(UserWarning, match="specimen symmetry"):
    Go = rotate(Gc, orientation(q, cs, specimenFrame("222")))
  assert Go.frame is specimenFrame("222").stripSym()


@pytest.mark.filterwarnings("ignore:Rotating a function")
@pytest.mark.parametrize("turn", TURNS)
@pytest.mark.parametrize("kind", ["harmonic", "handle"])
def test_rotate_ofASymmetricGradientIsTheGradientOfTheRotatedFunction(kind, turn):
  # in the values and in the frame, by a rotation and by an orientation, and the values those of the
  # field at the moved argument, turned
  cs, q, r, turned = turnBy(turn)
  s = randomS2(36, cs)
  G = grad(s) if kind == "harmonic" else S2VectorFieldHandle(grad(s))
  vs, h, ref = vector3d.rand(20, rng=rng), rotate(G, r), grad(rotate(s, r))
  scale = gradScale(s, vs)
  assert type(h) is type(G) and h.frame is turned and ref.frame is turned
  assert np.max(np.abs(h.eval(vs).data - ref.eval(vs).data)) < 1e-9 * scale
  assert np.max(np.abs(h.eval(vs).data - (q * vector3d(G.eval(q.inv() * vs).data)).data)) < 1e-9 * scale


@pytest.mark.parametrize("kind", [S2VectorFieldHarmonic, S2VectorFieldHandle])
def test_rotate_ofAFieldRefusesAnInversion(kind):
  with pytest.raises(ValueError, match="proper rotation"):
    rotate(kind(grad(randomS2(16))), crystalFrame("-1").sym.rot.flatten()[1])


def test_S2VectorFieldHarmonic_fromACallableSamplesOrComponents():
  # the field from a callable and from samples on the rule
  G = grad(randomS2(36))
  L = G.bandwidth
  assert S2VectorFieldHarmonic(lambda v: G.eval(v), bandwidth=L).isclose(G, 1e-5)
  g = quadratureS2Grid(L)
  assert S2VectorFieldHarmonic(g.nodes(), G.eval(g.nodes()), bandwidth=L, weights=g.weights).isclose(G, 1e-5)
  assert interpolate(g.nodes(), G.eval(g.nodes()), bandwidth=L, weights=g.weights).isclose(G, 1e-4)
  assert S2VectorFieldHarmonic([G.component(i) for i in range(3)]).isclose(G, 1e-12)


def test_S2VectorFieldHarmonic_algebraIsPointwise():
  # the pointwise algebra
  s = randomS2(36)
  G = grad(s)
  H = S2VectorFieldHarmonic(rng.standard_normal((25, 3)) + 1j * rng.standard_normal((25, 3)))
  vs = vector3d.rand(6, rng=rng)
  d = dot(G, H)
  assert np.allclose(d.eval(vs), np.sum(G.eval(vs).data * H.eval(vs).data, axis=-1), rtol=1e-5)
  assert np.allclose(cross(G, H).eval(vs).data, np.cross(G.eval(vs).data, H.eval(vs).data), rtol=1e-5)
  assert np.allclose((s * H).eval(vs).data, s.eval(vs)[:, None] * H.eval(vs).data, rtol=1e-5)
  assert np.allclose(abs(H).eval(vs), np.linalg.norm(H.eval(vs).data, axis=-1), rtol=1e-1)
  assert np.allclose(np.linalg.norm(H.normalize().eval(vs).data, axis=-1), 1, rtol=1e-1)
  assert np.allclose(dot(H, yvector).eval(vs), H.eval(vs).y)
  assert np.allclose(cross(H, yvector).eval(vs).data, np.cross(H.eval(vs).data, yvector.data))
  assert np.allclose(H.mean().data, np.real(H.fhat[0]) / np.sqrt(4 * np.pi))
  assert np.allclose((H + xvector).eval(vs[0]).data, H.eval(vs[0]).data + xvector.data)
  assert np.allclose(H.antipode().eval(vs[0]).data, H.eval(-vs[0]).data)


def test_S2VectorFieldHandle_wrapsAndConvertsToHarmonic():
  # a handle, wrapped and converted
  H = S2VectorFieldHarmonic(rng.standard_normal((25, 3)) + 1j * rng.standard_normal((25, 3)))
  vs = vector3d.rand(6, rng=rng)
  hd = S2VectorFieldHandle(lambda v: v.cross(zvector), bandwidth=4)
  assert np.allclose(hd.eval(vs).data, np.cross(vs.data, zvector.data))
  hh = S2VectorFieldHarmonic(hd)
  assert hh.bandwidth == 4 and np.max(np.abs(hh.eval(vs).data - hd.eval(vs).data)) < 1e-5
  q = rotation.byAxisAngle(xvector, 20 * degree)
  assert np.max(np.abs(rotate(hd, q).eval(vs).data - rotate(hh, q).eval(vs).data)) < 1e-5
  assert np.max(np.abs(S2VectorFieldHandle(H).eval(vs).data - H.eval(vs).data)) < 1e-12


def test_thetaVector_rhoVector_areAnOrthonormalTangentialBasis():
  # the polar basis is orthonormal and tangential
  vs = vector3d.rand(6, rng=rng)
  for i in range(6):
    v = vs[i]
    et, er = thetaVector(v), rhoVector(v)
    assert abs(et.dot(v)) < 1e-12 and abs(er.dot(v)) < 1e-12 and abs(et.dot(er)) < 1e-12
    assert np.isclose(norm(et.norm()), 1) and np.isclose(norm(er.norm()), 1)
    assert np.allclose(et.cross(er).data, v.data)


def test_S2VectorFieldHarmonic_framedEvaluatesDirectionsOfItsFrameOnly():
  # a framed field evaluates framed directions of its frame only
  cs = crystalFrame("m-3m")
  Hc = S2VectorFieldHarmonic(rng.standard_normal((25, 3)) + 1j * rng.standard_normal((25, 3)), cs)
  assert isinstance(Hc.eval(Miller(1, 1, 0, cs)), vector3d)
  with pytest.raises(ValueError):
    Hc.eval(vector3d(xvector, frame=specimenFrame("1")))
  M = cs.sym.rot.flatten()[2].matrix()
  assert np.linalg.norm(Hc.eval(vector3d(M @ xvector.data)).data - M @ Hc.eval(xvector).data) < 1e-10


def test_the_normal_field():
  # MATLAB's S2VectorFieldHarmonic.normal: v at v, exact at bandwidth two
  f = S2VectorFieldHarmonic.normal()
  v = vector3d.rand(20)
  assert f.bandwidth == 2 and np.allclose(f.eval(v).data, v.normalize().data, atol=1e-10)


@pytest.mark.parametrize("v", [xvector, yvector, zvector, vector3d(1, -2, 0.5)])
def test_angle_withAVectorIsTheAngleWithTheConstantField(v):
  H = S2VectorFieldHarmonic(rng.standard_normal((25, 3)) + 1j * rng.standard_normal((25, 3)))
  vs = vector3d.rand(6, rng=rng)
  assert np.allclose(H.angle(v).eval(vs), H.angle(0 * H + v).eval(vs), atol=1e-10)


@pytest.mark.parametrize("op", [np.multiply, lambda a, f: a * f + a, lambda a, f: np.sum(a * a, axis=-1, keepdims=True) * f])
def test_mapField_broadcastsAFunctionAgainstAField(op):
  # a function's values broadcast against the vectors, a field where op gives three columns,
  # a function where it gives one value per node
  from mtex.functions.s2vectorfield import mapField, _values
  from mtex.functions.transforms import NUFFT_EPS
  w = vector3d.rand(20, rng=np.random.default_rng(5))
  v = S2VectorFieldHarmonic(lambda x: vector3d(x.y, -x.x, 0 * x.z), bandwidth=4)
  F = S2FunHarmonic(lambda x: 1 + x.z ** 2, bandwidth=4)
  u = mapField(op, v, F, bandwidth=16)
  expected = op(_values(v.eval(w)), np.real(F.eval(w)).reshape(-1, 1))
  got = _values(u.eval(w)) if expected.shape[-1] == 3 else np.real(u.eval(w)).reshape(-1, 1)
  assert np.max(np.abs(got - expected)) < 10 * NUFFT_EPS
