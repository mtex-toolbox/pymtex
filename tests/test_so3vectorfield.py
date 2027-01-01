# vector fields on SO(3) (docs/plans/functions.md F7: V0 to V6, check_SO3TangentVectors and the
# approximation part of check_SO3VectorFieldApprox)
import numpy as np
import pytest

from mtex import (Miller, SO3DeLaValleePoussinKernel, SO3FunBingham, SO3FunHandle, SO3FunHarmonic, SO3FunRBF, SO3TangentVector, SO3VectorFieldHandle,
                  SO3VectorFieldHarmonic, SO3VectorFieldRBF, antiderivative, bandwidthFor, component, cross, crystalFrame, curl,
                  deg2dim, degreeBlock, degree, div, dot, equispacedSO3Grid, grad, interpolate, inv, laplace, left, norm,
                  orientation, quadratureSO3Grid, right, rotate, rotation, specimenFrame, symmetrise, vector3d, xvector,
                  yvector, zvector)
from mtex.functions.so3vectorfield import differentiate
from test_funops import TURNS, turnBy

rng = np.random.default_rng(71)


# the L2 norm of a field, over its coefficients
def l2(v):
  return float(np.linalg.norm(v._fhat))


def randomField(L, CS, SS, real=True, gen=rng):
  c = gen.standard_normal(deg2dim(L + 1)) + 1j * gen.standard_normal(deg2dim(L + 1))
  return SO3FunHarmonic(c, CS, SS, real=real)


def relerr(a, b):
  return np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b)))


def relative(h, g):
  return l2(h - g) / l2(g)


# a random function of -3m and 222 of bandwidth 10 and its gradient on the two sides
@pytest.fixture(scope="module")
def gradientField():
  cs, ss = crystalFrame("-3m"), specimenFrame("222")
  f = randomField(10, cs, ss) + 5
  g1 = grad(f)
  return cs, ss, f, g1, right(g1)


# a random field of -3m and 222 of bandwidth 6, not a gradient
def randomVectorField(CS, SS, L=6):
  return SO3VectorFieldHarmonic(rng.standard_normal((deg2dim(L + 1), 3)) + 1j * rng.standard_normal((deg2dim(L + 1), 3)), CS, SS)


def test_differentiate_isTheAngularMomentumMatrixOnEitherSide():
  for L in (0, 1, 8):
    for side in ("left", "right"):
      fhat = rng.standard_normal(deg2dim(L + 1)) + 1j * rng.standard_normal(deg2dim(L + 1))
      before = fhat.copy()
      actual = differentiate(fhat, side)
      expected = np.empty_like(actual)
      for n in range(L + 1):
        m = np.arange(-n, n)
        c = np.sqrt(n * (n + 1) - m * (m + 1))
        Jp = np.zeros((2 * n + 1, 2 * n + 1), dtype=complex)
        Jp[np.arange(1, 2 * n + 1), np.arange(2 * n)] = c
        Jm = Jp.T.copy()
        J = ((Jp + Jm) / 2, (Jp - Jm) / 2j, np.diag(np.arange(-n, n + 1)).astype(complex))
        F = degreeBlock(fhat, n)
        for i in range(3):
          degreeBlock(expected[:, i], n)[...] = (-1j * J[i].T) @ F if side == "left" else F @ (-1j * J[i].T)
      assert np.allclose(actual, expected) and np.array_equal(fhat, before)
      if L == 0:
        assert np.all(actual == 0)


def test_grad_sidesCarryTheirComponentFramesAndBandwidth(gradientField):
  cs, ss, f, g1, g2 = gradientField
  assert g1.tangentSpace == "left" and g2.tangentSpace == "right" and g2.bandwidth == g1.bandwidth + 1
  assert g1.CS is cs and g1.SS is ss and g1.componentFrames() == (cs, ss.stripSym())
  assert g2.componentFrames() == (cs.stripSym(), ss)


def test_left_right_roundTripKeepsTheFieldAndAgreesPointwise(gradientField):
  # the round trip through the other side keeps the field, and the values agree pointwise
  cs, ss, f, g1, g2 = gradientField
  os = orientation(rotation.rand(6, rng=rng), cs, ss)
  h = left(g2)
  scale = np.max(np.abs(g1.eval(os).data))
  assert np.max(np.abs(g1.eval(os).data - h.eval(os).data)) < 1e-5 * scale
  assert np.max(np.abs(g2.eval(os).data - right(g1.eval(os)).data)) < 1e-5 * scale
  assert g1.isclose(h, 1e-5)


def test_SO3VectorFieldHarmonic_leftTurnsWithTheSpecimenGroupRightWithTheCrystalGroup(gradientField):
  # evaluation at symmetrically equivalent orientations: a left field turns with the
  # specimen group and is invariant under the crystal group, a right field the mirror
  cs, ss, f, g1, g2 = gradientField
  scale = np.max(np.abs(g1.eval(orientation(rotation.rand(6, rng=rng), cs, ss)).data))
  r = rotation.rand(rng=rng)
  S = ss.sym.properGroup().rotations().flatten()
  for i in range(S.size):
    assert np.linalg.norm((S[i].inv() * vector3d(g1.eval(S[i] * r).data)).data - g1.eval(r).data) < 1e-10 * scale
    assert np.linalg.norm(g2.eval(S[i] * r).data - g2.eval(r).data) < 1e-5 * scale
  R = cs.sym.properGroup().rotations().flatten()
  for i in range(R.size):
    assert np.linalg.norm(g1.eval(r * R[i]).data - g1.eval(r).data) < 1e-10 * scale
    assert np.linalg.norm((R[i] * vector3d(g2.eval(r * R[i]).data)).data - g2.eval(r).data) < 1e-5 * scale


def test_SO3TangentVector_carriesBothFramesWrittenInTheFrameOfItsSide(gradientField):
  # the tangent vectors carry both frames, and are written in the frame of their side
  cs, ss, f, g1, g2 = gradientField
  os = orientation(rotation.rand(6, rng=rng), cs, ss)
  t = g1.eval(os)
  assert isinstance(t, SO3TangentVector) and t.oriRef.CS is cs and t.oriRef.SS is ss
  assert t.frame is ss and right(t).frame is cs and g2.eval(os).frame is cs


def test_component_isAFunctionOnTheComponentFrames(gradientField):
  # a component is a function on the component frames
  cs, ss, f, g1, g2 = gradientField
  os = orientation(rotation.rand(6, rng=rng), cs, ss)
  t = g1.eval(os)
  c = component(g1, 2)
  assert c.CS is cs and c.SS is ss.stripSym()
  assert np.allclose(c.eval(rotation(os)), t.z)
  assert dot(g1, zvector).isclose(c)


def test_grad_meanIsZero(gradientField):
  _, _, _, g1, _ = gradientField
  assert np.linalg.norm(g1.mean().data) < 1e-12


def test_curl_ofAGradientVanishesOnBothSides(gradientField):
  # the curl of a gradient vanishes on both sides, exactly on the side it was taken on and
  # to the accuracy of the transform on the other
  _, _, _, g1, g2 = gradientField
  assert l2(curl(g1)) < 1e-10 * l2(g1)
  assert l2(curl(g2)) < 1e-5 * l2(g2)


def test_antiderivative_ofTheGradientIsTheFunctionUpToItsMean(gradientField):
  # the antiderivative of the gradient is the function up to its mean
  cs, ss, f, g1, g2 = gradientField
  for g, tol in ((g1, 1e-10), (g2, 1e-5)):
    F = antiderivative(g) + f.mean()
    assert norm(F - f) < tol * norm(f) and F.CS is cs and F.SS is ss
  assert isinstance(antiderivative(g1, orientation(rotation.rand(rng=rng), cs, ss)), float)


def test_div_isIndependentOfTheSideAndTheCentralDifference(gradientField):
  # the divergence does not depend on the side, and agrees with its central difference
  cs, ss, f, g1, g2 = gradientField
  d1, d2 = div(g1), div(g2)
  assert norm(d1 - d2) < 1e-5 * norm(d1)
  assert d1.CS is cs and d1.SS is ss and d1.isReal
  delta = 0.05 * degree
  for r in rotation.rand(3, rng=rng):
    fd = sum((g1.eval(rotation.byAxisAngle(e, delta / 2) * r).data[i] - g1.eval(rotation.byAxisAngle(e, -delta / 2) * r).data[i]) / delta for i, e in enumerate((xvector, yvector, zvector)))
    assert np.isclose(d1.eval(r), fd, rtol=1e-4) and np.isclose(div(g1, r), d1.eval(r))


def test_div_ofTheGradientIsTheLaplacian(gradientField):
  # the divergence of the gradient is the Laplacian
  _, _, f, g1, _ = gradientField
  d1 = div(g1)
  assert norm(d1 - laplace(f)) < 1e-10 * norm(d1)


def test_curl_ofANonGradientIsTheSameOnBothSidesAndHasNoAntiderivative(gradientField):
  # a field that is not a gradient: its curl on the two sides is the same tangent vector,
  # and it has no antiderivative
  cs, ss, _, _, _ = gradientField
  h = randomVectorField(cs, ss)
  c1, c2 = curl(h), curl(right(h))
  for r in rotation.rand(3, rng=rng):
    assert np.linalg.norm((r * vector3d(c2.eval(r).data)).data - c1.eval(r).data) < 1e-5 * l2(c1)
    assert np.linalg.norm(curl(h, r).data - c1.eval(r).data) < 1e-12
  with pytest.raises(ValueError):
    antiderivative(h)


def test_div_curl_areLinear(gradientField):
  # div and curl are linear
  cs, ss, _, g1, _ = gradientField
  h = randomVectorField(cs, ss)
  d1 = div(g1)
  assert norm(div(g1 + h) - d1 - div(h)) < 1e-10 * norm(d1)
  assert l2(curl(g1 + h) - curl(h)) < 1e-8 * l2(h)


def test_inv_ofAGradientIsTheRightGradientOfTheInverse(gradientField):
  # the push-forward under the inversion commutes with the gradient
  cs, ss, f, g1, _ = gradientField
  gi = inv(g1)
  assert gi.tangentSpace == "right" and gi.CS is ss and gi.SS is cs
  assert np.linalg.norm(gi.fhat - grad(inv(f), "right").fhat) < 1e-10 * l2(g1)


def test_rotate_commutesWithGrad():
  cs, ss = crystalFrame("-3m"), specimenFrame("1")
  f = randomField(8, cs, ss)
  q = rotation.byAxisAngle(vector3d(1, 2, 3).normalize(), 37 * degree)
  rots = rotation.rand(5, rng=rng)
  for R in ("left", "right"):
    fr = rotate(f, q, R)
    os = orientation(rots, fr.CS, fr.SS)
    for S in ("left", "right"):
      ref = left(grad(fr, S).eval(os))
      g = grad(f, S)
      for field in (g, SO3VectorFieldHandle(g), SO3VectorFieldHarmonic(SO3VectorFieldHandle(g), bandwidth=8)):
        gr = rotate(field, q, R)
        assert gr.CS is fr.CS and gr.SS is fr.SS
        assert np.max(np.abs(left(gr.eval(os)).data - ref.data)) < 1e-5 * np.max(np.abs(ref.data))


def test_rotate_byAnOrientationMovesTheFrame():
  # with an orientation the frame moves
  cs, ss = crystalFrame("-3m"), specimenFrame("1")
  f = randomField(8, cs, ss)
  q = rotation.byAxisAngle(vector3d(1, 2, 3).normalize(), 37 * degree)
  ss2 = specimenFrame("222")
  o = orientation(q, ss, ss2)
  with pytest.warns(UserWarning, match="specimen symmetry"):
    gr = rotate(grad(f), o)
  # the group of the new frame is none of the field
  assert gr.SS is ss2.stripSym() and gr.CS is cs
  with pytest.raises(ValueError):
    rotate(grad(f), orientation(q, ss2, ss))


# the frames of a function whose side turned is cs
def framesOf(cs, side):
  other = crystalFrame("1", mineral="other")
  return (other, cs) if side == "left" else (cs, other)


@pytest.mark.filterwarnings("ignore:Rotating a function")
@pytest.mark.parametrize("tangent", ["left", "right"])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("turn", TURNS)
@pytest.mark.parametrize("kind", ["RBF", "harmonic", "handle"])
def test_rotate_ofEveryFieldIsTheFieldOfTheMovedArgument(kind, turn, side, tangent):
  # with its vectors turned where the turn acts on their tangent space; the symmetry of the turned
  # side stays where the field has it, and where it does not the symmetric equivalents are not lost
  cs, q, r, turned = turnBy(turn, side)
  frames = framesOf(cs, side)
  if kind == "harmonic":
    v = SO3VectorFieldHarmonic(rng.standard_normal((deg2dim(6), 3)), *frames, tangent)
  else:
    v = SO3VectorFieldRBF(orientation(rotation.rand(3, rng=rng), *frames), rng.standard_normal((3, 3)), SO3DeLaValleePoussinKernel(halfwidth=20 * degree), tangent)
    v = SO3VectorFieldHandle(v) if kind == "handle" else v
  g, h = rotation.rand(20, rng=rng), rotate(v, r, side)
  assert type(h) is type(v) and h.tangentSpace == tangent
  assert (h.SS, h.CS) == (turned, frames[0]) if side == "left" else (h.CS, h.SS) == (turned, frames[1])
  ref = vector3d(v.eval(q.inv() * g if side == "left" else g * q.inv()).data)
  if side == tangent:
    ref = (q if side == "left" else q.inv()) * ref
  assert relerr(h.eval(g).data, ref.data) < 1e-9


@pytest.mark.filterwarnings("ignore:Rotating a function")
@pytest.mark.parametrize("tangent", ["left", "right"])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("turn", TURNS)
@pytest.mark.parametrize("kind", ["RBF", "harmonic", "Bingham"])
def test_rotate_commutesWithGradUnderSymmetry(kind, turn, side, tangent):
  # in the values and in the frames, by a rotation and by an orientation
  cs, _, r, _ = turnBy(turn, side)
  if kind == "RBF":
    f = SO3FunRBF(orientation(rotation.rand(3, rng=rng), *framesOf(cs, side)), SO3DeLaValleePoussinKernel(halfwidth=20 * degree))
  elif kind == "Bingham":
    # its gradient is a handle
    f = SO3FunBingham([20.0, 10, 5, 0], (rotation.rand(rng=rng) * rotation(np.eye(4))).data.T, *framesOf(cs, side))
  else:
    f = randomField(5, *framesOf(cs, side))
  g, turned, ref = rotation.rand(20, rng=rng), rotate(grad(f, side=tangent), r, side), grad(rotate(f, r, side), side=tangent)
  assert turned.CS is ref.CS and turned.SS is ref.SS and turned.tangentSpace == ref.tangentSpace
  assert relerr(turned.eval(g).data, ref.eval(g).data) < 1e-5


def test_rotate_byANormaliserKeepsTheGroup():
  # a rotation that normalises the group keeps it
  fz = randomField(6, crystalFrame("-3m"), specimenFrame("222"))
  gz = rotate(grad(fz), rotation.byAxisAngle(zvector, 90 * degree))
  assert gz.SS is specimenFrame("222")
  assert np.linalg.norm(symmetrise(gz).fhat - gz.fhat) < 1e-10 * l2(gz)


# the bandwidth of the quadrature rule for the gradient field and its nodes
def quadratureNodes(CS, SS, g):
  cA, cB = g.componentFrames()
  L = bandwidthFor(g.bandwidth, cA, cB)
  rule = quadratureSO3Grid(L, cA, cB)
  return L, rule, orientation(rotation(rule.nodes()), CS, SS)


def test_SO3VectorFieldHarmonic_fromSamplesOnTheQuadratureRule(gradientField):
  cs, ss, f, g, _ = gradientField
  L, rule, os = quadratureNodes(cs, ss, g)
  h = SO3VectorFieldHarmonic(g.eval(os), bandwidth=L, weights=rule.weights)
  assert relative(h, g) < 1e-5
  h = SO3VectorFieldHarmonic(os, g.eval(os).data, bandwidth=L, weights=rule.weights)
  assert relative(h, g) < 1e-5


def test_SO3VectorFieldHarmonic_fromACallableAHandleOrTheOtherSide(gradientField):
  # from a callable, from a handle, from the field on the other side
  cs, ss, f, g, _ = gradientField
  L, rule, os = quadratureNodes(cs, ss, g)
  assert relative(SO3VectorFieldHarmonic(lambda o: g.eval(o), cs, ss, bandwidth=L), g) < 1e-5
  hd = SO3VectorFieldHandle(g)
  assert isinstance(hd.eval(os[3]), SO3TangentVector) and np.linalg.norm(hd.eval(os[3]).data - g.eval(os[3]).data) < 1e-12
  assert relative(SO3VectorFieldHarmonic(hd, bandwidth=L), g) < 1e-5
  assert relative(SO3VectorFieldHarmonic(right(g), "left"), g) < 1e-4
  assert relative(left(right(hd)), g) < 1e-4


def test_SO3VectorFieldHarmonic_fromThreeComponentsOnTheComponentFrames(gradientField):
  # the constructor from three components on the component frames
  cs, ss, f, g, _ = gradientField
  fs = [component(g, i) for i in range(3)]
  assert relative(SO3VectorFieldHarmonic(fs, cs, ss), g) < 1e-12
  with pytest.raises(ValueError):
    SO3VectorFieldHarmonic(fs[:2], cs, ss)


def test_interpolate_throughTheValuesOnTheFullRuleReturnsTheField(gradientField):
  # interpolation through the values on the full rule returns the field
  cs, ss, f, g, _ = gradientField
  L, _, _ = quadratureNodes(cs, ss, g)
  full = quadratureSO3Grid(L)
  osf = orientation(full.nodes(), cs, ss)
  h = interpolate(g.eval(osf), bandwidth=L, lambda_=0, weights=full.weights)
  assert relative(h, g) < 1e-4


def test_SO3VectorFieldHarmonic_ofAHandleKeepsItsSideAndBandwidth():
  # a random handle field, its harmonic form evaluated back
  cs, ss = crystalFrame("-3m"), specimenFrame("222")
  fun = lambda o: np.stack([np.sin(o.axis().x * o.angle()), np.cos(o.axis().y * o.angle()), o.axis().z * o.angle()], axis=-1)
  w = SO3VectorFieldHandle(fun, cs, ss, "right", bandwidth=12)
  wh = SO3VectorFieldHarmonic(w)
  assert wh.tangentSpace == "right" and wh.bandwidth == 12


def test_grad_ofAHandleByDifferencesIsTheHarmonicGradient(gradientField):
  # the gradient of a handle function by differences agrees with the harmonic gradient
  cs, ss, f, _, _ = gradientField
  fh = SO3FunHandle(lambda o: f.eval(o), cs, ss, bandwidth=10)
  gh = grad(fh, "right")
  for o in orientation(rotation.rand(3, rng=rng), cs, ss):
    assert np.linalg.norm(gh.eval(o).data - grad(f, o, "right").data) < 1e-5 * np.linalg.norm(grad(f, o, "right").data)


def test_SO3VectorFieldHarmonic_quadratureCutsAPolynomialFieldToItsDegree():
  cs = crystalFrame("222")
  F = SO3VectorFieldHarmonic.quadrature(lambda o: SO3TangentVector(vector3d(np.ones((o.size, 3))), o), cs)
  assert F.bandwidth <= 1 and np.allclose(F.eval(orientation.rand(3, cs, rng=rng)).data, 1, atol=1e-8)


# a gradient field of 432 and a random field, and orientations to evaluate them at, drawn from
# their own generator: the direction's tolerance holds for this draw, whatever ran before
@pytest.fixture(scope="module")
def twoFields():
  gen = np.random.default_rng(71)
  cs, ss = crystalFrame("432"), specimenFrame("1")
  f = randomField(6, cs, ss, gen=gen) + 3
  g = grad(f)
  h = SO3VectorFieldHarmonic(gen.standard_normal((deg2dim(5), 3)) + 1j * gen.standard_normal((deg2dim(5), 3)), cs, ss)
  os = orientation(rotation.rand(4, rng=gen), cs, ss)
  return cs, ss, f, g, h, os


def test_dot_isPointwiseOnEitherSide(twoFields):
  cs, ss, f, g, h, os = twoFields
  d = dot(g, h)
  assert d.CS is cs and d.SS is ss and d.bandwidth == g.bandwidth + h.bandwidth
  assert np.allclose(d.eval(os), np.sum(g.eval(os).data * h.eval(os).data, axis=-1), rtol=1e-5)
  assert np.allclose(dot(g, right(h)).eval(os), d.eval(os), rtol=1e-5)


def test_cross_isPointwise(twoFields):
  cs, ss, f, g, h, os = twoFields
  c = cross(g, h)
  assert c.tangentSpace == "left"
  assert np.allclose(c.eval(os).data, np.cross(g.eval(os).data, h.eval(os).data), rtol=1e-5)


def test_SO3VectorFieldHarmonic_timesAFunctionIsPointwise(twoFields):
  cs, ss, f, g, h, os = twoFields
  p = f * g
  assert np.allclose(p.eval(os).data, f.eval(os)[:, None] * g.eval(os).data, rtol=1e-5)


def test_abs_normalize_approximateThePointwiseLengthAndDirection(twoFields):
  # the pointwise norm and the normalised field are not bandlimited: approximations
  cs, ss, f, g, h, os = twoFields
  n = abs(g)
  assert np.allclose(n.eval(os), np.linalg.norm(g.eval(os).data, axis=-1), rtol=5e-2)
  u = g.normalize()
  assert np.allclose(np.linalg.norm(u.eval(os).data, axis=-1), 1, rtol=1e-1)
  # the direction is singular where the gradient vanishes: compare where it is not small
  G = g.eval(os).data
  big = np.linalg.norm(G, axis=-1) > 0.5 * np.mean(np.linalg.norm(G, axis=-1))
  assert np.allclose(u.eval(os).data[big], (G / np.linalg.norm(G, axis=-1, keepdims=True))[big], rtol=1e-1, atol=1e-2)


def test_SO3VectorFieldHarmonic_linearCombinationsAndDivision(twoFields):
  cs, ss, f, g, h, os = twoFields
  assert np.allclose((2 * g - g + h).eval(os[0]).data, (g + h).eval(os[0]).data)
  assert np.isclose(l2(g / 2), l2(g) / 2)


# the radial basis field through the gradient of a random -3m, 222 function at the centres of a 15 degree grid
@pytest.fixture(scope="module")
def rbfField():
  cs, ss = crystalFrame("-3m"), specimenFrame("222")
  f = randomField(6, cs, ss) + 5
  g = grad(f)
  psi = SO3DeLaValleePoussinKernel(halfwidth=15 * degree)
  centres = orientation(rotation(equispacedSO3Grid(cs, ss, resolution=15 * degree)), cs, ss)
  t = g.eval(centres)
  v = SO3VectorFieldRBF(t, kernel=psi)
  os = orientation(rotation.rand(20, rng=rng), cs, ss)
  return cs, ss, g, psi, centres, t, v, os


def test_SO3VectorFieldRBF_isExactAtItsCentres(rbfField):
  # the field through the values at the centres, exact there
  cs, ss, g, psi, centres, t, v, os = rbfField
  assert v.tangentSpace == "left" and v.CS is cs and v.SS is ss
  assert np.max(np.abs(v.eval(centres).data - t.data)) < 1e-5 * np.max(np.abs(t.data))


def test_SO3VectorFieldRBF_approximatesTheFieldBetweenItsCentres(rbfField):
  # the approximation of the field between the centres
  cs, ss, g, psi, centres, t, v, os = rbfField
  assert relerr(v.eval(os).data, g.eval(os).data) < 0.1
  va = SO3VectorFieldRBF(g, resolution=15 * degree, kernel=psi)
  assert np.max(np.abs(va.eval(os).data - v.eval(os).data)) < 1e-8


def test_SO3VectorFieldRBF_isEquivariantOnTheLeftAndInvariantOnTheRight(rbfField):
  # exactly equivariant on the left and invariant on the right
  cs, ss, g, psi, centres, t, v, os = rbfField
  r = rotation.rand(rng=rng)
  S = ss.sym.properGroup().rotations().flatten()
  for i in range(S.size):
    assert np.linalg.norm((S[i].inv() * vector3d(v.eval(S[i] * r).data)).data - v.eval(r).data) < 1e-10
  R = cs.sym.properGroup().rotations().flatten()
  for i in range(R.size):
    assert np.linalg.norm(v.eval(r * R[i]).data - v.eval(r).data) < 1e-10


def test_SO3VectorFieldHarmonic_ofAnRBFFieldReproducesTheKernelSumOnEitherSide(rbfField):
  # the harmonic form reproduces the kernel sum away from the truncation, on either side
  cs, ss, g, psi, centres, t, v, os = rbfField
  vh = SO3VectorFieldHarmonic(v, bandwidth=2 * psi.bandwidth)
  scale = np.max(np.abs(v.eval(os).data))
  assert np.max(np.abs(vh.eval(os).data - v.eval(os).data)) < 1e-4 * scale
  vr = SO3VectorFieldHarmonic(v, "right", bandwidth=2 * psi.bandwidth)
  assert np.max(np.abs(left(vr.eval(os)).data - v.eval(os).data)) < 1e-4 * scale


def test_SO3VectorFieldRBF_rotatesAndScales(rbfField):
  # rotation and scaling
  cs, ss, g, psi, centres, t, v, os = rbfField
  r = rotation.rand(rng=rng)
  q = rotation.byAxisAngle(zvector, 90 * degree)
  vq = rotate(v, q)
  assert vq.SS is ss
  assert np.linalg.norm(vq.eval(q * r).data - (q * vector3d(v.eval(r).data)).data) < 1e-10
  assert np.linalg.norm((2 * v).eval(r).data - 2 * v.eval(r).data) < 1e-12


# a gradient field of 432 and orientations to evaluate it at
def gradientOf432():
  cs, ss = crystalFrame("432"), specimenFrame("1")
  return cs, grad(randomField(6, cs, ss) + 5), orientation(rotation.rand(20, rng=rng), cs, ss)


def test_norm_isTheLengthOfTheVectors():
  # MATLAB's norm is the length of the vectors
  cs, g, o = gradientOf432()
  lengths = np.linalg.norm(g.eval(o).data, axis=-1)
  # the length has a kink where the field vanishes, so the typical error is compared
  assert np.median(np.abs(np.real(norm(g).eval(o)) - lengths)) < 1e-2 * np.max(lengths)


def test_dot_withACrystalDirectionTakesTheRightComponents():
  # a crystal direction meets a left field through its right components
  cs, g, o = gradientOf432()
  h = Miller(1, 0, 0, cs)
  assert np.allclose(np.real(dot(g, h).eval(o)), np.real(dot(right(g), h).eval(o)))
  assert np.allclose(np.real(dot(g, h).eval(o)), right(g.eval(o)).data @ np.array([1.0, 0, 0]), atol=1e-6)


@pytest.mark.parametrize("op", [np.multiply, lambda a, f: a * f + a, lambda a, f, s: s * a * f * f])
def test_mapField_broadcastsAFunctionAgainstAField(op):
  # a function's values broadcast against the tangent vectors, as the arrays op is written for
  from mtex import mapField
  from mtex.functions.so3vectorfield import _tangentValues
  cs, ss = crystalFrame("-3m"), specimenFrame("222")
  v, F = randomVectorField(cs, ss, L=3), randomField(3, cs, ss) + 2
  args = (F, 2.0)[:op.__code__.co_argcount - 1] if not isinstance(op, np.ufunc) else (F,)
  u = mapField(op, v, *args, bandwidth=12)
  o = orientation.rand(20, cs, ss, rng=rng)
  vals = [np.real(a.eval(o)).reshape(-1, 1) if not isinstance(a, float) else a for a in args]
  expected = op(_tangentValues(v.eval(o), v.tangentSpace), *vals)
  assert relerr(_tangentValues(u.eval(o), v.tangentSpace), expected) < 1e-8


def test_mapField_aFunctionResultIsOneValuePerNode():
  # an op of a field and a function whose result has one value per node gives a function
  from mtex import mapField
  cs, ss = crystalFrame("-3m"), specimenFrame("222")
  v, F = randomVectorField(cs, ss, L=3), randomField(3, cs, ss) + 2
  f = mapField(lambda a, g: np.sum(a * a, axis=-1, keepdims=True) * g, v, F, bandwidth=12, invariant=True)
  o = orientation.rand(20, cs, ss, rng=rng)
  expected = np.real(dot(v.eval(o), v.eval(o))).ravel() * np.real(F.eval(o)).ravel()
  assert isinstance(f, SO3FunHarmonic) and relerr(np.real(f.eval(o)).ravel(), expected) < 1e-8
