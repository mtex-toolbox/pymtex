# rotation, convolution, gradient, Laplacian, Radon transforms and the pointwise operations
# of the harmonic functions (docs/plans/functions.md F3f to F3j)
import numpy as np
import pytest
from numpy import pi

from mtex import (conv, crystalFrame, transformODF, unimodalODF, degree, deg2dim, degreeBlock, dot, grad, invRadon, laplace, Miller, norm, orientation, quadratureS2Grid, quadratureSO3Grid, radon, rotate, rotation, S1FejerKernel, S1FunHarmonic, S2DeLaValleePoussinKernel, S2FunHarmonic, SO3DeLaValleePoussinKernel, SO3FunBingham, SO3FunCBF, SO3FunHarmonic, SO3FunMLS, SO3FunRBF, SO3TangentVector, S2FunBingham, S2FunHandle, S2FunMLS, specimenFrame, vector3d, xvector, yvector, zvector, calcDensity, uniformODF, SO3FunHandle)

rng = np.random.default_rng(36)


def randomCoefficients(n):
  return rng.standard_normal(n) + 1j * rng.standard_normal(n)


def relclose(a, b, rtol=1e-6):
  return np.allclose(a, b, rtol=rtol, atol=rtol * np.max(np.abs(b)))


# a random real function of degree 7 under -3m and 222
def trigonalFunction():
  cs, ss = crystalFrame("-3m"), specimenFrame("222")
  return cs, ss, SO3FunHarmonic(randomCoefficients(deg2dim(7)), cs, ss, real=True)


def test_rotate_isTheFunctionOfTheMovedArgumentAndStripsTheMovedSide():
  # check_SO3FunRotate: the rotated function is the function of the moved argument
  cs, ss, f = trigonalFunction()
  r = rotation.rand(rng=rng)
  rs = rotation.rand(8, rng=rng)
  fl = rotate(f, r)
  assert relclose(fl.eval(rs), f.eval(r.inv() * rs))
  assert fl.SS is ss.stripSym() and fl.CS is cs
  fr = rotate(f, r, "right")
  assert relclose(fr.eval(rs), f.eval(rs * r.inv()))
  assert fr.CS is cs.stripSym() and fr.SS is ss


def test_rotate_byAGroupElementKeepsTheFrameAndTheFunction():
  # an element of the group keeps the frame and the function
  cs, ss, f = trigonalFunction()
  e = ss.sym.rotations().flatten()[1]
  assert rotate(f, e).isclose(f) and rotate(f, e).SS is ss


def test_rotate_byAnOrientationMovesTheFrameOfTheRotatedSide():
  # an orientation moves the frame of the rotated side
  cs, ss, f = trigonalFunction()
  r = rotation.rand(rng=rng)
  rs = rotation.rand(8, rng=rng)
  ss2 = specimenFrame("mmm")
  o = orientation(r, ss, ss2)
  assert rotate(f, o).SS is ss2.stripSym()
  assert relclose(rotate(f, o).eval(rs), rotate(f, r).eval(rs))
  with pytest.raises(ValueError):
    rotate(f, orientation(r, ss2, ss))


# one function of every representation, its centres of no special symmetry
def everyKind(cs, ss):
  rbf = SO3FunRBF(orientation(rotation.rand(3, rng=rng), cs, ss), SO3DeLaValleePoussinKernel(halfwidth=20 * degree), [0.2, 0.3, 0.5], 0.1)
  cbf = SO3FunCBF(vector3d(np.array([[1.0, 2, 3], [0, 0, 1]]), frame=cs), vector3d.rand(2, rng=rng), [0.3, 0.7], S2DeLaValleePoussinKernel(halfwidth=20 * degree), ss)
  nodes = orientation(rotation.rand(300, rng=rng), cs, ss)
  return {"RBF": rbf, "CBF": cbf, "Bingham": SO3FunBingham([20.0, 10, 5, 0], (rotation.rand(rng=rng) * rotation(np.eye(4))).data.T, cs, ss),
          "MLS": SO3FunMLS(nodes, rbf.eval(nodes), degree=2, regularise=False, useSmoothDelta=False),
          "harmonic": SO3FunHarmonic(rbf), "composition": rbf + cbf + SO3FunHarmonic(cbf)}


KINDS = ["RBF", "CBF", "Bingham", "MLS", "harmonic", "composition"]
# the groups of the side turned and of the frame an orientation leads to, None for a rotation, the
# turn, and the group the result has
TURNS = {"plain": ("432", None, "general", "1"), "element": ("432", None, "fourfold", "432"), "normaliser": ("222", None, "fourfold", "222"),
         "Nishiyama-Wassermann": ("432", "432", "NW", "1"), "frame change": ("432", "432", "fourfold", "432"),
         "to a subgroup": ("432", "4", "fourfold", "4"), "to a larger group": ("222", "432", "fourfold", "1"),
         "without the inversion": ("m-3m", "432", "fourfold", "432")}


# the frame of the side turned, the rotation, what the function is turned by, the rotation or the
# orientation into the new frame, and the frame of the result; on the sphere the turn from the left
def turnBy(turn, side="left"):
  old, new, name, left = TURNS[turn]
  cs = crystalFrame(old, mineral="parent")
  q = {"general": rotation.byAxisAngle(vector3d(1, 2, 3), 40 * degree), "fourfold": rotation.byAxisAngle(zvector, 90 * degree),
       "NW": rotation(orientation.NishiyamaWassermann(crystalFrame("m-3m", mineral="g"), crystalFrame("m-3m", mineral="a")))}[name]
  target = cs if new is None else crystalFrame(new, mineral="child")
  r = q if new is None else orientation(q, cs, target) if side == "left" else orientation(q, target, cs)
  return cs, q, r, target if left != "1" else target.stripSym()


@pytest.mark.filterwarnings("ignore:Rotating a function")
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("turn", TURNS)
@pytest.mark.parametrize("kind", KINDS)
def test_rotate_ofEveryKindIsTheFunctionOfTheMovedArgument(kind, turn, side):
  # the symmetry of the turned side stays where the rotated function has it, and where it does not
  # the symmetric equivalents are not lost
  (cs, q, r, turned), other = turnBy(turn, side), crystalFrame("1", mineral="other")
  f = everyKind(*((other, cs) if side == "left" else (cs, other)))[kind]
  g = rotation.rand(20, rng=rng)
  h = rotate(f, r, side)
  frame, rest = (h.SS, h.CS) if side == "left" else (h.CS, h.SS)
  assert frame is turned and rest is other
  assert relclose(h.eval(g), f.eval(q.inv() * g if side == "left" else g * q.inv()))


@pytest.mark.filterwarnings("ignore:Rotating a function")
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("kind", ["RBF", "Bingham", "MLS", "harmonic"])
def test_rotate_keepsExchangeSymmetryForAnElementOfTheGroupOnly(kind, side):
  # f(g r^-1) of an antipodal f is antipodal where it is f itself
  cs = crystalFrame("222")
  rbf = SO3FunRBF(orientation(rotation.rand(3, rng=rng), cs, cs, antipodal=True), SO3DeLaValleePoussinKernel(halfwidth=20 * degree))
  if kind == "RBF":
    f = rbf
  elif kind == "Bingham":
    f = SO3FunBingham([20.0, 10, 5, 0], (rotation.rand(rng=rng) * rotation(np.eye(4))).data.T, cs, cs, antipodal=True)
  elif kind == "harmonic":
    f = SO3FunHarmonic(rbf)
  else:
    o = orientation(rotation.rand(300, rng=rng), cs, cs, antipodal=True)
    f = SO3FunMLS(o, rbf.eval(o), degree=2, regularise=False, useSmoothDelta=False)
  g = rotation.rand(20, rng=rng)
  for q, kept in ((rotation.byAxisAngle(vector3d(1, 2, 3), 40 * degree), False), (rotation.byAxisAngle(zvector, 90 * degree), False),
                  (rotation.byAxisAngle(zvector, 180 * degree), True)):
    h = rotate(f, q, side)
    assert h.antipodal == kept
    assert relclose(h.eval(g), f.eval(q.inv() * g if side == "left" else g * q.inv()))


def test_rotate_onTheSphere():
  cs = crystalFrame("-3m")
  r = rotation.rand(rng=rng)
  s = S2FunHarmonic(randomCoefficients(36), real=True)
  vs = vector3d.rand(8, rng=rng)
  assert relclose(rotate(s, r).eval(vs), s.eval(r.inv() * vs))
  s2 = S2FunHarmonic(randomCoefficients(36), cs, real=True)
  e = cs.sym.rotations().flatten()[1]
  assert rotate(s2, e).isclose(s2) and rotate(s2, e).frame is cs
  assert rotate(s2, r).frame is cs.stripSym()


@pytest.mark.filterwarnings("ignore:Rotating a function")
@pytest.mark.parametrize("turn", TURNS)
@pytest.mark.parametrize("kind", ["harmonic", "handle", "MLS", "Bingham"])
def test_rotate_ofEveryKindOnTheSphereIsTheFunctionOfTheMovedArgument(kind, turn):
  # the symmetry of the frame stays where the rotated function has it, and where it does not the
  # symmetric equivalents are not lost
  cs, q, r, turned = turnBy(turn)
  f = S2FunHarmonic(randomCoefficients(36), cs, real=True)
  if kind == "handle":
    f = S2FunHandle(f, bandwidth=5)
  elif kind == "MLS":
    nodes = vector3d(vector3d.rand(300, rng=rng).data, frame=cs)
    f = S2FunMLS(nodes, f.eval(nodes), degree=2, regularise=False, useSmoothDelta=False)
  elif kind == "Bingham":
    f = S2FunBingham([-20.0, -7, 0], rotation.rand(rng=rng).matrix().reshape(3, 3), cs)
  vs, h = vector3d.rand(20, rng=rng), rotate(f, r)
  assert h.frame is turned
  assert relclose(h.eval(vs), f.eval(q.inv() * vs))


def test_rotate_ofAFunctionWithoutAFrameClaimsNoSymmetry():
  # an orientation takes it into its specimen frame, whose group nothing says it has
  s, ss = S2FunHarmonic(randomCoefficients(36), real=True), specimenFrame("222")
  with pytest.warns(UserWarning, match="specimen symmetry"):
    assert rotate(s, orientation(rotation.rand(rng=rng), crystalFrame("1"), ss)).frame is ss.stripSym()


# a random function under 4/mmm and 222, and the quadrature of degree 8 to check integrals over SO(3)
def tetragonalFunction():
  csA, ss = crystalFrame("4/mmm"), specimenFrame("222")
  f = SO3FunHarmonic(randomCoefficients(deg2dim(5)), csA, ss, real=True)
  return csA, ss, f, quadratureSO3Grid(8)


def test_conv_ofTwoSO3FunctionsIsTheirIntegral():
  # SO(3) x SO(3): (f * g)(R) = int f(R S^-1) g(S) dS, checked by quadrature
  csA, ss, f, q = tetragonalFunction()
  csB = crystalFrame("m-3m")
  g = SO3FunHarmonic(randomCoefficients(deg2dim(5)), csB, csA, real=True)
  h = conv(f, g)
  assert h.CS is csB and h.SS is ss
  S, w = q.nodes(), q.weights
  for R in rotation.rand(3, rng=rng):
    assert np.isclose(h.eval(R), np.sum(w * f.eval(R * S.inv()) * g.eval(S)), rtol=1e-5)
  with pytest.raises(ValueError):
    conv(g, f)


def test_conv_withAKernelIsItsCoefficientsOver2nPlus1():
  # a kernel convolves as its coefficients over 2n+1
  csA, ss, f, q = tetragonalFunction()
  psi = SO3DeLaValleePoussinKernel(20)
  k = SO3FunHarmonic(psi, csA, csA, symmetrise=False)
  assert conv(f, psi).isclose(conv(f, k), 1e-10)


def test_conv_ofAnSO3AndAnS2FunctionIsTheirIntegralInTheCrystalFrame():
  # SO(3) x S2: (f * s)(h) = int f(R) s(R h) dR in the crystal frame
  csA, ss, f, q = tetragonalFunction()
  S, w = q.nodes(), q.weights
  s = S2FunHarmonic(randomCoefficients(25), ss, real=True)
  fs = conv(f, s)
  assert fs.frame is csA
  scale = np.max(np.abs(fs.eval(vector3d.rand(20, rng=rng))))
  for hh in vector3d.rand(3, rng=rng):
    assert abs(fs.eval(hh) - np.sum(w * f.eval(S) * s.eval(S * hh))) < 1e-6 * scale


def test_conv_ofTwoS2FunctionsIsTheirIntegral():
  # S2 x S2: (s * t)(R) = (1/4pi) int s(xi) t(R xi) dxi
  s1 = S2FunHarmonic(randomCoefficients(25), real=True)
  t1 = S2FunHarmonic(randomCoefficients(25), real=True)
  st = conv(s1, t1)
  qs = quadratureS2Grid(8)
  xi, wxi = qs.nodes(), qs.weights
  for R in rotation.rand(3, rng=rng):
    assert np.isclose(st.eval(R), np.sum(wxi * s1.eval(xi) * t1.eval(R * xi)) / (4 * pi), rtol=1e-5)


def test_conv_ofAnS2FunctionAndAKernelIsTheirIntegral():
  # S2 x kernel: (s * psi)(v) = (1/4pi) int s(xi) psi(<xi, v>) dxi
  s1 = S2FunHarmonic(randomCoefficients(25), real=True)
  psi2 = S2DeLaValleePoussinKernel(20)
  sk = conv(s1, psi2)
  qk = quadratureS2Grid(12)
  for v in vector3d.rand(3, rng=rng):
    assert np.isclose(sk.eval(v), np.sum(qk.weights * s1.eval(qk.nodes()) * psi2.eval(qk.nodes().dot(v))) / (4 * pi), rtol=1e-5)


def test_conv_withAMultiplierPerDegree():
  # a multiplier per degree
  csA, ss, f, q = tetragonalFunction()
  assert np.allclose(conv(f, [1, 0, 1]).fhat[1:10], 0) and conv(f, [1, 0, 1]).bandwidth == 2


def test_grad_isTheFiniteDifferenceOnBothSides():
  cs, ss, f = trigonalFunction()
  d = 1e-5
  os = orientation(rotation.rand(4, rng=rng), cs, ss)
  for side in ("left", "right"):
    for i in range(4):
      o = os[i]
      t = grad(f, o, side)
      assert isinstance(t, SO3TangentVector) and t.side == side
      r = rotation(o)
      for v in (xvector, yvector, zvector):
        plus = rotation.byAxisAngle(v, d) * r if side == "left" else r * rotation.byAxisAngle(v, d)
        minus = rotation.byAxisAngle(v, -d) * r if side == "left" else r * rotation.byAxisAngle(v, -d)
        fd = (f.eval(plus) - f.eval(minus)) / (2 * d)
        assert abs(vector3d(t.data).dot(v) - fd) < 1e-6 * (1 + abs(fd))


def test_grad_keepsTheShapeAndIsAVectorField():
  cs, ss, f = trigonalFunction()
  os = orientation(rotation.rand(4, rng=rng), cs, ss)
  ts = grad(f, orientation(rotation.rand(3, 2, rng=rng), cs, ss))
  assert ts.shape == (3, 2)
  G = grad(f)
  assert np.allclose(G.component(2).eval(rotation(os)), grad(f, os).z)


def test_laplace_multipliesByTheEigenvalues():
  # the Laplacian by the eigenvalues, checked on a kernel
  cs, ss = crystalFrame("-3m"), specimenFrame("222")
  psi = SO3DeLaValleePoussinKernel(10)
  k = SO3FunHarmonic(psi, cs, ss, symmetrise=False)
  expect = np.concatenate([-(n * (n + 1)) * k.fhat[deg2dim(n):deg2dim(n + 1)] for n in range(k.bandwidth + 1)])
  assert np.allclose(laplace(k).fhat, expect)
  s = S2FunHarmonic(randomCoefficients(36), real=True)
  assert np.allclose(laplace(s).fhat[4:9], -6 * s.fhat[4:9])


def test_norm_ofOrderZeroIsTheL2NormAndTheSobolevNormIsLarger():
  cs, ss, f = trigonalFunction()
  assert np.isclose(norm(f, 0), norm(f)) and f.norm(1) > norm(f)


def test_diff_ofACircleFunctionIsItsGradient():
  assert np.allclose(S1FunHarmonic(S1FejerKernel(4)).diff().eval(0.3), grad(S1FunHarmonic(S1FejerKernel(4)), 0.3))


# the pole figure is the mean of f over the fibre R h = r
def fibreMean(f, h, r):
  R0 = rotation.map(h.normalize(), r.normalize())
  phis = 2 * pi * np.arange(16) / 16
  return np.mean([f.eval(rotation.byAxisAngle(r.normalize(), p) * R0) for p in phis])


# a random positive-mean function of degree 6 under 432 and 1
def cubicFunction():
  cs, ss = crystalFrame("432"), specimenFrame("1")
  return cs, ss, SO3FunHarmonic(randomCoefficients(deg2dim(6)), cs, ss, real=True) + 3


def test_poleFigure_isTheMeanOverTheFibre():
  cs, ss, f = cubicFunction()
  h = Miller(1, 2, 0, cs)
  P = radon(f, h)
  # a two-fold axis of 432 sends (120) to (-1-20), so this pole figure is axis valued; one
  # of a trigonal crystal is not
  assert P.frame is ss and P.isReal and P.antipodal
  assert not radon(SO3FunHarmonic(randomCoefficients(deg2dim(4)), crystalFrame("3"), ss, real=True), Miller(1, 2, 0, crystalFrame("3"))).antipodal
  for r in vector3d.rand(4, rng=rng):
    assert np.isclose(P.eval(r), fibreMean(f, vector3d(h.data), r), rtol=1e-8)
    assert np.isclose(radon(f, h, r), P.eval(r))
  assert f.radon(h).isclose(P)


def test_inversePoleFigure_isTheMeanOverTheFibre():
  cs, ss, f = cubicFunction()
  r = vector3d.rand(rng=rng)
  I = radon(f, r=r)
  assert I.frame is cs
  for hh in vector3d.rand(4, rng=rng):
    assert np.isclose(I.eval(hh), fibreMean(f, hh, r), rtol=1e-8)
  assert f.radon(r=r).isclose(I)


def test_poleFigure_ofTheUniformFunctionIsOneAndOfALaueCrystalIsAxisValued():
  # the uniform function has pole figure one; a Laue crystal gives an axis valued pole figure
  cs, ss, f = cubicFunction()
  h = Miller(1, 2, 0, cs)
  r = vector3d.rand(rng=rng)
  u = SO3FunHarmonic([1.0], cs, ss)
  assert np.isclose(radon(u, h).eval(r), 1)
  fL = SO3FunHarmonic(randomCoefficients(deg2dim(6)), crystalFrame("m-3m"), ss, real=True)
  PL = radon(fL, Miller(1, 1, 0, crystalFrame("m-3m")))
  assert PL.antipodal and np.isclose(PL.eval(r), PL.eval(-r))
  assert radon(f, vector3d(1, 0, 0, antipodal=True)).antipodal


def test_poleFigure_refusesMillerOfAnotherFrame():
  cs, ss, f = cubicFunction()
  with pytest.raises(ValueError):
    radon(f, Miller(1, 0, 0, crystalFrame("m-3m")))


def test_radon_onTheSphereIsTheMeanOverTheGreatCircleAndInverts():
  # the Funk transform is the mean over the great circle orthogonal to v
  s = S2FunHarmonic(randomCoefficients(49), real=True) + 2
  Fs = radon(s)
  assert Fs.antipodal
  for v in vector3d.rand(3, rng=rng):
    R0 = rotation.map(zvector, v)
    circle = R0 * vector3d(np.cos(2 * pi * np.arange(20) / 20), np.sin(2 * pi * np.arange(20) / 20), 0)
    assert np.isclose(Fs.eval(v), np.mean(s.eval(circle)), rtol=1e-8)
  assert invRadon(Fs).isclose(s.even())


def test_pointwiseOperations_onSO3():
  cs, ss = crystalFrame("mmm"), specimenFrame("1")
  f = SO3FunHarmonic(randomCoefficients(deg2dim(5)), cs, ss, real=True) + 40
  g = SO3FunHarmonic(randomCoefficients(deg2dim(4)), cs, ss, real=True)
  rs = rotation.rand(10, rng=rng)
  assert np.all(f.eval(rs) > 0)
  assert relclose((f * g).eval(rs), f.eval(rs) * g.eval(rs))
  assert (f * g).bandwidth == f.bandwidth + g.bandwidth == 7
  assert relclose((f ** 2).eval(rs), f.eval(rs) ** 2)
  assert relclose(f.sqrt().eval(rs), np.sqrt(f.eval(rs)), 1e-3)
  assert relclose((1 / f).eval(rs), 1 / f.eval(rs), 1e-2)


def test_pointwiseOperations_onTheSphere():
  s = S2FunHarmonic(randomCoefficients(16), real=True) + 10
  vs = vector3d.rand(10, rng=rng)
  assert relclose((s * s).eval(vs), s.eval(vs) ** 2)
  assert relclose((0.1 * s).exp().eval(vs), np.exp(0.1 * s.eval(vs)), 1e-4)


def test_pointwiseOperations_onTheCircle():
  c = S1FunHarmonic(S1FejerKernel(4))
  xs = rng.random(10) * 2 * pi
  assert relclose((c * c).eval(xs), c.eval(xs) ** 2, 1e-8)


# the Laplacian of a list of functions on the sphere acts on every one
def test_laplace_ofAListOfSphericalFunctions():
  f = S2FunHarmonic(np.eye(9)[:3], _internal=True, symmetrise=False)
  assert np.array_equal(laplace(f)._fhat, -np.eye(9)[:3] * [0, 2, 2, 2, 6, 6, 6, 6, 6])


# random parents, one child of each, its variant drawn with the chances w(g inv(q)) / sum over q
def test_transformODF_withAVariantSelectionIsTheTextureOfVariantsDrawnByTheirChances():
  rng = np.random.default_rng(3)
  csP, csC = crystalFrame("432", mineral="Iron fcc"), crystalFrame("432", mineral="Iron bcc")
  m, b, l = np.array([1, 1, 1]) / 3 ** 0.5, np.array([-1, 0, 1]) / 2 ** 0.5, np.array([1, 2, 4]) / 21 ** 0.5
  w = SO3FunHandle(lambda o: np.exp(6 * (l @ rotation(o).matrix() @ m) * (l @ rotation(o).matrix() @ b)), csP.stripSym())
  p2c, psi, n = orientation.NishiyamaWassermann(csP, csC), SO3DeLaValleePoussinKernel(halfwidth=15 * degree), 50000
  odfC = transformODF(uniformODF(csP), p2c, w, bandwidth=24)
  Q = csP.sym.properGroup().rotations().flatten()
  g = orientation(rotation.rand(n, rng=rng), csP)
  forms = np.stack([(g * Q[k].inv()).data for k in range(Q.size)], axis=1)
  chance = w.eval(orientation(rotation._fromData(forms), csP))
  v = np.argmax(np.cumsum(chance, axis=1) > rng.random((n, 1)) * np.sum(chance, axis=1, keepdims=True), axis=1)
  children = orientation(rotation._fromData(forms[np.arange(n), v]), csP) * p2c.inv()
  x = orientation(rotation.rand(1000, rng=rng), csC)
  simulated, direct = calcDensity(children, kernel=psi).eval(x), conv(odfC, psi).eval(x)
  assert np.isclose(np.real(odfC.mean()), 1)
  assert np.std(direct) > 0.05 and np.sqrt(np.mean((simulated - direct) ** 2)) < 0.02


def test_transformODF_withASelectionOfTheParentSymmetryGivesAllVariantsEqualChances():
  csP, csC = crystalFrame("432", mineral="Iron fcc"), crystalFrame("432", mineral="Iron bcc")
  p2c = orientation.KurdjumovSachs(csP, csC)
  odfP = unimodalODF(orientation(rotation.rand(rng=rng), csP), halfwidth=25 * degree)
  vSel = unimodalODF(orientation(rotation.rand(rng=rng), csP), halfwidth=20 * degree)
  x = orientation(rotation.rand(20, rng=rng), csC)
  assert np.allclose(transformODF(odfP, p2c, vSel, bandwidth=24).eval(x), transformODF(odfP, p2c).eval(x), atol=1e-3)
