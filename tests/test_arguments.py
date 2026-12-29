# the positional arguments of the public functions: names stay strings, flags are keywords
import numpy as np
import pytest

from mtex import (crystalFrame, discreteSample, doEulerStep, orientation, rotation, S1FunHandle, S1FunHarmonic, S2AxisFieldHandle, S2FunHandle, S2FunHarmonic, S2FunTri, S2VectorFieldHandle, S2VectorFieldHarmonic, SO3FunHandle, SO3FunHarmonic, SO3VectorFieldHandle, SO3VectorFieldHarmonic, spatialTransformHandle, spatialTransformShift, specimenFrame, unimodalODF, vector3d)
from mtex.geometry.arguments import flagKeyword, refuseFlags

cs, ss = crystalFrame("432"), specimenFrame()
odf = unimodalODF(orientation.byEuler(0.1, 0.2, 0.3, cs, ss), halfwidth=0.5)
sF = S2FunHarmonic(lambda v: 1 + v.z ** 2, bandwidth=4)
s1 = S1FunHarmonic(lambda x: 1 + np.cos(2 * x), bandwidth=4)
vF = S2VectorFieldHandle(lambda v: v.cross(vector3d.Z), bandwidth=4)
aF = S2AxisFieldHandle(lambda v: v)
spin = SO3VectorFieldHandle(lambda o: vector3d(np.full((o.size, 3), 0.1)), cs, ss, bandwidth=2)
T = spatialTransformShift(np.array([[1, 0, 2], [0, 1, 3], [0, 0, 1.0]]))
v, o = vector3d.rand(5, rng=np.random.default_rng(1)), orientation(rotation.rand(5, rng=np.random.default_rng(1)), cs, ss)


# a MATLAB flag string is refused with the keyword that replaces it, a name the function takes passes
def test_refuseFlags_namesTheKeywordAndLetsNamesPass():
  assert flagKeyword("upper") == "upper=True" and flagKeyword("noSymmetry") == "symmetry=False"
  refuseFlags(("left", 3), "rotate", names=("left", "right"))
  with pytest.raises(TypeError, match="contourf=True"):
    refuseFlags(("contourf",), "plotPF")


# variable explorers hide what is callable (mtex-toolbox/mtex#2661)
@pytest.mark.parametrize("x", [odf, odf.psi, sF, s1, vF, aF, spin, T, cs, ss, SO3FunHandle(odf), S2FunHandle(sF), S1FunHandle(s1)], ids=lambda x: type(x).__name__)
def test_whatAScriptKeepsInAVariableIsNotCallable(x):
  assert not callable(x)


# a function of MTEX goes wherever a Python function does, with the same result
@pytest.mark.parametrize("command, f, at", [
  (lambda f: SO3FunHandle(f, cs, ss), odf, o), (lambda f: SO3FunHandle(f, cs, ss), odf.psi, o),
  (lambda f: SO3FunHarmonic(f, cs, ss, bandwidth=8), odf, o), (S2FunHandle, sF, v), (S2FunTri, sF, v),
  (lambda f: S2FunHarmonic(f, bandwidth=4), S2FunHandle(sF), v), (S1FunHandle, s1, 0.3),
  (lambda f: S1FunHarmonic(f, bandwidth=4), S1FunHandle(s1), 0.3), (S2VectorFieldHandle, vF, v),
  (lambda f: S2VectorFieldHarmonic(f, bandwidth=4), vF, v), (S2AxisFieldHandle, aF, v),
  (lambda f: SO3VectorFieldHandle(f, cs, ss), spin, o), (lambda f: SO3VectorFieldHarmonic(f, cs, ss, bandwidth=2), spin, o),
  (spatialTransformHandle, T, v)], ids=lambda x: type(x).__name__)
def test_asFunction_takesAFunctionOfMTEXAsItsEval(command, f, at):
  a, b = (command(g).eval(at) for g in (f, f.eval))
  assert np.allclose(getattr(a, "data", a), getattr(b, "data", b), atol=1e-6)


def test_doEulerStep_takesAPythonFunction():
  assert np.allclose(doEulerStep(spin, o, 2).data, doEulerStep(spin.eval, o, 2).data)


def test_discreteSample_takesAFunctionOnTheCircle():
  draw = lambda f: discreteSample(f, 9, range=(0.0, 1.0), rng=np.random.default_rng(3))
  assert np.array_equal(draw(s1), draw(s1.eval))
