# SO3FunHarmonic: a function on SO(3) as the Wigner series of H5, with the frames of the
# orientations it is defined on and the exchange symmetry of ADR 0008 (MATLAB
# @SO3FunHarmonic; docs/plans/functions.md F3)
#
#   SO3F = SO3FunHarmonic(fhat, CS, SS)                 from coefficients, projected onto the invariant functions
#   SO3F = SO3FunHarmonic(psi, CS, SS)                  a kernel centred at the identity
#   SO3F = SO3FunHarmonic(fun, CS, SS, bandwidth=L)      a callable by exact quadrature
#   SO3F = SO3FunHarmonic.quadrature(nodes, values, bandwidth=L, weights=w)
#   SO3F._fhat, SO3F.CS, SO3F.SS, SO3F.bandwidth, SO3F.isReal, SO3F.antipodal, SO3F.power
#   SO3F.eval(ori), SO3F.symmetrise(), SO3F.inv(), SO3F.conj(), SO3F.truncate(L)
#   SO3F.mean(), SO3F.norm(), SO3F.dot(G), the linear algebra, SO3F.withExchange()
#
# The value type is a field: a real valued function carries the conjugate symmetry of H7
# in its coefficients, and every operation keeps it; the precision follows the coefficients.
from __future__ import annotations

from typing import TYPE_CHECKING
import math

import numpy as np
from numpy.lib.array_utils import normalize_axis_index

from .harmonicarithmetic import _catParts, harmonicArithmetic
from .so3funclass import SO3Fun
from ..geometry.arguments import asFunction
from ..geometry.frames import crystalFrame, referenceFrame, specimenFrame
from ..geometry.orientation import orientation
from ..geometry.quaternion import orthogonalTransform, quaternion
from ..geometry.session import getMTEXpref
from ..geometry.display import framesLabel
from .harmonics import _checkerboard, _so3PerDegree, deg2dim, degreeBlock, dim2deg, invariantProjection, mtexCoefficientsSO3, project
from .kernelfunctions import SO3Kernel
from .s1fun import S1FunHarmonic
from .quadrature import bandwidthFor, folds, quadratureSO3Grid
from .kernels import realizeWigner, _complexType
from .transforms import _perColumn, isRealWigner, wignerSeries, wignerSeriesAdjoint
from ..geometry.display import aligned


# every degree block read backwards in both indices, op applied and signed by (-1)^(k-l)
def _mirroredBlocks(fhat, op):
  out = np.empty_like(fhat)
  for n in range(dim2deg(fhat.shape[-1]) + 1):
    degreeBlock(out, n)[...] = _checkerboard(n) * op(degreeBlock(fhat, n)[..., ::-1, ::-1])
  return out


def invertedCoefficients(fhat):
  """f(g^-1): D_n^{kl}(g^-1) = (-1)^{k-l} D_n^{-l,-k}(g), so fhat'^{ab} = (-1)^{a-b} fhat^{-b,-a}"""
  return _mirroredBlocks(fhat, lambda F: F.swapaxes(-1, -2))


def conjugateCoefficients(fhat):
  """conj(f) has the coefficients (-1)^{k-l} conj(fhat^{-k,-l})"""
  return _mirroredBlocks(fhat, np.conj)


# the crystal and the specimen frame, the only arguments after the coefficients
def _readFrames(args):
  frames = [a for a in args if isinstance(a, referenceFrame)]
  if len(frames) != len(args) or len(frames) > 2:
    raise TypeError("after the coefficients come the crystal and the specimen frame")
  CS = frames[0] if frames else crystalFrame("1")
  SS = frames[1] if len(frames) > 1 else specimenFrame.default
  return CS, SS


class SO3FunHarmonic(SO3Fun, harmonicArithmetic):
  """a function on SO(3) as a series of Wigner functions, symmetric under its crystal and specimen
  frame

    SO3F = SO3FunHarmonic(fhat, cs, ss)                         # from MTEX's coefficients
    SO3F = SO3FunHarmonic(odf, bandwidth=32)                    # the harmonic form of another function
    SO3F = SO3FunHarmonic(lambda ori: ori.angle(), cs)          # a callable by quadrature
    SO3F = SO3FunHarmonic(lambda ori: ori.angle(), cs, 'GaussLegendre', bandwidth=16)  # on the Gauss-Legendre grid
    SO3F = SO3FunHarmonic(psi, cs, bandwidth=24)                # the series of an SO(3) kernel
    mdf = SO3FunHarmonic(lambda o: o.angle(), cs, cs, antipodal=True, bandwidth=8)  # a misorientation function, f(g) = f(g^-1)

  What the first argument is decides how the coefficients come about:

  - coefficients: MTEX's, degree by degree, deg2dim(L + 1) of them for the bandwidth L; a
  vector ending inside a degree block is padded with zeros to its end. An array of more axes
  is a list of functions, its shape in front of the coefficients.
  - another SO(3) function: its harmonic form at the bandwidth given; an SO3FunRBF reaches at
  most its kernel's bandwidth.
  - an SO(3) kernel: its series.
  - a callable of orientations: sampled on a quadrature grid of the bandwidth, by default the
  preference defaultSO3Bandwidth, Clenshaw-Curtis unless 'GaussLegendre' is named among the
  frames.

  The frames are the crystal frame and the specimen frame, the second by default
  specimenFrame.default. The coefficients are made invariant under both unless
  symmetrise=False.

  Input
    fhat - array of MTEX's coefficients, an SO3Fun, an SO3Kernel or a callable of orientations
    cs, ss - crystalFrame and specimenFrame (or a second crystalFrame)
  Output
    SO3F - SO3FunHarmonic
  Keywords
    real - whether the function takes real values only; by default read off the
        coefficients or the sampled values
    antipodal - f(g) = f(g^-1), the exchange symmetry of a misorientation function; needs the
        same frame on both sides
    symmetrise - make the coefficients invariant under the two frames' symmetries
    bandwidth - the largest degree of the series
    dtype - the complex type of the coefficients, complex128 unless given
  Properties
    fhat - Wigner coefficients in MTEX's public basis
    bandwidth - largest harmonic degree; assignment truncates or pads the expansion
    CS, SS - crystal and specimen reference frames
    isReal - whether the function takes real values; setting True projects onto the real part
    antipodal - whether grain exchange symmetry f(g)=f(inv(g)) is imposed
    shape - shape of a function list, excluding the coefficient axis
  See also
    SO3FunHarmonic.quadrature, SO3FunHarmonic.interpolate, SO3FunRBF, SO3FunHandle,
    SO3VectorFieldHarmonic, SO3FunHarmonicRepresentation"""

  def __init__(self, fhat, *frames, real=None, antipodal=None, symmetrise=True, bandwidth=None, dtype=None, _internal=False):
    # coefficients given are MTEX's, those the port passes itself its own
    fromUser = not _internal
    # the quadrature scheme, 'ClenshawCurtis' or 'GaussLegendre', named among the frames
    schemes = [a for a in frames if isinstance(a, str)]
    scheme = schemes[0] if schemes else "ClenshawCurtis"
    frames = tuple(a for a in frames if not isinstance(a, str))
    # another representation converts itself to its harmonic form
    if not isinstance(fhat, SO3FunHarmonic) and hasattr(fhat, "_harmonic"):
      fhat, bandwidth = fhat._harmonic(bandwidth), None
    if isinstance(fhat, SO3FunHarmonic):
      f = fhat
      CS, SS = _readFrames(frames) if frames else (f.CS, f.SS)
      real = f.isReal if real is None else real
      antipodal = f.antipodal if antipodal is None else antipodal
      fhat = f.truncate(bandwidth)._fhat if bandwidth is not None else f._fhat
      bandwidth, fromUser = None, False
    elif isinstance(fhat, SO3Kernel):
      CS, SS = _readFrames(frames)
      fhat = _kernelCoefficients(fhat, bandwidth)
      real, bandwidth, fromUser = True, None, False
    elif isinstance(fhat, S1FunHarmonic) or hasattr(fhat, "_harmonicS1"):
      raise ValueError("a function on the circle is no function on SO(3)")
    elif callable(asFunction(fhat)):
      CS, SS = _readFrames(frames)
      fhat, real = _byQuadrature(asFunction(fhat), CS, SS, bandwidth, real, antipodal, scheme)
      bandwidth, fromUser = None, False
    else:
      CS, SS = _readFrames(frames)
    # the coefficients on the last axis, the shape of a list of functions in front
    fhat = np.array(fhat, dtype=_complexType(np.result_type(np.asarray(fhat).dtype, np.float64) if dtype is None else dtype))
    fhat = fhat.reshape(1) if fhat.ndim == 0 else fhat
    # a vector ending inside a degree block is padded with zeros to its end, as MATLAB does
    L = 0
    while deg2dim(L + 1) < fhat.shape[-1]:
      L += 1
    if deg2dim(L + 1) != fhat.shape[-1]:
      fhat = _cut(fhat, L)
    if bandwidth is not None and bandwidth != L:
      fhat = _cut(fhat, bandwidth)
    if fromUser:
      fhat = mtexCoefficientsSO3(fhat)
    antipodal = bool(antipodal)
    if antipodal and CS is not SS:
      raise ValueError("exchange symmetry needs the same frame on both sides")
    real = isRealWigner(fhat) if real is None else bool(real)
    if real:
      realizeWigner(fhat)
    self._fhat, self.CS, self.SS, self._isReal, self.antipodal = fhat, CS, SS, real, antipodal
    if symmetrise:
      self._fhat = self.symmetrise()._fhat
    elif antipodal:
      self._fhat = self.withExchange()._fhat

  # the same function with other coefficients, everything else kept
  def _rebuild(self, fhat, **changes):
    f = object.__new__(SO3FunHarmonic)
    f._fhat, f.CS, f.SS, f._isReal, f.antipodal = np.asarray(fhat), self.CS, self.SS, self.isReal, self.antipodal
    for k, v in changes.items():
      setattr(f, k, v)
    return f

  # ------------------------------------------------------------------ a list of functions

  __array_ufunc__ = None

  @property
  def shape(self):
    """the shape of a list of functions, () for one"""
    return self._fhat.shape[:-1]

  @property
  def size(self):
    """the number of functions of the list, one for a single function"""
    return int(np.prod(self.shape))

  def __len__(self):
    return self.size

  def __getitem__(self, idx):
    if not self.shape:
      raise TypeError("a single function has no elements to index")
    return self._rebuild(self._fhat[idx])

  def reshape(self, *shape):
    """the list of functions in another shape

      SO3F = SO3F.reshape(2, 3)
      SO3F = SO3F.reshape((2, 3))"""
    shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    return self._rebuild(self._fhat.reshape(tuple(shape) + (self._fhat.shape[-1],)))

  @property
  def T(self):
    """the list transposed, a row of n functions becoming a column"""
    if not self.shape:
      return self
    if len(self.shape) == 1:
      return self._rebuild(self._fhat[:, None, :])
    return self._rebuild(np.swapaxes(self._fhat, -2, -3))

  @classmethod
  def cat(cls, *fs, axis=0):
    """the functions joined into one list along an axis, the coefficients padded to the largest
    bandwidth; MATLAB's cat and [SO3F1; SO3F2]

      SO3F = cat(SO3F1, SO3F2)                     # one list after the other
      SO3F = SO3FunHarmonic.cat(F1.T, F2.T, axis=1)  # two lists of n functions as the columns of n x 2

    Two single functions give a list of two, and two columns of n functions, F.T of a list F,
    joined along axis 1 give n x 2 functions. A list lacking the axis gets it as a trailing axis
    of length one, as MATLAB's cat(2, F1, F2) gives a 1 x 2 list of two functions. The real flag
    is kept when every function is real.

    Input
      SO3F1, SO3F2, ... - SO3FunHarmonic, single functions or lists of the same frames
    Output
      SO3F - SO3FunHarmonic, the list of functions
    Keywords
      axis - the axis of the lists along which they are joined
    See also
      SO3FunHarmonic.truncate, SO3FunHarmonic.sum, SO3FunHarmonic.mean"""
    L = max(f.bandwidth for f in fs)
    parts = [f.truncate(L)._fhat for f in fs]
    parts, axis = _catParts(parts, axis)
    return fs[0]._rebuild(np.concatenate(parts, axis=axis), _isReal=all(f.isReal for f in fs))

  # an operation written for one function applied to every function of the list
  def _each(self, op):
    if not self.shape:
      return op(self)
    out = [op(self._rebuild(r)) for r in self._fhat.reshape(-1, self._fhat.shape[-1])]
    if isinstance(out[0], SO3FunHarmonic):
      L = max(f.bandwidth for f in out)
      return out[0]._rebuild(np.stack([f.truncate(L)._fhat for f in out]).reshape(self.shape + (deg2dim(L + 1),)))
    return np.array(out).reshape(self.shape)

  @classmethod
  def quadrature(cls, nodes, values=None, *frames, bandwidth=None, weights=None, real=None, antipodal=False):
    """the harmonic series of a function on SO(3) by quadrature; MATLAB's approximate and
    quadrature

      SO3F = SO3FunHarmonic.quadrature(odf, bandwidth=48)                 # another function to a bandwidth
      SO3F = SO3FunHarmonic.quadrature(lambda o: o.angle(), cs, bandwidth=16)  # a callable and its frames
      SO3F = SO3FunHarmonic.quadrature(g, odf.eval(g.nodes()))            # values on a quadratureSO3Grid
      SO3F = SO3FunHarmonic.quadrature(ori, values, bandwidth=8)          # values at orientations, weighted equally

    A callable or another SO(3) function is expanded as SO3FunHarmonic(f, cs, ss, bandwidth=)
    does, exact up to the bandwidth; an SO3FunRBF reaches at most its kernel's bandwidth.

    Values at nodes are summed with the weights against the Wigner functions and made
    invariant under the frames. What that gives depends on the nodes:

    - a quadratureSO3Grid: the grid's weights make the result exact up to its bandwidth, the
    default then. Values at its distinct nodes are spread onto all of them.
    - other nodes with the weights of a quadrature rule: the quadrature of that rule.
    - other nodes, equally weighted by 1/n: the series of the density of the nodes times the
    values, not a fit; for a fit see SO3FunHarmonic.interpolate.

    SO3FunHarmonic.approximate is the same function.

    Input
      nodes - a callable or SO3Fun, a quadratureSO3Grid, orientation or rotation
      values - array, the values at the nodes; none for a callable, whose crystal frame may
          stand here
      cs, ss - the frames of a callable or of rotations
    Output
      SO3F - SO3FunHarmonic
    Keywords
      bandwidth - the largest degree of the series, by default the preference
          defaultSO3Bandwidth or the grid's
      weights - the quadrature weights of the nodes
      real - whether the function takes real values only; by default whether the values are
          real
      antipodal - f(g) = f(g^-1), for a misorientation function; taken from antipodal
          orientations as well
    See also
      SO3FunHarmonic, SO3FunHarmonic.interpolate, quadratureSO3Grid, calcDensity"""
    # quadrature(fun, cs, ss): a callable takes its frames right after it
    if callable(asFunction(nodes)) and (values is None or isinstance(values, referenceFrame)):
      frames = frames if values is None else (values, *frames)
      return cls(nodes, *frames, bandwidth=bandwidth, real=real, antipodal=antipodal)
    L = getMTEXpref("defaultSO3Bandwidth") if bandwidth is None else int(bandwidth)
    values = np.asarray(values)
    if isinstance(nodes, quadratureSO3Grid):
      # a grid brings its bandwidth, and values at its distinct nodes spread onto all of them
      L = nodes.bandwidth if bandwidth is None else L
      values = nodes.fullValues(values)
      CS, SS = (nodes.CS, nodes.SS if nodes.SS is not None else specimenFrame.default) if nodes.CS is not None else _readFrames(frames)
      fhat = wignerSeriesAdjoint(nodes, values.ravel(), L, weights)
    else:
      if isinstance(nodes, orientation):
        CS, SS = nodes.CS, nodes.SS
        antipodal = antipodal or nodes.antipodal
      else:
        CS, SS = _readFrames(frames)
      fhat = wignerSeriesAdjoint(nodes, values.ravel(), L, weights, folds=folds(CS, SS))
    return cls(fhat, CS, SS, real=(values.dtype.kind != "c") if real is None else real, antipodal=antipodal, _internal=True)

  approximate = quadrature

  @staticmethod
  def example():
    """the harmonic expansion of the Dubna ODF, MTEX's example function"""
    return SO3FunHarmonic(SO3Fun.dubna())

  # ------------------------------------------------------------------ properties

  @property
  def fhat(self):
    """the coefficients in MTEX's basis, as MATLAB's SO3F.fhat reads and assigns them"""
    return mtexCoefficientsSO3(self._fhat)

  @fhat.setter
  def fhat(self, value):
    """the harmonic coefficients in MTEX's basis, as MATLAB's SO3F.fhat reads and assigns them"""
    self._fhat = mtexCoefficientsSO3(np.asarray(value, dtype=self._fhat.dtype))

  @property
  def isReal(self):
    """SO3F.isReal = True makes the coefficients those of the real part, as MATLAB's does"""
    return self._isReal

  @isReal.setter
  def isReal(self, real):
    """whether the function is real valued; setting it True keeps the coefficients of the real part,
    as MATLAB's assignment does"""
    self._isReal = bool(real)
    if self._isReal and hasattr(self, "_fhat"):
      fhat = np.array(self._fhat, dtype=complex)
      for row in fhat.reshape(-1, fhat.shape[-1]):
        realizeWigner(row)
      self._fhat = fhat

  @property
  def bandwidth(self):
    """the bandwidth, the largest degree of the expansion; assigning it cuts or pads the coefficients"""
    return dim2deg(self._fhat.shape[-1])

  @bandwidth.setter
  def bandwidth(self, L):
    """SO3F.bandwidth = L cuts or pads the coefficients, as MATLAB's assignment does"""
    self._fhat = _cut(self._fhat, int(L))

  @property
  def power(self):
    """the harmonic power per degree, the norm of the coefficients of that degree"""
    return np.stack([np.linalg.norm(self._fhat[..., deg2dim(n):deg2dim(n + 1)], axis=-1) for n in range(self.bandwidth + 1)], axis=-1)

  @property
  def dtype(self):
    """the dtype of the coefficients"""
    return self._fhat.dtype

  def truncate(self, L):
    """cut or pad a harmonic orientation function to maximum degree L.

      lowerOrder = f.truncate(16)

    Higher degrees are discarded when L is smaller than the current bandwidth. A larger
    L adds zero coefficients and leaves the represented function unchanged. Frames,
    reality and exchange-symmetry metadata are preserved.

    Input
      L - nonnegative integer maximum harmonic degree
    See also
      SO3FunHarmonic.bandwidth, SO3FunHarmonic.power"""
    return self if L == self.bandwidth else self._rebuild(_cut(self._fhat, L))

  # ------------------------------------------------------------------ evaluation

  # the rotations of an argument in the frames of the function
  def _rotationsFor(self, x):
    if isinstance(x, orientation):
      from .rbf import _sameFrame
      if not (_sameFrame(x.CS, self.CS) and _sameFrame(x.SS, self.SS)):
        raise ValueError("the orientation lives in other frames than the function")
      return x
    if isinstance(x, orthogonalTransform):
      return x.rot
    if isinstance(x, quaternion):
      return x
    raise TypeError("a function on SO(3) is evaluated at rotations, orientations or a quadrature grid")

  def eval(self, x):
    """evaluate a harmonic orientation function at rotations or orientations.

      values = f.eval(ori)
      values = f.eval(ori)

    An orientation argument must use the function's crystal and specimen bases; sibling
    frames differing only in their symmetry group are also accepted. A plain rotation
    supplies the rotation coefficients without frame checks. A quadratureSO3Grid can
    be evaluated directly.

    For one function, the result has the query shape. For a list of functions, the
    function-list shape is appended to the query shape. Real functions return real values.

    Input
      x - orientation, rotation, quaternion, orthogonalTransform or quadratureSO3Grid
    See also
      SO3FunHarmonic, SO3FunHandle.eval"""
    if self.shape:
      # a list of functions: the values at the arguments first, then the shape of the list
      vals = [f.eval(x) for f in (self._rebuild(r) for r in self._fhat.reshape(-1, self._fhat.shape[-1]))]
      return np.stack(vals, axis=-1).reshape(np.shape(vals[0]) + self.shape)
    if isinstance(x, quadratureSO3Grid):
      return wignerSeries(self._fhat, x, real=self.isReal)
    r = self._rotationsFor(x)
    return wignerSeries(self._fhat, r, real=self.isReal, folds=folds(self.CS, self.SS))

  # ------------------------------------------------------------------ symmetry

  def symmetrise(self):
    """project the coefficients onto the symmetries carried by the two frames.

      symmetric = f.symmetrise()

    The result is invariant under the crystal and specimen point groups. If f.antipodal
    is set, the result is also averaged with its inverse, imposing grain exchange
    symmetry f(g)=f(inv(g)). Each member of a function list is projected separately.

    See also
      SO3FunHarmonic.withExchange, SO3FunHarmonic.inv"""
    if self.shape:
      return self._each(lambda f: f.symmetrise())
    L = self.bandwidth
    P, Q = invariantProjection(self.SS, L, self._fhat.real.dtype), invariantProjection(self.CS, L, self._fhat.real.dtype)
    fhat = project(self._fhat, P, Q, out=np.empty_like(self._fhat))
    if self.antipodal:
      fhat = (fhat + invertedCoefficients(fhat)) / 2
    return self._rebuild(fhat)

  def inv(self):
    """form the function evaluated at inverse rotations.

      reversed = f.inv()

    The result satisfies reversed(g)=f(inv(g)). Its crystal and specimen frames are
    exchanged, so a parent-to-child distribution becomes a child-to-parent distribution.
    This is inversion of the argument, rather than a pointwise reciprocal 1/f.

    See also
      SO3FunHarmonic.withExchange, SO3FunHarmonic.conv"""
    if self.shape:
      return self._each(lambda f: f.inv())
    return self._rebuild(invertedCoefficients(self._fhat), CS=self.SS, SS=self.CS)

  def withExchange(self, x=True):
    """the function with the exchange symmetry f(g) = f(g^-1) imposed, by the mean with its inverse;
    withExchange(False) drops the flag; needs the same frame on both sides

      MDF = MDF.withExchange()       # the mean of f(g) and f(g^-1), flagged antipodal
      MDF = MDF.withExchange(False)  # the flag dropped, the coefficients kept

    A misorientation distribution between two grains of one phase does not know which grain is
    the first, so it is invariant under g -> g^-1; MATLAB sets this by SO3F.antipodal = true. The
    function's frames must be the same on both sides, else a ValueError is raised.

    Input
      SO3F - SO3FunHarmonic with the same frame on both sides
    Output
      SO3F - SO3FunHarmonic, its antipodal flag set to x
    Keywords
      x - impose the symmetry and set the flag (True), or only drop the flag (False)
    See also
      SO3FunHarmonic.inv, calcMDF"""
    if x and self.CS is not self.SS:
      raise ValueError("exchange symmetry needs the same frame on both sides")
    if self.shape:
      return self._each(lambda f: f.withExchange(x))
    fhat = (self._fhat + invertedCoefficients(self._fhat)) / 2 if x else self._fhat.copy()
    return self._rebuild(fhat, antipodal=bool(x))

  # ------------------------------------------------------------------ the algebra

  def conj(self):
    """the complex conjugate function"""
    if self.shape:
      return self._each(lambda f: f.conj())
    return self._rebuild(conjugateCoefficients(self._fhat))

  def _sameFrames(self, g):
    if g.CS is not self.CS or g.SS is not self.SS:
      raise ValueError("the functions live in different frames")

  def __add__(self, g):
    if hasattr(g, "_harmonic") and not isinstance(g, SO3FunHarmonic):
      from .handles import SO3FunComposition
      return SO3FunComposition(self, g)
    if isinstance(g, SO3FunHarmonic):
      self._sameFrames(g)
      L = max(self.bandwidth, g.bandwidth)
      return SO3FunHarmonic(self.truncate(L)._fhat + g.truncate(L)._fhat, self.CS, self.SS, real=self.isReal and g.isReal,
                            antipodal=self.antipodal and g.antipodal, symmetrise=False, _internal=True)
    if isinstance(g, (int, float, complex, np.number)):
      fhat = self._fhat.copy()
      fhat[..., 0] += g
      return SO3FunHarmonic(fhat, self.CS, self.SS, real=self.isReal and np.isreal(g), antipodal=self.antipodal, symmetrise=False, _internal=True)
    return NotImplemented

  __radd__ = __add__

  def __neg__(self):
    return self._rebuild(-self._fhat)

  def __mul__(self, a):
    if isinstance(a, SO3FunHarmonic):
      from .funops import mapFun
      return mapFun(np.multiply, self, a)
    if isinstance(a, (int, float, complex, np.number)):
      return SO3FunHarmonic(a * self._fhat, self.CS, self.SS, real=self.isReal and np.isreal(a), antipodal=self.antipodal, symmetrise=False, _internal=True)
    return NotImplemented

  __rmul__ = __mul__

  def __abs__(self):
    from .funops import mapFun, smoothBandwidth
    return mapFun(np.abs, self, bandwidth=smoothBandwidth(self))

  def abs(self):
    """the absolute value of the function, by quadrature at twice the bandwidth

      SO3F = abs(SO3F)"""
    return abs(self)

  def sqrt(self, bandwidth=None):
    """the square root of the function, by quadrature at twice the bandwidth, or at the bandwidth given

      SO3F = sqrt(SO3F)                   # at twice the bandwidth
      SO3F = SO3F.sqrt(bandwidth=32)      # at a bandwidth of its own

    The values are taken on a quadrature grid and transformed back; negative values, which the
    truncation of a density may leave, give NaN there.

    Input
      SO3F - SO3FunHarmonic
    Output
      SO3F - SO3FunHarmonic
    Keywords
      bandwidth - the bandwidth of the result; twice that of the function by default
    See also
      SO3FunHarmonic.exp, SO3FunHarmonic.log, mapFun"""
    from .funops import mapFun, smoothBandwidth
    return mapFun(np.sqrt, self, bandwidth=smoothBandwidth(self) if bandwidth is None else bandwidth)

  def exp(self, bandwidth=None):
    """the exponential of the function, by quadrature at twice the bandwidth, or at the bandwidth given

      SO3F = exp(SO3F)                    # at twice the bandwidth
      SO3F = SO3F.exp(bandwidth=8)        # at a bandwidth of its own

    Input
      SO3F - SO3FunHarmonic
    Output
      SO3F - SO3FunHarmonic
    Keywords
      bandwidth - the bandwidth of the result; twice that of the function by default
    See also
      SO3FunHarmonic.log, SO3FunHarmonic.sqrt, mapFun"""
    from .funops import mapFun, smoothBandwidth
    return mapFun(np.exp, self, bandwidth=smoothBandwidth(self) if bandwidth is None else bandwidth)

  def log(self, bandwidth=None):
    """the logarithm of the function, by quadrature at twice the bandwidth, or at the bandwidth given

      SO3F = log(SO3F + 1)                # at twice the bandwidth
      SO3F = SO3F.log(bandwidth=32)       # at a bandwidth of its own

    Input
      SO3F - SO3FunHarmonic, positive where the logarithm is taken
    Output
      SO3F - SO3FunHarmonic
    Keywords
      bandwidth - the bandwidth of the result; twice that of the function by default
    See also
      SO3FunHarmonic.exp, SO3FunHarmonic.sqrt, mapFun"""
    from .funops import mapFun, smoothBandwidth
    return mapFun(np.log, self, bandwidth=smoothBandwidth(self) if bandwidth is None else bandwidth)

  # ------------------------------------------------------------------ the moments

  def mean(self, axis=None):
    """the mean of every function; with an axis, MATLAB's mean(SO3F, d), the function that is the
    mean along that axis of the list

      value = mean(SO3F)          # the mean value of every function
      SO3F = mean(SO3F, axis=0)   # the pointwise mean along the first axis of a list

    The mean value is the first Wigner coefficient, 1/(8 pi^2) times the integral over SO(3).

    Input
      SO3F - SO3FunHarmonic, a single function or a list
    Output
      value - float, or an array of the shape of the list
      SO3F - SO3FunHarmonic, with axis given
    Keywords
      axis - the axis of the list to average the functions along; MATLAB's d, counted from 0
    See also
      SO3FunHarmonic.sum, SO3FunHarmonic.norm"""
    if axis is not None:
      return self._rebuild(self._fhat.mean(axis=normalize_axis_index(axis, len(self.shape))))
    m = self._fhat[..., 0]
    m = m.real if self.isReal else m
    return m[()] if not self.shape else m

  def sum(self, axis=None):
    """the integral over SO(3), 8 pi^2 times the mean; with an axis the sum along it of the list

      value = sum(SO3F)         # the integral of every function
      SO3F = sum(SO3F, axis=0)  # the pointwise sum along the first axis

    Input
      SO3F - SO3FunHarmonic, a single function or a list
    Output
      value - float, or an array of the shape of the list
      SO3F - SO3FunHarmonic, with axis given
    Keywords
      axis - the axis of the list to sum the functions along; MATLAB's d, counted from 0
    See also
      SO3FunHarmonic.mean, SO3FunHarmonic.norm"""
    if axis is not None:
      return self._rebuild(self._fhat.sum(axis=normalize_axis_index(axis, len(self.shape))))
    return 8 * np.pi ** 2 * self.mean()

  def norm(self, s=None):
    """the L2 norm, or the Sobolev norm sqrt(sum (2n+1)^{2s} |fhat_n|^2)

      t = norm(SO3F)          # the L2 norm, the texture index
      t = norm(SO3F, s=1)     # the Sobolev norm of index 1

    By Parseval's equality the L2 norm sqrt(1/(8 pi^2) int |f(R)|^2 dR) is the Euclidean norm of
    the Wigner coefficients, the Wigner functions being normalised; MATLAB calls it the texture
    index. With a Sobolev index s every degree n is weighted by (2n+1)^{2s}.

    Input
      SO3F - SO3FunHarmonic, a single function or a list
    Output
      t - float, or an array of the shape of the list
    Keywords
      s - the Sobolev index; None or 0 for the L2 norm
    See also
      SO3FunHarmonic.mean, textureIndex"""
    if self.shape:
      return self._each(lambda f: f.norm(s))
    if s is None:
      return float(np.linalg.norm(self._fhat))
    w = _so3PerDegree((2.0 * np.arange(self.bandwidth + 1) + 1) ** (2 * s))
    return float(np.sqrt(np.sum(w * np.abs(self._fhat) ** 2)))

  def dot(self, g):
    """the inner product int conj(f) g, the first argument conjugated"""
    self._sameFrames(g)
    L = max(self.bandwidth, g.bandwidth)
    x = np.vdot(self.truncate(L)._fhat, g.truncate(L)._fhat)
    return x.real if self.isReal and g.isReal else x

  def isclose(self, g, rtol=1e-8, atol=0.0):
    """the same coefficients up to a tolerance

      SO3F.isclose(SO3F2)               # equal up to the relative tolerance 1e-8
      SO3F.isclose(SO3F2, atol=1e-12)   # or up to an absolute one

    The coefficients of both functions, padded to the larger bandwidth, agree when the norm of
    their difference is at most atol + rtol times the norm of those of g.

    Input
      SO3F, g - SO3FunHarmonic
    Output
      tf - bool
    Keywords
      rtol - the tolerance relative to the norm of g
      atol - the absolute tolerance
    See also
      SO3FunHarmonic.norm"""
    L = max(self.bandwidth, g.bandwidth)
    a, b = self.truncate(L)._fhat, g.truncate(L)._fhat
    return bool(np.linalg.norm(a - b) <= atol + rtol * np.linalg.norm(b))

  # ------------------------------------------------------------------ the operations of funops

  def rotate(self, rot, side="left"):
    """the function turned by a rotation, from the left or with side='right' from the right, as
    rotate(f, rot, side)

      SO3F = rotate(SO3F, rot)                 # f(rot^-1 g), turned in the specimen frame
      SO3F = SO3F.rotate(rot, side='right')    # f(g rot^-1), turned in the crystal frame

    The Wigner coefficients are turned degree by degree. A symmetry of the side turned that the
    rotation does not map onto itself is dropped with a warning. An orientation turns the
    function into the other frame of the orientation: from the left its crystal frame must be the
    specimen frame of the function, from the right its specimen frame the crystal frame. The
    symmetry of the new frame is dropped likewise where the rotated function does not have it.

    Input
      SO3F - SO3FunHarmonic
      rot - rotation or orientation, one
    Output
      SO3F - SO3FunHarmonic
    Keywords
      side - 'left', the specimen side, or 'right', the crystal side; MATLAB's flag 'right'
    See also
      SO3FunHandle.rotate, SO3FunRBF.rotate, rotation"""
    from .funops import _rotateSO3, _side
    return _rotateSO3(self, rot, _side(side))

  def conv(self, g, *, inverse=False):
    """the convolution with another SO(3) function, a kernel, a function on the sphere or a vector of
    multipliers per degree, as conv(f, g); with inverse=True of the inverse of f

      SO3F = conv(SO3F1, SO3F2)         # two functions on SO(3)
      SO3F = conv(SO3F1, psi)           # with an SO3Kernel, a smoothing
      sF2 = conv(SO3F1, sF1)            # with a function on the sphere, a function on the sphere
      SO3F = SO3F1.conv(psi, inverse=True)  # of the inverse function f(g^-1)

    Two functions on SO(3) chain: the specimen frame of SO3F2 must be the crystal frame of SO3F1,
    and the result maps from the crystal frame of SO3F2 to the specimen frame of SO3F1. A function
    on the sphere lives in the specimen frame of SO3F1 and gives one in its crystal frame. A
    kernel or the multipliers scale the coefficients degree by degree. See SO3FunConvolution for
    the definitions.

    Input
      SO3F1 - SO3FunHarmonic
      g - SO3Fun, SO3Kernel, S2Fun, S2Kernel, or an array of multipliers per degree
    Output
      SO3F - SO3FunHarmonic
      sF2 - S2FunHarmonic, for a function or kernel on the sphere
    Keywords
      inverse - convolve the inverse function f(g^-1), its frames exchanged
    See also
      SO3Kernel.conv, S2FunHarmonic.conv, SO3FunConvolution"""
    from .funops import conv
    return conv(self, g, inverse=inverse)

  def grad(self, x=None, side="left"):
    """the gradient, a harmonic vector field on SO(3), left or with side='right' right; with x its
    values at the orientations x

      G = SO3F.grad()                     # the gradient, an SO3VectorFieldHarmonic
      g = SO3F.grad(ori)                  # its values at orientations, tangent vectors
      g = SO3F.grad(ori, side='right')    # the right tangent vectors, in the crystal frame
      ori_new = exp(5*degree*normalize(g))    # 5 degree along the gradient from ori

    The left gradient gives its tangent vectors in the specimen frame, the right one in the
    crystal frame; MATLAB passes SO3TangentSpace.rightVector for the right. The tangent vectors
    carry their orientations, so exp takes no second argument as MATLAB's exp(v, rot).

    Input
      SO3F - SO3FunHarmonic
      x - orientation, where to evaluate the gradient
    Output
      G - SO3VectorFieldHarmonic
      g - SO3TangentVector, the values at x
    Keywords
      side - 'left' or 'right', the tangent space
    See also
      SO3VectorFieldHarmonic, orientation.exp, SO3FunRBF.grad, SO3FunCBF.grad"""
    from .so3vectorfield import grad
    return grad(self, x, side)

  def laplace(self):
    """the Laplace-Beltrami operator applied to the function, degree n scaled by -n(n+1)"""
    from .funops import laplace
    return laplace(self)

  # the pole figure of one crystal direction, a function on the sphere in the specimen frame
  def _poleFigure(self, h, bandwidth=None):
    from .funops import _harmonicPoleFigure
    return _harmonicPoleFigure(self, h)

  # the inverse pole figure of one specimen direction, a function on the sphere in the crystal frame
  def _inversePoleFigure(self, r, bandwidth=None):
    from .funops import _harmonicInversePoleFigure
    return _harmonicInversePoleFigure(self, r)

  def radon(self, h=None, r=None, superposition=None):
    """the Radon transform of a function on SO(3): its pole figures, inverse pole figures, or their
    values (MATLAB's radon, calcPDF and calcIPDF)

      pf = SO3F.radon(h)                                      # the pole figure of the crystal direction h
      ipf = SO3F.radon(r=r)                                   # the inverse pole figure of the specimen direction r
      v = SO3F.radon(h, r)                                    # the pole figure of h at the directions r
      pf = SO3F.radon([h1, h2], superposition=[0.4, 0.6])     # superposed pole figures

    The pole figure of h is the mean of the function over the orientations g with g h = r, a
    function of r on the sphere in the specimen frame; the inverse pole figure of r the same
    mean as a function of h in the crystal frame. A Laue group, or an antipodal direction,
    makes them antipodal. Several crystal directions give the superposition of their pole
    figures, weighted equally unless superposition is given. MATLAB's bandwidth, which cuts
    the transform, is not taken: truncate the function first.

    Input
      SO3F - SO3FunHarmonic
      h - Miller or vector3d, the crystal directions, or a list of them
      r - vector3d, the specimen directions
    Output
      pf - S2FunHarmonic in the specimen frame
      ipf - S2FunHarmonic in the crystal frame
      v - array, the values at the pairs of h and r
    Keywords
      superposition - the weights of several crystal directions
    See also
      calcPoleFigure, plotPF, plotIPF, PoleFigure"""
    from .funops import radon
    return radon(self, h, r, superposition)

  @classmethod
  def interpolate(cls, nodes, values, **kwargs):
    """the harmonic function fitted to values at orientations, by regularised least squares, as
    interpolate(nodes, values, ...)"""
    from .density import interpolate
    return interpolate(nodes, values, **kwargs)

  # ------------------------------------------------------------------ display

  def __repr__(self):
    lines = [f"SO3FunHarmonic ({framesLabel(self.CS, self.SS)})"]
    if self.shape:
      from ..geometry.display import sizeString
      lines.append(f"  size: {sizeString(self.shape)}")
    lines.append(f"  bandwidth: {self.bandwidth}")
    if not self.shape:
      lines.append(f"  mean: {self.mean():.4g}")
    if self.antipodal:
      lines.append("  antipodal: true")
    if not self.isReal:
      lines.append("  isReal: false")
    return aligned("\n".join(lines))

  # declared for the editor: the methods other modules attach (tools/staticapi.py)
  if TYPE_CHECKING:
    from typing import Any
    from .characteristics import (max_ as max, min_ as min, entropy, textureIndex, discreteSample, volume, fibreVolume,
                                  calcComponents, calcMDF, calcAngleDistribution, calcAxisDistribution, calcMIndex,
                                  calcError, centerSpecimen)
    from .polefigure import calcPoleFigure
    from .discrepancy import discrepancy
    from ..analysis.texture import calcTensor, calcLankford, calcKearnsFactor
    from ..analysis.optimalsample import optimalSample
    from ..plotting.sphericalplot import plotPF, plotIPF
    from ..plotting.sectionplot import plotSection
    from ..plotting.kernelplot import plotSpectrum
    def __pow__(self, p) -> Any:
      ...
    @property
    def frameA(self) -> Any:
      ...
    @frameA.setter
    def frameA(self, value) -> None:
      ...
    @property
    def frameB(self) -> Any:
      ...
    @frameB.setter
    def frameB(self, value) -> None:
      ...


# a coefficient vector cut or padded to a bandwidth
def _cut(fhat, L):
  out = np.zeros(fhat.shape[:-1] + (deg2dim(L + 1),), dtype=fhat.dtype)
  n = min(out.shape[-1], fhat.shape[-1])
  out[..., :n] = fhat[..., :n]
  return out


# a radial kernel centred at the identity: fhat_n^{kk} = A_n / sqrt(2n+1)
def _kernelCoefficients(psi, bandwidth):
  L = psi.bandwidth if bandwidth is None else int(bandwidth)
  A = psi.calcFourier(L)
  fhat = np.zeros(deg2dim(L + 1), dtype=complex)
  for n in range(L + 1):
    degreeBlock(fhat, n)[np.arange(2 * n + 1), np.arange(2 * n + 1)] = A[n] / math.sqrt(2 * n + 1)
  return fhat


# a callable by exact quadrature on the folded rule; the callable receives the orientations
# of the rule. The projection is block diagonal in the degree and commutes with the cut, so
# the bandwidth asked for is taken before it runs
def _byQuadrature(fun, CS, SS, bandwidth, real, antipodal, scheme="ClenshawCurtis"):
  L0 = getMTEXpref("defaultSO3Bandwidth") if bandwidth is None else int(bandwidth)
  L = bandwidthFor(L0, CS, SS)
  g = quadratureSO3Grid(L, scheme, CS, SS)
  # where a 2-fold axis maps half the grid onto the other, the callable sees that half only
  half = g.halfNodes()
  values = np.asarray(fun(g.nodes()) if half is None else g.fromHalf(fun(half)))
  # a function of several values, one row per node: a list of functions, one per column
  fhat = _perColumn(lambda x: wignerSeriesAdjoint(g, x, L)[:deg2dim(L0 + 1)], values, len(g))
  return fhat, (values.dtype.kind != "c") if real is None else real


__all__ = ["SO3FunHarmonic"]
