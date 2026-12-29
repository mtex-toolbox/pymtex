# functions given by values at scattered nodes, evaluated by moving least squares (MATLAB S2FunMLS,
# SO3FunMLS and their base MLSFun)
#
#   sF = S2FunMLS(v, values)                          a function on the sphere
#   SO3F = SO3FunMLS(ori, values)                     a function on SO(3)
#   SO3F = SO3FunMLS(ori, values, degree=3, oF=5)     the degree of the local polynomials, the nodes per unknown
#   sF = S2FunMLS(fun, resolution=5*degree)           another function sampled at the nodes of a grid
#   values, fits = sF.eval(v, withInfo=True)          and how good the local fits are
#
# At every point a polynomial is fitted to the values at the nodes near it by weighted least
# squares, and its value there is the value of the function. The fits are those of mlskernels.py.
# There a direction is a point of the sphere in R^3 and a rotation the two unit quaternions in
# R^4 that stand for it, half the rotation angle the angle between points. A symmetric function has
# its values at every image of a node, so all images near the fundamental region are nodes.
from __future__ import annotations

from typing import TYPE_CHECKING
import copy
import math
import warnings
from collections import namedtuple

import numpy as np

from ..geometry.arguments import asFunction
from ..geometry.display import aligned, frameLabel, framesLabel
from ..geometry.kernels import qconj, qmul
from ..geometry.orientation import orientation
from ..geometry.quaternion import quaternion, rotation
from ..geometry.session import getMTEXpref
from ..geometry.symreduce import closestToRef, functionGroups
from ..geometry.units import degree as DEGREE
from ..geometry.vector3d import vector3d
from .funops import _oneRotation, _rotatedFrame
from .handles import S2FunHandle, SO3FunGeneric, _S2Direct
from .harmonics import dim2deg
from .mlskernels import (AMPLIFICATION, LEBESGUE, NODES, REGULARISED, SINGULAR, TOO_FEW, TRUNCATED, Cloud,
                         interpolatingFits, localFits, orbit)
from .rbf import _framesAmong, _rotationsFor
from .s2fun import S2FunHarmonic
from .so3fun import SO3FunHarmonic

MARGIN = 1.10                 # a support reaches a little beyond its farthest node
SMOOTHING_NODES = 20          # the nodes of the auxiliary grid one support radius is the mean of
AUXILIARY = 10_000, 200_000   # the least and the most nodes of that grid
SAME_NODE = 1e-3 * DEGREE     # nodes this close are one

MLSFits = namedtuple("MLSFits", ["numNodes", "delta", "amplification", "regularisedAmplification", "LebesgueConstant"])

_wendlandC2 = lambda t: (1 - t) ** 4 * (4 * t + 1)
_wendlandC6 = lambda t: (1 - t) ** 8 * (((32 * t + 25) * t + 8) * t + 1)
# the weight functions by name, of the distance over the support radius, between 0 and 1
WEIGHTS = {"hat": lambda t: 1 - t, "squared hat": lambda t: (1 - t) ** 2, "indicator": np.ones_like, "const": np.ones_like,
           "cos": lambda t: (1 + np.cos(np.pi * t)) / 2, "c1hat": lambda t: (1 - t ** 2) ** 2,
           "plateau": lambda t: 1 - (lambda x: x ** 2 * (3 - 2 * x))(np.clip((t - 0.6) / 0.4, 0, 1)),
           "wendland": _wendlandC2, "wendlandc6": _wendlandC6, "wendlandsquared": lambda t: _wendlandC2(t) ** 2,
           "wendlandc6squared": lambda t: _wendlandC6(t) ** 2}


# the share of the sphere S^d within the angle rho of a point, and the angle that has a given share
def _capShare(d, rho):
  return (1 - np.cos(rho)) / 2 if d == 2 else (rho - np.sin(rho) * np.cos(rho)) / np.pi


def _capAngle(d, share):
  low, high = 0.0, np.pi
  for _ in range(60):
    mid = (low + high) / 2
    low, high = (mid, high) if _capShare(d, mid) < share else (low, mid)
  return high


class _Nodes:
  """points on the sphere S^d with their images under a symmetry, for searches around centres in its
  fundamental region: images(points, reach) gives all images within the angle reach of the region
  with the point each belongs to, total counts all of them on the sphere, full is the largest reach"""

  def __init__(self, points, images, total, full):
    self.points, self.images, self.total, self.full = points, images, total, full
    self.d, self.reach, self.side, self.cloud = points.shape[1] - 1, 0.0, np.inf, None

  def angle(self, count):
    """the angle that holds this many of the points if they are evenly spread"""
    return min(_capAngle(self.d, count / self.total), self.full)

  def upTo(self, reach, side=np.inf):
    """the images up to the reach at least, in cells of the side at most"""
    if self.cloud is None or reach > self.reach or side < self.side / 8:
      self.reach, self.side = min(max(1.1 * reach, self.reach), self.full), min(side, self.side)
      self.cloud = Cloud(*self.images(self.points, self.reach), min(self.side, 1.0))
    return self.cloud

  # what is found around every centre, among the images of a growing neighbourhood of the region until none is NaN
  def _around(self, C, guess, find):
    out, reach = np.full(len(C), np.nan), max(self.reach, 1.5 * guess)
    while True:
      todo = np.isnan(out)
      cloud = self.upTo(reach, 0.4 * guess)
      complete = self.reach >= self.full
      out[todo] = find(cloud, C[todo], guess, np.pi if complete else self.reach)
      if complete or not np.isnan(out).any():
        return out
      reach = 1.7 * self.reach

  def nth(self, C, k):
    """the angle to the k-th nearest image of every centre"""
    return np.fmin(self._around(C, self.angle(1.2 * k), lambda cloud, *args: cloud.nth(args[0], k, *args[1:])), self.full)

  def volumes(self, C):
    """the volumes of the Voronoi cells of centres that are images themselves"""
    return self._around(C, self.angle(40), Cloud.volumes)


# chi0, the amplification of the fits to evenly spread nodes with weights w, the median over 250 centres. It
# depends on the ansatz, the number of nodes and w only, so it is found once
_BASELINE = {}


def _baseline(d, L, nn, weight, w):
  key = d, L, nn, weight
  if key not in _BASELINE:
    from ..geometry.grids.fibonacci import fibonacciS2Grid
    from ..geometry.grids.superfibonacci import _superfib
    n = max(4000, 8 * nn)
    P = fibonacciS2Grid(n).data if d == 2 else _superfib(n)
    P = P if d == 2 else np.concatenate([P, -P])
    nodes = _Nodes(P, lambda p, reach: (p, np.arange(len(p))), len(P), np.pi)
    C = np.random.default_rng(1741 + 97 * L).standard_normal((250, d + 1))
    C /= np.linalg.norm(C, axis=1)[:, None]
    rho = MARGIN * nodes.nth(C, nn)
    _, info, _ = localFits(nodes.upTo(rho.max()), C, rho, np.ones(len(P)), np.zeros((len(P), 1)), w, L, tangent=True, cap=nn)
    _BASELINE[key] = max(float(np.median(info[:, AMPLIFICATION])), 1.0)
  return _BASELINE[key]


class _MLSFun:
  """what S2FunMLS and SO3FunMLS share: the options, the fits, and the arithmetic of the values. A class says
  how points become points of the sphere S^d, _d, and by which factor angles exceed those there, _scale"""
  __array_ufunc__ = None

  def __init__(self, nodes, values=None, *frames, degree=4, oF=4, delta=0.0, weight="wendland", tangent=False,
               regularise=None, minCond=None, maxCond=None, targetCond=None, useSmoothDelta=True, candidateFactor=2,
               useVoronoiWeights=True, detectOutliers=False, outlierDetectionRange=None, subsample=False,
               resolution=5 * DEGREE):
    if not isinstance(nodes, (vector3d, quaternion)):
      # another function, sampled at the nodes given or on a grid
      fun, nodes = nodes, self._grid(nodes, frames, resolution) if values is None else values
      values = asFunction(fun)(nodes)
    points = self._nodesFrom(nodes, frames)
    values = np.asarray(values)
    k = len(nodes.shape) if values.shape[:len(nodes.shape)] == nodes.shape else 1
    if math.prod(values.shape[:k]) != len(points):
      raise ValueError(f"{len(points)} nodes need as many values, or as many rows of them, not an array of the shape {values.shape}")
    values = values.reshape((len(points),) + values.shape[k:])
    self.degree, self.oF, self.delta, self.weight, self.tangent = int(degree), oF, float(delta), weight, bool(tangent)
    self.regularise = not subsample and self.degree > 0 if regularise is None else bool(regularise) and self.degree > 0
    self.minCond, self.maxCond, self.targetCond = minCond, maxCond, targetCond
    self.useSmoothDelta, self.candidateFactor = bool(useSmoothDelta), max(candidateFactor, 1)
    self.useVoronoiWeights, self.detectOutliers, self.subsample = bool(useVoronoiWeights), bool(detectOutliers), bool(subsample)
    self.outlierDetectionRange = outlierDetectionRange or max(int(0.7 * self.dim + 0.5), self._d + 1)
    self._store = {}
    known = np.isfinite(points).all(axis=1) & np.isfinite(values.reshape(len(values), -1)).all(axis=1)
    self._points, self.values = self._distinct(points[known], values[known])
    if 2 * self.nn > len(self._points):
      raise ValueError(f"{len(self._points)} nodes are too few for local polynomials of degree {self.degree} "
                       f"fitted to {self.nn} nodes each")

  # nodes closer than SAME_NODE become one, with the mean of the values
  def _distinct(self, points, values):
    if len(points) < 2:
      return points, values
    nodes = self._images(points)
    # in the cells the supports are searched in
    nodes.upTo(1.5 * nodes.angle(self.nn), 0.4 * nodes.angle(self.nn))
    if nodes.nth(self._centres(points), 2).min() > SAME_NODE / self._scale:
      self._store["nodes"] = self._symmetry(), nodes
      return points, values
    cloud = nodes.upTo(SAME_NODE)
    pairs = cloud.who[cloud.tree.query_pairs(SAME_NODE / self._scale, output_type="ndarray")]
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if not len(pairs):
      return points, values
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components
    from .kernels import _groupSums
    _, group = connected_components(coo_array((np.ones(len(pairs)), pairs.T), shape=(len(points),) * 2), directed=False)
    _, first, group = np.unique(group, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))
    warnings.warn(f"{len(points) - len(first)} nodes coincide with others and were merged, their values averaged", stacklevel=4)
    mean = _groupSums(order[group], values.reshape(len(points), -1), len(first)) / np.bincount(order[group])[:, None]
    return points[np.sort(first)], mean.reshape((len(first),) + values.shape[1:])

  # ------------------------------------------------------------------ properties

  @property
  def shape(self):
    """the shape of a list of functions, () for one"""
    return self.values.shape[1:]

  def __len__(self):
    return int(np.prod(self.shape))

  def __getitem__(self, idx):
    if not self.shape:
      raise TypeError("a single function has no elements to index")
    return self._withValues(self.values[(slice(None),) + (idx if isinstance(idx, tuple) else (idx,))])

  @property
  def dim(self):
    """the dimension of the ansatz space, the unknowns of a local fit"""
    return math.comb(self.degree + self._d, self._d)

  @property
  def nn(self):
    """the nodes a local fit is made for, the oversampling factor times the unknowns"""
    return math.ceil(self.dim * self.oF)

  @property
  def isReal(self):
    """whether the values are real"""
    return not np.iscomplexobj(self.values)

  @property
  def outlierIndicators(self):
    """how far the value of every node is from the median of the values of the nodes around it, in units of
    their median absolute deviation and less one, zero at the least; one column per function"""
    k = min(self.outlierDetectionRange, len(self._points))
    nodes, centres = self._nodes(), self._centres(self._points)
    cloud = nodes.upTo(nodes.nth(centres, k).max())
    near = cloud.who[cloud.tree.query(centres, k=k)[1]].reshape(-1, k)
    F, median = self.values.reshape(len(near), -1), lambda v: np.median(v, axis=1)
    out = np.empty(F.shape)
    for j, f in enumerate(F.T):
      v = f[near]
      m = median(v.real) + 1j * median(v.imag) if np.iscomplexobj(v) else median(v)
      mad, d = median(np.abs(v - m[:, None])), np.abs(f - m)
      # where the values around are constant every deviation is large
      flat = mad < 1e-2 * median(np.abs(v)) + 1e-6
      out[:, j] = np.maximum(np.where(flat, 100 * d, d / np.where(flat, 1.0, mad)) - 1, 0)
    return out

  @property
  def separationDistance(self):
    """the smallest distance of two nodes, MATLAB's separation_distance"""
    return self._scale * float(self._nodes().nth(self._centres(self._points), 2).min())

  @property
  def fillDistance(self):
    """the largest distance of any point to the nearest node, taken over an even grid; MATLAB's
    fill_distance"""
    return self._scale * float(self._nodes().nth(self._centres(self._evenly(20 * len(self._points)).points), 1).max())

  def computeDelta(self):
    """the support radius that holds nn nodes where the nodes are evenly spread; MATLAB's compute_delta

      sF.delta = sF.computeDelta()    # supports of one size instead of one number of nodes"""
    return self._scale * self._nodes().angle(self.nn)

  # ------------------------------------------------------------------ the geometry of the nodes, found when asked for

  # what depends on the key only, shared by all functions on these nodes
  def _kept(self, name, key, make):
    if self._store.get(name, (None,))[0] != key:
      self._store[name] = key, make()
    return self._store[name][1]

  def _nodes(self):
    return self._kept("nodes", self._symmetry(), lambda: self._images(self._points))

  # the auxiliary grid with the angle to the nn-th node, to the power d, which goes with the inverse of
  # the density of the nodes and so is smoother than the angle. The grid resolves the smallest supports
  def _auxiliary(self):
    nodes, nn = self._nodes(), self.nn
    probe = np.unique(np.round(np.linspace(0, len(self._points) - 1, min(len(self._points), 2000))).astype(int))
    near = nodes.nth(self._centres(self._points[probe]), nn + 1)
    share = _capShare(self._d, np.quantile(near, 0.01)) * nodes.total / len(self._points)
    count = min(max(1000 * math.ceil(SMOOTHING_NODES / share / 1000), AUXILIARY[0]), AUXILIARY[1])
    grid = self._evenly(count)
    return grid, nodes.nth(self._centres(grid.points), nn)[:, None] ** self._d

  # the angle of the support of every centre, the most nodes taken and the fewest that will do
  def _support(self, C):
    nodes = self._nodes()
    if self.delta > 0:
      return np.full(len(C), min(self.delta / self._scale, nodes.full)), None, self.dim + (self.degree > 0)
    if not self.useSmoothDelta:
      return MARGIN * nodes.nth(C, self.nn), self.nn, self.dim
    grid, power = self._kept("auxiliary", (self._symmetry(), self.nn), self._auxiliary)
    r = grid.angle(SMOOTHING_NODES)
    cloud = grid.upTo(r, 0.7 * r)
    mean = localFits(cloud, C, np.full(len(C), r), np.ones(len(cloud.who)), power, _wendlandC2, 0)[0][:, 0]
    # no node of the grid within its support
    gap = np.isnan(mean)
    if gap.any():
      mean[gap] = nodes.nth(C[gap], self.nn) ** self._d
    return MARGIN * mean ** (1 / self._d), math.ceil(self.nn * self.candidateFactor), self.dim

  def _weightFunction(self):
    if callable(asFunction(self.weight)):
      return asFunction(self.weight)
    name = self.weight.lower()
    if name == "auto":
      # a Wendland function that localises with the degree
      a, b = max(1.0, 2 - (self.degree - 1) / 3), 1 + max(self.degree - 2, 0) / 3
      return lambda t: _wendlandC6(t ** a) ** b
    if name not in WEIGHTS:
      raise ValueError(f"unknown weight function {self.weight!r}, choose a function or one of auto, " + ", ".join(WEIGHTS))
    return WEIGHTS[name]

  # the amplification from which a fit is regularised, where that is complete, and what is reached then
  def _limits(self):
    if not self.regularise:
      return None
    given = self.minCond, self.maxCond
    chi0 = 1.0 if None not in given else _baseline(self._d, self.degree, self.nn, self.weight, self._weightFunction())
    on = 10 * chi0 if self.minCond is None else self.minCond
    full = 1000 * chi0 if self.maxCond is None else self.maxCond
    target = on if self.targetCond is None else self.targetCond
    if not 1 <= target <= on < full:
      raise ValueError("the thresholds of the regularisation satisfy 1 <= targetCond <= minCond < maxCond")
    return on, full, target

  # ------------------------------------------------------------------ evaluation

  def eval(self, x, withInfo=False):
    """the values at the points x, one local fit for each

      values = f.eval(x)
      values, fits = f.eval(x, withInfo=True)

    Input
      x - vector3d for a function on the sphere, orientation or rotation for one on SO(3)
    Output
      values - array of the shape of x, followed by the shape of a list of functions
      fits - the local fits, arrays of the shape of x: numNodes the nodes in the support of radius
          delta, amplification how much more than their mean the fit amplifies noise in the values,
          regularisedAmplification that after the regularisation, LebesgueConstant the sum of
          the absolute weights of the values
    Keywords
      withInfo - also return the local fits, MATLAB's second and third output
    See also
      S2FunMLS, SO3FunMLS"""
    x, C = self._pointsOf(x)
    finite = np.isfinite(C).all(axis=1)
    F = self.values.reshape(len(self.values), -1)
    complex_ = np.iscomplexobj(F)
    F = np.ascontiguousarray(F).view(float) if complex_ else np.ascontiguousarray(F, dtype=float)
    vals, fits = np.full((len(C), F.shape[1]), np.nan), np.full((len(C), 5), np.nan)
    if finite.any():
      vals[finite], fits[finite] = self._fit(self._centres(C[finite]), F)
    vals = vals.view(complex) if complex_ else vals
    vals = vals.reshape(x.shape + self.shape)
    return (vals, MLSFits(*(fits[:, k].reshape(x.shape) for k in range(5)))) if withInfo else vals

  # the values and the fits at centres in the fundamental region
  def _fit(self, C, F):
    nodes, w = self._nodes(), self._weightFunction()
    rho, cap, need = self._support(C)
    volume = self._kept("volumes", self._symmetry(), self._cells) if self.useVoronoiWeights else np.ones(len(F))
    outliers = np.exp(-self.outlierIndicators) if self.detectOutliers and not self.subsample else np.ones((1, 1))
    vals, info = np.empty((len(C), F.shape[1])), np.empty((len(C), 5))
    todo, enlarged, truncated, undetermined = np.arange(len(C)), None, False, 0
    while len(todo):
      cloud = nodes.upTo(min(rho[todo].max(), nodes.full), 0.4 * np.median(rho))
      if self.subsample:
        fits = [interpolatingFits(cloud, C[todo], rho[todo], F, w, self.degree, tangent=self.tangent, cap=cap)]
      else:
        # every function has its own outliers
        fits = [localFits(cloud, C[todo], rho[todo], (volume * u)[cloud.who], np.ascontiguousarray(f), w, self.degree,
                          tangent=self.tangent or self.regularise, limits=self._limits(), cap=cap, need=need)
                for u, f in zip(outliers.T, np.split(F, outliers.shape[1], axis=1))]
      vals[todo], info[todo] = np.concatenate([v for v, _, _ in fits], axis=1), fits[0][1]
      state = np.bitwise_or.reduce([s for _, _, s in fits])
      truncated = truncated or self.useSmoothDelta and (state & TRUNCATED).any()
      undetermined += np.count_nonzero(state & SINGULAR)
      # supports with too few nodes grow until they hold enough
      todo = todo[(state & TOO_FEW > 0) & (rho[todo] < nodes.full)]
      enlarged = len(todo) if enlarged is None else enlarged
      if len(todo):
        rho[todo] = np.maximum(1.1 * rho[todo], MARGIN * nodes.nth(C[todo], need))
    if enlarged:
      warnings.warn(f"the support of {enlarged} points held too few nodes for a fit and was enlarged", stacklevel=3)
    if undetermined:
      warnings.warn(f"the nodes around {undetermined} points do not determine the polynomial; use regularise=True", stacklevel=3)
    if truncated:
      warnings.warn("some supports hold more nodes than are used; raise candidateFactor to use more", stacklevel=3)
    return vals, np.column_stack([info[:, NODES], self._scale * rho, info[:, AMPLIFICATION], info[:, REGULARISED], info[:, LEBESGUE]])

  # ------------------------------------------------------------------ arithmetic

  @classmethod
  def interpolate(cls, nodes, values, *frames, **options):
    """the moving least squares function through values at nodes, the constructor under MATLAB's name"""
    return cls(nodes, values, *frames, **options)

  # the function of other values at the same nodes, which shares what is known of their geometry
  def _withValues(self, values):
    f = copy.copy(self)
    f.values = values
    return f

  # the values of the operand at the nodes, None for one that has none there
  def _atNodes(self, g):
    if isinstance(g, (int, float, complex, np.number)):
      return g
    if isinstance(g, type(self)) and g._symmetry() == self._symmetry() and np.array_equal(g._points, self._points):
      return g.values
    return None

  def __neg__(self):
    return self._withValues(-self.values)

  def __add__(self, g):
    v = self._atNodes(g)
    return super().__add__(g) if v is None else self._withValues(self.values + v)

  __radd__ = __add__

  def __sub__(self, g):
    return self + (-1) * g

  def __rsub__(self, g):
    return (-1) * self + g

  def __mul__(self, g):
    v = self._atNodes(g)
    return self._product(g) if v is None else self._withValues(self.values * v)

  __rmul__ = __mul__

  def __truediv__(self, g):
    v = self._atNodes(g)
    return super().__truediv__(g) if v is None else self._withValues(self.values / v)

  def __rtruediv__(self, g):
    return self._withValues(g / self.values)

  def conj(self):
    """the complex conjugate"""
    return self._withValues(np.conj(self.values))

  def __repr__(self):
    lines = [f"{type(self).__name__}{self._frameText()}"] + ([f"  size: {self.shape}"] if self.shape else [])
    search = f"within {self.delta / DEGREE:.3g} degree" if self.delta else f"the nearest {self.nn}"
    lines += [f"  nodes: {len(self._points)}", f"  degree: {self.degree}", f"  fitted to: {search}",
              f"  weight: {self.weight if isinstance(self.weight, str) else getattr(self.weight, '__name__', 'function')}"]
    lines += [f"  {name}: true" for name in ("antipodal", "detectOutliers", "subsample") if getattr(self, name)]
    return aligned("\n".join(lines))


# ------------------------------------------------------------------ on the sphere
class S2FunMLS(_MLSFun, _S2Direct):
  """a function on the sphere given by values at scattered directions, evaluated by moving least squares

    sF = S2FunMLS(v, values)                          # through values at the directions v
    sF = S2FunMLS(v, values, degree=3, oF=5)          # cubic polynomials, five nodes per unknown
    sF = S2FunMLS(v, values, delta=10*degree)         # all nodes within ten degrees
    sF = S2FunMLS(fun, resolution=5*degree)           # another function sampled on a grid
    sF = S2FunMLS(fun, v)                             # or at the directions v
    values, fits = sF.eval(v, withInfo=True)          # and how good the local fits are

  At every direction a polynomial is fitted to the values at the nodes near it, by least squares
  with weights that decrease with the distance, and its value there is the value of the
  function. It follows scattered and noisy values without solving a global system, and adapts to the
  density of the nodes. Where the nodes surround a direction badly, at a gap or at the edge of the
  data, the fit would amplify the noise in the values, and the higher degrees are damped by as much as
  keeps the amplification bounded. With regularise=False the function reproduces every homogeneous
  polynomial of the degree. Nodes and values that are NaN are left out.

  Numbers, and functions on the same nodes, act on the values at the nodes, so f * g is the
  fit of the products rather than the product of the fits. Crystal directions are taken as they
  are; the function does not use the symmetry of their frame. MATLAB's S2FunMLS has the options
  monomials and centered besides, which choose another basis of the same polynomials and so leave the
  function as it is.

  Input
    nodes - vector3d, axes if antipodal, or a function of directions
    values - one value per node, or one row for several functions; the nodes when a function is given
  Output
    sF - S2FunMLS
  Keywords
    degree - the degree of the local polynomials
    oF - the oversampling factor, the nodes of a fit per unknown
    delta - the radius of the supports in radians; 0 for one that follows the density of the nodes
    weight - the weight function of the distance over the radius, a callable on [0, 1] or 'wendland',
        'wendlandC6', their squares 'wendlandSquared' and 'wendlandC6Squared', 'hat', 'squared hat',
        'cos', 'c1hat', 'plateau', 'const' or 'auto', which localises with the degree
    regularise - bound the amplification of noise, MATLAB's regularize
    minCond - the amplification, relative to a mean, from which a fit is regularised, 10 times that
        of evenly spread nodes by default, MATLAB's mincond
    maxCond - the amplification at which the regularisation is complete, 1000 times that of evenly
        spread nodes by default, MATLAB's maxcond
    targetCond - the amplification reached then, minCond by default, MATLAB's targetcond
    tangent - polynomials in the coordinates of the tangent plane only, always so when regularised
    useSmoothDelta - let the radius vary smoothly, False for exactly the nearest nodes
    candidateFactor - how many times the nodes asked for a support may hold
    useVoronoiWeights - weigh the nodes by the area each stands for, MATLAB's use_vor_weights
    detectOutliers - lower the weight of values far from the median around them
    outlierDetectionRange - the number of nodes that median is taken over
    subsample - fit through as few nodes as possible, chosen for the smallest Lebesgue constant; slow
    resolution - of the grid a function is sampled on
  Properties
    nodes - the directions, coinciding ones merged
    values - the values, one row per node
    dim, nn - the unknowns of a local fit and the nodes it is made for
    fillDistance, separationDistance - the largest gap between the nodes and the smallest distance of two
  References
    H. Wendland, Scattered Data Approximation, Cambridge University Press, 2005, chapters 3 and 4
  See also
    SO3FunMLS, S2FunHarmonic.interpolate, S2FunTri, vector3d.interp"""
  _d, _scale = 2, 1.0

  @staticmethod
  def _grid(fun, frames, resolution):
    from ..geometry.grids.s2grid import equispacedS2Grid
    frame = frames[0] if frames else getattr(fun, "frame", None)
    return equispacedS2Grid(resolution=resolution, antipodal=bool(getattr(fun, "antipodal", False)), frame=frame)

  def _nodesFrom(self, nodes, frames):
    self.frame, self.antipodal = frames[0] if frames else nodes.frame, bool(nodes.antipodal)
    return nodes.normalize().data.reshape(-1, 3).astype(float)

  def _pointsOf(self, x):
    v = self._vectorsFor(x)
    return v, v.data.reshape(-1, 3).astype(float)

  @property
  def nodes(self):
    """the directions the values are given at"""
    return vector3d(self._points, frame=self.frame, antipodal=self.antipodal)

  @property
  def CS(self):
    """the frame of the function, MATLAB's sF.CS"""
    return self.frame

  @property
  def bandwidth(self):
    """the bandwidth of the harmonic form, which has about as many coefficients as there are nodes"""
    return min(max(round(math.sqrt(len(self._points) * (1 + self.isReal)) - 1), 0), getMTEXpref("maxS2Bandwidth"))

  def _symmetry(self):
    return self.antipodal

  def _centres(self, C):
    return C

  def _images(self, points):
    if not self.antipodal:
      return _Nodes(points, lambda p, reach: (p, np.arange(len(p))), len(points), np.pi)
    return _Nodes(points, lambda p, reach: (np.concatenate([p, -p]), np.tile(np.arange(len(p)), 2)), 2 * len(points), np.pi)

  def _evenly(self, count):
    from ..geometry.grids.fibonacci import fibonacciS2Grid
    points = fibonacciS2Grid(count * (1 + self.antipodal)).data.reshape(-1, 3)
    return _Nodes(points, lambda p, reach: (p, np.arange(len(p))), len(points), np.pi)

  def _cells(self):
    from ..geometry.hull import _cellAreas
    areas = self._nodes().volumes(self._points)
    if np.isfinite(areas).all():
      return areas
    # some cells are wider than a half sphere; Qhull refuses points in a plane, which weigh the same
    try:
      return _cellAreas(np.concatenate([self._points, -self._points]) if self.antipodal else self._points)[:len(self._points)]
    except (RuntimeError, ValueError):
      return np.ones(len(self._points))

  def _harmonicS2(self, bandwidth=None):
    L = self.bandwidth if bandwidth is None else int(bandwidth)
    return S2FunHarmonic(self.eval, self.frame, bandwidth=L, antipodal=self.antipodal, real=self.isReal)

  def _product(self, g):
    if g.frame is not self.frame:
      raise ValueError("the functions live in different frames")
    return S2FunHandle(lambda v: self.eval(v) * g.eval(v), self.frame, bandwidth=max(self.bandwidth, g.bandwidth),
                       antipodal=self.antipodal and g.antipodal, real=self.isReal and g.isReal, symmetrise=False)

  def mean(self):
    """the mean over the sphere, through the harmonic form"""
    return S2FunHarmonic(self).mean()

  def sum(self, axis=None):
    """the surface integral, 4 pi times the mean, or with an axis the sum of the functions along it"""
    return super().sum() if axis is None else self._withValues(self.values.sum(axis=axis + 1))

  def rotate(self, r):
    """the function rotated by r, by its nodes

      sF = sF.rotate(r)

    Input
      r - rotation, or an orientation, which takes the function into its specimen frame
    Output
      sF - S2FunMLS
    See also
      S2FunHarmonic.rotate"""
    f = copy.copy(self)
    if isinstance(r, orientation):
      if self.frame is not None and r.CS is not self.frame:
        raise ValueError("the orientation maps out of the frame of the function")
      f.frame, rot = r.SS, _oneRotation(rotation(r))
    else:
      rot = _oneRotation(r)
      f.frame = None if self.frame is None else _rotatedFrame(self.frame, rot)
    f._points, f._store = (rot * vector3d(self._points)).data.reshape(-1, 3), {}
    return f

  def _frameText(self):
    return "" if self.frame is None else f" ({frameLabel(self.frame)})"

  # declared for the editor: the methods other modules attach (tools/staticapi.py)
  if TYPE_CHECKING:
    from .characteristics import max_ as max, min_ as min, entropy, textureIndex, discreteSample, volume
    from .discrepancy import discrepancy
    from ..analysis.optimalsample import optimalSample
    from ..plotting.sphericalplot import plot, contourf, contour, pcolor
    from ..plotting.kernelplot import plotSpectrum


# ------------------------------------------------------------------ on SO(3)
class SO3FunMLS(_MLSFun, SO3FunGeneric):
  """a function on SO(3) given by values at scattered orientations, evaluated by moving least squares

    SO3F = SO3FunMLS(ori, values)                     # through values at the orientations ori
    SO3F = SO3FunMLS(ori, values, degree=3, oF=5)     # cubic polynomials, five nodes per unknown
    SO3F = SO3FunMLS(ori, values, delta=10*degree)    # all nodes within ten degrees
    SO3F = SO3FunMLS(odf, resolution=5*degree)        # another function sampled on a grid
    SO3F = SO3FunMLS(odf, ori)                        # or at the orientations ori
    values, fits = SO3F.eval(ori, withInfo=True)      # and how good the local fits are

  At every orientation a polynomial is fitted to the values at the nodes near it, by least squares
  with weights that decrease with the distance, and its value there is the value of the
  function. Every node is taken with all its symmetrically equivalent orientations, so the function
  has the symmetries of the frames of its nodes, and exchange symmetry if they are antipodal. Where the
  nodes surround an orientation badly the higher degrees are damped by as much as keeps the
  amplification of the noise in the values bounded. Nodes and values that are NaN are left out.

  Numbers, and functions on the same nodes, act on the values at the nodes, so f * g is the
  fit of the products rather than the product of the fits. MATLAB's SO3FunMLS has the options monomials
  and centered besides, which choose another basis of the same polynomials and so leave the
  function as it is.

  Input
    nodes - orientation, or a function on SO(3)
    values - one value per node, or one row for several functions; the nodes when a function is given
    frames - the crystal and the specimen frame, for nodes that are rotations
  Output
    SO3F - SO3FunMLS
  Keywords
    degree - the degree of the local polynomials
    oF - the oversampling factor, the nodes of a fit per unknown
    delta - the radius of the supports in radians; 0 for one that follows the density of the nodes
    weight - the weight function of the distance over the radius, a name or a callable on [0, 1], see S2FunMLS
    regularise - bound the amplification of noise, MATLAB's regularize
    minCond - the amplification from which a fit is regularised, see S2FunMLS
    maxCond - the amplification at which the regularisation is complete
    targetCond - the amplification reached then, minCond by default
    tangent - polynomials in the coordinates of the tangent space only, always so when regularised
    useSmoothDelta - let the radius vary smoothly, False for exactly the nearest nodes
    candidateFactor - how many times the nodes asked for a support may hold
    useVoronoiWeights - weigh the nodes by the volume each stands for, MATLAB's use_vor_weights
    detectOutliers - lower the weight of values far from the median around them
    outlierDetectionRange - the number of nodes that median is taken over
    subsample - fit through as few nodes as possible, chosen for the smallest Lebesgue constant; slow
    resolution - of the grid a function is sampled on
  Properties
    nodes - the orientations, coinciding ones merged
    values - the values, one row per node
    dim, nn - the unknowns of a local fit and the nodes it is made for
    fillDistance, separationDistance - the largest gap between the nodes and the smallest distance of two
  References
    H. Wendland, Scattered Data Approximation, Cambridge University Press, 2005, chapters 3 and 4
  See also
    S2FunMLS, SO3FunHarmonic, SO3FunRBF.interpolate"""
  _d, _scale = 3, 2.0

  @staticmethod
  def _grid(fun, frames, resolution):
    from ..geometry.grids.so3grid import equispacedSO3Grid
    CS, SS = _framesAmong(frames) if frames else (fun.CS, fun.SS)
    return equispacedSO3Grid(CS, SS, resolution=resolution)

  def _nodesFrom(self, nodes, frames):
    self.CS, self.SS = _framesAmong(frames) if frames else (nodes.CS, nodes.SS)
    self.antipodal = bool(getattr(nodes, "antipodal", False))
    return rotation(nodes).data.reshape(-1, 4).astype(float)

  def _pointsOf(self, x):
    r = _rotationsFor(self, x)
    return r, r.data.reshape(-1, 4).astype(float)

  @property
  def nodes(self):
    """the orientations the values are given at"""
    return orientation._fromRotation(self._points, (self.CS, self.SS), self.antipodal)

  @property
  def bandwidth(self):
    """the bandwidth of the harmonic form, which has about as many coefficients as there are nodes, the
    symmetrically equivalent ones among them"""
    L, R = functionGroups(self.CS, self.SS)
    return min(dim2deg(len(self._points) * len(L) * len(R) * (1 + self.isReal)), getMTEXpref("maxSO3Bandwidth"))

  def _symmetry(self):
    return self.CS, self.SS, self.antipodal

  def _centres(self, C):
    return closestToRef(C, np.array([[1.0, 0, 0, 0]]), *functionGroups(self.CS, self.SS), exchange=self.antipodal)

  def _images(self, points):
    L, R = functionGroups(self.CS, self.SS)
    total = 2 * len(points) * len(L) * len(R) * (1 + self.antipodal)
    return _Nodes(points, lambda p, reach: orbit(p, L, R, self.antipodal, reach), total, np.pi / 2)

  # as many rotations of all of SO(3), whose images cover it as many times as there are symmetries
  def _evenly(self, count):
    from ..geometry.grids.superfibonacci import _superfib
    return self._images(_superfib(count))

  def _cells(self):
    return self._nodes().volumes(self._centres(self._points))

  def _product(self, g):
    return SO3FunHarmonic(self) * g

  def sum(self, axis=None):
    """the integral over orientation space, 8 pi^2 times the mean, or with an axis the sum of the
    functions along it"""
    return 8 * np.pi ** 2 * self.mean() if axis is None else self._withValues(self.values.sum(axis=axis + 1))

  # the function of other nodes in other frames
  def _withNodes(self, points, CS, SS, values=None):
    f = copy.copy(self)
    f._points, f.CS, f.SS, f._store = points, CS, SS, {}
    f.values = self.values if values is None else values
    f.antipodal = self.antipodal and CS is SS
    return f

  def rotate(self, r, side="left"):
    """the function rotated by r from the left or the right, by its nodes; MATLAB's rotate

      SO3F = SO3F.rotate(r)                 # rotated in specimen coordinates
      SO3F = SO3F.rotate(r, side='right')   # rotated in crystal coordinates

    Where the rotation breaks the symmetry of a frame the equivalent nodes become nodes of
    their own.

    Input
      SO3F - SO3FunMLS
      r - rotation, or an orientation, which takes the function into its other frame
    Output
      SO3F - SO3FunMLS
    Keywords
      side - 'left', the specimen side, or 'right', the crystal side, as MATLAB's flag 'right'
    See also
      SO3FunHarmonic.rotate, SO3FunRBF.rotate"""
    left = side == "left"
    frame = self.SS if left else self.CS
    if isinstance(r, orientation):
      if (r.CS if left else r.SS) is not frame:
        raise ValueError("the orientation does not start at the frame of the function")
      rot, new = _oneRotation(rotation(r)), r.SS if left else r.CS
    else:
      rot = _oneRotation(r)
      new = _rotatedFrame(frame, rot)
    q, values, G = self._points, self.values, functionGroups(self.CS, self.SS)[0 if left else 1]
    if len(G) > 1 and new.sym is not frame.sym:
      q = (qmul(G[:, None], q[None]) if left else qmul(q[None], G[:, None])).reshape(-1, 4)
      values = np.tile(values, (len(G),) + (1,) * (values.ndim - 1))
    q = qmul(rot.data[None], q) if left else qmul(q, rot.data[None])
    return self._withNodes(q, *((self.CS, new) if left else (new, self.SS)), values)

  def inv(self):
    """the function of the inverse orientations, g(r) = f(inv(r)); MATLAB's inv"""
    return self if self.antipodal else self._withNodes(qconj(self._points), self.SS, self.CS)

  def _frameText(self):
    return f" ({framesLabel(self.CS, self.SS)})"


__all__ = ["S2FunMLS", "SO3FunMLS"]
