# kernel density estimation of real valued data (MATLAB calcDensity on doubles, Gaussian;
# the extern kde1d and kdeN of Botev, Grotowski and Kroese)
#
#   f = Gaussian(m, delta);  f(x) = Gaussian(m, delta, x)   exp(-(x-m)^2/delta^2) / (delta sqrt(pi))
#   f = calcDensity(x, range=[lo, hi])           one dimension, the diffusion estimator
#   f = calcDensity(np.column_stack([x, y]), range=[[x0, y0], [x1, y1]])   d dimensions, the EM mixture
#   f.eval(x), f.eval(xGrid, yGrid), f.bandwidth  the density as an interpolant on its grid
from __future__ import annotations

import math

import numpy as np

from ..geometry.kernels import columnMax, columnMin
from ..geometry.display import aligned


def Gaussian(m, delta, x=None):
  """the normal density of mean m and width delta, the standard deviation times sqrt(2);
  MATLAB's Gaussian

    f = Gaussian(m, delta)        # the density as a function
    fx = Gaussian(m, delta, x)    # its values at x

  Input
    m - the mean
    delta - the width, the standard deviation times sqrt(2)
  Output
    f - a function of x, exp(-(x - m)^2 / delta^2) / (delta sqrt(pi))
    fx - its values at x
  Keywords
    x - the points to evaluate at; the function when None
  See also
    calcDensity, kde1d"""
  def f(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-(x - m) ** 2 / delta ** 2) / delta / math.sqrt(math.pi)
  return f if x is None else f(x)


class griddedDensity:
  """a density tabulated on a Cartesian grid and evaluated by cubic interpolation

    f = griddedDensity((x,), values)
    y = f.eval(queryX)                     # or f(queryX)
    f = griddedDensity((x, y), values)
    z = f.eval(queryX, queryY)

  One coordinate array defines each grid axis, with values.shape matching their lengths.
  Evaluation broadcasts the query coordinates and returns one interpolated value per point.
  Queries beyond the grid use spline extrapolation. Cubic interpolation can produce negative
  values or overshoots even when all tabulated values are nonnegative; construction does not
  renormalise the supplied samples.

  Input
    grid - tuple of increasing coordinate arrays, one per dimension
    values - numeric values on the tensor-product grid
    bandwidth - optional smoothing-width metadata carried with the result
  Output
    f - callable griddedDensity, accepting one coordinate argument per dimension
  Properties
    grid - coordinate axes of the stored samples
    values - tabulated density values
    bandwidth - smoothing-width metadata
  See also
    calcDensity, kde1d, kde2d"""

  def __init__(self, grid, values, bandwidth=None):
    from scipy.interpolate import CubicSpline, RegularGridInterpolator
    self.grid, self.values, self.bandwidth = grid, values, bandwidth
    if len(grid) == 1:
      self._f = CubicSpline(grid[0], values)
    else:
      self._f = RegularGridInterpolator(grid, values, method="cubic", bounds_error=False, fill_value=None)

  def eval(self, *x):
    """the density at the coordinates, one array per dimension"""
    if len(x) != len(self.grid):
      raise ValueError(f"the density is {len(self.grid)} dimensional, it takes {len(self.grid)} coordinates")
    if len(x) == 1:
      return self._f(np.asarray(x[0], dtype=float))
    x = np.broadcast_arrays(*[np.asarray(c, dtype=float) for c in x])
    return self._f(np.stack([c.ravel() for c in x], axis=-1)).reshape(x[0].shape)

  __call__ = eval

  def __repr__(self):
    dims = " × ".join(str(len(g)) for g in self.grid)
    bw = "" if self.bandwidth is None else f", bandwidth {np.array2string(np.asarray(self.bandwidth), precision=4)}"
    return aligned(f"griddedDensity ({len(self.grid)}D, {dims} grid{bw})")


def calcDensityReal(x, range=None, bandwidth=None, weights=None, rng=None):
  """the density of samples x, one per row, on the rectangle range (the minima in the first row,
  the maxima in the second); one dimension by the diffusion estimator on 2^14 points, whose
  bandwidth may be fixed, more by the regularised EM mixture on round(10^(6/d)) points per axis"""
  x = np.asarray(x, dtype=float)
  if x.ndim == 1 or x.shape[1] == 1:
    x = x.ravel()
    lo, hi = (np.min(x), np.max(x)) if range is None else np.asarray(range, dtype=float).ravel()
    bw, density, mesh = kde1d(x, 2 ** 14, lo, hi, weights=weights, bandwidth=bandwidth)
    return griddedDensity([mesh], density, bw)
  d = x.shape[1]
  r = np.vstack([columnMin(x), columnMax(x)]) if range is None else np.asarray(range, dtype=float).reshape(2, d)
  N = round(1000000 ** (1 / d))
  axes = [np.linspace(lo, hi, N) for lo, hi in zip(r[0], r[1])]
  mesh = np.meshgrid(*axes, indexing="ij")
  density, bw = kdeN(x, np.stack([m.ravel() for m in mesh], axis=-1), rng=rng)
  return griddedDensity(axes, density.reshape(mesh[0].shape), bw)


# ------------------------------------------------------------------ one dimension


def _dct1d(data):
  n = len(data)
  w = np.concatenate([[1], 2 * np.exp(-1j * np.arange(1, n) * np.pi / (2 * n))])
  return np.real(w * np.fft.fft(np.concatenate([data[0::2], data[-1:0:-2]])))


def _idct1d(data):
  n = len(data)
  w = n * np.exp(1j * np.arange(n) * np.pi / (2 * n))
  d = np.real(np.fft.ifft(w * data))
  out = np.empty(n)
  out[0::2] = d[:n // 2]
  out[1::2] = d[n - 1:n // 2 - 1:-1]
  return out


# t minus the plug-in estimate of t, the fixed point of Botev et al., over the coefficients a2
# of the degrees 1, 2, ...
def _fixedPoint(t, N, I, a2):
  l = 7
  f = 2 * np.pi ** (2 * l) * np.sum(I ** l * a2 * np.exp(-I * np.pi ** 2 * t))
  for s in range(l - 1, 1, -1):
    K0 = np.prod(np.arange(1, 2 * s, 2)) / math.sqrt(2 * np.pi)
    const = (1 + 0.5 ** (s + 0.5)) / 3
    time = (2 * const * K0 / N / f) ** (2 / (3 + 2 * s))
    f = 2 * np.pi ** (2 * s) * np.sum(I ** s * a2 * np.exp(-I * np.pi ** 2 * time))
  return t - (2 * N * math.sqrt(np.pi) * f) ** (-2 / 5)


# the root of the fixed point equation in [0, tol], the interval doubled until it holds one
def _root(f, N):
  from scipy.optimize import brentq, fminbound
  N = min(max(N, 50), 1050)
  tol = 1e-12 + 0.01 * (N - 50) / 1000
  f0 = f(0)
  while tol < 0.1:
    if f0 * f(tol) <= 0:
      return brentq(f, 0, tol)
    tol = min(2 * tol, 0.1)
  return fminbound(lambda t: abs(f(t)), 0, 0.1)


def kde1d(data, n=2 ** 14, lo=None, hi=None, weights=None, bandwidth=None):
  """a kernel density estimate of one dimensional data by diffusion, the Gaussian kernel's
  bandwidth chosen from the data

    bw, density, xmesh = kde1d(data)                           # the density on 2^14 points
    bw, density, xmesh = kde1d(data, 2 ** 10, lo, hi)          # on 2^10 points of [lo, hi]
    bw, density, xmesh = kde1d(data, weights=w, bandwidth=2.0) # weighted data, a bandwidth chosen

  The data are binned on n cells of [lo, hi] and the histogram is smoothed by the heat
  kernel, which is the Gaussian kernel of the bandwidth sqrt(t) (hi - lo). The time t is the
  fixed point of Botev, Grotowski and Kroese's equation, which does not assume a parametric
  model and so does not deteriorate for multimodal data with widely separated modes. The
  density integrates to one over [lo, hi].

  MATLAB's kde1d takes the bandwidth option as the diffusion time t; here it is the
  bandwidth in the units of the data. MATLAB's magicNumber, its fourth output, the
  cumulative distribution, and its plot when no output is asked are not ported.

  Input
    data - array, the samples
  Output
    bw - the bandwidth of the Gaussian kernel, in the units of the data
    density - array of length n, the density estimate at the points of xmesh
    xmesh - array of length n, the centres of the cells of [lo, hi]
  Keywords
    n - the number of cells, rounded up to a power of two
    lo - the lower end of the interval; with hi, by default the range of the data
        widened by half of it on each side
    hi - the upper end of the interval
    weights - the weights of the samples
    bandwidth - the bandwidth of the kernel instead of the one chosen from the data
  References
    Z. I. Botev, J. F. Grotowski, D. P. Kroese, Kernel density estimation via diffusion,
        Annals of Statistics 38 (2010) 2916-2957
  See also
    kdeN, calcDensity"""
  data = np.asarray(data, dtype=float).ravel()
  n = 2 ** math.ceil(math.log2(n))
  if lo is None or hi is None:
    R = np.max(data) - np.min(data)
    lo, hi = np.min(data) - R / 2, np.max(data) + R / 2
  R = hi - lo
  edges = lo + np.arange(n + 1) * (R / n)
  mesh = (edges[:-1] + edges[1:]) / 2
  N = len(np.unique(data))
  counts = np.histogram(data, edges, weights=weights)[0].astype(float)
  initial = counts / np.sum(counts)
  a = _dct1d(initial)
  if bandwidth is not None:
    t = (bandwidth / R) ** 2
  else:
    I = np.arange(1, n, dtype=float) ** 2
    a2 = (a[1:] / 2) ** 2
    t = _root(lambda t: _fixedPoint(t, N, I, a2), N)
  density = _idct1d(a * np.exp(-np.arange(n) ** 2 * np.pi ** 2 * t / 2)) / R
  return math.sqrt(t) * R, np.maximum(density, np.finfo(float).eps), mesh


# ------------------------------------------------------------------ several dimensions


# the log of the Gaussian of mean mu and covariance Sig weighted by w at the rows of X, the
# upper Cholesky factor of Sig and the rows whitened by it
def _logGaussian(X, w, mu, Sig):
  L = np.linalg.cholesky(Sig).T
  z = np.linalg.solve(L.T, (X - mu).T).T
  return -0.5 * np.sum(z ** 2, axis=1) - np.sum(np.log(np.diag(L))) + np.log(w) - X.shape[1] * np.log(2 * np.pi) / 2, L, z


def _regEM(w, mu, Sig, dl, X):
  gam, d = mu.shape
  n = X.shape[0]
  logLh = np.zeros((n, gam))
  logSig = np.zeros((n, gam))
  for i in range(gam):
    logG, L, xRinv = _logGaussian(X, w[i], mu[i], Sig[i])
    xSig = np.sum(np.linalg.solve(L, xRinv.T).T ** 2, axis=1) + np.finfo(float).eps
    logLh[:, i] = logG - 0.5 * dl ** 2 * np.sum(np.linalg.inv(L) ** 2)
    logSig[:, i] = logLh[:, i] + np.log(xSig)
  maxll, maxlsig = logLh.max(axis=1), logSig.max(axis=1)
  p = np.exp(logLh - maxll[:, None])
  psig = np.exp(logSig - maxlsig[:, None])
  density, psigd = p.sum(axis=1), psig.sum(axis=1)
  logpdf = np.log(density) + maxll
  logpsigd = np.log(psigd) + maxlsig
  p = p / density[:, None]
  ent = np.sum(logpdf)
  w = p.sum(axis=0)
  for i in np.flatnonzero(w > 0):
    mu[i] = p[:, i] @ X / w[i]
    Xc = np.sqrt(p[:, i])[:, None] * (X - mu[i])
    Sig[i] = Xc.T @ Xc / w[i] + dl ** 2 * np.eye(d)
  w = w / np.sum(w)
  curv = np.mean(np.exp(logpsigd - logpdf))
  dl = 1 / (4 * n * (4 * np.pi) ** (d / 2) * curv) ** (1 / (d + 2))
  return w, mu, Sig, dl, ent


def kdeN(X, grid, gam=None, rng=None):
  """the adaptive kernel density estimate of samples in several dimensions, the regularised EM
  mixture of Botev et al.; MATLAB's kdeN

    pdf, bw = kdeN(X, grid)                 # ceil(sqrt(n)) Gaussians
    pdf, bw = kdeN(X, grid, gam=50, rng=np.random.default_rng(1))  # more Gaussians, reproducible

  A mixture of gam Gaussians is fitted by the regularised EM iteration to the data scaled to
  their bounding box widened by a tenth on every side, and evaluated at the rows of grid. The
  start is random: rng makes it reproducible. Rows with a NaN are dropped. MATLAB returns the
  2d grid it builds when none is given; here the grid is required and the bandwidth is
  returned instead. calcDensity of a matrix of samples calls it on a regular grid.

  Input
    X - ndarray of shape (n, d), one sample per row
    grid - ndarray of shape (m, d), the points to evaluate at
  Output
    pdf - the density at the rows of grid
    bw - the bandwidth per dimension
  Keywords
    gam - the number of Gaussians, below n; larger may be more accurate and is slower
    rng - the numpy random generator of the start
  References
    Z. I. Botev, J. F. Grotowski, D. P. Kroese, Kernel density estimation via diffusion,
        Annals of Statistics 38 (2010) 2916-2957
  See also
    calcDensity, calcDensityReal, kde1d"""
  rng = np.random.default_rng() if rng is None else rng
  X = np.asarray(X, dtype=float)
  X = X[~np.any(np.isnan(X), axis=1)]
  n, d = X.shape
  lo, hi = columnMin(X), columnMax(X)
  s = hi - lo
  lo, hi = lo - s / 10, hi + s / 10
  s = hi - lo
  X = (X - lo) / s
  mesh = (np.asarray(grid, dtype=float) - lo) / s
  gam = math.ceil(math.sqrt(n)) if gam is None else gam
  dl = 0.1 / n ** (d / (d + 4))
  mu = X[rng.permutation(n)[:gam]].copy()
  w = rng.random(gam)
  w = w / np.sum(w)
  Sig = rng.random((gam, d, d)) * (np.eye(d) * dl)
  ent = -np.inf
  for _ in range(201):
    old = ent
    w, mu, Sig, dl, ent = _regEM(w, mu, Sig, dl, X)
    if abs((ent - old) / ent) < 1e-4:
      break
  pdf = sum(np.exp(_logGaussian(mesh, w[k], mu[k], Sig[k])[0]) for k in range(gam))
  return pdf / np.prod(s), dl * s


__all__ = ["Gaussian", "griddedDensity", "kde1d", "kdeN"]
