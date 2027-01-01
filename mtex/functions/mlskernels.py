# moving least squares on the sphere S^d in R^(d+1), d = 2 for directions and d = 3 for the
# quaternions of rotations: the cloud of the nodes with its searches, and the local fits, a loop
# over the centres compiled by numba with a NumPy form beside it that is the fallback and the oracle
#
#   cloud = Cloud(points, who, reach)      the points sorted into cells, who the node of each
#   rho = cloud.nth(C, k)                  the angle to the k-th nearest point of every centre
#   vals, info = localFits(cloud, C, rho, values, ...)   the fits at the centres of support rho
#
# At a centre c the nodes p within the angle rho get the weights w(angle(c, p) / rho) and a
# polynomial of the local coordinates x of p, the coordinates of p along a tangent basis at c,
# is fitted to their values; the function is its value at c, a sum of psi_i f_i over the nodes.
# The ansatz of degree L is the restriction of the polynomials on R^(d+1) of the degrees L, L-2,
# ...: the monomials x^e of degree k <= L, times the radial coordinate z where L - k is odd. The
# tangent ansatz has the sign of z there.
#
# The entries of the Gram matrix H of the monomials are moments of degree 2L at most, 165 in
# place of 630 products for L = 4 on SO(3), each the scalar product of a monomial of all variables
# but the last, times the weights, with a power of the last one. With its columns normalised and
# the constant last,
#   H = [C b; b' 1],  C = R'R,  v = R'^-1 b,  1 / (1 - v'v) = the amplification of the fit,
# the factor by which the squared norm of the weights psi exceeds that of a plain mean. The
# regularisation scales R by sqrt(1 + tau mu), mu_j growing with the degree of the j-th monomial,
# which turns v'v into sum_j v_j^2 / (1 + tau mu_j): one factorisation gives the amplification,
# the regularisation that bounds it, and the fit.
from __future__ import annotations

import functools
import itertools
import math

import numpy as np

from ..geometry.kernels import _overRows, backend, qconj, qmul, threads

_COMPILED = {}

# the state of a fit: fewer nodes than asked for, nodes that do not determine the polynomial, a support that
# holds more nodes of a relevant weight than are taken
TOO_FEW, SINGULAR, TRUNCATED = 1, 2, 4
# the columns of the diagnostics
NODES, AMPLIFICATION, REGULARISED, SHAPE, LEBESGUE = range(5)

WEIGHT_NODES = 2048       # the intervals of the table of the weight function
WIDTH = 64                # neighbours handled at a time
PIVOT_SINGULAR = 1e-9     # a pivot of the normalised Gram matrix below it: the NumPy form decides
PIVOT_REFINE = 1e-4       # and below this one a step of iterative refinement
CONDITION_MAX = 1e10      # of the block C, a ridge keeps it there
CANDIDATE_TOL = 1e-4      # the relative weight from which a node left out counts
CENTRE_COST = 512         # a fit in the units of _overRows, products of four numbers
PLANES = 128              # the planes a cell keeps, with room for those cut off again
SAME_POINT = 1e-12        # points of the sphere this close are one up to rounding and share their Voronoi cell
CROWD = 32                # times k points in the ball that holds the k-th, and the k-d tree is faster


# ------------------------------------------------------------------ the monomials
@functools.lru_cache(maxsize=None)
def monomials(d, L):
  """the tables of the ansatz of degree L in d local coordinates. A monomial is a head, one of the
  first d - 1 coordinates, times a power of the last: number q (2L + 1) + p for the head q and the
  power p. The heads up to degree 2L by their degree, their parent and the coordinate that makes them from
  it; the numbers of the ansatz, by degree but the constant last; for every pair of the ansatz the number
  of its product, and of that times the squared coordinates where both have the factor z; and mu"""
  heads = [e for k in range(2 * L + 1) for e in itertools.product(range(k, -1, -1), repeat=d - 1) if sum(e) == k]
  at = {e: i for i, e in enumerate(heads)}
  number = lambda e: at[tuple(e[:-1])] * (2 * L + 1) + e[-1]
  degree = np.array([sum(e) for e in heads])
  var = np.array([0] + [next(v for v in range(d - 1) if e[v]) for e in heads[1:]])
  parent = np.array([0] + [at[e[:v] + (e[v] - 1,) + e[v + 1:]] for e, v in zip(heads[1:], var[1:])])
  basis = [e for k in range(1, L + 1) for e in itertools.product(range(k, -1, -1), repeat=d) if sum(e) == k] + [(0,) * d]
  pair = np.array([[number(np.add(e, f)) for f in basis] for e in basis])
  odd = np.array([(L - sum(e)) % 2 == 1 for e in basis])
  two = 2 * np.eye(d, dtype=int)
  square = np.array([[[number(np.add(e, f) + t) for t in two] if a and b else [-1] * d for f, b in zip(basis, odd)]
                     for e, a in zip(basis, odd)])
  k = np.array([float(sum(e)) for e in basis[:-1]])
  return (degree, parent, var, np.array([number(e) for e in basis]), pair, square), k * (k + d - 1) / d, np.array(basis), odd


# the ansatz at local coordinates x (n, d) with radial part z, one column per function
def _basis(x, z, L, tangent):
  _, _, basis, odd = monomials(x.shape[1], L)
  G = np.prod(x[:, None, :] ** basis[None], axis=2)
  G[:, odd] *= (np.where(z < 0, -1.0, 1.0) if tangent else z)[:, None]
  return G


def tangentBasis(c):
  """an orthonormal basis of the space orthogonal to c, a unit vector of three or four coordinates"""
  if len(c) == 4:
    a, b, c_, d = c
    return np.array([[-b, a, d, -c_], [-c_, -d, a, b], [-d, c_, -b, a]])
  x, y, z = c
  s = math.copysign(1.0, z)
  a = -1.0 / (s + z)
  b = x * y * a
  return np.array([[1.0 + s * x * x * a, s * b, -s * x], [b, s + y * y * a, -y]])


# ------------------------------------------------------------------ the regularisation
# the factor eta by which the block C is scaled at the amplification chi, by a smooth step in log
# chi from the threshold on to full, where 1 / (1 - v'v) reaches the target
def _shape(chi, on, full, target):
  x = min(max((math.log10(chi) - math.log10(on)) / (math.log10(full) - math.log10(on)), 0.0), 1.0)
  step = x ** 4 * (35 - 84 * x + 70 * x ** 2 - 20 * x ** 3)
  return step * max((1 - 1 / chi) / max(1 - 1 / target, 1e-14) - 1, 0.0)


# tau with sum_j v_j^2 / (1 + tau mu_j) = v'v / (1 + eta), by Newton's method on the reciprocal of
# the sum, which is linear in tau where the mu_j agree
def _shapeParameter(v, mu, eta):
  r = 0.0
  for j in range(len(v)):
    r += v[j] * v[j]
  goal = (1 + eta) / r
  tau = 0.0
  for _ in range(50):
    s = ds = 0.0
    for j in range(len(v)):
      g = 1 / (1 + tau * mu[j])
      e = v[j] * v[j] * g
      s += e
      ds += e * g * mu[j]
    step = (goal - 1 / s) * s * s / ds
    tau += step
    if abs(step) <= 1e-13 * tau:
      break
  return max(tau, 0.0)


# ------------------------------------------------------------------ the fits, one centre at a time
def _fitNumpy(G, w, limits, mu):
  """the weights psi of the values of a local fit with the matrix G of the ansatz, the constant last, and
  the weights w, its amplification before and after the regularisation, and tau"""
  root = np.sqrt(w)
  B = root[:, None] * G
  s = np.linalg.norm(B, axis=0)
  s = np.maximum(s, max(1e-14 * s.max(), 1e-300))
  B = B / s
  n = G.shape[1] - 1
  if limits is None:
    # the shortest x with B' x = e, the unregularised fit
    x = np.linalg.lstsq(B.T, np.eye(n + 1)[n], rcond=None)[0]
    return root * x / s[n], x @ x, x @ x, 0.0
  H = B.T @ B
  C, b = H[:n, :n], H[:n, n]
  ev = np.linalg.eigvalsh(C) if n else np.ones(1)
  low, high = max(ev[0], 0.0), ev[-1]
  ridge = max((high - CONDITION_MAX * low) / (CONDITION_MAX - 1), 1e-14 * max(high, 1.0) - low, 0.0)
  R = np.linalg.cholesky(C + ridge * np.eye(n))
  v = np.linalg.solve(R, b)
  chi = 1 / max(1 - v @ v, 1e-14)
  eta = _shape(chi, *limits)
  tau = _shapeParameter(v, mu, eta) if eta > 1e-14 else 0.0
  y = v / (1 + tau * mu)
  chiReg = 1 / max(1 - v @ y, 1e-14)
  z = np.append(-np.linalg.solve(R.T, y), 1.0) * chiReg
  return root * (B @ z) / s[n], chi, chiReg, tau


def _localFitsNumpy(cloud, C, rho, W, F, w, L, tangent, limits, cap, need):
  vals, info, state = np.full((len(C), F.shape[1]), np.nan), np.full((len(C), 5), np.nan), np.zeros(len(C), dtype=np.uint8)
  mu = monomials(C.shape[1] - 1, L)[1]
  for i, (c, r) in enumerate(zip(C, rho)):
    p = cloud.within(c, r)
    z = cloud.P[:, p].T @ c
    if len(p) > cap:
      near = z >= np.partition(z, len(z) - cap)[len(z) - cap]
      p, z = p[near], z[near]
      # a weight that counts at the edge of the points taken
      if w(np.arccos(np.clip(z.min(), -1, 1)) / r) > CANDIDATE_TOL * w(np.zeros(1))[0]:
        state[i] |= TRUNCATED
    x = cloud.P[:, p].T @ tangentBasis(c).T
    u = w(np.arctan2(np.linalg.norm(x, axis=1), z) / r)
    info[i, NODES] = np.count_nonzero(u * W[p] > 0)
    if info[i, NODES] < need:
      state[i] |= TOO_FEW
      continue
    G = _basis(x, z, L, tangent)
    psi, *info[i, AMPLIFICATION:SHAPE + 1] = _fitNumpy(G, u * W[p], limits, mu)
    # the weights do not reproduce the ansatz
    if limits is None and np.abs(psi @ G - np.eye(G.shape[1])[-1]).max() > 1e-6:
      state[i] |= SINGULAR
    info[i, LEBESGUE] = np.abs(psi).sum()
    vals[i] = psi @ F[cloud.who[p]]
  return vals, info, state


# the points of the cloud within the angle r of c, or the first few more than most of them: their
# positions and scalar products with c. On the
# last three axes the cap of c reaches from cos(a + r) to cos(a - r), a the angle to the axis
def _collect(c, r, P, start, low, side, nc, at, zs, most):
  D = P.shape[0]
  cr, sr = math.cos(r), math.sin(r)
  i0, i1, j0, j1, k0, k1 = 0, 0, 0, 0, 0, 0
  for axis in range(3):
    x = c[D - 3 + axis]
    s = math.sqrt(max(1 - x * x, 0.0))
    a = -1.0 if x <= -cr else x * cr - s * sr
    b = 1.0 if x >= cr else x * cr + s * sr
    first = max(int((a - low[axis]) / side - 1e-9), 0) if a > low[axis] else 0
    last = min(int((b - low[axis]) / side + 1e-9), nc[axis] - 1) if b >= low[axis] else -1
    if axis == 0:
      i0, i1 = first, last
    elif axis == 1:
      j0, j1 = first, last
    else:
      k0, k1 = first, last
  n = 0
  if k1 < k0:
    return 0
  for i in range(i0, i1 + 1):
    for j in range(j0, j1 + 1):
      row = (i * nc[1] + j) * nc[2]
      lo, m = start[row + k0], start[row + k1 + 1] - start[row + k0]
      if m > 0:
        f = zs[n:n + m]
        X, Y, Z = P[D - 3, lo:lo + m], P[D - 2, lo:lo + m], P[D - 1, lo:lo + m]
        cx, cy, cz = c[D - 3], c[D - 2], c[D - 1]
        if D == 3:
          for p in range(m):
            f[p] = cx * X[p] + cy * Y[p] + cz * Z[p]
        else:
          A, ca = P[0, lo:lo + m], c[0]
          for p in range(m):
            f[p] = ca * A[p] + cx * X[p] + cy * Y[p] + cz * Z[p]
        for p in range(m):
          t = f[p]
          at[n], zs[n] = lo + p, t
          n += t >= cr - 1e-15
        if n > most:
          return n
  return n


# the k-th largest of the first n entries of a, which it reorders
def _kthLargest(a, n, k):
  lo, hi = 0, n - 1
  while lo < hi:
    x = a[(lo + hi) // 2]
    i, j = lo, hi
    while i <= j:
      while a[i] > x:
        i += 1
      while a[j] < x:
        j -= 1
      if i <= j:
        a[i], a[j] = a[j], a[i]
        i += 1
        j -= 1
    if k - 1 <= j:
      hi = j
    elif k - 1 >= i:
      lo = i
    else:
      break
  return a[k - 1]


# the local coordinates x of the points, their radial part z and their weights w
def _localCoordinates(c, r, P, W, table, at, zs, n, x, z, w):
  D = P.shape[0]
  if D == 3:
    s = math.copysign(1.0, c[2])
    a = -1.0 / (s + c[2])
    b = c[0] * c[1] * a
    e00, e01, e02 = 1.0 + s * c[0] * c[0] * a, s * b, -s * c[0]
    e10, e11, e12 = b, s + c[1] * c[1] * a, -c[1]
    for i in range(n):
      p = at[i]
      p0, p1, p2 = P[0, p], P[1, p], P[2, p]
      x[0, i] = e00 * p0 + e01 * p1 + e02 * p2
      x[1, i] = e10 * p0 + e11 * p1 + e12 * p2
      w[i] = x[0, i] * x[0, i] + x[1, i] * x[1, i]
  else:
    for i in range(n):
      p = at[i]
      p0, p1, p2, p3 = P[0, p], P[1, p], P[2, p], P[3, p]
      x[0, i] = -c[1] * p0 + c[0] * p1 + c[3] * p2 - c[2] * p3
      x[1, i] = -c[2] * p0 - c[3] * p1 + c[0] * p2 + c[1] * p3
      x[2, i] = -c[3] * p0 + c[2] * p1 - c[1] * p2 + c[0] * p3
      w[i] = x[0, i] * x[0, i] + x[1, i] * x[1, i] + x[2, i] * x[2, i]
  # the angle, twice the arcsine of half the chord by the rational function of fdlibm up to 60 degree
  t, f = w[:n], z[:n]
  scale = 2 * (table.shape[0] - 1) / r
  for i in range(n):
    f[i] = zs[i]
    h2 = t[i] / (2 * (1 + f[i]))
    p = h2 * (1.66666666666666657415e-01 + h2 * (-3.25565818622400915405e-01 + h2 * (2.01212532134862925881e-01 + h2 * (
      -4.00555345006794114027e-02 + h2 * (7.91534994289814532176e-04 + h2 * 3.47933107596021167570e-05)))))
    q = 1 + h2 * (-2.40339491173441421878e+00 + h2 * (2.02094576023350569471e+00 + h2 * (
      -6.88283971605453293030e-01 + h2 * 7.70381505559019352791e-02)))
    t[i] = math.sqrt(h2) * (1 + p / q) * scale
  if r > 1:
    for i in range(n):
      if f[i] < 0.5:
        s = 0.0
        for v in range(D - 1):
          s += x[v, i] * x[v, i]
        t[i] = math.atan2(math.sqrt(s), f[i]) * scale / 2
  # the weight function by the cubic through four entries of its table
  positive = 0
  last = table.shape[0] - 1
  for i in range(n):
    s = min(t[i], float(last))
    k = min(max(int(s) - 1, 0), last - 3)
    s -= k
    s1, s2, s3 = s - 1, s - 2, s - 3
    u = s * (s2 * s3 * table[k + 1] - s1 * s3 * table[k + 2]) / 2 + (s * s1 * s2 * table[k + 3] - s1 * s2 * s3 * table[k]) / 6
    t[i] = max(u, 0.0) * W[at[i]]
    positive += t[i] > 0
  return positive


# the heads times the weights, the powers of the last coordinate, and these times the radial part u
def _powers(x, u, w, n, parent, var, H, T, U):
  d = x.shape[0]
  for b in range((n + WIDTH - 1) // WIDTH):
    o = b * WIDTH
    m = min(WIDTH, n - o)
    h, t, z = H[b, 0], T[b, 0], U[b, 0]
    for i in range(m):
      h[i], t[i], z[i] = w[o + i], 1.0, u[o + i]
    for q in range(1, parent.shape[0]):
      f, h, y = H[b, parent[q]], H[b, q], x[var[q], o:o + m]
      for i in range(m):
        h[i] = f[i] * y[i]
    y = x[d - 1, o:o + m]
    for q in range(1, T.shape[1]):
      f, t = T[b, q - 1], T[b, q]
      for i in range(m):
        t[i] = f[i] * y[i]
      z = U[b, q]
      for i in range(m):
        z[i] = t[i] * u[o + i]


# the sums of the monomials, with the factor u those of odd degree plus parity
def _moments(n, parity, degree, H, T, U, M):
  K = T.shape[1]
  for q in range(M.shape[0]):
    M[q] = 0.0
  for b in range((n + WIDTH - 1) // WIDTH):
    m = min(WIDTH, n - b * WIDTH)
    for q in range(degree.shape[0]):
      h = H[b, q]
      for p in range(K - degree[q]):
        t = U[b, p] if (parity + degree[q] + p) % 2 else T[b, p]
        s = 0.0
        for i in range(m):
          s += h[i] * t[i]
        M[q * K + p] += s


# the upper factor R of R'R in place, by rows; the smallest pivot of the first n
def _cholesky(R, n):
  least = 1.0
  for j in range(R.shape[0]):
    r = R[j, j:]
    k = 0
    while k + 4 <= j:
      a, b, c, d = R[k, j:], R[k + 1, j:], R[k + 2, j:], R[k + 3, j:]
      ta, tb, tc, td = a[0], b[0], c[0], d[0]
      for i in range(r.shape[0]):
        r[i] -= ta * a[i] + tb * b[i] + tc * c[i] + td * d[i]
      k += 4
    while k < j:
      a = R[k, j:]
      ta = a[0]
      for i in range(r.shape[0]):
        r[i] -= ta * a[i]
      k += 1
    if j < n:
      least = min(least, r[0])
    s = 1 / math.sqrt(max(r[0], 1e-300))
    for i in range(r.shape[0]):
      r[i] *= s
  return least


# w times the polynomial of the coefficients A at the points, by Horner's scheme in the last coordinate,
# the terms with the factor u apart in g
def _polynomial(n, L, u, A, degree, H, T, g, psi):
  K = T.shape[1]
  for b in range((n + WIDTH - 1) // WIDTH):
    o = b * WIDTH
    m = min(WIDTH, n - o)
    f, y, z = psi[o:o + m], T[b, min(1, K - 1)], u[o:o + m]
    for i in range(m):
      f[i], g[i] = 0.0, 0.0
    for p in range(L, -1, -1):
      for i in range(m):
        f[i] *= y[i]
      for i in range(m):
        g[i] *= y[i]
      q = 0
      while q < degree.shape[0] and degree[q] <= L - p:
        h, a = H[b, q], A[q * K + p]
        if (L - p - degree[q]) % 2:
          for i in range(m):
            g[i] += a * h[i]
        else:
          for i in range(m):
            f[i] += a * h[i]
        q += 1
    for i in range(m):
      f[i] += g[i] * z[i]


def _localFitsLoop(C, rho, P, who, start, low, side, nc, W, F, table, L, tangent, regularise, on, full, target, cap, need,
                   degree, parent, var, number, pair, square, mu, vals, info, state):
  d, M = C.shape[1] - 1, P.shape[1]
  dim, count, heads, K = pair.shape[0], F.shape[1], degree.shape[0], 2 * L + 1
  n = dim - 1
  at, zs = np.empty(M, dtype=np.int64), np.empty(M)
  size = 0
  x, z, w, psi, u = np.empty((d, 0)), np.empty(0), np.empty(0), np.empty(0), np.empty(0)
  H, T, U = np.empty((0, heads, WIDTH)), np.empty((0, K, WIDTH)), np.empty((0, K, WIDTH))
  moment, A, g = np.empty(heads * K), np.zeros(heads * K), np.empty(WIDTH)
  R, s, y, a = np.zeros((dim, dim)), np.empty(dim), np.empty(dim), np.empty(dim)
  for i in range(C.shape[0]):
    c, r = C[i], rho[i]
    m = _collect(c, r, P, start, low, side, nc, at, zs, M)
    if m > size:
      size = 2 * m
      x, z, w, psi, u = np.empty((d, size)), np.empty(size), np.empty(size), np.empty(size), np.empty(size)
      k = (size + WIDTH - 1) // WIDTH
      H, T, U = np.empty((k, heads, WIDTH)), np.empty((k, K, WIDTH)), np.empty((k, K, WIDTH))
    if m > cap:
      # the nearest points only
      for j in range(m):
        w[j] = zs[j]
      least = _kthLargest(w, m, cap)
      k, m = m, 0
      for j in range(k):
        if zs[j] >= least:
          at[m], zs[m] = at[j], zs[j]
          m += 1
      # a weight that counts at the edge of the points taken
      t = min(math.acos(max(min(least, 1.0), -1.0)) / r, 1.0) * (table.shape[0] - 1)
      if table[int(t)] > CANDIDATE_TOL * table[0]:
        state[i] |= TRUNCATED
    positive = _localCoordinates(c, r, P, W, table, at, zs, m, x, z, w)
    info[i, NODES] = positive
    if positive < need:
      state[i] |= TOO_FEW
      continue
    for j in range(m):
      u[j] = (1.0 if z[j] >= 0 else -1.0) if tangent else z[j]
    _powers(x, u, w, m, parent, var, H, T, U)
    _moments(m, 0, degree, H, T, U, moment)
    # the normalised Gram matrix and its factor
    for j in range(dim):
      for k in range(j, dim):
        h = moment[pair[j, k]]
        if not tangent and square[j, k, 0] >= 0:
          for v in range(d):
            h -= moment[square[j, k, v]]
        R[j, k] = h
      s[j] = 1 / math.sqrt(R[j, j]) if R[j, j] > 0 else 0.0
    for j in range(dim):
      for k in range(j, dim):
        R[j, k] *= s[j] * s[k]
    least = _cholesky(R, n if regularise else dim)
    if not least > PIVOT_SINGULAR:
      state[i] |= SINGULAR
      continue
    # the amplification and the regularisation that bounds it
    v = R[:n, n]
    chi = 1 / max(R[n, n] * R[n, n], 1e-14)
    tau = 0.0
    if regularise and chi > on:
      eta = _shape(chi, on, full, target)
      if eta > 1e-14:
        tau = _shapeParameter(v, mu, eta)
    e = 1.0
    for j in range(n):
      y[j] = v[j] / (1 + tau * mu[j])
      e -= v[j] * y[j]
    bound = 1 / max(e, 1e-14)
    # the coefficients of the polynomial that times w weighs the values
    a[n] = bound
    for j in range(n - 1, -1, -1):
      t = -bound * y[j]
      for k in range(j + 1, n):
        t -= R[j, k] * a[k]
      a[j] = t / R[j, j]
    for j in range(dim):
      A[number[j]] = a[j] * s[j] * s[n]
    _polynomial(m, L, u, A, degree, H, T, g, psi)
    if least < PIVOT_REFINE and tau == 0:
      # one step of refinement: the defect in reproducing the ansatz, solved for with the factor
      _powers(x, u, psi, m, parent, var, H, T, U)
      _moments(m, L, degree, H, T, U, moment)
      for j in range(dim):
        y[j] = ((1.0 if j == n else 0.0) - moment[number[j]]) * s[j]
      for j in range(dim):
        y[j] /= R[j, j]
        for k in range(j + 1, dim):
          y[k] -= R[j, k] * y[j]
      for j in range(dim - 1, -1, -1):
        for k in range(j + 1, dim):
          y[j] -= R[j, k] * y[k]
        y[j] /= R[j, j]
        A[number[j]] += y[j] * s[j]
      _powers(x, u, w, m, parent, var, H, T, U)
      _polynomial(m, L, u, A, degree, H, T, g, psi)
    total = 0.0
    for k in range(count):
      vals[i, k] = 0.0
    for j in range(m):
      total += abs(psi[j])
      for k in range(count):
        vals[i, k] += psi[j] * F[who[at[j]], k]
    info[i, AMPLIFICATION], info[i, REGULARISED], info[i, SHAPE], info[i, LEBESGUE] = chi, bound, tau, total


# the angle to the k-th nearest point, from the angle guessed on; NaN where it exceeds the reach, minus
# one where the points around the centre crowd so much that the cells are of no use
def _nthLoop(C, k, guess, reach, P, start, low, side, nc, out):
  d = C.shape[1] - 1
  at, zs = np.empty(P.shape[1], dtype=np.int64), np.empty(P.shape[1])
  for i in range(C.shape[0]):
    r = min(guess, reach)
    while True:
      n = _collect(C[i], r, P, start, low, side, nc, at, zs, CROWD * k)
      if n >= k or r >= reach:
        break
      # the radius a constant density would need, with a quarter to spare
      r = min(r * min(max((1.25 * k / max(n, 1)) ** (1 / d), 1.1), 2.0), reach)
    if n > CROWD * k:
      out[i] = -1.0
    else:
      out[i] = math.acos(max(min(_kthLargest(zs, n, k), 1.0), -1.0)) if n >= k else np.nan


# the areas of the Voronoi cells of the centres on the sphere, themselves points, coinciding points with equal
# shares of one cell; NaN for a cell that points beyond the reach may still cut, or that reaches beyond the half
# sphere around its centre. Its corners are those of a polygon in the tangent plane, cut by the bisectors in turn
def _areasLoop(C, guess, reach, P, start, low, side, nc, out):
  M = P.shape[1]
  at, zs = np.empty(M, dtype=np.int64), np.empty(M)
  x, y, u, v = np.empty(M + 8), np.empty(M + 8), np.empty(M + 8), np.empty(M + 8)
  for i in range(C.shape[0]):
    x[0], x[1], x[2], x[3] = 100.0, -100.0, -100.0, 100.0
    y[0], y[1], y[2], y[3] = 100.0, 100.0, -100.0, -100.0
    count, same, c, r, inner = 4, 0, C[i], min(guess, reach), 2.0
    s = 1.0 if c[2] >= 0 else -1.0
    a = -1.0 / (s + c[2])
    b = c[0] * c[1] * a
    while True:
      n = _collect(c, r, P, start, low, side, nc, at, zs, M)
      for j in range(n):
        z = zs[j]
        if z >= inner:
          continue
        p0, p1, p2 = P[0, at[j]], P[1, at[j]], P[2, at[j]]
        a0 = (1.0 + s * c[0] * c[0] * a) * p0 + s * b * p1 - s * c[0] * p2
        a1 = b * p0 + (s + c[1] * c[1] * a) * p1 - c[1] * p2
        square = a0 * a0 + a1 * a1
        if square < SAME_POINT ** 2 and z > 0:
          same += 1
          continue
        h = square / (1 + z)
        worst = 0.0
        for t in range(count):
          worst = max(worst, a0 * x[t] + a1 * y[t] - h)
        if worst <= 0:
          continue
        m, k = 0, count - 1
        before = a0 * x[k] + a1 * y[k] - h
        for t in range(count):
          after = a0 * x[t] + a1 * y[t] - h
          if (before > 0) != (after > 0):
            f = before / (before - after)
            u[m], v[m] = x[k] + f * (x[t] - x[k]), y[k] + f * (y[t] - y[k])
            m += 1
          if after <= 0:
            u[m], v[m] = x[t], y[t]
            m += 1
          k, before = t, after
        x, y, u, v, count = u, v, x, y, m
      # points farther than twice the farthest corner do not cut
      far = 0.0
      for t in range(count):
        far = max(far, x[t] * x[t] + y[t] * y[t])
      far = math.sqrt(far)
      open_, far = far >= 100, 2 * math.atan(far)
      if far <= r or r >= reach:
        break
      inner, r = math.cos(r) + 1e-15, min(far, 1.5 * r, reach)
    if open_ or far > r and reach < math.pi:
      out[i] = np.nan
      continue
    # the spherical triangles of the centre and the edges
    area, k = 0.0, count - 1
    f = 1 / math.sqrt(1 + x[k] * x[k] + y[k] * y[k])
    for t in range(count):
      g = 1 / math.sqrt(1 + x[t] * x[t] + y[t] * y[t])
      area += math.atan2((x[k] * y[t] - y[k] * x[t]) * f * g, 1 + f + g + (1 + x[k] * x[t] + y[k] * y[t]) * f * g)
      k, f = t, g
    out[i] = 2 * abs(area) / max(same, 1)


# the Voronoi cell of c in the tangent space, where the point at u = c + y is on the side of c of the great sphere
# between c and p for x y <= 1 - z, cut by one more plane. Every corner y lies on three planes, tri holds them
# anticlockwise, so an edge of the cell is the pair of planes two corners share, in opposite directions, and
# edge[p, q] is the corner that has it in this one. Minus one where rounding decides which corners are cut off
# and what stays is no polytope
def _cut(a0, a1, a2, h, m, count, tri, y, over, edge, after):
  worst = 0.0
  for t in range(count):
    over[t] = a0 * y[0, t] + a1 * y[1, t] + a2 * y[2, t] - h
    worst = max(worst, over[t])
  if worst <= 0:
    return count
  # the corners cut off to the end
  kept, end = 0, count
  while kept < end:
    if over[kept] <= 0:
      kept += 1
      continue
    end -= 1
    over[kept], over[end] = over[end], over[kept]
    for v in range(3):
      y[v, kept], y[v, end] = y[v, end], y[v, kept]
      tri[v, kept], tri[v, end] = tri[v, end], tri[v, kept]
    for v in range(3):
      edge[tri[v, kept], tri[(v + 1) % 3, kept]] = kept
      edge[tri[v, end], tri[(v + 1) % 3, end]] = end
  # a new corner on every edge between one cut off and one that stays, which is as exact as the two are, however
  # small the angle between the planes
  new = count
  for t in range(kept, count):
    for v in range(3):
      p, q = tri[v, t], tri[(v + 1) % 3, t]
      o = edge[q, p]
      if o < kept:
        f = over[t] / (over[t] - over[o])
        for k in range(3):
          y[k, new] = y[k, t] + f * (y[k, o] - y[k, t])
        tri[0, new], tri[1, new], tri[2, new] = p, q, m
        after[p] = q
        new += 1
  # they go once around the new face
  if new == count:
    return -1
  p, steps = after[tri[0, count]], 1
  while p != tri[0, count] and steps < new - count:
    p, steps = after[p], steps + 1
  if p != tri[0, count] or steps != new - count:
    return -1
  for t in range(count, new):
    p, q, k = tri[0, t], tri[1, t], kept + t - count
    for v in range(3):
      y[v, k], tri[v, k] = y[v, t], tri[v, t]
    edge[p, q] = edge[q, m] = edge[m, p] = k
  return kept + new - count


# the volumes of the Voronoi cells of the centres, themselves points, in the logarithmic coordinates of their
# tangent spaces, coinciding points with equal shares of one cell; NaN for a cell that points beyond the reach
# may still cut, minus one for a cell of too many planes or too close to degenerate
def _volumesLoop(C, guess, reach, P, start, low, side, nc, out):
  M = P.shape[1]
  at, zs, x = np.empty(M, dtype=np.int64), np.empty(M), np.empty((3, 0))
  # m planes have less than 2 m corners and 3 m edges, each with room for a new corner
  y, tri, over = np.empty((3, 5 * PLANES)), np.empty((3, 5 * PLANES), dtype=np.int64), np.empty(5 * PLANES)
  A, B, edge = np.empty((PLANES, 3)), np.empty(PLANES), np.zeros((PLANES, PLANES), dtype=np.int64)
  number, after = np.empty(PLANES, dtype=np.int64), np.zeros(PLANES, dtype=np.int64)
  for i in range(C.shape[0]):
    # a cube that holds almost all of the half sphere
    m = 6
    for k in range(m):
      B[k] = 100.0
      for v in range(3):
        A[k, v] = 0.0 if v != k // 2 else 1.0 - 2.0 * (k % 2)
    for k in range(8):
      e = (k & 1, 2 + (k >> 1 & 1), 4 + (k >> 2))
      turn = (e[0] + e[1] + e[2]) % 2
      tri[0, k], tri[1, k], tri[2, k] = e[turn], e[1 - turn], e[2]
      for v in range(3):
        y[v, k] = B[0] * (1 - 2 * (k >> v & 1))
        edge[tri[v, k], tri[(v + 1) % 3, k]] = k
    count, same = 8, 0
    c, r, inner = C[i], min(guess, reach), 2.0
    while True:
      n = _collect(c, r, P, start, low, side, nc, at, zs, M)
      # the points of the inner half first, they cut most
      half = math.cos(r / 2)
      for turn in range(2 * n):
        j = turn % n
        z = zs[j]
        if z >= inner or (z >= half) != (turn < n):
          continue
        p0, p1, p2, p3 = P[0, at[j]], P[1, at[j]], P[2, at[j]], P[3, at[j]]
        a0 = -c[1] * p0 + c[0] * p1 + c[3] * p2 - c[2] * p3
        a1 = -c[2] * p0 - c[3] * p1 + c[0] * p2 + c[1] * p3
        a2 = -c[3] * p0 + c[2] * p1 - c[1] * p2 + c[0] * p3
        square = a0 * a0 + a1 * a1 + a2 * a2
        if square < SAME_POINT ** 2 and z > 0:
          same += 1
          continue
        if m == PLANES:
          # the planes no corner lies on any more make room
          for t in range(PLANES):
            number[t] = -1
          m = 0
          for t in range(count):
            for v in range(3):
              number[tri[v, t]] = 0
          for t in range(PLANES):
            if number[t] == 0:
              number[t], B[m] = m, B[t]
              for v in range(3):
                A[m, v] = A[t, v]
              m += 1
          for t in range(count):
            for v in range(3):
              tri[v, t] = number[tri[v, t]]
            for v in range(3):
              edge[tri[v, t], tri[(v + 1) % 3, t]] = t
          if m == PLANES:
            count = -1
            break
        # planes moved by next to nothing never meet four in a corner
        h = square / (1 + z) * (1 + 1e-8 * ((at[j] * 2654435761 % 4294967296) / 4294967296))
        count = _cut(a0, a1, a2, h, m, count, tri, y, over, edge, after)
        if count < 0:
          break
        # the last corner is a new one if it cuts
        if tri[2, count - 1] == m:
          A[m, 0], A[m, 1], A[m, 2], B[m] = a0, a1, a2, h
          m += 1
      if count < 0:
        break
      # points farther than twice the farthest corner do not cut
      far = 0.0
      for t in range(count):
        far = max(far, y[0, t] * y[0, t] + y[1, t] * y[1, t] + y[2, t] * y[2, t])
      far = 2 * math.atan(math.sqrt(far))
      if far <= r or r >= reach:
        break
      inner, r = math.cos(r) + 1e-15, min(far, 1.5 * r, reach)
    if count < 0:
      out[i] = -1.0
      continue
    if far > r and reach < math.pi:
      out[i] = np.nan
      continue
    # the corners in logarithmic coordinates, and for every edge the two tetrahedra it makes with the centre
    # and the feet of its planes
    for t in range(count):
      s = math.sqrt(y[0, t] * y[0, t] + y[1, t] * y[1, t] + y[2, t] * y[2, t])
      s = math.atan(s) / s
      for v in range(3):
        y[v, t] *= s
    for t in range(m):
      s = math.sqrt(A[t, 0] * A[t, 0] + A[t, 1] * A[t, 1] + A[t, 2] * A[t, 2])
      s = math.atan(B[t] / s) / s
      for v in range(3):
        A[t, v] *= s
    volume = 0.0
    for t in range(count):
      for v in range(3):
        p, q = tri[v, t], tri[(v + 1) % 3, t]
        o = edge[q, p]
        if o > t:
          volume += ((A[p, 0] - A[q, 0]) * (y[1, t] * y[2, o] - y[2, t] * y[1, o])
                     + (A[p, 1] - A[q, 1]) * (y[2, t] * y[0, o] - y[0, t] * y[2, o])
                     + (A[p, 2] - A[q, 2]) * (y[0, t] * y[1, o] - y[1, t] * y[0, o]))
    out[i] = abs(volume) / (6 * max(same, 1))


# the points of a cell one after the other, by counting: their order and where the cells start
def _sortLoop(cell, start, order):
  for c in range(start.shape[0]):
    start[c] = 0
  for i in range(cell.shape[0]):
    start[cell[i] + 1] += 1
  for c in range(1, start.shape[0]):
    start[c] += start[c - 1]
  for i in range(cell.shape[0]):
    order[start[cell[i]]] = i
    start[cell[i]] += 1
  for c in range(start.shape[0] - 1, 0, -1):
    start[c] = start[c - 1]
  start[0] = 0


def _compiled(loop):
  if loop.__name__ not in _COMPILED:
    import numba as nb
    jit = nb.njit(cache=True, nogil=True, fastmath={"reassoc", "contract", "arcp", "nsz"}, error_model="numpy")
    g = globals()
    for helper in (_shape, _shapeParameter, _collect, _kthLargest, _localCoordinates, _powers, _moments, _cholesky, _polynomial, _cut):
      if not hasattr(helper, "py_func"):
        g[helper.__name__] = jit(helper)
    _COMPILED[loop.__name__] = jit(loop)
  return _COMPILED[loop.__name__]


# a compiled loop over the centres on all threads, call(loop, rows) runs a slice of them
def _overCentres(loop, n, call):
  loop = _compiled(loop)
  _overRows(n, n * CENTRE_COST, lambda a, b: call(loop, slice(a, b)), chunks=8)


# ------------------------------------------------------------------ the symmetrically equivalent rotations
def _orbitLoop(q, L, R, E, exchange, reach):
  G, H = L.shape[0], R.shape[0]
  a = np.empty((1 + exchange, G * H))
  n, size = 0, 4 * q.shape[0] + 64
  points, who = np.empty((size, 4)), np.empty(size, dtype=np.int64)
  for i in range(q.shape[0]):
    best = 0.0
    for e in range(1 + exchange):
      s = 1.0 - 2.0 * e
      for g in range(G * H):
        a[e, g] = q[i, 0] * E[g, 0] + s * (q[i, 1] * E[g, 1] + q[i, 2] * E[g, 2] + q[i, 3] * E[g, 3])
        best = max(best, abs(a[e, g]))
    least = math.cos(min(math.acos(min(best, 1.0)) + 2 * reach, math.pi)) - 1e-12
    first = n
    for e in range(1 + exchange):
      s = 1.0 - 2.0 * e
      for g in range(G * H):
        for sign in (1.0, -1.0):
          if sign * a[e, g] < least:
            continue
          l, r = L[g // H], R[g % H]
          q0, q1, q2, q3 = sign * q[i, 0], sign * s * q[i, 1], sign * s * q[i, 2], sign * s * q[i, 3]
          p0, p1 = l[0] * q0 - l[1] * q1 - l[2] * q2 - l[3] * q3, l[0] * q1 + l[1] * q0 + l[2] * q3 - l[3] * q2
          p2, p3 = l[0] * q2 - l[1] * q3 + l[2] * q0 + l[3] * q1, l[0] * q3 + l[1] * q2 - l[2] * q1 + l[3] * q0
          q0, q1 = p0 * r[0] - p1 * r[1] - p2 * r[2] - p3 * r[3], p0 * r[1] + p1 * r[0] + p2 * r[3] - p3 * r[2]
          q2, q3 = p0 * r[2] - p1 * r[3] + p2 * r[0] + p3 * r[1], p0 * r[3] + p1 * r[2] - p2 * r[1] + p3 * r[0]
          # a symmetry that leaves the rotation as it is makes no new image
          k = first
          while k < n and (abs(points[k, 0] - q0) > 1e-9 or abs(points[k, 1] - q1) > 1e-9 or abs(points[k, 2] - q2) > 1e-9
                           or abs(points[k, 3] - q3) > 1e-9):
            k += 1
          if k < n:
            continue
          if n == size:
            size *= 2
            P, W = np.empty((size, 4)), np.empty(size, dtype=np.int64)
            for k in range(n):
              W[k] = who[k]
              for v in range(4):
                P[k, v] = points[k, v]
            points, who = P, W
          points[n, 0], points[n, 1], points[n, 2], points[n, 3], who[n] = q0, q1, q2, q3, i
          n += 1
  return points[:n], who[:n]


def orbit(q, L, R, exchange, reach):
  """the images l q r of unit quaternions under the groups L and R, of the inverses too under exchange,
  both signs of each, within the angle reach of the region of the rotations nearest to the identity
  among their images, and the index of the quaternion each belongs to"""
  # an image that close is at most twice the reach farther from the identity than the nearest image of its
  # orbit, which needs the scalar parts <q, conj(l) conj(r)> only
  E = qmul(qconj(L)[:, None], qconj(R)[None]).reshape(-1, 4)
  if backend() == "numba":
    parts = {}

    def call(loop, i):
      points, who = loop(q[i], L, R, E, int(exchange), reach)
      parts[i.start] = points, who + i.start
    _overCentres(_orbitLoop, len(q), call)
    points, who = zip(*(parts[k] for k in sorted(parts)))
    return np.concatenate(points), np.concatenate(who)
  n = len(q)
  q = np.concatenate([q, qconj(q)]) if exchange else q
  E = qmul(qconj(L)[:, None], qconj(R)[None]).reshape(-1, 4)
  points, who, step = [], [], (1 << 22) // len(E)
  for o in range(0, len(q), step):
    p = q[o:o + step]
    a = p @ E.T
    least = np.cos(np.minimum(np.arccos(np.minimum(np.abs(a).max(axis=1), 1.0)) + 2 * reach, np.pi)) - 1e-12
    for sign in (1, -1):
      i, g = np.nonzero(sign * a >= least[:, None])
      points.append(sign * qmul(qmul(L[g // len(R)], p[i]), R[g % len(R)]))
      who.append((o + i) % n)
  points, who = np.concatenate(points), np.concatenate(who)
  if exchange or min(len(L), len(R)) > 1:
    # a rotation some of the symmetries leave as it is has fewer images
    first = np.sort(np.unique(np.round(points, 9) + 0.0, axis=0, return_index=True)[1])
    points, who = points[first], who[first]
  return points, who


# ------------------------------------------------------------------ the points
# Qhull's hull, of points moved by next to nothing where it takes them for degenerate
def _convexHull(points):
  from scipy.spatial import ConvexHull, QhullError
  try:
    return ConvexHull(points)
  except QhullError:
    return ConvexHull(points, qhull_options="QJ")


class Cloud:
  """points on the unit sphere of R^3 or R^4 sorted into cells of the side given on their last three axes,
  for the search of all within an angle; who holds the index of the node each of them is an image of"""

  def __init__(self, points, who, side):
    X = points[:, -3:]
    low, high = X.min(axis=0) - 1e-12, X.max(axis=0) + 1e-12
    # no more cells than eight per point
    side = max(side, (np.prod(np.maximum(high - low, side)) / (8 * len(X) + 4096)) ** (1 / 3))
    nc = np.maximum(np.ceil((high - low) / side), 1).astype(np.int64)
    k = np.minimum(((X - low) / side).astype(np.int64), nc - 1)
    cell = (k[:, 0] * nc[1] + k[:, 1]) * nc[2] + k[:, 2]
    if backend() == "numba":
      self.start, order = np.empty(nc.prod() + 1, dtype=np.int64), np.empty(len(X), dtype=np.int64)
      _compiled(_sortLoop)(cell, self.start, order)
    else:
      self.start, order = np.concatenate([[0], np.cumsum(np.bincount(cell, minlength=nc.prod()))]), np.argsort(cell, kind="stable")
    self.P, self.who = np.ascontiguousarray(points[order].T), who[order]
    self.low, self.side, self.nc, self._tree = low, float(side), nc, None

  @property
  def cells(self):
    """what the compiled loops take of the cells"""
    return self.start, self.low, self.side, self.nc

  @property
  def tree(self):
    """the k-d tree of the points, built on first use"""
    if self._tree is None:
      from scipy.spatial import cKDTree
      self._tree = cKDTree(self.P.T)
    return self._tree

  def within(self, c, r):
    """the positions of the points within the angle r of c"""
    return np.array(self.tree.query_ball_point(c, 2 * math.sin(min(r, math.pi) / 2) + 1e-14), dtype=np.int64)

  def nth(self, C, k, guess, reach):
    """the angle to the k-th nearest point of every centre, NaN beyond the reach, searched from a guess on"""
    rho = np.full(len(C), -1.0)
    if backend() == "numba":
      _overCentres(_nthLoop, len(C), lambda loop, i: loop(C[i], k, guess, reach, self.P, *self.cells, rho[i]))
    crowded = rho == -1
    if crowded.any():
      chord = self.tree.query(C[crowded], k=[k], workers=threads())[0][:, 0]
      rho[crowded] = 2 * np.arcsin(np.minimum(chord / 2, 1.0))
      rho[rho > reach] = np.nan
    return rho


  def volumes(self, C, guess, reach):
    """the volumes of the Voronoi cells of the centres, themselves points, on the sphere of R^3 the areas, coinciding
    points with equal shares of one cell; NaN for the cells the points within the reach do not determine"""
    out = np.full(len(C), np.nan if C.shape[1] == 3 else -1.0)
    if backend() == "numba":
      _overCentres(_areasLoop if C.shape[1] == 3 else _volumesLoop, len(C), lambda loop, i: loop(C[i], guess, reach, self.P, *self.cells, out[i]))
    # the cells the loop leaves, or without it all of them
    for i in np.nonzero(out == -1)[0]:
      out[i] = self._volume(C[i], guess, reach)
    return out

  # the volume of one cell, by Qhull
  def _volume(self, c, guess, reach):
    from scipy.spatial import cKDTree
    r, far = min(guess, reach), np.inf
    while far > r and r < reach or far == np.inf:
      r = min(r if far == np.inf else 1.5 * r, reach)
      p = self.P[:, self.within(c, r)].T
      x, z = p @ tangentBasis(c).T, p @ c
      square = np.sum(x ** 2, axis=1)
      away = (square >= SAME_POINT ** 2) | (z < 0)
      same = np.sum(~away)
      # one point for all that coincide
      away[cKDTree(p).query_pairs(SAME_POINT, output_type="ndarray")[:, 1]] = False
      x, h = np.vstack([x[away], np.eye(3), -np.eye(3)]), np.concatenate([square[away] / (1 + z[away]), np.full(6, 100.0)])
      # the corners of a cell are the facets of the hull of its planes
      facets = _convexHull(x / h[:, None]).equations
      y = -facets[:, :3] / facets[:, 3:]
      s = np.linalg.norm(y, axis=1)
      far = 2 * np.arctan(s.max())
    return np.nan if far > r and reach < np.pi else _convexHull(y * (np.arctan(s) / s)[:, None]).volume / max(same, 1)


def localFits(cloud, C, rho, W, F, w, L, *, tangent=False, limits=None, cap=None, need=1):
  """the local fits of degree L at the centres C (N, d + 1) with the support angles rho: the values
  (N, k) of the k functions F (nodes, k), the diagnostics (N, 5) and the state of every fit. W
  weighs the points of the cloud, w is the weight function on [0, 1], limits the amplification where the
  regularisation starts, where it is complete and what it then reaches; at most cap points are
  taken, and a fit of fewer than need stays NaN"""
  cap = cloud.P.shape[1] if cap is None else int(cap)
  if backend() == "numpy":
    return _localFitsNumpy(cloud, C, rho, W, F, w, L, tangent, limits, cap, need)
  N = len(C)
  vals, info, state = np.full((N, F.shape[1]), np.nan), np.full((N, 5), np.nan), np.zeros(N, dtype=np.uint8)
  table = np.asarray(w(np.linspace(0, 1, WEIGHT_NODES + 1)), dtype=float)
  on, full, target = (1.0, 2.0, 1.0) if limits is None else (float(t) for t in limits)
  tables, mu = monomials(C.shape[1] - 1, L)[:2]
  _overCentres(_localFitsLoop, N, lambda loop, i: loop(
    C[i], rho[i], cloud.P, cloud.who, *cloud.cells, W, F, table, L, bool(tangent), limits is not None, on, full, target, cap, need,
    *tables, mu, vals[i], info[i], state[i]))
  # the nearly singular systems, one by one
  hard = np.flatnonzero(state & SINGULAR)
  if len(hard):
    vals[hard], info[hard], state[hard] = _localFitsNumpy(cloud, C[hard], rho[hard], W, F, w, L, tangent, limits, cap, need)
  return vals, info, state


def interpolatingFits(cloud, C, rho, F, w, L, *, tangent=False, cap=None):
  """the values at the centres of the fits through as many nodes as the ansatz has dimensions, those with the
  smallest Lebesgue constant: sum_i psi_i f_i with sum_i |psi_i| / w_i least among all psi that
  reproduce the ansatz, a linear program whose basic solutions have that many nodes"""
  from scipy.optimize import linprog
  cap = cloud.P.shape[1] if cap is None else int(cap)
  vals, info, state = np.full((len(C), F.shape[1]), np.nan), np.full((len(C), 5), np.nan), np.zeros(len(C), dtype=np.uint8)
  for i, (c, r) in enumerate(zip(C, rho)):
    p = cloud.within(c, r)
    p = p[np.argsort(-(cloud.P[:, p].T @ c), kind="stable")[:cap]]
    z, x = cloud.P[:, p].T @ c, cloud.P[:, p].T @ tangentBasis(c).T
    u = w(np.arctan2(np.linalg.norm(x, axis=1), z) / r)
    near = u > 1e-6 * u.max(initial=0)
    G = _basis(x[near], z[near], L, tangent)
    e = np.zeros(G.shape[1])
    e[-1] = 1
    fit = linprog(np.tile(1 / u[near], 2), A_eq=np.hstack([G.T, -G.T]), b_eq=e, method="highs") if len(G) >= len(e) else None
    if fit is None or fit.x is None:
      state[i] |= TOO_FEW
      continue
    psi = fit.x[:len(G)] - fit.x[len(G):]
    vals[i] = psi @ F[cloud.who[p[near]]]
    info[i, [NODES, LEBESGUE]] = np.count_nonzero(psi), np.abs(psi).sum()
  return vals, info, state


__all__ = []
