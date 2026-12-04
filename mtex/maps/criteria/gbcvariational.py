# the variational grain boundary criterion (MATLAB @gbcVariational)
#
#   grains = calcGrains(ebsd, variational=1.5 * degree, minPixel=10)
#   grains = calcGrains(ebsd, criterion=gbcVariational(1.5 * degree, share=0.8))
#
# The grains minimise E = length of the boundaries + the sum over the uncut pairs of
# min((s / delta)^2, 1 / share), s the orientation jump of a pair of neighbouring pixels. The
# jumps are misorientation vectors in specimen coordinates, less the slope the parallel pairs on
# the adjacent grid lines predict, after an edge preserving smoothing; consecutive jumps along a
# grid line that turn the same way count once, on the pair in their middle; a pair on a ridge
# counts with twice its excess. The length is the Cauchy-Crofton sum over a stencil of the grid
# directions, their neighbouring sums and on a square grid the knight moves. The minimiser starts
# from the pixels joined by small jumps and merges, splits by minimal cuts and moves parts of
# regions while E falls; at last a strong boundary that ends inside a grain is traced along the
# ridge of the misorientation to the next boundary where that lowers E.
from __future__ import annotations

import numpy as np

from ...geometry.kernels import qconj, qmul, qrot
from ...geometry.units import degree
from ...geometry.display import aligned
from . import _misorientationAngle, grainBoundaryCriterion
from ..kernels import grainKernel


class gbcVariational(grainBoundaryCriterion):
  """the grains as the minimiser of boundary length against orientation jumps; MATLAB's gbcVariational

    grains = calcGrains(ebsd, variational=1.5*degree)
    grains = calcGrains(ebsd, variational=1.5*degree, minPixel=10)
    grains = calcGrains(ebsd, criterion=gbcVariational(1.5*degree, share=0.8))
    grains = calcGrains(smooth(ebsd, l1TVFilter()), variational=2*degree)

  The grains minimise

    E = length of the boundaries + sum over the uncut pairs of min((s/delta)^2, 1/share)

  where s is the jump of the orientation between two neighbouring pixels, less the slope the
  parallel pairs on the adjacent grid lines predict, and after an edge preserving smoothing. A
  boundary is drawn where the jump across it exceeds delta, and it continues through weaker
  stretches as long as share of the closed boundary jumps by delta. A boundary smeared over
  several pixels counts once: consecutive jumps along a grid line that turn the same way are
  summed up and placed on the pair in their middle. A pair on a ridge, where the orientation
  difference across three pairs of its grid line exceeds that across the three pairs on either
  side, counts with twice the excess added. A strong boundary that ends within a grain is
  continued along the ridge of the local misorientation to the next boundary where this lowers
  E, its length discounted by how far the ridge stands above the gradient on either side.

  Like gbcFMC this criterion labels the whole map at once, phase by phase, and answers for every
  pair whether both pixels got the same label. It works on square and hexagonal grids.

  When to use it: boundaries smeared over one to three pixels, where a threshold finds two
  boundaries or none; a threshold close to the orientation noise, since delta may go down to
  three noise levels; grains bent by an orientation gradient, which a threshold cuts into
  terraces. A measured map with orientation noise is best denoised first, by
  smooth(ebsd, l1TVFilter()); the smoothing in here only measures the jumps.

  Input
    delta - jump at which a boundary pays for its length, an angle (1.5 degree)
  Output
    crit - gbcVariational, a grainBoundaryCriterion
  Keywords
    share - least share of a closed boundary that jumps by delta, within (0.5, 1] (0.6)
    minPixel - a smaller region joins the neighbour it differs least from (1)
  See also
    calcGrains, gbcAngle, gbcFMC, l1TVFilter"""

  handlesMinPixel = True
  evaluatesPairs = False

  def __init__(self, delta=1.5 * degree, share=0.6, minPixel=1):
    self.delta, self.share, self.minPixel = float(delta), float(share), int(minPixel)
    if not 0.5 < self.share <= 1:
      raise ValueError("share has to be within (0.5, 1], below it single pixels are cut out along every boundary")

  def setMinPixel(self, minPixel):
    """the same criterion with another smallest region left standing"""
    return gbcVariational(self.delta, self.share, minPixel)

  def evaluate(self, ebsd, i, j):
    """1 for every pair of pixels i, j the minimiser puts into one grain, 0 otherwise, each indexed
    phase on its own; the pairs within a not indexed phase are always connected"""
    i, j = np.asarray(i, dtype=np.int64).reshape(-1), np.asarray(j, dtype=np.int64).reshape(-1)
    ph = ebsd.phaseId.reshape(-1)
    out = np.zeros(len(i))
    q = ebsd.rotations.data.reshape(-1, 4)
    P3 = ebsd.pos.data.reshape(-1, 3).astype(np.float64)
    l = ebsd.lattice
    xy = l.plane.to2d(P3) if l is not None else P3[:, :2]
    for p, fr in enumerate(ebsd.CSList):
      pair = (ph[i] == p) & (ph[j] == p)
      if not pair.any():
        continue
      out[pair] = sameGrain(q, fr, xy, i[pair], j[pair], self.delta, self.share, self.minPixel) if fr.isIndexed else 1
    return out

  def __repr__(self):
    return aligned(f"gbcVariational (delta {self.delta / degree:g}°, share {self.share:g}" + (f", minPixel {self.minPixel}" if self.minPixel > 1 else "") + ")")


# ------------------------------------------------------------------ the minimiser

def sameGrain(q, fr, xy, i, j, delta, share=0.6, minPixel=1):
  """whether the two pixels of every pair i[k], j[k] lie in the same grain of the minimiser, for
  the rotations q and the plane positions xy of the map and the frame fr of their phase"""
  # the pixels the pairs reach numbered by x and then y, as MATLAB stores a map, and the pairs in
  # MATLAB's order, so that a tie is decided as there whatever the order of the map's arrays
  xy = np.asarray(xy, dtype=np.float64)
  ids, ij = np.unique(np.concatenate([i, j]), return_inverse=True)
  N, P = len(ids), len(i)
  d = xy[j] - xy[i]
  X = _round(xy[ids] / np.min(np.hypot(d[:, 0], d[:, 1])) * 4)
  o = np.lexsort((X[:, 1], X[:, 0]))
  node = np.empty(N, dtype=np.int64)
  node[o] = np.arange(N)
  i, j = node[ij[:P]], node[ij[P:]]
  i, j = np.minimum(i, j), np.maximum(i, j)
  order = np.lexsort((i, j))
  q, xy = np.asarray(q, dtype=np.float64)[ids[o]], xy[ids[o]]
  same = np.empty(P, dtype=bool)
  same[order] = _minimiser(q, fr, xy, i[order], j[order], delta, share, minPixel)
  return same


# the labels of the minimiser compared across the pairs of pixels 0..N-1
def _minimiser(q, fr, xy, i, j, delta, share, minPixel):
  N, P = len(q), len(i)

  # every pair points into the upper half plane
  i, j = i.copy(), j.copy()
  d = xy[j] - xy[i]
  h = np.min(np.hypot(d[:, 0], d[:, 1]))
  flip = (d[:, 1] < -h / 8) | ((np.abs(d[:, 1]) <= h / 8) & (d[:, 0] < 0))
  i[flip], j[flip] = j[flip], i[flip].copy()
  d[flip] = -d[flip]

  # misorientation vector of every pair in specimen coordinates, whatever symmetric equivalent a pixel stores
  t = misorientationVector(q, fr, i, j)

  # noise level of a pair, its squared length being chi square with three degrees of freedom
  raw = np.linalg.norm(t, axis=1)
  sigma = max(np.median(raw) / np.sqrt(2 * 2.366), 1e-5)

  e, k = gridDirections(d, h)
  K = len(e)
  e = np.concatenate([e, -e])
  nb, ps = neighbourTable(N, i, j, d, k, K)

  t = removeSlope(t, sigma, d, e, h, i, k, nb, ps)
  J = edgePreserving(t, i, j, N, sigma)
  s = np.linalg.norm(J, axis=1)

  s = integrateRuns(s, J, q, fr, i, j, k, ps, delta)
  s = ridges(s, J, i, j, k, ps, sigma)

  a, b, sb, cl, w = stencil(i, j, s, k, e, nb, ps, h)

  # what a unit of boundary gains over its length, and what cutting a bond changes E by
  gain = np.minimum((sb / delta) ** 2, 1 / share) - 1
  c = -w[cl] * gain

  # start from the pixels connected by small jumps, then merge and split while E falls, first
  # freely, then with the regions below minPixel merged
  L = components(N, i[s < delta / 2], j[s < delta / 2])
  for mp in sorted({1, minPixel}):
    for _ in range(4):
      L = mergeRegions(L, a, b, c, s, mp)
      L, nSplit = splitRegions(L, a, b, c, i, j, s, J, gain[:P], mp)
      if nSplit == 0:
        break
  L = mergeRegions(L, a, b, c, s, minPixel)
  L = moveParts(L, a, b, c, i, j, s, delta, minPixel)
  L = closeWalls(L, a, b, c, w[cl], i, j, raw, sigma, xy, h, e, d, k, delta, share, minPixel)
  return L[i] == L[j]


# the round half away from zero of MATLAB
def _round(x):
  return np.sign(x) * np.floor(np.abs(x) + 0.5)


# labels numbered 0, 1, ... in the order of their values
def _relabel(L):
  present = np.zeros(L.max() + 1, dtype=np.int64)
  present[L] = 1
  return (np.cumsum(present) - 1)[L]


def components(N, i, j):
  """the connected components of N nodes joined by the edges (i, j), numbered from the least node on"""
  from scipy.sparse import coo_matrix
  from scipy.sparse.csgraph import connected_components
  G = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(N, N)).tocsr()
  return connected_components(G, directed=False)[1].astype(np.int64)


def misorientationVector(q, fr, i, j):
  """the misorientation vectors log(inv(q_i) q_j) of the pairs, projected to the identity's
  fundamental region of the proper group and turned into specimen coordinates by q_i"""
  G = fr.sym.properGroup().rotations().data.reshape(-1, 4).astype(np.float64)
  m = qmul(qconj(q[i]), q[j])
  ang = 2 * np.arccos(np.minimum(np.abs(G[:, 0]), 1))
  ang = ang[ang > 1e-3]
  minAngle = ang.min() if len(ang) else np.inf
  out = np.abs(m[:, 0]) < np.cos(minAngle / 4)
  if out.any() and len(G) > 1:
    g = np.argmax(np.abs(m[out] @ G.T), axis=1)
    m[out] = qmul(m[out], qconj(G[g]))
  m[m[:, 0] < 0] *= -1
  n = np.linalg.norm(m[:, 1:], axis=1)
  omega = np.where(n > 0, 2 * np.arctan2(n, np.abs(m[:, 0])) / np.where(n > 0, n, 1), 0)
  return qrot(q[i], omega[:, None] * m[:, 1:])


def gridDirections(d, h):
  """the grid directions, the frequent pair directions sorted by angle, and the direction of every
  pair along the grid, -1 where it runs along none; a pair across filled pixels is included"""
  _, first, cnt = np.unique(_round(4 * d / h), axis=0, return_index=True, return_counts=True)
  e = d[first[cnt >= cnt.max() / 2]]
  e = e[np.argsort(np.arctan2(e[:, 1], e[:, 0]), kind="stable")]
  x = np.abs(d @ np.stack([e[:, 1], -e[:, 0]]))
  k = np.argmin(x, axis=1)
  k[x[np.arange(len(d)), k] > h * h / 8] = -1
  return e, k


def neighbourTable(N, i, j, d, k, K):
  """the neighbour and the pair of every pixel in every grid direction, the last row and P standing for
  none; where several pairs leave a pixel in one direction the nearest counts"""
  P = len(i)
  o = np.argsort(-np.hypot(d[:, 0], d[:, 1]), kind="stable")
  on = o[k[o] >= 0]
  slot = np.concatenate([i[on] * 2 * K + k[on], j[on] * 2 * K + k[on] + K])
  last = len(slot) - 1 - np.unique(slot[::-1], return_index=True)[1]
  nb = np.full((N + 1) * 2 * K, N, dtype=np.int64)
  ps = np.full((N + 1) * 2 * K, P, dtype=np.int64)
  nb[slot[last]] = np.concatenate([j[on], i[on]])[last]
  ps[slot[last]] = np.concatenate([on, on])[last]
  return nb.reshape(N + 1, 2 * K), ps.reshape(N + 1, 2 * K)


def removeSlope(t, sigma, d, e, h, i, k, nb, ps, backend=None):
  """every grid pair loses the slope its parallel pairs predict, large jumps hardly counting"""
  K = nb.shape[1] // 2
  reg = np.append((np.linalg.norm(d - e[np.maximum(k, 0)], axis=1) < h / 8) & (k >= 0), False)
  T = np.vstack([t, np.zeros((1, 3))])
  W = np.append(np.exp(-(np.linalg.norm(t, axis=1) / (3 * sigma)) ** 4), 0) * reg
  t = t.copy()
  loop = grainKernel("removeSlope", backend)
  if loop is not None:
    loop(T, W, reg, nb, ps, i, k, t)
    return t
  for kk in range(K):
    # the parallel pairs one line across, and how far they correlate with the pair
    edge = ps[:, kk]
    u, We = T[edge], W[edge]
    side, sideMass, cv, vr = np.zeros_like(u), np.zeros(len(edge)), 0.0, 0.0
    for ll in range(2 * K):
      if ll in (kk, kk + K):
        continue
      adj = edge[nb[:, ll]]
      v = T[adj]
      w = W[adj] * reg[ps[:, ll]]
      side += w[:, None] * v
      sideMass += w
      cv += np.sum(We * w * np.sum(u * v, axis=1))
      vr += np.sum(We * w * (np.sum(u * u, axis=1) + np.sum(v * v, axis=1))) / 2
    if cv <= 0:
      continue
    # their mean two pixels back and forth, the pair itself left out, shrunk by the correlation
    val, mass, tot = We[:, None] * u + side, We + sideMass, sideMass.copy()
    f, b = nb[:, kk], nb[:, kk + K]
    for n in (b, b[b], f, f[f]):
      side += val[n]
      tot += mass[n]
    on = np.flatnonzero((k == kk) & reg[:-1])
    t[on] -= side[i[on]] / np.maximum(1, tot[i[on]] + vr / cv - 1)[:, None]
  return t


def edgePreserving(t, i, j, N, sigma, backend=None):
  """edge preserving smoothing: every pixel moves towards its neighbours within c noise levels; the
  jumps of the pairs after it"""
  cs = 2 * 2.0 ** (-np.arange(8) / 2)
  m = np.zeros((N, 3))
  loop = grainKernel("edgePreserving", backend)
  if loop is not None:
    loop(t, i, j, sigma, cs, m)
    return t + m[j] - m[i]
  a, b = np.concatenate([i, j]), np.concatenate([j, i])
  tt = np.vstack([t, -t])
  for c in cs:
    dm = tt + m[b] - m[a]
    w = np.exp(-np.sum(dm * dm, axis=1) / (2 * (c * sigma) ** 2))
    num = np.stack([np.bincount(a, w * dm[:, x], minlength=N) for x in range(3)], axis=1)
    m = m + num / (np.bincount(a, w, minlength=N) + 1)[:, None]
  return t + m[j] - m[i]


def integrateRuns(s, J, q, fr, i, j, k, ps, delta):
  """consecutive pairs of a grid line that turn the same way are one boundary, its jump is the length
  of their sum and sits on the pair in its middle"""
  P, K = len(s), ps.shape[1] // 2
  s1, J1 = np.append(s, 0), np.vstack([J, np.zeros((1, 3))])
  on = k >= 0

  # the pair before along the line
  pr = np.full(P, P)
  pr[on] = ps[i[on], k[on] + K]

  # the turn across both pairs, above 10 degree taken from the orientations
  inn = np.append(on & (s > delta / 2), False)
  both = np.flatnonzero(inn[:P] & inn[pr])
  turn = np.linalg.norm(J[both] + J1[pr[both]], axis=1)
  big = np.maximum(s[both], s1[pr[both]]) > 10 * degree
  if big.any():
    turn[big] = _misorientationAngle(fr, q[i[pr[both[big]]]], q[j[both[big]]])
  both = both[turn >= 0.9 * (s[both] + s1[pr[both]])]

  # number the runs from their first pair on, cum the jump summed up so far
  first = inn[:P].copy()
  first[both] = False
  f = np.flatnonzero(first)
  nRun = len(f)
  nxt = np.full(P, -1)
  nxt[pr[both]] = both
  run = np.full(P, -1)
  run[f] = np.arange(len(f))
  cum = s.copy()
  while len(f):
    f = nxt[f]
    f = f[f >= 0]
    run[f] = run[pr[f]]
    cum[f] = cum[pr[f]] + s[f]

  r = np.flatnonzero(run >= 0)
  R = run[r]
  tot = np.linalg.norm(np.stack([np.bincount(R, J[r, x], minlength=nRun) for x in range(3)], axis=1), axis=1)
  half = np.bincount(R, s[r]) / 2
  # a run is one boundary where its sum holds 0.9 of its jumps
  r = r[tot[run[r]] >= 1.8 * half[run[r]]]
  mid = (cum[r] >= half[run[r]]) & (cum[r] - s[r] < half[run[r]])
  s = s.copy()
  s[r] = mid * tot[run[r]]
  return s


def ridges(s, J, i, j, k, ps, sigma):
  """a pair on a ridge of its grid line gains twice the excess of the orientation difference across
  the three pairs centred at it over that across the three pairs on either side and three noise levels"""
  P, K = len(s), ps.shape[1] // 2
  k1 = np.maximum(k, 0)
  nx = np.append(ps[j, k1], P)
  pv = np.append(ps[i, k1 + K], P)
  nx[:P][k < 0] = P
  pv[:P][k < 0] = P
  JJ = np.vstack([J, np.full((1, 3), np.nan)])
  c = np.linalg.norm(JJ + JJ[nx] + JJ[pv], axis=1)
  n, v = nx[:P], pv[:P]
  r = np.append(np.fmax(c[:P] - np.fmax(c[pv[pv[v]]], c[nx[nx[n]]]) - 3 * sigma, 0), 0)

  # only at a maximum along the line, on the largest jump of the three
  sp = np.append(s, 0)
  return s + 2 * r[:P] * ((r[:P] >= r[n]) & (r[:P] > r[v]) & (s >= np.maximum(sp[n], sp[v])))


def walk(nb, ps, s1, path):
  """end pixel and largest jump of a path of grid directions from every pixel"""
  N = nb.shape[0] - 1
  c, m = np.arange(N), np.zeros(N)
  for kd in path:
    m = np.maximum(m, s1[ps[c, kd]])
    c = nb[c, kd]
  return c, m


def stencil(i, j, s, k, e, nb, ps, h):
  """the stencil: the pairs, the sums of two neighbouring grid directions, on a square grid the knight
  moves, with their largest jumps, their classes and the Cauchy-Crofton weights of the classes"""
  N, K = nb.shape[0] - 1, nb.shape[1] // 2
  paths = [[0, 1], [0, 1, 0], [1, 0, 1]] if K == 2 else [[0, 1]]
  a, b, sb, cl, v = [i], [j], [s], [k], list(e[:K])
  s1 = np.append(s, 0)
  for path in paths:
    for kk in range(K):
      pk = (kk + np.array(path)) % (2 * K)
      c1, m1 = walk(nb, ps, s1, pk)
      c2, m2 = walk(nb, ps, s1, pk[::-1])
      c = np.minimum(c1, c2)
      ok = (c < N) & (c != np.arange(N))
      v.append(e[pk].sum(axis=0))
      a.append(np.flatnonzero(ok))
      b.append(c[ok])
      sb.append(np.maximum(m1[ok], m2[ok]))
      cl.append(np.full(np.count_nonzero(ok), len(v) - 1))
  a, b, sb, cl, v = np.concatenate(a), np.concatenate(b), np.concatenate(sb), np.concatenate(cl), np.array(v)

  # Cauchy-Crofton weights of the stencil, a pair off the grid directions counts as one along them
  ang = np.mod(np.arctan2(v[:, 1], v[:, 0]), np.pi)
  o = np.argsort(ang, kind="stable")
  gap = np.diff(np.append(ang[o], ang[o[0]] + np.pi))
  w = np.empty(len(v))
  w[o] = (gap + np.roll(gap, 1)) / 2
  with np.errstate(invalid="ignore"):
    w = w * abs(np.linalg.det(e[:2])) / (2 * h * np.linalg.norm(v, axis=1))
  cl[cl < 0] = 0
  return a, b, sb, cl, w


# the largest entry of every row of a sparse matrix and its first column, -inf and -1 where a row is empty
def _rowMax(X):
  X = X.tocsr()
  X.sort_indices()
  n = X.shape[0]
  val, col = np.full(n, -np.inf), np.full(n, -1)
  nz = np.flatnonzero(np.diff(X.indptr))
  if len(nz):
    row = np.repeat(np.arange(n), np.diff(X.indptr))
    val[nz] = np.maximum.reduceat(X.data, X.indptr[nz])
    hit = X.data == val[row]
    first = np.full(n, np.iinfo(np.int64).max)
    np.minimum.at(first, row[hit], X.indices[hit])
    col[nz] = first[nz]
  return val, col


# a sparse n x n matrix summed over the entries (r, c)
def _sparse(r, c, v, n):
  from scipy.sparse import coo_matrix
  M = coo_matrix((v, (r, c)), shape=(n, n)).tocsr()
  M.sum_duplicates()
  return M


# the matrix of the merged regions, S' A S without the diagonal, map numbering the new regions
def _collapse(A, mp, n):
  A = A.tocoo()
  keep = mp[A.row] != mp[A.col]
  return _sparse(mp[A.row[keep]], mp[A.col[keep]], A.data[keep], n)


def mergeRegions(L, a, b, c, s, minPixel):
  """regions with a common pair merge while it lowers E: every region picks the neighbour it gains
  most with, mutual picks merge; then the regions below minPixel join the neighbour with the least
  mean jump across their common boundary"""
  L = _relabel(L)
  n, P = L.max() + 1, len(s)
  cut = np.flatnonzero(L[a] != L[b])
  A = _sparse(L[a[cut]], L[b[cut]], c[cut], n)
  A = A + A.T
  cut = cut[cut < P]
  D = _sparse(L[a[cut]], L[b[cut]], np.ones(len(cut)), n)
  D = D + D.T
  sz = np.bincount(L, minlength=n)

  root = np.arange(n)
  while True:
    gain, best = _rowMax(A.multiply(D > 0))
    r = np.flatnonzero(gain > 1e-9)
    r = r[(best[best[r]] == r) & (r < best[r])]
    if len(r) == 0:
      # sorted by mean jump the best neighbour of a small region is written last
      Dc = D.tocoo()
      o = np.lexsort((Dc.row, Dc.col))
      r, nbr, dv = Dc.row[o], Dc.col[o], Dc.data[o]
      small = sz[r] < minPixel
      r, nbr, dv = r[small], nbr[small], dv[small]
      if len(r) == 0:
        break
      B = _sparse(root[L[a[:P]]], root[L[b[:P]]], s, A.shape[0])
      B = B + B.T
      o = np.argsort(-np.asarray(B[r, nbr]).ravel() / dv, kind="stable")
      best = np.arange(A.shape[0])
      at = len(o) - 1 - np.unique(r[o][::-1], return_index=True)[1]
      best[r[o][at]] = nbr[o][at]
      idx = np.arange(A.shape[0])
      r = np.flatnonzero(((best[best] == idx) & (idx < best)) | ((sz[best] >= minPixel) & (sz < minPixel)))
      if len(r) == 0:
        break
    mp = np.arange(A.shape[0])
    mp[r] = best[r]
    mp = _relabel(mp)
    m = mp.max() + 1
    A, D = _collapse(A, mp, m), _collapse(D, mp, m)
    sz = np.bincount(mp, sz, minlength=m).astype(np.int64)
    root = mp[root]
  return root[L]


def splitRegions(L, a, b, c, i, j, s, J, gain, minPixel):
  """regions split along an open boundary: the uncut pairs of a region that jump within 60 degree of
  its strongest pair pull their two pixels to opposite sides, by the gain of a unit of boundary. A
  minimal cut weighs this against the length it takes, and it stays where E falls and no piece is
  below minPixel"""
  N, nSplit = len(L), 0
  with np.errstate(invalid="ignore", divide="ignore"):
    U = J / np.linalg.norm(J, axis=1)[:, None]
  tried = np.zeros(len(i), dtype=bool)
  for _ in range(5):
    L = _relabel(L)
    nR = L.max() + 1
    r = np.flatnonzero((L[i] == L[j]) & (gain >= 0) & ~tried)
    if len(r) == 0:
      break

    # sorted by jump the strongest pair of a region is written last
    r = r[np.argsort(s[r], kind="stable")]
    seed = np.zeros(nR, dtype=np.int64)
    at = len(r) - 1 - np.unique(L[i[r]][::-1], return_index=True)[1]
    seed[L[i[r[at]]]] = r[at]
    al = np.sum(U[r] * U[seed[L[i[r]]]], axis=1)
    keep = np.abs(al) > 0.5
    r, al = r[keep], al[keep]
    src = np.concatenate([i[r[al > 0]], j[r[al < 0]]])
    snk = np.concatenate([j[r[al > 0]], i[r[al < 0]]])
    pull = gain[np.concatenate([r[al > 0], r[al < 0]])]

    # minimal cut within the regions, the network of those with a pair to pull apart
    seeded = np.zeros(nR, dtype=bool)
    seeded[L[src]] = True
    inn = np.flatnonzero((L[a] == L[b]) & seeded[L[a]])
    cap = np.maximum(c[inn], 1e-3)
    side = minCut(N, a[inn], b[inn], cap, np.bincount(src, pull, minlength=N), np.bincount(snk, pull, minlength=N))

    # the pieces as regions
    Ln = L + side * nR
    keep = Ln[i] == Ln[j]
    Ln = components(N, i[keep], j[keep])

    # what every split changes E by
    inn = inn[Ln[a[inn]] != Ln[b[inn]]]
    sz = np.bincount(Ln)
    smallest = np.full(nR, np.iinfo(np.int64).max)
    np.minimum.at(smallest, L, sz[Ln])
    ok = (np.bincount(L[a[inn]], c[inn], minlength=nR) < -1e-9) & (smallest >= minPixel)
    tried[r[~ok[L[i[r]]]]] = True
    L = np.where(ok[L], Ln + nR, L)
    nSplit += np.count_nonzero(ok)
  return L, nSplit


def minCut(n, u, v, cap, source, sink, backend=None):
  """the source side of a minimal cut of the network of n nodes joined by the edges u - v of
  capacity cap both ways, source[x] the capacity of the arc from the source to node x and sink[x]
  that of the arc from x to the sink: the nodes the source reaches in the residual network of a
  maximal flow, a residual capacity up to 1e-12 of the largest counting as none"""
  # every arc paired with its reverse, in compressed rows by a stable sort of the tails
  m = len(u)
  tail, head = np.concatenate([u, v]), np.concatenate([v, u])
  order = np.argsort(tail, kind="stable")
  pos = np.empty(2 * m, dtype=np.int64)
  pos[order] = np.arange(2 * m)
  start = np.concatenate([[0], np.cumsum(np.bincount(tail, minlength=n))])
  sis = pos[(order + m) % (2 * m)]
  rc = np.concatenate([cap, cap]).astype(np.float64)[order]
  tail, head = tail[order], head[order]
  loop = grainKernel("maxFlow", backend)
  if loop is not None:
    side = np.zeros(n, dtype=np.bool_)
    tr = np.asarray(source, dtype=np.float64) - sink
    loop(start, head, rc, sis, tr, 1e-12 * max(np.abs(tr).max(initial=0), rc.max(initial=0)), side)
    return side
  return _minCutScipy(n, tail, head, rc, source, sink)


# the minimal cut by SciPy's maximum flow, on the capacities scaled to integers, the source and the
# sink the nodes n and n + 1
def _minCutScipy(n, tail, head, cap, source, sink):
  from scipy.sparse import coo_matrix
  from scipy.sparse.csgraph import breadth_first_order, maximum_flow
  s, t = np.flatnonzero(source > 0), np.flatnonzero(sink > 0)
  tail = np.concatenate([tail, np.full(len(s), n), t])
  head = np.concatenate([head, s, np.full(len(t), n + 1)])
  cap = np.concatenate([cap, source[s], sink[t]])
  # the largest power of two that keeps the flow within 32 bits, which leaves integers exact
  scale = 2.0 ** np.floor(np.log2((2**31 - 2) / max(source.sum(), cap.max(), 1e-300)))
  use = cap > 0
  C = coo_matrix((np.floor(cap[use] * scale).astype(np.int32), (tail[use], head[use])), shape=(n + 2, n + 2)).tocsr()
  Rs = (C - maximum_flow(C, n, n + 1).flow).tocoo()
  keep = Rs.data > 0
  Rn = coo_matrix((np.ones(np.count_nonzero(keep)), (Rs.row[keep], Rs.col[keep])), shape=(n + 2, n + 2)).tocsr()
  side = np.zeros(n + 2, dtype=bool)
  side[breadth_first_order(Rn, n, directed=True, return_predecessors=False)] = True
  return side[:n]


def moveParts(L, a, b, c, i, j, s, delta, minPixel):
  """a part of a region held together by small jumps moves to a neighbouring region where E falls
  and its region stays in one piece of minPixel pixels. Per round a region takes part in one move,
  the one gaining most, so the moves of a round do not change each other's gain"""
  from scipy.sparse import coo_matrix
  N = len(L)
  for _ in range(50):
    L = _relabel(L)
    nR = L.max() + 1
    inn = (s < delta / 2) & (L[i] == L[j])
    part = components(N, i[inn], j[inn])
    nP = part.max() + 1
    own = np.zeros(nP, dtype=np.int64)
    np.maximum.at(own, part, L)

    # bonds of every part into every region, and the regions it touches
    x = np.flatnonzero(part[a] != part[b])
    M = coo_matrix((np.concatenate([c[x], c[x]]), (np.concatenate([part[a[x]], part[b[x]]]), np.concatenate([L[b[x]], L[a[x]]]))), shape=(nP, nR)).tocsr()
    M.sum_duplicates()
    x = np.flatnonzero(L[i] != L[j])
    T = coo_matrix((np.ones(2 * len(x)), (np.concatenate([part[i[x]], part[j[x]]]), np.concatenate([L[j[x]], L[i[x]]]))), shape=(nP, nR)).tocsc()
    T.sum_duplicates()
    T.sort_indices()
    p, r = T.indices.astype(np.int64), np.repeat(np.arange(nR), np.diff(T.indptr))
    if len(p) == 0:
      break

    # what E falls by
    g = np.asarray(M[p, r]).ravel() - np.asarray(M[p, own[p]]).ravel()
    o = np.argsort(-g, kind="stable")
    g, p, r = g[o], p[o], r[o]
    n = np.count_nonzero(g > 1e-9)
    first = np.full(nR, n)
    np.minimum.at(first, np.concatenate([own[p[:n]], r[:n]]), np.concatenate([np.arange(n), np.arange(n)]))
    k = np.flatnonzero((first[own[p[:n]]] == np.arange(n)) & (first[r[:n]] == np.arange(n)))
    new = own.copy()
    new[p[k]] = r[k]
    Ln = new[part]

    # a move stays where what is left of the region is one piece of minPixel pixels
    same = Ln[i] == Ln[j]
    piece = components(N, i[same], j[same])
    lo, hi = np.full(nR, N), np.full(nR, -1)
    np.minimum.at(lo, Ln, piece)
    np.maximum.at(hi, Ln, piece)
    cnt = np.bincount(Ln, minlength=nR)
    ok = ((lo == hi) | (cnt == 0)) & (cnt >= minPixel)
    k = k[ok[own[p[k]]]]
    if len(k) == 0:
      break
    own[p[k]] = r[k]
    L = own[part]
  return L


# ------------------------------------------------------------------ the closing of walls

def closeWalls(L, a, b, c, wc, i, j, raw, sigma, xy, h, e, d, k, delta, share, minPixel):
  """a chain of strong uncut pairs splits its region where a ridge of the misorientation continues
  both its ends to a boundary, its length discounted by how far the ridge stands above its banks"""
  K = len(e) // 2
  reg = (k >= 0) & (np.linalg.norm(d - e[np.maximum(k, 0)], axis=1) < h / 8)
  core = np.flatnonzero(reg & (L[i] == L[j]) & (raw > max(2 * delta, 6 * sigma)))
  if len(core) < 5 or K not in (2, 3) or abs(abs(np.linalg.det(e[:2])) / h**2 - np.sin(np.pi / K)) > 0.05:
    return L
  L = L.copy()
  xy = (xy - xy[0]) / h
  basis = e[:2] / h

  # the chains: unbranched with two ends and at least five pairs, the longest first
  p, q = corners(xy, i[core], j[core], basis, K)
  n = len(core)
  rows = np.concatenate([np.column_stack([L[i[core]], p]), np.column_stack([L[i[core]], q])])
  v = np.unique(rows, axis=0, return_inverse=True)[1].ravel()
  nv = v.max() + 1
  comp = components(nv, v[:n], v[n:])
  deg = np.bincount(v, minlength=nv)
  group = comp[v[:n]]
  cnt = np.bincount(group)
  nC = comp.max() + 1
  ids = np.flatnonzero((cnt >= 5) & (np.bincount(comp, deg == 1, minlength=nC) == 2) & (np.bincount(comp, deg > 2, minlength=nC) == 0))
  ids = ids[np.argsort(-cnt[ids], kind="stable")]
  last = L.max()

  for gid in ids:
    chain = core[group == gid]
    r = L[i[chain[0]]]
    if np.any((L[i[chain]] != r) | (L[j[chain]] != r)):
      continue
    bonds = np.flatnonzero((L[i] == r) & (L[j] == r))
    nodes, uv = np.unique(np.concatenate([i[bonds], j[bonds]]), return_inverse=True)
    n, N = len(bonds), len(nodes)
    u, v = uv[:n], uv[n:]
    ind = np.full(len(L), -1)
    ind[nodes] = np.arange(N)
    z = np.flatnonzero((L[a] == r) & (L[b] == r))
    f, t, cost, weight = ind[a[z]], ind[b[z]], c[z], wc[z]

    # local mean misorientation, twice averaged over the pairs of a pixel
    uu = np.concatenate([u, v])
    mass = np.bincount(uu, minlength=N)
    grad = raw[bonds]
    for _ in range(2):
      kam = np.bincount(uu, np.concatenate([grad, grad]), minlength=N) / mass
      grad = (kam[u] + kam[v]) / 2

    # trace from both ends of the chain along the dual grid, the ridge being cheap
    good = reg[bonds]
    ed = bonds[good]
    isCore = np.isin(bonds, chain)
    pp, qq = corners(xy, i[ed], j[ed], basis, K)
    vert, pq = np.unique(np.concatenate([pp, qq]), axis=0, return_inverse=True)
    pq = pq.ravel()
    pos = vert @ basis / 6
    m = len(ed)
    pp, qq = pq[:m], pq[m:]
    nV = len(pos)
    wall = isCore[good]
    ends = np.bincount(np.concatenate([pp[wall], qq[wall]]), minlength=nV)
    tips = np.flatnonzero(ends == 1)
    if len(tips) != 2 or np.linalg.norm(pos[tips[0]] - pos[tips[1]]) < 3:
      continue
    border = np.bincount(np.concatenate([pp, qq]), minlength=nV) < 6 - K
    resistance = 1 / ((sigma + grad[good]) ** 2 * (1 + np.minimum(raw[ed] / delta, 1)))
    mid = (pos[pp[wall]] + pos[qq[wall]]) / 2
    blocked = ends != 0
    cut = wall.copy()
    ok = False
    for tip in tips:
      near = np.argsort(np.linalg.norm(mid - pos[tip], axis=1), kind="stable")
      path, blocked, ok = followRidge(pp, qq, pos, tip, pos[tip] - mid[near[:5]].mean(axis=0), border, blocked, resistance)
      if not ok:
        break
      cut[path] = True
    if not ok:
      continue

    # the cut has to leave exactly two pieces of minPixel pixels
    keep = np.ones(n, dtype=bool)
    keep[good] = ~cut
    part = components(N, u[keep], v[keep])
    if part.max() != 1 or np.any((part[u] == part[v]) != keep):
      continue
    if np.bincount(part).min() < minPixel:
      continue

    # a continuation of five pairs or more costs less where it stands above the gradient of its
    # banks, the net gain per length at most that of a sharp jump
    cutz = part[f] != part[t]
    costs = cost[cutz]
    cross = part[u] != part[v]
    if np.count_nonzero(cross & ~isCore) >= 5:
      flank = bankGradient(u, v, cross, kam)
      ff, tt, ww = f[cutz], t[cutz], weight[cutz]
      ratio = np.minimum(1, np.maximum(8 * sigma / np.sqrt(np.pi), flank[ff] + flank[tt]) / np.maximum(kam[ff] + kam[tt], np.finfo(float).eps))
      costs = np.maximum(-ww * (1 / share - 1), costs - ww * (1 - ratio**2))
    if costs.sum() < -1e-9:
      last += 1
      L[nodes[part == 1]] = last
  return L


def corners(xy, i, j, basis, K):
  """the two dual vertices of a pair in sixths of a cell, square corners or triangle centroids"""
  d = xy[j] - xy[i]
  m = (xy[i] + xy[j]) / 2
  off = np.column_stack([-d[:, 1], d[:, 0]]) / (2 * np.sqrt(2 * K - 3))
  inv = np.linalg.inv(basis)
  return _round(6 * ((m + off) @ inv)).astype(np.int64), _round(6 * ((m - off) @ inv)).astype(np.int64)


def followRidge(p, q, pos, here, tangent, border, blocked, resistance):
  """the cheapest path to a five cell forward window, advanced halfway, until a boundary is reached"""
  from scipy.sparse import coo_matrix
  from scipy.sparse.csgraph import dijkstra
  path = []
  blocked = blocked.copy()
  nt = np.linalg.norm(tangent)
  if nt == 0:
    return np.zeros(0, dtype=np.int64), blocked, False
  tangent = tangent / nt
  while not border[here]:
    off = pos - pos[here]
    rad = np.hypot(off[:, 0], off[:, 1])
    fwd = off @ tangent
    av = ~blocked & (fwd >= -1e-7) & (rad <= 6)
    av[here] = True
    ed = np.flatnonzero(av[p] & av[q])
    if len(ed) == 0:
      return np.zeros(0, dtype=np.int64), blocked, False
    nodes, pq = np.unique(np.concatenate([p[ed], q[ed]]), return_inverse=True)
    m = len(ed)
    src = np.flatnonzero(nodes == here)
    goal = np.flatnonzero(((rad[nodes] >= 5) | border[nodes]) & (fwd[nodes] > 1e-7))
    if len(src) == 0 or len(goal) == 0:
      return np.zeros(0, dtype=np.int64), blocked, False
    src = src[0]
    pen = 1 + (1 - fwd / np.maximum(rad, np.finfo(float).eps)) ** 2
    wt = resistance[ed] * (pen[p[ed]] + pen[q[ed]]) / 2
    fr, to = np.concatenate([pq[:m], pq[m:]]), np.concatenate([pq[m:], pq[:m]])
    wt, ed = np.concatenate([wt, wt]), np.concatenate([ed, ed])
    step = (rad[nodes[fr]] < 5) & ~border[nodes[fr]]
    nN = len(nodes)
    G = coo_matrix((wt[step], (fr[step], to[step])), shape=(nN, nN)).tocsr()
    bond = coo_matrix((ed[step] + 1, (fr[step], to[step])), shape=(nN, nN)).tocsr()
    dist, tree = dijkstra(G, directed=True, indices=src, return_predecessors=True)
    score = dist[goal] / np.maximum(rad[nodes[goal]], 3 * border[nodes[goal]])
    g = np.argmin(score)
    if not np.isfinite(score[g]):
      return np.zeros(0, dtype=np.int64), blocked, False
    z = goal[g]
    dest = nodes[z]
    trail = [z]
    while z != src:
      z = tree[z]
      trail.insert(0, z)
    tangent = tangent / 2 + off[dest] / rad[dest]
    tangent = tangent / np.linalg.norm(tangent)
    if not border[dest]:
      trail = trail[:1 + int(np.ceil((len(trail) - 1) / 2))]
    trail = np.array(trail)
    path.append(np.asarray(bond[trail[:-1], trail[1:]]).ravel() - 1)
    here = nodes[trail[-1]]
    blocked[nodes[trail]] = True
  return np.concatenate(path) if path else np.zeros(0, dtype=np.int64), blocked, True


def bankGradient(u, v, cross, kam):
  """the mean gradient three steps inside either bank, carried back to the cut"""
  N = len(kam)
  depth = np.full(N, 4)
  depth[np.concatenate([u[cross], v[cross]])] = 0
  for dd in range(3):
    nx = (depth[u] == dd) | (depth[v] == dd)
    ix = np.concatenate([u[nx], v[nx]])
    depth[ix] = np.minimum(depth[ix], dd + 1)
  flank = kam.copy()
  for dd in (2, 1, 0):
    x = (depth[u] == dd) & (depth[v] == dd + 1)
    y = (depth[v] == dd) & (depth[u] == dd + 1)
    nr, fr = np.concatenate([u[x], v[y]]), np.concatenate([v[x], u[y]])
    mass = np.bincount(nr, minlength=N)
    val = np.bincount(nr, flank[fr], minlength=N)
    ix = mass > 0
    flank[ix] = val[ix] / mass[ix]
  return flank


__all__ = ["gbcVariational"]
