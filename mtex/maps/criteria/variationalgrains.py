# grains as the minimiser of boundary length against orientation jumps (MATLAB @gbcVariational)
#
#   grains = calcGrains(ebsd, variational=1.5 * degree, minPixel=10)
#   grains = calcGrains(ebsd, variational=1.5 * degree, share=0.8)
#   grains = calcGrains(ebsd, gbcVariational(2 * degree, share=0.6))
#
# The grains minimise E = length of the boundaries + the sum over the uncut pairs of
# min((s / delta)^2, 1 / share), s the jump of the orientation between two neighbouring pixels.
# The jump is measured as a misorientation vector in specimen coordinates, less the slope the
# parallel pairs on the adjacent grid lines predict, after an edge preserving smoothing;
# consecutive jumps along a grid line that turn the same way count once, on the pair in their
# middle, and a pair on a ridge of the misorientation gains its excess. The length is measured by
# a Cauchy-Crofton stencil of 16 neighbours on a square grid and 12 on a hexagonal one. The
# minimiser starts from the pixels joined by small jumps, merges and splits regions while E falls
# (a split by a minimal cut), moves parts held together by small jumps to a neighbour, and
# continues strong boundaries that end within a grain along the ridge of the misorientation.
# Every pixel is numbered in MATLAB's order of the map, so that ties are broken as there.
from __future__ import annotations

import numpy as np

from ...geometry.kernels import bestDot, qconj, qmul, qrot
from ...geometry.units import degree
from ...geometry.display import aligned
from . import _misorientationAngle, grainBoundaryCriterion
from ..kernels import _minCutLoop, grainKernel


class gbcVariational(grainBoundaryCriterion):
  """grains as the minimiser of boundary length against orientation jumps; MATLAB's gbcVariational

    crit = gbcVariational(1.5*degree)                       # delta, the jump that pays for a boundary
    crit = gbcVariational(1.5*degree, share=0.8)            # fewer boundaries continued through weak stretches
    grains = calcGrains(ebsd, variational=1.5*degree, minPixel=10)      # by the keyword of calcGrains
    grains = calcGrains(smooth(ebsd, l1TVFilter()), variational=2*degree)  # a noisy map denoised first

  The grains minimise

    E = length of the boundaries + sum over the uncut pairs of min((s/delta)^2, 1/share)

  where s is the jump of the orientation between two neighbouring pixels less the slope the
  parallel pairs on the adjacent grid lines predict, and after an edge preserving smoothing. A
  boundary is drawn where the jump across it exceeds delta, and it continues through weaker
  stretches as long as share of the closed boundary jumps by delta. A boundary smeared over
  several pixels counts once: consecutive jumps along a grid line that turn the same way are
  summed up and placed on the pair in their middle. A pair on a ridge, where the orientation
  difference across three pairs of its grid line exceeds that across the three pairs on either
  side, counts with twice the excess added. A strong boundary that ends within a grain is
  continued along the ridge of the local misorientation to the next boundary where this lowers
  E, its length discounted by how far the ridge stands above the gradient on either side.

  Like gbcFMC the criterion labels the whole map at once, phase by phase, and answers for every
  pair whether both pixels got the same label. It works on square and hexagonal grids.

  When to use it: boundaries smeared over one to three pixels, where a threshold finds two
  boundaries or none; a threshold close to the orientation noise, as delta may go down to three
  noise levels and one delta serves maps of different noise; grains bent by an orientation
  gradient, which a threshold cuts into terraces. On a map of little noise calcGrains with an
  angle and closeInnerBoundary finds more of the low angle boundaries of a subgrain structure.
  A measured map with orientation noise is best denoised first, by smooth(ebsd, l1TVFilter());
  the smoothing in here only measures the jumps.

  Input
    delta - the jump at which a boundary pays for its length, 1.5 degree
  Output
    crit - gbcVariational, a grainBoundaryCriterion
  Keywords
    share - the least share of a closed boundary that jumps by delta, within (0.5, 1], 0.6
    minPixel - a smaller region joins the neighbour it differs least from, 1
  See also
    calcGrains, gbcAngle, gbcFMC, l1TVFilter, GrainReconstructionDeformed"""

  handlesMinPixel = True
  evaluatesPairs = False

  def __init__(self, delta=1.5 * degree, share=0.6, minPixel=1):
    self.delta, self.share, self.minPixel = float(delta), float(share), int(minPixel)
    if not 0.5 < self.share <= 1:
      raise ValueError("share has to be within (0.5, 1], below it single pixels are cut out along every boundary")

  def setMinPixel(self, minPixel):
    """the same criterion with another smallest region"""
    return gbcVariational(self.delta, self.share, minPixel)

  def evaluate(self, ebsd, i, j):
    """1 for every pair of pixels i, j the minimiser puts into one grain, 0 otherwise, each indexed
    phase on its own; the pairs within a not indexed phase are always connected"""
    from ..segment import matlabRank
    i, j = np.asarray(i, dtype=np.int64).reshape(-1), np.asarray(j, dtype=np.int64).reshape(-1)
    ph = ebsd.phaseId.reshape(-1)
    out = np.zeros(len(i))
    if len(i) == 0:
      return out
    rank = matlabRank(ebsd)
    q = ebsd.rotations.data.reshape(-1, 4).astype(np.float64)
    l = ebsd.lattice
    P3 = ebsd.pos.data.reshape(-1, 3).astype(np.float64)
    xy = l.plane.to2d(P3) if l is not None else P3[:, :2]
    for p, fr in enumerate(ebsd.CSList):
      pair = np.flatnonzero((ph[i] == p) & (ph[j] == p) & (i != j))
      if len(pair) == 0:
        continue
      if not fr.isIndexed:
        out[pair] = 1
        continue
      # every pair once, from the earlier pixel in MATLAB's order, sorted as MATLAB lists them
      ri, rj = rank[i[pair]], rank[j[pair]]
      lo, hi = np.minimum(ri, rj), np.maximum(ri, rj)
      key, inv = np.unique(hi * len(rank) + lo, return_inverse=True)
      lo, hi = key % len(rank), key // len(rank)
      pixel = np.empty(len(rank), dtype=np.int64)
      pixel[rank] = np.arange(len(rank))
      same = sameGrain(q[pixel], fr, xy[pixel], lo, hi, self)
      out[pair] = same[inv.reshape(-1)]
    return out

  def __repr__(self):
    return aligned(f"gbcVariational (delta {self.delta / degree:g}°, share {self.share:g}" + (f", minPixel {self.minPixel}" if self.minPixel > 1 else "") + ")")


def sameGrain(q, fr, xy, i, j, crit):
  """whether the two pixels of every pair lie in one grain of the minimiser; the pixels i, j index
  the rotations q and positions xy of the map, and come in MATLAB's order"""
  ids, ij = np.unique(np.concatenate([i, j]), return_inverse=True)
  ij = ij.reshape(-1)
  N, P = len(ids), len(i)
  q, xy = q[ids], np.asarray(xy[ids], dtype=float)
  delta, share = crit.delta, crit.share

  # every pair points into the upper half plane
  i, j = ij[:P].copy(), ij[P:].copy()
  d = xy[j] - xy[i]
  h = np.linalg.norm(d, axis=1).min()
  flip = (d[:, 1] < -h / 8) | ((np.abs(d[:, 1]) <= h / 8) & (d[:, 0] < 0))
  i[flip], j[flip] = j[flip], i[flip]
  d[flip] = -d[flip]

  # the misorientation vector of every pair in specimen coordinates, whatever symmetric equivalent a pixel stores
  t = _misorientationVectors(q, fr, i, j)

  # the noise level of a pair, its squared length being chi square with three degrees of freedom
  raw = np.linalg.norm(t, axis=1)
  sigma = max(np.median(raw) / np.sqrt(2 * 2.366), 1e-5)

  # the grid directions are the frequent pair directions, sorted by angle
  _, r, k = np.unique(_round(4 * d / h), axis=0, return_index=True, return_inverse=True)
  n = np.bincount(k.reshape(-1))
  e = d[r[n >= n.max() / 2]]
  e = e[np.argsort(np.arctan2(e[:, 1], e[:, 0]), kind="stable")]
  K = len(e)

  # k numbers the direction of every pair along the grid, from 1, a pair across filled pixels included
  x = np.abs(d @ np.stack([e[:, 1], -e[:, 0]]))
  k = np.argmin(x, axis=1) + 1
  k[x[np.arange(P), k - 1] > h ** 2 / 8] = 0
  e = np.vstack([e, -e])

  # the neighbour and the pair of every pixel in every grid direction, the last row and P standing
  # for none, the nearest written last
  o = np.argsort(-np.linalg.norm(d, axis=1), kind="stable")
  on = o[k[o] > 0]
  nb = np.full((N + 1, 2 * K), N, dtype=np.int64)
  ps = np.full((N + 1, 2 * K), P, dtype=np.int64)
  rows, cols = np.concatenate([i[on], j[on]]), np.concatenate([k[on] - 1, k[on] - 1 + K])
  _lastWins(nb, rows, cols, np.concatenate([j[on], i[on]]))
  _lastWins(ps, rows, cols, np.concatenate([on, on]))

  t = removeSlope(t, sigma, d, e, h, i, k, nb, ps)

  # the edge preserving smoothing: every pixel moves towards its neighbours within c noise levels
  a, b = np.concatenate([i, j]), np.concatenate([j, i])
  m = np.zeros((N, 3))
  for c in 2 * 2.0 ** (-np.arange(8) / 2):
    dm = np.concatenate([t, -t]) + m[b] - m[a]
    w = np.exp(-np.sum(dm ** 2, axis=1) / (2 * (c * sigma) ** 2))
    num = np.stack([np.bincount(a, w * dm[:, x], minlength=N) for x in range(3)], axis=1)
    m = m + num / (np.bincount(a, w, minlength=N) + 1)[:, None]
  J = t + m[j] - m[i]
  s = np.linalg.norm(J, axis=1)

  s = integrateRuns(s, J, q, fr, i, j, k, ps, delta)
  s = ridges(s, J, i, j, k, ps, sigma)

  # the stencil: the pairs, the sums of two neighbouring grid directions, on a square grid the knight moves
  paths = [[0, 1], [0, 1, 0], [1, 0, 1]] if K == 2 else [[0, 1]]
  a, b, sb, cl, v = [i], [j], [s], [k], [e[:K]]
  s1 = np.append(s, 0.0)
  nv = K
  for path in paths:
    for kk in range(K):
      pk = [(kk + p) % (2 * K) for p in path]
      c1, m1 = _walk(nb, ps, s1, pk)
      c2, m2 = _walk(nb, ps, s1, pk[::-1])
      c = np.minimum(c1, c2)
      ok = (c < N) & (c != np.arange(N))
      v.append(e[pk].sum(axis=0)[None])
      nv += 1
      a.append(np.flatnonzero(ok))
      b.append(c[ok])
      sb.append(np.maximum(m1[ok], m2[ok]))
      cl.append(np.full(ok.sum(), nv))
  a, b, sb, cl, v = np.concatenate(a), np.concatenate(b), np.concatenate(sb), np.concatenate(cl), np.vstack(v)

  # the Cauchy-Crofton weights of the stencil, a pair off the grid directions counting as one along them
  ang = np.mod(np.arctan2(v[:, 1], v[:, 0]), np.pi)
  o = np.argsort(ang, kind="stable")
  gap = np.diff(np.append(ang[o], ang[o][0] + np.pi))
  w = np.empty(len(v))
  w[o] = (gap + np.roll(gap, 1)) / 2
  w = w * abs(np.linalg.det(e[:2])) / (2 * h * np.linalg.norm(v, axis=1))
  cl[cl == 0] = 1

  # what a unit of boundary gains over its length, and what cutting a bond changes E by
  gain = np.minimum((sb / delta) ** 2, 1 / share) - 1
  c = -w[cl - 1] * gain

  # start from the pixels joined by small jumps, then merge and split while E falls, first
  # freely, then with the regions below minPixel merged
  L = conncomp(N, i[s < delta / 2], j[s < delta / 2])
  for minPixel in sorted({1, crit.minPixel}):
    for _ in range(4):
      L = mergeRegions(L, a, b, c, s, minPixel)
      L, nSplit = splitRegions(L, a, b, c, i, j, s, J, gain[:P], minPixel)
      if nSplit == 0:
        break
  L = mergeRegions(L, a, b, c, s, crit.minPixel)
  L = moveParts(L, a, b, c, i, j, s, crit)
  L = closeWalls(L, a, b, c, w[cl - 1], i, j, raw, sigma, xy, h, e, d, k, crit)

  return L[i] == L[j]


# the misorientation vector of every pair: the rotation vector of the misorientation inv(q_i) q_j
# taken to the fundamental region, turned into specimen coordinates by q_i
def _misorientationVectors(q, fr, i, j):
  G = fr.sym.properGroup().rotations().data.reshape(-1, 4).astype(np.float64)
  mis = qmul(qconj(q[i]), q[j])
  _, best = bestDot(mis, G)
  mis = qmul(mis, qconj(G[best]))
  mis[mis[:, 0] < 0] *= -1
  n = np.linalg.norm(mis[:, 1:], axis=1)
  om = np.where(n > 0, 2 * np.arctan2(n, np.abs(mis[:, 0])) / np.where(n > 0, n, 1), 0.0)
  return qrot(q[i], om[:, None] * mis[:, 1:])


# table[rows, cols] = values, the last of several writes to one cell winning, as MATLAB assigns
def _lastWins(table, rows, cols, values):
  flat = rows * table.shape[1] + cols
  rev = flat[::-1]
  _, first = np.unique(rev, return_index=True)
  last = len(flat) - 1 - first
  table.reshape(-1)[flat[last]] = values[last]


def conncomp(n, a, b):
  """the connected components of a graph on n nodes, numbered from 0 in order of their first node"""
  from ..segment import components
  raw = components(n, np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
  _, first, inv = np.unique(raw, return_index=True, return_inverse=True)
  label = np.empty(len(first), dtype=np.int64)
  label[np.argsort(first)] = np.arange(len(first))
  return label[inv.reshape(-1)]


# the labels numbered 0, 1, ... in the order of their values
def _renumber(L):
  return np.unique(L, return_inverse=True)[1].reshape(-1)


# the end pixel and the largest jump of a path of grid directions from every pixel
def _walk(nb, ps, s1, path):
  N = nb.shape[0] - 1
  c = np.arange(N)
  m = np.zeros(N)
  for k in path:
    m = np.maximum(m, s1[ps[c, k]])
    c = nb[c, k]
  return c, m


def integrateRuns(s, J, q, fr, i, j, k, ps, delta):
  """consecutive pairs of a grid line that turn the same way are one boundary, its jump the length
  of their sum, sitting on the pair in its middle"""
  P = len(i)
  K = ps.shape[1] // 2
  on = np.flatnonzero(k > 0)
  s1 = np.append(s, 0.0)
  J1 = np.vstack([J, np.zeros((1, 3))])
  # the pair before along the line
  pr = np.full(P, P, dtype=np.int64)
  pr[on] = ps[i[on], k[on] - 1 + K]
  # the turn across both pairs, above 10 degree taken from the orientations
  isIn = np.append((k > 0) & (s > delta / 2), False)
  both = np.flatnonzero(isIn[:P] & isIn[pr])
  turn = np.linalg.norm(J[both] + J1[pr[both]], axis=1)
  big = np.maximum(s[both], s1[pr[both]]) > 10 * degree
  if big.any():
    turn[big] = _misorientationAngle(fr, q[i[pr[both[big]]]], q[j[both[big]]])
  both = both[turn >= 0.9 * (s[both] + s1[pr[both]])]
  # the runs numbered from their first pair on, cum the jump summed up so far
  first = isIn[:P].copy()
  first[both] = False
  f = np.flatnonzero(first)
  nxt = np.full(P, -1, dtype=np.int64)
  nxt[pr[both]] = both
  run = np.zeros(P, dtype=np.int64)
  run[f] = np.arange(1, len(f) + 1)
  cum = s.copy()
  while len(f):
    f = nxt[f]
    f = f[f >= 0]
    run[f] = run[pr[f]]
    cum[f] = cum[pr[f]] + s[f]
  r = np.flatnonzero(run)
  if len(r) == 0:
    return s
  tot = np.linalg.norm(np.stack([np.bincount(run[r], J[r, x], minlength=run.max() + 1) for x in range(3)], axis=1), axis=1)
  half = np.bincount(run[r], s[r], minlength=len(tot)) / 2
  # a run is one boundary where its sum holds 0.9 of its jumps
  r = r[tot[run[r]] >= 1.8 * half[run[r]]]
  mid = (cum[r] >= half[run[r]]) & (cum[r] - s[r] < half[run[r]])
  s = s.copy()
  s[r] = mid * tot[run[r]]
  return s


def removeSlope(t, sigma, d, e, h, i, k, nb, ps):
  """every grid pair less the slope its parallel pairs on the adjacent grid lines predict, two pixels
  back and forth, large jumps hardly counting, shrunk by how strongly they correlate"""
  K = nb.shape[1] // 2
  P = len(i)
  reg = np.append((np.linalg.norm(d - e[np.maximum(k, 1) - 1], axis=1) < h / 8) & (k > 0), False)
  T = np.vstack([t, np.zeros((1, 3))])
  W = np.append(np.exp(-(np.linalg.norm(t, axis=1) / (3 * sigma)) ** 4), 0.0) * reg
  t = t.copy()
  for kk in range(K):
    # the parallel pairs one line across, and how far they correlate with the pair
    edge = ps[:, kk]
    u = T[edge]
    side = np.zeros_like(u)
    sideMass = np.zeros(len(edge))
    cv = vr = 0.0
    for ll in range(2 * K):
      if ll in (kk, kk + K):
        continue
      adj = edge[nb[:, ll]]
      v = T[adj]
      w = W[adj] * reg[ps[:, ll]]
      side += w[:, None] * v
      sideMass += w
      cv += np.sum(W[edge] * w * np.sum(u * v, axis=1))
      vr += np.sum(W[edge] * w * (np.sum(u ** 2, axis=1) + np.sum(v ** 2, axis=1))) / 2
    if cv <= 0:
      continue
    # their mean two pixels back and forth, the pair itself left out, shrunk by the correlation
    val = W[edge][:, None] * u + side
    mass = W[edge] + sideMass
    tot = sideMass.copy()
    f, bk = nb[:, kk], nb[:, kk + K]
    for n in (bk, bk[bk], f, f[f]):
      side = side + val[n]
      tot = tot + mass[n]
    on = np.flatnonzero((k == kk + 1) & reg[:P])
    t[on] -= side[i[on]] / np.maximum(1, tot[i[on]] + vr / cv - 1)[:, None]
  return t


def ridges(s, J, i, j, k, ps, sigma):
  """a pair on a ridge of its grid line gains twice the excess of the orientation difference across
  the three pairs centred at it over that across the three pairs on either side and three noise levels"""
  P = len(s)
  K = ps.shape[1] // 2
  k1 = np.maximum(k, 1) - 1
  nx = np.append(ps[j, k1], P)
  pv = np.append(ps[i, k1 + K], P)
  nx[np.append(k == 0, False)] = P
  pv[np.append(k == 0, False)] = P
  J = np.vstack([J, np.full((1, 3), np.nan)])
  c = np.linalg.norm(J + J[nx] + J[pv], axis=1)
  with np.errstate(invalid="ignore"):
    r = np.fmax(c[:P] - np.fmax(c[pv[pv[pv[:P]]]], c[nx[nx[nx[:P]]]]) - 3 * sigma, 0)
  r = np.append(np.nan_to_num(r, nan=0.0), 0.0)
  # only at a maximum along the line, on the largest jump of the three
  n, v = nx[:P], pv[:P]
  sp = np.append(s, 0.0)
  return s + 2 * r[:P] * ((r[:P] >= r[n]) & (r[:P] > r[v]) & (s >= np.maximum(sp[n], sp[v])))


def mergeRegions(L, a, b, c, s, minPixel):
  """regions with a common pair merge while it lowers E: every region picks the neighbour it gains
  most with, mutual picks merge; then the regions below minPixel join the neighbour with the least
  mean jump across their common boundary"""
  from scipy.sparse import coo_matrix, csr_matrix
  L = _renumber(L)
  n = int(L.max()) + 1
  P = len(s)
  cut = np.flatnonzero(L[a] != L[b])
  A = coo_matrix((c[cut], (L[a[cut]], L[b[cut]])), shape=(n, n)).tocsr()
  A = (A + A.T).tocsr()
  cut = cut[cut < P]
  D = coo_matrix((np.ones(len(cut)), (L[a[cut]], L[b[cut]])), shape=(n, n)).tocsr()
  D = (D + D.T).tocsr()
  sz = np.bincount(L, minlength=n).astype(float)
  root = np.arange(n)
  sB = None
  while True:
    m = A.shape[0]
    best = _rowArgmaxPositive(A.multiply(D > 0).tocsr(), m)
    r = np.flatnonzero(best >= 0)
    r = r[(best[best[r]] == r) & (r < best[r])]
    if len(r) == 0:
      # sorted by mean jump the best neighbour of a small region is written last
      Dc = D.tocoo()
      col = np.lexsort((Dc.row, Dc.col))
      rr, nn = Dc.row[col], Dc.col[col]
      small = sz[rr] < minPixel
      rr, nn = rr[small], nn[small]
      best = np.arange(m)
      if len(rr):
        B = coo_matrix((s, (root[L[a[:P]]], root[L[b[:P]]])), shape=(m, m)).tocsr()
        B = (B + B.T).tocsr()
        mean = np.asarray(B[rr, nn]).reshape(-1) / np.asarray(D[rr, nn]).reshape(-1)
        o = np.argsort(-mean, kind="stable")
        _lastWins(best[:, None], rr[o], np.zeros(len(o), dtype=np.int64), nn[o])
      idx = np.arange(m)
      r = np.flatnonzero(((best[best] == idx) & (idx < best)) | ((sz[best] >= minPixel) & (sz < minPixel)))
      if len(r) == 0:
        break
    mp = np.arange(m)
    mp[r] = best[r]
    mp = _renumber(mp)
    S = csr_matrix((np.ones(m), (np.arange(m), mp)), shape=(m, int(mp.max()) + 1))
    A = _offDiagonal(S.T @ A @ S)
    D = _offDiagonal(S.T @ D @ S)
    sz = S.T @ sz
    root = mp[root]
  return root[L]


# a square sparse matrix without its diagonal
def _offDiagonal(A):
  A = A.tocoo()
  keep = A.row != A.col
  from scipy.sparse import coo_matrix
  return coo_matrix((A.data[keep], (A.row[keep], A.col[keep])), shape=A.shape).tocsr()


# the column of the largest positive entry of every row of a sparse matrix, the first on a tie; -1
# where a row holds none
def _rowArgmaxPositive(A, m):
  Ac = A.tocoo()
  keep = Ac.data > 1e-9
  r, cc, v = Ac.row[keep], Ac.col[keep], Ac.data[keep]
  best = np.full(m, -1, dtype=np.int64)
  if len(r) == 0:
    return best
  o = np.lexsort((cc, -v, r))
  r, cc = r[o], cc[o]
  first = np.flatnonzero(np.diff(np.concatenate([[-1], r])) != 0)
  best[r[first]] = cc[first]
  return best


def moveParts(L, a, b, c, i, j, s, crit):
  """a part of a region held together by small jumps moves to a neighbouring region where E falls
  and its region stays one piece of minPixel pixels; per round a region takes part in one move,
  the one gaining most, so the moves of a round do not change each other's gain"""
  from scipy.sparse import coo_matrix
  N = len(L)
  for _ in range(50):
    L = _renumber(L)
    nR = int(L.max()) + 1
    inside = (s < crit.delta / 2) & (L[i] == L[j])
    part = conncomp(N, i[inside], j[inside])
    nP = int(part.max()) + 1
    own = np.zeros(nP, dtype=np.int64)
    np.maximum.at(own, part, L)
    # the bonds of every part into every region, and the regions it touches
    x = np.flatnonzero(part[a] != part[b])
    M = coo_matrix((np.concatenate([c[x], c[x]]), (np.concatenate([part[a[x]], part[b[x]]]), np.concatenate([L[b[x]], L[a[x]]]))),
                   shape=(nP, nR)).tocsr()
    x = np.flatnonzero(L[i] != L[j])
    T = coo_matrix((np.ones(2 * len(x)), (np.concatenate([part[i[x]], part[j[x]]]), np.concatenate([L[j[x]], L[i[x]]]))), shape=(nP, nR)).tocsr()
    T.sum_duplicates()
    Tc = T.tocoo()
    o = np.lexsort((Tc.row, Tc.col))
    p, r = Tc.row[o].astype(np.int64), Tc.col[o].astype(np.int64)
    if len(p) == 0:
      break
    # what E falls by
    g = np.asarray(M[p, r]).reshape(-1) - np.asarray(M[p, own[p]]).reshape(-1)
    o = np.argsort(-g, kind="stable")
    g, p, r = g[o], p[o], r[o]
    n = int(np.sum(g > 1e-9))
    first = np.full(nR, np.iinfo(np.int64).max)
    np.minimum.at(first, np.concatenate([own[p[:n]], r[:n]]), np.concatenate([np.arange(n), np.arange(n)]))
    k = np.flatnonzero((first[own[p[:n]]] == np.arange(n)) & (first[r[:n]] == np.arange(n)))
    new = own.copy()
    new[p[k]] = r[k]
    Ln = new[part]
    # a move stays where what is left of the region is one piece of minPixel pixels
    keep = Ln[i] == Ln[j]
    piece = conncomp(N, i[keep], j[keep])
    lo = np.full(nR, np.iinfo(np.int64).max)
    hi = np.full(nR, -1)
    np.minimum.at(lo, Ln, piece)
    np.maximum.at(hi, Ln, piece)
    ok = (lo == hi) & (np.bincount(Ln, minlength=nR) >= crit.minPixel)
    k = k[ok[own[p[k]]]]
    if len(k) == 0:
      break
    own[p[k]] = r[k]
    L = own[part]
  return L


def splitRegions(L, a, b, c, i, j, s, J, gain, minPixel):
  """regions split along an open boundary: the uncut pairs of a region that jump within 60 degree of
  its strongest pair pull their two pixels to opposite sides by the gain of a unit of boundary; a
  minimal cut weighs this against the length it takes, and it stays where E falls and no piece is
  below minPixel"""
  N = len(L)
  nSplit = 0
  # a pair without a jump has no direction and pulls nothing
  with np.errstate(invalid="ignore", divide="ignore"):
    U = J / np.linalg.norm(J, axis=1)[:, None]
  tried = np.zeros(len(i), dtype=bool)
  G = stencilGraph(N, a, b)
  for _ in range(5):
    L = _renumber(L)
    nR = int(L.max()) + 1
    r = np.flatnonzero((L[i] == L[j]) & (gain >= 0) & ~tried)
    if len(r) == 0:
      break
    # sorted by jump the strongest pair of a region is written last
    r = r[np.argsort(s[r], kind="stable")]
    seed = np.zeros(nR, dtype=np.int64)
    _lastWins(seed[:, None], L[i[r]], np.zeros(len(r), dtype=np.int64), r)
    al = np.sum(U[r] * U[seed[L[i[r]]]], axis=1)
    r, al = r[np.abs(al) > 0.5], al[np.abs(al) > 0.5]
    src = np.concatenate([i[r[al > 0]], j[r[al < 0]]])
    snk = np.concatenate([j[r[al > 0]], i[r[al < 0]]])
    pull = gain[np.concatenate([r[al > 0], r[al < 0]])]
    # the minimal cut within the regions
    inside = np.flatnonzero(L[a] == L[b])
    side = minCut(G, np.where(L[a] == L[b], np.maximum(c, 1e-3), 0.0), src, snk, pull, L)
    # the pieces as regions
    Ln = L.copy()
    Ln[side] += nR
    keep = Ln[i] == Ln[j]
    Ln = conncomp(N, i[keep], j[keep])
    # what every split changes E by
    inside = inside[Ln[a[inside]] != Ln[b[inside]]]
    sz = np.bincount(Ln)
    least = np.full(nR, np.iinfo(np.int64).max)
    np.minimum.at(least, L, sz[Ln])
    ok = (np.bincount(L[a[inside]], c[inside], minlength=nR) < -1e-9) & (least >= minPixel)
    tried[r[~ok[L[i[r]]]]] = True
    L = np.where(ok[L], Ln + nR, L)
    nSplit += int(ok.sum())
  return L, nSplit


class stencilGraph:
  """the undirected graph of the stencil pairs (a, b) in CSR order, every pair two arcs that are each
  other's reverse, for the minimal cuts"""

  def __init__(self, N, a, b):
    m = len(a)
    tail = np.concatenate([a, b])
    o = np.argsort(tail, kind="stable")
    pos = np.empty(2 * m, dtype=np.int64)
    pos[o] = np.arange(2 * m)
    self.N, self.order = N, o
    self.head = np.concatenate([b, a])[o].astype(np.int64)
    self.rev = np.concatenate([pos[m:], pos[:m]])[o]
    self.ptr = np.concatenate([[0], np.cumsum(np.bincount(tail, minlength=N))]).astype(np.int64)


def minCut(G, cap, src, snk, pull, L, backend=None):
  """the pixels on the source side of a minimum cut of the stencil graph G, its pairs with the
  capacities cap, a source pulling the pixels src and a sink the pixels snk by pull; the pairs of
  positive capacity join pixels of one region of L, and the regions are cut one at a time"""
  N = G.N
  kp = pull > 0
  src, snk, pull = src[kp], snk[kp], pull[kp]
  pulled = np.zeros(int(L.max()) + 1, dtype=bool)
  pulled[L[src]] = pulled[L[snk]] = True
  # the nodes of the regions a terminal pulls, region by region
  nodes = np.flatnonzero(pulled[L])
  nodes = nodes[np.argsort(L[nodes], kind="stable")]
  nstart = np.concatenate([[0], np.cumsum(np.bincount(_renumber(L[nodes])))]).astype(np.int64)
  side = np.zeros(N, dtype=np.bool_)
  i64 = lambda k: np.zeros(k, dtype=np.int64)
  loop = grainKernel("minCut", backend)
  (loop or _minCutLoop)(G.ptr, G.head, np.concatenate([cap, cap])[G.order], G.rev, np.bincount(src, pull, minlength=N),
                        np.bincount(snk, pull, minlength=N), nodes, nstart, 1e-12, np.full(N, -1, dtype=np.int64), i64(N), i64(N),
                        i64(N + 1), side)
  return np.flatnonzero(side)


def closeWalls(L, a, b, c, wc, i, j, raw, sigma, xy, h, e, d, k, crit):
  """a chain of strong uncut pairs splits its region where a ridge of the misorientation continues
  both its ends to a boundary, its length discounted by how far the ridge stands above its banks"""
  K = len(e) // 2
  reg = (k > 0) & (np.linalg.norm(d - e[np.maximum(k, 1) - 1], axis=1) < h / 8)
  core = np.flatnonzero(reg & (L[i] == L[j]) & (raw > max(2 * crit.delta, 6 * sigma)))
  if len(core) < 5 or K not in (2, 3) or abs(abs(np.linalg.det(e[:2])) / h ** 2 - np.sin(np.pi / K)) > 0.05:
    return L
  L = L.copy()
  xy = (xy - xy[0]) / h
  basis = e[:2] / h
  # the chains: unbranched with two ends and at least five pairs, the longest first
  p, q = _corners(xy, i[core], j[core], basis, K)
  n = len(core)
  _, v = np.unique(np.vstack([np.column_stack([L[i[core]], p]), np.column_stack([L[i[core]], q])]), axis=0, return_inverse=True)
  v = v.reshape(-1)
  nv = int(v.max()) + 1
  comp = conncomp(nv, v[:n], v[n:])
  deg = np.bincount(v, minlength=nv)
  group = comp[v[:n]]
  cnt = np.bincount(group)
  ends = np.bincount(comp, deg == 1, minlength=len(cnt))
  branched = np.bincount(comp, deg > 2, minlength=len(cnt))
  ids = np.flatnonzero((cnt >= 5) & (ends == 2) & (branched == 0))
  ids = ids[np.argsort(-cnt[ids], kind="stable")]
  last = int(L.max())
  for cid in ids:
    chain = core[group == cid]
    r = L[i[chain[0]]]
    if np.any((L[i[chain]] != r) | (L[j[chain]] != r)):
      continue
    bonds = np.flatnonzero((L[i] == r) & (L[j] == r))
    nodes, uv = np.unique(np.concatenate([i[bonds], j[bonds]]), return_inverse=True)
    uv = uv.reshape(-1)
    nB, N = len(bonds), len(nodes)
    u, vv = uv[:nB], uv[nB:]
    ind = np.zeros(len(L), dtype=np.int64)
    ind[nodes] = np.arange(N)
    z = np.flatnonzero((L[a] == r) & (L[b] == r))
    f, t, cost, weight = ind[a[z]], ind[b[z]], c[z], wc[z]
    # the local mean misorientation, twice averaged over the pairs of a pixel
    mass = np.bincount(np.concatenate([u, vv]), minlength=N)
    grad = raw[bonds]
    for _ in range(2):
      kam = np.bincount(np.concatenate([u, vv]), np.concatenate([grad, grad]), minlength=N) / mass
      grad = (kam[u] + kam[vv]) / 2
    # traced from both ends of the chain along the dual grid, the ridge being cheap
    good = reg[bonds]
    ed = bonds[good]
    isCore = np.isin(bonds, chain)
    pp, qq = _corners(xy, i[ed], j[ed], basis, K)
    vert, pq = np.unique(np.vstack([pp, qq]), axis=0, return_inverse=True)
    pq = pq.reshape(-1)
    pos = vert @ basis / 6
    m = len(ed)
    pp, qq = pq[:m], pq[m:]
    wall = isCore[good]
    endCount = np.bincount(np.concatenate([pp[wall], qq[wall]]), minlength=len(pos))
    tips = np.flatnonzero(endCount == 1)
    if len(tips) != 2 or np.linalg.norm(pos[tips[0]] - pos[tips[1]]) < 3:
      continue
    border = np.bincount(np.concatenate([pp, qq]), minlength=len(pos)) < 6 - K
    resistance = 1 / ((sigma + grad[good]) ** 2 * (1 + np.minimum(raw[ed] / crit.delta, 1)))
    mid = (pos[pp[wall]] + pos[qq[wall]]) / 2
    blocked = endCount != 0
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
    keep = np.ones(nB, dtype=bool)
    keep[good] = ~cut
    part = conncomp(N, u[keep], vv[keep])
    if part.max() != 1 or np.any((part[u] == part[vv]) != keep):
      continue
    if np.bincount(part).min() < crit.minPixel:
      continue
    # a continuation of five pairs or more costs less where it stands above the gradient of its
    # banks, the net gain per length at most that of a sharp jump
    cutS = part[f] != part[t]
    costs = cost[cutS]
    cross = part[u] != part[vv]
    if np.sum(cross & ~isCore) >= 5:
      flank = bankGradient(u, vv, cross, kam)
      ff, tt, ww = f[cutS], t[cutS], weight[cutS]
      ratio = np.minimum(1, np.maximum(8 * sigma / np.sqrt(np.pi), flank[ff] + flank[tt]) / np.maximum(kam[ff] + kam[tt], np.finfo(float).eps))
      costs = np.maximum(-ww * (1 / crit.share - 1), costs - ww * (1 - ratio ** 2))
    if costs.sum() < -1e-9:
      last += 1
      L[nodes[part == 1]] = last
  return L


# the two dual vertices of a pair in sixths of a cell, the corners of a square or the centroids of
# the triangles of a hexagonal grid
def _corners(xy, i, j, basis, K):
  d = xy[j] - xy[i]
  m = (xy[i] + xy[j]) / 2
  off = np.column_stack([-d[:, 1], d[:, 0]]) / (2 * np.sqrt(2 * K - 3))
  Binv = np.linalg.inv(basis)
  return _round(6 * ((m + off) @ Binv)).astype(np.int64), _round(6 * ((m - off) @ Binv)).astype(np.int64)


# MATLAB's round, halves away from zero
def _round(x):
  return np.sign(x) * np.floor(np.abs(x) + 0.5)


def followRidge(p, q, pos, here, tangent, border, blocked, resistance):
  """the cheapest path to a five cell forward window, advanced halfway, until a boundary is reached:
  the bonds it crosses, the dual vertices it blocked, and whether it reached one"""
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
    rad = np.linalg.norm(off, axis=1)
    fwd = off @ tangent
    av = ~blocked & (fwd >= -1e-7) & (rad <= 6)
    av[here] = True
    ed = np.flatnonzero(av[p] & av[q])
    if len(ed) == 0:
      return np.zeros(0, dtype=np.int64), blocked, False
    nodes, pq = np.unique(np.concatenate([p[ed], q[ed]]), return_inverse=True)
    pq = pq.reshape(-1)
    m = len(ed)
    src = np.flatnonzero(nodes == here)
    goal = np.flatnonzero(((rad[nodes] >= 5) | border[nodes]) & (fwd[nodes] > 1e-7))
    if len(src) == 0 or len(goal) == 0:
      return np.zeros(0, dtype=np.int64), blocked, False
    pen = 1 + (1 - fwd / np.maximum(rad, np.finfo(float).eps)) ** 2
    wt = resistance[ed] * (pen[p[ed]] + pen[q[ed]]) / 2
    fr = np.concatenate([pq[:m], pq[m:]])
    to = np.concatenate([pq[m:], pq[:m]])
    wt = np.concatenate([wt, wt])
    eds = np.concatenate([ed, ed])
    step = (rad[nodes[fr]] < 5) & ~border[nodes[fr]]
    fr, to, wt, eds = fr[step], to[step], wt[step], eds[step]
    G = coo_matrix((wt, (fr, to)), shape=(len(nodes), len(nodes))).tocsr()
    dist, tree = dijkstra(G, directed=True, indices=int(src[0]), return_predecessors=True)
    score = dist[goal] / np.maximum(rad[nodes[goal]], 3 * border[nodes[goal]])
    g = int(np.argmin(score))
    if not np.isfinite(score[g]):
      return np.zeros(0, dtype=np.int64), blocked, False
    z = goal[g]
    dest = nodes[z]
    trail = [z]
    while z != src[0]:
      z = tree[z]
      trail.insert(0, z)
    tangent = tangent / 2 + off[dest] / rad[dest]
    tangent = tangent / np.linalg.norm(tangent)
    if not border[dest]:
      trail = trail[:1 + int(np.ceil((len(trail) - 1) / 2))]
    # the bond of every step, the cheapest of the arcs between its two vertices
    for x, y in zip(trail[:-1], trail[1:]):
      cand = np.flatnonzero((fr == x) & (to == y))
      path.append(eds[cand[np.argmin(wt[cand])]])
    here = nodes[trail[-1]]
    blocked[nodes[trail]] = True
  return np.asarray(path, dtype=np.int64), blocked, True


def bankGradient(u, v, cross, kam):
  """the mean gradient three steps inside either bank of a cut, carried back to the cut"""
  N = len(kam)
  depth = np.full(N, 4, dtype=np.int64)
  depth[np.concatenate([u[cross], v[cross]])] = 0
  for dd in range(3):
    nx = (depth[u] == dd) | (depth[v] == dd)
    ix = np.concatenate([u[nx], v[nx]])
    depth[ix] = np.minimum(depth[ix], dd + 1)
  flank = kam.copy()
  for dd in (2, 1, 0):
    x = (depth[u] == dd) & (depth[v] == dd + 1)
    y = (depth[v] == dd) & (depth[u] == dd + 1)
    nr = np.concatenate([u[x], v[y]])
    fr = np.concatenate([v[x], u[y]])
    mass = np.bincount(nr, minlength=N)
    val = np.bincount(nr, flank[fr], minlength=N)
    ix = mass > 0
    flank[ix] = val[ix] / mass[ix]
  return flank


__all__ = ["gbcVariational"]
