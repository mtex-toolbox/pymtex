# the compiled kernels of the maps layer: the local Voronoi clipping of the decomposition
# as one numba loop over chunks of sites, each chunk writing its faces into its own slice
# of a buffer so that the chunks run in parallel without a shared counter; the union-find
# of the segmentation; the tracing of the grain loops; the fused gradient and kernel
# average misorientation over the lattice; and the dense simplex of the dislocation fit.
# The NumPy forms in decomposition.py, grains.py, intragranular.py and dislocations.py are
# the fallbacks without numba and the oracles of the tests.
from __future__ import annotations

import numpy as np

from ..geometry.kernels import _jit, _parallelKernel, threads
from ..geometry.session import getMTEXpref

prange = range
_COMPILED = {}


# whether the compiled loops run: the backend asked for, else the preference 'kernels', is numba
# and numba is installed
def _useNumba(backend=None):
  return (getMTEXpref("kernels", "numba") if backend is None else backend) == "numba" and bool(_jit())


# a loop compiled once, plain or parallel over the prange of the module it is written in; None
# where the compiled loops do not run
def _compiledLoop(f, parallel=False, backend=None, **options):
  if not _useNumba(backend):
    return None
  key = f"{f.__module__}.{f.__name__}"
  if key not in _COMPILED:
    nb = _jit()
    if parallel:
      f.__globals__["prange"] = nb.prange
    _COMPILED[key] = _parallelKernel(f) if parallel else nb.njit(cache=True, **options)(f)
  return _COMPILED[key]
K = 256            # the vertices a cell polygon may hold while it is clipped
NO_SITE = -1


# clip the polygon (vs, gs) of m vertices against the half plane of the points at least as
# close to p as to q, through the scratch (ws, hs); returns the new count, or -1 when the
# polygon outgrew its buffer
def _clip(vs, gs, m, ws, hs, px, py, qx, qy, gen):
  nx, ny = qx - px, qy - py
  c = (nx * qx + ny * qy + nx * px + ny * py) / 2
  cnt = 0
  for i in range(m):
    i2 = 0 if i == m - 1 else i + 1
    v1x, v1y = vs[i, 0], vs[i, 1]
    v2x, v2y = vs[i2, 0], vs[i2, 1]
    d1 = nx * v1x + ny * v1y - c
    d2 = nx * v2x + ny * v2y - c
    if d1 <= 0:
      if cnt + 2 > K:
        return -1
      ws[cnt, 0] = v1x
      ws[cnt, 1] = v1y
      hs[cnt] = gs[i]
      cnt += 1
      if d2 > 0:
        t = d1 / (d1 - d2)
        ws[cnt, 0] = v1x + t * (v2x - v1x)
        ws[cnt, 1] = v1y + t * (v2y - v1y)
        hs[cnt] = gen
        cnt += 1
    elif d2 <= 0:
      if cnt + 1 > K:
        return -1
      t = d1 / (d1 - d2)
      ws[cnt, 0] = v1x + t * (v2x - v1x)
      ws[cnt, 1] = v1y + t * (v2y - v1y)
      hs[cnt] = gs[i]
      cnt += 1
  for i in range(cnt):
    vs[i, 0] = ws[i, 0]
    vs[i, 1] = ws[i, 1]
    gs[i] = hs[i]
  return cnt


# the cell of site s against one candidate list: the seed box of half width W clipped by
# the sites the offsets reach; returns the vertex count, whether an edge of the box
# survived and whether the buffer overflowed
def _cellOf(vs, gs, ws, hs, pos, ij, lookup, off0, off1, s, offs, dIdeal, W, distortTol):
  px, py = pos[s, 0], pos[s, 1]
  a0 = ij[s, 0] - off0
  b0 = ij[s, 1] - off1
  n1, n2 = lookup.shape
  vs[0, 0], vs[0, 1] = px - W, py - W
  vs[1, 0], vs[1, 1] = px + W, py - W
  vs[2, 0], vs[2, 1] = px + W, py + W
  vs[3, 0], vs[3, 1] = px - W, py + W
  for i in range(4):
    gs[i] = NO_SITE
  m = 4
  rmax = W * np.sqrt(2.0)
  stillOpen = True
  for k in range(offs.shape[0]):
    if not stillOpen and dIdeal[k] * (1 - distortTol) > 2 * rmax:
      break
    a = a0 + offs[k, 0]
    b = b0 + offs[k, 1]
    if a < 0 or a >= n1 or b < 0 or b >= n2:
      continue
    s2 = lookup[a, b]
    if s2 < 0:
      continue
    m = _clip(vs, gs, m, ws, hs, px, py, pos[s2, 0], pos[s2, 1], s2)
    if m < 0:
      return 0, False, True
    rmax = 0.0
    stillOpen = False
    for i in range(m):
      dx, dy = vs[i, 0] - px, vs[i, 1] - py
      r = np.sqrt(dx * dx + dy * dy)
      if r > rmax:
        rmax = r
      if gs[i] == NO_SITE:
        stillOpen = True
  return m, stillOpen, False


# the faces of every site, chunk by chunk: cellsBuf[t, k] the site pair and vBuf[t, k]
# the two vertices of face k of chunk t, counts[t] how many, overflow[t] whether the
# chunk ran out of room, unbounded[t] how many cells of the map stayed open
def _localVoronoiLoop(pos, ij, pixel, isHole, lookup, off0, off1, offs1, d1, W1, offs2, d2, W2, offs3, d3, W3,
                      distortTol, chunkSize, cellsBuf, vBuf, counts, overflow, unbounded):
  ns = pos.shape[0]
  cap = cellsBuf.shape[1]
  for t in prange(counts.shape[0]):
    vs = np.empty((K, 2), pos.dtype)
    ws = np.empty((K, 2), pos.dtype)
    gs = np.empty(K, np.int32)
    hs = np.empty(K, np.int32)
    cnt = 0
    unb = 0
    ovf = False
    for s in range(t * chunkSize, min(ns, (t + 1) * chunkSize)):
      isMap = pixel[s] >= 0 or isHole[s]
      m = 0
      stillOpen = True
      for lv in range(3):
        if not (stillOpen and (lv == 0 or isMap)):
          break
        if lv == 0:
          m, stillOpen, bad = _cellOf(vs, gs, ws, hs, pos, ij, lookup, off0, off1, s, offs1, d1, W1, distortTol)
        elif lv == 1:
          m, stillOpen, bad = _cellOf(vs, gs, ws, hs, pos, ij, lookup, off0, off1, s, offs2, d2, W2, distortTol)
        else:
          m, stillOpen, bad = _cellOf(vs, gs, ws, hs, pos, ij, lookup, off0, off1, s, offs3, d3, W3, distortTol)
        if bad:
          ovf = True
      for i in range(m):
        g = gs[i]
        if g == NO_SITE:
          if isMap:
            unb += 1
          continue
        if g > s:
          if cnt >= cap:
            ovf = True
            break
          i2 = 0 if i == m - 1 else i + 1
          cellsBuf[t, cnt, 0] = s
          cellsBuf[t, cnt, 1] = g
          vBuf[t, cnt, 0] = vs[i, 0]
          vBuf[t, cnt, 1] = vs[i, 1]
          vBuf[t, cnt, 2] = vs[i2, 0]
          vBuf[t, cnt, 3] = vs[i2, 1]
          cnt += 1
    counts[t] = cnt
    overflow[t] = ovf
    unbounded[t] = unb


# ------------------------------------------------------------------ union-find

# the root of every node after uniting the edges (a, b), with path halving and union by size
def _unionFindLoop(parent, size, a, b):
  for k in range(a.shape[0]):
    x = a[k]
    while parent[x] != x:
      parent[x] = parent[parent[x]]
      x = parent[x]
    y = b[k]
    while parent[y] != y:
      parent[y] = parent[parent[y]]
      y = parent[y]
    if x == y:
      continue
    if size[x] < size[y]:
      x, y = y, x
    parent[y] = x
    size[x] += size[y]
  for k in range(parent.shape[0]):
    x = k
    while parent[x] != x:
      x = parent[x]
    parent[k] = x


def unionFind(n, a, b, backend=None):
  """the component root of every node of a graph on n nodes, or None without the compiled loops"""
  loop = _compiledLoop(_unionFindLoop, backend=backend)
  if loop is None:
    return None
  parent = np.arange(n, dtype=np.int32)
  size = np.ones(n, dtype=np.int32)
  loop(parent, size, np.ascontiguousarray(a, dtype=np.int32), np.ascontiguousarray(b, dtype=np.int32))
  return parent


# ------------------------------------------------------------------ the weld of the vertices

# the point stored under the bucket b and the fine grid cell (k0[p], k1[p]): a bucket keeps
# the first point of each of its cells in a short list through nxt, and p is stored when its
# cell is new
def _gridInsert(head, nxt, k0, k1, b, p):
  q = head[b]
  while q >= 0:
    if k0[q] == k0[p] and k1[q] == k1[p]:
      return q
    q = nxt[q]
  nxt[p] = head[b]
  head[b] = p
  return p


def _root(parent, x):
  while parent[x] != x:
    parent[x] = parent[parent[x]]
    x = parent[x]
  return x


# the first point on the fine grid cell of every flagged point, after the shift h: the fine
# cells and their coarse buckets computed once, then the threads share the coarse rows so
# that no bucket is written by two of them, and the first point of a cell is the smallest
# index on it whatever the schedule
def _firstOnCell(xy, lo0, lo1, c, h, M, n1, flag, head, nxt, k0, k1, bucket, owner, out, nT):
  n = xy.shape[0]
  for i in prange(n):
    a = np.int64(np.floor((xy[i, 0] - lo0) / c + h))
    b = np.int64(np.floor((xy[i, 1] - lo1) / c + h))
    k0[i], k1[i] = a, b
    r = a // M + 1
    bucket[i] = r * n1 + b // M + 1
    owner[i] = r % nT
  for t in prange(nT):
    for i in range(n):
      if owner[i] == t and flag[i]:
        out[i] = _gridInsert(head, nxt, k0, k1, bucket[i], i)


# the vertex groups of meshVertices before its tolerance grid: the points on one cell of the
# fine grid are one group, a point within rounding of a boundary of that grid joins the first
# point on its cell of the half-shifted grid, and the groups this links are one; returns the
# group of every point, numbered by first occurrence, and the first point of every group
def _weldLoop(xy, lo0, lo1, c, M, nT, group, first):
  n = xy.shape[0]
  k0max = k1max = np.int64(0)
  for i in range(n):
    k0max = max(k0max, np.int64(np.floor((xy[i, 0] - lo0) / c + 0.5)))
    k1max = max(k1max, np.int64(np.floor((xy[i, 1] - lo1) / c + 0.5)))
  # the coarse cells grow until there are no more buckets than a few per point
  while (k0max // M + 3) * (k1max // M + 3) > 4 * n + 16:
    M *= 2
  n1 = k1max // M + 3
  head = np.full((k0max // M + 3) * n1, -1, np.int32)
  nxt = np.empty(n, np.int32)
  k0, k1 = np.empty(n, np.int64), np.empty(n, np.int64)
  bucket, owner = np.empty(n, np.int32), np.empty(n, np.int32)
  near = np.ones(n, np.bool_)
  rep = np.empty(n, np.int32)
  _firstOnCell(xy, lo0, lo1, c, 0.0, M, n1, near, head, nxt, k0, k1, bucket, owner, rep, nT)
  # the points within rounding of a boundary of the fine grid
  for i in prange(n):
    u0, u1 = (xy[i, 0] - lo0) / c, (xy[i, 1] - lo1) / c
    f0, f1 = u0 - np.floor(u0), u1 - np.floor(u1)
    near[i] = f0 < 1e-3 or f0 > 1 - 1e-3 or f1 < 1e-3 or f1 > 1 - 1e-3
  head[:] = -1
  mate = nxt.copy()
  _firstOnCell(xy, lo0, lo1, c, 0.5, M, n1, near, head, nxt, k0, k1, bucket, owner, mate, nT)
  # the groups the half-shifted grid links, rooted at their smallest point, then numbered
  # by first occurrence; bucket is free again and holds the numbers
  parent = owner
  for i in prange(n):
    parent[i] = i
  for i in range(n):
    if near[i]:
      a, b = _root(parent, rep[i]), _root(parent, rep[mate[i]])
      if a != b:
        if a < b:
          parent[b] = a
        else:
          parent[a] = b
  label = bucket
  label[:] = -1
  m = 0
  for i in range(n):
    r = _root(parent, rep[i])
    if label[r] < 0:
      label[r] = m
      first[m] = i
      m += 1
    group[i] = label[r]
  return m


def weldNumba(xy, lo, c, cell, backend=None):
  """the groups and first points of meshVertices through the compiled weld, or None without the
  compiled loops; the coarse grid has cells of about cell in the units of xy"""
  if not _useNumba(backend):
    return None
  _bindHelpers(("_gridInsert", "_root"))
  _bindHelpers(("_firstOnCell",), parallel=True)
  loop = _compiledLoop(_weldLoop, parallel=True, backend=backend)
  xy = np.ascontiguousarray(xy, dtype=np.float64)
  group = np.empty(len(xy), np.int32)
  first = np.empty(len(xy), np.int32)
  M = max(int(cell / c), 1)
  m = loop(xy, float(lo[0]), float(lo[1]), float(c), np.int64(M), np.int64(_jit().get_num_threads()), group, first)
  return group, first[:m]


# ------------------------------------------------------------------ compilation

# the helpers the loops of this module call, compiled once and bound in place of their Python
# forms, so that a loop compiled after them calls the compiled ones
def _bindHelpers(names, parallel=False):
  nb = _jit()
  globals()["prange"] = nb.prange
  for name in names:
    if name not in _COMPILED:
      _COMPILED[name] = nb.njit(cache=True, parallel=parallel)(globals()[name])
      globals()[name] = _COMPILED[name]


def localVoronoiNumba(sites, levels, distortTol=0.05, chunkSize=4096, backend=None):
  """the faces of every cell through the compiled loop, or None without the compiled loops"""
  if not _useNumba(backend):
    return None
  _bindHelpers(("_clip", "_cellOf"))
  loop = _compiledLoop(_localVoronoiLoop, parallel=True, backend=backend)
  pos = np.ascontiguousarray(sites.pos)
  ij = np.ascontiguousarray(sites.ij, dtype=np.int32)
  lookup = np.ascontiguousarray(sites.lookup, dtype=np.int32)
  ns = len(pos)
  nChunks = max(1, (ns + chunkSize - 1) // chunkSize)
  args = []
  for offs, d, W in levels:
    args += [np.ascontiguousarray(offs, dtype=np.int64), np.ascontiguousarray(d, dtype=pos.dtype), pos.dtype.type(W)]
  cap = 4 * chunkSize + 256
  while True:
    cellsBuf = np.empty((nChunks, cap, 2), dtype=np.int32)
    vBuf = np.empty((nChunks, cap, 4), dtype=pos.dtype)
    counts = np.zeros(nChunks, dtype=np.int64)
    overflow = np.zeros(nChunks, dtype=np.bool_)
    unbounded = np.zeros(nChunks, dtype=np.int64)
    loop(pos, ij, sites.pixel, sites.isHole, lookup, np.int64(sites.offset[0]), np.int64(sites.offset[1]), *args,
         pos.dtype.type(distortTol), np.int64(chunkSize), cellsBuf, vBuf, counts, overflow, unbounded)
    if not overflow.any():
      break
    if cap > 64 * chunkSize:
      return None
    cap *= 2
  keep = np.flatnonzero(np.arange(cap)[None, :] < counts[:, None])
  return cellsBuf.reshape(-1, 2).take(keep, axis=0), vBuf.reshape(-1, 4).take(keep, axis=0), int(unbounded.sum())



# ------------------------------------------------------------------ loop tracing

# the first and one past the last position of a value in a sorted array
def _range(sorted_, v):
  lo, hi = 0, sorted_.shape[0]
  while lo < hi:
    mid = (lo + hi) // 2
    if sorted_[mid] < v:
      lo = mid + 1
    else:
      hi = mid
  first = lo
  hi = sorted_.shape[0]
  while lo < hi:
    mid = (lo + hi) // 2
    if sorted_[mid] <= v:
      lo = mid + 1
    else:
      hi = mid
  return first, lo


# the loops of every grain from its directed edges, tails ea and heads eb sorted by grain
# with the offsets goff: a walk leaves a vertex by the one edge that starts there, or by the
# one that turns most tightly clockwise where the grain touches itself, which keeps the face
# on the left. The grains are walked in parallel, each into its own slice [goff[g], goff[g+1])
# of the scratch, which holds its loops since a loop has as many vertices as edges: the
# vertices into vtmp, the start of every loop into ltmp, twice its signed area into atmp, the
# counts of loops and vertices into nlg and nvg; a loop of fewer than three vertices is dropped
def _traceGrainsLoop(V, ea, eb, goff, used, vtmp, ltmp, atmp, nlg, nvg):
  for g in prange(goff.shape[0] - 1):
    s, e = goff[g], goff[g + 1]
    m = e - s
    nlg[g] = 0
    nvg[g] = 0
    if m == 0:
      continue
    order = np.argsort(ea[s:e]) + s
    tails = ea[order]
    nv = s
    nl = s
    for st in range(m):
      k = s + st
      if used[k]:
        continue
      start = nv
      area = 0.0
      while True:
        used[k] = True
        vtmp[nv] = ea[k]
        nv += 1
        area += V[ea[k], 0] * V[eb[k], 1] - V[eb[k], 0] * V[ea[k], 1]
        lo, hi = _range(tails, eb[k])
        nxt = -1
        if hi - lo == 1:
          c = order[lo]
          if not used[c]:
            nxt = c
        elif hi - lo > 1:
          ax, ay = V[eb[k], 0] - V[ea[k], 0], V[eb[k], 1] - V[ea[k], 1]
          best = -np.inf
          for t in range(lo, hi):
            c = order[t]
            if used[c]:
              continue
            bx, by = V[eb[c], 0] - V[ea[c], 0], V[eb[c], 1] - V[ea[c], 1]
            turn = np.arctan2(ax * by - ay * bx, ax * bx + ay * by)
            if turn > best:
              best, nxt = turn, c
        if nxt < 0:
          break
        k = nxt
      if nv - start >= 3:
        ltmp[nl] = start
        atmp[nl] = area
        nl += 1
      else:
        nv = start
    nlg[g] = nl - s
    nvg[g] = nv - s


# the slices of the grains moved together in grain order, the loop starts made flat
def _compactLoopsLoop(goff, nlg, nvg, loopOff, vertOff, vtmp, ltmp, atmp, loopV, loff, lgrain, larea):
  for g in prange(goff.shape[0] - 1):
    s = goff[g]
    for j in range(nvg[g]):
      loopV[vertOff[g] + j] = vtmp[s + j]
    for j in range(nlg[g]):
      loff[loopOff[g] + j] = ltmp[s + j] - s + vertOff[g]
      lgrain[loopOff[g] + j] = g
      larea[loopOff[g] + j] = atmp[s + j]


def traceLoopsNumba(V, ea, eb, goff):
  """the loops of every grain through the compiled walk: the flat vertices, the loop offsets,
  the grain and twice the signed area of every loop, in grain order; None without the compiled loops"""
  trace, compact = _pixelLoop(_traceGrainsLoop, True), _pixelLoop(_compactLoopsLoop, True)
  if trace is None:
    return None
  n, G = len(ea), len(goff) - 1
  goff = np.ascontiguousarray(goff, dtype=np.int64)
  ea, eb = np.ascontiguousarray(ea, dtype=np.int32), np.ascontiguousarray(eb, dtype=np.int32)
  vtmp, ltmp, atmp = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int64), np.empty(n)
  nlg, nvg = np.empty(G, dtype=np.int64), np.empty(G, dtype=np.int64)
  trace(np.ascontiguousarray(V, dtype=np.float64), ea, eb, goff, np.zeros(n, dtype=np.bool_), vtmp, ltmp, atmp, nlg, nvg)
  loopOff = np.concatenate([[0], np.cumsum(nlg)])
  vertOff = np.concatenate([[0], np.cumsum(nvg)])
  nl, nv = int(loopOff[-1]), int(vertOff[-1])
  loopV, loff = np.empty(nv, dtype=np.int32), np.empty(nl + 1, dtype=np.int64)
  lgrain, larea = np.empty(nl, dtype=np.int64), np.empty(nl)
  compact(goff, nlg, nvg, loopOff, vertOff, vtmp, ltmp, atmp, loopV, loff, lgrain, larea)
  loff[nl] = nv
  return loopV, loff, lgrain, larea


# the segments at every vertex in increasing segment order, a counting sort that is the
# stable argsort of F.reshape(-1): entry i of that list is segment i // 2
def _adjacencyLoop(F, offset, at):
  ptr = offset[:-1].copy()
  for i in range(2 * F.shape[0]):
    v = F[i // 2, i % 2]
    at[ptr[v]] = i // 2
    ptr[v] += 1


# the directed edges of every grain, a counting sort by grain that is the stable argsort of
# the edges of the first sides followed by those of the second: a segment runs forward for
# its first grain and backward for its second, grains outside ids (pos -1) left out
def _edgesByGrainLoop(F, gid, posOf, goff, ea, eb):
  ptr = goff[:-1].copy()
  n = F.shape[0]
  for side in range(2):
    for k in range(n):
      g = posOf[gid[k, side]]
      if g >= 0:
        ea[ptr[g]] = F[k, side]
        eb[ptr[g]] = F[k, 1 - side]
        ptr[g] += 1


def adjacencyNumba(F, offset):
  """the adjacency of chainOrder, or None without the compiled loops"""
  loop = _compiledLoop(_adjacencyLoop)
  if loop is None:
    return None
  at = np.empty(2 * len(F), dtype=np.int32)
  loop(np.ascontiguousarray(F, dtype=np.int32), np.ascontiguousarray(offset, dtype=np.int64), at)
  return at


def edgesByGrainNumba(F, gid, posOf, nIds):
  """the directed edges of the grains in ids sorted by grain with their offsets, or None without
  the compiled loops"""
  loop = _compiledLoop(_edgesByGrainLoop)
  if loop is None:
    return None
  gid = np.ascontiguousarray(gid, dtype=np.int64)
  g0, g1 = posOf[gid[:, 0]], posOf[gid[:, 1]]
  counts = np.bincount(g0[g0 >= 0], minlength=nIds) + np.bincount(g1[g1 >= 0], minlength=nIds)
  goff = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
  ea = np.empty(goff[-1], dtype=np.int32)
  eb = np.empty(goff[-1], dtype=np.int32)
  loop(np.ascontiguousarray(F, dtype=np.int32), gid, np.ascontiguousarray(posOf, dtype=np.int64), goff, ea, eb)
  return ea, eb, goff


# ------------------------------------------------------------------ the gradient and the KAM

# the image of q under the element g of the group, q g, closest to p, with the sign that
# puts it on p's side of the sphere
def _closestTo(q0, q1, q2, q3, p0, p1, p2, p3, G, nG):
  best = -1.0
  c0 = c1 = c2 = c3 = 0.0
  for gi in range(nG):
    g0, g1, g2, g3 = G[gi, 0], G[gi, 1], G[gi, 2], G[gi, 3]
    r0 = q0 * g0 - q1 * g1 - q2 * g2 - q3 * g3
    r1 = q0 * g1 + q1 * g0 + q2 * g3 - q3 * g2
    r2 = q0 * g2 - q1 * g3 + q2 * g0 + q3 * g1
    r3 = q0 * g3 + q1 * g2 - q2 * g1 + q3 * g0
    d = r0 * p0 + r1 * p1 + r2 * p2 + r3 * p3
    if abs(d) > best:
      best = abs(d)
      sgn = -1.0 if d < 0 else 1.0
      c0, c1, c2, c3 = sgn * r0, sgn * r1, sgn * r2, sgn * r3
  return c0, c1, c2, c3


# the angle from p to the closest image q g of q: <q g, p> = <g, m> for m = inv(q) p, so one
# product and a dot per element find it, and the chord |m -/+ g| measures it, accurate near zero
def _closestAngle(q0, q1, q2, q3, p0, p1, p2, p3, G, nG):
  m0 = q0 * p0 + q1 * p1 + q2 * p2 + q3 * p3
  m1 = q0 * p1 - q1 * p0 - q2 * p3 + q3 * p2
  m2 = q0 * p2 + q1 * p3 - q2 * p0 - q3 * p1
  m3 = q0 * p3 - q1 * p2 + q2 * p1 - q3 * p0
  best, d, k = -1.0, 0.0, 0
  for gi in range(nG):
    t = m0 * G[gi, 0] + m1 * G[gi, 1] + m2 * G[gi, 2] + m3 * G[gi, 3]
    if abs(t) > best:
      best, d, k = abs(t), t, gi
  s = -1.0 if d < 0 else 1.0
  h0, h1, h2, h3 = m0 - s * G[k, 0], m1 - s * G[k, 1], m2 - s * G[k, 2], m3 - s * G[k, 3]
  return 4 * np.arcsin(min(np.sqrt(h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3) / 2, 1.0))


# the neighbour of k at the offset (oi, oj) of the lattice, -1 where the map has none
def _neighbour(lk, ij, k, oi, oj):
  i, j = ij[k, 0] + oi, ij[k, 1] + oj
  if i < 0 or j < 0 or i >= lk.shape[0] or j >= lk.shape[1]:
    return -1
  return lk[i, j]


def _comparable(indexed, phase, grain, hasGrain, a, b):
  if b < 0 or not indexed[a] or not indexed[b] or phase[a] != phase[b]:
    return False
  return (not hasGrain) or grain[a] == grain[b]


# the gradient of every pixel from the normal equations over its neighbours: the one sided
# stencil steps backwards where the map ends and gives up where a neighbour is missing
# inside it, the wider ones answer from what is left; a pixel whose neighbours do not span
# two directions is NaN
def _gradientLoop(rot, indexed, phase, grain, hasGrain, lk, ij, offs, D, oneSided, Gall, nG, gx, gy):
  n = rot.shape[0]
  for k in prange(n):
    m11 = m12 = m22 = 0.0
    r1x = r1y = r1z = r2x = r2y = r2z = 0.0
    bad = not indexed[k]
    p = phase[k]
    q0, q1, q2, q3 = rot[k, 0], rot[k, 1], rot[k, 2], rot[k, 3]
    for o in range(offs.shape[0]):
      if bad:
        break
      oi, oj = offs[o, 0], offs[o, 1]
      dx, dy = D[o, 0], D[o, 1]
      i, j = ij[k, 0] + oi, ij[k, 1] + oj
      inside = i >= 0 and j >= 0 and i < lk.shape[0] and j < lk.shape[1]
      if oneSided and not inside:
        oi, oj, dx, dy = -oi, -oj, -dx, -dy
      nb = _neighbour(lk, ij, k, oi, oj)
      if not _comparable(indexed, phase, grain, hasGrain, k, nb):
        if oneSided:
          bad = True
        continue
      c0, c1, c2, c3 = _closestTo(rot[nb, 0], rot[nb, 1], rot[nb, 2], rot[nb, 3], q0, q1, q2, q3, Gall[p], nG[p])
      # the left tangent vector c conj(q), as a rotation vector
      m0 = c0 * q0 + c1 * q1 + c2 * q2 + c3 * q3
      m1 = -c0 * q1 + c1 * q0 - c2 * q3 + c3 * q2
      m2 = -c0 * q2 + c1 * q3 + c2 * q0 - c3 * q1
      m3 = -c0 * q3 - c1 * q2 + c2 * q1 + c3 * q0
      nrm = np.sqrt(m1 * m1 + m2 * m2 + m3 * m3)
      f = 0.0 if nrm < 1e-15 else (2 * np.arctan2(nrm, abs(m0)) / nrm) * (-1.0 if m0 < 0 else 1.0)
      hx, hy, hz = f * m1, f * m2, f * m3
      m11 += dx * dx
      m12 += dx * dy
      m22 += dy * dy
      r1x += dx * hx
      r1y += dx * hy
      r1z += dx * hz
      r2x += dy * hx
      r2y += dy * hy
      r2z += dy * hz
    det = m11 * m22 - m12 * m12
    if (not bad) and det > 0 and det > 1e-10 * m11 * m22:
      gx[k, 0] = (m22 * r1x - m12 * r2x) / det
      gx[k, 1] = (m22 * r1y - m12 * r2y) / det
      gx[k, 2] = (m22 * r1z - m12 * r2z) / det
      gy[k, 0] = (m11 * r2x - m12 * r1x) / det
      gy[k, 1] = (m11 * r2y - m12 * r1y) / det
      gy[k, 2] = (m11 * r2z - m12 * r1z) / det
    else:
      for c in range(3):
        gx[k, c] = np.nan
        gy[k, c] = np.nan


# the kernel average misorientation of every pixel over the offsets and their weights: the
# angle to the closest equivalent from the chord, the pairs above the threshold dropped
def _kamLoop(rot, indexed, phase, grain, hasGrain, lk, ij, offs, w, threshold, maximal, Gall, nG, out):
  n = rot.shape[0]
  for k in prange(n):
    acc = cnt = best = 0.0
    found = False
    if indexed[k]:
      p = phase[k]
      q0, q1, q2, q3 = rot[k, 0], rot[k, 1], rot[k, 2], rot[k, 3]
      for o in range(offs.shape[0]):
        nb = _neighbour(lk, ij, k, offs[o, 0], offs[o, 1])
        if not _comparable(indexed, phase, grain, hasGrain, k, nb):
          continue
        ang = _closestAngle(rot[nb, 0], rot[nb, 1], rot[nb, 2], rot[nb, 3], q0, q1, q2, q3, Gall[p], nG[p])
        if ang > threshold:
          continue
        found = True
        if ang > best:
          best = ang
        acc += w[o] * ang
        cnt += w[o]
    out[k] = (best if maximal else acc / cnt) if found else np.nan


# the grain reference orientation deviation of every pixel: the reference taken over the
# equivalent closest to the pixel, and the deviation inv(ref) rot
def _grodLoop(rot, ref, indexed, G, nG, out):
  n = rot.shape[0]
  for k in prange(n):
    if (not indexed[k]) or np.isnan(ref[k, 0]):
      for c in range(4):
        out[k, c] = np.nan
      continue
    q0, q1, q2, q3 = rot[k, 0], rot[k, 1], rot[k, 2], rot[k, 3]
    c0, c1, c2, c3 = _closestTo(ref[k, 0], ref[k, 1], ref[k, 2], ref[k, 3], q0, q1, q2, q3, G, nG)
    out[k, 0] = c0 * q0 + c1 * q1 + c2 * q2 + c3 * q3
    out[k, 1] = c0 * q1 - c1 * q0 - c2 * q3 + c3 * q2
    out[k, 2] = c0 * q2 + c1 * q3 - c2 * q0 - c3 * q1
    out[k, 3] = c0 * q3 - c1 * q2 + c2 * q1 - c3 * q0


# ------------------------------------------------------------------ the simplex

# one pivot of the tableau on (r, c)
def _pivot(T, basis, r, c):
  piv = T[r, c]
  for j in range(T.shape[1]):
    T[r, j] /= piv
  for i in range(T.shape[0]):
    if i == r:
      continue
    f = T[i, c]
    if f != 0.0:
      for j in range(T.shape[1]):
        T[i, j] -= f * T[r, j]
  basis[r] = c


# the reduced costs of the tableau for a cost vector over the first ncols columns
def _reducedCosts(T, basis, cost, ncols):
  m = basis.shape[0]
  last = T.shape[0] - 1
  for j in range(T.shape[1]):
    T[last, j] = cost[j] if j < ncols else 0.0
  for i in range(m):
    cb = cost[basis[i]] if basis[i] < ncols else 0.0
    if cb != 0.0:
      for j in range(T.shape[1]):
        T[last, j] -= cb * T[i, j]


# the simplex iteration over the first ncols columns with Bland's rule: 0 optimal, 1
# unbounded, 2 the iteration limit
def _simplexSolve(T, basis, ncols, tol, maxIter):
  m = basis.shape[0]
  last = T.shape[0] - 1
  rhs = T.shape[1] - 1
  for _ in range(maxIter):
    c = -1
    for j in range(ncols):
      if T[last, j] < -tol:
        c = j
        break
    if c < 0:
      return 0
    r = -1
    ratio = np.inf
    for i in range(m):
      if T[i, c] > tol:
        q = T[i, rhs] / T[i, c]
        if q < ratio - 1e-12 or (abs(q - ratio) <= 1e-12 and r >= 0 and basis[i] < basis[r]):
          ratio, r = q, i
    if r < 0:
      return 1
    _pivot(T, basis, r, c)
  return 2


# min c x under A x = b, x >= 0, by the two phase simplex on a dense tableau: the rows are
# scaled and signed so the artificial basis is feasible, phase one drives the artificials
# out, phase two runs on the original columns. Returns 0 with x written, or a code
def _linearProgram(A, b, c, tol, maxIter, x):
  m, n = A.shape
  T = np.zeros((m + 1, n + m + 1))
  basis = np.empty(m, dtype=np.int64)
  for i in range(m):
    scale = abs(b[i])
    for j in range(n):
      scale = max(scale, abs(A[i, j]))
    if scale == 0.0:
      scale = 1.0
    if b[i] < 0:
      scale = -scale
    for j in range(n):
      T[i, j] = A[i, j] / scale
    T[i, n + m] = b[i] / scale
    T[i, n + i] = 1.0
    basis[i] = n + i
  cost = np.zeros(n + m)
  for j in range(n, n + m):
    cost[j] = 1.0
  _reducedCosts(T, basis, cost, n + m)
  status = _simplexSolve(T, basis, n + m, tol, maxIter)
  if status != 0:
    return 3
  infeas = 0.0
  for i in range(m):
    if basis[i] >= n:
      infeas += T[i, n + m]
  if infeas > 10 * tol:
    return 4
  # an artificial still basic at zero is pivoted out on any original column, or its row
  # is redundant and ignored
  alive = np.ones(m, dtype=np.bool_)
  for i in range(m):
    if basis[i] >= n:
      col = -1
      for j in range(n):
        if abs(T[i, j]) > tol:
          inBasis = False
          for t in range(m):
            if basis[t] == j:
              inBasis = True
          if not inBasis:
            col = j
            break
      if col < 0:
        alive[i] = False
        for j in range(T.shape[1]):
          T[i, j] = 0.0
      else:
        _pivot(T, basis, i, col)
  scale = 1e-300
  for j in range(n):
    scale = max(scale, abs(c[j]))
  cost2 = np.zeros(n + m)
  for j in range(n):
    cost2[j] = c[j] / scale
  _reducedCosts(T, basis, cost2, n)
  status = _simplexSolve(T, basis, n, tol, maxIter)
  if status != 0:
    return 5
  for j in range(n):
    x[j] = 0.0
  for i in range(m):
    if alive[i] and basis[i] < n:
      x[basis[i]] = max(T[i, n + m], 0.0)
  return 0


# M z = r for a symmetric positive semidefinite M by Cholesky, the diagonal raised by 1e-16 of
# its largest entry, so that dependent rows of a program leave it solvable; more would shift
# the steps of the badly conditioned last iterations off the constraints
def _choleskySolve(M, r):
  m = M.shape[0]
  jitter = 0.0
  for i in range(m):
    jitter = max(jitter, M[i, i])
  jitter = 1e-16 * jitter if jitter > 0 else 1e-300
  L = np.zeros((m, m))
  for i in range(m):
    for j in range(i + 1):
      t = M[i, j] + (jitter if i == j else 0.0)
      for k in range(j):
        t -= L[i, k] * L[j, k]
      L[i, j] = np.sqrt(max(t, jitter)) if i == j else t / L[j, j]
  z = np.empty(m)
  for i in range(m):
    t = r[i]
    for k in range(i):
      t -= L[i, k] * z[k]
    z[i] = t / L[i, i]
  for i in range(m - 1, -1, -1):
    t = z[i]
    for k in range(i + 1, m):
      t -= L[k, i] * z[k]
    z[i] = t / L[i, i]
  return z


# min c x under A x = b, x >= 0, at the analytic centre of the optimal face, the solution a
# symmetric program keeps symmetric, by the primal dual path following method: Newton steps
# towards the central path at 0.3 mu, kept inside the positive orthant, the normal
# equations A diag(x / s) A^T by Cholesky. Returns 0 with x written, 1 where the residuals and
# the duality gap x.s, the error of the objective, do not fall below tol relative to the data
# within maxIter
def _centreProgram(A, b, c, tol, maxIter, x):
  m, n = A.shape
  s, dx, ds, d, w = np.ones(n), np.empty(n), np.empty(n), np.empty(n), np.empty(n)
  lam, dlam, rp, rhs = np.zeros(m), np.empty(m), np.empty(m), np.empty(m)
  rd = np.empty(n)
  M = np.empty((m, m))
  for j in range(n):
    x[j] = 1.0
  nb = np.sqrt(b @ b)
  nc = np.sqrt(c @ c)
  for _ in range(maxIter):
    # the residuals, the duality gap and the objective
    np_, nd, gap, cx = 0.0, 0.0, 0.0, 0.0
    for i in range(m):
      t = b[i]
      for j in range(n):
        t -= A[i, j] * x[j]
      rp[i] = t
      np_ += t * t
    for j in range(n):
      t = c[j] - s[j]
      for i in range(m):
        t -= A[i, j] * lam[i]
      rd[j] = t
      nd += t * t
      gap += x[j] * s[j]
      cx += c[j] * x[j]
    if np.sqrt(np_) <= tol * (1 + nb) and np.sqrt(nd) <= tol * (1 + nc) and gap <= tol * (1 + abs(cx)):
      return 0
    # the Newton step towards the central path at 0.3 mu, by the normal equations
    target = 0.3 * gap / n
    for j in range(n):
      d[j] = x[j] / s[j]
      w[j] = (target - x[j] * s[j] - x[j] * rd[j]) / s[j]
    for i in range(m):
      t = rp[i]
      for j in range(n):
        t -= A[i, j] * w[j]
      rhs[i] = t
      for k in range(i + 1):
        t = 0.0
        for j in range(n):
          t += A[i, j] * d[j] * A[k, j]
        M[i, k] = t
        M[k, i] = t
    dlam[:] = _choleskySolve(M, rhs)
    ap, ad = 1.0, 1.0
    for j in range(n):
      t = rd[j]
      for i in range(m):
        t -= A[i, j] * dlam[i]
      ds[j] = t
      dx[j] = (target - x[j] * s[j] - x[j] * t) / s[j]
      if dx[j] < 0:
        ap = min(ap, -0.95 * x[j] / dx[j])
      if ds[j] < 0:
        ad = min(ad, -0.95 * s[j] / ds[j])
    for j in range(n):
      x[j] += ap * dx[j]
      s[j] += ad * ds[j]
    for i in range(m):
      lam[i] += ad * dlam[i]
  return 1


# the dislocation fit of every pixel: the systems in the frame of the curvature, one set for
# all pixels or one per pixel, the curvature of each system on the known components as the
# columns of the program, both signs of every system, the line energies as the cost, solved at
# the centre of its optimal face; a pixel with an unknown curvature or systems is left NaN
def _gndLoop(kappa, known, b, l, u, tol, maxIter, gnd, rho):
  n = kappa.shape[0]
  ns = b.shape[1]
  m = known.shape[0]
  for k in prange(n):
    gnd[k] = np.nan
    for j in range(ns):
      rho[k, j] = np.nan
    kb = np.int64(k) if b.shape[0] > 1 else np.int64(0)
    ok = True
    for r in range(m):
      if np.isnan(kappa[k, known[r]]):
        ok = False
    for j in range(ns):
      if np.isnan(b[kb, j, 0]) or np.isnan(l[kb, j, 0]):
        ok = False
    if not ok:
      continue
    A = np.empty((m, 2 * ns))
    bvec = np.empty(m)
    for r in range(m):
      bvec[r] = kappa[k, known[r]]
    for j in range(ns):
      bx, by, bz = b[kb, j, 0], b[kb, j, 1], b[kb, j, 2]
      lx, ly, lz = l[kb, j, 0], l[kb, j, 1], l[kb, j, 2]
      half = (bx * lx + by * ly + bz * lz) / 2
      for r in range(m):
        idx = known[r]
        a, bcol = idx // 3, idx % 3
        la = lx if a == 0 else (ly if a == 1 else lz)
        bb = bx if bcol == 0 else (by if bcol == 1 else bz)
        val = la * bb - (half if a == bcol else 0.0)
        A[r, j] = val
        A[r, ns + j] = -val
    cvec = np.empty(2 * ns)
    for j in range(ns):
      cvec[j] = u[kb, j]
      cvec[ns + j] = u[kb, j]
    x = np.empty(2 * ns)
    if _centreProgram(A, bvec, cvec, tol, maxIter, x) != 0:
      continue
    total = 0.0
    for j in range(ns):
      rho[k, j] = x[j] - x[ns + j]
      total += abs(rho[k, j]) * u[kb, j]
    gnd[k] = total



# ------------------------------------------------------------------ the window filters

# the window filter of every pixel of a component over the measured pixels of its window,
# within the component: mode 0 the mean, 1 the componentwise median, 2 Kuwahara, the mean of
# the most homogeneous of the four quadrants quad marks per offset; a pixel whose window
# holds no measurement keeps its value
def _windowLoop(u, comp, isData, lk, ij, offs, quad, mode, out):
  n = u.shape[0]
  no = offs.shape[0]
  for k in prange(n):
    for c in range(3):
      out[k, c] = u[k, c]
    if comp[k] == 0:
      continue
    buf = np.empty((no, 3))
    which = np.empty(no, dtype=np.int64)
    cnt = 0
    for o in range(no):
      nb = _neighbour(lk, ij, k, offs[o, 0], offs[o, 1])
      if nb < 0 or comp[nb] != comp[k] or not isData[nb]:
        continue
      for c in range(3):
        buf[cnt, c] = u[nb, c]
      which[cnt] = o
      cnt += 1
    if cnt == 0:
      continue
    if mode == 0:
      for c in range(3):
        s = 0.0
        for i in range(cnt):
          s += buf[i, c]
        out[k, c] = s / cnt
    elif mode == 1:
      col = np.empty(cnt)
      for c in range(3):
        for i in range(cnt):
          col[i] = buf[i, c]
        col.sort()
        out[k, c] = col[cnt // 2] if cnt % 2 == 1 else (col[cnt // 2 - 1] + col[cnt // 2]) / 2
    else:
      bestVar = np.inf
      for q in range(4):
        m = 0
        s0 = s1 = s2 = 0.0
        for i in range(cnt):
          if quad[q, which[i]]:
            m += 1
            s0 += buf[i, 0]
            s1 += buf[i, 1]
            s2 += buf[i, 2]
        if m == 0:
          continue
        mu0, mu1, mu2 = s0 / m, s1 / m, s2 / m
        v = 0.0
        for i in range(cnt):
          if quad[q, which[i]]:
            v += (buf[i, 0] - mu0) ** 2 + (buf[i, 1] - mu1) ** 2 + (buf[i, 2] - mu2) ** 2
        v /= m
        if v < bestVar:
          bestVar = v
          out[k, 0], out[k, 1], out[k, 2] = mu0, mu1, mu2


# ------------------------------------------------------------------ the graph solver

# y = A x for the operator of the variational filters over the graph: the data weights wd on
# the diagonal and alpha K^T W K, with K the difference along the edges and W the weight per
# edge (order 1), or K the Laplacian of the graph and W the weight per pixel (order 2). The
# edges at every pixel are listed in CSR form: ptr, the neighbour adj and the edge eid.
# Returns x . y over the free pixels, which the conjugate gradient needs of the same pass.
# Only the free pixels are evaluated, and for the Laplacian the active ones, the neighbours
# a free pixel reads; a component that has converged is neither and costs nothing
def _applyOperator(x, wd, wr, alpha, order, ptr, adj, eid, free, active, y, tmp2):
  n = x.shape[0]
  d = x.shape[1]
  dot = 0.0
  if order == 1:
    for i in prange(n):
      if not free[i]:
        continue
      for c in range(d):
        y[i, c] = wd[i] * x[i, c]
      for t in range(ptr[i], ptr[i + 1]):
        j = adj[t]
        w = alpha * wr[eid[t]]
        for c in range(d):
          y[i, c] += w * (x[i, c] - x[j, c])
      for c in range(d):
        dot += x[i, c] * y[i, c]
  else:
    for i in prange(n):
      if not active[i]:
        continue
      for c in range(d):
        tmp2[i, c] = x[i, c] * (ptr[i + 1] - ptr[i])
      for t in range(ptr[i], ptr[i + 1]):
        j = adj[t]
        for c in range(d):
          tmp2[i, c] -= x[j, c]
      for c in range(d):
        tmp2[i, c] *= wr[i]
    for i in prange(n):
      if not free[i]:
        continue
      for c in range(d):
        y[i, c] = wd[i] * x[i, c] + alpha * tmp2[i, c] * (ptr[i + 1] - ptr[i])
      for t in range(ptr[i], ptr[i + 1]):
        j = adj[t]
        for c in range(d):
          y[i, c] -= alpha * tmp2[j, c]
      for c in range(d):
        dot += x[i, c] * y[i, c]
  return dot


# the conjugate gradient on the operator above from the start x, the fixed pixels held at
# their values and taken off the free ones through the residual, Jacobi preconditioned, in
# three passes over the map per step; stops at a relative residual of tol or after maxIter
# steps. Returns the steps taken
def _cgLoop(x, b, wd, wr, alpha, order, ptr, adj, eid, free, active, tol, maxIter, work):
  n, d = x.shape
  y, tmp2, r, z, p = work[0], work[1], work[2], work[3], work[4]
  # the diagonal of the operator, for the preconditioner
  diag = np.empty(n)
  for i in prange(n):
    acc = 0.0
    if not free[i]:
      diag[i] = 1.0
      continue
    if order == 1:
      for t in range(ptr[i], ptr[i + 1]):
        acc += wr[eid[t]]
    else:
      deg = ptr[i + 1] - ptr[i]
      acc = deg * deg * wr[i]
      for t in range(ptr[i], ptr[i + 1]):
        acc += wr[adj[t]]
    diag[i] = wd[i] + alpha * acc
    if diag[i] <= 0:
      diag[i] = 1.0
  _applyOperator(x, wd, wr, alpha, order, ptr, adj, eid, free, active, y, tmp2)
  # the work arrays are zero where a pixel is not free, and only the free entries are ever
  # written, so a pixel that stops being free leaves nothing a neighbour still reads
  bnorm = 0.0
  rz = 0.0
  rnorm = 0.0
  for i in prange(n):
    if free[i]:
      for c in range(d):
        r[i, c] = b[i, c] - y[i, c]
        bnorm += b[i, c] * b[i, c]
        rnorm += r[i, c] * r[i, c]
        z[i, c] = r[i, c] / diag[i]
        rz += r[i, c] * z[i, c]
        p[i, c] = z[i, c]
  bnorm = np.sqrt(bnorm)
  if bnorm == 0.0:
    bnorm = 1.0
  it = 0
  while it < maxIter and np.sqrt(rnorm) > tol * bnorm:
    pAp = _applyOperator(p, wd, wr, alpha, order, ptr, adj, eid, free, active, y, tmp2)
    if pAp <= 0.0:
      break
    a = rz / pAp
    rzNew = 0.0
    rnorm = 0.0
    for i in prange(n):
      if free[i]:
        for c in range(d):
          x[i, c] += a * p[i, c]
          r[i, c] -= a * y[i, c]
          z[i, c] = r[i, c] / diag[i]
          rzNew += r[i, c] * z[i, c]
          rnorm += r[i, c] * r[i, c]
    beta = rzNew / rz if rz > 0 else 0.0
    rz = rzNew
    for i in prange(n):
      if free[i]:
        for c in range(d):
          p[i, c] = z[i, c] + beta * p[i, c]
    it += 1
  return it


# the weights of one reweighting step: per edge or pixel from the residual norm t, zero
# above the threshold and Huber's eps / sqrt(t^2 + eps^2) below it where the penalty is
# absolute; per pixel the data weight of a measurement; and the right hand side
def _irlsWeightsLoop(t, x, f, isData, l1Data, l1Reg, threshold, eps, edges, active, wr, wd, b):
  for e in prange(t.shape[0]):
    if edges.shape[0] == t.shape[0] and not active[edges[e, 0]]:
      continue
    if t.shape[0] == x.shape[0] and edges.shape[0] != t.shape[0] and not active[e]:
      continue
    if t[e] > threshold:
      wr[e] = 0.0
    elif l1Reg:
      wr[e] = eps / np.sqrt(t[e] * t[e] + eps * eps)
    else:
      wr[e] = 1.0
  n, d = x.shape
  for i in prange(n):
    if not active[i]:
      continue
    w = 0.0
    if isData[i]:
      if l1Data:
        td = 0.0
        for c in range(d):
          td += (x[i, c] - f[i, c]) ** 2
        w = eps / np.sqrt(td + eps * eps)
      else:
        w = 1.0
    wd[i] = w
    for c in range(d):
      b[i, c] = w * f[i, c]


# the norm of K x per edge (order 1) or per pixel (order 2), the residual the reweighting
# reads, for the active pixels and the edges between them; the rest is left as it was
def _residualNormLoop(x, order, edges, ptr, adj, active, out):
  d = x.shape[1]
  if order == 1:
    for e in prange(edges.shape[0]):
      a, b = edges[e, 0], edges[e, 1]
      if not active[a]:
        continue
      acc = 0.0
      for c in range(d):
        acc += (x[a, c] - x[b, c]) ** 2
      out[e] = np.sqrt(acc)
  else:
    for i in prange(x.shape[0]):
      if not active[i]:
        continue
      acc = 0.0
      for c in range(d):
        v = 0.0
        for t in range(ptr[i], ptr[i + 1]):
          v += x[i, c] - x[adj[t], c]
        acc += v * v
      out[i] = np.sqrt(acc)


# the energy the reweighting minimises, per component, over the active pixels and the edges
# between them: eps sqrt(t^2 + eps^2) for an absolute value and t^2 / 2 for a square, the
# regularisation capped at the threshold, and the data term of the measurements. The
# edges and pixels in E.shape[0] chunks, each summing into its own row, which the caller adds
# up; _componentEnergy is the oracle
def _irlsEnergyLoop(x, f, isData, l1Data, l1Reg, threshold, eps, alpha, order, edges, ptr, adj, comp, active, E):
  d = x.shape[1]
  nch = E.shape[0]
  m = edges.shape[0] if order == 1 else x.shape[0]
  n = x.shape[0]
  for ch in prange(nch):
    for j in range(E.shape[1]):
      E[ch, j] = 0.0
    for e in range(ch * m // nch, (ch + 1) * m // nch):
      a = edges[e, 0] if order == 1 else e
      if not active[a]:
        continue
      acc = 0.0
      if order == 1:
        b = edges[e, 1]
        for c in range(d):
          acc += (x[a, c] - x[b, c]) ** 2
      else:
        for c in range(d):
          v = 0.0
          for k in range(ptr[a], ptr[a + 1]):
            v += x[a, c] - x[adj[k], c]
          acc += v * v
      t = min(np.sqrt(acc), threshold)
      E[ch, comp[a]] += alpha * (eps * np.sqrt(t * t + eps * eps) if l1Reg else t * t / 2)
    for i in range(ch * n // nch, (ch + 1) * n // nch):
      if not (active[i] and isData[i]):
        continue
      acc = 0.0
      for c in range(d):
        acc += (x[i, c] - f[i, c]) ** 2
      E[ch, comp[i]] += eps * np.sqrt(acc + eps * eps) if l1Data else acc / 2


# every pixel of a component as the left tangent vector at its reference, over the
# equivalent closest to it: u = log(closest(rot) conj(ref)), and the closest image itself
def _tangentLoop(rot, ref, indexed, phase, Gall, nG, img, u):
  n = rot.shape[0]
  for k in prange(n):
    if not indexed[k]:
      for c in range(3):
        u[k, c] = 0.0
      for c in range(4):
        img[k, c] = np.nan
      continue
    p = phase[k]
    q0, q1, q2, q3 = ref[k, 0], ref[k, 1], ref[k, 2], ref[k, 3]
    c0, c1, c2, c3 = _closestTo(rot[k, 0], rot[k, 1], rot[k, 2], rot[k, 3], q0, q1, q2, q3, Gall[p], nG[p])
    img[k, 0], img[k, 1], img[k, 2], img[k, 3] = c0, c1, c2, c3
    # conj(ref) c, the vector of the rotation from the reference to the pixel
    m0 = q0 * c0 + q1 * c1 + q2 * c2 + q3 * c3
    m1 = q0 * c1 - q1 * c0 - q2 * c3 + q3 * c2
    m2 = q0 * c2 + q1 * c3 - q2 * c0 - q3 * c1
    m3 = q0 * c3 - q1 * c2 + q2 * c1 - q3 * c0
    nrm = np.sqrt(m1 * m1 + m2 * m2 + m3 * m3)
    f = 0.0 if nrm < 1e-15 else (2 * np.arctan2(nrm, abs(m0)) / nrm) * (-1.0 if m0 < 0 else 1.0)
    u[k, 0], u[k, 1], u[k, 2] = f * m1, f * m2, f * m3


# the rotation ref exp(v) of every pixel: the reference turned by the tangent vector
def _expLoop(ref, v, out):
  n = v.shape[0]
  for k in prange(n):
    w = np.sqrt(v[k, 0] ** 2 + v[k, 1] ** 2 + v[k, 2] ** 2)
    if w < 1e-15:
      e0, e1, e2, e3 = 1.0, 0.0, 0.0, 0.0
    else:
      sc = np.sin(w / 2) / w
      e0, e1, e2, e3 = np.cos(w / 2), sc * v[k, 0], sc * v[k, 1], sc * v[k, 2]
    r0, r1, r2, r3 = ref[k, 0], ref[k, 1], ref[k, 2], ref[k, 3]
    out[k, 0] = r0 * e0 - r1 * e1 - r2 * e2 - r3 * e3
    out[k, 1] = r0 * e1 + r1 * e0 + r2 * e3 - r3 * e2
    out[k, 2] = r0 * e2 - r1 * e3 + r2 * e0 + r3 * e1
    out[k, 3] = r0 * e3 + r1 * e2 - r2 * e1 + r3 * e0


# ------------------------------------------------------------------ the compilation of these

# the neighbours of every pixel z at the slot offsets off, -1 for an empty slot, and the cells of
# interest marked in isI: the pixels' own and their neighbours'
def _absorbSetupLoop(z, slot, P, off, nb, isI):
  for t in range(z.shape[0]):
    s = slot[z[t]]
    isI[s] = True
    for k in range(off.shape[0]):
      q = P[s + off[k]]
      nb[t, k] = q
      if q >= 0:
        isI[slot[q]] = True


# the index box on the raster of a segment with the ends u1 and u2 in raster coordinates, widened by mg
# and rounded half up, within the raster
def _absorbBox(u1, u2, mg, ni, nj):
  i0 = max(int(np.floor(min(u1[0], u2[0]) - mg[0] + 0.5)), 0)
  j0 = max(int(np.floor(min(u1[1], u2[1]) - mg[1] + 0.5)), 0)
  i1 = min(int(np.floor(max(u1[0], u2[0]) + mg[0] + 0.5)), ni - 1)
  j1 = min(int(np.floor(max(u1[1], u2[1]) + mg[1] + 0.5)), nj - 1)
  return i0, j0, i1, j1


# the boundary segments u1-u2 listed by the lattice cells they may meet: every segment into the cells of
# its index box that isI marks, the cells' starts into items and items, the segments of a cell in
# increasing order
def _absorbListLoop(u1, u2, mg, ni, nj, isI, first):
  items = np.empty(0, np.int64)
  for p in range(2):
    for m in range(u1.shape[0]):
      i0, j0, i1, j1 = _absorbBox(u1[m], u2[m], mg, ni, nj)
      for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
          c = i * nj + j
          if isI[c]:
            if p == 0:
              first[c + 1] += 1
            else:
              items[first[c]] = m
              first[c] += 1
    if p == 0:
      for c in range(first.shape[0] - 1):
        first[c + 1] += first[c]
      items = np.empty(first[first.shape[0] - 1], np.int64)
  for c in range(first.shape[0] - 1, 0, -1):
    first[c] = first[c - 1]
  first[0] = 0
  return items


# whether the segment a-b and the convex cell at (cx, cy) with the corners uc, the outward edge
# normals nrm at the offsets h, have a separating axis: the segment's line with every corner strictly
# on one side, or a cell edge with both ends strictly beyond it
def _separated(cx, cy, ax, ay, bx, by, uc, nrm, h):
  dx, dy = bx - ax, by - ay
  pos, neg = True, True
  for c in range(uc.shape[0]):
    pr = (cx - ax + uc[c, 0]) * dy - (cy - ay + uc[c, 1]) * dx
    pos, neg = pos and pr > 0, neg and pr < 0
  if pos or neg:
    return True
  for c in range(uc.shape[0]):
    if (ax - cx) * nrm[c, 0] + (ay - cy) * nrm[c, 1] > h[c] and (bx - cx) * nrm[c, 0] + (by - cy) * nrm[c, 1] > h[c]:
      return True
  return False


# whether the segments p1-p2 and a-b meet, touching included; a segment on the line of the other
# cuts it only where they overlap
def _cuts(p1x, p1y, p2x, p2y, ax, ay, bx, by):
  o1 = (bx - ax) * (p1y - ay) - (by - ay) * (p1x - ax)
  o2 = (bx - ax) * (p2y - ay) - (by - ay) * (p2x - ax)
  o3 = (p2x - p1x) * (ay - p1y) - (p2y - p1y) * (ax - p1x)
  o4 = (p2x - p1x) * (by - p1y) - (p2y - p1y) * (bx - p1x)
  if o1 * o2 > 0 or o3 * o4 > 0:
    return False
  if o1 == 0 and o2 == 0:
    t1 = (ax - p1x) * (p2x - p1x) + (ay - p1y) * (p2y - p1y)
    t2 = (bx - p1x) * (p2x - p1x) + (by - p1y) * (p2y - p1y)
    if max(t1, t2) < 0 or min(t1, t2) > (p2x - p1x) ** 2 + (p2y - p1y) ** 2:
      return False
  return True


# which of the pixels z a boundary segment of its cell slot[z] meets at its nudged unit cell uc,
# the segments a-b in the cells' lists (first, items); calcgrains._absorbPython is the NumPy form
def _absorbCrossLoop(z, slot, xy, uc, nrm, h, a, b, first, items, crossed):
  for t in prange(z.shape[0]):
    cx, cy = xy[z[t], 0], xy[z[t], 1]
    for mm in range(first[slot[z[t]]], first[slot[z[t]] + 1]):
      m = items[mm]
      if not _separated(cx, cy, a[m, 0], a[m, 1], b[m, 0], b[m, 1], uc, nrm, h):
        crossed[t] = True
        break


# the grains passed along the links: an uncrossed pixel z[t] still at 0 takes the grain of the first
# neighbour nb[t, k], in the order of k, that has one and whose centre no segment of either cell
# separates from its own, every link tested once, in sweeps over k until nothing new is given, each
# sweep over the pixels still open; calcgrains._absorbPython is the NumPy form
def _absorbLinkLoop(z, slot, nb, xy, a, b, first, items, crossed, out):
  nz, nk = nb.shape
  tested = np.zeros((nz, nk), np.bool_)
  res = np.zeros(nz, np.int64)
  act = np.empty(nz, np.int64)
  while True:
    n = 0
    for t in range(nz):
      if not crossed[t] and out[z[t]] == 0:
        act[n] = t
        n += 1
    nNew = 0
    for k in range(nk):
      for u in prange(n):
        t = act[u]
        p, q = z[t], nb[t, k]
        res[t] = 0
        if out[p] != 0 or tested[t, k] or q < 0 or out[q] <= 0:
          continue
        tested[t, k] = True
        cut = False
        for cell in (slot[p], slot[q]):
          for mm in range(first[cell], first[cell + 1]):
            m = items[mm]
            if _cuts(xy[p, 0], xy[p, 1], xy[q, 0], xy[q, 1], a[m, 0], a[m, 1], b[m, 0], b[m, 1]):
              cut = True
              break
          if cut:
            break
        if not cut:
          res[t] = out[q]
      for u in range(n):
        t = act[u]
        if res[t] > 0:
          out[z[t]] = res[t]
          nNew += 1
    if nNew == 0:
      break


def absorbNumba(z, slot, P, off, xy, uc, nrm, h, a, b, u1, u2, mg, sz, out, backend=None):
  """the absorption of the pixels z written into out through the compiled loops: the neighbours and
  the cells of interest, the segment lists of the lattice cells, the crossed pixels, the grains passed
  along the links; False without numba"""
  loops = [_pixelLoop(f, True, backend) for f in (_absorbCrossLoop, _absorbLinkLoop)]
  if loops[0] is None:
    return False
  nb = np.empty((z.shape[0], off.shape[0]), np.int64)
  isI = np.zeros(P.shape[0], np.bool_)
  _COMPILED["_absorbSetupLoop"](z, slot, P, off, nb, isI)
  first = np.zeros(P.shape[0] + 1, np.int64)
  items = _COMPILED["_absorbListLoop"](u1, u2, mg, int(sz[0]), int(sz[1]), isI, first)
  crossed = np.zeros(z.shape[0], np.bool_)
  loops[0](z, slot, xy, uc, nrm, h, a, b, first, items, crossed)
  loops[1](z, slot, nb, xy, a, b, first, items, crossed, out)
  return True


# the stencil steps from the seeds through the mask cells m, layer by layer up to n: a cell reached
# in layer k takes the seed of its first neighbour in stencil order (off) reached in layer k - 1;
# decomposition.geoDist is the NumPy form
def _geoDistLoop(d, src, m, off, n):
  hit = np.empty(m.shape[0], np.int64)
  hsrc = np.empty(m.shape[0], np.int64)
  for k in range(1, n + 1):
    cnt = 0
    for t in range(m.shape[0]):
      c = m[t]
      if not np.isinf(d[c]):
        continue
      for q in range(off.shape[0]):
        if d[c + off[q]] == k - 1:
          hit[cnt], hsrc[cnt] = c, src[c + off[q]]
          cnt += 1
          break
    if cnt == 0:
      break
    for u in range(cnt):
      d[hit[u]], src[hit[u]] = k, hsrc[u]


def geoDistNumba(d, src, m, off, n, backend=None):
  """the layers of decomposition.geoDist written into d and src; False without numba"""
  loop = _compiledLoop(_geoDistLoop, backend=backend)
  if loop is None:
    return False
  loop(d, src, m.astype(np.int64), off, n)
  return True


# ------------------------------------------------------------------ the smoothing of a boundary

# steps of the normalised Laplacian L (indptr, indices, data) at the rates given, each free vertex
# moving by its rate times the row of L V, and after every step the vertices cid moved back into
# their cells as pixelCells.project moves them: centred at V0, faces along the directions (cs, sn)
# at the distances h, as far along a face as w; smoothing.taubinFilter's NumPy loop is the oracle
def _laplaceStepsLoop(V, indptr, indices, data, free, rates, cid, V0, cs, sn, h, w, out):
  cur, nxt = V.copy(), V.copy()
  for r in range(rates.shape[0]):
    rate = rates[r]
    for i in prange(V.shape[0]):
      for d in range(V.shape[1] if free[i] else 0):
        s = 0.0
        for jj in range(indptr[i], indptr[i + 1]):
          s += data[jj] * cur[indices[jj], d]
        nxt[i, d] = cur[i, d] + rate * s
    for k in prange(cid.shape[0]):
      i = cid[k]
      x0, x1 = nxt[i, 0] - V0[k, 0], nxt[i, 1] - V0[k, 1]
      best, bo = 0, -np.inf
      for q in range(cs.shape[1]):
        o = x0 * cs[k, q] + x1 * sn[k, q] - h[k]
        if o > bo:
          best, bo = q, o
      if bo > 0:
        c, s = cs[k, best], sn[k, best]
        t = min(max(x1 * c - x0 * s, -w[k]), w[k])
        x0, x1 = h[k] * c + t * -s, h[k] * s + t * c
      nxt[i, 0], nxt[i, 1] = x0 + V0[k, 0], x1 + V0[k, 1]
    cur, nxt = nxt, cur
  out[:, :] = cur


def laplaceStepsNumba(V, L, free, rates, cells=None, backend=None):
  """the vertices after the Laplacian steps at the rates given, each followed by the projection of
  the pixelCells cells, in one compiled loop; None without numba"""
  loop = _compiledLoop(_laplaceStepsLoop, parallel=True, backend=backend)
  if loop is None:
    return None
  L = L.tocsr()
  out = np.empty_like(V)
  arrays = cells.arrays() if cells is not None else (np.zeros(0, np.int64), np.zeros((0, 2)), np.zeros((0, 1)), np.zeros((0, 1)),
                                                     np.zeros(0), np.zeros(0))
  loop(np.ascontiguousarray(V, dtype=float), L.indptr.astype(np.int64), L.indices.astype(np.int64), L.data.astype(float),
       np.ascontiguousarray(free), np.asarray(rates, dtype=float), *arrays, out)
  return out


# ------------------------------------------------------------------ the straightening through the fill

# where the point (x, y) lies to the filled cells of the rigid lattice p0 + (i, j) M, Minv its
# inverse: the distance to the nearest other of the four lattice points around it minus the one
# to the nearest filled, +-inf where all four are of one kind, 0 where the two tie to rounding;
# the two nearest found on the squared distances, the roots taken of them alone (a root is
# monotone, so the nearest is the same); decomposition.fillDistance is the NumPy form
def _fillAt(x, y, p0, Minv, M, fill, lo0, lo1):
  ux, uy = x - p0[0], y - p0[1]
  ci = np.floor(ux * Minv[0, 0] + uy * Minv[1, 0])
  cj = np.floor(ux * Minv[0, 1] + uy * Minv[1, 1])
  dF, dO = np.inf, np.inf
  for k in range(4):
    I, J = ci + (k & 1), cj + (k >> 1)
    dx, dy = ux - (I * M[0, 0] + J * M[1, 0]), uy - (I * M[0, 1] + J * M[1, 1])
    d = dx * dx + dy * dy
    a, b = int(I) - lo0, int(J) - lo1
    if 0 <= a < fill.shape[0] and 0 <= b < fill.shape[1] and fill[a, b]:
      dF = min(dF, d)
    else:
      dO = min(dO, d)
  dF, dO = np.sqrt(dF), np.sqrt(dO)
  d = dO - dF
  return 0.0 if abs(d) <= 1e-12 * (dO + dF) and np.isfinite(d) else d


# the cut point of every segment from a to b by 16 bisections of the fill test's sign, as
# straightenInFill's NumPy form: the parameter of the end point
def _cutLoop(a, b, p0, Minv, M, fill, lo0, lo1, out):
  for k in prange(a.shape[0]):
    aIn = _fillAt(a[k, 0], a[k, 1], p0, Minv, M, fill, lo0, lo1) > 0
    lo, hi = 0.0, 1.0
    for _ in range(16):
      mid = (lo + hi) / 2
      if (_fillAt(a[k, 0] + mid * (b[k, 0] - a[k, 0]), a[k, 1] + mid * (b[k, 1] - a[k, 1]), p0, Minv, M, fill, lo0, lo1) > 0) == aIn:
        lo = mid
      else:
        hi = mid
    out[k] = (lo + hi) / 2


# the fill test at every point
def _fillLoop(P, p0, Minv, M, fill, lo0, lo1, out):
  for k in prange(P.shape[0]):
    out[k] = _fillAt(P[k, 0], P[k, 1], p0, Minv, M, fill, lo0, lo1)


_PIXEL_HELPERS = ("_fillAt", "_absorbSetupLoop", "_absorbBox", "_absorbListLoop", "_separated", "_cuts", "_range", "_closestTo", "_closestAngle", "_neighbour", "_comparable", "_pivot", "_reducedCosts", "_simplexSolve", "_linearProgram",
                  "_choleskySolve", "_centreProgram", "_above")
_PARALLEL_HELPERS = ("_applyOperator",)


# the helpers of the pixel and grain loops compiled and bound, and numba; None without numba
def _preparePixel():
  nb = _jit()
  if not nb:
    return None
  _bindHelpers(_PIXEL_HELPERS)
  _bindHelpers(_PARALLEL_HELPERS, parallel=True)
  return nb


# a loop of the pixels or the grains compiled once, after the helpers they call; None where the
# compiled loops do not run
def _pixelLoop(f, parallel, backend=None):
  if not _useNumba(backend):
    return None
  _preparePixel()
  return _compiledLoop(f, parallel=parallel, backend=backend)


# the curvature tensor of every pixel from the two derivatives in the plane, kappa = gx e1^T +
# gy e2^T, a column NaN where unknown marks it, each entry written once
def _planeTensorLoop(gx, gy, e1, e2, unknown, out):
  for k in prange(gx.shape[0]):
    for i in range(3):
      for j in range(3):
        out[k, i, j] = np.nan if unknown[j] else gx[k, i] * e1[j] + gy[k, i] * e2[j]


# the extremal widths of every hull, its vertices H[offsets[k]:offsets[k + 1]] in order: the
# narrowest over the normals of its edges, the widest between two of its vertices, each the
# first in the order of the edges and the points on a tie; an outline of one vertex keeps zeros
def _extremalWidthLoop(H, offsets, shortest, longest):
  for k in prange(len(offsets) - 1):
    a, L = offsets[k], offsets[k + 1] - offsets[k]
    best = np.inf
    for i in range(L):
      ex, ey = H[a + (i + 1) % L, 0] - H[a + i, 0], H[a + (i + 1) % L, 1] - H[a + i, 1]
      el = np.sqrt(ex * ex + ey * ey)
      if el == 0:
        continue
      nx, ny = -ey / el, ex / el
      lo, hi = np.inf, -np.inf
      for j in range(L):
        p = H[a + j, 0] * nx + H[a + j, 1] * ny
        lo, hi = min(lo, p), max(hi, p)
      if hi - lo < best:
        best = hi - lo
        shortest[k, 0], shortest[k, 1] = best * nx, best * ny
    far = -1.0
    for i in range(L):
      for j in range(L):
        dx, dy = H[a + j, 0] - H[a + i, 0], H[a + j, 1] - H[a + i, 1]
        d = dx * dx + dy * dy
        if d > far:
          far = d
          longest[k, 0], longest[k, 1] = dx, dy


_PIXEL_LOOPS = {"gradient": _gradientLoop, "kam": _kamLoop, "gnd": _gndLoop, "grod": _grodLoop, "window": _windowLoop, "cg": _cgLoop,
                "residualNorm": _residualNormLoop, "irlsWeights": _irlsWeightsLoop, "tangent": _tangentLoop, "exp": _expLoop,
                "fill": _fillLoop, "cut": _cutLoop, "planeTensor": _planeTensorLoop, "extremalWidths": _extremalWidthLoop, "irlsEnergy": _irlsEnergyLoop}


def pixelKernel(name, backend=None):
  """the compiled numba loop of the map's pixels named (gradient, kam, gnd, grod, window, ...),
  compiled on first call; None where the backend, else the preference 'kernels', is not numba or
  numba is missing"""
  return _pixelLoop(_PIXEL_LOOPS[name], True, backend)


# ------------------------------------------------------------------ the criterion and the grain table

# the angle criterion on every pair of neighbours: the largest |<q_j^-1 q_i, g>| over the
# proper group of their phase, the share of the phase's levels whose half cosine it exceeds;
# a pair of two phases is 0, a pair of a phase without orientations 1; criteria.gbcAngle's
# NumPy form is the oracle
def _angleCriterionLoop(rot, ph, i, j, Gall, nG, indexed, cosT, nLevels, out):
  for k in prange(len(i)):
    a, b = i[k], j[k]
    p = ph[a]
    if ph[b] != p:
      out[k] = 0.0
      continue
    if not indexed[p]:
      out[k] = 1.0
      continue
    a1, b1, c1, d1 = rot[b, 0], -rot[b, 1], -rot[b, 2], -rot[b, 3]
    a2, b2, c2, d2 = rot[a, 0], rot[a, 1], rot[a, 2], rot[a, 3]
    m0 = a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2
    m1 = b1 * a2 + a1 * b2 - d1 * c2 + c1 * d2
    m2 = c1 * a2 + d1 * b2 + a1 * c2 - b1 * d2
    m3 = d1 * a2 - c1 * b2 + b1 * c2 + a1 * d2
    best = -1.0
    for g in range(nG[p]):
      d = abs(m0 * Gall[p, g, 0] + m1 * Gall[p, g, 1] + m2 * Gall[p, g, 2] + m3 * Gall[p, g, 3])
      if d > best:
        best = d
    cnt = 0
    for l in range(nLevels[p]):
      if best > cosT[p, l]:
        cnt += 1
    out[k] = cnt / nLevels[p]


# every pixel of a grain of an indexed phase moved to its equivalent closest to the reference
# of its grain, signed towards it, as geometry.kernels.closestImage with the identity on the
# left; with chord the chord angle to the reference in dev instead of the image in q
def _toReferenceLoop(rot, ph, gid, refs, Gall, nG, indexed, chord, q, dev):
  for k in prange(len(gid)):
    g = gid[k]
    p = ph[k]
    if g <= 0 or not indexed[p]:
      continue
    t0, t1, t2, t3 = refs[g, 0], refs[g, 1], refs[g, 2], refs[g, 3]
    c0, c1, c2, c3 = rot[k, 0], -rot[k, 1], -rot[k, 2], -rot[k, 3]
    m0 = c0 * t0 - c1 * t1 - c2 * t2 - c3 * t3
    m1 = c1 * t0 + c0 * t1 - c3 * t2 + c2 * t3
    m2 = c2 * t0 + c3 * t1 + c0 * t2 - c1 * t3
    m3 = c3 * t0 - c2 * t1 + c1 * t2 + c0 * t3
    best, br = -1.0, 0
    for r in range(nG[p]):
      d = abs(m0 * Gall[p, r, 0] + m1 * Gall[p, r, 1] + m2 * Gall[p, r, 2] + m3 * Gall[p, r, 3])
      if d > best:
        best, br = d, r
    b0, b1, b2, b3 = rot[k, 0], rot[k, 1], rot[k, 2], rot[k, 3]
    r0, r1, r2, r3 = Gall[p, br, 0], Gall[p, br, 1], Gall[p, br, 2], Gall[p, br, 3]
    p0 = b0 * r0 - b1 * r1 - b2 * r2 - b3 * r3
    p1 = b1 * r0 + b0 * r1 - b3 * r2 + b2 * r3
    p2 = b2 * r0 + b3 * r1 + b0 * r2 - b1 * r3
    p3 = b3 * r0 - b2 * r1 + b1 * r2 + b0 * r3
    if p0 * t0 + p1 * t1 + p2 * t2 + p3 * t3 < 0:
      p0, p1, p2, p3 = -p0, -p1, -p2, -p3
    if chord:
      h = np.sqrt((t0 - p0) ** 2 + (t1 - p1) ** 2 + (t2 - p2) ** 2 + (t3 - p3) ** 2)
      dev[k] = 4 * np.arcsin(min(h / 2, 1.0))
    else:
      q[k, 0], q[k, 1], q[k, 2], q[k, 3] = p0, p1, p2, p3


# the last measurement of every grain, the images summed per grain in the order of the
# measurements, and the chord angles summed likewise: the serial halves of the grain table
def _lastPixelLoop(gid, rank, last):
  for k in range(len(gid)):
    g = gid[k]
    if last[g] < 0 or rank[k] > rank[last[g]]:
      last[g] = k


def _sumByGrainLoop(gid, ph, indexed, x, acc):
  for k in range(len(gid)):
    g = gid[k]
    if g > 0 and indexed[ph[k]]:
      for c in range(x.shape[1]):
        acc[g, c] += x[k, c]


# the grains numbered in order of first appearance of their root over the measurements that
# have a cell, segment.segmentFrom's np.unique form the oracle
def _relabelLoop(raw, hasCell, label, grainId):
  cnt = 0
  for k in range(len(raw)):
    if hasCell[k]:
      r = raw[k]
      if label[r] == 0:
        cnt += 1
        label[r] = cnt
      grainId[k] = label[r]
  return cnt


# the coarse seeds of one FMC step, in the given order over the columns of a CSC coupling
# matrix: a node becomes a seed when its coupling to the seeds before it stays below its
# share alphaSum, fmc.coarseSeeds's loop the fallback
def _fmcSeedsLoop(order, indptr, indices, data, alphaSum, seed):
  for k in order:
    s = 0.0
    for e in range(indptr[k], indptr[k + 1]):
      if seed[indices[e]]:
        s += data[e]
    seed[k] = s < alphaSum[k]


# the sums over the edges of every loop into its outline's row of out: twice the area, the
# length of the outer loop, the length of all loops, the first moments times six and the
# second times twelve, twelve and twenty four, the edge list of polygon.loopEdges its oracle
def _loopSumsLoop(V, flat, start, length, owner, first, out):
  for l in range(start.shape[0]):
    k, s, n = owner[l], start[l], length[l]
    for i in range(n):
      a, b = flat[s + i], flat[s + (i + 1) % n]
      px, py, qx, qy = V[a, 0], V[a, 1], V[b, 0], V[b, 1]
      w = px * qy - qx * py
      d = np.sqrt((qx - px) ** 2 + (qy - py) ** 2)
      out[k, 0] += w
      if first[l]:
        out[k, 1] += d
      out[k, 2] += d
      out[k, 3] += (px + qx) * w
      out[k, 4] += (py + qy) * w
      out[k, 5] += (py * py + py * qy + qy * qy) * w
      out[k, 6] += (px * px + px * qx + qx * qx) * w
      out[k, 7] += (px * qy + 2 * px * py + 2 * qx * qy + qx * py) * w


# the widths of the point runs H[offsets[k]:offsets[k + 1]] seen from every direction of D,
# summed over the runs: a direction is one pass over the points, no projection is stored
def _projectionLengthLoop(H, offsets, D, out):
  for w in prange(D.shape[0]):
    dx, dy = D[w, 0], D[w, 1]
    acc = 0.0
    for k in range(offsets.shape[0] - 1):
      s, e = offsets[k], offsets[k + 1]
      if e > s:
        lo = hi = H[s, 0] * dx + H[s, 1] * dy
        for i in range(s + 1, e):
          p = H[i, 0] * dx + H[i, 1] * dy
          if p < lo:
            lo = p
          elif p > hi:
            hi = p
        acc += hi - lo
    out[w] = acc


# the outlines every point lies in, tested only against the outlines whose bounding box holds
# it, found through the buckets of a uniform grid (bucket b lists items[bstart[b]:bstart[b + 1]],
# ascending); inside is within the outer loop, the first of an outline, and outside its holes,
# by the crossing number of a ray to the right, as polygonSet.checkInside. dense writes every
# hit into hit, else first gets the least outline holding the point, -1 for none
def _insideOutlinesLoop(V, flat, start, length, loopStart, box, bstart, items, x0, y0, h, nx, ny, q,
                        dense, hit, first):
  for k in prange(q.shape[0]):
    qx, qy = q[k, 0], q[k, 1]
    first[k] = -1
    if not (qx == qx and qy == qy):
      continue
    bx, by = int(np.floor((qx - x0) / h)), int(np.floor((qy - y0) / h))
    if bx < 0 or by < 0 or bx >= nx or by >= ny:
      continue
    b = by * nx + bx
    for t in range(bstart[b], bstart[b + 1]):
      o = items[t]
      if qx < box[o, 0] or qx > box[o, 2] or qy < box[o, 1] or qy > box[o, 3]:
        continue
      inside = True
      for l in range(loopStart[o], loopStart[o + 1]):
        s, n = start[l], length[l]
        odd = False
        for i in range(n):
          px, py = V[flat[s + i], 0], V[flat[s + i], 1]
          j = flat[s + (i + 1) % n]
          ex, ey = V[j, 0], V[j, 1]
          if (py > qy) != (ey > qy):
            if px + (qy - py) / (ey - py) * (ex - px) > qx:
              odd = not odd
        if odd != (l == loopStart[o]):
          inside = False
          break
      if inside:
        if dense:
          hit[k, o] = True
        else:
          first[k] = o
          break


# ------------------------------------------------------------------ the closing of inner boundaries

# the cheapest path of every end of an inner boundary along the free faces to a boundary vertex
# that is not its own: the own boundary is what lies within minLoop steps of A (CSR Aptr, Aidx)
# from the end, an edge costs cost[fid] times 2 less the cosine of its direction to the end's,
# and a path stops at the first boundary vertex it meets and costs at most maxGap and at most the
# cheapest target so far. The search relaxes the vertices reached in the last round, in rounds,
# as MATLAB's closeInnerBoundary does for all ends at once, with its ties: the first candidate of
# a round wins a vertex, a vertex is improved by 1e-12 or more, and the first state made wins a
# target. paths[e, :plen[e]] are the faces from the target back to the end, plen[e] = 0 where none
# is in reach; closeinnerboundary.innerPaths runs it uncompiled as the fallback
def _innerPathsLoop(ends, endDir, deg, Aptr, Aidx, ptr, dst, fid, edgeDir, cost, maxGap, minLoop,
                    dist, made, prev, via, mark, queue, level, front, nxt, cw, cd, cf, cp, cand, touched, paths, plen):
  cap = paths.shape[1]
  for e in range(ends.shape[0]):
    s = ends[e]
    # the own boundary
    qh, qt = 0, 1
    queue[0], level[0], mark[s] = s, 0, e + 1
    while qh < qt:
      v, lv = queue[qh], level[qh]
      qh += 1
      if lv == minLoop:
        continue
      for t in range(Aptr[v], Aptr[v + 1]):
        w = Aidx[t]
        if mark[w] != e + 1:
          mark[w] = e + 1
          queue[qt], level[qt] = w, lv + 1
          qt += 1
    # the rounds of relaxation from the end
    ex, ey = endDir[e, 0], endDir[e, 1]
    nt, nMade, best = 1, 1, np.inf
    touched[0], dist[s], made[s] = s, 0.0, 0
    front[0] = s
    nf = 1
    while nf > 0:
      bound = min(maxGap, best)
      # the best candidate of every vertex reached, the first one on a tie
      nc, nw = 0, 0
      for a in range(nf):
        v = front[a]
        for t in range(ptr[v], ptr[v + 1]):
          w = dst[t]
          nd = dist[v] + cost[fid[t]] * (2.0 - edgeDir[t, 0] * ex - edgeDir[t, 1] * ey)
          if nd > bound:
            continue
          if cand[w] < 0:
            cand[w] = nc
            queue[nw] = w
            nw += 1
          elif nd < cd[cand[w]]:
            cand[w] = nc
          cw[nc], cd[nc], cf[nc], cp[nc] = w, nd, fid[t], v
          nc += 1
      if nc == 0:
        break
      ws = np.sort(queue[:nw])
      nf2 = 0
      for a in range(nw):
        w = ws[a]
        c = cand[w]
        cand[w] = -1
        nd = cd[c]
        if made[w] >= 0:
          if not nd < dist[w] - 1e-12:
            continue
        else:
          made[w] = nMade
          nMade += 1
          touched[nt] = w
          nt += 1
        dist[w], prev[w], via[w] = nd, cp[c], cf[c]
        if deg[w] > 0:
          if mark[w] != e + 1 and nd < best:
            best = nd
        else:
          nxt[nf2] = w
          nf2 += 1
      for a in range(nf2):
        front[a] = nxt[a]
      nf = nf2
    # the cheapest target, the first made on a tie
    target, td, tm = -1, np.inf, 0
    for a in range(nt):
      w = touched[a]
      if deg[w] > 0 and mark[w] != e + 1 and (dist[w] < td or (dist[w] == td and made[w] < tm)):
        target, td, tm = w, dist[w], made[w]
    n = 0
    if target >= 0:
      v = target
      while v != s and n < cap:
        paths[e, n] = via[v]
        n += 1
        v = prev[v]
    plen[e] = n
    for a in range(nt):
      dist[touched[a]] = np.inf
      made[touched[a]] = -1


# the cell corners the shortest path from A[t] to B[t] bends around in place of A[t] - Q[t] - B[t], the
# triangles in order: hk the triangle and hq the corner, their number returned, -1 where hk is too
# short; the hull of the corners in a triangle of its cells that are no fill, on the side of Q.
# C the corners of a cell, ext their largest coordinate, axis and width half of its sides, total the
# summed area table of the cells that are no fill
def _hullChainsLoop(A, Q, B, C, ext, axis, width, fill, total, hk, hq):
  n1, n2 = fill.shape
  T, nr, reach = np.empty((3, 2)), np.empty((3, 2)), np.empty(3)
  lo, hi = np.empty(len(axis)), np.empty(len(axis))
  m = 0
  for t in range(len(A)):
    sg = np.sign((B[t, 0] - A[t, 0]) * (Q[t, 1] - A[t, 1]) - (B[t, 1] - A[t, 1]) * (Q[t, 0] - A[t, 0]))
    if sg == 0:
      continue
    T[0], T[1], T[2] = A[t], Q[t], B[t]
    i0, i1 = int(np.ceil(T[:, 0].min() - ext)), int(np.floor(T[:, 0].max() + ext))
    j0, j1 = int(np.ceil(T[:, 1].min() - ext)), int(np.floor(T[:, 1].max() + ext))
    if (i0 >= 0 and j0 >= 0 and i1 < n1 and j1 < n2
        and total[i1 + 1, j1 + 1] - total[i0, j1 + 1] - total[i1 + 1, j0] + total[i0, j0] <= 0):
      continue
    # the outward normals of the triangle and how far a cell reaches along them and along its own
    for a in range(3):
      dx, dy = T[(a + 1) % 3, 0] - T[a, 0], T[(a + 1) % 3, 1] - T[a, 1]
      d = max(np.sqrt(dx * dx + dy * dy), 2.2250738585072014e-308)
      nr[a, 0], nr[a, 1] = -sg * dy / d, sg * dx / d
      reach[a] = -np.inf
      for k in range(len(C)):
        reach[a] = max(reach[a], nr[a, 0] * C[k, 0] + nr[a, 1] * C[k, 1])
      reach[a] *= 1 - 2e-7
    for a in range(len(axis)):
      lo[a], hi[a] = np.inf, -np.inf
      for k in range(3):
        x = T[k, 0] * axis[a, 0] + T[k, 1] * axis[a, 1]
        lo[a], hi[a] = min(lo[a], x), max(hi[a], x)
    # the cells that overlap the triangle by more than a touch, by the separating axes of the two
    cells = np.empty(((i1 - i0 + 1) * (j1 - j0 + 1), 2))
    nc = 0
    for j in range(j0, j1 + 1):
      for i in range(i0, i1 + 1):
        ok = not (0 <= i < n1 and 0 <= j < n2 and fill[i, j])
        for a in range(3):
          ok = ok and (i - T[a, 0]) * nr[a, 0] + (j - T[a, 1]) * nr[a, 1] < reach[a]
        for a in range(len(axis)):
          x, h = i * axis[a, 0] + j * axis[a, 1], (1 - 2e-7) * width[a]
          ok = ok and x + h > lo[a] and x - h < hi[a]
        if ok:
          cells[nc, 0], cells[nc, 1] = i, j
          nc += 1
    # their corners in the triangle, or just outside where the lattice is distorted
    pt = np.empty((nc * len(C), 2))
    n = 0
    for k in range(len(C)):
      for i in range(nc):
        x, y = cells[i, 0] + C[k, 0], cells[i, 1] + C[k, 1]
        ok = True
        for a in range(3):
          ok = ok and (x - T[a, 0]) * nr[a, 0] + (y - T[a, 1]) * nr[a, 1] < 0.05
        if ok:
          pt[n, 0], pt[n, 1] = x, y
          n += 1
    # quickhull from A to B: an edge with a corner above it is split at the farthest one, the part
    # towards A first; the second part begins with that corner
    edge, span, rest = np.empty((n + 2, 4)), np.empty((n + 2, 3), np.int64), np.empty((n, 2))
    edge[0, 0], edge[0, 1], edge[0, 2], edge[0, 3] = A[t, 0], A[t, 1], B[t, 0], B[t, 1]
    span[0, 0], span[0, 1], span[0, 2] = 0, n, 0
    top = 1
    while top > 0:
      top -= 1
      ax, ay, bx, by = edge[top, 0], edge[top, 1], edge[top, 2], edge[top, 3]
      p0, p1 = span[top, 0], span[top, 1]
      if span[top, 2]:
        if m == len(hk):
          return -1
        hk[m], hq[m, 0], hq[m, 1] = t, ax, ay
        m += 1
      hMax, far = 0.0, -1
      e = p0
      for i in range(p0, p1):
        h = _above(pt[i, 0], pt[i, 1], ax, ay, bx, by, sg)
        if h > 0:
          pt[e, 0], pt[e, 1] = pt[i, 0], pt[i, 1]
          if h > hMax:
            hMax, far = h, e
          e += 1
      if far < 0:
        continue
      cx, cy = pt[far, 0], pt[far, 1]
      q, r = p0, 0
      for i in range(p0, e):
        if _above(pt[i, 0], pt[i, 1], cx, cy, bx, by, sg) > 0:
          rest[r, 0], rest[r, 1] = pt[i, 0], pt[i, 1]
          r += 1
        else:
          pt[q, 0], pt[q, 1] = pt[i, 0], pt[i, 1]
          q += 1
      for i in range(r):
        pt[q + i, 0], pt[q + i, 1] = rest[i, 0], rest[i, 1]
      edge[top, 0], edge[top, 1], edge[top, 2], edge[top, 3] = cx, cy, bx, by
      span[top, 0], span[top, 1], span[top, 2] = q, q + r, 1
      edge[top + 1, 0], edge[top + 1, 1], edge[top + 1, 2], edge[top + 1, 3] = ax, ay, cx, cy
      span[top + 1, 0], span[top + 1, 1], span[top + 1, 2] = p0, q, 0
      top += 2
  return m


# how far the point x, y lies above the edge from a to b, on the side sg, less a tolerance
def _above(x, y, ax, ay, bx, by, sg):
  dx, dy = bx - ax, by - ay
  return sg * (dx * (y - ay) - dy * (x - ax)) - 1e-9 * np.sqrt(dx * dx + dy * dy)


# every grid pair of a direction loses the mean of its parallel pairs on the adjacent grid lines two
# pixels back and forth, weighted by W, shrunk by how strongly they correlate with it; T and W carry
# a last row for none, t is changed in place. removeSlope's NumPy loop in criteria/gbcvariational.py is
# the fallback
def _removeSlopeLoop(T, W, reg, nb, ps, i, k, t):
  n1, K2 = nb.shape
  K = K2 // 2
  side = np.empty((n1, 3))
  val = np.empty((n1, 3))
  sideMass = np.empty(n1)
  mass = np.empty(n1)
  for kk in range(K):
    side[:] = 0
    sideMass[:] = 0
    cv, vr = 0.0, 0.0
    # the parallel pairs one line across, and how far they correlate with the pair
    for ll in range(K2):
      if ll == kk or ll == kk + K:
        continue
      for x in range(n1):
        e0, adj = ps[x, kk], ps[nb[x, ll], kk]
        w = W[adj] * reg[ps[x, ll]]
        if w == 0:
          continue
        uv, uu, vv = 0.0, 0.0, 0.0
        for c in range(3):
          side[x, c] += w * T[adj, c]
          uv += T[e0, c] * T[adj, c]
          uu += T[e0, c] * T[e0, c]
          vv += T[adj, c] * T[adj, c]
        sideMass[x] += w
        cv += W[e0] * w * uv
        vr += W[e0] * w * (uu + vv) / 2
    if cv <= 0:
      continue
    # their mean two pixels back and forth, the pair itself left out
    for x in range(n1):
      e0 = ps[x, kk]
      mass[x] = W[e0] + sideMass[x]
      for c in range(3):
        val[x, c] = W[e0] * T[e0, c] + side[x, c]
    for p in range(t.shape[0]):
      if k[p] != kk or not reg[p]:
        continue
      x = i[p]
      b1, f1 = nb[x, kk + K], nb[x, kk]
      b2, f2 = nb[b1, kk + K], nb[f1, kk]
      den = max(1.0, sideMass[x] + mass[b1] + mass[b2] + mass[f1] + mass[f2] + vr / cv - 1)
      for c in range(3):
        t[p, c] -= (side[x, c] + val[b1, c] + val[b2, c] + val[f1, c] + val[f2, c]) / den


# the edge preserving smoothing of the jumps t of the pairs (i, j): every pixel's offset m moves
# towards its neighbours within c noise levels, for every c of cs in turn; edgePreserving's NumPy
# loop in criteria/gbcvariational.py is the fallback
def _edgePreservingLoop(t, i, j, sigma, cs, m):
  N = m.shape[0]
  num = np.empty((N, 3))
  den = np.empty(N)
  dm = np.empty(3)
  for c in cs:
    num[:] = 0
    den[:] = 1
    s2 = 2 * (c * sigma) ** 2
    for p in range(t.shape[0]):
      a, b = i[p], j[p]
      for x in range(3):
        dm[x] = t[p, x] + m[b, x] - m[a, x]
      w = np.exp(-(dm[0] * dm[0] + dm[1] * dm[1] + dm[2] * dm[2]) / s2)
      for x in range(3):
        num[a, x] += w * dm[x]
        num[b, x] -= w * dm[x]
      den[a] += w
      den[b] += w
    for a in range(N):
      for x in range(3):
        m[a, x] += num[a, x] / den[a]


# the least radius R of the triangles with the corners V, in the raster cells rc, that cover each cell
# not on, xy the positions of the cells; on the left of every edge up to tol is inside, counterclockwise
def _coverCellsLoop(V, rc, R, on, xy, tol, rMin):
  for t in range(len(R)):
    i0, i1 = max(min(rc[t, 0, 0], rc[t, 1, 0], rc[t, 2, 0]) - 1, 0), min(max(rc[t, 0, 0], rc[t, 1, 0], rc[t, 2, 0]) + 1, on.shape[0] - 1)
    j0, j1 = max(min(rc[t, 0, 1], rc[t, 1, 1], rc[t, 2, 1]) - 1, 0), min(max(rc[t, 0, 1], rc[t, 1, 1], rc[t, 2, 1]) + 1, on.shape[1] - 1)
    turn = 1.0 if (V[t, 1, 0] - V[t, 0, 0]) * (V[t, 2, 1] - V[t, 0, 1]) > (V[t, 1, 1] - V[t, 0, 1]) * (V[t, 2, 0] - V[t, 0, 0]) else -1.0
    for i in range(i0, i1 + 1):
      for j in range(j0, j1 + 1):
        if on[i, j] or R[t] >= rMin[i, j]:
          continue
        inside = True
        for e in range(3):
          x, y = V[t, e, 0], V[t, e, 1]
          dx, dy = V[t, (e + 1) % 3, 0] - x, V[t, (e + 1) % 3, 1] - y
          if turn * (dx * (xy[i, j, 1] - y) - dy * (xy[i, j, 0] - x)) < -tol * max(np.hypot(dx, dy), tol):
            inside = False
            break
        if inside:
          rMin[i, j] = R[t]


# what rel of every free face has above the mean of the faces opposite to it in its two cells c1 and c2,
# the farthest ones without a common vertex, mid the middles of the faces; of the faces equally far, to
# 1e-9 of a pixel, the first of those a cell is the first cell of. ptr holds a zero per cell and one more
def _ridgeLoop(c1, c2, isFree, F, mid, dxy, rel, ptr, out):
  # the faces of every cell, those it is the first cell of before the others
  nF = len(F)
  for f in range(nF):
    for c in (c1[f], c2[f]):
      if c >= 0:
        ptr[c + 1] += 1
  for c in range(1, len(ptr)):
    ptr[c] += ptr[c - 1]
  at, faces = ptr[:-1].copy(), np.empty(ptr[-1], dtype=np.int64)
  for side in (c1, c2):
    for f in range(nF):
      if side[f] >= 0:
        faces[at[side[f]]] = f
        at[side[f]] += 1
  for k in prange(nF):
    if not isFree[k]:
      continue
    total, n = 0.0, 0
    for c in (c1[k], c2[k]):
      far, best = 0.0, -1
      for q in range(ptr[c], ptr[c + 1]):
        f = faces[q]
        if F[f, 0] == F[k, 0] or F[f, 0] == F[k, 1] or F[f, 1] == F[k, 0] or F[f, 1] == F[k, 1]:
          continue
        d = np.rint(np.sqrt((mid[f, 0] - mid[k, 0]) ** 2 + (mid[f, 1] - mid[k, 1]) ** 2) / dxy * 1e9)
        if d > far:
          far, best = d, f
      if best >= 0:
        total, n = total + rel[best], n + 1
    out[k] = max(rel[k] - (total / n if n else 0.0), 0.0)


_GRAIN_LOOPS = {"ridge": (_ridgeLoop, True), "coverCells": (_coverCellsLoop, False),
                "angleCriterion": (_angleCriterionLoop, True), "toReference": (_toReferenceLoop, True),
                "lastPixel": (_lastPixelLoop, False), "sumByGrain": (_sumByGrainLoop, False), "relabel": (_relabelLoop, False),
                "fmcSeeds": (_fmcSeedsLoop, False), "loopSums": (_loopSumsLoop, False), "projectionLength": (_projectionLengthLoop, True),
                "insideOutlines": (_insideOutlinesLoop, True), "innerPaths": (_innerPathsLoop, False),
                "hullChains": (_hullChainsLoop, False), "removeSlope": (_removeSlopeLoop, False), "edgePreserving": (_edgePreservingLoop, False)}


def grainKernel(name, backend=None):
  """the compiled numba loop of the segmentation and the grain table named (angleCriterion,
  sumByGrain, relabel, ...), compiled on first call; None where the backend, else the preference
  'kernels', is not numba or numba is missing"""
  return _pixelLoop(*_GRAIN_LOOPS[name], backend)


# ------------------------------------------------------------------ the grid of a scan

# the lattice index of every position of a scan written row by row, counts[r] positions in row r
# with x running fastest, counted from the least one, and the largest distance of a position from
# its site under the basis (a00, a01; 0, a11) from the first one; a hexagonal row r starts r // 2
# steps back along a1. Returns the distance and the least index, the first position's negated
def _rowOrderLoop(x, y, counts, hexagonal, sx, sy, a00, a01, a11, ij):
  x0, y0 = x[0], y[0]
  k = 0
  resid = 0.0
  i0, j0 = 0, 0
  for r in range(counts.shape[0]):
    for c in range(counts[r]):
      i = c - r // 2 if hexagonal else c
      j = r
      if sx < 0:
        i = -i - (j if hexagonal else 0)
      if sy < 0:
        j = -j
      ij[k, 0] = i
      ij[k, 1] = j
      dx = abs(x[k] - (x0 + a00 * i + a01 * j))
      dy = abs(y[k] - (y0 + a11 * j))
      if dx > resid:
        resid = dx
      if dy > resid:
        resid = dy
      if i < i0:
        i0 = i
      if j < j0:
        j0 = j
      k += 1
  for k in range(ij.shape[0]):
    ij[k, 0] -= i0
    ij[k, 1] -= j0
  return resid, i0, j0


# the column and the row of every lattice index under the scan's inverse basis (b00, b01; b10,
# b11) and row shift s, rows counted from the least; returns the least row, the least column and
# the largest column and row
def _scanCellsLoop(ij, b00, b01, b10, b11, s, cells):
  n = ij.shape[0]
  r0 = 1 << 62
  for k in range(n):
    r = b10 * ij[k, 0] + b11 * ij[k, 1]
    if r < r0:
      r0 = r
  c0, c1, r1 = 1 << 62, -(1 << 62), -(1 << 62)
  for k in range(n):
    m = b00 * ij[k, 0] + b01 * ij[k, 1]
    r = b10 * ij[k, 0] + b11 * ij[k, 1]
    c = m + np.int64(np.floor((r - r0) * s + 0.25))
    cells[k, 0] = c
    cells[k, 1] = r
    if c < c0:
      c0 = c
    if c > c1:
      c1 = c
    if r > r1:
      r1 = r
  return r0, c0, c1, r1


# the lattice index of every cell of a (rows, columns) array from the row r0 and the column c0 on,
# under the scan's basis (b00, b01; b10, b11) and row shift s; returns the least index
def _scanSitesLoop(nr, nc, r0, c0, b00, b01, b10, b11, s, ij):
  i0, j0 = 1 << 62, 1 << 62
  k = 0
  for a in range(nr):
    r = r0 + a
    shift = np.int64(np.floor(a * s + 0.25))
    for b in range(nc):
      m = c0 + b - shift
      i = b00 * m + b01 * r
      j = b10 * m + b11 * r
      ij[k, 0] = i
      ij[k, 1] = j
      if i < i0:
        i0 = i
      if j < j0:
        j0 = j
      k += 1
  return i0, j0


# ------------------------------------------------------------------ the expansion of the clustering

# rows a:b of the Markov clustering step A A, every entry raised to the power p and dropped at
# or below cut: the products summed in a dense accumulator in the order of the rows of A, the
# columns of a row written in the reverse order they were first touched, which is the order
# and the sums of scipy's product; the buffers grow by doubling
def _mclExpandLoop(ptr, idx, val, a, b, p, cut):
  n = ptr.shape[0] - 1
  acc = np.zeros(n)
  seen = np.full(n, -1, dtype=np.int64)
  cols = np.empty(n, dtype=np.int64)
  rowNnz = np.zeros(b - a, dtype=np.int64)
  cap = max(16, 4 * (ptr[b] - ptr[a]))
  outIdx = np.empty(cap, dtype=np.int32)
  outVal = np.empty(cap)
  m = 0
  for i in range(a, b):
    length = 0
    for jj in range(ptr[i], ptr[i + 1]):
      j, v = idx[jj], val[jj]
      for kk in range(ptr[j], ptr[j + 1]):
        k = idx[kk]
        if seen[k] != i:
          seen[k] = i
          cols[length] = k
          length += 1
          acc[k] = 0.0
        acc[k] += v * val[kk]
    if m + length > cap:
      cap = max(2 * cap, m + length)
      grownIdx, grownVal = np.empty(cap, dtype=np.int32), np.empty(cap)
      grownIdx[:m], grownVal[:m] = outIdx[:m], outVal[:m]
      outIdx, outVal = grownIdx, grownVal
    start = m
    for t in range(length - 1, -1, -1):
      k = cols[t]
      w = acc[k] ** p
      if w > cut and w != 0.0:
        outIdx[m] = k
        outVal[m] = w
        m += 1
    rowNnz[i - a] = m - start
  return rowNnz, outIdx[:m], outVal[:m]


def mclExpandNumba(A, p, cut):
  """the expansion and inflation of a Markov clustering step, A A with every entry raised to the
  power p and those at or below cut dropped, as a CSR matrix over the threads of the preference;
  None without the compiled loops"""
  from scipy import sparse

  from ..geometry.kernels import ROW_COST, _overRows
  loop = _compiledLoop(_mclExpandLoop, nogil=True)
  if loop is None:
    return None
  A = A.tocsr()
  n = A.shape[0]
  ptr = np.ascontiguousarray(A.indptr, dtype=np.int64)
  idx = np.ascontiguousarray(A.indices, dtype=np.int64)
  val = np.ascontiguousarray(A.data, dtype=np.float64)
  parts = {}

  # the rows a to b expanded on one thread
  def expandRows(a, b):
    parts[a] = loop(ptr, idx, val, a, b, float(p), float(cut))

  _overRows(n, n * ROW_COST + A.nnz * ROW_COST, expandRows)
  parts = [parts[a] for a in sorted(parts)]
  rowNnz = np.concatenate([q[0] for q in parts])
  indptr = np.concatenate([[0], np.cumsum(rowNnz)])
  return sparse.csr_matrix((np.concatenate([q[2] for q in parts]), np.concatenate([q[1] for q in parts]), indptr), shape=A.shape)


# ------------------------------------------------------------------ the misfit of the energy model

# the largest |<c, x>| of every row r between the candidates c of the child rows[r] in the fundamental
# region and the copies x of the members of its host hosts[r]: per member, or the largest of all with
# nearest
def _fitLoop(candFR, rows, K, hosts, nearest, out):
  for r in prange(rows.shape[0]):
    i, h = rows[r], hosts[r]
    best = 0.0
    for m in range(K.shape[1]):
      bm = 0.0
      for c in range(K.shape[2]):
        k0, k1, k2, k3 = K[h, m, c, 0], K[h, m, c, 1], K[h, m, c, 2], K[h, m, c, 3]
        for v in range(candFR.shape[1]):
          d = abs(candFR[i, v, 0] * k0 + candFR[i, v, 1] * k1 + candFR[i, v, 2] * k2 + candFR[i, v, 3] * k3)
          if d > bm:
            bm = d
      if nearest:
        if bm > best:
          best = bm
      else:
        out[r, m] = bm
    if nearest:
      out[r, 0] = best


# the same of every child against every host, out (rows, members, hosts)
def _fitAllLoop(candFR, rows, K, out):
  for r in prange(rows.shape[0]):
    i = rows[r]
    for h in range(K.shape[0]):
      for m in range(K.shape[1]):
        bm = 0.0
        for c in range(K.shape[2]):
          k0, k1, k2, k3 = K[h, m, c, 0], K[h, m, c, 1], K[h, m, c, 2], K[h, m, c, 3]
          for v in range(candFR.shape[1]):
            d = abs(candFR[i, v, 0] * k0 + candFR[i, v, 1] * k1 + candFR[i, v, 2] * k2 + candFR[i, v, 3] * k3)
            if d > bm:
              bm = d
        out[r, m, h] = bm


# the first c of every row of d in a stable sort by -d into order: the largest first, of equal ones
# the first, NaN after all others
def _largestLoop(d, c, order):
  for r in range(d.shape[0]):
    taken = np.zeros(d.shape[1], np.bool_)
    for k in range(c):
      best = -1
      for s in range(d.shape[1]):
        if not taken[s] and d[r, s] == d[r, s] and (best < 0 or d[r, s] > d[r, best]):
          best = s
      if best < 0:
        best = 0
        while taken[best]:
          best += 1
      taken[best] = True
      order[r, k] = best


def largest(d, c, backend=None):
  """the indices of the c largest entries along the last axis of d, the first c of
  np.argsort(-d, kind="stable")"""
  loop = _compiledLoop(_largestLoop, backend=backend)
  if loop is None:
    return np.argsort(-d, axis=-1, kind="stable")[..., :c]
  order = np.empty((int(np.prod(d.shape[:-1])), c), dtype=np.int64)
  loop(np.ascontiguousarray(d, dtype=np.float64).reshape(-1, d.shape[-1]), c, order)
  return order.reshape(d.shape[:-1] + (c,))


def fitNumba(candFR, rows, K, hosts=None, nearest=False, backend=None):
  """the largest |dot| of the candidates of the children rows with the copies K of the members of
  their hosts, (rows, members) or (rows, 1) with nearest, or of every host without hosts,
  (rows, members, hosts); None without the compiled loops"""
  if not _useNumba(backend):
    return None
  candFR = np.ascontiguousarray(candFR, dtype=np.float64)
  rows = np.ascontiguousarray(rows, dtype=np.int64)
  K = np.ascontiguousarray(K, dtype=np.float64)
  # a call of little work on one thread, which the start of the threads would outweigh
  work = len(rows) * K.shape[1] * K.shape[2] * candFR.shape[1] * (K.shape[0] if hosts is None else 1)
  pick = lambda f: (lambda k: k if work > 2e5 else k.single)(_compiledLoop(f, parallel=True, backend=backend))
  if hosts is None:
    out = np.empty((len(rows), K.shape[1], K.shape[0]))
    pick(_fitAllLoop)(candFR, rows, K, out)
    return out
  out = np.empty((len(rows), 1 if nearest else K.shape[1]))
  pick(_fitLoop)(candFR, rows, K, np.ascontiguousarray(hosts, dtype=np.int64), bool(nearest), out)
  return out


# per row r the position j in (v, c) of the largest |candFR[rows[r], v] . x[r, c]| with the products
# summed (p0 + p2) + (p1 + p3), the first of equal ones, the first NaN where there is one
def _voteLoop(candFR, rows, x, out):
  nc = x.shape[1]
  for r in prange(rows.shape[0]):
    i = rows[r]
    best, at = -1.0, 0
    for k in range(candFR.shape[1] * nc):
      v, c = k // nc, k % nc
      d = abs((candFR[i, v, 0] * x[r, c, 0] + candFR[i, v, 2] * x[r, c, 2])
              + (candFR[i, v, 1] * x[r, c, 1] + candFR[i, v, 3] * x[r, c, 3]))
      if d != d:
        at = k
        break
      if d > best:
        best, at = d, k
    out[r] = at


_EINSUM_ORDER = {}


# whether np.einsum sums the products of 4-vectors as (p0 + p2) + (p1 + p3) for pages nv x c
def _einsumOrder(nv, c):
  if (nv, c) not in _EINSUM_ORDER:
    rng = np.random.default_rng(nv + 1000 * c)
    A, B = rng.standard_normal((64, nv, 1, 4)), rng.standard_normal((64, 1, c, 4))
    P = A * B
    _EINSUM_ORDER[nv, c] = np.array_equal(np.einsum("rvq,rcq->rvc", A[:, :, 0], B[:, 0]),
                                          (P[..., 0] + P[..., 2]) + (P[..., 1] + P[..., 3]))
  return _EINSUM_ORDER[nv, c]


def largestDot(candFR, rows, x, backend=None):
  """the position of the largest entry of every row of
  np.abs(np.einsum("rvq,rcq->rvc", candFR[rows], x)).reshape(len(rows), -1), as np.argmax"""
  if not _useNumba(backend) or not _einsumOrder(candFR.shape[1], x.shape[1]):
    return np.argmax(np.abs(np.einsum("rvq,rcq->rvc", candFR[rows], x)).reshape(len(rows), -1), axis=1)
  out = np.empty(len(rows), dtype=np.int64)
  loop = _compiledLoop(_voteLoop, parallel=True, backend=backend)
  (loop if len(rows) * candFR.shape[1] * x.shape[1] > 2e5 else loop.single)(
    np.ascontiguousarray(candFR, dtype=np.float64), np.ascontiguousarray(rows, dtype=np.int64),
    np.ascontiguousarray(x, dtype=np.float64), out)
  return out


# the greedy colouring of the floods q in the order big, flood q the children S[bnd[q]:bnd[q + 1]]: the
# first colour none of them has claimed; a flood claims its children and their neighbours
def _floodColourLoop(S, bnd, big, nbr, ptr, n, col):
  # the colours a child or a neighbour of it claims as bits of 64-bit words, the first free one taken
  W = 1
  claim = np.zeros((n, W), np.uint64)
  used = np.zeros(W, np.uint64)
  one, full = np.uint64(1), ~np.uint64(0)
  for q in big:
    used[:] = 0
    for k in range(bnd[q], bnd[q + 1]):
      for w in range(W):
        used[w] |= claim[S[k], w]
    c = 0
    while c < 64 * W:
      w = c >> 6
      if used[w] == full:
        c = (w + 1) << 6
      elif (used[w] >> np.uint64(c & 63)) & one:
        c += 1
      else:
        break
    if c >= 64 * W:
      grown = np.zeros((n, 2 * W), np.uint64)
      grown[:, :W] = claim
      claim, W = grown, 2 * W
      used = np.zeros(W, np.uint64)
    col[q] = c
    w, bit = c >> 6, one << np.uint64(c & 63)
    for k in range(bnd[q], bnd[q + 1]):
      claim[S[k], w] |= bit
      for t in range(ptr[S[k]], ptr[S[k] + 1]):
        claim[nbr[t], w] |= bit


def floodColours(S, bnd, big, nbr, ptr, n, backend=None):
  """the colour of every flood such that floods of one colour neither overlap nor touch, greedily in
  the order big; compiled where numba runs, the same loop in Python otherwise"""
  col = np.zeros(len(bnd) - 1, dtype=np.int64)
  loop = _compiledLoop(_floodColourLoop, backend=backend) or _floodColourLoop
  loop(*(np.ascontiguousarray(v, dtype=np.int64) for v in (S, bnd, big, nbr, ptr)), int(n), col)
  return col


# ------------------------------------------------------------------ the minimum cut

# the sink side of the minimum cut of a graph of n nodes, unary q (a positive q an edge from the
# source of capacity q, a negative one to the sink of capacity -q) and edges ii -> jj of capacity
# w, with both the same back: the nodes not reachable from the source in the residual graph of a
# maximum flow, by search trees with timestamps and distances (Boykov, Kolmogorov 2004). The
# adjacency is first, head, sister, rcap; tr the residual terminal capacity; parent the arc to the parent, -1 a terminal,
# -2 an orphan, -3 free; st holds the queue of active nodes (0, 1), the ring of orphans (2-5) and
# the clock (6)
def _setActive(i, nextActive, st):
  if nextActive[i] >= 0:
    return
  nextActive[i] = i
  if st[1] >= 0:
    nextActive[st[1]] = i
  else:
    st[0] = i
  st[1] = i


def _popActive(nextActive, parent, st):
  while st[0] >= 0:
    i = st[0]
    st[0] = -1 if nextActive[i] == i else nextActive[i]
    if st[0] < 0:
      st[1] = -1
    nextActive[i] = -1
    if parent[i] != -3:
      return i
  return -1


def _pushOrphan(i, parent, orphans, st):
  parent[i] = -2
  orphans[st[4]] = i
  st[4] = (st[4] + 1) % st[5]
  st[2] += 1


# the bottleneck of the path through the arc meet, pushed from the source tree into the sink tree
def _augment(meet, head, sister, rcap, tr, parent, orphans, st):
  f = rcap[meet]
  x = head[sister[meet]]
  while parent[x] != -1:
    f = min(f, rcap[sister[parent[x]]])
    x = head[parent[x]]
  f = min(f, tr[x])
  x = head[meet]
  while parent[x] != -1:
    f = min(f, rcap[parent[x]])
    x = head[parent[x]]
  f = min(f, -tr[x])
  rcap[meet] -= f
  rcap[sister[meet]] += f
  x = head[sister[meet]]
  while parent[x] != -1:
    a = parent[x]
    rcap[sister[a]] -= f
    rcap[a] += f
    if rcap[sister[a]] == 0:
      _pushOrphan(x, parent, orphans, st)
    x = head[a]
  tr[x] -= f
  if tr[x] == 0:
    _pushOrphan(x, parent, orphans, st)
  x = head[meet]
  while parent[x] != -1:
    a = parent[x]
    rcap[a] -= f
    rcap[sister[a]] += f
    if rcap[a] == 0:
      _pushOrphan(x, parent, orphans, st)
    x = head[a]
  tr[x] += f
  if tr[x] == 0:
    _pushOrphan(x, parent, orphans, st)


# a new parent of i in its tree whose path to the terminal holds no orphan, the nearest; none, and
# i leaves its tree, its children become orphans and its neighbours active
def _adopt(i, first, head, sister, rcap, parent, nextActive, ts, dist, sink, orphans, st):
  s = sink[i]
  best, dBest, big = -3, 2147483647, 2147483647
  for a in range(first[i], first[i + 1]):
    j = head[a]
    if parent[j] == -3 or sink[j] != s or (rcap[a] if s else rcap[sister[a]]) <= 0:
      continue
    x, d = j, 0
    while True:
      if ts[x] == st[6]:
        d += dist[x]
        break
      if parent[x] == -1:
        ts[x] = st[6]
        dist[x] = 1
        d += 1
        break
      if parent[x] < 0:
        d = big
        break
      x = head[parent[x]]
      d += 1
    if d == big:
      continue
    if d < dBest:
      best, dBest = a, d
    x = j
    while ts[x] != st[6]:
      ts[x] = st[6]
      dist[x] = d
      d -= 1
      x = head[parent[x]]
  if best != -3:
    parent[i] = best
    ts[i] = st[6]
    dist[i] = dBest + 1
    return
  for a in range(first[i], first[i + 1]):
    j = head[a]
    if parent[j] == -3 or sink[j] != s:
      continue
    if (rcap[a] if s else rcap[sister[a]]) > 0:
      _setActive(j, nextActive, st)
    if parent[j] >= 0 and head[parent[j]] == i:
      _pushOrphan(j, parent, orphans, st)
  parent[i] = -3


def _minCut(n, m, q, ii, jj, w, both, first, deg, head, sister, rcap, tr, parent, nextActive, ts, dist, sink, orphans, st,
            move):
  for i in range(n + 1):
    first[i] = 0
  for i in range(n):
    deg[i] = 0
  for e in range(m):
    if w[e] > 0 and ii[e] != jj[e]:
      first[ii[e] + 1] += 1
      first[jj[e] + 1] += 1
  for i in range(n):
    first[i + 1] += first[i]
  for e in range(m):
    u, v = ii[e], jj[e]
    if not w[e] > 0 or u == v:
      continue
    a = first[u] + deg[u]
    deg[u] += 1
    b = first[v] + deg[v]
    deg[v] += 1
    head[a], rcap[a], sister[a] = v, w[e], b
    head[b], rcap[b], sister[b] = u, w[e] if both else 0.0, a
  st[0], st[1], st[2], st[3], st[4], st[5], st[6] = -1, -1, 0, 0, 0, n + 1, 0
  for i in range(n):
    tr[i] = q[i]
    nextActive[i], parent[i], sink[i], ts[i], dist[i] = -1, -3, 0, 0, 0
    if q[i] != 0:
      parent[i] = -1
      sink[i] = 1 if q[i] < 0 else 0
      dist[i] = 1
      _setActive(i, nextActive, st)
  # grow the trees from the active nodes, augment where they meet, adopt the orphans
  i = -1
  while True:
    meet = -1
    if i < 0 or parent[i] == -3:
      i = _popActive(nextActive, parent, st)
      if i < 0:
        break
    for a in range(first[i], first[i + 1]):
      j = head[a]
      c = rcap[sister[a]] if sink[i] else rcap[a]
      if c <= 0:
        continue
      if parent[j] == -3:
        sink[j] = sink[i]
        parent[j] = sister[a]
        ts[j] = ts[i]
        dist[j] = dist[i] + 1
        _setActive(j, nextActive, st)
      elif sink[j] != sink[i]:
        meet = sister[a] if sink[i] else a
        break
      elif ts[j] <= ts[i] and dist[j] > dist[i]:
        parent[j] = sister[a]
        ts[j] = ts[i]
        dist[j] = dist[i] + 1
    if meet < 0:
      i = -1
      continue
    st[6] += 1
    _augment(meet, head, sister, rcap, tr, parent, orphans, st)
    while st[2] > 0:
      o = orphans[st[3]]
      st[3] = (st[3] + 1) % st[5]
      st[2] -= 1
      _adopt(o, first, head, sister, rcap, parent, nextActive, ts, dist, sink, orphans, st)
  for i in range(n):
    move[i] = parent[i] == -3 or sink[i] == 1


# the work arrays of a cut of at most n nodes and m edges
def _cutBuffers(n, m):
  i32 = np.int32
  return (np.empty(n + 1, i32), np.empty(max(n, 1), i32), np.empty(2 * m + 1, i32), np.empty(2 * m + 1, i32),
          np.empty(2 * m + 1), np.empty(max(n, 1)), np.empty(max(n, 1), i32), np.empty(max(n, 1), i32),
          np.empty(max(n, 1), i32), np.empty(max(n, 1), i32), np.empty(max(n, 1), np.int8), np.empty(n + 1, i32),
          np.empty(7, np.int64))


def _minCutLoop(q, ii, jj, w, both, move):
  n, m = q.shape[0], ii.shape[0]
  first, deg, head, sister, rcap, tr, parent, nextActive, ts, dist, sink, orphans, st = _cutBuffers(n, m)
  _minCut(n, m, q, ii, jj, w, both, first, deg, head, sister, rcap, tr, parent, nextActive, ts, dist, sink, orphans, st, move)


_CUT_HELPERS = ("_setActive", "_popActive", "_pushOrphan", "_augment", "_adopt", "_minCut", "_cutBuffers")


def minCut(q, i, j, w, backend=None, both=False):
  """the sink side of the minimum cut with the unary switching costs q and the directed edges
  i -> j of capacity w, with both the same from j to i: the nodes not reachable from the source in
  the residual graph of a maximum flow, which every maximum flow leaves the same; compiled where
  numba runs, the same loop in Python otherwise"""
  q = np.ascontiguousarray(q, dtype=np.float64).reshape(-1)
  i = np.ascontiguousarray(i, dtype=np.int32).reshape(-1)
  j = np.ascontiguousarray(j, dtype=np.int32).reshape(-1)
  w = np.ascontiguousarray(w, dtype=np.float64).reshape(-1)
  move = np.empty(len(q), dtype=np.bool_)
  if _useNumba(backend):
    _bindHelpers(_CUT_HELPERS)
    _compiledLoop(_minCutLoop, backend=backend)(q, i, j, w, bool(both), move)
  else:
    _minCutLoop(q, i, j, w, bool(both), move)
  return move


# the cuts of the networks todo, dealt out to nT threads: the nodes of network r are order[node[r]:node[r + 1]],
# its edges eOrder[edge[r]:edge[r + 1]]
def _minCutsLoop(q, ii, jj, w, both, order, node, eOrder, edge, todo, nT, move):
  loc = np.empty(len(q), np.int32)
  for t in prange(nT):
    n, m = 0, 0
    for x in range(t, len(todo), nT):
      n, m = max(n, node[todo[x] + 1] - node[todo[x]]), max(m, edge[todo[x] + 1] - edge[todo[x]])
    first, deg, head, sister, rcap, tr, parent, nextActive, ts, dist, sink, orphans, st = _cutBuffers(n, m)
    qr, wr, moves, a, b = np.empty(n), np.empty(m), np.empty(n, np.bool_), np.empty(m, np.int32), np.empty(m, np.int32)
    for x in range(t, len(todo), nT):
      n0, e0 = node[todo[x]], edge[todo[x]]
      n, m = node[todo[x] + 1] - n0, edge[todo[x] + 1] - e0
      for k in range(n):
        loc[order[n0 + k]] = k
        qr[k] = q[order[n0 + k]]
      for k in range(m):
        e = eOrder[e0 + k]
        a[k], b[k], wr[k] = loc[ii[e]], loc[jj[e]], w[e]
      _minCut(n, m, qr, a, b, wr, both, first, deg, head, sister, rcap, tr, parent, nextActive, ts, dist, sink, orphans, st, moves)
      for k in range(n):
        move[order[n0 + k]] = moves[k]


def minCuts(q, i, j, w, part, backend=None, both=False):
  """minCut of a network whose nodes with the same number part have no edge to the others, each of
  those networks on its own, side by side"""
  q, w = np.ascontiguousarray(q, dtype=np.float64), np.ascontiguousarray(w, dtype=np.float64)
  i, j = np.ascontiguousarray(i, dtype=np.int32), np.ascontiguousarray(j, dtype=np.int32)
  n = int(part.max()) + 1
  (order, node), (eOrder, edge) = groupOrder(part, n, backend), groupOrder(part[i], n, backend)
  # the largest first, a node without an edge is on the source side where the source pulls it
  todo = np.flatnonzero(np.diff(edge))
  todo = todo[np.argsort(-np.diff(edge)[todo], kind="stable")]
  move = q <= 0
  args = (q, i, j, w, bool(both), order, node, eOrder, edge, todo, np.int64(threads()), move)
  if _useNumba(backend):
    _bindHelpers(_CUT_HELPERS)
    _compiledLoop(_minCutsLoop, parallel=True, backend=backend)(*args)
  else:
    _minCutsLoop(*args)
  return move


# the floods of one colour after another, rows cb[c]:cb[c + 1] of colour c with the child S, the
# proposal p and the cost sw0 of the child under it: every proposal of the colour takes the children of
# its flood on the sink side of one cut, kept where E1 falls; z and u change in place. The sums run in
# the order of the rows and edges, as bincount takes them
def _expandFloodLoop(cb, S, p, sw0, nbr, ptr, eid, P0, P1, w, z, u, R, loc):
  for c in range(cb.shape[0] - 1):
    r0, m = cb[c], cb[c + 1] - cb[c]
    if m == 0:
      continue
    pl = np.empty(m, np.int64)
    ne = 0
    for k in range(m):
      loc[S[r0 + k]] = k
      pl[k] = 0 if k == 0 else pl[k - 1] + (p[r0 + k] != p[r0 + k - 1])
      ne += ptr[S[r0 + k] + 1] - ptr[S[r0 + k]]
    npc = pl[m - 1] + 1
    # every edge at the floods once: to a child outside, or from the lower end
    li, lj, we, A = np.empty(ne, np.int64), np.empty(ne, np.int64), np.empty(ne), np.empty(ne)
    ne = 0
    for k in range(m):
      s = S[r0 + k]
      for t in range(ptr[s], ptr[s + 1]):
        if loc[nbr[t]] < 0 or s < nbr[t]:
          e = eid[t]
          li[ne], lj[ne], we[ne] = loc[P0[e]], loc[P1[e]], w[e]
          A[ne] = w[e] if z[P0[e]] != z[P1[e]] else 0.0
          ne += 1
    for k in range(m):
      loc[S[r0 + k]] = -1
    oi, oj = np.zeros(m), np.zeros(m)
    for e in range(ne):
      if li[e] >= 0 and lj[e] < 0:
        oi[li[e]] += we[e] - A[e]
    for e in range(ne):
      if lj[e] >= 0 and li[e] < 0:
        oj[lj[e]] += we[e] - A[e]
    delta, gu, gb = np.empty(m), np.zeros(npc), np.zeros(npc)
    for k in range(m):
      delta[k] = sw0[r0 + k] - u[S[r0 + k]] + oi[k] + oj[k]
      gu[pl[k]] += max(-delta[k], 0.0)
    nb = 0
    for e in range(ne):
      if li[e] >= 0 and lj[e] >= 0:
        gb[pl[li[e]]] += A[e]
        nb += 1
    # the most a proposal can save is its unary gain and the old cuts within its flood
    if not (gu + gb > 1e-6).any():
      continue
    ii, jj, cap, wb, Ab = np.empty(nb, np.int32), np.empty(nb, np.int32), np.empty(nb), np.empty(nb), np.empty(nb)
    qi, qj = np.zeros(m), np.zeros(m)
    nb = 0
    for e in range(ne):
      if li[e] >= 0 and lj[e] >= 0:
        ii[nb], jj[nb], cap[nb], wb[nb], Ab[nb] = li[e], lj[e], 2 * we[e] - A[e], we[e], A[e]
        qi[li[e]] += we[e] - A[e]
        qj[lj[e]] += we[e]
        nb += 1
    q = delta + qi - qj
    first, deg, head, sister, rcap, tr, parent, nextActive, ts, dist, sink, orphans, st = _cutBuffers(m, nb)
    move = np.empty(m, np.bool_)
    _minCut(m, nb, q, ii, jj, cap, False, first, deg, head, sister, rcap, tr, parent, nextActive, ts, dist, sink, orphans,
            st, move)
    # an interior edge is cut when exactly one end moves
    du, db = np.zeros(npc), np.zeros(npc)
    for k in range(m):
      if move[k]:
        du[pl[k]] += delta[k]
    for e in range(nb):
      x, y = move[ii[e]], move[jj[e]]
      db[pl[ii[e]]] += (wb[e] if x != y else 0.0) - (Ab[e] if x or y else 0.0)
    for k in range(m):
      if move[k] and du[pl[k]] + db[pl[k]] < -1e-6:
        z[S[r0 + k]], u[S[r0 + k]] = R + p[r0 + k], sw0[r0 + k]


def expandFloods(cb, S, p, sw0, nbr, ptr, eid, P, w, z, u, R, backend=None):
  """the expansion of floods coloured such that the floods of one colour neither overlap nor touch,
  colour after colour, rows cb[c]:cb[c + 1] of colour c, sorted by proposal within it: the regions
  z and costs u after it, the proposal p of a row its region R + p; compiled where numba runs, the
  same loop in Python otherwise"""
  i64 = lambda v: np.ascontiguousarray(v, dtype=np.int64)
  z, u = i64(z).copy(), np.array(u, dtype=np.float64)
  args = (i64(cb), i64(S), i64(p), np.ascontiguousarray(sw0, dtype=np.float64), i64(nbr), i64(ptr), i64(eid),
          i64(P[:, 0]), i64(P[:, 1]), np.ascontiguousarray(w, dtype=np.float64), z, u, np.int64(R),
          np.full(len(z), -1, dtype=np.int64))
  if _useNumba(backend):
    _bindHelpers(_CUT_HELPERS)
    _compiledLoop(_expandFloodLoop, backend=backend)(*args)
  else:
    _expandFloodLoop(*args)
  return z, u


# one expansion move to the member al on the families fam of the pixel step, dealt out to nT threads:
# the graph of a family from the prices W[edgeType, code[li, lj]] of its edges, its cut, its energy
# after the move (Enew) and whether it falls (better); moved marks the pixels that take al in the
# families that fall. The sums run in the order of the edges and pixels, as accumarray takes them
def _expansionMoveLoop(al, fam, nT, L, unary, u, pixPtr, pix, ePtr, ei, ej, et, W, code, Ecur, Enew, better, moved, loc):
  for t in prange(nT):
    nMax, mMax = 0, 0
    for i in range(t, len(fam), nT):
      nMax, mMax = max(nMax, pixPtr[fam[i] + 1] - pixPtr[fam[i]]), max(mMax, ePtr[fam[i] + 1] - ePtr[fam[i]])
    first, deg, head, sister, rcap, tr, parent, nextActive, ts, dist, sink, orphans, st = _cutBuffers(nMax, mMax)
    q, acc, w = np.empty(nMax), np.empty(nMax), np.empty(mMax)
    ii, jj = np.empty(mMax, np.int32), np.empty(mMax, np.int32)
    move = np.empty(nMax, np.bool_)
    for i in range(t, len(fam), nT):
      f = fam[i]
      p0, e0 = pixPtr[f], ePtr[f]
      n, m = pixPtr[f + 1] - p0, ePtr[f + 1] - e0
      # the position of every pixel within its family, the families' pixels apart
      for k in range(n):
        loc[pix[p0 + k]] = k
        q[k], acc[k] = 0.0, 0.0
      for e in range(m):
        a, b, tp = ei[e0 + e], ej[e0 + e], et[e0 + e]
        A = W[tp, code[L[a], L[b]]]
        B = W[tp, code[L[a], al]]
        C = W[tp, code[al, L[b]]]
        x = B + C - A
        ii[e], jj[e] = loc[a], loc[b]
        q[ii[e]] += C - A
        acc[jj[e]] += C
        w[e] = x if x > 0 else 0.0
      for k in range(n):
        p = pix[p0 + k]
        q[k] = u[p, al] - unary[p] + q[k] - acc[k]
      _minCut(n, m, q, ii, jj, w, False, first, deg, head, sister, rcap, tr, parent, nextActive, ts, dist, sink, orphans, st, move)
      Eu, Eb = 0.0, 0.0
      for k in range(n):
        p = pix[p0 + k]
        Eu += u[p, al if move[k] else L[p]]
      for e in range(m):
        a, b, tp = ei[e0 + e], ej[e0 + e], et[e0 + e]
        Eb += W[tp, code[al if move[ii[e]] else L[a], al if move[jj[e]] else L[b]]]
      Enew[f] = Eu + Eb
      better[f] = Enew[f] < Ecur[f] - 1e-9
      if better[f]:
        for k in range(n):
          if move[k]:
            moved[pix[p0 + k]] = True


def _groupOrderLoop(key, first, order):
  for k in key:
    first[k + 1] += 1
  for k in range(1, len(first)):
    first[k] += first[k - 1]
  at = first[:-1].copy()
  for i in range(len(key)):
    order[at[key[i]]] = i
    at[key[i]] += 1


def groupOrder(key, n, backend=None):
  """the positions of the integers key, 0 to n - 1, by value and among equal ones in their order, and
  where each value starts among them, n + 1 numbers"""
  key = np.ascontiguousarray(key, dtype=np.int64)
  loop = _compiledLoop(_groupOrderLoop, backend=backend)
  if loop is None:
    return np.argsort(key, kind="stable"), np.concatenate([[0], np.cumsum(np.bincount(key, minlength=n))])
  first, order = np.zeros(n + 1, dtype=np.int64), np.empty(len(key), dtype=np.int64)
  loop(key, first, order)
  return order, first


# the mean of D (y, x, member) over the cells of the same child c at the steps off, (dx, dy), that
# carry a value; NaN without one
def _smoothInChildLoop(D, c, off, out):
  sy, sx, nm = D.shape
  for y in prange(sy):
    for x in range(sx):
      cnt = 0
      out[y, x] = 0
      for k in range(len(off)):
        i, j = y + off[k, 1], x + off[k, 0]
        if c[y, x] > 0 and 0 <= i < sy and 0 <= j < sx and c[i, j] == c[y, x] and not np.isnan(D[i, j, 0]):
          cnt += 1
          for m in range(nm):
            out[y, x, m] += D[i, j, m]
      for m in range(nm):
        out[y, x, m] = out[y, x, m] / cnt if cnt > 0 else np.nan


# the edges of the pixel graph, the pixels idg[x, y] a step (dx, dy) of offset apart whose nodes
# c1, c2 are a pair[k] with c2 = other[k], first[c1] <= k < first[c1 + 1], by family rp and within
# one step by step. Without fill the numbers of edges per family are added to at[1:] and the pairs in
# use marked in typeOf[step, pair]; with it at is where each family starts and typeOf the edge types
def _pixelEdgesLoop(idg, cp, rp, offset, first, other, pair, typeOf, at, ei, ej, et, fill):
  nx, ny = idg.shape
  for q in range(len(offset)):
    dx, dy = offset[q, 0], offset[q, 1]
    for x in range(nx - dx):
      for y in range(max(0, -dy), min(ny, ny - dy)):
        i, j = idg[x, y], idg[x + dx, y + dy]
        if i < 0 or j < 0:
          continue
        k, end = first[cp[i]], first[cp[i] + 1]
        while k < end and other[k] != cp[j]:
          k += 1
        if k == end:
          continue
        r = rp[i]
        if fill:
          e = at[r]
          ei[e], ej[e], et[e] = i, j, typeOf[q, pair[k]]
          at[r] = e + 1
        else:
          typeOf[q, pair[k]] = 1
          at[r + 1] += 1


# the price of the edges of every family with the labels L
def _familyEnergyLoop(L, ePtr, ei, ej, et, W, code, out):
  for f in prange(len(out)):
    E = 0.0
    for e in range(ePtr[f], ePtr[f + 1]):
      E += W[et[e], code[L[ei[e]], L[ej[e]]]]
    out[f] = E


_ENERGY_LOOPS = {"smoothInChild": (_smoothInChildLoop, True), "pixelEdges": (_pixelEdgesLoop, False),
                 "familyEnergy": (_familyEnergyLoop, True)}


def energyKernel(name, backend=None):
  """the loop of the pixel step named (smoothInChild, pixelEdges, familyEnergy), compiled where the
  backend, else the preference 'kernels', is numba, and the same loop in Python otherwise"""
  f, parallel = _ENERGY_LOOPS[name]
  return _compiledLoop(f, parallel=parallel, backend=backend) or f


def expansionMove(al, fam, L, unary, u, families, ei, ej, edgeType, W, code, Ecur, backend=None):
  """one expansion move of the pixel step to the member al (zero based) on the families fam: the
  pixels that take al, the families whose energy falls and the energy of every family after the
  move, 0 outside fam; families where the pixels of each start among the pixels pix by family, pix,
  and where its edges start; the price of an edge W[edgeType, code[li, lj]]"""
  nR = len(fam)
  # dealt out to the threads by size, the largest first
  todo = np.flatnonzero(fam)
  todo = todo[np.argsort(-np.diff(families[0])[todo], kind="stable")]
  args = (np.int64(al), todo, np.int64(threads()), np.ascontiguousarray(L, dtype=np.int64),
          np.ascontiguousarray(unary, dtype=np.float64), np.ascontiguousarray(u, dtype=np.float64), *families,
          np.ascontiguousarray(ei, dtype=np.int32), np.ascontiguousarray(ej, dtype=np.int32),
          np.ascontiguousarray(edgeType, dtype=np.int32), np.ascontiguousarray(W, dtype=np.float64),
          np.ascontiguousarray(code, dtype=np.int64), np.ascontiguousarray(Ecur, dtype=np.float64))
  Enew, better, moved = np.zeros(nR), np.zeros(nR, dtype=np.bool_), np.zeros(len(L), dtype=np.bool_)
  loc = np.empty(len(L), dtype=np.int32)
  if _useNumba(backend):
    _bindHelpers(_CUT_HELPERS)
    _compiledLoop(_expansionMoveLoop, parallel=True, backend=backend)(*args, Enew, better, moved, loc)
  else:
    _expansionMoveLoop(*args, Enew, better, moved, loc)
  return np.flatnonzero(moved), better, Enew


_GRID_LOOPS = {"rowOrder": _rowOrderLoop, "scanCells": _scanCellsLoop, "scanSites": _scanSitesLoop}


def gridKernel(name, backend=None):
  """the compiled numba loop of the grid of a scan named (rowOrder, scanCells, scanSites), compiled
  on first call; None where the backend, else the preference 'kernels', is not numba or numba is
  missing"""
  return _compiledLoop(_GRID_LOOPS[name], backend=backend)



# the entries of a table of unit quaternions within the chord of a cell of every row of M: the table
# lies with both signs in a grid of nc^4 cells over [-1, 1]^4, tab sorted by cell, id its rows before
# the sorting, start the first of every cell. With raw empty the entries with a dot above low are
# counted per row into count, else they are written from first[r] on, sorted by id
def _closeEntriesLoop(M, tab, id, start, nc, low, first, count, raw):
  fill = len(raw) > 0
  for r in prange(M.shape[0]):
    q0, q1, q2, q3 = M[r, 0], M[r, 1], M[r, 2], M[r, 3]
    c0, c1, c2, c3 = int((q0 + 1) * nc / 2), int((q1 + 1) * nc / 2), int((q2 + 1) * nc / 2), int((q3 + 1) * nc / 2)
    lo, hi = min(max(c3 - 1, 0), nc - 1), min(c3 + 1, nc - 1)
    k = first[r]
    for i0 in range(max(c0 - 1, 0), min(c0 + 2, nc)):
      for i1 in range(max(c1 - 1, 0), min(c1 + 2, nc)):
        for i2 in range(max(c2 - 1, 0), min(c2 + 2, nc)):
          row = ((i0 * nc + i1) * nc + i2) * nc
          for j in range(start[row + lo], start[row + hi + 1]):
            if q0 * tab[j, 0] + q1 * tab[j, 1] + q2 * tab[j, 2] + q3 * tab[j, 3] > low:
              if fill:
                raw[k] = id[j]
              k += 1
    count[r] = k - first[r]
    if fill:
      raw[first[r]:k].sort()


# the image of the vector v under the quaternion w
def _turnVector(w0, w1, w2, w3, v):
  c0, c1, c2 = w2 * v[2] - w3 * v[1], w3 * v[0] - w1 * v[2], w1 * v[1] - w2 * v[0]
  return (v[0] + 2 * (w0 * c0 + w2 * c2 - w3 * c1), v[1] + 2 * (w0 * c1 + w3 * c0 - w1 * c2),
          v[2] + 2 * (w0 * c2 + w1 * c1 - w2 * c0))


# the agreement of the entries raw = (m, u, v, s) of the pairs r: X = |<Q_u T_m, Q_v s>| turned into
# length exp(-w^2 / sigma^2), 0 where it is not above cut, where another s of the same m, u, v gives
# more or as much before it, and for a twin m > 0 where the boundary leaves the trace of the plane of
# normal ax[m] by more than traceTol or the plane is inclined by less than the sine flat to the section
def _agreementLoop(Q, ia, ib, nu, nw, G, T, ax, first, raw, length, direction, cut, sigma, twinWeight, traceTol, flat, row, col, val):
  nv, ns = Q.shape[1], G.shape[0]
  for r in prange(len(ia)):
    at, most = -1, 0.0
    for k in range(first[r], first[r + 1]):
      s, v = raw[k] % ns, raw[k] // ns % nw
      u, m = raw[k] // (ns * nw) % nu, raw[k] // (ns * nw * nu)
      row[k], col[k], val[k] = ia[r] * nv + u, ib[r] * nv + v, 0
      p0, p1, p2, p3 = Q[ia[r], u, 0], Q[ia[r], u, 1], Q[ia[r], u, 2], Q[ia[r], u, 3]
      t0, t1, t2, t3 = T[m, 0], T[m, 1], T[m, 2], T[m, 3]
      b0, b1, b2, b3 = Q[ib[r], v, 0], Q[ib[r], v, 1], Q[ib[r], v, 2], Q[ib[r], v, 3]
      g0, g1, g2, g3 = G[s, 0], G[s, 1], G[s, 2], G[s, 3]
      q0, q1 = b0 * g0 - b1 * g1 - b2 * g2 - b3 * g3, b0 * g1 + b1 * g0 + b2 * g3 - b3 * g2
      q2, q3 = b0 * g2 - b1 * g3 + b2 * g0 + b3 * g1, b0 * g3 + b1 * g2 - b2 * g1 + b3 * g0
      X = abs((p0 * t0 - p1 * t1 - p2 * t2 - p3 * t3) * q0 + (p0 * t1 + p1 * t0 + p2 * t3 - p3 * t2) * q1 +
              (p0 * t2 - p1 * t3 + p2 * t0 + p3 * t1) * q2 + (p0 * t3 + p1 * t2 - p2 * t1 + p3 * t0) * q3)
      if not X > cut:
        continue
      if at >= 0 and raw[at] // ns == raw[k] // ns:
        if X <= most:
          continue
        val[at] = 0
      at, most, w = k, X, 1.0
      if m > 0:
        w = twinWeight
        x1, y1, z1 = _turnVector(p0, p1, p2, p3, ax[m])
        x2, y2, z2 = _turnVector(q0, q1, q2, q3, ax[m])
        sg = np.sign(x1 * x2 + y1 * y2 + z1 * z2)
        x, y = (x1 + sg * x2) / 2, (y1 + sg * y2) / 2
        off = abs((np.arctan2(x, -y) - direction[r] + np.pi / 2) % np.pi - np.pi / 2)
        if not (off <= traceTol and np.hypot(x, y) >= flat):
          continue
      val[k] = w * length[r] * np.exp(-(2 * np.arccos(min(X, 1.0)) / sigma) ** 2)


def agreementEntries(Q, W1, W2, ia, ib, G, T, ax, length, direction, cut, sigma, twinWeight, traceTol, flat, backend=None):
  """the rows, the columns and the values of the agreement of the candidates of the nodes ia and ib,
  candidate u of node i in row i nv + u, for the twins T, the identity first, of the plane normals ax;
  None where the compiled loops do not run. The candidates of ia are the first times W1, those of ib
  the first times W2, so that the entries within reach of a pair are the neighbours of inv(Q_b0) Q_a0
  in the table of the products W2 s inv(T) inv(W1)"""
  near = _compiledLoop(_closeEntriesLoop, parallel=True, backend=backend)
  if near is None:
    return None
  from ..geometry.kernels import qconj, qmul
  _bindHelpers(("_turnVector",))
  tab = qmul(qmul(W2[:, None], G), qmul(qconj(T)[:, None], qconj(W1))[:, :, None, None]).reshape(-1, 4)
  # a cell is at least as wide as the chord of the cut
  low = cut - 1e-9
  nc = int(np.clip(2 / np.sqrt(max(2 - 2 * low, 1e-12)), 1, 24))
  tab, id = np.concatenate([tab, -tab]), np.tile(np.arange(len(tab)), 2)
  cell = np.clip(((tab + 1) * nc / 2).astype(np.int64), 0, nc - 1) @ (nc ** np.arange(3, -1, -1))
  o = np.argsort(cell, kind="stable")
  tab, id, start = tab[o], id[o], np.searchsorted(cell[o], np.arange(nc ** 4 + 1))
  M = qmul(qconj(Q[ib, 0]), Q[ia, 0])
  count, first = np.empty(len(ia), dtype=np.int64), np.zeros(len(ia) + 1, dtype=np.int64)
  near(M, tab, id, start, nc, low, first, count, np.empty(0, dtype=np.int64))
  first[1:] = np.cumsum(count)
  raw = np.empty(first[-1], dtype=np.int64)
  if len(raw):
    near(M, tab, id, start, nc, low, first, count, raw)
  row, col, val = np.empty(len(raw), dtype=np.int64), np.empty(len(raw), dtype=np.int64), np.empty(len(raw))
  _compiledLoop(_agreementLoop, parallel=True, backend=backend)(
    Q, ia, ib, len(W1), len(W2), G, T, ax, first, raw, length, direction, cut, sigma, twinWeight, traceTol, flat, row, col, val)
  on = val > 0
  return row[on], col[on], val[on]


__all__ = []
