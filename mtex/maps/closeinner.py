# the closing of the inner boundaries that stop inside a grain (MATLAB's private closeInnerBoundary)
#
#   seg = closeInnerBoundary(c, seg, ebsd)                 the share 0.4
#   seg = closeInnerBoundary(c, seg, ebsd, 0.8, minPixel=16)
#
# An inner boundary that ends inside a grain is continued from its open end along the free faces,
# the faces within a grain that are no boundary, by the cheapest path to another boundary. A face
# is the cheaper the shorter it is, the more its misorientation exceeds that of the faces opposite
# to it in its two cells and the closer it keeps to the direction of the boundary. The parts of a
# grain the closed faces separate become grains when the boundary between them reaches the share:
# an inner boundary counts in full, a closed face by its excess misorientation relative to the
# smallest one of an inner boundary. A part below minPixel joins a neighbour first, and the end
# that cut it off is continued to the boundary after the next.
from __future__ import annotations

import numpy as np

from .criteria import _misorientationAngle
from .kernels import _closeSearchLoop, grainKernel
from .segment import components, relabel, segmentation

MAX_GAP = 12      # the largest cost of a path, in straight faces without misorientation
MIN_LOOP = 20     # a path returns to its own boundary only this many faces away
C_MIN = 0.2       # the least cost of a face, relative to one without misorientation
N_DIR = 6         # the boundary faces that give the direction of an end


def closeInnerBoundary(c, seg, ebsd, share=0.4, minPixel=1, backend=None):
  """the segmentation with the inner boundaries that stop inside a grain closed: every open end
  continued along the cheapest path of free faces to another boundary, and the parts this cuts
  apart separate grains where the inner boundary between them reaches share of its length, a
  closed face counting by its excess misorientation; parts below minPixel join a neighbour.
  MATLAB's calcGrains(..., 'closeInnerBoundary', share)"""
  V, F = np.asarray(c.V, dtype=float), np.asarray(c.F, dtype=np.int64)
  nV, nF, n = len(V), len(F), ebsd.size
  px = c.site2pixel[c.cells].astype(np.int64)
  # the pixels of a face, the first present one first, and their grains
  px = np.where((px[:, :1] < 0), px[:, ::-1], px)
  gid = np.asarray(seg.grainId)
  g = np.where(px >= 0, gid[np.maximum(px, 0)], 0)
  phase = ebsd.phaseId.reshape(-1)
  indexed = ebsd.isIndexed.reshape(-1)
  inGrain = (px[:, 1] >= 0) & (g[:, 0] == g[:, 1]) & (g[:, 0] > 0) & indexed[np.maximum(px[:, 0], 0)]
  isWall = inGrain & seg.isInner
  isFree = inGrain & ~isWall
  isBnd = isWall | seg.isOuter

  rel = _excess(V, F, px, inGrain, isWall, isFree, isBnd, phase, ebsd, n, backend)
  length = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)
  scale = np.median(length[inGrain])
  cost = _grid(length / scale, 2.0 ** 20) * np.maximum((1 - rel) ** 2, C_MIN)

  if not (np.bincount(F[isBnd].reshape(-1), minlength=nV) == 1).any():
    return seg
  isClosed, part = _closings(V, F, isBnd, isFree, cost, px, n, _positionOrder(c, n, scale), scale, minPixel, backend)[:2]
  rp = _join(part, px, isWall, isClosed, rel, length / scale, share, minPixel)

  # the new grains: the parts of the indexed grains, every other grain as it is
  split = indexed & (gid > 0)
  key = np.unique(gid.astype(np.int64) * (rp.max() + 1) + np.where(split, rp, 0), return_inverse=True)[1].reshape(-1)
  grainId, nGrains = relabel(key, gid > 0, backend)
  g = np.where(px >= 0, grainId[np.maximum(px, 0)], 0)
  apart = (px[:, 1] >= 0) & (g[:, 0] != g[:, 1])
  return segmentation(grainId, nGrains, seg.connect, seg.isInner & ~apart, seg.isOuter | ((isWall | isClosed) & apart))


# the faces that close the open ends of the boundary isBnd along the free faces, round by round:
# an end whose closing cuts off a part below minPixel takes the closing for its own boundary and
# searches again. The vertices are numbered by position, in units of scale, the median face.
# Returns the closed faces, the parts of the pixels they and the boundary leave,
# and every round's ends with the cost of their path, inf where none was found
def _closings(V, F, isBnd, isFree, cost, px, n, order, scale, minPixel=1, backend=None):
  # the vertices numbered by position, so that paths of equal cost are decided by geometry
  nV = len(V)
  q = np.round(V / scale * 1e6)
  vo = np.lexsort((q[:, 1], q[:, 0]))
  inv = np.empty(nV, dtype=np.int64)
  inv[vo] = np.arange(nV)
  V, F = V[vo], inv[F]
  deg = np.bincount(F[isBnd].reshape(-1), minlength=nV)
  ends = np.flatnonzero(deg == 1)

  # the free faces at every vertex, both ways, with their direction
  k = np.flatnonzero(isFree)
  src, dst, fid = np.concatenate([F[k, 0], F[k, 1]]), np.concatenate([F[k, 1], F[k, 0]]), np.concatenate([k, k])
  o = np.argsort(src, kind="stable")
  src, dst, fid = src[o], dst[o], fid[o]
  fptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=nV))])
  fdir = V[dst] - V[src]
  fdir = _grid(fdir / np.linalg.norm(fdir, axis=1)[:, None], 2.0 ** 20)

  # the direction in which every end leaves its boundary, back to the next junction at most
  own = F[isBnd]
  nbSum = np.bincount(own[:, 0], own[:, 1] + 1, nV) + np.bincount(own[:, 1], own[:, 0] + 1, nV)
  cur, last = ends.copy(), np.full(len(ends), -1)
  for _ in range(N_DIR):
    nxt = np.rint(nbSum[cur]).astype(np.int64) - (last + 1) - 1
    go = (deg[cur] <= 2) & (nxt >= 0)
    last[go], cur[go] = cur[go], nxt[go]
  endDir = V[ends] - V[cur]
  endDir = _grid(endDir / np.maximum(np.linalg.norm(endDir, axis=1), np.finfo(float).eps)[:, None], 2.0 ** 20)

  isClosed = np.zeros(len(F), dtype=bool)
  search = _searcher(nV, deg, fptr, dst, fid, fdir, cost, backend)
  rounds = []
  part = _parts(n, px[k, 0], px[k, 1], order, backend)
  while len(ends):
    pf, pe, d = search(ends, endDir, own)
    rounds.append((vo[ends], d))
    new = ~isClosed[pf]
    pf, pe = pf[new], pe[new]
    isClosed[pf] = True
    k = isFree & ~isClosed
    part = _parts(n, px[k, 0], px[k, 1], order, backend)
    small = (np.bincount(part)[part[px[pf]]] < minPixel).any(axis=1)
    own = np.vstack([own, F[pf[small]]])
    keep = np.unique(pe[small])
    ends, endDir = ends[keep], endDir[keep]
  return isClosed, part, rounds


# the misorientation angle of the pairs (i, j) of rotations of the frame fr
def _pairAngle(fr, rot, i, j, backend=None):
  loop = grainKernel("pairAngle", backend)
  if loop is None:
    return _misorientationAngle(fr, rot[i], rot[j])
  G = np.ascontiguousarray(fr.sym.properGroup().rotations().data.reshape(-1, 4), dtype=rot.dtype)
  out = np.empty(len(i))
  loop(np.ascontiguousarray(rot), np.ascontiguousarray(i), np.ascontiguousarray(j), G, len(G), out)
  return out


# x on the grid of step 1 / s, so that what differs below it, the rounding of the angles and the
# positions, decides no tie
def _grid(x, s):
  return np.floor(x * s + 0.5) / s


# the excess misorientation of every face: within a grain its misorientation relative to the least
# one of an inner boundary of the phase, at most 1, a boundary 1; a free face counts what it has
# above the mean of the faces opposite to it in its two cells, the farthest ones without a common
# vertex
def _excess(V, F, px, inGrain, isWall, isFree, isBnd, phase, ebsd, n, backend=None):
  rel = np.zeros(len(F))
  rot = ebsd.rotations.data.reshape(-1, 4)
  for p in np.unique(phase[px[inGrain, 0]]):
    k = np.flatnonzero(inGrain & (phase[np.maximum(px[:, 0], 0)] == p))
    if not isWall[k].any():
      continue
    om = _pairAngle(ebsd.CSList[p], rot, px[k, 0], px[k, 1], backend)
    rel[k] = om / max(om[isWall[k]].min(), np.finfo(float).eps)
  rel = np.minimum(rel, 1)
  rel[isBnd] = 1

  # the faces of every cell, ordered by cell
  k = np.flatnonzero(isFree)
  fc = np.concatenate([np.arange(len(F)), np.arange(len(F))])
  cc = np.concatenate([px[:, 0], px[:, 1]])
  sel = cc >= 0
  o = np.argsort(cc[sel], kind="stable")
  fc, cc = fc[sel][o], cc[sel][o]
  cptr = np.concatenate([[0], np.cumsum(np.bincount(cc, minlength=n))])

  mid = (V[F[:, 0]] + V[F[:, 1]]) / 2
  tol = 1e-9 * (np.median(np.linalg.norm(V[F[k, 0]] - V[F[k, 1]], axis=1)) if len(k) else 1.0)
  loop = grainKernel("opposite", backend)
  if loop is not None:
    opp = np.zeros(len(k))
    loop(k, px, F, mid, cptr, fc, rel, tol, opp)
  else:
    opp = _oppositeNumpy(k, px, F, mid, cptr, fc, rel, tol)
  rel[k] = np.maximum(rel[k] - opp, 0)
  return _grid(rel, 2.0 ** 14)


# the mean excess of the faces opposite to the free faces k in their two cells, the farthest
# faces of a cell without a common vertex, all of them where some lie equally far, as the two
# halves of a side; the compiled loop's oracle
def _oppositeNumpy(k, px, F, mid, cptr, cfaces, rel, tol):
  cnt = np.diff(cptr)
  CF = np.full((len(cnt), max(cnt.max(), 1)), -1)
  cell = np.repeat(np.arange(len(cnt)), cnt)
  CF[cell, np.arange(len(cfaces)) - cptr[cell]] = cfaces
  opp = np.full((len(k), 2), np.nan)
  for j in range(2):
    cand = CF[px[k, j]]
    cf = F[np.maximum(cand, 0)]
    d = np.linalg.norm(mid[np.maximum(cand, 0)] - mid[k][:, None, :], axis=2)
    shares = (cf == F[k, 0][:, None, None]).any(axis=2) | (cf == F[k, 1][:, None, None]).any(axis=2)
    d[(cand < 0) | shares] = -1
    top = (d >= d.max(axis=1, keepdims=True) - tol) & (d > 0)
    m = top.sum(axis=1)
    far = m > 0
    opp[far, j] = (np.where(top, rel[np.maximum(cand, 0)], 0).sum(axis=1) / np.maximum(m, 1))[far]
  cnt = (~np.isnan(opp)).sum(axis=1)
  return np.where(cnt > 0, np.nansum(opp, axis=1) / np.maximum(cnt, 1), 0)


# the pixels ordered by their position, x first, in units of scale, by which the parts are
# numbered, so that their ties are decided by geometry, as by MATLAB's column major storage
def _positionOrder(c, n, scale):
  q = np.full((n, 2), np.inf)
  s = np.flatnonzero(c.site2pixel >= 0)
  q[c.site2pixel[s]] = np.round(c.sites.pos[s] / scale * 1e6)
  return np.lexsort((q[:, 1], q[:, 0]))


# the parts of the pixels joined by the edges (a, b), numbered from 1 in the order their first
# pixel takes in order
def _parts(n, a, b, order, backend=None):
  label = np.empty(n, dtype=np.int64)
  label[order] = relabel(components(n, a, b, backend)[order], np.ones(n, dtype=bool), backend)[0]
  return label


# the search of the ends: the faces of every end's path with the end, and the cost of every end's
# path, for the ends with their direction and the faces of the boundary each regards as its own
def _searcher(nV, deg, fptr, fdst, ffid, fdir, cost, backend=None):
  loop = grainKernel("closeSearch", backend) or _closeSearchLoop
  inR, mark, stamp = np.full(nV, -1, dtype=np.int64), np.full(nV, -1, dtype=np.int64), np.zeros(nV, dtype=np.int64)
  depth, seen, prev, via, cP, cV, front, nxt, cw = (np.zeros(nV, dtype=np.int64) for _ in range(9))
  dist, cD = np.zeros(nV), np.zeros(nV)
  deg = np.ascontiguousarray(deg, dtype=np.int64)

  def search(ends, endDir, own):
    a, b = np.concatenate([own[:, 0], own[:, 1]]), np.concatenate([own[:, 1], own[:, 0]])
    o = np.argsort(a, kind="stable")
    aptr = np.concatenate([[0], np.cumsum(np.bincount(a, minlength=nV))])
    size = 64 * len(ends)
    while True:
      outF, outE, outD = np.zeros(size, dtype=np.int64), np.zeros(size, dtype=np.int64), np.full(len(ends), np.inf)
      inR[:], mark[:], stamp[:] = -1, -1, 0
      m = loop(ends, np.ascontiguousarray(endDir), deg, aptr, b[o], fptr, fdst, ffid, fdir, cost, float(MAX_GAP), MIN_LOOP,
               inR, depth, seen, mark, dist, prev, via, stamp, cD, cP, cV, front, nxt, cw, outF, outE, outD)
      if m >= 0:
        return outF[:m], outE[:m], outD
      size *= 4

  return search


# the parts joined: those below minPixel with a neighbour first, then across a boundary whose
# share of inner boundary is below share, the boundary of the smallest share first; parts that
# choose each other, and those that chose one of them, join at a time; length in units of the
# median face. Returns the root part of every pixel
def _join(part, px, isWall, isClosed, rel, length, share, minPixel):
  nL = part.max() + 1
  k = np.flatnonzero(isWall | isClosed)
  weight = length * np.maximum(isWall, rel)
  root = np.arange(nL)
  while True:
    ab = np.sort(root[part[px[k]]], axis=1)
    keep = ab[:, 0] != ab[:, 1]
    k, ab = k[keep], ab[keep]
    if len(k) == 0:
      break
    uk, iu = np.unique(ab[:, 0] * nL + ab[:, 1], return_inverse=True)
    u, iu = np.column_stack([uk // nL, uk % nL]), iu.reshape(-1)
    L = np.bincount(iu, length[k])
    f = np.bincount(iu, weight[k]) / L
    sel = np.bincount(root[part], minlength=nL) < minPixel
    cand = sel[u].any(axis=1)
    if not cand.any():
      cand = f < share
      sel[:] = True
    # equal to the sixth digit is a tie, decided by the parts' positions
    o = np.lexsort((-np.round(L * 1e6), np.round(f * 1e6)))
    o = o[cand[o]]
    if len(o) == 0:
      break
    # the best boundary of every part
    reg, oth = u[o].reshape(-1), u[o][:, ::-1].reshape(-1)
    oth, reg = oth[sel[reg]], reg[sel[reg]]
    reg, first = np.unique(reg, return_index=True)
    order = np.argsort(first)
    reg, first = reg[order], first[order]
    best = np.zeros(nL, dtype=np.int64)
    best[reg] = oth[first]
    mutual = np.zeros(nL, dtype=bool)
    mutual[reg] = best[best[reg]] == reg
    join = reg[mutual[reg] | mutual[best[reg]] | (best[best[reg]] == 0)]
    tgt = best[join]
    m = mutual[join]
    tgt[m] = np.minimum(join[m], tgt[m])
    o = ~m & mutual[tgt]
    tgt[o] = np.minimum(tgt[o], best[tgt[o]])
    step = np.arange(nL)
    step[join] = tgt
    root = step[root]
  return root[part]


__all__ = []
