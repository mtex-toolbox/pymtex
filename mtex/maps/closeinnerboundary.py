# the inner boundaries that stop inside a grain, closed (MATLAB EBSD/private/closeInnerBoundary)
#
#   seg = closeInnerBoundary(c, seg, ebsd)                 the parts of the grains it separates
#   seg = closeInnerBoundary(c, seg, ebsd, 0.8, minPixel=10)
#   grains = calcGrains(ebsd, angle=1.5 * degree, closeInnerBoundary=True)
#
# An inner boundary that ends inside a grain is continued along the faces of the decomposition by
# the cheapest path to another boundary. A face is the cheaper the shorter it is, the more its
# misorientation exceeds that of the faces opposite to it in its two cells, relative to the
# smallest misorientation of an inner boundary of the phase, and the closer it keeps to the
# direction in which the boundary arrives. A path that cuts off a part below minPixel is taken as
# the end's own boundary, and the end searches again for the boundary after the next. Then the
# parts below minPixel join a neighbouring part, and two parts stay apart where their common
# boundary reaches the share: an inner boundary counts in full, a closing face by its excess.
from __future__ import annotations

import numpy as np

from .criteria import _misorientationAngle
from .kernels import _innerPathsLoop, grainKernel
from .segment import components, matlabRank, relabel, segmentation

MAX_GAP = 12      # the largest cost of a path, in straight faces without misorientation
MIN_LOOP = 20     # a path returns to its own boundary only this many faces away
C_MIN = 0.2       # the least cost of a face, relative to one without misorientation
N_DIR = 6         # the boundary faces that give the direction of an end


def closeInnerBoundary(c, seg, ebsd, share=0.4, minPixel=1, backend=None):
  """the segmentation with the inner boundaries that stop inside a grain continued to the next
  boundary, and the parts of the grains they separate as grains of their own where their common
  boundary is at least the share inner boundary; MATLAB's calcGrains(..., 'closeInnerBoundary')

    seg = closeInnerBoundary(c, seg, ebsd)             # the share 0.4
    seg = closeInnerBoundary(c, seg, ebsd, 0.8, 10)    # cautious, no grain below 10 pixels

  Input
    c - cellComplex, the decomposition the segmentation is of
    seg - segmentation, from segment
    ebsd - EBSD, the map
    share - the least share of the boundary between two parts, an inner boundary counting in
        full and a closing face by the excess of its misorientation over the faces beside it
    minPixel - a part below it joins a neighbouring part
  Output
    seg - segmentation with the new grains and boundaries
  See also
    calcGrains, segment"""
  nV = len(c.V)
  gid = seg.grainId
  p = c.site2pixel[c.cells]
  # the pixel of every face's first cell, the second -1 at the outer boundary
  c1 = np.where(p[:, 0] >= 0, p[:, 0], p[:, 1])
  c2 = np.where(p[:, 0] >= 0, p[:, 1], -1)
  g1 = np.where(c1 >= 0, gid[np.maximum(c1, 0)], 0)
  g2 = np.where(c2 >= 0, gid[np.maximum(c2, 0)], 0)
  phase = ebsd.phaseId.reshape(-1)
  indexed = ebsd.isIndexed.reshape(-1)
  # the faces within an indexed grain are inner boundary or free
  inGrain = (c2 >= 0) & (g1 == g2) & (g1 > 0) & indexed[np.maximum(c1, 0)]
  isWall = inGrain & seg.isInner
  isFree = inGrain & ~isWall
  isBnd = isWall | seg.isOuter

  rel = _relativeMisorientation(ebsd, c1, c2, inGrain, isWall, phase)
  rel = np.minimum(rel, 1.0)
  rel[isBnd] = 1.0
  rel = _ridge(c, c1, c2, isFree, rel, ebsd.size)
  V, F = c.V, c.F

  # the lengths to 1e-9 of a pixel, so that faces of the lattice tie as they do on it
  length = np.linalg.norm(c.V[c.F[:, 0]] - c.V[c.F[:, 1]], axis=1)
  length = np.round(length / c.dxy, 9) * c.dxy
  cost = length / np.median(length[inGrain]) * np.maximum((1 - rel) ** 2, C_MIN) if inGrain.any() else length

  deg = np.bincount(F[isBnd].reshape(-1), minlength=nV)
  ends = np.flatnonzero(deg == 1)
  if len(ends) == 0:
    return seg

  # the free faces at every vertex, in both directions
  k = np.flatnonzero(isFree)
  src = np.concatenate([F[k, 0], F[k, 1]])
  dst = np.concatenate([F[k, 1], F[k, 0]])
  fid = np.concatenate([k, k])
  o = np.argsort(src, kind="stable")
  src, dst, fid = src[o], dst[o], fid[o]
  ptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=nV))]).astype(np.int64)
  edgeDir = V[dst] - V[src]
  edgeDir = edgeDir / np.linalg.norm(edgeDir, axis=1)[:, None]

  # the boundary an end regards as its own, and the direction in which every end leaves it
  bnd = [F[isBnd]]
  endDir = _endDirections(V, bnd[0], deg, ends)

  isClosed = np.zeros(len(c.F), dtype=bool)
  # the parts numbered in MATLAB's order of the pixels, by which their ties are broken
  rank = matlabRank(ebsd)
  part = None
  while len(ends):
    plen, paths = innerPaths(ends, endDir, deg, np.vstack(bnd), ptr, dst, fid, edgeDir, cost, nV, backend)
    pe = np.repeat(np.arange(len(ends)), plen)
    pf = paths[np.arange(paths.shape[1])[None, :] < plen[:, None]]
    new = ~isClosed[pf]
    pf, pe = pf[new], pe[new]
    isClosed[pf] = True

    # the parts of the grains the closed boundaries separate
    k = isFree & ~isClosed
    part = _labels(components(ebsd.size, c1[k], c2[k], backend), rank)

    # an end that cuts off less than minPixel cells takes this boundary for its own and searches again
    sz = np.bincount(part)
    small = (sz[part[c1[pf]]] < minPixel) | (sz[part[c2[pf]]] < minPixel)
    bnd.append(F[pf[small]])
    redo = np.unique(pe[small])
    ends, endDir = ends[redo], endDir[redo]
  if part is None:
    part = _labels(components(ebsd.size, c1[isFree], c2[isFree], backend), rank)

  root = _join(part, c1, c2, np.flatnonzero(isWall | isClosed), length, np.maximum(isWall, rel), share, minPixel)

  # the new grains: the parts of the indexed grains, every other grain as it is
  has = gid > 0
  key = gid.astype(np.int64) * (len(root) + 1) + np.where(indexed & has, root[part] + 1, 0)
  grainId, nGrains = relabel(np.unique(key, return_inverse=True)[1].reshape(-1), has, backend)
  px1, px2 = p[:, 0], p[:, 1]
  n1 = np.where(px1 >= 0, grainId[np.maximum(px1, 0)], 0)
  n2 = np.where(px2 >= 0, grainId[np.maximum(px2, 0)], 0)
  outside = (px1 < 0) | (px2 < 0)
  isOuter = (outside & ((px1 >= 0) | (px2 >= 0))) | (~outside & (n1 != n2))
  return segmentation(grainId, nGrains, seg.connect, seg.isInner & ~isOuter, isOuter)


def innerPaths(ends, endDir, deg, bnd, ptr, dst, fid, edgeDir, cost, nV, backend=None):
  """the cheapest path of every end along the free faces to a boundary that is not its own: the
  number of faces of every path and the faces, from the target back to the end, one row per end"""
  from scipy.sparse import coo_matrix
  A = coo_matrix((np.ones(2 * len(bnd)), (np.concatenate([bnd[:, 0], bnd[:, 1]]), np.concatenate([bnd[:, 1], bnd[:, 0]]))), shape=(nV, nV)).tocsr()
  A.sum_duplicates()
  # a path is at most as long as maxGap allows its cheapest faces
  step = cost[fid].min() if len(fid) else 1.0
  cap = int(min(nV, np.ceil(MAX_GAP / max(step, 1e-12)) + 1))
  nE = len(ends)
  paths = np.zeros((nE, cap), dtype=np.int64)
  plen = np.zeros(nE, dtype=np.int64)
  m = len(dst) + 1
  i64 = lambda n, v=0: np.full(n, v, dtype=np.int64)
  args = (np.ascontiguousarray(ends, dtype=np.int64), np.ascontiguousarray(endDir, dtype=float), np.ascontiguousarray(deg, dtype=np.int64),
          A.indptr.astype(np.int64), A.indices.astype(np.int64), ptr, np.ascontiguousarray(dst, dtype=np.int64),
          np.ascontiguousarray(fid, dtype=np.int64), np.ascontiguousarray(edgeDir, dtype=float), np.ascontiguousarray(cost, dtype=float),
          float(MAX_GAP), np.int64(MIN_LOOP), np.full(nV, np.inf), i64(nV, -1), i64(nV), i64(nV), i64(nV), i64(nV), i64(nV), i64(nV), i64(nV),
          i64(m), np.zeros(m), i64(m), i64(m), i64(nV, -1), i64(nV), paths, plen)
  loop = grainKernel("innerPaths", backend)
  (loop or _innerPathsLoop)(*args)
  return plen, paths


# the misorientation angle of every face within an indexed grain relative to the smallest one of
# an inner boundary of its phase; 0 in a phase without inner boundaries
def _relativeMisorientation(ebsd, c1, c2, inGrain, isWall, phase):
  rel = np.zeros(len(c1))
  rot = ebsd.rotations.data.reshape(-1, 4)
  for ph, fr in enumerate(ebsd.CSList):
    if not fr.isIndexed:
      continue
    k = np.flatnonzero(inGrain & (phase[np.maximum(c1, 0)] == ph))
    if not isWall[k].any():
      continue
    om = _misorientationAngle(fr, rot[c1[k]], rot[c2[k]])
    rel[k] = om / max(om[isWall[k]].min(), np.finfo(float).eps)
  return rel


# a free face counts by what its misorientation has above the faces opposite to it in its two cells,
# the farthest ones without a common vertex, the first of those a cell is the first cell of on a tie
def _ridge(c, c1, c2, isFree, rel, nPixel):
  V, F = c.V, c.F
  k = np.flatnonzero(isFree)
  if len(k) == 0:
    return rel
  use = np.zeros(nPixel, dtype=bool)
  use[c1[k]] = use[c2[k]] = True
  slot = np.cumsum(use) - 1
  nF = len(F)
  cells = np.concatenate([c1, c2])
  faces = np.concatenate([np.arange(nF), np.arange(nF)])
  sel = (cells >= 0) & use[np.maximum(cells, 0)]
  cells, faces = slot[cells[sel]], faces[sel]
  o = np.argsort(cells, kind="stable")
  cells, faces = cells[o], faces[o]
  n = np.bincount(cells)
  start = np.concatenate([[0], np.cumsum(n)])
  CF = np.full((len(n), int(n.max())), -1, dtype=np.int64)
  CF[cells, np.arange(len(cells)) - start[cells]] = faces
  mid = (V[F[:, 0]] + V[F[:, 1]]) / 2
  opp = np.full((len(k), 2), np.nan)
  for j, side in enumerate((c1, c2)):
    cand = CF[slot[side[k]]]
    Fc = F[np.maximum(cand, 0)]
    # the distances to 1e-9 of a pixel, so that the faces of the lattice tie as they do on it
    d = np.round(np.linalg.norm(mid[np.maximum(cand, 0)] - mid[k][:, None, :], axis=2) / c.dxy, 9)
    shares = (Fc == F[k, 0][:, None, None]).any(axis=2) | (Fc == F[k, 1][:, None, None]).any(axis=2)
    d[(cand < 0) | shares] = -1
    i = np.argmax(d, axis=1)
    far = d[np.arange(len(k)), i] > 0
    opp[far, j] = rel[cand[np.arange(len(k)), i][far]]
  n = np.sum(~np.isnan(opp), axis=1)
  mean = np.where(n > 0, np.nansum(opp, axis=1) / np.maximum(n, 1), 0.0)
  out = rel.copy()
  out[k] = np.maximum(rel[k] - mean, 0)
  return out


# the direction in which every end leaves its boundary, back to the next junction at most
def _endDirections(V, bnd, deg, ends):
  nV = len(V)
  # the sum of the neighbours of every vertex along the boundary, counted from 1
  nb = np.bincount(np.concatenate([bnd[:, 0], bnd[:, 1]]), weights=np.concatenate([bnd[:, 1], bnd[:, 0]]) + 1.0, minlength=nV)
  cur, last = ends.copy(), np.zeros(len(ends), dtype=np.int64)
  for _ in range(N_DIR):
    nxt = np.rint(nb[cur]).astype(np.int64) - last
    go = (deg[cur] <= 2) & (nxt > 0)
    last[go] = cur[go] + 1
    cur[go] = nxt[go] - 1
  d = V[ends] - V[cur]
  return d / np.maximum(np.linalg.norm(d, axis=1), np.finfo(float).eps)[:, None]


# the labels of a component vector numbered from 0 in order of their first node, the nodes ranked
# by order, so that ties between parts are broken as MATLAB breaks them
def _labels(raw, order):
  _, inv = np.unique(raw, return_inverse=True)
  inv = inv.reshape(-1)
  first = np.full(inv.max() + 1, np.iinfo(np.int64).max)
  np.minimum.at(first, inv, order)
  label = np.empty(len(first), dtype=np.int64)
  label[np.argsort(first)] = np.arange(len(first))
  return label[inv]


# the root of every part after the joining: the parts below minPixel join a neighbour, then parts
# across a boundary of less than share, the boundary of the smallest share first, the mutually best
# parts and those that chose one of them at a time
def _join(part, c1, c2, k, length, weight, share, minPixel):
  nP = int(part.max()) + 1
  root = np.arange(nP)
  while True:
    ab = np.sort(root[part[np.column_stack([c1[k], c2[k]])]], axis=1)
    differ = ab[:, 0] != ab[:, 1]
    k, ab = k[differ], ab[differ]
    if len(k) == 0:
      break
    u, iu = np.unique(ab, axis=0, return_inverse=True)
    iu = iu.reshape(-1)
    L = np.bincount(iu, length[k])
    f = np.bincount(iu, length[k] * weight[k]) / L
    sel = np.bincount(root[part], minlength=nP) < minPixel
    cand = sel[u[:, 0]] | sel[u[:, 1]]
    if not cand.any():
      cand = f < share
      sel[:] = True
    o = np.lexsort((-L, f))
    o = o[cand[o]]
    if len(o) == 0:
      break
    # the best boundary of every part
    reg = u[o].reshape(-1)
    oth = u[o][:, ::-1].reshape(-1)
    oth, reg = oth[sel[reg]], reg[sel[reg]]
    reg, first = np.unique(reg, return_index=True)
    best = np.full(nP, -1)
    best[reg] = oth[first]
    bb = best[best[reg]]
    mutual = np.zeros(nP, dtype=bool)
    mutual[reg] = bb == reg
    join = reg[mutual[reg] | mutual[best[reg]] | (bb < 0)]
    tgt = best[join]
    mj = mutual[join]
    tgt[mj] = np.minimum(join[mj], tgt[mj])
    o = ~mj & mutual[tgt]
    tgt[o] = np.minimum(tgt[o], best[tgt[o]])
    m = np.arange(nP)
    m[join] = tgt
    root = m[root]
  return root


__all__ = []
