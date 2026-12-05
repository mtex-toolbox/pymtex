# the pixel step of calcParentFromEnergy: step 2 refined pixel by pixel from the members of the
# child grains, MATLAB's private minimizePixels
#
#   pm, info = minimizePixels(job, model, z, lab, S, k, pixelSupport=0.5, ...)
#
# Every pixel of the child grains of a family takes a member of the family, the host or one of its
# twins, by minimising E = sum_p u_p(x_p) + sum_pq w_pq V(x_p, x_q): u_p the cost of its child on
# the member per pixel, corrected by the misfit of the pixel itself averaged over its child within
# pixelRadius, plus pixelSupport where neither its child nor a neighbouring child of the family
# carries the member; the pixels of a retained parent grain at the cost of their grain. Neighbours
# are the pixels within pixelStencil steps; a host-twin boundary costs by its direction to the trace
# through the cut metric of the stencil (Boykov and Kolmogorov 2003), pixelTrace along it inside a
# child grain, pixelBetween between two. Minimised by expansion moves,
# one cut per family and member (kernels.expansionMove), twice, the support and the cores of the
# second round from the members of the first; then every twin island that touches no other family
# and no retained grain goes to the member most of its neighbours carry where E rises by less than
# pixelIsland lambda s. The grid is that of gridify(ebsd, 'columnMajor'), its pixels numbered column
# by column as MATLAB's find numbers them; on a hexagonal grid the stencil, the smoothing and the
# islands run on the lattice coordinates of the pixels, the second axis turned by 60 degree.
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..geometry.kernels import qconj, qmul, qrot
from ..geometry.units import degree
from .energymodel import _acc, _angleTo, _components
from .energytwins import twinCoreNeighbours
from .kernels import expansionMove


# the edge weights of the stencil E whose cut prices a boundary of tangent angle phi to t at
# sqrt(epsT^2 cos^2 + sin^2) per unit length: sum_e w_e |nu.e| / A = target, A the area of a cell,
# by non-negative least squares on the relative error over 720 directions
def _cutWeights(E, t, epsT, A=1):
  from scipy.optimize import nnls
  phi = np.arange(720) / 720 * np.pi
  nu = np.c_[-np.sin(phi), np.cos(phi)]
  target = np.sqrt((epsT * np.cos(phi - t)) ** 2 + np.sin(phi - t) ** 2)
  return nnls(np.abs(nu @ E.T) / A / target[:, None], np.ones(720))[0]


# the lattice coordinates (i, j) of every cell of the grid eg, pos = i a1 + j a2 with a1 the step along
# the second index and a2 that step turned by 90 degree on a square grid, 60 on a hexagonal one; the
# basis b2 of a2 in units of the step, and B, the rows a1 and a2 as vectors of the plane in the unit
# of the lengths of the model, dPos (the step of a square grid)
def _lattice(ebsd, eg):
  from .gridify import arrayDirections
  ny, nx = eg.shape
  if len(np.asarray(ebsd.unitCell.data).reshape(-1, 3)) != 6:
    j, i = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    return i, j, (0.0, 1.0), np.eye(2)
  d1, d2 = arrayDirections(eg)
  pos = np.asarray(eg.pos.data, dtype=float).reshape(ny, nx, 3)
  step = np.linalg.norm(pos[0, 1] - pos[0, 0]) if nx > 1 else np.linalg.norm(pos[1, 0] - pos[0, 0])
  rel = pos - pos[0, 0]
  b2 = (0.5, np.sqrt(3) / 2)
  j = _round(rel @ d1 / (step * b2[1])).astype(np.int64)
  i = _round((rel @ d2 - j * step * b2[0]) / step).astype(np.int64)
  return i - i.min(), j - j.min(), b2, np.array([[1.0, 0.0], b2]) * step / float(ebsd.dPos)


# MATLAB's round, halves away from zero
def _round(x):
  return np.sign(x) * np.floor(np.abs(x) + 0.5)


# the mean of D (sy, sx, nm) over the pixels of the same child c within the radius rho that carry a
# value, on the lattice of the basis (1, 0), b2 in units of the neighbour distance
def _smoothInChild(D, c, rho, b2):
  sy, sx, nm = D.shape
  acc = np.zeros(D.shape)
  cnt = np.zeros((sy, sx))
  for dy in range(-rho - 1, rho + 2):
    for dx in range(-2 * rho - 1, 2 * rho + 2):
      if (dx + dy * b2[0]) ** 2 + (dy * b2[1]) ** 2 > rho * rho:
        continue
      ys = slice(max(0, -dy), min(sy, sy - dy))
      xs = slice(max(0, -dx), min(sx, sx - dx))
      ys2 = slice(ys.start + dy, ys.stop + dy)
      xs2 = slice(xs.start + dx, xs.stop + dx)
      same = (c[ys, xs] == c[ys2, xs2]) & (c[ys, xs] > 0) & ~np.isnan(D[ys2, xs2, 0])
      acc[ys, xs] += np.where(same[..., None], D[ys2, xs2], 0)
      cnt[ys, xs] += same
  with np.errstate(invalid="ignore", divide="ignore"):
    return acc / cnt[..., None]


# the edges of the pixel graph and the prices shared by an edge type, one stencil offset and one
# ordered pair of children of a family (each child with itself included)
def _pixelEdges(idg, cp, z, model, S, R, epsT, epsB, xDir, B):
  ox, oy = np.meshgrid(np.arange(R + 1), np.arange(-R, R + 1))
  ox, oy = ox.ravel(order="F"), oy.ravel(order="F")
  use = ((ox > 0) | (oy > 0)) & (np.gcd(ox, oy) == 1)
  offset = np.c_[ox[use], oy[use]]
  # the edges as vectors of the plane and the area of a cell, in the unit of the lengths
  E, A = offset @ B, abs(B[0, 0] * B[1, 1] - B[0, 1] * B[1, 0])
  wIso = _cutWeights(E, 0, 1, A)

  n = len(z)
  pairs = model.pairs[S.e]
  children = np.r_[np.c_[np.arange(n), np.arange(n)], pairs, pairs[:, ::-1]]
  key = children[:, 0] * n + children[:, 1]
  ko = np.argsort(key)
  ny, nx = idg.shape
  edges, types, nTypes = [], [], 0
  for dx, dy in offset:
    y0, y1 = max(0, -dy), min(ny, ny - dy)
    i = idg[y0:y1, 0:nx - dx].ravel(order="F")
    j = idg[y0 + dy:y1 + dy, dx:nx].ravel(order="F")
    ok = (i >= 0) & (j >= 0)
    i, j = i[ok], j[ok]
    kk = cp[i] * n + cp[j]
    at = np.minimum(np.searchsorted(key[ko], kk), len(ko) - 1)
    found = key[ko][at] == kk
    pair = ko[at][found]
    tq, t = np.unique(pair, return_inverse=True)
    edges.append(np.c_[i[found], j[found], nTypes + t.reshape(-1)])
    types.append(tq)
    nTypes += len(tq)
  edges = np.concatenate(edges)
  ei, ej, edgeType = edges[:, 0], edges[:, 1], edges[:, 2]
  q = np.repeat(np.arange(len(offset)), [len(t) for t in types])
  pair = np.concatenate(types)
  prices = SimpleNamespace(children=children[pair])

  # match the total pixel edge length between children to their measured boundary
  inside = pair < n
  ne = len(S.e)
  b = np.r_[np.full(n, -1), np.arange(ne), np.arange(ne)][pair]
  cross = ~inside[edgeType]
  pixLen = _acc(b[edgeType[cross]], wIso[q[edgeType[cross]]], ne)
  cal = np.ones(len(pair))
  cal[~inside] = model.len[S.e[b[~inside]]] / np.maximum(pixLen[b[~inside]], np.finfo(float).eps)

  # the trace discounts apply within children and on the measured boundaries between children alike
  v = qrot(S.H[:, None, :], model.planes[None, :, :])
  trace = np.mod(np.arctan2(v[..., 0], -v[..., 1]), np.pi)
  if nx > 1:
    trace = trace - np.arctan2(xDir[1], xDir[0])
  angleId = np.mod(_round(trace / degree), 180).astype(np.int64)
  inclined = np.hypot(v[..., 0], v[..., 1]) >= np.sin(25 * degree)
  # the weights inside a child and between two children
  wAn = np.zeros((180, len(offset), 2))
  for t in np.unique(angleId[inclined]):
    wAn[t, :, 0] = _cutWeights(E, t * degree, epsT, A)
    wAn[t, :, 1] = _cutWeights(E, t * degree, epsB, A)
  family = z[prices.children[:, 0]]
  nt = len(model.planes)
  prices.hostTwin = np.zeros((nTypes, nt), dtype=np.float32)
  prices.on = np.zeros((nTypes, nt), dtype=bool)
  for t in range(nt):
    w = wIso[q].copy()
    use = inclined[family, t]
    w[use] = wAn[angleId[family[use], t], q[use], np.where(inside[use], 0, 1)]
    prices.on[~inside, t] = S.on[b[~inside], t]
    prices.hostTwin[:, t] = w * cal * model.twinCost[1]
  prices.twinTwin = model.twinCost[1] * wIso[q] * cal
  return ei, ej, edgeType, prices


def minimizePixels(job, model, z, lab, S, k, pixelSupport=0.5, pixelRounds=2, pixelMisfit=1, pixelRadius=2,
                   pixelStencil=3, pixelTrace=1 / 8, pixelBetween=None, pixelIsland=2):
  """the member of every pixel of job.ebsdPrior (from 0, the host; -1 off the grains of the
  families) from the regions z and the members lab of the child grains, the state S of the second
  pass of minimizeTwins and the scale k, and info: the grid (c, the node of every pixel plus one,
  0 none), the pixel members on it (member), the node of every pixel of job.ebsdPrior (child, -1
  none), per round the families whose move was kept (moves) and the cuts (cuts); for checks the
  pixels of the grid in the nodes (P), their unary (u0) and per family the unary and boundary
  energy of the members of the children (Eu0, Eb0)"""
  from .gridify import arrayDirections, gridify
  soft, rho, alpha = pixelSupport, pixelRadius, pixelMisfit
  n, nm, a = len(z), model.nm, model.a
  gamma = pixelIsland * model.twinCost[1] * np.sqrt(np.median(a[:model.nChild]))

  # the grid: the node of every pixel plus one, 0 none
  eg, newId = gridify(job.ebsdPrior, "columnMajor", return_index=True)
  sz = eg.shape
  gid = np.nan_to_num(np.asarray(eg.grainId, dtype=float).reshape(sz)).astype(np.int64)
  ph = np.asarray(eg.phaseId).reshape(sz)
  loc = np.zeros(int(job.grains.id.max()) + 2, dtype=np.int64)
  loc[model.id] = np.arange(1, n + 1)
  c = np.zeros(sz, dtype=np.int64)
  s = (gid > 0) & np.isin(ph, [job.childPhaseId, job.parentPhaseId])
  c[s] = loc[job.mergeId[job.grainsPrior.id2ind(gid[s])]]
  cF = c.ravel(order="F")
  P = np.flatnonzero(cF > 0)
  nP = len(P)
  cp = cF[P] - 1
  rp = z[cp]
  # the pixels on the box of their lattice coordinates, the grid itself on a square grid
  li, lj, b2, B = _lattice(job.ebsdPrior, eg)
  box = (lj.max() + 1, li.max() + 1)
  py, px = lj.ravel(order="F")[P], li.ravel(order="F")[P]
  idg = np.full(box, -1, dtype=np.int64)
  idg[py, px] = np.arange(nP)
  cb = np.zeros(box, dtype=np.int64)
  cb[lj, li] = c
  u0 = S.U[cp] / a[cp, None]

  # the misfit of every pixel to the members of its family, averaged over its child within rho
  rot = np.asarray(eg.rotations.data, dtype=float).reshape(sz + (4,)).transpose(1, 0, 2).reshape(-1, 4)[P]
  ok = ~np.isnan(rot[:, 0]) & (cp < model.nChild)
  if alpha > 0 and ok.any():
    r = rp[ok]
    d = _angleTo(qmul(qconj(rot[ok])[:, None, :], S.Q[r]), model.imagesP2C)
    D = np.full(box + (nm,), np.nan)
    D[py[ok], px[ok]] = d
    D = _smoothInChild(D, cb, rho, b2)[py, px]
    has = ~np.isnan(D[:, 0])
    u0[has] += alpha * (model.f2(D[has], k, cp[has]) - model.f2(S.D2[cp[has]], k, cp[has]))

  # the edges of the pixel graph, by family
  epsB = pixelTrace if pixelBetween is None else pixelBetween
  ei, ej, edgeType, prices = _pixelEdges(idg, cp, z, model, S, pixelStencil, pixelTrace, epsB, arrayDirections(eg)[1], B)
  o = np.argsort(rp[ei], kind="stable")
  re, ei, ej, edgeType = rp[ei][o], ei[o], ej[o], edgeType[o]
  i2, j2 = model.pairs[S.e, 0], model.pairs[S.e, 1]
  nt = nm - 1
  code = (2 * nt + 1) * (1 - np.eye(nm, dtype=np.int64))
  code[0, 1:] = np.arange(1, nt + 1)
  code[1:, 0] = nt + np.arange(1, nt + 1)

  def corePrices(members):
    # the price of every edge type, the columns of code: none, host to twin, twin to host, twin to twin
    ring = twinCoreNeighbours(members, i2, j2, nm)
    half = lambda side: np.float32(1) - np.float32(0.5) * (~prices.on & ring[prices.children[:, side]])
    left = (prices.hostTwin * half(0)).astype(float)
    right = (prices.hostTwin * half(1)).astype(float)
    return np.c_[np.zeros(len(prices.twinTwin)), right, left, prices.twinTwin]

  def price(li, lj, t):
    return W[t, code[li, lj]]

  W = corePrices(lab)
  L = lab[cp].copy()
  nR = z.max() + 1
  info = SimpleNamespace(u0=u0, P=P)
  info.Eb0 = _acc(re, price(L[ei], L[ej], edgeType), nR)
  info.Eu0 = _acc(rp, u0[np.arange(nP), L], nR)
  boundary = info.Eb0
  nonnegative = bool(np.all(model.twinCost >= 0))
  info.moves, info.cuts, info.nodes = np.zeros(pixelRounds, dtype=np.int64), np.zeros(pixelRounds, dtype=np.int64), 0
  from scipy.sparse import coo_matrix
  A0 = np.zeros((n, nm), dtype=bool)
  A0[np.arange(n), lab] = True
  Adj = coo_matrix((np.ones(2 * len(i2)), (np.r_[i2, j2], np.r_[j2, i2])), shape=(n, n)).tocsr()
  for rd in range(pixelRounds):
    A = A0 | ((Adj @ A0.astype(float)) > 0)
    u = u0 + soft * ~A[cp]
    unary = u[np.arange(nP), L]
    Ecur = _acc(rp, unary, nR) + boundary
    # a move to al is tried again only on the families whose labels changed since their last move
    # to al, the others would give the same cut
    stamp, tried, clock = np.ones(nR), np.zeros((nR, nm)), 1
    for _ in range(5):
      changed = False
      for al in range(nm):
        clock += 1
        fam = stamp > tried[:, al]
        tried[fam, al] = clock
        if not fam.any():
          continue
        # a family at its unary lower bound cannot gain from this expansion
        if nonnegative:
          fam &= _acc(rp, np.minimum(unary, u[:, al]), nR) < Ecur - 1e-9
        if not fam.any():
          continue
        mv, better, Enew = expansionMove(al, fam, L, unary, u, rp, re, ei, ej, edgeType, W, code, Ecur)
        info.cuts[rd] += 1
        info.nodes += int(np.count_nonzero(fam[rp]))
        if better.any():
          L[mv] = al
          unary[mv] = u[mv, al]
          Ecur[better] = Enew[better]
          changed = True
          stamp[better] = clock
          info.moves[rd] += int(np.count_nonzero(better))
      if not changed:
        break
    if rd == pixelRounds - 1:
      break
    # the support and the cores from the pixel members of each child
    Wc = np.zeros((n, nm))
    np.add.at(Wc, (cp, L), 1)
    e0 = Wc.sum(axis=1) == 0
    A0 = Wc >= 0.1 * Wc.sum(axis=1, keepdims=True)
    A0[e0] = False
    A0[np.flatnonzero(e0), lab[e0]] = True
    maj = np.argmax(Wc, axis=1)
    maj[e0] = lab[e0]
    W = corePrices(maj)
    boundary = _acc(re, price(L[ei], L[ej], edgeType), nR)

  # twin islands: pixels on one twin connected through their nearest neighbours (4 on a square
  # grid, 6 on a hexagonal one), touching no other family and no retained grain on that twin
  out = cp >= model.nChild
  I, J = [], []
  near = ((0, 1), (0, -1), (1, 0), (-1, 0)) + (((1, -1), (-1, 1)) if b2[1] < 1 else ())
  for dy, dx in near:
    y, x = py + dy, px + dx
    v = np.flatnonzero((y >= 0) & (y < box[0]) & (x >= 0) & (x < box[1]))
    q = idg[y[v], x[v]]
    h = (q >= 0) & (L[v] > 0)
    h[h] = (L[v[h]] == L[q[h]]) & (rp[v[h]] == rp[q[h]])
    I.append(v[h])
    J.append(q[h])
    nb = cb[y[v], x[v]]
    h = nb > 0
    out[v[h]] |= z[nb[h] - 1] != rp[v[h]]
  cc = _components(nP, np.concatenate(I), np.concatenate(J)) + 1
  cc[L == 0] = 0
  first = np.r_[0, np.cumsum(np.bincount(cc))]
  anchored = (_acc(cc, out.astype(float), len(first) - 1) > 0) | (np.diff(first) == 0)
  o = np.argsort(np.r_[ei, ej], kind="stable")
  eid = np.r_[np.arange(len(ei)), np.arange(len(ei))][o]
  ptr = np.r_[0, np.cumsum(np.bincount(np.r_[ei, ej], minlength=nP))]
  o = np.argsort(cc, kind="stable")
  inS = np.zeros(nP, dtype=bool)
  for kk in np.flatnonzero(~anchored[1:]) + 1:
    Sk = o[first[kk]:first[kk + 1]]
    inS[Sk] = True
    cnt = ptr[Sk + 1] - ptr[Sk]
    e = np.unique(eid[np.repeat(ptr[Sk], cnt) + np.arange(cnt.sum()) - np.repeat(np.r_[0, np.cumsum(cnt)[:-1]], cnt)])
    ia, ib = inS[ei[e]], inS[ej[e]]
    m0 = int(np.argmax(np.bincount(np.r_[L[np.r_[ej[e[ia & ~ib]], ei[e[ib & ~ia]]]], 0], minlength=nm)))
    li, lj = L[ei[e]].copy(), L[ej[e]].copy()
    li[ia] = m0
    lj[ib] = m0
    dE = (np.sum(u[Sk, m0] - u[Sk, L[Sk]])
          + np.sum(price(li, lj, edgeType[e]) - price(L[ei[e]], L[ej[e]], edgeType[e])))
    if dE < gamma:
      L[Sk] = m0
    inS[Sk] = False

  pmGrid = np.full(sz[0] * sz[1], -1, dtype=np.int64)
  pmGrid[P] = L
  pmGrid = pmGrid.reshape(sz[1], sz[0]).T
  info.c, info.member, info.np, info.edges = c, pmGrid, nP, len(ei)
  info.child = c.ravel()[newId] - 1
  return pmGrid.ravel()[newId], info


__all__ = []
