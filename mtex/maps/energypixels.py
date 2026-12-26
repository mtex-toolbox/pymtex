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
# child grain, pixelBetween between two, less by the share pixelCore off the trace of the boundary of
# two children next to a core of the twin (0 by default). Minimised by expansion moves,
# one cut per family and member (kernels.expansionMove), twice, the support and the cores of the
# second round from the members of the first; then, with pixelIsland > 0, every twin island that
# touches no other family and no retained grain goes to the member most of its neighbours carry
# where E rises by less than pixelIsland lambda s. The grid is that of gridify(ebsd, 'columnMajor'), its pixels numbered column
# by column as MATLAB's find numbers them; on a hexagonal grid the stencil, the smoothing and the
# islands run on the array of the axial coordinates of hex2cube, the stencil the primitive offsets
# within pixelStencil (4 there) hexagonal steps.
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..geometry.kernels import qconj, qmul, qrot
from ..geometry.units import degree
from .energymodel import _acc, _angleTo, _components
from .energytwins import twinCoreNeighbours
from .kernels import expansionMove, familyOrder


# the edge weights of the stencil E whose cut prices a boundary of tangent angle phi to t at
# sqrt(epsT^2 cos^2 + sin^2) per unit length, a cell of unit area: sum_e w_e |nu.e| = target, by
# non-negative least squares on the relative error over 720 directions; a cell of area A takes A w
def _cutWeights(E, t, epsT):
  from scipy.optimize import nnls
  phi = np.arange(720) / 720 * np.pi
  nu = np.c_[-np.sin(phi), np.cos(phi)]
  target = np.sqrt((epsT * np.cos(phi - t)) ** 2 + np.sin(phi - t) ** 2)
  return nnls(np.abs(nu @ E.T) / target[:, None], np.ones(720))[0]


# the lattice coordinates (lx, lz) of every cell of the grid eg, in its flat order: column and row on
# a square grid, the axial coordinates of hex2cube on a hexagonal one, counted from 0; the basis B,
# the rows the steps of lx and lz in units of dPos turned so that the first lies along x, rounded to
# 1e-9, and t0, the angle of the first step
def _latticeGrid(ebsd, eg):
  from .hexgrid import hex2cube
  r, c = np.unravel_index(np.arange(eg.size), eg.shape)
  if len(np.asarray(ebsd.unitCell.data).reshape(-1, 3)) == 6:
    lx, _, lz = hex2cube(eg, r, c)
    lx, lz = _round(lx).astype(np.int64), _round(lz).astype(np.int64)
  else:
    lx, lz = c, r
  xy = np.asarray(eg.pos.data, dtype=float).reshape(-1, 3)[:, :2]
  X = np.linalg.lstsq(np.c_[lx, lz, np.ones(len(lx))], xy, rcond=None)[0]
  B = _round(X[:2] / float(eg.dPos) * 1e9) / 1e9
  t0 = np.arctan2(B[0, 1], B[0, 0])
  B = _round(B @ np.array([[np.cos(t0), -np.sin(t0)], [np.sin(t0), np.cos(t0)]]) * 1e9) / 1e9
  return lx - lx.min(), lz - lz.min(), B, t0


# MATLAB's round, halves away from zero
def _round(x):
  return np.sign(x) * np.floor(np.abs(x) + 0.5)


# the mean of D (sy, sx, nm) over the pixels of the same child c within rho nearest neighbour steps
# that carry a value, on the lattice of the basis B
def _smoothInChild(D, c, rho, B):
  sy, sx, nm = D.shape
  acc = np.zeros(D.shape)
  cnt = np.zeros((sy, sx))
  G = B @ B.T / np.sum(B[0] ** 2)
  for dy in range(-2 * rho, 2 * rho + 1):
    for dx in range(-2 * rho, 2 * rho + 1):
      if np.array([dx, dy]) @ G @ np.array([dx, dy]) > rho * rho + 1e-6:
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
def _pixelEdges(idg, cp, z, model, S, R, epsT, epsB, B, t0):
  # the primitive offsets within R lattice steps, the hexagonal distance on a hexagonal lattice
  ox, oy = np.meshgrid(np.arange(R + 1), np.arange(-R, R + 1))
  ox, oy = ox.ravel(order="F"), oy.ravel(order="F")
  use = ((ox > 0) | (oy > 0)) & (np.gcd(ox, oy) == 1) & (np.abs(ox + np.sign(B[1, 0]) * oy) <= R)
  offset = np.c_[ox[use], oy[use]]
  # the edges as vectors of the plane, the area of a cell, the steps to the nearest neighbours
  E, A = offset @ B, abs(np.linalg.det(B))
  steps = offset[np.abs(np.linalg.norm(E, axis=1) - np.linalg.norm(B[0])) < 1e-6]
  wIso = A * _cutWeights(E, 0, 1)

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
  trace = np.mod(np.arctan2(v[..., 0], -v[..., 1]), np.pi) - t0
  angleId = np.mod(_round(trace / degree), 180).astype(np.int64)
  inclined = np.hypot(v[..., 0], v[..., 1]) >= np.sin(25 * degree)
  # the weights inside a child and between two children
  wAn = np.zeros((180, len(offset), 2))
  for t in np.unique(angleId[inclined]):
    wAn[t, :, 0] = A * _cutWeights(E, t * degree, epsT)
    wAn[t, :, 1] = A * _cutWeights(E, t * degree, epsB)
  host = prices.children[:, 0]
  nt = len(model.planes)
  prices.hostTwin = np.zeros((nTypes, nt), dtype=np.float32)
  prices.on = np.zeros((nTypes, nt), dtype=bool)
  for t in range(nt):
    w = wIso[q].copy()
    use = inclined[host, t]
    w[use] = wAn[angleId[host[use], t], q[use], np.where(inside[use], 0, 1)]
    prices.on[~inside, t] = S.on[b[~inside], t]
    prices.hostTwin[:, t] = w * cal * model.twinCost[1]
  prices.twinTwin = model.twinCost[1] * wIso[q] * cal
  return ei, ej, edgeType, prices, steps


def minimizePixels(job, model, z, lab, S, k, pixelSupport=0.5, pixelRounds=2, pixelMisfit=1, pixelRadius=2,
                   pixelStencil=None, pixelTrace=1 / 8, pixelBetween=None, pixelIsland=0, pixelCore=0):
  """the member of every pixel of job.ebsdPrior (from 0, the host; -1 off the grains of the
  families) from the regions z and the members lab of the child grains, the state S of the second
  pass of minimizeTwins with the members Q and the hosts H by child, and the scale k, and info: the grid (c, the node of every pixel plus one,
  0 none), the pixel members on it (member), the node of every pixel of job.ebsdPrior (child, -1
  none), per round the families whose move was kept (moves) and the cuts (cuts); for checks the
  pixels of the grid in the nodes (P), their unary (u0) and per family the unary and boundary
  energy of the members of the children (Eu0, Eb0)"""
  from .gridify import gridify
  soft, rho, alpha = pixelSupport, pixelRadius, pixelMisfit
  n, nm, a = len(z), model.nm, model.a
  gamma = pixelIsland * model.twinCost[1] * np.sqrt(np.median(a[:model.nChild]))
  hexagonal = len(np.asarray(job.ebsdPrior.unitCell.data).reshape(-1, 3)) == 6
  pixelStencil = (4 if hexagonal else 3) if pixelStencil is None else pixelStencil

  # the grid on the array of its lattice coordinates (rows lz, columns lx; the grid itself on a
  # square grid), ax the position in that array, column by column, of every cell of the grid; the
  # node of every pixel plus one, 0 none
  eg, newId = gridify(job.ebsdPrior, "columnMajor", return_index=True)
  lx, lz, B, t0 = _latticeGrid(job.ebsdPrior, eg)
  sz = (lz.max() + 1, lx.max() + 1)
  ax = lz + sz[0] * lx
  src = np.zeros(sz[0] * sz[1], dtype=np.int64)
  src[ax] = np.arange(eg.size)
  gid = np.zeros(sz[0] * sz[1], dtype=np.int64)
  gid[ax] = np.nan_to_num(np.asarray(eg.grainId, dtype=float).reshape(-1)).astype(np.int64)
  ph = np.zeros(sz[0] * sz[1], dtype=np.int64)
  ph[ax] = np.asarray(eg.phaseId).reshape(-1)
  loc = np.zeros(int(job.grains.id.max()) + 2, dtype=np.int64)
  loc[model.id] = np.arange(1, n + 1)
  cF = np.zeros(sz[0] * sz[1], dtype=np.int64)
  s = (gid > 0) & np.isin(ph, [job.childPhaseId, job.parentPhaseId])
  cF[s] = loc[job.mergeId[job.grainsPrior.id2ind(gid[s])]]
  c = cF.reshape(sz[1], sz[0]).T
  P = np.flatnonzero(cF > 0)
  nP = len(P)
  cp = cF[P] - 1
  rp = z[cp]
  py, px = P % sz[0], P // sz[0]
  idg = np.full(sz, -1, dtype=np.int64)
  idg[py, px] = np.arange(nP)
  u0 = S.U[cp] / a[cp, None]

  # the misfit of every pixel to the members of its family, averaged over its child within rho
  rot = np.asarray(eg.rotations.data, dtype=float).reshape(-1, 4)[src[P]]
  ok = ~np.isnan(rot[:, 0]) & (cp < model.nChild)
  if alpha > 0 and ok.any():
    r = cp[ok]
    d = _angleTo(qmul(qconj(rot[ok])[:, None, :], S.Q[r]), model.imagesP2C)
    D = np.full(sz + (nm,), np.nan)
    D[py[ok], px[ok]] = d
    D = _smoothInChild(D, c, rho, B)[py, px]
    has = ~np.isnan(D[:, 0])
    u0[has] += alpha * (model.f2(D[has], k, cp[has]) - model.f2(S.D2[cp[has]], k, cp[has]))

  # the edges of the pixel graph, by family
  epsB = pixelTrace if pixelBetween is None else pixelBetween
  ei, ej, edgeType, prices, steps = _pixelEdges(idg, cp, z, model, S, pixelStencil, pixelTrace, epsB, B, t0)
  o = np.argsort(rp[ei], kind="stable")
  re, ei, ej, edgeType = rp[ei][o], ei[o].astype(np.int32), ej[o].astype(np.int32), edgeType[o]
  i2, j2 = model.pairs[S.e, 0], model.pairs[S.e, 1]
  nt = nm - 1
  code = (2 * nt + 1) * (1 - np.eye(nm, dtype=np.int64))
  code[0, 1:] = np.arange(1, nt + 1)
  code[1:, 0] = nt + np.arange(1, nt + 1)

  def corePrices(members):
    # the price of every edge type, the columns of code: none, host to twin, twin to host, twin to twin
    ring = twinCoreNeighbours(members, i2, j2, nm)
    half = lambda side: np.float32(1) - np.float32(pixelCore) * (~prices.on & ring[prices.children[:, side]])
    left = (prices.hostTwin * half(0)).astype(float)
    right = (prices.hostTwin * half(1)).astype(float)
    return np.c_[np.zeros(len(prices.twinTwin)), right, left, prices.twinTwin]

  def price(li, lj, t):
    return W[t, code[li, lj]]

  W = corePrices(lab)
  L = lab[cp].copy()
  nR = z.max() + 1
  families = familyOrder(rp, re, nR)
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
        mv, better, Enew = expansionMove(al, fam, L, unary, u, families, ei, ej, edgeType, W, code, Ecur)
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

  if gamma > 0:
    # twin islands: pixels on one twin connected through the steps to their nearest neighbours (4 on a
    # square grid, 6 on a hexagonal one), touching no other family and no retained grain on that twin
    out = cp >= model.nChild
    I, J = [], []
    for dx, dy in np.r_[steps, -steps]:
      y, x = py + dy, px + dx
      v = np.flatnonzero((y >= 0) & (y < sz[0]) & (x >= 0) & (x < sz[1]))
      q = idg[y[v], x[v]]
      h = (q >= 0) & (L[v] > 0)
      h[h] = (L[v[h]] == L[q[h]]) & (rp[v[h]] == rp[q[h]])
      I.append(v[h])
      J.append(q[h])
      nb = c[y[v], x[v]]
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
  info.c, info.member, info.np, info.edges = c, pmGrid.reshape(sz[1], sz[0]).T, nP, len(ei)
  info.child = cF[ax[newId]] - 1
  return pmGrid[ax[newId]], info


__all__ = []
