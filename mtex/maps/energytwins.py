# step 2 of calcParentFromEnergy: the minimiser of E2 by expansion moves, then single child moves,
# twice (Boykov, Veksler, Zabih 2001), MATLAB's private minimizeTwins and twinCoreNeighbours
#
#   lab, S = minimizeTwins(model, z, H, k, passes=2)
#
# The misfit cost of a child on a member carries the lamella vote of its region. Every expansion
# move is one minimal cut over all children; a move term that is not submodular is truncated. The
# single child moves run by colour classes of the neighbour graph until none lowers E2. With
# model.twinCore, model.twinRate or model.memberMeans a second pass prices a host-twin boundary off
# the trace at 1 - twinCore where the twin side lies in or next to a core, raises every member but
# the one of most area of a region by the twin rate and moves the members holding three children or
# more toward their children; with model.lamellaMove connected sets of children then move to a
# member at once where E2 falls (the lamella moves). Members count from 0, the host.
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..geometry.kernels import bestDot, qconj, qmul
from .energymodel import _acc, _components
from .kernels import minCut


def twinCoreNeighbours(lab, i, j, nm):
  """the children in or next to a core, three children or more connected on one twin, by twin,
  (len(lab), nm - 1)"""
  n = len(lab)
  same = (lab[i] == lab[j]) & (lab[i] > 0)
  a, b = i[same], j[same]
  core = np.bincount(np.r_[a, b], minlength=n) >= 2
  # every twin in a core has two neighbours on the twin or touches one that does
  edge = core[a] | core[b]
  core[np.r_[a[edge], b[edge]]] = True
  ring = np.zeros((n, nm - 1), dtype=bool)
  c = np.flatnonzero(core)
  ring[c, lab[c] - 1] = True
  x = core[i]
  ring[j[x], lab[i[x]] - 1] = True
  x = core[j]
  ring[i[x], lab[j[x]] - 1] = True
  return ring


# the children in or next to a core, by twin and side: near[:, t, 0] of the second child, [:, t, 1]
# of the first
def _nearOf(lab, i, j, nm):
  ring = twinCoreNeighbours(lab, i, j, nm)
  return np.stack([ring[j], ring[i]], axis=2)


# the greedy colouring of the graph of the edges i, j over n nodes, in the order of the nodes
def _colouring(n, i, j):
  o = np.argsort(np.r_[i, j], kind="stable")
  nbr = np.r_[j, i][o]
  ptr = np.r_[0, np.cumsum(np.bincount(np.r_[i, j], minlength=n))]
  col = np.zeros(n, dtype=np.int64)
  for v in range(n):
    used = set(col[nbr[ptr[v]:ptr[v + 1]]].tolist())
    c = 1
    while c in used:
      c += 1
    col[v] = c
  return col


# expansion moves, then single child moves by colour classes
def _solve(U, V, i, j, col):
  n, nm = U.shape
  rows = np.arange(n)
  E = lambda l: np.sum(U[rows, l]) + np.sum(V(l[i], l[j]))
  lab = np.argmin(U, axis=1)
  best = E(lab)
  for _ in range(4):
    changed = False
    for al in range(nm):
      A, B, C = V(lab[i], lab[j]), V(lab[i], al), V(al, lab[j])
      q = U[:, al] - U[rows, lab] + _acc(i, C - A, n) - _acc(j, C, n)
      move = minCut(q, i, j, np.maximum(B + C - A, 0))
      new = lab.copy()
      new[move] = al
      value = E(new)
      if value < best - 1e-9:
        lab, best, changed = new, value, True
    if not changed:
      break
  for _ in range(20):
    moved = False
    for c in range(1, col.max(initial=0) + 1):
      T = U.copy()
      for l in range(nm):
        T[:, l] += _acc(i, V(l, lab[j]), n) + _acc(j, V(lab[i], l), n)
      s = np.flatnonzero(col == c)
      b = np.argmin(T[s], axis=1)
      t = T[s, b]
      ch = t < T[s, lab[s]] - 1e-9
      lab[s[ch]] = b[ch]
      moved |= ch.any()
    if not moved:
      break
  return lab


# the members holding three children or more of a region toward the mean of their candidates, and the
# misfits to them
def _memberMeans(model, z, lab, Q):
  n, a = len(z), model.a
  h = Q[z, lab]
  # the candidate nearest the member, turned to its equivalent nearest the member
  v = np.argmax(bestDot(np.ascontiguousarray(qmul(qconj(h)[:, None], model.cand)), model.G)[0], axis=1)
  c = model.cand[np.arange(n), v]
  q = qmul(c, qconj(model.G)[bestDot(np.ascontiguousarray(qmul(qconj(h), c)), model.G)[1]])
  q = q * np.sign(np.sum(q * h, axis=1))[:, None] * a[:, None]
  g, ig = np.unique(np.c_[z, lab], axis=0, return_inverse=True)
  ig = ig.reshape(-1)
  m = np.bincount(ig).astype(float)
  mu = np.stack([_acc(ig, q[:, d], len(g)) for d in range(4)], axis=1)
  _, first = np.unique(ig, return_index=True)
  rho = (m / (m + 3))[:, None]
  x = (1 - rho) * h[first] + rho * mu / np.linalg.norm(mu, axis=1, keepdims=True)
  big = m >= 3
  x = x[big] / np.linalg.norm(x[big], axis=1, keepdims=True)
  Q[g[big, 0], g[big, 1]] = x
  return Q, model.dist(np.arange(n), Q[z])


def minimizeTwins(model, z, H, k, passes=2):
  """the member of every child (0 the host) minimising E2 for the regions z with hosts H at the scale
  k, and the state of the second pass for the pixel step: its unary U, the misfits D2 to the members
  Q (regions x members) moved toward their children, the hosts H, the pairs e of model.pairs inside
  a region and their trace flags on; taken before the lamella moves, which change none of them; None
  without twins. passes 1 stops after the first pass, 0 gives every child its member of least cost,
  both with the state of the first pass"""
  n, nm, a = len(z), model.nm, model.a
  if nm == 1:
    return np.zeros(n, dtype=np.int64), None
  U, D = model.unary2(z, H, k)
  P = model.pairs
  e = np.flatnonzero(z[P[:, 0]] == z[P[:, 1]])
  i, j = P[e, 0], P[e, 1]
  on = model.onTrace(e, H[z[i]])
  col = _colouring(n, i, j)
  bc = lambda x: np.broadcast_to(x, i.shape)
  lab = np.argmin(U, axis=1) if passes == 0 else _solve(U, lambda li, lj: model.price(e, on, bc(li), bc(lj)), i, j, col)
  Q, D2 = model.memberOf(H), D
  if passes < 2:
    return lab, SimpleNamespace(U=U, D2=D2, Q=Q, H=H, e=e, on=on)

  if model.memberMeans:
    Q, D2 = _memberMeans(model, z, lab, Q)
    U = U + a[:, None] * (model.f2(D2, k, np.arange(n)) - model.f2(D, k, np.arange(n)))
  if model.twinRate > 0:
    # the twin rate of the map
    W = np.zeros((len(H), nm))
    np.add.at(W, (z, lab), a)
    ref = np.argmax(W, axis=1)[z]
    p = np.sum(a[lab != ref]) / np.sum(a)
    U = U + a[:, None] * max(0, np.log(model.twinRate / max(p, 1e-4))) * (np.arange(nm)[None, :] != ref[:, None])
  near = _nearOf(lab, i, j, nm) if model.twinCore > 0 else None
  S = SimpleNamespace(U=U, D2=D2, Q=Q, H=H, e=e, on=on)
  if model.memberMeans or model.twinRate > 0 or model.twinCore > 0:
    lab = _solve(U, lambda li, lj: model.price(e, on, bc(li), bc(lj), near), i, j, col)
  if not model.lamellaMove:
    return lab, S

  # lamella moves: connected children of one region that fit member l better than their own move to
  # l at once where E2 falls, the cores taken from the new members; pairs and cores stay inside a
  # region, so a move changes the energy of its own region only
  oc = np.argsort(z, kind="stable")
  nc = np.r_[0, np.cumsum(np.bincount(z, minlength=len(H)))]
  oe = np.argsort(z[i], kind="stable")
  ne = np.r_[0, np.cumsum(np.bincount(z[i], minlength=len(H)))]
  loc = np.zeros(n, dtype=np.int64)
  rows = np.arange(n)
  for _ in range(5):
    moved = False
    for l in range(nm):
      want = (U[:, l] < U[rows, lab]) & (lab != l)
      w = want[i] & want[j] & (lab[i] == lab[j])
      cc = _components(n, i[w], j[w]) + 1
      cc[~want] = 0
      sz = np.bincount(cc)
      order = np.argsort(cc, kind="stable")
      start = np.r_[0, np.cumsum(sz)]
      for cl in np.flatnonzero(sz[1:] >= 2) + 1:
        s = order[start[cl]:start[cl + 1]]
        r = z[s[0]]
        cr = oc[nc[r]:nc[r + 1]]
        f = oe[ne[r]:ne[r + 1]]
        loc[cr] = np.arange(len(cr))
        il, jl = loc[i[f]], loc[j[f]]
        Er = lambda mm: (np.sum(U[cr, mm]) + np.sum(model.price(e[f], on[f], mm[il], mm[jl], _nearOf(mm, il, jl, nm))))
        old = lab[cr]
        new = old.copy()
        new[loc[s]] = l
        if Er(new) < Er(old) - 1e-9:
          lab[s] = l
          moved = True
    if not moved:
      break
  return lab, S


__all__ = ["twinCoreNeighbours"]
