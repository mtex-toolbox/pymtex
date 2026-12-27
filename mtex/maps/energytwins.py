# step 2 of calcParentFromRegionEnergy: the minimiser of E2 by expansion moves, then single child
# moves (Boykov, Veksler, Zabih 2001), MATLAB's private minimizeTwins
#
#   lab, S = minimizeTwins(model, z, H, k)
#
# Every expansion move is one minimal cut over all children; a move term that is not submodular is
# truncated. The single child moves run by colour classes of the neighbour graph until none lowers
# E2. Members count from 0, the host.
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .energymodel import _acc
from .kernels import minCut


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


def minimizeTwins(model, z, H, k):
  """the member of every child (0 the host) minimising E2 for the regions z with hosts H at the scale
  k, and the state calcTwinPixels starts from: the unary U, the misfits D2 to the members Q (regions
  x members), the hosts H and the pairs e of model.pairs inside a region; None without twins"""
  n = len(z)
  if model.nm == 1:
    return np.zeros(n, dtype=np.int64), None
  U, D = model.unary2(z, H, k)
  P = model.pairs
  e = np.flatnonzero(z[P[:, 0]] == z[P[:, 1]])
  i, j = P[e, 0], P[e, 1]
  on = model.onTrace(e, H[z[i]])
  bc = lambda x: np.broadcast_to(x, i.shape)
  lab = _solve(U, lambda li, lj: model.price(e, on, bc(li), bc(lj)), i, j, _colouring(n, i, j))
  return lab, SimpleNamespace(U=U, D2=D, Q=model.memberOf(H), H=H, e=e)


__all__ = []
