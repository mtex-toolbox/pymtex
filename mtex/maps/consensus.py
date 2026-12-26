# parent orientations by the agreement of neighbouring child grains, the minimisation behind
# parentGrainReconstructor.calcParentFromNeighborEnergy (MATLAB's calcParentFromNeighborEnergy)
#
#   E = sum_ij l_ij (1 - exp(-w(P_i, P_j)^2 / sigma^2))
#
# over the candidates P_i of every grain, by mean field annealing with the support along chains of
# agreeing candidates, then the parent field, and with a twin the regions of one host with the
# member of every grain. The nodes are the child grains, then the retained parent grains; a
# candidate is node g, column u, row g * nv + u of the agreement matrix.
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from ..geometry.kernels import bestDot, qconj, qmul, qrot
from ..geometry.units import degree
from .kernels import agreementNumba


def consensusPairs(grains, ids):
  """the pairs of the nodes ids (numbered from 0) sharing a boundary in grains, the length of the
  common boundary and its principal direction in [0, pi), from the second moments of its segments"""
  gB = grains.boundary
  loc = np.zeros(int(max(grains.id.max(), ids.max())) + 2, dtype=np.int64)
  loc[ids] = np.arange(1, len(ids) + 1)
  gid = np.asarray(gB.grainId, dtype=np.int64)
  ind = np.where(gid > 0, loc[np.minimum(gid, len(loc) - 1)], 0)
  keep = (ind > 0).all(axis=1) & (ind[:, 0] != ind[:, 1])
  pairs, ic = np.unique(np.sort(ind[keep], axis=1) - 1, axis=0, return_inverse=True)
  ic = ic.reshape(-1)
  V = np.asarray(gB.allV.data, dtype=float).reshape(-1, 3)
  V = (V[:, 0] + 1j * V[:, 1])[gB.F[keep]]
  mid, d = V.mean(axis=1), V[:, 0] - V[:, 1]
  w = np.abs(d)
  length = np.bincount(ic, weights=w, minlength=len(pairs))
  mom = lambda v: (np.bincount(ic, w * v.real, len(pairs)) + 1j * np.bincount(ic, w * v.imag, len(pairs))) / length
  direction = np.mod(np.angle(mom(mid ** 2 + d ** 2 / 12) - mom(mid) ** 2) / 2, np.pi)
  return pairs, length, direction


def twinConjugates(t, G):
  """the twins s t inv(s) of the parent, distinct up to its symmetry G, (m, 4)"""
  T = qmul(qmul(G[:, None, :], np.asarray(t, dtype=float).reshape(1, -1, 4)), qconj(G)[:, None, :]).reshape(-1, 4)
  M = qmul(qconj(T)[:, None, :], T[None, :, :]).reshape(-1, 4)
  same = (np.abs(M @ G.T).max(axis=1) > 1 - 1e-9).reshape(len(T), len(T))
  return T[np.unique(np.argmax(same, axis=0))]


# per row the largest |cos| of the half angle between p and q s over the symmetries s, and that s
def _aligned(p, q, G):
  return bestDot(qmul(qconj(q), p), G)


# q s on the side of p
def _turned(q, s, p):
  r = qmul(q, s)
  return r * np.sign(np.sum(r * p, axis=1))[:, None]


# the largest |<A_u T_m, B_v s>| over the symmetries s, (nr, nT, nv, nv), T[0] the identity, and the
# first s that gives it; the compiled loop of kernels.py, NaN where a candidate is
def _agreements(A, B, G, T):
  out = agreementNumba(A, B, G, T)
  if out is not None:
    return out
  nr, nv, ns = A.shape[0], A.shape[1], len(G)
  Bt = qmul(B[:, :, None, :], G[None, None, :, :]).reshape(nr, nv * ns, 4).transpose(0, 2, 1)
  with np.errstate(invalid="ignore"):
    Y = np.stack([np.abs(qmul(A, t) @ Bt).reshape(nr, nv, nv, ns) for t in T], axis=1)
  return Y.max(axis=4), np.nan_to_num(Y, nan=0).argmax(axis=4)


def agreementMatrix(Q, pairs, length, direction, G, sigma, T=np.zeros((0, 4)), twinWeight=0.25,
                    traceTolerance=20 * degree, block=2000):
  """the agreement l exp(-w^2 / sigma^2) of every two candidates Q (n, nv, 4) of neighbouring nodes,
  kept within 3 sigma, and with the twins T where the boundary runs along the trace of the twin
  plane inclined by 25 degree or more to the section, by twinWeight; sparse (n nv, n nv)"""
  n, nv = Q.shape[:2]
  ax = T[:, 1:] / np.linalg.norm(T[:, 1:], axis=1, keepdims=True) if len(T) else np.zeros((0, 3))
  TT = np.r_[[[1.0, 0, 0, 0]], np.reshape(T, (-1, 4))]
  cut = np.cos(1.5 * sigma)
  I, J, K = [], [], []
  for b in range(0, len(pairs), block):
    r = np.arange(b, min(b + block, len(pairs)))
    A1, B1 = Q[pairs[r, 0]], Q[pairs[r, 1]]
    X, SX = _agreements(A1, B1, G, TT)
    for m in range(len(TT)):
      with np.errstate(invalid="ignore"):
        e, u, v = np.nonzero(X[:, m] > cut)
      factor = 1.0
      if m > 0:
        # a candidate and the twin of another, on the trace of the twin plane, its normal the mean of
        # what the two candidates give
        n1 = qrot(A1[e, u], ax[m - 1])
        n2 = qrot(qmul(B1[e, v], G[SX[e, m, u, v]]), ax[m - 1])
        nrm = (n1 + np.sign(np.sum(n1 * n2, axis=1))[:, None] * n2) / 2
        tr = np.arctan2(nrm[:, 0], -nrm[:, 1])
        on = (np.abs(np.mod(tr - direction[r[e]] + np.pi / 2, np.pi) - np.pi / 2) <= traceTolerance) & \
          (np.hypot(nrm[:, 0], nrm[:, 1]) >= np.sin(25 * degree))
        e, u, v, factor = e[on], u[on], v[on], twinWeight
      I.append(pairs[r[e], 0] * nv + u)
      J.append(pairs[r[e], 1] * nv + v)
      K.append(factor * length[r[e]] * np.exp(-(2 * np.arccos(np.minimum(X[e, m, u, v], 1)) / sigma) ** 2))
  I, J, K = np.concatenate(I), np.concatenate(J), np.concatenate(K)
  return sparse.csr_matrix((np.r_[K, K], (np.r_[I, J], np.r_[J, I])), shape=(n * nv, n * nv))


def consensus(Q, nChild, pairs, length, direction, G, sigma=5 * degree, T=np.zeros((0, 4)), chain=1, depth=2,
              variant=False, fieldRounds=10, ownWeight=0.1, **twinOptions):
  """the parent orientation (n, 4) of every node and its agreement: the candidate each child grain
  takes by mean field annealing of the consensus energy, or with variant=False the parent field
  around it; Q (n, nv, 4) the candidates, a retained grain its orientation in column 0"""
  n, nv = Q.shape[:2]
  A = agreementMatrix(Q, pairs, length, direction, G, sigma, T, **twinOptions)
  L = np.bincount(np.r_[pairs[:, 0], pairs[:, 1]], weights=np.r_[length, length], minlength=n)
  L[L == 0] = 1
  Ah = lambda h: (A @ h.reshape(-1)).reshape(n, nv) / L[:, None]

  # mean field annealing from equal weights, the support through chains of agreeing candidates
  free = np.arange(n) < nChild
  q = np.full((n, nv), 1 / nv)
  q[~free] = 0
  q[~free, 0] = 1
  for beta in [0.5, 1, 2, 4, 8, 16, 32, 64, 64, 64, 64]:
    h = q
    for _ in range(depth):
      h = q + chain * Ah(h)
    s = Ah(h)[free]
    e = np.exp(beta * (s - s.max(axis=1, keepdims=True)))
    q[free] = e / e.sum(axis=1, keepdims=True)
  x = np.argmax(q, axis=1)
  hot = np.zeros((n, nv))
  hot[np.arange(n), x] = 1
  agreement = (A @ hot.reshape(-1)).reshape(n, nv)[np.arange(n), x] / L
  p = Q[np.arange(n), x]

  # the parent field, the retained grains keep their orientation
  if not variant and len(pairs):
    i, j = pairs[:, 0], pairs[:, 1]
    w, sj = _aligned(p[i], p[j], G)
    si = _aligned(p[j], p[i], G)[1]
    k = (length * np.exp(-(2 * np.arccos(np.minimum(w, 1)) / sigma) ** 2))[:, None]
    u = p.copy()
    for _ in range(fieldRounds):
      m = ownWeight * L[:, None] * p
      np.add.at(m, i, k * _turned(u[j], G[sj], p[i]))
      np.add.at(m, j, k * _turned(u[i], G[si], p[j]))
      u[free] = m[free] / np.linalg.norm(m[free], axis=1, keepdims=True)
    p = u
  return p, agreement, x


# the components of the graph of n nodes and the edges (i, j), numbered by their first node
def _components(n, i, j):
  return connected_components(sparse.coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)[1]


def regionMembers(u, pairs, w, a, M, G, tol):
  """the regions z of the nodes whose parent orientations u (n, 4) are members M (nm, 4) of one host,
  the member lab of every node (0 the host), its host h = u inv(M[lab]) and the host H of every
  region: from the largest node of the largest set of one orientation outwards, a node takes the
  member of the host of the neighbour it is reached from that lies within tol of its orientation,
  along the longest boundary w first; a node no member reaches opens a new region with its own
  orientation as host"""
  n, nm = len(u), len(M)
  i, j = pairs[:, 0], pairs[:, 1]
  c = np.stack([_aligned(qmul(u[i], M[m]), u[j], G)[0] for m in range(nm)])
  cut = np.cos(tol / 2)
  rel, same = c.max(axis=0) > cut, c[0] > cut
  comp = _components(n, i[rel], j[rel])
  one = _components(n, i[same], j[same])
  A = np.bincount(one, weights=a)[one]
  src, dst, wt = np.r_[i[rel], j[rel]], np.r_[j[rel], i[rel]], np.r_[w[rel], w[rel]]
  live = np.ones(len(src), dtype=bool)
  z = np.full(n, -1, dtype=np.int64)
  lab = np.full(n, -1, dtype=np.int64)
  h = np.full((n, 4), np.nan)
  H = []
  while True:
    f = np.flatnonzero(live & (lab[src] >= 0) & (lab[dst] < 0))
    if len(f) == 0:
      # the largest node left of every component opens a region as its host
      un = np.flatnonzero(lab < 0)
      if len(un) == 0:
        break
      o = np.lexsort((-a[un], -A[un], comp[un]))
      s = un[o[np.r_[True, np.diff(comp[un[o]]) != 0]]]
      z[s] = len(H) + np.arange(len(s))
      lab[s] = 0
      h[s] = u[s]
      H.extend(u[s])
      continue
    es, ed = src[f], dst[f]
    best = np.zeros(len(f))
    bm = np.zeros(len(f), dtype=np.int64)
    bs = np.zeros(len(f), dtype=np.int64)
    for m in range(nm):
      cm, sm = _aligned(qmul(h[es], M[m]), u[ed], G)
      up = cm > best
      best[up], bm[up], bs[up] = cm[up], m, sm[up]
    ok = best > cut
    live[f[~ok]] = False
    f, es, ed, bm, bs = f[ok], es[ok], ed[ok], bm[ok], bs[ok]
    o = np.argsort(-wt[f], kind="stable")
    d, first = np.unique(ed[o], return_index=True)
    o = o[first]
    lab[d] = bm[o]
    z[d] = z[es[o]]
    h[d] = qmul(qmul(u[d], G[bs[o]]), qconj(M[bm[o]]))
  return z, lab, h, np.array(H).reshape(-1, 4)
