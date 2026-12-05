# the child grains, their neighbours and the energies E1 and E2 of calcParentFromEnergy (MATLAB's
# private energyModel of the parentGrainReconstructor)
#
#   model = energyModel(job, freeZone=2*degree, cap=7*degree, boundaryCost=8, twin=CSL(3, job.csParent))
#
# The nodes are the child grains of job.grains, then the retained parent grains; orientations are
# quaternions (n, 4), members and hosts too, numbered from 0 (member 0 the host). Every misfit is
# 2 acos of the largest |dot| over the symmetric images, as MATLAB's angle computes it, so that the
# comparisons with the free zone, the caps and the margins of E1 and E2 fall as in MATLAB.
from __future__ import annotations

import copy

import numpy as np

from ..geometry.kernels import bestDot, qconj, qmul, qrot
from ..geometry.latticetype import latticeType
from ..geometry.miller import Miller
from ..geometry.orientation import orientation
from ..geometry.parent2child import calcVariantId
from ..geometry.standardorientations import mtexEnumeration
from ..geometry.units import degree
from .kernels import fitNumba

SIGMA = 2 * degree


# the angle of the largest |dot| of every q with the images es, (..., 4) against (k, 4)
def _angleTo(q, es):
  return 2 * np.arccos(np.minimum(bestDot(np.ascontiguousarray(q, dtype=float), es)[0], 1))


# the quaternion of every orientation of the parent group closest to the identity, the first image
# on a tie
def _intoCell(q, G):
  k = bestDot(q, qconj(G))[1]
  return qmul(q, G[k])


# the conjugates s t inv(s) of the twins t, distinct up to the symmetry of the host, in the order
# MTEX enumerates the group
def _twinMembers(t, G):
  T = qmul(qmul(G[None, :, :], t[:, None, :]), qconj(G)[None, :, :]).reshape(-1, 4)
  T = T.reshape(len(t), len(G), 4).transpose(1, 0, 2).reshape(-1, 4)
  M = qmul(qconj(T)[:, None, :], T[None, :, :]).reshape(-1, 4)
  same = (np.abs(M @ G.T).max(axis=1) > 1 - 1e-9).reshape(len(T), len(T))
  return T[np.unique(np.argmax(same, axis=0))]


# the largest |dot| of fit without the compiled loops, in blocks of rows
def _fitNumpy(candFR, i, K, g, nearest):
  nm, c = K.shape[1], K.shape[2]
  if g is not None:
    g = np.asarray(g, dtype=np.int64).reshape(-1)
    X = np.zeros((len(i), 1 if nearest else nm))
    for b in range(0, len(i), 192):
      r = slice(b, b + 192)
      Y = np.abs(np.einsum("rvq,rmcq->rmvc", candFR[i[r]], K[g[r]])).max(axis=(2, 3))
      X[r] = Y.max(axis=1, keepdims=True) if nearest else Y
    return X
  nH = K.shape[0]
  X = np.zeros((len(i), nm, nH))
  Kf = K.reshape(-1, 4)
  nb = max(1, int(1e7 // (Kf.size * 6)))
  for b in range(0, len(i), nb):
    r = slice(b, b + nb)
    Y = np.abs(np.einsum("hq,rvq->rvh", Kf, candFR[i[r]]))
    X[r] = Y.reshape(Y.shape[0], Y.shape[1], nH, nm, c).max(axis=(1, 4)).transpose(0, 2, 1)
  return X


# the rows of x accumulated per label, MATLAB's accumarray with a sum
def _acc(label, x, n):
  return np.bincount(label, weights=x, minlength=n)[:n] if len(label) else np.zeros(n)


class energyModel:
  """the energy model of calcParentFromEnergy: the nodes (the child grains, then the retained
  parent grains), their candidate parent orientations, the pairs of neighbouring nodes with
  the length and direction of their common boundary, the members of a host and the energies
  E1 and E2 with their pieces; internal to the reconstruction, MATLAB's private energyModel"""

  def __init__(self, job, twin=None, retained=True, freeZone=2 * degree, cap=7 * degree, twinCap=5 * degree,
               boundaryCost=None, parentSize=None, twinBoundaryCost=None, traceTolerance=20 * degree, lamellaVote=1,
               lamellaMove=True):
    g = job.grains
    isChild = job.isChild
    isRet = job.isParent & bool(retained)
    self.id = np.concatenate([g.id[isChild], g.id[isRet]]).astype(np.int64)
    self.nChild = int(np.count_nonzero(isChild))
    rot = g.meanRotation.data.reshape(-1, 4)
    self.ori = rot[isChild].copy()
    self.oriParent = rot[isRet].copy()
    self.a = np.concatenate([g.numPixel[isChild], g.numPixel[isRet]]).astype(float)
    self.p2c = job.p2c
    self.csParent, self.csChild, self.frame = job.csParent, job.csChild, g.frame
    PV = job.p2c.variants(parent=True).data.reshape(-1, 4)
    self.cand = np.concatenate([qmul(self.ori[:, None, :], PV[None, :, :]),
                                np.broadcast_to(self.oriParent[:, None, :], (len(self.oriParent), len(PV), 4))])
    self.G = mtexEnumeration(job.csParent.sym)
    self.Gc = job.csChild.sym.properGroup().rotations().data.reshape(-1, 4)
    self.candFR = _intoCell(self.cand.reshape(-1, 4), self.G).reshape(self.cand.shape)
    # the images g p2c h of the relationship, against which a misorientation inv(child) parent is measured
    p = job.p2c.data.reshape(1, 4)
    self.imagesP2C = qmul(qmul(self.Gc[:, None, :], p[None]), self.G[None, :, :]).reshape(-1, 4)

    self.freeZone, self.cap, self.twinCap = freeZone, cap, twinCap
    # lambda from the mean parent diameter, h the side of a square of one pixel's area
    uc = np.asarray(job.ebsdPrior.unitCell.data, dtype=float).reshape(-1, 3)[:, :2]
    h = np.sqrt(abs(np.sum(uc[:, 0] * np.roll(uc[:, 1], -1) - uc[:, 1] * np.roll(uc[:, 0], -1))) / 2)
    D = 8 * h / 0.11 if parentSize is None else parentSize
    self.lam = 0.11 * D / h if boundaryCost is None else boundaryCost
    self.twinCost = np.asarray(self.lam * np.array([1 / 32, 1]) if twinBoundaryCost is None else twinBoundaryCost, dtype=float)
    self.traceTol = traceTolerance
    self.vote = lamellaVote
    self.lamellaMove = lamellaMove

    # common boundary of neighbouring nodes
    gB = g.boundary
    loc = np.zeros(int(g.id.max()) + 2, dtype=np.int64)
    loc[self.id] = np.arange(1, len(self.id) + 1)
    gid = np.asarray(gB.grainId, dtype=np.int64)
    ind = np.where(gid > 0, loc[np.minimum(gid, len(loc) - 1)], 0)
    keep = (ind > 0).all(axis=1) & (ind[:, 0] != ind[:, 1])
    self.pairs, ic = np.unique(np.sort(ind[keep], axis=1) - 1, axis=0, return_inverse=True)
    ic = ic.reshape(-1)
    # length and principal direction of the second moments of the segments, as complex numbers x + iy
    V = np.asarray(gB.allV.data, dtype=float).reshape(-1, 3)
    V = V[:, 0] + 1j * V[:, 1]
    V = V[gB.F[keep]]
    c = V.mean(axis=1)
    d = V[:, 0] - V[:, 1]
    w = np.abs(d)
    nP = len(self.pairs)
    length = _acc(ic, w, nP)
    S = lambda v: (_acc(ic, w * v.real, nP) + 1j * _acc(ic, w * v.imag, nP)) / length
    dPos = float(job.ebsdPrior.dPos)
    self.len = length / dPos
    self.dir = np.mod(np.angle(S(c ** 2 + d ** 2 / 12) - S(c) ** 2) / 2, np.pi)
    cen = np.asarray(g.centroid.data, dtype=float).reshape(-1, 3)[:, :2]
    self.cen = np.concatenate([cen[isChild], cen[isRet]]) / dPos

    # the host and the conjugates of the twin distinct up to the symmetry of the host
    t = np.zeros((0, 4)) if twin is None else twin.data.reshape(-1, 4)
    T = _twinMembers(t, self.G) if len(t) else np.zeros((0, 4))
    self.members = np.concatenate([[[1.0, 0, 0, 0]], T])
    ax = T[:, 1:] * np.where(T[:, :1] < 0, -1.0, 1.0)
    self.planes = ax / np.linalg.norm(ax, axis=1, keepdims=True) if len(T) else np.zeros((0, 3))

    # a boundary between a child and a retained grain counts up to five times, as the child fits the
    # retained grain under the OR, falling linearly to once at the cap
    e = np.flatnonzero((self.pairs[:, 0] < self.nChild) & (self.pairs[:, 1] >= self.nChild))
    dR = np.full(len(self.oriParent), np.inf)
    if len(e):
      d = self.misfit(self.pairs[e, 0], self.oriParent[self.pairs[e, 1] - self.nChild]).min(axis=1)
      self.len[e] = self.len[e] * (1 + 4 * np.maximum(0, 1 - d / self.cap))
      np.minimum.at(dR, self.pairs[e, 1] - self.nChild, d)
    # a retained grain without a retained neighbour that no neighbouring child fits within twinCap is
    # misindexed and pays no misfit
    dR[self.pairs[self.pairs[:, 0] >= self.nChild].reshape(-1) - self.nChild] = 0
    self.w = np.concatenate([np.ones(self.nChild, dtype=bool), dR < self.twinCap])

  # ------------------------------------------------------------------ the misfit and its cost

  @property
  def n(self):
    return len(self.a)

  @property
  def nm(self):
    return len(self.members)

  def isC(self, i):
    return np.asarray(i).reshape(-1) < self.nChild

  def _f(self, d, k, cap, i):
    """the cost of the misfits d (rows of the nodes i) at the scale k, capped at cap for a child; a
    retained parent grain pays without free zone and cap, one no neighbour fits pays none"""
    i = np.asarray(i).reshape(-1)
    c = self.isC(i)
    sh = (-1,) + (1,) * (np.ndim(d) - 1)
    x = np.maximum(d - (self.freeZone * k * c).reshape(sh), 0) / (SIGMA * k)
    x = np.where(c.reshape(sh), np.minimum(x ** 2, ((cap - self.freeZone) / SIGMA) ** 2), x ** 2)
    return self.w[i].reshape(sh) * x

  def f(self, d, k, i):
    """the cost of the misfit in E1"""
    return self._f(d, k, self.cap, i)

  def f2(self, d, k, i):
    """the cost of the misfit in E2, capped at twinCap"""
    return self._f(d, k, self.twinCap, i)

  def dist(self, i, Q):
    """the misfit of the nodes i to the parent orientations Q (len(i), m, 4): for a child the angle
    of its misorientation to Q to the relationship, for a retained parent grain its angle to Q"""
    i = np.asarray(i, dtype=np.int64).reshape(-1)
    Q = np.asarray(Q, dtype=float).reshape(len(i), -1, 4)
    D = np.zeros(Q.shape[:2])
    c = i < self.nChild
    if c.any():
      D[c] = _angleTo(qmul(qconj(self.ori[i[c]])[:, None, :], Q[c]), self.imagesP2C)
    if (~c).any():
      D[~c] = _angleTo(qmul(qconj(self.oriParent[i[~c] - self.nChild])[:, None, :], Q[~c]), self.G)
    return D

  def memberOf(self, H):
    """the members h t of the hosts H, (len(H), nm, 4)"""
    return qmul(np.asarray(H, dtype=float).reshape(-1, 1, 4), self.members[None])

  def misfit(self, i, H):
    """the misfit of the nodes i to the members of the hosts H, one host per node"""
    return self.dist(i, self.memberOf(H))

  def copies(self, H, cap):
    """the symmetric copies h t s of the members of the hosts H that may come within cap of a
    candidate in the fundamental region, the cell of the identity: angle(h t s, id) at most 2 cap
    above the smallest; padded to one number c for all members, (len(H), nm, c, 4)"""
    M = self.memberOf(H)
    d = np.abs(M @ qconj(self.G).T)
    order = np.argsort(-d, axis=2, kind="stable")
    d = np.take_along_axis(d, order, axis=2)
    limit = np.arccos(np.minimum(d[:, :, 0], 1)) + cap + 5e-10
    near = (d >= np.cos(limit)[:, :, None]) | (limit >= np.pi / 2)[:, :, None]
    c = max(1, int(near.sum(axis=2).max(initial=1)))
    return qmul(M[:, :, None, :], self.G[order[:, :, :c]])

  def fit(self, i, K, g=None, nearest=False):
    """the misfit of the children i to the members of the hosts of the copies K, exact below the
    cap of K: with g, to the members of each child's own host g, (len(i), nm), or the smallest of
    them with nearest; without, to every host, (len(i), nm, len(K))"""
    i = np.asarray(i, dtype=np.int64).reshape(-1)
    X = fitNumba(self.candFR, i, K, g, nearest)
    if X is None:
      X = _fitNumpy(self.candFR, i, K, g, nearest)
    return 2 * np.arccos(np.minimum(X, 1))

  # ------------------------------------------------------------------ the energies

  def E1(self, z, H, k):
    """[E1, fidelity, boundary length] of the regions z with hosts H"""
    n = len(z)
    fid = np.sum(self.a * self.f(self.misfit(np.arange(n), H[z]).min(axis=1), k, np.arange(n)))
    L = np.sum(self.len[z[self.pairs[:, 0]] != z[self.pairs[:, 1]]])
    return fid + self.lam * L, fid, L

  def E2(self, z, H, m, k):
    """[E2, fidelity, boundary cost] of the members m (0 the host) of the regions z"""
    U = self.unary2(z, H, k)[0]
    fid = np.sum(U[np.arange(len(z)), m])
    e = np.flatnonzero(z[self.pairs[:, 0]] == z[self.pairs[:, 1]])
    i, j = self.pairs[e, 0], self.pairs[e, 1]
    bnd = np.sum(self.price(e, self.onTrace(e, H[z[i]]), m[i], m[j]))
    return fid + bnd, fid, bnd

  def price(self, e, on, mi, mj, near=None):
    """boundary cost of the pairs e on the members mi, mj: host and twin t along the trace of plane t
    at the lower twinBoundaryCost, any other pair of different members at the higher, off the trace
    halved where near says the twin side lies near a core of twin t (near[:, t, 0] of the second
    child, [:, t, 1] of the first)"""
    mi, mj = np.asarray(mi), np.asarray(mj)
    t = np.maximum(mi, mj) - 1
    ht = np.flatnonzero((np.minimum(mi, mj) == 0) & (t >= 0))
    c = np.full(len(e), self.twinCost[1])
    onx = on[ht, t[ht]]
    c[ht] = np.where(onx, self.twinCost[0], self.twinCost[1])
    if near is not None:
      h = ~onx & near[ht, t[ht], (mi[ht] > 0).astype(int)]
      c[ht[h]] = c[ht[h]] / 2
    return self.len[e] * c * (mi != mj)

  def onTrace(self, e, H):
    """whether the pairs e run within traceTol of the trace of a twin plane of their host H inclined
    by 25 degree or more to the section, (len(e), twins)"""
    H = np.asarray(H, dtype=float).reshape(-1, 4)
    if len(self.planes) == 0:
      return np.zeros((len(H), 0), dtype=bool)
    nrm = qrot(H[:, None, :], self.planes[None, :, :])
    trace = np.arctan2(nrm[..., 0], -nrm[..., 1])
    return ((np.abs(np.mod(trace - self.dir[e][:, None] + np.pi / 2, np.pi) - np.pi / 2) <= self.traceTol)
            & (np.hypot(nrm[..., 0], nrm[..., 1]) >= np.sin(25 * degree)))

  def scale(self, z, H):
    """the scale k: the area weighted median misfit, over 1.6 degree, of the children of the parents
    holding three packets or more, each with a tenth of the area; three variants where the
    relationship has no packets, a {111} plane of a cubic parent on a {110} plane of a cubic child;
    retained parent grains do not count, and a median beyond the cap measures nothing"""
    nC = self.nChild
    z, a = z[:nC], self.a[:nC]
    D = self.misfit(np.arange(nC), H[z])
    m = np.argmin(D, axis=1)
    d = D[np.arange(nC), m]
    par = orientation._fromRotation(qmul(H[z], self.members[m]), (self.csParent, self.frame))
    chi = orientation._fromRotation(self.ori, (self.csChild, self.frame))
    if self.csParent.lattice == latticeType.cubic and self.csChild.lattice == latticeType.cubic:
      h1 = Miller([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]], self.csParent)
      g = np.asarray(calcVariantId(par, chi, self.p2c, packet=(h1, Miller(1, 0, 1, self.csChild)))[1])
    else:
      g = np.asarray(calcVariantId(par, chi, self.p2c)[0])
    _, parent = np.unique(np.c_[z, m], axis=0, return_inverse=True)
    parent = parent.reshape(-1)
    g = g.astype(np.int64) - 1
    W = np.zeros((parent.max(initial=-1) + 1, g.max(initial=-1) + 1))
    np.add.at(W, (parent, g), a)
    well = (np.sum(W >= 0.1 * W.sum(axis=1, keepdims=True), axis=1) >= 3)[parent]
    o = np.argsort(d[well], kind="stable")
    d, cs = d[well][o], np.cumsum(a[well][o])
    # a median beyond the cap, of children that fit no member, measures nothing
    k = d[np.argmax(cs >= cs[-1] / 2)] / (1.6 * degree) if len(cs) else np.nan
    return np.nan if k > self.cap / (1.6 * degree) else k

  def refit(self, i, g, Q, k):
    """the hosts Q of the groups g of the children i refitted, and their fidelity: a host is the area
    weighted mean of the votes of its children, kept while the fidelity falls; a child votes for the
    host that puts a member onto its nearest candidate"""
    i, g = np.asarray(i, dtype=np.int64), np.asarray(g, dtype=np.int64)
    Q = np.array(Q, dtype=float).reshape(-1, 4)
    a, cap, nm = self.a, self.cap * k, self.nm
    f = lambda d, i: self.f(d, k, i)
    K = self.copies(Q, cap)
    D = self.fit(i, K, g)
    F = _acc(g, a[i] * f(D.min(axis=1), i), len(Q))
    act = np.flatnonzero(F > 1e-9)
    loc = np.full(len(Q), -1)
    K = K[act]
    for _ in range(5):
      if len(act) == 0:
        break
      loc[act] = np.arange(len(act))
      r = np.flatnonzero(loc[g] >= 0)
      ir, gr, Qa = i[r], loc[g[r]], Q[act]
      # the candidate nearest a copy x of a member votes for cand inv(x) host
      m = np.argmin(D[r], axis=1)
      d = D[r, m]
      x = K[gr, m]
      X = np.abs(np.einsum("rvq,rcq->rvc", self.candFR[ir], x)).reshape(len(ir), -1)
      j = np.argmax(X, axis=1)
      jv, jc = np.divmod(j, x.shape[1])
      x = x[np.arange(len(ir)), jc]
      y = self.candFR[ir, jv]
      Qg = Qa[gr]
      vote = qmul(qmul(y, qconj(x)), Qg)
      wv = a[ir] * (d < cap) * np.sign(np.sum(vote * Qg, axis=1))
      S = np.stack([_acc(gr, wv * vote[:, q], len(act)) for q in range(4)], axis=1)
      with np.errstate(invalid="ignore", divide="ignore"):
        Q2 = S / np.linalg.norm(S, axis=1, keepdims=True)
      K = self.copies(Q2, cap)
      D2 = self.fit(ir, K, gr)
      F2 = _acc(gr, a[ir] * f(D2.min(axis=1), ir), len(act))
      on = (_acc(gr, (wv != 0).astype(float), len(act)) > 0) & (F2 < F[act] - 1e-9)
      Q[act[on]], F[act[on]] = Q2[on], F2[on]
      sel = on[gr]
      D[r[sel]] = D2[sel]
      loc[act] = -1
      act, K = act[on], K[on]
    return Q, F

  def join(self, z, H, pr, k, better):
    """the fidelity of the union of the regions pr[:, 0] and pr[:, 1] of every pair under the
    better of their hosts or a refit from the better (better True) or the larger one, and that host"""
    nq, a, cap = len(pr), self.a, self.cap * k
    zo = np.argsort(z, kind="stable")
    rp = np.concatenate([[0], np.cumsum(np.bincount(z, minlength=len(H)))])
    rl = np.concatenate([pr[:, 0], pr[:, 1]])
    ln = rp[rl + 1] - rp[rl]
    i = zo[np.arange(ln.sum()) + np.repeat(rp[rl] - np.concatenate([[0], np.cumsum(ln)[:-1]]), ln)]
    g = np.repeat(np.concatenate([np.arange(nq), np.arange(nq)]), ln)
    qa, qb = H[pr[:, 0]], H[pr[:, 1]]
    fid = lambda q: _acc(g, a[i] * self.f(self.fit(i, self.copies(q, cap), g).min(axis=1), k, i), nq)
    F2 = np.c_[fid(qa), fid(qb)]
    if better:
      sw = F2[:, 1] < F2[:, 0]
    else:
      ar = _acc(z, a[:len(z)], len(H))
      sw = ar[pr[:, 1]] > ar[pr[:, 0]]
    q0 = np.where(sw[:, None], qb, qa)
    qr, Fr = self.refit(i, g, q0, k)
    A = np.c_[F2, Fr]
    b = np.argmin(A, axis=1)
    Hu = np.stack([qa, qb, qr], axis=1)[np.arange(nq), b]
    return A[np.arange(nq), b], Hu

  def unary2(self, z, H, k):
    """the cost a_i f(d) of every child on every member in E2 with the lamella vote, and the misfits:
    a child within the free zone of the host and beyond the cap of twin m, or the reverse, votes for
    its member at the children of its region, weighted by a Gaussian of their displacement, 6 s
    along and 0.8 s across the trace of plane m, s the square root of the median child area; where
    host and twin m both lie within 3 degree k and the plane is inclined by 25 degree or more to the
    section, the cost of twin m changes by -vote a_i (N_twin - N_host) / (1 + N_twin + N_host)"""
    from scipy.spatial import cKDTree
    n = len(z)
    D = self.misfit(np.arange(n), H[z])
    U = self.a[:, None] * self.f2(D, k, np.arange(n))
    if self.vote == 0 or D.shape[1] == 1:
      return U, D
    s = np.sqrt(np.median(self.a))
    c = self.cen
    free, cap = self.freeZone * k, self.twinCap * k
    # the neighbours within 15 s, nearest first
    tree = cKDTree(c)
    nb = tree.query_ball_point(c, 15 * s)
    cnt = np.array([len(x) for x in nb])
    i = np.repeat(np.arange(n), cnt)
    j = np.concatenate([np.asarray(x, dtype=np.int64) for x in nb]) if n else np.zeros(0, np.int64)
    dd = np.sum((c[j] - c[i]) ** 2, axis=1)
    o = np.lexsort((dd, i))
    i, j = i[o], j[o]
    inn = (z[i] == z[j]) & (i != j)
    i, j = i[inn], j[inn]
    dv = c[j] - c[i]
    for m in range(1, D.shape[1]):
      v = qrot(H[z], self.planes[m - 1][None, :])
      t = np.arctan2(v[:, 0], -v[:, 1])[i]
      G = np.exp(-(dv[:, 0] * np.cos(t) + dv[:, 1] * np.sin(t)) ** 2 / (2 * (6 * s) ** 2)
                 - (dv[:, 0] * np.sin(t) - dv[:, 1] * np.cos(t)) ** 2 / (2 * (0.8 * s) ** 2))
      Nt = _acc(i, G * ((D[j, m] <= free) & (D[j, 0] >= cap)), n)
      Nh = _acc(i, G * ((D[j, 0] <= free) & (D[j, m] >= cap)), n)
      on = (D[:, 0] < 3 * degree * k) & (D[:, m] < 3 * degree * k) & (np.hypot(v[:, 0], v[:, 1]) >= np.sin(25 * degree))
      U[:, m] = U[:, m] - self.vote * self.a * on * (Nt - Nh) / (1 + Nt + Nh)
    return U, D

  def margins(self, z, H, lab, k):
    """per child the margins of the two steps and the possible-twin flag: the rise of E1 when it alone
    moves to its best neighbouring region (move) and the lowest when two regions it borders join,
    per length (boundary); the rise of E2 when its domain takes its best other member (domain);
    and whether it is a possible twin (possibleTwin); both E1 margins with the cap of E2"""
    m2 = _withCap(self)
    n, a, P = len(z), m2.a, m2.pairs
    w = m2.lam * m2.len
    f = lambda d, i: m2.f(d, k, i)
    fi = a * f(m2.misfit(np.arange(n), H[z]).min(axis=1), np.arange(n))
    inn = z[P[:, 0]] == z[P[:, 1]]
    o = np.flatnonzero(~inn)
    # step 1: a child alone into its best neighbouring region, bounded by its boundary inside its region
    Ls = _acc(np.concatenate([P[inn, 0], P[inn, 1]]), np.concatenate([w[inn], w[inn]]), n)
    move = Ls - fi
    boundary = np.full(n, np.inf)
    if len(o):
      cr, ic = np.unique(np.r_[np.c_[P[o, 0], z[P[o, 1]]], np.c_[P[o, 1], z[P[o, 0]]]], axis=0, return_inverse=True)
      ic = ic.reshape(-1)
      Lc = _acc(ic, np.concatenate([w[o], w[o]]), len(cr))
      dE = a[cr[:, 0]] * f(m2.misfit(cr[:, 0], H[cr[:, 1]]).min(axis=1), cr[:, 0]) - fi[cr[:, 0]] + Ls[cr[:, 0]] - Lc
      best = np.full(n, np.inf)
      np.minimum.at(best, cr[:, 0], dE)
      move = np.minimum(move, best)
      # step 1: two neighbouring regions joined, per length of their boundary, the lowest a child borders
      pr, ip = np.unique(np.sort(np.c_[z[P[o, 0]], z[P[o, 1]]], axis=1), axis=0, return_inverse=True)
      ip = ip.reshape(-1)
      Lp = _acc(ip, m2.len[o], len(pr))
      F0 = _acc(z, fi, len(H))
      mm = (m2.join(z, H, pr, k, True)[0] - F0[pr[:, 0]] - F0[pr[:, 1]] - m2.lam * Lp) / Lp
      np.minimum.at(boundary, np.concatenate([P[o, 0], P[o, 1]]), np.concatenate([mm[ip], mm[ip]]))

    # step 2: domains, connected children of one region on one member, each to its best other member
    U = m2.unary2(z, H, k)[0]
    nm = U.shape[1]
    e = np.flatnonzero(inn)
    i, j = P[e, 0], P[e, 1]
    li, lj = lab[i], lab[j]
    on = m2.onTrace(e, H[z[i]])
    V = lambda x, y: m2.price(e, on, np.broadcast_to(x, i.shape), np.broadcast_to(y, j.shape))
    V0 = V(li, lj)
    same = li == lj
    d = _components(n, i[same], j[same])
    x = d[i] != d[j]
    T = U - U[np.arange(n), lab][:, None]
    if x.any():
      for l in range(nm):
        Ai = V(l, lj) - V0
        Aj = V(li, l) - V0
        T[:, l] += _acc(i[x], Ai[x], n) + _acc(j[x], Aj[x], n)
    nd = d.max(initial=-1) + 1
    Dm = np.stack([_acc(d, T[:, l], nd) for l in range(nm)], axis=1)
    Dm[d, lab] = np.inf
    domain = Dm[d].min(axis=1)

    # possible twin: on the host, in a connected set preferring twin m whose gain is 0.4 to 1 of the
    # price of turning the set to m
    possibleTwin = np.zeros(n, dtype=bool)
    for l in range(1, nm):
      pf = (lab == 0) & (U[:, l] < U[:, 0])
      if not pf.any():
        continue
      kk = pf[i] & pf[j]
      cc = _components(n, i[kk], j[kk]) + 1
      cc[~pf] = 0
      nc = cc.max(initial=0)
      Gn = _acc(cc[pf] - 1, U[pf, 0] - U[pf, l], nc)
      out = cc[i] != cc[j]
      si, sj = out & (cc[i] > 0), out & (cc[j] > 0)
      Vi = V(l, lj) - V(0, lj)
      Vj = V(li, l) - V(li, 0)
      pr2 = _acc(np.concatenate([cc[i[si]], cc[j[sj]]]) - 1, np.concatenate([Vi[si], Vj[sj]]), nc)
      r = np.full(nc, np.inf)
      r[pr2 > 0] = Gn[pr2 > 0] / pr2[pr2 > 0]
      rc = np.zeros(n)
      rc[pf] = r[cc[pf] - 1]
      possibleTwin |= pf & (rc >= 0.4) & (rc < 1)
    return dict(move=move, boundary=boundary, domain=domain, possibleTwin=possibleTwin)

# the model with the cap of E2 in E1 as well, which the reliability is calibrated with
def _withCap(model):
  m2 = copy.copy(model)
  m2.cap = model.twinCap
  return m2


# the connected components of a graph on n nodes, numbered by their smallest node from 0, as
# MATLAB's conncomp numbers them
def _components(n, i, j):
  from scipy.sparse import coo_matrix
  from scipy.sparse.csgraph import connected_components
  A = coo_matrix((np.ones(len(i)), (np.asarray(i), np.asarray(j))), shape=(n, n))
  lab = connected_components(A, directed=False)[1]
  _, first, inv = np.unique(lab, return_index=True, return_inverse=True)
  rank = np.empty(len(first), dtype=np.int64)
  rank[np.argsort(first, kind="stable")] = np.arange(len(first))
  return rank[inv.reshape(-1)]


__all__ = []
