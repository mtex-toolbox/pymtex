# step 1 of calcParentFromRegionEnergy: the minimiser of E1 by proposing, expanding and refitting hosts
# (PEARL, Isack and Boykov 2012), MATLAB's private minimizeFamilies
#
#   z, Q, props = minimizeFamilies(model, k, start)          the cover computed
#   z, Q, _ = minimizeFamilies(model, k, start, props)        from the proposals of an earlier pass
#   z, Q, _ = minimizeFamilies(model, k, z, H=Q)              the rich list from the regions z, hosts Q
#
# A greedy cover of the child grains by area proposes the hosts: a child not yet explained proposes
# the best of its exact hosts on itself and its neighbours, refitted on the children it explains.
# Every proposal is expanded by a minimal cut over its flood, the children reached through children
# within the cap of the host and the ring around them. Then, until E1 stops falling, neighbouring
# regions with hosts within the free zone are joined, the hosts are proposed again, regions split
# from their worst child and every host and its twins expanded; floods that neither overlap nor
# touch share one cut. The rich list proposes every exact host that fits a neighbour within the free
# zone, one per half degree, each also moved by one vote of the children its flood reaches within the
# cap and flooded anew from them, a flood passing 400 children dropped; in its rounds every region
# takes the best exact host of its children nearest its host. Children, regions and members count
# from 0.
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..geometry.kernels import bestDot, qconj, qmul
from .energymodel import _acc, _components, _intoCell
from .kernels import expandFloods, floodColours


# the angle between parent orientations p and q, broadcast, up to the symmetry of the parent
def _oriAngle(model, p, q):
  p, q = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(q, dtype=float))
  return 2 * np.arccos(np.minimum(bestDot(np.ascontiguousarray(qmul(qconj(q), p)), model.G)[0], 1))


# the rank of every element within its group g by ascending key, from 1
def _rankIn(g, key):
  o = np.lexsort((key, g))
  gs = g[o]
  fst = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
  rk = np.empty(len(g), dtype=np.int64)
  rk[o] = np.arange(len(g)) - np.repeat(fst, np.diff(np.r_[fst, len(g)])) + 1
  return rk


# MATLAB's nextpow2
def _nextpow2(x):
  if x == 0:
    return 0
  fr, p = np.frexp(abs(x))
  return int(p - (fr == 0.5))


# a tolerance under which two fidelities are equal: candidates of mathematically equal fidelity, such
# as a host and its twin explaining the same children, differ only by rounding
def _tie(F):
  return 1e-9 * (np.abs(F) + 1)


# the position of the lowest F of every group cg, in the order of the groups; the first of the
# candidates tied with it
def _firstPerGroup(cg, F):
  if len(cg) == 0:
    return np.zeros(0, dtype=np.int64)
  G = cg.max() + 1
  low = np.full(G, np.inf)
  np.minimum.at(low, cg, F)
  tied = F <= low[cg] + np.where(np.isfinite(low[cg]), _tie(low[cg]), 0)
  first = np.full(G, len(cg))
  np.minimum.at(first, cg[tied], np.flatnonzero(tied))
  return first[first < len(cg)]


def minimizeFamilies(model, k, z, props=None, H=None):
  """the regions z (one per child, from 0) and hosts Q (quaternions) minimising E1 at the scale k
  from the labels z, and the proposals of the cover (seeds, their proposals and hosts); with the
  proposals of an earlier pass given, the cover is not computed; with the hosts H of the regions z,
  the rich list from them"""
  F = _Families(model, k, z, H)
  if H is None:
    return F.run(props)
  F.richList()
  return F.z, F.Q, props


# the positions of the hosts Q not within tol of an earlier one in the cell of the identity, and the
# kept position every host goes to
def _dedupe(model, Q, tol):
  from scipy.spatial import cKDTree
  c = _intoCell(Q, model.G)
  c = c * np.where(c[:, :1] < 0, -1, 1)
  tree, to = cKDTree(c), np.full(len(c), -1)
  for i in range(len(c)):
    if to[i] < 0:
      b = np.asarray(tree.query_ball_point(c[i], 2 * np.sin(tol / 4)), dtype=np.int64)
      to[b[to[b] < 0]] = i
  keep = np.flatnonzero(to == np.arange(len(c)))
  return keep, np.searchsorted(keep, to)


class _Families:

  def __init__(self, model, k, z, Q=None):
    self.model, self.k = model, k
    n = self.n = model.n
    self.a, P = model.a, model.pairs
    self.P = P
    self.w = model.lam * model.len
    self.cap, self.free = model.cap * k, model.freeZone * k
    self.nm, self.nc = model.nm, model.cand.shape[1]
    self.nx = self.nm * self.nc
    # neighbours and the pairs to them as compressed rows
    nbr = np.r_[P[:, 1], P[:, 0]]
    ord_ = np.argsort(np.r_[P[:, 0], P[:, 1]], kind="stable")
    nI = np.r_[P[:, 0], P[:, 1]][ord_]
    self.nbr = nbr[ord_]
    self.eid = np.r_[np.arange(len(P)), np.arange(len(P))][ord_]
    self.ptr = np.r_[0, np.cumsum(np.bincount(nI, minlength=n))]
    _, first, z = np.unique(z, return_index=True, return_inverse=True)
    self.z = z.reshape(-1).astype(np.int64)
    self.Q = model.cand[first, 0].copy() if Q is None else np.array(Q, dtype=float).reshape(-1, 4)
    self.seenHosts, self.splitKey, self.splitHost = set(), {}, []
    self.u = self.a * self.f(self.bestFit(np.arange(n), self.z, self.K(self.Q)), np.arange(n))

  def f(self, d, i):
    return self.model.f(d, self.k, i)

  def K(self, Q):
    return self.model.copies(Q, self.cap)

  def bestFit(self, i, g, Kq):
    """the smallest misfit of each child to a member of its host"""
    return self.model.fit(i, Kq, g, nearest=True)[:, 0]

  def refit(self, i, g, Q):
    return self.model.refit(i, g, Q, self.k)

  def run(self, props):
    if props is None:
      props = SimpleNamespace(**dict(zip(("seed", "sp", "host"), self.proposals())))
    self.expandFrom(props.seed, props.sp, props.host)
    self.hosts(0, 0)
    self.rounds(lambda: self.hosts(2, 2))
    return self.z, self.Q, props

  def rounds(self, propose):
    """rounds of re-proposal, splits and expansions, a move that raises E1 undone"""
    for _ in range(8):
      E0 = self.energy()
      self.phase(self.merges)
      self.phase(propose)
      self.phase(self.splits)
      self.phase(self.expansions)
      self.phase(lambda: self.hosts(0, 0))
      if E0 - self.energy() <= 1e-5 * abs(E0):
        break

  def richList(self, L=400, tol=0.5 * np.pi / 180):
    """the exact hosts that fit a neighbour within the free zone, one per tol, and each of them moved
    by one vote of the children its flood reaches within the cap and flooded from them, expanded
    together, a proposal whose flood passes L children dropped; then the rounds with hostNear"""
    self.phase(lambda: self.hostNear(128))
    src, X = self.pool()
    kk = _dedupe(self.model, X, tol)[0]
    Hk, seeds, sp = X[kk], src[kk], np.arange(len(kk))
    S, p, dS = self.flood(seeds, sp, Hk, L)
    c = dS < self.cap
    Hv = self.model.voteOnce(S[c], p[c], Hk, self.k)
    kv, to = _dedupe(self.model, Hv, tol)
    key = np.unique(to[np.r_[sp, p[c]]] * self.n + np.r_[seeds, S[c]])
    S2, p2, d2 = self.flood(key % self.n, key // self.n, Hv[kv], L)
    self.expand(np.r_[Hk, Hv[kv]], np.r_[S, S2], np.r_[p, len(Hk) + p2], np.r_[dS, d2])
    self.compact()
    self.hosts(0, 0)
    self.rounds(lambda: self.hostNear(128))

  def pool(self):
    """the exact hosts that fit a neighbour within the free zone, and their children: the exact host
    ori_i R_a fits the neighbour j where inv(ori_i) ori_j lies within the free zone of R_a g inv(R_b)
    for g in the symmetry of the parent, one ball search for every pair of neighbouring children; a
    retained parent grain and its neighbours with all their exact hosts"""
    from scipy.spatial import cKDTree
    m, nx, P = self.model, self.nx, self.P
    R = qmul(qconj(m.ori[0])[None], self.exact(np.zeros(1, dtype=np.int64)))
    T = qmul(qmul(R[:, None, None], m.G[None, :, None]), qconj(R)[None, None]).reshape(-1, 4)
    cc = (P < m.nChild).all(axis=1)
    i, j = P[cc, 0], P[cc, 1]
    M = qmul(qconj(m.ori[i]), m.ori[j])
    hit = cKDTree(np.r_[T, -T]).query_ball_point(M * np.where(M[:, :1] < 0, -1, 1), 2 * np.sin(1.02 * self.free / 4))
    e = np.repeat(np.arange(len(i)), [len(h) for h in hit])
    t = np.fromiter((x for h in hit for x in h), dtype=np.int64, count=len(e)) % len(T)
    ret = np.unique(P[~cc])
    key = np.unique(np.r_[i[e] * nx + t // (len(m.G) * nx), j[e] * nx + t % nx,
                          (ret[:, None] * nx + np.arange(nx)).ravel()])
    src = key // nx
    u = np.unique(src)
    X = self.exact(u)[np.searchsorted(u, src) * nx + key % nx]
    xc = np.repeat(np.arange(len(key)), self.ptr[src + 1] - self.ptr[src])
    ok = np.bincount(xc, self.bestFit(self.nbr[self.ranges(src)], xc, self.K(X)) < self.free, len(key)) > 0
    return src[ok], X[ok]

  def hostNear(self, M):
    """every region takes the best of the exact hosts of its children, of each child the one nearest
    the host of the region, refitted, where its fidelity falls; in a region of more than M children
    from every ceil(size/M)-th child only"""
    z, n, nx, R = self.z, self.n, self.nx, len(self.Q)
    cnt = np.bincount(z, minlength=R)
    r = np.flatnonzero((_rankIn(z, np.arange(n)) - 1) % np.ceil(cnt / M).astype(np.int64)[z] == 0)
    X = self.exact(r)
    d = _oriAngle(self.model, X, np.repeat(self.Q[z[r]], nx, axis=0)).reshape(len(r), nx)
    j = np.argmin(d, axis=1)
    c = np.flatnonzero(d[np.arange(len(r)), j] < self.cap)
    cq, c = X[c * nx + j[c]], r[c]
    r = np.arange(n)
    best = self.bestHosts(r, z, z[c], cq)
    h = np.flatnonzero(best[:R] >= 0)
    Qb = self.Q.copy()
    Qb[h] = cq[best[h]]
    Qb, Fb = self.refit(r, z, Qb)
    better = Fb < _acc(z, self.u, R) - 1e-9
    self.Q[better] = Qb[better]
    c = np.flatnonzero(better[z])
    self.u[c] = self.a[c] * self.f(self.bestFit(c, z[c], self.K(self.Q)), c)

  def energy(self):
    return np.sum(self.u) + np.sum(self.w[self.z[self.P[:, 0]] != self.z[self.P[:, 1]]])

  def phase(self, move):
    z0, Q0, u0, Ep = self.z.copy(), self.Q.copy(), self.u.copy(), self.energy()
    move()
    if self.energy() > Ep + 1e-6:
      self.z, self.Q, self.u = z0, Q0, u0

  def ranges(self, v):
    """the positions in nbr of the neighbours of the children v"""
    ln = self.ptr[v + 1] - self.ptr[v]
    return np.arange(ln.sum()) + np.repeat(self.ptr[v] - np.r_[0, np.cumsum(ln)[:-1]], ln)

  def exact(self, i):
    """the hosts under which the children i fit exactly, nx per child, the candidates fastest"""
    m = self.model
    return qmul(m.cand[i][:, None, :, :], qconj(m.members)[None, :, None, :]).reshape(-1, 4)

  def compact(self):
    """the regions as connected components, every host kept"""
    z, P = self.z, self.P
    e = z[P[:, 0]] == z[P[:, 1]]
    c = _components(self.n, P[e, 0], P[e, 1])
    _, fst = np.unique(c, return_index=True)
    self.Q = self.Q[z[fst]]
    self.z = c

  def proposals(self):
    """a greedy cover of the children by area; the hosts of the next 64 children are proposed at once
    and flooded one after another, a child only when no flood before has reached it within the cap; a
    child reached within the cap but not within the free zone proposes its host without a flood when
    the host lies more than twice the cap from the one that reached it, so that a region is flooded
    once and a child of another parent still proposes; a host within the free zone of an earlier one
    is another seed of that proposal, flooded only to the neighbours of its seed"""
    n, a, one = self.n, self.a, np.zeros(1, dtype=np.int64)
    order = np.argsort(-a, kind="stable")
    done = np.zeros(n, dtype=bool)
    by = np.full(n, -1)
    seed, sp, Hp = [], [], np.zeros((0, 4))
    while not done.all():
      rest = np.flatnonzero(~done[order])
      b = order[rest[:64]]
      nb = len(b)
      s = np.r_[b, self.nbr[self.ranges(b)]]
      g = np.r_[np.arange(nb), np.repeat(np.arange(nb), self.ptr[b + 1] - self.ptr[b])]
      cq = self.exact(b)
      h = self.refit(s, g, cq[self.bestHosts(s, g, np.repeat(np.arange(nb), self.nx), cq)])[0]
      nw = ~(_oriAngle(self.model, h[:, None], Hp[None]) < self.free).any(axis=1)
      for t in range(nb):
        if done[b[t]] or by[b[t]] >= 0 and _oriAngle(self.model, h[t], Hp[by[b[t]]]) < 2 * self.cap:
          done[b[t]] = True
          continue
        if nw[t] and by[b[t]] < 0:
          S, _, dS = self.flood(b[t:t + 1], one, h[t:t + 1])
          if (x := dS < self.cap).sum() > 1:
            h[t] = self.refit(S[x], np.zeros(x.sum(), dtype=np.int64), h[t:t + 1])[0][0]
          S, _, dS = self.flood(b[t:t + 1], one, h[t:t + 1])
        else:
          S = s[g == t]
          dS = self.bestFit(S, np.zeros(len(S), dtype=np.int64), self.K(h[t:t + 1]))
        j = np.flatnonzero(_oriAngle(self.model, h[t], Hp) < self.free)[:1]
        if not len(j):
          Hp = np.r_[Hp, h[t:t + 1]]
          j = [len(Hp) - 1]
        r = S[dS < self.cap]
        by[r[by[r] < 0]] = j[0]
        done[S[dS <= self.free]] = True
        done[b[t]] = True
        seed.append(b[t])
        sp.append(j[0])
    return np.array(seed, dtype=np.int64), np.array(sp, dtype=np.int64), Hp

  def expandFrom(self, seeds, sp, Hp):
    """the proposals Hp flooded from the seeds of the proposals sp and expanded"""
    S, p, dS = self.flood(seeds, sp, Hp)
    self.expand(Hp, S, p, dS)
    self.compact()

  def bestHosts(self, i, g, cg, cq):
    """the best candidate host of every group, screened on its two and ten largest children: for
    the groups g of the children i, the candidates cq of the groups cg; the position in cq, -1 none"""
    G = int(max(g.max(initial=-1), cg.max(initial=-1))) + 1
    best = np.full(G, -1, dtype=np.int64)
    if len(i) == 0 or len(cg) == 0:
      return best
    a = self.a
    Kq = self.K(cq)
    rk = _rankIn(g, -a[i])
    go = np.argsort(g, kind="stable")

    def fidPairs(rm, cm):
      # the fidelity of the candidates cm on the children rm of their group
      F = np.zeros(len(cg))
      if not rm.any() or not cm.any():
        return F
      ci = np.flatnonzero(cm)
      rows = go[rm[go]]
      rg = np.r_[0, np.cumsum(np.bincount(g[rows], minlength=G))]
      cnt = rg[cg[ci] + 1] - rg[cg[ci]]
      x = rows[np.arange(cnt.sum()) + np.repeat(rg[cg[ci]] - np.r_[0, np.cumsum(cnt)[:-1]], cnt)]
      y = np.repeat(ci, cnt)
      return _acc(y, a[i[x]] * self.f(self.bestFit(i[x], y, Kq), i[x]), len(cg))

    def screen(rows, candidates):
      # score the largest children and take the full cost of their best candidate as an upper bound
      F = fidPairs(rows, candidates)
      F[~candidates] = np.inf
      j = _firstPerGroup(cg, F)
      full = F + fidPairs(~rows, np.isin(np.arange(len(cg)), j))
      bound = np.zeros(G)
      bound[cg[j]] = full[j]
      return F, j, bound

    partial, _, bound = screen(rk <= 2, np.ones(len(cg), dtype=bool))
    in1 = rk <= 10
    F1, j, Fb = screen(in1, partial <= bound[cg] + 1e-9 * (bound[cg] + 1))
    best[cg[j]] = j
    keep = F1 < Fb[cg] - _tie(Fb[cg])
    keep[j] = False
    # candidates whose fidelity on the next largest children already exceeds the bound dropped
    Fp = F1.copy()
    lim = Fb[cg] + 1e-9 * (Fb[cg] + 1)
    for e in range(0, _nextpow2(rk.max() / 10) - 1):
      lo = 10 * 2 ** e
      Fp = Fp + fidPairs((rk > lo) & (rk <= 2 * lo), keep)
      keep &= Fp <= lim
    F3 = F1 + fidPairs(~in1, keep)
    keep = np.flatnonzero(keep & (F3 < Fb[cg] - _tie(Fb[cg])))
    o = keep[_firstPerGroup(cg[keep], F3[keep])]
    best[cg[o]] = o
    return best

  def flood(self, seeds, sp, Hp, L=np.inf):
    """the children reached from the seeds of the proposals sp through children within the cap of
    their host, and the ring around them, a proposal whose flood passes L children dropped; the
    proposals in chunks of at most 5e7 marks"""
    m = max(1, int(5e7 // self.n))
    out = []
    for b in range(0, max(len(Hp), 1), m):
      on = (sp >= b) & (sp < b + m)
      S, p, dS = self.floodChunk(seeds[on], sp[on] - b, Hp[b:b + m], L)
      out.append((S, p + b, dS))
    return tuple(np.concatenate(x) for x in zip(*out))

  def floodChunk(self, seeds, sp, Hp, L):
    n = self.n
    key = np.unique(np.asarray(seeds, dtype=np.int64) + n * np.asarray(sp, dtype=np.int64))
    seen = np.zeros(n * len(Hp), dtype=bool)
    seen[key] = True
    Kp = self.K(Hp)
    S, p = key % n, key // n
    dS = self.bestFit(S, p, Kp)
    Ss, ps, ds, cnt = [S], [p], [dS], np.zeros(len(Hp), dtype=np.int64)
    # the children of the last ring within the cap spread to their neighbours not yet seen
    while (f := dS < self.cap).any():
      new = self.nbr[self.ranges(S[f])] + n * np.repeat(p[f], self.ptr[S[f] + 1] - self.ptr[S[f]])
      new = np.unique(new[~seen[new]])
      seen[new] = True
      S, p = new % n, new // n
      cnt += np.bincount(p, minlength=len(Hp))
      S, p = S[cnt[p] <= L], p[cnt[p] <= L]
      dS = self.bestFit(S, p, Kp)
      Ss.append(S)
      ps.append(p)
      ds.append(dS)
    S, p, dS = np.concatenate(Ss), np.concatenate(ps), np.concatenate(ds)
    return S[cnt[p] <= L], p[cnt[p] <= L], dS[cnt[p] <= L]

  def expand(self, Hp, S, p, dS):
    """every proposal takes the children of its flood on the sink side of a minimal cut, kept where
    E1 falls; floods that neither overlap nor touch share one cut"""
    n, a, P, w = self.n, self.a, self.P, self.w
    # greedy colouring of the floods, the largest first
    nP = len(Hp)
    o = np.argsort(p, kind="stable")
    p, S, dS = p[o], S[o], dS[o]
    bnd = np.r_[0, np.cumsum(np.bincount(p, minlength=nP))]
    col = floodColours(S, bnd, np.argsort(-np.diff(bnd), kind="stable"), self.nbr, self.ptr, n)

    # the floods of one colour after another
    R = len(self.Q)
    self.Q = np.r_[self.Q, Hp]
    o = np.argsort(col[p], kind="stable")
    S, p, dS = S[o], p[o], dS[o]
    cb = np.r_[0, np.cumsum(np.bincount(col[p], minlength=col.max(initial=-1) + 1))]
    self.z, self.u = expandFloods(cb, S, p, a[S] * self.f(dS, S), self.nbr, self.ptr, self.eid, P, w, self.z, self.u,
                                  R)

  def hosts(self, nTop, nWorst):
    """every host against the exact hosts of the nTop largest and nWorst worst children of its
    region, the best refitted; single children take an exact host; a region whose members and host
    gave no better host before is skipped"""
    z, a = self.z, self.a
    R = len(self.Q)
    cnt = np.bincount(z, minlength=R)
    F = _acc(z, self.u, R)
    one = np.flatnonzero((cnt[z] == 1) & (self.u > 0))
    self.Q[z[one]] = self.model.cand[one, 0]
    self.u[one] = 0
    r0 = np.flatnonzero((cnt > 1) & (F > 1e-9))
    key = self.regionKeys(r0, (nTop, nWorst))
    new = np.array([kk not in self.seenHosts for kk in key], dtype=bool)
    if not new.any():
      return
    act = np.zeros(R, dtype=bool)
    act[r0[new]] = True
    i = np.flatnonzero(act[z])
    g = z[i]
    Qb = self.Q.copy()
    if nTop or nWorst:
      pay = i[self.u[i] > 0]
      pick = np.r_[self.top(i, -a[i], nTop), self.top(pay, -self.u[pay], nWorst)]
      reg = np.unique(g)
      cq = np.r_[self.Q[reg], self.exact(pick)]
      cg = np.r_[reg, np.repeat(z[pick], self.nx)]
      best = self.bestHosts(i, g, cg, cq)
      Qb[reg] = cq[best[reg]]
    Qb, Fb = self.refit(i, g, Qb)
    better = (Fb < F - 1e-9) & act
    self.Q[better] = Qb[better]
    r = np.flatnonzero(better[z])
    if len(r):
      self.u[r] = a[r] * self.f(self.bestFit(r, z[r], self.K(self.Q)), r)
    self.seenHosts.update(kk for kk, nw, bt in zip(key, new, better[r0]) if nw and not bt)

  def regionKeys(self, r, tag):
    """the members and the host of every region r, and tag, as one key each"""
    order = np.argsort(self.z, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(self.z, minlength=len(self.Q)))]
    head = np.asarray(tag, dtype=float).tobytes()
    return [head + self.Q[j].tobytes() + order[bounds[j]:bounds[j + 1]].astype(np.int32).tobytes() for j in r]

  def top(self, i, key, num):
    """the num children of every region with the smallest key"""
    return i[_rankIn(self.z[i], key) <= num]

  def merges(self):
    """neighbouring regions whose hosts lie within the free zone, host to host or to a twin, joined
    under the better of the two hosts or a refit on the union where E1 falls, closest pairs first"""
    z, P, Q = self.z, self.P, self.Q
    e = z[P[:, 0]] != z[P[:, 1]]
    pr, ic = np.unique(np.sort(np.c_[z[P[e, 0]], z[P[e, 1]]], axis=1), axis=0, return_inverse=True)
    ic = ic.reshape(-1)
    d = np.full(len(pr), np.inf)
    for m in range(self.nm):
      d = np.minimum(d, _oriAngle(self.model, qmul(Q[pr[:, 0]], self.model.members[m][None]), Q[pr[:, 1]]))
    c = np.flatnonzero(d < self.free)
    c = c[np.argsort(d[c], kind="stable")]
    if len(c) == 0:
      return
    # the union under the better host or a refit from the host of the larger region
    Fu, Hu = self.model.join(z, Q, pr[c], self.k, False)
    Fz = _acc(z, self.u, len(Q))
    L = _acc(ic, self.w[e], len(pr))
    dE = Fu - Fz[pr[c, 0]] - Fz[pr[c, 1]] - L[c]
    # the pairs in order, each region once
    used = np.zeros(len(Q), dtype=bool)
    to = np.arange(len(Q))
    for q in np.flatnonzero(dE < -1e-9):
      A, B = pr[c[q], 0], pr[c[q], 1]
      if used[A] or used[B]:
        continue
      used[[A, B]] = True
      to[B] = A
      self.Q[A] = Hu[q]
    self.z = to[z]
    r = np.flatnonzero(used[self.z])
    self.u[r] = self.a[r] * self.f(self.bestFit(r, self.z[r], self.K(self.Q)), r)
    self.compact()

  def splits(self):
    """from the worst child of every region a host fitted to the children that pay, remembered by
    the members and the host of the region"""
    z = self.z
    cnt = np.bincount(z, minlength=len(self.Q))
    pay = np.flatnonzero((self.u > 0) & (cnt[z] > 1))
    if len(pay) == 0:
      return
    wst = self.top(pay, -self.u[pay], 1)
    key = self.regionKeys(z[wst], ())
    new = np.array([kk not in self.splitKey for kk in key], dtype=bool)
    if new.any():
      wn = wst[new]
      pay = pay[np.isin(z[pay], z[wn])]
      cq = self.exact(wn)
      cg = np.repeat(z[wn], self.nx)
      hs = self.Q.copy()
      best = self.bestHosts(pay, z[pay], cg, cq)
      hs[z[wn]] = cq[best[z[wn]]]
      ex = pay[self.bestFit(pay, z[pay], self.K(hs)) < self.cap]
      hs = self.refit(ex, z[ex], hs)[0]
      for kk, h in zip([kk for kk, nw in zip(key, new) if nw], hs[z[wn]]):
        self.splitKey.setdefault(kk, len(self.splitHost))
        self.splitHost.append(h)
    at = np.array([self.splitKey[kk] for kk in key])
    self.expandFrom(wst, np.arange(len(wst)), np.asarray(self.splitHost)[at])

  def expansions(self):
    """every host and the twins of the hosts of regions of two children or more"""
    z, n = self.z, self.n
    R = len(self.Q)
    cnt = np.bincount(z, minlength=R)
    multi = np.flatnonzero(cnt > 1)
    nt = self.nm - 1
    tw = qmul(self.Q[multi][:, None, :], self.model.members[1:][None]).reshape(-1, 4)
    mloc = np.full(R, -1)
    mloc[multi] = np.arange(len(multi))
    ci = np.flatnonzero(mloc[z] >= 0)
    seeds = np.r_[np.arange(n), np.tile(ci, nt)]
    sp = np.r_[z, R + nt * np.tile(mloc[z[ci]], nt) + np.repeat(np.arange(nt), len(ci))]
    self.expandFrom(seeds, sp, np.r_[self.Q, tw])
    self.hosts(0, 0)


__all__ = []
