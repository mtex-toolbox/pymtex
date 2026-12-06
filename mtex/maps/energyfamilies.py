# step 1 of calcParentFromEnergy: the minimiser of E1 by proposing, expanding and refitting hosts
# (PEARL, Isack and Boykov 2012), MATLAB's private minimizeFamilies
#
#   z, Q, props = minimizeFamilies(model, k, start)          the cover computed
#   z, Q, _ = minimizeFamilies(model, k, start, props)        from the proposals of an earlier pass
#
# A greedy cover of the child grains by area proposes the hosts: a child not yet explained proposes
# the best of its exact hosts on itself and its neighbours, refitted on the children it explains.
# Every proposal is expanded by a minimal cut over its flood, the children reached through children
# within the cap of the host and the ring around them. Then, until E1 stops falling, neighbouring
# regions with hosts within the free zone are joined, the hosts are proposed again, regions split
# from their worst child and every host and its twins expanded; floods that neither overlap nor
# touch share one cut. Children, regions and members count from 0.
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..geometry.kernels import bestDot, qconj, qmul
from .energymodel import _acc, _components
from .kernels import minCut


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


def minimizeFamilies(model, k, z, props=None):
  """the regions z (one per child, from 0) and hosts Q (quaternions) minimising E1 at the scale k
  from the labels z, and the proposals of the cover (seeds, their proposals and hosts); with the
  proposals of an earlier pass given, the cover is not computed"""
  return _Families(model, k, z).run(props)


class _Families:

  def __init__(self, model, k, z):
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
    self.Q = model.cand[first, 0].copy()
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
    # rounds of re-proposal, splits and expansions, a move that raises E1 undone
    for _ in range(8):
      E0 = self.energy()
      self.phase(self.merges)
      self.phase(lambda: self.hosts(2, 2))
      self.phase(self.splits)
      self.phase(self.expansions)
      self.phase(lambda: self.hosts(0, 0))
      if E0 - self.energy() <= 1e-5 * abs(E0):
        break
    return self.z, self.Q, props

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
    """a greedy cover of the children by area; a proposal does not depend on the state, so they are
    computed for the next 64 children at once and kept in the order of the cover; a host within the
    free zone of an earlier one is another seed of that proposal, flooded only to the neighbours of
    its seed"""
    n, a = self.n, self.a
    order = np.argsort(-a, kind="stable")
    done = np.zeros(n, dtype=bool)
    seed, sp, Hp = [], [], np.zeros((0, 4))
    while not done.all():
      rest = np.flatnonzero(~done[order])
      b = order[rest[:64]]
      nb = len(b)
      s = np.r_[b, self.nbr[self.ranges(b)]]
      g = np.r_[np.arange(nb), np.repeat(np.arange(nb), self.ptr[b + 1] - self.ptr[b])]
      cq = self.exact(b)
      h = self.refit(s, g, cq[self.bestHosts(s, g, np.repeat(np.arange(nb), self.nx), cq)])[0]
      nH = len(Hp)
      same = _oriAngle(self.model, h[:, None], np.r_[Hp, h][None]) < self.free
      nw = np.flatnonzero(~same[:, :nH].any(axis=1))
      S, p, dS = self.flood(b[nw], np.arange(len(nw)), h[nw])
      x = dS < self.cap
      cnt = np.bincount(p[x], minlength=len(nw))
      x &= cnt[p] > 1
      h[nw] = self.refit(S[x], p[x], h[nw])[0]
      S, p, dS = self.flood(b[nw], np.arange(len(nw)), h[nw])
      inn = ~np.isin(g, nw)
      S = np.r_[S, s[inn]]
      p = np.r_[nw[p], g[inn]]
      dS = np.r_[dS, self.bestFit(s[inn], g[inn], self.K(h))]
      sel = dS <= self.free
      ex = [S[sel & (p == t)] for t in range(nb)]
      same = _oriAngle(self.model, h[:, None], np.r_[Hp, h][None]) < self.free
      ids = np.r_[np.arange(nH), np.full(nb, -1)]
      for t in range(nb):
        if done[b[t]]:
          continue
        done[ex[t]] = True
        done[b[t]] = True
        cand = np.flatnonzero(same[t] & (ids >= 0))
        if len(cand):
          j = ids[cand[0]]
        else:
          Hp = np.r_[Hp, h[t:t + 1]]
          j = len(Hp) - 1
          ids[nH + t] = j
        seed.append(b[t])
        sp.append(j)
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

  def flood(self, seeds, sp, Hp):
    """the children reached from the seeds of the proposals sp through children within the cap of
    their host, and the ring around them; the proposals in chunks of at most 5e7 marks"""
    n = self.n
    m = max(1, int(5e7 // n))
    if len(Hp) > m:
      inn = sp >= m
      S, p, dS = self.flood(seeds[~inn], sp[~inn], Hp[:m])
      S2, p2, d2 = self.flood(seeds[inn], sp[inn] - m, Hp[m:])
      return np.r_[S, S2], np.r_[p, p2 + m], np.r_[dS, d2]
    key = np.unique(np.asarray(seeds, dtype=np.int64) + n * np.asarray(sp, dtype=np.int64))
    seen = np.zeros(n * len(Hp), dtype=bool)
    seen[key] = True
    Kp = self.K(Hp)
    S, p = key % n, key // n
    dS = self.bestFit(S, p, Kp)
    front = np.flatnonzero(dS < self.cap)
    Ss, ps, ds = [S], [p], [dS]
    total = len(S)
    while len(front):
      Sf, pf = np.concatenate(Ss)[front], np.concatenate(ps)[front]
      new = np.unique(self.nbr[self.ranges(Sf)] + n * np.repeat(pf, self.ptr[Sf + 1] - self.ptr[Sf]))
      new = new[~seen[new]]
      seen[new] = True
      Sn, pn = new % n, new // n
      dn = self.bestFit(Sn, pn, Kp)
      front = total + np.flatnonzero(dn < self.cap)
      total += len(Sn)
      Ss.append(Sn)
      ps.append(pn)
      ds.append(dn)
    return np.concatenate(Ss), np.concatenate(ps), np.concatenate(ds)

  def expand(self, Hp, S, p, dS):
    """every proposal takes the children of its flood on the sink side of a minimal cut, kept where
    E1 falls; floods that neither overlap nor touch share one cut"""
    n, a, P, w = self.n, self.a, self.P, self.w
    # greedy colouring of the floods, the largest first
    nP = len(Hp)
    o = np.argsort(p, kind="stable")
    p, S, dS = p[o], S[o], dS[o]
    bnd = np.r_[0, np.cumsum(np.bincount(p, minlength=nP))]
    big = np.argsort(-np.diff(bnd), kind="stable")
    col = np.zeros(nP, dtype=np.int64)
    claim = np.zeros((n, 1), dtype=bool)
    nc = 0
    for q in big:
      Sq = S[bnd[q]:bnd[q + 1]]
      free = np.flatnonzero(~claim[Sq, :nc].any(axis=0))
      if len(free):
        c = free[0]
      else:
        c = nc
        nc += 1
      if c >= claim.shape[1]:
        claim = np.c_[claim, np.zeros((n, claim.shape[1] + 1), dtype=bool)]
      col[q] = c
      claim[np.r_[Sq, self.nbr[self.ranges(Sq)]], c] = True

    # the floods of one colour after another, pl their proposals numbered within the colour
    R = len(self.Q)
    self.Q = np.r_[self.Q, Hp]
    o = np.argsort(col[p], kind="stable")
    cp, S, p, dS = col[p][o], S[o], p[o], dS[o]
    cb = np.r_[0, np.cumsum(np.bincount(cp, minlength=col.max(initial=-1) + 1))]
    loc = np.full(n, -1)
    for c in range(col.max(initial=-1) + 1):
      sl = slice(cb[c], cb[c + 1])
      Sc, pc = S[sl], p[sl]
      m = len(Sc)
      sw0 = a[Sc] * self.f(dS[sl], Sc)
      _, pl = np.unique(pc, return_inverse=True)
      pl = pl.reshape(-1)
      npc = pl.max(initial=-1) + 1
      E = np.unique(self.eid[self.ranges(Sc)])
      Pe, we = P[E], w[E]
      loc[Sc] = np.arange(m)
      li, lj = loc[Pe[:, 0]], loc[Pe[:, 1]]
      loc[Sc] = -1
      A = we * (self.z[Pe[:, 0]] != self.z[Pe[:, 1]])
      oi, oj, bo = (li >= 0) & (lj < 0), (lj >= 0) & (li < 0), (li >= 0) & (lj >= 0)
      delta = sw0 - self.u[Sc] + _acc(li[oi], we[oi] - A[oi], m) + _acc(lj[oj], we[oj] - A[oj], m)
      # the most a proposal can save is its unary gain and the old cuts within its flood
      gain = _acc(pl, np.maximum(-delta, 0), npc) + _acc(pl[li[bo]], A[bo], npc)
      if not (gain > 1e-6).any():
        continue
      q = delta + _acc(li[bo], we[bo] - A[bo], m) - _acc(lj[bo], we[bo], m)
      T = minCut(q, li[bo], lj[bo], 2 * we[bo] - A[bo])
      # an interior edge is cut when exactly one end moves
      iMoves, jMoves = T[li[bo]], T[lj[bo]]
      change = we[bo] * (iMoves ^ jMoves) - A[bo] * (iMoves | jMoves)
      dE = _acc(pl[T], delta[T], npc) + _acc(pl[li[bo]], change, npc)
      ok = T & (dE[pl] < -1e-6)
      self.z[Sc[ok]] = R + pc[ok]
      self.u[Sc[ok]] = sw0[ok]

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
