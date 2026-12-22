# the pixel step of calcParentFromConsensus(pixel=True), a prototype (MATLAB feature/parentConsensus
# 71548328f): host or twin refined pixel by pixel on the parent field, through the energy model and
# the pixel step of calcParentFromEnergy
#
# The grains whose parent orientations agree or are twins of one host form a region; a walk from its
# largest grain gives every grain its member, the host or one of its twins, and its own host, its
# parent orientation turned back from its member. minimizePixels then gives every pixel a member of
# the host of its grain at the misfit of the pixel to that member, or with shortest=True at no cost
# any member within the tolerance that its grain or a neighbour in the region carries. A boundary
# between two grains of a region whose hosts differ by more than the tolerance is one of two parents
# and costs nothing.
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..geometry.kernels import qconj, qmul
from ..geometry.orientation import orientation
from .consensus import _aligned
from .energymodel import energyModel
from .energypixels import minimizePixels

_MODEL = ("freeZone", "cap", "twinCap", "boundaryCost", "parentSize", "twinBoundaryCost", "traceTolerance", "lamellaVote",
          "lamellaMove")
_PIXEL = ("pixelSupport", "pixelRounds", "pixelMisfit", "pixelRadius", "pixelStencil", "pixelTrace", "pixelBetween",
          "pixelIsland", "pixelCore")


# the components of the graph of n nodes and the edges (i, j), numbered by their first node
def _components(n, i, j):
  return connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)[1]


def regionMembers(u, pairs, w, a, M, G, tol):
  """the regions z of the nodes whose parent orientations u (n, 4) are members M (nm, 4) of one host,
  the member lab of every node (0 the host) and its host h = u inv(M[lab]): from the largest node of
  the largest set of one orientation outwards, a node takes the member of the host of the neighbour
  it is reached from that lies within tol of its orientation, along the longest boundary w first; a
  node no member reaches opens a new region"""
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
  nz = 0
  while True:
    f = np.flatnonzero(live & (lab[src] >= 0) & (lab[dst] < 0))
    if len(f) == 0:
      # the largest node left of every component opens a region as its host
      un = np.flatnonzero(lab < 0)
      if len(un) == 0:
        break
      o = np.lexsort((-a[un], -A[un], comp[un]))
      s = un[o[np.r_[True, np.diff(comp[un[o]]) != 0]]]
      z[s] = nz + np.arange(len(s))
      nz += len(s)
      lab[s] = 0
      h[s] = u[s]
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
  return z, lab, h


def consensusPixels(job, p, pairs, length, G, sigma, twin, retained=True, scale=1, shortest=False, **options):
  """host or twin of every pixel from the parent orientations p (n, 4) of the nodes of
  calcParentFromConsensus (the child grains, then the retained parent grains) and their pairs with
  the length of their common boundary, from the misfit of the pixels or, with shortest, as the
  shortest twin boundaries among the members within sigma that a child grain or a neighbour in its
  region carries; the members, the pixel parents and the regions in job.familyModel, which
  calcParentEBSD reads"""
  unknown = set(options) - set(_MODEL) - set(_PIXEL)
  if unknown:
    raise TypeError(f"calcParentFromConsensus got the unknown options {sorted(unknown)}")
  model = energyModel(job, twin=twin, retained=retained, **{k: v for k, v in options.items() if k in _MODEL})
  if not np.array_equal(model.pairs, pairs):
    raise ValueError("the energy model pairs other grains than the consensus")
  z, member, h = regionMembers(p, pairs, length, model.a, model.members, G, sigma)
  n = len(z)
  # neighbours in a region whose hosts agree, the others are of two parents
  e = np.flatnonzero(z[pairs[:, 0]] == z[pairs[:, 1]])
  e = e[_aligned(h[pairs[e, 0]], h[pairs[e, 1]], G)[0] > np.cos(sigma / 2)]
  # the misfit of every grain to the members of its host
  Q = model.memberOf(h)
  D2 = model.dist(np.arange(n), Q)
  S = SimpleNamespace(H=h, Q=Q, e=e, D2=D2, on=model.onTrace(e, h[pairs[e, 0]]), U=model.a[:, None] * model.f2(D2, scale, np.arange(n)))
  if shortest:
    # free are the members within sigma that the grain or a neighbour carries, the others excluded
    own = np.arange(model.nm) == member[:, None]
    near = np.zeros_like(own)
    np.logical_or.at(near, pairs[e], own[pairs[e, ::-1]])
    S.U = 1e3 * model.a[:, None] * ~(own | near & (D2 < sigma) & model.isC(np.arange(n))[:, None])
    options |= dict(pixelMisfit=0, pixelSupport=0, pixelRounds=1, pixelIsland=0, pixelCore=0)
  pm, info = minimizePixels(job, model, z, member, S, scale, **{k: v for k, v in options.items() if k in _PIXEL})
  use = pm >= 0
  parent = np.full((len(pm), 4), np.nan)
  parent[use] = qmul(h[info.child[use]], model.members[pm[use]])
  return SimpleNamespace(model=model, pixelParent=orientation._fromRotation(parent, (job.csParent, job.ebsdPrior.frame)),
                         pixelMember=pm + 1, pixelFamily=np.where(use, z[np.maximum(info.child, 0)] + 1, 0),
                         pixelTwinId=np.where(use, pm, np.nan), z=z, member=member, nChild=model.nChild, k=scale, pixelInfo=info)
