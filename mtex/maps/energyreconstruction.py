# the region energy of parent grains and the pixel step of both energies (MATLAB's
# calcParentFromRegionEnergy, calcTwinPixels, calcEnergyReliability, calcParentGrainsPixel of
# parentGrainReconstructor)
#
#   job.calcParentFromRegionEnergy(twin=CSL(3, job.csParent))     regions with one host each
#   job.calcTwinPixels()                                           host or twin per pixel
#   job.calcEnergyReliability(); grains, ebsd = job.calcParentGrainsPixel()
#
# The region energy partitions the child grains into families by minimising E1 (energyfamilies.py)
# and gives every child grain a member of its family, the host or a twin, by minimising E2
# (energytwins.py); calcTwinPixels refines the members of either energy pixel by pixel
# (energypixels.py); energymodel.py holds the energies. Members count from 0 internally;
# job.familyId counts the families from 1, 0 none, and job.grains.twinId is 0 for the host, 1 to t
# the twin on that plane, above t a twin of a twin.
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..geometry.install import install
from ..geometry.kernels import bestDot, qconj, qmul
from ..geometry.orientation import orientation
from ..geometry.standardorientations import mtexEnumeration
from ..geometry.units import degree
from .consensus import _aligned
from .energyfamilies import minimizeFamilies
from .energymodel import _acc, _angleTo, energyModel, twinMembers
from .energypixels import minimizePixels
from .energytwins import minimizeTwins
from .reconstruction import parentGrainReconstructor


# the position of the reference nearest every orientation q of the parent group G, (n, 4) against
# (n, m, 4), the first on a tie
def _nearest(q, refs, G):
  d = bestDot(np.ascontiguousarray(qmul(qconj(refs), q[:, None, :])), G)[0]
  return np.argmax(d, axis=1)


def calcParentFromRegionEnergy(job, twin=None, boundaryCost=8, freeZone=2 * degree, cap=6.25, scale=None,
                               traceWeight=1 / 32, traceTolerance=20 * degree, retained=True, localHost=False,
                               verbose=True):
  """parent orientations by regions of child grains with one host each; MATLAB's
  calcParentFromRegionEnergy

    job.calcParentFromRegionEnergy()                                    # regions with one host
    job.calcParentFromRegionEnergy(twin=CSL(3, job.csParent))           # annealing twins of austenite
    job.calcParentFromRegionEnergy(twin=CSL(3, job.csParent)); job.calcTwinPixels()  # host or twin per pixel
    job.calcParentFromRegionEnergy(boundaryCost=3)                      # parent grains small in steps of the map
    job.calcParentFromRegionEnergy(localHost=True)                      # parent orientations varying in a family

  Partitions the child grains into families, connected regions with one host orientation each, by
  minimising the region energy E1 = sum_i a_i f_k(d_i) + lambda L: a_i the area of child grain i in
  pixels, d_i its misfit to the nearest of the host of its family and the twins of the host, L the
  length of the boundary between families in units of the step, measured on job.grains as given, so
  smooth the grains first, and f_k(d) = min((max(d - freeZone k, 0) / (2 degree k))^2, cap).

  A measured parent grain without a neighbouring parent grain that no neighbouring child grain fits
  within 5 degree under the relationship, directly or as a twin, is taken as misindexed: it becomes
  notIndexed in job.grains and in the parent map. The other parent grains of the map take part as
  grains whose only candidate parent orientation is their own: their misfit is the angle to the
  nearest member of the host, priced by f_k without its free zone and its cap. They keep their
  orientation and only take a family and a member.

  The boundary cost lambda is set by hand; the default 8 is too high only where the parent grains are
  small in steps of the map, a hint is 8 D / 140, D the area weighted mean equivalent circle diameter
  of the parent grains including their twins, in steps, from a first reconstruction. The scale k is
  the area weighted median misfit, over 1.6 degree, of the child grains of the parents holding three
  packets or more, none where that median lies beyond the cap or over fewer than five parents.
  Starting at k = 1 it is measured at the minimum and the energy minimised again, from the hosts of
  the first pass, until it moves by less than 0.03, at most four times, within the bounds the passes
  set; k does not fall below 1, and a measured k further on in the direction of the last move, by
  more than that move and more than 0.02, ends the loop.

  With a twin, every child grain then takes a member of its family, the host or a twin, by
  minimising E2 = sum_i a_i f_k(d_i) + sum_ij l_ij lambda_ij, d_i the misfit to the member,
  lambda_ij traceWeight lambda for a host-twin boundary within traceTolerance of the trace of a
  plane inclined by 25 degree or more to the section, lambda otherwise. The host of a family
  becomes its member of most area. calcTwinPixels then chooses between host and twin pixel by
  pixel.

  Every child grain is transformed to its member of the host of its family. With localHost it is
  the host as the grains of the family around it see it, for parent grains whose orientation varies
  by more than a few degree: a mean over the family around the child grain. Every grain of the
  family enters with the one of its candidate parents within 7.5 k degree of its member at which
  the candidates of the other grains of the family around it lie densest, turned back to the host;
  a grain within 3 s, s = 4 sqrt(median child area), counts by its area times a Gaussian of width s
  of its distance, in the density each of its candidates also by a Gaussian of 4 degree of its
  angle. mergeSimilar merges them into domains.

  Input
    job - parentGrainReconstructor
  Output
    job.grains - the child grains transformed to parent grains, with twinId: 0 the host, 1 to t the
        twin on that plane, above t a twin of a twin, NaN outside the families
    job.familyId - the family of every grain of job.grains, from 1, 0 for none
    job.familyHost - orientation, the host of every family
    job.familyScale - the scale k
    job.familyTwin - the twin
    job.familyModel - the families and members calcTwinPixels and calcEnergyReliability start from
  Keywords
    twin - orientation, the twin as a misorientation of the parent, none by default
    boundaryCost - lambda (8)
    freeZone - the misfit that costs nothing at k = 1 (2 degree)
    cap - the largest cost of a misfit, reached at freeZone + 2 degree sqrt(cap) for k = 1 (6.25)
    scale - fix the scale k instead of measuring it
    traceWeight - the cost of a host-twin boundary along the trace, relative to lambda (1/32)
    traceTolerance - the largest angle between a boundary and the trace of the twin plane (20 degree)
    retained - whether the parent grains of the map take part (True)
    localHost - the parent orientation varies within a family, see above
    verbose - report the scale of every pass
  References
    H. Isack, Y. Boykov, Energy-based geometric multi-model fitting, International Journal of
        Computer Vision 97 (2012) 123-147
    Y. Boykov, O. Veksler, R. Zabih, Fast approximate energy minimization via graph cuts, IEEE
        Transactions on Pattern Analysis and Machine Intelligence 23 (2001) 1222-1239
  See also
    parentGrainReconstructor.calcParentFromNeighborEnergy, parentGrainReconstructor.calcTwinPixels,
    parentGrainReconstructor.mergeSimilar, parentGrainReconstructor.calcEnergyReliability"""
  job._excludeMisindexed(twin)
  model = energyModel(job, twin=twin, retained=retained, freeZone=freeZone, cap=cap, boundaryCost=boundaryCost,
                      traceWeight=traceWeight, traceTolerance=traceTolerance)
  z, H, k = _families(model, scale, verbose)

  # host and twins, the member holding the most area becomes the host
  member, S2 = minimizeTwins(model, z, H, k)
  nC, nm = model.nChild, model.nm
  node = job.grains.id2ind(model.id)
  fm = SimpleNamespace(model=model, z=z, H=H, member=member, k=k, S2=S2)

  # the members and their twin ids relative to the member of most area
  members = model.memberOf(H)
  W = np.zeros((len(H), nm))
  np.add.at(W, (z, member), model.a)
  H = members[np.arange(len(H)), np.argmax(W, axis=1)]
  refs = qmul(H[:, None, :], twinMembers(twin, model.G)[1][None])
  twinId = np.stack([_nearest(members[:, m], refs, model.G) for m in range(nm)], axis=1)

  # the host of every grain, with localHost as the grains of its family around it see it
  host = _localHosts(model, z, member, members[z, member], k) if localHost else members[z, 0]

  # every child grain to its member of its host
  job._setGrains(node[:nC], qmul(host[:nC], model.members[member[:nC]]), job.parentPhaseId)
  tw = np.full(job.grains.size, np.nan)
  tw[node] = twinId[z, member]
  job.grains.twinId = tw
  job.familyId = np.zeros(job.grains.size, dtype=np.int64)
  job.familyId[node] = z + 1
  job.familyHost = orientation._fromRotation(H, (job.csParent, job.grains.frame))
  job.familyScale = k
  job.familyTwin = twin
  fm.host, fm.twinId = host, twinId
  job.familyModel = fm


# the host of a family as the nodes around a node see it, for every node, MATLAB's private
# localHosts: of the candidates of a node within 7.5 k degree of its member ori the one at which the
# candidates of the other nodes of its family around it lie densest, all turned back to the host;
# the local host is the mean of these over the nodes of the family within 3 s, s = 4 sqrt(median
# child area), each weighted by its area times exp(-r^2 / (2 s^2)), r its distance; in the density a
# candidate also counts by exp(-(w / 4 degree)^2), w its angle to the candidate in question
def _localHosts(model, z, member, ori, k):
  from scipy.spatial import cKDTree
  n, C, G = len(z), model.cand, model.G
  iM = qconj(model.members[member])
  # the candidates within the window by their angle to the member, a retained grain its own
  D = _angleTo(qmul(qconj(C), ori[:, None, :]), G)
  o = np.argsort(D, axis=1, kind="stable")
  D = np.take_along_axis(D, o, axis=1)
  ok = D <= np.maximum(7.5 * degree * k, D[:, :1])
  ok[model.nChild:, 1:] = False
  m = int(ok.sum(axis=1).max())
  ok, o = ok[:, :m], o[:, :m]
  # turned back to the host, each the symmetric copy nearest the member
  h = qmul(ori, iM)
  Q = np.zeros((n, m, 4))
  for a in range(m):
    c = C[np.arange(n), o[:, a]]
    q = qmul(qmul(c, qconj(G)[bestDot(np.ascontiguousarray(qmul(qconj(ori), c)), G)[1]]), iM)
    Q[:, a] = q * np.sign(np.sum(q * h, axis=1))[:, None]
  # the nodes of the family within 3 s, weighted by area and distance
  s = 4 * np.sqrt(np.median(model.a[:model.nChild]))
  P = cKDTree(model.cen).query_pairs(3 * s, output_type="ndarray")
  i, j = np.r_[P[:, 0], P[:, 1], np.arange(n)], np.r_[P[:, 1], P[:, 0], np.arange(n)]
  f = z[i] == z[j]
  i, j = i[f], j[f]
  w = model.a[j] * np.exp(-np.sum((model.cen[i] - model.cen[j]) ** 2, axis=1) / (2 * s ** 2))
  # the density of the candidates of the other nodes at every candidate
  dens = np.zeros((n, m))
  for a in range(m):
    for b in range(m):
      e = ok[i, a] & ok[j, b] & (i != j)
      x = np.abs(np.sum(Q[i[e], a] * Q[j[e], b], axis=1))
      dens[:, a] += _acc(i[e], w[e] * np.exp(-(2 * np.arccos(np.minimum(x, 1)) / (4 * degree)) ** 2), n)
  dens[~ok] = -1
  Qv = Q[np.arange(n), np.argmax(dens, axis=1)]
  # the mean over the family around every node
  M = np.stack([_acc(i, w * Qv[j, d], n) for d in range(4)], axis=1)
  return M / np.linalg.norm(M, axis=1, keepdims=True)


def calcTwinPixels(job, radius=2, penalty=0.5, traceWeight=1 / 8, scale=1, **options):
  """host or twin pixel by pixel, after an energy reconstruction with a twin; MATLAB's
  calcTwinPixels

    job.calcParentFromRegionEnergy(twin=CSL(3, job.csParent)); job.calcTwinPixels()
    parentEBSD = job.calcParentEBSD()
    grains, parentEBSD = job.calcParentGrainsPixel()

  calcParentFromNeighborEnergy and calcParentFromRegionEnergy with a twin give every child grain a
  member of its family, the host or one of its twins. A host and its twin share the variants on
  their common plane up to twice the angle between that plane and its counterpart in the child, and
  the misfit of a child grain does not tell the two apart where it holds laths of both. Every pixel
  of the child grains of a family then takes a member by minimising E_px = sum_p u_p(x_p) + sum_pq
  w_pq V(x_p, x_q): u_p the cost of its child grain on the member per pixel, corrected by the misfit
  of the pixel itself (averaged over its child grain within radius), plus penalty where neither its
  child grain nor a neighbouring child grain of the family carries that member. The boundary
  between host and twin m costs lambda sqrt(e^2 cos^2 phi + sin^2 phi) per unit length, phi its
  angle to the trace of plane m, e = traceWeight, through the cut metric of a stencil of 3 steps, 4
  on a hexagonal grid, inside a child grain and between two child grains alike, so that a boundary
  can run straight along the trace through child grains that hold laths of both host and twin.
  After the neighbour energy, two grains of a region whose hosts differ by more than its tolerance
  are of two parents, and the boundary between them costs nothing. The pixels of the retained
  parent grains take part at the cost of their grain, which keeps them on its member. Minimised by
  expansion moves, one minimal cut over all families per member.

  A child grain whose pixels take different members is cut along them, and every piece takes the
  host of the grain turned to its member as parent orientation. The pieces are the child grains of
  the job from then on, with new ids, in job.grains, job.grainsPrior and job.ebsdPrior, and
  job.revert does not join them. Run it before the grains are merged.

  Input
    job - parentGrainReconstructor after an energy reconstruction with a twin, on a map on a square
        or hexagonal grid
  Output
    job.grains - the parent grains, a cut child grain in pieces, with twinId: 0 the host, 1-4 its
        twins
    job.familyId - the family of every grain of job.grains, from 1, 0 for none
    job.familyHost - orientation, the host of every family
  Keywords
    radius - the pixels over which the misfit of a pixel is averaged (2)
    penalty - the cost per pixel of a member that no near child grain carries (0.5)
    traceWeight - the cost of a host-twin boundary along the trace, relative to lambda (1/8)
    scale - the scale k of the misfit after the neighbour energy (1); after the region energy the
        scale it measured
    alpha - as in the calcGrains the grains are from, since the outlines of all grains are drawn
        anew (3.1), as every other option of it
  References
    Y. Boykov, O. Veksler, R. Zabih, Fast approximate energy minimization via graph cuts, IEEE
        Transactions on Pattern Analysis and Machine Intelligence 23 (2001) 1222-1239
    Y. Boykov, V. Kolmogorov, Computing geodesics and minimal surfaces via graph cuts, ICCV 2003
  See also
    parentGrainReconstructor.calcParentFromRegionEnergy, parentGrainReconstructor.calcParentFromNeighborEnergy,
    parentGrainReconstructor.calcParentEBSD, parentGrainReconstructor.calcParentGrainsPixel"""
  fm = job.familyModel
  if fm is None or fm.model.nm < 2:
    raise ValueError("calcTwinPixels needs an energy reconstruction with a twin")
  if job.grains.size != job.grainsPrior.size:
    raise ValueError("calcTwinPixels has to run before the grains are merged")
  if len(np.asarray(job.ebsdPrior.unitCell.data).reshape(-1, 3)) not in (4, 6):
    raise ValueError("calcTwinPixels needs a map on a square or hexagonal grid")
  model, z, host = fm.model, fm.z, fm.host
  if hasattr(fm, "S2"):
    # after the region energy, the members and the hosts by child
    k = fm.k
    S = SimpleNamespace(**{**vars(fm.S2), "Q": fm.S2.Q[z], "H": fm.S2.H[z]})
  else:
    # after the neighbour energy, the neighbours in a region whose hosts agree, the others are of two parents
    k, n, P = scale, len(z), model.pairs
    e = np.flatnonzero(z[P[:, 0]] == z[P[:, 1]])
    G = job.csParent.sym.properGroup().rotations().data.reshape(-1, 4)
    e = e[_aligned(host[P[e, 0]], host[P[e, 1]], G)[0] > np.cos(fm.sigma / 2)]
    Q = model.memberOf(host)
    D2 = model.dist(np.arange(n), Q)
    S = SimpleNamespace(H=host, Q=Q, e=e, D2=D2, U=model.a[:, None] * model.f(D2, k, np.arange(n)))
  pm = minimizePixels(job, model, z, fm.member, S, k, radius=radius, penalty=penalty, traceWeight=traceWeight)[0]

  # cut every child grain that became a parent along the members of its pixels
  from .calcgrains import calcGrains
  e = job.ebsdPrior.copy()
  gid = np.nan_to_num(np.asarray(e.grainId, dtype=float).reshape(-1)).astype(np.int64)
  inside = gid > 0
  isMeasured = inside & ~np.isnan(e.rotations.data.reshape(-1, 4)[:, 0])
  old = np.full(len(gid), -1, dtype=np.int64)
  old[inside] = job.grainsPrior.id2ind(gid[inside])
  pm = np.where(inside & job.isTransformed[old], pm, -1)
  label = np.unique(np.stack([old, pm], axis=1), axis=0, return_inverse=True)[1].reshape(-1) + 1
  e.grainId = np.where(inside, label, 0).reshape(e.shape)
  pieces = calcGrains(e, grainId=True, **options)

  # the grain and the member every piece is cut from, read at one of its measured pixels, -1 for a
  # notIndexed pocket the new outlines leave open
  gid = np.asarray(e.grainId).reshape(-1)
  px = np.flatnonzero(gid > 0)
  px = px[np.argsort(~isMeasured[px], kind="stable")]
  px = px[np.unique(gid[px], return_index=True)[1]]
  old, pm, has = old[px], pm[px], old[px] >= 0

  # every piece takes the host of its grain, turned to its member, the other grains stay as they are
  node = np.full(job.grains.size + 1, -1, dtype=np.int64)
  node[job.grains.id2ind(model.id)] = np.arange(model.n)
  node, cut = node[old], pm >= 0
  grains = _inherit(pieces, job.grains, old)
  grains.phaseId[has] = job.grains.phaseId[old[has]]
  rot = grains.meanRotation.data.reshape(-1, 4)
  rot[has] = job.grains.meanRotation.data.reshape(-1, 4)[old[has]]
  rot[cut] = qmul(host[node[cut]], model.members[pm[cut]])

  # the family and the twin of every parent grain
  rest = ~cut & (node >= 0)
  pm[rest] = fm.member[node[rest]]
  on = (node >= 0) & (grains.phaseId == job.parentPhaseId)
  familyId, twinId = np.zeros(grains.size, dtype=np.int64), np.full(grains.size, np.nan)
  familyId[on] = z[node[on]] + 1
  twinId[on] = fm.twinId[z[node[on]], pm[on]]
  grains.twinId = twinId
  job.ebsdPrior, job.grainsPrior, job.grains = e, _inherit(pieces, job.grainsPrior, old), grains.update()
  job.mergeId, job.familyId = pieces.id.astype(np.int64).copy(), familyId

  # votes, graph and model were of the grains before the cut
  job.votes = job.graph = job.familyModel = None


# a copy of the grains with every property they do not have themselves from the grain they are cut
# from, at the position ind, -1 for none
def _inherit(grains, source, ind):
  out = grains.copy()
  for name, v in source.prop.items():
    if name not in out.prop:
      v = np.asarray(v)[ind]
      if v.dtype.kind == "f":
        v[ind < 0] = np.nan
      out.prop[name] = v
  return out


# step 1, with the scale measured at the minimum and the energy minimised again until it settles,
# within the bounds of the passes
def _families(model, scale, verbose):
  start = np.arange(model.n)
  k = [1.0 if scale is None else float(scale)]
  z, H, props = minimizeFamilies(model, k[-1], start)
  if verbose:
    print(f" families at the scale {k[-1]:.4g}: {len(H)}")
  kLo, kHi = 0.0, np.inf
  while scale is None and len(k) < 5 and (len(k) < 3 or abs(k[-1] - k[-2]) >= 0.03):
    g = model.scale(z, H)
    if not g < k[-1]:
      kLo = k[-1]
    else:
      kHi = k[-1]
    # k does not fall below 1
    if np.isnan(g) and np.isinf(kHi) or g < 1 and len(k) == 1:
      break
    if not kLo <= g <= kHi:
      g = (kLo + kHi) / 2
    # a move on in the direction of the last one and larger than it diverges
    if len(k) > 1 and (g - k[-1]) * (k[-1] - k[-2]) > max((k[-1] - k[-2]) ** 2, 0.02):
      break
    k.append(float(g))
    z, H, _ = minimizeFamilies(model, k[-1], start, props)
    if verbose:
      print(f" families at the scale {k[-1]:.4g}: {len(H)}")
  z, H, _ = minimizeFamilies(model, k[-1], z, H=H)
  if verbose:
    print(f" families after the rich list: {len(H)}")
  return z, H, k[-1]


# the logistic model of the reliability, fitted on simulated maps: intercept and weights, the means
# and the spreads of the margins
_RELIABILITY = (np.array([5.362341382804267, 0.5897673056037817, 0.8198942953791344, 0.6997338921232417]),
                np.array([5.86067376338155, 12.428745706213853, 9.164429625128585]),
                np.array([0.7161145605702692, 8.132134435128657, 1.6488053802170695]))


def calcEnergyReliability(job):
  """the reliability of the parent grains of calcParentFromRegionEnergy; MATLAB's
  calcEnergyReliability

    job.calcParentFromRegionEnergy(twin=CSL(3, job.csParent)); job.calcEnergyReliability()
    childGrains = job.grainsPrior[~np.isnan(job.grainsPrior.familyProbability)]

  For every child grain the probability that its parent orientation is right up to a twin of its
  family, from a logistic model of three margins of the energies, fitted on simulated maps:
  moveMargin, the rise of E1 when the child grain alone moves to its best neighbouring family, at
  most lambda times its boundary inside its family less its fidelity; boundaryMargin, the lowest
  rise of E1 per boundary length when two neighbouring families the child grain borders join under
  the better host, refitted, Inf off the family boundaries; domainMargin, the rise of E2 when its
  domain, the connected child grains of its family on its member, takes its best other member. Both
  E1 margins use the cap of E2, which the model is calibrated with.

  A possible twin lies on the host, in a connected set of child grains that prefers a twin and whose
  gain is 0.4 to 1 of the price of turning it to that twin; such grains are often twins put on the
  host. Whether a child grain is on the right member has no calibrated probability.

  Input
    job - parentGrainReconstructor after calcParentFromRegionEnergy
  Output
    job.grainsPrior.familyProbability - of every child grain, NaN for the other grains
    job.grainsPrior.possibleTwin - 1 for a possible twin, 0 otherwise, NaN for the other grains
    job.grainsPrior.moveMargin, boundaryMargin, domainMargin - the margins
  See also
    parentGrainReconstructor.calcParentFromRegionEnergy"""
  S = getattr(job, "familyModel", None)
  if S is None or not hasattr(S, "k"):
    raise ValueError("calcEnergyReliability has to run after calcParentFromRegionEnergy, before calcTwinPixels")
  mg = S.model.margins(S.z, S.H, S.member, S.k)
  # the margins as sign(x) log(1 + |x|), standardised, in the logistic model
  x = np.stack([mg["move"], mg["boundary"], mg["domain"]], axis=1)
  x = np.clip(np.nan_to_num(x, nan=0.0, posinf=1e9, neginf=-1e9), -1e9, 1e9)
  x = np.sign(x) * np.log1p(np.abs(x))
  b, mu, sd = _RELIABILITY
  p = 1 / (1 + np.exp(-(b[0] + ((x - mu) / sd) @ b[1:])))
  ind = job.grainsPrior.id2ind(S.model.id)
  for name, val in (("familyProbability", p), ("possibleTwin", mg["possibleTwin"].astype(float)),
                    ("moveMargin", mg["move"]), ("boundaryMargin", mg["boundary"]), ("domainMargin", mg["domain"])):
    y = np.full(job.grainsPrior.size, np.nan)
    y[ind] = val
    setattr(job.grainsPrior, name, y)


def calcParentGrainsPixel(job, maxFit=3.5 * degree, angle=degree, minPixel=10, alpha=12, **options):
  """parent grains from the host and twin domains of the families; MATLAB's calcParentGrainsPixel

    grains, ebsd = job.calcParentGrainsPixel()
    grains, ebsd = job.calcParentGrainsPixel(maxFit=3.5*degree, alpha=12)

  After calcTwinPixels every grain of a family is on its host or on one of its twins. Every pixel
  takes the orientation of that member, and connected pixels within the angle form a parent grain. Pixels whose child orientation fits the relationship worse than
  maxFit (the fit of calcParentEBSD), and parent pixels without orientation, are notIndexed; the
  closing of calcGrains fills them, and straighten draws the boundaries straight through them.

  Input
    job - parentGrainReconstructor with families, after calcTwinPixels or calcParentFromRegionEnergy
  Output
    grains - grain2d, the parent grains, with familyId and twinId (0 the host, 1-4 its twins), the
        orientation of every grain that of its member
    ebsd - EBSD, the parent map of calcParentEBSD, with grainId pointing to these grains, 0 where
        unassigned
  Keywords
    maxFit - the fit to the relationship above which a pixel is notIndexed (3.5 degree)
    angle, minPixel, alpha - of calcGrains (1 degree, 10, 12); every other keyword goes to
        calcGrains, alphaCrack or straighten say
  See also
    parentGrainReconstructor.calcTwinPixels, parentGrainReconstructor.calcParentEBSD"""
  from .calcgrains import calcGrains
  if job.familyId is None:
    raise ValueError("calcParentGrainsPixel needs the families of calcTwinPixels or calcParentFromRegionEnergy")
  ebsd = job.calcParentEBSD()
  isParent = ebsd.phaseId.reshape(-1) == ebsd.CSList.phaseId(job.csParent)
  e = ebsd[isParent]
  rot = e.rotations.data.reshape(-1, 4)
  retained = job.ebsdPrior.phaseId.reshape(-1)[isParent] == job.parentPhaseId
  family = e.familyId.reshape(-1)
  with np.errstate(invalid="ignore"):
    good = (family > 0) & ((e.fit.reshape(-1) <= maxFit) | retained) & ~np.isnan(rot[:, 0])
  # the child pixels segmented by the orientation of their member
  ch = good & ~retained
  members = twinMembers(job.familyTwin, mtexEnumeration(job.csParent.sym))[1]
  rot[ch] = qmul(job.familyHost.data.reshape(-1, 4)[family[ch] - 1], members[e.twinId.reshape(-1)[ch].astype(np.int64)])
  e[~good] = "notIndexed"
  grains = calcGrains(e, angle=angle, minPixel=minPixel, alpha=alpha, **options)
  # the family and the member of every grain: those of most of its pixels
  g = np.asarray(e.grainId).reshape(-1)
  f = e.familyId.reshape(-1)
  t = e.twinId.reshape(-1)
  ok = (g > 0) & (f > 0) & ~np.isnan(t)
  gi = grains.id2ind(g[ok])
  grains.familyId = _modePerGroup(gi, f[ok], grains.size, 0)
  grains.twinId = _modePerGroup(gi, t[ok], grains.size, np.nan)
  grainId = np.zeros(ebsd.size, dtype=np.int64)
  grainId[isParent] = g
  ebsd.grainId = grainId.reshape(ebsd.shape)
  return grains, ebsd


# the most frequent value of every group, the smallest on a tie, fill where a group has none
def _modePerGroup(g, v, n, fill):
  out = np.full(n, fill, dtype=float)
  if len(g) == 0:
    return out
  vals, iv = np.unique(v, return_inverse=True)
  C = np.zeros((n, len(vals)))
  np.add.at(C, (g, iv.reshape(-1)), 1)
  has = C.sum(axis=1) > 0
  out[has] = vals[np.argmax(C[has], axis=1)]
  return out


for _f in (calcParentFromRegionEnergy, calcTwinPixels, calcEnergyReliability, calcParentGrainsPixel):
  install(parentGrainReconstructor, _f)
del _f

__all__ = []
