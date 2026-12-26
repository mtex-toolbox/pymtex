# the energy reconstruction of parent grains (MATLAB calcParentFromEnergy with its private
# calcParentFromRegions, calcEnergyReliability, calcParentGrainsPixel of parentGrainReconstructor)
#
#   job.calcParentFromEnergy(twin=CSL(3, job.csParent))                 neighbour energy, host or twin per pixel
#   job.calcParentFromEnergy(twin=CSL(3, job.csParent), region=True)    regions with one host each
#   job.calcEnergyReliability(); grains, ebsd = job.calcParentGrainsPixel()
#
# The region energy partitions the child grains into families by minimising E1 (energyfamilies.py),
# gives every child grain a member of its family, the host or a twin, by minimising E2
# (energytwins.py), and the pixel step refines this pixel by pixel (energypixels.py); energymodel.py
# holds the energies. Members count from 0 internally; job.familyId counts the families from 1, 0
# none, and job.grains.twinId is 0 for the host, 1 to t the twin on that plane, above t a twin of a
# twin.
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..geometry.install import install
from ..geometry.kernels import bestDot, qconj, qmul
from ..geometry.orientation import orientation
from ..geometry.units import degree
from .energyfamilies import minimizeFamilies
from .energymodel import energyModel
from .energypixels import minimizePixels
from .energytwins import minimizeTwins
from .reconstruction import parentGrainReconstructor


_MODEL = ("retained", "freeZone", "cap", "twinCap", "boundaryCost", "twinBoundaryCost", "traceTolerance",
          "lamellaVote", "lamellaMove", "memberMeans", "twinRate", "twinCore")
_PIXEL = ("pixelSupport", "pixelRounds", "pixelMisfit", "pixelRadius", "pixelStencil", "pixelTrace", "pixelBetween",
          "pixelIsland", "pixelCore")


# the position of the reference nearest every orientation q of the parent group G, (n, 4) against
# (n, m, 4), the first on a tie
def _nearest(q, refs, G):
  d = bestDot(np.ascontiguousarray(qmul(qconj(refs), q[:, None, :])), G)[0]
  return np.argmax(d, axis=1)


def calcParentFromEnergy(job, twin=None, region=False, noPixel=False, verbose=True, **options):
  """parent orientations by minimising an energy of the child grains; MATLAB's calcParentFromEnergy

    job.calcParentFromEnergy()                                       # the agreement of neighbouring grains
    job.calcParentFromEnergy(twin=CSL(3, job.csParent))              # with annealing twins, host or twin per pixel
    job.calcParentFromEnergy(twin=CSL(3, job.csParent), region=True) # regions with one host orientation each
    job.calcParentFromEnergy(twin=CSL(3, job.csParent), noPixel=True)  # one parent orientation per child grain

  Every child grain is transformed to a parent orientation one of its variants of the relationship
  predicts, such that an energy is small. There are two of them:

  - the neighbour energy (default): the parent orientations of neighbouring grains agree, E =
    sum_ij l_ij (1 - exp(-w(P_i, P_j)^2 / sigma^2)), see calcParentFromConsensus.
  - region=True: the child grains of a region fit one host orientation or a twin of it, E =
    sum_i a_i f(d_i) + lambda L, the misfit d_i to the host plus the length L of the boundaries
    between the regions.

  With a twin on a square or hexagonal grid the choice between host and twin is then refined pixel
  by pixel; calcParentEBSD returns these pixel parents, job.grains keep one parent orientation per
  grain.

  A measured parent grain without a neighbouring parent grain that no neighbouring child grain fits
  within 5 degree under the relationship, directly or as a twin, is taken as misindexed: it becomes
  notIndexed in job.grains and in the parent map.

  The region energy partitions the child grains into families, connected regions with one host
  orientation each, by minimising E1 = sum_i a_i f_k(d_i) + lambda L: a_i the area of child grain i
  in pixels, d_i its misfit to the nearest of the host of its family and the twins of the host, L
  the length of the boundary between families in units of the step, measured on job.grains as
  given, so smooth the grains first, and f_k(d) = min((max(d - freeZone k, 0) / (2 degree k))^2,
  ((cap - freeZone) / 2 degree)^2). Retained parent grains take part with their own orientation as
  only candidate: their misfit is the angle to the nearest member of the host, without free zone and
  cap. They keep their orientation.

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
  minimising E2 = sum_i a_i f_k(d_i) + sum_ij l_ij lambda_ij: f_k capped at twinCap, lambda_ij the
  first value of twinBoundaryCost for a host-twin boundary within traceTolerance of the trace of a
  plane inclined by 25 degree or more to the section, the second otherwise. lamellaVote, twinCore,
  twinRate, memberMeans and lamellaMove add to E2 as in MATLAB, all off by default. Every child grain
  is transformed to its member of the host of its family; the host of a family becomes its member of
  most area.

  With the pixel step every pixel of the child grains of a family takes a member by minimising the
  cost of its child on the member, corrected by the misfit of the pixel itself, plus pixelSupport
  where no near child carries the member, and a boundary price by the direction of the boundary to
  the trace, by expansion moves. The pixels of the retained parent grains take part at the cost of
  their grain. calcParentEBSD gives every pixel the host of its child grain turned to the pixel's own
  member, calcParentGrainsPixel makes parent grains of them.

  Input
    job - parentGrainReconstructor
  Output
    job.grains - the child grains transformed to parent grains, with twinId after the region
        energy: 0 the host, 1 to t the twin on that plane, above t a twin of a twin, NaN outside the
        families
    job.familyId - the family of every grain of job.grains, from 1, 0 for none (region energy)
    job.familyHost - orientation, the host of every family (region energy)
    job.familyScale - the scale k (region energy)
    job.familyTwin - the twin
    job.familyModel - the model and its minimum; with the pixel step also pixelMember (1 the host
        of step 1, 0 none), pixelParent, pixelTwinId and pixelFamily of every pixel of job.ebsdPrior
  Keywords
    twin - orientation, the twin as a misorientation of the parent, none by default
    region - the region energy in place of the neighbour energy
    noPixel - one parent orientation per child grain, no pixel step
    retained - whether the parent grains of the map take part (True)
    verbose - with region, report the scale of every pass
    the other keywords go to calcParentFromConsensus, or with region:
    scale - fix the scale k instead of measuring it
    freeZone - the misfit that costs nothing (2 degree)
    cap - the misfit from which the cost in E1 is constant (7 degree)
    twinCap - the same in E2 (cap)
    boundaryCost - lambda (8)
    twinBoundaryCost - lambda_ij on and off the trace (boundaryCost [1/32, 1])
    traceTolerance - (20 degree)
    twinPasses - with 0 every child grain starts on the member it fits best and the pixel step
        decides (2)
    lamellaVote, lamellaMove, memberMeans, twinRate, twinCore - additions to E2 (0, False, False, 0, 0)
    pixelSupport - the price per pixel of a member no near child carries (0.5)
    pixelTrace - the price along the trace of a host-twin boundary (1/8)
    pixelStencil - the reach of the stencil in lattice steps (3, 4 on a hexagonal grid)
    pixelRadius, pixelMisfit, pixelRounds, pixelIsland, pixelCore - (2, 1, 2, 0, 0)
  References
    H. Isack, Y. Boykov, Energy-based geometric multi-model fitting, International Journal of
        Computer Vision 97 (2012) 123-147
    Y. Boykov, O. Veksler, R. Zabih, Fast approximate energy minimization via graph cuts, IEEE
        Transactions on Pattern Analysis and Machine Intelligence 23 (2001) 1222-1239
    Y. Boykov, V. Kolmogorov, Computing geodesics and minimal surfaces via graph cuts, ICCV 2003
  See also
    parentGrainReconstructor.calcParentFromConsensus, parentGrainReconstructor.calcParent2Child,
    parentGrainReconstructor.calcEnergyReliability, parentGrainReconstructor.calcParentFromVote"""
  pixel = twin is not None and len(np.asarray(job.ebsdPrior.unitCell.data).reshape(-1, 3)) in (4, 6) and not noPixel
  if region:
    _regions(job, twin, pixel, verbose=verbose, **options)
  else:
    job.calcParentFromConsensus(twin=twin, pixel=pixel, **options)
    job.familyTwin = twin


# the region energy, MATLAB's private calcParentFromRegions
def _regions(job, twin, pixel, scale=None, verbose=True, twinPasses=2, **options):
  unknown = set(options) - set(_MODEL) - set(_PIXEL)
  if unknown:
    raise TypeError(f"calcParentFromEnergy got unknown keywords {sorted(unknown)}")
  job._excludeMisindexed(twin)
  model = energyModel(job, twin=twin, **{k: v for k, v in options.items() if k in _MODEL})
  z, H, k = _families(model, scale, verbose)

  # host and twins, the member holding the most area becomes the host
  member, S2 = minimizeTwins(model, z, H, k, twinPasses)
  nC, nm = model.nChild, model.nm
  node = job.grains.id2ind(model.id)
  fm = SimpleNamespace(model=model, id=model.id, z=z, H=H, member=member, k=k)
  if pixel:
    # the members and the hosts by child
    S2 = SimpleNamespace(**{**vars(S2), "Q": S2.Q[z], "H": S2.H[z]})
    pm, info = minimizePixels(job, model, z, member, S2, k, **{k: v for k, v in options.items() if k in _PIXEL})
    if twinPasses == 0:
      # a child takes the member most of its pixels carry
      on = pm >= 0
      W = np.zeros((len(z), nm))
      np.add.at(W, (info.child[on], pm[on]), 1)
      on = (W.max(axis=1) > 0) & (np.arange(len(z)) < nC)
      member[on] = np.argmax(W, axis=1)[on]
      fm.member = member

  # the members and their twin ids relative to the member of most area
  members = model.memberOf(H)
  W = np.zeros((len(H), nm))
  np.add.at(W, (z, member), model.a)
  H = members[np.arange(len(H)), np.argmax(W, axis=1)]
  t = model.members[1:]
  pairs = qmul(t[:, None, :], t[None, :, :]).transpose(1, 0, 2)[~np.eye(len(t), dtype=bool).T].reshape(-1, 4)
  refs = qmul(H[:, None, :], np.r_[model.members, pairs][None])
  twinId = np.stack([_nearest(members[:, m], refs, model.G) for m in range(nm)], axis=1)

  if pixel:
    use = pm >= 0
    family = np.zeros(len(pm), dtype=np.int64)
    family[use] = z[info.child[use]] + 1
    parent = np.full((len(pm), 4), np.nan)
    parent[use] = members[family[use] - 1, pm[use]]
    pixelTwinId = np.full(len(pm), np.nan)
    pixelTwinId[use] = twinId[family[use] - 1, pm[use]]
    # the pixels of the retained parent grains keep their orientation and take the member of their grain
    e = job.ebsdPrior
    gid = np.nan_to_num(np.asarray(e.grainId, dtype=float).reshape(-1)).astype(np.int64)
    r = np.flatnonzero((e.phaseId.reshape(-1) == job.parentPhaseId) & (gid > 0))
    loc = np.zeros(int(job.grains.id.max()) + 2, dtype=np.int64)
    loc[model.id] = np.arange(1, model.n + 1)
    nr = loc[job.mergeId[job.grainsPrior.id2ind(gid[r])]]
    r, nr = r[nr > 0], nr[nr > 0] - 1
    family[r] = z[nr] + 1
    parent[r] = e.rotations.data.reshape(-1, 4)[r]
    pixelTwinId[r] = twinId[z[nr], member[nr]]
    fm.pixelMember = pm + 1
    fm.pixelParent = orientation._fromRotation(parent, (job.csParent, e.frame))
    fm.pixelFamily = family
    fm.pixelTwinId = pixelTwinId
    fm.pixelInfo = info

  # every child grain to its member of the host of its family
  job._setGrains(node[:nC], members[z[:nC], member[:nC]], job.parentPhaseId)
  tw = np.full(job.grains.size, np.nan)
  tw[node] = twinId[z, member]
  job.grains.twinId = tw
  job.familyId = np.zeros(job.grains.size, dtype=np.int64)
  job.familyId[node] = z + 1
  job.familyHost = orientation._fromRotation(H, (job.csParent, job.grains.frame))
  job.familyScale = k
  job.familyTwin = twin
  job.familyModel = fm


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
  """the reliability of the parent grains of calcParentFromEnergy; MATLAB's calcEnergyReliability

    job.calcParentFromEnergy(twin=CSL(3, job.csParent), region=True); job.calcEnergyReliability()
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
    job - parentGrainReconstructor after calcParentFromEnergy(region=True)
  Output
    job.grainsPrior.familyProbability - of every child grain, NaN for the other grains
    job.grainsPrior.possibleTwin - 1 for a possible twin, 0 otherwise, NaN for the other grains
    job.grainsPrior.moveMargin, boundaryMargin, domainMargin - the margins
  See also
    parentGrainReconstructor.calcParentFromEnergy"""
  S = getattr(job, "familyModel", None)
  if S is None:
    raise ValueError("compute the families in this session first, see calcParentFromEnergy")
  mg = S.model.margins(S.z, S.H, S.member, S.k)
  # the margins as sign(x) log(1 + |x|), standardised, in the logistic model
  x = np.stack([mg["move"], mg["boundary"], mg["domain"]], axis=1)
  x = np.clip(np.nan_to_num(x, nan=0.0, posinf=1e9, neginf=-1e9), -1e9, 1e9)
  x = np.sign(x) * np.log1p(np.abs(x))
  b, mu, sd = _RELIABILITY
  p = 1 / (1 + np.exp(-(b[0] + ((x - mu) / sd) @ b[1:])))
  ind = job.grainsPrior.id2ind(S.id)
  for name, val in (("familyProbability", p), ("possibleTwin", mg["possibleTwin"].astype(float)),
                    ("moveMargin", mg["move"]), ("boundaryMargin", mg["boundary"]), ("domainMargin", mg["domain"])):
    y = np.full(job.grainsPrior.size, np.nan)
    y[ind] = val
    setattr(job.grainsPrior, name, y)


def calcParentGrainsPixel(job, maxFit=3.5 * degree, angle=degree, minPixel=10, alpha=12, **options):
  """parent grains from the pixel members of calcParentFromEnergy(region=True); MATLAB's
  calcParentGrainsPixel

    grains, ebsd = job.calcParentGrainsPixel()
    grains, ebsd = job.calcParentGrainsPixel(maxFit=3.5*degree, alpha=12)

  Every reconstructed pixel takes the orientation of its member, and connected pixels within the
  angle form a parent grain. Pixels whose child orientation fits the relationship worse than
  maxFit (the fit of calcParentEBSD), and parent pixels without orientation, are notIndexed; the
  closing of calcGrains fills them, and straighten draws the boundaries straight through them.

  Input
    job - parentGrainReconstructor after calcParentFromEnergy(region=True)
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
    parentGrainReconstructor.calcParentFromEnergy, parentGrainReconstructor.calcParentEBSD"""
  from .calcgrains import calcGrains
  fm = getattr(job, "familyModel", None)
  if fm is None or not hasattr(fm, "pixelTwinId"):
    raise ValueError("calcParentGrainsPixel needs the pixel members of calcParentFromEnergy(region=True, ...)")
  ebsd = job.calcParentEBSD()
  isParent = ebsd.phaseId.reshape(-1) == ebsd.CSList.phaseId(job.csParent)
  e = ebsd[isParent]
  parent = fm.pixelParent.data.reshape(-1, 4)[isParent]
  retained = job.ebsdPrior.phaseId.reshape(-1)[isParent] == job.parentPhaseId
  with np.errstate(invalid="ignore"):
    good = (e.familyId.reshape(-1) > 0) & ((e.fit.reshape(-1) <= maxFit) | retained) & ~np.isnan(parent[:, 0])
  e.rotations.data.reshape(-1, 4)[good] = parent[good]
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


for _f in (calcParentFromEnergy, calcEnergyReliability, calcParentGrainsPixel):
  install(parentGrainReconstructor, _f)
del _f

__all__ = []
