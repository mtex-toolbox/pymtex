# the energy reconstruction of parent grains (MATLAB calcParentFromEnergy, calcEnergyReliability,
# calcParentGrainsPixel of parentGrainReconstructor)
#
#   job.calcParentFromEnergy(twin=CSL(3, job.csParent))                 families, host and twins
#   job.calcParentFromEnergy(twin=CSL(3, job.csParent), pixel=True)     and every pixel its member
#   job.calcEnergyReliability(); grains, ebsd = job.calcParentGrainsPixel()
#
# Step 1 partitions the child grains into families by minimising E1 (energyfamilies.py), step 2 gives
# every child grain a member of its family, the host or a twin, by minimising E2 (energytwins.py),
# and the pixel step refines step 2 pixel by pixel (energypixels.py); energymodel.py holds the
# energies. Members count from 0 internally; job.familyId counts the families from 1, 0 none, and
# job.grains.twinId is 0 for the host, 1 to t the twin on that plane, above t a twin of a twin.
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


_MODEL = ("retained", "freeZone", "cap", "twinCap", "boundaryCost", "parentSize", "twinBoundaryCost", "traceTolerance",
          "lamellaVote", "lamellaMove")
_PIXEL = ("pixelSupport", "pixelRounds", "pixelMisfit", "pixelRadius", "pixelStencil", "pixelTrace", "pixelBetween",
          "pixelIsland")


# the position of the reference nearest every orientation q of the parent group G, (n, 4) against
# (n, m, 4), the first on a tie
def _nearest(q, refs, G):
  d = bestDot(np.ascontiguousarray(qmul(qconj(refs), q[:, None, :])), G)[0]
  return np.argmax(d, axis=1)


def calcParentFromEnergy(job, twin=None, pixel=False, scale=None, verbose=True, **options):
  """parent grains by minimising an energy of the child grains; MATLAB's calcParentFromEnergy

    job.calcParentFromEnergy()                                 # the families alone
    job.calcParentFromEnergy(twin=CSL(3, job.csParent))        # annealing twins of austenite
    job.calcParentFromEnergy(boundaryCost=8, scale=1)          # fixed boundary cost and scale
    job.calcParentFromEnergy(parentSize=50)                    # parent grains of about 50 um across
    job.calcParentFromEnergy(twin=CSL(3, job.csParent), pixel=True)  # step 2 pixel by pixel

  Partitions the child grains into families, connected regions with one host orientation each, by
  minimising E1 = sum_i a_i f_k(d_i) + lambda L: a_i the area of child grain i in pixels, d_i its
  misfit to the nearest of the host of its family and the twins of the host, L the length of the
  boundary between families in units of the step, measured on job.grains as given, so smooth the
  grains first, and f_k(d) = min((max(d - freeZone k, 0) / (2 degree k))^2, ((cap - freeZone) /
  2 degree)^2).

  Retained parent grains take part with their own orientation as only candidate: their misfit is
  the angle to the nearest member of the host, without free zone and cap. A boundary between a
  child and a retained grain counts in L up to five times, by 1 + 4 max(0, 1 - d/cap) with d the
  misfit of the child to the retained grain. A retained grain without a retained neighbour that no
  neighbouring child fits within twinCap is taken as misindexed and pays no misfit. Retained grains keep their orientation.

  The boundary cost lambda is 8, or 0.11 D / h from the mean equivalent circle diameter D of the
  parent grains with their twins, h^2 the area of a pixel. The scale k is the area weighted median
  misfit, over 1.6 degree, of the child grains of the parents holding three packets or more, none
  where that median lies beyond the cap; it is
  measured at the minimum and the energy minimised again, from the hosts of the first pass, until
  it moves by less than 0.03, at most four times, within the bounds the passes set.

  With a twin, every child grain then takes a member of its family, the host or a twin, by
  minimising E2 = sum_i (a_i f_k(d_i) + v_i) + sum_ij l_ij lambda_ij: f_k capped at twinCap, v_i the
  lamella vote of the children of the family along the trace of the twin plane, lambda_ij the first
  value of twinBoundaryCost for a host-twin boundary within traceTolerance of the trace of a plane
  inclined by 25 degree or more to the section, the second otherwise. E2 is minimised a second time
  with the costs estimated from the members found, then connected sets of children move to a
  member at once where E2 falls (lamellaMove). The host of a family becomes its member of most area.

  Every child grain is transformed to the parent orientation its own variant nearest its member
  predicts; mergeSimilar merges them into domains.

  With pixel, step 2 is refined pixel by pixel: every pixel of the child grains of a family takes a
  member by minimising the cost of its child on the member, corrected by the misfit of the pixel
  itself, plus pixelSupport where no near child carries the member, and a boundary price by the
  direction of the boundary to the trace (pixelTrace along it inside a child grain, pixelBetween
  between two), by expansion moves;
  twin islands that touch no other family cost pixelIsland lambda s. The pixels of the retained
  parent grains take part at the cost of their grain. calcParentEBSD gives every pixel the parent
  orientation of its member, calcParentGrainsPixel makes parent grains of them.

  Input
    job - parentGrainReconstructor
  Output
    job.grains - the child grains transformed to parent grains, with twinId: 0 the host, 1 to t
        the twin on that plane, above t a twin of a twin, NaN outside the families
    job.familyId - the family of every grain of job.grains, from 1, 0 for none
    job.familyHost - orientation, the host of every family
    job.familyScale - the scale k
    job.familyTwin - the twin
    job.familyModel - the model and its minimum; with pixel also pixelMember (1 the host of step
        1, 0 none), pixelParent, pixelTwinId and pixelFamily of every pixel of job.ebsdPrior
  Keywords
    twin - orientation, the twin as a misorientation of the parent, none by default
    pixel - refine step 2 pixel by pixel; needs a twin and a square or hexagonal grid
    scale - fix the scale k instead of measuring it
    verbose - report the scale of every pass
    retained - whether the parent grains of the map take part (True)
    freeZone - the misfit that costs nothing (2 degree)
    cap - the misfit from which the cost in E1 is constant (7 degree)
    twinCap - the same in E2 (5 degree)
    boundaryCost - lambda (8, or from parentSize)
    parentSize - D, in the units of the map
    twinBoundaryCost - lambda_ij on and off the trace (boundaryCost [1/32, 1])
    traceTolerance - (20 degree)
    lamellaVote - the weight of the lamella vote (1, 0 for none)
    lamellaMove - the moves of whole lamellae at the end of step 2 (True)
    pixelSupport - with pixel, the price per pixel of a member no near child carries (0.5)
    pixelTrace - with pixel, the price along the trace of a host-twin boundary inside a child grain
        (1/8)
    pixelBetween - with pixel, the same between two child grains (pixelTrace)
    pixelStencil - with pixel, the reach of the stencil in lattice steps (3, 4 on a hexagonal grid)
    pixelRadius, pixelMisfit, pixelRounds, pixelIsland - (2, 1, 2, 2)
  References
    H. Isack, Y. Boykov, Energy-based geometric multi-model fitting, International Journal of
        Computer Vision 97 (2012) 123-147
    Y. Boykov, O. Veksler, R. Zabih, Fast approximate energy minimization via graph cuts, IEEE
        Transactions on Pattern Analysis and Machine Intelligence 23 (2001) 1222-1239
    Y. Boykov, V. Kolmogorov, Computing geodesics and minimal surfaces via graph cuts, ICCV 2003
  See also
    parentGrainReconstructor.mergeSimilar, parentGrainReconstructor.calcEnergyReliability,
    parentGrainReconstructor.calcParentGrainsPixel, parentGrainReconstructor.calcParentFromVote"""
  unknown = set(options) - set(_MODEL) - set(_PIXEL)
  if unknown:
    raise TypeError(f"calcParentFromEnergy got unknown keywords {sorted(unknown)}")
  if pixel and (twin is None or len(np.asarray(job.ebsdPrior.unitCell.data).reshape(-1, 3)) not in (4, 6)):
    raise ValueError("the pixel reconstruction needs a twin and a square or hexagonal EBSD grid")
  model = energyModel(job, twin=twin, **{k: v for k, v in options.items() if k in _MODEL})
  start = np.arange(model.n)

  # the scale measured at the minimum and the energy minimised again until it settles, within the
  # bounds of the passes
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
    if np.isnan(g) and np.isinf(kHi):
      break
    if not (kLo <= g <= kHi and g > 0):
      g = (kLo + kHi) / 2
    k.append(float(g))
    z, H, _ = minimizeFamilies(model, k[-1], start, props)
    if verbose:
      print(f" families at the scale {k[-1]:.4g}: {len(H)}")

  # host and twins, the member holding the most area becomes the host
  member, S2 = minimizeTwins(model, z, H, k[-1])
  nC, nm = model.nChild, model.nm
  node = job.grains.id2ind(model.id)
  fm = SimpleNamespace(model=model, id=model.id, z=z, H=H, member=member, k=k[-1])

  # the members and their twin ids relative to the member of most area
  members = model.memberOf(H)
  W = np.zeros((len(H), nm))
  np.add.at(W, (z, member), model.a)
  H = members[np.arange(len(H)), np.argmax(W, axis=1)]
  t = model.members[1:]
  pairs = qmul(t[:, None, :], t[None, :, :]).transpose(1, 0, 2)[~np.eye(len(t), dtype=bool).T].reshape(-1, 4)
  refs = qmul(H[:, None, :], np.r_[model.members, pairs][None])
  twinId = np.stack([_nearest(members[:, m], refs, model.G) for m in range(nm)], axis=1)
  ori = members[z, member]

  if pixel:
    # the members and the hosts by child
    S2 = SimpleNamespace(**{**vars(S2), "Q": S2.Q[z], "H": S2.H[z]})
    pm, info = minimizePixels(job, model, z, member, S2, k[-1], **{k: v for k, v in options.items() if k in _PIXEL})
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

  # every child grain to the parent orientation of its variant nearest its member
  v = _nearest(ori[:nC], model.cand[:nC], model.G)
  c = model.cand[np.arange(nC), v]
  q = qmul(c, qconj(model.G)[bestDot(np.ascontiguousarray(qmul(qconj(ori[:nC]), c)), model.G)[1]])
  job._setGrains(node[:nC], q, job.parentPhaseId)
  tw = np.full(job.grains.size, np.nan)
  tw[node] = twinId[z, member]
  job.grains.twinId = tw
  job.familyId = np.zeros(job.grains.size, dtype=np.int64)
  job.familyId[node] = z + 1
  job.familyHost = orientation._fromRotation(H, (job.csParent, job.grains.frame))
  job.familyScale = k[-1]
  job.familyTwin = twin
  job.familyModel = fm


# the logistic model of the reliability, fitted on simulated maps: intercept and weights, the means
# and the spreads of the margins
_RELIABILITY = (np.array([5.362341382804267, 0.5897673056037817, 0.8198942953791344, 0.6997338921232417]),
                np.array([5.86067376338155, 12.428745706213853, 9.164429625128585]),
                np.array([0.7161145605702692, 8.132134435128657, 1.6488053802170695]))


def calcEnergyReliability(job):
  """the reliability of the parent grains of calcParentFromEnergy; MATLAB's calcEnergyReliability

    job.calcParentFromEnergy(twin=CSL(3, job.csParent)); job.calcEnergyReliability()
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
    job - parentGrainReconstructor after calcParentFromEnergy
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
  """parent grains from the pixel members of calcParentFromEnergy(pixel=True); MATLAB's
  calcParentGrainsPixel

    grains, ebsd = job.calcParentGrainsPixel()
    grains, ebsd = job.calcParentGrainsPixel(maxFit=3.5*degree, alpha=12)

  Every reconstructed pixel takes the orientation of its member, and connected pixels within the
  angle form a parent grain. Pixels whose child orientation fits the relationship worse than
  maxFit (the fit of calcParentEBSD), and parent pixels without orientation, are notIndexed; the
  closing of calcGrains fills them, and straighten draws the boundaries straight through them.

  Input
    job - parentGrainReconstructor after calcParentFromEnergy(pixel=True)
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
    raise ValueError("calcParentGrainsPixel needs the pixel members of calcParentFromEnergy(..., pixel=True)")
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
