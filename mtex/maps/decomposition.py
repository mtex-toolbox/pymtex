# the spatial decomposition of a map: one cell per measurement (Julia decomposition.jl)
#
#   decompose(ebsd, alpha=3.1)    the closing, the sites and their cells, as a cellComplex
#   decompose(ebsd, delaunay=True)   the alpha complex of the indexed pixels in place of the closing
#   c.V, c.F, c.cells             the vertices, the vertex pair and the site pair of every face
#   c.siteAt(q, ij)               the site whose cell covers a point
#
# calcGrains needs a partition of the plane into one cell per measurement, so that two
# cells sharing a face is the adjacency the criterion runs on and the faces are the
# boundary geometry. On a lattice that partition is local: the alpha closing leaves no
# site-less region wider than 2 alpha cells, so every cell is the box around its site
# clipped against the sites within a bounded reach. The sites are the lattice cells the
# closing keeps: a measurement, indexed or not; a hole, an enclosed region the closing did
# not fill, which becomes a notIndexed grain; a filled region has no site and the
# neighbours grow in; and the band and dummy rings outside the map bound its outer cells.
from __future__ import annotations

import copy
import warnings

import numpy as np

from .criteria import connectivity, gbcAngle
from .kernels import _coverCellsLoop, geoDistNumba, grainKernel, localVoronoiNumba, pixelKernel, weldNumba
from .kinds import kindCodes, kindOfParts, labelCells
from .lattice import STENCIL, cellCorners
from .polygon import clipHalfPlane, seedBox, voronoiCell
from ..geometry.display import aligned
from ..geometry.hull import convexHull
from ..geometry.kernels import threads

NO_PIXEL = -1


# the entries of values at the indices, fill where an index is negative, NO_PIXEL say
def _gather(values, ind, fill):
  return np.where(ind >= 0, values[np.maximum(ind, 0)], fill)


class siteSet:
  """the sites of the decomposition: their positions, lattice indices, measurements, which are
  holes, the lookup from lattice cell to site and its offset, the test of the filled cells and the
  reach of a cell in lattice steps, the half width of the widest filled region"""

  def __init__(self, pos, ij, pixel, isHole, lookup, offset, fill=None, reach=0):
    self.pos, self.ij, self.pixel, self.isHole, self.lookup, self.offset, self.fill, self.reach = pos, ij, pixel, isHole, lookup, offset, fill, reach

  def __len__(self):
    return len(self.pixel)


class cellComplex:
  """the spatial decomposition of a map, one cell per site: the vertices V, the vertex pair F and
  the site pair of every face, the sites and the lattice

  Input
    V - planar vertex coordinates
    F - pairs of vertex indices describing faces between cells
    cells - pairs of adjacent site indices for every face
    sites - measurement sites represented by the cells
    A - lattice basis
    plane - mapPlane of the geometry
    shape - cell or map shape metadata
    V0 - the vertices before the boundaries were straightened, where every face is the
        bisector of its two sites; V by default"""

  def __init__(self, V, F, cells, sites, A, plane, shape, V0=None):
    self.V, self.F, self.cells, self.sites, self.A, self.plane, self.shape = V, F, cells, sites, A, plane, shape
    self.V0 = V if V0 is None else V0

  @property
  def site2pixel(self):
    """the measurement of every site, NO_PIXEL where it has none, and the index of every site"""
    return self.sites.pixel

  @property
  def siteIJ(self):
    """the lattice indices of the sites"""
    return self.sites.ij

  @property
  def inFill(self):
    """where a point lies to the filled cells, positive inside them; None without any"""
    return self.sites.fill

  @property
  def dxy(self):
    """the representative spacing of the lattice"""
    return float((np.linalg.norm(self.A[:, 0]) + np.linalg.norm(self.A[:, 1])) / 2)

  @property
  def nSites(self):
    """the number of sites, the measurements, the holes and the outer rings"""
    return len(self.sites)

  def __len__(self):
    return len(self.F)

  def siteAt(self, q, ij, reach=5):
    """the site whose cell covers a point: its nearest site, since a cell is the set of points
    nearer to its site than to any other, searched over the lattice cells around the point

      c = decompose(ebsd)                        # from mtex.maps.decomposition
      s = c.siteAt(q, ij)                        # the site of the point q near the lattice cell ij
      s = c.siteAt(q, ij, reach=2)               # searched over fewer lattice cells

    The candidates are the sites of the lattice cells within reach of ij in either index; the
    nearest of them to q is returned, NO_PIXEL when there is none.

    Input
      c - cellComplex
      q - the point (x, y) in the plane of the map
      ij - the lattice indices of the cell the point lies in or near
    Output
      s - the index of the site, a row of c.siteIJ, or NO_PIXEL
    Keywords
      reach - how many lattice cells either way are searched
    See also
      decompose"""
    s = self.sites
    a0, b0 = int(ij[0]) - s.offset[0], int(ij[1]) - s.offset[1]
    n1, n2 = s.lookup.shape
    block = s.lookup[max(0, a0 - reach):min(n1, a0 + reach + 1), max(0, b0 - reach):min(n2, b0 + reach + 1)].reshape(-1)
    cand = block[block >= 0]
    if len(cand) == 0:
      return NO_PIXEL
    d = np.sum((s.pos[cand] - np.asarray(q)) ** 2, axis=1)
    return int(cand[np.argmin(d)])

  def unitCell2d(self):
    """the corners of one lattice cell in the plane's coordinates"""
    return cellCorners(self.A, self.shape)

  def __repr__(self):
    return aligned(f"cellComplex ({self.shape})\n  sites: {self.nSites}\n  faces: {len(self)}\n  vertices: {len(self.V)}")


# ------------------------------------------------------------------ the alpha closing

def diskOffsets(A, r, stencil):
  """the structuring element of the closing, shape (m, 2): the lattice offsets within a physical
  radius r, and beside the extreme of the disk along every stencil direction the offsets one
  step to the side, so that a one cell recess at a straight edge is covered from its
  neighbours wherever r falls between the lattice points"""
  wi = int(np.ceil(r / np.linalg.norm(A[:, 0]))) + 1
  wj = int(np.ceil(r / np.linalg.norm(A[:, 1]))) + 1
  di, dj = np.meshgrid(np.arange(-wi, wi + 1), np.arange(-wj, wj + 1), indexing="ij")
  offs = np.stack([di.reshape(-1), dj.reshape(-1)], axis=1)
  M = np.floor(r / np.linalg.norm(stencil @ A.T, axis=1)).astype(int)
  side = [M[k] * s - t for k, s in enumerate(stencil) if M[k] >= 1 for t in stencil if not np.all((t == s) | (t == -s))]
  return np.unique(np.concatenate([offs[np.linalg.norm(offs @ A.T, axis=1) <= r], np.array(side, dtype=int).reshape(-1, 2)]), axis=0)


def dilate(m, offs):
  """binary dilation of a raster mask by a set of index offsets, with zero padding; a run of
  offsets with one di and consecutive dj is one window, covered by two of the 2^k cells of a row"""
  m = np.asarray(m, dtype=bool)
  offs = np.unique(np.asarray(offs, dtype=int).reshape(-1, 2), axis=0)
  out = np.zeros_like(m)
  n1, n2 = m.shape
  W = int(np.abs(offs[:, 1]).max(initial=0))
  # H[k][:, j] whether any of the cells j .. j + 2^k - 1 of a row of m, padded by W each side, is set
  H = [np.pad(m, ((0, 0), (W, W)))]
  start = (np.diff(offs[:, 0], prepend=offs[:1, 0] - 1) != 0) | (np.diff(offs[:, 1], prepend=0) != 1)
  for (di, a), b in zip(offs[start], offs[np.roll(start, -1), 1]):
    k = int(b - a + 1).bit_length() - 1
    while len(H) <= k:
      h, p = H[-1], 2 ** (len(H) - 1)
      H.append(h.copy())
      H[-1][:, :-p] |= h[:, p:]
    r0, r1, h, q = max(0, di), min(n1, n1 + di), H[k], W - a - 2 ** k + 1
    if r0 < r1:
      out[r0:r1] |= h[r0 - di:r1 - di, W - b:W - b + n2] | h[r0 - di:r1 - di, q:q + n2]
  return out


def alphaClose(present, A, r, stencil, outside=None):
  """the closing of a set by a disk of radius r: the cells no empty disk of that radius
  covers, as the De Morgan pair of dilations; the cells outside count as present while it
  erodes and are clipped away after"""
  present = np.asarray(present, dtype=bool)
  return closeBy(present, np.zeros_like(present) if outside is None else outside, diskOffsets(np.asarray(A, dtype=float), r, np.asarray(stencil)))


def closeBy(present, outside, offs):
  """the closing of the present cells by the offsets, the cells outside present while it erodes
  and clipped away after"""
  return ~dilate(~(dilate(present, offs) | outside), offs) & ~outside | present


def hullCells(mask):
  """the cells of a raster inside the convex hull of the cells of the mask, all of them when it
  is empty: each row meets the hull in one interval, bounded by the edges of the hull crossing it"""
  dims = mask.shape
  rows = np.flatnonzero(mask.any(axis=1))
  if len(rows) == 0:
    return np.ones(dims, dtype=bool)
  # the hull of the first and the last cell of every row is the hull of all
  first, last = mask[rows].argmax(axis=1), dims[1] - 1 - mask[rows, ::-1].argmax(axis=1)
  cells = np.concatenate([np.column_stack([rows, first]), np.column_stack([rows, last])])
  h = cells[convexHull(cells)].astype(float)
  R, C = [h[:, 0]], [h[:, 1]]
  for (r0, c0), (r1, c1) in zip(h, np.roll(h, -1, axis=0)):
    if r0 != r1:
      R.append(np.arange(min(r0, r1), max(r0, r1) + 1))
      C.append(c0 + (R[-1] - r0) * (c1 - c0) / (r1 - r0))
  R, C = np.concatenate(R).astype(int), np.concatenate(C)
  lo, hi = np.full(dims[0], np.inf), np.full(dims[0], -np.inf)
  np.minimum.at(lo, R, C)
  np.maximum.at(hi, R, C)
  j = np.arange(dims[1])
  return (j >= lo[:, None] - 1e-9) & (j <= hi[:, None] + 1e-9)


def geoDist(seed, mask, stencil, n):
  """the number of stencil steps from the seed to every cell of the mask, through the mask,
  infinite beyond n, and the flat index of the seed cell each is counted from"""
  d = np.where(seed.reshape(-1), 0.0, np.inf)
  src = np.where(seed.reshape(-1), np.arange(d.size), -1)
  m = np.flatnonzero(mask)
  off = (stencil[:, 0] * seed.shape[1] + stencil[:, 1]).astype(np.int64)
  # the layers in one compiled loop, the NumPy form below as fallback and oracle
  if geoDistNumba(d, src, m, off, n):
    return d.reshape(seed.shape), src
  nb = m[:, None] + off[None, :]
  for k in range(1, n + 1):
    eq = d[nb] == k - 1
    j = eq.argmax(axis=1)
    hit = eq[np.arange(len(m)), j] & np.isinf(d[m])
    if not hit.any():
      break
    d[m[hit]] = k
    src[m[hit]] = src[nb[hit, j[hit]]]
  return d.reshape(seed.shape), src


def closedAt(x, present, outside, offs):
  """the closing of the present cells by the offsets, at the flat raster cells x alone, over the
  box around them that the two dilations read"""
  i, j = np.unravel_index(x, present.shape)
  w = 2 * int(np.abs(offs).max(initial=0))
  r0, c0 = max(int(i.min(initial=0)) - w, 0), max(int(j.min(initial=0)) - w, 0)
  box = np.s_[r0:int(i.max(initial=0)) + w + 1, c0:int(j.max(initial=0)) + w + 1]
  return closeBy(present[box], outside[box], offs)[i - r0, j - c0]


def closeKinds(closed, present, outside, pixelOf, connects, kinds, A, alpha, radii, stencil, rMin=None, tol=0):
  """the closing with the radius of every kind, radii of pore, pocket and crack, in place of alpha
  on the cells of its kind: below alpha it reopens what the closing filled, 0 leaves the kind open,
  inf fills it whole. A closing that cuts a part apart leaves pieces of another kind, so the parts
  left open are classified again (kindOfParts with the criterion connects and the given kinds)
  until nothing changes; what the closing of a kind has filled stays filled. Returns the closing,
  the cells a kind's radius closed, the kind of every cell from the last part it was open in and
  the parts of every round whose kind is new. With the alpha complex, rMin, a cell closes at a
  radius its covering circumradius is within"""
  dxy = (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1])) / 2
  closed, byKind, K = closed.copy(), np.zeros(closed.size, dtype=bool), np.zeros(closed.size, dtype=np.int8)
  parts, prev = [], None
  while prev is None or not np.array_equal(closed, prev):
    prev = closed.copy()
    kindP, pp, lab = kindOfParts(closed, present, outside, pixelOf, connects, kinds, stencil, A)
    kindP, lab = kindP.reshape(-1), lab.reshape(-1)
    kindP[byKind] = 0
    # a cell whose kind is unchanged closes as before
    new = (kindP > 0) & (kindP != K)
    p = np.flatnonzero(np.bincount(lab[new], minlength=len(pp["id"]) + 1)[1:])
    parts.append({c: v[p] for c, v in pp.items()})
    K[new] = kindP[new]
    for k, a in enumerate(radii, 1):
      x = np.flatnonzero(new & (kindP == k)) if a != alpha else np.zeros(0, dtype=np.int64)
      if rMin is not None:
        c = rMin.reshape(-1)[x] <= a * dxy + tol
      else:
        c = np.ones(len(x), dtype=bool) if np.isinf(a) else closedAt(x, present, outside, diskOffsets(A, a * dxy, stencil))
      byKind[x[c]] = True
      closed.reshape(-1)[x] = c
  parts = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
  parts["id"] = np.arange(1, len(parts["id"]) + 1)
  return closed, byKind.reshape(closed.shape), K.reshape(closed.shape), parts


def openCorridors(closed, ext, present, outside, A, alpha, stencil, byKind=None, rMin=None, tol=0):
  """a hole joined to the outside by a filled path of at most 2 ceil(alpha) steps stays joined,
  through what the largest smaller closing that keeps it joined leaves open, so that a larger
  alpha keeps every grain a smaller one joins; repeated while the outside grows, as a hole that
  joined it can bring the next one within reach; the cells a kind's radius closed, byKind, stay.
  With the alpha complex, rMin, a cell is open at a radius its covering circumradius exceeds"""
  n = 2 * int(np.ceil(alpha))
  dxy = (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1])) / 2
  radii = [alpha - 1 - k for k in range(int(np.floor(alpha - 2 + 1e-10)) + 1)] + [0]
  so = stencil[:, 0] * closed.shape[1] + stencil[:, 1]
  closed, prev = closed.copy(), None
  byKind = np.zeros_like(closed) if byKind is None else byKind
  rMin = None if rMin is None else rMin.reshape(-1)
  while prev is None or not np.array_equal(ext, prev):
    prev = ext
    f = closed & ~present & ~byKind
    dExt = geoDist(ext, f, stencil, n)[0]
    dHole, hole = geoDist(~closed & ~ext, f & (dExt <= n), stencil, n)
    corridor = np.flatnonzero(f & (dExt + dHole <= n))
    for r in radii:
      corridor = corridor[closed.reshape(-1)[corridor] & ~ext.reshape(-1)[hole[corridor]]]
      if len(corridor) == 0:
        break
      x = corridor[~closedAt(corridor, present, outside, diskOffsets(A, r * dxy, stencil)) if rMin is None else rMin[corridor] > r * dxy + tol]
      closed.reshape(-1)[x] = False
      if ext.reshape(-1)[x[:, None] + so].any():
        ext = floodBorder(~closed, stencil)
  return closed, ext


def recesses(material, cells, A, r, stencil):
  """whether each of the cells, a mask, has material within the reach of the closing on both
  sides along a stencil direction"""
  i, j = np.nonzero(cells)
  n1, n2 = material.shape

  def reach(s):
    hit = np.zeros(len(i), dtype=bool)
    for k in range(1, int(np.floor(r / np.linalg.norm(A @ s))) + 1):
      a, b = i + k * s[0], j + k * s[1]
      ok = (a >= 0) & (a < n1) & (b >= 0) & (b < n2)
      hit[ok] |= material[a[ok], b[ok]]
    return hit
  out = np.zeros_like(cells)
  out[i, j] = np.any([reach(s) & reach(-s) for s in stencil], axis=0)
  return out


def floodBorder(bg, stencil):
  """the background cells connected to the border of the raster"""
  labels, n = labelCells(np.asarray(bg, dtype=bool), stencil)
  border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
  ext = np.unique(border[border > 0])
  return np.isin(labels, ext)


# ------------------------------------------------------------------ the alpha complex

def alphaComplexRadius(P, rc, cellPos, isPresent, rMax, tol, stencil):
  """the circumradius of the smallest Delaunay triangle of the indexed positions P, of
  circumradius at most rMax, that covers each raster cell without an indexed measurement, inf
  where none; rc are the raster indices of P, cellPos gives the positions of flat raster cells.
  A triangle covers the cells inside it, an edge within tol included; MATLAB's alphaComplexMask"""
  rMin = np.full(isPresent.shape, np.inf)
  # an empty circle through a cell with every neighbour indexed has a radius of at most 0.71 steps, one
  # around a cell without a measurement of at least 1, so the triangles over the gaps have their corners beside one
  near = dilate(~isPresent, stencil)[rc[:, 0], rc[:, 1]]
  P, rc = P[near], rc[near]
  T, R = smallTriangles(P, rMax, tol)
  xy = np.zeros((*isPresent.shape, 2))
  xy[~isPresent] = cellPos(np.flatnonzero(~isPresent))
  (grainKernel("coverCells") or _coverCellsLoop)(P[T], rc[T], R, isPresent, xy, float(tol), rMin)
  return rMin


def smallTriangles(P, rMax, tol, n=8192):
  """the Delaunay triangles of the points P with a circumradius of at most rMax, and the radii. Points
  within that radius of its centre decide such a triangle, so the triangles are found in strips of
  about n points that overlap by it, side by side, each keeping the centres between its bounds"""
  from concurrent.futures import ThreadPoolExecutor
  from scipy.spatial import Delaunay, QhullError
  if len(P) < 3:
    return np.zeros((0, 3), dtype=np.int64), np.zeros(0)
  ax = int(np.argmax(np.ptp(P, axis=0)))
  x = P[:, ax]
  bound = np.quantile(x, np.linspace(0, 1, len(P) // n + 2))
  bound[0], bound[-1] = -np.inf, np.inf

  def strip(lo, hi):
    s = np.flatnonzero((x >= lo - rMax - 3 * tol) & (x <= hi + rMax + 3 * tol))
    # fewer than three points, or points on one line, have no triangle
    try:
      T = s[Delaunay(P[s]).simplices]
    except (QhullError, ValueError):
      return np.zeros((0, 3), dtype=np.int64), np.zeros(0)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    u, v = b - a, c - a
    uu, vv = np.sum(u * u, axis=1), np.sum(v * v, axis=1)
    # the circumradius from the side lengths over twice the area, the centre from the first corner
    with np.errstate(divide="ignore", invalid="ignore"):
      area2 = 2 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
      R = np.sqrt(uu * vv) * np.linalg.norm(u - v, axis=1) / np.abs(area2)
      m = a[:, ax] + (1 - 2 * ax) * (uu * v[:, 1 - ax] - vv * u[:, 1 - ax]) / area2
    keep = (R <= rMax + tol) & (m >= lo - tol) & (m <= hi + tol)
    return T[keep], R[keep]

  with ThreadPoolExecutor(threads()) as pool:
    T, R = zip(*pool.map(strip, bound[:-1], bound[1:]))
  return np.concatenate(T), np.concatenate(R)


# ------------------------------------------------------------------ the sites

def closeLattice(l, P, present, alpha=3.1, measured=None, rMax=None, delaunay=False, tol=None):
  """the closing of the indexed cells on the padded raster of the lattice cells, or with delaunay
  the cells the alpha complex of the indexed positions fills; with the indexed cells, the cells
  outside the convex hull of the indexed cells, the pixel of every cell, the lattice index of the
  raster's first cell, the positions of flat raster cells and the covering circumradius of every
  cell (None for the closing); the padding leaves room for a closing by rMax. A cell of the
  padding of a grid is not measured and lies outside the map as a cell beyond the lattice does"""
  ij = l.ij
  n = len(ij)
  st = STENCIL[l.shape]
  rMax = alpha if rMax is None else rMax
  tol = l.dxy / 100 if tol is None else tol
  pad = int(np.ceil(2 * rMax)) + 4
  lo = (int(ij[:, 0].min()) - pad, int(ij[:, 1].min()) - pad)
  dims = (int(ij[:, 0].max()) - lo[0] + pad + 1, int(ij[:, 1].max()) - lo[1] + pad + 1)
  a, b = ij[:, 0] - lo[0], ij[:, 1] - lo[1]
  m = np.ones(n, dtype=bool) if measured is None else measured
  isPresent = np.zeros(dims, dtype=bool)
  pixelOf = np.full(dims, NO_PIXEL, dtype=np.int32)
  pixelOf[a[m], b[m]] = np.arange(n, dtype=np.int32)[m]
  isPresent[a[present], b[present]] = True
  # a cell with a measurement sits where it was measured, one without it one lattice step
  # per index from the nearest measured cell, so that the rings and the holes follow a
  # smooth distortion of the map as the measurements do and not the affine fit of the whole
  from scipy import ndimage
  near = ndimage.distance_transform_edt(pixelOf < 0, return_distances=False, return_indices=True)

  def cellPos(cells):
    sij = (np.stack(np.unravel_index(cells, dims), axis=1) + lo).astype(np.int32)
    nearest = pixelOf.reshape(-1)[np.ravel_multi_index((near[0].reshape(-1)[cells], near[1].reshape(-1)[cells]), dims)]
    return (P.take(nearest, axis=0) + (sij - ij.take(nearest, axis=0)).astype(P.dtype) @ l.A.T).astype(P.dtype), sij

  # the edge of the map is not the edge of a hole: beyond the convex hull of the indexed cells
  # the material counts as present while the closing erodes, so a gap along the edge closes
  # as one further in would
  outside = ~hullCells(isPresent)
  if delaunay:
    rMin = alphaComplexRadius(P[present].astype(float), np.column_stack([a, b])[present], lambda cells: cellPos(cells)[0].astype(float),
                              isPresent, rMax * l.dxy, tol, st)
    return (rMin <= alpha * l.dxy + tol) | isPresent, isPresent, outside, pixelOf, lo, cellPos, rMin
  closed = alphaClose(isPresent, l.A, alpha * l.dxy, st, outside)
  # a cell with material on more than half of its stencil is a one cell recess, which the
  # alpha shape fills; filling the mouth of a slit exposes the next cell
  while alpha >= 1:
    add = ~closed & (sum(dilate(closed, [s]).astype(int) for s in st) > len(st) // 2)
    if not add.any():
      break
    closed |= add
  return closed, isPresent, outside, pixelOf, lo, cellPos, None


def buildSites(l, P, present, alpha=3.1, measured=None, radii=None, connects=None, kinds=None, delaunay=False, tol=None):
  """classify every lattice cell and place the sites; radii are the closing radii of the pores,
  the pockets and the cracks the closing with alpha leaves open, each replacing alpha on the cells
  of its kind, decided with the criterion connects(i, j) on pairs of pixels and the kind codes
  given per pixel; None closes with alpha alone. With delaunay the alpha complex of the indexed
  positions fills the gaps and a radius bounds the circumradius of a filled triangle"""
  ij = l.ij
  r = alpha * l.dxy
  st = STENCIL[l.shape]
  tol = l.dxy / 100 if tol is None else tol
  radii = (alpha,) * 3 if radii is None else tuple(radii)
  rMax = max(a for a in (alpha, *radii) if np.isfinite(a))
  closed, isPresent, outside, pixelOf, lo, cellPos, rMin = closeLattice(l, P, present, alpha, measured, rMax, delaunay, tol)
  dims = closed.shape
  byKind = np.zeros(dims, dtype=bool)
  if any(a != alpha for a in radii):
    closed, byKind = closeKinds(closed, isPresent, outside, pixelOf, connects, kinds, l.A, alpha, radii, st, rMin, tol)[:2]
  closed, ext = openCorridors(closed, floodBorder(~closed, st), isPresent, outside, l.A, alpha, st, byKind, rMin, tol)
  material = ~ext
  filled = closed & ~isPresent                 # the neighbours grow into these
  # a cell reaches as far as the widest filled region, the steps from its farthest cell to one
  # not filled: the closing bounds that by alpha, a kind's radius does not, so it is measured
  reach = int(geoDist(~filled, filled, st, filled.size)[0][filled].max(initial=0))
  # the band, one ring outside, closes the map's cells; a band cell touching only filled cells,
  # or in a recess too wide for the closing, makes way for one further out, so that the outer
  # boundary runs straight across the filled cells
  band = dilate(material, st) & ext
  vacated = band & (~dilate(material & ~filled, st) | recesses(material, band, l.A, r, st))
  band = (band | dilate(vacated, st) & ext) & ~vacated
  dummy = dilate(material | band, st) & ext & ~band & ~vacated
  isSite = (material & ~filled) | band | dummy
  flat = np.flatnonzero(isSite.reshape(-1))
  ns = len(flat)
  lookup = np.full(dims, NO_PIXEL, dtype=np.int32)
  lookup.reshape(-1)[flat] = np.arange(ns, dtype=np.int32)
  # a cell of the outer rings carries no measurement even where one was made there: the
  # rings only bound the map's cells, and a ring cell that took its pixel would segment
  # into a grain of its own
  onMap = material.reshape(-1)[flat]
  pixel = np.where(onMap, pixelOf.reshape(-1)[flat], NO_PIXEL).astype(np.int32)
  pos, sij = cellPos(flat)
  # a site on the map without an indexed pixel is a hole, part of a notIndexed grain
  isHole = onMap & ~isPresent.reshape(-1)[flat]
  fill = fillDistance(filled, lo, P[present], ij[present], l.origin, l.A, st, cellPos) if filled.any() else None
  return siteSet(pos, sij, pixel, isHole, lookup, lo, fill, reach)


class fillDistance:
  """where a point lies to the cells the closing filled: the distance to the nearest other cell
  centre minus the one to the nearest filled, positive inside them, 0 where the two tie to
  rounding. On a rigid lattice both are
  among the four lattice points around the point, on a distorted one they are searched among the
  filled cells and the others within two cells of them"""

  def __init__(self, fill, lo, P, ij, origin, A, stencil, cellPos):
    self.lo, self.stencil, self.cellPos = np.asarray(lo), stencil, cellPos
    dxy = (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1])) / 2
    # to 1e-7 of a pixel, so that a grid whose positions are rounded keeps its right angles
    self.p0, self.M = (dxy * np.round(np.asarray(x, dtype=float) / dxy, 7) for x in (origin, A.T))
    self.rigid = np.mean(np.linalg.norm(P - self.p0 - ij @ self.M, axis=1)) / dxy < 1e-2
    self.Minv = np.linalg.inv(self.M)
    self._setFill(fill)

  def _setFill(self, fill):
    self.fill = fill
    if not self.rigid:
      from scipy.spatial import cKDTree
      ring = dilate(dilate(fill, self.stencil), self.stencil) & ~fill
      self.F, self.O = (cKDTree(self.cellPos(np.flatnonzero(m))[0].astype(float)) for m in (fill, ring))

  def masked(self, fill):
    """the same test for the cells of another mask over the raster"""
    t = copy.copy(self)
    t._setFill(fill)
    return t

  def cell2pos(self, u):
    """the positions of the raster cells u, (i, j) from 0, also between the cells: the lattice on a
    rigid one, else bilinear between the positions of the cells around"""
    u = np.asarray(u, dtype=float).reshape(-1, 2)
    if self.rigid:
      return self.p0 + (u + self.lo) @ self.M
    f = np.floor(u)
    t, f = u - f, f.astype(np.int64)
    out = np.zeros((len(u), 2))
    for k in ((0, 0), (1, 0), (0, 1), (1, 1)):
      c = np.clip(f + k, 0, np.array(self.fill.shape) - 1)
      w = np.prod(np.where(k, t, 1 - t), axis=1)
      out += w[:, None] * self.cellPos(np.ravel_multi_index((c[:, 0], c[:, 1]), self.fill.shape))[0]
    return out

  @property
  def lattice(self):
    """the arguments of the compiled fill test of a rigid lattice: p0, its inverse basis, the basis,
    the raster and its offset"""
    return self.p0, self.Minv, self.M, self.fill, int(self.lo[0]), int(self.lo[1])

  def __call__(self, p, backend=None):
    p = np.ascontiguousarray(np.asarray(p, dtype=float).reshape(-1, 2))
    if not self.rigid:
      return self.O.query(p)[0] - self.F.query(p)[0]
    out = np.empty(len(p))
    # the points in one compiled loop, the NumPy form below as fallback and oracle
    loop = pixelKernel("fill", backend)
    if loop is not None:
      loop(p, *self.lattice, out)
      return out
    u = p - self.p0
    c = np.floor(u @ self.Minv)
    dF, dO = np.full(len(p), np.inf), np.full(len(p), np.inf)
    for k in ((0, 0), (1, 0), (0, 1), (1, 1)):
      IJ = c + k
      dist = np.linalg.norm(u - IJ @ self.M, axis=1)
      rc = (IJ - self.lo).astype(np.int64)
      inR = np.all((rc >= 0) & (rc < self.fill.shape), axis=1)
      isF = np.zeros(len(p), dtype=bool)
      isF[inR] = self.fill[rc[inR, 0], rc[inR, 1]]
      dF[isF] = np.minimum(dF[isF], dist[isF])
      dO[~isF] = np.minimum(dO[~isF], dist[~isF])
    with np.errstate(invalid="ignore"):
      return np.where((np.abs(dO - dF) <= 1e-12 * (dO + dF)) & np.isfinite(dO - dF), 0.0, dO - dF)


# ------------------------------------------------------------------ the local Voronoi

def candidateOffsets(A, kmax):
  """the lattice offsets within kmax steps, sorted by their ideal physical distance"""
  di, dj = np.meshgrid(np.arange(-kmax, kmax + 1), np.arange(-kmax, kmax + 1), indexing="ij")
  offs = np.stack([di.reshape(-1), dj.reshape(-1)], axis=1)
  offs = offs[np.any(offs != 0, axis=1)]
  d = np.linalg.norm(offs @ A.T, axis=1)
  p = np.argsort(d, kind="stable")
  return offs[p].astype(np.int64), d[p]


def candidateLevels(A, alpha, dtype, n=3):
  """the three candidate lists of increasing reach: the closing bounds the cell of a site
  with material all round it, and that is what the first covers; a site on the rim of a
  bay wider than the closing has no such bound, so the search grows for it. The lists after
  the first n are empty"""
  dxy = (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1])) / 2
  kmax = int(np.ceil(2 * alpha)) + 2
  levels = []
  for i, k in enumerate((kmax, 4 * kmax, 16 * kmax)):
    offs, d = candidateOffsets(A, k if i < n else 0)
    levels.append((offs, d.astype(dtype), dtype.type(1.5 * k * dxy)))
  return levels


# clip the cell of one site against one candidate list; True when an edge of the seed box
# survived, so the cell is not bounded by sites yet
def _cellOf(sites, s, offs, dIdeal, W, distortTol):
  p = sites.pos[s]
  a0, b0 = sites.ij[s, 0] - sites.offset[0], sites.ij[s, 1] - sites.offset[1]
  n1, n2 = sites.lookup.shape
  vs, gs = seedBox(p, W)
  rmax = W * np.sqrt(2)
  stillOpen = True
  for k in range(len(offs)):
    # a site further than twice the cell radius cannot cut it, but only once the cell is
    # closed: while an edge of the seed box survives the radius is the box's
    if not stillOpen and dIdeal[k] * (1 - distortTol) > 2 * rmax:
      break
    a, b = a0 + offs[k, 0], b0 + offs[k, 1]
    if not (0 <= a < n1 and 0 <= b < n2):
      continue
    s2 = sites.lookup[a, b]
    if s2 < 0:
      continue
    vs, gs = clipHalfPlane(vs, gs, p, sites.pos[s2], s2 + 1)
    rmax = np.sqrt(np.max(np.sum((np.array(vs) - p) ** 2, axis=1)))
    stillOpen = 0 in gs
  return vs, gs, stillOpen


def localVoronoiNumpy(sites, levels, distortTol=0.05):
  """the faces of every cell as (site, neighbour, v1, v2) with site < neighbour, the Python
  form of the compiled loop and its oracle; returns the faces and how many cells of the
  map stayed open"""
  faces = []
  unbounded = 0
  for s in range(len(sites)):
    isMap = sites.pixel[s] >= 0 or sites.isHole[s]
    vs, gs, stillOpen = [], [], True
    for lv, (offs, dIdeal, W) in enumerate(levels):
      if not (stillOpen and (lv == 0 or isMap)):
        break
      vs, gs, stillOpen = _cellOf(sites, s, offs, dIdeal, W, distortTol)
    m = len(vs)
    for i in range(m):
      g = gs[i] - 1
      if g < 0:
        unbounded += isMap
        continue
      if g > s:
        faces.append((s, g, vs[i][0], vs[i][1], vs[(i + 1) % m][0], vs[(i + 1) % m][1]))
  if not faces:
    return np.zeros((0, 2), dtype=np.int32), np.zeros((0, 4), dtype=sites.pos.dtype), unbounded
  f = np.array(faces, dtype=np.float64)
  return f[:, :2].astype(np.int32), f[:, 2:].astype(sites.pos.dtype), unbounded


def localVoronoi(sites, A, alpha=3.1, distortTol=0.05, backend=None):
  """the faces of the Voronoi cell of every site, clipped against the lattice neighbours within
  the reach alpha leaves, as (site, neighbour) pairs and their vertices, with how many cells of
  the map stayed open; compiled with a NumPy fallback"""
  # the longest list only where the shorter ones leave a cell open
  for n in (2, 3):
    levels = candidateLevels(np.asarray(A, dtype=sites.pos.dtype), alpha, sites.pos.dtype, n)
    out = localVoronoiNumba(sites, levels, distortTol, backend=backend)
    out = localVoronoiNumpy(sites, levels, distortTol) if out is None else out
    if out[2] == 0:
      break
  return out


# ------------------------------------------------------------------ the complex

def meshVertices(cells, verts, tol, backend=None, origin=0.0):
  """the vertices of the face list welded: a Voronoi vertex is computed once per cell that
  meets there, three or four on a lattice, and the copies are welded. The copies of one
  vertex differ by rounding, so a fine grid welds them, and the few that lie within
  rounding of a boundary of that grid are welded again on the half-shifted grid, which is
  where a single grid misses. The vertices sharing a cell of the tolerance grid through origin
  are then one, and a face shorter than the tolerance is dropped and its two vertices are one,
  however the map is distorted"""
  n = len(cells)
  xy = verts.reshape(-1, 2)
  # column by column, which NumPy reduces ten times faster than along the first axis
  lo = np.array([xy[:, 0].min(), xy[:, 1].min()], dtype=xy.dtype) if n else np.zeros(2)
  # the groups through one hashed pass over the points, the sorts below its fallback and oracle
  if n and xy.dtype == np.float64:
    out = weldNumba(xy, lo, tol * 1e-7, 50 * tol, backend=backend)
    if out is not None:
      group, first = out
      return _weldedMesh(cells, xy, tol, group, first, origin)
  u = (xy - lo) / (tol * 1e-7)
  _, _, group = np.unique(_gridKey(u), return_index=True, return_inverse=True)
  group = group.reshape(-1)
  nG = int(group.max(initial=-1)) + 1
  frac = u - np.floor(u)
  cand = np.flatnonzero(np.any((frac < 1e-3) | (frac > 1 - 1e-3), axis=1))
  if len(cand):
    from .segment import components
    _, f2, inv2 = np.unique(_gridKey(u[cand] + 0.5), return_index=True, return_inverse=True)
    inv2 = inv2.reshape(-1)
    gc = group[cand]
    group = np.unique(components(nG, gc[f2[inv2]], gc), return_inverse=True)[1].reshape(-1)[group]
    nG = int(group.max(initial=-1)) + 1
  # the first point of every group, without a sort
  first = np.empty(nG, dtype=np.int64)
  first[group[::-1]] = np.arange(len(group))[::-1]
  return _weldedMesh(cells, xy, tol, group, first, origin)


# the faces on the merged vertices: the first point of every group that shares a cell of the
# tolerance grid is one vertex, since cells at a near four way tie disagree on whether the
# vanishing face between two of them exists, and so are the ends of a face shorter than the
# tolerance, wherever they lie on that grid. The groups are taken in the order of their first
# points, so that the vertex is the same however the groups were numbered. The grid is rounded
# from origin, the first measurement, so its cells are centred on the vertices of a square lattice
def _weldedMesh(cells, xy, tol, group, first, origin):
  n = len(cells)
  if np.any(np.diff(first) < 0):
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    first, group = first[order], rank[group]
  from .segment import components
  _, low, inverse = np.unique(_gridKey((xy[first] - origin) / tol + 0.5), return_index=True, return_inverse=True)
  first, F, d = first[low], inverse.reshape(-1)[group].reshape(n, 2), xy[::2] - xy[1::2]
  short = np.flatnonzero(d[:, 0] ** 2 + d[:, 1] ** 2 <= tol ** 2)
  _, low, inverse = np.unique(components(len(first), *F[short].T), return_index=True, return_inverse=True)
  V, F = xy[first[low]], inverse.reshape(-1).astype(np.int32)[F]
  # the rows kept by index, which NumPy copies several times faster than by a mask
  keep = np.flatnonzero(F[:, 0] != F[:, 1])
  return V, F.take(keep, axis=0), cells.take(keep, axis=0)


# one integer per grid cell of points given in grid units
def _gridKey(u):
  key = np.floor(u).astype(np.int64)
  return key[:, 0] * (key[:, 1].max(initial=0) - key[:, 1].min(initial=0) + 1) + key[:, 1]


def decompose(ebsd, alpha=None, tol=None, backend=None, alphaPore=np.inf, alphaPocket=None, alphaCrack=0, kinds=None,
              criterion=None, delaunay=False):
  """the spatial decomposition of a map into one cell around every pixel, the cell complex
  calcGrains builds the grains from; MATLAB's spatialDecomposition

    cells = decompose(ebsd)              # the cells of the map
    cells = decompose(ebsd, alpha=5)     # wider holes filled
    cells = decompose(ebsd, delaunay=True)   # the gaps filled by the alpha complex

  The cell of a pixel is its Voronoi cell among the lattice neighbours within reach, so a
  cell of a square or hexagonal grid is its unit cell. The map must lie on a lattice; a map
  without one is refused.

  alpha decides what happens to regions of not indexed pixels. A region narrower than
  2 alpha pixel spacings is filled, the cells of its indexed neighbours growing into it. A
  wider one keeps its pixels as holes, which calcGrains makes a notIndexed grain, unless a filled
  path of at most 2 alpha steps joins it to the outside, of which it is then a part. The wider
  regions are pores, pockets, cracks or voids (classifyNotIndexed), and each kind closes with a
  radius of its own in place of alpha: by default a pore is filled whole and a crack left open.

  The vertices that the cells of neighbouring pixels compute each for themselves are welded
  into one, and so are the two ends of a face shorter than tol, which is dropped.

  Input
    ebsd - EBSD on a square or hexagonal lattice
  Output
    cells - cellComplex: the vertices V, the vertex pair F and the site pair of every face,
        the sites with the pixel each stands for (site2pixel), and the lattice
  Keywords
    alpha - the closing radius in pixel spacings, 3.1 by default: a not indexed region narrower
        than 2 alpha is filled and its neighbours grow in, a wider one is kept. With delaunay
        the circumradius bound of the alpha complex, 2.2 by default, a different quantity
    delaunay - fill the gaps by the alpha complex of the indexed pixels, the Delaunay triangles
        whose circumradius is at most alpha pixel spacings, instead of the closing with a disk;
        exact, where the closing is a raster approximation, and the choice for a large alpha
    alphaPore - the closing radius of the pores in place of alpha, inf by default, which fills
        them whole
    alphaPocket - the closing radius of the pockets, alpha by default
    alphaCrack - the closing radius of the cracks, 0 by default, which leaves them open
    kinds - the kind of every pixel, from classifyNotIndexed, edited or not
    criterion - the grainBoundaryCriterion the kinds are read with, by default the angle
        criterion with its default angle
    tol - the length below which a face between two cells is dropped and its ends are one
        vertex, by default a hundredth of the pixel spacing
    backend - 'numba' or 'numpy', the loops of the clipping and the welding; by default the
        preference 'kernels'
  See also
    calcGrains, classifyNotIndexed, EBSD.gridify, GrainReconstruction"""
  l = ebsd.lattice
  if l is None:
    raise ValueError("the map is not on a lattice, so it cannot be decomposed")
  alpha = defaultAlpha(alpha, delaunay)
  # in double precision, so that the copies of a vertex agree to rounding
  P = l.plane.to2d(ebsd.pos.data.reshape(-1, 3)).astype(float)
  present = ebsd.isIndexed.reshape(-1)
  if not present.any():
    raise ValueError("no indexed pixel is left to segment, e.g. every grain was below minPixel")
  crit = gbcAngle() if criterion is None else criterion
  # the rim test of the kinds reports nothing
  if getattr(crit, "verbose", False):
    crit = copy.copy(crit)
    crit.verbose = False

  # the criterion on pairs of pixels
  def connects(i, j):
    return np.asarray(connectivity(crit, ebsd, i, j)) > 0

  radii = (alphaPore, alpha if alphaPocket is None else alphaPocket, alphaCrack)
  tol = l.dxy / 100 if tol is None else tol
  sites = buildSites(l, P, present, alpha, None if ebsd._pad is None else ~ebsd._pad.reshape(-1), radii, connects, kindCodes(kinds), delaunay, tol)
  cells, verts, unbounded = localVoronoi(sites, l.A, max(alpha, sites.reach), backend=backend)
  if unbounded:
    warnings.warn(f"the decomposition left {unbounded} cells of the map open; its sites reach beyond the closing")
  V, F, cells = meshVertices(cells, verts, tol, backend=backend, origin=P[0])
  keep = joinHoles(sites, cells)
  return cellComplex(V.astype(ebsd.pos.data.dtype), F[keep], cells[keep], sites, l.A, l.plane, l.shape)


def defaultAlpha(alpha, delaunay=False):
  """alpha as given, or its default: 3.1 for the closing, 2.2 for the alpha complex"""
  return (2.2 if delaunay else 3.1) if alpha is None else alpha


def joinHoles(sites, cells):
  """the empty cells of a notIndexed hole join the smallest measured pixel of the hole, the
  cells it shares faces with, so that a hole of absent and measured pixels is one notIndexed
  grain and a hole without any measured pixel stays empty; returns the index of the faces that
  remain, the ones between two cells of one pixel go"""
  h = sites.isHole
  empty = h & (sites.pixel < 0)
  if not empty.any():
    return slice(None)
  from .segment import components
  both = h[cells[:, 0]] & h[cells[:, 1]]
  lab = components(len(sites), cells[both, 0], cells[both, 1])
  rep = np.full(len(sites), np.iinfo(np.int32).max, dtype=np.int64)
  has = h & (sites.pixel >= 0)
  np.minimum.at(rep, lab[has], sites.pixel[has])
  join = empty & (rep[lab] < np.iinfo(np.int32).max)
  sites.pixel = sites.pixel.copy()
  sites.pixel[join] = rep[lab[join]]
  p = sites.pixel[cells]
  return np.flatnonzero((p[:, 0] != p[:, 1]) | (p[:, 0] < 0))


def splitPinches(c):
  """split the vertices where the outer boundary touches itself: four outer faces meeting in
  one vertex, a tie of the Voronoi decomposition on the lattice, let two cells touch in a single
  point. The vertex becomes two, half a pixel apart; inside the filled cells the two cells share
  the face between them, elsewhere the outside passes between them"""
  px = c.sites.pixel[c.cells]
  nC = (px >= 0).sum(axis=1)
  # the vertices of four faces against the outside, then those of no other face of a cell
  cand = np.flatnonzero(np.bincount(c.F[nC == 1].reshape(-1), minlength=len(c.V)) == 4)
  if len(cand) == 0:
    return c
  near = np.isin(c.F, cand).any(axis=1) & (nC > 0)
  isP = np.zeros(len(c.V), dtype=bool)
  isP[cand] = np.bincount(c.F[near].reshape(-1), minlength=len(c.V))[cand] == 4
  if not isP.any():
    return c
  cell = px.max(axis=1)
  side = np.where(px[:, 0] >= 0, c.cells[:, 0], c.cells[:, 1])
  # the four faces at every pinch, a row per pinch in vertex order, and the new vertex of each
  f, k = np.nonzero(isP[c.F] & (nC > 0)[:, None])
  E = f[np.lexsort((f, c.F[f, k]))].reshape(-1, 4)
  v = np.flatnonzero(isP)
  n = len(c.V) + np.arange(len(v))
  inside = np.zeros(len(v), dtype=bool) if c.inFill is None else c.inFill(c.V[v]) > c.dxy / 100
  V, F = np.vstack([c.V, np.zeros((len(v), 2))]), c.F.copy()
  for k, e in enumerate(E):
    # the four faces counterclockwise, the first two around one cell
    u = V[F[e].sum(axis=1) - v[k]] - V[v[k]]
    o = np.argsort(np.arctan2(u[:, 1], u[:, 0]), kind="stable")
    if cell[e[o[0]]] != cell[e[o[1]]]:
      o = np.roll(o, -1)
    E[k], u = e[o], u[o] / np.linalg.norm(u[o], axis=1)[:, None]
    keep, move = ([1, 2], [3, 0]) if inside[k] else ([0, 1], [2, 3])
    w = u[move].sum(axis=0)
    V[n[k]] = V[v[k]] + c.dxy / 4 * w / np.linalg.norm(w)
    w = u[keep].sum(axis=0)
    V[v[k]] = V[v[k]] + c.dxy / 4 * w / np.linalg.norm(w)
    F[E[k, move]] = np.where(F[E[k, move]] == v[k], n[k], F[E[k, move]])
  # a join inside the filled cells is a face of the two cells across it
  F = np.vstack([F, np.column_stack([v[inside], n[inside]])])
  cells = np.vstack([c.cells, np.sort(side[E[inside][:, [0, 2]]], axis=1)])
  return cellComplex(V.astype(c.V.dtype), F.astype(c.F.dtype), cells.astype(c.cells.dtype), c.sites, c.A, c.plane, c.shape)

__all__ = ["decompose", "cellComplex"]
