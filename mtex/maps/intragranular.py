# intragranular quantities: how the orientation changes from pixel to pixel (MATLAB
# @EBSD/gradient, gradientX, gradientY, gradientZ, curvature, KAM, calcGROD, grainMean,
# spatialProfile, calcMisorientation; Julia intragranular.jl)
#
#   gx, gy = ebsd.gradient(), ebsd.gradient(stencil='full'), ebsd.gradient(v), ebsd.gradientX()
#   ebsd.curvature(), ebsd.KAM(order=2, threshold=10 * degree, max=True, weights=f, radius=r)
#   ebsd.calcGROD(grains), ebsd.calcGROD(grains, rotRef), ebsd.grainMean(prop, grains, method, ulim=, llim=)
#   ebsd.spatialProfile(xy), ebsd.spatialProfile(x, y), ebsd.calcMisorientation(ebsd2, sampleSize=, minDistance=)
#
# Every one of these reads the map through its lattice, so a rotated, a sheared, a
# hexagonal grid and a list that is on a lattice without being stored as one are the same
# code. One gradient, three neighbourhoods, one solver: the one sided difference and the two
# least squares fits are the same normal equations over a different set of neighbours. The
# gradient is taken along the axes of the plane of the map and returned as a framed vector,
# the left tangent vector at the orientation of its own pixel, whose components live in the
# specimen frame. A difference across a grain boundary is not a derivative: a pair is
# compared only when both sides are indexed, of one phase and, where the map knows its
# grains, of one grain.
from __future__ import annotations

import numpy as np

from ..geometry.arguments import asFunction, refuseFlags
from ..geometry.kernels import closestImage, qconj, qmul
from ..geometry.orientation import orientation
from ..geometry.quaternion import rotation
from ..geometry.symreduce import chordAngle
from ..geometry.tangent import rotationVector
from ..geometry.vector3d import vector3d
from .criteria import phaseGroups
from .ebsd import EBSD
from .grains import _at, _positionTable
from .kernels import pixelKernel
from ..geometry.install import install

IDENTITY = np.array([[1.0, 0.0, 0.0, 0.0]])



# ------------------------------------------------------------------ the neighbourhood

def mapLattice(ebsd):
  """the lattice a map is measured on, or an error naming what is missing"""
  if ebsd.lattice is None:
    raise ValueError("the map is not on a lattice, so it has no neighbours")
  return ebsd.lattice


def latticeLookup(l):
  """the measurement at every lattice index, -1 where the lattice carries none; built once per
  index array, which a lattice never changes, and read only"""
  cached = getattr(l, "_lookup", None)
  if cached is not None and cached[0] is l.ij:
    return cached[1]
  lk = np.full((int(l.ij[:, 0].max()) + 1, int(l.ij[:, 1].max()) + 1), -1, dtype=np.int64)
  lk[l.ij[:, 0], l.ij[:, 1]] = np.arange(len(l.ij))
  lk.flags.writeable = False
  l._lookup = (l.ij, lk)
  return lk


def neighbourAt(lk, ij, off):
  """the measurement at every index shifted by an offset, -1 where the map has none, and
  whether the shifted index is still inside the lattice"""
  i, j = ij[:, 0] + off[0], ij[:, 1] + off[1]
  inside = (i >= 0) & (i < lk.shape[0]) & (j >= 0) & (j < lk.shape[1])
  nb = np.full(len(ij), -1, dtype=np.int64)
  nb[inside] = lk[i[inside], j[inside]]
  return nb, inside


class mapPairs:
  """what a comparison of two measurements needs, gathered once: a pair the orientation field
  is continuous across is indexed on both sides, of one phase and of one grain"""

  def __init__(self, ebsd):
    self.rot = np.ascontiguousarray(ebsd.rotations.data, dtype=float).reshape(-1, 4)
    # a NaN rotation is NaN in every coordinate, so the first tells
    self.indexed = ebsd.isIndexed.reshape(-1) & ~np.isnan(self.rot[:, 0])
    self.phase = ebsd.phaseId.reshape(-1)
    self.grain = ebsd.prop["grainId"].reshape(-1) if "grainId" in ebsd.prop else None
    self.CSList = ebsd.CSList
    self.G = {int(p): ebsd.CSList[int(p)].sym.properGroup().rotations().data.reshape(-1, 4).astype(float)
              for p in np.unique(self.phase) if ebsd.CSList.isIndexed(int(p))}

  def groupTable(self):
    """the proper groups as one table indexed by phase, and their sizes"""
    Gall, nG, _ = phaseGroups(self.CSList)
    return Gall, nG

  def arrays(self):
    """what the kernels read: the grain ids, or a dummy where the map has none"""
    grain = np.zeros(len(self.rot), dtype=np.int64) if self.grain is None else np.ascontiguousarray(self.grain, dtype=np.int64)
    return np.ascontiguousarray(self.indexed), np.ascontiguousarray(self.phase, dtype=np.int64), grain, self.grain is not None

  def comparable(self, a, b):
    """the mask of the pairs (a, b) the orientation field is continuous across: b a measurement,
    both indexed, of one phase and, where the map has grains, of one grain"""
    ok = (b >= 0)
    bb = np.maximum(b, 0)
    ok &= self.indexed[a] & self.indexed[bb] & (self.phase[a] == self.phase[bb])
    if self.grain is not None:
      ok &= self.grain[a] == self.grain[bb]
    return ok

  def closest(self, a, b):
    """the image of the orientation of b closest to that of a, phase by phase"""
    out = np.empty((len(a), 4))
    for p, G in self.G.items():
      sel = self.phase[a] == p
      if sel.any():
        out[sel] = closestImage(self.rot[a[sel]], self.rot[b[sel]], IDENTITY, G)[1]
    return out

  def tangentTo(self, a, b):
    """the left tangent vector pointing from a to b, in specimen coordinates"""
    return rotationVector(qmul(self.closest(a, b), qconj(self.rot[a])))

  def misAngle(self, a, b):
    """the misorientation angle of a pair, from the chord to the closest element"""
    return chordAngle(self.rot[a], self.closest(a, b))


def neighbourBall(l, order=None, radius=None):
  """the offsets of the lattice reachable in that many steps over its stencil, or within a
  physical distance over as many steps as it takes to reach it; the neighbourhood KAM and the
  denoising filters average over

    offs = neighbourBall(ebsd.lattice, 1)          # the nearest neighbours, the stencil
    offs = neighbourBall(ebsd.lattice, 2)          # the neighbours up to the second order
    offs = neighbourBall(ebsd.lattice, radius=0.7) # the neighbours within 0.7 scan units

  The offsets are integer steps (i, j) along the two lattice directions, the pixel itself
  left out, sorted. With a radius the walk goes as many steps as the shortest step of the
  stencil needs to reach it, and keeps the offsets whose physical length is at most radius.

  Input
    l - lattice, ebsd.lattice
  Output
    offs - (n, 2) int array of the offsets
  Keywords
    order - the number of steps over the stencil
    radius - the largest physical distance, in the scan unit, which replaces order
  See also
    KAM, lattice"""
  st = [tuple(int(x) for x in o) for o in l.stencil]
  if radius is not None:
    step = min(np.linalg.norm(l.A @ np.array(o, dtype=float)) for o in st)
    order = int(np.ceil(radius / step)) + 1
  seen, front = {(0, 0)}, [(0, 0)]
  for _ in range(order):
    nxt = []
    for f in front:
      for s in st:
        v = (f[0] + s[0], f[1] + s[1])
        if v not in seen:
          seen.add(v)
          nxt.append(v)
    front = nxt
  offs = np.array(sorted(v for v in seen if v != (0, 0)), dtype=np.int64).reshape(-1, 2)
  if radius is not None:
    offs = offs[np.linalg.norm(offs @ l.A.T, axis=1) <= radius]
  return offs


# ------------------------------------------------------------------ the gradient

STENCILS = ("oneSided", "lattice", "full")


def gradient(ebsd, direction=None, stencil="oneSided"):
  """the derivative of the orientation along the two axes of the plane of the map, per unit
  length, as a pair of framed vectors; or along a direction of the specimen; MATLAB's
  EBSD.gradient

    gX, gY = gradient(ebsd)                    # one sided differences
    gX, gY = gradient(ebsd, stencil='lattice') # least squares over the stencil of the lattice
    gX, gY = gradient(ebsd, stencil='full')    # least squares with the diagonals
    gD = gradient(ebsd, xvector)               # the derivative along a direction of the specimen

  The derivative at a pixel is the rotation vector of the step to its neighbour divided by
  the step length, a vector of the left tangent space, fitted over several neighbours. Only
  comparable neighbours count: inside the map, indexed, of the same phase and, where the map
  carries grain ids, of the same grain. A pixel whose neighbours do not span two directions
  gets NaN, as does every pixel of a map of a single row.

  The stencil chooses the neighbours:

  - 'oneSided', the default: the next pixel along each of the two lattice directions, the
  previous one only where the map ends; NaN where a neighbour inside the map is missing or not
  comparable.
  - 'lattice' (MATLAB's '1hop'): a least squares fit over the axial neighbours, four on a
  square grid and six on a hexagonal one, the central difference in the interior.
  - 'full': a least squares fit over all eight neighbours, which leaves the fewest pixels NaN.

  MATLAB returns the derivatives along the lattice directions with the basis as second output;
  the port returns them along the axes of the plane of the map. A direction off the plane of
  the map gives NaN.

  Input
    ebsd - EBSD on a lattice, of one phase or several
    direction - vector3d of the specimen, or three coordinates; without it both axes
  Output
    gX, gY - vector3d, the derivatives along the two axes of the plane of the map, of the
        shape of the map
    gD - vector3d, the derivative along direction
  Keywords
    stencil - 'oneSided', 'lattice' ('1hop') or 'full', the neighbours it is taken from
  See also
    gradientX, gradientY, curvature, calcGND, weightedBurgersVec"""
  if direction is not None:
    gx, gy = gradient(ebsd, stencil=stencil)
    if ebsd.size == 0:
      return gx
    pl = mapLattice(ebsd).plane
    d = np.asarray(direction.data if isinstance(direction, vector3d) else direction, dtype=float).reshape(3)
    d = d / np.linalg.norm(d) if np.linalg.norm(d) else d
    if abs(d @ pl.normal) > 1e-10:
      return vector3d(np.full(ebsd.shape + (3,), np.nan), frame=ebsd.frame)
    return vector3d((d @ pl.e1) * gx.data + (d @ pl.e2) * gy.data, frame=ebsd.frame)
  # MATLAB's name of the axial stencil
  stencil = "lattice" if stencil == "1hop" else stencil
  if stencil not in STENCILS:
    raise ValueError(f"the stencil is 'oneSided', 'lattice' ('1hop') or 'full', not {stencil!r}")
  # an empty map has empty derivatives
  if ebsd.size == 0:
    z = np.zeros(ebsd.shape + (3,))
    return vector3d(z, frame=ebsd.frame), vector3d(z.copy(), frame=ebsd.frame)
  l = mapLattice(ebsd)
  lk, m = latticeLookup(l), mapPairs(ebsd)
  if stencil == "oneSided":
    offs = [(1, 0), (0, 1)]
  elif stencil == "lattice":
    offs = [tuple(int(x) for x in o) for o in l.stencil]
  else:
    offs = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
  offs = np.array(offs, dtype=np.int64).reshape(-1, 2)
  D = offs @ l.A.T.astype(float)
  loop = pixelKernel("gradient")
  if loop is not None:
    n = len(l.ij)
    gx, gy = np.empty((n, 3)), np.empty((n, 3))
    indexed, phase, grain, hasGrain = m.arrays()
    Gall, nG = m.groupTable()
    loop(m.rot, indexed, phase, grain, hasGrain, lk, np.ascontiguousarray(l.ij, dtype=np.int64), offs, np.ascontiguousarray(D), stencil == "oneSided",
         Gall, nG, gx, gy)
  else:
    gx, gy = _gradientNumpy(l, lk, m, offs, D, stencil == "oneSided")
  return vector3d(gx.reshape(ebsd.shape + (3,)), frame=ebsd.frame), vector3d(gy.reshape(ebsd.shape + (3,)), frame=ebsd.frame)


# the same normal equations assembled with bincount over all pixels, one offset at a time
def _gradientNumpy(l, lk, m, offs, D, oneSided):
  n = len(l.ij)
  m11 = m12 = m22 = np.zeros(n)
  r1, r2 = np.zeros((n, 3)), np.zeros((n, 3))
  bad = ~m.indexed
  k = np.arange(n)
  for o, d0 in zip(offs, D):
    o = (int(o[0]), int(o[1]))
    nb, inside = neighbourAt(lk, l.ij, o)
    d = np.broadcast_to(d0, (n, 2)).copy()
    if oneSided:
      # the one sided stencil steps backwards where the map ends, and nowhere else
      back = ~inside
      nb[back] = neighbourAt(lk, l.ij[back], (-o[0], -o[1]))[0]
      d[back] *= -1
    ok = m.comparable(k, nb)
    if oneSided:
      bad |= ~ok
    if not ok.any():
      continue
    h = m.tangentTo(k[ok], nb[ok])
    d = d[ok]
    m11 = m11 + np.bincount(k[ok], d[:, 0] ** 2, n)
    m12 = m12 + np.bincount(k[ok], d[:, 0] * d[:, 1], n)
    m22 = m22 + np.bincount(k[ok], d[:, 1] ** 2, n)
    r1[ok] += d[:, :1] * h
    r2[ok] += d[:, 1:] * h
  # two independent neighbour directions are what makes the fit solvable
  det = m11 * m22 - m12 ** 2
  s = ~bad & (det > 1e-10 * m11 * m22) & (det > 0)
  gx, gy = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
  gx[s] = (m22[s, None] * r1[s] - m12[s, None] * r2[s]) / det[s, None]
  gy[s] = (m11[s, None] * r2[s] - m12[s, None] * r1[s]) / det[s, None]
  return gx, gy


def gradientX(ebsd, stencil="oneSided"):
  """the derivative of the orientation along the specimen x axis per unit length, gradient(ebsd,
  xvector); MATLAB's EBSD.gradientX

    gX = gradientX(ebsd)                    # one sided differences
    gX = gradientX(ebsd, stencil='full')    # least squares with the diagonals

  The stencil is that of gradient.

  Input
    ebsd - EBSD of one phase
  Output
    gX - vector3d, of the shape of the map
  Keywords
    stencil - 'oneSided', 'lattice' ('1hop') or 'full', the neighbours it is taken from
  See also
    gradient, curvature"""
  return gradient(ebsd, [1.0, 0.0, 0.0], stencil=stencil)


def gradientY(ebsd, stencil="oneSided"):
  """the derivative of the orientation along the specimen y axis per unit length, gradient(ebsd,
  yvector); MATLAB's EBSD.gradientY

    gY = gradientY(ebsd)                    # one sided differences
    gY = gradientY(ebsd, stencil='full')    # least squares with the diagonals

  The stencil is that of gradient.

  Input
    ebsd - EBSD of one phase
  Output
    gY - vector3d, of the shape of the map
  Keywords
    stencil - 'oneSided', 'lattice' ('1hop') or 'full', the neighbours it is taken from
  See also
    gradient, curvature"""
  return gradient(ebsd, [0.0, 1.0, 0.0], stencil=stencil)


def gradientZ(ebsd, stencil="oneSided"):
  """the derivative of the orientation along the specimen z axis per unit length, gradient(ebsd,
  zvector); MATLAB's EBSD.gradientZ

    gZ = gradientZ(ebsd)                    # one sided differences
    gZ = gradientZ(ebsd, stencil='full')    # least squares with the diagonals

  The stencil is that of gradient. A planar map has the derivative only where z lies in its
  plane, and is NaN elsewhere.

  Input
    ebsd - EBSD of one phase
  Output
    gZ - vector3d, of the shape of the map
  Keywords
    stencil - 'oneSided', 'lattice' ('1hop') or 'full', the neighbours it is taken from
  See also
    gradient, curvature"""
  return gradient(ebsd, [0.0, 0.0, 1.0], stencil=stencil)


# ------------------------------------------------------------------ the curvature

def curvature(ebsd, stencil="oneSided"):
  """the curvature tensor of every pixel, kappa = d omega / d x, in the specimen frame per scan
  unit; MATLAB's EBSD.curvature, the incomplete curvature tensor

    kappa = curvature(ebsd)                    # from one sided differences
    kappa = curvature(ebsd, stencil='full')    # from the least squares fit with the diagonals

  Its rows are the components of the rotation vector and its columns the directions of the
  specimen, assembled from the gradient along the two axes of the plane of the map. A two
  dimensional map says nothing about how the orientation changes along its normal, so every
  column the normal reaches is unknown and NaN.

  Input
    ebsd - EBSD of one phase
  Output
    kappa - curvatureTensor, of the shape of the map
  Keywords
    stencil - 'oneSided', 'lattice' ('1hop') or 'full', passed to gradient
  See also
    gradient, calcGND, dislocationDensityTensor"""
  from ..tensors.tensor import curvatureTensor
  gx, gy = gradient(ebsd, stencil=stencil)
  if ebsd.size == 0:
    return curvatureTensor(np.zeros(ebsd.shape + (3, 3)), ebsd.frame, unit=f"1/{ebsd.scanUnit}")
  pl = mapLattice(ebsd).plane
  unknown = np.abs(pl.normal) > 1e-10
  a, b = np.ascontiguousarray(gx.data, dtype=float), np.ascontiguousarray(gy.data, dtype=float)
  loop = pixelKernel("planeTensor")
  if loop is not None:
    M = np.empty(a.shape + (3,))
    loop(a.reshape(-1, 3), b.reshape(-1, 3), np.asarray(pl.e1, dtype=float), np.asarray(pl.e2, dtype=float), unknown, M.reshape(-1, 3, 3))
  else:
    M = a[..., :, None] * pl.e1[None, :] + b[..., :, None] * pl.e2[None, :]
    M[..., :, unknown] = np.nan
  return curvatureTensor(M, ebsd.frame, unit=f"1/{ebsd.scanUnit}")


# ------------------------------------------------------------------ the weighted Burgers vector

def weightedBurgersVec(ebsd, *args, windowSize=1, stencil="oneSided", gradient=False):
  """the weighted Burgers vector: the net Burgers vector of the dislocations crossing the map
  per unit area, by the integral or the gradient method; MATLAB's weightedBurgersVec

    W = weightedBurgersVec(ebsd)                           # in specimen coordinates, a 3 x 3 loop
    W = weightedBurgersVec(ebsd, windowSize=2)             # around a loop of 5 x 5 pixels
    W = ebsd.orientations.inv() * weightedBurgersVec(ebsd) # in crystal coordinates
    W = weightedBurgersVec(ebsd, gradient=True)            # from the orientation gradient

  The weighted Burgers vector of Wheeler et al. is computed by one of two methods:

  - the integral method, the default: the crystal coordinates of the specimen x and y axes
  summed around a square loop of 2 windowSize + 1 pixels about every pixel. It needs a gridded
  map of one indexed phase. A loop that leaves the map, meets a non indexed pixel or, after
  calcGrains, leaves the grain gives NaN, so a larger window leaves more pixels NaN.
  - the gradient method, gradient=True: the column of Nye's tensor along the normal of the map,
  from the curvature of the nearest neighbours. It runs on a list and on a map of several
  phases as well.

  The vectors are in the specimen frame, per scan unit. windowSize is a whole number of at
  least 1.

  Input
    ebsd - EBSD, of one indexed phase and gridified for the integral method
  Output
    W - vector3d of the shape of the map, in the specimen frame
  Keywords
    windowSize - the half width of the loop of the integral method, in pixels
    stencil - the stencil of the derivatives of the gradient method, 'oneSided', 'lattice' or
        'full'
    gradient - use the gradient method instead of the integral one
  References
    J. Wheeler, E. Mariani, S. Piazolo, D.J. Prior, P. Trimby, M.R. Drury, The weighted
        Burgers vector: a new quantity for constraining dislocation densities and types using
        electron backscatter diffraction on 2D sections through crystalline materials,
        J. Microscopy 233 (2009) 482-494
  See also
    curvature, calcGND, curvatureTensor.dislocationDensity, WBV"""
  from scipy.ndimage import correlate, maximum_filter, minimum_filter
  from ..analysis.mechanics import dislocationDensity
  refuseFlags(args, "weightedBurgersVec")
  if not gradient and (int(windowSize) != windowSize or windowSize < 1):
    raise ValueError(f"the window of the integral method is a whole number of pixels, at least 1, not {windowSize!r}")
  if gradient:
    alpha = dislocationDensity(curvature(ebsd, stencil=stencil))
    return vector3d(alpha.M[..., :, 2], frame=ebsd.frame)
  if not ebsd.isGridded:
    raise ValueError("the integral method runs on the rows and columns of a map: gridify it first")
  # every orientation the equivalent nearest the last measured one of its grain, as MATLAB's
  # projectIntoFundamentalRegion of a map, so that the loop sums no jumps between equivalents
  # a map without grains is one grain
  gid = np.asarray(ebsd.prop["grainId"]) if "grainId" in ebsd.prop else np.ones(ebsd.shape)
  gid = np.where(ebsd.isIndexed, gid, 0).reshape(-1).astype(np.int64)
  last = np.zeros(gid.max(initial=0) + 1, dtype=np.int64)
  np.maximum.at(last, gid, np.arange(gid.size))
  oris = ebsd.orientations
  ori = oris.projectIntoFundamentalRegion(oris.reshape(-1)[last[gid]].reshape(ebsd.shape))
  oriX, oriY = ((ori.inv() * vector3d(v, frame=ebsd.frame)).data for v in ([1.0, 0, 0], [0, 1.0, 0]))
  w = int(windowSize)
  fY = np.zeros((2 * w + 1, 2 * w + 1))
  fY[:, 0], fY[:, -1] = -1, 1
  fY[[0, -1], 0], fY[[0, -1], -1] = -0.5, 0.5
  fX = -fY.T
  W = np.stack([correlate(oriX[..., c], fX, mode="constant") + correlate(oriY[..., c], fY, mode="constant") for c in range(3)], axis=-1)
  # a loop reaching into another grain, a missing pixel or over the rim has no value
  g = np.where(ebsd.isIndexed, gid.reshape(ebsd.shape).astype(float), -1.0)
  W[maximum_filter(g, 2 * w + 1, mode="constant", cval=-2) != minimum_filter(g, 2 * w + 1, mode="constant", cval=-2)] = np.nan
  d = float(np.min(np.linalg.norm(mapLattice(ebsd).A, axis=0)))
  W = ori * vector3d(W, frame=ori.CS)
  return vector3d(W.data / (4 * w ** 2 * d), frame=ebsd.frame)


# ------------------------------------------------------------------ KAM

def KAM(ebsd, order=1, radius=None, threshold=np.inf, max=False, weights=None):
  """the kernel average misorientation: the mean misorientation angle of every pixel to its
  neighbours; MATLAB's KAM

    kam = ebsd['Forsterite'].KAM()                         # the nearest neighbours
    kam = KAM(ebsd, threshold=10*degree)                   # misorientations above 10 degree left out
    kam = KAM(ebsd, order=2)                               # the neighbours up to the second order
    kam = KAM(ebsd, radius=3*ebsd.lattice.dxy)             # the neighbours within a distance
    kam = KAM(ebsd, order=3, weights=lambda d: np.exp(-(d / dxy)**2))  # weighted by the distance
    kam = KAM(ebsd, max=True)                              # the largest angle instead of the mean

  The neighbours of a pixel are those within order steps over the stencil of the lattice,
  square or hexagonal, or within a physical radius. Only neighbours of the same phase, both
  indexed, count, and on a map that carries grain ids (after calcGrains) only those of the
  same grain, so the grain boundaries are left out. A pixel with no neighbour to compare with
  is NaN. The map needs no grid: the lattice of a list is used too. The angles are in radian.

  Input
    ebsd - EBSD
  Output
    kam - array of the shape of the map, the angles in radian
  Keywords
    order - the neighbours up to this many steps over the lattice
    radius - the neighbours up to this distance, in the scan unit, instead of order
    threshold - a misorientation angle above it is left out
    max - the largest misorientation angle instead of the mean
    weights - a function of the distance of a neighbour, its weight in the mean

  Example
  Compute nearest-neighbour KAM within reconstructed Forsterite grains. The small
  sample is downloaded and cached on first use; all displayed angles are in degrees.

    import numpy as np
    import matplotlib.pyplot as plt
    from mtex import mtexdata, calcGrains, KAM, degree, plot, hold, mtexColorbar

    ebsd = mtexdata('small', verbose=False)['Forsterite']
    grains = calcGrains(ebsd, angle=10*degree, minPixel=5)
    kam = KAM(ebsd, order=1, threshold=2.5*degree)/degree
    print('Median KAM (degrees):', round(float(np.nanmedian(kam)), 3))
    print('Pixels with no accepted neighbour:', np.count_nonzero(~np.isfinite(kam)))
    plot(ebsd, kam, colorRange=(0, 2.5))
    mtexColorbar(title='KAM (degrees)')
    hold(True)
    plot(grains.boundary, lineWidth=1)
    hold(False)
    plt.show()

  calcGrains stores grain ids on the map, so comparisons across its grain boundaries are
  excluded. The threshold additionally rejects individual neighbour pairs above 2.5 degrees.
  KAM depends on scan spacing, neighbourhood and noise; it is not itself a strain measurement.

  See also
    calcGROD, gradient, calcGrains, EBSDKAM, EBSD3.KAM"""
  l = mapLattice(ebsd)
  offs = neighbourBall(l, order=order, radius=radius)
  w = np.ones(len(offs)) if weights is None else np.array([float(asFunction(weights)(np.linalg.norm(l.A @ o))) for o in offs])
  lk, m = latticeLookup(l), mapPairs(ebsd)
  loop = pixelKernel("kam")
  if loop is not None:
    out = np.empty(len(l.ij))
    indexed, phase, grain, hasGrain = m.arrays()
    Gall, nG = m.groupTable()
    loop(m.rot, indexed, phase, grain, hasGrain, lk, np.ascontiguousarray(l.ij, dtype=np.int64), np.ascontiguousarray(offs, dtype=np.int64),
         np.ascontiguousarray(w, dtype=float), float(threshold), bool(max), Gall, nG, out)
  else:
    out = _kamNumpy(l, lk, m, offs, w, threshold, max)
  return out.reshape(ebsd.shape)


# the same sums one offset at a time over all pixels
def _kamNumpy(l, lk, m, offs, w, threshold, maximal):
  n = len(l.ij)
  k = np.arange(n)
  acc, cnt, best = np.zeros(n), np.zeros(n), np.zeros(n)
  found = np.zeros(n, dtype=bool)
  for o, wo in zip(offs, w):
    nb = neighbourAt(lk, l.ij, (int(o[0]), int(o[1])))[0]
    ok = m.comparable(k, nb)
    if not ok.any():
      continue
    ang = m.misAngle(k[ok], nb[ok])
    keep = np.isfinite(ang) & (ang <= threshold)
    idx = k[ok][keep]
    found[idx] = True
    best[idx] = np.maximum(best[idx], ang[keep])
    acc[idx] += wo * ang[keep]
    cnt[idx] += wo
  out = np.full(n, np.nan)
  out[found] = best[found] if maximal else acc[found] / cnt[found]
  return out


# ------------------------------------------------------------------ GROD and grain means

def calcGROD(ebsd, grains=None, rotRef=None):
  """the grain reference orientation deviation, mis2mean: the misorientation of every pixel
  from the mean orientation of its grain, or from a given reference; MATLAB's calcGROD

    grains = calcGrains(ebsd)                  # the grain ids stored with the map
    GROD = calcGROD(ebsd, grains)              # the deviation from the grain mean
    GROD = calcGROD(ebsd, rotRef=oriRef)       # the deviation from a reference orientation

  The reference is taken over the symmetric equivalent closest to the pixel, so the deviation
  is the small rotation it is meant to be; its angle is the GROD angle. A pixel without a
  grain or not indexed is NaN. The map must hold one phase.

  Input
    ebsd - EBSD of one phase, with the grain ids calcGrains stores
  Output
    GROD - orientation, the misorientation of every pixel, of the shape of the map
  Keywords
    grains - grain2d whose meanRotation is the reference of its pixels
    rotRef - rotation, the reference of every pixel or of all, instead of the grains

  Example
  Compare each Forsterite orientation with the mean of its reconstructed grain.
  The small sample is downloaded and cached on first use.

    import numpy as np
    import matplotlib.pyplot as plt
    from mtex import mtexdata, calcGrains, calcGROD, degree, plot, hold, mtexColorbar

    ebsd = mtexdata('small', verbose=False)['Forsterite']
    grains = calcGrains(ebsd, angle=10*degree, minPixel=5)
    grod = calcGROD(ebsd, grains)
    omega = grod.angle()/degree
    print('Median deviation from grain mean (degrees):', round(float(np.nanmedian(omega)), 3))
    plot(ebsd, omega, colorRange=(0, 5))
    mtexColorbar(title='GROD angle (degrees)')
    hold(True)
    plot(grains.boundary, lineWidth=1)
    hold(False)
    plt.show()

  The result contains misorientations; angle extracts their magnitudes. GROD uses a grain
  reference, while KAM uses local neighbours. Select one indexed phase before calculating GROD;
  pixels without a reconstructed grain have no grain reference and give NaN.

  See also
    calcGrains, grainMean, KAM"""
  n = ebsd.size
  if rotRef is None:
    if grains is None:
      raise ValueError("calcGROD needs the grains, or a reference rotation")
    if "grainId" not in ebsd.prop:
      raise ValueError("the map carries no grain id; reconstruct it with calcGrains(ebsd)")
    pos = _at(_positionTable(grains.id), ebsd.prop["grainId"].reshape(-1))
    # one gather from the mean rotations behind a NaN row, which a pixel without a grain takes
    means = np.vstack([np.full((1, 4), np.nan), grains.meanRotation.data.reshape(-1, 4)])
    ref = np.take(means, pos + 1, axis=0)
  else:
    ref = np.broadcast_to(np.asarray(rotRef.data if isinstance(rotRef, rotation) else rotRef, dtype=float).reshape(-1, 4), (n, 4))
  ids = ebsd.indexedPhaseId
  if len(ids) != 1:
    raise ValueError("a grain reference deviation mixes no phases, so select one first: calcGROD(ebsd['name'], grains)")
  cs = ebsd.CSList[int(ids[0])]
  G = cs.sym.properGroup().rotations().data.reshape(-1, 4).astype(float)
  rot = np.ascontiguousarray(ebsd.rotations.data, dtype=float).reshape(-1, 4)
  # a NaN rotation is NaN in every coordinate, so the first tells
  ind = ebsd.isIndexed.reshape(-1) & ~np.isnan(ref[:, 0])
  loop = pixelKernel("grod")
  if loop is not None:
    out = np.empty((n, 4))
    loop(rot, np.ascontiguousarray(ref, dtype=float), np.ascontiguousarray(ind), G, len(G), out)
  else:
    out = np.full((n, 4), np.nan)
    img = closestImage(rot[ind], ref[ind], IDENTITY, G)[1]
    out[ind] = qmul(qconj(img), rot[ind])
  return orientation._fromRotation(out.reshape(ebsd.shape + (4,)), (cs, cs))


def grainMean(ebsd, prop, grains=None, method=np.mean, ulim=np.inf, llim=-np.inf):
  """the average of a property over each grain; MATLAB's grainMean

    meanG = grainMean(ebsd, ebsd.ci, grains)               # one value per grain
    meanE = grainMean(ebsd, ebsd.ci)                       # the value of its grain at every pixel
    maxG = grainMean(ebsd, ebsd.ci, grains, np.max)        # the maximum instead of the mean
    meanG = grainMean(ebsd, ebsd.ci, grains, llim=0.1)     # only the values above 0.1

  The grains are those of the grain ids the map carries, which calcGrains stores with it.
  A pixel without a grain and a grain without a value in the range are NaN.

  Input
    ebsd - EBSD with grain ids
    prop - array of a value per pixel, of the shape of the map
    grains - grain2d, for one value per grain in its order; without it one value per pixel
    method - the reduction of the values of a grain, a function of an array
  Output
    meanProp - array, a value per grain, or one per pixel of the shape of the map
  Keywords
    ulim - the largest value taken into the average
    llim - the smallest value taken into the average

  Example
  Average the GROD angle once per grain and map the same averages back to the pixels.
  The small Forsterite sample is downloaded and cached on first use.

    import numpy as np
    import matplotlib.pyplot as plt
    from mtex import mtexdata, calcGrains, calcGROD, grainMean, degree, plot, mtexColorbar

    ebsd = mtexdata('small', verbose=False)['Forsterite']
    grains = calcGrains(ebsd, angle=10*degree, minPixel=5)
    omega = calcGROD(ebsd, grains).angle()/degree
    perGrain = grainMean(ebsd, omega, grains)
    perPixel = grainMean(ebsd, omega)
    print('Per-grain shape:', perGrain.shape, 'Per-pixel shape:', perPixel.shape)
    print('First five grain means (degrees):', np.round(perGrain[:5], 3))
    plot(grains, perGrain, colorRange=(0, 5))
    mtexColorbar(title='Mean GROD angle (degrees)')
    plt.show()

  With grains supplied, the output follows grains.id; without it, each pixel receives its
  grain average. Averaging the deviation angle gives an angular spread, not a mean orientation.
  Use orientation.mean to average orientations with crystal symmetry.

  See also
    calcGrains, calcGROD, grain2d.meanOrientation, GrainOrientationParameters, GrainSpatialPlots"""
  if "grainId" not in ebsd.prop:
    raise ValueError("the map carries no grain id; reconstruct it with calcGrains(ebsd)")
  v = np.asarray(prop, dtype=float).reshape(-1)
  if len(v) != ebsd.size:
    raise ValueError(f"the property has {len(v)} values for {ebsd.size} measurements")
  gid = ebsd.prop["grainId"].reshape(-1).astype(np.int64)
  ok = (gid > 0) & (v >= llim) & (v <= ulim)
  n = int(gid.max(initial=0))
  if method is np.mean:
    # the mean as two sums per grain, equal to np.mean to rounding
    count = np.bincount(gid[ok], minlength=n + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
      per = np.where(count > 0, np.bincount(gid[ok], v[ok], minlength=n + 1) / count, np.nan)
  else:
    per = np.full(n + 1, np.nan)
    order = np.argsort(gid[ok], kind="stable")
    g, vs = gid[ok][order], v[ok][order]
    bounds = np.flatnonzero(np.concatenate([[True], g[1:] != g[:-1], [True]])) if len(g) else np.zeros(0, dtype=np.int64)
    for a, b in zip(bounds[:-1], bounds[1:]):
      per[g[a]] = method(vs[a:b])
  if grains is not None:
    ids = grains.id.astype(np.int64)
    return np.where(ids <= n, per[np.minimum(ids, n)], np.nan)
  return np.where(gid > 0, per[gid], np.nan).reshape(ebsd.shape)


# ------------------------------------------------------------------ profiles and pairs

def spatialProfile(ebsd, lineXY, y=None, radius=None):
  """the measurements along a polyline, in the order they are met, and the distance along the
  line of each of them; MATLAB's spatialProfile

    ebsdLine, dist = spatialProfile(ebsd, [15.5, 27], [20.5, 11])     # one segment, x and y
    ebsdLine, dist = spatialProfile(ebsd, xy)                         # a polyline, (N, 2) points
    ebsdLine, dist = spatialProfile(ebsd, xy, radius=1)               # a wider band

  A pixel belongs to the line when it lies within radius of one of its segments, half a step
  by default; a pixel at the joint of two segments is met once.

  Input
    ebsd - EBSD
    lineXY - (N, 2) array of the points of the line, or their x coordinates
    y - the y coordinates, when lineXY gives x
  Output
    ebsdLine - EBSD, the measurements along the line
    dist - array, the distance of each along the line from its first point
  Keywords
    radius - the half width of the band around the line, in the scan unit

  Example
  Extract a horizontal profile through the small Forsterite map and plot its
  misorientation relative to the first selected orientation. The sample is cached after its first download.

    import numpy as np
    import matplotlib.pyplot as plt
    from mtex import mtexdata, spatialProfile, degree

    ebsd = mtexdata('small', verbose=False)['Forsterite']
    y = float(np.median(ebsd.y))
    line = [[float(np.min(ebsd.x)), y], [float(np.max(ebsd.x)), y]]
    profile, distance = spatialProfile(ebsd, line)
    omega = profile.orientations.angle(profile.orientations[0])/degree
    print('Selected measurements:', profile.size)
    print('Distance increases:', bool(np.all(np.diff(distance) >= 0)))
    plt.plot(distance, omega, '.')
    plt.xlabel('Distance along profile (um)')
    plt.ylabel('Misorientation to first orientation (degrees)')
    plt.show()

  Distances use the scan unit and start at the first line endpoint. The default band extends
  half a lattice step on either side of the line; radius changes that band. Large jumps can
  mark different grains. This extracts measured pixels rather than interpolating an orientation field.

  See also
    EBSD.findByLocation, EBSDProfile"""
  if y is not None:
    lineXY = np.stack([np.asarray(lineXY, dtype=float).reshape(-1), np.asarray(y, dtype=float).reshape(-1)], axis=1)
  Q = np.asarray(lineXY.data if isinstance(lineXY, vector3d) else lineXY, dtype=float)
  l = mapLattice(ebsd)
  pl = l.plane
  if Q.ndim != 2 or Q.shape[1] not in (2, 3) or len(Q) < 2 or not np.all(np.isfinite(Q)):
    raise ValueError("the profile is a finite (N, 2) array of at least two points")
  Q = pl.to2d(Q) if Q.shape[1] == 3 else Q
  P = pl.to2d(ebsd.pos.data.reshape(-1, 3))
  r = l.dxy / 2 if radius is None else float(radius)
  idx, dist = [], []
  base = 0.0
  for a, b in zip(Q[:-1], Q[1:]):
    L = np.linalg.norm(b - a)
    if L == 0:
      continue
    u = (b - a) / L
    d = P - a
    t = d @ u
    hit = np.flatnonzero((t >= 0) & (t <= L) & (np.abs(u[0] * d[:, 1] - u[1] * d[:, 0]) <= r))
    hit = hit[np.argsort(t[hit], kind="stable")]
    idx.append(hit)
    dist.append(base + t[hit])
    base += L
  # a pixel at the joint of two pieces is met once
  idx = np.concatenate(idx) if idx else np.zeros(0, dtype=int)
  dist = np.concatenate(dist) if dist else np.zeros(0)
  once = np.ones(len(idx), dtype=bool)
  once[1:] = idx[1:] != idx[:-1]
  return ebsd[idx[once]], dist[once]


def calcMisorientation(ebsd, other=None, sampleSize=100000, minDistance=None, rng=None):
  """uncorrelated misorientations: those of random pairs of measurements far enough apart that
  they say nothing about one another; MATLAB's calcMisorientation of a map

    mori = calcMisorientation(ebsd['Forsterite'], sampleSize=1000)        # within one phase
    mori = calcMisorientation(ebsd['Forsterite'], minDistance=100)        # pairs at least 100 apart
    mori = calcMisorientation(ebsd['Forsterite'], ebsd['Enstatite'])      # between two phases

  This is the distribution an uncorrelated misorientation distribution is compared against.
  Both maps must hold one indexed phase. For orientations o1 of the first map and o2 of the
  second the misorientation is inv(o1) * o2, carrying the coordinates of the second crystal
  into those of the first. The pairs closer than minDistance are dropped from the sample, so
  fewer than sampleSize may come back. MATLAB's second output, the pairs of orientations, is
  not returned.

  Input
    ebsd - EBSD of one indexed phase
    other - EBSD of one indexed phase, by default the first map
  Output
    mori - orientation from the crystal frame of other to that of ebsd
  Keywords
    sampleSize - the number of pairs drawn
    minDistance - the least distance of a pair, in the scan unit; a hundredth of the diagonal
        of the first map by default
    rng - the seed or the numpy Generator of the draw
  See also
    calcMDF, grainBoundary.misorientation, MisorientationDistributionFunction"""
  other = ebsd if other is None else other
  # the pixels of the one indexed phase of each map, of which only the drawn ones are read
  p1 = ebsd._onePhase()
  idx1 = np.flatnonzero(ebsd.phaseId.reshape(-1) == p1)
  p2, idx2 = (p1, idx1) if other is ebsd else (other._onePhase(), None)
  idx2 = np.flatnonzero(other.phaseId.reshape(-1) == p2) if idx2 is None else idx2
  P1, P2 = ebsd.pos.data.reshape(-1, 3), other.pos.data.reshape(-1, 3)
  rng = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
  # far enough apart is a hundredth of the map by default, as in MTEX
  if minDistance is None:
    # column by column: NumPy's reduction over the long axis of an (n, 3) array is twenty times slower
    cols = [P1[:, k] if len(idx1) == len(P1) else P1[idx1, k] for k in range(3)]
    d0 = np.linalg.norm([c.max() - c.min() for c in cols]) / 100
  else:
    d0 = float(minDistance)
  i1, i2 = idx1[rng.integers(0, len(idx1), sampleSize)], idx2[rng.integers(0, len(idx2), sampleSize)]
  keep = np.linalg.norm(P1[i1] - P2[i2], axis=1) > d0
  i1, i2 = i1[keep], i2[keep]
  # inv(o1) * o2 as MATLAB's o1 .\ o2: the second crystal's coordinates into the first's
  q = qmul(qconj(ebsd.rotations.data.reshape(-1, 4)[i1].astype(float)), other.rotations.data.reshape(-1, 4)[i2].astype(float))
  cs1, cs2 = ebsd.CSList[p1], other.CSList[p2]
  return orientation._fromRotation(q, (cs2, cs1), antipodal=cs1 is cs2)


for _name, _f in (("gradient", gradient), ("gradientX", gradientX), ("gradientY", gradientY), ("gradientZ", gradientZ), ("curvature", curvature),
                  ("KAM", KAM), ("calcGROD", calcGROD), ("grainMean", grainMean), ("spatialProfile", spatialProfile), ("calcMisorientation", calcMisorientation), ("weightedBurgersVec", weightedBurgersVec)):
  install(EBSD, _f, _name)

__all__ = ["neighbourBall"]
