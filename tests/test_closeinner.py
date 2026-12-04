# the closing of the inner boundaries that stop inside a grain, calcGrains(..., closeInnerBoundary=)
import os

import numpy as np
import pytest

from mtex import EBSD, phaseList, crystalFrame, rotation, zvector, degree, calcGrains
import mtex.maps.closeinner as ci

CS = crystalFrame("m-3m", mineral="test")
LOCAL = os.path.join(os.path.dirname(__file__), "..", "..", "frameSymmetry", "data")


# an n x n map whose right half is turned by wall degrees above row n / 2 and by ridge degrees
# below: an inner boundary at 1.5 degrees that stops in the middle, continued by a line of raised
# misorientation below the threshold
def wallMap(n=30, wall=2.0, ridge=1.0):
  i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
  phi = np.where(j >= n // 2, np.where(i < n // 2, wall, ridge), 0.0) * degree
  pos = np.stack([j.reshape(-1), i.reshape(-1), np.zeros(n * n)], axis=-1).astype(float)
  return EBSD(pos, rotation.byAxisAngle(zvector, phi.reshape(-1)), np.ones(n * n, dtype=np.int8), phaseList(CS))


# the decomposition, segmentation and free faces of the wall map, as calcGrains hands them over
def closingInput(ebsd):
  from mtex.maps.criteria import gbcAngle
  from mtex.maps.decomposition import decompose, splitPinches
  from mtex.maps.segment import segment
  c = splitPinches(decompose(ebsd))
  return c, segment(c, ebsd, gbcAngle(1.5 * degree))


def test_an_inner_boundary_that_stops_inside_a_grain_is_closed_along_its_ridge():
  e = wallMap()
  g = calcGrains(e, angle=1.5 * degree, closeInnerBoundary=True)
  x = e.x.reshape(-1)
  assert len(calcGrains(wallMap(), angle=1.5 * degree)) == 1 and len(g) == 2
  assert len(np.unique(e.grainId.reshape(-1)[x < 15])) == 1 and len(np.unique(e.grainId.reshape(-1)[x >= 15])) == 1


def test_a_closing_below_the_share_leaves_the_grain_whole():
  # the wall is half of the boundary, the closing along a ridge of half the threshold counts half
  assert len(calcGrains(wallMap(), angle=1.5 * degree, closeInnerBoundary=0.8)) == 1


def test_a_part_below_minPixel_stays_with_its_neighbour():
  assert len(calcGrains(wallMap(n=8), angle=1.5 * degree, minPixel=40, closeInnerBoundary=True)) == 1


def test_the_closed_grains_refine_the_grains_without_closing():
  e, f = wallMap(wall=2.0, ridge=1.2), wallMap(wall=2.0, ridge=1.2)
  calcGrains(e, angle=1.5 * degree, closeInnerBoundary=True)
  calcGrains(f, angle=1.5 * degree)
  pairs = np.unique(np.column_stack([e.grainId.reshape(-1), f.grainId.reshape(-1)]), axis=0)
  assert len(np.unique(pairs[:, 0])) == len(pairs)


def test_the_compiled_search_is_the_python_loop():
  e = wallMap()
  c, seg = closingInput(e)
  out = {}
  for backend in ("numba", "numpy"):
    out[backend] = ci.closeInnerBoundary(c, seg, e, backend=backend).grainId
  assert np.array_equal(out["numba"], out["numpy"])


def test_the_compiled_opposite_faces_are_the_numpy_ones():
  from mtex.maps.kernels import grainKernel
  e = wallMap(n=12, wall=2.0, ridge=0.7)
  c, seg = closingInput(e)
  F, V = c.F.astype(np.int64), c.V.astype(float)
  px = c.site2pixel[c.cells].astype(np.int64)
  k = np.flatnonzero((px >= 0).all(axis=1))
  rel = np.random.default_rng(1).random(len(F))
  fc = np.concatenate([np.arange(len(F)), np.arange(len(F))])
  cc = np.concatenate([px[:, 0], px[:, 1]])
  o = np.argsort(cc[cc >= 0], kind="stable")
  fc, cc = fc[cc >= 0][o], cc[cc >= 0][o]
  cptr = np.concatenate([[0], np.cumsum(np.bincount(cc, minlength=e.size))])
  mid = (V[F[:, 0]] + V[F[:, 1]]) / 2
  out = np.zeros(len(k))
  grainKernel("opposite", "numba")(k, px, F, mid, cptr, fc, rel, 1e-9, out)
  assert np.allclose(out, ci._oppositeNumpy(k, px, F, mid, cptr, fc, rel, 1e-9))


def test_the_closing_does_not_depend_on_the_numbering_of_the_vertices():
  e = wallMap(n=20, wall=2.0, ridge=0.9)
  c, seg = closingInput(e)
  p = np.random.default_rng(3).permutation(len(c.V))
  inv = np.empty_like(p)
  inv[p] = np.arange(len(p))
  turned = type(c)(c.V[p], inv[c.F], c.cells, c.sites, c.A, c.plane, c.shape)
  assert np.array_equal(ci.closeInnerBoundary(c, seg, e).grainId, ci.closeInnerBoundary(turned, seg, e).grainId)


@pytest.mark.skipif(not os.path.isdir(os.path.join(LOCAL, "EBSD")), reason="the MTEX data folder is not here")
def test_the_closing_of_a_martensite_crop_is_matlabs():
  # MATLAB develop's closeInnerBoundary with the ties decided by geometry (the farthest opposite
  # faces averaged, the vertices numbered by position, the costs on a binary grid, the join sorted
  # to six digits) on ebsd(1:120,1:160), 3 degrees, minPixel 2, alpha 12: 962 grains, every pixel
  # in the same grain
  from mtex import mtexdata
  e = mtexdata("martensite", root=LOCAL, download=False, verbose=False)[:120, :160]
  assert len(calcGrains(e, angle=3 * degree, minPixel=2, alpha=12, closeInnerBoundary=True)) == 962
