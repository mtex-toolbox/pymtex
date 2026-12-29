# M3: calcGrains, the Julia S4 to S10 and the parts of check_calcGrainsCases that need no polygons
import os

import numpy as np
import pytest

from mtex import (EBSD, phaseList, crystalFrame, orientation, rotation, vector3d, xvector, yvector, zvector, degree, angle,
                  calcGrains, gbcAngle, gridify)
from conftest import close

CS = crystalFrame("m-3m", mineral="test")
LOCAL = os.path.join(os.path.dirname(__file__), "..", "..", "frameSymmetry", "data")
SQ3 = np.eye(2)
HEX3 = np.array([[1.0, 0.5], [0.0, np.sqrt(3) / 2]])


# a map of nb x nb blocks of bs x bs pixels, each block one orientation
def blockMap(A, nb, bs, notIndexed=(), step=7 * degree, dtype=np.float64):
  n = nb * bs
  i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
  i, j = i.reshape(-1), j.reshape(-1)
  pos = np.stack([A[0, 0] * i + A[0, 1] * j, A[1, 0] * i + A[1, 1] * j, np.zeros(n * n)], axis=-1).astype(dtype)
  rot = rotation.byAxisAngle(zvector, ((i // bs + (j // bs) * nb) * step).astype(dtype))
  ph = np.ones(n * n, dtype=np.int8)
  for ci, cj, r in notIndexed:
    ph[np.hypot(i - ci, j - cj) <= r] = 0
  return EBSD(pos, rot, ph, phaseList(CS))


def test_grains_from_the_grain_ids_stored_with_a_planar_map():
  # one orientation everywhere, so only the stored ids part the grains; an id of 0 is no grain
  from mtex import gbcCustom
  for flag in ({"grainId": True}, {"angle": "grainId"}, {"criterion": None}):
    e = blockMap(SQ3, 2, 5, step=0)
    i = np.arange(len(e)) % 10
    e.prop["grainId"] = np.where(i < 5, 1, 2).astype(float)
    e.prop["grainId"][0] = 0
    if "criterion" in flag:
      g = calcGrains(e, gbcCustom("grainId", 0.5))
    else:
      g = calcGrains(e, **flag)
    indexed = g[g.phaseId > 0]
    # the criterion alone only compares the ids, so the pixel of id 0 is a grain of its own
    assert sorted(indexed.numPixel.tolist()) == ([49, 50] if "criterion" not in flag else [1, 49, 50])
    assert calcGrains(blockMap(SQ3, 2, 5, step=0)).size == 1


def test_grain_ids_must_be_stored():
  with pytest.raises(ValueError, match="grainId"):
    calcGrains(blockMap(SQ3, 2, 5), grainId=True)


def test_S4_grains_of_a_block_map():
  for A in (SQ3, HEX3):
    e = blockMap(A, 4, 5)
    g = calcGrains(e, angle=5 * degree)
    assert len(g) == 16 and np.all(g.numPixel == 25) and g.numPixel.sum() == len(e)
    assert g.GOS.max() < 1e-6                      # a block has one orientation
    assert np.array_equal(np.unique(e.grainId), np.arange(1, 17)) and e.grainId.shape == e.shape
    assert np.all(g.phaseId[e.grainId - 1] == e.phaseId)
    # the mean orientation of a block is its orientation
    m = g.meanOrientation
    assert m.CS is CS and m.SS is e.frame and len(m) == 16
    k = e.grainId[0] - 1
    assert angle(m[k], e.orientations[0]) < 1e-10
    assert len(e[g[:3]]) == 75 and g["test"].size == 16 and g["indexed"].size == 16 and g[["test"]].size == 16
    assert g[5].size == 1 and g[np.arange(16) < 4].size == 4 and g["id", 3].id[0] == 3


def test_S5_the_threshold_decides_how_much_is_one_grain():
  e = blockMap(SQ3, 4, 5)                        # neighbouring blocks differ by 7 degrees along a row
  assert len(calcGrains(e, angle=5 * degree)) == 16
  assert len(calcGrains(e, angle=8 * degree)) < 16
  assert len(calcGrains(e, angle=90 * degree)) == 1
  # a criterion object instead of a threshold, positionally as MATLAB writes it or by name
  assert len(calcGrains(e, criterion=gbcAngle(5 * degree))) == 16
  assert len(calcGrains(e, gbcAngle(5 * degree))) == 16
  assert len(calcGrains(e, threshold=5 * degree)) == 16
  # a pair of levels keeps the blocks in one grain with boundaries drawn inside
  assert len(calcGrains(e, angle=[90 * degree, 5 * degree])) == 1


def test_S6_not_indexed_regions_become_their_own_grains():
  # a disc the closing at alpha 3.1 keeps open
  e = blockMap(SQ3, 4, 5, notIndexed=((10, 10, 3.5),))
  g = calcGrains(e, angle=5 * degree)
  assert (~g.isIndexed).sum() == 1 and g.isIndexed.sum() == 16
  ni = g[~g.isIndexed]
  assert ni.numPixel[0] == (~e.isIndexed).sum() and np.isnan(ni.meanRotation.data).all()
  with pytest.raises(ValueError):
    ni.meanOrientation
  assert "notIndexed" in repr(g) and g.mineralList == ["notIndexed", "test"]


def test_S7_minPixel_culls_and_segments_again():
  # cut one block down to four pixels; it is dropped and its pixels become not indexed
  e = blockMap(SQ3, 4, 5)
  ph = e.phaseId.reshape(20, 20).copy()
  ph[0:5, 0:5] = 0
  ph[0:2, 0:2] = 1
  e = EBSD(e.pos, e.rotations, ph.reshape(-1), e.CSList)
  g0 = calcGrains(e.copy(), angle=5 * degree)
  assert g0.isIndexed.sum() == 16 and g0.numPixel[g0.isIndexed].min() == 4      # the stump is a grain
  g = calcGrains(e, angle=5 * degree, minPixel=10)
  assert g.isIndexed.sum() == 15 and np.all(g.numPixel[g.isIndexed] >= 10)     # the small one is gone
  # its pixels are marked not indexed, and those the closing gives to a neighbour take
  # its phase without a rotation, as MATLAB's [grains, ebsd] = calcGrains returns them
  given = (e.grainId.reshape(-1) > 0) & np.isnan(e.rotations.data.reshape(-1, 4)[:, 0])
  assert (~e.isIndexed).sum() + given.sum() == 25 and np.all(e.isIndexed.reshape(-1)[given])


def test_a_grain_below_minPixel_is_culled_under_a_criterion_that_handles_minPixel():
  # two pixels of a second phase in a grain: the criterion has no pair of their phase to join them
  # to, so they come out a grain of two pixels, which the cull marks notIndexed, as MATLAB's loop
  from mtex import gbcFMC
  e = blockMap(SQ3, 2, 6, step=0)
  ph = e.phaseId.copy().reshape(-1)
  ph[[38, 39]] = 2
  e = EBSD(e.pos, e.rotations, ph, phaseList([CS, crystalFrame("6/mmm", mineral="hex")]))
  assert np.any(calcGrains(e.copy(), gbcFMC(3)).numPixel == 2)
  g = calcGrains(e, fmc=3, minPixel=5)
  assert np.all(g.numPixel[g.isIndexed] >= 5)


def test_a_criterion_that_labels_the_whole_map_keeps_the_quadruple_points():
  # four quadrants meeting at the centre, the two on one diagonal 3 degrees apart: a criterion
  # that answers every pair on its own joins them across the point, one labelling the whole map
  # is not asked about the diagonal pairs
  class whole(gbcAngle):
    evaluatesPairs = False
  i, j = np.meshgrid(np.arange(4), np.arange(4), indexing="xy")
  i, j = i.reshape(-1), j.reshape(-1)
  om = np.where(j < 2, np.where(i < 2, 0.0, 30.0), np.where(i < 2, 60.0, 3.0))
  e = EBSD(np.stack([i, j, 0 * i], axis=-1).astype(float), rotation.byAxisAngle(zvector, om * degree), np.ones(16, dtype=np.int8), phaseList(CS))
  assert len(calcGrains(e.copy(), gbcAngle(10 * degree))) == 3 and len(calcGrains(e, whole(10 * degree))) == 4


def test_S9_a_filled_hole_is_absorbed_a_boundary_through_it_is_not():
  n = 30
  i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
  i, j = i.reshape(-1), j.reshape(-1)
  pos = np.stack([i, j, np.zeros(n * n)], axis=-1).astype(float)
  rot = rotation.byAxisAngle(zvector, (i // 10 + (j // 10) * 3) * 20 * degree)
  # a hole inside one grain: the closing fills it, and every corner of each of its pixels
  # lands in that grain, so the pixels join it
  ph = np.ones(n * n, dtype=np.int8)
  ph[np.hypot(i - 15, j - 15) <= 1.5] = 0
  e = EBSD(pos, rot, ph, phaseList(CS))
  hole = ~e.isIndexed
  g = calcGrains(e, angle=5 * degree)
  assert (e.grainId == 0).sum() == 0 and len(g) == 9
  assert len(np.unique(e.grainId[hole])) == 1
  # the filled pixels take the phase of their grain and no rotation
  assert np.all(e.isIndexed[hole]) and np.all(np.isnan(e.rotations.data[hole.reshape(-1)]))
  # the map calcGrains returned segments again into the same grains, the absorbed pixels
  # taken as the not indexed pixels they were
  gid = e.grainId.copy()
  g2 = calcGrains(e, angle=5 * degree)
  assert len(g2) == len(g) and np.array_equal(e.grainId, gid) and np.all(e.isIndexed[hole])
  # the same hole straddling the boundary between two grains: along the bisectors the boundary
  # runs through pixels, which belong to neither and keep zero; drawn straight it runs along
  # the pixel edges x = 9.5, and every pixel joins a grain
  ph2 = np.ones(n * n, dtype=np.int8)
  ph2[np.hypot(i - 10, j - 15) <= 1.5] = 0
  e3 = EBSD(pos, rot, ph2, phaseList(CS))
  calcGrains(e3, angle=5 * degree, straighten=False)
  assert (e3.grainId == 0).sum() > 0 and np.all(e3.grainId[~e3.isIndexed] >= 0)
  e3 = EBSD(pos, rot, ph2, phaseList(CS))
  b = calcGrains(e3, angle=5 * degree).boundary
  V = np.asarray(b.V)[np.unique(b.F)]
  near = (np.abs(V[:, 0] - 10) < 2) & (np.abs(V[:, 1] - 15) < 2)
  assert (e3.grainId == 0).sum() == 0 and np.allclose(V[near, 0], 9.5, atol=1e-3)


# ------------------------------------------------------------------ check_calcGrainsCases

CS1 = crystalFrame("1", mineral="test")


# nb x nb blocks of blk x blk pixels on a square lattice, one orientation per block, with a
# few not indexed holes and a cropped corner that exercises the map edge
def squareBlockGrid(blk, nb, oris, dxy=1.0):
  n = nb * blk
  r, c = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
  blockId = (r // blk) * nb + c // blk
  rot = oris[blockId.reshape(-1)]
  ph = np.ones((n, n), dtype=np.int8)
  ph[7, 7] = ph[14, 19] = ph[21, 9] = 0
  ph[0:3, 0:3] = 0
  pos = np.stack([c.reshape(-1) * dxy, r.reshape(-1) * dxy, np.zeros(n * n)], axis=-1)
  return gridify(EBSD(pos, rot, ph.reshape(-1), phaseList(CS1)))


def hexBlockGrid(blk, nb, oris):
  n = nb * blk
  r, c = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
  x = c + (r % 2) * 0.5
  y = r * np.sqrt(3) / 2
  blockId = (r // blk) * nb + c // blk
  rot = oris[blockId.reshape(-1)]
  pos = np.stack([x.reshape(-1), y.reshape(-1), np.zeros(n * n)], axis=-1)
  return gridify(EBSD(pos, rot, np.ones(n * n, dtype=np.int8), phaseList(CS1)))


def test_a_diagonal_neighbour_does_not_save_an_undersized_grain():
  # the sizing pass has to be as connected as the segmentation: four neighbours on a square lattice
  o2 = rotation.byAxisAngle(zvector, 30 * degree)
  n = 8
  rot = rotation.byAxisAngle(zvector, np.zeros((n, n)))
  rot[0:2, 0:2] = o2
  rot[2, 2] = o2
  r, c = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
  e = EBSD(np.stack([c, r, np.zeros((n, n))], axis=-1).astype(float), rot, np.ones((n, n), dtype=np.int8), phaseList(CS1))
  g = calcGrains(e, angle=5 * degree, minPixel=2)
  gi = g[g.isIndexed]
  assert gi.size == 2 and gi.numPixel.min() >= 2
  # hex: a single stray pixel in the middle of a block
  e = hexBlockGrid(n, 1, rotation.byAxisAngle(zvector, np.zeros(1)))
  cx, cy = e.x.mean(), e.y.mean()
  k = np.argmin(np.hypot(e.x.reshape(-1) - cx, e.y.reshape(-1) - cy))
  rot = e.rotations.data.reshape(-1, 4).copy()
  rot[k] = o2.data
  e = EBSD(e.pos, rotation(rot.reshape(e.shape + (4,))), e.phaseId, e.CSList)
  g = calcGrains(e, angle=5 * degree, minPixel=2)
  assert g.isIndexed.sum() == 1 and g[g.isIndexed].numPixel[0] == n * n - 1


def test_gridify_padding_segments_like_the_list():
  oris = rotation.byAxisAngle(zvector, np.arange(1, 17) * 7 * degree)
  base = squareBlockGrid(6, 4, oris)
  hole = np.zeros(base.shape, dtype=bool)
  hole[9:16, 5:14] = True                         # spans four orientation blocks
  # the hole as missing measurements, as a list and padded back by gridify, and the same
  # cells measured but not indexed
  lst = base[~hole]
  a = gridify(lst)
  b = base.copy()
  b.phaseId[hole] = 0
  assert np.array_equal(a.isPadding, hole) and not b.isPadding.any()
  gL, gA, gB = (calcGrains(m, angle=5 * degree) for m in (lst, a, b))
  # the padding is no measurement: the grid segments as its list does, the hole is a hole
  assert len(gA) == len(gL) and len(gA.boundary) == len(gL.boundary)
  assert np.isclose(gA.boundary.segLength.sum(), gL.boundary.segLength.sum())
  # only a corner of the hole, which the closing fills and the straightened boundary cuts off, joins a grain
  corner = np.zeros_like(hole)
  corner[[9, 9, 15, 15], [5, 13, 5, 13]] = True
  assert not (~gA.isIndexed).any() and np.all(a.grainId[hole & ~corner] == 0)
  # while measured notIndexed cells make a notIndexed grain
  assert (~gB.isIndexed).sum() == 1


def test_the_compiled_absorption_is_the_numpy_one():
  # holes of several sizes in and across grains: the compiled corner search gives every pixel
  # the grain the Python loop gives it
  e = blockMap(SQ3, 5, 8, notIndexed=((8, 8, 1.5), (16, 20, 2.5), (31, 7, 1.0), (24, 24, 3.2)))
  a, b = e.copy(), e.copy()
  calcGrains(a, angle=5 * degree, backend="numba")
  calcGrains(b, angle=5 * degree, backend="numpy")
  assert np.array_equal(a.grainId, b.grainId) and (a.grainId > 0).sum() > (b.isIndexed & ~b.isPadding).sum() - 20


def test_the_compiled_grain_table_is_the_numpy_one():
  # blocks with a spread inside, holes and two phases: the same grains, and the mean
  # orientations and spreads of the compiled passes those of the NumPy form to 1e-12
  from mtex.maps.calcgrains import grainTable
  from mtex.maps.decomposition import decompose
  from mtex.maps.segment import segment
  e = blockMap(SQ3, 5, 8, notIndexed=((8, 8, 1.5), (24, 24, 3.2)))
  q = e.rotations.data.reshape(-1, 4)
  noise = rotation.byAxisAngle(vector3d(1, 2, 3), np.linspace(0, 2 * degree, len(q))).data.reshape(-1, 4)
  from mtex.geometry.kernels import qmul
  ph = e.phaseId.reshape(-1).copy()
  ph[(ph > 0) & (np.arange(len(ph)) % 97 < 40)] = 2
  e2 = EBSD(e.pos, rotation(qmul(q, noise)), ph, phaseList(CS, crystalFrame("6/mmm", mineral="hex")))
  c = decompose(e2)
  seg = segment(c, e2, gbcAngle(5 * degree), "numba")
  segN = segment(c, e2, gbcAngle(5 * degree), "numpy")
  assert np.array_equal(seg.grainId, segN.grainId) and seg.nGrains == segN.nGrains and np.array_equal(seg.connect, segN.connect)
  a, b = grainTable(seg, e2, backend="numba"), grainTable(seg, e2, backend="numpy")
  assert np.array_equal(np.asarray(a.phaseId), np.asarray(b.phaseId)) and np.array_equal(np.asarray(a.numPixel), np.asarray(b.numPixel))
  ma, mb = a.meanRotation.data.reshape(-1, 4), b.meanRotation.data.reshape(-1, 4)
  assert np.array_equal(np.isnan(ma), np.isnan(mb)) and np.nanmax(np.abs(ma - mb)) < 1e-12
  assert np.max(np.abs(np.asarray(a.GOS) - np.asarray(b.GOS))) < 1e-12 and np.asarray(a.GOS).max() > 0


def test_the_mean_orientation_does_not_follow_a_misindexed_last_pixel():
  # the last pixel is 45 degrees about a fourfold axis off, halfway between two equivalents of the others
  o0 = orientation.byEuler(20 * degree, 35 * degree, 10 * degree, CS)
  w = np.where(np.arange(25) % 2, 1.0, -1.0)
  w[-1] = 45
  for backend in ("numba", "numpy"):
    e = blockMap(SQ3, 1, 5)
    e = EBSD(e.pos, rotation(o0.data) * rotation.byAxisAngle(zvector, w * degree), e.phaseId, phaseList(CS))
    g = calcGrains(e, angle=100 * degree, backend=backend)
    assert g.size == 1 and angle(g.meanOrientation, o0).max() < 3 * degree


def test_the_default_angle_is_matlabs_15_degrees():
  from mtex.io.sampledata import testGrainsMap as grainsMap
  assert np.isclose(gbcAngle().threshold, 15 * degree)
  a, b = grainsMap(), grainsMap()
  assert np.array_equal(calcGrains(a).id, calcGrains(b, angle=15 * degree).id) and np.array_equal(a.grainId, b.grainId)


@pytest.mark.skipif(not os.path.isdir(os.path.join(LOCAL, "EBSD")), reason="the MTEX data folder is not here")
def test_the_default_reconstruction_of_csl_is_matlabs():
  # MATLAB develop's calcGrains(ebsd) on the csl map, 15 degrees: 841 grains, 885 with the
  # quadruple points kept
  from mtex import mtexdata
  ebsd = mtexdata("csl", root=LOCAL, download=False)
  assert len(calcGrains(ebsd.copy())) == 841 and len(calcGrains(ebsd, removeQuadruplePoints=False)) == 885


@pytest.mark.skipif(not os.path.isdir(os.path.join(LOCAL, "EBSD")), reason="the MTEX data folder is not here")
def test_no_indexed_grain_below_minPixel_survives_the_second_pass():
  # the second segmentation cuts a 239 pixel grain of small into a one pixel fragment; the cull
  # repeats the decomposition, which takes its pixels as any notIndexed ones, so no notIndexed
  # grain borders the outside, on a turned map as well (MATLAB develop a6c36f618)
  from mtex import mtexdata
  ebsd = mtexdata("small", root=LOCAL, download=False)
  for e in (ebsd.copy(), ebsd.copy().rotate(rotation.byAxisAngle(zvector, 30 * degree))):
    g = calcGrains(e, angle=15 * degree, minPixel=3)
    assert not np.any(g.isIndexed & (g.numPixel < 3))
    b = g.boundary
    assert not np.any(np.isin(b.grainId, g.id[~np.asarray(g.isIndexed)]).any(axis=1) & (b.grainId == 0).any(axis=1))


def test_the_grain_loops_follow_the_kernels_preference():
  from mtex import getMTEXpref, setMTEXpref
  from mtex.maps.kernels import grainKernel
  old = getMTEXpref("kernels")
  setMTEXpref("kernels", "numpy")
  try:
    assert grainKernel("relabel") is None
  finally:
    setMTEXpref("kernels", old)


def test_undersized_marks_the_indexed_pixels_of_small_grains():
  from mtex.maps.calcgrains import undersized
  assert np.array_equal(undersized(np.array([1, 1, 2, 0, 2, 2]), 2, np.array([True, True, True, True, False, True]), 3), [1, 1, 0, 0, 0, 0])


def test_a_zero_row_stays_zero_when_the_rows_are_normalised():
  from mtex.maps.calcgrains import _normalizeRows
  assert np.array_equal(_normalizeRows(np.array([[0.0, 0, 0, 0], [0, 3, 0, 4]])), [[0, 0, 0, 0], [0, 0.6, 0, 0.8]])


@pytest.mark.skipif(not os.path.isdir(os.path.join(LOCAL, "EBSD")), reason="the MTEX data folder is not here")
@pytest.mark.parametrize("alpha", (1.1, 2.1))
def test_no_two_cells_touch_in_a_single_point_of_the_outer_boundary(alpha):
  # MATLAB develop's splitPinches: after it no vertex joins exactly four faces of a cell with a
  # measurement, each with the outside on its other side; forsterite has such vertices before
  from mtex import mtexdata
  from mtex.maps.decomposition import decompose, splitPinches
  c = decompose(mtexdata("forsterite", root=LOCAL, download=False), alpha)

  def pinches(c):
    nC = (c.sites.pixel[c.cells] >= 0).sum(axis=1)
    count = lambda m: np.bincount(c.F[m].reshape(-1), minlength=len(c.V))
    return np.sum((count(nC > 0) == 4) & (count(nC == 1) == 4))

  assert pinches(c) > 0 and pinches(splitPinches(c)) == 0


def test_a_hole_of_absent_and_measured_pixels_is_one_notIndexed_grain():
  # MATLAB develop's remapIFD: the absent cells join a measured pixel of their hole, so the hole
  # borders no void; the hole is a pore of the one grain, kept by closing the pores with alpha
  e = blockMap(SQ3, 1, 30, notIndexed=((15, 15, 6.0),))
  i = np.asarray(e.pos.data).reshape(-1, 3)[:, 0]
  g = calcGrains(e[e.isIndexed | (i >= 15)], angle=5 * degree, alphaPore=3.1)
  hole = np.flatnonzero(~np.asarray(g.isIndexed))
  b = g.boundary
  assert len(hole) == 1 and not np.any((b.grainId == g.id[hole[0]]).any(axis=1) & (b.grainId == 0).any(axis=1))


def test_each_kind_closes_with_its_own_radius():
  # MATLAB's checkNotIndexedKinds: 16 grains, 4 of them cut in two by the crack, plus the pocket;
  # the pore is filled by default and kept by a radius below alpha, a kind given by hand counts
  from test_kinds import kindsMap
  e, masks = kindsMap()
  kinds = np.where(masks["crack"].reshape(-1), "pocket", np.where(masks["pore"].reshape(-1), "pore", "indexed"))
  expected = [({}, 21), (dict(alphaPore=0), 22), (dict(alphaPocket=np.inf), 20), (dict(alphaCrack=np.inf), 17),
              (dict(alphaPocket=np.inf, alphaCrack=np.inf), 16), (dict(alphaCrack=np.inf, kinds=kinds), 21)]
  assert [len(calcGrains(e.copy(), threshold=5 * degree, **kw)) for kw, _ in expected] == [n for _, n in expected]


def test_a_wide_crack_bridged_whole_leaves_no_notIndexed_grain():
  # MATLAB's checkWideCrack: a crack far wider than 2 alpha on a 150 x 60 map, bridged with
  # alphaCrack inf, so the cells reached across the fill: 30 grains of the 40 blocks, the middle
  # block column being inside the crack, and away from the map edge, where the exterior takes a
  # notch, the only pixels without a grain lie on the boundary down the middle of the crack and,
  # three on either side of it, on rows 31 and 120, as in MATLAB develop
  from test_kinds import blockMap
  e, r, c = blockMap(150, 60, 15, lambda r, c: (c >= 23) & (c <= 47))
  g = calcGrains(e, threshold=5 * degree, alphaCrack=np.inf)
  r, c = r.reshape(-1), c.reshape(-1)
  away = (r > 16) & (r < 135)
  hole = (c == 35) | np.isin(r, (31, 120)) & (abs(c - 35) <= 3)
  assert g.isIndexed.all() and len(g) == 30 and np.array_equal((e.grainId == 0) & away, hole & away)


def test_a_grain_whose_boundary_does_not_close_is_named():
  from types import SimpleNamespace
  from mtex.maps.calcgrains import checkClosed
  V = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
  checkClosed(SimpleNamespace(V=V, F=np.array([[0, 1], [1, 2], [2, 3], [3, 0]]), grainId=np.array([[1, 0]] * 4)))
  with pytest.raises(ValueError, match="grain 1"):
    checkClosed(SimpleNamespace(V=V, F=np.array([[0, 1], [1, 2], [2, 3]]), grainId=np.array([[1, 0]] * 3)))


def test_the_alpha_complex_gives_the_grains_of_a_block_map_on_both_lattices():
  # MATLAB's delaunay cases of check_calcGrainsCases: a regular grid is cocircular everywhere
  for A in (SQ3, HEX3):
    g = calcGrains(blockMap(A, 4, 5), angle=5 * degree, delaunay=True)
    assert len(g) == 16 and np.all(g.numPixel == 25)


def test_each_kind_closes_with_its_own_circumradius_bound():
  # the kinds table under the alpha complex, MATLAB's counts
  from test_kinds import kindsMap
  e = kindsMap()[0]
  assert [len(calcGrains(e.copy(), threshold=5 * degree, delaunay=True, **kw)) for kw in ({}, dict(alphaPore=0), dict(alphaCrack=np.inf))] == [21, 22, 17]


# the map with x stretched by s across y, or y across x
def stretched(e, s, along):
  P = np.asarray(e.pos.data, float).reshape(-1, 3).copy()
  a, b = (0, 1) if along == "x" else (1, 0)
  P[:, a] = P[:, a].min() + (P[:, a] - P[:, a].min()) * (1 + s * (P[:, b] - P[:, b].min()) / np.ptp(P[:, b]))
  return EBSD(P, e.rotations.reshape(-1), np.asarray(e.phaseId).reshape(-1), e.CSList)


@pytest.mark.skipif(not os.path.isdir(os.path.join(LOCAL, "EBSD")), reason="the MTEX data folder is not here")
def test_a_stretched_map_gives_every_pixel_its_grain():
  # MATLAB develop 3f9ba53b2: the cells a segment meets are counted from a pixel beside it
  from mtex import mtexdata
  e = stretched(mtexdata("titanium", root=LOCAL, download=False), 0, "x")
  calcGrains(e, angle=10 * degree)
  for along in "xy":
    t = stretched(e, 0.05, along)
    calcGrains(t, angle=10 * degree)
    assert np.array_equal(t.grainId, e.grainId)


def test_a_stretched_hex_map_keeps_its_grains():
  # MATLAB's checkDistortedHex: the distortion adds up to several cells across the map
  g = calcGrains(stretched(hexBlockGrid(15, 4, rotation.byAxisAngle(zvector, np.arange(1, 17) * 7 * degree)), 0.05, "x"), angle=5 * degree)
  assert len(g) == 16 and np.all(g.numPixel == 225)


def test_the_cells_around_the_holes_of_a_stretched_map_close():
  # MATLAB's checkDistortedHoles: 30 percent notIndexed pixels stretched by half a percent, checked by calcGrains
  n = 48
  r, c = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
  ph = (np.random.default_rng(10).random(n * n) >= 0.3).astype(np.int8)
  e = EBSD(np.stack([c.reshape(-1), r.reshape(-1), np.zeros(n * n)], axis=-1).astype(float), rotation.byAxisAngle(zvector, np.zeros(n * n)), ph,
           phaseList(CS1))
  assert len(calcGrains(stretched(e, 0.005, "x"), angle=5 * degree)) == 1


def test_the_islands_of_a_stretched_map_keep_their_place():
  from mtex.maps.decomposition import decompose
  # only the indexed pixels, two islands behind gaps of three pixels, at the far corner and on a line
  # with it: every pixel has its lattice cell, the map its grains, and no face vanishes
  n = 40
  r, c = np.divmod(np.arange(n * n), n)
  k = ~((c > 25) & (c < 29) | (r > 25) & (r < 29) & (c > 28))
  e = EBSD(np.stack([c, r, 0 * r], axis=-1)[k].astype(float), rotation.byAxisAngle(zvector, (c // 10 * 20 * degree)[k]), np.ones(k.sum(), dtype=int),
           phaseList(CS1))
  g = calcGrains(e, angle=5 * degree)
  for along in "xy":
    t = stretched(e, 0.1, along)
    assert np.array_equal(t.lattice.ij, np.stack([c, r], axis=-1)[k])
    d = decompose(t)
    assert np.linalg.norm(d.V[d.F[:, 0]] - d.V[d.F[:, 1]], axis=1).min() > t.lattice.dxy / 100
    assert len(calcGrains(t, angle=5 * degree)) == len(g)


def test_a_map_without_an_indexed_pixel_left_is_refused():
  with pytest.raises(ValueError, match="no indexed pixel"):
    calcGrains(blockMap(SQ3, 2, 3), angle=5 * degree, minPixel=20)
