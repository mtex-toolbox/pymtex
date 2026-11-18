# calcGrains(..., closeInnerBoundary=...): the inner boundaries that stop inside a grain, closed
import numpy as np
import pytest

from mtex import EBSD, phaseList, crystalFrame, rotation, vector3d, zvector, degree, calcGrains

CS = crystalFrame("m-3m", mineral="test")
SQ = np.eye(2)
HEX = np.array([[1.0, 0.5], [0.0, np.sqrt(3) / 2]])


# an n x n map whose right half is turned by step degree, the wall between the halves fading over
# its last gap rows into two jumps of half the step, each below a threshold of 1.5 degree
def wallMap(A, n=24, gap=8, step=2.0, noise=0.0, seed=0):
  i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="xy")
  i, j = i.reshape(-1), j.reshape(-1)
  pos = np.stack([A[0, 0] * i + A[0, 1] * j, A[1, 0] * i + A[1, 1] * j, np.zeros(n * n)], axis=-1)
  w = np.where(i >= n // 2, step, 0.0)
  w[(j >= n - gap) & (i == n // 2)] = step / 2
  rot = rotation.byAxisAngle(zvector, w * degree)
  if noise:
    rng = np.random.default_rng(seed)
    rot = rotation.byAxisAngle(vector3d(*rng.normal(size=(3, n * n))), noise * degree * rng.random(n * n)) * rot
  return EBSD(pos, rot, np.ones(n * n, dtype=np.int8), phaseList(CS))


@pytest.mark.parametrize("A", [SQ, HEX])
def test_an_inner_boundary_that_fades_inside_a_grain_is_closed_and_splits_it(A):
  assert len(calcGrains(wallMap(A), angle=1.5 * degree)) == 1
  g = calcGrains(wallMap(A), angle=1.5 * degree, closeInnerBoundary=True)
  assert sorted(g.numPixel.tolist()) == [288, 288] and len(g.innerBoundary) == 0


def test_parts_whose_boundary_holds_less_inner_boundary_than_the_share_stay_one_grain():
  # the wall is 16 of the 24 faces between the halves, the closing faces count by their excess
  g = calcGrains(wallMap(SQ), angle=1.5 * degree, closeInnerBoundary=0.8)
  assert len(g) == 1 and len(g.innerBoundary) == 16


def test_a_closing_separates_no_part_below_minPixel():
  g = calcGrains(wallMap(SQ), angle=1.5 * degree, minPixel=300, closeInnerBoundary=True)
  assert len(g) == 1


def test_the_compiled_path_search_gives_the_grains_of_the_uncompiled_one():
  out = []
  for b in ("numba", "numpy"):
    e = wallMap(SQ, n=40, gap=14, step=3.0, noise=0.6)
    calcGrains(e, angle=1.5 * degree, closeInnerBoundary=0.3, backend=b)
    out.append(e.grainId.copy())
  assert np.array_equal(out[0], out[1]) and out[0].max() > 1
