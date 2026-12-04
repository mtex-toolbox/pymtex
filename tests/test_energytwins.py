# step 2 of calcParentFromEnergy and the minimum cut its expansion moves take
import numpy as np
import pytest

from mtex.maps.energytwins import twinCoreNeighbours
from mtex.maps.kernels import minCut


# the nodes a maximum flow of SciPy leaves unreachable from the source, on integer capacities
def _sinkSide(q, i, j, w):
  from scipy.sparse import coo_matrix
  from scipy.sparse.csgraph import breadth_first_order, maximum_flow
  n = len(q)
  s, t = n, n + 1
  r = np.r_[i, np.full(np.count_nonzero(q > 0), s), np.flatnonzero(q < 0)]
  c = np.r_[j, np.flatnonzero(q > 0), np.full(np.count_nonzero(q < 0), t)]
  cap = np.r_[w, q[q > 0], -q[q < 0]].astype(np.int32)
  A = coo_matrix((cap, (r, c)), shape=(n + 2, n + 2)).tocsr()
  A.sum_duplicates()
  flow = maximum_flow(A, s, t).flow
  res = (A - flow).tocsr()
  res.data[res.data <= 0] = 0
  res.eliminate_zeros()
  reach = np.zeros(n + 2, dtype=bool)
  reach[breadth_first_order(res, s, directed=True, return_predecessors=False)] = True
  return ~reach[:n]


@pytest.mark.parametrize("seed", range(5))
def test_minCut_isTheSinkSideOfEveryMaximumFlow(seed):
  rng = np.random.default_rng(seed)
  n, m = 60, 200
  q = rng.integers(-9, 10, n).astype(float)
  i, j = rng.integers(0, n, m), rng.integers(0, n, m)
  keep = i != j
  i, j = i[keep], j[keep]
  w = rng.integers(0, 6, len(i)).astype(float)
  assert np.array_equal(minCut(q, i, j, w), _sinkSide(q, i, j, w))


def test_twinCoreNeighbours_marksThreeConnectedTwinsAndTheirRing():
  # a chain 0-1-2 on twin 1 is a core; 3 on the host touches it, 4 on twin 1 alone is no core
  lab = np.array([1, 1, 1, 0, 1])
  i, j = np.array([0, 1, 2, 3]), np.array([1, 2, 3, 4])
  ring = twinCoreNeighbours(lab, i, j, 3)
  assert ring[:, 0].tolist() == [True, True, True, True, False] and not ring[:, 1].any()
