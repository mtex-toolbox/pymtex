# gbcVariational: grains as the minimiser of boundary length against orientation jumps
import numpy as np
import pytest

from mtex import gbcVariational, degree
from mtex.maps.criteria.variationalgrains import minCut, stencilGraph


def test_a_share_outside_of_half_to_one_is_refused():
  for share in (0.5, 1.2):
    with pytest.raises(ValueError, match="share"):
      gbcVariational(1.5 * degree, share=share)


# a grid graph of n x n pixels in two regions, its edges and integer capacities, and some pixels
# pulled to the source and to the sink
def cutProblem(n=12, seed=0):
  rng = np.random.default_rng(seed)
  idx = np.arange(n * n).reshape(n, n)
  a = np.concatenate([idx[:, :-1].reshape(-1), idx[:-1, :].reshape(-1)])
  b = np.concatenate([idx[:, 1:].reshape(-1), idx[1:, :].reshape(-1)])
  L = (idx >= n * n // 2).reshape(-1).astype(np.int64)
  cap = np.where(L[a] == L[b], rng.integers(1, 9, len(a)), 0).astype(float)
  src, snk = rng.choice(n * n, 10, replace=False), rng.choice(n * n, 10, replace=False)
  return n * n, a, b, cap, src, snk, rng.integers(1, 9, 10).astype(float), L


@pytest.mark.parametrize("backend", ["numba", "numpy"])
def test_the_cut_of_minCut_has_the_capacity_of_the_maximum_flow(backend):
  from scipy.sparse import coo_matrix
  from scipy.sparse.csgraph import maximum_flow
  N, a, b, cap, src, snk, pull, L = cutProblem()
  side = np.zeros(N, dtype=bool)
  side[minCut(stencilGraph(N, a, b), cap, src, snk, pull, L, backend=backend)] = True
  cut = cap[side[a] != side[b]].sum() + pull[~side[src]].sum() + pull[side[snk]].sum()
  s, t = N, N + 1
  G = coo_matrix((np.concatenate([cap, cap, pull, pull]).astype(np.int32),
                  (np.concatenate([a, b, np.full(10, s), snk]), np.concatenate([b, a, src, np.full(10, t)]))), shape=(N + 2, N + 2)).tocsr()
  assert cut == maximum_flow(G, s, t).flow_value
