# the pixel step of calcParentFromEnergy: the compiled expansion move against the same loop in Python
import numpy as np

from mtex.maps.kernels import expansionMove


def test_expansionMove_compiledEqualsPythonLoop():
  rng = np.random.default_rng(7)
  nR, nm, nT = 4, 3, 5
  rp = np.repeat(np.arange(nR), 30)
  nP = len(rp)
  ei = rng.integers(0, nP, 600)
  ej = np.array([rng.choice(np.flatnonzero(rp == rp[k])) for k in ei])
  keep = ei != ej
  ei, ej = ei[keep], ej[keep]
  o = np.argsort(rp[ei], kind="stable")
  ei, ej = ei[o], ej[o]
  re, edgeType = rp[ei], rng.integers(0, nT, len(ei))
  code = 2 * (1 - np.eye(nm, dtype=int))
  code[0, 1:] = 1
  W = np.c_[np.zeros(nT), rng.uniform(0, 2, (nT, 2))]
  u = rng.uniform(0, 3, (nP, nm))
  L = rng.integers(0, nm, nP)
  unary = u[np.arange(nP), L]
  Ecur = np.bincount(rp, unary, nR) + np.bincount(re, W[edgeType, code[L[ei], L[ej]]], nR)
  fam = np.array([True, True, False, True])
  a = expansionMove(2, fam, L, unary, u, rp, re, ei, ej, edgeType, W, code, Ecur, backend="numba")
  b = expansionMove(2, fam, L, unary, u, rp, re, ei, ej, edgeType, W, code, Ecur, backend="numpy")
  assert all(np.array_equal(x, y) for x, y in zip(a, b)) and a[1].any()


def test_lattice_reproducesThePositionsOfAHexagonalGrid():
  from mtex import mtexdata
  from mtex.maps.energypixels import _lattice
  from mtex.maps.gridify import arrayDirections, gridify
  e = mtexdata("ferrite", verbose=False)
  eg = gridify(e, "columnMajor")
  li, lj, b2, B = _lattice(e, eg)
  d1, d2 = arrayDirections(eg)
  pos = np.asarray(eg.pos.data, float).reshape(eg.shape + (3,))
  xy = np.stack([pos @ d2, pos @ d1], axis=-1).reshape(-1, 2)
  # the positions less the lattice vectors are one point, the origin, to the precision of the file
  rest = xy - (np.stack([li, lj], axis=-1) @ B).reshape(-1, 2) * float(e.dPos)
  assert b2[1] < 1 and np.ptp(rest, axis=0).max() < 1e-3 * float(e.dPos)
