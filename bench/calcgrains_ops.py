# calcGrains against MATLAB develop on measured and synthetic maps: the closing with its corridors,
# the pinches, the minPixel loop, the boundaries drawn straight through the filled cells, or along
# the bisectors (straighten=False), and the kinds of the notIndexed regions, each closed with its own
# radius (alphaPore, alphaPocket, alphaCrack)
#
#   .venv/bin/python bench/calcgrains_ops.py export              the crack instance of the grain benchmark
#   .venv/bin/python bench/calcgrains_ops.py run [op ...]        this port
#   .venv/bin/python bench/calcgrains_ops.py matlab [op ...]     bench/matlab/bench_calcgrains_ops.m through the bridge
#   .venv/bin/python bench/calcgrains_ops.py compare
#
# An op is <map>[_<alpha>][_bisectors]: small at 10 degree and minPixel 5, peridotite at alpha 2.1, 6.1
# and 16.1 with minPixel 5, forsterite with minPixel 1 and 5, the T1 instance with cracks at 5 degree,
# and peridotite at 15 degree and minPixel 5 with the pores filled and the crack open (the default), with
# the pockets closed by alphaPocket 10, with the crack bridged by alphaCrack 15 as well, and with the gaps
# filled by the alpha complex (delaunay=True).
# The partitions: emsphinx_close is the EMSphinx region [40 30 80 60] of the doc page at 1.5 degree and
# minPixel 10 with closeInnerBoundary, emsphinx_close_0.8 the same at a share of 0.8, emsphinx_full_close
# the whole map, martensite_close the segmentation of the martensite pages (3 degree, minPixel 2, alpha 12),
# emsphinx_full and martensite the same without the closing; emsphinx_variational the region by
# gbcVariational at 1.5 degree, minPixel 10, emsphinx_variational_0.8 at a share of 0.8, and
# emsphinx_full_variational the whole map at 1.5 degree.
# Their result is the grain count, then the grain id of every pixel at its position, as rows
# (x, y, grainId, 0); the ports' grains are matched one to one by their largest overlap.
# The ports number grains their own way, so a result is the grain count, then every segment between
# two grains, of both boundaries, as rows (x1, y1, x2, y2), matched by midpoint. The outer boundary is
# left out: MATLAB's vertices at the map corners lie up to 1e-3 pixels off the lattice. peridotite_kinds
# is the kind of every pixel of peridotite at 15 degree, as rows (x, y, code, 0), matched by position.
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools", "graph"))
import crosscheck  # noqa: E402

OUT = os.path.join(HERE, "out", "calcgrains_ops")
# MTEX's checkout beside this one, or MTEX_ROOT where this one is a worktree elsewhere
PERIDOTITE = os.path.join(os.environ.get("MTEX_ROOT", os.path.join(os.path.dirname(crosscheck.ROOT), "master")), "data", "EBSD", "peridotite.ctf")
CRACKS = "T1_clean_cracks"
MAPS = {"small": ("small", dict(angle=10, minPixel=5)), "peridotite_2.1": ("peridotite", dict(alpha=2.1, minPixel=5)),
        "peridotite_6.1": ("peridotite", dict(alpha=6.1, minPixel=5)), "peridotite_16.1": ("peridotite", dict(alpha=16.1, minPixel=5)),
        "forsterite": ("forsterite", {}), "forsterite_5": ("forsterite", dict(minPixel=5)), "cracks": (CRACKS, dict(angle=5)),
        "peridotite_15": ("peridotite", dict(angle=15, minPixel=5)), "peridotite_pocket10": ("peridotite", dict(angle=15, minPixel=5, alphaPocket=10)),
        "peridotite_pocket10_crack15": ("peridotite", dict(angle=15, minPixel=5, alphaPocket=10, alphaCrack=15)),
        "peridotite_delaunay": ("peridotite", dict(angle=15, minPixel=5, delaunay=True))}
KINDS_OP = "peridotite_kinds"
REGION = [40, 30, 80, 60]
PARTITIONS = {"emsphinx_close": ("emsphinx_region", dict(angle=1.5, minPixel=10, closeInnerBoundary=0.4)),
              "emsphinx_close_0.8": ("emsphinx_region", dict(angle=1.5, minPixel=10, closeInnerBoundary=0.8)),
              "emsphinx_full_close": ("EMSphinx", dict(angle=1.5, minPixel=10, closeInnerBoundary=0.4)),
              "martensite_close": ("martensite", dict(angle=3, minPixel=2, alpha=12, closeInnerBoundary=0.4)),
              "emsphinx_full": ("EMSphinx", dict(angle=1.5, minPixel=10)), "martensite": ("martensite", dict(angle=3, minPixel=2, alpha=12)),
              "emsphinx_variational": ("emsphinx_region", dict(variational=1.5, minPixel=10)),
              "emsphinx_variational_0.8": ("emsphinx_region", dict(variational=1.5, minPixel=10, share=0.8)),
              "emsphinx_full_variational": ("EMSphinx", dict(variational=1.5, minPixel=10))}
OPS = [m + s for m in MAPS for s in ("", "_bisectors")] + [KINDS_OP] + list(PARTITIONS)
STRAIGHT = "the straightened vertices: the cut points are bisections whose midpoint falls on a lattice edge, decided by 1e-14 of either port"
ALGORITHM = [
  {"name": "grain segmentation",
   "entry": {"matlab": ["@EBSD.calcGrains", "spatialDecompositionGrid", "splitPinches", "remapIFD"],
             "python": ["mtex.maps.calcgrains.calcGrains", "mtex.maps.decomposition.decompose", "mtex.maps.decomposition.splitPinches",
                        "mtex.maps.decomposition.joinHoles"]},
   "cases": {op: f"calcGrains of {MAPS[op[:-10]][0]} {MAPS[op[:-10]][1]}, along the bisectors" for op in OPS if op.endswith("_bisectors")},
   # every vertex at the same place up to rounding, 1e-13 of coordinates up to 3e4
   "tolerance": 3e-9},
  {"name": "boundary straightening",
   "entry": {"matlab": ["@EBSD.calcGrains", "straightenInFill"], "python": ["mtex.maps.calcgrains.calcGrains", "mtex.maps.straighten.straightenInFill"]},
   "cases": {op: f"calcGrains of {MAPS[op][0]} {MAPS[op][1]}, straight through the filled cells" for op in MAPS},
   # STRAIGHT: a cut point moves by up to 1/2^17 of its segment; a cycle of inner vertices takes its
   # node at its first vertex, which the ports number differently, so the vertices along it lie
   # elsewhere on the same curve; a junction clipped onto a cell side leaves it or not by the rounding
   # of the next step's exit (forsterite: about seven places, at most 0.2 pixels apart as curves)
   "tolerance": {op: None for op in OPS}},
  {"name": "notIndexed kinds",
   "entry": {"matlab": ["@EBSD.classifyNotIndexed", "kindOfParts"], "python": ["mtex.maps.calcgrains.classifyNotIndexed", "mtex.maps.kinds.kindOfParts"]},
   "cases": {KINDS_OP: "the kind of every pixel of peridotite at 15 degree: pore, pocket, crack, void, speck or indexed"},
   # the same kind on every pixel
   "tolerance": 0},
  {"name": "closing of inner boundaries",
   "entry": {"matlab": ["@EBSD.calcGrains", "closeInnerBoundary"], "python": ["mtex.maps.calcgrains.calcGrains", "mtex.maps.closeinnerboundary.closeInnerBoundary"]},
   "cases": {op: f"calcGrains of {PARTITIONS[op][0]} {PARTITIONS[op][1]}, the grain of every pixel" + ("" if "close" in op else ", without the closing")
             for op in PARTITIONS if "variational" not in op},
   # every pixel in the matching grain where both ports give it one; MATLAB's second output leaves a
   # pixel whose position the straightened boundary passes through without a grain, which this port
   # does not, and that is counted apart
   "tolerance": 0},
  {"name": "variational grain reconstruction",
   "entry": {"matlab": ["@EBSD.calcGrains", "gbcVariational"], "python": ["mtex.maps.calcgrains.calcGrains", "mtex.maps.criteria.gbcvariational.gbcVariational"]},
   "cases": {op: f"calcGrains of {PARTITIONS[op][0]} {PARTITIONS[op][1]}, the grain of every pixel" for op in PARTITIONS if "variational" in op},
   "tolerance": 0},
]


# the map an op runs on
def source(op):
  if op in PARTITIONS:
    return PARTITIONS[op][0]
  return "peridotite" if op == KINDS_OP else MAPS[op.removesuffix("_bisectors")][0]


def export():
  sys.path.insert(0, os.path.join(HERE, "grains"))
  import run
  os.makedirs(OUT, exist_ok=True)
  if not os.path.exists(os.path.join(run.OUT, "T1", CRACKS + ".bin")):
    run.generate("T1", [CRACKS])


def load(name):
  from mtex import loadEBSD, mtexdata
  if name == "peridotite":
    return loadEBSD(PERIDOTITE)
  if name == "emsphinx_region":
    from mtex import inpolygon
    e = mtexdata("EMSphinx", verbose=False)
    return e[inpolygon(e, REGION)]
  if name == CRACKS:
    sys.path.insert(0, os.path.join(HERE, "grains"))
    import run
    return run.loadMap("T1", CRACKS)
  return mtexdata(name, verbose=False)


# the grain count, then the segments of both boundaries between two grains
def result(g):
  rows = [[len(g), int(np.sum(g.isIndexed)), 0, 0]]
  for b in (g.boundary, g.innerBoundary):
    V, F = np.asarray(b.V, float)[:, :2], np.asarray(b.F)
    ok = (b.grainId > 0).all(axis=1)
    rows.append(np.column_stack([V[F[ok, 0]], V[F[ok, 1]]]))
  return np.vstack(rows)


# the grain count, then the grain id of every pixel at its position
def pixelRows(out):
  g, e = out
  rows = np.column_stack([np.asarray(e.x).reshape(-1), np.asarray(e.y).reshape(-1), np.asarray(e.grainId).reshape(-1), np.zeros(e.size)])
  return np.vstack([[len(g), int(np.sum(g.isIndexed)), 0, 0], rows])


# the pixels outside the grains matched one to one by their largest overlap, those both ports put
# into a grain and those only one of them does
def partitionDeviation(a, b):
  a, b = (x[np.lexsort((np.round(x[:, 1], 6), np.round(x[:, 0], 6)))] for x in (a, b))
  if len(a) != len(b) or not np.allclose(a[:, :2], b[:, :2]):
    return len(a), 0
  ga, gb = a[:, 2].astype(np.int64), b[:, 2].astype(np.int64)
  pair = ga * (gb.max() + 1) + gb
  u, inv, cnt = np.unique(pair, return_inverse=True, return_counts=True)
  ua, ub = u // (gb.max() + 1), u % (gb.max() + 1)
  bestA, bestB = np.zeros(ua.max() + 1, np.int64), np.zeros(ub.max() + 1, np.int64)
  np.maximum.at(bestA, ua, cnt)
  np.maximum.at(bestB, ub, cnt)
  off = ~((cnt == bestA[ua]) & (cnt == bestB[ub]))[inv.reshape(-1)]
  oneOnly = off & ((ga == 0) != (gb == 0))
  return int(np.sum(off & ~oneOnly)), int(np.sum(oneOnly))


# the position of every pixel and the code of its kind, 1 pore to 6 indexed
def kindRows(out):
  from mtex.maps.kinds import KINDS
  kinds, e = out
  code = (kinds.reshape(-1)[:, None] == KINDS[None]).argmax(axis=1) + 1
  return np.column_stack([np.asarray(e.x).reshape(-1), np.asarray(e.y).reshape(-1), code, np.zeros(len(code))])


def run(ops):
  from mtex import calcGrains, classifyNotIndexed, degree
  maps = {m: load(m) for m in {source(op) for op in ops}}

  def call(op):
    name, kw = MAPS[op.removesuffix("_bisectors")]
    kw = {k: v * degree if k == "angle" else v for k, v in kw.items()}
    return lambda: calcGrains(maps[name].copy(), straighten=not op.endswith("_bisectors"), **kw)

  def partition(op):
    name, kw = PARTITIONS[op]
    kw = {k: v * degree if k in ("angle", "variational") else v for k, v in kw.items()}
    return lambda: (lambda e: (calcGrains(e, **kw), e))(maps[name].copy())

  table = {op: (call(op), result) for op in OPS if op != KINDS_OP and op not in PARTITIONS}
  table.update({op: (partition(op), pixelRows) for op in PARTITIONS})
  table[KINDS_OP] = (lambda: (classifyNotIndexed(maps["peridotite"], angle=15 * degree)[0], maps["peridotite"]), kindRows)
  crosscheck.run(OUT, ALGORITHM, table, ops, reps={op: 1 if "full" in op else 3 for op in OPS})


def matlab(ops):
  crosscheck.matlab("bench_calcgrains_ops", repr(OUT), crosscheck.cellOf(ops), "1e7")


# the grain counts, then the segments matched by their midpoints: the largest distance of an
# endpoint from its partner, either way round; the kinds matched by position, the number of
# pixels whose kind differs
def deviation(op, a, b):
  from scipy.spatial import cKDTree
  if op in PARTITIONS:
    off, oneOnly = partitionDeviation(a[1:], b[1:])
    print(f"  {op}: grains {a[0, 0]:.0f} and {b[0, 0]:.0f}, {len(a) - 1} pixels, {off} in another grain, {oneOnly} without a grain in one port")
    return float(off)
  if op == KINDS_OP:
    a, b = (x[np.lexsort((x[:, 1], x[:, 0]))] for x in (a, b))
    differ = int(np.sum(a[:, 2] != b[:, 2])) if len(a) == len(b) and np.allclose(a[:, :2], b[:, :2]) else len(a)
    print(f"  {op}: {len(a)} pixels, {differ} of another kind")
    return float(differ)
  if not np.array_equal(a[0], b[0]) or len(a) != len(b):
    print(f"  {op}: grains {a[0, :2]} and {b[0, :2]}, {len(a) - 1} and {len(b) - 1} segments")
    return float("nan")
  a, b = a[1:], b[1:]
  d, j = cKDTree((b[:, :2] + b[:, 2:]) / 2).query((a[:, :2] + a[:, 2:]) / 2)
  b = b[j]
  same = np.maximum(np.linalg.norm(a[:, :2] - b[:, :2], axis=1), np.linalg.norm(a[:, 2:] - b[:, 2:], axis=1))
  turned = np.maximum(np.linalg.norm(a[:, :2] - b[:, 2:], axis=1), np.linalg.norm(a[:, 2:] - b[:, :2], axis=1))
  dev = np.minimum(same, turned)
  if len(set(j)) != len(j):
    print(f"  {op}: {len(j) - len(set(j))} segments without a partner")
  print(f"  {op}: {len(a)} segments, {int((dev > 1e-9).sum())} apart by more than 1e-9, median of those {np.median(dev[dev > 1e-9]) if (dev > 1e-9).any() else 0:.1e}")
  return float(dev.max())


if __name__ == "__main__":
  cmd, names = sys.argv[1] if len(sys.argv) > 1 else "compare", sys.argv[2:] or OPS
  {"export": export, "run": lambda: run(names), "matlab": lambda: matlab(names),
   "compare": lambda: crosscheck.compare(OUT, ALGORITHM, lambda op: 4, deviation)}[cmd]()
