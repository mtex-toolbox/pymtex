# the energy reconstruction of parent grains against MATLAB: calcParentFromRegionEnergy on a crop of
# mtexdata martensite (no retained austenite) with and without calcTwinPixels and with localHost,
# calcParentFromNeighborEnergy with calcTwinPixels there, and the region energy on a crop of mtexdata
# emsland, whose retained austenite takes part or not
#
#   .venv/bin/python bench/energy_ops.py run [op ...]        this port
#   .venv/bin/python bench/energy_ops.py matlab [op ...]     bench/matlab/bench_energy_ops.m through the bridge
#   .venv/bin/python bench/energy_ops.py compare
#
# Both ports prepare a map alike, outside the timing: the crop, calcGrains at 2 degree (minPixel 2,
# alpha 12, straighten off, so that the boundaries agree to 1e-11), the relationship MATLAB's
# calcParent2Child fits to the crop from Kurdjumov-Sachs, given as numbers so that both start from the
# same one, twin Sigma 3. A run takes seconds in either port. The ports number grains and families
# their own way: a row starts with its key, the centroid of the grain or the position of the pixel,
# then the family and the twin id (and the parent of a grain), for the neighbour energy the region and
# the member of the pixel; compare maps every family of this port to the MATLAB family it shares most
# rows with and counts the rows whose family or twin id differ, with localHost also those whose parent
# lies more than 0.1 degree from MATLAB's.
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools", "graph"))
import crosscheck  # noqa: E402

OUT = os.path.join(HERE, "out", "energy")
ALGORITHM = [
  {"name": "energy parent reconstruction",
   "entry": {"matlab": ["@parentGrainReconstructor.calcParentFromRegionEnergy", "@parentGrainReconstructor.calcTwinPixels"],
             "python": ["mtex.maps.energyreconstruction.calcParentFromRegionEnergy",
                        "mtex.maps.energyreconstruction.calcTwinPixels"],
             "julia": []},
   "cases": {"energy_families": "martensite 120 x 160, twin Sigma 3, region: family, twin id and parent of every grain",
             "energy_pixel": "martensite 120 x 160, twin Sigma 3, region, pixel step: family and twin id of every pixel",
             "energy_neighbour": "martensite 120 x 160, twin Sigma 3, neighbour, pixel step: region and member of every pixel",
             "energy_retained": "emsland 150 x 200, twin Sigma 3, region, pixel step, the retained austenite taking part: every pixel",
             "energy_noretained": "emsland 150 x 200, twin Sigma 3, region, pixel step, retained false: every pixel",
             "energy_localhost": "martensite 120 x 160, twin Sigma 3, region, localHost: family, twin id and parent of every grain"},
   # a host and its twin explaining the same children have the same fidelity, and a child on a variant
   # they share fits both; MATLAB picks between them by the rounding of the sums in minimizeFamilies and
   # of the misfits in the scale, this port takes the first of the tied. With the same rules in copies of
   # MATLAB's minimizeFamilies and energyModel both give the same family and twin id of every grain and
   # of all but 16 of the 14814 pixels of the martensite crop; without them 2.4 percent of the grains and
   # 2.0 percent of the pixels differ there
   "tolerance": 0.1},
]
COLS = {"energy_families": 8, "energy_pixel": 4, "energy_neighbour": 4, "energy_retained": 4, "energy_noretained": 4,
        "energy_localhost": 8}
RUNS = {"energy_families": dict(map="martensite", pixel=False), "energy_pixel": dict(map="martensite"),
        "energy_neighbour": dict(map="martensite", neighbour=True), "energy_retained": dict(map="emsland"),
        "energy_noretained": dict(map="emsland", retained=False),
        "energy_localhost": dict(map="martensite", pixel=False, localHost=True)}
# the crops, rows and columns of the grid, and the relationship fitted to each
CROP = {"martensite": (slice(0, 120), slice(0, 160)), "emsland": (slice(150, 300), slice(200, 400))}
P2C = {"martensite": [-0.92353797100473156, 0.044834357415474431, -0.06505956552351809, 0.37527956171565807],
       "emsland": [-0.92550310109492917, -0.049409486728452238, 0.047506715901595116, -0.37248600568228807]}


# the job of a crop as both ports prepare it
def prepare(name):
  from mtex import calcGrains, degree, mtexdata, orientation, parentGrainReconstructor
  ebsd = mtexdata(name, verbose=False)[CROP[name]]
  grains = calcGrains(ebsd, angle=2 * degree, minPixel=2, alpha=12, straighten=False)
  job = parentGrainReconstructor(ebsd, grains)
  return ebsd, grains, orientation._fromRotation(np.array(P2C[name]), (job.csParent, job.csChild))


def run(ops):
  from mtex import CSL, parentGrainReconstructor
  maps = {RUNS[op]["map"]: None for op in ops if op in RUNS}
  maps = {m: prepare(m) for m in maps}

  # a fresh job on the prepared map, since the reconstruction changes the job it runs on
  def energy(op):
    o = dict(RUNS[op])
    ebsd, grains, p2c = maps[o.pop("map")]
    pixel = o.pop("pixel", True)
    job = parentGrainReconstructor(ebsd, grains)
    job.p2c = p2c
    if o.pop("neighbour", False):
      job.calcParentFromNeighborEnergy(twin=CSL(3, job.csParent), **o)
    else:
      job.calcParentFromRegionEnergy(twin=CSL(3, job.csParent), verbose=False, **o)
    if pixel:
      job.calcTwinPixels()
    return job

  def grainRows(job):
    g = job.grains
    return np.column_stack([np.asarray(g.centroid.data, float).reshape(-1, 3)[:, :2], job.familyId, g.twinId,
                            g.meanRotation.data.reshape(-1, 4)])

  def pixelRows(job):
    fm, e = job.familyModel, job.ebsdPrior
    on = fm.pixelFamily > 0
    xy = np.asarray(e.pos.data, float).reshape(-1, 3)[on, :2]
    return np.column_stack([xy, fm.pixelFamily[on], fm.pixelTwinId[on]])

  # the neighbour energy: the region and the member of every pixel
  def memberRows(job):
    fm, e = job.familyModel, job.ebsdPrior
    on = fm.pixelMember > 0
    return np.column_stack([np.asarray(e.pos.data, float).reshape(-1, 3)[on, :2], fm.pixelFamily[on], fm.pixelMember[on]])

  table = {op: ((lambda op=op: energy(op)), pixelRows if RUNS[op].get("pixel", True) else grainRows) for op in RUNS}
  table["energy_neighbour"] = (table["energy_neighbour"][0], memberRows)
  crosscheck.run(OUT, ALGORITHM, table, ops, reps={op: 1 for op in RUNS})


def matlab(ops):
  for op in ops:
    crosscheck.matlab("bench_energy_ops", repr(OUT), crosscheck.cellOf([op]), "1e7", timeout=120)


# the rows of both ports matched by their keys, the families of this port mapped to the MATLAB family
# they share most rows with; the share of rows whose family or twin id differs, with localHost also
# whose parent lies more than 0.1 degree from MATLAB's under the cubic symmetry
def deviation(op, a, b):
  from scipy.spatial import cKDTree
  d, j = cKDTree(b[:, :2]).query(a[:, :2])
  if len(a) != len(b) or d.max() > 1e-3 or len(set(j)) != len(j):
    return float("nan")
  fa, fb = a[:, 2].astype(np.int64), b[j, 2].astype(np.int64)
  _, ia = np.unique(fa, return_inverse=True)
  vb, ib = np.unique(fb, return_inverse=True)
  C = np.zeros((ia.max() + 1, ib.max() + 1))
  np.add.at(C, (ia, ib), 1)
  same = vb[np.argmax(C, axis=1)][ia] == fb
  ta, tb = a[:, 3], b[j, 3]
  same &= (ta == tb) | (np.isnan(ta) & np.isnan(tb))
  if op == "energy_localhost":
    from mtex import crystalFrame
    from mtex.geometry.kernels import bestDot, qconj, qmul
    G = crystalFrame("m-3m").sym.properGroup().rotations().data.reshape(-1, 4)
    same &= 2 * np.arccos(np.minimum(bestDot(qmul(qconj(b[j, 4:8]), a[:, 4:8]), G)[0], 1)) < np.radians(0.1)
  return float(np.mean(~same))


def compare():
  crosscheck.compare(OUT, ALGORITHM, lambda op: COLS[op], deviation)


if __name__ == "__main__":
  os.makedirs(OUT, exist_ok=True)
  cmd, names = sys.argv[1] if len(sys.argv) > 1 else "compare", sys.argv[2:] or list(COLS)
  {"run": lambda: run(names), "matlab": lambda: matlab(names), "compare": compare}[cmd]()
