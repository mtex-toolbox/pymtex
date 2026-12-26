# the consensus reconstruction of parent grains against MATLAB: calcParentFromConsensus on a crop of
# mtexdata martensite, the parent field, the field with the twin Sigma 3 and the flag variant
#
#   .venv/bin/python bench/consensus_ops.py run [op ...]        this port
#   .venv/bin/python bench/consensus_ops.py matlab [op ...]     bench/matlab/bench_consensus_ops.m in a MATLAB of its own
#   .venv/bin/python bench/consensus_ops.py compare
#
# Both ports prepare the map alike, outside the timing: the 120 x 160 crop, calcGrains at 2 degree
# (minPixel 2, alpha 12, straighten off, so that the boundaries agree to 1e-11) and Kurdjumov-Sachs as
# it is, not refined, so that both start from the same relationship. The MATLAB half needs a branch
# with calcParentFromConsensus, MTEX_CONSENSUS_ROOT (by default ../parentConsensus beside this
# repository's checkout). A row is a prior child grain: its centroid, the parent orientation it went
# to (its own orientation where it stayed a child) and its agreement; the deviation is the share of
# the child grains whose parents lie more than a degree apart.
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools", "graph"))
import crosscheck  # noqa: E402

OUT = os.path.join(HERE, "out", "consensus")
ALGORITHM = [
  {"name": "consensus parent reconstruction",
   "entry": {"matlab": ["@parentGrainReconstructor.calcParentFromConsensus"],
             "python": ["mtex.maps.reconstruction.parentGrainReconstructor.calcParentFromConsensus",
                        "mtex.maps.consensus.consensus", "mtex.maps.consensus.agreementMatrix"],
             "julia": []},
   "cases": {"consensus_field": "martensite 120 x 160: the parent field of every child grain",
             "consensus_twin": "martensite 120 x 160, twin Sigma 3: the parent field of every child grain",
             "consensus_variant": "martensite 120 x 160, flag variant: the candidate of every child grain"},
   # the same minimisation on the same candidates and boundaries; every child grain on the same parent
   "tolerance": 0.0},
]
COLS = {op: 7 for op in ALGORITHM[0]["cases"]}
RUNS = {"consensus_field": {}, "consensus_twin": dict(twin=True), "consensus_variant": dict(variant=True)}


# the job of the crop as both ports prepare it
def prepare():
  from mtex import calcGrains, degree, mtexdata, orientation, parentGrainReconstructor
  ebsd = mtexdata("martensite", verbose=False)[:120, :160]
  grains = calcGrains(ebsd, angle=2 * degree, minPixel=2, alpha=12, straighten=False)
  job = parentGrainReconstructor(ebsd, grains)
  return ebsd, grains, orientation.KurdjumovSachs(job.csParent, job.csChild)


def run(ops):
  from mtex import CSL, parentGrainReconstructor
  ebsd, grains, p2c = prepare()

  # a fresh job, since the reconstruction changes the job it runs on
  def consensus(op):
    job = parentGrainReconstructor(ebsd, grains)
    job.p2c = p2c
    o = dict(RUNS[op])
    if o.pop("twin", False):
      o["twin"] = CSL(3, job.csParent)
    job.calcParentFromConsensus(**o)
    return job

  def rows(job):
    c = job.grainsPrior.phaseId == job.childPhaseId
    return np.column_stack([np.asarray(job.grainsPrior.centroid.data, float).reshape(-1, 3)[c, :2],
                            job.grains.meanRotation.data.reshape(-1, 4)[c], job.grains.prop["agreement"][c]])

  table = {op: ((lambda op=op: consensus(op)), rows) for op in RUNS}
  crosscheck.run(OUT, ALGORITHM, table, ops, reps={op: 3 for op in RUNS})


def matlab(ops):
  root = os.environ.get("MTEX_CONSENSUS_ROOT", os.path.join(os.path.dirname(crosscheck.ROOT), "parentConsensus"))
  os.environ["MTEX_BATCH_ROOT"] = os.path.realpath(root)
  crosscheck.matlab("bench_consensus_ops", repr(OUT), crosscheck.cellOf(ops), "1e7")


# the rows of both ports matched by their centroids; the share of child grains whose parents lie more
# than a degree apart under the cubic symmetry
def deviation(op, a, b):
  from scipy.spatial import cKDTree
  from mtex import crystalFrame
  from mtex.geometry.kernels import bestDot, qconj, qmul
  d, j = cKDTree(b[:, :2]).query(a[:, :2])
  if len(a) != len(b) or d.max() > 1e-6 or len(set(j)) != len(j):
    return float("nan")
  G = crystalFrame("m-3m").sym.properGroup().rotations().data.reshape(-1, 4)
  w = 2 * np.arccos(np.minimum(bestDot(qmul(qconj(b[j, 2:6]), a[:, 2:6]), G)[0], 1))
  return float(np.mean(w > np.radians(1)))


def compare():
  crosscheck.compare(OUT, ALGORITHM, lambda op: COLS[op], deviation)


if __name__ == "__main__":
  os.makedirs(OUT, exist_ok=True)
  cmd, names = sys.argv[1] if len(sys.argv) > 1 else "compare", sys.argv[2:] or list(COLS)
  {"run": lambda: run(names), "matlab": lambda: matlab(names), "compare": compare}[cmd]()
