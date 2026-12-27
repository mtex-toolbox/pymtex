"""the maps layer: EBSD maps, their lattice, grains and boundaries"""
from .phaselist import phaseList, phaseColorNames, colorTriplet
from .lattice import lattice, mapPlane, latticeBasis
from .polygon import *  # noqa: F401,F403
from .ebsd import EBSD, EBSDsquare
from .gridify import *  # noqa: F401,F403
from .decomposition import decompose, cellComplex
from .criteria import grainBoundaryCriterion, gbcAngle, gbcSoft, gbcEqual, gbcCustom, connectivity
from .criteria.fmc import gbcFMC
from .criteria.gbcvariational import gbcVariational
from .segment import *  # noqa: F401,F403
from .boundary import grainBoundary, triplePointList, triplePoints, chainOrder
from .quadruple import *  # noqa: F401,F403
from .grains import grain2d
from .calcgrains import calcGrains, classifyNotIndexed
from .boundaryresampling import mustKeep, mergeRuns, sharedVertices
from .smoothing import (boundaryFilter, laplaceFilter, taubinFilter, curvatureFilter, huberFilter, boundaryNetwork,
                        pixelCells, restoreArea)
from .shape import shape2d, polygonMoments
from .traces import calcTraces
from .intragranular import neighbourBall
from .reconstruction import parentGrainReconstructor, voteTable, majorityVote
from .variantgraph import mclComponents
from .energyreconstruction import *  # noqa: F401,F403
from .pseudosym import cleanUpPseudoSym
from .simulate import simulateEBSD
from .mapimage import mapImage, mapImageList, rescale, imboxfilt, edgeMap
from .registration import xcfShift, pairShifts
from .trueebsd import trueEbsd
from .hexgrid import hex2cube, cube2hex
from .funcs import (gridify, extent, shift, transform, findByLocation, findByOrientation, inpolygon, reduceBoundary,
                    flip, simplifyBoundary, refineBoundary, smoothBoundary, principalComponents, fitEllipse, longAxis,
                    shortAxis, aspectRatio, paris, shapeFactor, convexity, caliper, paror, surfor, characteristicShape,
                    hull, gradient, gradientX, gradientY, gradientZ, curvature, KAM, calcGROD, grainMean,
                    spatialProfile, calcMisorientation, calcGND, weightedBurgersVec, smooth, fill, fillByGrainId,
                    reduce, subsample, interp, pos2ind, pixelSizeMatch, calcDistortion, undistort, setOptions)

__all__ = ["phaseList", "phaseColorNames", "colorTriplet", "lattice", "mapPlane", "latticeBasis", "EBSD", "EBSDsquare",
           "gridify", "decompose", "cellComplex", "grainBoundaryCriterion", "gbcAngle", "gbcSoft", "gbcEqual",
           "gbcCustom", "connectivity", "gbcFMC", "gbcVariational", "grainBoundary", "triplePointList", "triplePoints",
           "chainOrder", "grain2d", "calcGrains", "classifyNotIndexed", "mustKeep", "mergeRuns", "sharedVertices",
           "boundaryFilter", "laplaceFilter", "taubinFilter", "curvatureFilter", "huberFilter", "boundaryNetwork",
           "pixelCells", "restoreArea", "shape2d", "polygonMoments", "calcTraces", "neighbourBall",
           "parentGrainReconstructor", "voteTable", "majorityVote", "mclComponents", "cleanUpPseudoSym", "simulateEBSD",
           "mapImage", "mapImageList", "rescale", "imboxfilt", "edgeMap", "xcfShift", "pairShifts", "trueEbsd",
           "hex2cube", "cube2hex", "extent", "shift", "transform", "findByLocation", "findByOrientation", "inpolygon",
           "reduceBoundary", "flip", "simplifyBoundary", "refineBoundary", "smoothBoundary", "principalComponents",
           "fitEllipse", "longAxis", "shortAxis", "aspectRatio", "paris", "shapeFactor", "convexity", "caliper",
           "paror", "surfor", "characteristicShape", "hull", "gradient", "gradientX", "gradientY", "gradientZ",
           "curvature", "KAM", "calcGROD", "grainMean", "spatialProfile", "calcMisorientation", "calcGND",
           "weightedBurgersVec", "smooth", "fill", "fillByGrainId", "reduce", "subsample", "interp", "pos2ind",
           "pixelSizeMatch", "calcDistortion", "undistort", "setOptions"]


# The module path used by existing imports.
fmc = __import__(__name__ + ".criteria.fmc", fromlist=["fmc"])
__import__("sys").modules[__name__ + ".fmc"] = fmc
