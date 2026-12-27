# # Grain Boundary Criteria
#
# [Grain Reconstruction](GrainReconstruction.html) separates two neighbouring pixels of one
# phase when their misorientation exceeds a threshold angle. This page shows how to replace
# that rule rather than tune its angle. If misorientation is new to you, first see
# [Misorientation Theory](MisorientationTheory.html).
#
# It helps to separate `calcGrains` into three operations:
#
# 1. partition the measured surface into cells
# 2. assign a connectivity to each pair of neighbouring cells
# 3. collect connected cells into grains
#
# This page replaces the second operation. The first, which also decides how `notIndexed`
# regions are closed, is the subject of
# [Cracks, Pores and Pockets](GrainReconstructionCracks.html).
# [Markovian Clustering](GrainReconstructionMCL.html) replaces the third. Denoising
# orientations and filling missing orientations are separate preprocessing decisions; see
# [Denoising Orientation Maps](EBSDDenoising.html) and
# [Fill Missing Data in Orientation Maps](EBSDFilling.html).
#
# We use the same subregion of the forsterite data set as
# [Grain Reconstruction](GrainReconstruction.html).

import numpy as np

from mtex import *

# +
plottingConvention.default('y↑→x')
ebsd = mtexdata('forsterite', verbose=False)
ebsd = ebsd[ebsd.inpolygon(np.array([5, 2, 10, 5]) * 1e3)]
# -

# ## The grain boundary criterion
#
# A [`grainBoundaryCriterion`](grainBoundaryCriterion.html) evaluates arrays of
# neighbouring pixel indices at once. It returns one connectivity per pair, from `0` for
# separated to `1` for fully connected. The discrete angle criterion uses three values:
#
# * `1` means no boundary
# * `0.5` means a boundary drawn inside a connected grain
# * `0` means a grain boundary that separates the cells
#
# Without clustering, every positive connectivity joins the graph used to form grains. A
# connectivity at or below `0.5` is also drawn as a boundary. A continuous criterion can
# therefore draw a boundary between two cells that remain connected through the grain. The
# soft-threshold example below makes this distinction visible.
#
# Normally [`calcGrains`](EBSD.calcGrains.html) constructs a criterion from its options. It
# also accepts a criterion object directly, so this call is the same as
# `calcGrains(ebsd, angle=10 * degree, minPixel=5)`.

grainsUniform = calcGrains(ebsd.copy(), gbcAngle(10 * degree), minPixel=5)

# MTEX supplies [`gbcAngle`](gbcAngle.html), [`gbcSoft`](gbcSoft.html),
# [`gbcCustom`](gbcCustom.html), [`gbcVariants`](gbcVariants.html),
# [`gbcFMC`](gbcFMC.gbcFMC.html), and [`gbcVariational`](gbcVariational.html). The default
# is `gbcAngle`. The criterion `gbcVariants` separates variant ids during
# [parent grain reconstruction](MaParentGrainReconstruction.html), and `gbcFMC` and
# `gbcVariational` are the subject of
# [Grain Reconstruction in Deformed Microstructures](GrainReconstructionDeformed.html). The
# other alternatives are developed here.

# ## Phase-dependent thresholds
#
# Different phases may require different boundary angles. A list gives one threshold per
# phase, in the order of `ebsd.CSList`. Its displayed summary makes that order explicit.

ebsd.CSList

# The first entry is `notIndexed`. It is never used as an angular threshold, but it must be
# present. The other four entries belong to the four minerals. Here forsterite, the phase
# that carries the deformation in this specimen, is separated at 5 degrees. The other
# phases keep the 10 degree threshold.

# +
threshold = [10 * degree,   # notIndexed, never used
             5 * degree,    # Forsterite
             10 * degree,   # Enstatite
             10 * degree,   # Diopside
             10 * degree]   # Silicon

grainsPhase = calcGrains(ebsd.copy(), angle=threshold, minPixel=5)

newMtexFigure(layout=[2, 1])
plot(ebsd, micronbar=False, legend=False)
hold(True)
plot(smoothBoundary(grainsUniform).boundary, lineWidth=1)
hold(False)
mtexTitle('10 degree for every phase')
nextAxis()
plot(ebsd, micronbar=False, legend=False)
hold(True)
plot(smoothBoundary(grainsPhase).boundary, lineWidth=1)
hold(False)
mtexTitle('5 degree for forsterite')
# -

# The lower threshold adds boundaries inside the blue forsterite grains and splits them
# more finely. The other phases use exactly the same criterion as in the uniform
# reconstruction and are unchanged.
#
# An entry may itself be a pair `[highAngle, lowAngle]`. The first angle separates grains;
# the second records internal boundaries. See [Subgrain Boundaries](SubGrainBoundaries.html)
# for that distinction.

# ## Soft thresholds
#
# A hard threshold is discontinuous in the data. Neighbouring pixels 9.9 degrees apart
# remain together, while pixels 10.1 degrees apart separate, although the physical
# distinction is unlikely to be that sharp.
#
# [`gbcSoft`](gbcSoft.html) replaces the step with an error function. Its two parameters
# are the centre angle and transition width. Connectivity then decreases gradually across
# the band.

# +
grainsSoft = smoothBoundary(calcGrains(ebsd.copy(), gbcSoft(10 * degree, 2 * degree), minPixel=5))

plot(ebsd, micronbar=False, legend=False)
hold(True)
plot(grainsSoft.boundary, lineWidth=1)
plot(grainsSoft.innerBoundary, lineWidth=2, lineColor='red')
hold(False)
# -

# On its own, the soft criterion still forms grains from positive graph connections. The
# error function reaches numerical zero only after its transition has saturated, so this
# example merely raises the effective splitting angle. It returns as many grains of each
# phase as a hard 14 degree threshold.
#
# The fractional values still record the transition band. A pair past the centre can have
# a boundary drawn while remaining connected inside its grain; these are the red segments
# ending inside a grain. [Markovian Clustering](GrainReconstructionMCL.html) clusters these
# weights instead of taking the connected components.

# ## Segmenting by another per-pixel property
#
# [`gbcCustom`](gbcCustom.html) separates neighbouring pixels when a supplied per-pixel
# property differs by more than a threshold. The property may be numeric, a
# [`vector3d`](vector3d.vector3d.html), or a [`quaternion`](quaternion.quaternion.html).
# Vectors and quaternions are compared by their angle.
#
# The custom criterion compares only that property; it does not add a phase check. Subset a
# multiphase map to one phase, as below, or enforce phase separation in a criterion of your
# own. This keeps the resulting grains phase-homogeneous.
#
# Here grains are defined by their c-axis alone. Two forsterite pixels may belong to the
# same grain whenever their c-axes agree, regardless of the rotation about that axis.

# +
fo = ebsd['Forsterite']
cAxis = fo.orientations * Miller(0, 0, 1, fo.CS)

grainsC = calcGrains(fo.copy(), gbcCustom(cAxis, 10 * degree, antipodal=True), minPixel=5)
grainsA = calcGrains(fo.copy(), angle=10 * degree, minPixel=5)
# -

# The keyword `antipodal` is passed to [`angle`](vector3d.angle.html). It makes the c-axis
# an axis rather than a direction. Without it, opposite senses of the same axis would be
# treated as different.
#
# Draw the ordinary reconstruction in black and the c-axis reconstruction in red. Black
# segments that remain visible mark boundaries across which the c-axes agree but the
# rotations about them differ.

# +
ipfKey = ipfColorKey(fo.CS)
ipfColor = ipfKey.orientation2color(fo.orientations)

plot(fo, ipfColor, micronbar=False)
hold(True)
plot(grainsA.boundary, lineWidth=3, lineColor='black')
plot(grainsC.boundary, lineWidth=1, lineColor='red')
hold(False)
# -

# Only a few black segments remain on this specimen, so the c-axis joins hardly any grains.
# Such mergers would be more common in a material with a strong fibre texture.

# ## Writing your own criterion
#
# A custom criterion is a subclass of
# [`grainBoundaryCriterion`](grainBoundaryCriterion.html). Implement the method
# `evaluate(self, ebsd, i, j)`. The arrays `i` and `j` list neighbouring pixel indices and
# the output must have the same size.
#
# This example requires both a small misorientation and adequate band contrast. The second
# condition stops a grain from leaking through a chain of poorly indexed pixels. The value
# `minBC = 50` is specific to the data and acquisition settings; inspect the band-contrast
# distribution before choosing it.
#
# ```python
# class gbcAngleAndBC(grainBoundaryCriterion):
#
#   def __init__(self, threshold=10 * degree, minBC=50):
#     self.threshold, self.minBC = threshold, minBC
#
#   def evaluate(self, ebsd, i, j):
#
#     # delegate the misorientation part
#     out = gbcAngle(self.threshold).evaluate(ebsd, i, j)
#
#     # veto connections through low band contrast
#     bc = ebsd.bc.reshape(-1)
#     out[(bc[i] < self.minBC) | (bc[j] < self.minBC)] = 0
#     return out
# ```
#
# It can then be passed like any other criterion:
#
# ```python
# grains = calcGrains(ebsd, gbcAngleAndBC(), minPixel=5)
# ```
#
# A criterion that needs information from the whole map computes it in its constructor, as
# `gbcCustom` takes the per-pixel property it compares.

# ## Choosing a criterion
#
# Use a phase-dependent threshold when the phases deform differently, a custom criterion
# when the physical separator is another per-pixel quantity, and fast multiscale clustering
# when the lattice bends inside the grains or the variational criterion when the boundaries
# are smeared over several pixels, as in
# [Grain Reconstruction in Deformed Microstructures](GrainReconstructionDeformed.html). In
# every case, repeat the reconstruction over defensible nearby settings before treating a
# grain count or size distribution as measured.

# ## References
#
# * F. Bachmann, R. Hielscher, and H. Schaeben,
#   [Grain Detection from 2d and 3d EBSD Data - Specification of the MTEX Algorithm](https://doi.org/10.1016/j.ultramic.2011.08.002),
#   *Ultramicroscopy* 111 (2011), 1720-1733. This paper derives the Voronoi reconstruction
#   used by `calcGrains`.
# * C. McMahon, B. Soe, A. Loeb, A. Vemulkar, M. Ferry, and L. Bassman,
#   [Boundary identification in EBSD data with a generalization of fast multiscale clustering](https://doi.org/10.1016/j.ultramic.2013.04.009),
#   *Ultramicroscopy* 133 (2013), 16-25. This paper introduces the criterion behind
#   `gbcFMC`.

# ## Next
#
# [Grain Reconstruction in Deformed Microstructures](GrainReconstructionDeformed.html) applies
# the threshold, the variational reconstruction and fast multiscale clustering to a heavily
# deformed steel. The boundaries and the internal boundaries a criterion draws are developed
# in [Grain Boundaries](GrainBoundaries.html) and [Subgrain Boundaries](SubGrainBoundaries.html).

# ## Technical details
#
# `calcGrains` writes the grain ids into the map it is given, and `minPixel` marks the
# pixels of the grains it culls notIndexed there. Every reconstruction on this page
# therefore runs on `ebsd.copy()`, so that the maps drawn under the boundaries are the
# measured ones. `gbcSoft([10 2]*degree)` is `gbcSoft(10 * degree, 2 * degree)`. A custom
# criterion overrides `evaluate` where MATLAB's overrides `doEvaluate`, and the base class
# has no `prepare` hook.
