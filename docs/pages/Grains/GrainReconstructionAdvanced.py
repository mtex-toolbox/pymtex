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
# [`gbcCustom`](gbcCustom.html), [`gbcVariants`](gbcVariants.html), and
# [`gbcFMC`](gbcFMC.gbcFMC.html). The default is `gbcAngle`. The criterion `gbcVariants`
# separates variant ids during
# [parent grain reconstruction](MaParentGrainReconstruction.html). The other alternatives
# are developed here.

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
# ending inside a grain. Those weights become useful when
# [Markovian Clustering](GrainReconstructionMCL.html) replaces connected components with a
# weighted graph clustering.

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

# ## Grain reconstruction in heavily deformed microstructures
#
# The threshold angle rests on one assumption: that a misorientation between two
# neighbouring pixels means the same thing everywhere on the map. A single threshold should
# then separate "inside a grain" from "across a grain boundary". In a heavily deformed
# material that assumption fails from both sides. Inside a grain the lattice is bent. Small
# neighbour-to-neighbour changes can accumulate to tens of degrees across it. Between two
# grains, the misorientation may be below any threshold one would call high angle.
#
# We use an austenitic steel deformed in situ. It was indexed by spherical pattern matching
# rather than by the Hough transform. Its orientation noise is about 0.1 degree. This is
# roughly one order of magnitude below that of a typical Hough-indexed map, so the
# deformation substructure is resolved.

# +
plottingConvention.default('y↓→x')
ebsd = mtexdata('EMSphinx', verbose=False)

# the deformed austenite
ebsd = ebsd['Iron fcc']

plot(ebsd, ipfDirection=zvector)
# -

# The colour gradients within the elongated grains show the bent lattice. We zoom into a
# smaller region to see what a threshold makes of it.

# +
region = [40, 30, 80, 60]
ebsd = ebsd[ebsd.inpolygon(region)]

plot(ebsd, ipfDirection=zvector)
# -

# At the usual 10 degree threshold, the reconstruction misses every boundary below that
# angle. The figure shows several such low-angle boundaries with no black line on them.

# +
grains = smoothBoundary(calcGrains(ebsd.copy(), angle=10 * degree, minPixel=10))

plot(ebsd, ipfDirection=zvector)
hold(True)
plot(grains.boundary, lineWidth=1.5)
hold(False)
# -

# Lowering the threshold does not solve the problem. Before it reaches all the boundary
# angles of interest, it cuts through the bent lattice inside grains. The dense black lines
# in the next figure follow contours of the smooth orientation field rather than physical
# grain boundaries.

# +
grains = smoothBoundary(calcGrains(ebsd.copy(), angle=0.5 * degree, minPixel=10))

plot(ebsd, ipfDirection=zvector)
hold(True)
plot(grains.boundary, lineWidth=1.5)
hold(False)
# -

# ## Fast multiscale clustering
#
# The way out is to stop asking about pixel pairs in isolation. Fast multiscale clustering,
# [`gbcFMC`](gbcFMC.gbcFMC.html), builds a hierarchy of progressively coarser pixel
# aggregates. It fits the lattice gradient within each aggregate. It then compares the
# residual misorientation between aggregates with their internal orientation spread. A 1
# degree step between two uniform aggregates can therefore be a boundary. A comparable step
# explained by bending within one grain is not. FMC has no threshold angle.
#
# The keyword `fmc` selects this criterion. Its value is `cmaha`. This controls how sharply
# an unexpected residual misorientation suppresses the coupling between two aggregates.
# Larger values return more grains.

# +
grains = calcGrains(ebsd.copy(), fmc=0.5, minPixel=10)
grains = smoothBoundary(grains)

plot(ebsd, ipfDirection=zvector)
hold(True)
plot(grains.boundary, lineWidth=1.5)
hold(False)
# -

# The low-angle boundaries missed by the 10 degree threshold now appear, without the dense
# spurious contours produced by the 0.5 degree threshold.
#
# Raising `cmaha` resolves more of the substructure within those grains, including the
# dislocation cells that carry the deformation.

# +
grains = calcGrains(ebsd.copy(), fmc=1.5, minPixel=10)
grains = smoothBoundary(grains)

plot(ebsd, ipfDirection=zvector)
hold(True)
plot(grains.boundary, lineWidth=1.5)
hold(False)
# -

# Finally, we apply the same reconstruction to the full map. Unlike a local threshold
# criterion, FMC clusters the entire map at once rather than one pixel pair at a time, which
# is why this takes a few seconds. The keyword `verbose` prints how far the hierarchy
# coarsened and the scales from which the final grains were read.

# +
ebsd = mtexdata('EMSphinx', verbose=False)
ebsd = ebsd['Iron fcc']

grains = calcGrains(ebsd.copy(), fmc=1.5, minPixel=10, verbose=True)
grains = smoothBoundary(grains)

plot(ebsd, ipfDirection=zvector)
hold(True)
plot(grains.boundary)
hold(False)
# -

# ## Choosing a criterion
#
# Use a phase-dependent threshold when the phases deform differently, a custom criterion
# when the physical separator is another per-pixel quantity, and fast multiscale clustering
# when the lattice bends inside the grains. In every case, repeat the reconstruction over
# defensible nearby settings before treating a grain count or size distribution as
# measured.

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
# * R. Hielscher, F. Bartel, and T. B. Britton,
#   [Gazing at crystal balls: Electron backscatter diffraction pattern analysis and cross correlation on the sphere](https://doi.org/10.1016/j.ultramic.2019.112836),
#   *Ultramicroscopy* 207 (2019), 112836. This paper describes the spherical indexing of
#   the deformed steel map. For a direct precision comparison with Hough indexing, see G.
#   Sparks et al., *Ultramicroscopy* 222 (2021), 113187,
#   [doi:10.1016/j.ultramic.2020.113187](https://doi.org/10.1016/j.ultramic.2020.113187).

# ## Next
#
# [Markovian Clustering](GrainReconstructionMCL.html) continues on the same steel region and
# lets the fractional criterion weights influence the grouping itself. The boundaries and
# the internal boundaries a criterion draws are developed in
# [Grain Boundaries](GrainBoundaries.html) and [Subgrain Boundaries](SubGrainBoundaries.html).

# ## Technical details
#
# `calcGrains` writes the grain ids into the map it is given, and `minPixel` marks the
# pixels of the grains it culls notIndexed there. Every reconstruction on this page
# therefore runs on `ebsd.copy()`, so that the maps drawn under the boundaries are the
# measured ones. `gbcSoft([10 2]*degree)` is `gbcSoft(10 * degree, 2 * degree)`. A custom
# criterion overrides `evaluate` where MATLAB's overrides `doEvaluate`, and the base class
# has no `prepare` hook.
#
# Fast multiscale clustering picks its seeds in order of coupling and aggregate size, and
# the order of the pixels decides between equal values. MATLAB stores this map with y
# running fastest, the port with x. Taken in MATLAB's order, the zoom gives MATLAB's 55 and
# 107 grains at `cmaha` 0.5 and 1.5 and the same hierarchy pair for pair; in the port's own
# order it gives 56 and 113. The full map gives 1902 grains for MATLAB's 1894.
#
# `verbose` prints one report for every set of pixel pairs the reconstruction hands the
# criterion: the decomposition, the segmentation and the split of the quadruple points each
# ask it. The grains are read off the report whose hierarchy coarsens to about 1900
# aggregates; the others see too few neighbouring pairs to coarsen at all.
