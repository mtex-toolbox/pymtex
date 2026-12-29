# # Parent Beta Phase Reconstruction in Titanium Alloys
#
# On cooling, the cubic beta phase of a titanium alloy transforms almost completely into the
# hexagonal alpha phase. This page recovers the former beta grains from an EBSD map of the alpha
# phase. It follows the steps of
# [Martensite Parent Grain Reconstruction](MaParentGrainReconstruction.html). Beta titanium is
# reconstructed without annealing twins, so the pixel step that separates them is left out:
#
# 1. check that the orientation relationship (OR) fits the map,
# 2. give every alpha grain the parent orientation its neighbours agree with,
# 3. merge the grains that share a parent orientation and remove the noise.

# +
import numpy as np

from mtex import *

ebsd = mtexdata('alphaBetaTitanium', verbose=False)

plot(ebsd['Ti (alpha)'], ipfDirection=zvector, figSize='large')
# -

# Alpha grains of related colours form large blocks, the former beta grains. The colour alone
# does not tell where one beta grain ends and the next one begins.
#
# A little beta titanium is left in the map.

betaPercent = 100 * len(ebsd['Ti (beta)']) / len(ebsd['indexed'])
betaPercent

# ## Segment the alpha grains
#
# Alpha grains of different beta grains may have similar orientations. The small threshold of
# 1.5 degrees keeps them apart, since the reconstruction cannot separate what the segmentation
# has joined. The option `minPixel` removes grains of a single pixel, which are mostly wrongly
# indexed. The outlines are smoothed because the reconstruction uses the length of the
# boundaries.

grains = calcGrains(ebsd, threshold=1.5 * degree, minPixel=2)
grains = smoothBoundary(grains)

# ## Set up the reconstruction job
#
# The Burgers OR aligns a beta $(110)$ plane with an alpha $(0001)$ plane and a beta
# $[1\bar{1}1]$ direction with an alpha $[\bar{2}110]$ direction. The job expects it as the
# misorientation from the parent to the child phase.

job = parentGrainReconstructor(ebsd, grains)
job.p2c = orientation.Burgers(job.csParent, job.csChild)
job

# The summary lists the phases with the number of their grains and the share of the area they
# cover.
#
# ## Check the orientation relationship
#
# [`calcGBFit`](parentGrainReconstructor.calcGBFit.html) returns for every pair of neighbouring
# alpha grains the angle by which their misorientation misses the OR.

burgersFit = np.nanmedian(job.calcGBFit()[0]) / degree
burgersFit

# [`calcParent2Child`](parentGrainReconstructor.calcParent2Child.html) fits the OR to these
# pairs.

# +
jobFit = parentGrainReconstructor(ebsd, grains, job.p2c)
jobFit.calcParent2Child()

fittedFit = np.nanmedian(jobFit.calcGBFit()[0]) / degree
print(f"{fittedFit:.4f}")
angleToBurgers = angle(jobFit.p2c, job.p2c) / degree
print(f"{angleToBurgers:.4f}")
# -

# The fitted OR lies less than half a degree from the Burgers OR, and the misfit hardly changes.
# This page therefore stays with the Burgers OR. In a steel the fitted OR usually lies further
# from the ideal ones, and the fit is an essential step.
#
# ## Choose the parent orientations
#
# Through the Burgers OR an alpha grain may stem from six beta orientations, its *candidates*,
# see [Parent and Child Variants](ParentChildVariants.html).
# [`calcParentFromNeighborEnergy`](parentGrainReconstructor.calcParentFromNeighborEnergy.html)
# chooses one of them for every alpha grain such that neighbouring grains agree along as much of
# the boundary length as possible.
#
# The few grains of retained beta take part with their measured orientation as the only
# candidate.

# +
job.calcParentFromNeighborEnergy()
print(job)

plot(job.parentGrains, ipfDirection=yvector, boundary=False, figSize='large')
# -

# Every alpha grain is coloured by its beta orientation. The large beta grains stand out in
# nearly uniform colours. The colour changes slowly within some of them, because the orientation
# varies within a beta grain. The small white grains agree with none of their neighbours and
# stay alpha grains. The two larger white spots are notIndexed.
#
# ## Merge the beta grains
#
# [`mergeSimilar`](parentGrainReconstructor.mergeSimilar.html) merges neighbouring grains whose
# beta orientations differ by less than the `threshold`. The option `minPixel` removes merged
# grains of fewer than 25 pixels as noise, and the grains around them grow over their pixels.
#
# [`reduceBoundary`](grain2d.reduceBoundary.html) and
# [`smoothBoundary`](grain2d.smoothBoundary.html) smooth the outlines, which follow the single
# pixels.

# +
job.mergeSimilar(threshold=2.5 * degree, minPixel=25)

parentGrains = smoothBoundary(reduceBoundary(job.parentGrains, 3))
numParentGrains = len(parentGrains)
print(numParentGrains)

plot(parentGrains, ipfDirection=yvector, figSize='large')
hold(True)
plot(parentGrains.boundary, lineWidth=3)
hold(False)
# -

# More than 17,000 alpha grains end in 23 beta grains. The outlines are ragged around the narrow
# grains on the right. These hold only a few alpha grains, so fewer neighbours speak for their
# orientation than in the large grains.
#
# ## Check the fit of every pixel
#
# [`calcParentEBSD`](parentGrainReconstructor.calcParentEBSD.html) transfers the reconstruction
# back to the pixels of the map. `parentEBSD.fit` is the angle between the measured alpha
# orientation and the nearest variant of the beta grain.

# +
parentEBSD = job.calcParentEBSD()

fitQuantiles = np.nanquantile(parentEBSD.fit, [0.5, 0.9, 0.99]) / degree
print(fitQuantiles)

plot(parentEBSD, parentEBSD.fit / degree, figSize='large')
mtexColorbar(title='fit (degrees)')
setColorRange([0, 5])
mtexColorMap('LaboTeX')

hold(True)
plot(parentGrains.boundary, lineWidth=2)
hold(False)
# -

# A beta grain with a wrong orientation would be dark as a whole. The darkest area is the lower
# tip of the second large grain from the left. The colour of this grain also changes there in
# the map of the parent orientations. The beta orientation is turned by about two degrees at the
# tip, and every pixel is compared with the mean orientation of its beta grain.
#
# ## Compare the beta grains with the alpha map
#
# The outlines of the beta grains on the measured alpha orientations are the final check.

# +
plot(grains['Ti (alpha)'], ipfDirection=zvector, boundary=False, figSize='large')

hold(True)
plot(parentGrains.boundary, lineWidth=3, lineColor='white')
hold(False)
# -

# The white lines run along the edges of the blocks that the first map showed by colour only.
#
# ## References
#
# * R. Hielscher,
#   [Parent grain reconstruction by energy minimisation](https://arxiv.org/abs/2612.43864),
#   *arXiv* (2026), introduces the neighbour energy used here.
# * F. Niessen, T. Nyyssönen, A. A. Gazder, and R. Hielscher,
#   [Parent grain reconstruction from partially or fully transformed microstructures in MTEX](https://doi.org/10.1107/S1600576721011560),
#   *Journal of Applied Crystallography* 55 (2022), 180-194, defines the generic MTEX
#   reconstruction framework and the `parentGrainReconstructor` class.
# * W. G. Burgers,
#   [On the process of transition of the cubic-body-centered modification into the hexagonal-close-packed modification of zirconium](https://doi.org/10.1016/S0031-8914(34)80244-3),
#   *Physica* 1 (1934), 561-586, establishes the orientation relationship used here.
#
# ## Next
#
# [Fitting the Orientation Relationship](OrientationRelationshipFit.html) explains how
# `calcParent2Child` works and how to refit the OR to a finished reconstruction.
