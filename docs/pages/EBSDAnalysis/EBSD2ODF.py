# # ODF Estimation from EBSD Data
#
# An EBSD map records one orientation at every indexed measurement. That is a finite list
# of points, and a plot of that list shows where orientations occur but not how many.
# Answering *how much* of the specimen sits near an orientation needs a continuous
# density, and this page estimates one.
#
# The page assumes phase selection from [Select EBSD Data](EBSDSelect.html) and the
# scatter plots of [Plotting Individual Orientations](EBSDOrientationPlots.html). A
# *reference frame* is the coordinate system in which the data are expressed. Check it as
# described in [Reference Frame](EBSDReferenceFrame.html) before reading a specimen
# direction from any figure below.
#
# A *plotting convention* states how that frame is laid out on screen. The convention
# below draws specimen Y upward and specimen X to the right. It changes the screen
# layout, not the measured orientations.

import numpy as np

from mtex import *

# +
plottingConvention.default('y↑→x')
ebsd = mtexdata('copper')

# a density describes one phase, so select it first
copper = ebsd['copper']
ori = copper.orientations
ori
# -

plot(copper, ipfDirection=zvector)

# The list holds 16116 orientations. The [IPF colours](EBSDIPFMap.html) form broad
# patches, because neighbouring pixels of one grain repeat nearly the same orientation. A
# *grain* is a phase-homogeneous, spatially connected region of EBSD pixels produced by
# segmentation. This map contains a few hundred of them, so its 16116 orientations are
# far fewer than 16116 independent observations. That distinction decides everything
# below.

# ## Start with the orientations themselves
#
# A pole figure fixes a crystal direction and shows where it points in the specimen.
# Drawing one marker per measurement shows the data and nothing but the data.

h = cat(Miller(1, 0, 0, ori.CS), Miller(1, 1, 0, ori.CS), Miller(1, 1, 1, ori.CS))
plotPF(ori, h, antipodal=True, markerSize=2)

# MTEX drew 208 of the 16116 orientations at random, since every one of them contributes
# several symmetrically equivalent poles and the full list would be an opaque blot. The
# option `all=True` overrides that, and `points` sets the sample size.
#
# The markers cover the whole pole figure with faint clumping. Some directions are
# visibly more populated than others, but the plot gives no way to say how much more.
# Overlapping markers hide their own count, so two spots of equal appearance may differ
# by a factor of ten.
#
# Sections through orientation space keep all three orientation coordinates instead of
# projecting one away.

plotSection(ori, 'sigma', sections=6, points=2000)

# Now the structure of the sample is plain: the markers sit in tight knots of a dozen or
# more. Each knot is one grain measured many times, not a texture component observed many
# times. The knots can be seen but not counted, exactly as in the pole figure.

# ## Contouring turns markers into values
#
# Adding the option `contourf` replaces the markers by filled contours with a colour bar,
# so the plot finally carries numbers.

plotPF(ori, h, antipodal=True, contourf=True)
mtexColorbar(title='mrd')

# The unit is *multiples of a random distribution* (mrd). A uniform texture is 1 mrd
# everywhere, so 4 mrd means four times as many poles as a uniform specimen would put
# there. It is not a percentage of the specimen.
#
# The colour bars top out between 3.7 and 4.7 mrd, spread over dozens of separate small
# spots rather than a few texture components.
#
# Those values are not measured but estimated. MTEX places a small bell-shaped function,
# a *kernel*, on every plotted pole and adds the copies up. The width of that kernel is
# its *halfwidth*, the angular distance at which it falls to half its peak value. Left
# unspecified, the contoured pole figure uses 5 degrees. Ask for 15 degrees instead.

plotPF(ori, h, antipodal=True, contourf=True, halfwidth=15 * degree)
mtexColorbar(title='mrd')

# Nothing about the specimen changed between the two figures, and nothing about the
# measurements did either. The dozens of 4 mrd spots have become a gentle undulation
# reaching 1.5 mrd, because one hidden parameter was given a different value. A number
# read off the first figure is therefore a statement about the halfwidth as much as about
# the copper.

# ## Estimate the density explicitly
#
# [calcDensity](rotation.calcDensity.html) performs the same construction in orientation
# space and returns the result as an object. An *orientation distribution function* (ODF)
# is a density over the orientations of one phase, normalized so that a uniform texture
# is 1 mrd.

# +
odf = calcDensity(ori, halfwidth=10 * degree)
odf
# -

peakDensity = max(odf)[0]
peakDensity

plotSection(odf, 'sigma', sections=6, contourf=True)
mtexColorbar(title='mrd')

# The maxima sit where the knots of the scatter plot were, and the highest reaches 3.7
# mrd. Unlike the contoured pole figure, this estimate is a function that can be
# evaluated, integrated, and compared.
#
# The contoured pole figure was the same estimate seen through one projection. Contouring
# poles with a given halfwidth reproduces the pole figure of the ODF estimated with that
# halfwidth exactly, because projecting the orientation-space kernel onto the sphere
# gives the kernel used there. What `calcDensity` adds is that the choice is visible and
# the result is kept.

# ## The halfwidth is the decisive parameter
#
# Estimate the same map with a sharper and a smoother kernel and collect the peak
# densities.

# +
odfSharp = calcDensity(ori, halfwidth=4 * degree)
odfSmooth = calcDensity(ori, halfwidth=20 * degree)

halfwidthInDegree = [4, 10, 20]
peakMRD = [max(odfSharp)[0], max(odf)[0], max(odfSmooth)[0]]
for hw, p in zip(halfwidthInDegree, peakMRD):
  print(f'halfwidth {hw:2d} degree: peak {p:.4g} mrd')
# -

# A factor of five in halfwidth moves the peak by a factor of twenty five, from 37 mrd to
# 1.4 mrd. All three describe the same 16116 measurements, so at most one of them
# describes the copper.
#
# Reconstruct the grains and plot the sharpest estimate with the measured pixel
# orientations on top of it. `minPixel` discards segmented regions below five pixels;
# [Grain Reconstruction](GrainReconstruction.html) explains that choice.

# +
grains = calcGrains(ebsd, minPixel=5)
copperGrains = grains['copper']
grainCount = len(copperGrains)
grainCount
# -

# +
plotSection(odfSharp, 'sigma', sections=6, contourf=True)
hold(True)
plotSection(ebsd.orientations, 'sigma', sections=6, markerSize=3, markerFaceColor='none', markerEdgeColor='orange')
hold(False)
# -

# Every spike sits on a dense cluster of orange markers, the pixels of one grain, and the
# sections are white between the clusters. With a 4 degree kernel the estimate is a
# picture of the 367 grains rather than of a texture, and its 37 mrd maximum lies 0.7
# degrees from the mean orientation of the largest grain, which covers 669 pixels. One
# well-measured grain has become a texture component.
#
# Every ODF averages 1 mrd over orientation space, since that is what the normalization
# means. Ask this one for its average at the grain mean orientations alone.

sharpAtGrainMeans = np.mean(odfSharp.eval(copperGrains.meanOrientation))
sharpAtGrainMeans

# The 367 grains carry 5.8 times the average density, which is where the spikes came from.
# The opposite extreme fails the other way round.

plotSection(odfSmooth, 'sigma', sections=6, contourf=True)
mtexColorbar(title='mrd')

# The whole function now lies between 0.7 and 1.4 mrd, and neighbouring maxima of the
# previous figures have merged into single broad hills. A genuine sharp component would
# be flattened the same way, so this estimate cannot distinguish a weak texture from a
# smeared strong one.
#
# Between those extremes there is no value that is right in general. A halfwidth that is
# too small reproduces the individual grains, one that is too large erases the features
# worth reporting, and which of the two errors matters depends on how representative the
# map is for the whole specimen. A map holding a few hundred grains cannot support a
# sharp ODF, however many pixels it has.

# ## Letting the data choose the halfwidth
#
# [calcKernel](orientation.calcKernel.html) selects the halfwidth from the map itself. For
# every candidate halfwidth it estimates how far the resulting density would lie from the
# unknown texture, as an integrated squared error, and returns the kernel where that error
# is least. The rule is called unbiased cross-validation (UCV). Give it the map after grain
# reconstruction: `calcGrains` above stored the grain id of every pixel in `ebsd`, and the
# selection needs them.

psi = calcKernel(ebsd['copper'])
selectedHalfwidth = psi.halfwidth() / degree
selectedHalfwidth

# The map asks for 7.5 degrees, between the spiky 4 degrees and the smeared 20 degrees.
# Estimate the density from all pixels with this kernel.

# +
odfSelected = calcDensity(ori, kernel=psi)
plotSection(odfSelected, 'sigma', sections=6, contourf=True)
mtexColorbar(title='mrd')
# -

# Some twenty separate maxima of up to 6.6 mrd stand on a background below 1 mrd. The
# maxima no longer sit on single grains: averaged over the grain mean orientations this
# density is 1.8 mrd, against 5.8 mrd for the 4 degree estimate.

selectedAtGrainMeans = np.mean(odfSelected.eval(copperGrains.meanOrientation))
selectedAtGrainMeans

# The halfwidth is set by how much the map can tell, not by its pixel count. Its grains are
# few and of very different sizes, so weighted by area the 16116 pixels carry as much
# information as about a hundred equally sized grains. Any kernel narrower than 7.5 degrees
# would let the sampling noise of so few grains raise bumps above a fifth of the estimate's
# maximum, and `calcKernel` never selects such a kernel. This lower bound is called the
# noise floor.

# ## Why the grain ids matter
#
# Neighbouring pixels of one grain are near copies of each other. The selection therefore
# splits the map into parts that share no grain and compares only pixels of different parts,
# so the copies inside a grain drop out without discarding a pixel. Given the bare list of
# orientations, `calcKernel` would have to count every pixel as an independent observation.
# The orientations of a map carry the mark `notIID` for that reason, and `calcKernel` refuses
# them without grain ids. Clear the mark on a copy to see what the rule makes of the pixels.

# +
oriPixels = ori.copy()
oriPixels.notIID = False

psiPixel = calcKernel(oriPixels, method='UCV')
pixelHalfwidth = psiPixel.halfwidth() / degree
pixelHalfwidth
# -

# The bare list returns 2 degrees, the narrowest candidate. The rule reads the repetition
# inside every grain as a sharp texture, and with 16116 supposedly independent observations
# it expects hardly any sampling noise. Select from orientations only when they are
# independent, for example grain mean orientations, or pass the grain ids with
# `calcKernel(ori, groups=grainId)`.

# ## A cautious alternative
#
# The selected halfwidth is the best guess, not a guarantee. When spurious features would be
# costly, `'conservative'` returns a halfwidth that is at least as wide as the one of least
# error with high probability.

psiConservative = calcKernel(ebsd['copper'], method='conservative')
conservativeHalfwidth = psiConservative.halfwidth() / degree
conservativeHalfwidth

# It returns 40 degrees, its widest candidate. A hundred grains' worth of information bounds
# the texture too loosely for the rule to promise any sharper estimate. Read this as a
# statement about the size of the map: a larger map, or several maps of the same specimen,
# would narrow it.

# ## Other selection rules
#
# `calcKernel` also offers Kullback--Leibler cross-validation (`'KLCV'`), which scores how
# well a density from all other orientations predicts each omitted one, and two rules that
# read only the number of orientations and the symmetry. All three count every orientation as
# an independent observation, so they do not accept a map. Compare them with the default on
# the 367 grain mean orientations.

for method in ('UCV', 'KLCV', 'RuleOfThumb', 'magicRule'):
  psiK = calcKernel(copperGrains.meanOrientation, method=method)
  print(f'{method:12s} selected halfwidth {psiK.halfwidth() / degree:.4g} degree')

# UCV and KLCV ask for 4.1 and 4.7 degrees, the two rules for about 15. Both cross-validation
# results are narrower than the 7.5 degrees of the map. Equal grain means count a five-pixel
# grain as much as a 669-pixel one, so they describe the population of 367 grains rather than
# the mapped area, and 367 equal votes carry more information than a hundred effective ones.
# The two rules ignore the data beyond its size. [Optimal Kernel Selection](OptimalKernel.html)
# compares all methods against a known model ODF, where UCV comes closest to the halfwidth of
# least error.

# ## What one observation stands for
#
# The halfwidth settles how far each observation spreads. Which observations enter the
# sum is a separate question with three common answers. All estimates so far used one
# observation per pixel; the other two put one observation per grain, with and without
# an area weight.

# +
odfEqualGrain = calcDensity(copperGrains.meanOrientation, halfwidth=10 * degree)
odfAreaGrain = calcDensity(copperGrains.meanOrientation, weights=copperGrains.area, halfwidth=10 * degree)

for name, f in [('every pixel', odf), ('every grain', odfEqualGrain), ('grain means by area', odfAreaGrain)]:
  print(f'{name:22s} peak {max(f)[0]:.4g} mrd, distance to the pixel ODF {calcError(odf, f):.4g}')
# -

# On a regular scan, one pixel per measurement weights each orientation by the area it
# covers. Grain means with equal weights describe the population of segmented grains, where
# a five-pixel grain counts as much as a 669-pixel one; its peak of 2.5 mrd is the weakest of
# the three. Weighting the grain means by grain area restores area weighting and comes back
# close to the pixel estimate: [calcError](SO3Fun.calcError.html) measures 0.02 against it,
# where equal grain weights measure 0.16.
#
# The two grain-based estimates share a cost that the table does not show. Each grain
# enters as a single orientation, so the orientation spread inside it is discarded
# entirely.

meanSpread = np.mean(copperGrains.GOS) / degree
meanSpread

# ---

maxSpread = np.max(copperGrains.GOS) / degree
maxSpread

# In this recrystallized copper the mean spread within a grain is 1.1 degrees and at most 7.0
# degrees, well below any halfwidth considered here, so little is lost. In deformed material
# the spread inside one grain reaches tens of degrees and carries much of the texture. There a
# grain-mean ODF is not a smoothed version of the pixel ODF but a different quantity, and a
# map with few grains rests the whole estimate on very few numbers.
#
# In practice, select the halfwidth from the map with its grains, `calcKernel(ebsd)`, and
# estimate the density from the pixels with that kernel. The pixels carry the area and the
# intragranular spread that grain means lose.
#
# Whatever the choice, state it. An area fraction measured in a section is not
# automatically a bulk volume fraction; that step needs sampling and stereological
# assumptions of its own.
#
# Finally, do not estimate a density from a densified or interpolated copy of a map.
# Repeated cells are not new measurements and would take extra statistical weight.
# [Regridding and Interpolation](EBSDInter.html) explains that distinction.

# ## The definition
#
# Let $\psi : \mathrm{SO}(3) \to \mathbf{R}$ be a radially symmetric, unimodal kernel.
# Let the orientations $o_1,o_2,\ldots,o_M$ carry non-negative weights
# $w_1,w_2,\ldots,w_M$. The weighted kernel density estimator is
#
# $$f(o) = \frac{1}{\sum_{j=1}^{M} w_j} \sum_{i=1}^{M} w_i \psi(o o_i^{-1}).$$
#
# Each observation contributes one copy of $\psi$ centred on itself, and its weight sets
# how much mass that copy carries. The halfwidth of $\psi$ is the only smoothing
# parameter.
#
# The formula suppresses symmetry notation for readability. MTEX accounts for the
# symmetry-equivalent representatives carried by each orientation. Different phases
# generally carry different crystal symmetries, which is why an EBSD-derived ODF is
# estimated from one selected phase at a time.
# [Kernel Functions on SO(3)](SO3Kernels.html) compares the available kernel families,
# and [Density Estimation](DensityEstimation.html) develops the same estimator for real
# numbers and for directions.

# ## References
#
# * R. Hielscher, [Kernel density estimation on the rotation group and its application to crystallographic texture analysis](https://doi.org/10.1016/j.jmva.2013.03.014),
#   _Journal of Multivariate Analysis_ 119 (2013), 119--143, gives the estimator used by
#   `calcDensity`, Kullback--Leibler cross-validation, and the fast algorithms behind both.
#   The `'UCV'` and `'conservative'` rules of `calcKernel` are described in
#   [Optimal Kernel Selection](OptimalKernel.html).
# * H.-J. Bunge, [Texture Analysis in Materials Science: Mathematical Methods](https://doi.org/10.1016/C2013-0-11769-2),
#   Butterworths, English ed., 1982, develops orientation distributions, their symmetry,
#   and the mrd normalization used throughout this page.
# * J. Galán López and L. A. I. Kestens,
#   [A multivariate grain size and orientation distribution function: derivation from electron backscatter diffraction data and applications](https://doi.org/10.1107/S1600576720014909),
#   _Journal of Applied Crystallography_ 54 (2021), 148--162, treats grain frequency,
#   grain size, and orientation as linked distributions rather than interchangeable
#   weights.

# ## Next
#
# [Optimal Kernel Selection](OptimalKernel.html) examines the selection methods behind
# `calcKernel` where the true density is known. [ODF Analysis](ODFAnalysis.html) explains
# what else an ODF can be asked, and [ODF Plots](ODFPlot.html) and
# [ODF Characteristics](ODFCharacteristics.html) visualize and quantify the estimate.

# ## Technical Details
#
# `calcKernel` splits the grains of a map into parts at random. The split decides between
# neighbouring candidates of the halfwidth: other seeds, passed as `rng`, select 6.8 or 7.1
# degrees, and `'conservative'` returns 28 degrees for some of them. MATLAB's page selects 7.1
# degrees, with which the density averages 2.0 mrd at the grain mean orientations. The peak
# of the 20 degree estimate is 1.48 mrd in MATLAB, against 1.45 mrd here.
