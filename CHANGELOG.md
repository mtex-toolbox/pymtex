# MTEX for Python release notes

## 7.3.0 (29 December 2026)

The version number now follows MTEX for MATLAB. The first two numbers name the MATLAB release
whose functions the package follows, the third counts the Python releases. 7.3.0 is the
release after 1.0.0. The surface meshes of DREAM.3D are in MATLAB only.

### Parent grains from the agreement of neighbours

`calcParentFromNeighborEnergy` transforms all child grains in one step. Every child grain
takes the parent orientation on which it agrees with most of its neighbours, and the parent
orientation may turn slowly within a parent grain. With `twin` the annealing twins of the
parent are kept apart, and `calcTwinPixels` then lets every pixel choose between host and
twin, so that a twin boundary can run straight through child grains:

```python
job = parentGrainReconstructor(ebsd, grains)
job.p2c = orientation.KurdjumovSachs(job.csParent, job.csChild)
job.calcParent2Child()

job.calcParentFromNeighborEnergy(twin=CSL(3, job.csParent))
job.calcTwinPixels(alpha=12)
job.mergeSimilar(threshold=2.5 * degree, minPixel=25, alpha=12)
parentEBSD = job.calcParentEBSD()
```

`alpha` is the one `calcGrains` was called with. On the 340 000 pixels of
`mtexdata('martensite')` the reconstruction takes well under a minute on a desktop computer.

### Parent grains with one host orientation

`calcParentFromRegionEnergy` divides the child grains into regions that share one host
orientation, weighing how well every child grain fits its host against the length of the
boundaries between the regions. It suits parent grains of uniform orientation
and takes much longer than the neighbour energy.
`calcEnergyReliability` gives every child grain the probability that its parent orientation is
right up to a twin, and `calcParentGrainsPixel` returns the parent grains with their host and
twin domains. Both energies are introduced in R. Hielscher, Parent grain reconstruction by
energy minimisation, arXiv (2026).

`mergeSimilar(minPixel=25)` removes the noise between the parent grains and lets the
neighbouring grains grow over it, so a parent grain cut by a scratch becomes one grain.

### Grains in deformed material

The criterion `gbcVariational` finds the grains that minimise the length of the boundaries
against the orientation jumps they leave inside the grains. It keeps a grain bent by an
orientation gradient in one piece and draws a boundary smeared over two or three pixels once:

```python
grains = calcGrains(ebsd, variational=1.5 * degree, minPixel=10)
```

[Grain Reconstruction in Deformed Microstructures](https://mtex-toolbox.github.io/GrainReconstructionDeformed_py.html)
compares it with the threshold angle and with fast multiscale clustering.

### Pores, pockets, cracks and voids

`calcGrains` tells the notIndexed regions apart that `alpha` leaves open: a pore lies inside
one grain, a pocket between several grains, a crack is long and narrow with grains on both
sides, and a void touches the edge of the map. Each kind is closed with a radius of its own,
`alphaPore`, `alphaPocket` and `alphaCrack`. By default a pore becomes part of its grain, a
crack stays open and a pocket closes with `alpha`. To bridge the cracks up to 30 pixels wide:

```python
grains = calcGrains(ebsd, alphaCrack=15)
```

`classifyNotIndexed` returns the kind of every pixel and a table of the regions, and
`calcGrains(ebsd, kinds=kinds)` takes the classification back, edited or not.
`classifyNotIndexed(ebsd, minPixel=5)` removes the grains below five pixels first, as
`calcGrains` does.
`delaunay=True` closes the gaps by the alpha complex of the indexed pixels.
[Cracks and Pores](https://mtex-toolbox.github.io/GrainReconstructionCracks_py.html) shows the
kinds on `mtexdata('peridotite')`.

### Grain boundaries

- a boundary through a closed notIndexed region is drawn as the shortest line the region
  allows, `straighten=False` draws it along the bisectors between the measured pixels
- four pixels that meet in a point form two triple points a quarter of a pixel apart, and the
  diagonal pair that merges two grains is joined; `removeQuadruplePoints=False` keeps the point
- `closeInnerBoundary=True` continues every boundary that stops inside a grain to the next
  boundary, for the subgrain walls of deformed material
- `smoothBoundary(grains)` removes the pixel staircase with its default settings, keeps every
  measured pixel on its side of the boundary and gives every grain its measured area back
- `refineBoundary` keeps the shape and the length of the boundary

### Filling and denoising

`fill` and `smooth` treat a pixel missing from the map like a notIndexed one, and
`fill(ebsd, mask=mask)` restricts the filling to a mask. `smooth(ebsd, fixed=mask)` keeps the
orientations of the pixels in the mask.

### Functions from scattered values

`S2FunMLS` and `SO3FunMLS` are functions given by values at scattered directions or
orientations. At every point a polynomial is fitted to the values at the nodes near it, so no
global system is solved and noisy values are smoothed:

```python
sF = S2FunMLS(v, values)
SO3F = SO3FunMLS(ori, values, degree=3, oF=5)
values, fits = SO3F.eval(ori2, withInfo=True)   # and how good the local fits are
```

Crystal and specimen symmetry and axes are respected, and where the nodes surround a point
badly the fit is damped so that it does not amplify noise. `v.interp(values, 'MLS')` reaches
the function on the sphere by name.

### Import and the import wizard

- Oxford `.h5oina` phases stored without a valid space group take their stored Laue class
- Oxford `.h5oina` files with ten or more phases give every pixel its own phase; the phases from
  the second on were interchanged
- the acquisition surface stated in an Oxford `.h5oina` file no longer turns the orientations,
  since the Euler angles of the file refer to that surface; `ebsd.meta['surface']` holds it in degree
- an Oxford `.ctf` file whose acquisition surface is turned about its normal, `AcqE1` other than
  zero, gives a warning: the turn is not undone, so verify the alignment of such a map
- EDAX HDF5 maps on a hexagonal grid load as hexagonal maps
- EMSphInx phases without a name are named after their master pattern file, and DREAM.3D
  phases take their names and lattice constants from the file
- the wizard has a light and a dark scheme, lists every phase of the file, and its pole figure
  directions can be edited

### Function reference

Every public function and class has a help text with its calling forms, inputs, outputs and
keywords, and a page in the
[function reference](https://mtex-toolbox.github.io/FunctionReference_py.html).

### Spyder

`openDoc('EBSDTutorial')`, called from the console of Spyder, opens the page in Spyder's editor
and in VS Code otherwise. The page
[Installation](https://mtex-toolbox.github.io/Installation_py.html) describes both editors, from
the download to the first script.

### Licence

MTEX is now licensed under the GNU General Public License, version 3 or any later version.
Version 1.0.0 keeps version 2 of the license.

### Changes that may affect existing scripts

- `calcGrains` fills the pores inside a grain and removes quadruple points by default, which
  changes grain numbers and sizes on most maps. `alphaPore=0` keeps the pores as notIndexed
  grains, `removeQuadruplePoints=False` keeps the quadruple points. With the default settings
  `calcGrains` takes up to twice as long as in 1.0.0
- the second argument of `smoothBoundary` is the number of smoothing steps, by default 20
  instead of 1. The keywords `moveTriplePoints` and `refine` no longer exist
- `smooth` fills the notIndexed pixels by default, `fill=False` leaves them. The keyword
  `extrapolate` of `fill` and `smooth` no longer exists
- `calcParent2Child` fits the orientation relationship to the best half of the child to child
  misorientations, `quantile=0.9` restores the former objective
- `merge` removes the boundary between the merged grains instead of turning it into inner
  boundary, so `reduceBoundary` and `smoothBoundary` give the merged grains smooth outlines
- `quaternion.dot` has a sign. `rotation.dot` and `orientation.dot` are unchanged
- `grains[x, y]` gives the grain at a position and replaces `grains(x, y)`,
  `specimenFrame.rolling.withSymmetry('mmm')` replaces `specimenFrame.rolling('mmm')`, and
  `tP['Iron', 'Iron', 'Iron']` replaces the same call with round brackets. Grains, crystal and
  specimen frames and triple points are no longer callable, so variable explorers such as
  Spyder's list them
- functions, kernels and spatial transforms are evaluated by `eval` as in MATLAB: `odf.eval(ori)`,
  `psi.eval(t)` and `T.eval(pos)` or `T * pos`. The short forms `odf(ori)`, `psi(t)` and `T(pos)`
  no longer exist, for the same reason

### Corrections

- setting a colour key's `inversePoleFigureDirection` changes its `ipfDirection`, so the
  colours follow the chosen specimen direction
- `volume` and `fibreVolume` count every orientation once, also where the symmetric copies of
  the ball or the fibre overlap
- `findByLocation` searches by a tree instead of scanning the map for every position
- `ori.find(w, k)` returns the `k` nearest of a few orientations with symmetry 1 or 2 also
  where they are more than about 125 degrees away, and all orientations where `k` is larger
  than their number. Under a crystal symmetry it takes a tenth of the time, for example 0.2
  instead of 2.3 seconds for the 5 nearest of 10000 cubic orientations to 10000 others
- `calcQuadratureWeights` of scattered directions that cover less than a hemisphere: some weights
  were negative, so that `v.interp(values, 'harmonic')` returned NaN and the mean of an `S2FunTri`
  was slightly off. Grids of rings around the pole are not affected
- `calcGND` works through the map in blocks and takes much less memory: 0.18 instead of 1.26 GB for
  250000 pixels and the 52 systems of bcc. The values are unchanged
- `calcGrains` on a slightly distorted map: a map given without its notIndexed pixels no longer
  stops with "the boundary of grain N does not close", and two pixels that touch only at a corner
  are joined as in MATLAB.

## 1.0.0 (13 October 2026)

### MTEX comes to Python

MTEX 1.0 brings crystallographic texture analysis to Python scripts and Jupyter
notebooks, with the familiar objects and function names of MTEX for MATLAB. It runs
without a MATLAB installation. Where a MATLAB name was a misnomer or a workaround, Python
uses a clearer one, such as `plotPF` for `plotPDF` and `thinning=False` for `'nothinning'`;
[MTEX in MATLAB and in Python](https://mtex-toolbox.github.io/MATLABtoPython_py.html)
lists them.

This first stable release has been cross-checked against the MATLAB toolbox and the
Julia port. The comparisons also uncovered bugs in MATLAB, improving the toolbox
alongside the Python implementation, and they caught defects of the port itself before
the release, such as a 30 degree turn of hexagonal maps converted between `.ctf` and
`.ang`.

### Faster grain reconstruction

Grain reconstruction runs substantially faster in our benchmarks against MATLAB,
reducing the wait when working with large EBSD maps and trying different reconstruction
parameters. The accelerated routines are included when installing with `mtex[all]`.

### A familiar working environment

VS Code with the Python and Jupyter extensions provides an editor, an interactive
command window, a variable explorer and plots. Create a Python environment (3.12 or
later) in VS Code, then install MTEX and the notebook kernel in its terminal:

```sh
pip install "mtex[all]" ipykernel
```

Run script sections marked with `# %%` using Shift+Enter, much like sections in MATLAB.
See [Working as in MATLAB: VS Code](README.md#working-as-in-matlab-vs-code) for the desktop
equivalents, or [Installing MTEX for Python](https://mtex-toolbox.github.io/Installation_py.html)
for setup on Windows, macOS and Linux.

### Your MTEX workflow in Python

Loading data, reconstructing grains and plotting results follow the familiar MTEX
workflow. Import the commands once at the start of a script or notebook:

```python
from mtex import *

ebsd = mtexdata('forsterite')
grains = calcGrains(ebsd, angle=15 * degree, minPixel=5)
plot(grains)
```

The new syntax writes `grainId` directly into `ebsd`. Phase selections use brackets,
such as `ebsd['Forsterite']`, and options are written as keywords, such as `antipodal=True`.

See [MTEX in MATLAB and in Python](https://mtex-toolbox.github.io/MATLABtoPython_py.html)
for translating an existing analysis, including indexing and default settings.

To import your own measurements, `importWizard()` opens a window where you can inspect
the phases, reference frame and map. It generates the Python import script so that you
can repeat the import in your analysis.

### Tutorials that become your own scripts

The documentation is included in the package. `openDoc` takes the place of opening an
MTEX example in the MATLAB editor, with a choice of Python script or Jupyter notebook:

```python
openDoc('EBSDTutorial')
openDoc('EBSDTutorial', notebook=True)
```

Run the tutorial section by section and adapt it to your measurements. In a notebook,
the explanations, commands and resulting figures stay together in one document.
Tutorial text is available offline; `mtexdata` downloads the sample data on first use.

MTEX is free software under the GNU General Public License, version 2.
