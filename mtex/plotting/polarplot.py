# polar plots (MATLAB @vector3d/histogram, @S1Fun/plot, @S2Fun/plotSection and quiverSection, @shape2d/plot,
# plottingConvention/setView)
#
#   histogram(v, numBin, weights=)       a rose diagram of directions in the plane, axes doubled
#   plot(sF1)                            a function on the circle as a polar line
#   plotSection(sF2, sec)                a function on the sphere along the great circle normal to sec,
#                                        seen down sec; polarplot=True as a polar line
#   quiverSection(sF2, vF, sec)          the vectors of a field at the ring of plotSection
#   plot(shape)                          a characteristic shape as its outline in polar coordinates
#   setView(pC, ax)                      the polar axes turned as the plotting convention says
#
# Every one of these is a curve over the angle in the plane of the map, drawn in a polar
# axes whose zero and sense of rotation follow the plotting convention, as MATLAB's
# setView does; a section is the curve in space seen down its normal, in a plain axes.
# matplotlib is imported inside the functions.
from __future__ import annotations
from typing import TYPE_CHECKING

import numpy as np

from ..geometry.arguments import asFunction
from ..geometry.kernels import columnMax, columnMin
from ..geometry.funcs import angle
from ..geometry.plottingconvention import plottingConvention
from ..geometry.session import getMTEXpref
from ..geometry.units import degree
from ..geometry.vector3d import vector3d, asVector3d
from .keywords import refuseVariants
from .mtexfigure import gcm, mtexFigure

if TYPE_CHECKING:
  from typing import Unpack

  from .keywords import PlotKeywords


def polarAxes(parent=None):
  """the polar axes a polar plot draws into

    ax = polarAxes()                                 # the next polar axes
    ax = polarAxes(ax)                               # the axes given

  In this order: the parent given, a polar axes the user made with plt.subplot, the last
  axes of a held figure when it is polar, the axes nextAxis prepared turned polar, or a new
  axes in a new figure. MATLAB's polar plots take their axes with the keyword parent, which
  is what the polar plots of the port pass here.

  Input
    parent - a matplotlib axes to draw into
  Output
    ax - the matplotlib polar axes
  See also
    setView, histogram, nextAxis"""
  if parent is not None:
    return parent
  fig = gcm()
  # a polar axes the user made with plt.subplot takes the plot, as MATLAB's subplot does
  import matplotlib.pyplot as plt
  if plt.get_fignums() and plt.gcf().axes:
    cur = plt.gca()
    if cur.name == "polar" and (fig is None or plt.gcf() is not fig.fig or cur not in fig.children):
      return cur
  if fig is not None and fig.hold and fig.children and fig.children[-1].name == "polar":
    return fig.children[-1]
  if fig is not None and fig.pending is not None:
    ax = fig.takeAxis()
    spec = ax.get_subplotspec()
    ax.remove()
    fig.children.remove(ax)
    ax = fig.fig.add_subplot(spec, projection="polar")
    fig.children.append(ax)
    return ax
  if fig is None or fig.children or fig.hold:
    fig = mtexFigure(1, figSize=(4.5, 4.5))
  ax = fig.fig.add_subplot(fig.nrows, fig.ncols, len(fig.children) + 1, projection="polar")
  fig.children.append(ax)
  return ax


# the zero of the angle where the convention's east lies and its sense from east to north
def setView(pC=None, ax=None):
  """a polar axes turned as the plotting convention says, a 3D axes looking down its out of
  screen direction; MATLAB's plottingConvention/setView

    pC.setView()                                     # the current axes as pC says
    setView('y↓→x', ax=ax)                           # the axes given, a convention by its name
    plottingConvention.default.setView(ax=ax)        # the default convention

  A polar axes takes its zero where the convention's east lies and runs from east to north;
  a 3D axes is turned so that the convention's out of screen direction points at the viewer.
  Any other axes is left as it is.

  Input
    pC - plottingConvention, or the name of one, as 'x↑→y'; the default convention when None
  Keywords
    ax - the matplotlib axes; the axes of the current figure drawn into last by default
  See also
    plottingConvention, polarAxes, setCamera"""
  if pC is None:
    pC = plottingConvention.default
  elif not isinstance(pC, plottingConvention):
    pC = plottingConvention(pC)
  if ax is None:
    fig = gcm()
    ax = None if fig is None else fig._axesDrawnInto()
  if ax is not None and ax.name == "3d":
    from .spaceplot import _camera
    _camera(ax, pC)
    return
  if ax is None or ax.name != "polar":
    return
  e = pC.east.data.reshape(3)
  n = pC.north.data.reshape(3)
  k = int(np.argmax(np.abs(e[:2])))
  ax.set_theta_zero_location({(0, 1): "E", (0, -1): "W", (1, 1): "N", (1, -1): "S"}[(k, int(np.sign(e[k])))])
  ax.set_theta_direction(1 if np.cross(e, n)[2] > 0 else -1)
  ax.grid(True)


# ------------------------------------------------------------------ rose diagrams

def histogram(v, numBin=None, weights=None, antipodal=None, **kw: Unpack[PlotKeywords]):
  """histogram(v), histogram(v, numBin, weights=w): the rose diagram of the azimuths of
  directions; an axis counts at its azimuth and opposite"""
  v = asVector3d(v)
  rho = np.asarray(v.rho, dtype=float).reshape(-1)
  w = None if weights is None else np.asarray(weights, dtype=float).reshape(-1)
  if antipodal or (antipodal is None and v.antipodal):
    rho = np.concatenate([np.mod(rho, np.pi), np.mod(rho, np.pi) + np.pi])
    w = None if w is None else np.concatenate([w, w])
  numBin = 36 if numBin is None else int(numBin)
  edges = np.linspace(0, 2 * np.pi, numBin + 1)
  if w is not None:
    w = np.where(np.isfinite(w), w, 0.0)
  counts, _ = np.histogram(np.mod(rho, 2 * np.pi), bins=edges, weights=w)
  if w is not None and np.sum(w) > 0:
    counts = counts / np.sum(w)
  ax = polarAxes(kw.pop("parent", None))
  h = ax.bar(0.5 * (edges[:-1] + edges[1:]), counts, width=np.diff(edges), bottom=0, align="center",
             color=kw.pop("color", (0.0, 0.447, 0.741)), edgecolor=kw.pop("edgeColor", "k"), linewidth=0.5, alpha=kw.pop("alpha", 0.8), **kw)
  ax.set_yticklabels([])
  setView(kw.get("how2plot", v.how2plot), ax)
  return h


# ------------------------------------------------------------------ functions on the circle

def plotS1(sF, *args, lineWidth=1.0, displayName=None, color=None, polar=True, how2plot=None, **kw: Unpack[PlotKeywords]):
  """plot of a function on the circle, its values as the radius of a polar line; MATLAB's
  S1Fun/plot

    h = plot(sF1)                                  # a polar line over the angle
    h = plot(sF1, '--', color='r')                 # a line style and a colour
    h = plot(sF1, polar=False)                     # the values over the angle in [0, 2 pi]
    h = plot(sF1, lineWidth=2, displayName='f')    # a wider line named in the legend

  The function is evaluated at 361 angles from 0 to 2 pi; a complex function shows its real
  part. A positional string is matplotlib's format, MATLAB's line style. An axes the user made
  with plt.subplot takes the line, as MATLAB's subplot does, and a held figure the next line;
  further keywords go to matplotlib's plot.

  Input
    sF1 - S1FunHarmonic, a function on the circle
  Output
    h - matplotlib Line2D, the line drawn
  Keywords
    lineWidth - the width of the line in points
    displayName - the name of the line in a legend
    color - the colour of the line, a name or an RGB triple
    polar - draw in polar coordinates, the radius the value; False draws the values over the
        angle in Cartesian axes, MATLAB's 'notPolar'
    how2plot - the plotting convention that places the angle 0 and the sense of rotation
  See also
    S1FunHarmonic, plotSection, S1FunHarmonics"""
  import matplotlib.pyplot as plt
  refuseVariants(kw)
  fmt = [a for a in args if isinstance(a, str)]
  omega = np.linspace(0, 2 * np.pi, 361)
  d = np.real(np.asarray(sF.eval(omega), dtype=complex)).reshape(-1)
  fig = gcm()
  # an axes the user made with plt.subplot takes the line, as MATLAB's subplot does
  user = None
  if plt.get_fignums() and (fig is None or plt.gcf() is not fig.fig or (plt.gcf().axes and plt.gca() not in fig.children)):
    user = plt.gca() if plt.gcf().axes else None
  parent = kw.pop("parent", None) or user
  if not polar:
    ax = parent or (fig.children[-1] if fig is not None and fig.hold and fig.children else mtexFigure(1).nextAxis())
    h = ax.plot(omega, d, *fmt, linewidth=lineWidth, label=displayName, color=color, **kw)
    ax.set_xlim(0, 2 * np.pi)
    return h[0]
  ax = polarAxes(parent if parent is not None and parent.name == "polar" else None)
  h = ax.plot(omega, d, *fmt, linewidth=lineWidth, label=displayName, color=color, **kw)
  ax.set_rmin(0)
  setView(how2plot, ax)
  return h[0]


# ------------------------------------------------------------------ sections of the sphere

# the great circle normal to sec, or the small circle at the angle eta from it, as the
# polar angle omega counted from an orthogonal of sec
def _sectionCircle(sec, eta=np.pi / 2, omega=None):
  s = asVector3d(sec).data.reshape(3)
  s = s / np.linalg.norm(s)
  u = vector3d(s).orth().data.reshape(3)
  w = np.cross(s, u)
  omega = np.linspace(0, 2 * np.pi, 361) if omega is None else np.asarray(omega, dtype=float)
  ring = np.cos(eta) * s + np.sin(eta) * (np.cos(omega)[:, None] * u + np.sin(omega)[:, None] * w)
  return omega, ring


def plotSectionS2(sF, sec, eta=np.pi / 2, omega=None, lineWidth=1.0, displayName=None, color=None, how2plot=None, polarplot=False,
                  **kw: Unpack[PlotKeywords]):
  """plotSection(sF, sec): a function on the sphere along the circle normal to sec, the ring
  pushed out to the values and seen down sec; polarplot=True as a polar line over the angle"""
  omega, ring = _sectionCircle(sec, eta, omega)
  fr = getattr(sF, "frame", None)
  d = np.real(np.asarray(sF.eval(vector3d(ring, frame=fr, isNormalized=True)), dtype=complex)).reshape(-1)
  refuseVariants(kw)
  if polarplot:
    pC = _functionConvention(sF, how2plot)
    ax = polarAxes(kw.pop("parent", None))
    x, y = omega, d
  else:
    ax = _sectionAxes(kw.pop("parent", None))
    east, north = _sectionView(sF, sec, how2plot)
    P = d[:, None] * ring
    x, y = P @ east, P @ north
  # MATLAB's color 'interp': the line coloured by its values, a mappable for the colour bar
  if isinstance(color, str) and color == "interp":
    from types import SimpleNamespace

    from matplotlib.collections import LineCollection

    from .colormaps import mtexColormap
    pts = np.stack([x, y], axis=-1)
    h = LineCollection(np.stack([pts[:-1], pts[1:]], axis=1), linewidths=lineWidth, cmap=mtexColormap(kw.pop("colormap", None)),
                       label=displayName, capstyle="round", **kw)
    h.set_array((d[:-1] + d[1:]) / 2)
    ax.add_collection(h)
    ax._mtexLinePlot = SimpleNamespace(mappable=h)
    # the rings drawn into one axes share its colour range and map, as MATLAB's surfaces do:
    # a change to the one the figure knows reaches the others
    rings = ax.__dict__.setdefault("_mtexRings", [])
    rings.append(h)
    lo, hi = min(np.nanmin(c.get_array()) for c in rings), max(np.nanmax(c.get_array()) for c in rings)
    for c in rings:
      c.set_clim(lo, hi)
    h.callbacks.connect("changed", lambda m: _followRing(ax, m))
    ax.autoscale_view()
  else:
    h = ax.plot(x, y, linewidth=lineWidth, label=displayName, color=color, **kw)[0]
  if polarplot:
    ax.set_rmin(0)
    setView(pC, ax)
  return h


def _followRing(ax, m):
  if getattr(ax, "_mtexSyncing", False):
    return
  ax._mtexSyncing = True
  try:
    for c in ax._mtexRings:
      if c is not m:
        c.set_cmap(m.get_cmap())
        c.set_clim(*m.get_clim())
  finally:
    ax._mtexSyncing = False


def quiverSectionS2(sF, vF, sec, eta=np.pi / 2, color=None, lineWidth=0.5, autoScaleFactor=0.9, normalized=False,
                    displayName=None, how2plot=None, **kw: Unpack[PlotKeywords]):
  """quiverSection(sF, vF, sec): the vectors of vF along the circle normal to sec, drawn at
  the ring of plotSection(sF, sec) and seen down sec; axes as segments without heads"""
  kw.pop("doNotDraw", None)
  _, ring = _sectionCircle(sec, eta, np.linspace(0, 2 * np.pi, 36))
  fr = getattr(sF, "frame", None)
  S2 = vector3d(ring, frame=fr, isNormalized=True)
  v = asFunction(vF)(S2)
  antipodal = bool(getattr(v, "antipodal", False))
  V = np.asarray(v.data if isinstance(v, vector3d) else v, dtype=float).reshape(-1, 3)
  if normalized:
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
  d = np.real(np.asarray(sF.eval(S2), dtype=complex)).reshape(-1)
  P = d[:, None] * ring
  # MATLAB's quiver3 scale: the longest arrow autoScaleFactor times the mean spacing
  n = np.sqrt(len(P))
  spacing = np.sqrt(np.sum(((columnMax(P) - columnMin(P)) / n) ** 2))
  longest = np.max(np.linalg.norm(V, axis=1)) / spacing if spacing > 0 else 0
  V = V * (autoScaleFactor / longest if longest > 0 else autoScaleFactor)
  refuseVariants(kw)
  e, nth = _sectionView(sF, sec, how2plot)
  ax = _sectionAxes(kw.pop("parent", None))
  x, y, u, w = P @ e, P @ nth, V @ e, V @ nth
  opt = dict(angles="xy", scale_units="xy", scale=1, color=color, width=lineWidth * 0.004, zorder=3, **kw)
  hs = []
  if antipodal:
    headless = dict(headwidth=0, headlength=0, headaxislength=0)
    hs.append(ax.quiver(x, y, -u, -w, label="_nolegend_", **opt, **headless))
    hs.append(ax.quiver(x, y, u, w, label=displayName, **opt, **headless))
  else:
    # short heads, MATLAB's MaxHeadSize of a fifth of the arrow
    hs.append(ax.quiver(x, y, u, w, label=displayName, headwidth=2.5, headlength=3, headaxislength=2.7, **opt))
  ax.autoscale_view()
  return hs


# the plotting convention a function on the sphere is drawn by: the one given, else its own,
# else the default, as a convention of its own
def _functionConvention(sF, how2plot=None):
  pC = getattr(sF, "how2plot", None) if how2plot is None else how2plot
  return plottingConvention(plottingConvention.default if pC is None else pC)


# the screen directions east and north of a section seen down its normal, as MATLAB turns
# the convention of the function
def _sectionView(sF, sec, how2plot=None):
  pC = _functionConvention(sF, how2plot)
  s = vector3d(asVector3d(sec).data.reshape(3))
  if angle(pC.outOfScreen, s, antipodal=True) > degree:
    pC.outOfScreen = s
  return pC.east.normalize().data.reshape(3), pC.north.normalize().data.reshape(3)


# a plain axes, equal in its units and without axis lines, for a curve seen in space
def _sectionAxes(parent=None):
  if parent is not None:
    return parent
  fig = gcm()
  if fig is not None and fig.hold and fig.children and getattr(fig.children[-1], "_mtexSection", False):
    return fig.children[-1]
  if fig is None or (fig.children and fig.pending is None) or fig.hold:
    fig = mtexFigure(1, figSize=(4.5, 4.5))
  ax = fig.takeAxis()
  ax._mtexSection = True
  ax.set_aspect("equal", adjustable="datalim")
  ax.set_axis_off()
  return ax


# ------------------------------------------------------------------ shapes

def plotShape(shape, lineWidth=1.0, displayName=None, color=None, normalize=False, plain=False, how2plot=None, **kw: Unpack[PlotKeywords]):
  """plot of a two dimensional shape, its outline in polar coordinates about its centre;
  MATLAB's shape2d/plot

    h = plot(shape)                                # the outline about its centre
    h = plot(shape, normalize=True, plain=True)    # scaled to area 1, without grid and labels

  The outline is shifted to the mean of its vertices and drawn as a closed polar line, the
  angle measured in the plane of the map as its frame's plotting convention shows it.
  Further keywords go to matplotlib's plot.

  Input
    shape - shape2d, a closed outline, as characteristicShape returns
  Output
    h - matplotlib Line2D, the outline drawn
  Keywords
    lineWidth - the width of the line in points
    displayName - the name of the line in a legend
    color - the colour of the line, a name or an RGB triple
    normalize - scale the shape to area 1, for comparing the form of shapes of different size
    plain - leave out the polar grid and the radial labels
    how2plot - the plotting convention; by default that of the shape's frame
  See also
    characteristicShape, shape2d, ProjectionBasedParameters"""
  V = np.asarray(shape.V, dtype=float).reshape(-1, 2)
  V = V - V.mean(axis=0)
  if normalize:
    V = V / np.sqrt(abs(float(np.asarray(shape.area).reshape(-1)[0])))
  V = np.concatenate([V, V[:1]])
  theta = np.arctan2(V[:, 1], V[:, 0])
  rho = np.linalg.norm(V, axis=1)
  ax = polarAxes(kw.pop("parent", None))
  h = ax.plot(theta, rho, linewidth=lineWidth, label=displayName, color=color, **kw)
  ax.set_rmin(0)
  pC = getattr(shape.frame, "how2plot", None) if how2plot is None else how2plot
  setView(pC, ax)
  # setView draws the grid, which a plain outline goes without
  if plain:
    ax.grid(False)
    ax.set_yticks([])
  return h[0]


__all__ = ["setView", "polarAxes"]
