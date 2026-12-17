"""Plotting helpers shared by the figures: null thresholds of the sequenceness curves, and the outlines and dots
of the training time x lag matrices (Fig. 6)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from scipy import ndimage

from .stats import null_thresh


# line style of each null threshold
NULL_STYLES = {'perm': dict(color='grey', linestyle='-.', label='Permutations'),
               'dummy': dict(color='#E1AF00', linestyle='--', label='Dummy classifiers'),
               'shift': dict(color='#3B9AB2', linestyle=':', label='Circular shift')}


def plot_null_lines(ax, nulls, lw=1.5, color=None):
    """Draw +/- the 95th percentile of each null of nulls ({'dummy': (fwd, bkw) or None, ...}).

    Args:
        color: overrides the color of NULL_STYLES, keeping its line style.

    Returns:
        {name: threshold} of the nulls drawn.
    """
    threshs = dict()
    for name, null in nulls.items():
        if null is None:
            continue
        threshs[name] = null_thresh(*null)
        style = {k: v for k, v in NULL_STYLES[name].items() if k != 'label'}
        if color is not None:
            style['color'] = color
        ax.axhline(threshs[name], linewidth=lw, **style)
        ax.axhline(-threshs[name], linewidth=lw, **style)
    return threshs


def null_handles(names=('perm', 'dummy', 'shift'), lw=1.5, color=None):
    """Build the legend handles of the null thresholds, color overriding the color of NULL_STYLES."""
    return [plt.Line2D([], [], linewidth=lw, **{**NULL_STYLES[name], **({'color': color} if color else {})})
            for name in names]


def contour_mask(ax, mask, x_edges, y_edges, inset=0, halo=True, **kwargs):
    ''' Outline the union of True cells of mask (n_y, n_x) along the cell edges, so adjacent cells are contoured as a single
    cluster: a segment is drawn wherever a significant cell borders a non-significant one (or the matrix edge).
    inset: fraction of a cell by which the outline is pulled inside the cluster, so two tests marking the same cells give
    two nested outlines instead of one hiding the other. halo: a white line under the outline, to read on dark cells.'''
    mask = mask.astype(bool)
    if inset > 0:
        # erode an upsampled copy of the mask by inset cells, square corners kept by the square structuring element
        k = 20
        mask = ndimage.binary_erosion(np.kron(mask, np.ones((k, k), bool)), np.ones((3, 3), bool),
                                      iterations=int(round(inset * k)))
        x_edges = np.interp(np.arange(len(x_edges[:-1]) * k + 1) / k, np.arange(len(x_edges)), x_edges)
        y_edges = np.interp(np.arange(len(y_edges[:-1]) * k + 1) / k, np.arange(len(y_edges)), y_edges)
    padded = np.pad(mask, 1, constant_values=False)
    segments = []
    # vertical edges, between columns j - 1 and j
    for i, j in zip(*np.where(padded[1:-1, 1:] != padded[1:-1, :-1])):
        segments.append([(x_edges[j], y_edges[i]), (x_edges[j], y_edges[i + 1])])
    # horizontal edges, between rows i - 1 and i
    for i, j in zip(*np.where(padded[1:, 1:-1] != padded[:-1, 1:-1])):
        segments.append([(x_edges[j], y_edges[i]), (x_edges[j + 1], y_edges[i])])
    if segments:
        if halo:
            ax.add_collection(LineCollection(segments, capstyle='projecting', colors='white',
                                             linewidths=kwargs.get('linewidths', 1) + 1.5,
                                             zorder=kwargs.get('zorder', 2) - 0.5))
        ax.add_collection(LineCollection(segments, capstyle='projecting', **kwargs))


def dot_mask(ax, mask, x_edges, y_edges, **kwargs):
    ''' A dot at the centre of every True cell of mask (n_y, n_x). '''
    iy, ix = np.where(mask)
    ax.scatter((x_edges[ix] + x_edges[ix + 1]) / 2, (y_edges[iy] + y_edges[iy + 1]) / 2, **kwargs)
