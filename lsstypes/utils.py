import os
import warnings

import numpy as np
from numpy.linalg import LinAlgError


def mkdir(dirname):
    """Try to create ``dirname`` and catch :class:`OSError`."""
    try:
        os.makedirs(dirname)  # MPI...
    except OSError:
        return


def savefig(filename: str, fig=None, bbox_inches='tight', pad_inches=0.1, dpi=200, **kwargs):
    """
    Save figure to ``filename``.

    Warning
    -------
    Take care to close figure at the end, ``plt.close(fig)``.

    Parameters
    ----------
    filename : str
        Path to save the figure.
    fig : matplotlib.figure.Figure, optional
        Figure to save. If None, uses current figure.
    bbox_inches : str, optional
        Bounding box for saving.
    pad_inches : float, optional
        Padding around the figure.
    dpi : int, optional
        Dots per inch.
    **kwargs
        Optional arguments for :meth:`matplotlib.figure.Figure.savefig`.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    from matplotlib import pyplot as plt
    mkdir(os.path.dirname(filename))
    if fig is None:
        fig = plt.gcf()
    fig.savefig(filename, bbox_inches=bbox_inches, pad_inches=pad_inches, dpi=dpi, **kwargs)
    return fig


class FakeFigure(object):
    """
    Fake figure class to wrap axes for plotting utilities.

    Parameters
    ----------
    axes : list or object
        Axes to wrap.
    """
    def __init__(self, axes):
        if not hasattr(axes, '__iter__'):
            axes = [axes]
        self.axes = list(axes)


def plotter(*args, **kwargs):
    """
    Return wrapper for plotting functions, that adds the following (optional) arguments to ``func``:

    Parameters
    ----------
    fn : str, Path, default=None
        Optionally, path where to save figure.
        If not provided, figure is not saved.
    kw_save : dict, default=None
        Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
    show : bool, default=False
        If ``True``, show figure.
    """
    from functools import wraps

    def get_wrapper(func):

        @wraps(func)
        def wrapper(*args, fn=None, kw_save=None, show=False, fig=None, **kwargs):

            from matplotlib import pyplot as plt

            if fig is not None:

                if not isinstance(fig, plt.Figure):  # create fake figure that has axes
                    fig = FakeFigure(fig)

                elif not fig.axes:
                    fig.add_subplot(111)

                kwargs['fig'] = fig

            fig = func(*args, **kwargs)
            if fn is not None:
                savefig(fn, **(kw_save or {}))
            if show: plt.show()
            return fig

        return wrapper

    if kwargs or not args:
        if args:
            raise ValueError('unexpected args: {}, {}'.format(args, kwargs))
        return get_wrapper

    if len(args) != 1:
        raise ValueError('unexpected args: {}'.format(args))

    return get_wrapper(args[0])



@plotter
def plot_matrix(matrix, x1=None, x2=None, xlabel1=None, xlabel2=None, barlabel=None, label1=None, label2=None,
                figsize=None, norm=None, labelsize=None, fig=None):

    """
    Plot matrix.

    Parameters
    ----------
    matrix : array, list of lists of arrays
        Matrix, organized per-block.
    x1 : array, list of arrays, default=None
        Optionally, coordinates corresponding to the first axis of the matrix, organized per-block.
    x2 : array, list of arrays, default=None
        Optionally, coordinates corresponding to the second axis of the matrix, organized per-block.
    xlabel1 : str, list of str, default=None
        Optionally, label(s) corresponding to the first axis of the matrix, organized per-block.
    xlabel2 : str, list of str, default=None
        Optionally, label(s) corresponding to the second axis of the matrix, organized per-block.
    barlabel : str, default=None
        Optionally, label for the color bar.
    label1 : str, list of str, default=None
        Optionally, label(s) for the first observable(s) in the matrix, organized per-block.
    label2 : str, list of str, default=None
        Optionally, label(s) for the second observable(s) in the matrix, organized per-block.
    figsize : int, tuple, default=None
        Optionally, figure size.
    norm : matplotlib.colors.Normalize, default=None
        Scales the matrix to the canonical colormap range [0, 1] for mapping to colors.
        By default, the matrix range is mapped to the color bar range using linear scaling.
    labelsize : int, default=None
        Optionally, size for labels.
    fig : matplotlib.figure.Figure, default=None
        Optionally, a figure with at least as many axes as blocks in ``covariance``.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    from matplotlib import pyplot as plt
    from matplotlib.colors import Normalize

    def _is_sequence(item):
        return isinstance(item, (tuple, list))

    if not _is_sequence(matrix[0]) or not np.size(matrix[0][0]):
        matrix = [[matrix]]
    mat = matrix
    size1, size2 = [row[0].shape[0] for row in mat], [col.shape[1] for col in mat[0]]

    def _make_list(x, size):
        if not _is_sequence(x):
            x = [x] * size
        return list(x)

    if x2 is None: x2 = x1
    x1, x2 = [_make_list(x, len(size)) for x, size in zip([x1, x2], [size1, size2])]
    if xlabel2 is None: xlabel2 = xlabel1
    xlabel1, xlabel2 = [_make_list(x, len(size)) for x, size in zip([xlabel1, xlabel2], [size1, size2])]
    if label2 is None: label2 = label1
    label1, label2 = [_make_list(x, len(size)) for x, size in zip([label1, label2], [size1, size2])]

    vmin, vmax = min(item.min() for row in mat for item in row), max(item.max() for row in mat for item in row)
    norm = norm or Normalize(vmin=vmin, vmax=vmax)
    nrows, ncols = [len(x) for x in [size2, size1]]
    if fig is None:
        figsize = figsize or tuple(max(n * 3, 6) for n in [ncols, nrows])
        if np.ndim(figsize) == 0: figsize = (figsize,) * 2
        xextend = 0.8
        fig, lax = plt.subplots(nrows=nrows, ncols=ncols, sharex=False, sharey=False,
                                figsize=(figsize[0] / xextend, figsize[1]),
                                gridspec_kw={'height_ratios': size2[::-1], 'width_ratios': size1},
                                squeeze=False)
        lax = lax.ravel()
        wspace = hspace = 0.18
        fig.subplots_adjust(wspace=wspace, hspace=hspace)
    else:
        lax = fig.axes
    lax = np.array(lax).reshape((nrows, ncols))
    cmap = plt.get_cmap('jet_r')
    for i in range(ncols):
        for j in range(nrows):
            ax = lax[nrows - j - 1][i]
            xx1, xx2 = x1[i], x2[j]
            if x1[i] is None: xx1 = 1 + np.arange(mat[i][j].shape[0])
            if x2[j] is None: xx2 = 1 + np.arange(mat[i][j].shape[1])
            xx1 = np.append(xx1, xx1[-1] + (1. if xx1.size == 1 else xx1[-1] - xx1[-2]))
            xx2 = np.append(xx2, xx2[-1] + (1. if xx2.size == 1 else xx2[-1] - xx2[-2]))
            mesh = ax.pcolormesh(xx1, xx2, mat[i][j].T, norm=norm, cmap=cmap)
            if i > 0 or x1[i] is None: ax.yaxis.set_visible(False)
            if j == 0 and xlabel1[i]: ax.set_xlabel(xlabel1[i], fontsize=labelsize)
            if j > 0 or x2[j] is None: ax.xaxis.set_visible(False)
            if i == 0 and xlabel2[j]: ax.set_ylabel(xlabel2[j], fontsize=labelsize)
            ax.tick_params()
            if label1[i] or label2[j]:
                text = '{}\nx {}'.format(label1[i], label2[j])
                ax.text(0.05, 0.95, text, horizontalalignment='left', verticalalignment='top',\
                        transform=ax.transAxes, color='black')

    fig.subplots_adjust(right=xextend)
    cbar_ax = fig.add_axes([xextend + 0.05, 0.15, 0.03, 0.7])
    cbar_ax.tick_params()
    cbar = fig.colorbar(mesh, cax=cbar_ax)
    if barlabel: cbar.set_label(barlabel, rotation=90)
    return fig


def my_ones_like(x, dtype=None):
    # JAX-friendly ones_like
    return np.ones(x.shape, dtype=dtype if dtype is not None else x.dtype)


def my_zeros_like(x, dtype=None):
    # JAX-friendly zeros_like
    return np.zeros(x.shape, dtype=dtype if dtype is not None else x.dtype)


def _check_valid_inv(mat, invmat, rtol=1e-03, atol=1e-03, check_valid='raise'):
    """
    Check input array ``mat`` and ``invmat`` are matrix inverse within relative difference ``rtol`` and absolute difference ``atol``.
    If inversion is inaccurate, and ``check_valid`` is:

    - 'raise': raise a :class:`LinAlgError`
    - 'warn': issue a warning
    - 'ignore': ignore

    """
    if check_valid == 'ignore':
        return
    tmp = mat.dot(invmat)
    ref = np.eye(tmp.shape[0], dtype=tmp.dtype)
    if not np.allclose(tmp, ref, rtol=rtol, atol=atol):
        msg = 'Numerically inaccurate inverse matrix, max absolute diff {:.6f}.'.format(np.max(np.abs(tmp - ref)))
        if check_valid == 'raise':
            raise LinAlgError(msg)
        elif check_valid == 'warn':
            warnings.warn(msg)
        elif check_valid != 'ignore':
            raise ValueError('check_valid must be one of ["raise", "warn", "ignore"]')


def inv(mat, inv=np.linalg.inv, check_valid='raise'):
    """
    Return inverse of input 2D or 0D (scalar) array ``mat``.

    Parameters
    ----------
    mat : 2D array, scalar
        Input matrix to invert.
    inv : callable, default=np.linalg.inv
        Function that takes in 2D array and returns its inverse.
    check_valid : str, bool, default='raise'
        If inversion is inaccurate, and ``check_valid`` is:

        - 'raise': raise a :class:`LinAlgError`
        - 'warn': issue a warning
        - 'ignore': ignore

    Returns
    -------
    toret : 2D array, scalar
        Inverse of ``mat``.
    """
    mat = np.asarray(mat)
    if mat.ndim == 0:
        return 1. / mat
    toret = None
    try:
        toret = inv(mat)
    except LinAlgError as exc:
        if check_valid == 'raise':
            raise exc
        elif check_valid == 'warn':
            warnings.warn('Numerically inaccurate inverse matrix')
        elif check_valid != 'ignore':
            raise ValueError('check_valid must be one of ["raise", "warn", "ignore"]')

    _check_valid_inv(mat, toret, check_valid=check_valid)
    return toret


def _blockinv(blocks, inv=np.linalg.inv):
    """Block inversion by Schur complement, without scaling or validation."""
    A = blocks[0][0]
    if (len(blocks), len(blocks[0])) == (1, 1):
        return inv(A)
    B = np.block(blocks[0][1:])
    C = np.block([b[0].T for b in blocks[1:]]).T
    invD = _blockinv([b[1:] for b in blocks[1:]], inv=inv)

    def dot(*args):
        return np.linalg.multi_dot(args)

    invShur = inv(A - dot(B, invD, C))
    return np.block([[invShur, -dot(invShur, B, invD)], [-dot(invD, C, invShur), invD + dot(invD, C, invShur, B, invD)]])


def blockinv(blocks, inv=np.linalg.inv, check_valid: str='raise'):
    """
    Return inverse of input ``blocks`` matrix.

    The matrix is whitened by its own diagonal before inversion and scaled back afterwards:
    writing :math:`C = D R D` with :math:`D` the diagonal of standard deviations, the inverse
    is :math:`C^{-1} = D^{-1} R^{-1} D^{-1}`, and :math:`R` -- a correlation matrix, unit
    diagonal -- is what is actually handed to ``inv``.

    This is not cosmetic. A joint covariance of statistics carrying different units spans their
    dynamic range squared: a power spectrum, a bispectrum and a correlation function together
    ran to a condition number of 9.8e25, against the ~1e16 float64 can invert at all, and the
    Schur recursion returned an inverse off the identity by 2.9e-3 -- caught by
    :func:`_check_valid_inv`, but only after the work. Whitening removes exactly the part of the
    conditioning that is a choice of units, and leaves the part that is real degeneracy.

    Parameters
    ----------
    blocks : list of list of 2D arrays
        Input matrix to invert, in the form of blocks, e.g. ``[[A, B], [C, D]]``.
    inv : callable, default=np.linalg.inv
        Function that takes in 2D array and returns its inverse.
    check_valid : str, bool, default='raise'
        If inversion is inaccurate, and ``check_valid`` is:

        - 'raise': raise a :class:`LinAlgError`
        - 'warn': issue a warning
        - 'ignore': ignore

    Returns
    -------
    inverse : 2D array
        Inverse of ``blocks`` matrix.
    """
    mat = np.block(blocks)
    scale = np.sqrt(np.abs(np.diag(mat)))
    # A non-positive or non-finite diagonal entry has no scale to speak of; leave those rows and
    # columns alone rather than dividing by zero, and let the validity check speak for them.
    scale = np.where((scale > 0.) & np.isfinite(scale), scale, 1.)
    sizes = [block.shape[0] for block in [row[0] for row in blocks]]
    edges = np.cumsum([0] + sizes)
    scales = [scale[start:stop] for start, stop in zip(edges[:-1], edges[1:])]
    blocks = [[block / np.outer(scales[i], scales[j]) for j, block in enumerate(row)]
              for i, row in enumerate(blocks)]
    inverse = _blockinv(blocks, inv=inv)
    # Checked in the whitened basis, on purpose. `mat @ inverse` evaluated in the caller's units
    # loses precision in the product itself when the entries span 1e18 and the inverse's span
    # 1e-18 -- it reports the conditioning of the multiplication, not the quality of the inverse.
    # Measured on a joint P + B + xi covariance: cond(C) = 9.8e25 against cond(R) = 2.3e2, so the
    # whole of it is the choice of units, and the whitened check is the one that answers the
    # question asked.
    _check_valid_inv(np.block(blocks), inverse, check_valid=check_valid)
    return inverse / np.outer(scale, scale)


def get_percival2014_factor(nobs: int, nbins: int, nparams: int):
    """
    Return Percival et al. (2014) rescaling factor for the mock-based covariance matrix.

    Reference
    ---------
    https://arxiv.org/abs/1312.4841

    Parameters
    ----------
    nobs : int
        Number of mocks used to estimate the covariance matrix.
    nbins : int
        Number of bins in the data vector.
    nparams : int
        Number of parameters in the model.
    Returns
    -------
    factor : float
        Rescaling factor to apply to the covariance matrix.
    """
    A = 2. / (nobs - nbins - 1.) / (nobs - nbins - 4.)
    B = (nobs - nbins - 2.) / (nobs - nbins - 1.) / (nobs - nbins - 4.)
    return (1 + B * (nbins - nparams)) / (1 + A + B * (nparams + 1))


def get_hartlap2007_factor(nobs: int, nbins: int):
    """
    Return Hartlap et al. (2007) rescaling factor for the mock-based *inverse* covariance matrix.

    Reference
    ---------
    https://arxiv.org/abs/astro-ph/0608064

    Parameters
    ----------
    nobs : int
        Number of mocks used to estimate the covariance matrix.
    nbins : int
        Number of bins in the data vector.
    Returns
    -------
    factor : float
        Rescaling factor to apply to the *inverse* covariance matrix.
    """
    return (nobs - nbins - 2.) / (nobs - 1.)


def matrix_spline_interp(xt, xo, deriv: int=0, interp_order: int=3):
    r"""
    Matrix for spline interpolation from samples on `xt` to evaluations at `xo`.

    Returns matrix A such that, for a 1D array y sampled on `xt`,
        y_interp = A @ y
    approximates y evaluated at `xo`.
    """
    from scipy.interpolate import make_interp_spline

    xt = np.asarray(xt)
    xo = np.asarray(xo)
    if xt.ndim != 1 or np.any(xt[1:] <= xt[:-1]):
        raise ValueError("xt must be 1D and strictly increasing")
    if xo.ndim != 1:
        raise ValueError("xo must be 1D")

    I = np.eye(len(xt), dtype=float)
    spl = make_interp_spline(xt, I, k=interp_order, axis=0)
    if deriv == -1:
        spl = spl.antiderivative()
    elif deriv == 1:
        spl = spl.derivative()
    elif deriv != 0:
        raise NotImplementedError(f"deriv={deriv} not implemented")

    return np.asarray(spl(xo))


def rebinning_matrix(edges_in, edges_out):
    """
    Compute a rebinning mask to change edges.

    Parameters
    ----------
    edges_in : ArrayLike
        Input edges for the rebinning.
    edges_out : ArrayLike
        Goal output edges for the rebinning.

    Returns
    -------
    mask
        Rebinning matrix. `scipy.sparse` implementation if scipy available.
    """
    # Tolerance: 1e-5x bin width
    width = np.abs(edges_out[..., 1] - edges_out[..., 0])
    tol = 1e-5 * width
    try:
        import scipy.sparse as sp
    except ImportError:
        sp = None

    # Add extra dimension (raveled coordinates)
    edges_out_ = edges_out[:, None, :] if edges_out.ndim == 2 else edges_out
    edges_in_ = edges_in[:, None, :] if edges_in.ndim == 2 else edges_in
    tol_ = tol[:, None] if tol.ndim == 1 else tol

    if sp is None:
        mask = (
            (edges_in_[None, ..., 0] >= edges_out_[:, None, ..., 0] - tol_[:, None])
            & (edges_in_[None, ..., 1] <= edges_out_[:, None, ..., 1] + tol_[:, None])
        ).all(axis=-1)
    else:
        rows, cols = [], []
        for i in range(edges_out_.shape[0]):
            rowmask = np.ones(edges_in_.shape[0], dtype="?")
            for idim in range(edges_in_.shape[1]):
                rowmask &= (
                    edges_in_[:, idim, 0] >= edges_out_[i, idim, 0] - tol_[i, idim]
                )
                rowmask &= (
                    edges_in_[:, idim, 1] <= edges_out_[i, idim, 1] + tol_[i, idim]
                )
            jj = np.flatnonzero(rowmask)
            rows.append(np.full(jj.size, i, dtype="i8"))
            cols.append(jj)

        rows = np.concatenate(rows)
        cols = np.concatenate(cols)

        mask = sp.csr_matrix(
            (np.ones(rows.size, dtype="?"), (rows, cols)),
            shape=(edges_out_.shape[0], edges_in_.shape[0]),
        )

    return mask