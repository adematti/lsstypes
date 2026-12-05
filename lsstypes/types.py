import functools
import itertools
import operator
import numpy as np

from .base import ObservableLeaf, ObservableTree, LeafLikeObservableTree, WindowMatrix, CovarianceMatrix, register_type, _edges_names, _check_data_names, _check_data_shapes
from .base import _edges_name, tree_map
from .utils import plotter, my_ones_like, my_zeros_like


prod = functools.partial(functools.reduce, operator.mul)


@register_type
class Mesh2SpectrumPole(ObservableLeaf):
    r"""
    Container for a power spectrum multipole :math:`P_\ell(k)`.

    Stores the binned power spectrum for a given multipole order :math:`\ell`, including shot noise, normalization, and mode counts.

    Parameters
    ----------
    k : array-like
        Bin centers for wavenumber :math:`k`.
    k_edges : array-like
        Bin edges for wavenumber :math:`k`.
    num_raw : array-like
        Raw power spectrum measurements.
    num_shotnoise : array-like, optional
        Shot noise contribution (default: zeros).
    norm : array-like, optional
        Normalization factor (default: ones).
    nmodes : array-like, optional
        Number of modes per bin (default: ones).
    ell : int, optional
        Multipole order :math:`\ell`.
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'mesh2_spectrum_pole'

    def __init__(self, k=None, k_edges=None, num_raw=None, num_shotnoise=None, norm=None, nmodes=None, ell=None, attrs=None, **kwargs):
        kw = dict(k=k, k_edges=k_edges)
        if k_edges is None: kw.pop('k_edges')
        self.__pre_init__(**kw, coords=['k'], attrs=attrs)
        if num_shotnoise is None: num_shotnoise = my_zeros_like(num_raw)
        if norm is None: norm = my_ones_like(num_raw)
        if nmodes is None: nmodes = my_ones_like(num_raw, dtype='i4')
        self._values_names = ['value', 'num_shotnoise', 'norm', 'nmodes']
        for name in list(kwargs):
            if name in self._values_names: pass
            elif name in ['volume']: self._values_names.append(name)
            else: raise ValueError(f'{name} not unknown')
        self._update(num_raw=num_raw, num_shotnoise=num_shotnoise, norm=norm, nmodes=nmodes, **kwargs)
        _check_data_names(self)
        _check_data_shapes(self)
        if ell is not None:
            self._meta['ell'] = ell

    def _update(self, **kwargs):
        require_recompute = ['num_raw', 'num_shotnoise', 'norm']
        if set(kwargs) & set(require_recompute):
            if 'value' in self._data:
                self._data['num_raw'] = self._data.pop('value') * self._data['norm'] + self._data['num_shotnoise']
            self._data.update(kwargs)
            if 'value' not in self._data:
                self._data['value'] = (self._data.pop('num_raw') - self._data['num_shotnoise']) / self._data['norm']
        else:
            self._data.update(kwargs)
        if 'norm' in kwargs:
            self._data['norm'] =  self._data['norm'] * my_ones_like(self._data['value'])

    def _plabel(self, name):
        if name == 'k':
            return r'$k$ [$h/\mathrm{Mpc}$]'
        if name == 'value':
            return r'$P(k)$ [$(\mathrm{Mpc}/h)^3$]'
        return None

    def _binweight(self, name=None):
        # weight, normalized
        if name == 'nmodes':
            return False, False
        return self.nmodes, True

    @classmethod
    def _sumweight(cls, observables, name=None, weights=None):
        input_weights = True
        if weights is None:
            weights = [observable.values('norm') for observable in observables]
            input_weights = False
        if name is None or name in ['value']:
            sumweights = sum(weights)
            return [weight / sumweights for weight in weights]
        if name in ['num_shotnoise', 'norm']:
            if input_weights:
                sumweights = sum(weights)
                return [weight / sumweights for weight in weights]
            return [1] * len(observables)  # just sum norm, num_shotnoise
        if name in ['nmodes', 'volume'] + observables[0]._coords_names:
            return None  # keep the first nmodes
        raise ValueError(f'{name} weights not implemented')

    def values(self, name=None):
        """
        Get value array(s).

        Parameters
        ----------
        name : str, optional
            Name of value.

        Returns
        -------
        values : array or dict
        """
        if name is not None and name == 'shotnoise':
            return self.num_shotnoise / self.norm
        return super().values(name=name)

    @plotter
    def plot(self, fig=None, **kwargs):
        r"""
        Plot a power spectrum multipole.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        ax.plot(self.k, self.k * self.value(), **kwargs)
        ax.set_xlabel(r'$k$ [$h/\mathrm{Mpc}$]')
        ax.set_ylabel(r'$k P_{\ell}(k)$ [$(\mathrm{Mpc}/h)^{2}$]')
        return fig


@register_type
class Mesh2SpectrumPoles(ObservableTree):
    r"""
    Container for multiple power spectrum multipoles :math:`P_\ell(k)`.

    Stores a collection of `Mesh2SpectrumPole` objects for different multipole orders :math:`\ell`, allowing joint analysis and plotting.

    Parameters
    ----------
    poles : list of Mesh2SpectrumPole
        List of power spectrum multipole objects.

    ells : list of int, optional
        Multipole orders :math:`\ell` for each pole (default: inferred from `poles`).

    attrs : dict, optional
        Additional attributes.
    """
    _name = 'mesh2_spectrum_poles'

    def __init__(self, poles, ells=None, attrs=None):
        """Initialize power spectrum multipoles."""
        if ells is None: ells = [pole.ell for pole in poles]
        super().__init__(poles, ells=ells, attrs=attrs)

    @plotter
    def plot(self, fig=None):
        r"""
        Plot the power spectrum multipoles.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        for ell in self.ells:
            pole = self.get(ell)
            pole.plot(fig=ax, label=rf'$\ell = {ell:d}$')
        ax.legend(frameon=False)
        return fig



@register_type
class Mesh2CorrelationPole(ObservableLeaf):
    r"""
    Container for a correlation function multipole :math:`\xi_\ell(s)`.

    Stores the binned correlation function for a given multipole order :math:`\ell`, including normalization and number of modes.

    Parameters
    ----------
    s : array-like
        Bin centers for separation :math:`s`.
    s_edges : array-like
        Bin edges for separation :math:`s`.
    num_raw : array-like
        Raw power spectrum measurements.
    num_shotnoise : array-like, optional
        Shot noise contribution (default: zeros).
    norm : array-like, optional
        Normalization factor (default: ones).
    nmodes : array-like, optional
        Number of modes per bin (default: ones).
    ell : int, optional
        Multipole order :math:`\ell`.
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'mesh2_correlation_pole'

    def __init__(self, s=None, s_edges=None, num_raw=None, num_shotnoise=None, norm=None, nmodes=None, ell=None, attrs=None, **kwargs):
        kw = dict(s=s, s_edges=s_edges)
        if s_edges is None: kw.pop('s_edges')
        self.__pre_init__(**kw, coords=['s'], attrs=attrs)
        if num_shotnoise is None: num_shotnoise = my_zeros_like(num_raw)
        if norm is None: norm = my_ones_like(num_raw)
        if nmodes is None: nmodes = my_ones_like(num_raw, dtype='i4')
        self._values_names = ['value', 'num_shotnoise', 'norm', 'nmodes']
        for name in list(kwargs):
            if name in self._values_names: pass
            elif name in ['volume']: self._values_names.append(name)
            else: raise ValueError(f'{name} not unknown')
        self._update(num_raw=num_raw, num_shotnoise=num_shotnoise, norm=norm, nmodes=nmodes, **kwargs)
        _check_data_names(self)
        _check_data_shapes(self)
        if ell is not None:
            self._meta['ell'] = ell

    def _update(self, **kwargs):
        require_recompute = ['num_raw', 'num_shotnoise', 'norm']
        if set(kwargs) & set(require_recompute):
            if 'value' in self._data:
                self._data['num_raw'] = self._data.pop('value') * self._data['norm'] + self._data['num_shotnoise']
            self._data.update(kwargs)
            if 'value' not in self._data:
                self._data['value'] = (self._data.pop('num_raw') - self._data['num_shotnoise']) / self._data['norm']
        else:
            self._data.update(kwargs)
        if 'norm' in kwargs:
            self._data['norm'] =  self._data['norm'] * my_ones_like(self._data['value'])

    def _binweight(self, name=None):
        # weight, normalized
        if name == 'nmodes':
            return False, False
        return self.nmodes, True

    @classmethod
    def _sumweight(cls, observables, name=None, weights=None):
        return Mesh2SpectrumPole._sumweight(observables, name=name, weights=weights)

    def _plabel(self, name):
        if name == 's':
            return r'$s$ [$\mathrm{Mpc}/h$]'
        if name == 'value':
            return r'$\xi_\ell(s)$'
        return None

    def values(self, name=None):
        """
        Get value array(s).

        Parameters
        ----------
        name : str, optional
            Name of value.

        Returns
        -------
        values : array or dict
        """
        if name is not None and name == 'shotnoise':
            return self.num_shotnoise / self.norm
        return super().values(name=name)

    @plotter
    def plot(self, fig=None, **kwargs):
        r"""
        Plot a correlation function multipole.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        ax.plot(self.s, self.s**2 * self.value(), **kwargs)
        ax.set_xlabel(self._plabel('s'))
        ax.set_ylabel(r'$s^2 \xi_\ell(s)$ [$(\mathrm{Mpc}/h)^{2}$]')
        return fig



@register_type
class Mesh2CorrelationPoles(ObservableTree):
    r"""
    Container for multiple correlation function multipoles :math:`\xi_\ell(s)`.

    Stores a collection of `Mesh2CorrelationPole` objects for different multipole orders :math:`\ell`.

    Parameters
    ----------
    poles : list of Mesh2CorrelationPole
        List of correlation function multipole objects.
    ells : list of int, optional
        Multipole orders :math:`\ell` for each pole (default: inferred from `poles`).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'mesh2_correlation_poles'

    def __init__(self, poles, ells=None, attrs=None):
        """Initialize correlation function multipoles."""
        if ells is None: ells = [pole.ell for pole in poles]
        super().__init__(poles, ells=ells, attrs=attrs)

    @plotter
    def plot(self, fig=None):
        r"""
        Plot the correlation function multipoles.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        for ell in self.ells:
            pole = self.get(ell)
            pole.plot(fig=ax, label=rf'$\ell = {ell:d}$')
        ax.legend(frameon=False)
        return fig


@register_type
class Mesh3SpectrumPole(ObservableLeaf):
    r"""
    Container for a bispectrum multipole :math:`B_\ell(k)`.

    Stores the binned bispectrum for a given multipole order :math:`\ell`, including shot noise, normalization, and mode counts.

    Parameters
    ----------
    k : array-like
        Bin centers for wavenumber :math:`k`.
    k_edges : array-like
        Bin edges for wavenumber :math:`k`.
    num_raw : array-like
        Raw power spectrum measurements.
    num_shotnoise : array-like, optional
        Shot noise contribution (default: zeros).
    norm : array-like, optional
        Normalization factor (default: ones).
    nmodes : array-like, optional
        Number of modes per bin (default: ones).
    ell : tuple, int, optional
        Multipole order :math:`\ell`.
    basis: str, optional
        Bispectrum basis (scoccimarro or sugiyama).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'mesh3_spectrum_pole'

    def __init__(self, k=None, k_edges=None, num_raw=None, num_shotnoise=None, norm=None, nmodes=None, ell=None, basis='', attrs=None):
        kw = dict(k=k, k_edges=k_edges)
        if k_edges is None: kw.pop('k_edges')
        coords = ['k']
        if isinstance(k, tuple):
            kw = {f'k{idim + 1:d}': coord for idim, coord in enumerate(k)}
            coords = list(kw)
            if k_edges is not None:
                kw.update({f'k{idim + 1:d}_edges': edge for idim, edge in enumerate(k_edges)})
        self.__pre_init__(**kw, coords=coords, attrs=attrs)
        if num_shotnoise is None: num_shotnoise = my_zeros_like(num_raw)
        if norm is None: norm = my_ones_like(num_raw)
        if nmodes is None: nmodes = my_ones_like(num_raw, dtype='i4')
        self._values_names = ['value', 'num_shotnoise', 'norm', 'nmodes']
        self._update(**kw, num_raw=num_raw, num_shotnoise=num_shotnoise, norm=norm, nmodes=nmodes)
        _check_data_names(self)
        _check_data_shapes(self)
        if ell is not None:
            self._meta['ell'] = ell
        self._meta['basis'] = basis

    @property
    def is_raveled(self):
        return len(self._coords_names) == 1

    def unravel(self):
        """Unravel the coordinate axis 'k' into 'k1', 'k2' (and 'k3')."""
        assert self.is_raveled, 'pole must be raveled to be unraveled!'
        new = self.copy()
        index, inverse = [], []
        for idim, mid in enumerate(self.coords(0, center='mid_if_edges').T):
            _, idx, inv = np.unique(mid, return_index=True, return_inverse=True)
            index.append(idx)
            inverse.append(inv)
        coords = new._data.pop(self._coords_names[0])
        coords = [coords[idx, idim] for idim, idx in enumerate(index)]
        new._coords_names = coords_names = [f'{self._coords_names[0]}{idim + 1:d}' for idim, coord in enumerate(coords)]
        for name, coord in zip(coords_names, coords):
            new._data[name] = coord
        edges_name = _edges_name(self._coords_names[0])
        if edges_name in self._data:
            edges = new._data.pop(edges_name)
            edges = [edges[idx, idim] for idim, idx in enumerate(index)]
            for name, edge in zip(coords_names, edges):
                new._data[_edges_name(name)] = edge
        index = []
        for idim, mid in enumerate(self.coords(0, center='mid_if_edges').T):
            idx = np.searchsorted(new.coords(idim, center='mid_if_edges'), mid, side='left')
            index.append(idx)
        for name in self._values_names:
            new._data[name] = np.zeros_like(self._data[name], shape=tuple(len(coord) for coord in coords))
            new._data[name][tuple(inverse)] = self._data[name]
        return new

    def ravel(self):
        """Ravel the coordinate axes into a single axis 'k'."""
        assert not self.is_raveled, 'pole must be unraveled to be raveled!'
        new = self.copy()
        coords, edges = [], []
        for axis in self._coords_names:
            coords.append(new._data.pop(axis))
            edges_name = _edges_name(axis)
            if edges_name in new._data:
                edges.append(new._data.pop(edges_name))

        def product(*arrays):
            arrays = np.meshgrid(*arrays, indexing='ij')
            return np.column_stack([array.ravel() for array in arrays])

        axis = self._coords_names[0][:-1]
        new._data[axis] = product(*coords)
        if edges:
            edges = [product(*[edge[..., i] for edge in edges]) for i in [0, 1]]
            new._data[_edges_name(axis)] = np.concatenate([edge[..., None] for edge in edges], axis=-1)
        new._coords_names = [axis]
        for name in self._values_names:
            new._data[name] = self._data[name].ravel()
        return new

    def _update(self, **kwargs):
        require_recompute = ['num_raw', 'num_shotnoise', 'norm']
        if set(kwargs) & set(require_recompute):
            if 'value' in self._data:
                self._data['num_raw'] = self._data.pop('value') * self._data['norm'] + self._data['num_shotnoise']
            self._data.update(kwargs)
            if 'value' not in self._data:
                self._data['value'] = (self._data.pop('num_raw') - self._data['num_shotnoise']) / self._data['norm']
        else:
            self._data.update(kwargs)
        if 'norm' in kwargs:
            self._data['norm'] =  self._data['norm'] * my_ones_like(self._data['value'])

    def _plabel(self, name):
        if name == 'k':
            if 'scoccimarro' in self.basis:
                return r'$k_1, k_2, k_3$ [$h/\mathrm{Mpc}$]'
            return r'$k_1, k_2$ [$h/\mathrm{Mpc}$]'
        if name in ['k1', 'k2', 'k3']:
            return rf'$k_{{{name[-1]}}}$ [$h/\mathrm{{Mpc}}$]'
        if name == 'value':
            if 'scoccimarro' in self.basis:
                return r'$B_{\ell}(k_1, k_2, k_3)$ [$(\mathrm{Mpc}/h)^{6}$]'
            return r'$B_{\ell_1, \ell_2, \ell_3}(k_1, k_2)$ [$(\mathrm{Mpc}/h)^{6}$]'
        return None

    def _binweight(self, name=None):
        # weight, normalized
        if name == 'nmodes':
            return False, False
        return self.nmodes, True

    @classmethod
    def _sumweight(cls, observables, name=None, weights=None):
        return Mesh2SpectrumPole._sumweight(observables, name=name, weights=weights)

    def values(self, name=None):
        """
        Get value array(s).

        Parameters
        ----------
        name : str, optional
            Name of value.

        Returns
        -------
        values : array or dict
        """
        if name is not None and name == 'shotnoise':
            return self.num_shotnoise / self.norm
        return super().values(name=name)

    @plotter
    def plot(self, fig=None, **kwargs):
        r"""
        Plot a bispectrum multipole.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        if self.is_raveled:
            coord = self.coords(0)
            ax.plot(np.arange(len(coord)), coord.prod(axis=-1) * self.value(), **kwargs)
            ax.set_xlabel('bin index')
            if 'scoccimarro' in self.basis:
                ax.set_ylabel(r'$k_1 k_2 k_3 B_{\ell}(k_1, k_2, k_3)$ [$(\mathrm{Mpc}/h)^{6}$]')
            else:
                ax.set_ylabel(r'$k_1 k_2 B_{\ell_1 \ell_2 \ell_3}(k_1, k_2)$ [$(\mathrm{Mpc}/h)^{4}$]')
        else:
            coords = list(self.coords().values())
            if len(coords) > 2:
                raise NotImplementedError('Cannot plot 3D pole!')
            value = prod(np.meshgrid(*coords, indexing='ij', sparse=True)) * self.value()
            ax.pcolormesh(*coords, value.T, **kwargs)
            ax.set_xlabel(self._plabel(self._coords_names[0]))
            ax.set_ylabel(self._plabel(self._coords_names[1]))
        return fig


@register_type
class Mesh3SpectrumPoles(ObservableTree):
    r"""
    Container for multiple bispectrum multipoles :math:`B_\ell(k)`.

    Stores a collection of `Mesh3SpectrumPole` objects for different multipole orders :math:`\ell`, allowing joint analysis and plotting.

    Parameters
    ----------
    poles : list of Mesh3SpectrumPole
        List of bispectrum multipole objects.

    ells : list of int or tuples, optional
        Multipole orders :math:`\ell` for each pole (default: inferred from `poles`).

    attrs : dict, optional
        Additional attributes.
    """
    _name = 'mesh3_spectrum_poles'

    def __init__(self, poles, ells=None, attrs=None):
        """Initialize bispectrum multipoles."""
        if ells is None: ells = [pole.ell for pole in poles]
        super().__init__(poles, ells=ells, attrs=attrs)

    @property
    def basis(self):
        return self._branches[0].basis

    @property
    def is_raveled(self):
        return all(pole.is_raveled for pole in self._branches)

    def ravel(self):
        return self.map(lambda leaf: leaf.ravel())

    def unravel(self):
        return self.map(lambda leaf: leaf.unravel())

    @plotter
    def plot(self, fig=None, **kwargs):
        r"""
        Plot the bispectrum multipoles.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if self.is_raveled:
            if fig is None:
                fig, ax = plt.subplots()
            else:
                ax = fig.axes[0]
            for label in self.labels():
                pole = self.get(**label)
                pole.plot(fig=ax, label=rf'$\ell = {label["ells"]}$')
            ax.legend(frameon=False)
        else:
            if fig is None:
                n = len(self._branches)
                fig, lax = plt.subplots(n, figsize=(4, 4 * n))
            else:
                lax = fig.axes
            lax = np.ravel(lax)
            values = [prod(pole.coords().values()) * pole.value() for pole in self]
            vmin, vmax = min(value.min() for value in values), max(value.max() for value in values)
            kwargs.setdefault('vmin', vmin)
            kwargs.setdefault('vmax', vmax)
            for i, label in enumerate(self.labels()):
                pole = self.get(**label)
                ax = lax[i]
                ax.set_title(rf'$\ell = {label["ells"]}$')
                pole.plot(fig=ax, **kwargs)
        return fig


@register_type
class MeshNSpectrumPole(Mesh3SpectrumPole):
    r"""
    Container for an :math:`n`-point spectrum multipole :math:`P_{n,\ell}(k_1, \ldots, k_n)`, :math:`n \geq 2`, all legs binned in :math:`|k|`.

    Same data model as :class:`Mesh3SpectrumPole` (raveled coordinate ``k`` of shape ``(nbins, n)``), for any number of legs.

    Parameters
    ----------
    k : array-like
        Bin centers, of shape ``(nbins, n)``.
    k_edges : array-like
        Bin edges, of shape ``(nbins, n, 2)``.
    num_raw : array-like
        Raw measurements.
    num_shotnoise : array-like, optional
        Shot noise contribution (default: zeros).
    norm : array-like, optional
        Normalization factor (default: ones).
    nmodes : array-like, optional
        Number of closed :math:`n`-gons per bin (default: ones).
    ell : int, optional
        Multipole order :math:`\ell`.
    basis: str, optional
        Binning basis.
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'meshn_spectrum_pole'

    @property
    def ndim(self):
        """Number of legs :math:`n`."""
        if self.is_raveled:
            return self._data[self._coords_names[0]].shape[-1]
        return len(self._coords_names)

    def _plabel(self, name):
        n = self.ndim
        if name == 'k':
            return rf'$k_1, \ldots, k_{{{n:d}}}$ [$h/\mathrm{{Mpc}}$]'
        if name.startswith('k'):
            return rf'$k_{{{name[1:]}}}$ [$h/\mathrm{{Mpc}}$]'
        if name == 'value':
            return rf'$P_{{{n:d},\ell}}(k_1, \ldots, k_{{{n:d}}})$ [$(\mathrm{{Mpc}}/h)^{{{3 * (n - 1):d}}}$]'
        return None

    @plotter
    def plot(self, fig=None, **kwargs):
        r"""
        Plot an :math:`n`-point spectrum multipole, against the bin index.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        if not self.is_raveled:
            raise NotImplementedError('Cannot plot unraveled n-point pole!')
        coord = self.coords(0)
        n = self.ndim
        ax.plot(np.arange(len(coord)), coord.prod(axis=-1) * self.value(), **kwargs)
        ax.set_xlabel('bin index')
        ax.set_ylabel(rf'$k_1 \cdots k_{{{n:d}}} P_{{{n:d},\ell}}(k_1, \ldots, k_{{{n:d}}})$ [$(\mathrm{{Mpc}}/h)^{{{3 * (n - 1) - n:d}}}$]')
        return fig


@register_type
class MeshNSpectrumPoles(Mesh3SpectrumPoles):
    r"""
    Container for multiple :math:`n`-point spectrum multipoles.

    Parameters
    ----------
    poles : list of MeshNSpectrumPole
        List of multipole objects.
    ells : list of int, optional
        Multipole orders :math:`\ell` for each pole (default: inferred from `poles`).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'meshn_spectrum_poles'

    @property
    def ndim(self):
        """Number of legs :math:`n`."""
        return self._branches[0].ndim


@register_type
class Angular2Spectrum(Mesh2SpectrumPole):
    r"""
    Container for an angular power spectrum :math:`C_\ell`.

    Stores the binned (bandpower) angular power spectrum, including shot noise, normalization, and mode counts.

    Parameters
    ----------
    ell : array-like
        Bin centers for multipole :math:`\ell`.
    ell_edges : array-like
        Bin edges for multipole :math:`\ell`.
    num_raw : array-like
        Raw angular power spectrum measurements.
    num_shotnoise : array-like, optional
        Shot noise contribution (default: zeros).
    norm : array-like, optional
        Normalization factor (default: ones).
    nmodes : array-like, optional
        Number of modes :math:`\sum_{\ell \in b} (2\ell + 1)` per bin (default: ones).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'angular2_spectrum'

    def __init__(self, ell=None, ell_edges=None, num_raw=None, num_shotnoise=None, norm=None, nmodes=None, attrs=None, **kwargs):
        kw = dict(ell=ell, ell_edges=ell_edges)
        if ell_edges is None: kw.pop('ell_edges')
        self.__pre_init__(**kw, coords=['ell'], attrs=attrs)
        if num_shotnoise is None: num_shotnoise = my_zeros_like(num_raw)
        if norm is None: norm = my_ones_like(num_raw)
        if nmodes is None: nmodes = my_ones_like(num_raw, dtype='i4')
        self._values_names = ['value', 'num_shotnoise', 'norm', 'nmodes']
        for name in list(kwargs):
            if name not in self._values_names:
                raise ValueError(f'{name} not unknown')
        self._update(num_raw=num_raw, num_shotnoise=num_shotnoise, norm=norm, nmodes=nmodes, **kwargs)
        _check_data_names(self)
        _check_data_shapes(self)

    def _plabel(self, name):
        if name == 'ell':
            return r'$\ell$'
        if name == 'value':
            return r'$C_\ell$'
        return None

    @plotter
    def plot(self, fig=None, **kwargs):
        r"""
        Plot the angular power spectrum.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        ax.plot(self.ell, self.value, **kwargs)
        ax.set_xlabel(self._plabel('ell'))
        ax.set_ylabel(self._plabel('value'))
        return fig


@register_type
class Angular3Spectrum(Mesh3SpectrumPole):
    r"""
    Container for an angular bispectrum :math:`b_{\ell_1 \ell_2 \ell_3}`, binned in :math:`\ell`-bands.

    Triplets of bands are raveled: ``ell`` has shape ``(nbins, 3)`` (and ``ell_edges`` shape ``(nbins, 3, 2)``),
    since the triangle and parity conditions leave a subset of the band triplets.

    Parameters
    ----------
    ell : array-like
        Band centers, shape ``(nbins, 3)``.
    ell_edges : array-like
        Band edges, shape ``(nbins, 3, 2)``.
    num_raw : array-like
        Raw bispectrum measurements.
    num_shotnoise : array-like, optional
        Shot noise contribution (default: zeros).
    norm : array-like, optional
        Normalization factor (default: ones).
    nmodes : array-like, optional
        Number of triangles :math:`N_{i_1 i_2 i_3} = \sum_{\ell_1 \ell_2 \ell_3} h^2_{\ell_1 \ell_2 \ell_3}` per bin.
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'angular3_spectrum'

    def __init__(self, ell=None, ell_edges=None, num_raw=None, num_shotnoise=None, norm=None, nmodes=None, attrs=None):
        kw = dict(ell=ell, ell_edges=ell_edges)
        if ell_edges is None: kw.pop('ell_edges')
        coords = ['ell']
        if isinstance(ell, tuple):
            kw = {f'ell{idim + 1:d}': coord for idim, coord in enumerate(ell)}
            coords = list(kw)
            if ell_edges is not None:
                kw.update({f'ell{idim + 1:d}_edges': edge for idim, edge in enumerate(ell_edges)})
        self.__pre_init__(**kw, coords=coords, attrs=attrs)
        if num_shotnoise is None: num_shotnoise = my_zeros_like(num_raw)
        if norm is None: norm = my_ones_like(num_raw)
        if nmodes is None: nmodes = my_ones_like(num_raw, dtype='f8')
        self._values_names = ['value', 'num_shotnoise', 'norm', 'nmodes']
        self._update(**kw, num_raw=num_raw, num_shotnoise=num_shotnoise, norm=norm, nmodes=nmodes)
        _check_data_names(self)
        _check_data_shapes(self)
        self._meta['basis'] = ''

    def _plabel(self, name):
        if name.startswith('ell'):
            return r'$\ell_{}$'.format(name[3:]) if name[3:] else r'$\ell$'
        if name == 'value':
            return r'$b_{\ell_1 \ell_2 \ell_3}$'
        return None


@register_type
class Mesh3CorrelationPole(ObservableLeaf):
    r"""
    Container for a 3pcf multipole :math:`\zeta_{\ell_1, \ell_2, L}(s_1, s_2)`.

    Stores the binned 3pcf for a given multipole order :math:`\ell`, including normalization and number of modes.

    Parameters
    ----------
    s : array-like
        Bin centers for separation :math:`s`.
    s_edges : array-like
        Bin edges for separation :math:`s`.
    num_raw : array-like
        Raw power spectrum measurements.
    num_shotnoise : array-like, optional
        Shot noise contribution (default: zeros).
    norm : array-like, optional
        Normalization factor (default: ones).
    nmodes : array-like, optional
        Number of modes per bin (default: ones).
    basis: str, optional
        Bispectrum basis (scoccimarro or sugiyama).
    ell : int, optional
        Multipole order :math:`\ell`.
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'mesh3_correlation_pole'

    def __init__(self, s=None, s_edges=None, num_raw=None, num_shotnoise=None, norm=None, nmodes=None, ell=None, basis='', attrs=None):
        kw = dict(s=s, s_edges=s_edges)
        if s_edges is None: kw.pop('s_edges')
        coords = ['s']
        if isinstance(s, tuple):
            kw = {f's{idim + 1:d}': coord for idim, coord in enumerate(s)}
            coords = list(kw)
            if s_edges is not None:
                kw.update({f's{idim + 1:d}_edges': edge for idim, edge in enumerate(s_edges)})
        self.__pre_init__(**kw, coords=coords, attrs=attrs)
        if num_shotnoise is None: num_shotnoise = my_zeros_like(num_raw)
        if norm is None: norm = my_ones_like(num_raw)
        if nmodes is None: nmodes = my_ones_like(num_raw, dtype='i4')
        self._values_names = ['value', 'num_shotnoise', 'norm', 'nmodes']
        self._update(num_raw=num_raw, num_shotnoise=num_shotnoise, norm=norm, nmodes=nmodes)
        _check_data_names(self)
        _check_data_shapes(self)
        if ell is not None:
            self._meta['ell'] = ell
        self._meta['basis'] = basis

    @property
    def is_raveled(self):
        return len(self._coords_names) == 1

    def unravel(self):
        """Unravel the coordinate axis 's' into 's1', 's2' (and 's3')."""
        return Mesh3SpectrumPole.unravel(self)

    def ravel(self):
        """Ravel the coordinate axes into a single axis 's'."""
        return Mesh3SpectrumPole.ravel(self)

    def _update(self, **kwargs):
        require_recompute = ['num_raw', 'num_shotnoise', 'norm']
        if set(kwargs) & set(require_recompute):
            if 'value' in self._data:
                self._data['num_raw'] = self._data.pop('value') * self._data['norm'] + self._data['num_shotnoise']
            self._data.update(kwargs)
            if 'value' not in self._data:
                self._data['value'] = (self._data.pop('num_raw') - self._data['num_shotnoise']) / self._data['norm']
        else:
            self._data.update(kwargs)
        if 'norm' in kwargs:
            self._data['norm'] =  self._data['norm'] * my_ones_like(self._data['value'])

    def _plabel(self, name):
        if name == 's':
            if 'scoccimarro' in self.basis:
                return r'$s_1, s_2, s_3$ [$\mathrm{Mpc}/h$]'
            return r'$s_1, s_2$ [$\mathrm{Mpc}/h$]'
        if name in ['s1', 's2', 's3']:
            return rf'$s_{{{name[-1]}}}$ [$\mathrm{{Mpc}}/h$]'
        if name == 'value':
            if 'scoccimarro' in self.basis:
                return r'$\zeta_{\ell}(s_1, s_2, s_3)$'
            return r'$\zeta_{\ell_1, \ell_2, \ell_3}(s_1, s_2)$'
        return None

    def _binweight(self, name=None):
        # weight, normalized
        if name == 'nmodes':
            return False, False
        return self.nmodes, True

    @classmethod
    def _sumweight(cls, observables, name=None, weights=None):
        return Mesh2SpectrumPole._sumweight(observables, name=name, weights=weights)

    def values(self, name=None):
        """
        Get value array(s).

        Parameters
        ----------
        name : str, optional
            Name of value.

        Returns
        -------
        values : array or dict
        """
        if name is not None and name == 'shotnoise':
            return self.num_shotnoise / self.norm
        return super().values(name=name)

    @plotter
    def plot(self, fig=None, **kwargs):
        r"""
        Plot a 3pcf multipole.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        if self.is_raveled:
            coord = self.coords(0)
            ax.plot(np.arange(len(coord)), coord.prod(axis=-1)**2 * self.value(), **kwargs)
            ax.set_xlabel('bin index')
            if 'scoccimarro' in self.basis:
                ax.set_ylabel(r'$s_1 s_2 s_3 \zeta_{\ell}(s_1, s_2, s_3)$ [$(\mathrm{Mpc}/h)^{6}$]')
            else:
                ax.set_ylabel(r'$s_1 s_2 \zeta_{\ell_1 \ell_2 \ell_3}(s_1, s_2)$ [$(\mathrm{Mpc}/h)^{4}$]')
        else:
            coords = list(self.coords().values())
            if len(coords) > 2:
                raise NotImplementedError('Cannot plot 3D pole!')
            value = prod(np.meshgrid(*coords, indexing='ij', sparse=True))**2 * self.value()
            ax.pcolormesh(*coords, value.T, **kwargs)
            ax.set_xlabel(self._plabel(self._coords_names[0]))
            ax.set_ylabel(self._plabel(self._coords_names[1]))
        return fig


@register_type
class Mesh3CorrelationPoles(ObservableTree):
    r"""
    Container for multiple 3pcf multipoles :math:`\zeta_{\ell_1, \ell_2, L}(s_1, s_2)`.

    Stores a collection of `Mesh3CorrelationPole` objects for different multipole orders :math:`\ell`.

    Parameters
    ----------
    poles : list of Mesh3CorrelationPole
        List of 3pcf multipole objects.
    ells : list of int, optional
        Multipole orders :math:`\ell` for each pole (default: inferred from `poles`).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'mesh3_correlation_poles'

    def __init__(self, poles, ells=None, attrs=None):
        """Initialize 3pcf multipoles."""
        if ells is None: ells = [pole.ell for pole in poles]
        super().__init__(poles, ells=ells, attrs=attrs)

    @property
    def basis(self):
        return self._branches[0].basis

    @property
    def is_raveled(self):
        return all(pole.is_raveled for pole in self._branches)

    def ravel(self):
        return self.map(lambda leaf: leaf.ravel())

    def unravel(self):
        return self.map(lambda leaf: leaf.unravel())

    @plotter
    def plot(self, fig=None, **kwargs):
        r"""
        Plot the 3pcf multipoles.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if self.is_raveled:
            if fig is None:
                fig, ax = plt.subplots()
            else:
                ax = fig.axes[0]
            for label in self.labels():
                pole = self.get(**label)
                pole.plot(fig=ax, label=rf'$\ell = {label["ells"]}$')
            ax.legend(frameon=False)
        else:
            if fig is None:
                n = len(self._branches)
                fig, lax = plt.subplots(n, figsize=(4, 4 * n))
            else:
                lax = fig.axes
            lax = np.ravel(lax)
            values = [prod(pole.coords().values())**2 * pole.value() for pole in self]
            vmin, vmax = min(value.min() for value in values), max(value.max() for value in values)
            kwargs.setdefault('vmin', vmin)
            kwargs.setdefault('vmax', vmax)
            for i, label in enumerate(self.labels()):
                pole = self.get(**label)
                ax = lax[i]
                ax.set_title(rf'$\ell = {label["ells"]}$')
                pole.plot(fig=ax, **kwargs)
        return fig


@register_type
class Count2(ObservableLeaf):
    """
    Container for two-point pair counts.

    Stores binned pair counts and normalization for correlation function estimation.

    Parameters
    ----------
    counts : array-like
        Raw pair counts for each bin.
    norm : array-like, optional
        Normalization factor (default: ones).
    attrs : dict, optional
        Additional attributes.
    kwargs : dict
        Additional keyword arguments for initialization.
        Notably, "coords".
    """
    _name = 'count2'

    def __init__(self, counts=None, norm=None, attrs=None, **kwargs):
        self.__pre_init__(attrs=attrs, **kwargs)
        if norm is None: norm = my_ones_like(counts)
        self._values_names = ['normalized_counts', 'norm']
        self._update(counts=counts, norm=norm)
        _check_data_names(self)
        _check_data_shapes(self)

    def _binweight(self, name=None):
        # weight, normalized
        if name is None or name == 'normalized_counts':
            return False, False
        if name == 'norm':
            return False, True  # not normalized to avoid cases where weight is 0
        return self.normalized_counts, True

    @classmethod
    def _sumweight(cls, observables, name, weights=None):
        input_weights = True
        if weights is None:
            weights = [observable.values('norm') for observable in observables]
            input_weights = False
        if name is None or name in ['normalized_counts']:
            sumweights = sum(weights)
            return [weight / sumweights for weight in weights]
        if name in observables[0]._coords_names:
            sumweights = sum(weights)
            axis = list(range(sumweights.ndim))
            del axis[observables[0]._coords_names.index(name)]
            axis = tuple(axis)
            return [weight.sum(axis=axis) / sumweights.sum(axis) for weight in weights]
        if name in ['norm']:
            if input_weights:
                sumweights = sum(weights)
                return [weight / sumweights for weight in weights]
            return [1] * len(observables)  # just sum norm
        raise ValueError(f'{name} weights not implemented')

    def _update(self, **kwargs):
        if 'value' in kwargs:
            kwargs['normalized_counts'] = kwargs.pop('value')
        require_recompute = ['counts', 'norm']
        if set(kwargs) & set(require_recompute):
            if 'normalized_counts' in self._data:
                self._data['counts'] = self._data.pop('normalized_counts') * self._data['norm']
            self._data.update(kwargs)
            if 'normalized_counts' not in self._data:
                self._data['normalized_counts'] = self._data.pop('counts') / self._data['norm']
        else:
            self._data.update(kwargs)
        if 'norm' in kwargs:
            self._data['norm'] = self._data['norm'] * my_ones_like(self._data['normalized_counts'])

    def values(self, name=0):
        if name == 'counts':
            return self.normalized_counts * self.norm
        return ObservableLeaf.values(self, name=name)


def _nan_to_zero(array):
    return np.where(np.isnan(array), 0., array)


@register_type
class Count2Jackknife(LeafLikeObservableTree):
    """
    Container for jackknife pair counts.

    Stores pair counts for all jackknife realizations, including cross-pairs, and provides methods for jackknife corrections and covariance estimation.

    Parameters
    ----------
    ii_counts : dict
        Dictionary of pair counts for each jackknife realization (auto-pairs).
    ij_counts : dict
        Dictionary of pair counts for each jackknife realization (cross-pairs: i-j).
    ji_counts : dict
        Dictionary of pair counts for each jackknife realization (cross-pairs: j-i).
    realizations : list, optional
        List of realization labels (default: keys of `ii_counts`).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'count2_jackknife'

    def __init__(self, ii_counts, ij_counts, ji_counts, realizations=None, attrs=None):
        if realizations is None:
            realizations = list(ii_counts)
        assert set(ji_counts) == set(ij_counts) == set(ii_counts)
        counts = [ii_counts[real] for real in realizations]
        counts += [ij_counts[real] for real in realizations]
        counts += [ji_counts[real] for real in realizations]
        cross = ['ii'] * len(ii_counts) + ['ij'] * len(ij_counts) + ['ji'] * len(ji_counts)
        realizations = realizations * 3
        super().__init__(counts, attrs=attrs, cross=cross, realization=realizations)

    def value(self, return_type='nparray'):
        """
        Return the pair count value.

        Parameters
        ----------
        return_type : str, None, optional
            If 'nparray', return a numpy array.
            If ``None``, return a :class:`Count2` instance.

        Returns
        -------
        estimator : array, Count2
            Pair counts.
        """
        value = Count2.value(self)
        if return_type is None:
            for count in self.get(cross='ii'): break
            count = count.clone(counts=self.values('normalized_counts') * self.values('norm'), norm=self.values('norm'), **self.coords(), meta=dict(self._meta))
            return count
        return value

    def values(self, *args, **kwargs):
        """Pair count values: 'normalized_counts' and 'norm'."""
        return Count2.values(self, *args, **kwargs)

    def coords(self, *args, **kwargs):
        """Pair count coordinates."""
        return Count2.coords(self, *args, **kwargs)

    def __getattr__(self, name):
        if name in ['_data']:
            self._set_data()
            return self._data
        if name in self._values_names + self._coords_names:
            return ObservableLeaf.__getattr__(self, name)
        return super().__getattr__(name)

    def _set_data(self):
        # Set global :attr:`counts`, :attr:`norm` based on all jackknife realizations
        # Deleted after each select
        self._data = {}
        for name in ['counts', 'norm']:
            self._data[name] = sum(count.values(name) for count in self.get(cross='ii'))\
                             + sum(count.values(name) for count in self.get(cross='ij'))
        dcounts = self._data.pop('counts')
        self._data['normalized_counts'] = dcounts / self._data['norm']

        for iaxis, axis in enumerate(self._coords_names):
            reduce_axis = tuple(iax for iax in range(len(self._coords_names)) if iax != iaxis)
            self._data[axis] = sum(_nan_to_zero(count.coords(axis)) * count.values('counts').sum(axis=reduce_axis) for count in self.get(cross='ii')) \
                             + sum(_nan_to_zero(count.coords(axis)) * count.values('counts').sum(axis=reduce_axis) for count in self.get(cross='ij'))
            with np.errstate(divide='ignore', invalid='ignore'):
                self._data[axis] /= dcounts.sum(axis=reduce_axis)
        for name in ['size1', 'size2']:
            if name in self._branches[0]._attrs:
                self._attrs[name] = sum(count._attrs[name] for count in self.get(cross='ii'))

    @property
    def realizations(self):
        return [ireal for ireal, cross in zip(self._labels['realization'], self._labels['cross']) if cross == 'ii']

    @property
    def nrealizations(self):
        """Number of realizations."""
        return len(self.realizations)

    def realization(self, ii, correction='mohammad21'):
        """
        Return jackknife realization ``ii``.

        Parameters
        ----------
        ii : int
            Label of jackknife realization.
        correction : str, default='mohammad21'
            Correction to apply to computed counts.
            If ``None``, no correction is applied.
            Else, if "mohammad21", rescale cross-pairs by factor eq. 27 in arXiv:2109.07071.
            Else, rescale cross-pairs by provided correction factor.

        Returns
        -------
        counts : Count2
            Pair counts for realization ``ii``.
        """
        alpha = 1.
        if isinstance(correction, str):
            if correction == 'mohammad21':
                # arXiv https://arxiv.org/pdf/2109.07071.pdf eq. 27
                alpha = self.nrealizations / (2. + np.sqrt(2) * (self.nrealizations - 1))
            else:
                raise ValueError('unknown jackknife correction {}'.format(correction))
        elif correction is not None:
            alpha = float(correction)
        counts = self.get(realization=ii, cross='ii').copy()
        counts.attrs.clear()
        for name in ['counts', 'norm']:
            counts._data[name] = self.values(name) - self.get(realization=ii, cross='ii').values(name)\
                                 - alpha * (self.get(realization=ii, cross='ij').values(name) + self.get(realization=ii, cross='ji').values(name))
        dcounts = counts._data.pop('counts')
        counts._data['normalized_counts'] = dcounts / counts._data['norm']
        for iaxis, axis in enumerate(self._coords_names):
            reduce_axis = tuple(iax for iax in range(len(self._coords_names)) if iax != iaxis)
            counts._data[axis] = _nan_to_zero(self.coords(axis=axis)) * self.values('counts').sum(axis=reduce_axis) \
                                - _nan_to_zero(self.get(realization=ii, cross='ii').coords(axis)) * self.get(realization=ii, cross='ii').values('counts').sum(axis=reduce_axis)\
                                - alpha * (_nan_to_zero(self.get(realization=ii, cross='ij').coords(axis)) * self.get(realization=ii, cross='ij').values('counts').sum(axis=reduce_axis)\
                                         + _nan_to_zero(self.get(realization=ii, cross='ji').coords(axis)) * self.get(realization=ii, cross='ji').values('counts').sum(axis=reduce_axis))
            with np.errstate(divide='ignore', invalid='ignore'):
                counts._data[axis] /= dcounts.sum(axis=reduce_axis)
                # The above may lead to rounding errors
                # such that seps may be non-zero even if counts is zero.
                mask = np.any(dcounts != 0, axis=reduce_axis)  # if ncounts / counts computed, good indicator of whether pairs exist or not
                # For more robustness we restrict to those separations which lie in between the lower and upper edges
                mask &= (counts._data[axis] >= self.edges(axis=axis)[..., 0]) & (counts._data[axis] <= self.edges(axis=axis)[..., 1])
                counts._data[axis][~mask] = np.nan
        for name in ['size1', 'size2']:
            if name in self._attrs:
                counts._attrs[name] = self._attrs[name] - self.get(realization=ii, cross='ii')._attrs[name]
        return counts

    def cov(self, return_type='nparray', **kwargs):
        """
        Return jackknife covariance (of flattened counts).

        Parameters
        ----------
        kwargs : dict
            Optional arguments for :meth:`realization`.

        Returns
        -------
        covariance : array
            Covariance matrix.
        """
        realizations = [self.realization(ii, **kwargs) for ii in self.realizations]
        cov = (len(realizations) - 1) * np.cov([realization.value().ravel() for realization in realizations], rowvar=False, ddof=0)
        cov = np.atleast_2d(cov)
        if return_type is None:
            mean = realizations[0].mean(realizations)
            return CovarianceMatrix(observable=mean, value=cov)
        return cov


Count2Like = Count2 | Count2Jackknife


def _get_project_mode(estimator, mode=None, **kwargs):
    # Return projection mode depending on provided arguments
    if 'ell' in kwargs:
        kwargs['ells'] = kwargs.pop('ell')
    if mode is None:
        if 'ells' in kwargs:
            mode = 'poles'
        elif 'wedges' in kwargs:
            mode = 'wedges'
        elif list(estimator.coords()) == ['rp', 'pi']:
            mode = 'wp'
        else:
            mode = 'binned'
            if isinstance(estimator.get(estimator.count_names[0]), Count2Poles):
                mode = 'poles'
    else:
        assert isinstance(mode, str)
        mode = mode.lower()
    return mode, kwargs


@register_type
class Count2Pole(Count2):
    """
    Container for pair count pole.

    Stores binned pair counts and normalization for correlation function estimation.

    Parameters
    ----------
    counts : array-like
        Raw pair counts for each bin.
    norm : array-like, optional
        Normalization factor (default: ones).
    attrs : dict, optional
        Additional attributes.
    kwargs : dict
        Additional keyword arguments for initialization.
        Notably, "coords".
    """
    _name = 'count2_pole'

    def __init__(self, counts=None, norm=None, attrs=None, ell=None, **kwargs):
        super().__init__(counts=counts, norm=norm, attrs=attrs, **kwargs)
        if ell is not None:
            self._meta['ell'] = int(ell)


@register_type
class Count2Poles(LeafLikeObservableTree):
    r"""
    Container for multiple pair poles :math:`C_{\ell}`.

    Stores a collection of `Count2Pole` objects for different multipole orders :math:`\ell`.

    Parameters
    ----------
    poles : list of Count2Pole
        List of count multipole objects.
    ells : list of int or tuples, optional
        Multipole orders :math:`\ell` for each pole (default: inferred from `poles`).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'count2_poles'

    def __init__(self, poles, ells=None, attrs=None):
        """Initialize multipoles."""
        if ells is None: ells = [pole.ell for pole in poles]
        super().__init__(poles, ells=ells, attrs=attrs)

    def coords(self, *args, **kwargs):
        """
        Get coordinate array(s).

        Parameters
        ----------
        axis : str or int, optional
            Name or index of coordinate.

        Returns
        -------
        coords : array or dict
        """
        return self.get(0).coords(*args, **kwargs)

    def value(self, concatenate=True, nested=False):
        return ObservableTree.value(self, concatenate=concatenate, nested=nested)


@register_type
class Count2PoleJackknife(Count2Jackknife):

    _name = 'count2_pole_jackknife'

    def __init__(self, ii_counts, ij_counts, ji_counts, realizations=None, attrs=None):
        super().__init__(ii_counts, ij_counts, ji_counts, realizations=realizations, attrs=attrs)
        for count in self.get(cross='ii'): break
        for name in ['ell']:
            if name in count._meta:
                self._meta[name] = count._meta[name]


@register_type
class Count2PolesJackknife(LeafLikeObservableTree):
    """
    Container for jackknife multiplole pair counts.
    """
    _name = 'count2_poles_jackknife'

    def __init__(self, ii_counts, ij_counts, ji_counts, realizations=None, attrs=None):
        """Initialize multipoles."""
        if realizations is None:
            realizations = list(ii_counts)
        assert set(ji_counts) == set(ij_counts) == set(ii_counts)
        ells = ii_counts[realizations[0]].ells
        poles = []
        for ell in ells:
            _ii_counts = {real: ii_counts[real].get(ell) for real in realizations}
            _ij_counts = {real: ij_counts[real].get(ell) for real in realizations}
            _ji_counts = {real: ji_counts[real].get(ell) for real in realizations}
            poles.append(Count2PoleJackknife(_ii_counts, _ij_counts, _ji_counts, realizations=realizations, attrs=attrs))
        super().__init__(poles, ells=ells, attrs=attrs)

    def coords(self, *args, **kwargs):
        """
        Get coordinate array(s).

        Parameters
        ----------
        axis : str or int, optional
            Name or index of coordinate.

        Returns
        -------
        coords : array or dict
        """
        return self.get(0).coords(*args, **kwargs)

    def value(self, return_type='nparray', **kwargs):
        """
        Return the pair count value.

        Parameters
        ----------
        return_type : str, None, optional
            If 'nparray', return a numpy array.
            If ``None``, return a :class:`Count2Poles` instance.

        Returns
        -------
        estimator : array, Count2Poles
            Pair counts.
        """
        count = Count2Poles([pole.value(return_type=None) for pole in self._branches], ells=self.ells, attrs=self.attrs)
        if return_type is None:
            return count
        return count.value(**kwargs)

    @property
    def realizations(self):
        return self._branches[0].realizations

    @property
    def nrealizations(self):
        """Number of realizations."""
        return len(self.realizations)

    def realization(self, ii, correction='mohammad21'):
        poles = [pole.realization(ii, correction=correction) for pole in self._branches]
        return Count2Poles(poles, ells=self.ells, attrs=self.attrs)

    def cov(self, return_type='nparray', **kwargs):
        """
        Return jackknife covariance (of flattened counts).

        Parameters
        ----------
        kwargs : dict
            Optional arguments for :meth:`realization`.

        Returns
        -------
        covariance : array
            Covariance matrix.
        """
        return Count2Jackknife.cov(return_type=return_type, **kwargs)


Count2PoleLike = Count2Pole | Count2PoleJackknife
Count2PolesLike = Count2Poles | Count2PolesJackknife


@register_type
class Count2Correlation(LeafLikeObservableTree):
    """
    Correlation function estimator for two-point statistics.

    Supports Landy-Szalay and natural estimators, with or without shifted/random pairs.

    Parameters
    ----------
    estimator : str, optional
        Estimator type ('landyszalay' or 'natural'). Default is 'landyszalay'.
        One can also provide directly the formula, e.g. 'DD / RR'.
        In this case, ``kwargs`` should provide the pair counts.
    attrs : dict, optional
        Additional attributes.
    **kwargs : dict
        Pair count observables, e.g. DD, RR, DR, RD, DS, SD, SS.
    """

    _name = 'count2_correlation'

    def __init__(self, estimator='landyszalay', attrs=None, meta=None, **kwargs):
        with_shifted = any('S' in key for key in kwargs)
        if estimator == 'landyszalay':
            count_names = ['DD', 'RR']
            if with_shifted: count_names += ['DS', 'SD', 'SS']
            else: count_names += ['DR', 'RD']
        elif estimator == 'natural':
            count_names = ['DD', 'RR']
            if with_shifted: count_names += ['SS']
        else:
            import ast

            def extract_variables(expr):
                tree = ast.parse(expr, mode='eval')
                return [node.id for node in ast.walk(tree) if isinstance(node, ast.Name)]

            count_names = extract_variables(estimator)
            assert set(count_names) == set(kwargs), f'count names in {estimator} are {count_names}, but {list(kwargs)} are provided'
            count_names = list(kwargs)

        super().__init__([kwargs[count_name] for count_name in count_names], count_names=count_names,
                         meta=dict(estimator=estimator, **(meta or {})), attrs=attrs)

    def coords(self, *args, **kwargs):
        """
        Get coordinate array(s).

        Parameters
        ----------
        axis : str or int, optional
            Name or index of coordinate.

        Returns
        -------
        coords : array or dict
        """
        return self.get('RR' if self.estimator in ['landyszalay', 'natural'] else self.count_names[0]).coords(*args, **kwargs)

    def value(self):
        """
        Return the correlation function value.

        Returns
        -------
        estimator : array
        """
        def divide_RR(corr):
            RR = self.get('RR')
            if isinstance(RR, Count2PolesLike):
                RR0 = RR.get(0).value()
                RRbar = {ell: RR.get(ell).value() / RR0 for ell in RR.ells}
                matrix = build_edge_matrix2(RR.ells, RRbar)
                # New shape (len(ells), len(s))
                corr = corr.reshape(matrix.shape[1:]) / RR0
                matrix = np.moveaxis(matrix, (0, 1), (-2, -1))
                rhs = np.moveaxis(corr, 0, -1)
                toret = np.linalg.solve(matrix, rhs[..., None])[..., 0]
                return np.moveaxis(toret, -1, 0)
            return corr / RR.value()

        if self.estimator == 'landyszalay':
            scount_name = 'S' if any('S' in name for name in self.count_names) else 'R'
            signs = {'DD': 1., 'DR': -1., 'RD': -1., 'RR': 1.}
            signs = {name.replace('R', scount_name): sign for name, sign in signs.items()}
            corr = sum(signs[name] * self.get(name).value() for name in signs)
            value = divide_RR(corr)
        elif self.estimator == 'natural':
            scount_name = 'S' if any('S' in name for name in self.count_names) else 'R'
            corr = self.get('DD').value() - self.get(scount_name * 2).value()
            value = divide_RR(corr)
        else:
            state = {name: self.get(name).value() for name in self.count_names}
            value = eval(self.estimator, {}, state)
        return value

    def project(self, mode=None, **kwargs):
        """
        Project the correlation function onto multipoles, wedges, or bins in radial separation.

        Parameters
        ----------
        mode : str, optional
            Projection mode ('poles', 'wedges', 'wp'). If None, inferred from kwargs.
        ells : list of int, or a single int, optional
            Order(s) of Legendre polynomials to project onto (default is ``[0, 2, 4]``).
        wedges : list of pairs, or a single pair, optional
            :math:`mu`-edges (min, max) of each wedge, e.g. the default value [(-1., -2. / 3), (-2. / 3, -1. / 3), (-1. / 3, 0.), (0., 1. / 3), (1. / 3, 2. / 3), (2. / 3, 1.)],
            or :math:`mu`-edges (min, max) of a single wedge, e.g. (-0.5, 0.5).
        ignore_nan : bool, optional
            If ``True``, ignore NaN values in the correlation function during integration (default is ``False``).
        kw_window : dict, optional
            Optional arguments for window matrix calculation:
            - 'RR': :class:`Count2` instance with finer `s`-binning, to override ``estimator.get('RR')``
            - 'resolution' (default=1): number of evaluation points per RR-bin.
            If provided, also returns the window matrix for convolving theory.

        Returns
        -------
        poles_wedges_or_wp : Count2CorrelationPole, Count2CorrelationPoles, Count2CorrelationWedge, Count2CorrelationWedges, Count2CorrelationWp
            Correlation function multipoles or wedges or projected correlation function.
        window : WindowMatrix, optional
            Window matrix for convolving theory (returned if ``kw_window`` is provided).
        """
        mode, kwargs = _get_project_mode(self, mode=mode, **kwargs)
        if mode == 'poles':
            RR = self.get('RR')
            if isinstance(RR, Count2PolesLike):
                coords, edges = RR.coords(), RR.edges()
                edges = {_edges_name(name): edges for name, edges in edges.items()}
                ells = kwargs.get('ells', None)
                if ells is None:
                    ells = RR.ells
                isscalar = np.ndim(ells) == 0
                if isscalar: ells = [ells]
                ills = [RR.ells.index(ell) for ell in ells]
                RR0 = RR.get(0)
                norm = self.get('DD').get(0).values('norm')
                value = self.value()
                poles = []
                for ill, ell in zip(ills, ells):
                    pole = Count2CorrelationPole(**coords, **edges, value=value[ill], RR0=RR0.value(),
                                                    norm=norm, ell=ell, attrs=self.attrs)
                    poles.append(pole)
                return Count2CorrelationPoles(poles)
            return _project_to_poles(self, **kwargs)
        if mode == 'wedges':
            return _project_to_wedges(self, **kwargs)
        if mode == 'wp':
            return _project_to_wp(self, **kwargs)
        if mode == 'binned':
            norm = self.get('DD').values('norm')
            coords = self.coords()
            edges = {_edges_name(axis): edges for axis, edges in self.edges().items()}
            return Count2CorrelationBinned(**coords, **edges, value=self.value(), RR0=self.get('RR').value(),
                                           norm=norm, attrs=self.attrs, coords=list(coords))
        raise NotImplementedError(f'could not project correlation function with {mode}')

    @classmethod
    def _sumweight(cls, observables, name, weights=None):
        # weights to be applied to the leaves (Count2)

        def get_count(observable):
            count = observable.get(observable.count_names[0])
            if isinstance(count, Count2PolesLike):
                return count.get(0)
            return count

        input_weights = True
        if weights is None:
            # First is presumably DD
            weights = [get_count(observable).values('norm') for observable in observables]
            input_weights = False
        if name is None or name in ['normalized_counts']:
            sumweights = sum(weights)
            return [weight / sumweights for weight in weights]
        if name in observables[0]._coords_names:
            sumweights = sum(weights)
            axis = list(range(sumweights.ndim))
            del axis[observables[0]._coords_names.index(name)]
            axis = tuple(axis)
            return [weight.sum(axis=axis) / sumweights.sum(axis) for weight in weights]
        if name in ['norm']:
            if input_weights:
                sumweights = sum(weights)
                return [weight / sumweights for weight in weights]
            return [1] * len(observables)  # just sum norm
        raise ValueError(f'{name} weights not implemented')

    @classmethod
    def mean(cls, *args, **kwargs):
        raise NotImplementedError('mean not defined')


@register_type
class Count2JackknifeCorrelation(Count2Correlation):
    """
    Correlation function estimator for two-point statistics, with jackknife realizations.

    Parameters
    ----------
    estimator : str, optional
        Estimator type ('landyszalay' or 'natural'). Default is 'landyszalay'.
    attrs : dict, optional
        Additional attributes.
    kwargs : dict
        Pair count observables, e.g. DD, RR, DR, RD, DS, SD, SS.

    Attributes
    ----------
    realizations : list
        List of (unique) realizations.
    """
    _name = 'count2_jackknife_correlation'

    @property
    def realizations(self):
        """List of jackknife realizations."""
        return self.get('RR').realizations

    @property
    def nrealizations(self):
        """Number of jackknife realizations."""
        return self.get('RR').nrealizations

    def realization(self, ii, **kwargs):
        """
        Return jackknife realization ``ii``.

        Parameters
        ----------
        ii : int
            Label of jackknife realization.
        kwargs : dict
            Optional arguments for :meth:`Count2JackknifeCorrelation.realization`.

        Returns
        -------
        estimator : Count2Correlation
            Two-point estimator for realization ``ii``.
        """
        kw = {name: self.get(name).realization(ii, **kwargs) for name in self.count_names}
        return Count2Correlation(**kw, estimator=self.estimator, attrs=self.attrs)

    @classmethod
    def sum(cls, observables, weights=None):
        """
        Sum multiple jackknife correlations (e.g. NGC and SGC); jackknife regions with the same label are merged.
        The raw counts and norms of each input are rescaled by a constant factor (leaving its normalized counts unchanged),
        such that the total (summed over regions) matches :meth:`Count2Correlation.sum` of the totals.
        Weighting each region by the total weights instead would mix the region normalizations of different inputs.
        """
        wcounts = Count2Correlation._sumweight(observables, 'normalized_counts', weights=weights)
        wnorm = Count2Correlation._sumweight(observables, 'norm', weights=weights)

        def combine(counts):
            # counts: one Count2Jackknife per input
            norms = [count.values('norm') for count in counts]
            norm = sum(wn * n for wn, n in zip(wnorm, norms))
            scaled = []
            for count, wc, n in zip(counts, wcounts, norms):
                alpha = wc * norm / n  # sum of alpha * n is norm; total normalized counts then wc * count.values('normalized_counts')
                scaled.append(tree_map(lambda leaf, alpha=alpha: leaf.clone(counts=alpha * leaf.values('counts'), norm=alpha * leaf.values('norm')),
                                       count, is_leaf='input_not_leaf'))
            return counts[0].sum(scaled)  # weights of leaf norms: sum of raw counts and norms

        # Count2Jackknife, or Count2PoleJackknife within Count2PolesJackknife
        return tree_map(combine, observables, is_leaf=lambda branch: isinstance(branch, Count2Jackknife))

    def value(self, return_type='nparray'):
        """
        Return the correlation function value.

        Parameters
        ----------
        return_type : str, None, optional
            If 'nparray', return a numpy array.
            If ``None``, return a :class:`Count2Correlation` instance.

        Returns
        -------
        estimator : array, Count2Correlation
            Two-point estimator.
        """
        value = super().value()
        if return_type is None:
            kw = {name: self.get(name).value(return_type=None) for name in self.count_names}
            return Count2Correlation(**kw, estimator=self.estimator, attrs=self.attrs)
        return value

    def project(self, mode=None, **kwargs):
        """
        Project the correlation function onto multipoles, wedges, or bins in radial separation.

        Parameters
        ----------
        mode : str, optional
            Projection mode ('poles', 'wedges', 'wp'). If None, inferred from kwargs.
        ells : list of int, or a single int, optional
            Order(s) of Legendre polynomials to project onto (default is ``[0, 2, 4]``).
        wedges : list of pairs, or a single pair, optional
            :math:`mu`-edges (min, max) of each wedge, e.g. the default value [(-1., -2. / 3), (-2. / 3, -1. / 3), (-1. / 3, 0.), (0., 1. / 3), (1. / 3, 2. / 3), (2. / 3, 1.)],
            or :math:`mu`-edges (min, max) of a single wedge, e.g. (-0.5, 0.5).
        ignore_nan : bool, optional
            If ``True``, ignore NaN values in the correlation function during integration (default is ``False``).
        kw_window : dict, optional
            Optional arguments for window matrix calculation:
            - 'RR': :class:`Count2` instance with finer `s`-binning, to override ``estimator.get('RR')``
            - 'resolution' (default=1): number of evaluation points per RR-bin.
            If provided, also returns the window matrix for convolving theory.
        kw_covariance : dict, optional
            Optional arguments for jackknife covariance estimation (if input :class:`Count2JackknifeCorrelation`).
            If provided, also returns the covariance matrix of the multipoles/wedges/projected correlation function.

        Returns
        -------
        poles_wedges_or_wp : Count2CorrelationPole, Count2CorrelationPoles, Count2CorrelationWedge, Count2CorrelationWedges, Count2CorrelationWp
            Correlation function multipoles or wedges or projected correlation function.
        covariance : CovarianceMatrix, optional
            Covariance matrix of the multipoles (returned if ``kw_covariance`` is provided).
        window : WindowMatrix, optional
            Window matrix for convolving theory (returned if ``kw_window`` is provided).
        """
        correlation = self.value(return_type=None)
        kw_covariance = kwargs.pop('kw_covariance', None)
        mean_and_window = correlation.project(mode=mode, **kwargs)
        if kw_covariance is None:
            return mean_and_window
        kwargs.pop('kw_window', None)
        realizations = [self.realization(ii, **kw_covariance).project(mode=mode, **kwargs) for ii in self.realizations]
        cov = (len(realizations) - 1) * np.cov([realization.value().ravel() for realization in realizations], rowvar=False, ddof=0)
        cov = np.atleast_2d(cov)
        mean = realizations[0].mean(realizations)
        cov = CovarianceMatrix(observable=mean, value=cov)
        if not isinstance(mean_and_window, tuple):
            mean_and_window = (mean_and_window,)
        return mean_and_window[:1] + (cov,) + mean_and_window[1:]

    def cov(self, return_type='nparray', **kwargs):
        """
        Return the correlation function covariance.

        Parameters
        ----------
        return_type : str, None, optional
            If 'nparray', return a numpy array.
            If ``None``, return a :class:`CovarianceMatrix` instance.

        kwargs : dict
            Optional arguments for :meth:`Count2JackknifeCorrelation.realization`.

        Returns
        -------
        covariance : array, CovarianceMatrix
        """
        realizations = [self.realization(ii, **kwargs) for ii in self.realizations]
        cov = (len(realizations) - 1) * np.cov([realization.value().ravel() for realization in realizations], rowvar=False, ddof=0)
        cov = np.atleast_2d(cov)
        if return_type is None:
            mean = realizations[0].mean(realizations)
            return CovarianceMatrix(observable=mean, value=cov)
        return cov


def _matrix_lininterp(xout, xin):
    # Matrix for linear interpolation
    toret = np.zeros((len(xout), len(xin)), dtype='f8')
    for iout, xout in enumerate(xout):
        iin = np.searchsorted(xin, xout, side='right') - 1
        if 0 <= iin < len(xin) - 1:
            frac = (xout - xin[iin]) / (xin[iin + 1] - xin[iin])
            toret[iout, iin] = 1. - frac
            toret[iout, iin + 1] = frac
        elif np.isclose(xout, xin[-1]):
            toret[iout, iin] = 1.
    return toret


def _matrix_bininteg(list_edges, resolution=1):
    r"""
    Build a window matrix for binning in the continuous limit.

    This implements the integral of the theory :math:`f`, :math:`\int dx\, x^2 f(x) / \int dx\, x^2`, over each bin.

    Parameters
    ----------
    list_edges : list of array-like
        List of output bin edges for each axis (e.g., separation, k, etc.).
    resolution : int, default=1
        Number of evaluation points per bin for the integral (higher = more accurate).

    Returns
    -------
    xin : ndarray
        Input theory coordinates (e.g., bin centers).
    edgesin : ndarray
        Input theory bin edges.
    full_matrix : ndarray
        Window matrix mapping theory to binned observable.
    """
    resolution = int(resolution)
    if resolution <= 0:
        raise ValueError('resolution must be a strictly positive integer')
    if not isinstance(list_edges, (tuple, list)):
        list_edges = [list_edges]
    list_edges = list(list_edges)
    for i, edges in enumerate(list_edges):
        edges = np.asarray(edges)
        if edges.ndim != 2 or edges.shape[1] != 2:
            raise ValueError("Each entry of list_edges must have shape (nbins, 2)")
        list_edges[i] = edges
    step = min(np.diff(edges, axis=-1).min() for edges in list_edges) / resolution
    start, stop = min(np.min(edges) for edges in list_edges), max(np.max(edges) for edges in list_edges)
    edgesin = np.arange(start, stop + step / 2., step)
    edgesin = np.column_stack([edgesin[:-1], edgesin[1:]])
    xin = 3. / 4. * (edgesin[..., 1]**4 - edgesin[..., 0]**4) / (edgesin[..., 1]**3 - edgesin[..., 0]**3)

    matrices = []
    for edges in list_edges:
        x, w = [], []
        for ibin, limit in enumerate(edges):
            edge = np.linspace(*limit, resolution + 1)
            #x.append((edge[1:] + edge[:-1]) / 2.)
            x.append(3. / 4. * (edge[1:]**4 - edge[:-1]**4) / (edge[1:]**3 - edge[:-1]**3))
            row = np.zeros(len(edges) * resolution, dtype='f8')
            tmp = edge[1:]**3 - edge[:-1]**3
            row[ibin * resolution:(ibin + 1) * resolution] = tmp / tmp.sum()
            w.append(row)
        matrices.append(np.array(w).dot(_matrix_lininterp(np.concatenate(x), xin)))  # linear interpolation * integration weights
    full_matrix = []
    for i, mat in enumerate(matrices):
        row = []
        for iin, _ in enumerate(matrices):
            if i == iin:
                row.append(mat)
            else:
                row.append(np.zeros_like(mat))
        full_matrix.append(row)
    full_matrix = np.block(full_matrix)
    return xin, edgesin, full_matrix


def _window_matrix_RR(counts, sedges, muedges, out_sedges, ells=(0, 2, 4), out_ells=(0, 2, 4),
                      kind='RR/RR', resolution=1):
    r"""
    Construct the window matrix for binning a theoretical correlation function onto observed bins.

    Parameters
    ----------
    counts : ndarray
        2D array of RR (random-random) weighted pair counts, shape ``(len(sedges), len(muedges))``.
        Used to weight the window matrix according to the survey geometry.
    sedges : array-like
        Bin edges for separation :math:`s` corresponding to `counts`.
    muedges : array-like
        Bin edges for angle :math:`\mu` corresponding to `counts`.
    out_sedges : list
        List of output :math:`s`-edges (observable bins).
    ells : tuple of int, optional
        Input theory multipoles :math:`\ell` (default is ``(0, 2, 4)``).
    out_ells : tuple of int, optional
        Output observable multipoles :math:`\ell` (default is ``(0, 2, 4)``).
    kind : str, optional
        Kind of window matrix to compute.
        'RR/RR', apply weights from RR pair counts both in numerator and denominator
        (such that the window matrix is essentially a rebinning matrix).
        'RR', apply weights from RR pair counts only in numerator.
    resolution : int, optional
        Number of evaluation points per ``sedges`` bin for the integral (higher values yield more accurate integration).

    Returns
    -------
    sin : ndarray
        Array of input theory coordinates (typically bin centers for :math:`s`).
    edgesin : ndarray
        Array of input theory bin edges.
    full_matrix : ndarray
        Window matrix mapping theory multipoles to observed binned multipoles.
        Shape depends on the number of output bins and multipoles.
    """
    from scipy import special
    sin, edgesin, binmatrix = _matrix_bininteg(sedges, resolution=resolution)  # binmatrix shape (len(sedges), len(edgesin))
    full_matrix, idxin = [], []
    if not isinstance(out_sedges, (tuple, list)): out_sedges = [out_sedges] * len(out_ells)
    for ellout, out_sedges in zip(out_ells, out_sedges):
        mask = (sedges[None, ..., 0] >= out_sedges[:, None, ..., 0]) & (sedges[None, ..., 1] <= out_sedges[:, None, ..., 1])
        row = []
        for ellin in ells:
            integ = (special.legendre(ellout) * special.legendre(ellin)).integ()
            diff_mu_leg = np.diff(integ(muedges), axis=-1)[..., 0]
            diff_mu = np.diff(muedges, axis=-1)[..., 0]
            volume = 4. / 3. * np.pi * (edgesin[:, 1]**3 - edgesin[:, 0]**3)
            matrix = np.zeros_like(mask, dtype='f8')
            #print(idx)
            for iout in range(matrix.shape[0]):
                idx = np.flatnonzero(mask[iout])  # theory sedges bins contributing to observable s bin
                count = counts[idx]
                if kind == 'RR/RR':
                    count_mu = np.sum(count, axis=0)  # sum over theory s bins
                    mask_nonzero = count_mu != 0.
                    count_mu[~mask_nonzero] = 1.
                    tmp = count / count_mu
                    # Integration over mu
                    tmp = np.sum(tmp * mask_nonzero * diff_mu_leg, axis=-1) / np.sum(mask_nonzero * diff_mu)  # normalization of mu-integral over non-empty s-rebinned RR(s, mu) bins
                elif kind == 'RR':
                    tmp = np.sum(count * diff_mu_leg / diff_mu, axis=-1) / volume[idx]
                matrix[iout, idx] = (2. * ellout + 1.) * tmp
            matrix = matrix.dot(binmatrix)
            row.append(matrix)
        full_matrix.append(row)
        idxin.append(np.any([np.any(matrix != 0, axis=0) for matrix in row], axis=0))  # all sin for which wmatrix != 0
    idxin = np.any(idxin, axis=0)
    # Let's remove useless sin
    sin, edgesin = sin[idxin], edgesin[idxin]
    full_matrix = [[matrix[:, idxin] for matrix in row] for row in full_matrix]
    full_matrix = np.block(full_matrix)
    return sin, edgesin, full_matrix


def compute_RR2_window(RR, edges=None, ells=(0, 2, 4), ellsin=(0, 2, 4), kind='RR/RR', norm=1., resolution=1):
    r"""
    Compute the window matrix from RR pair counts.

    Parameters
    ----------
    RR : Count2
        Random-random pair counts.
    edges : dict, optional
        Optional edges for 's' and 'mu' to override ``RR.edges()``.
    ells : tuple of int, optional
        Input theory multipoles :math:`\ell` (default is ``(0, 2, 4)``).
    kind : str, optional
        Kind of window matrix to compute.
        'RR/RR', apply weights from RR pair counts both in numerator and denominator
        (such that the window matrix is essentially a rebinning matrix).
        'RR', apply weights from RR pair counts only in numerator.
    norm : array-like, optional
        Normalization factor (default: ones).
    resolution : int, optional
        Number of evaluation points per ``sedges`` bin for the integral (higher values yield more accurate integration).

    Returns
    -------
    window : WindowMatrix
        Window matrix mapping theory multipoles to observed binned multipoles.
        Shape depends on the number of output bins and multipoles.
    """
    if not isinstance(edges, (tuple, list)): edges = [edges] * len(ells)
    sin, edgesin, window = _window_matrix_RR(RR.value(), RR.edges('s'), RR.edges('mu'), edges, ells=ellsin, out_ells=ells, kind=kind, resolution=resolution)
    theory = Count2CorrelationPoles([Count2CorrelationPole(s=sin, s_edges=edgesin, value=np.zeros_like(sin), ell=ell) for ell in ellsin])
    s = [np.mean(edges, axis=-1) for edges in edges]
    observable = Count2CorrelationPoles([Count2CorrelationPole(s=s, s_edges=edges, value=np.zeros_like(s),
                                                               RR0=RR.select(s=edges).value().sum(axis=-1),
                                                               norm=norm * np.ones_like(s),
                                                               ell=ell) for ell, s, edges in zip(ells, s, edges)])
    return WindowMatrix(value=window, observable=observable, theory=theory)


def _project_to_poles(estimator, ells=None, ignore_nan=False, kw_window=None):
    r"""
    Project a two-dimensional correlation function :math:`\xi(s, \mu)` onto Legendre polynomial multipoles.

    This computes the multipole moments:
    :math:`\xi_\ell(s) = (2\ell + 1) / 2 \int_{-1}^{1} \xi(s, \mu) L_\ell(\mu) d\mu`
    for each separation bin :math:`s` and multipole order :math:`\ell`.

    Parameters
    ----------
    estimator : Count2Correlation, Count2JackknifeCorrelation
        Estimator for the :math:`(s, \mu)` correlation function.
    ells : list of int, or a single int, optional
        Order(s) of Legendre polynomials to project onto (default is ``[0, 2, 4]``).
    ignore_nan : bool, optional
        If ``True``, ignore NaN values in the correlation function during integration (default is ``False``).
    kw_window : dict, optional
        Optional arguments for window matrix calculation:
        - 'RR': :class:`Count2` instance with finer `s`-binning, to override ``estimator.get('RR')``
        - 'resolution' (default=1): number of evaluation points per RR-bin.
        If provided, also returns the window matrix for convolving theory.

    Returns
    -------
    poles : Count2CorrelationPole or Count2CorrelationPoles
        Correlation function multipoles.
    """
    return_window = kw_window is not None
    kw_window = dict(kw_window or {})
    from scipy import special
    assert list(estimator.coords()) == ['s', 'mu']
    if ells is None: ells = [0, 2, 4]
    assert np.ndim(ells) <= 1, 'ells should be a single int or a list of ints'
    isscalar = np.ndim(ells) == 0 # this condition is slightly preferred to np.isscalar since it also allows for 0-dim arrays
    if isscalar: ells = [ells]
    ells = list(ells)
    sedges = estimator.edges('s')
    muedges = estimator.edges('mu')
    dmu = np.diff(muedges, axis=-1)[..., 0]
    values, mask = [], []
    estimator_value, estimator_RR, estimator_norm = estimator.value(), estimator.get('RR').value(), estimator.get('DD').values('norm')
    for ell in ells:
        # \sum_{i} \xi_{i} \int_{\mu_{i}}^{\mu_{i+1}} L_{\ell}(\mu^{\prime}) d\mu^{\prime}
        poly = special.legendre(ell).integ()(muedges)
        legendre = (2 * ell + 1) * np.diff(poly, axis=-1)[..., 0]
        if ignore_nan:
            mask = []
            value, RR0, norm = (np.empty(estimator_value.shape[0], dtype=estimator_value.dtype) for i in range(3))
            for i_s, value_s in enumerate(estimator_value):
                mask_s = my_ones_like(value_s, dtype='?')
                mask_s &= ~np.isnan(value_s)
                mask.append(mask_s)
                value[i_s] = np.sum(value_s[mask_s] * legendre[mask_s], axis=-1) / np.sum(dmu[mask_s])
                RR0[i_s] = np.sum(estimator_RR[i_s, mask_s])
                norm[i_s] = np.sum(estimator_norm[i_s, mask_s])
        else:
            value = np.sum(estimator_value * legendre, axis=-1) / np.sum(dmu)
            RR0 = np.sum(estimator_RR, axis=-1)
            norm = np.sum(estimator_norm, axis=-1)

        value = Count2CorrelationPole(value=value, s=estimator.coords('s'), s_edges=sedges, ell=ell, RR0=RR0, norm=norm, attrs=estimator.attrs)
        values.append(value)
    if isscalar:
        values = values[0]
    else:
        values = Count2CorrelationPoles(values, attrs=estimator.attrs)

    toret = [values]
    if return_window:
        RR = kw_window.get('RR', None)
        if RR is None: RR = estimator.get('RR')
        window = compute_RR2_window(RR, edges=sedges, ells=kw_window.get('ells', ells),
                                    ellsin=kw_window.get('ellsin', (0, 2, 4)),
                                    norm=estimator_norm.sum(axis=-1), resolution=kw_window.get('resolution', 1))
        window = window.clone(observable=values.clone(value=np.zeros_like(values.value())))
        toret.append(window)
    return tuple(toret) if len(toret) > 1 else toret[0]


def _project_to_wedges(estimator, wedges=None, ignore_nan=False):
    r"""
    Project a two-dimensional correlation function :math:`\xi(s, \mu)` onto wedges (integrating over :math:`\mu`).

    Parameters
    ----------
    estimator : Count2Correlation
        Estimator for the :math:`(s, \mu)` correlation function.
    wedges : list of pairs, or a single pair, optional
        :math:`mu`-edges (min, max) of each wedge, e.g. the default value [(-1., -2. / 3), (-2. / 3, -1. / 3), (-1. / 3, 0.), (0., 1. / 3), (1. / 3, 2. / 3), (2. / 3, 1.)],
        or :math:`mu`-edges (min, max) of a single wedge, e.g. (-0.5, 0.5).
    ignore_nan : bool, optional
        If ``True``, ignore NaN values in the correlation function during integration (default is ``False``).

    Returns
    -------
    wedges : Count2CorrelationWedge or Count2CorrelationWedges
        Correlation function wedges.
    """
    assert list(estimator.coords()) == ['s', 'mu']
    if wedges is None: wedges = [(-1., -2. / 3), (-2. / 3, -1. / 3), (-1. / 3, 0.), (0., 1. / 3), (1. / 3, 2. / 3), (2. / 3, 1.)]
    assert np.ndim(wedges) in (1, 2) and np.shape(wedges)[-1] == 2, 'wedges should be a list of (min, max) pairs or a single (min, max) pair'
    isscalar = np.ndim(wedges) == 1 # a plain (min, max) pair represents a single wedge
    sedges = estimator.edges('s')
    muedges = estimator.edges('mu')
    mumid = np.mean(muedges, axis=-1)
    dmu = np.diff(muedges, axis=-1)[..., 0]
    values, mask = [], []
    estimator_value, estimator_RR, estimator_norm = estimator.value(), estimator.get('RR').value(), estimator.get('DD').values('norm')
    for wedge in wedges:
        mask_w = (mumid >= wedge[0]) & (mumid < wedge[1])
        mask_ws = []
        if ignore_nan:
            value, RR0, norm = (np.empty(estimator_value.shape[0], dtype=estimator_value.dtype) for i in range(3))
            for i_s, value_s in enumerate(estimator_value):
                mask_s = mask_w.copy()
                if ignore_nan: mask_s &= ~np.isnan(value_s)
                mask_ws.append(mask_s)
                value[i_s] = np.sum(value_s[mask_s] * dmu[mask_s], axis=-1) / np.sum(dmu[mask_s])
                RR0[i_s] = np.sum(estimator_RR[i_s, mask_s])
                norm[i_s] = np.sum(estimator_norm[i_s, mask_s])
            mask.append(np.array(mask_ws, dtype='?'))
        else:
            value = np.sum(estimator_value[:, mask_w] * dmu[mask_w], axis=-1) / np.sum(dmu[mask_w])
            RR0 = np.sum(estimator_RR, axis=-1)
            norm = np.sum(estimator_norm, axis=-1)

        value = Count2CorrelationWedge(value=value, s=estimator.coords('s'), s_edges=sedges, mu_edges=wedge, RR0=RR0, norm=norm, attrs=estimator.attrs)
        values.append(value)
    if isscalar:
        values = values[0]
    else:
        values = Count2CorrelationWedges(values)
    return values


def _project_to_wp(estimator, ignore_nan=False):
    r"""
    Integrate :math:`(r_p, \pi)` correlation function over :math:`\pi` to obtain :math:`w_p(r_p)`.

    Parameters
    ----------
    estimator : Count2Correlation
        Estimator for the :math:`(r_p, \pi)` correlation function.
    ignore_nan : bool, optional
        If ``True``, ignore NaN values in the correlation function during integration (default is ``False``).

    Returns
    -------
    wedges : Count2CorrelationWp
        Projected correlation function.
    """
    assert list(estimator.coords()) == ['rp', 'pi']
    piedges = estimator.edges('pi')
    dpi = np.diff(piedges, axis=-1)[..., 0]
    estimator_value, estimator_RR, estimator_norm = estimator.value(), estimator.get('RR').value(), estimator.get('DD').values('norm')
    mask = []
    if ignore_nan:
        value, RR0, norm = (np.empty(estimator_value.shape[0], dtype=estimator_value.dtype) for i in range(3))
        for i_rp, value_rp in enumerate(estimator_value):
            mask_rp = ~np.isnan(value_rp)
            mask.append(mask_rp)
            value[i_rp] = np.sum(value_rp[mask_rp] * dpi[mask_rp], axis=-1) * np.sum(dpi) / np.sum(dpi[mask_rp])  # extra factor to correct for missing bins
            RR0[i_rp] = np.sum(estimator_RR[i_rp, mask_rp], axis=-1)
            norm[i_rp] = np.sum(estimator_norm[i_rp, mask_rp], axis=-1)
    else:
        value = np.sum(estimator_value * dpi, axis=-1)
        RR0 = np.sum(estimator_RR, axis=-1)
        norm = np.sum(estimator_norm, axis=-1)
    return Count2CorrelationWp(value=value, rp=estimator.coords('rp'), rp_edges=estimator.edges('rp'), pi_edges=estimator.edges('pi')[[0, -1], [0, 1]], RR0=RR0, norm=norm, attrs=estimator.attrs)


@register_type
class Count2CorrelationBinned(ObservableLeaf):
    r"""
    Container for a correlation function without :class:`Count2` leaves.
    Stores the binned correlation function, including normalization and RR pair counts.

    Parameters
    ----------
    value : array-like
        Correlation function value for each bin.
    RR0 : array-like, optional
        RR (random-random) pair counts for each bin (default: ones).
    norm : array-like, optional
        Normalization factor (default: ones).
    attrs : dict, optional
        Additional attributes.
    kwargs : dict
        Additional keyword arguments for initialization.
        Notably, "coords".
    """
    _name = 'count2_correlation_binned'

    def __init__(self, s=None, s_edges=None, value=None, RR0=None, norm=None, ell=None, attrs=None, **kwargs):
        if RR0 is None: RR0 = my_ones_like(value)
        if norm is None: norm = my_ones_like(value)
        super().__init__(s=s, s_edges=s_edges, value=value, RR0=RR0, norm=norm, coords=['s'], attrs=attrs)
        if ell is not None:
            self._meta['ell'] = ell

    def __init__(self, value=None, RR0=None, norm=None, attrs=None, **kwargs):
        self.__pre_init__(attrs=attrs, **kwargs)
        if RR0 is None: RR0 = my_ones_like(value)
        if norm is None: norm = my_ones_like(value)
        self._values_names = ['value', 'RR0', 'norm']
        self._update(value=value, RR0=RR0, norm=norm)
        _check_data_names(self)
        _check_data_shapes(self)

    def _update(self, **kwargs):
        super()._update(**kwargs)
        if 'norm' in kwargs:
            self._data['norm'] =  self._data['norm'] * my_ones_like(self._data['value'])

    def _binweight(self, name=None):
        # weight, normalized
        if name == 'RR0':
            return False, False
        return self.RR0, True

    @classmethod
    def _sumweight(cls, observables, name=None, weights=None):
        input_weights = True
        if weights is None:
            weights = [observable.values('norm') for observable in observables]
            input_weights = False
        if name is None or name in ['value', 'RR0']:
            sumweights = sum(weights)
            return [weight / sumweights for weight in weights]
        if name in observables[0]._coords_names:
            sumweights = sum(weights)
            axis = list(range(sumweights.ndim))
            del axis[observables[0]._coords_names.index(name)]
            axis = tuple(axis)
            return [weight.sum(axis=axis) / sumweights.sum(axis) for weight in weights]
        if name in ['norm']:
            if input_weights:
                sumweights = sum(weights)
                return [weight / sumweights for weight in weights]
            return [1] * len(observables)  # just sum norm
        raise ValueError(f'{name} weights not implemented')


@register_type
class Count2CorrelationPole(Count2CorrelationBinned):
    r"""
    Container for a correlation function multipole :math:`\xi_\ell(s)`.

    Stores the binned correlation function for a given multipole order :math:`\ell`, including normalization and RR pair counts.

    Parameters
    ----------
    s : array-like
        Bin centers for separation :math:`s`.
    s_edges : array-like
        Bin edges for separation :math:`s`.
    value : array-like
        Correlation function multipole values for each bin.
    RR0 : array-like, optional
        (Isotropic-average of) RR (random-random) pair counts for each bin (default: ones).
    norm : array-like, optional
        Normalization factor (default: ones).
    ell : int, optional
        Multipole order :math:`\ell`.
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'count2_correlation_pole'

    def __init__(self, s=None, s_edges=None, value=None, RR0=None, norm=None, ell=None, attrs=None):
        super().__init__(s=s, s_edges=s_edges, value=value, RR0=RR0, norm=norm, attrs=attrs, coords=['s'])
        if ell is not None:
            self._meta['ell'] = ell

    def _plabel(self, name):
        if name == 's':
            return r'$s$ [$\mathrm{Mpc}/h$]'
        if name == 'value':
            return r'$\xi_\ell(s)$'
        return None

    @plotter
    def plot(self, fig=None, **kwargs):
        r"""
        Plot a correlation function multipole.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        ax.plot(self.s, self.s**2 * self.value(), **kwargs)
        ax.set_xlabel(self._plabel('s'))
        ax.set_ylabel(r'$s^2 \xi_\ell(s)$ [$(\mathrm{Mpc}/h)^{2}$]')
        return fig


@register_type
class Count2CorrelationPoles(ObservableTree):
    r"""
    Container for multiple correlation function multipoles :math:`\xi_\ell(s)`.

    Stores a collection of `Count2CorrelationPole` objects for different multipole orders :math:`\ell`.

    Parameters
    ----------
    poles : list of Count2CorrelationPole
        List of correlation function multipole objects.
    ells : list of int, optional
        Multipole orders :math:`\ell` for each pole (default: inferred from `poles`).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'count2_correlation_poles'

    def __init__(self, poles, ells=None, attrs=None):
        """Initialize correlation function multipoles."""
        if ells is None: ells = [pole.ell for pole in poles]
        super().__init__(poles, ells=ells, attrs=attrs)

    @plotter
    def plot(self, fig=None):
        r"""
        Plot the correlation function multipoles.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        for ell in self.ells:
            pole = self.get(ell)
            pole.plot(fig=ax, label=rf'$\ell = {ell:d}$')
        ax.legend(frameon=False)
        return fig


@register_type
class Count2CorrelationWedge(Count2CorrelationBinned):
    r"""
    Container for a correlation function wedge :math:`\xi_(s, \mu)`.

    Stores the binned correlation function for a given :math:`\mu`-wedge, including normalization and RR pair counts.

    Parameters
    ----------
    s : array-like
        Bin centers for separation :math:`s`.
    s_edges : array-like
        Bin edges for separation :math:`s`.
    value : array-like
        Correlation function values for each bin.
    RR0 : array-like, optional
        (Isotropic-average of) RR (random-random) pair counts for each bin (default: ones).
    norm : array-like, optional
        Normalization factor (default: ones).
    mu_edges : tuple, optional
        :math:`\mu`-edges for this wedge (array of size 2).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'count2_correlation_wedge'

    def __init__(self, s=None, s_edges=None, mu_edges=None, value=None, RR0=None, norm=None, attrs=None):
        super().__init__(s=s, s_edges=s_edges, value=value, RR0=RR0, norm=norm, attrs=attrs, coords=['s'])
        if mu_edges is not None:
            mu_edges = np.array(mu_edges)
            assert mu_edges.size == 2
            self._meta['mu_edges'] = mu_edges

    def _plabel(self, name):
        if name == 's':
            return r'$s$ [$\mathrm{Mpc}/h$]'
        if name == 'value':
            return r'$\xi(s, \mu)$'
        return None

    @plotter
    def plot(self, fig=None, **kwargs):
        r"""
        Plot a correlation function wedge.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        ax.plot(self.s, self.s**2 * self.value(), **kwargs)
        ax.set_xlabel(self._plabel('s'))
        ax.set_ylabel(r'$s^2 \xi(s, \mu)$ [$(\mathrm{Mpc}/h)^{2}$]')
        return fig


@register_type
class Count2CorrelationWedges(ObservableTree):
    r"""
    Container for multiple correlation function wedges :math:`\xi_(s, \mu)`.

    Stores a collection of `Count2CorrelationWedge` objects for different wedges.

    Parameters
    ----------
    poles : list of Count2CorrelationWedge
        List of correlation function wedges.
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'count2_correlation_wedges'

    def __init__(self, wedges, attrs=None):
        """Initialize correlation function multipoles."""
        wedges_labels = [f'w{i + 1:d}' for i in range(len(wedges))]
        super().__init__(wedges, wedges=wedges_labels, attrs=attrs)

    def _eq_label(self, label1, label2):
        if not isinstance(label2, str):
            label2 = np.array(label2)
            branch = self._branches[self.wedges.index(label1)]
            return np.allclose(label2, branch.mu_edges)
        return label1 == label2

    @plotter
    def plot(self, fig=None):
        r"""
        Plot the correlation function wedges.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        for wedge in self.wedges:
            wedge = self.get(wedge)
            wedge.plot(fig=ax, label=rf'${wedge.mu_edges[0]:.2f} < \mu < {wedge.mu_edges[1]:.2f}$')
        ax.legend(frameon=False)
        return fig


@register_type
class Count2CorrelationWp(Count2CorrelationBinned):
    r"""
    Container for the projected correlation function :math:`w_p`.

    Stores the binned correlation function, including normalization and RR pair counts.

    Parameters
    ----------
    rp : array-like
        Bin centers for transverse separation :math:`r_p`.
    rp_edges : array-like
        Bin edges for transverse separation :math:`r_p`.
    value : array-like
        Correlation function values for each bin.
    RR0 : array-like, optional
        (Isotropic-average of) RR (random-random) pair counts for each bin (default: ones).
    norm : array-like, optional
        Normalization factor (default: ones).
    pi_edges : tuple, optional
        :math:`\pi`-edges (array of size 2).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'count2_correlation_wp'

    def __init__(self, rp=None, rp_edges=None, pi_edges=None, value=None, RR0=None, norm=None, attrs=None):
        super().__init__(rp=rp, rp_edges=rp_edges, value=value, RR0=RR0, norm=norm, coords=['rp'], attrs=attrs)
        if pi_edges is not None:
            pi_edges = np.array(pi_edges)
            assert pi_edges.size == 2
            self._meta['pi_edges'] = pi_edges

    def _plabel(self, name):
        if name == 'rp':
            return r'$r_p$ [$\mathrm{Mpc}/h$]'
        if name == 'value':
            return r'$w_p(r_p)$'
        return None

    @plotter
    def plot(self, fig=None):
        r"""
        Plot the projected correlation function :math:`w(r_\mathrm{p})`.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        ax.plot(self.rp, self.rp * self.value())
        return fig


@register_type
class Count3(Count2):
    """
    Container for triplet counts.

    Stores binned triplet counts and normalization for correlation function estimation.

    Parameters
    ----------
    counts : array-like
        Raw triplet counts for each bin.
    norm : array-like, optional
        Normalization factor (default: ones).
    attrs : dict, optional
        Additional attributes.
    kwargs : dict
        Additional keyword arguments for initialization.
        Notably, "coords".
    """
    _name = 'count3'

    @property
    def is_raveled(self):
        return len(self._coords_names) == 1

    def unravel(self):
        """Unravel the coordinate axis 's' into 's1', 's2' (and 's3')."""
        assert self.is_raveled, 'pole must be raveled to be unraveled!'
        new = self.copy()
        index, inverse = [], []
        for idim, mid in enumerate(self.coords(0, center='mid_if_edges').T):
            _, idx, inv = np.unique(mid, return_index=True, return_inverse=True)
            index.append(idx)
            inverse.append(inv)
        coords = new._data.pop(self._coords_names[0])
        coords = [coords[idx, idim] for idim, idx in enumerate(index)]
        new._coords_names = coords_names = [f'{self._coords_names[0]}{idim + 1:d}' for idim, coord in enumerate(coords)]
        for name, coord in zip(coords_names, coords):
            new._data[name] = coord
        edges_name = _edges_name(self._coords_names[0])
        if edges_name in self._data:
            edges = new._data.pop(edges_name)
            edges = [edges[idx, idim] for idim, idx in enumerate(index)]
            for name, edge in zip(coords_names, edges):
                new._data[_edges_name(name)] = edge
        index = []
        for idim, mid in enumerate(self.coords(0, center='mid_if_edges').T):
            idx = np.searchsorted(new.coords(idim, center='mid_if_edges'), mid, side='left')
            index.append(idx)
        for name in self._values_names:
            new._data[name] = np.zeros_like(self._data[name], shape=tuple(len(coord) for coord in coords))
            new._data[name][tuple(inverse)] = self._data[name]
        return new

    def ravel(self):
        """Ravel the coordinate axes into a single axis 's'."""
        assert not self.is_raveled, 'pole must be unraveled to be raveled!'
        new = self.copy()
        coords, edges = [], []
        for axis in self._coords_names:
            coords.append(new._data.pop(axis))
            edges_name = _edges_name(axis)
            if edges_name in new._data:
                edges.append(new._data.pop(edges_name))

        def product(*arrays):
            arrays = np.meshgrid(*arrays, indexing='ij')
            return np.column_stack([array.ravel() for array in arrays])

        axis = self._coords_names[0][:-1]
        new._data[axis] = product(*coords)
        if edges:
            edges = [product(*[edge[..., i] for edge in edges]) for i in [0, 1]]
            new._data[_edges_name(axis)] = np.concatenate([edge[..., None] for edge in edges], axis=-1)
        new._coords_names = [axis]
        for name in self._values_names:
            new._data[name] = self._data[name].ravel()
        return new



@register_type
class Count3Pole(Count3):
    """
    Container for triplet count pole.

    Stores binned triplet counts and normalization for correlation function estimation.

    Parameters
    ----------
    counts : array-like
        Raw triplet counts for each bin.
    norm : array-like, optional
        Normalization factor (default: ones).
    attrs : dict, optional
        Additional attributes.
    kwargs : dict
        Additional keyword arguments for initialization.
        Notably, "coords".
    """
    _name = 'count3_pole'

    def __init__(self, counts=None, norm=None, attrs=None, ell=None, basis='slepian', **kwargs):
        super().__init__(counts=counts, norm=norm, attrs=attrs, **kwargs)
        if ell is not None:
            self._meta['ell'] = tuple(ell)  # (ell1, ell2, m)
        self._meta['basis'] = basis


@register_type
class Count3Poles(LeafLikeObservableTree):
    r"""
    Container for multiple triplet poles :math:`C_{\ell_1 \ell_2}^{m}`.

    Stores a collection of `Count3Pole` objects for different multipole orders :math:`{\ell_1 \ell_2}^{m}`.

    Parameters
    ----------
    poles : list of Count3Pole
        List of bispectrum multipole objects.
    ells : list of int or tuples, optional
        Multipole orders :math:`\ell` for each pole (default: inferred from `poles`).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'count3_poles'

    def __init__(self, poles, ells=None, attrs=None):
        """Initialize multipoles."""
        if ells is None: ells = [pole.ell for pole in poles]
        super().__init__(poles, ells=ells, attrs=attrs)

    @property
    def is_raveled(self):
        return len(self._coords_names) == 1

    def ravel(self):
        return self.map(lambda leaf: leaf.ravel())

    def unravel(self):
        return self.map(lambda leaf: leaf.unravel())

    def coords(self, *args, **kwargs):
        """
        Get coordinate array(s).

        Parameters
        ----------
        axis : str or int, optional
            Name or index of coordinate.

        Returns
        -------
        coords : array or dict
        """
        return self.get((0, 0, 0)).coords(*args, **kwargs)

    def value(self, concatenate=True, nested=False):
        return ObservableTree.value(self, concatenate=concatenate, nested=nested)

    @property
    def basis(self):
        return self._branches[0]._meta.get('basis', 'slepian')

    def to_basis(self, basis, ells=None):
        """
        Convert poles to another angular basis.

        Parameters
        ----------
        basis : {'slepian', 'sugiyama'}
            Output basis.
        ells : list[tuple], optional
            Requested output multipoles. If ``None``, all modes compatible
            with the input ``(ell1, ell2)`` pairs are returned.

        Returns
        -------
        new : Count3Poles
            New object in the requested basis.
        """
        if basis == self.basis:
            new = self.copy()
            if ells is not None:
                new = new.get(ells=ells)
            return new

        ells_in = list(self.ells)
        ells_out, matrix = build_basis_transform_matrix3(ells_in, basis_in=self.basis, basis_out=basis, ells_out=ells)

        template = self._branches[0]
        values_in = np.array([pole.value() for pole in self._branches])

        branches = []
        for iout, ell in enumerate(ells_out):
            value = np.tensordot(matrix[iout], values_in, axes=(0, 0))
            pole = template.clone(value=value, meta=template._meta.copy() | dict(ell=ell, basis=basis))
            branches.append(pole)
        return self.__class__(branches, ells=ells_out, attrs=self.attrs)


@register_type
class Count3Correlation(LeafLikeObservableTree):
    """
    Correlation function estimator for tgree-point statistics.

    Supports Landy-Szalay and natural estimators, with or without shifted/random triplets.

    Parameters
    ----------
    estimator : str, optional
        Estimator type ('landyszalay' or 'natural'). Default is 'landyszalay'.
    attrs : dict, optional
        Additional attributes.
    **kwargs : dict
        Triplet count observables, e.g. DDD, RRR, DDR, DRD, RDD, DRR, RDR, RRD, or similarly with S
    """
    _name = 'count3_correlation'

    def __init__(self, estimator='landyszalay', attrs=None, meta=None, **kwargs):
        with_shifted = any('S' in key for key in kwargs)
        if estimator == 'landyszalay':
            count_names = ['DDD', 'RRR']
            if with_shifted: count_names += ['DDS', 'DSD', 'SDD', 'DSS', 'SDS', 'SSD', 'SSS']
            else: count_names += ['DDR', 'DRD', 'RDD', 'DRR', 'RDR', 'RRD']
        else:
            import ast

            def extract_variables(expr):
                tree = ast.parse(expr, mode='eval')
                return [node.id for node in ast.walk(tree) if isinstance(node, ast.Name)]

            count_names = extract_variables(estimator)
            assert set(count_names) == set(kwargs), f'count names in {estimator} are {count_names}, but {list(kwargs)} are provided'
            count_names = list(kwargs)

        super().__init__([kwargs[count_name] for count_name in count_names], count_names=count_names,
                         meta=dict(estimator=estimator, **(meta or {})), attrs=attrs)

    def coords(self, *args, **kwargs):
        """
        Get coordinate array(s).

        Parameters
        ----------
        axis : str or int, optional
            Name or index of coordinate.

        Returns
        -------
        coords : array or dict
        """
        return self.get('RRR' if self.estimator in ['landyszalay', 'natural'] else self.count_names[0]).coords(*args, **kwargs)

    def value(self):
        """
        Return the correlation function value.

        Returns
        -------
        estimator : array
        """
        def divide_RRR(corr):
            RRR = self.get('RRR')
            if isinstance(RRR, Count3Poles):
                ellmax = max(max(ell[:2]) for ell in RRR.ells)
                RRR0 = RRR.get((0, 0, 0)).value()
                RRRbar = {ell: RRR.get(ell).value() / RRR0 for ell in RRR.ells}
                matrix = build_edge_matrix3(ellmax, RRRbar, basis=RRR.basis)
                # New shape (len(ells), len(s1), len(s2))
                corr = corr.reshape(matrix.shape[1:]) / RRR0
                matrix = np.moveaxis(matrix, (0, 1), (-2, -1))
                rhs = np.moveaxis(corr, 0, -1)
                toret = np.linalg.solve(matrix, rhs[..., None])[..., 0]
                return np.moveaxis(toret, -1, 0)
            return corr / RRR.value()

        if self.estimator == 'landyszalay':
            scount_name = 'S' if any('S' in name for name in self.count_names) else 'R'
            signs = {'DDD': 1., 'DDR': -1., 'DRD': -1., 'RDD': -1., 'DRR': 1., 'RDR': 1., 'RRD': 1., 'RRR': -1.}
            signs = {name.replace('R', scount_name): sign for name, sign in signs.items()}
            corr = sum(signs[name] * self.get(name).value() for name in signs)
            value = divide_RRR(corr)
        else:
            raise NotImplementedError
        return value

    def project(self, **kwargs):
        """
        Project the correlation function onto multipoles.

        Parameters
        ----------
        mode : str, optional
            Projection mode ('poles',). If None, inferred from kwargs.
        ells : list of int, or a single int, optional
            Order(s) of Legendre polynomials to project onto (default is ``[(0, 0, 0)]``).

        Returns
        -------
        poles : Count3CorrelationPole, Count2CorrelationPoles
            Correlation function multipoles.
        """
        value = self.value()
        RRR = self.get('RRR')
        if isinstance(RRR, Count3Poles):

            def ravel(count):
                try:
                    return count.ravel()
                except AssertionError:
                    return count

            is_raveled = RRR.get((0, 0, 0)).is_raveled
            RRR = ravel(RRR)
            coords, edges = RRR.coords(), RRR.edges()
            edges = {_edges_name(name): edges for name, edges in edges.items()}
            ells = kwargs.pop('ells', None)
            if ells is None:
                ells = RRR.ells
            isscalar = np.ndim(ells) == 1
            if isscalar: ells = [ells]
            ills = [RRR.ells.index(tuple(ell)) for ell in ells]
            RRR0 = ravel(RRR.get((0, 0, 0)))
            norm = ravel(self.get('DDD').get((0, 0, 0))).values('norm')
            poles = []
            for ill, ell in zip(ills, ells):
                pole = Count3CorrelationPole(**coords, **edges, value=value[ill].ravel(), RRR0=RRR0.value(),
                                             norm=norm, ell=ell, attrs=self.attrs, basis=RRR.basis, **kwargs)
                if not is_raveled:
                    pole = pole.unravel()
                poles.append(pole)
            return Count3CorrelationPoles(poles)
        else:
            norm = self.get('DDD').values('norm')
            coords = self.coords()
            edges = {_edges_name(axis): edges for axis, edges in self.edges().items()}
            return Count3CorrelationBinned(**coords, **edges, value=value, RRR0=self.get('RRR').value(),
                                           norm=norm, attrs=self.attrs, coords=list(coords))

    def ravel(self):
        return self.map(lambda leaf: leaf.ravel())

    def unravel(self):
        return self.map(lambda leaf: leaf.unravel())

    @classmethod
    def _sumweight(cls, observables, name, weights=None):
        # weights to be applied to the leaves (Count3)

        def get_count(observable):
            count = observable.get(observable.count_names[0])
            if isinstance(count, Count3Poles):
                return count.get((0, 0, 0))
            return count

        input_weights = True
        if weights is None:
            # First is presumably DDD
            weights = [get_count(observable).values('norm') for observable in observables]
            input_weights = False
        if name is None or name in ['normalized_counts']:
            sumweights = sum(weights)
            return [weight / sumweights for weight in weights]
        if name in observables[0]._coords_names:
            sumweights = sum(weights)
            axis = list(range(sumweights.ndim))
            del axis[observables[0]._coords_names.index(name)]
            axis = tuple(axis)
            return [weight.sum(axis=axis) / sumweights.sum(axis) for weight in weights]
        if name in ['norm']:
            if input_weights:
                sumweights = sum(weights)
                return [weight / sumweights for weight in weights]
            return [1] * len(observables)  # just sum norm
        raise ValueError(f'{name} weights not implemented')

    @classmethod
    def mean(cls, *args, **kwargs):
        raise NotImplementedError('mean not defined')



@register_type
class Count3CorrelationBinned(ObservableLeaf):
    r"""
    Container for a 3pt correlation function :math:`\zeta`, including normalization and RRR counts.

    Parameters
    ----------
    value : array-like
        Correlation function value for each bin.
    RRR0 : array-like, optional
        RRR (random-random-random) counts for each bin (default: ones).
    norm : array-like, optional
        Normalization factor (default: ones).
    attrs : dict, optional
        Additional attributes.
    kwargs : dict
        Additional keyword arguments for initialization.
        Notably, "coords".
    """
    _name = 'count3_correlation_binned'

    def __init__(self, value=None, RRR0=None, norm=None, attrs=None, **kwargs):
        self.__pre_init__(attrs=attrs, **kwargs)
        if RRR0 is None: RRR0 = my_ones_like(value)
        if norm is None: norm = my_ones_like(value)
        self._values_names = ['value', 'RRR0', 'norm']
        self._update(value=value, RRR0=RRR0, norm=norm)
        _check_data_names(self)
        _check_data_shapes(self)

    def _update(self, **kwargs):
        super()._update(**kwargs)
        if 'norm' in kwargs:
            self._data['norm'] =  self._data['norm'] * my_ones_like(self._data['value'])

    def _binweight(self, name=None):
        # weight, normalized
        if name == 'RRR0':
            return False, False
        return self.RRR0, True

    @classmethod
    def _sumweight(cls, observables, name=None, weights=None):
        input_weights = True
        if weights is None:
            weights = [observable.values('norm') for observable in observables]
            input_weights = False
        if name is None or name in ['value', 'RRR0']:
            sumweights = sum(weights)
            return [weight / sumweights for weight in weights]
        if name in observables[0]._coords_names:
            sumweights = sum(weights)
            axis = list(range(sumweights.ndim))
            del axis[observables[0]._coords_names.index(name)]
            axis = tuple(axis)
            return [weight.sum(axis=axis) / sumweights.sum(axis) for weight in weights]
        if name in ['norm']:
            if input_weights:
                sumweights = sum(weights)
                return [weight / sumweights for weight in weights]
            return [1] * len(observables)  # just sum norm
        raise ValueError(f'{name} weights not implemented')

    @property
    def is_raveled(self):
        return len(self._coords_names) == 1

    def unravel(self):
        """Unravel the coordinate axis, e.g. 's' into 's1', 's2' (and 's3')."""
        return Count3.unravel(self)

    def ravel(self):
        """Ravel the coordinate axes into a single axis, e.g. 's'."""
        return Count3.ravel(self)


@register_type
class Count3CorrelationPole(Count3CorrelationBinned):
    r"""
    Container for a 3pt correlation function multipole :math:`\zeta`.

    Stores the binned correlation function for a given multipole order :math:`\ell`, including normalization and RRR counts.

    Parameters
    ----------
    s : array-like
        Bin centers for separation :math:`s`.
    s_edges : array-like
        Bin edges for separation :math:`s`.
    value : array-like
        Correlation function multipole values for each bin.
    RRR0 : array-like, optional
        (Isotropic-average of) RRR (random-random-random) triplet counts for each bin (default: ones).
    norm : array-like, optional
        Normalization factor (default: ones).
    ell : int, optional
        Multipole order :math:`\ell`.
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'count3_correlation_pole'

    def __init__(self, s=None, s_edges=None, value=None, RRR0=None, norm=None,
                 ell=None, attrs=None, basis='slepian', **kwargs):
        kw = dict(s=s, s_edges=s_edges)
        if s_edges is None:
            kw.pop('s_edges')
        coords = ['s']
        if isinstance(s, tuple):
            kw = {f's{idim + 1:d}': coord for idim, coord in enumerate(s)}
            coords = list(kw)
            if s_edges is not None:
                kw.update({f's{idim + 1:d}_edges': edge for idim, edge in enumerate(s_edges)})
        super().__init__(**kw, value=value, RRR0=RRR0, norm=norm, coords=coords, attrs=attrs, **kwargs)
        if ell is not None:
            self._meta['ell'] = tuple(ell)
        self._meta['basis'] = basis

    def _plabel(self, name):
        if name == 's':
            return r'$s_1, s_2$ [$\mathrm{Mpc}/h$]'
        if name in ['s1', 's2', 's3']:
            return rf'$s_{{{name[-1]}}}$ [$\mathrm{{Mpc}}/h$]'
        if name == 'value':
            if self.basis == 'slepian':
                return r'$\zeta_{\ell_1, \ell_2}^{m}(s_1, s_2)$'
            else:
                return r'$\zeta_{\ell_1, \ell_2, \ell_3}(s_1, s_2)$'
        return None

    @plotter
    def plot(self, fig=None, **kwargs):
        r"""
        Plot a 3pcf multipole.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        if self.is_raveled:
            coord = self.coords(0)
            ax.plot(np.arange(len(coord)), coord.prod(axis=-1)**2 * self.value(), **kwargs)
            ax.set_xlabel('bin index')
            ax.set_ylabel(r'$s_1 s_2 \zeta(s_1, s_2)$ [$(\mathrm{Mpc}/h)^{2}$]')
        else:
            coords = list(self.coords().values())
            if len(coords) > 2:
                raise NotImplementedError('Cannot plot 3D pole!')
            value = prod(np.meshgrid(*coords, indexing='ij', sparse=True))**2 * self.value()
            ax.pcolormesh(*coords, value.T, **kwargs)
            ax.set_xlabel(self._plabel(self._coords_names[0]))
            ax.set_ylabel(self._plabel(self._coords_names[1]))
        return fig


@register_type
class Count3CorrelationPoles(ObservableTree):
    r"""
    Container for multiple correlation function multipoles :math:`\zeta`.

    Stores a collection of `Count3CorrelationPole` objects for different multipole orders :math:`\ell`.

    Parameters
    ----------
    poles : list of Count3CorrelationPole
        List of correlation function multipole objects.
    ells : list of int, optional
        Multipole orders :math:`\ell` for each pole (default: inferred from `poles`).
    attrs : dict, optional
        Additional attributes.
    """
    _name = 'count3_correlation_poles'

    def __init__(self, poles, ells=None, attrs=None):
        """Initialize correlation function multipoles."""
        if ells is None: ells = [pole.ell for pole in poles]
        super().__init__(poles, ells=ells, attrs=attrs)

    @property
    def basis(self):
        return self._branches[0]._meta.get('basis', 'slepian')

    @property
    def is_raveled(self):
        return all(pole.is_raveled for pole in self._branches)

    def ravel(self):
        return self.map(lambda leaf: leaf.ravel())

    def unravel(self):
        return self.map(lambda leaf: leaf.unravel())

    def to_basis(self, basis, ells=None):
        """
        Convert poles to another angular basis.

        Parameters
        ----------
        basis : {'slepian', 'sugiyama'}
            Output basis.
        ells : list[tuple], optional
            Requested output multipoles. If ``None``, all modes compatible
            with the input ``(ell1, ell2)`` pairs are returned.

        Returns
        -------
        new : Count3CorrelationPoles
            New object in the requested basis.
        """
        return Count3Poles.to_basis(self, basis=basis, ells=ells)


    @plotter
    def plot(self, fig=None):
        r"""
        Plot the correlation function multipoles.

        Parameters
        ----------
        fig : matplotlib.figure.Figure, default=None
            Optionally, a figure with at least 1 axis.
        fn : str, Path, default=None
            Optionally, path where to save figure.
            If not provided, figure is not saved.
        kw_save : dict, default=None
            Optionally, arguments for :meth:`matplotlib.figure.Figure.savefig`.
        show : bool, default=False
            If ``True``, show figure.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Figure object.
        """
        from matplotlib import pyplot as plt
        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.axes[0]
        for ell in self.ells:
            pole = self.get(ell)
            pole.plot(fig=ax, label=rf'$\ell = {ell}$')
        ax.legend(frameon=False)
        return fig


from functools import lru_cache


def wigner_3j(*ells):
    from sympy.physics.wigner import wigner_3j
    ells = map(int, ells)
    return float(wigner_3j(*ells))


def build_edge_matrix2(ells, RRbar):
    r"""
    Build the 2PCF edge-correction matrix.

    Parameters
    ----------
    ells : array-like
        Output multipoles, e.g. [0, 2, 4].
    RRbar : dict
        Normalized random-pair multipoles, keyed by k: RRbar[k] = RR_k / RR_0.
        Must include k=0 with value 1, or it will be added.
    ellsin : array-like, default=None
        Input xi multipoles. If None, use ``ells``.

    Returns
    -------
    M : ndarray
        Matrix such that :math:`NN_{\ell} / RR_0 = \sum_{\ell'} M_{\ell,\ell'} \xi_{\ell'}`.

        If ``ellsin == ells`` and ``RRbar = {0: 1}``, this is the identity.
    """
    @lru_cache(None)
    def coeff(ellout, ellin, k):
        if ellout < abs(ellin - k) or ellout > ellin + k:
            return 0.0
        if (ellout + ellin + k) % 2:
            return 0.0
        return (2 * ellout + 1) * wigner_3j(ellin, k, ellout, 0, 0, 0)**2

    ells = list(ells)
    f = dict(RRbar)
    f.setdefault(0, np.ones_like(next(iter(f.values()))))

    M = None
    for i, ellout in enumerate(ells):
        for j, ellin in enumerate(ells):
            for k, fk in f.items():
                if M is None:
                    M = np.zeros((len(ells), len(ells)) + np.shape(fk), dtype=float)
                M[i, j] += fk * coeff(ellout, ellin, k)
    return M


def build_edge_matrix3(ellmax, RRRbar, basis="slepian"):
    r"""
    Build edge-correction matrix 1 + M following Eq. 29 of
    https://arxiv.org/pdf/1709.10150.

    Parameters
    ----------
    ellmax : int
    RRRbar : dict
        Random edge factors in Slepian-like labels:
        RRRbar[(k, kp, abs_p)] = Rbar^{|p|}_{kk'} / Rbar^0_{00}.
    basis : {"slepian", "sugiyama"}, default="slepian"
        Output/input coefficient basis for the returned matrix.

    Returns
    -------
    M : ndarray
        Matrix such that Nbar_basis = M @ zetabar_basis.
    """
    if basis not in ["slepian", "sugiyama"]:
        raise ValueError(f"Unknown basis {basis!r}")

    def get_ells(ellmax):
        """Slepian ll'|m| labels."""
        out = []
        for ell in range(ellmax + 1):
            for ellp in range(ellmax + 1):
                for m in range(min(ell, ellp) + 1):
                    out.append((ell, ellp, m))
        return out

    @lru_cache(None)
    def G(l1, l2, l3, m1, m2, m3):
        """Real Gaunt integral ∫Y_l1m1 Y_l2m2 Y_l3m3 dΩ."""
        from sympy.physics.wigner import gaunt
        return float(gaunt(l1, l2, l3, m1, m2, m3))

    ells_slepian = get_ells(ellmax)
    M_slepian = None

    for a, (j, jp, s) in enumerate(ells_slepian):
        for b, (l, lp, m) in enumerate(ells_slepian):
            p = s - m
            ap = abs(p)
            val = 0.0

            for (k, kp, p_abs), f in RRRbar.items():
                if p_abs != ap:
                    continue
                if k == 0 and kp == 0 and ap == 0:
                    continue

                val += f * G(l, k, j, m, p, -s) * G(lp, kp, jp, -m, -p, s)

            if M_slepian is None:
                val = np.asarray(val)
                M_slepian = np.zeros((len(ells_slepian), len(ells_slepian)) + val.shape, dtype=float)

            M_slepian[a, b] = 1.0 * (a == b) + val

    if basis == "slepian":
        return M_slepian

    ells_sugiyama, A = build_basis_transform_matrix3(ells_slepian, basis_in="slepian", basis_out="sugiyama")

    _, B = build_basis_transform_matrix3(ells_sugiyama, basis_in="sugiyama", basis_out="slepian", ells_out=ells_slepian)

    # N_sug = A N_slep = A M_slep zeta_slep = A M_slep B zeta_sug
    return np.einsum("ai,ij...,jb->ab...", A, M_slepian, B)


def _valid_sugiyama_L(ell1, ell2):
    """Allowed L values with non-zero H_{ell1 ell2 L}."""
    return [L for L in range(abs(ell1 - ell2), ell1 + ell2 + 1) if (ell1 + ell2 + L) % 2 == 0]


def _valid_slepian_m(ell1, ell2):
    """Stored |m| values."""
    return list(range(min(ell1, ell2) + 1))


def convert_ells(ells, basis_in, basis_out):
    """Convert mode labels between Slepian (ell1, ell2, m) and Sugiyama (ell1, ell2, L)."""
    if basis_in == basis_out:
        return list(ells)

    if basis_in not in ["slepian", "sugiyama"]:
        raise ValueError(f"Unknown input basis {basis_in!r}")
    if basis_out not in ["slepian", "sugiyama"]:
        raise ValueError(f"Unknown output basis {basis_out!r}")

    pairs = sorted(set((int(ell1), int(ell2)) for ell1, ell2, _ in ells))

    out = []
    if basis_in == "slepian" and basis_out == "sugiyama":
        for ell1, ell2 in pairs:
            for L in _valid_sugiyama_L(ell1, ell2):
                out.append((ell1, ell2, L))
        return out

    if basis_in == "sugiyama" and basis_out == "slepian":
        for ell1, ell2 in pairs:
            for m in _valid_slepian_m(ell1, ell2):
                out.append((ell1, ell2, m))
        return out


def _slepian_to_sugiyama_matrix(ell1, ell2, tol=1e-12):
    """
    Matrix A such that

        zeta_sugiyama[L] = A[L, m] @ zeta_slepian[m]

    for fixed (ell1, ell2), with m stored as |m| = 0..min(ell1, ell2).
    """
    ell1, ell2 = int(ell1), int(ell2)
    Ls = _valid_sugiyama_L(ell1, ell2)
    ms = _valid_slepian_m(ell1, ell2)

    A = np.zeros((len(Ls), len(ms)), dtype=float)
    norm = np.sqrt((2 * ell1 + 1) * (2 * ell2 + 1))

    for iL, L in enumerate(Ls):
        H = float(wigner_3j(ell1, ell2, L, 0, 0, 0))
        if abs(H) < tol:
            continue

        prefactor = (2 * L + 1) * H * norm

        for im, m in enumerate(ms):
            W = float(wigner_3j(ell1, ell2, L, m, -m, 0))
            if abs(W) < tol:
                continue

            coeff = prefactor * ((-1) ** m) * W

            A[iL, im] = coeff

    return Ls, ms, A


def _sugiyama_to_slepian_matrix(ell1, ell2):
    """
    Matrix B such that

        zeta_slepian[m] = B[m, L] @ zeta_sugiyama[L]

    for fixed (ell1, ell2).
    """
    Ls, ms, A = _slepian_to_sugiyama_matrix(ell1, ell2)
    B = np.linalg.inv(A)
    return ms, Ls, B


def build_basis_transform_matrix3(ells_in, basis_in, basis_out, ells_out=None, tol=1e-12):
    """
    Build global matrix such that coeffs_out = M @ coeffs_in.
    """
    if basis_in not in ["slepian", "sugiyama"]:
        raise ValueError(f"Unknown basis_in {basis_in!r}")
    if basis_out not in ["slepian", "sugiyama"]:
        raise ValueError(f"Unknown basis_out {basis_out!r}")

    # Normalize input format.
    if len(ells_in) == 3 and np.ndim(ells_in[0]) == 0:
        ells_in = [tuple(ells_in)]
    else:
        ells_in = [tuple(ell) for ell in ells_in]

    if ells_out is None:
        ells_out = convert_ells(ells_in, basis_in, basis_out)
    elif len(ells_out) == 3 and np.ndim(ells_out[0]) == 0:
        ells_out = [tuple(ells_out)]
    else:
        ells_out = [tuple(ell) for ell in ells_out]

    index_in = {ell: i for i, ell in enumerate(ells_in)}
    index_out = {ell: i for i, ell in enumerate(ells_out)}

    M = np.zeros((len(ells_out), len(ells_in)), dtype=float)

    pairs = []
    for ell1, ell2, _ in itertools.chain(ells_in, ells_out):
        pair = (int(ell1), int(ell2))
        if pair not in pairs:
            pairs.append(pair)

    for ell1, ell2 in pairs:

        if basis_in == basis_out:
            for ell in set(ells_in).intersection(ells_out):
                if ell[:2] == (ell1, ell2):
                    M[index_out[ell], index_in[ell]] = 1.0

        elif basis_in == "slepian" and basis_out == "sugiyama":
            Ls, ms, block = _slepian_to_sugiyama_matrix(ell1, ell2, tol=tol)

            for iL, L in enumerate(Ls):
                row_key = (ell1, ell2, L)
                if row_key not in index_out:
                    continue

                for im, m in enumerate(ms):
                    col_key = (ell1, ell2, m)
                    if col_key not in index_in:
                        continue

                    M[index_out[row_key], index_in[col_key]] = block[iL, im]

        elif basis_in == "sugiyama" and basis_out == "slepian":
            ms, Ls, block = _sugiyama_to_slepian_matrix(ell1, ell2)

            for im, m in enumerate(ms):
                row_key = (ell1, ell2, m)
                if row_key not in index_out:
                    continue

                for iL, L in enumerate(Ls):
                    col_key = (ell1, ell2, L)
                    if col_key not in index_in:
                        continue

                    M[index_out[row_key], index_in[col_key]] = block[im, iL]

    return ells_out, M