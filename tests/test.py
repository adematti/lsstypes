import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

if __name__ != '__main__':
    # Under pytest: no window ever pops up, and no warning about the figures the plotting tests pile up
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['figure.max_open_warning'] = 0

import lsstypes as types
from lsstypes import ObservableLeaf, ObservableTree, read, write
from lsstypes import Mesh2SpectrumPole, Mesh2SpectrumPoles, Mesh3SpectrumPole, Mesh3SpectrumPoles, Mesh2CorrelationPole, Mesh2CorrelationPoles, Mesh3CorrelationPole, Mesh3CorrelationPoles, Count2, Count2Jackknife, Count2Correlation, Count2JackknifeCorrelation
from lsstypes import Count2Pole, Count2Poles, Count2CorrelationPoles, Count2PolesJackknife
from lsstypes import Count3, Count3Pole, Count3Poles, Count3Correlation, Count3CorrelationPoles
from lsstypes import WindowMatrix, CovarianceMatrix, GaussianLikelihood, ObservableLike


@pytest.fixture(autouse=True)
def close_figures():
    # Tests only plot with show=True; still, close the figures they create, else they pile up
    yield
    from matplotlib import pyplot as plt
    plt.close('all')


def _make_mesh3_spectrum_poles(seed=42):
    rng = np.random.RandomState(seed=seed)
    base_edges = np.linspace(0., 0.2, 51)
    base_edges = np.column_stack([base_edges[:-1], base_edges[1:]])
    grid = np.meshgrid(*([np.arange(base_edges.shape[0])] * 3), sparse=False, indexing='ij')
    index = np.column_stack([tmp.ravel() for tmp in grid])
    index = index[(index[:, 0] <= index[:, 1]) & (index[:, 1] <= index[:, 2])]
    k_edges = np.stack([base_edges[index[:, iaxis]] for iaxis in range(3)], axis=1)
    k = np.mean(k_edges, axis=-1)
    nmodes = np.arange(1, index.shape[0] + 1, dtype='f8')

    poles = []
    for ell in [0, 2]:
        poles.append(
            Mesh3SpectrumPole(
                k=k,
                k_edges=k_edges,
                nmodes=nmodes * (ell + 1),
                num_raw=rng.uniform(size=k.shape[0]),
                ell=ell,
                basis='scoccimarro',
            )
        )
    return Mesh3SpectrumPoles(poles, ells=[0, 2])


def test_tree():

    test_dir = Path('_tests')

    leaf = ObservableLeaf(value=np.ones(3))
    assert isinstance(leaf, ObservableLike)

    s_edges = np.linspace(0., 100., 51)
    mu_edges = np.linspace(-1., 1., 101)
    s_edges = np.column_stack([s_edges[:-1], s_edges[1:]])
    mu_edges = np.column_stack([mu_edges[:-1], mu_edges[1:]])
    rng = np.random.RandomState(seed=42)
    labels = ['DD', 'DR', 'RR']
    leaves = []
    for label in labels:
        s, mu = np.mean(s_edges, axis=-1), np.mean(mu_edges, axis=-1)
        counts = 1. + rng.uniform(size=(s.size, mu.size))
        leaves.append(ObservableLeaf(counts=counts, s=s, mu=mu, s_edges=s_edges, mu_edges=mu_edges, coords=['s', 'mu'], attrs=dict(los='x')))

    leaf = leaves[0]
    assert np.allclose(leaf.value_as_leaf().value(), leaf.values('counts'))
    fn = test_dir / 'leaf.h5'
    write(fn, leaf, locking=False)
    leaf2 = read(fn)
    assert leaf2 == leaf

    fn = test_dir / 'leaf.txt'
    write(fn, leaf)
    leaf2 = read(fn)
    assert leaf2 == leaf

    leaf2 = leaf.select(s=(10., 80.), mu=(-0.8, 1.))
    assert np.all(leaf2.coords('s') <= 80)
    assert np.all(leaf2.coords('mu') >= -0.8)
    coords = leaf2.coords(['mu', 's'])
    assert len(coords) == 2
    assert np.allclose(coords[0], leaf2.coords('mu'))
    assert np.allclose(coords[1], leaf2.coords('s'))
    assert leaf2.values('counts').ndim == 2
    assert leaf2.attrs == dict(los='x')
    leaf3 = leaf.at[...].select(s=(10., 80.), mu=(-0.8, 1.))
    assert leaf3.shape == leaf2.shape
    leaf4 = leaf.at(s=(10., 80.)).select(s=(20., 70.), mu=(-0.8, 1.))
    assert len(leaf4.coords('s')) == 40

    tree = ObservableTree(leaves, keys=labels)
    assert isinstance(tree, ObservableLike)

    assert tree.labels(return_type='keys') == ['keys']
    assert tree.labels(return_type='unflatten') == {'keys': ['DD', 'DR', 'RR']}
    assert tree.labels(return_type='flatten') == [{'keys': 'DD'}, {'keys': 'DR'}, {'keys': 'RR'}]
    assert tree.labels(return_type='flatten_values') == [('DD',), ('DR',), ('RR',)]
    assert len(tree.value()) == tree.size
    tree2 = tree.at(keys='DD').select(s=(10., 80.))
    assert tree2.get(keys='DD').shape != tree2.get(keys='DR').shape
    tree2 = tree.select(s=(10., 80.))
    assert tree2.get(keys='DD').shape == tree2.get(keys='DR').shape
    assert tree.get(keys=['DD', 'RR']).size == tree.size * 2 // 3
    assert tree.get(keys=['DD', 'RR']).get('DD') == tree.get('DD')
    assert isinstance(tree.get('DD'), ObservableLeaf)
    assert isinstance(tree.get(keys=['DD']), ObservableTree)
    tree2 = tree.clear()
    assert tree2.labels(return_type='keys') == []
    assert tree2.size == 0
    for label, branch in zip(tree.labels(level=1), tree.flatten(level=1)):
        tree2 = tree2.insert(branch, **label)
    assert tree2 == tree

    RR = tree.get('RR').select(mu=(-0.8, 0.7))
    DD = tree.get('DD').match(RR)
    assert DD.shape == RR.shape
    assert np.allclose(DD.mu, RR.mu)
    RR2 = tree.get('RR')
    DD2 = DD.match(RR2)
    assert np.allclose(DD2.edges('mu'), RR2.edges('mu'))
    mask = np.isin(DD2.edges('mu')[..., 0], DD.edges('mu')[..., 0])
    assert np.allclose(DD2.value()[..., mask], DD.value())
    assert np.allclose(DD2.value()[..., ~mask], 0.)
    assert np.allclose(DD2.coords('mu')[mask], DD.coords('mu'))
    assert np.allclose(DD2.coords('mu')[~mask], 0.)
    tree2 = tree.clone(value=np.zeros(tree.size))
    assert np.allclose(tree2.value(), 0.)

    DD.concatenate([DD] * 3)

    k = np.linspace(0., 0.2, 21)
    spectrum = rng.uniform(size=k.size)
    leaf = ObservableLeaf(spectrum=spectrum, k=k, coords=['k'], attrs=dict(los='x'))
    tree2 = ObservableTree([tree, leaf], observable=['correlation', 'spectrum'])
    assert tree2.labels(level=None, return_type='keys') == ['observable', 'keys']
    assert tree2.labels(level=1, return_type='flatten') == [{'observable': 'correlation'}, {'observable': 'spectrum'}]
    assert tree2.labels(level=None, return_type='flatten') == [{'observable': 'correlation', 'keys': 'DD'}, {'observable': 'correlation', 'keys': 'DR'}, {'observable': 'correlation', 'keys': 'RR'}, {'observable': 'spectrum'}]
    tree3 = tree2.get([{'observable': 'correlation', 'keys': 'DD'}, {'observable': 'spectrum'}])
    assert tree3.labels(level=None, return_type='flatten') == [{'observable': 'correlation', 'keys': 'DD'}, {'observable': 'spectrum'}]
    fn = test_dir / 'tree.h5'
    write(fn, tree2)
    #tree3 = read(fn)
    #assert tree3 == tree2

    fn = test_dir / 'tree.txt'
    write(fn, tree2)
    tree3 = read(fn)
    assert tree3 == tree2

    def get_poles(seed=None):
        ells = [0, 2, 4]
        rng = np.random.RandomState(seed=seed)
        poles = []
        for ell in ells:
            k_edges = np.linspace(0., 0.2, 41)
            k_edges = np.column_stack([k_edges[:-1], k_edges[1:]])
            k = np.mean(k_edges, axis=-1)
            poles.append(Mesh2SpectrumPole(k=k, k_edges=k_edges, num_raw=rng.uniform(size=k.size)))
        return Mesh2SpectrumPoles(poles, ells=ells)

    poles = get_poles()
    poles2 = poles.get(ells=[2])
    poles3 = poles.match(poles2)
    assert poles3.labels() == poles2.labels()
    assert np.all(poles3.value() == poles2.value())



def test_io():
    test_dir = Path('_tests')
    def test_write_read(tree):
        for name in ['tree.h5', 'tree.pkl', 'tree.pickle', 'tree.txt']:
            fn = test_dir / name
            write(fn, tree)
            tree2 = read(fn)
            assert tree2 == tree

    rng = np.random.RandomState(seed=42)
    k1 = np.linspace(0., 0.2, 21)
    k2 = np.linspace(0., 0.2, 21)
    spectrum = rng.uniform(size=(k1.size, k2.size))
    leaf = ObservableLeaf(spectrum=spectrum, k1=k1, k2=k2, coords=['k1', 'k2'], attrs=dict(los='x'))
    tree = ObservableTree([leaf, leaf], observable=['spectrum', 'spectrum_recon'])
    test_write_read(tree)
    tree = ObservableTree([leaf, leaf], observable=['spectrum', (3, '_recon')], wa_orders=[0, 2])
    test_write_read(tree)

    a = np.linspace(0., 1., 10)
    a = a - 1j * a
    fn = test_dir / 'test.txt'
    np.savetxt(fn, a, fmt='%.4f%+.4fj')
    a = np.loadtxt(fn, dtype=np.complex128)

    def get_spectrum(seed=None):
        ells = [0, 2, 4]
        rng = np.random.RandomState(seed=seed)
        poles = []
        for ell in ells:
            k_edges = np.linspace(0., 0.2, 41)
            k_edges = np.column_stack([k_edges[:-1], k_edges[1:]])
            k = np.mean(k_edges, axis=-1)
            poles.append(Mesh2SpectrumPole(k=k, k_edges=k_edges, num_raw=rng.uniform(size=k.size) + 1j * rng.uniform(size=k.size)))
        return Mesh2SpectrumPoles(poles, ells=ells, attrs={'zeff': np.float64(0.8)})

    spectrum = get_spectrum()
    spectrum.write(fn, locking=False)
    assert read(fn) == spectrum

    # pickle: complex values and attrs are preserved as is, and protocol can be passed on
    fn = test_dir / 'spectrum.pkl'
    for protocol in [None, 4]:
        spectrum.write(fn, **({} if protocol is None else dict(protocol=protocol)))
        spectrum2 = read(fn)
        assert spectrum2 == spectrum
        assert spectrum2.attrs['zeff'] == spectrum.attrs['zeff']
        assert np.iscomplexobj(spectrum2.get(0).value())
    # pickle cannot append: with overwrite = False, an existing file is left untouched
    from lsstypes.base import _write
    try:
        _write(fn, spectrum.__getstate__(to_file=True), overwrite=False)
    except FileExistsError:
        pass
    else:
        raise AssertionError('overwrite = False should not have overwritten the pickle file')
    assert read(fn) == spectrum
    # and formats stay interchangeable, since they all hold the same state
    fn2 = test_dir / 'spectrum_from_pkl.h5'
    write(fn2, read(fn))
    assert read(fn2) == spectrum


def test_io_label_separator():
    # label values containing the string-label separator '-': selectable after a write / read round trip, also when the trees read
    # from file are nested and written again
    test_dir = Path('_tests')
    rng = np.random.RandomState(seed=42)
    k = np.linspace(0., 0.2, 21)
    leaves = [ObservableLeaf(spectrum=rng.uniform(size=k.size), k=k, coords=['k']) for i in range(3)]
    tree = ObservableTree(leaves, pairs=['a-b', 'a-c', 'b-c'], kind=['x', 'y', 'z'])
    fn = test_dir / 'tree_separator.h5'
    write(fn, tree)
    tree2 = read(fn)
    assert tree2 == tree
    assert np.allclose(tree2.get(pairs='a-c').spectrum, leaves[1].spectrum)
    nested = ObservableTree([read(fn), read(fn)], kinds=['table', 'cross'])
    write(fn, nested)
    nested2 = read(fn)
    assert np.allclose(nested2.get(kinds='cross').get(pairs='b-c', kind='z').spectrum, leaves[2].spectrum)


def test_at():

    def get_poles(seed=42):
        ells = [0, 2, 4]
        rng = np.random.RandomState(seed=seed)
        poles = []
        for ell in ells:
            k_edges = np.linspace(0., 0.2, 41)
            k_edges = np.column_stack([k_edges[:-1], k_edges[1:]])
            k = np.mean(k_edges, axis=-1)
            poles.append(Mesh2SpectrumPole(k=k, k_edges=k_edges, num_raw=rng.uniform(size=k.size)))
        return Mesh2SpectrumPoles(poles, ells=ells)

    poles = get_poles()
    pole = poles.at().get(ells=[2])
    assert pole.ells == [2]
    assert np.allclose(pole.value(), poles.get(ells=2).value())
    poles.get()
    pole2 = poles.get(ells=2)
    pole2 = pole2.clone(value=pole2.value() + 100.)
    poles2 = poles.at(ells=2).map(lambda pole: pole2)
    assert np.allclose(poles2.get(ells=2).value(), pole2.value())
    poles2 = poles.at(ells=2).replace(pole2)
    assert np.allclose(poles2.get(ells=2).value(), pole2.value())

    value = poles.get(ells=[2, 4]).value()
    assert value.size == poles.get(2).size + poles.get(4).size
    poles3 = poles.at([{'ells': 2}, {'ells': 4}]).clone(value=value + 10.)
    assert np.allclose(poles3.get(ells=[2, 4]).value(), value + 10.)

    pole = poles.get(ells=0)
    pnew, transform = pole.at.hook(lambda new, transform: (new, transform))().match(pole)
    assert transform.ndim == 1
    pnew, transform = poles.at.hook(lambda new, transform: (new, transform))().match(poles)
    assert transform.ndim == 1
    spoles = poles.select(k=(0., 0.1))
    pnew, transform = poles.at.hook(lambda new, transform: (new, transform))().match(spoles)
    assert transform.ndim == 1
    assert transform.size == spoles.size
    assert all(p.coords('k').max() < 0.1 for p in pnew)

    bao = ObservableTree([ObservableLeaf(value=np.ones(1)) for i in [0, 1]], parameters=['qiso', 'qap'])
    tree = ObservableTree([poles, bao], observables=['spectrum', 'bao'])
    cov = CovarianceMatrix(value=np.eye(tree.size), observable=tree)
    observable = tree.select(k=slice(0, None, 5))
    cov2 = cov.at.observable.match(observable)
    observable = tree.at(observables='spectrum', ells=[0]).select(k=slice(0, None, 5))
    observable = tree.at(observables='spectrum').get(ells=[0])
    cov2 = cov.at.observable.match(observable)
    assert np.allclose(cov2.observable.value(), observable.value())

    at = poles.at.hook(lambda new, transform: new)(2)
    poles2 = at.select(k=slice(0, None, 2))
    poles2 = poles.at(0).select(k=(0., 0.1))
    assert poles2.get(0).k.size == poles.get(0).k.size // 2

    poles2 = poles.at(2).at(k=(0.04, 0.14)).select(k=slice(0, None, 2))
    assert len(poles2.get(2).k) < len(poles.get(2).k)

    poles2 = poles.at(2).at(k=(0.1, 0.3)).select(k=slice(0, None, 2))
    assert len(poles2.get(2).k) < len(poles.get(2).k)

    poles2 = poles.at(2).at(k=(0.04, 0.14)).select(k=(0.1, 0.12)) #slice(0, None, 2))
    assert len(poles2.get(2).k) == 24

    poles2 = poles.at(2).clone(value=np.zeros(poles.get(2).size))
    assert np.allclose(poles2.get(2).value(), 0.)
    assert not np.allclose(poles2.value(), 0.)

    def get_counts():
        s_edges = np.linspace(0., 100., 21)
        s_edges = np.column_stack([s_edges[:-1], s_edges[1:]])
        mu_edges = np.linspace(-1., 1., 11)
        mu_edges = np.column_stack([mu_edges[:-1], mu_edges[1:]])
        s, mu = np.mean(s_edges, axis=-1), np.mean(mu_edges, axis=-1)
        rng = np.random.RandomState(seed=42)
        counts = 1. + rng.uniform(size=(s.size, mu.size))
        counts = Count2(counts=counts, norm=np.ones_like(counts), s=s, mu=mu, s_edges=s_edges, mu_edges=mu_edges, coords=['s', 'mu'], attrs=dict(los='x'))
        return counts

    counts = get_counts()
    tree = ObservableTree([counts, counts], keys=['DD', 'RR'])
    at = tree.at.hook(lambda new, transform: new)('DD')
    tree2 = at.select(mu=slice(0, None, 2))
    assert tree2.get('DD').shape[1] == tree.get('DD').shape[1] // 2

    tree = ObservableTree([tree, poles], observables=['correlation', 'spectrum'])
    tree2 = tree.at(observables='spectrum').at(0).select(k=(0., 0.1))
    assert np.all(tree2.get(observables='spectrum', ells=0).k < 0.1)


def test_clone_get_select_checks():
    import warnings

    leaves = [ObservableLeaf(coords=['k'], k=np.arange(4.), value=np.arange(4.) + 4. * i) for i in range(2)]
    tree = ObservableTree(leaves, g=[0, 1])

    # clone requires the concatenated array to match the total size of the tree
    assert np.allclose(tree.clone(value=np.arange(8.)).value(), np.arange(8.))
    for size in [7, 9]:
        with pytest.raises(ValueError):
            tree.clone(value=np.arange(1. * size))
    with pytest.raises(ValueError):
        tree.at(g=0).clone(value=np.arange(5.))
    # ... and the list of values to have one entry per branch
    assert np.allclose(tree.clone(value=[np.zeros(4), None]).value(), [0.] * 4 + list(np.arange(4.) + 4.))
    with pytest.raises(ValueError):
        tree.clone(value=[np.zeros(4)])
    assert np.allclose(tree.at(g=0).clone(value=np.zeros(4)).value(), [0.] * 4 + list(np.arange(4.) + 4.))

    # get() without label is the identity, even with a single branch
    single = ObservableTree([tree], i=[0])
    assert single.get() == single
    assert single.get(i=0) == tree

    # selecting an unknown coordinate warns
    other = ObservableTree([ObservableLeaf(coords=['s'], s=np.arange(4.), value=np.arange(4.))], g=[2])
    mixed = ObservableTree([tree, other], o=['a', 'b'])
    for observable in [leaves[0], tree, mixed, tree.at(g=0)]:
        with pytest.warns(UserWarning):
            observable.select(bogus=(0., 1.))
    # but a coordinate found in a single leaf does not
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert [leaf.value().shape for leaf in mixed.select(k=(0., 2.)).flatten(level=None)] == [(3,), (3,), (4,)]


def test_flatten_nested():

    def spectrum(ells=(0, 2, 4), n=4):
        e = np.linspace(0., 0.2, n + 1)
        e = np.column_stack([e[:-1], e[1:]])
        return Mesh2SpectrumPoles([Mesh2SpectrumPole(k=np.mean(e, axis=-1), k_edges=e, num_raw=np.arange(float(n)), ell=ell) for ell in ells], ells=list(ells))

    def names(x):
        return [names(v) for v in x] if isinstance(x, list) else type(x).__name__

    tree = ObservableTree([spectrum(), spectrum(ells=(0, 2))], observables=['data', 'mock'])
    assert names(tree.flatten(level=None)) == ['Mesh2SpectrumPole'] * 5
    assert names(tree.flatten(level=None, nested=True)) == [['Mesh2SpectrumPole'] * 3, ['Mesh2SpectrumPole'] * 2]
    assert names(tree.flatten(level=1, nested=True)) == ['Mesh2SpectrumPoles'] * 2

    branches, labels = tree.flatten(level=None, nested=True, return_labels=True)
    assert names(branches) == names(tree.flatten(level=None, nested=True))  # labels follow the same structure
    assert labels == [[{'observables': 'data', 'ells': ell} for ell in [0, 2, 4]],
                      [{'observables': 'mock', 'ells': ell} for ell in [0, 2]]]
    # nesting is the only difference: flattening the nested labels gives the flat ones back
    assert tree.flatten(level=None, return_labels=True)[1] == [label for sub in labels for label in sub]
    _, _, strlabels = tree.flatten(level=None, nested=True, return_labels=True, return_strlabels=True)
    assert strlabels[1] == [{'observables': 'mock', 'ells': str(ell)} for ell in [0, 2]]

    # branches need not have the same depth: one that stops earlier stays scalar
    # value(nested=True) follows the same structure, and still concatenates to value()
    def shapes(x):
        return [shapes(v) for v in x] if isinstance(x, list) else x.shape

    assert shapes(tree.value(nested=True)) == [[(4,)] * 3, [(4,)] * 2]
    assert shapes(tree.value(concatenate=False)) == [(12,), (8,)]
    assert np.allclose(np.concatenate([value for sub in tree.value(nested=True) for value in sub]), tree.value())

    mixed = ObservableTree([spectrum(), ObservableLeaf(value=np.ones(2))], observables=['spectrum', 'bao'])
    assert names(mixed.flatten(level=None, nested=True)) == [['Mesh2SpectrumPole'] * 3, 'ObservableLeaf']
    assert shapes(mixed.value(nested=True)) == [[(4,)] * 3, (2,)]

    # values are only raveled to be concatenated: a multi-dimensional leaf keeps its shape
    leaf2d = ObservableLeaf(xi=np.arange(55.).reshape(11, 5), s=np.linspace(0., 200., 11), mu=np.linspace(-1., 1., 5), coords=['s', 'mu'])
    tree2d = ObservableTree([leaf2d, leaf2d], observables=['a', 'b'])
    assert tree2d.value().shape == (110,)
    assert shapes(tree2d.value(concatenate=False)) == [(11, 5), (11, 5)]
    assert shapes(tree2d.value(nested=True)) == [(11, 5), (11, 5)]
    assert mixed.flatten(level=None, nested=True, return_labels=True)[1][1] == {'observables': 'bao'}

    deep = ObservableTree([tree, tree], stage=['pre', 'post'])
    assert names(deep.flatten(level=None, nested=True)) == [[['Mesh2SpectrumPole'] * 3, ['Mesh2SpectrumPole'] * 2]] * 2

    # a leaf, or a tree stopped on itself, comes back as is
    assert names(types.tree_flatten(spectrum().get(0), nested=True)) == 'Mesh2SpectrumPole'
    n = 6
    kw = dict(s=np.arange(float(n)), s_edges=np.column_stack([np.arange(float(n)), np.arange(1., n + 1.)]), coords=['s'])
    corr = Count2Correlation(estimator='DD / RR', DD=Count2(counts=np.arange(float(n)), **kw), RR=Count2(counts=np.ones(n), **kw))
    assert names(corr.flatten(nested=True)) == ['Count2', 'Count2']
    assert names(types.tree_flatten(corr, nested=True)) == 'Count2Correlation'


def test_unflatten():

    def spectrum(ells=(0, 2, 4), n=4):
        e = np.linspace(0., 0.2, n + 1)
        e = np.column_stack([e[:-1], e[1:]])
        return Mesh2SpectrumPoles([Mesh2SpectrumPole(k=np.mean(e, axis=-1), k_edges=e, num_raw=np.arange(float(n)), ell=ell) for ell in ells], ells=list(ells))

    tree = ObservableTree([spectrum(), spectrum(ells=(0, 2))], observables=['data', 'mock'])

    # inverse of flatten, flat or nested, at every level
    for level in [1, 2, None]:
        assert tree.unflatten(tree.flatten(level=level), level=level) == tree
        assert tree.unflatten(tree.flatten(level=level, nested=True), level=level) == tree

    # branches are actually substituted, and the structure of treedef is kept
    leaves = tree.flatten(level=None)
    new = tree.unflatten([leaf.clone(value=2 * leaf.value()) for leaf in leaves], level=None)
    assert np.allclose(new.value(), 2 * tree.value())
    assert new.labels(level=None) == tree.labels(level=None)

    assert types.tree_unflatten(tree, types.tree_flatten(tree)) == tree
    assert types.tree_unflatten(tree, types.tree_flatten(tree, level=None), level=None) == tree

    # a wrong number of branches, or a wrong nesting, is caught
    for leaves in [tree.flatten(level=None)[:-1], [tree.flatten(level=None)]]:
        try:
            tree.unflatten(leaves, level=None)
        except ValueError:
            pass
        else:
            raise AssertionError('mismatched input not caught')

    mixed = ObservableTree([spectrum(), ObservableLeaf(value=np.ones(2))], observables=['spectrum', 'bao'])
    assert mixed.unflatten(mixed.flatten(level=None, nested=True), level=None) == mixed

    n = 6
    kw = dict(s=np.arange(float(n)), s_edges=np.column_stack([np.arange(float(n)), np.arange(1., n + 1.)]), coords=['s'])
    corr = Count2Correlation(estimator='DD / RR', DD=Count2(counts=np.arange(float(n)), **kw), RR=Count2(counts=np.ones(n), **kw))
    assert corr.unflatten(corr.flatten()) == corr

    # match takes a treedef, positionally or by keyword
    treedef = spectrum(ells=(2, 0), n=2)
    assert spectrum().match(treedef).labels() == [{'ells': 2}, {'ells': 0}]
    assert spectrum().match(treedef=treedef).labels() == [{'ells': 2}, {'ells': 0}]


def test_at_getitem():
    # Indexing a slab replaces it in place, exactly as select does, leaving the rest of the observable untouched
    n = 10
    edges = np.column_stack([np.arange(float(n)), np.arange(1., n + 1.)])
    leaf = ObservableLeaf(xi=np.arange(float(n)), s=np.arange(float(n)), s_edges=edges, coords=['s'])

    assert np.array_equal(np.asarray(leaf.at[...][::2]), np.arange(0., n, 2.))
    for masks, expected in [(slice(None, None, 2), [0., 1., 2., 4., 6., 8., 9.]),
                            ([0, 3], [0., 1., 2., 5., 8., 9.]),
                            (slice(1, 4), [0., 1., 3., 4., 5., 8., 9.])]:
        new = leaf.at[2:8][masks]
        assert np.array_equal(np.asarray(new), expected)
        # coords and edges follow the values
        assert np.array_equal(new.s, np.array(expected))
        assert np.array_equal(new.s_edges[:, 0], np.array(expected))
    # a pure selection within the slab must agree with select
    assert np.array_equal(np.asarray(leaf.at[2:8][1:4]), np.asarray(leaf.at[2:8].select(s=slice(1, 4))))

    leaf2 = ObservableLeaf(xi=np.arange(20.).reshape(4, 5), s=np.arange(4.), mu=np.arange(5.), coords=['s', 'mu'])
    assert np.array_equal(np.asarray(leaf2.at[1:3, 1:4][:, ::2]), np.arange(20.).reshape(4, 5)[:, [0, 1, 3, 4]])

    # the hook transform indexes the original, flattened observable
    def hook(new, transform): return new, transform

    new, transform = leaf.at.hook(hook)[2:8][::2]
    assert np.array_equal(transform, [0, 1, 2, 4, 6, 8, 9])
    assert np.array_equal(np.asarray(leaf).ravel()[transform], np.asarray(new))

    def get_poles():
        e = np.linspace(0., 0.2, n + 1)
        e = np.column_stack([e[:-1], e[1:]])
        return Mesh2SpectrumPoles([Mesh2SpectrumPole(k=np.mean(e, axis=-1), k_edges=e, num_raw=np.arange(float(n)) + 100 * ell, ell=ell) for ell in [0, 2]], ells=[0, 2])

    tree = get_poles()
    assert np.array_equal(tree.at()[::2].value(), np.concatenate([np.arange(0., n, 2.), 200. + np.arange(0., n, 2.)]))
    # only the requested branch is indexed
    assert np.array_equal(tree.at(0)[::2].value(), np.concatenate([np.arange(0., n, 2.), 200. + np.arange(float(n))]))
    new, transform = tree.at.hook(hook)()[::2]
    assert np.allclose(tree.value()[np.asarray(transform)], new.value())

    # LeafLikeObservableTree indexes all its branches
    kw = dict(s=np.arange(float(n)), s_edges=edges, coords=['s'])
    corr = Count2Correlation(estimator='DD / RR', DD=Count2(counts=np.arange(float(n)), **kw), RR=Count2(counts=np.ones(n), **kw))
    assert np.array_equal(corr[::2].value(), np.arange(0., n, 2.))


def test_matrix(show=False):

    test_dir = Path('_tests')

    def get_spectrum(size=40, seed=None):
        ells = [0, 2, 4]
        rng = np.random.RandomState(seed=seed)
        spectrum = []
        for ell in ells:
            k_edges = np.linspace(0., 0.2, size + 1)
            k_edges = np.column_stack([k_edges[:-1], k_edges[1:]])
            k = np.mean(k_edges, axis=-1)
            spectrum.append(Mesh2SpectrumPole(k=k, k_edges=k_edges, num_raw=rng.uniform(size=k.size)))
        return Mesh2SpectrumPoles(spectrum, ells=ells)

    observable = get_spectrum(size=40)
    theory = get_spectrum(size=60)
    rng = np.random.RandomState(seed=None)
    value = rng.uniform(0., 1., size=(40 * 3, 60 * 3))
    winmat = WindowMatrix(value=value, observable=observable, theory=theory)
    obs = winmat.observable.select(k=slice(0, None, 2))
    assert isinstance(obs, Mesh2SpectrumPoles)

    winmat2 = types.sum([winmat, winmat])
    assert np.allclose(winmat2.value(), winmat.value())
    assert np.allclose(winmat2.observable.value(), winmat.observable.value())

    matrix2 = winmat.at.theory.select(k=slice(0, None, 2))
    assert np.allclose(matrix2.value().sum(axis=-1), winmat.value().sum(axis=-1))
    assert matrix2.shape[1] == winmat.shape[1] // 2
    winmat.plot(show=show)

    assert winmat.dot(winmat.theory).shape == (winmat.shape[0],)
    assert winmat.dot(winmat.theory, return_type=None).labels(level=None, return_type='flatten') == winmat.observable.labels(level=None, return_type='flatten')

    def test(matrix):
        fn = test_dir / 'matrix.h5'
        matrix.write(fn, locking=False)
        matrix = read(fn)

        matrix2 = matrix.at.observable.at(2).select(k=slice(0, None, 2))
        assert matrix2.shape[0] < matrix.shape[0]
        assert matrix2.observable.get(2).size == matrix.observable.get(2).size // 2

        matrix2 = matrix.at.observable.at(2).at[...].select(k=slice(0, None, 2))
        assert matrix2.shape[0] < matrix.shape[0]
        assert matrix2.observable.get(2).size == matrix.observable.get(2).size // 2

        matrix2 = matrix.at.observable.at(2).at(k=(0.05, 0.15)).select(k=slice(0, None, 2))
        assert matrix2.shape[0] < matrix.shape[0]

        matrix2 = matrix.at.observable.get([0, 2])
        assert matrix2.shape[0] == matrix.shape[0] * 2 // 3

        if hasattr(matrix, 'theory'):
            matrix2 = matrix.at.theory.select(k=slice(0, 5, 1))
            matrix3 = matrix2.at.theory.match(matrix.theory)
            assert matrix3.shape[1] == matrix.shape[1]

            assert matrix3.theory.size == matrix3.shape[1]
            assert np.allclose(matrix3.value()[:, :5], matrix.value()[:, :5])
            assert np.allclose(matrix3.value()[:, 5:matrix2.theory.get(0).size], 0.)

    test(winmat)
    winmat.plot_slice(indices=2, show=show)

    value = rng.uniform(0., 1., size=(40 * 3, 40 * 3))
    covmat = CovarianceMatrix(value=value, observable=observable)

    assert np.allclose(covmat.inv(level=1), covmat.inv(level=0))
    assert covmat.std().size == covmat.shape[0]
    assert covmat.corrcoef().shape == covmat.shape
    covmat.plot(show=show)
    covmat.plot_diag(show=show)
    covmat.plot_slice(indices=2, show=show)
    test(covmat)

    covmat = types.cov([get_spectrum(size=40, seed=seed) for seed in range(100)])
    covmat.plot(show=show)


def test_angular(show=False):
    from lsstypes import Angular2Spectrum, Angular3Spectrum
    test_dir = Path('_tests')
    test_dir.mkdir(exist_ok=True)
    rng = np.random.RandomState(seed=42)

    def get_angular2(edges):
        ell_edges = np.column_stack([edges[:-1], edges[1:]])
        ell = np.mean(ell_edges, axis=-1)
        nmodes = np.array([np.sum(2 * np.arange(*edge) + 1) for edge in ell_edges])
        return Angular2Spectrum(ell=ell, ell_edges=ell_edges, num_raw=rng.uniform(size=ell.size), num_shotnoise=0.1 * np.ones(ell.size),
                                norm=2. * np.ones(ell.size), nmodes=nmodes, attrs={'zeff': 0.5})

    num_raw = rng.uniform(size=10)
    cl = Angular2Spectrum(ell=np.arange(10.), num_raw=num_raw, num_shotnoise=0.1 * np.ones(10), norm=2. * np.ones(10))
    assert np.allclose(cl.value(), (num_raw - 0.1) / 2.)
    clkg = get_angular2(np.arange(20, 1001, 30))
    assert clkg.coords('ell').shape == clkg.value().shape
    sel = clkg.select(ell=(100, 600))
    assert isinstance(sel, Angular2Spectrum) and np.all((sel.coords('ell') >= 100) & (sel.coords('ell') <= 600))

    # I/O: the registered type is read back as itself
    for name in ['angular2.h5', 'angular2.pkl', 'angular2.txt']:
        fn = test_dir / name
        clkg.write(fn)
        clkg2 = read(fn)
        assert type(clkg2) is Angular2Spectrum and clkg2 == clkg

    # Within a tree, window matrix and covariance, as a joint C_ell^{kappa g} + C_ell^{kappa kappa} likelihood would hold them
    clkk = get_angular2(np.arange(40, 801, 40))
    observable = ObservableTree([clkg, clkk], observables=['clkg', 'clkk'])
    theory = ObservableTree([Angular2Spectrum(ell=np.arange(2, 1201, dtype='f8'), num_raw=np.zeros(1199)) for _ in range(2)], observables=['clkg', 'clkk'])
    winmat = WindowMatrix(value=rng.uniform(size=(observable.size, theory.size)), observable=observable, theory=theory)
    fn = test_dir / 'angular2_window.h5'
    winmat.write(fn)
    winmat2 = read(fn)
    assert isinstance(winmat2.observable.get(observables='clkg'), Angular2Spectrum)
    assert winmat2.dot(theory).shape == (observable.size,)
    winmat3 = winmat2.at.observable.at(observables='clkg').select(ell=(100, 600))
    assert winmat3.shape[0] == observable.size - clkg.size + sel.size
    covmat = CovarianceMatrix(value=np.diag(rng.uniform(1., 2., size=observable.size)), observable=observable)
    covmat2 = covmat.at.observable.match(winmat3.observable)
    assert covmat2.shape == (winmat3.shape[0],) * 2

    # Angular bispectrum: raveled band triplets
    edges = np.arange(10, 211, 20)
    edges = np.column_stack([edges[:-1], edges[1:]])
    index = np.array([(i, j, k) for i in range(len(edges)) for j in range(i, len(edges)) for k in range(j, len(edges))])
    ell_edges = np.stack([edges[index[:, iaxis]] for iaxis in range(3)], axis=1)
    b = Angular3Spectrum(ell=ell_edges.mean(axis=-1), ell_edges=ell_edges, num_raw=rng.uniform(size=len(index)))
    fn = test_dir / 'angular3.h5'
    b.write(fn)
    b2 = read(fn)
    assert type(b2) is Angular3Spectrum and b2 == b


def test_likelihood():

    test_dir = Path('_tests')

    def get_spectrum(size=40, seed=None):
        ells = [0, 2, 4]
        rng = np.random.RandomState(seed=seed)
        spectrum = []
        for ell in ells:
            k_edges = np.linspace(0., 0.2, size + 1)
            k_edges = np.column_stack([k_edges[:-1], k_edges[1:]])
            k = np.mean(k_edges, axis=-1)
            spectrum.append(Mesh2SpectrumPole(k=k, k_edges=k_edges, num_raw=rng.uniform(size=k.size)))
        return Mesh2SpectrumPoles(spectrum, ells=ells)

    def get_bao(seed=None):
        rng = np.random.RandomState(seed=seed)
        alpha = rng.normal(loc=1., scale=0.01, size=2)
        return ObservableLeaf(value=alpha)

    def get_observable(seed=None):
        return ObservableTree([get_spectrum(seed=seed), get_bao(seed=seed)], observables=['spectrum', 'bao'])

    observable = get_observable(seed=42)
    window = WindowMatrix(observable=observable, theory=observable.copy(), value=np.eye(observable.size))
    covariance = types.cov([get_observable(seed=seed) for seed in range(500)])

    likelihood = GaussianLikelihood(observable=observable, window=window, covariance=covariance)

    fn = test_dir / 'likelihood.h5'
    likelihood.write(fn, locking=False)
    likelihood = read(fn)

    likelihood = likelihood.at.observable.get('spectrum')

    likelihood2 = likelihood.at.observable.select(k=(0.05, 0.15))
    assert likelihood2.window.shape[0] < likelihood.window.shape[0]

    likelihood2 = likelihood.at.observable.get([0])
    assert likelihood2.window.shape[0] < likelihood.window.shape[0]

    likelihood2 = likelihood.at.observable.at(2).at[...].select(k=slice(0, None, 2))
    assert likelihood2.observable.get(2).size == likelihood.observable.get(2).size // 2

    chi2 = likelihood2.chi2(window.theory)


def test_dict():

    test_dir = Path('_tests')

    def get_spectrum(size=40, seed=None):
        ells = [0, 2, 4]
        rng = np.random.RandomState(seed=seed)
        spectrum = []
        for ell in ells:
            k_edges = np.linspace(0., 0.2, size + 1)
            k_edges = np.column_stack([k_edges[:-1], k_edges[1:]])
            k = np.mean(k_edges, axis=-1)
            spectrum.append(Mesh2SpectrumPole(k=k, k_edges=k_edges, num_raw=rng.uniform(size=k.size)))
        return Mesh2SpectrumPoles(spectrum, ells=ells)

    def get_bao(seed=None):
        rng = np.random.RandomState(seed=seed)
        alpha = rng.normal(loc=1., scale=0.01, size=2)
        return ObservableLeaf(value=alpha)

    def get_observable(seed=None):
        return ObservableTree([get_spectrum(seed=seed), get_bao(seed=seed)], observables=['spectrum', 'bao'])

    observable = get_observable(seed=42)
    window = WindowMatrix(observable=observable, theory=observable.copy(), value=np.eye(observable.size))
    covariance = types.cov([get_observable(seed=seed) for seed in range(100)])

    likelihood = dict(observable=observable, window=window, covariance=covariance)
    for name in ['dict.h5', 'dict.pkl']:
        fn = test_dir / name
        write(fn, likelihood)
        likelihood2 = read(fn)
        assert isinstance(likelihood2, dict)
        assert likelihood2 == likelihood


def test_rebin():

    def get_counts():
        s_edges = np.linspace(0., 100., 21)
        s_edges = np.column_stack([s_edges[:-1], s_edges[1:]])
        mu_edges = np.linspace(-1., 1., 11)
        mu_edges = np.column_stack([mu_edges[:-1], mu_edges[1:]])
        s, mu = np.mean(s_edges, axis=-1), np.mean(mu_edges, axis=-1)
        rng = np.random.RandomState(seed=42)
        counts = 1. + rng.uniform(size=(s.size, mu.size))
        counts = Count2(counts=counts, norm=np.ones_like(counts), s=s, mu=mu, s_edges=s_edges, mu_edges=mu_edges, coords=['s', 'mu'], attrs=dict(los='x'))
        return counts

    def toarray(transform):
        if hasattr(transform, 'toarray'):
            return transform.toarray()
        return transform

    counts = get_counts()
    matrix = toarray(counts._transform(slice(1, None, 2), axis=1, name='normalized_counts', full=True))
    assert matrix.shape[1] == counts.size
    tmp = matrix.dot(counts.normalized_counts.ravel())
    matrix = toarray(counts._transform(slice(1, None, 2), axis=1, name='normalized_counts'))
    tmp2 = np.moveaxis(np.tensordot(matrix, counts.normalized_counts, axes=(1, 1)), 0, 1).ravel()
    assert np.allclose(tmp, tmp2)
    counts2 = counts.select(s=slice(0, None, 2))
    assert counts2.shape[0] == counts.shape[0] // 2
    assert np.allclose(np.mean(counts2.normalized_counts), 2 * np.mean(counts.normalized_counts))
    counts3 = counts2.select(mu=slice(0, None, 2))
    assert counts3.shape[1] == counts.shape[1] // 2
    assert np.allclose(np.mean(counts3.normalized_counts), 2 * np.mean(counts2.normalized_counts))


def test_types(show=False):

    test_dir = Path('_tests')

    def get_mesh2_spectrum(seed=42):
        ells = [0, 2, 4]
        rng = np.random.RandomState(seed=seed)
        spectrum = []
        for ell in ells:
            k_edges = np.linspace(0., 0.2, 41)
            k_edges = np.column_stack([k_edges[:-1], k_edges[1:]])
            k = np.mean(k_edges, axis=-1)
            spectrum.append(Mesh2SpectrumPole(k=k, k_edges=k_edges, num_raw=rng.uniform(size=k.size)))
        return Mesh2SpectrumPoles(spectrum, ells=ells)

    def get_mesh_spectrum3(seed=42, basis='sugiyama', full=False):
        ells = [0, 2]
        rng = np.random.RandomState(seed=seed)

        assert basis in ['sugiyama', 'sugiyama-diagonal', 'scoccimarro', 'scoccimarro-equilateral']
        if 'scoccimarro' in basis: ndim = 3
        else: ndim = 2

        spectrum = []
        for ell in ells:
            uedges = np.linspace(0., 0.2, 41)
            uedges = [np.column_stack([uedges[:-1], uedges[1:]])] * ndim
            k = [np.mean(uedge, axis=-1) for uedge in uedges]
            nmodes1d = [np.ones(uedge.shape[0], dtype='i') for uedge in uedges]

            def _product(array):
                if not isinstance(array, (tuple, list)):
                    array = [array] * ndim
                if 'diagonal' in basis or 'equilateral' in basis:
                    grid = [np.array(array[0])] * ndim
                else:
                    grid = np.meshgrid(*array, sparse=False, indexing='ij')
                return np.column_stack([tmp.ravel() for tmp in grid])

            def get_order_mask(edges):
                xmid = _product([np.mean(edge, axis=-1) for edge in edges])
                mask = True
                for i in range(xmid.shape[1] - 1): mask &= xmid[:, i] <= xmid[:, i + 1]  # select k1 <= k2 <= k3...
                return mask

            mask = get_order_mask(uedges)
            if full: mask = Ellipsis
            # of shape (nbins, ndim, 2)
            k_edges = np.concatenate([_product([edge[..., 0] for edge in uedges])[..., None], _product([edge[..., 1] for edge in uedges])[..., None]], axis=-1)[mask]
            k = _product(k)[mask]
            nmodes = np.prod(_product(nmodes1d)[mask], axis=-1)
            k = np.mean(k_edges, axis=-1)
            spectrum.append(Mesh3SpectrumPole(k=k, k_edges=k_edges, nmodes=nmodes, num_raw=rng.uniform(size=k.shape[0])))
        return Mesh3SpectrumPoles(spectrum, ells=ells)

    def get_mesh2_correlation(seed=42):
        ells = [0, 2, 4]
        rng = np.random.RandomState(seed=seed)
        correlation = []
        for ell in ells:
            s_edges = np.linspace(0., 200, 41)
            s_edges = np.column_stack([s_edges[:-1], s_edges[1:]])
            s = np.mean(s_edges, axis=-1)
            correlation.append(Mesh2CorrelationPole(s=s, s_edges=s_edges, num_raw=rng.uniform(size=s.size)))
        return Mesh2CorrelationPoles(correlation, ells=ells)

    def get_mesh3_correlation(seed=42, basis='sugiyama', full=False):
        ells = [0, 2]
        rng = np.random.RandomState(seed=seed)

        assert basis in ['sugiyama', 'sugiyama-diagonal']
        if 'scoccimarro' in basis:
            ndim = 3
            ells = [0, 2]
        else:
            ndim = 2
            ells = [(0, 0, 0), (2, 0, 2)]

        correlation = []
        for ell in ells:
            uedges = np.linspace(0., 100, 41)
            uedges = [np.column_stack([uedges[:-1], uedges[1:]])] * ndim
            s = [np.mean(uedge, axis=-1) for uedge in uedges]
            nmodes1d = [np.ones(uedge.shape[0], dtype='i') for uedge in uedges]

            def _product(array):
                if not isinstance(array, (tuple, list)):
                    array = [array] * ndim
                if 'diagonal' in basis or 'equilateral' in basis:
                    grid = [np.array(array[0])] * ndim
                else:
                    grid = np.meshgrid(*array, sparse=False, indexing='ij')
                return np.column_stack([tmp.ravel() for tmp in grid])

            def get_order_mask(edges):
                xmid = _product([np.mean(edge, axis=-1) for edge in edges])
                mask = True
                for i in range(xmid.shape[1] - 1): mask &= xmid[:, i] <= xmid[:, i + 1]  # select k1 <= k2 <= k3...
                return mask

            mask = get_order_mask(uedges)
            if full: mask = Ellipsis
            # of shape (nbins, ndim, 2)
            s_edges = np.concatenate([_product([edge[..., 0] for edge in uedges])[..., None], _product([edge[..., 1] for edge in uedges])[..., None]], axis=-1)[mask]
            s = _product(s)[mask]
            nmodes = np.prod(_product(nmodes1d)[mask], axis=-1)
            k = np.mean(s_edges, axis=-1)
            correlation.append(Mesh3CorrelationPole(s=s, s_edges=s_edges, nmodes=nmodes, num_raw=rng.uniform(size=k.shape[0])))
        return Mesh3CorrelationPoles(correlation, ells=ells)

    def get_count(mode='smu', seed=42):
        rng = np.random.RandomState(seed=seed)
        if mode == 'smu':
            coords = ['s', 'mu']
            edges = [np.linspace(0., 200., 201), np.linspace(-1., 1., 101)]
        if mode == 'rppi':
            coords = ['rp', 'pi']
            edges = [np.linspace(0., 200., 51), np.linspace(-20., 20., 101)]
        if mode == 'theta':
            coords = ['theta']
            edges = [np.linspace(0., 20., 21)]

        edges = [np.column_stack([edge[:-1], edge[1:]]) for edge in edges]
        coords_values = [np.mean(edge, axis=-1) for edge in edges]

        counts = 1. + rng.uniform(size=tuple(v.size for v in coords_values))
        return Count2(counts=counts, norm=np.ones_like(counts), **{coord: value for coord, value in zip(coords, coords_values)},
                      **{f'{coord}_edges': value for coord, value in zip(coords, edges)}, coords=coords, attrs=dict(los='x'))

    def get_correlation(mode='smu', seed=42):
        counts = {label: get_count(mode=mode, seed=seed + i) for i, label in enumerate(['DD', 'DR', 'RD', 'RR'])}
        return Count2Correlation(**counts)

    def get_correlation_jackknife(mode='smu', seed=42):
        def get_count_jk(seed=42):
            realizations = list(range(24))
            ii_counts = {ireal: get_count(mode=mode, seed=seed + ireal) for ireal in realizations}
            ij_counts = {ireal: get_count(mode=mode, seed=seed + ireal + 1) for ireal in realizations}
            ji_counts = {ireal: get_count(mode=mode, seed=seed + ireal + 2) for ireal in realizations}
            return Count2Jackknife(ii_counts, ij_counts, ji_counts)

        counts = {label: get_count_jk(seed=seed + i) for i, label in enumerate(['DD', 'DR', 'RD', 'RR'])}
        return Count2JackknifeCorrelation(**counts)

    spectrum = get_mesh2_spectrum()
    spectrum.plot(show=show)
    spectrum2 = spectrum.select(k=slice(0, None, 2))

    spectrum = types.sum([get_mesh2_spectrum(seed=seed) for seed in range(2)])
    assert np.allclose(spectrum.get(0).norm, 2)
    spectrum = types.mean([get_mesh2_spectrum(seed=seed) for seed in range(2)])
    spectrum2 = types.join([get_mesh2_spectrum().get(ells=[0, 2]), get_mesh2_spectrum().get(ells=[4])])
    assert spectrum2.labels(return_type='flatten') == [{'ells': 0}, {'ells': 2}, {'ells': 4}]

    fn = test_dir / 'spectrum.txt'
    spectrum.write(fn)
    spectrum2 = read(fn)
    assert spectrum2 == spectrum

    all_spectrum, all_labels = [], []
    z = [0.2, 0.4, 0.6]
    for iz, zz in enumerate(z):
        spectrum = get_mesh2_spectrum()
        spectrum.attrs['zeff'] = zz
        all_spectrum.append(spectrum)
        all_labels.append(f'z{iz:d}')
    all_spectrum = ObservableTree(all_spectrum, z=all_labels)
    all_spectrum.write(fn)
    all_spectrum = read(fn)
    all_spectrum.get('z0').plot(show=show)

    for basis in ['sugiyama', 'sugiyama-diagonal', 'scoccimarro', 'scoccimarro-equilateral']:
        if basis in ['sugiyama', 'scoccimarro']:
            spectrum = get_mesh_spectrum3(basis=basis, full=True)
            spectrum2 = spectrum.unravel()
            for pole in spectrum2:
                assert len(pole.shape) > 1
            if basis != 'scoccimarro':
                spectrum2.plot(show=show)
            spectrum2 = spectrum2.ravel()
            for pole in spectrum2:
                assert len(pole.shape) == 1
            assert spectrum2 == spectrum

        spectrum = get_mesh_spectrum3(basis=basis)
        spectrum.plot(show=show)
        spectrum2.plot(show=show)
        spectrum2 = spectrum.select(k=slice(0, None, 2))
        spectrum2 = spectrum.select(k=(0., 0.15))
        spectrum2 = spectrum.select(k=[(0., 0.1), (0., 0.15)])
        fn = test_dir / 'spectrum.h5'
        spectrum.write(fn)
        spectrum2 = read(fn)
        assert spectrum2 == spectrum

    correlation = get_mesh2_correlation()
    correlation.plot(show=show)
    correlation2 = correlation.select(s=slice(0, None, 2))
    correlation = types.sum([get_mesh2_correlation(seed=seed) for seed in range(2)])
    assert np.allclose(correlation.get(0).norm, 2)

    correlation = types.mean([get_mesh2_correlation(seed=seed) for seed in range(2)])
    correlation2 = types.join([get_mesh2_correlation().get(ells=[0, 2]), get_mesh2_correlation().get(ells=[4])])
    assert correlation2.labels(return_type='flatten') == [{'ells': 0}, {'ells': 2}, {'ells': 4}]

    fn = test_dir / 'correlation.txt'
    correlation.write(fn)
    correlation2 = read(fn)
    assert correlation2 == correlation

    for basis in ['sugiyama', 'sugiyama-diagonal']:
        if basis in ['sugiyama', 'scoccimarro']:
            correlation = get_mesh3_correlation(basis=basis, full=True)
            correlation2 = correlation.unravel()
            for pole in correlation2:
                assert len(pole.shape) > 1
            if basis != 'scoccimarro':
                correlation2.plot(show=show)
            correlation2 = correlation2.ravel()
            for pole in correlation2:
                assert len(pole.shape) == 1
            assert correlation2 == correlation

        correlation = get_mesh3_correlation(basis=basis)
        correlation.plot(show=show)
        correlation2.plot(show=show)
        correlation2 = correlation.select(s=slice(0, None, 2))
        correlation2 = correlation.select(s=(0., 0.15))
        correlation2 = correlation.select(s=[(0., 0.1), (0., 0.15)])
        fn = test_dir / 'correlation.h5'
        correlation.write(fn)
        correlation2 = read(fn)
        assert correlation2 == correlation

    correlation = get_correlation(mode='smu', seed=42)
    RR = correlation.get('RR')
    RR4 = RR.sum([RR] * 4)
    assert np.allclose(RR4.value(), RR.value())
    assert np.allclose(RR4.values('norm'), 4. * RR.values('norm'))
    correlations = [correlation, get_correlation(mode='smu', seed=84)]
    correlation2 = types.sum(correlations)
    assert np.allclose(correlation2.get('DD').values('norm'), sum(correlation.get('DD').values('norm') for correlation in correlations))
    assert np.allclose(correlation2.get('DD').values('counts'), sum(correlation.get('DD').values('counts') for correlation in correlations))
    assert np.allclose(correlation2.get('RR').values('norm'), sum(correlation.get('DD').values('norm') for correlation in correlations))
    RR2 = correlation2.get('RR').value()
    RRav = 0.
    for correlation in correlations:
        RRav += correlation.get('RR').values('normalized_counts') * correlation.get('DD').values('norm')
    RRav /= sum(correlation.get('DD').values('norm') for correlation in correlations)
    assert np.allclose(RR2, RRav)
    correlation2 = Count2Correlation(estimator='(DD - DR - RD + RR) / RR', **{name: correlation.get(name) for name in ['DD', 'DR', 'RD', 'RR']})
    assert np.allclose(correlation2.value(), correlation.value())
    correlation2 = correlation.select(s=slice(0, None, 2))
    correlation3 = correlation2.at(s=(20., 100.)).select(s=slice(0, None, 2))
    #print(correlation3.edges('s'))
    assert correlation2.shape[0] < correlation.shape[0]
    assert correlation3.shape[0] < correlation2.shape[0]
    value, window = correlation3.project(ells=[0, 2, 4], kw_window=dict(RR=correlation.get('RR')))
    value.plot(show=show)
    window.plot(show=show)

    value = correlation.project(wedges=[(-1., -2. / 3.), (1. / 2., 2. / 3.)])
    value.plot(show=show)
    assert value.get((-1., -2. / 3.)) == value.get('w1')
    assert value.get((1. / 2., 2. / 3.)) == value.get('w2')

    correlation = get_correlation_jackknife(mode='smu')
    assert len(correlation.realizations) == 24
    assert callable(correlation.realization)
    value, covariance, window = correlation.project(ells=[0, 2, 4], kw_covariance=dict(), kw_window=dict(resolution=2))
    value.plot(show=show)
    covariance.plot(show=show)
    window.plot(show=show)
    assert window.shape[1] == 2 * window.shape[0]
    correlation_no_jackknife = correlation.value(return_type=None)
    assert type(correlation_no_jackknife.get('DD')) is Count2

    value, covariance = correlation.project(wedges=[(-1., -2. / 3.), (1. / 2., 2. / 3.)], kw_covariance=dict())
    value.plot(show=show)
    covariance.plot(show=show)

    for mode in ['rppi', 'theta']:
        correlation = get_correlation_jackknife(mode=mode)
        value, covariance = correlation.project(kw_covariance=dict())
        if mode != 'theta': value.plot(show=show)
        covariance.plot(show=show)

    def get_count2poles(seed=42):
        ells = [0, 2, 4]

        def get_count2pole(ell):
            rng = np.random.RandomState(seed=seed + int(ell))
            coords = ['s']
            edges = [np.linspace(0., 200., 201)]
            edges = [np.column_stack([edge[:-1], edge[1:]]) for edge in edges]
            coords_values = [np.mean(edge, axis=-1) for edge in edges]
            counts = 1. + rng.uniform(size=tuple(v.size for v in coords_values))
            return Count2Pole(counts=counts, norm=np.ones_like(counts), **{coord: value for coord, value in zip(coords, coords_values)},
                        **{f'{coord}_edges': value for coord, value in zip(coords, edges)}, coords=coords, ell=ell, attrs=dict(los='x'))
        return Count2Poles([get_count2pole(ell) for ell in ells])

    def get_correlation2poles(seed=42):
        counts = {label: get_count2poles(seed=seed + i) for i, label in enumerate(['DD', 'DR', 'RD', 'RR'])}
        return Count2Correlation(**counts)

    def get_correlation2poles_jackknife(seed=42):
        def get_count_jk(seed=42):
            realizations = list(range(24))
            ii_counts = {ireal: get_count2poles(seed=seed + ireal) for ireal in realizations}
            ij_counts = {ireal: get_count2poles(seed=seed + ireal + 1) for ireal in realizations}
            ji_counts = {ireal: get_count2poles(seed=seed + ireal + 2) for ireal in realizations}
            return Count2PolesJackknife(ii_counts, ij_counts, ji_counts)

        counts = {label: get_count_jk(seed=seed + i) for i, label in enumerate(['DD', 'DR', 'RD', 'RR'])}
        return Count2JackknifeCorrelation(**counts)

    correlation = get_correlation2poles()
    assert isinstance(correlation.project(), Count2CorrelationPoles)

    poles2 = types.sum([correlation.get('DD')] * 2)
    for name in ['counts', 'norm']:
        assert np.allclose(poles2.get(ells=2).values(name), 2 * correlation.get(count_names='DD', ells=2).values(name))

    correlation2 = correlation + correlation
    for name in ['counts', 'norm']:
        assert np.allclose(correlation2.get(count_names='DD', ells=2).values(name), 2 * correlation.get(count_names='DD', ells=2).values(name))

    correlation = get_correlation2poles_jackknife()
    assert len(correlation.realizations) == 24
    assert callable(correlation.realization)
    value, covariance = correlation.project(kw_covariance=dict())
    value.plot(show=show)
    covariance.plot(show=show)
    correlation_no_jackknife = correlation.value(return_type=None)
    assert type(correlation_no_jackknife.get('DD')) is Count2Poles

    def get_count3(seed=42):

        rng = np.random.RandomState(seed=seed)

        coords = ['theta1', 'theta2']
        edges = [
            np.linspace(0., 20., 21),
            np.linspace(0., 20., 21),
        ]
        edges = [np.column_stack([edge[:-1], edge[1:]]) for edge in edges]
        coords_values = [np.mean(edge, axis=-1) for edge in edges]

        shape = tuple(v.size for v in coords_values)
        counts = 1. + rng.uniform(size=shape)
        norm = np.ones_like(counts)

        return Count3(counts=counts, norm=norm, theta1=coords_values[0], theta2=coords_values[1],
                            theta1_edges=edges[0], theta2_edges=edges[1], coords=coords, attrs=dict(los='x'))

    def get_correlation3(seed=42):
        labels = ['DDD', 'DDR', 'DRD', 'RDD', 'DRR', 'RDR', 'RRD', 'RRR']
        counts = {label: get_count3(seed=seed + i) for i, label in enumerate(labels)}
        return Count3Correlation(**counts)

    correlation = get_correlation3()
    correlation_binned = correlation.project()
    assert list(correlation_binned.ravel().coords()) == ['theta']
    types.mean([correlation_binned] * 3)
    types.cov([correlation_binned] * 3)

    def get_ells(ellmax=2):
        return [
            (ell, ellp, m)
            for ell in range(ellmax + 1)
            for ellp in range(ellmax + 1)
            for m in range(min(ell, ellp) + 1)
        ]

    def get_count3poles(seed=42, ellmax=2):
        ells = get_ells(ellmax)

        def get_count3pole(ell):
            rng = np.random.RandomState(seed=seed + 100 * ell[0] + 10 * ell[1] + ell[2])

            coords = ['s1', 's2']
            edges = [
                np.linspace(0., 200., 21),
                np.linspace(0., 200., 21),
            ]
            edges = [np.column_stack([edge[:-1], edge[1:]]) for edge in edges]
            coords_values = [np.mean(edge, axis=-1) for edge in edges]

            shape = tuple(v.size for v in coords_values)
            counts = 1. + rng.uniform(size=shape)
            norm = np.ones_like(counts)

            return Count3Pole(counts=counts, norm=norm, s1=coords_values[0], s2=coords_values[1],
                              s1_edges=edges[0], s2_edges=edges[1], coords=coords, ell=ell, attrs=dict(los='x'))

        return Count3Poles([get_count3pole(ell) for ell in ells])

    def get_correlation3poles(seed=42):
        labels = ['DDD', 'DDR', 'DRD', 'RDD', 'DRR', 'RDR', 'RRD', 'RRR']
        counts = {label: get_count3poles(seed=seed + i) for i, label in enumerate(labels)}
        return Count3Correlation(**counts)

    correlation = get_correlation3poles()

    poles2 = types.sum([correlation.get('DDD')] * 2)
    for name in ['counts', 'norm']:
        assert np.allclose(poles2.get(ells=(1, 1, 0)).values(name),
                           2 * correlation.get(count_names='DDD', ells=(1, 1, 0)).values(name))

    # basic tree arithmetic / label propagation
    correlation2 = correlation + correlation
    for name in ['counts', 'norm']:
        assert np.allclose(
            correlation2.get(count_names='DDD', ells=(1, 1, 0)).values(name),
            2. * correlation.get(count_names='DDD', ells=(1, 1, 0)).values(name),
        )

    # value should be flattened over multipoles, then spatial bins
    value = correlation.value()
    assert value.shape[0] == len(correlation.get('RRR').ells)
    assert value.shape[1:] == correlation.get('RRR').get((0, 0, 0)).value().shape

    # project should return Count3CorrelationPoles
    poles = correlation.project()
    assert isinstance(poles, Count3CorrelationPoles)
    assert poles.ells == correlation.get('RRR').ells

    # slepian - sugiyama conversion
    RRR = correlation.get('RRR')
    assert RRR.basis == 'slepian'
    RRR2 = RRR.to_basis('sugiyama')
    assert RRR2.basis == 'sugiyama'
    RRR2 = RRR2.to_basis('slepian')
    assert np.allclose(RRR2.value(), RRR.value())
    poles2 = poles.to_basis('sugiyama')
    assert poles2.basis == 'sugiyama'
    poles2 = poles2.to_basis('slepian')
    assert np.allclose(poles2.value(), poles.value())

    # check one projected pole has expected coords and shape
    pole = poles.get((1, 1, 0))
    assert np.allclose(pole.coords('s1'), correlation.get('RRR').get((1, 1, 0)).coords('s1'))
    assert np.allclose(pole.coords('s2'), correlation.get('RRR').get((1, 1, 0)).coords('s2'))
    assert pole.value().shape == correlation.get('RRR').get((1, 1, 0)).value().shape

    # ravel / unravel round-trip on Count3Poles
    raveled = correlation.get('DDD').ravel()
    assert all(leaf.is_raveled for leaf in raveled)
    unraveled = raveled.unravel()
    assert np.allclose(
        unraveled.get((1, 1, 0)).values('counts'),
        correlation.get('DDD').get((1, 1, 0)).values('counts'),
    )

    poles.plot(show=show)


def test_window_correction_count2(show=False):

    from scipy import special
    from lsstypes import Count2, Count2Correlation, Count2Pole, Count2Poles

    def get_count(seed=42):
        rng = np.random.RandomState(seed=seed)
        coords = ['s', 'mu']
        edges = [np.linspace(0., 200., 21), np.linspace(-1., 1., 101)]
        edges = [np.column_stack([edge[:-1], edge[1:]]) for edge in edges]
        coords_values = [np.mean(edge, axis=-1) for edge in edges]

        shape = tuple(v.size for v in coords_values)
        counts = np.ones(shape)
        counts += rng.uniform(size=shape[:1] + (1,) * (len(shape) - 1))  # add s-dependence
        mu = coords_values[1]
        coeff1, coeff2 = 0.1 * rng.uniform(size=2)
        counts *= (1 + coeff1 * mu**2 + coeff2 * mu**4)  # add mu-dependence
        return Count2(counts=counts, norm=np.ones_like(counts), **{coord: value for coord, value in zip(coords, coords_values)},
                      **{f'{coord}_edges': value for coord, value in zip(coords, edges)}, coords=coords, attrs=dict(los='x'))

    def get_correlations(seed=42, ells=(0, 2, 4)):
        counts = {label: get_count(seed=seed + i) for i, label in enumerate(['DD', 'DR', 'RD', 'RR'])}
        correlation_mu = Count2Correlation(**counts)

        def get_poles(count):
            edges = count.edges('mu')
            poles = []
            for ell in ells:
                tmp = np.diff(special.legendre(ell).integ()(edges), axis=-1).T
                pole = (2 * ell + 1) / 2. * np.sum(count.values('counts') * tmp, axis=-1)
                pole = Count2Pole(counts=pole, norm=count.values('norm').mean(axis=-1) * np.ones_like(pole),
                                  s=count.coords('s'), s_edges=count.edges('s'), coords=['s'], ell=ell)
                poles.append(pole)
            return Count2Poles(poles)

        correlation_poles = Count2Correlation(**{label: get_poles(count) for label, count in counts.items()})
        return correlation_mu, correlation_poles

    ells = [0, 2, 4]
    correlation_mu, correlation_poles = get_correlations(seed=42, ells=np.arange(0, 10, 2))
    correlation_mu = correlation_mu.project(ells=ells)
    correlation_poles = correlation_poles.project(ells=ells)

    for ill, ell in enumerate(ells):
        pole_mu = correlation_mu.get(ell)
        pole_poles = correlation_poles.get(ell)
        assert np.allclose(pole_mu.value(), pole_poles.value(), rtol=1e-4, atol=1e-4)

    if show:
        from matplotlib import pyplot as plt
        ax = plt.gca()
        for ill, ell in enumerate(ells):
            color = f'C{ill:d}'
            pole = correlation_mu.get(ell)
            ax.plot(pole.coords('s'), pole.value(), color=color, linestyle='--')
            pole = correlation_poles.get(ell)
            ax.plot(pole.coords('s'), pole.value(), color=color, linestyle='-')
        plt.show()


def test_window_correction_count3(show=False):
    from lsstypes import Count3Pole, Count3Poles, Count3Correlation
    from lsstypes.types import build_edge_matrix3, convert_ells

    def get_ells(ellmax, basis="slepian"):
        ells = [
            (ell, ellp, m)
            for ell in range(ellmax + 1)
            for ellp in range(ellmax + 1)
            for m in range(min(ell, ellp) + 1)
        ]
        if basis == "slepian":
            return ells
        return convert_ells(ells, basis_in="slepian", basis_out="sugiyama")

    def get_poles_from_values(values, ells, s1, s2, s1_edges, s2_edges, basis):
        poles = []
        for ill, ell in enumerate(ells):
            poles.append(
                Count3Pole(
                    counts=values[ill], norm=np.ones_like(values[ill]), s1=s1, s2=s2, s1_edges=s1_edges,
                    s2_edges=s2_edges, coords=["s1", "s2"], ell=ell, basis=basis,
                )
            )
        return Count3Poles(poles)

    rng = np.random.RandomState(seed=42)

    ellmax = 3
    s_edges_1d = np.linspace(0.0, 200.0, 11)
    s_edges_1d = np.column_stack([s_edges_1d[:-1], s_edges_1d[1:]])
    s = np.mean(s_edges_1d, axis=-1)
    shape = (s.size, s.size)

    slepian_target_ells = [(0, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 2, 0), (2, 2, 1)]

    for basis in ["slepian", "sugiyama"]:

        ells = get_ells(ellmax, basis=basis)

        target_ells = (
            slepian_target_ells
            if basis == "slepian"
            else convert_ells(slepian_target_ells, basis_in="slepian", basis_out="sugiyama")
        )

        RRR0 = 10.0 + rng.uniform(size=shape)

        RRRbar = {(0, 0, 0): np.ones_like(RRR0)}
        for ell in ells:
            if ell == (0, 0, 0):
                continue
            RRRbar[ell] = 0.05 * rng.normal(size=shape)

        RRR_values = np.array([RRR0 * RRRbar[ell] for ell in ells])

        zeta_true = np.zeros((len(ells),) + shape)
        for ill, ell in enumerate(ells):
            if ell in target_ells:
                zeta_true[ill] = 0.01 * rng.normal(size=shape)

        # LS numerator:
        #   DDD - DDR - DRD - RDD + DRR + RDR + RRD - RRR
        # Set all mixed terms equal to RRR so this reduces to:
        #   DDD - RRR
        # Then:
        #   LS numerator / RRR_000 = W zeta

        W = build_edge_matrix3(ellmax, RRRbar, basis=basis)
        W = np.moveaxis(W, (0, 1), (-2, -1))

        zeta_rhs = np.moveaxis(zeta_true, 0, -1)
        num_over_RRR0 = np.einsum("...ab,...b->...a", W, zeta_rhs)
        num_over_RRR0 = np.moveaxis(num_over_RRR0, -1, 0)

        DDD_values = RRR_values + RRR0[None, ...] * num_over_RRR0

        RRR = get_poles_from_values(RRR_values, ells, s, s, s_edges_1d, s_edges_1d, basis=basis)
        DDD = get_poles_from_values(DDD_values, ells, s, s, s_edges_1d, s_edges_1d, basis=basis)

        DDR = DRD = RDD = DRR = RDR = RRD = RRR

        correlation = Count3Correlation(
            DDD=DDD, DDR=DDR, DRD=DRD, RDD=RDD, DRR=DRR, RDR=RDR, RRD=RRD, RRR=RRR, estimator="landyszalay",
        )

        correlation = correlation.project(ells=target_ells)

        for ell in target_ells:
            pole = correlation.get(ell)
            ill = ells.index(ell)
            assert np.allclose(pole.value(), zeta_true[ill], rtol=1e-10, atol=1e-10)


def test_select_reuses_mesh3_transform_signature():
    poles = _make_mesh3_spectrum_poles()
    rebinned = poles.select(k=slice(0, None, 3))

    for ell in [0, 2]:
        pole = poles.get(ell)
        selected = rebinned.get(ell)

        def toarray(transform):
            if hasattr(transform, 'toarray'):
                return transform.toarray()
            return transform

        coord_transform = toarray(pole._transform(slice(0, None, 3), axis='k', name='k', full=False))
        value_transform = toarray(pole._transform(slice(0, None, 3), axis='k', name='value'))
        nmodes_transform = toarray(pole._transform(slice(0, None, 3), axis='k', name='nmodes'))

        expected_k = np.tensordot(coord_transform, pole.k, axes=([1], [0]))
        expected_value = value_transform.dot(pole.value())
        expected_nmodes = nmodes_transform.dot(pole.nmodes)
        wrong_nmodes = value_transform.dot(pole.nmodes)

        assert np.allclose(coord_transform, value_transform)
        assert not np.allclose(value_transform, nmodes_transform)
        assert np.allclose(selected.k, expected_k)
        assert np.allclose(selected.value(), expected_value)
        assert np.allclose(selected.nmodes, expected_nmodes)
        assert not np.allclose(selected.nmodes, wrong_nmodes)


def test_select_keeps_multidim_coordinate_and_value_transforms_separate():
    s_edges = np.linspace(0., 80., 9)
    s_edges = np.column_stack([s_edges[:-1], s_edges[1:]])
    mu_edges = np.linspace(-1., 1., 7)
    mu_edges = np.column_stack([mu_edges[:-1], mu_edges[1:]])
    s = np.mean(s_edges, axis=-1)
    mu = np.mean(mu_edges, axis=-1)

    counts = np.arange(1, s.size * mu.size + 1, dtype='f8').reshape(s.size, mu.size)
    norm = 1. + counts[::-1]
    observable = Count2(
        counts=counts,
        norm=norm,
        s=s,
        mu=mu,
        s_edges=s_edges,
        mu_edges=mu_edges,
        coords=['s', 'mu'],
    )

    rebinned = observable.select(s=slice(0, None, 2))

    def toarray(transform):
        if hasattr(transform, 'toarray'):
            return transform.toarray()
        return transform

    coord_transform = toarray(observable._transform(slice(0, None, 2), axis='s', name='s', full=False))
    value_transform = toarray(observable._transform(slice(0, None, 2), axis='s', name='normalized_counts'))
    norm_transform = toarray(observable._transform(slice(0, None, 2), axis='s', name='norm'))

    expected_s = np.tensordot(coord_transform, observable.s, axes=([1], [0]))
    expected_counts = np.tensordot(value_transform, observable.normalized_counts, axes=([1], [0]))
    expected_norm = np.tensordot(norm_transform, observable.norm, axes=([1], [0]))
    wrong_counts = np.tensordot(coord_transform, observable.normalized_counts, axes=([1], [0]))

    assert not np.allclose(coord_transform, value_transform)
    assert np.allclose(rebinned.s, expected_s)
    assert np.allclose(rebinned.normalized_counts, expected_counts)
    assert np.allclose(rebinned.norm, expected_norm)
    assert not np.allclose(rebinned.normalized_counts, wrong_counts)


def test_sparse():

    from scipy.sparse import bsr_array
    indptr = np.array([0, 2, 3, 6])
    indices = np.array([0, 2, 2, 0, 1, 2])
    data = np.array([1, 2, 3, 4, 5, 6]).repeat(4).reshape(6, 2, 2)
    array = bsr_array((data, indices, indptr), shape=(6, 6))
    vec = np.zeros(6)
    array.dot(vec)

    array = np.arange(12).reshape(3, 4)
    vec = np.arange(8).reshape(2, 4)
    print(np.tensordot(array, vec, axes=([1], [1])).shape)


def test_external():

    from lsstypes.external import from_pypower, from_pycorr, from_triumvirate

    test_dir = Path('_tests')

    def generate_catalogs(size=100000, boxsize=(500,) * 3, offset=(1000., 0., 0), seed=42):
        rng = np.random.RandomState(seed=seed)
        positions = np.column_stack([o + rng.uniform(0., 1., size) * b for o, b in zip(offset, boxsize)])
        weights = rng.uniform(0.5, 1., size)
        return positions, weights

    def generate_pypower():
        from pypower import CatalogFFTPower
        kedges = np.linspace(0., 0.2, 11)
        data_positions1, data_weights1 = generate_catalogs(seed=42)
        randoms_positions1, randoms_weights1 = generate_catalogs(seed=43)
        poles = CatalogFFTPower(data_positions1=data_positions1, data_weights1=data_weights1, randoms_positions1=randoms_positions1, randoms_weights1=randoms_weights1,
                                edges=kedges, ells=(0, 2, 4), nmesh=64, resampler='tsc', interlacing=2, los=None, position_type='pos', dtype='f8').poles
        return poles

    def generate_pycorr():
        from pycorr import TwoPointCorrelationFunction
        data_positions1, data_weights1 = generate_catalogs(seed=42)
        randoms_positions1, randoms_weights1 = generate_catalogs(seed=43)
        edges = (np.linspace(0., 101, 51), np.linspace(-1., 1., 101))
        return TwoPointCorrelationFunction('smu', edges, data_positions1=data_positions1, data_weights1=data_weights1,
                                            randoms_positions1=randoms_positions1, randoms_weights1=randoms_weights1,
                                            engine='corrfunc', position_type='pos', nthreads=4)

    def generate_pycorr_jackknife():
        from pycorr import TwoPointCorrelationFunction
        data_positions1, data_weights1 = generate_catalogs(seed=42)
        randoms_positions1, randoms_weights1 = generate_catalogs(seed=43)
        data_samples1 = np.rint(data_weights1 * 7).astype(int)
        randoms_samples1 = np.rint(randoms_weights1 * 7).astype(int)
        edges = (np.linspace(0., 101, 51), np.linspace(-1., 1., 101))
        #edges = (np.linspace(0., 101, 21), np.linspace(-1., 1., 11))
        return TwoPointCorrelationFunction('smu', edges, data_positions1=data_positions1, data_weights1=data_weights1, data_samples1=data_samples1,
                                            randoms_positions1=randoms_positions1, randoms_weights1=randoms_weights1, randoms_samples1=randoms_samples1,
                                            engine='corrfunc', position_type='pos', nthreads=4)

    def generate_triumvirate(return_type='bispectrum', ell=(0, 0, 0)):
        from triumvirate.catalogue import ParticleCatalogue
        from triumvirate.twopt import compute_powspec
        from triumvirate.threept import compute_bispec
        from triumvirate.parameters import ParameterSet
        from triumvirate.logger import setup_logger

        logger = setup_logger(20)
        boxsize = np.array([500.] * 3)
        meshsize = np.array([100] * 3)
        data_positions1, data_weights1 = generate_catalogs(seed=42, boxsize=boxsize)
        randoms_positions1, randoms_weights1 = generate_catalogs(seed=43, boxsize=boxsize)

        data = ParticleCatalogue(*data_positions1.T, ws=data_weights1, nz=data_positions1.shape[0] / boxsize.prod())
        randoms = ParticleCatalogue(*randoms_positions1.T, ws=randoms_weights1, nz=randoms_positions1.shape[0] / boxsize.prod())

        edges = np.arange(0., 0.1, 0.02)
        paramset = dict(norm_convention='particle', form='full', degrees=dict(zip(['ell1', 'ell2', 'ELL'], ell)), wa_orders=dict(i=None, j=None),
                        range=[edges[0], edges[-1]], num_bins=len(edges) - 1, binning='lin', assignment='cic', interlace=True, alignment='centre', padfactor=0.,
                        boxsize=dict(zip('xyz', boxsize)), ngrid=dict(zip('xyz', meshsize)), verbose=20)
        paramset = ParameterSet(param_dict=paramset)

        if return_type == 'spectrum':
            results = compute_powspec(data, randoms, paramset=paramset, logger=logger)
        elif return_type == 'bispectrum':
            results = compute_bispec(data, randoms, paramset=paramset, logger=logger)
        else:
            raise NotImplementedError
        return results

    pypoles = generate_pypower()
    poles = from_pypower(pypoles)
    assert np.allclose(poles.value(), pypoles.power.ravel())
    fn = test_dir / 'poles.h5'
    poles.write(fn)
    poles = read(fn)
    poles = poles.select(k=slice(0, None, 2))
    pypoles = pypoles[:(pypoles.shape[0] // 2) * 2:2]
    assert np.allclose(poles.get(0).coords('k'), pypoles.k, equal_nan=True)
    assert np.allclose(poles.value(), pypoles.power.ravel())

    pycorr = generate_pycorr()
    corr = from_pycorr(pycorr)
    print(corr.get('DD').attrs)
    assert np.allclose(corr.value_as_leaf().value(), corr.value())
    fn = test_dir / 'corr.h5'
    corr.write(fn)
    corr = read(fn)
    assert np.allclose(corr.coords(axis='s'), pycorr.sepavg(axis=0), equal_nan=True)
    assert np.allclose(corr.value(), pycorr.corr, equal_nan=True)
    corr = corr.select(s=slice(0, None, 2))
    pycorr = pycorr[:(pycorr.shape[0] // 2) * 2:2]
    assert np.allclose(corr.coords(axis='s'), pycorr.sepavg(axis=0), equal_nan=True)
    assert np.allclose(corr.value(), pycorr.corr, equal_nan=True)
    xi = corr.project(ells=[0, 2, 4])
    assert np.allclose(xi.value(), np.ravel(pycorr(ells=[0, 2, 4])))

    pycorr = generate_pycorr_jackknife()
    corr = from_pycorr(pycorr)
    fn = test_dir / 'corr.h5'
    corr.write(fn)
    corr = read(fn)
    assert np.allclose(corr.coords(axis='s'), pycorr.sepavg(axis=0), equal_nan=True)
    assert np.allclose(corr.value(), pycorr.corr, equal_nan=True)
    corr = corr.select(s=slice(0, None, 2))
    pycorr = pycorr[:(pycorr.shape[0] // 2) * 2:2]
    assert np.allclose(corr.coords(axis='s'), pycorr.sepavg(axis=0), equal_nan=True)
    assert np.allclose(corr.value(), pycorr.corr, equal_nan=True)
    xi = corr.project(ells=[0, 2, 4])
    assert np.allclose(xi.value(), np.ravel(pycorr(ells=[0, 2, 4], return_std=False)))

    spec = generate_triumvirate(return_type='spectrum')
    pole = from_triumvirate(spec, ells=0)
    fn = test_dir / 'pole.h5'
    pole.write(fn)
    read(fn)

    ells = [(0, 0, 0), (2, 0, 2)]
    spec = [generate_triumvirate(return_type='bispectrum', ell=ell) for ell in ells]
    pole = from_triumvirate(spec, ells=ells)
    fn = test_dir / 'pole.h5'
    pole.write(fn)
    read(fn)


@contextmanager
def chdir(path):
    """Temporarily change working directory inside a context."""
    prev_dir = os.getcwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(prev_dir)


def test_readme():

    test_dir = Path('_tests')
    test_dir.mkdir(exist_ok=True)

    with chdir(test_dir):

        from lsstypes import ObservableLeaf, ObservableTree

        s = np.linspace(0., 200., 51)
        mu = np.linspace(-1., 1., 101)
        rng = np.random.RandomState(seed=42)
        xi = 1. + rng.uniform(size=(s.size, mu.size))
        # Specify all data entries, and the name of the coordinate axes
        # Optionally, some extra attributes
        correlation = ObservableLeaf(xi=xi, s=s, mu=mu, coords=['s', 'mu'], attrs=dict(los='x'))

        # Some predefined data types
        from lsstypes import Mesh2SpectrumPole, Mesh2SpectrumPoles

        def get_spectrum(seed=None):
            ells = [0, 2, 4]
            rng = np.random.RandomState(seed=seed)
            poles = []
            for ell in ells:
                k_edges = np.linspace(0., 0.2, 41)
                k_edges = np.column_stack([k_edges[:-1], k_edges[1:]])
                k = np.mean(k_edges, axis=-1)
                poles.append(Mesh2SpectrumPole(k=k, k_edges=k_edges, num_raw=rng.uniform(size=k.size)))
            return Mesh2SpectrumPoles(poles, ells=ells)

        spectrum = get_spectrum()

        # Create a new data structure and load data
        tree = ObservableTree([correlation, spectrum], observables=['correlation', 'spectrum'])
        print(tree.get(observables='spectrum', ells=2))
        tree.write('data.hdf5')
        tree = read('data.hdf5')
        # Apply coordinate selection
        subset = tree.select(s=(0, 100))
        # Rebin data, optionally using sparse matrices
        rebinned = subset.select(k=slice(0, None, 2))
        # Save your processed data
        rebinned.write('rebinned.hdf5')


def test_utils(show=False):
    from lsstypes import utils
    nobs, nbins, nparams = 1000, 50, 10
    factor = utils.get_hartlap2007_factor(nobs, nbins)
    assert np.allclose(factor, 0.948948948948949), factor
    factor = utils.get_percival2014_factor(nobs, nbins, nparams)
    assert np.allclose(factor, 1.0302691965504787), factor

    def get_theory(k, ell):
        from cosmoprimo.fiducial import DESI
        cosmo = DESI(engine='eisenstein_hu')
        pk1d = cosmo.get_fourier().pk_interpolator().to_1d(z=1.)
        return 1. / (1 + sum(ell)) * pk1d(k[..., 0]) * pk1d(k[..., 1])

    def get_spectrum3(seed=42):
        rng = np.random.RandomState(seed=seed)
        ndim = 2
        ells = [(0, 0, 0), (2, 0, 2)]
        spectrum = []
        for ell in ells:
            uedges = np.linspace(0., 0.2, 41)
            uedges = [np.column_stack([uedges[:-1], uedges[1:]])] * ndim
            k = [np.mean(uedge, axis=-1) for uedge in uedges]
            nmodes1d = [np.ones(uedge.shape[0], dtype='i') for uedge in uedges]

            def _product(array):
                if not isinstance(array, (tuple, list)):
                    array = [array] * ndim
                grid = np.meshgrid(*array, sparse=False, indexing='ij')
                return np.column_stack([tmp.ravel() for tmp in grid])

            # of shape (nbins, ndim, 2)
            k_edges = np.concatenate([_product([edge[..., 0] for edge in uedges])[..., None], _product([edge[..., 1] for edge in uedges])[..., None]], axis=-1)
            k = _product(k)
            nmodes = np.prod(_product(nmodes1d), axis=-1)
            k = np.mean(k_edges, axis=-1)
            num_raw = get_theory(k, ell)
            spectrum.append(Mesh3SpectrumPole(k=k, k_edges=k_edges, nmodes=nmodes, num_raw=num_raw))
        return Mesh3SpectrumPoles(spectrum, ells=ells)

    def rebinning_matrix(current_theory: types.ObservableTree, new_coords: types.ObservableTree=None, interp_order: int=3, diag: str=None):
        import numbers
        import scipy as sp
        from lsstypes import ObservableLike
        from lsstypes.utils import matrix_spline_interp

        assert diag in [None, 'separate']
        coord_name = list(next(iter(current_theory)).coords())
        assert len(coord_name) == 1
        coord_name = coord_name[0]

        def per_axis_coords(theory):
            coords = np.concatenate([pole.coords(coord_name) for pole in theory.flatten(level=None)], axis=0)
            return [np.unique(coord) for coord in coords.T]

        current_coords = per_axis_coords(current_theory)
        if new_coords is None:
            new_coords = current_coords
        elif isinstance(new_coords, ObservableLike):
            new_coords = per_axis_coords(new_coords)

        def flatten_coords(*coords):
            coords_flat = np.meshgrid(*coords, indexing='ij')
            return np.column_stack([coord.ravel() for coord in coords_flat])

        new_coords_flat = flatten_coords(*new_coords)

        value = []
        for label, pole in current_theory.items(level=None):
            _current_coords = next(iter(pole.coords().values()))
            current_coords = [np.unique(current_coord) for current_coord in _current_coords.T]
            assert np.allclose(flatten_coords(*current_coords), _current_coords)
            matrices1d = [matrix_spline_interp(new_coord, current_coord, interp_order=interp_order) for new_coord, current_coord in zip(new_coords, current_coords)]
            matrixnd = matrices1d[0]
            for matrix1d in matrices1d[1:]:
                matrixnd = np.kron(matrixnd, matrix1d)
            if diag == 'separate':
                shape = tuple(len(coord) for coord in current_coords)
                assert all(ss == shape[0] for ss in shape[1:])
                multi_index = tuple(np.arange(s) for s in shape)
                diag_index = np.ravel_multi_index(multi_index, dims=shape)
                # zero-out diagonal contribution
                matrixnd[diag_index, :] = 0.
                # then add the diagonal contribution
                matrixdiag = np.zeros(matrixnd.shape[:1] + (len(diag_index),))
                matrixdiag[diag_index, np.arange(len(diag_index))] = 1.
                matrixnd = np.concatenate([matrixnd, matrixdiag], axis=-1)
            value.append(matrixnd)

        def f(pole):
            coord_values = new_coords_flat
            if diag == 'separate':
                coord_values = np.concatenate([new_coords_flat, np.column_stack(current_coords)], axis=0)
            return types.ObservableLeaf(value=np.zeros(len(coord_values)), **{coord_name: coord_values}, coords=[coord_name])

        new_theory = current_theory.map(lambda pole: f(pole), level=None)
        value = sp.linalg.block_diag(*value)
        return types.WindowMatrix(value=value, theory=new_theory, observable=current_theory)

    theory = get_spectrum3()
    matrix = rebinning_matrix(theory, new_coords=theory.select(k=slice(0, None, 2)), interp_order=3, diag='separate')
    theory2 = matrix.theory.map(lambda pole, label: pole.clone(value=get_theory(pole.coords('k'), label['ells'])), input_label=True)
    interpolated = matrix.dot(theory2.value())
    interpolated = theory.clone(value=interpolated)

    if show:
        import matplotlib.pyplot as plt
        ax = plt.gca()
        for ill, (label, pole) in enumerate(interpolated.items()):
            color = f'C{ill:d}'
            pole2 = pole.unravel()
            ell = label['ells']
            k1 = pole2.coords('k1')
            noffsets = 5
            for offset in range(noffsets):
                k2 = k1[offset:]
                alpha = 1. - offset / noffsets
                ax.plot(k2, k2**2 * pole2.value().diagonal(offset=offset), color=color, linestyle='-', alpha=alpha)
                ax.plot(k2, k2**2 * get_theory(np.column_stack([k1[:len(k1) - offset], k2]), ell), color=color, linestyle='--', alpha=alpha)
        plt.show()


def test_rebinning_matrix(show=False):

    from lsstypes.utils import matrix_spline_interp

    xt = np.arange(0.0005, 0.15, 0.001)
    xo = np.arange(0.005, 0.15, 0.01)
    block = matrix_spline_interp(xt=xt, xo=xo)
    #downscale = np.kron(np.eye(3), block)
    if show:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.pcolormesh(block)
        plt.show()



def test_wrap():

    def get_count(mode='smu', seed=42):
        rng = np.random.RandomState(seed=seed)
        if mode == 'smu':
            coords = ['s', 'mu']
            edges = [np.linspace(0., 200., 201), np.linspace(-1., 1., 101)]
        if mode == 'rppi':
            coords = ['rp', 'pi']
            edges = [np.linspace(0., 200., 51), np.linspace(-20., 20., 101)]

        edges = [np.column_stack([edge[:-1], edge[1:]]) for edge in edges]
        coords_values = [np.mean(edge, axis=-1) for edge in edges]

        counts = 1. + rng.uniform(size=tuple(v.size for v in coords_values))
        return Count2(counts=counts, norm=np.ones_like(counts), **{coord: value for coord, value in zip(coords, coords_values)},
                      **{f'{coord}_edges': value for coord, value in zip(coords, edges)}, coords=coords, attrs=dict(los='x'))

    def get_correlation(mode='smu', seed=42):
        counts = {label: get_count(mode=mode, seed=seed + i) for i, label in enumerate(['DD', 'DR', 'RD', 'RR'])}
        return Count2Correlation(**counts)

    def get_correlation_jackknife(mode='smu', seed=42):
        def get_count_jk(seed=42):
            realizations = list(range(24))
            ii_counts = {ireal: get_count(mode=mode, seed=seed + ireal) for ireal in realizations}
            ij_counts = {ireal: get_count(mode=mode, seed=seed + ireal + 1) for ireal in realizations}
            ji_counts = {ireal: get_count(mode=mode, seed=seed + ireal + 2) for ireal in realizations}
            return Count2Jackknife(ii_counts, ij_counts, ji_counts)

        counts = {label: get_count_jk(seed=seed + i) for i, label in enumerate(['DD', 'DR', 'RD', 'RR'])}
        return Count2JackknifeCorrelation(**counts)

    def wrap(count: types.Count2) -> types.Count2:
        """
        Wrap a Count2 with symmetric edges along the 2nd dimension as a Count2 with half the number of bins along that dimension, and counts summed accordingly.
        This is useful for example to wrap a correlation function in (s, mu) coordinates as a correlation function in (s, |mu|) coordinates.
        """
        if count.shape[1] % 2:
            raise ValueError(f'input counts cannot be wrapped as 2nd dimension is odd = {count.shape[1]:d}')
        mid = count.shape[1] // 2
        sl_neg, sl_pos = slice(mid - 1, None, -1), slice(mid, None, 1)
        coord_name = count._coords_names[1]
        mu_edges = count.edges(coord_name)
        if not np.allclose(mu_edges[sl_neg], - mu_edges[sl_pos, ::-1]):
            raise ValueError(f'input counts cannot be wrapped as 2nd dimension edges are not symmetric; {mu_edges[sl_neg]} != {-mu_edges[sl_pos, ::-1]}')
        mu_edges = mu_edges[sl_pos]
        counts = count.values('counts')
        # Sum counts in the negative and positive halves along the 2nd dimension
        counts = counts[..., sl_neg] + counts[..., sl_pos]
        norm = count.values('norm')[..., sl_pos]
        # Prepare wrapped edges
        edges = dict(count.edges())
        edges[coord_name] = mu_edges
        edges = {'{}_edges'.format(coord): edge for coord, edge in edges.items()}
        # Prepare wrapped coordinates
        mu_coord = count.coords(coord_name)[sl_pos]
        coords = dict(count.coords())
        coords[coord_name] = mu_coord
        return Count2(counts=counts, norm=norm, **coords, **edges, coords=list(coords), attrs=dict(count.attrs))

    correlation = get_correlation()
    correlation = correlation.map(lambda count: wrap(count))
    assert correlation.get('DD').shape[1] == 50

    correlation = get_correlation_jackknife()
    correlation = correlation.map(lambda count: wrap(count), level=None, is_leaf=lambda branch: False)  #type(branch) is types.Count2)
    assert correlation.get('DD').realization(0).shape[1] == 50


def test_io_speed():
    import time

    test_dir = Path('_tests')

    def get_spectrum(seed=42):
        ells = [0, 2, 4]
        rng = np.random.RandomState(seed=seed)
        spectrum = []
        for ell in ells:
            k_edges = np.arange(0., 0.4, 0.001)
            k_edges = np.column_stack([k_edges[:-1], k_edges[1:]])
            k = np.mean(k_edges, axis=-1)
            spectrum.append(Mesh2SpectrumPole(k=k, k_edges=k_edges, num_raw=rng.uniform(size=k.size)))
        return Mesh2SpectrumPoles(spectrum, ells=ells)

    spectrum = get_spectrum()

    n = 100
    for name in ['spectrum.h5', 'spectrum.pkl']:
        fn = test_dir / name
        spectrum.write(fn)
        t0 = time.time()
        for i in range(n):
            spectrum2 = read(fn)
        print(f'Readout time {fn.suffix}: {(time.time() - t0) / n:.5f} s')

    spectrum_batch = {i: get_spectrum(seed=seed) for i, seed in enumerate(range(100))}

    # Read-out time scales linearly with the number of hdf5 groups, while pickle reads one stream
    for name in ['spectrum_batch.h5', 'spectrum_batch.pkl']:
        fn = test_dir / name
        types.write(fn, spectrum_batch)
        t0 = time.time()
        spectrum2 = types.read(fn)
        print(f'Readout time {fn.suffix} (batch of {len(spectrum_batch):d}): {(time.time() - t0):.5f} s')


def test_sum_jackknife():
    # The sum of jackknife correlations must match the sum of their totals (non-jackknife correlations),
    # also when jackknife regions carry a different fraction of the total norm in each input (e.g. NGC and SGC).
    edges = np.column_stack([np.linspace(0., 200., 21)[:-1], np.linspace(0., 200., 21)[1:]])
    s = np.mean(edges, axis=-1)
    realizations = list(range(6))
    count_names = ['DD', 'DR', 'RD', 'RR']

    def get_count(rng, ell=None):
        counts = 1. + rng.uniform(size=s.shape)
        norm = rng.uniform(0.5, 2.) * np.ones_like(counts)
        kw = dict(counts=counts, norm=norm, s=s, s_edges=edges, coords=['s'])
        if ell is None: return Count2(**kw)
        return Count2Pole(**kw, ell=ell)

    def get_correlation(seed, poles=False):
        rng = np.random.RandomState(seed=seed)
        counts = {}
        for name in count_names:
            if poles:
                leaves = {cross: {ireal: Count2Poles([get_count(rng, ell=ell) for ell in [0, 2]]) for ireal in realizations} for cross in ['ii', 'ij', 'ji']}
                counts[name] = Count2PolesJackknife(leaves['ii'], leaves['ij'], leaves['ji'])
            else:
                leaves = {cross: {ireal: get_count(rng) for ireal in realizations} for cross in ['ii', 'ij', 'ji']}
                counts[name] = Count2Jackknife(leaves['ii'], leaves['ij'], leaves['ji'])
        return Count2JackknifeCorrelation(**counts)

    for poles in [False, True]:
        correlations = [get_correlation(seed=seed, poles=poles) for seed in [42, 84]]
        for weights in [None]:
            jk = types.sum(correlations, weights=weights)
            assert isinstance(jk, Count2JackknifeCorrelation) and jk.realizations == realizations
            ref = types.sum([correlation.value(return_type=None) for correlation in correlations], weights=weights)
            assert np.allclose(jk.value(), ref.value(), rtol=1e-12, atol=0.)
            for name in count_names:
                total, reftotal = jk.get(name).value(return_type=None), ref.get(name)
                if poles: total, reftotal = total.get(2), reftotal.get(2)
                for label in ['normalized_counts', 'norm']:
                    assert np.allclose(total.values(label), reftotal.values(label), rtol=1e-12, atol=0.)
            jk.realization(realizations[0])


if __name__ == '__main__':

    test_utils()
    test_tree()
    test_types()
    test_sparse()
    test_rebin()
    test_at()
    test_at_getitem()
    test_flatten_nested()
    test_clone_get_select_checks()
    test_unflatten()
    test_matrix()
    test_angular()
    test_likelihood()
    test_dict()
    test_readme()
    test_io()
    test_external()
    test_wrap()
    test_window_correction_count2()
    test_window_correction_count3()
    test_select_reuses_mesh3_transform_signature()
    test_rebinning_matrix()
    test_sum_jackknife()