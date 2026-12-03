"""
MRI visualization/transformation functions
"""

from numpy.typing import ArrayLike
import collections
from collections.abc import Mapping
import difflib
import functools
import logging
import operator
import re
import warnings
import numpy as np
import pandas as pd
from scipy.ndimage import label as ndimage_label
from scipy.spatial import KDTree
import trimesh
import mne
from mne._freesurfer import _read_mri_info, read_ras_mni_t
from mne.transforms import combine_transforms
from mne.viz import Brain
from os import PathLike
from pathlib import Path
import copy
import matplotlib

logger = logging.getLogger(__name__)

_GRID_NAME = re.compile(r'^R(\d+)-C(\d+)$')

SUBJECTS_DIR = Path('~/cworkspace/ECoG_Recon').expanduser()
BIDS_ROOT = Path('~/cworkspace/BIDS_1.0_Lexical_µECoG/BIDS').expanduser()

DEFAULT_ELEC_SIZE = 0.2 # mm
DEFAULT_CORTEX_TOL_MM = 3.0

# Surfaces whose vertices sit at anatomical positions; electrode xyz can be
# drawn directly on these. Any other surface (inflated, flat, sphere, ...) is
# only meaningful through vertex indices.
_ANAT_SURFS = ('pial', 'white')

_METHODS = ('auto', 'surface', 'volume', 'plate')
_METHOD_ALIASES = {'spherical': 'plate', 'talairach': 'volume'}

_ALIGNED_COLS = ['hemi', 'vert', 'dist_mm', 'is_cortical', 'use_vert',
                 'method', 'x', 'y', 'z']


def _recon_name(subj: str) -> str:
    """Strip leading zeros from the subject number for recon-all naming."""
    return subj[0] + subj[1:].lstrip('0')


def plot_subj(subj: str, subj_dir: PathLike[str] = SUBJECTS_DIR,
              bids_root: PathLike[str] = BIDS_ROOT,
              elec_pos: ArrayLike | None = None,
              picks: list[str | int] | None = None,
              surface: str = 'pial',
              fig: Brain | None = None,
              elec_kwargs: dict = {},
              brain_kwargs: dict = {},
              units: str = 'mm',
              cortex_tol_mm: float = DEFAULT_CORTEX_TOL_MM,
              ref_surfs: tuple[str, ...] = _ANAT_SURFS,
              return_aligned: bool = False,
              highlight_rois=None,
              elec_groups: Mapping[str, list[str]] | None = None,
              roi_cmap: str | list | tuple | Mapping | None = None,
              roi_alpha: float = 0.5,
              roi_borders: bool | int = False,
              roi_parc: str = 'aparc.a2009s',
              ) -> Brain | tuple[Brain, pd.DataFrame]:
    """
    Plot electrodes on a subject's own brain.

    Electrode coordinates are surface RAS (tkrRAS, mm), i.e. the same space
    as the FreeSurfer surfaces. On anatomical surfaces (``'pial'``,
    ``'white'``) contacts are drawn at their recorded positions. On any other
    surface (e.g. ``'inflated'``) cortical contacts (within ``cortex_tol_mm``
    of the subject's ``ref_surfs``) are drawn at their nearest vertex and deep
    contacts are omitted (see the ``is_cortical`` column of the aligned table).

    ROI options
    -----------
    highlight_rois
        ``{group: [regions]}`` (or a list of regions) from ``roi_parc``
        (Destrieux ``aparc.a2009s`` by default) to shade on the surface. A
        group's regions share one color. Names may be bare
        (``'G_precentral'``, both hemispheres) or hemisphere-specific
        (``'ctx_lh_G_precentral'``); ``G&S_`` / ``G_and_S_`` are equivalent.
    elec_groups
        ``{group: [channels]}``; each group's contacts are drawn in its
        color (a contact in several groups goes to the first). Cannot be
        combined with ``picks``/``elec_pos`` or ``elec_kwargs['color']``.
    roi_cmap
        Colors for the groups: colormap name, color list or ``{group:
        color}`` dict (default ``tab10``). A group name used in both
        ``highlight_rois`` and ``elec_groups`` gets the same color.
    roi_alpha, roi_borders
        Patch opacity, and outline-only drawing (``True`` or border width).

    The resolved group colors are stored on ``fig._roi_colors`` (see
    :func:`roi_legend_handles`). If ``return_aligned`` is True, also returns
    the per-contact table from :func:`align_electrodes` (plus ``name`` and,
    with ``elec_groups``, ``group`` columns).
    """
    subj_dir = Path(subj_dir)
    recon_subj = _recon_name(subj)

    if elec_groups is not None:
        if picks is not None or elec_pos is not None:
            raise ValueError('elec_groups cannot be combined with picks or '
                             'elec_pos; the groups select the channels.')
        if 'color' in elec_kwargs:
            raise ValueError("elec_groups sets colors per group; remove "
                             "'color' from elec_kwargs (use roi_cmap).")
        group_sets = {str(g): set(chs) for g, chs in elec_groups.items()}
        picks = list(set().union(*group_sets.values()))

    if fig is None:
        fig = Brain(recon_subj, subjects_dir=subj_dir, surf=surface, hemi='both',
                    units=units, **brain_kwargs)

    roi_colors = _roi_group_colors(highlight_rois, elec_groups, roi_cmap)
    fig._roi_colors = roi_colors
    if highlight_rois is not None:
        _highlight_rois(fig, recon_subj, subj_dir, highlight_rois, roi_colors,
                        alpha=roi_alpha, borders=roi_borders, parc=roi_parc)

    default_pos, sizes, names = _get_elec_pos(subj, bids_root, picks,
                                              return_sizes=True,
                                              return_names=True)
    if elec_pos is None:
        elec_pos = default_pos
    else:
        elec_pos = np.asarray(elec_pos, dtype=float).reshape(-1, 3)
        if len(names) != len(elec_pos):
            names = [''] * len(elec_pos)
        if sizes is not None and len(sizes) != len(elec_pos):
            warnings.warn(
                f'{len(elec_pos)} positions given but {len(sizes)} sizes '
                'found in electrodes.tsv; ignoring per-electrode sizes.',
                stacklevel=2)
            sizes = None

    aligned = align_electrodes(elec_pos, recon_subj, subj_dir,
                               surface=fig._surf, cortex_tol_mm=cortex_tol_mm,
                               ref_surfs=ref_surfs)
    aligned.insert(0, 'name', names)

    if elec_groups is None:
        fig = _plot_elecs_on_brain(fig, aligned, sizes=sizes, **elec_kwargs)
    else:
        groups, n_multi = _assign_groups(names, group_sets)
        aligned['group'] = groups
        if n_multi:
            warnings.warn(f'{n_multi} contact(s) are in more than one '
                          'elec_groups group; each is drawn in the first.',
                          stacklevel=2)
        fig = _plot_by_group(fig, aligned, sizes, roi_colors, elec_kwargs)

    if return_aligned:
        return fig, aligned
    return fig


def transform_coords(coords: ArrayLike, transform: np.ndarray) -> np.ndarray:
    """Apply a freesurfer transform (4, 4) to ``(N, 3)`` coordinates."""
    coords = np.asarray(coords, dtype=float)
    if coords.ndim == 1:
        coords = coords.reshape(1, -1)

    homogeneous = np.c_[coords, np.ones(len(coords))]
    return (transform @ homogeneous.T).T[:, :3]


# ---------------------------------------------------------------------------
# Surface / vertex alignment
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=64)
def _read_surf_verts(path: str) -> np.ndarray:
    """Read (and cache) the vertex array of a FreeSurfer surface file."""
    verts, _ = mne.read_surface(path)
    verts.flags.writeable = False  # cached; callers must not mutate
    return verts


@functools.lru_cache(maxsize=64)
def _surf_kdtree(path: str) -> KDTree:
    """Build (and cache) a KDTree over a FreeSurfer surface's vertices."""
    return KDTree(_read_surf_verts(path))


def _surf_path(subjects_dir: PathLike[str], subject: str, hemi: str,
               surf: str) -> str:
    return str(Path(subjects_dir) / subject / 'surf' / f'{hemi}.{surf}')


def _map_to_surface_verts(coords_mm: ArrayLike, subject: str,
                          subjects_dir: PathLike[str],
                          ref_surfs: tuple[str, ...] = _ANAT_SURFS
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign each coordinate to its nearest cortical vertex.

    Searches every surface in ``ref_surfs`` for both hemispheres and keeps
    the closest hit. Because FreeSurfer surfaces of one hemisphere share
    vertex indexing, the returned index is valid on any of that subject's
    surfaces (pial, white, inflated, sphere, ...). Using pial + white means
    ``dist_mm`` is ~0 for contacts inside the cortical ribbon.

    Returns
    -------
    hemis : (N,) array of ``'lh'`` / ``'rh'``
        Hemisphere of the nearest cortex (not the sign of x).
    verts : (N,) int array
        Vertex index in that hemisphere.
    dist_mm : (N,) float array
        Distance to that vertex.
    """
    coords = np.asarray(coords_mm, dtype=float).reshape(-1, 3)
    n = len(coords)
    hemis = np.full(n, '', dtype=object)
    verts = np.full(n, -1, dtype=int)
    dists = np.full(n, np.inf)

    if n == 0:
        return hemis, verts, dists

    for hemi in ('lh', 'rh'):
        for surf in ref_surfs:
            tree = _surf_kdtree(_surf_path(subjects_dir, subject, hemi, surf))
            d, v = tree.query(coords)
            better = d < dists
            dists[better] = d[better]
            verts[better] = v[better]
            hemis[better] = hemi

    return hemis, verts, dists


def _subj_reg_path(subjects_dir: PathLike[str], subj: str, hemi: str,
                   reg: str, avg_subj: str) -> str:
    """Subject-side sphere registration file for a given average.

    For ``cvs_avg35_inMNI152`` a subject-specific ``*-mni.reg`` is preferred
    when it exists (e.g. the µECoG ``sphere-outer-mni.reg``). Otherwise the
    plain ``{hemi}.{reg}`` is used: standard recon-all ``sphere.reg`` files
    of subjects and templates share the same atlas space, so they map
    directly.
    """
    if avg_subj == 'cvs_avg35_inMNI152':
        mni = _surf_path(subjects_dir, subj, hemi,
                         reg.removesuffix('.reg') + '-mni.reg')
        if Path(mni).is_file():
            return mni
    return _surf_path(subjects_dir, subj, hemi, reg)


def _check_surfaces(subject: str, subjects_dir: PathLike[str],
                    surfs: tuple[str, ...]) -> None:
    """Raise if a subject's surfaces don't share one mesh.

    Vertex-based mapping assumes every surface of a hemisphere has the same
    vertices. A recon whose surfaces were partly regenerated or copied from
    another run breaks that and would otherwise fail with an IndexError or,
    worse, silently map to the wrong place.
    """
    for hemi in ('lh', 'rh'):
        counts = {s: len(_read_surf_verts(
            _surf_path(subjects_dir, subject, hemi, s))) for s in surfs}
        if len(set(counts.values())) > 1:
            raise ValueError(
                f'{subject} {hemi}: surfaces come from different meshes '
                f'(vertex counts {counts}); re-run or re-copy this recon.')


def _sph_lookup(subj_sph_path: PathLike[str], avg_sph_path: PathLike[str],
                subj_verts: np.ndarray) -> np.ndarray:
    """Map subject vertex indices to average vertex indices via sphere.reg."""
    sph_subj = _read_surf_verts(str(subj_sph_path))
    _, avg_verts = _surf_kdtree(str(avg_sph_path)).query(sph_subj[subj_verts])
    return avg_verts


def _sph_vertex_map(hemis: np.ndarray, verts: np.ndarray, subj: str,
                    avg_subj: str, subjects_dir: PathLike[str],
                    reg: str = 'sphere.reg') -> np.ndarray:
    """Map ``(hemi, vertex)`` pairs from ``subj`` to ``avg_subj`` vertices.

    Uses FreeSurfer's folding-based spherical registration, so the result is
    a true vertex-to-vertex correspondence (displayable on any average
    surface, including inflated). Hemisphere is preserved.
    """
    hemis = np.asarray(hemis)
    verts = np.asarray(verts, dtype=int)
    avg_verts = np.full(len(verts), -1, dtype=int)
    for hemi in ('lh', 'rh'):
        mask = hemis == hemi
        if not mask.any():
            continue
        avg_verts[mask] = _sph_lookup(
            _subj_reg_path(subjects_dir, subj, hemi, reg, avg_subj),
            _surf_path(subjects_dir, avg_subj, hemi, reg),
            verts[mask])
    return avg_verts


def _existing_surfs(subjects_dir: PathLike[str], subject: str,
                    surfs) -> tuple[str, ...]:
    """Surfaces (deduplicated) that exist for both hemispheres."""
    return tuple(s for s in dict.fromkeys(surfs) if all(
        Path(_surf_path(subjects_dir, subject, h, s)).is_file()
        for h in ('lh', 'rh')))


def _is_grid_subject(bids_root: PathLike[str] | None, subj: str) -> bool:
    """True if ``channels.tsv`` uses ``R#-C#`` grid names (µECoG)."""
    if bids_root is None:
        return False
    chanmap, _ = _load_chanmap_bids(bids_root, subj)
    return chanmap is not None


def align_electrodes(elec_pos: ArrayLike, subj: str,
                     subjects_dir: PathLike[str],
                     avg_subj: str | None = None,
                     method: str = 'auto',
                     surface: str = 'pial',
                     cortex_tol_mm: float = DEFAULT_CORTEX_TOL_MM,
                     ref_surfs: tuple[str, ...] = _ANAT_SURFS,
                     reg: str = 'sphere.reg',
                     bids_root: PathLike[str] | None = None,
                     bids_subj: str | None = None,
                     **plate_kwargs) -> pd.DataFrame:
    """Align electrodes for display in native or average-brain space.

    Every contact is first classified in **native** space: its nearest vertex
    on the subject's ``ref_surfs`` gives its hemisphere, and contacts within
    ``cortex_tol_mm`` of cortex are *cortical*; the rest are *deep*.

    Methods (when ``avg_subj`` is given)
    -----------------------------------
    ``'auto'`` (default)
        µECoG grid subjects (``R#-C#`` channel names) on an anatomical
        display surface use ``'plate'``. Otherwise cortical contacts use
        ``'surface'`` and deep contacts use ``'volume'``.
    ``'surface'``
        Spherical registration (``?h.{reg}``) vertex-to-vertex mapping.
        Required for inflated/flat/sphere displays. Deep contacts are left
        unplaced (NaN).
    ``'volume'``
        Talairach affine for all contacts (avg tkrRAS coords); anatomical
        display surfaces only. Alias: ``'talairach'``.
    ``'plate'``
        Existing µECoG pipeline (:func:`_calc_avg_sph`, rigid plate fit,
        pial-outer-smoothed registration); anatomical display only.
        ``plate_kwargs`` are forwarded to it. Alias: ``'spherical'``.

    Parameters
    ----------
    elec_pos : (N, 3)
        Contact coordinates in subject tkrRAS, mm.
    subj : str
        recon-all subject name.
    avg_subj : str | None
        Target average subject. ``None`` returns native-space alignment.
    surface : str
        Display surface; decides what ``'auto'`` picks and what is valid.
    bids_subj : str | None
        BIDS subject id used to detect µECoG grids (defaults to ``subj``).

    Returns
    -------
    pd.DataFrame
        One row per input contact, **in input order**, with columns
        ``hemi``, ``vert`` (target-space vertex, -1 if none), ``dist_mm``
        (native distance to cortex), ``is_cortical``, ``use_vert`` (position
        is defined by ``vert`` rather than xyz), ``method`` and ``x, y, z``
        (target-space tkrRAS mm; NaN when not placed).
    """
    elec_pos = np.asarray(elec_pos, dtype=float).reshape(-1, 3)
    n = len(elec_pos)
    method = _METHOD_ALIASES.get(method, method)
    if method not in _METHODS:
        raise ValueError(f'Invalid method: {method!r}; expected one of '
                         f'{_METHODS + tuple(_METHOD_ALIASES)}')
    anat = surface in _ANAT_SURFS

    if n == 0:
        return pd.DataFrame(columns=_ALIGNED_COLS)

    vert_out = np.full(n, -1, dtype=int)
    use_vert = np.zeros(n, dtype=bool)
    meth_out = np.full(n, '', dtype=object)
    xyz = np.full((n, 3), np.nan)

    def _frame(hemis, dists, is_cort):
        df = pd.DataFrame({'hemi': hemis, 'vert': vert_out, 'dist_mm': dists,
                           'is_cortical': is_cort, 'use_vert': use_vert,
                           'method': meth_out})
        df[['x', 'y', 'z']] = xyz
        return df

    # ---- native space ------------------------------------------------------
    if avg_subj is None:
        if method not in ('auto', 'surface'):
            raise ValueError(f'method={method!r} requires avg_subj')
        _check_surfaces(subj, subjects_dir, _existing_surfs(
            subjects_dir, subj, (*ref_surfs, surface)))
        hemis, verts, dists = _map_to_surface_verts(
            elec_pos, subj, subjects_dir, ref_surfs)
        vert_out[:] = verts
        meth_out[:] = 'native'
        xyz[:] = elec_pos
        return _frame(hemis, dists, dists <= cortex_tol_mm)

    # ---- average space -----------------------------------------------------
    if method == 'auto' and anat and _is_grid_subject(
            bids_root, bids_subj or subj):
        method = 'plate'

    if method in ('plate', 'volume') and not anat:
        raise ValueError(
            f'method={method!r} produces volumetric coordinates and cannot '
            f'be shown on the {surface!r} surface; use method="surface" or '
            '"auto".')

    if method == 'plate':
        proj = _calc_avg_sph(elec_pos, subj, avg_subj, subjects_dir,
                             bids_root=bids_root, **plate_kwargs)
        # _calc_avg_sph returns [lh..., rh...] and drops x == 0; restore
        # input order.
        x = elec_pos[:, 0]
        order = np.concatenate([np.flatnonzero(x < 0), np.flatnonzero(x > 0)])
        if len(order):
            xyz[order] = proj
        if (x == 0).any():
            warnings.warn(f'{int((x == 0).sum())} contacts at x == 0 were '
                          'not placed by the plate method.', stacklevel=2)
        hemis = np.where(x < 0, 'lh', np.where(x > 0, 'rh', '')).astype(object)
        placed = np.isfinite(xyz).all(axis=1)
        meth_out[placed] = 'plate'
        return _frame(hemis, np.full(n, np.nan), placed)

    # surface / volume / auto (non-grid): classify in native space
    _check_surfaces(subj, subjects_dir, _existing_surfs(
        subjects_dir, subj, (*ref_surfs, reg)))
    if method != 'volume':
        _check_surfaces(avg_subj, subjects_dir, _existing_surfs(
            subjects_dir, avg_subj, (reg, 'pial', surface)))
    hemis, verts, dists = _map_to_surface_verts(
        elec_pos, subj, subjects_dir, ref_surfs)
    is_cort = dists <= cortex_tol_mm

    if method in ('surface', 'auto'):
        cort = is_cort
        if cort.any():
            avg_verts = _sph_vertex_map(hemis[cort], verts[cort], subj,
                                        avg_subj, subjects_dir, reg)
            vert_out[cort] = avg_verts
            use_vert[cort] = True
            meth_out[cort] = 'surface'
            # also report avg pial coordinates for convenience
            idx = np.flatnonzero(cort)
            for hemi in ('lh', 'rh'):
                hmask = hemis[idx] == hemi
                if hmask.any():
                    pial = _read_surf_verts(
                        _surf_path(subjects_dir, avg_subj, hemi, 'pial'))
                    xyz[idx[hmask]] = pial[avg_verts[hmask]]

    if method == 'volume':
        vol = np.ones(n, dtype=bool)
    elif method == 'auto':
        vol = ~is_cort
    else:
        vol = np.zeros(n, dtype=bool)

    if vol.any():
        xyz[vol] = _calc_avg_tal(elec_pos[vol], subj, avg_subj, subjects_dir)
        meth_out[vol] = 'volume'

    return _frame(hemis, dists, is_cort)


def _get_elec_pos(
    subj: str,
    bids_root: PathLike[str],
    picks: list[str | int] | None = None,
    return_sizes: bool = False,
    return_names: bool = False,
    missing: str = 'ignore',
):
    """
    Get electrode positions for the provided subject from the BIDS directory.

    Parameters
    ----------
    subj : str
        BIDS subject ID.
    bids_root : PathLike
        BIDS root directory.
    picks : list[str | int] | None
        Requested electrode names, in the desired output order.
    return_sizes : bool
        Also return per-electrode surface areas (mm²).
    return_names : bool
        Also return channel names aligned with electrode positions.
    missing : {'ignore', 'raise'}
        Whether to ignore requested channels without electrode locations
        or raise an error.

    Returns
    -------
    elec_pos : ndarray, shape (n_electrodes, 3)
        Electrode coordinates.
    sizes : ndarray | None
        Electrode surface areas, if requested.
    names : list
        Electrode names aligned with the returned coordinates, if requested.
    """
    if missing not in ('ignore', 'raise'):
        raise ValueError("missing must be either 'ignore' or 'raise'")

    bids_root = Path(bids_root)

    # Load all electrode data
    elec_files = list(bids_root.glob(
        f'sub-{subj}/**/sub-{subj}*_electrodes.tsv'
    ))
    if not elec_files:
        raise FileNotFoundError(
            f'No electrodes.tsv found for subject {subj}'
        )

    elec_df = pd.read_csv(elec_files[0], sep='\t')

    if elec_df['name'].duplicated().any():
        duplicates = elec_df.loc[
            elec_df['name'].duplicated(), 'name'
        ].tolist()
        raise ValueError(f"Duplicate electrode names: {duplicates}")

    elec_df = elec_df.set_index('name')

    if picks is not None:
        # Preserve requested channel order while identifying missing locations.
        available = set(elec_df.index)
        matched = [ch for ch in picks if ch in available]
        unmatched = [ch for ch in picks if ch not in available]

        if unmatched:
            message = (
                f"{subj}: no electrode locations for "
                f"{len(unmatched)} channels: {unmatched}"
            )

            if missing == 'raise':
                raise ValueError(message)

            logger.warning(message)

        elec_df = elec_df.loc[matched]

    elec_pos = elec_df[['x', 'y', 'z']].to_numpy()
    names = elec_df.index.tolist()

    sizes = None
    if return_sizes:
        if 'size' in elec_df.columns:
            # Size column is diameter in mm; convert to surface area.
            diams = elec_df['size'].fillna(
                DEFAULT_ELEC_SIZE
            ).to_numpy(dtype=float)
            sizes = np.pi * (diams / 2) ** 2
        else:
            sizes = None

    if return_sizes and return_names:
        return elec_pos, sizes, names
    if return_sizes:
        return elec_pos, sizes
    if return_names:
        return elec_pos, names

    return elec_pos


def _plot_elecs_on_brain(fig: Brain, aligned: pd.DataFrame,
                         sizes: ArrayLike | None = None, **kwargs) -> Brain:
    """Draw aligned contacts (from :func:`align_electrodes`) on ``fig``.

    Placement depends on the figure's surface:

    - anatomical (pial/white): rows with ``use_vert`` are drawn at their
      vertex on the displayed surface; other rows at their xyz.
    - anything else (inflated, flat, ...): only cortical rows with a vertex
      are drawn (via ``coords_as_verts``, so MNE handles the inflated
      hemisphere offset and units); deep/unplaced rows are skipped.

    ``Brain.add_foci`` only accepts a scalar ``scale_factor`` per call, so
    contacts are grouped by ``size``; the effective scale is
    ``scale_factor * size`` (``micro_scale_factor * size`` for size < 1).
    """
    micro_scale = kwargs.pop('micro_scale_factor', 1.0)
    base_scale = kwargs.pop('scale_factor', 1.0)

    n = len(aligned)
    if n == 0:
        return fig

    hemis = aligned['hemi'].to_numpy()
    verts = aligned['vert'].to_numpy(dtype=int)
    xyz = aligned[['x', 'y', 'z']].to_numpy(dtype=float)
    if fig._units == 'm':  # add_foci only rescales scale_factor, not coords
        xyz = xyz / 1000.0

    if fig._surf in _ANAT_SURFS:
        as_vert = aligned['use_vert'].to_numpy(dtype=bool) & (verts >= 0)
        drawable = as_vert | np.isfinite(xyz).all(axis=1)
    else:
        as_vert = aligned['is_cortical'].to_numpy(dtype=bool) & (verts >= 0)
        drawable = as_vert
    drawable &= np.isin(hemis, fig._hemis)

    n_skip = int((~drawable).sum())
    if n_skip:
        logger.info('%d of %d contacts not drawn on the %r surface '
                    '(deep, unplaced or hemisphere not shown).',
                    n_skip, n, fig._surf)

    if sizes is None:
        groups = [(np.ones(n, dtype=bool), base_scale)]
    else:
        sizes = np.asarray(sizes, dtype=float)
        groups = [(sizes == s, (micro_scale if s < 1.0 else base_scale) * s)
                  for s in np.unique(sizes)]

    for group, scale in groups:
        for hemi in fig._hemis:
            sel = group & drawable & (hemis == hemi)
            vsel = sel & as_vert
            csel = sel & ~as_vert
            if vsel.any():
                fig.add_foci(verts[vsel], coords_as_verts=True, hemi=hemi,
                             scale_factor=scale, **kwargs)
            if csel.any():
                fig.add_foci(xyz[csel], hemi=hemi,
                             scale_factor=scale, **kwargs)

    return fig


# Distinct categorical colors for ROI groups: tab10 without its grey (which
# vanishes on grey cortex), then maximally distinct extras from colorcet's
# glasbey_category10 with greys, pastels and near-blacks removed.
_ROI_PALETTE = (
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b',
    '#e377c2', '#bcbd22', '#17becf', '#3a0183', '#004301', '#5e0040',
    '#b80080', '#004e53', '#6b6500', '#7d0200', '#6126ff', '#028268',
    '#8300a0', '#ad8944', '#5b3400', '#ff6f76', '#798cff', '#dd00ff',
)


def _roi_palette(n: int, exclude=()) -> list:
    """``n`` colors from :data:`_ROI_PALETTE`, skipping ``exclude``."""
    from matplotlib.colors import to_hex
    used = {to_hex(c) for c in exclude}
    pal = [c for c in _ROI_PALETTE if c not in used] or list(_ROI_PALETTE)
    if n > len(pal):
        warnings.warn(f'{n} ROI groups but only {len(pal)} distinct default '
                      'colors; colors will repeat. Pass roi_cmap to choose.',
                      stacklevel=4)
    return [pal[i % len(pal)] for i in range(n)]


def _default_subj_colors(n_subjs: int, cmap_name: str = 'tab10',
                         qualitative: bool = False) -> list:
    """Return ``n_subjs`` colors from a matplotlib colormap.

    By default colors are sampled evenly across the colormap. With
    ``qualitative=True`` and a small listed colormap (``tab10``, ``Set1``,
    ...) consecutive entries are used instead (cycling, with a warning, if
    there are more keys than colors) so no two keys silently share a color.
    """
    if n_subjs == 0:
        return []
    cmap = matplotlib.colormaps[cmap_name]
    listed = getattr(cmap, 'colors', None)
    if qualitative and listed is not None and len(listed) <= 20:
        if n_subjs > len(listed):
            warnings.warn(f'{n_subjs} groups but {cmap_name!r} has only '
                          f'{len(listed)} colors; colors will repeat.',
                          stacklevel=4)
        return [tuple(listed[i % len(listed)]) for i in range(n_subjs)]
    if n_subjs == 1:
        return [cmap(0.0)]
    return [cmap(i / (n_subjs - 1)) for i in range(n_subjs)]


def _resolve_colors(keys: list[str],
                    cmap: str | list | tuple | Mapping | None = None,
                    qualitative: bool = False,
                    arg_name: str = 'cmap'
                    ) -> dict[str, str | tuple | np.ndarray]:
    """Map each key (subject id, ROI group, ...) to a color.

    ``cmap`` is a matplotlib colormap name (e.g. ``'tab10'``), an ordered
    list of colors (cycled if shorter than ``keys``), or a ``{key: color}``
    dict. Keys missing from a dict receive colors from ``tab10``.
    """
    n = len(keys)
    if n == 0:
        return {}

    if cmap is None:
        colors = (_roi_palette(n) if qualitative
                  else _default_subj_colors(n))
        return dict(zip(keys, colors))

    if isinstance(cmap, Mapping):
        missing = [k for k in keys if k not in cmap]
        if qualitative:
            # fill unassigned groups with palette colors not already chosen
            fill = _roi_palette(len(missing), exclude=[
                cmap[k] for k in keys if k in cmap])
        else:
            fill = _default_subj_colors(len(missing))
        fill = dict(zip(missing, fill))
        return {k: cmap[k] if k in cmap else fill[k] for k in keys}

    if isinstance(cmap, str):
        colors = _default_subj_colors(n, cmap_name=cmap,
                                      qualitative=qualitative)
        return dict(zip(keys, colors))

    if isinstance(cmap, (list, tuple)):
        if len(cmap) == 0:
            raise ValueError(f'{arg_name} list must not be empty')
        return {k: cmap[i % len(cmap)] for i, k in enumerate(keys)}

    raise TypeError(
        f'{arg_name} must be a colormap name, color list, dict, or None; '
        f'got {type(cmap).__name__}')


def _resolve_subj_colors(subjs: list[str],
                         subj_cmap: str | list | tuple | dict | None = None
                         ) -> dict[str, str | tuple | np.ndarray]:
    """Map each subject id to a focus color (see :func:`_resolve_colors`)."""
    return _resolve_colors(subjs, subj_cmap, arg_name='subj_cmap')


# ---------------------------------------------------------------------------
# ROI highlighting / ROI-grouped electrodes
# ---------------------------------------------------------------------------

_CTX_RE = re.compile(r'^ctx[_-](lh|rh)[_-](.+)$')
_HEMI_SUFFIX_RE = re.compile(r'^(.+)-(lh|rh)$')


def _norm_region(name: str) -> str:
    """Normalize Destrieux spelling (subject recons use ``G&S_``, fsaverage
    and the aseg LUT use ``G_and_S_``)."""
    return name.strip().replace('&', '_and_')


def _parse_region(name: str) -> tuple[str | None, str]:
    """Split a region name into ``(hemi or None, normalized region)``.

    Accepts bare names (``'G_precentral'`` -> both hemispheres), volume LUT
    names (``'ctx_lh_G_precentral'``, ``'ctx-lh-precentral'``) and MNE label
    names (``'G_precentral-lh'``). Non-cortical LUT names such as
    ``'Left-Hippocampus'`` come back unchanged with ``hemi=None``.
    """
    name = str(name).strip()
    m = _CTX_RE.match(name)
    if m:
        return m.group(1), _norm_region(m.group(2))
    m = _HEMI_SUFFIX_RE.match(name)
    if m:
        return m.group(2), _norm_region(m.group(1))
    return None, _norm_region(name)


def _resolve_rois(rois) -> dict[str, list[tuple[str | None, str]]]:
    """Normalize an ROI spec to ``{group: [(hemi or None, region), ...]}``.

    ``rois`` is ``{group: [regions]}`` (several regions drawn as one group),
    or a list of regions (one group per region), or a single region name.
    """
    if rois is None:
        return {}
    if isinstance(rois, str):
        rois = [rois]
    if isinstance(rois, Mapping):
        items = rois.items()
    else:
        items = [(r, [r]) for r in rois]

    spec = {}
    for group, regions in items:
        if isinstance(regions, str):
            regions = [regions]
        spec[str(group)] = [_parse_region(r) for r in regions]
    return spec


def _roi_group_colors(highlight_rois, elec_groups, roi_cmap) -> dict:
    """One color per ROI group, shared by surface patches and electrodes."""
    keys = list(dict.fromkeys(
        list(_resolve_rois(highlight_rois)) +
        [str(g) for g in (elec_groups or {})]))
    return _resolve_colors(keys, roi_cmap, qualitative=True,
                           arg_name='roi_cmap')


@functools.lru_cache(maxsize=16)
def _annot_labels(subjects_dir: str, subject: str, hemi: str,
                  parc: str) -> dict[str, mne.Label]:
    """``{normalized region: Label}`` for one hemisphere's annotation."""
    labels = mne.read_labels_from_annot(subject, parc, hemi,
                                        subjects_dir=subjects_dir,
                                        verbose='error')
    return {_norm_region(lab.name.rsplit('-', 1)[0]): lab for lab in labels}


def _highlight_rois(fig: Brain, subject: str, subjects_dir: PathLike[str],
                    rois, colors: dict, alpha: float = 0.5,
                    borders: bool | int = False,
                    parc: str = 'aparc.a2009s') -> Brain:
    """Draw ROI groups as colored surface patches (works on any surface).

    Each group's regions are merged into one label per hemisphere and drawn
    in ``colors[group]``. Unknown region names raise a ``ValueError`` with
    suggestions before anything is drawn.
    """
    spec = _resolve_rois(rois)
    if not spec:
        return fig

    # Validate every region name first, so typos fail before drawing.
    annots = {h: _annot_labels(str(subjects_dir), subject, h, parc)
              for h in fig._hemis}
    known = set().union(*(a.keys() for a in annots.values()))
    unknown = sorted({reg for regions in spec.values()
                      for _, reg in regions if reg not in known})
    if unknown:
        hints = {u: difflib.get_close_matches(u, known, n=3) for u in unknown}
        raise ValueError(
            f'Unknown {parc} region(s) for {subject}: '
            + '; '.join(f'{u!r} (did you mean {h}?)' if h else repr(u)
                        for u, h in hints.items()))

    claimed = {h: set() for h in fig._hemis}
    overlapping = []
    for group, regions in spec.items():
        for hemi in fig._hemis:
            labs = [annots[hemi][reg] for rh, reg in regions
                    if (rh is None or rh == hemi) and reg in annots[hemi]]
            if not labs:
                continue
            label = functools.reduce(operator.add, labs[1:], labs[0].copy())
            label.name = f'{group}-{hemi}'

            verts = set(label.vertices.tolist())
            if claimed[hemi] & verts:
                overlapping.append(group)
            claimed[hemi] |= verts

            fig.add_label(label, color=colors[group], alpha=alpha,
                          borders=borders, hemi=hemi)

    if overlapping:
        warnings.warn(
            f'ROI group(s) {sorted(set(overlapping))} overlap earlier '
            'groups; they are drawn on top.', stacklevel=3)
    return fig


def _assign_groups(names: list[str], groups: Mapping[str, set]
                   ) -> tuple[np.ndarray, int]:
    """Assign each channel to the first group (in order) that lists it.

    Returns the group per channel (``''`` if none) and the number of
    channels that were listed in more than one group.
    """
    out = np.full(len(names), '', dtype=object)
    n_multi = 0
    for i, name in enumerate(names):
        hits = [g for g, chans in groups.items() if name in chans]
        if hits:
            out[i] = hits[0]
            n_multi += len(hits) > 1
    return out, n_multi


def _plot_by_group(fig: Brain, aligned: pd.DataFrame, sizes, colors: dict,
                   elec_kwargs: dict) -> Brain:
    """Draw each group's rows of ``aligned`` in that group's color."""
    groups = aligned['group'].to_numpy()
    sizes = None if sizes is None else np.asarray(sizes, dtype=float)
    for group in colors:
        mask = groups == group
        if not mask.any():
            continue
        fig = _plot_elecs_on_brain(
            fig, aligned[mask].reset_index(drop=True),
            sizes=None if sizes is None else sizes[mask],
            **{**elec_kwargs, 'color': colors[group]})
    return fig


def roi_legend_handles(colors: Mapping) -> list:
    """Matplotlib legend handles for ROI group colors.

    Example::

        ax.legend(handles=roi_legend_handles(brain._roi_colors))
    """
    from matplotlib.patches import Patch
    return [Patch(facecolor=c, edgecolor='none', label=g)
            for g, c in colors.items()]


# Volume labels that never vote in majority assignment (tissue / background,
# not a brain region).
DEFAULT_IGNORE_LABELS = (r'(?i)unknown|white.?matter|wm-hypo|ventricle|csf|'
                         r'vessel|choroid|non-wm')


def _region_groups(label: str, spec: dict) -> list[str]:
    """ROI groups whose region spec matches a volume LUT label name."""
    lh, lreg = _parse_region(label)
    return [g for g, regions in spec.items()
            if any(reg == lreg and (rh is None or rh == lh)
                   for rh, reg in regions)]


def _sphere_offsets(vox2ras: np.ndarray, dist: float) -> np.ndarray:
    """Integer voxel offsets whose centers lie within ``dist`` mm.

    Same neighborhood as ``mne.get_montage_volume_labels`` (seed voxel plus
    voxels with centers <= ``dist`` mm away); for 1 mm voxels and
    ``dist=1`` that is the seed and its 6 face neighbors.
    """
    vox_size = np.linalg.norm(vox2ras[:3, :3], axis=0).min()
    r = int(np.ceil(dist / vox_size))
    grid = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1].reshape(3, -1).T
    ras = grid @ vox2ras[:3, :3].T
    return grid[np.linalg.norm(ras, axis=1) <= dist + 1e-6]


def _majority_assign(pos_mm: np.ndarray, aseg_data: np.ndarray,
                     vox2ras: np.ndarray, dist: float, spec: dict,
                     label_lut: dict, ignore_re: re.Pattern | None
                     ) -> list[dict]:
    """Majority vote of ROI groups over each contact's voxel neighborhood."""
    from nibabel.affines import apply_affine
    offsets = _sphere_offsets(vox2ras, dist)
    seeds = np.round(apply_affine(np.linalg.inv(vox2ras), pos_mm)).astype(int)
    shape = np.array(aseg_data.shape)
    order = list(spec)
    group_cache: dict[str, str | None] = {}

    def vote_key(label: str) -> str | None:
        """ROI group (or ``'other:<label>'``) a label votes for; None = no vote."""
        if label not in group_cache:
            if ignore_re is not None and ignore_re.search(label):
                group_cache[label] = None
            else:
                groups = _region_groups(label, spec)
                group_cache[label] = groups[0] if groups else f'other:{label}'
        return group_cache[label]

    rows = []
    for seed in seeds:
        vox = seed + offsets
        vox = vox[((vox >= 0) & (vox < shape)).all(axis=1)]
        labels = [label_lut.get(int(v), 'Unknown')
                  for v in aseg_data[tuple(vox.T)]]
        center = (label_lut.get(int(aseg_data[tuple(seed)]), 'Unknown')
                  if ((seed >= 0) & (seed < shape)).all() else 'Unknown')

        votes = collections.Counter(
            k for k in map(vote_key, labels) if k is not None)
        if not votes:
            rows.append(dict(roi='', votes={}, margin=0, tie=False,
                             center_label=center, n_voxels=len(labels)))
            continue
        ranked = votes.most_common()
        top_n = ranked[0][1]
        tied = [k for k, n in ranked if n == top_n]
        center_key = vote_key(center)
        if center_key in tied:
            winner = center_key
        else:  # first ROI in spec order, then non-ROI labels
            winner = min(tied, key=lambda k: (order.index(k) if k in order
                                              else len(order), k))
        runner_up = ranked[1][1] if len(ranked) > 1 else 0
        rows.append(dict(
            roi='' if winner.startswith('other:') else winner,
            winner=winner.removeprefix('other:'),
            votes=dict(votes), margin=top_n - runner_up,
            tie=len(tied) > 1, center_label=center, n_voxels=len(labels)))
    return rows


def picks_by_roi(subjs: list[str], rois,
                 subj_dir: PathLike[str] = SUBJECTS_DIR,
                 bids_root: PathLike[str] = BIDS_ROOT,
                 aseg: str = 'aparc.a2009s+aseg',
                 dist: float = 1,
                 assign: str = 'any',
                 ignore_labels: str | None = DEFAULT_IGNORE_LABELS,
                 return_table: bool = False):
    """Find each subject's channels in each ROI from volume labels.

    Positions come straight from ``electrodes.tsv`` (no raw data needed) and
    are labelled from ``aseg`` within ``dist`` mm of each contact, using the
    same voxel neighborhood as :func:`mne.get_montage_volume_labels`.

    Parameters
    ----------
    rois
        Same spec as ``highlight_rois``: ``{group: [regions]}`` or a list of
        regions. Cortical names may be bare (both hemispheres) or
        ``ctx_lh_...``; non-cortical LUT names (``'Left-Hippocampus'``) also
        work.
    dist
        Neighborhood radius in mm (1 mm voxels: ``dist=1`` -> 7 voxels,
        ``dist=2`` -> 33 voxels).
    assign
        ``'any'``: a channel is in every ROI with a label anywhere in its
        neighborhood (channels can be in several ROIs).
        ``'majority'``: each channel goes to **at most one** ROI, the one
        with the most voxels in its neighborhood (summed over the ROI's
        regions). Voxels matching ``ignore_labels`` (white matter, unknown,
        ventricles, CSF by default) do not vote; cortical regions outside
        every ROI do, and if one wins the channel is left unassigned. Ties
        go to the ROI of the contact's own voxel, else the first ROI listed.
    ignore_labels
        Regex of volume labels excluded from the majority vote (``None`` to
        let every label vote, so e.g. white-matter-dominated contacts are
        unassigned).
    return_table
        Also return a per-channel DataFrame (``assign='majority'`` only):
        ``subject, name, roi, winner, votes, margin, tie, center_label,
        n_voxels``.

    Returns
    -------
    ``{group: {subj: [channels]}}``, ready for ``elec_groups`` (plus the
    table if ``return_table``). Subjects that fail (missing files, ...) get
    empty lists and a warning.
    """
    if assign not in ('any', 'majority'):
        raise ValueError(f"assign must be 'any' or 'majority', got {assign!r}")
    if return_table and assign != 'majority':
        raise ValueError("return_table requires assign='majority'")

    spec = _resolve_rois(rois)
    out = {g: {} for g in spec}
    table = []
    ignore_re = re.compile(ignore_labels) if ignore_labels else None
    if assign == 'majority':
        import nibabel as nib
        lut, _ = mne.read_freesurfer_lut()
        label_lut = {v: k for k, v in lut.items()}

    for subj in subjs:
        try:
            pos, names = _get_elec_pos(subj, bids_root, return_names=True)
            ok = np.isfinite(pos).all(axis=1)
            names_ok = list(np.asarray(names)[ok])
            if assign == 'any':
                montage = mne.channels.make_dig_montage(
                    dict(zip(names_ok, pos[ok] / 1000.0)), coord_frame='mri')
                with mne.use_log_level('error'):
                    labels, _ = mne.get_montage_volume_labels(
                        montage, _recon_name(subj), subjects_dir=subj_dir,
                        aseg=aseg, dist=dist)
            else:
                img = nib.load(Path(subj_dir) / _recon_name(subj) / 'mri'
                               / f'{aseg}.mgz')
                rows = _majority_assign(
                    pos[ok], np.asarray(img.dataobj), img.header.get_vox2ras_tkr(),
                    dist, spec, label_lut, ignore_re)
        except Exception as exc:
            warnings.warn(f'{subj}: {type(exc).__name__}: {exc}; '
                          'no ROI picks for this subject.', stacklevel=2)
            for g in spec:
                out[g][subj] = []
            continue

        if assign == 'any':
            parsed = {ch: set().union(*([set(_region_groups(lab, spec))
                                         for lab in labs] or [set()]))
                      for ch, labs in labels.items()}
            for g in spec:
                out[g][subj] = [ch for ch in dict.fromkeys(names)
                                if g in parsed.get(ch, ())]
        else:
            for g in spec:
                out[g][subj] = []
            seen = set()
            for ch, row in zip(names_ok, rows):
                if ch in seen:  # duplicate channel names: keep the first
                    continue
                seen.add(ch)
                if row['roi']:
                    out[row['roi']][subj].append(ch)
                table.append(dict(subject=subj, name=ch, **row))

    if return_table:
        cols = ['subject', 'name', 'roi', 'winner', 'votes', 'margin', 'tie',
                'center_label', 'n_voxels']
        return out, pd.DataFrame(table).reindex(columns=cols)
    return out


def plot_subjs_on_avg(subjs: list[str], subj_dir: PathLike[str] = SUBJECTS_DIR,
                      bids_root: PathLike[str] = BIDS_ROOT,
                      picks: dict[str, list[str | int]] | None = None,
                      avg_subj: str = 'cvs_avg35_inMNI152',
                      method: str = 'auto',
                      surface: str = 'pial',
                      fig: Brain | None = None,
                      elec_kwargs: dict = {},
                      brain_kwargs: dict = {},
                      units: str = 'mm',
                      visibility: str = 'normal_offset',
                      offset_mm: float | None = None,
                      geometry: str = 'rigid_plate',
                      subj_cmap: str | list | tuple | dict | None = None,
                      cortex_tol_mm: float = DEFAULT_CORTEX_TOL_MM,
                      ref_surfs: tuple[str, ...] = _ANAT_SURFS,
                      reg: str = 'sphere.reg',
                      return_aligned: bool = False,
                      highlight_rois=None,
                      elec_groups: Mapping[str, Mapping[str, list[str]]]
                      | None = None,
                      roi_cmap: str | list | tuple | Mapping | None = None,
                      roi_alpha: float = 0.5,
                      roi_borders: bool | int = False,
                      roi_parc: str = 'aparc.a2009s',
                      ) -> Brain | tuple[Brain, pd.DataFrame]:
    """Plot electrodes from multiple subjects on an average brain surface.

    Alignment is handled by :func:`align_electrodes`; ``method='auto'``
    picks the plate pipeline for µECoG grids on pial, and otherwise maps
    cortical contacts by spherical registration (works on inflated) and deep
    contacts by talairach (shown on pial/white only). ``'spherical'`` and
    ``'talairach'`` remain accepted as aliases of ``'plate'`` / ``'volume'``.
    ``visibility``, ``offset_mm`` and ``geometry`` apply to the plate method.

    By default each subject is drawn in a distinct color from the ``tab10``
    colormap.  Pass ``subj_cmap`` to override (colormap name, color list, or
    ``{subj: color}`` dict).  A ``color`` entry in ``elec_kwargs`` applies
    the same color to every subject and overrides ``subj_cmap``.

    ``picks`` maps subject id -> channel names. When given, subjects in
    ``subjs`` without a key are skipped with a warning (not plotted in full);
    use ``picks=None`` to plot every contact of every subject.

    ROI options (see :func:`plot_subj` for details)
    -----------------------------------------------
    highlight_rois
        ``{group: [regions]}`` shaded on the average brain's ``roi_parc``
        annotation.
    elec_groups
        ``{group: {subj: [channels]}}`` -- e.g. ``{roi: picks[roi] for roi in
        ['SMC', 'Auditory']}`` or the output of :func:`picks_by_roi`. Contacts
        are colored by group instead of by subject; a contact in several
        groups goes to the first. Replaces ``picks`` (cannot combine).
    roi_cmap, roi_alpha, roi_borders
        Group colors (shared by patches and electrodes of the same name),
        patch opacity and outline-only drawing.

    If ``return_aligned`` is True, also returns the concatenated per-contact
    alignment table (with ``subject``, ``name`` and, with ``elec_groups``,
    ``group`` columns). Group colors are stored on ``fig._roi_colors``.
    """
    if elec_groups is not None:
        if picks is not None:
            raise ValueError('elec_groups cannot be combined with picks; '
                             'the groups select the channels.')
        if 'color' in elec_kwargs:
            raise ValueError("elec_groups sets colors per group; remove "
                             "'color' from elec_kwargs (use roi_cmap).")

    subj_dir = Path(subj_dir)

    avg_subj = _recon_name(avg_subj)

    if avg_subj not in ['fsaverage', 'cvs_avg35_inMNI152']:
        raise ValueError(f'Invalid average subject: {avg_subj}')

    if fig is None:
        avg_kwargs = copy.deepcopy(brain_kwargs)
        avg_kwargs.pop('show', None)
        fig = Brain(avg_subj, subjects_dir=subj_dir, surf=surface, hemi='both',
                    units=units, **avg_kwargs, show=False)

    plate_kwargs = dict(visibility=visibility, offset_mm=offset_mm,
                        geometry=geometry)

    roi_colors = _roi_group_colors(highlight_rois, elec_groups, roi_cmap)
    fig._roi_colors = roi_colors
    if highlight_rois is not None:
        _highlight_rois(fig, avg_subj, subj_dir, highlight_rois, roi_colors,
                        alpha=roi_alpha, borders=roi_borders, parc=roi_parc)

    use_subj_colors = 'color' not in elec_kwargs and elec_groups is None
    subj_colors = (_resolve_subj_colors(subjs, subj_cmap)
                     if use_subj_colors else None)

    # With a picks dict (or elec_groups), a subject without a key gets no
    # contacts (rather than all of them), so a failed pick computation can't
    # silently plot every contact for that subject.
    if elec_groups is not None:
        missing = [s for s in subjs
                   if not any(s in d for d in elec_groups.values())]
        label = 'elec_groups'
    elif picks is not None:
        missing = [s for s in subjs if s not in picks]
        label = 'picks'
    else:
        missing = []
    if missing:
        warnings.warn(
            f'No {label} entry for subject(s) {missing}; skipping them. '
            f'Add them to `{label}` to plot their contacts.', stacklevel=2)

    aligned_all = []
    n_multi_total = 0
    for subj in subjs:
        recon_subj = _recon_name(subj)
        if subj in missing:
            continue
        if elec_groups is not None:
            group_sets = {str(g): set(d.get(subj, []))
                          for g, d in elec_groups.items()}
            subj_picks = list(set().union(*group_sets.values()))
            if not subj_picks:
                continue
        elif picks is not None:
            subj_picks = picks[subj]
        else:
            subj_picks = None

        elec_pos, sizes, names = _get_elec_pos(
            subj, bids_root, picks=subj_picks,
            return_sizes=True, return_names=True)
        aligned = align_electrodes(
            elec_pos, recon_subj, subj_dir, avg_subj=avg_subj, method=method,
            surface=fig._surf, cortex_tol_mm=cortex_tol_mm,
            ref_surfs=ref_surfs, reg=reg, bids_root=bids_root,
            bids_subj=subj, **plate_kwargs)

        aligned.insert(0, 'name', names)
        aligned.insert(0, 'subject', subj)

        if elec_groups is not None:
            groups, n_multi = _assign_groups(names, group_sets)
            aligned['group'] = groups
            n_multi_total += n_multi
            fig = _plot_by_group(fig, aligned, sizes, roi_colors, elec_kwargs)
        else:
            subj_elec_kwargs = dict(elec_kwargs)
            if subj_colors is not None:
                subj_elec_kwargs['color'] = subj_colors[subj]
            fig = _plot_elecs_on_brain(fig, aligned, sizes=sizes,
                                       **subj_elec_kwargs)
        aligned_all.append(aligned)

    if n_multi_total:
        warnings.warn(f'{n_multi_total} contact(s) are in more than one '
                      'elec_groups group; each is drawn in the first.',
                      stacklevel=2)

    if return_aligned:
        aligned_df = (pd.concat(aligned_all, ignore_index=True)
                      if aligned_all else pd.DataFrame())
        return fig, aligned_df
    return fig


def _parse_grid_name(name: str) -> tuple[int, int] | None:
    """Return ``(row, col)`` for ``R#-C#`` channel names, else ``None``."""
    match = _GRID_NAME.match(name)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _flood_fill_nans(chan_map: np.ndarray, start_r: int, start_c: int):
    """Find NaN cells reachable from ``(start_r, start_c)`` (8-connected)."""
    n_rows, n_cols = chan_map.shape
    visited = {(start_r, start_c)}
    queue = [(start_r, start_c)]

    while queue:
        r, c = queue.pop(0)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            nr, nc = r + dr, c + dc
            if (nr, nc) in visited:
                continue
            if (0 <= nr < n_rows and 0 <= nc < n_cols
                    and np.isnan(chan_map[nr, nc])):
                visited.add((nr, nc))
                queue.append((nr, nc))

    return visited


def _load_chanmap_bids(bids_root: PathLike[str], subj: str
                       ) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Build a chanmap and per-index grid coords from ``channels.tsv``.

    Returns ``(chanmap, chan_coords)`` where ``chan_coords[i]`` is ``(row,
    col)`` for channel index ``i``.  Row order matches ``channels.tsv`` and
    is assumed to align with ``electrodes.tsv`` / iEEG data channel order.
    """
    bids_root = Path(bids_root)
    channels_files = list(bids_root.glob(
        f'sub-{subj}/**/sub-{subj}*_channels.tsv'))
    if not channels_files:
        return None, None

    channels_df = pd.read_csv(channels_files[0], sep='\t')
    chan_coords = []
    for name in channels_df['name'].tolist():
        rc = _parse_grid_name(name)
        if rc is None:
            return None, None
        chan_coords.append(rc)
    chan_coords = np.array(chan_coords)

    n_rows = int(np.max(chan_coords[:, 0])) + 1
    n_cols = int(np.max(chan_coords[:, 1])) + 1
    chanmap = np.full((n_rows, n_cols), np.nan)
    for i, (row, col) in enumerate(chan_coords):
        chanmap[row, col] = i

    if 'electrode_type' in channels_df.columns:
        for i, etype in enumerate(channels_df['electrode_type']):
            if etype == 'macro':
                r, c = chan_coords[i]
                visited = _flood_fill_nans(chanmap, r, c)
                for nr, nc in visited:
                    if (nr, nc) != (r, c):
                        chanmap[nr, nc] = chanmap[r, c]

    return chanmap, chan_coords


def _plate_ids_by_index(chanmap: np.ndarray, chan_coords: np.ndarray,
                        n_electrodes: int) -> np.ndarray:
    """Label electrodes by index using chanmap connected components.

    Electrode index ``i`` is assigned the plate id at grid cell
    ``chan_coords[i]`` from ``channels.tsv``.  Names in ``electrodes.tsv`` are
    not used.
    """
    occupied = ~np.isnan(chanmap)
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    labeled, _ = ndimage_label(occupied, structure=structure)

    plate_ids = np.full(n_electrodes, -1, dtype=int)
    n = min(n_electrodes, len(chan_coords))
    for i in range(n):
        r, c = int(chan_coords[i, 0]), int(chan_coords[i, 1])
        if (0 <= r < chanmap.shape[0] and 0 <= c < chanmap.shape[1]
                and occupied[r, c]):
            plate_ids[i] = labeled[r, c]
    return plate_ids


def _kabsch_rigid_fit(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Apply a least-squares rigid transform mapping ``source`` -> ``target``."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    centroid_src = source.mean(axis=0)
    centroid_tgt = target.mean(axis=0)
    src_centered = source - centroid_src
    tgt_centered = target - centroid_tgt
    h_mat = src_centered.T @ tgt_centered
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    rot = vt_mat.T @ u_mat.T
    if np.linalg.det(rot) < 0:
        vt_mat = vt_mat.copy()
        vt_mat[-1] *= -1
        rot = vt_mat.T @ u_mat.T
    return (src_centered @ rot.T) + centroid_tgt


def _rigid_fit_plates(source: np.ndarray, targets: np.ndarray,
                      plate_ids: np.ndarray,
                      min_points: int = 3) -> np.ndarray:
    """Rigidly fit each plate separately; small/unknown plates keep targets."""
    result = targets.copy()
    for pid in np.unique(plate_ids):
        if pid < 0:
            continue
        mask = plate_ids == pid
        if int(mask.sum()) < min_points:
            continue
        result[mask] = _kabsch_rigid_fit(source[mask], targets[mask])
    return result


def _sph_map_hemi(elec_pos_hemi: np.ndarray, hemi: str,
                  subj_surf_dir: Path, avg_surf_dir: Path,
                  reg_fname_subj: str, reg_fname: str,
                  use_outer: bool) -> tuple[np.ndarray, np.ndarray]:
    """Spherical warp for one hemisphere; returns targets and vertex indices."""
    surface = f'{hemi}.pial-outer-smoothed' if use_outer else f'{hemi}.pial'

    # project to subject (smoothed) pial surface
    _, subj_vert_idx = _surf_kdtree(str(subj_surf_dir / surface)).query(
        elec_pos_hemi)

    # spherical registration between subject and average
    avg_vert_idx = _sph_lookup(subj_surf_dir / reg_fname_subj.format(hemi),
                               avg_surf_dir / reg_fname.format(hemi),
                               subj_vert_idx)

    # project to average (smoothed) pial surface
    avg_surf = _read_surf_verts(str(avg_surf_dir / surface))
    return avg_surf[avg_vert_idx], avg_vert_idx


def _calc_avg_sph(elec_pos: ArrayLike, subj: str, avg_subj: str,
                  subjs_dir: PathLike[str],
                  reg_fname: str = '{}.sphere-outer.reg',
                  visibility: str = 'normal_offset',
                  offset_mm: float | None = None,
                  geometry: str = 'rigid_plate',
                  bids_root: PathLike[str] | None = None) -> np.ndarray:
    """Calculate electrode positions on an average brain via spherical registration.

    Parameters
    ----------
    visibility
        ``'normal_offset'`` pushes foci outward along pial normals so they are
        visible on a pial display; ``'none'`` keeps smoothed-outer coords.
    offset_mm
        Fixed outward offset in mm. ``None`` uses the per-vertex gap between
        pial and smoothed-outer at the mapped vertex index.
    geometry
        ``'rigid_plate'`` preserves native grid geometry via Kabsch fitting per
        chanmap connected component; ``'none'`` keeps independent per-vertex
        warping.
    bids_root
        BIDS root used to load ``channels.tsv`` for chanmap plate segmentation.
        Plate ids are assigned by **row index**: ``elec_pos[i]`` is matched to
        ``channels.tsv`` row ``i`` (same order as iEEG data / chanmap
        localization).  ``electrodes.tsv`` names are not consulted.
    """
    if visibility not in ('none', 'normal_offset'):
        raise ValueError(f'Invalid visibility: {visibility}')
    if geometry not in ('none', 'rigid_plate'):
        raise ValueError(f'Invalid geometry: {geometry}')

    elec_pos = np.asarray(elec_pos, dtype=float)
    if elec_pos.size == 0:
        return np.empty((0, 3))

    if elec_pos.ndim == 1:
        elec_pos = elec_pos.reshape(1, -1)

    subj_dir = Path(subjs_dir) / subj / 'surf'
    avg_dir = Path(subjs_dir) / avg_subj / 'surf'

    reg_fname_subj = copy.deepcopy(reg_fname)
    if avg_subj == 'cvs_avg35_inMNI152':
        reg_fname_subj = reg_fname_subj.removesuffix('.reg') + '-mni.reg'

    use_outer = 'outer' in reg_fname

    plate_ids = None
    if geometry == 'rigid_plate':
        if bids_root is None:
            warnings.warn(
                'rigid_plate geometry requested but bids_root missing; '
                'falling back to per-point warping.',
                stacklevel=2,
            )
            geometry = 'none'
        else:
            chanmap, chan_coords = _load_chanmap_bids(bids_root, subj)
            if chanmap is None:
                warnings.warn(
                    f'Could not build chanmap for subject {subj}; falling '
                    'back to per-point warping.',
                    stacklevel=2,
                )
                geometry = 'none'
            else:
                if len(elec_pos) != len(chan_coords):
                    warnings.warn(
                        f'Subject {subj}: {len(elec_pos)} electrode positions '
                        f'but {len(chan_coords)} channels.tsv rows; plate ids '
                        'assigned by index for the overlapping prefix only.',
                        stacklevel=2,
                    )
                plate_ids = _plate_ids_by_index(
                    chanmap, chan_coords, len(elec_pos))

    avg_proj_verts = []
    for hemi in ('lh', 'rh'):
        if hemi == 'lh':
            hemi_mask = elec_pos[:, 0] < 0
        else:
            hemi_mask = elec_pos[:, 0] > 0

        elec_pos_hemi = elec_pos[hemi_mask]
        if len(elec_pos_hemi) == 0:
            continue

        targets, vert_idx = _sph_map_hemi(
            elec_pos_hemi, hemi, subj_dir, avg_dir,
            reg_fname_subj, reg_fname, use_outer)

        pos_hemi = targets.copy()
        # apply offset along pial normals for pial visibility
        # (not necessary if already using pial surface for registration)
        if visibility == 'normal_offset' and use_outer:
            # build smoothed and pial meshes objects via Trimesh
            smooth_fname = f'{hemi}.pial-outer-smoothed'
            smooth_mesh = _build_trimesh_from_surface(avg_dir / smooth_fname)
            pial_mesh = _build_trimesh_from_surface(avg_dir / f'{hemi}.pial')

            # calculate offsets along pial normals per array/plate
            if plate_ids is not None:
                plate_ids_hemi = plate_ids[hemi_mask]
            else:
                # treat all electrodes as one plate
                plate_ids_hemi = np.ones(len(elec_pos_hemi), dtype=int)

            for pid in np.unique(plate_ids_hemi):
                plate_mask = plate_ids_hemi == pid
                plate_vert_idx = vert_idx[plate_mask]
                plate_normal = _calc_plate_normal(smooth_mesh, plate_vert_idx, outward_only=True)

                plate_mag = _calc_plate_magnitude(pial_mesh, targets, plate_normal)
                pos_hemi[plate_mask] += plate_mag * plate_normal
                    
        # apply rigid plate fitting
        if geometry == 'rigid_plate' and plate_ids is not None:
            plate_ids_hemi = plate_ids[hemi_mask]
            pos_hemi = _rigid_fit_plates(
                elec_pos_hemi, pos_hemi, plate_ids_hemi)

        avg_proj_verts.append(pos_hemi)

    return np.concatenate(avg_proj_verts, axis=0) # return in average brain space


def _build_trimesh_from_surface(surface_path: Path) -> trimesh.Trimesh:
    """Build a Trimesh object from a surface file."""
    vertices, faces = mne.read_surface(surface_path)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    return mesh


def _calc_plate_normal(smooth_mesh: trimesh.Trimesh, vert_idx: np.ndarray, outward_only: bool = True) -> np.ndarray:
    # get pial mesh normals at plate vertices
    smooth_normals = smooth_mesh.vertex_normals[vert_idx]

    # use mean normal as refernce (should point outward)
    mean_normal_init = smooth_normals.mean(axis=0)
    mean_normal_init /= np.linalg.norm(mean_normal_init) # unit

    # no filtering for inward normals
    if not outward_only:
        return mean_normal_init

    # remove inward normals assuming mean is outward
    # (inward normals will have negative dot product with ref)
    mask = (smooth_normals @ mean_normal_init) > 0
    mean_normal = smooth_normals[mask].mean(axis=0)
    mean_normal /= np.linalg.norm(mean_normal)
    return mean_normal

# add typing to header docstring
def _calc_plate_magnitude(target_mesh: trimesh.Trimesh, origins: np.ndarray, direction: np.ndarray, bidirectional: bool = True, percentile: float = 99) -> float:
    """Calculate the magnitude of the projection of the origins onto the direction."""
    # duplicate direction for all origins if only casting in single direction
    if 1 in direction.shape or direction.ndim == 1:
        direction = np.tile(direction.flatten(), (len(origins), 1))

    locs_pos, ray_idx_pos, _ = target_mesh.ray.intersects_location(origins, direction, multiple_hits=False)

    valid_dists = []
    # use distances from positive direction only
    if not bidirectional:
        for i, ray_idx in enumerate(ray_idx_pos):
            dist = np.linalg.norm(locs_pos[i] - origins[ray_idx], axis=0)
            valid_dists.append(dist)
    
    # project ray in opposite direction and filter out hits that are closer in the negative direction
    else:
        locs_neg, ray_idx_neg, _ = target_mesh.ray.intersects_location(origins, -direction, multiple_hits=False)

        neg_dist_by_ray = {}
        for i, ray_idx in enumerate(ray_idx_neg):
            dist = np.linalg.norm(locs_neg[i] - origins[ray_idx], axis=0)
            neg_dist_by_ray[ray_idx] = dist

        for i, ray_idx in enumerate(ray_idx_pos):
            pos_dist = np.linalg.norm(locs_pos[i] - origins[ray_idx], axis=0)
            neg_dist = neg_dist_by_ray.get(ray_idx, np.inf)
            if pos_dist < neg_dist:
                valid_dists.append(pos_dist)

    # proj_magnitude = np.percentile(valid_dists, percentile)
    proj_magnitude = np.max(valid_dists)
    return proj_magnitude


def read_talxfm(subject: str, subjects_dir: PathLike[str]) -> np.ndarray:
    """Compute the surface-RAS (tkrRAS) -> MNI Talairach transform.

    This is a drop-in replacement for :func:`mne.read_talxfm` that does not
    require ``orig.mgz``/``T1.mgz``. ``recon-all-clinical`` does not write those
    volumes (it produces ``native.mgz`` in a *different* space), but it does
    write ``mri/transforms/talairach.xfm`` and conformed volumes such as
    ``brainmask.mgz`` whose geometry matches the surfaces and the talairach
    transform. We read the RAS->MNI part from ``talairach.xfm`` and derive the
    tkrRAS->scanner-RAS part from the first available conformed volume.

    For standard ``recon-all`` subjects this returns exactly the same transform
    as :func:`mne.read_talxfm` (``orig.mgz`` and ``brainmask.mgz`` share the
    conformed geometry).

    Returns the ``(4, 4)`` affine matrix (in meters).
    """
    subjects_dir = Path(subjects_dir)

    # RAS (scanner, non-zero origin) -> MNI Talairach, from talairach.xfm
    ras_mni_t = read_ras_mni_t(subject, subjects_dir)
    ras_mni_t["trans"][:3, 3] /= 1000.0  # mm -> m

    # tkrRAS ('mri') -> scanner RAS, derived from the conformed volume geometry.
    # orig/T1 for standard recon-all; brainmask for recon-all-clinical.
    mri_dir = subjects_dir / subject / "mri"
    for vol in ("orig.mgz", "T1.mgz", "brainmask.mgz"):
        path = mri_dir / vol
        if path.is_file():
            break
    else:
        raise FileNotFoundError(
            f"No conformed volume (orig/T1/brainmask) found in {mri_dir}")

    _, _, mri_ras_t, _, _ = _read_mri_info(path)
    mri_mni_t = combine_transforms(mri_ras_t, ras_mni_t, "mri", "mni_tal")
    return mri_mni_t["trans"]


def _calc_avg_tal(
    elec_pos: ArrayLike,
    subj: str,
    avg_subj: str,
    subjs_dir: PathLike[str],
    surface: str | None = None,
) -> np.ndarray:
    """Map electrode positions from subject tkrRAS to average-subject tkrRAS.

    Parameters
    ----------
    elec_pos : array, shape (n_electrodes, 3)
        Electrode coordinates in subject tkrRAS, in mm.
    surface : str | None
        If provided (e.g. 'pial'), project coordinates onto the
        corresponding average-subject surface.

    Returns
    -------
    coords : array, shape (n_electrodes, 3)
        Coordinates in average-subject tkrRAS, in mm.
        If surface is provided, coordinates are projected onto that surface.
    """
    # Both transforms map tkrRAS (m) -> MNI Talairach (m).
    tal_subj = read_talxfm(subj, subjs_dir)
    tal_avg = read_talxfm(avg_subj, subjs_dir)

    # Subject tkrRAS -> average-subject tkrRAS.
    xform = np.linalg.inv(tal_avg) @ tal_subj

    # Input coordinates are mm; MNE transforms use meters.
    elec_pos_m = np.asarray(elec_pos) / 1000.0
    coords_avg_mm = transform_coords(elec_pos_m, xform) * 1000.0

    if surface is None:
        return coords_avg_mm

    # Snap to the nearest vertex of the average surface (either hemisphere),
    # preserving original electrode order.
    hemis, verts, _ = _map_to_surface_verts(
        coords_avg_mm, avg_subj, subjs_dir, ref_surfs=(surface,))
    projected = coords_avg_mm.copy()
    for hemi in ("lh", "rh"):
        mask = hemis == hemi
        if mask.any():
            surf_verts = _read_surf_verts(
                _surf_path(subjs_dir, avg_subj, hemi, surface))
            projected[mask] = surf_verts[verts[mask]]

    return projected


def load_channels_tsv(bids_layout, subject):
    """Load a subject's channels.tsv as a DataFrame.

    Parameters
    ----------
    bids_layout : BIDSLayout
        The BIDS layout object for the dataset.
    subject : str
        The subject identifier (without 'sub-' prefix).

    Returns
    -------
    pd.DataFrame
        The channels.tsv contents.
    """
    bids_root = Path(bids_layout.root)
    channels_files = list(bids_root.glob(
        f'sub-{subject}/**/sub-{subject}*_channels.tsv'))
    if not channels_files:
        raise FileNotFoundError(
            f'No channels.tsv found for subject {subject}')

    return pd.read_csv(channels_files[0], sep='\t')

