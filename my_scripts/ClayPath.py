"""
ClayPath.py
===========
Minimum free energy path (MFEP) on a 2-D free energy surface using the
simplified string method (E et al., J. Chem. Phys. 126, 164103, 2007).

The string is a discretised curve of *n_images* images connecting two
specified endpoints.  At each iteration:

  1. Every *interior* image is moved one step down the normalised free
     energy gradient (gradient-descent step, normalised to unit length).
  2. The whole string is re-parameterised so images are equally spaced in
     normalised arc-length  (u = r/r_range,  v = θ/θ_range ∈ [0,1]).

Steps 1–2 are repeated until convergence (max interior-image displacement
< tol, measured in normalised units) or max_iter is reached.

Usage
-----
>>> from ClayPath import ClayPath
>>> cp = ClayPath(pmf2d_obj, n_images=60)
>>> cp.set_endpoints(r_start=1.5, theta_start=60.0, r_end=0.35, theta_end=15.0)
>>> cp.run_string_method(step_size=0.02, max_iter=3000, tol=1e-5)
>>> cp.print_summary()

or using automatic endpoint detection::

>>> cp.auto_endpoints(mode='adsorption')
>>> cp.run_string_method()

Requirements
------------
numpy, scipy (RectBivariateSpline, minimum_filter)
ClayPMF2D  (for type-hint and _smoke_test mock)
"""

import os
import sys
import warnings
import tempfile

import numpy as np
_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # np.trapz was removed in NumPy 2.4

try:
    from scipy.interpolate import RectBivariateSpline
    from scipy.ndimage import minimum_filter
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False

# ── ClayPMF2D import (type-hinting + smoke test) ────────────────────────────
try:
    from my_scripts.ClayPMF2D import ClayPMF2D as _ClayPMF2D
except ImportError:
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from ClayPMF2D import ClayPMF2D as _ClayPMF2D
    except ImportError:
        _ClayPMF2D = None


# ============================================================================
# DrugPMFLoader — load 1-D drug PMF profiles from WHAM CSV files
# ============================================================================

class DrugPMFLoader:
    """
    Load bulk-referenced, bulk-truncated 1-D PMF profiles for drug compounds
    from a WHAM-output CSV file.

    The returned ``drug_pmf_collections`` dict has the standard format used
    by all downstream analysis code::

        {compound_name: {'all_reps': {'pmf': {'DRUG': {
            'z_centers': ndarray,   # Å, negative = near surface, 0 = bulk
            'pmf':       ndarray,   # kJ/mol, bulk-referenced
        }}}}}

    Parameters
    ----------
    csv_path : str
        Path to the WHAM CSV file.
    drug_cols : dict
        Mapping of compound name → (energy_column_index, error_column_index).
        Column indices are 0-based after ``n_skip_rows`` header rows.
    energy_units : str
        'kT'   — values are in kT; converted to kJ/mol automatically.
        'kJ/mol' — values already in kJ/mol, used as-is.
    kT_kJmol : float
        Conversion factor kT → kJ/mol.  Default 8.314472e-3 × 298.15.
    bulk_frac : float
        Fraction of points closest to ξ = 0 (box centre) used to compute
        the bulk reference (median subtraction).  Default 0.20.
    pmf_max : float
        Hard cap applied after bulk-referencing.  Default 20.0 kJ/mol.
    xi_min : float
        Minimum reaction coordinate ξ to retain (nm).  Default 0.0.
    xi_max : float
        Maximum reaction coordinate ξ to retain (nm).  Default 2.4.
    w_truncate : float or None
        Truncate the PMF curve at the surface end where W first exceeds this
        value (kJ/mol).  None disables truncation.  Default 2.0.
    n_skip_rows : int
        Number of header rows to skip when reading the CSV.  Default 5.

    Usage
    -----
    >>> loader = DrugPMFLoader(
    ...     csv_path   = '/path/to/neutral_PMF.csv',
    ...     drug_cols  = {'caffeine': (7, 8), 'paracetamol': (23, 24)},
    ...     bulk_frac  = 0.20,
    ...     xi_max     = 2.4,
    ...     w_truncate = 2.0,
    ... )
    >>> drug_pmf_collections = loader.load()
    """

    _kT_kJmol_default = 8.314472e-3 * 298.15

    def __init__(
        self,
        csv_path,
        drug_cols,
        energy_units  = 'kT',
        kT_kJmol      = None,
        bulk_frac     = 0.20,
        pmf_max       = 20.0,
        xi_min        = 0.0,
        xi_max        = 2.4,
        w_truncate    = 5.0,
        n_skip_rows   = 5,
    ):
        self.csv_path     = str(csv_path)
        self.drug_cols    = dict(drug_cols)
        self.energy_units = str(energy_units)
        self.kT_kJmol     = float(kT_kJmol) if kT_kJmol is not None else self._kT_kJmol_default
        self.bulk_frac    = float(bulk_frac)
        self.pmf_max      = float(pmf_max)
        self.xi_min       = float(xi_min)
        self.xi_max       = float(xi_max)
        self.w_truncate   = float(w_truncate) if w_truncate is not None else None
        self.n_skip_rows  = int(n_skip_rows)
        self._collections = None   # cached after first load()

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _truncate_at_threshold(r_nm, W, threshold):
        """Return (r_nm, W) truncated where W first exceeds threshold (scanning from bulk end)."""
        for i in range(len(W)):
            if W[i] > threshold:
                return r_nm[:i], W[:i]
        return r_nm, W

    def _process_single(self, xi_raw, E_raw):
        """Apply unit conversion, bulk reference, cap, truncation to one curve."""
        import numpy as np
        if self.energy_units == 'kT':
            E_raw = E_raw * self.kT_kJmol
        elif self.energy_units in ('kCal/mol', 'kcal/mol'):
            E_raw = E_raw * 4.184   # kcal → kJ

        mask  = (xi_raw >= self.xi_min) & (xi_raw <= self.xi_max)
        order = np.argsort(xi_raw[mask])
        r_nm  = xi_raw[mask][order]
        W     = E_raw[mask][order]

        n_bulk = max(1, int(self.bulk_frac * len(r_nm)))
        W -= np.nanmedian(W[:n_bulk])
        W  = np.clip(W, None, self.pmf_max)

        if self.w_truncate is not None:
            r_nm, W = self._truncate_at_threshold(r_nm, W, self.w_truncate)

        return r_nm, W

    # ------------------------------------------------------------------ #
    # load                                                                 #
    # ------------------------------------------------------------------ #

    def load(self, force_reload=False):
        """
        Read the CSV and return ``drug_pmf_collections``.

        Results are cached; pass ``force_reload=True`` to re-read the file.

        Returns
        -------
        dict  {compound: {'all_reps': {'pmf': {'DRUG': {'z_centers': ..., 'pmf': ...}}}}}
        """
        import numpy as np
        import pandas as pd

        if self._collections is not None and not force_reload:
            return self._collections

        df = pd.read_csv(self.csv_path, skiprows=self.n_skip_rows, header=None)
        df = df.dropna(subset=[0])
        xi_raw = df[0].values.astype(float)

        collections = {}
        for compound, (e_col, _de_col) in self.drug_cols.items():
            E_raw = pd.to_numeric(df[e_col], errors='coerce').values.astype(float)
            valid = ~np.isnan(E_raw)
            if valid.sum() < 3:
                print(f'  Warning: {compound}: fewer than 3 valid points, skipped.')
                continue

            r_nm, W = self._process_single(xi_raw[valid], E_raw[valid])
            z_centers_A = -(r_nm * 10.0)

            collections[compound] = {
                'all_reps': {
                    'pmf': {'DRUG': {'z_centers': z_centers_A, 'pmf': W}}
                }
            }

        self._collections = collections
        return collections

    # ------------------------------------------------------------------ #
    # load_replicates — load per-replicate PMFs from a block CSV         #
    # ------------------------------------------------------------------ #

    def load_replicates(
        self,
        csv_path,
        drug_blocks,
        n_reps      = 5,
        block_width = 7,
        verbose     = True,
        w_truncate  = 'loader',
    ):
        """
        Load individual replicate PMF profiles from a block-organised WHAM CSV.

        CSV layout (after n_skip_rows header rows):
            columns 0, 7, 14, ...   — ξ (nm) for each compound block
            columns 1–5, 8–12, ...  — replicate energies within each block

        Parameters
        ----------
        csv_path : str
            Path to the full-replicates WHAM CSV.
        drug_blocks : dict
            {compound: block_index} — block_index × block_width gives the
            0-based ξ column for that compound.
        n_reps : int
            Number of replicate energy columns per block.  Default 5.
        block_width : int
            Total columns per block (ξ + n_reps + padding).  Default 7.
        verbose : bool
            Print a per-replicate summary.
        w_truncate : float, None, or 'loader'
            Override the loader's ``w_truncate`` for this call only.
            ``'loader'`` (default) → use ``self.w_truncate`` unchanged.
            ``None`` → disable truncation.
            float → truncate where W first exceeds this value (kJ/mol).

        Returns
        -------
        drug_pmf_reps : dict
            {compound: {'rep1': {'z_centers': ndarray, 'pmf': ndarray}, ...}}
        """
        import numpy as np
        import pandas as pd

        # temporarily override w_truncate if the caller supplied one
        _saved_wt = self.w_truncate
        if w_truncate != 'loader':
            self.w_truncate = float(w_truncate) if w_truncate is not None else None
        try:
            return self._load_replicates_impl(
                csv_path, drug_blocks, n_reps, block_width, verbose)
        finally:
            self.w_truncate = _saved_wt

    def _load_replicates_impl(
        self,
        csv_path,
        drug_blocks,
        n_reps,
        block_width,
        verbose,
    ):
        """Internal implementation called by load_replicates."""
        import numpy as np
        import pandas as pd

        df = pd.read_csv(csv_path, skiprows=self.n_skip_rows, header=None)

        drug_pmf_reps = {}
        for compound, blk in drug_blocks.items():
            xi_col   = blk * block_width
            rep_cols = [xi_col + r for r in range(1, n_reps + 1)]

            sub    = df[[xi_col] + rep_cols].dropna(subset=[xi_col])
            xi_raw = sub[xi_col].values.astype(float)

            reps = {}
            for rep_idx, col in enumerate(rep_cols, start=1):
                E_raw = pd.to_numeric(sub[col], errors='coerce').values.astype(float)
                valid = ~np.isnan(E_raw)
                if valid.sum() < 3:
                    continue
                r_nm, W = self._process_single(xi_raw[valid], E_raw[valid])
                reps[f'rep{rep_idx}'] = {
                    'z_centers': -(r_nm * 10.0),
                    'pmf':        W,
                }

            drug_pmf_reps[compound] = reps

        if verbose:
            print(f"\n{'─'*75}")
            print(f"Loaded replicates  ({csv_path.split('/')[-1]})")
            print(f"  energy_units={self.energy_units}  bulk_frac={self.bulk_frac}"
                  f"  xi=[{self.xi_min},{self.xi_max}] nm"
                  f"  w_truncate={self.w_truncate} kJ/mol")
            print(f"{'─'*75}")
            for compound, reps in drug_pmf_reps.items():
                print(f"\n  {compound.replace('_', ' ').title()}")
                for rep_key, v in reps.items():
                    w_min = v['pmf'].min()
                    flag  = '  Warning: SHALLOW' if w_min > -2.0 else ''
                    print(f"    {rep_key}:  n={len(v['z_centers']):4d}  "
                          f"W_min={w_min:+6.1f}  W_max={v['pmf'].max():+5.1f}  kJ/mol{flag}")
                if len(reps) < n_reps:
                    print(f"    Warning: only {len(reps)}/{n_reps} replicates loaded!")
            print(f"\n{'─'*75}")
            print(f" {len(drug_pmf_reps)} compounds, "
                  f"{sum(len(r) for r in drug_pmf_reps.values())} total replicates")

        return drug_pmf_reps

    # ------------------------------------------------------------------ #
    # summary                                                              #
    # ------------------------------------------------------------------ #

    def summary(self):
        """Print a one-line summary per compound."""
        if self._collections is None:
            print('Call load() first.')
            return
        n = len(self._collections)
        print(f"\n{'─'*65}")
        print(f"DrugPMFLoader  ({self.csv_path.split('/')[-1]})")
        print(f"  energy_units={self.energy_units}  bulk_frac={self.bulk_frac}"
              f"  xi=[{self.xi_min},{self.xi_max}] nm"
              f"  w_truncate={self.w_truncate} kJ/mol")
        print(f"{'─'*65}")
        for compound, data in self._collections.items():
            ir = data['all_reps']['pmf']['DRUG']
            print(f"  {compound:<30s}  n={len(ir['z_centers']):4d}"
                  f"  W=[{ir['pmf'].min():+.1f}, {ir['pmf'].max():+.1f}] kJ/mol")
        print(f"{'─'*65}")
        print(f"  Total: {n} compounds\n")

    # ------------------------------------------------------------------ #
    # _get_d_W — extract (d, W) array for one compound                   #
    # ------------------------------------------------------------------ #

    def _get_d_W(self, compound, si_A, surface_cutoff_A, plot_max_A, w_max_plot):
        """Return (d_A, W_kJmol) beyond the surface cutoff, or (None, None)."""
        import numpy as np
        data = self._collections[compound]
        ir   = data['all_reps']['pmf']['DRUG']
        z    = np.array(ir['z_centers'])
        W    = np.array(ir['pmf'])
        mask = z <= 0.0
        d_h  = z[mask] + si_A
        W_h  = W[mask]
        cut  = (d_h >= surface_cutoff_A) & (d_h <= plot_max_A) & (W_h <= w_max_plot)
        d_s, W_s = d_h[cut], W_h[cut]
        if len(d_s) < 3:
            return None, None
        order = np.argsort(d_s)
        return d_s[order], W_s[order]

    # ------------------------------------------------------------------ #
    # plot_pmf_aligned — align each compound to its own PMF minimum      #
    # ------------------------------------------------------------------ #

    def plot_pmf_aligned(
        self,
        si_A,
        surface_cutoff_A = 2.8,
        plot_max_A       = 25.0,
        w_max_plot       = 20.0,
        figsize          = (10, 6),
        cmap             = 'tab20',
        line_width       = 1.8,
        line_alpha       = 0.9,
        xlim             = (-10, 20),
        ylim             = None,
        xlabel           = r'd $-$ d$_{\rm min}$  (Å)',
        ylabel           = 'W  (kJ/mol)',
        title            = 'Drug PMF profiles aligned at minimum',
        legend_fontsize  = 7,
        legend_ncol      = 2,
        legend_loc       = 'upper right',
        label_fontsize   = 13,
        grid_alpha       = 0.25,
        savefig          = None,
        dpi              = 300,
        show             = True,
    ):
        """
        Plot all compound PMF profiles, each shifted so its own minimum is at x=0.

        Parameters
        ----------
        si_A : float
            Si surface z-position in Å (from clay_boundaries_improved).
        surface_cutoff_A : float
            Exclude d below this value (inside clay).
        plot_max_A : float
            Maximum d to include.
        w_max_plot : float
            Maximum W to include (clips high-energy tail).
        savefig : str or None
            Path to save figure.  None = do not save.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        if self._collections is None:
            raise RuntimeError("Call load() first.")

        compounds = list(self._collections.keys())
        colors = self._resolve_colors(cmap, len(compounds))

        fig, ax = plt.subplots(figsize=figsize)

        for compound, color in zip(compounds, colors):
            d_s, W_s = self._get_d_W(compound, si_A, surface_cutoff_A, plot_max_A, w_max_plot)
            if d_s is None:
                continue
            d_min = d_s[int(np.nanargmin(W_s))]
            ax.plot(d_s - d_min, W_s, color=color,
                    lw=line_width, alpha=line_alpha,
                    label=compound.replace('_', ' ').title())

        ax.axvline(0, color='k', lw=0.8, ls='--', alpha=0.4)
        ax.axhline(0, color='k', lw=0.5, ls=':',  alpha=0.4)
        ax.set_xlabel(xlabel, fontsize=label_fontsize)
        ax.set_ylabel(ylabel, fontsize=label_fontsize)
        ax.set_title(title, fontsize=label_fontsize)
        ax.legend(fontsize=legend_fontsize, ncol=legend_ncol, loc=legend_loc, framealpha=0.85)
        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=grid_alpha)
        plt.tight_layout()
        if savefig:
            plt.savefig(savefig, dpi=dpi, transparent=True)
            print(f'\u2713 Saved: {savefig}')
        if show:
            plt.show()
        return fig, ax

    # ------------------------------------------------------------------ #
    # plot_pmf_reps_qc — QC grid: all replicates + mean ± SEM fill      #
    # ------------------------------------------------------------------ #

    def plot_pmf_reps_qc(
        self,
        drug_pmf_reps,
        si_A,
        surface_cutoff_A         = 2.8,
        n_cols                   = 4,
        panel_w                  = 4.5,
        panel_h                  = 3.5,
        rep_colors               = None,
        rep_lw                   = 0.9,
        rep_alpha                = 0.6,
        shallow_threshold        = -2.0,
        mean_color               = 'k',
        mean_lw                  = 2.0,
        show_fill                = True,
        fill_alpha               = 0.15,
        fill_type                = 'sem',
        xlabel                   = 'd  (Å)',
        ylabel                   = 'W  (kJ/mol)',
        panel_title_fontsize     = 8,
        panel_title_fontweight   = 'normal',
        panel_label_fontsize     = 7,
        panel_label_fontweight   = 'normal',
        panel_tick_fontsize      = 6,
        panel_tick_fontweight    = 'normal',
        show_annotation          = False,
        annotation_fontsize      = 6,
        show_legend              = True,
        legend_fontsize          = 5,
        suptitle                 = None,
        show_suptitle            = True,
        suptitle_fontsize        = 13,
        savefig                  = None,
        dpi                      = 150,
        show                     = True,
        save_individual_figures      = False,
        show_individual_figures      = False,
        individual_figsize           = (5, 4),
        individual_savefig_dir       = None,
        individual_savefig_prefix    = 'pmf_reps_qc',
    ):
        """
        QC grid: one panel per compound showing all replicates, the mean
        curve, and an optional ±SEM (or ±std) fill band.

        Parameters
        ----------
        drug_pmf_reps : dict
            Output of ``load_replicates()``.
        si_A : float
            Si surface z-position in Å.
        show_fill : bool
            Shade the spread band around the mean curve.
        fill_type : str
            'sem' — standard error of the mean; 'std' — standard deviation.
        shallow_threshold : float
            Replicates with W_min above this value are plotted dashed.
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from scipy.interpolate import interp1d

        _DEFAULT_COLORS = ['#aaaaaa', '#999999', '#888888', '#777777', '#666666']
        colors    = rep_colors or _DEFAULT_COLORS
        compounds = list(drug_pmf_reps.keys())
        n_rows    = int(np.ceil(len(compounds) / n_cols))

        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(panel_w * n_cols, panel_h * n_rows),
            sharex=False, sharey=False,
        )
        axes = np.array(axes).reshape(n_rows, n_cols)

        if show_suptitle:
            _title = suptitle or 'PMF — all replicates (QC)'
            fig.suptitle(_title, fontsize=suptitle_fontsize, y=1.01)

        for idx, compound in enumerate(compounds):
            ax   = axes[idx // n_cols, idx % n_cols]
            reps = drug_pmf_reps[compound]
            ax.set_title(compound.replace('_', ' ').title(),
                         fontsize=panel_title_fontsize, fontweight=panel_title_fontweight)
            ax.axhline(0, color='k', lw=0.5, ls=':')

            rep_curves = []
            for (rep_key, v), col in zip(reps.items(), colors):
                z    = np.array(v['z_centers'])
                W    = np.array(v['pmf'])
                mask = z <= 0.0
                d_h  = z[mask] + si_A
                W_h  = W[mask]
                cut  = d_h >= surface_cutoff_A
                d_s, W_s = d_h[cut], W_h[cut]
                if len(d_s) < 3:
                    continue
                order    = np.argsort(d_s)
                d_s, W_s = d_s[order], W_s[order]
                shallow  = W_s.min() > shallow_threshold
                ax.plot(d_s, W_s, color=col, lw=rep_lw, alpha=rep_alpha,
                        ls='--' if shallow else '-', label=rep_key)
                rep_curves.append((d_s, W_s))

            if len(rep_curves) >= 2:
                # union grid: widest range; nanmean handles gaps where a rep is missing
                d_min_all = min(c[0].min() for c in rep_curves)
                d_max_all = max(c[0].max() for c in rep_curves)
                if d_max_all > d_min_all:
                    d_common = np.linspace(d_min_all, d_max_all, 300)
                    W_stack  = np.array([
                        interp1d(c[0], c[1], bounds_error=False,
                                 fill_value=np.nan)(d_common)
                        for c in rep_curves
                    ])
                    n_valid = np.sum(~np.isnan(W_stack), axis=0)
                    W_mean  = np.where(n_valid >= 1, np.nanmean(W_stack, axis=0), np.nan)
                    ax.plot(d_common, W_mean, color=mean_color,
                            lw=mean_lw, label='mean', zorder=3)

                    if show_fill:
                        W_std  = np.nanstd(W_stack, axis=0, ddof=1)
                        spread = np.where(
                            n_valid >= 2,
                            W_std / np.sqrt(np.maximum(n_valid, 1)) if fill_type == 'sem' else W_std,
                            np.nan,
                        )
                        ax.fill_between(
                            d_common,
                            W_mean - spread, W_mean + spread,
                            color=mean_color, alpha=fill_alpha, zorder=2,
                        )

            if show_annotation and len(rep_curves) >= 1:
                if len(rep_curves) >= 2:
                    _wm = float(np.nanmin(W_mean))
                    _dm = float(d_common[int(np.nanargmin(W_mean))])
                else:
                    _wm = float(np.nanmin(rep_curves[0][1]))
                    _dm = float(rep_curves[0][0][int(np.nanargmin(rep_curves[0][1]))])
                ax.annotate(
                    f'$PMF_{{\\rm min}}$={_wm:+.1f} kJ/mol\n$d_{{\\rm min}}$={_dm:.1f} \u00c5\nn={len(rep_curves)}',
                    xy=(0.97, 0.03), xycoords='axes fraction',
                    ha='right', va='bottom', fontsize=annotation_fontsize,
                    bbox=dict(fc='white', ec='none', alpha=0.0),
                )

            ax.set_xlabel(xlabel, fontsize=panel_label_fontsize, fontweight=panel_label_fontweight)
            ax.set_ylabel(ylabel, fontsize=panel_label_fontsize, fontweight=panel_label_fontweight)
            ax.tick_params(labelsize=panel_tick_fontsize)
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_fontweight(panel_tick_fontweight)
            if show_legend:
                ax.legend(fontsize=legend_fontsize, loc='upper right', framealpha=0.7)

            # ── individual figure per compound ────────────────────────
            if save_individual_figures or show_individual_figures:
                import os
                fig_i, ax_i = plt.subplots(figsize=individual_figsize)
                ax_i.set_title(compound.replace('_', ' ').title(),
                               fontsize=panel_title_fontsize, fontweight=panel_title_fontweight)
                ax_i.axhline(0, color='k', lw=0.5, ls=':')
                for (rep_key, v), col in zip(reps.items(), colors):
                    z    = np.array(v['z_centers']); W = np.array(v['pmf'])
                    mask = z <= 0.0
                    d_h  = z[mask] + si_A; W_h = W[mask]
                    cut  = d_h >= surface_cutoff_A
                    d_s, W_s = d_h[cut], W_h[cut]
                    if len(d_s) < 3: continue
                    order = np.argsort(d_s); d_s, W_s = d_s[order], W_s[order]
                    ax_i.plot(d_s, W_s, color=col, lw=rep_lw, alpha=rep_alpha,
                              ls='--' if W_s.min() > shallow_threshold else '-', label=rep_key)
                if len(rep_curves) >= 2:
                    _d_lo = min(c[0].min() for c in rep_curves)
                    _d_hi = max(c[0].max() for c in rep_curves)
                    if _d_hi > _d_lo:
                        _d_c = np.linspace(_d_lo, _d_hi, 300)
                        _Ws  = np.array([interp1d(c[0], c[1], bounds_error=False,
                                                  fill_value=np.nan)(_d_c) for c in rep_curves])
                        _nv  = np.sum(~np.isnan(_Ws), axis=0)
                        _Wm  = np.where(_nv >= 1, np.nanmean(_Ws, axis=0), np.nan)
                        ax_i.plot(_d_c, _Wm, color=mean_color, lw=mean_lw, label='mean', zorder=3)
                        if show_fill:
                            _Wstd = np.nanstd(_Ws, axis=0, ddof=1)
                            _sp = np.where(_nv >= 2,
                                           _Wstd / np.sqrt(np.maximum(_nv, 1)) if fill_type == 'sem' else _Wstd,
                                           np.nan)
                            ax_i.fill_between(_d_c, _Wm - _sp, _Wm + _sp,
                                              color=mean_color, alpha=fill_alpha, zorder=2)
                if show_annotation and len(rep_curves) >= 1:
                    if len(rep_curves) >= 2:
                        _wm_i = float(np.nanmin(_Wm))
                        _dm_i = float(_d_c[int(np.nanargmin(_Wm))])
                    else:
                        _wm_i = float(np.nanmin(rep_curves[0][1]))
                        _dm_i = float(rep_curves[0][0][int(np.nanargmin(rep_curves[0][1]))])
                    ax_i.annotate(
                        f'$PMF_{{\\rm min}}$={_wm_i:+.1f} kJ/mol\n$d_{{\\rm min}}$={_dm_i:.1f} \u00c5\nn={len(rep_curves)}',
                        xy=(0.97, 0.03), xycoords='axes fraction',
                        ha='right', va='bottom', fontsize=annotation_fontsize,
                        bbox=dict(fc='white', ec='none', alpha=0.0),
                    )
                ax_i.set_xlabel(xlabel, fontsize=panel_label_fontsize, fontweight=panel_label_fontweight)
                ax_i.set_ylabel(ylabel, fontsize=panel_label_fontsize, fontweight=panel_label_fontweight)
                ax_i.tick_params(labelsize=panel_tick_fontsize)
                for lbl in ax_i.get_xticklabels() + ax_i.get_yticklabels():
                    lbl.set_fontweight(panel_tick_fontweight)
                if show_legend:
                    ax_i.legend(fontsize=legend_fontsize, loc='upper right', framealpha=0.7)
                fig_i.tight_layout()
                if save_individual_figures:
                    _dir = individual_savefig_dir or (os.path.dirname(savefig) if savefig else '.')
                    _fname = os.path.join(_dir, f'{individual_savefig_prefix}_{compound}.png')
                    fig_i.savefig(_fname, dpi=dpi, bbox_inches='tight', transparent=True)
                    print(f'\u2713 {compound}: {_fname}')
                if show_individual_figures:
                    plt.show()
                else:
                    plt.close(fig_i)

        for idx in range(len(compounds), n_rows * n_cols):
            axes[idx // n_cols, idx % n_cols].set_visible(False)

        fig.tight_layout()
        if savefig:
            plt.savefig(savefig, dpi=dpi, bbox_inches='tight', transparent=True)
            print(f'\u2713 Saved: {savefig}')
        if show:
            plt.show()
        return fig, axes

    # ------------------------------------------------------------------ #
    # plot_pmf_reps_overlay — overlaid mean ± SEM from replicates        #
    # ------------------------------------------------------------------ #

    def plot_pmf_reps_overlay(
        self,
        drug_pmf_reps,
        si_A,
        colors               = None,
        surface_cutoff_A     = 2.5,
        plot_max_A           = 25.0,
        shallow_threshold    = -2.0,
        fill_type            = 'sem',
        fill_alpha           = 0.18,
        line_width           = 1.8,
        figsize              = (12, 7),
        xlabel               = 'd  (Å from Si surface)',
        ylabel               = 'W  (kJ/mol)',
        title                = None,
        show_title           = True,
        title_fontsize       = 12,
        label_fontsize       = 13,
        tick_fontsize        = 11,
        legend_fontsize      = 7,
        legend_ncol          = 2,
        legend_loc           = 'upper right',
        legend_frameon       = False,
        legend_frame_alpha   = 0.0,
        xlim                 = None,
        ylim                 = None,
        grid_alpha           = 0.2,
        zeroline             = True,
        savefig              = None,
        dpi                  = 300,
        show                 = True,
    ):
        """
        Single overlaid figure: per-compound mean ± SEM computed from replicates.

        Shallow replicates (W_min > shallow_threshold) are excluded from the
        mean/SEM.  Intersection grid is used (mean only where all valid
        replicates overlap).

        Parameters
        ----------
        drug_pmf_reps : dict
            Output of ``load_replicates()``.
        si_A : float
            Si surface z-position in Å.
        colors : dict or None
            {compound: color} mapping.  None → tab20 colormap.
        shallow_threshold : float
            Replicates with W_min above this are excluded.
        fill_type : str
            'sem' or 'std'.
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from scipy.interpolate import interp1d

        compounds = list(drug_pmf_reps.keys())
        if colors is None:
            _cl = self._resolve_colors('tab20', len(compounds))
            colors = dict(zip(compounds, _cl))

        fig, ax = plt.subplots(figsize=figsize)

        for compound, reps in drug_pmf_reps.items():
            color = colors.get(compound, 'gray')

            rep_curves = []
            for v in reps.values():
                z    = np.array(v['z_centers'])
                W    = np.array(v['pmf'])
                mask = z <= 0.0
                d_h  = z[mask] + si_A
                W_h  = W[mask]
                cut  = (d_h >= surface_cutoff_A) & (d_h <= plot_max_A)
                d_s, W_s = d_h[cut], W_h[cut]
                if len(d_s) < 3:
                    continue
                order = np.argsort(d_s)
                d_s, W_s = d_s[order], W_s[order]
                if W_s.min() <= shallow_threshold:
                    rep_curves.append((d_s, W_s))

            if len(rep_curves) < 2:
                continue

            # intersection grid: only where every rep has data
            d_lo = max(c[0].min() for c in rep_curves)
            d_hi = min(c[0].max() for c in rep_curves)
            if d_hi <= d_lo:
                continue

            d_common = np.linspace(d_lo, d_hi, 400)
            W_stack  = np.array([
                interp1d(c[0], c[1], bounds_error=False, fill_value=np.nan)(d_common)
                for c in rep_curves
            ])
            n_valid = np.sum(~np.isnan(W_stack), axis=0)
            W_mean  = np.nanmean(W_stack, axis=0)
            W_std   = np.nanstd(W_stack, axis=0, ddof=1)
            spread  = (W_std / np.sqrt(np.maximum(n_valid, 1))
                       if fill_type == 'sem' else W_std)

            label = compound.replace('_', ' ').title()
            ax.plot(d_common, W_mean, color=color, lw=line_width, label=label)
            ax.fill_between(d_common, W_mean - spread, W_mean + spread,
                            color=color, alpha=fill_alpha)

        if zeroline:
            ax.axhline(0, color='k', lw=0.5, ls=':', alpha=0.5)
        ax.set_xlabel(xlabel, fontsize=label_fontsize)
        ax.set_ylabel(ylabel, fontsize=label_fontsize)
        ax.tick_params(labelsize=tick_fontsize)
        if show_title:
            _t = title or 'Mean PMF \u00b1 SEM  (shallow reps excluded)'
            ax.set_title(_t, fontsize=title_fontsize)
        ax.legend(fontsize=legend_fontsize, ncol=legend_ncol,
                  loc=legend_loc, frameon=legend_frameon,
                  framealpha=legend_frame_alpha)
        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=grid_alpha)
        plt.tight_layout()
        if savefig:
            plt.savefig(savefig, dpi=dpi, bbox_inches='tight', transparent=True)
            print(f'\u2713 Saved: {savefig}')
        if show:
            plt.show()
        return fig, ax

    # ------------------------------------------------------------------ #
    # plot_pmf_reps_aligned — reference-aligned mean ± SEM overlay       #
    # ------------------------------------------------------------------ #

    def plot_pmf_reps_aligned(
        self,
        drug_pmf_reps,
        si_A,
        align_reference,
        colors               = None,
        surface_cutoff_A     = 2.5,
        plot_max_A           = 25.0,
        shallow_threshold    = -2.0,
        shift_tolerance      = 5.0,
        well_halfwidth       = 5,
        fill_type            = 'sem',
        fill_alpha           = 0.18,
        line_width           = 1.8,
        refline_color        = 'k',
        refline_lw           = 0.8,
        refline_ls           = '--',
        refline_alpha        = 0.5,
        figsize              = (11, 6),
        xlabel               = r'd $-$ d$_{\rm min}$  (Å)',
        ylabel               = 'W  (kJ/mol)',
        title                = None,
        show_title           = True,
        title_fontsize       = 11,
        label_fontsize       = 13,
        tick_fontsize        = 11,
        legend_fontsize      = 7,
        legend_ncol          = 2,
        legend_loc           = 'best',
        legend_frameon       = False,
        legend_frame_alpha   = 0.0,
        xlim                 = None,
        ylim                 = None,
        grid_alpha           = 0.25,
        savefig              = None,
        dpi                  = 300,
        show                 = True,
        verbose              = True,
    ):
        """
        Single overlaid figure: mean ± SEM from replicates, each compound
        aligned at its own PMF minimum relative to the reference compound.

        d_min is the local minimum of each compound's mean curve closest
        to the reference d_min within shift_tolerance Å.

        Parameters
        ----------
        drug_pmf_reps : dict
            Output of ``load_replicates()``.
        si_A : float
            Si surface z-position in Å.
        align_reference : str
            Compound whose d_min anchors the alignment.
        colors : dict or None
            {compound: color} mapping.  None → tab20 colormap.
        shallow_threshold : float
            Replicates with W_min above this are excluded.
        fill_type : str
            'sem' or 'std'.

        Returns
        -------
        fig, ax, dmin_map
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from scipy.interpolate import interp1d

        compounds = list(drug_pmf_reps.keys())
        if align_reference not in drug_pmf_reps:
            raise ValueError(
                f"align_reference '{align_reference}' not in drug_pmf_reps.")

        if colors is None:
            _cl = self._resolve_colors('tab20', len(compounds))
            colors = dict(zip(compounds, _cl))

        def _rep_curves(compound):
            curves = []
            for v in drug_pmf_reps[compound].values():
                z    = np.array(v['z_centers'])
                W    = np.array(v['pmf'])
                mask = z <= 0.0
                d_h  = z[mask] + si_A
                W_h  = W[mask]
                cut  = (d_h >= surface_cutoff_A) & (d_h <= plot_max_A)
                d_s, W_s = d_h[cut], W_h[cut]
                if len(d_s) < 3 or W_s.min() > shallow_threshold:
                    continue
                order = np.argsort(d_s)
                curves.append((d_s[order], W_s[order]))
            return curves

        def _mean_grid(curves, n_pts=400):
            d_lo = max(c[0].min() for c in curves)
            d_hi = min(c[0].max() for c in curves)
            if d_hi <= d_lo:
                return None, None, None
            d_g     = np.linspace(d_lo, d_hi, n_pts)
            W_stack = np.array([
                interp1d(c[0], c[1], bounds_error=False, fill_value=np.nan)(d_g)
                for c in curves
            ])
            n_valid = (~np.isnan(W_stack)).sum(axis=0)
            W_mean  = np.nanmean(W_stack, axis=0)
            W_std   = np.nanstd(W_stack, axis=0, ddof=1)
            spread  = (W_std / np.sqrt(np.maximum(n_valid, 1))
                       if fill_type == 'sem' else W_std)
            return d_g, W_mean, spread

        # reference d_min from mean curve
        ref_c = _rep_curves(align_reference)
        if not ref_c:
            raise ValueError(
                f"No valid replicates for reference '{align_reference}'.")
        d_ref, W_ref, _ = _mean_grid(ref_c)
        if d_ref is None:
            raise ValueError(
                f"Insufficient d-range for reference '{align_reference}'.")
        ref_mins  = self._find_local_minima(d_ref, W_ref, well_halfwidth)
        ref_d_min = (d_ref[ref_mins[0]] if ref_mins
                     else d_ref[int(np.nanargmin(W_ref))])

        if verbose:
            print(f"Reference: {align_reference}  d_min = {ref_d_min:.2f} \u00c5")
            print(f"{'─'*65}")

        dmin_map = {}
        for compound in compounds:
            curves = _rep_curves(compound)
            if not curves:
                if verbose:
                    print(f"  {compound:<28s}  SKIP (no valid reps)")
                continue
            d_g, W_g, _ = _mean_grid(curves)
            if d_g is None:
                if verbose:
                    print(f"  {compound:<28s}  SKIP (grid failed)")
                continue
            d_min, status = self._choose_dmin(
                d_g, W_g, ref_d_min, shift_tolerance, well_halfwidth)
            dmin_map[compound] = d_min
            if verbose:
                marker = '  \u2190 reference' if compound == align_reference else ''
                print(f"  {compound:<28s}  d_min={d_min:.2f} \u00c5"
                      f"  n_reps={len(curves)}  {status}{marker}")

        if verbose:
            print(f"{'─'*65}")

        fig, ax = plt.subplots(figsize=figsize)

        for compound in compounds:
            if compound not in dmin_map:
                continue
            curves = _rep_curves(compound)
            d_g, W_g, spread = _mean_grid(curves)
            if d_g is None:
                continue
            color = colors.get(compound, 'gray')
            label = compound.replace('_', ' ').title()
            ax.plot(d_g - dmin_map[compound], W_g,
                    color=color, lw=line_width, label=label)
            ax.fill_between(d_g - dmin_map[compound],
                            W_g - spread, W_g + spread,
                            color=color, alpha=fill_alpha)

        ax.axvline(0, color=refline_color, lw=refline_lw,
                   ls=refline_ls, alpha=refline_alpha, label='PMF minimum')
        ax.axhline(0, color='k', lw=0.5, ls=':', alpha=0.4)
        ax.set_xlabel(xlabel, fontsize=label_fontsize)
        ax.set_ylabel(ylabel, fontsize=label_fontsize)
        ax.tick_params(labelsize=tick_fontsize)
        if show_title:
            _t = title or (f'Mean PMF \u00b1 SEM aligned at minimum  '
                           f'(ref={align_reference}, tol={shift_tolerance} \u00c5)')
            ax.set_title(_t, fontsize=title_fontsize)
        ax.legend(fontsize=legend_fontsize, ncol=legend_ncol,
                  loc=legend_loc, frameon=legend_frameon,
                  framealpha=legend_frame_alpha)
        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=grid_alpha)
        plt.tight_layout()
        if savefig:
            plt.savefig(savefig, dpi=dpi, bbox_inches='tight', transparent=True)
            print(f'\u2713 Saved: {savefig}')
        if show:
            plt.show()
        return fig, ax, dmin_map

    # ------------------------------------------------------------------ #
    # plot_pmf_reference_aligned — align to a reference compound         #
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    # export_aligned_csv — align each compound at its own minimum        #
    # ------------------------------------------------------------------ #

    def export_aligned_csv(
        self,
        si_A,
        surface_cutoff_A = 2.8,
        out_aligned      = 'neutral_PMF_aligned.csv',
        out_dmin         = 'neutral_PMF_dmin.csv',
        verbose          = True,
    ):
        """
        Align each compound's PMF at its own minimum and export to CSV.

        Two files are written:
          - ``out_aligned``: paired (d_aligned_A, W_kJmol) columns per compound,
            padded to equal length with NaN.
          - ``out_dmin``:    d_min (Å) and n_points per compound.

        Parameters
        ----------
        si_A : float
            Si surface z-position in Å.
        surface_cutoff_A : float
            Exclude d below this value.
        out_aligned : str
            Output path for the aligned PMF CSV.
        out_dmin : str
            Output path for the d_min summary CSV.
        verbose : bool
            Print confirmation and d_min table.

        Returns
        -------
        df_aligned : pd.DataFrame
        df_dmin    : pd.DataFrame
        """
        import numpy as np
        import pandas as pd

        if self._collections is None:
            raise RuntimeError("Call load() first.")

        col_data  = {}
        dmin_info = {}

        for compound, data in self._collections.items():
            ir    = data['all_reps']['pmf']['DRUG']
            z     = np.array(ir['z_centers'])
            W     = np.array(ir['pmf'])
            mask  = z <= 0.0
            d_h   = z[mask] + si_A
            W_h   = W[mask]
            cut   = d_h >= surface_cutoff_A
            d_s, W_s = d_h[cut], W_h[cut]
            if len(d_s) < 3:
                continue
            order = np.argsort(d_s)
            d_s, W_s = d_s[order], W_s[order]
            d_min = d_s[int(np.nanargmin(W_s))]
            dmin_info[compound] = {'d_min_A': round(float(d_min), 4),
                                   'n_points': len(d_s)}
            col_data[f'{compound}_d_aligned_A'] = d_s - d_min
            col_data[f'{compound}_W_kJmol']     = W_s

        # pad columns to same length with NaN
        max_len = max(len(v) for v in col_data.values())
        for k in col_data:
            arr = col_data[k]
            if len(arr) < max_len:
                col_data[k] = np.concatenate(
                    [arr, np.full(max_len - len(arr), np.nan)])

        df_aligned = pd.DataFrame(col_data)
        df_dmin    = pd.DataFrame(dmin_info).T

        df_aligned.to_csv(out_aligned, index=False)
        df_dmin.to_csv(out_dmin)

        if verbose:
            print(f'Aligned PMF → {out_aligned}')
            print(f'd_min table → {out_dmin}')
            print(f"\nd_min per compound (Å):\n{df_dmin.to_string()}")

        return df_aligned, df_dmin

    # ------------------------------------------------------------------ #
    # export_pmf_xvg — export aligned PMF to GROMACS XVG format         #
    # ------------------------------------------------------------------ #

    def export_pmf_xvg(
        self,
        si_A,
        surface_cutoff_A = 2.8,
        output_dir       = '.',
        filename         = 'pmf_aligned.xvg',
        per_compound     = False,
        verbose          = True,
    ):
        """
        Export aligned PMF data to GROMACS XVG format.

        If ``per_compound=False`` (default): single file with (d, W) for each compound
        as alternating columns, with metadata header.
        If ``per_compound=True``: separate XVG file per compound.

        Parameters
        ----------
        si_A : float
            Si surface z-position in Å.
        surface_cutoff_A : float
            Exclude d below this value.
        output_dir : str
            Directory for output files.
        filename : str
            Output filename (used as prefix if per_compound=True).
        per_compound : bool
            If True, write one XVG file per compound; if False, write single combined file.
        verbose : bool
            Print confirmation messages.

        Returns
        -------
        xvg_paths : str or list
            Path(s) to written file(s).
        """
        import numpy as np
        import os

        if self._collections is None:
            raise RuntimeError("Call load() first.")

        os.makedirs(output_dir, exist_ok=True)

        # Compute aligned PMF for each compound
        compounds_data = {}
        for compound, data in self._collections.items():
            ir    = data['all_reps']['pmf']['DRUG']
            z     = np.array(ir['z_centers'])
            W     = np.array(ir['pmf'])
            mask  = z <= 0.0
            d_h   = z[mask] + si_A
            W_h   = W[mask]
            cut   = d_h >= surface_cutoff_A
            d_s, W_s = d_h[cut], W_h[cut]
            if len(d_s) < 3:
                continue
            order = np.argsort(d_s)
            d_s, W_s = d_s[order], W_s[order]
            d_min = d_s[int(np.nanargmin(W_s))]
            compounds_data[compound] = {
                'd': d_s - d_min,
                'W': W_s,
                'd_min': d_min,
            }

        if per_compound:
            # Write one XVG per compound
            paths = []
            for compound, data in compounds_data.items():
                base, ext = os.path.splitext(filename)
                xvg_path = os.path.join(output_dir, f'{base}_{compound}.xvg')
                
                with open(xvg_path, 'w') as f:
                    f.write(f'@ title "PMF: {compound}"\n')
                    f.write(f'@ xaxis label "d  (Å)"\n')
                    f.write(f'@ yaxis label "PMF  (kJ/mol)"\n')
                    f.write(f'@ TYPE xy\n')
                    f.write(f'& xaxis bar on\n')
                    f.write(f'& yaxis bar on\n')
                    for d_val, W_val in zip(data['d'], data['W']):
                        f.write(f'{d_val:.6f}  {W_val:.6f}\n')
                
                paths.append(xvg_path)
                if verbose:
                    print(f'XVG (per compound) → {xvg_path}')
            
            return paths

        else:
            # Write single file with all compounds: (d, W_cpd1, W_cpd2, ...)
            xvg_path = os.path.join(output_dir, filename)
            compounds_sorted = sorted(compounds_data.keys())
            max_len = max(len(compounds_data[c]['d']) for c in compounds_sorted)
            
            with open(xvg_path, 'w') as f:
                # Header
                f.write('@ title "Aligned PMF — all compounds"\n')
                f.write('@ xaxis label "d  (Å)"\n')
                f.write('@ yaxis label "PMF  (kJ/mol)"\n')
                f.write('@ TYPE xy\n')
                
                # Legend for each compound (s0=Compound1, s1=Compound2, ...)
                for i, cpd in enumerate(compounds_sorted):
                    f.write(f'@ s{i} legend "{cpd}"\n')
                
                # Data: one row per distance value
                # Format: d  W_cpd1  W_cpd2  W_cpd3  ...
                d_master = None
                for cpd in compounds_sorted:
                    if d_master is None:
                        d_master = compounds_data[cpd]['d']
                    
                for row_idx in range(max_len):
                    row_vals = []
                    
                    # Use first compound's d values as reference
                    d_ref = compounds_data[compounds_sorted[0]]['d']
                    if row_idx < len(d_ref):
                        row_vals.append(f'{d_ref[row_idx]:.6f}')
                    else:
                        continue  # Skip rows beyond first compound's length
                    
                    # Append W values from each compound
                    for cpd in compounds_sorted:
                        W_arr = compounds_data[cpd]['W']
                        if row_idx < len(W_arr):
                            row_vals.append(f'{W_arr[row_idx]:.6f}')
                        else:
                            row_vals.append('NaN')
                    
                    f.write('  '.join(row_vals) + '\n')
            
            if verbose:
                print(f'XVG (combined) → {xvg_path}')
            
            return xvg_path

    # ------------------------------------------------------------------ #
    # print_dmin_summary — tabulate dmin_map from reference alignment    #
    # ------------------------------------------------------------------ #

    def print_dmin_summary(
        self,
        dmin_map,
        align_reference = None,
        ref_d_min       = None,
    ):
        """
        Print a formatted summary of per-compound d_min values.

        Parameters
        ----------
        dmin_map : dict
            {compound: d_min_A} as returned by ``plot_pmf_reference_aligned``.
        align_reference : str or None
            Reference compound name (marked with ← in the output).
        ref_d_min : float or None
            Reference d_min value printed in the header.
        """
        if ref_d_min is not None and align_reference is not None:
            print(f"Reference: {align_reference}  d_min = {ref_d_min:.2f} Å")
        print(f"{'─'*65}")
        for compound in self._collections:
            if compound in dmin_map:
                marker = '  ← reference' if compound == align_reference else ''
                print(f"  {compound:<28s}  d_min={dmin_map[compound]:.2f} Å{marker}")
            else:
                print(f"  {compound:<28s}  SKIP")

    # ------------------------------------------------------------------ #
    # compute_dG_ads — raw PMF minimum per compound                      #
    # ------------------------------------------------------------------ #

    def compute_dG_ads(
        self,
        si_A,
        surface_cutoff_A = 2.5,
        verbose          = True,
    ):
        """
        Compute the raw PMF minimum (ΔG_ads) and the distance at which it
        occurs (d_min) for each loaded compound.

        Parameters
        ----------
        si_A : float
            Si surface z-position in Å.
        surface_cutoff_A : float
            Exclude d below this value.
        verbose : bool
            Print a formatted summary table.

        Returns
        -------
        df_dG_drugs : pd.DataFrame
            Columns: Compound, dG_ads_kJmol, d_min_A
        """
        import numpy as np
        import pandas as pd

        if self._collections is None:
            raise RuntimeError("Call load() first.")

        records = []
        for compound, data in self._collections.items():
            ir       = data['all_reps']['pmf']['DRUG']
            z_raw    = np.array(ir['z_centers'])
            pmf_vals = np.array(ir['pmf'])
            mask     = z_raw <= 0.0
            d_h      = z_raw[mask] + si_A
            pmf_h    = pmf_vals[mask]
            cut      = d_h >= surface_cutoff_A
            d_cut    = d_h[cut]
            pmf_cut  = pmf_h[cut]
            if len(pmf_cut) == 0:
                continue
            idx_min = int(np.nanargmin(pmf_cut))
            records.append({
                'Compound':     compound,
                'dG_ads_kJmol': round(float(pmf_cut[idx_min]), 2),
                'd_min_A':      round(float(d_cut[idx_min]),   2),
            })

        df = pd.DataFrame(records)
        if verbose:
            print(f"\n{'─'*55}")
            print(f"{'Compound':<28}  {'ΔG_ads':>8}  {'d_min':>7}")
            print(f"{'':28}  {'kJ/mol':>8}  {'Å':>7}")
            print(f"{'─'*55}")
            for _, row in df.sort_values('dG_ads_kJmol').iterrows():
                print(f"{row['Compound']:<28}  {row['dG_ads_kJmol']:>+8.2f}  "
                      f"{row['d_min_A']:>7.1f}")
            print(f"{'─'*55}")
            print(f"\nTotal: {len(df)} compounds")
        return df

    # ------------------------------------------------------------------ #
    # compute_kd_3methods — three Kd methods via ClayKd1D                #
    # ------------------------------------------------------------------ #

    def compute_kd_3methods(
        self,
        si_A,
        surface_cutoff_A = 2.5,
        T                = 298.15,
        S_m_m2g          = 750.0,
        A_site_nm2        = 1.0,
        c_std_A3          = 6.022e-4,
        verbose           = True,
    ):
        """
        Compute adsorption thermodynamics via three methods for every compound.

        Method 1 — Roux 2004 partition-function (Kd_pf)
        Method 2 — Henry-law surface partition (Kd_henry)
        Method 3 — W<0 basin integral (dG_KA, per dGfromPMF.m)

        Uses ``ClayKd1D`` internally so integration logic is not duplicated.

        Parameters
        ----------
        si_A : float
            Si surface z-position in Å.
        surface_cutoff_A : float
            Exclude d below this value (Å).
        T : float
            Temperature in K.
        S_m_m2g : float
            Clay specific surface area for Method 2 (m²/g).
        A_site_nm2 : float
            Adsorption site area for Method 3 (nm²).
        c_std_A3 : float
            Standard concentration (Å⁻³).
        verbose : bool
            Print summary table.

        Returns
        -------
        df_thermo : pd.DataFrame
            Columns: Compound, dG_ads_kJmol, d_min_A, Kd_M, Kd_uM, log_Kd,
            dG_pf_kJmol, I_bound_A, H_henry_A, Kd_henry_cm3g, KA_A,
            dG_KA_kJmol, d_saddle_A, well_fwhm_A
        """
        import numpy as np
        import pandas as pd

        if self._collections is None:
            raise RuntimeError("Call load() first.")

        records = []
        for compound, data in self._collections.items():
            ir       = data['all_reps']['pmf']['DRUG']
            z_raw    = np.array(ir['z_centers'])
            pmf_vals = np.array(ir['pmf'])
            mask     = z_raw <= 0.0
            d_A      = z_raw[mask] + si_A
            pmf      = pmf_vals[mask]

            kd1 = ClayKd1D(d_A, pmf, T=T, surf_cut_A=surface_cutoff_A,
                            S_m_m2g=S_m_m2g, A_site_nm2=A_site_nm2,
                            c_std_A3=c_std_A3)
            try:
                res = kd1.compute(verbose=False)
            except Exception as exc:
                print(f"  \u26a0 {compound}: skipped ({exc})")
                continue

            records.append({
                'Compound':      compound,
                'dG_ads_kJmol':  res['dG_ads_kJmol'],
                'd_min_A':       res['d_min_A'],
                'Kd_M':          res['Kd_pf_M'],
                'dG_pf_kJmol':   res['dG_pf_kJmol'],
                'I_bound_A':     res['I_bound_A'],
                'H_henry_A':     res['H_henry_A'],
                'Kd_henry_cm3g': res['Kd_henry_cm3g'],
                'KA_A':          res['KA_A'],
                'dG_KA_kJmol':   res['dG_KA_kJmol'],
                'd_saddle_A':    res['d_saddle_A'],
                'well_fwhm_A':   res['well_fwhm_A'],
            })

        df = pd.DataFrame(records)
        df['Kd_uM']  = df['Kd_M'] * 1e6
        df['log_Kd'] = np.log10(df['Kd_M'].clip(lower=1e-30))

        if verbose:
            def _fv(v):
                try:
                    return float(v) if pd.notna(v) else float('nan')
                except Exception:
                    return float('nan')
            print(f"\n{'':->100}")
            print(f"{'Compound':<28}  {'dG_ads':>8}  {'dG_pf(M1)':>10}  "
                  f"{'Kd_uM(M1)':>11}  {'H_A(M2)':>8}  {'KdH(M2)':>9}  {'dG_KA(M3)':>10}")
            print(f"{'':28}  {'kJ/mol':>8}  {'kJ/mol':>10}  "
                  f"{'uM':>11}  {'A':>8}  {'cm3/g':>9}  {'kJ/mol':>10}")
            print(f"{'':->100}")
            for _, row in df.sort_values('dG_ads_kJmol').iterrows():
                print(f"{row['Compound']:<28}  {row['dG_ads_kJmol']:>+8.2f}  "
                      f"{_fv(row['dG_pf_kJmol']):>+10.2f}  {_fv(row['Kd_uM']):>11.1f}  "
                      f"{_fv(row['H_henry_A']):>8.3f}  {_fv(row['Kd_henry_cm3g']):>9.1f}  "
                      f"{_fv(row['dG_KA_kJmol']):>+10.2f}")
            print(f"{'':->100}")
            print(f"M1 Kd(uM):   {df['Kd_uM'].min():.1f} -- {df['Kd_uM'].max():.1f}")
            print(f"M2 Kd_henry: {df['Kd_henry_cm3g'].min():.1f} -- "
                  f"{df['Kd_henry_cm3g'].max():.1f} cm3/g")
            print(f"M3 dG_KA:    {df['dG_KA_kJmol'].min():.2f} -- "
                  f"{df['dG_KA_kJmol'].max():.2f} kJ/mol")
        return df

    # ------------------------------------------------------------------ #
    # compute_dmin_reps — d_min per replicate, mean ± SD                 #
    # ------------------------------------------------------------------ #

    def compute_dmin_reps(
        self,
        drug_pmf_reps,
        si_A,
        align_reference,
        surface_cutoff_A  = 2.5,
        plot_max_A        = 25.0,
        shallow_threshold = -2.0,
        shift_tolerance   = 5.0,
        well_halfwidth    = 5,
        verbose           = True,
    ):
        """
        Compute d_min per replicate for each compound, reported as mean ± SD.

        The mean curve of ``align_reference`` provides the anchor d_min for
        ``_choose_dmin``.

        Returns
        -------
        pd.DataFrame  — Compound, n_reps, d_min_mean, d_min_sd
        """
        import numpy as np
        import pandas as pd
        from scipy.interpolate import interp1d

        def _curves(compound):
            out = []
            for v in drug_pmf_reps[compound].values():
                z = np.array(v['z_centers']); W = np.array(v['pmf'])
                mask = z <= 0.0
                d_h, W_h = z[mask] + si_A, W[mask]
                cut = (d_h >= surface_cutoff_A) & (d_h <= plot_max_A)
                d_s, W_s = d_h[cut], W_h[cut]
                if len(d_s) < 3 or W_s.min() > shallow_threshold:
                    continue
                order = np.argsort(d_s)
                out.append((d_s[order], W_s[order]))
            return out

        # reference d_min from intersection-grid mean of align_reference reps
        ref_c = _curves(align_reference)
        if not ref_c:
            raise ValueError(f"No valid replicates for reference '{align_reference}'.")
        d_lo = max(c[0].min() for c in ref_c)
        d_hi = min(c[0].max() for c in ref_c)
        if d_hi <= d_lo:
            raise ValueError(f"Insufficient d-range for reference '{align_reference}'.")
        d_g   = np.linspace(d_lo, d_hi, 400)
        W_g   = np.nanmean(np.array([
            interp1d(c[0], c[1], bounds_error=False, fill_value=np.nan)(d_g)
            for c in ref_c]), axis=0)
        ref_mins  = self._find_local_minima(d_g, W_g, well_halfwidth)
        ref_d_min = d_g[ref_mins[0]] if ref_mins else d_g[int(np.nanargmin(W_g))]

        sep = '\u2500' * 65
        if verbose:
            print(f"Reference: {align_reference}  d_min = {ref_d_min:.2f} \u00c5")
            print(sep)
            _h_pm = '\u00b1 SD'
            print(f"  {'Compound':<28s}  {'d_min mean':>10}  {_h_pm:>7}  {'n_reps':>6}")
            print(sep)

        records = []
        for compound in drug_pmf_reps:
            curves = _curves(compound)
            if not curves:
                if verbose:
                    print(f"  {compound:<28s}  SKIP (no valid reps)")
                continue
            rep_dmins = []
            for d_s, W_s in curves:
                d_m, _ = self._choose_dmin(d_s, W_s, ref_d_min, shift_tolerance, well_halfwidth)
                rep_dmins.append(d_m)
            mean_d = float(np.mean(rep_dmins))
            sd_d   = float(np.std(rep_dmins, ddof=1)) if len(rep_dmins) > 1 else 0.0
            marker = '  \u2190 reference' if compound == align_reference else ''
            if verbose:
                print(f"  {compound:<28s}  {mean_d:>10.2f} \u00c5  {sd_d:>5.2f} \u00c5  "
                      f"{len(rep_dmins):>6}{marker}")
            records.append({
                'Compound':   compound,
                'n_reps':     len(rep_dmins),
                'd_min_mean': round(mean_d, 2),
                'd_min_sd':   round(sd_d,   2),
            })

        if verbose:
            print(sep)
        return pd.DataFrame(records)

    # ------------------------------------------------------------------ #
    # compute_dG_ads_reps — raw PMF minimum per rep, mean ± SD / SEM    #
    # ------------------------------------------------------------------ #

    def compute_dG_ads_reps(
        self,
        drug_pmf_reps,
        si_A,
        surface_cutoff_A  = 2.5,
        shallow_threshold = -2.0,
        verbose           = True,
    ):
        """
        Compute the raw PMF minimum (ΔG_ads) and d_min from each replicate,
        then return mean ± SD / SEM across replicates.

        Replicates with W_min > shallow_threshold are excluded.

        Returns
        -------
        df_dG_drugs : pd.DataFrame
            Compound, n_reps, dG_ads_mean, dG_ads_sd, dG_ads_sem,
            d_min_mean, d_min_sd
        """
        import numpy as np
        import pandas as pd

        records = []
        for compound, reps in drug_pmf_reps.items():
            rep_dG   = []
            rep_dmin = []
            for v in reps.values():
                z_raw = np.array(v['z_centers']); pmf_vals = np.array(v['pmf'])
                mask = z_raw <= 0.0
                d_h = z_raw[mask] + si_A; pmf_h = pmf_vals[mask]
                cut = d_h >= surface_cutoff_A
                d_cut, pmf_cut = d_h[cut], pmf_h[cut]
                if len(pmf_cut) < 3:
                    continue
                dG_rep = float(np.nanmin(pmf_cut))
                if dG_rep > shallow_threshold:
                    continue
                rep_dG.append(dG_rep)
                rep_dmin.append(float(d_cut[int(np.nanargmin(pmf_cut))]))
            if not rep_dG:
                continue
            n      = len(rep_dG)
            dG_arr = np.array(rep_dG)
            dm_arr = np.array(rep_dmin)
            records.append({
                'Compound':    compound,
                'n_reps':      n,
                'dG_ads_mean': round(float(np.mean(dG_arr)), 2),
                'dG_ads_sd':   round(float(np.std(dG_arr, ddof=1) if n > 1 else 0.0), 2),
                'dG_ads_sem':  round(float(np.std(dG_arr, ddof=1) / np.sqrt(n) if n > 1 else 0.0), 2),
                'd_min_mean':  round(float(np.mean(dm_arr)), 2),
                'd_min_sd':    round(float(np.std(dm_arr, ddof=1) if n > 1 else 0.0), 2),
            })

        df = pd.DataFrame(records)
        if verbose and len(df):
            _pm_sd  = '\u00b1 SD'
            _pm_sem = '\u00b1 SEM'
            print('\n' + '\u2500'*80)
            print(f"{'Compound':<28}  {'dG_ads':>8}  {_pm_sd:>6}  {_pm_sem:>6}  "
                  f"{'d_min':>7}  {_pm_sd:>6}  {'n':>3}")
            print(f"{'':28}  {'kJ/mol':>8}  {'kJ/mol':>6}  {'kJ/mol':>6}  "
                  f"{'A':>7}  {'A':>6}")
            print('\u2500'*80)
            for _, row in df.sort_values('dG_ads_mean').iterrows():
                print(f"{row['Compound']:<28}  {row['dG_ads_mean']:>+8.2f}  "
                      f"{row['dG_ads_sd']:>6.2f}  {row['dG_ads_sem']:>6.2f}  "
                      f"{row['d_min_mean']:>7.1f}  {row['d_min_sd']:>6.2f}  "
                      f"{int(row['n_reps']):>3d}")
            print('\u2500'*80)
            print(f"\nTotal: {len(df)} compounds  "
                  f"(shallow replicates with W_min > {shallow_threshold} kJ/mol excluded)")
        return df

    # ------------------------------------------------------------------ #
    # compute_kd_reps — Kd via 3 methods per replicate, mean ± SD       #
    # ------------------------------------------------------------------ #

    def compute_kd_reps(
        self,
        drug_pmf_reps,
        si_A,
        surface_cutoff_A  = 2.5,
        shallow_threshold = -2.0,
        T                 = 298.15,
        S_m_m2g           = 750.0,
        A_site_nm2        = 1.0,
        c_std_A3          = 6.022e-4,
        df_dG_drugs       = None,
        verbose           = True,
    ):
        """
        Compute Kd via three methods (Roux PF / Henry-law / W<0 basin) from
        each individual replicate, then report mean ± SD across replicates.

        Uses ``ClayKd1D`` internally for each replicate.

        Parameters
        ----------
        df_dG_drugs : pd.DataFrame or None
            Output of ``compute_dG_ads_reps()``.  When supplied the result is
            merged into ``df_thermo_drugs``; otherwise only ``df_Kd_drugs``
            is returned and ``df_thermo_drugs`` is None.

        Returns
        -------
        df_Kd_drugs : pd.DataFrame
        df_thermo_drugs : pd.DataFrame or None
        """
        import numpy as np
        import pandas as pd

        _agg_keys = ['dG_pf_kJmol', 'Kd_pf_M', 'I_bound_A', 'H_henry_A',
                     'Kd_henry_cm3g', 'dG_KA_kJmol', 'd_saddle_A', 'well_fwhm_A']

        kd_recs = []
        for compound, reps in drug_pmf_reps.items():
            rep_metrics = []
            for v in reps.values():
                z_raw = np.array(v['z_centers']); pmf_vals = np.array(v['pmf'])
                mask = z_raw <= 0.0
                d_A  = z_raw[mask] + si_A; pmf = pmf_vals[mask]
                cut  = d_A >= surface_cutoff_A
                if cut.sum() < 3 or float(np.nanmin(pmf[cut])) > shallow_threshold:
                    continue
                kd1 = ClayKd1D(d_A, pmf, T=T, surf_cut_A=surface_cutoff_A,
                                S_m_m2g=S_m_m2g, A_site_nm2=A_site_nm2, c_std_A3=c_std_A3)
                try:
                    rep_metrics.append(kd1.compute(verbose=False))
                except Exception as exc:
                    print(f"  \u26a0 {compound}: replicate skipped ({exc})")
                    continue
            if not rep_metrics:
                continue

            rec = {'Compound': compound, 'n_reps_kd': len(rep_metrics)}
            for k in _agg_keys:
                vals = np.array([m[k] for m in rep_metrics
                                 if np.isfinite(m.get(k, np.nan))])
                rec[k]         = round(float(np.mean(vals)), 4) if len(vals) else np.nan
                rec[f'{k}_sd'] = round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4) if len(vals) else np.nan

            # rename Kd_pf_M → Kd_M for downstream compatibility
            rec['Kd_M']    = rec.pop('Kd_pf_M')
            rec['Kd_M_sd'] = rec.pop('Kd_pf_M_sd')
            kd_recs.append(rec)

        df_Kd = pd.DataFrame(kd_recs)
        if len(df_Kd):
            df_Kd['Kd_uM']    = df_Kd['Kd_M']    * 1e6
            df_Kd['Kd_uM_sd'] = df_Kd['Kd_M_sd'] * 1e6
            df_Kd['log_Kd']   = np.log10(df_Kd['Kd_M'].clip(lower=1e-30))

        # merge with dG_ads stats if supplied
        df_thermo = None
        if df_dG_drugs is not None and len(df_Kd):
            _merge = ['Compound', 'n_reps_kd', 'Kd_M', 'Kd_M_sd',
                      'dG_pf_kJmol', 'dG_pf_kJmol_sd',
                      'H_henry_A', 'H_henry_A_sd',
                      'Kd_henry_cm3g', 'Kd_henry_cm3g_sd',
                      'dG_KA_kJmol', 'dG_KA_kJmol_sd',
                      'd_saddle_A', 'well_fwhm_A',
                      'Kd_uM', 'Kd_uM_sd', 'log_Kd']
            available = [c for c in _merge if c in df_Kd.columns]
            df_thermo = df_dG_drugs.merge(df_Kd[available], on='Compound', how='left')

        if verbose and len(df_Kd):
            def _fv(v):
                try:    return float(v) if pd.notna(v) else float('nan')
                except: return float('nan')
            def _fmt_pm(mean, sd):
                if not np.isfinite(_fv(mean)): return '      \u2014'
                if not np.isfinite(_fv(sd)) or _fv(sd) == 0: return f'{mean:>+8.2f}'
                return f'{mean:>+8.2f}\u00b1{sd:.2f}'

            print(f"\n{'':->{110}}")
            print(f"{'Compound':<28}  {'dG_pf(M1)':>14}  {'Kd_uM(M1)':>14}  "
                  f"{'KdH(M2)':>12}  {'dG_KA(M3)':>14}  {'n':>3}")
            _h_dg = 'kJ/mol(\u00b1SD)'
            _h_km = '\u00b5M(\u00b1SD)'
            _h_kh = 'cm\u00b3/g(\u00b1SD)'
            print(f"{'':28}  {_h_dg:>14}  {_h_km:>14}  "
                  f"{_h_kh:>12}  {_h_dg:>14}")
            print(f"{'':->{110}}")
            for _, row in df_Kd.sort_values('dG_pf_kJmol').iterrows():
                dg_pf = _fmt_pm(row['dG_pf_kJmol'], row.get('dG_pf_kJmol_sd'))
                kd_um = (f"{row['Kd_uM']:>8.1f}\u00b1{row['Kd_uM_sd']:.1f}"
                         if pd.notna(row.get('Kd_uM')) else '      \u2014')
                kdh   = (f"{row['Kd_henry_cm3g']:>6.1f}\u00b1{row['Kd_henry_cm3g_sd']:.1f}"
                         if pd.notna(row.get('Kd_henry_cm3g')) else '    \u2014')
                dgka  = _fmt_pm(row['dG_KA_kJmol'], row.get('dG_KA_kJmol_sd'))
                n     = int(row['n_reps_kd']) if pd.notna(row.get('n_reps_kd')) else 0
                print(f"{row['Compound']:<28}  {dg_pf:>14}  {kd_um:>14}  "
                      f"{kdh:>12}  {dgka:>14}  {n:>3d}")
            print(f"{'':->{110}}")

        return df_Kd, df_thermo

    # ------------------------------------------------------------------ #
    # display_thermo_html — styled HTML table for Jupyter                 #
    # ------------------------------------------------------------------ #

    def display_thermo_html(
        self,
        df_thermo,
        show_dmin = False,
    ):
        """
        Render a styled HTML summary table of thermodynamic results.

        Parameters
        ----------
        df_thermo : pd.DataFrame
            Output of ``compute_kd_3methods()``.
        show_dmin : bool
            If True, include a d_min column.
        """
        import pandas as pd
        from IPython.display import display, HTML

        th = ("font-family:Calibri,Arial,sans-serif; font-size:11pt; font-weight:bold; "
              "background:#2e4057; color:white; padding:6px 12px; "
              "border:1px solid #999; text-align:center;")
        td_base = ("font-family:Calibri,Arial,sans-serif; font-size:11pt; "
                   "padding:5px 10px; border:1px solid #bbb;")
        td_r    = td_base + " text-align:right;"

        col_order = ['Compound']
        if show_dmin:
            col_order.append('d_min_A')
        col_order += ['dG_KA_kJmol', 'Kd_henry_cm3g']

        df_t = df_thermo[col_order].copy().sort_values('dG_KA_kJmol')

        header_labels = {
            'Compound':      'Compound',
            'd_min_A':       'd<sub>min</sub> (Å)',
            'dG_KA_kJmol':   'ΔG° (kJ mol⁻¹)',
            'Kd_henry_cm3g': 'K<sub>d</sub> (cm³ g⁻¹)',
        }
        headers = ''.join(
            f'<th style="{th}">{header_labels[c]}</th>' for c in col_order)
        html = (f'<table style="border-collapse:collapse; width:auto;">'
                f'<thead><tr>{headers}</tr></thead><tbody>\n')

        for _, r in df_t.iterrows():
            label = r['Compound'].replace('_', ' ').title()
            dg  = f"{r['dG_KA_kJmol']:+.2f}"  if pd.notna(r['dG_KA_kJmol'])  else "—"
            kd  = f"{r['Kd_henry_cm3g']:.2f}" if pd.notna(r['Kd_henry_cm3g']) else "—"
            row_cells = f'<td style="{td_base}">{label}</td>'
            if show_dmin:
                dmin = f"{r['d_min_A']:.2f}" if pd.notna(r['d_min_A']) else "—"
                row_cells += f'<td style="{td_r}">{dmin}</td>'
            row_cells += f'<td style="{td_r}">{dg}</td><td style="{td_r}">{kd}</td>'
            html += f'<tr>{row_cells}</tr>\n'

        dmin_note = ('d<sub>min</sub>: distance of PMF minimum from Si surface'
                     ' &nbsp;|&nbsp;\n' if show_dmin else '')
        html += (f'</tbody></table>\n'
                 f'<p style="font-family:Calibri; font-size:9pt; color:#555;">\n'
                 f'{dmin_note}'
                 f'ΔG°: Method 3 (connected basin, A<sub>site</sub> = 1.0 nm²) &nbsp;|&nbsp;\n'
                 f'K<sub>d</sub>: Method 2 (Henry-law, S<sub>m</sub> = 750 m² g⁻¹) &nbsp;|&nbsp;\n'
                 f'sorted by ΔG° (most favourable first)\n</p>')
        display(HTML(html))

    # ------------------------------------------------------------------ #
    # compute_kd_reps_sensitivity — loop over A_site values (MATLAB-style)
    # ------------------------------------------------------------------ #

    def compute_kd_reps_sensitivity(
        self,
        drug_pmf_reps,
        si_A,
        a_site_values     = (0.25, 0.466, 0.5, 1.0, 2.0, 4.0),
        surface_cutoff_A  = 2.5,
        shallow_threshold = -2.0,
        T                 = 298.15,
        S_m_m2g           = 750.0,
        c_std_A3          = 6.022e-4,
        df_dG_drugs       = None,
        verbose           = True,
    ):
        """
        Run ``compute_kd_reps`` for each value in *a_site_values* (nm²),
        mirroring the MATLAB ``dGfromPMF.m`` sensitivity loop.

        Only ``dG_KA_kJmol`` (Method 3) depends on A_site; Methods 1 and 2
        are computed once (using the first a_site value) and shared.

        Parameters
        ----------
        a_site_values : sequence of float
            A_site areas in nm² to iterate over.
            Default matches the MATLAB script: 0.25, 0.5, 1.0, 2.0, 4.0
            plus the physically motivated MMT value 0.466.

        Returns
        -------
        sensitivity_dict : dict
            {a_site_nm2: (df_Kd_drugs, df_thermo_drugs)} for every value.
        df_sensitivity : pd.DataFrame
            Wide table with Compound + dG_KA columns for every a_site value.
            Columns: Compound, dG_KA_kJmol_a{x}, dG_KA_kJmol_sd_a{x}, ...
        """
        import pandas as pd

        a_site_values = list(a_site_values)
        sensitivity_dict = {}

        for a_site in a_site_values:
            df_Kd, df_thermo = self.compute_kd_reps(
                drug_pmf_reps     = drug_pmf_reps,
                si_A              = si_A,
                surface_cutoff_A  = surface_cutoff_A,
                shallow_threshold = shallow_threshold,
                T                 = T,
                S_m_m2g           = S_m_m2g,
                A_site_nm2        = a_site,
                c_std_A3          = c_std_A3,
                df_dG_drugs       = df_dG_drugs,
                verbose           = False,
            )
            sensitivity_dict[a_site] = (df_Kd, df_thermo)

        # build wide summary: start from the df_thermo of the first a_site
        first_thermo = sensitivity_dict[a_site_values[0]][1]
        if first_thermo is not None:
            base_cols = [c for c in first_thermo.columns
                         if 'dG_KA' not in c]
            df_wide = first_thermo[base_cols].copy()
        else:
            df_wide = sensitivity_dict[a_site_values[0]][0][['Compound']].copy()

        for a_site in a_site_values:
            df_Kd, _ = sensitivity_dict[a_site]
            tag = str(a_site).replace('.', 'p')
            sub = df_Kd[['Compound', 'dG_KA_kJmol', 'dG_KA_kJmol_sd']].copy()
            sub = sub.rename(columns={
                'dG_KA_kJmol':    f'dG_KA_kJmol_a{tag}',
                'dG_KA_kJmol_sd': f'dG_KA_kJmol_sd_a{tag}',
            })
            df_wide = df_wide.merge(sub, on='Compound', how='left')

        if verbose:
            import numpy as np
            print(f"\n{'─'*90}")
            print(f"{'':>28}  " +
                  "  ".join(f"a={v:.3f} nm²" for v in a_site_values))
            print(f"{'Compound':<28}  " +
                  "  ".join(f"{'ΔG°_KA (kJ/mol)':>14}" for _ in a_site_values))
            print(f"{'─'*90}")
            for _, row in df_wide.sort_values(
                    f"dG_KA_kJmol_a{str(a_site_values[0]).replace('.','p')}").iterrows():
                vals = []
                for a in a_site_values:
                    tag = str(a).replace('.', 'p')
                    v  = row.get(f'dG_KA_kJmol_a{tag}')
                    sd = row.get(f'dG_KA_kJmol_sd_a{tag}')
                    if pd.isna(v):
                        vals.append(f"{'—':>14}")
                    elif pd.notna(sd) and float(sd) > 0:
                        vals.append(f"{v:>+8.2f}±{sd:.2f}")
                    else:
                        vals.append(f"{v:>+14.2f}")
                print(f"{row['Compound']:<28}  " + "  ".join(vals))
            print(f"{'─'*90}")

        return sensitivity_dict, df_wide

    # ------------------------------------------------------------------ #
    # display_thermo_reps_html — HTML table with mean ± SD from reps     #
    # ------------------------------------------------------------------ #

    def display_thermo_reps_html(
        self,
        df_thermo_drugs,
        show_dmin        = False,
        a_site_sensitivity = None,
    ):
        """
        Render a styled HTML summary table from ``compute_kd_reps()`` output,
        showing values as **mean ± SD** across replicates.

        Parameters
        ----------
        df_thermo_drugs : pd.DataFrame
            Output of ``compute_kd_reps()`` (merged with ``df_dG_drugs``).
        show_dmin : bool
            If True, include a d_min (Å) mean ± SD column.
        """
        import pandas as pd
        from IPython.display import display, HTML

        th = ("font-family:Calibri,Arial,sans-serif; font-size:11pt; font-weight:bold; "
              "background:#2e4057; color:white; padding:6px 12px; "
              "border:1px solid #999; text-align:center;")
        td_b = ("font-family:Calibri,Arial,sans-serif; font-size:11pt; "
                "padding:5px 10px; border:1px solid #bbb;")
        td_r = td_b + " text-align:right;"

        def _pm(mean_col, sd_col, row, fmt):
            v = row.get(mean_col)
            if pd.isna(v):
                return "\u2014"
            s = row.get(sd_col)
            val_str = f"{v:{fmt}}"
            if pd.notna(s) and float(s) > 0:
                val_str += f" \u00b1 {s:.2f}"
            return val_str

        # ── merge sensitivity wide table if provided ──────────────────
        if a_site_sensitivity is not None:
            _, df_sens = a_site_sensitivity   # (sensitivity_dict, df_wide)
            a_tags = [c.replace('dG_KA_kJmol_a', '') for c in df_sens.columns
                      if c.startswith('dG_KA_kJmol_a') and '_sd_' not in c]
            a_vals = [float(t.replace('p', '.')) for t in a_tags]
            df_t = df_thermo_drugs.merge(
                df_sens[['Compound'] + [c for c in df_sens.columns
                                         if 'dG_KA_kJmol_a' in c]],
                on='Compound', how='left')
        else:
            df_t = df_thermo_drugs.copy()
            a_tags, a_vals = [], []

        df_t = df_t.sort_values('dG_KA_kJmol').copy()

        # ── header ───────────────────────────────────────────────────
        extra_th  = f'<th style="{th}">d<sub>min</sub> (\u00c5)</th>' if show_dmin else ''
        sens_ths  = ''.join(f'<th style="{th}">\u0394G\u00b0 a={v:.3f} nm\u00b2</th>'
                            for v in a_vals)
        html = (
            '<table style="border-collapse:collapse; width:auto;">'
            '<thead><tr>'
            f'<th style="{th}">Compound</th>'
            f'{extra_th}'
            f'<th style="{th}">\u0394G\u00b0 (kJ mol\u207b\u00b9)</th>'
            f'{sens_ths}'
            f'<th style="{th}">K<sub>d</sub> (cm\u00b3 g\u207b\u00b9)</th>'
            '</tr></thead><tbody>\n'
        )

        for _, r in df_t.iterrows():
            label     = r['Compound'].replace('_', ' ').title()
            dg        = _pm('dG_KA_kJmol', 'dG_KA_kJmol_sd', r, '+.2f')
            kd        = _pm('Kd_henry_cm3g', 'Kd_henry_cm3g_sd', r, '.2f')
            dmin_cell = ''
            if show_dmin:
                dmin = _pm('d_min_mean', 'd_min_sd', r, '.2f')
                dmin_cell = f'<td style="{td_r}">{dmin}</td>'
            sens_cells = ''
            for tag in a_tags:
                sens_cells += f'<td style="{td_r}">{_pm(f"dG_KA_kJmol_a{tag}", f"dG_KA_kJmol_sd_a{tag}", r, "+.2f")}</td>'
            html += (f'<tr>'
                     f'<td style="{td_b}">{label}</td>'
                     f'{dmin_cell}'
                     f'<td style="{td_r}">{dg}</td>'
                     f'{sens_cells}'
                     f'<td style="{td_r}">{kd}</td>'
                     f'</tr>\n')

        dmin_note = ('d<sub>min</sub>: distance of PMF minimum from Si surface &nbsp;|&nbsp;\n'
                     if show_dmin else '')
        html += (
            '</tbody></table>\n'
            '<p style="font-family:Calibri; font-size:9pt; color:#555;">\n'
            f'{dmin_note}'
            '\u0394G\u00b0: Method 3 (W&lt;0 basin) &nbsp;|&nbsp;\n'
            'K<sub>d</sub>: Method 2 (Henry-law, S<sub>m</sub> = 750 m\u00b2 g\u207b\u00b9) &nbsp;|&nbsp;\n'
            'values shown as mean \u00b1 SD across replicates &nbsp;|&nbsp;\n'
            'sorted by \u0394G\u00b0 (most favourable first)\n</p>'
        )
        display(HTML(html))

    # ------------------------------------------------------------------ #
    # export_thermo_table — CSV + Word export of thermodynamics results  #
    # ------------------------------------------------------------------ #

    def export_thermo_table(
        self,
        df_thermo,
        charge_type      = 'neutral',
        output_dir       = None,
        export_csv       = True,
        export_word      = True,
        csv_filename     = None,
        word_filename    = None,
        export_cols      = None,
        verbose          = True,
    ):
        """
        Export a thermodynamics DataFrame to CSV and/or a formatted Word table.

        Parameters
        ----------
        df_thermo : pd.DataFrame
            Output of ``compute_kd_3methods()``.
        charge_type : str
            'neutral', 'positive', or 'negative' — used in the filename
            and document heading.
        output_dir : str or None
            Directory for output files.  None → current working directory.
        export_csv : bool
        export_word : bool
        csv_filename : str or None
            Override the default filename ``thermo_drugs_{charge_type}.csv``.
        word_filename : str or None
            Override the default filename ``thermo_drugs_{charge_type}.docx``.
        export_cols : list of (df_col, label, unit) or None
            Columns to include.  None uses a sensible default set.
        verbose : bool
            Print the output file paths.

        Returns
        -------
        csv_path : str or None
        word_path : str or None
        """
        import os
        import pandas as pd

        if output_dir is None:
            output_dir = os.getcwd()
        os.makedirs(output_dir, exist_ok=True)

        csv_path  = os.path.join(output_dir, csv_filename  or f'thermo_drugs_{charge_type}.csv')
        word_path = os.path.join(output_dir, word_filename or f'thermo_drugs_{charge_type}.docx')

        if export_cols is None:
            export_cols = [
                ('Compound',       'Compound',     ''),
                ('dG_ads_kJmol',   'ΔG_ads',       'kJ/mol'),
                ('dG_pf_kJmol',    'ΔG (M1)',      'kJ/mol'),
                ('Kd_uM',          'Kd (M1)',       'μM'),
                ('Kd_henry_cm3g',  'Kd (M2)',       'cm³/g'),
                ('dG_KA_kJmol',    'ΔG_KA (M3)',   'kJ/mol'),
                ('d_saddle_A',     'd_saddle',      'Å'),
                ('well_fwhm_A',    'FWHM',          'Å'),
            ]

        # ── CSV ──────────────────────────────────────────────────────
        if export_csv:
            df_thermo.to_csv(csv_path, index=False, float_format='%.4f')
            if verbose:
                print(f'CSV  → {csv_path}')

        # ── Word ─────────────────────────────────────────────────────
        if export_word:
            try:
                from docx import Document
                from docx.shared import Pt
                from docx.enum.text import WD_ALIGN_PARAGRAPH

                doc = Document()
                doc.add_heading(
                    f'Drug Thermodynamics — {charge_type.capitalize()} Compounds',
                    level=1)

                tbl = doc.add_table(
                    rows=1 + len(df_thermo), cols=len(export_cols))
                tbl.style = 'Table Grid'

                for j, (col, label, unit) in enumerate(export_cols):
                    p = tbl.rows[0].cells[j].paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = p.add_run(f'{label}\n({unit})' if unit else label)
                    run.bold = True
                    run.font.size = Pt(9)

                _sign_cols = {'dG_ads_kJmol', 'dG_pf_kJmol', 'dG_KA_kJmol'}
                for i, (_, row) in enumerate(df_thermo.iterrows(), start=1):
                    for j, (col, label, unit) in enumerate(export_cols):
                        val = row.get(col)
                        if col == 'Compound':
                            txt = str(val)
                        elif pd.isna(val):
                            txt = '—'
                        elif col in _sign_cols:
                            txt = f'{float(val):+.2f}'
                        elif col == 'Kd_uM':
                            txt = f'{float(val):.1f}'
                        else:
                            txt = f'{float(val):.2f}'
                        c = tbl.cell(i, j)
                        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                        c.paragraphs[0].add_run(txt).font.size = Pt(9)

                doc.save(word_path)
                if verbose:
                    print(f'Word → {word_path}')

            except ImportError:
                print('[export_thermo_table] python-docx not installed; Word export skipped.')
                word_path = None

        return (csv_path if export_csv else None,
                word_path if export_word else None)

    # ------------------------------------------------------------------ #
    # export_thermo_reps_table — CSV + Word with mean ± SD from reps     #
    # ------------------------------------------------------------------ #

    def export_thermo_reps_table(
        self,
        df_thermo_drugs,
        charge_type        = 'neutral',
        output_dir         = None,
        export_csv         = True,
        export_word        = True,
        csv_filename       = None,
        word_filename      = None,
        export_cols        = None,
        sort_col           = 'dG_ads_mean',
        a_site_sensitivity = None,
        match_html_display = False,
        show_dmin          = False,
        verbose            = True,
    ):
        """
        Export ``df_thermo_drugs`` (from ``compute_kd_reps()``) to CSV and/or
        a formatted Word table.  Values are written as **mean ± SD**.

        Parameters
        ----------
        export_cols : list of (mean_col, sd_col, label, unit, fmt) or None
            Each tuple specifies the mean column, optional SD column, header
            label, unit string, and Python format spec (e.g. ``'+.2f'``).
            None → sensible default set matching the notebook export cell.
        sort_col : str
            Column to sort by before writing.  Default ``'dG_ads_mean'``.

        Returns
        -------
        csv_path : str or None
        word_path : str or None
        """
        import os
        import pandas as pd

        if output_dir is None:
            output_dir = os.getcwd()
        os.makedirs(output_dir, exist_ok=True)

        csv_path  = os.path.join(output_dir, csv_filename  or f'thermo_drugs_{charge_type}.csv')
        word_path = os.path.join(output_dir, word_filename or f'thermo_drugs_{charge_type}.docx')

        # merge sensitivity columns when provided
        df_export = df_thermo_drugs.copy()
        sens_cols = []  # extra (mean_col, sd_col, label, unit, fmt) entries for Word
        if a_site_sensitivity is not None:
            _, df_wide = a_site_sensitivity
            a_tags = [c.replace('dG_KA_kJmol_a', '') for c in df_wide.columns
                      if c.startswith('dG_KA_kJmol_a') and '_sd_' not in c]
            merge_cols = ['Compound'] + [c for c in df_wide.columns if 'dG_KA_kJmol_a' in c]
            df_export = df_export.merge(df_wide[merge_cols], on='Compound', how='left')
            for tag in a_tags:
                a_val = float(tag.replace('p', '.'))
                mc = f'dG_KA_kJmol_a{tag}'
                sc = f'dG_KA_kJmol_sd_a{tag}'
                sens_cols.append((mc, sc, f'\u0394G\u00b0 a={a_val:.3f}', 'kJ/mol', '+.2f'))

        if export_cols is None:
            if match_html_display:
                # exact column order as display_thermo_reps_html
                export_cols = [('Compound', None, 'Compound', '', None)]
                if show_dmin:
                    export_cols.append(
                        ('d_min_mean', 'd_min_sd', 'd\u2095\u1d35\u2099 (\u00c5)', '\u00c5', '.2f'))
                export_cols.append(
                    ('dG_KA_kJmol', 'dG_KA_kJmol_sd', '\u0394G\u00b0 (kJ mol\u207b\u00b9)', 'kJ/mol', '+.2f'))
                export_cols += sens_cols   # one column per a_site value
                export_cols.append(
                    ('Kd_henry_cm3g', 'Kd_henry_cm3g_sd', 'K\u1d48 (cm\u00b3 g\u207b\u00b9)', 'cm\u00b3/g', '.2f'))
            else:
                export_cols = [
                    ('Compound',       None,                'Compound',         '',           None),
                    ('dG_ads_mean',    'dG_ads_sd',         '\u0394G_ads',      'kJ/mol',     '+.2f'),
                    ('dG_pf_kJmol',    'dG_pf_kJmol_sd',   '\u0394G (M1)',     'kJ/mol',     '+.2f'),
                    ('Kd_uM',          'Kd_uM_sd',          'Kd (M1)',          '\u03bcM',    '.1f'),
                    ('H_henry_A',      'H_henry_A_sd',      'H_A (M2)',         '\u00c5',     '.3f'),
                    ('Kd_henry_cm3g',  'Kd_henry_cm3g_sd',  'Kd (M2)',          'cm\u00b3/g','.1f'),
                    ('dG_KA_kJmol',    'dG_KA_kJmol_sd',   '\u0394G\u00b0_KA', 'kJ/mol',    '+.2f'),
                ] + sens_cols

        if export_csv:
            df_export.to_csv(csv_path, index=False, float_format='%.4f')
            if verbose:
                print(f'\u2713 CSV  \u2192 {csv_path}')

        if export_word:
            try:
                from docx import Document
                from docx.shared import Pt
                from docx.enum.text import WD_ALIGN_PARAGRAPH

                doc = Document()
                doc.add_heading(
                    f'Drug Thermodynamics \u2014 {charge_type.capitalize()} Compounds',
                    level=1)

                df_s = (df_export.sort_values(sort_col)
                        if sort_col in df_export.columns
                        else df_export)

                tbl = doc.add_table(rows=1 + len(df_s), cols=len(export_cols))
                tbl.style = 'Table Grid'

                for j, (col, col_sd, label, unit, fmt) in enumerate(export_cols):
                    p = tbl.rows[0].cells[j].paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = p.add_run(f'{label}\n({unit})' if unit else label)
                    run.bold = True; run.font.size = Pt(9)

                for i, (_, row) in enumerate(df_s.iterrows(), start=1):
                    for j, (col, col_sd, label, unit, fmt) in enumerate(export_cols):
                        val = row.get(col)
                        sd  = row.get(col_sd) if col_sd else None
                        if col == 'Compound':
                            txt = str(val)
                        elif pd.isna(val):
                            txt = '\u2014'
                        elif col_sd and pd.notna(sd) and float(sd) > 0:
                            txt = f'{val:{fmt}} \u00b1 {sd:.2f}'
                        else:
                            txt = f'{val:{fmt}}'
                        c = tbl.cell(i, j)
                        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                        c.paragraphs[0].add_run(txt).font.size = Pt(9)

                doc.save(word_path)
                if verbose:
                    print(f'\u2713 Word \u2192 {word_path}')

            except ImportError:
                print('[export_thermo_reps_table] python-docx not installed; Word export skipped.')
                word_path = None

        return (csv_path if export_csv else None,
                word_path if export_word else None)

    def _resolve_colors(self, cmap, n):
        """Return a list of n colors from a matplotlib cmap or seaborn palette name."""
        import matplotlib.pyplot as plt
        import numpy as np
        try:
            return list(plt.get_cmap(cmap)(np.linspace(0, 1, n)))
        except (ValueError, KeyError):
            try:
                import seaborn as sns
                return sns.color_palette(cmap, n)
            except ImportError:
                return list(plt.get_cmap('tab20')(np.linspace(0, 1, n)))

    @staticmethod
    def _find_local_minima(d_s, W_s, halfwidth):
        mins = []
        for i in range(halfwidth, len(W_s) - halfwidth):
            if (W_s[i] == W_s[i - halfwidth: i + halfwidth + 1].min()
                    and W_s[i] < W_s[i - halfwidth]
                    and W_s[i] < W_s[i + halfwidth]):
                mins.append(i)
        mins.sort(key=lambda i: W_s[i])
        return mins

    @staticmethod
    def _choose_dmin(d_s, W_s, ref_d_min, tolerance, halfwidth):
        mins = DrugPMFLoader._find_local_minima(d_s, W_s, halfwidth)
        if not mins:
            return ref_d_min, 'fallback (no well detected)'
        best_idx   = min(mins, key=lambda i: abs(d_s[i] - ref_d_min))
        best_d     = d_s[best_idx]
        shift_diff = abs(best_d - ref_d_min)
        if shift_diff <= tolerance:
            return best_d, f'ok  (\u0394={shift_diff:.1f} \u00c5)'
        return ref_d_min, f'\u26a0 forced\u2192ref_d_min  (best local min was \u0394={shift_diff:.1f} \u00c5)'

    def plot_pmf_reference_aligned(
        self,
        si_A,
        align_reference,
        # ── data range ────────────────────────────────────────────────────
        surface_cutoff_A    = 2.5,
        plot_max_A          = 25.0,
        w_max_plot          = 5.0,
        # ── alignment ─────────────────────────────────────────────────────
        shift_tolerance     = 5.0,
        well_halfwidth      = 5,
        # ── figure layout ─────────────────────────────────────────────────
        figsize             = (11, 6),
        # ── line style ────────────────────────────────────────────────────
        cmap                = 'tab20',
        line_width          = 1.8,
        line_alpha          = 0.9,
        refline_color       = 'k',
        refline_width       = 0.8,
        refline_style       = '--',
        refline_alpha       = 0.5,
        zeroline_color      = 'k',
        zeroline_width      = 0.5,
        zeroline_style      = ':',
        zeroline_alpha      = 0.4,
        # ── axes labels ───────────────────────────────────────────────────
        xlabel              = r'd $-$ d$_{\rm min}$  (Å)',
        ylabel              = 'W  (kJ/mol)',
        label_fontsize      = 13,
        label_fontweight    = 'normal',
        # ── title ─────────────────────────────────────────────────────────
        title               = None,
        show_title          = True,
        title_fontsize      = 12,
        title_fontweight    = 'normal',
        # ── ticks ─────────────────────────────────────────────────────────
        tick_fontsize       = 10,
        # ── legend ────────────────────────────────────────────────────────
        show_legend         = True,
        legend_loc          = 'best',
        legend_ncol         = 2,
        legend_fontsize     = 8,
        legend_fontweight   = 'normal',
        legend_frameon      = False,
        legend_frame_alpha  = 0.0,
        legend_bbox_to_anchor = None,
        # ── axes limits ───────────────────────────────────────────────────
        xlim                = None,
        ylim                = None,
        # ── grid ──────────────────────────────────────────────────────────
        show_grid           = True,
        grid_alpha          = 0.25,
        # ── output ────────────────────────────────────────────────────────
        savefig             = None,
        dpi                 = 300,
        show                = True,
        verbose             = True,
    ):
        """
        Plot PMF profiles aligned to a reference compound's minimum.

        Each compound's d_min is found as the local minimum closest to the
        reference d_min within ``shift_tolerance`` Å.  If no local minimum
        is within tolerance, the reference d_min is used instead.

        Parameters
        ----------
        si_A : float
            Si surface z-position in Å.
        align_reference : str
            Compound name to use as the alignment reference.
        surface_cutoff_A : float
        plot_max_A : float
        w_max_plot : float
            Only include PMF points with W ≤ this value.
        shift_tolerance : float
            Maximum allowed shift between a compound's d_min and the
            reference d_min before forcing to reference position.
        well_halfwidth : int
            Half-width (in index units) for local-minimum detection.
        verbose : bool
            Print per-compound alignment status.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        if self._collections is None:
            raise RuntimeError("Call load() first.")
        if align_reference not in self._collections:
            raise ValueError(f"align_reference '{align_reference}' not in loaded compounds.")

        # reference minimum
        d_ref, W_ref = self._get_d_W(
            align_reference, si_A, surface_cutoff_A, plot_max_A, w_max_plot)
        if d_ref is None:
            raise ValueError(f"No valid PMF data for reference compound '{align_reference}'.")
        ref_mins  = self._find_local_minima(d_ref, W_ref, well_halfwidth)
        ref_d_min = d_ref[ref_mins[0]] if ref_mins else d_ref[int(np.nanargmin(W_ref))]

        if verbose:
            print(f"Reference: {align_reference}  d_min = {ref_d_min:.2f} \u00c5")
            print(f"{'─'*65}")

        # collect per-compound d_min
        dmin_map = {}
        for compound in self._collections:
            d_s, W_s = self._get_d_W(compound, si_A, surface_cutoff_A, plot_max_A, w_max_plot)
            if d_s is None:
                if verbose:
                    print(f"  {compound:<28s}  SKIP (no data)")
                continue
            d_min, status = self._choose_dmin(d_s, W_s, ref_d_min, shift_tolerance, well_halfwidth)
            dmin_map[compound] = d_min
            if verbose:
                marker = '  \u2190 reference' if compound == align_reference else ''
                print(f"  {compound:<28s}  d_min={d_min:.2f} \u00c5  {status}{marker}")

        if verbose:
            print(f"{'─'*65}")

        compounds = list(self._collections.keys())
        colors    = self._resolve_colors(cmap, len(compounds))

        fig, ax = plt.subplots(figsize=figsize)

        for compound, color in zip(compounds, colors):
            if compound not in dmin_map:
                continue
            d_s, W_s = self._get_d_W(compound, si_A, surface_cutoff_A, plot_max_A, w_max_plot)
            if d_s is None:
                continue
            ax.plot(d_s - dmin_map[compound], W_s, color=color,
                    lw=line_width, alpha=line_alpha,
                    label=compound.replace('_', ' ').title())

        ax.axvline(0, color=refline_color, lw=refline_width,
                   ls=refline_style, alpha=refline_alpha, label='PMF minimum')
        ax.axhline(0, color=zeroline_color, lw=zeroline_width,
                   ls=zeroline_style, alpha=zeroline_alpha)
        ax.set_xlabel(xlabel, fontsize=label_fontsize, fontweight=label_fontweight)
        ax.set_ylabel(ylabel, fontsize=label_fontsize, fontweight=label_fontweight)
        ax.tick_params(labelsize=tick_fontsize)
        if show_title:
            _title = title or (f'PMF aligned at minimum  '
                               f'(ref={align_reference}, tol={shift_tolerance} \u00c5)')
            ax.set_title(_title, fontsize=title_fontsize, fontweight=title_fontweight)
        if show_legend:
            # tuple legend_loc → use as bbox_to_anchor; string/int → pass as loc
            if isinstance(legend_loc, tuple):
                leg_kw = dict(fontsize=legend_fontsize, ncol=legend_ncol,
                              loc='lower left', bbox_to_anchor=legend_loc,
                              frameon=legend_frameon, framealpha=legend_frame_alpha)
            else:
                leg_kw = dict(fontsize=legend_fontsize, ncol=legend_ncol, loc=legend_loc,
                              frameon=legend_frameon, framealpha=legend_frame_alpha)
                if legend_bbox_to_anchor is not None:
                    leg_kw['bbox_to_anchor'] = legend_bbox_to_anchor
            leg = ax.legend(**leg_kw)
            for t in leg.get_texts():
                t.set_fontweight(legend_fontweight)
        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)
        if show_grid:
            ax.grid(True, alpha=grid_alpha)
        plt.tight_layout()
        if savefig:
            plt.savefig(savefig, dpi=dpi, bbox_inches='tight', transparent=True)
            print(f'\u2713 Saved: {savefig}')
        if show:
            plt.show()
        return fig, ax, dmin_map

    # ------------------------------------------------------------------ #
    # plot_pmf_saddle_debug — grid of PMF panels with saddle visualised  #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _find_saddle(d_s, w_s):
        min_idx = int(np.nanargmin(w_s))
        for k in range(min_idx, len(w_s) - 1):
            if w_s[k] <= 0.0 and w_s[k + 1] >= 0.0:
                dw   = w_s[k + 1] - w_s[k]
                frac = -w_s[k] / dw if abs(dw) > 1e-14 else 0.0
                return float(d_s[k] + frac * (d_s[k + 1] - d_s[k])), min_idx
        return float(d_s[-1]), min_idx

    @staticmethod
    def _export_figure(fig, savefig, export_formats, dpi=150, **kwargs):
        """Save figure in multiple formats (png, svg, pdf, etc.)."""
        import os
        if not savefig or not export_formats:
            return []
        
        base, _ = os.path.splitext(savefig)
        paths = []
        for fmt in export_formats:
            fmt = fmt.lower().strip('.')
            out_path = f'{base}.{fmt}'
            fig.savefig(out_path, format=fmt, dpi=dpi, **kwargs)
            paths.append(out_path)
            print(f'{fmt.upper()} → {out_path}')
        return paths

    def plot_pmf_saddle_debug(
        self,
        si_A,
        # ── data ──────────────────────────────────────────────────────
        surface_cutoff_A    = 2.5,
        df_Kd               = None,
        kd_compound_col     = 'Compound',
        kd_M_col            = 'Kd_M',
        kd_dg_col           = 'dG_pf_kJmol',
        # ── layout ────────────────────────────────────────────────────
        n_cols              = 4,
        panel_w             = 4.5,
        panel_h             = 3.5,
        # ── line / fill style ─────────────────────────────────────────
        line_color          = 'k',
        line_width          = 1.2,
        fill_color_bound    = 'steelblue',
        fill_alpha_bound    = 0.25,
        fill_color_unbound  = 'green',
        fill_alpha_unbound  = 0.10,
        saddle_color        = 'darkorange',
        saddle_lw           = 1.2,
        saddle_ls           = '--',
        min_marker          = 'ro',
        min_markersize      = 5,
        zeroline_color      = 'k',
        zeroline_lw         = 0.5,
        zeroline_ls         = ':',
        # ── per-panel text ─────────────────────────────────────────────
        panel_title_fontsize  = 8,
        panel_title_fontweight = 'normal',
        panel_label_fontsize  = 7,
        panel_label_fontweight = 'normal',
        panel_tick_fontsize   = 6,
        panel_tick_fontweight = 'normal',
        annotation_fontsize   = 6,
        show_annotation     = True,
        annotation_bg_alpha = 0.0,
        xlabel              = 'd  (Å)',
        ylabel              = 'W  (kJ/mol)',
        # ── suptitle ──────────────────────────────────────────────────
        suptitle            = 'PMF saddle selection debug',
        show_suptitle       = True,
        suptitle_fontsize   = 13,
        # ── output ────────────────────────────────────────────────────
        savefig             = None,
        export_formats      = ['png'],
        dpi                 = 150,
        show                = True,
        # ── individual panel export ────────────────────────────────────
        individual_figsize       = (5, 4),
        show_individual_figures  = False,
        save_individual_figures  = False,
        save_combined_figure     = True,
        individual_savefig_dir   = None,
        individual_savefig_prefix = 'pmf_saddle',
    ):
        """
        Plot a grid of PMF panels, one per compound, showing:
          - black PMF curve
          - steelblue fill over the bound region (d ≤ d_saddle)
          - green fill over the unbound region
          - red dot at the PMF minimum
          - orange dashed line at d_saddle
          - annotation with Kd / dG_pf if ``df_Kd`` is provided

        Parameters
        ----------
        si_A : float
            Si surface z-position in Å.
        surface_cutoff_A : float
            Exclude d below this value.
        df_Kd : pd.DataFrame or None
            DataFrame with Kd results for annotation.  Pass None to skip.
        kd_compound_col : str
            Column in df_Kd that matches compound names.
        kd_M_col : str
            Column in df_Kd with Kd in mol/L.
        kd_dg_col : str
            Column in df_Kd with ΔG°_pf in kJ/mol.
        n_cols : int
            Number of subplot columns.
        savefig : str or None
            Path to save figure.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        if self._collections is None:
            raise RuntimeError("Call load() first.")

        compounds = list(self._collections.keys())
        n_rows    = int(np.ceil(len(compounds) / n_cols))

        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(panel_w * n_cols, panel_h * n_rows),
            sharex=False, sharey=False,
        )
        # always 2-D
        axes = np.array(axes).reshape(n_rows, n_cols)

        for idx, compound in enumerate(compounds):
            ax = axes[idx // n_cols, idx % n_cols]
            ax.set_title(compound.replace('_', ' ').title(),
                         fontsize=panel_title_fontsize, fontweight=panel_title_fontweight)

            ir       = self._collections[compound]['all_reps']['pmf']['DRUG']
            z_raw    = np.array(ir['z_centers'])
            pmf_vals = np.array(ir['pmf'])

            mask = z_raw <= 0.0
            z_h, pmf_h = z_raw[mask], pmf_vals[mask]

            if len(z_h) == 0:
                ax.text(0.5, 0.5, 'no data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=7, color='grey')
                continue

            d_h = z_h + si_A
            cut = d_h >= surface_cutoff_A
            d_s, w_s = d_h[cut], pmf_h[cut]

            if len(d_s) < 3:
                ax.text(0.5, 0.5, 'too few pts', ha='center', va='center',
                        transform=ax.transAxes, fontsize=7, color='grey')
                continue

            order = np.argsort(d_s)
            d_s, w_s = d_s[order], w_s[order]

            d_saddle, min_idx = self._find_saddle(d_s, w_s)
            bnd = d_s <= d_saddle

            # annotation
            ann = ''
            if df_Kd is not None:
                row = df_Kd[df_Kd[kd_compound_col] == compound]
                if len(row):
                    r = row.iloc[0]
                    try:
                        kd_uM = float(r[kd_M_col]) * 1e6
                        dg_pf = float(r[kd_dg_col])
                        ann   = f"dG_pf={dg_pf:+.1f}\nKd={kd_uM:.2f} µM"
                    except Exception:
                        ann = 'Kd lookup failed'
                else:
                    ann = 'not in df_Kd'

            ax.plot(d_s, w_s, color=line_color, lw=line_width)
            ax.fill_between(d_s, w_s, 0, where=bnd,
                            alpha=fill_alpha_bound,   color=fill_color_bound)
            ax.fill_between(d_s, w_s, 0, where=~bnd,
                            alpha=fill_alpha_unbound, color=fill_color_unbound)
            ax.plot(d_s[min_idx], w_s[min_idx], min_marker,
                    ms=min_markersize, zorder=5)
            ax.axvline(d_saddle, color=saddle_color, lw=saddle_lw, ls=saddle_ls)
            ax.axhline(0, color=zeroline_color, lw=zeroline_lw, ls=zeroline_ls)
            if ann and show_annotation:
                ax.annotate(ann, xy=(0.97, 0.97), xycoords='axes fraction',
                            ha='right', va='top', fontsize=annotation_fontsize,
                            bbox=dict(fc='white', ec='none', alpha=annotation_bg_alpha))
            ax.set_xlabel(xlabel, fontsize=panel_label_fontsize, fontweight=panel_label_fontweight)
            ax.set_ylabel(ylabel, fontsize=panel_label_fontsize, fontweight=panel_label_fontweight)
            ax.tick_params(labelsize=panel_tick_fontsize)
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_fontweight(panel_tick_fontweight)

            # ── save individual figure if requested ───────────────────
            if save_individual_figures or show_individual_figures:
                import os
                fig_i, ax_i = plt.subplots(figsize=individual_figsize)
                ax_i.set_title(compound.replace('_', ' ').title(),
                               fontsize=panel_title_fontsize,
                               fontweight=panel_title_fontweight)
                ax_i.plot(d_s, w_s, color=line_color, lw=line_width)
                ax_i.fill_between(d_s, w_s, 0, where=bnd,
                                  alpha=fill_alpha_bound, color=fill_color_bound)
                ax_i.fill_between(d_s, w_s, 0, where=~bnd,
                                  alpha=fill_alpha_unbound, color=fill_color_unbound)
                ax_i.plot(d_s[min_idx], w_s[min_idx], min_marker,
                          ms=min_markersize, zorder=5)
                ax_i.axvline(d_saddle, color=saddle_color, lw=saddle_lw, ls=saddle_ls)
                ax_i.axhline(0, color=zeroline_color, lw=zeroline_lw, ls=zeroline_ls)
                if ann and show_annotation:
                    ax_i.annotate(ann, xy=(0.97, 0.97), xycoords='axes fraction',
                                  ha='right', va='top', fontsize=annotation_fontsize,
                                  bbox=dict(fc='white', ec='none', alpha=annotation_bg_alpha))
                ax_i.set_xlabel(xlabel, fontsize=panel_label_fontsize, fontweight=panel_label_fontweight)
                ax_i.set_ylabel(ylabel, fontsize=panel_label_fontsize, fontweight=panel_label_fontweight)
                ax_i.tick_params(labelsize=panel_tick_fontsize)
                for lbl in ax_i.get_xticklabels() + ax_i.get_yticklabels():
                    lbl.set_fontweight(panel_tick_fontweight)
                fig_i.tight_layout()
                if save_individual_figures:
                    _dir = individual_savefig_dir or (
                        os.path.dirname(savefig) if savefig else '.')
                    _fname = os.path.join(
                        _dir,
                        f'{individual_savefig_prefix}_{compound}.png')
                    self._export_figure(fig_i, _fname, export_formats, dpi=dpi,
                                      bbox_inches='tight', transparent=True)
                if show_individual_figures:
                    plt.show()
                else:
                    plt.close(fig_i)

        for idx in range(len(compounds), n_rows * n_cols):
            axes[idx // n_cols, idx % n_cols].set_visible(False)

        if show_suptitle and suptitle:
            fig.suptitle(suptitle, fontsize=suptitle_fontsize, y=1.01)
        fig.tight_layout()
        if save_combined_figure and savefig:
            self._export_figure(fig, savefig, export_formats, dpi=dpi, 
                              bbox_inches='tight', transparent=True)
        if show:
            plt.show()
        return fig, axes

    # ------------------------------------------------------------------ #
    # plot_pmf_reps_saddle_debug — saddle debug grid from replicates     #
    # ------------------------------------------------------------------ #

    def plot_pmf_reps_saddle_debug(
        self,
        drug_pmf_reps,
        si_A,
        # ── data ──────────────────────────────────────────────────────
        surface_cutoff_A     = 2.5,
        shallow_threshold    = -2.0,
        # ── Kd annotation ─────────────────────────────────────────────
        df_Kd                = None,
        kd_compound_col      = 'Compound',
        kd_M_col             = 'Kd_M',
        kd_M_sd_col          = 'Kd_M_sd',
        kd_dg_col            = 'dG_pf_kJmol',
        kd_dg_sd_col         = 'dG_pf_kJmol_sd',
        kd_n_col             = 'n_reps_kd',
        # ── layout ────────────────────────────────────────────────────
        n_cols               = 4,
        panel_w              = 4.5,
        panel_h              = 3.5,
        # ── line / fill style ─────────────────────────────────────────
        line_color           = 'k',
        line_width           = 1.2,
        sem_color            = 'gray',
        sem_alpha            = 0.25,
        fill_color_bound     = 'steelblue',
        fill_alpha_bound     = 0.25,
        fill_color_unbound   = 'green',
        fill_alpha_unbound   = 0.10,
        saddle_color         = 'darkorange',
        saddle_lw            = 1.2,
        saddle_ls            = '--',
        min_marker           = 'ro',
        min_markersize       = 5,
        zeroline_color       = 'k',
        zeroline_lw          = 0.5,
        zeroline_ls          = ':',
        # ── per-panel text ─────────────────────────────────────────────
        panel_title_fontsize  = 8,
        panel_title_fontweight = 'normal',
        panel_label_fontsize  = 7,
        panel_label_fontweight = 'normal',
        panel_tick_fontsize   = 6,
        panel_tick_fontweight = 'normal',
        annotation_fontsize   = 6,
        show_annotation       = True,
        annotation_xy         = (0.97, 0.03),
        annotation_va         = 'bottom',
        annotation_bg_alpha   = 0.0,
        xlabel                = 'd  (Å)',
        ylabel                = 'W  (kJ/mol)',
        # ── suptitle ──────────────────────────────────────────────────
        suptitle              = 'PMF saddle selection debug (mean \u00b1 SEM)',
        show_suptitle         = True,
        suptitle_fontsize     = 13,
        # ── individual panel export ────────────────────────────────────
        save_individual_figures   = False,
        show_individual_figures   = False,
        individual_figsize        = (5, 4),
        individual_savefig_dir    = None,
        individual_savefig_prefix = 'pmf_saddle_reps',
        # ── output ────────────────────────────────────────────────────
        savefig               = None,
        dpi                   = 150,
        show                  = True,
    ):
        """
        Grid of PMF saddle-selection debug panels built from replicate data.

        Each panel shows the mean ± SEM curve computed from valid replicates,
        with bound/unbound fill regions, the saddle vline, PMF minimum marker,
        and optional annotation from ``df_Kd`` (supports ±SD columns).

        Parameters
        ----------
        drug_pmf_reps : dict
            Output of ``load_replicates()``.
        si_A : float
            Si surface z-position in Å.
        shallow_threshold : float
            Replicates with W_min above this are excluded.
        df_Kd : pd.DataFrame or None
            Annotation DataFrame.  Expected columns: ``kd_compound_col``,
            ``kd_M_col``, ``kd_dg_col``.  SD columns (``kd_M_sd_col``,
            ``kd_dg_sd_col``) and ``kd_n_col`` are used when present.
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from scipy.interpolate import interp1d

        compounds = list(drug_pmf_reps.keys())
        n_rows    = int(np.ceil(len(compounds) / n_cols))

        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(panel_w * n_cols, panel_h * n_rows),
            sharex=False, sharey=False,
        )
        axes = np.array(axes).reshape(n_rows, n_cols)

        if show_suptitle and suptitle:
            fig.suptitle(suptitle, fontsize=suptitle_fontsize, y=1.01)

        for idx, compound in enumerate(compounds):
            ax = axes[idx // n_cols, idx % n_cols]
            ax.set_title(compound.replace('_', ' ').title(),
                         fontsize=panel_title_fontsize,
                         fontweight=panel_title_fontweight)
            ax.axhline(0, color=zeroline_color, lw=zeroline_lw, ls=zeroline_ls)

            # ── build rep curves ──────────────────────────────────────
            rep_curves = []
            for v in drug_pmf_reps[compound].values():
                z    = np.array(v['z_centers'])
                W    = np.array(v['pmf'])
                mask = z <= 0.0
                d_h  = z[mask] + si_A
                W_h  = W[mask]
                cut  = d_h >= surface_cutoff_A
                d_s_, W_s_ = d_h[cut], W_h[cut]
                if len(d_s_) < 3 or W_s_.min() > shallow_threshold:
                    continue
                order = np.argsort(d_s_)
                rep_curves.append((d_s_[order], W_s_[order]))

            if not rep_curves:
                ax.text(0.5, 0.5, 'no valid reps', ha='center', va='center',
                        transform=ax.transAxes, fontsize=7, color='grey')
                ax.set_xlabel(xlabel, fontsize=panel_label_fontsize,
                              fontweight=panel_label_fontweight)
                ax.set_ylabel(ylabel, fontsize=panel_label_fontsize,
                              fontweight=panel_label_fontweight)
                continue

            # intersection grid
            d_lo = max(c[0].min() for c in rep_curves)
            d_hi = min(c[0].max() for c in rep_curves)
            if d_hi <= d_lo:
                ax.text(0.5, 0.5, 'grid overlap fail', ha='center', va='center',
                        transform=ax.transAxes, fontsize=7, color='grey')
                continue

            d_grid  = np.linspace(d_lo, d_hi, 400)
            W_stack = np.array([
                interp1d(c[0], c[1], bounds_error=False, fill_value=np.nan)(d_grid)
                for c in rep_curves
            ])
            n_valid = (~np.isnan(W_stack)).sum(axis=0)
            d_s     = d_grid
            w_s     = np.nanmean(W_stack, axis=0)
            w_sem   = (np.nanstd(W_stack, axis=0, ddof=1)
                       / np.sqrt(np.maximum(n_valid, 1)))

            d_saddle, min_idx = self._find_saddle(d_s, w_s)
            bnd = d_s <= d_saddle

            # ── annotation ────────────────────────────────────────────
            ann = ''
            if show_annotation:
                _w_min = float(w_s[int(np.nanargmin(w_s))])
                _d_min = float(d_s[int(np.nanargmin(w_s))])
                ann = (f'$PMF_{{\\rm min}}$={_w_min:+.1f} kJ/mol\n'
                       f'$d_{{\\rm min}}$={_d_min:.1f} \u00c5\n'
                       f'n={len(rep_curves)}')
                if df_Kd is not None:
                    row_kd = df_Kd[df_Kd[kd_compound_col] == compound]
                    if len(row_kd):
                        r = row_kd.iloc[0]
                        try:
                            kd_uM = float(r[kd_M_col]) * 1e6
                            dg    = float(r[kd_dg_col])
                            kd_sd_str = ''
                            dg_sd_str = ''
                            if kd_M_sd_col in r.index and not np.isnan(r[kd_M_sd_col]):
                                kd_sd_str = f'\u00b1{float(r[kd_M_sd_col])*1e6:.1f}'
                            if kd_dg_sd_col in r.index and not np.isnan(r[kd_dg_sd_col]):
                                dg_sd_str = f'\u00b1{float(r[kd_dg_sd_col]):.1f}'
                            ann += (f'\ndG_pf={dg:+.1f}{dg_sd_str}\n'
                                    f'Kd={kd_uM:.1f}{kd_sd_str} \u00b5M')
                        except Exception:
                            ann += '\nKd lookup failed'

            # ── plot ──────────────────────────────────────────────────
            ax.fill_between(d_s, w_s, 0, where=bnd,
                            color=fill_color_bound, alpha=fill_alpha_bound)
            ax.fill_between(d_s, w_s, 0, where=~bnd,
                            color=fill_color_unbound, alpha=fill_alpha_unbound)
            ax.fill_between(d_s, w_s - w_sem, w_s + w_sem,
                            color=sem_color, alpha=sem_alpha, zorder=2)
            ax.plot(d_s, w_s, color=line_color, lw=line_width, zorder=3)
            ax.plot(d_s[min_idx], w_s[min_idx], min_marker,
                    ms=min_markersize, zorder=5)
            ax.axvline(d_saddle, color=saddle_color, lw=saddle_lw, ls=saddle_ls)

            if ann and show_annotation:
                ax.annotate(ann, xy=annotation_xy, xycoords='axes fraction',
                            ha='right', va=annotation_va, fontsize=annotation_fontsize,
                            bbox=dict(fc='white', ec='none', alpha=annotation_bg_alpha))

            ax.set_xlabel(xlabel, fontsize=panel_label_fontsize,
                          fontweight=panel_label_fontweight)
            ax.set_ylabel(ylabel, fontsize=panel_label_fontsize,
                          fontweight=panel_label_fontweight)
            ax.tick_params(labelsize=panel_tick_fontsize)
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_fontweight(panel_tick_fontweight)

            # ── individual figure per compound ────────────────────────
            if save_individual_figures or show_individual_figures:
                import os
                fig_i, ax_i = plt.subplots(figsize=individual_figsize)
                ax_i.set_title(compound.replace('_', ' ').title(),
                               fontsize=panel_title_fontsize,
                               fontweight=panel_title_fontweight)
                ax_i.axhline(0, color=zeroline_color, lw=zeroline_lw, ls=zeroline_ls)
                ax_i.fill_between(d_s, w_s, 0, where=bnd,
                                  color=fill_color_bound, alpha=fill_alpha_bound)
                ax_i.fill_between(d_s, w_s, 0, where=~bnd,
                                  color=fill_color_unbound, alpha=fill_alpha_unbound)
                ax_i.fill_between(d_s, w_s - w_sem, w_s + w_sem,
                                  color=sem_color, alpha=sem_alpha, zorder=2)
                ax_i.plot(d_s, w_s, color=line_color, lw=line_width, zorder=3)
                ax_i.plot(d_s[min_idx], w_s[min_idx], min_marker,
                          ms=min_markersize, zorder=5)
                ax_i.axvline(d_saddle, color=saddle_color, lw=saddle_lw, ls=saddle_ls)
                if ann and show_annotation:
                    ax_i.annotate(ann, xy=annotation_xy, xycoords='axes fraction',
                                  ha='right', va=annotation_va, fontsize=annotation_fontsize,
                                  bbox=dict(fc='white', ec='none', alpha=annotation_bg_alpha))
                ax_i.set_xlabel(xlabel, fontsize=panel_label_fontsize,
                                fontweight=panel_label_fontweight)
                ax_i.set_ylabel(ylabel, fontsize=panel_label_fontsize,
                                fontweight=panel_label_fontweight)
                ax_i.tick_params(labelsize=panel_tick_fontsize)
                for lbl_i in ax_i.get_xticklabels() + ax_i.get_yticklabels():
                    lbl_i.set_fontweight(panel_tick_fontweight)
                fig_i.tight_layout()
                if save_individual_figures:
                    _dir = individual_savefig_dir or (
                        os.path.dirname(savefig) if savefig else '.')
                    _dir = _dir or '.'
                    _fname = os.path.join(
                        _dir, f'{individual_savefig_prefix}_{compound}.png')
                    fig_i.savefig(_fname, dpi=dpi, bbox_inches='tight', transparent=True)
                    print(f'\u2713 {compound}: {_fname}')
                if show_individual_figures:
                    plt.show()
                else:
                    plt.close(fig_i)

        for idx in range(len(compounds), n_rows * n_cols):
            axes[idx // n_cols, idx % n_cols].set_visible(False)

        fig.tight_layout()
        if savefig:
            plt.savefig(savefig, dpi=dpi, bbox_inches='tight', transparent=True)
            print(f'\u2713 Saved: {savefig}')
        if show:
            plt.show()
        return fig, axes


# ============================================================================
# DrugFEPLoader — Load FEP solvation free energies and compute LogP values
# ============================================================================

class DrugFEPLoader:
    """
    Load FEP solvation free energies for drug compounds and compute LogP values.
    
    Reads a CSV file with FEP results for 5 environments:
      - vacuum (reference state)
      - octanol
      - water
      - clay_bulklike (clay pore center, not adsorbed)
      - clay_adsorbed (adsorbed on clay surface)
    
    Each environment has two FEP perturbation directions:
      - VdW(O):q(I) — turn ON VdW then charges (solvation, negative)
      - VdW(I):q(O) — turn OFF VdW then charges (desolvation, positive)
    
    Returns ΔG_solvation and LogP values with error propagation.
    
    Parameters
    ----------
    csv_path : str
        Path to FEP results CSV file.
    n_skip_rows : int
        Number of header rows to skip.  Default 19.
    R : float
        Gas constant in kJ/(mol·K).  Default 0.008314446.
    T : float
        Temperature in K.  Default 298.
    
    Usage
    -----
    >>> loader = DrugFEPLoader(
    ...     csv_path = '/path/to/FEP_results.csv',
    ... )
    >>> fep_data = loader.load()
    >>> loader.summary()
    """
    
    _R_default = 0.008314446  # kJ/(mol·K)
    _T_default = 298.0        # K
    
    def __init__(
        self,
        csv_path,
        n_skip_rows = 19,
        R           = None,
        T           = None,
    ):
        self.csv_path    = str(csv_path)
        self.n_skip_rows = int(n_skip_rows)
        self.R = float(R) if R is not None else self._R_default
        self.T = float(T) if T is not None else self._T_default
        self._fep_data = None  # cached after first load()
    
    # ------------------------------------------------------------------ #
    # load                                                                 #
    # ------------------------------------------------------------------ #
    
    def load(self, force_reload=False):
        """
        Read the CSV and return FEP data with ΔG and LogP values.
        
        Results are cached; pass ``force_reload=True`` to re-read the file.
        
        Returns
        -------
        dict
            {compound: {
                'vacuum': {'dG_insert': ..., 'dG_delete': ..., 'dG_mean': ..., 'dG_error': ...},
                'octanol': {...},
                'water': {...},
                'clay_bulklike': {...},
                'clay_adsorbed': {...},
                'logP_ow': {'value': ..., 'error': ...},
                'logP_water_clay_bulklike': {'value': ..., 'error': ...},
                'logP_water_clay_adsorbed': {'value': ..., 'error': ...},
            }}
        """
        import pandas as pd
        
        if self._fep_data is not None and not force_reload:
            return self._fep_data
        
        # Read CSV
        df = pd.read_csv(self.csv_path, skiprows=self.n_skip_rows, header=None)
        
        # Extract compound names (column 1, skip empty rows)
        df = df[df[1].notna()]
        
        fep_data = {}
        missing_compounds = []
        case_warnings = []
        
        for idx, row in df.iterrows():
            compound_orig = str(row[1]).strip()
            compound = compound_orig.lower()
            
            # Check for case mismatch
            if compound_orig != compound and compound_orig.lower() != compound_orig:
                case_warnings.append(f"{compound_orig} → {compound}")
            
            # Check if all data is missing
            if pd.isna(row[2]) and pd.isna(row[4]):
                missing_compounds.append(compound)
                continue
            
            # Parse environment data
            # Column layout: compound(1), vac_ins(2), vac_ins_err(3), vac_del(4), vac_del_err(5),
            #                oct_ins(6), oct_ins_err(7), oct_del(8), oct_del_err(9),
            #                wat_ins(10), wat_ins_err(11), wat_del(12), wat_del_err(13),
            #                cbl_ins(14), cbl_ins_err(15), cbl_del(16), cbl_del_err(17),
            #                cad_ins(18), cad_ins_err(19), cad_del(20), cad_del_err(21)
            
            fep_data[compound] = {}
            
            # Parse each environment
            envs = [
                ('vacuum', 2),
                ('octanol', 6),
                ('water', 10),
                ('clay_bulklike', 14),
                ('clay_adsorbed', 18),
            ]
            
            for env_name, col_start in envs:
                dG_insert = float(row[col_start]) if pd.notna(row[col_start]) else np.nan
                err_insert = float(row[col_start + 1]) if pd.notna(row[col_start + 1]) else np.nan
                dG_delete = float(row[col_start + 2]) if pd.notna(row[col_start + 2]) else np.nan
                err_delete = float(row[col_start + 3]) if pd.notna(row[col_start + 3]) else np.nan
                
                # Convert to solvation free energy (sign convention)
                # VdW(O):q(I) is negative (solvation) → keep as is
                # VdW(I):q(O) is positive (desolvation) → negate to get solvation free energy
                # Result: both directions give negative ΔG for favorable solvation
                dG_from_insert = dG_insert if not np.isnan(dG_insert) else np.nan
                dG_from_delete = -dG_delete if not np.isnan(dG_delete) else np.nan
                
                # Average the two directions
                if not np.isnan(dG_from_insert) and not np.isnan(dG_from_delete):
                    dG_mean = (dG_from_insert + dG_from_delete) / 2.0
                    # Error propagation: σ_mean = sqrt(σ1² + σ2²) / 2
                    dG_error = np.sqrt(err_insert**2 + err_delete**2) / 2.0
                else:
                    dG_mean = np.nan
                    dG_error = np.nan
                
                fep_data[compound][env_name] = {
                    'dG_insert': dG_from_insert,
                    'dG_delete': dG_from_delete,
                    'dG_mean': dG_mean,
                    'dG_error': dG_error,
                }
            
            # LogP values will be calculated separately using dedicated methods
        
        # Report case warnings and missing data
        if case_warnings:
            print(f"\n{'─'*65}")
            print("Case normalization applied:")
            for warning in case_warnings:
                print(f"  {warning}")
        
        if missing_compounds:
            print(f"\n{'─'*65}")
            print(f"Missing data for {len(missing_compounds)} compounds:")
            for compound in missing_compounds:
                print(f"  {compound}")
        
        self._fep_data = fep_data
        return fep_data
    
    # ------------------------------------------------------------------ #
    # calculate_logP_ow — Traditional octanol/water LogP                 #
    # ------------------------------------------------------------------ #
    
    def calculate_logP_ow(self):
        """
        Calculate traditional LogP(octanol/water) for all compounds.
        
        LogP = (ΔG_water - ΔG_octanol) / (R·T·ln(10))
        
        Results are added to self._fep_data and returned.
        
        Returns
        -------
        dict
            {compound: {'value': logP, 'error': logP_error}}
        """
        if self._fep_data is None:
            raise RuntimeError("Must call load() first.")
        
        RT_ln10 = self.R * self.T * np.log(10)
        logP_results = {}
        
        for compound, data in self._fep_data.items():
            dG_w = data['water']['dG_mean']
            dG_o = data['octanol']['dG_mean']
            err_w = data['water']['dG_error']
            err_o = data['octanol']['dG_error']
            
            if not np.isnan(dG_w) and not np.isnan(dG_o):
                logP_ow = (dG_w - dG_o) / RT_ln10
                logP_ow_err = np.sqrt(err_w**2 + err_o**2) / RT_ln10
            else:
                logP_ow = np.nan
                logP_ow_err = np.nan
            
            result = {'value': logP_ow, 'error': logP_ow_err}
            self._fep_data[compound]['logP_ow'] = result
            logP_results[compound] = result
        
        return logP_results
    
    # ------------------------------------------------------------------ #
    # calculate_logP_water_clay_bulklike — Clay confinement LogP         #
    # ------------------------------------------------------------------ #
    
    def calculate_logP_water_clay_bulklike(self):
        """
        Calculate LogP(water/clay_bulklike) for all compounds.
        
        Measures the tendency to partition into the clay pore center
        (confined environment without surface adsorption).
        
        LogP = (ΔG_water - ΔG_clay_bulklike) / (R·T·ln(10))
        
        Returns
        -------
        dict
            {compound: {'value': logP, 'error': logP_error}}
        """
        if self._fep_data is None:
            raise RuntimeError("Must call load() first.")
        
        RT_ln10 = self.R * self.T * np.log(10)
        logP_results = {}
        
        for compound, data in self._fep_data.items():
            dG_w = data['water']['dG_mean']
            dG_cbl = data['clay_bulklike']['dG_mean']
            err_w = data['water']['dG_error']
            err_cbl = data['clay_bulklike']['dG_error']
            
            if not np.isnan(dG_w) and not np.isnan(dG_cbl):
                logP_wcbl = (dG_w - dG_cbl) / RT_ln10
                logP_wcbl_err = np.sqrt(err_w**2 + err_cbl**2) / RT_ln10
            else:
                logP_wcbl = np.nan
                logP_wcbl_err = np.nan
            
            result = {'value': logP_wcbl, 'error': logP_wcbl_err}
            self._fep_data[compound]['logP_water_clay_bulklike'] = result
            logP_results[compound] = result
        
        return logP_results
    
    # ------------------------------------------------------------------ #
    # calculate_logP_water_clay_adsorbed — Clay surface adsorption LogP  #
    # ------------------------------------------------------------------ #
    
    def calculate_logP_water_clay_adsorbed(self):
        """
        Calculate LogP(water/clay_adsorbed) for all compounds.
        
        Measures the tendency to partition onto the clay surface
        (adsorbed state at the PMF minimum location).
        
        LogP = (ΔG_water - ΔG_clay_adsorbed) / (R·T·ln(10))
        
        Returns
        -------
        dict
            {compound: {'value': logP, 'error': logP_error}}
        """
        if self._fep_data is None:
            raise RuntimeError("Must call load() first.")
        
        RT_ln10 = self.R * self.T * np.log(10)
        logP_results = {}
        
        for compound, data in self._fep_data.items():
            dG_w = data['water']['dG_mean']
            dG_cad = data['clay_adsorbed']['dG_mean']
            err_w = data['water']['dG_error']
            err_cad = data['clay_adsorbed']['dG_error']
            
            if not np.isnan(dG_w) and not np.isnan(dG_cad):
                logP_wcad = (dG_w - dG_cad) / RT_ln10
                logP_wcad_err = np.sqrt(err_w**2 + err_cad**2) / RT_ln10
            else:
                logP_wcad = np.nan
                logP_wcad_err = np.nan
            
            result = {'value': logP_wcad, 'error': logP_wcad_err}
            self._fep_data[compound]['logP_water_clay_adsorbed'] = result
            logP_results[compound] = result
        
        return logP_results
    
    # ------------------------------------------------------------------ #
    # summary                                                              #
    # ------------------------------------------------------------------ #
    
    def summary(self):
        """Print a summary table of ΔG and LogP values."""
        if self._fep_data is None:
            print("No data loaded. Call load() first.")
            return
        
        # Check if LogP values have been calculated
        has_logP_ow = any('logP_ow' in data for data in self._fep_data.values())
        has_logP_wcbl = any('logP_water_clay_bulklike' in data for data in self._fep_data.values())
        has_logP_wcad = any('logP_water_clay_adsorbed' in data for data in self._fep_data.values())
        
        print(f"\n{'═'*95}")
        print(f"DrugFEPLoader  ({self.csv_path.split('/')[-1]})")
        print(f"  R = {self.R} kJ/(mol·K),  T = {self.T} K")
        print(f"{'═'*95}")
        
        # Always show ΔG values
        print(f"{'Compound':<28s}  {'ΔG_water':<12s}  {'ΔG_octanol':<12s}  {'LogP(o/w)':<12s}")
        print(f"{'─'*95}")
        
        for compound in sorted(self._fep_data.keys()):
            data = self._fep_data[compound]
            
            dG_w = data['water']['dG_mean']
            err_w = data['water']['dG_error']
            dG_o = data['octanol']['dG_mean']
            err_o = data['octanol']['dG_error']
            
            dG_w_str = f"{dG_w:6.2f}±{err_w:5.2f}" if not np.isnan(dG_w) else "    —     "
            dG_o_str = f"{dG_o:6.2f}±{err_o:5.2f}" if not np.isnan(dG_o) else "    —     "
            
            if has_logP_ow and 'logP_ow' in data:
                logP_ow = data['logP_ow']['value']
                logP_ow_err = data['logP_ow']['error']
                logP_str = f"{logP_ow:5.2f}±{logP_ow_err:4.2f}" if not np.isnan(logP_ow) else "   —     "
            else:
                logP_str = " (not calc)"
            
            print(f"{compound:<28s}  {dG_w_str:<12s}  {dG_o_str:<12s}  {logP_str:<12s}")
        
        print(f"{'═'*95}\n")
        print(f"  Total: {len(self._fep_data)} compounds with data\n")
        
        # Show clay-based LogP values if calculated
        if has_logP_wcbl or has_logP_wcad:
            print(f"\n{'═'*95}")
            print(f"{'Compound':<28s}  {'LogP(w/c-bulk)':<15s}  {'LogP(w/c-ads)':<15s}")
            print(f"{'─'*95}")
            
            for compound in sorted(self._fep_data.keys()):
                data = self._fep_data[compound]
                
                if has_logP_wcbl and 'logP_water_clay_bulklike' in data:
                    logP_wcbl = data['logP_water_clay_bulklike']['value']
                    logP_wcbl_err = data['logP_water_clay_bulklike']['error']
                    logP_wcbl_str = f"{logP_wcbl:5.2f}±{logP_wcbl_err:4.2f}" if not np.isnan(logP_wcbl) else "   —     "
                else:
                    logP_wcbl_str = " (not calc)"
                
                if has_logP_wcad and 'logP_water_clay_adsorbed' in data:
                    logP_wcad = data['logP_water_clay_adsorbed']['value']
                    logP_wcad_err = data['logP_water_clay_adsorbed']['error']
                    logP_wcad_str = f"{logP_wcad:5.2f}±{logP_wcad_err:4.2f}" if not np.isnan(logP_wcad) else "   —     "
                else:
                    logP_wcad_str = " (not calc)"
                
                print(f"{compound:<28s}  {logP_wcbl_str:<15s}  {logP_wcad_str:<15s}")
            
            print(f"{'═'*95}\n")
    
    # ------------------------------------------------------------------ #
    # display_fep_html — HTML table of FEP results with optional LogP   #
    # ------------------------------------------------------------------ #
    
    def display_fep_html(
        self,
        show_all_envs = False,
    ):
        """
        Render a styled HTML summary table showing FEP ΔG values and LogP
        calculations (if computed) for all compounds.

        Parameters
        ----------
        show_all_envs : bool
            If True, show all 5 environments (vacuum, octanol, water, 
            clay_bulklike, clay_adsorbed). If False (default), show only
            environments relevant for LogP calculations (octanol, water,
            clay_bulklike, clay_adsorbed).
        """
        if self._fep_data is None:
            print("Warning: No data loaded. Call load() first.")
            return
        
        import pandas as pd
        from IPython.display import display, HTML
        
        # Check what has been calculated
        has_logP_ow = any('logP_ow' in d for d in self._fep_data.values())
        has_logP_wcbl = any('logP_water_clay_bulklike' in d for d in self._fep_data.values())
        has_logP_wcad = any('logP_water_clay_adsorbed' in d for d in self._fep_data.values())
        
        th = ("font-family:Calibri,Arial,sans-serif; font-size:11pt; font-weight:bold; "
              "background:#2e4057; color:white; padding:6px 12px; "
              "border:1px solid #999; text-align:center;")
        td_b = ("font-family:Calibri,Arial,sans-serif; font-size:11pt; "
                "padding:5px 10px; border:1px solid #bbb;")
        td_r = td_b + " text-align:right;"
        
        def _pm(mean, sd):
            """Format value ± error"""
            if pd.isna(mean):
                return "\u2014"
            if pd.notna(sd) and float(sd) > 0:
                return f"{mean:+.2f} \u00b1 {sd:.2f}"
            return f"{mean:+.2f}"
        
        def _logP_pm(val, err):
            """Format LogP value ± error (no sign)"""
            if pd.isna(val):
                return "\u2014"
            if pd.notna(err) and float(err) > 0:
                return f"{val:.2f} \u00b1 {err:.2f}"
            return f"{val:.2f}"
        
        # ── Table 1: ΔG values ────────────────────────────────────────
        envs_to_show = ['vacuum', 'octanol', 'water', 'clay_bulklike', 'clay_adsorbed'] if show_all_envs else ['octanol', 'water', 'clay_bulklike', 'clay_adsorbed']
        env_labels = {
            'vacuum': '\u0394G<sub>vacuum</sub>',
            'octanol': '\u0394G<sub>octanol</sub>',
            'water': '\u0394G<sub>water</sub>',
            'clay_bulklike': '\u0394G<sub>clay-bulk</sub>',
            'clay_adsorbed': '\u0394G<sub>clay-ads</sub>',
        }
        
        html = '<h4>FEP Solvation Free Energies</h4>\n'
        html += '<table style="border-collapse:collapse; width:auto;"><thead><tr>\n'
        html += f'<th style="{th}">Compound</th>\n'
        for env in envs_to_show:
            html += f'<th style="{th}">{env_labels[env]}<br>(kJ mol\u207b\u00b9)</th>\n'
        html += '</tr></thead><tbody>\n'
        
        for compound in sorted(self._fep_data.keys()):
            data = self._fep_data[compound]
            label = compound.replace('_', ' ').title()
            html += f'<tr><td style="{td_b}">{label}</td>\n'
            for env in envs_to_show:
                mean = data[env]['dG_mean']
                err = data[env]['dG_error']
                html += f'<td style="{td_r}">{_pm(mean, err)}</td>\n'
            html += '</tr>\n'
        html += '</tbody></table>\n'
        
        # ── Table 2: LogP values (if calculated) ──────────────────────
        if has_logP_ow or has_logP_wcbl or has_logP_wcad:
            html += '<br>\n<h4>LogP Values</h4>\n'
            html += '<table style="border-collapse:collapse; width:auto;"><thead><tr>\n'
            html += f'<th style="{th}">Compound</th>\n'
            if has_logP_ow:
                html += f'<th style="{th}">LogP(o/w)</th>\n'
            if has_logP_wcbl:
                html += f'<th style="{th}">LogP(w/c-bulk)</th>\n'
            if has_logP_wcad:
                html += f'<th style="{th}">LogP(w/c-ads)</th>\n'
            html += '</tr></thead><tbody>\n'
            
            for compound in sorted(self._fep_data.keys()):
                data = self._fep_data[compound]
                label = compound.replace('_', ' ').title()
                html += f'<tr><td style="{td_b}">{label}</td>\n'
                
                if has_logP_ow:
                    if 'logP_ow' in data:
                        val = data['logP_ow']['value']
                        err = data['logP_ow']['error']
                        html += f'<td style="{td_r}">{_logP_pm(val, err)}</td>\n'
                    else:
                        html += f'<td style="{td_r}">(not calc)</td>\n'
                
                if has_logP_wcbl:
                    if 'logP_water_clay_bulklike' in data:
                        val = data['logP_water_clay_bulklike']['value']
                        err = data['logP_water_clay_bulklike']['error']
                        html += f'<td style="{td_r}">{_logP_pm(val, err)}</td>\n'
                    else:
                        html += f'<td style="{td_r}">(not calc)</td>\n'
                
                if has_logP_wcad:
                    if 'logP_water_clay_adsorbed' in data:
                        val = data['logP_water_clay_adsorbed']['value']
                        err = data['logP_water_clay_adsorbed']['error']
                        html += f'<td style="{td_r}">{_logP_pm(val, err)}</td>\n'
                    else:
                        html += f'<td style="{td_r}">(not calc)</td>\n'
                
                html += '</tr>\n'
            html += '</tbody></table>\n'
        
        # ── Footer notes ──────────────────────────────────────────────
        html += '<p style="font-family:Calibri; font-size:9pt; color:#555;">\n'
        html += 'ΔG values from two-directional FEP (insertion + deletion averaged) &nbsp;|&nbsp;\n'
        if has_logP_ow:
            html += 'LogP(o/w): traditional octanol/water partition coefficient &nbsp;|&nbsp;\n'
        if has_logP_wcbl:
            html += 'LogP(w/c-bulk): water to clay pore center (confinement effect) &nbsp;|&nbsp;\n'
        if has_logP_wcad:
            html += 'LogP(w/c-ads): water to clay surface adsorbed site &nbsp;|&nbsp;\n'
        html += f'R = {self.R:.9f} kJ/(mol·K), T = {self.T:.1f} K\n</p>'
        
        display(HTML(html))
    
    # ------------------------------------------------------------------ #
    # export_fep_table — CSV + Word export of FEP results                #
    # ------------------------------------------------------------------ #
    
    def export_fep_table(
        self,
        output_dir       = None,
        export_csv       = True,
        export_word      = True,
        csv_filename     = None,
        word_filename    = None,
        include_vacuum   = False,
        sort_by          = 'compound',
        verbose          = True,
    ):
        """
        Export FEP results to CSV and/or a formatted Word table.

        Parameters
        ----------
        output_dir : str or None
            Directory for output files. None → directory of CSV file.
        export_csv : bool
            Export to CSV format.
        export_word : bool
            Export to Word document.
        csv_filename : str or None
            Override the default filename ``fep_results_export.csv``.
        word_filename : str or None
            Override the default filename ``fep_results_export.docx``.
        include_vacuum : bool
            Include vacuum environment in export (usually not needed).
        sort_by : str or None
            Column to sort by: 'compound' (default, alphabetical), 'logP_ow', 
            'logP_water_clay_bulklike', 'logP_water_clay_adsorbed', 'dG_water', 
            or None for no sorting.
        verbose : bool
            Print the output file paths.

        Returns
        -------
        csv_path : str or None
        word_path : str or None
        """
        if self._fep_data is None:
            print("Warning: No data loaded. Call load() first.")
            return None, None
        
        import os
        import pandas as pd
        
        if output_dir is None:
            output_dir = os.path.dirname(self.csv_path)
        os.makedirs(output_dir, exist_ok=True)
        
        csv_path  = os.path.join(output_dir, csv_filename  or 'fep_results_export.csv')
        word_path = os.path.join(output_dir, word_filename or 'fep_results_export.docx')
        
        # Check what has been calculated
        has_logP_ow = any('logP_ow' in d for d in self._fep_data.values())
        has_logP_wcbl = any('logP_water_clay_bulklike' in d for d in self._fep_data.values())
        has_logP_wcad = any('logP_water_clay_adsorbed' in d for d in self._fep_data.values())
        
        # Build DataFrame
        rows = []
        for compound in self._fep_data:
            data = self._fep_data[compound]
            row = {'Compound': compound}
            
            # ΔG values
            envs = ['vacuum', 'octanol', 'water', 'clay_bulklike', 'clay_adsorbed'] if include_vacuum else ['octanol', 'water', 'clay_bulklike', 'clay_adsorbed']
            for env in envs:
                row[f'dG_{env}'] = data[env]['dG_mean']
                row[f'dG_{env}_error'] = data[env]['dG_error']
            
            # LogP values
            if has_logP_ow and 'logP_ow' in data:
                row['logP_ow'] = data['logP_ow']['value']
                row['logP_ow_error'] = data['logP_ow']['error']
            else:
                row['logP_ow'] = None
                row['logP_ow_error'] = None
            
            if has_logP_wcbl and 'logP_water_clay_bulklike' in data:
                row['logP_water_clay_bulklike'] = data['logP_water_clay_bulklike']['value']
                row['logP_water_clay_bulklike_error'] = data['logP_water_clay_bulklike']['error']
            else:
                row['logP_water_clay_bulklike'] = None
                row['logP_water_clay_bulklike_error'] = None
            
            if has_logP_wcad and 'logP_water_clay_adsorbed' in data:
                row['logP_water_clay_adsorbed'] = data['logP_water_clay_adsorbed']['value']
                row['logP_water_clay_adsorbed_error'] = data['logP_water_clay_adsorbed']['error']
            else:
                row['logP_water_clay_adsorbed'] = None
                row['logP_water_clay_adsorbed_error'] = None
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # Sort if requested
        if sort_by and sort_by in df.columns:
            df = df.sort_values(sort_by).reset_index(drop=True)
        elif sort_by == 'compound':
            df = df.sort_values('Compound').reset_index(drop=True)
        
        # ── CSV ──────────────────────────────────────────────────────
        if export_csv:
            df.to_csv(csv_path, index=False, float_format='%.4f')
            if verbose:
                print(f'\u2713 CSV  \u2192 {csv_path}')
        
        # ── Word ─────────────────────────────────────────────────────
        if export_word:
            try:
                from docx import Document
                from docx.shared import Pt
                from docx.enum.text import WD_ALIGN_PARAGRAPH
                
                doc = Document()
                doc.add_heading('FEP Solvation Free Energies and LogP Values', level=1)
                
                # Define columns for Word table (mean ± error format)
                word_cols = [('Compound', None)]
                if include_vacuum:
                    word_cols.append(('ΔG_vacuum', 'kJ/mol'))
                word_cols.extend([
                    ('ΔG_octanol', 'kJ/mol'),
                    ('ΔG_water', 'kJ/mol'),
                    ('ΔG_clay-bulk', 'kJ/mol'),
                    ('ΔG_clay-ads', 'kJ/mol'),
                ])
                if has_logP_ow:
                    word_cols.append(('LogP(o/w)', ''))
                if has_logP_wcbl:
                    word_cols.append(('LogP(w/c-bulk)', ''))
                if has_logP_wcad:
                    word_cols.append(('LogP(w/c-ads)', ''))
                
                tbl = doc.add_table(rows=1 + len(df), cols=len(word_cols))
                tbl.style = 'Table Grid'
                
                # Header row
                for j, (label, unit) in enumerate(word_cols):
                    p = tbl.rows[0].cells[j].paragraphs[0]
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = p.add_run(f'{label}\n({unit})' if unit else label)
                    run.bold = True
                    run.font.size = Pt(9)
                
                # Data rows
                for i, (_, row) in enumerate(df.iterrows(), start=1):
                    col_idx = 0
                    
                    # Compound name
                    c = tbl.cell(i, col_idx)
                    c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                    c.paragraphs[0].add_run(row['Compound'].replace('_', ' ').title()).font.size = Pt(9)
                    col_idx += 1
                    
                    # ΔG values
                    dG_cols = ['vacuum', 'octanol', 'water', 'clay_bulklike', 'clay_adsorbed'] if include_vacuum else ['octanol', 'water', 'clay_bulklike', 'clay_adsorbed']
                    for env in dG_cols:
                        mean = row[f'dG_{env}']
                        err = row[f'dG_{env}_error']
                        if pd.notna(mean):
                            if pd.notna(err) and err > 0:
                                txt = f'{mean:+.2f} \u00b1 {err:.2f}'
                            else:
                                txt = f'{mean:+.2f}'
                        else:
                            txt = '\u2014'
                        c = tbl.cell(i, col_idx)
                        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                        c.paragraphs[0].add_run(txt).font.size = Pt(9)
                        col_idx += 1
                    
                    # LogP values
                    if has_logP_ow:
                        val = row['logP_ow']
                        err = row['logP_ow_error']
                        if pd.notna(val):
                            if pd.notna(err) and err > 0:
                                txt = f'{val:.2f} \u00b1 {err:.2f}'
                            else:
                                txt = f'{val:.2f}'
                        else:
                            txt = '(not calc)'
                        c = tbl.cell(i, col_idx)
                        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                        c.paragraphs[0].add_run(txt).font.size = Pt(9)
                        col_idx += 1
                    
                    if has_logP_wcbl:
                        val = row['logP_water_clay_bulklike']
                        err = row['logP_water_clay_bulklike_error']
                        if pd.notna(val):
                            if pd.notna(err) and err > 0:
                                txt = f'{val:.2f} \u00b1 {err:.2f}'
                            else:
                                txt = f'{val:.2f}'
                        else:
                            txt = '(not calc)'
                        c = tbl.cell(i, col_idx)
                        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                        c.paragraphs[0].add_run(txt).font.size = Pt(9)
                        col_idx += 1
                    
                    if has_logP_wcad:
                        val = row['logP_water_clay_adsorbed']
                        err = row['logP_water_clay_adsorbed_error']
                        if pd.notna(val):
                            if pd.notna(err) and err > 0:
                                txt = f'{val:.2f} \u00b1 {err:.2f}'
                            else:
                                txt = f'{val:.2f}'
                        else:
                            txt = '(not calc)'
                        c = tbl.cell(i, col_idx)
                        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                        c.paragraphs[0].add_run(txt).font.size = Pt(9)
                        col_idx += 1
                
                doc.save(word_path)
                if verbose:
                    print(f'\u2713 Word \u2192 {word_path}')
            
            except ImportError:
                print('[export_fep_table] python-docx not installed; Word export skipped.')
                word_path = None
        
        return (csv_path if export_csv else None,
                word_path if export_word else None)
    
    # ------------------------------------------------------------------ #
    # write_fep_methods — manuscript-style methods section               #
    # ------------------------------------------------------------------ #
    
    def write_fep_methods(
        self,
        clay_type:       str  = 'montmorillonite (MMT)',
        output_dir            = None,
        show_in_notebook:bool = True,
        save_docx:       bool = True,
        docx_filename:   str  = None,
    ) -> tuple:
        """
        Write a manuscript-style Methods section for FEP solvation free energies
        and LogP calculations.
        
        Describes:
        - Two-directional FEP approach (insertion/deletion)
        - Five environments (vacuum, octanol, water, clay_bulklike, clay_adsorbed)
        - Note that adsorbed position from umbrella sampling PMF minimum
        - LogP calculation formulas
        
        Returns
        -------
        text : str
            Plain-text version
        docx_path : str or None
            Path to saved DOCX file (if save_docx=True)
        """
        from datetime import datetime
        from pathlib import Path
        
        # ── build (kind, text) blocks ─────────────────────────────────
        blocks = [
            ('h1', 'Methods: Free Energy Perturbation and LogP Calculations'),
            
            ('h2', 'Free Energy Perturbation Simulations'),
            ('p',
             f'Solvation free energies of drug compounds in five distinct environments '
             f'were computed using alchemical free energy perturbation (FEP) simulations. '
             f'The five environments comprised: (i) vacuum (reference state), '
             f'(ii) octanol (for traditional lipophilicity), (iii) bulk water, '
             f'(iv) clay-bulklike (center of the {clay_type} clay pore without surface '
             f'adsorption), and (v) clay-adsorbed (molecule adsorbed on the clay surface). '
             f'The adsorbed position for each compound was determined from the minimum '
             f'of the potential of mean force (PMF) profile obtained from prior '
             f'umbrella sampling simulations along the surface-normal direction.'),
            
            ('h2', 'Two-Directional FEP Protocol'),
            ('p',
             f'For each environment, FEP calculations were performed in both directions: '
             f'(i) insertion (hydration) via VdW(O):q(I), in which van der Waals interactions '
             f'were turned on first followed by electrostatic charges, yielding a negative '
             f'free energy change; and (ii) deletion (dehydration) via VdW(I):q(O), '
             f'in which the molecule was decoupled by turning off charges first followed '
             f'by van der Waals interactions, yielding a positive free energy change. '
             f'The solvation free energy \u0394G_solv was obtained as the arithmetic mean '
             f'of these two independent measurements:'),
            ('eq',
             f'\u0394G_solv = [\u2212\u0394G_ins + \u0394G_del] / 2'),
            ('p',
             f'The uncertainty was propagated assuming independent Gaussian errors:'),
            ('eq',
             f'\u03c3(\u0394G_solv) = \u221a(\u03c3_ins\u00b2 + \u03c3_del\u00b2) / 2'),
            ('p',
             f'All FEP simulations were performed at T = {self.T:.2f} K.'),
            
            ('h2', 'LogP Calculations'),
            ('p',
             f'Three types of partition coefficients (expressed as LogP) were computed '
             f'from the solvation free energies using the thermodynamic relationship:'),
            ('eq',
             f'LogP = [\u0394G_water \u2212 \u0394G_other] / (R T ln 10)'),
            ('p',
             f'where R = {self.R:.6f} kJ mol\u207b\u00b9 K\u207b\u00b9 is the gas constant, '
             f'T = {self.T:.2f} K, and \u0394G_water and \u0394G_other are the solvation '
             f'free energies in water and the comparison phase, respectively.'),
            
            ('h3', '(i) Traditional LogP(octanol/water)'),
            ('p',
             f'The conventional lipophilicity descriptor was calculated as '
             f'LogP(o/w) = [\u0394G_water \u2212 \u0394G_octanol] / (R T ln 10). '
             f'Positive values indicate hydrophobicity (preferential partitioning into octanol), '
             f'while negative values indicate hydrophilicity (preferential solvation in water).'),
            
            ('h3', '(ii) Clay Confinement LogP(water/clay-bulklike)'),
            ('p',
             f'The tendency to partition into the confined clay pore environment '
             f'(without surface adsorption) was quantified as '
             f'LogP(w/c-bulk) = [\u0394G_water \u2212 \u0394G_clay_bulklike] / (R T ln 10). '
             f'This descriptor captures confinement effects in the clay interlayer.'),
            
            ('h3', '(iii) Clay Surface Adsorption LogP(water/clay-adsorbed)'),
            ('p',
             f'The affinity for direct clay surface binding was quantified as '
             f'LogP(w/c-ads) = [\u0394G_water \u2212 \u0394G_clay_adsorbed] / (R T ln 10). '
             f'Positive values indicate favorable surface adsorption compared to bulk water. '
             f'The adsorbed geometry for each compound was defined as the location '
             f'of minimum free energy from the umbrella sampling PMF.'),
            
            ('p',
             f'Uncertainties in LogP values were propagated from the individual '
             f'solvation free energy errors using standard error propagation: '
             f'\u03c3(LogP) = \u221a(\u03c3_water\u00b2 + \u03c3_other\u00b2) / (R T ln 10).'),
        ]
        
        # ── render to plain text ──────────────────────────────────────
        lines = []
        for kind, text in blocks:
            if kind == 'h1':
                lines.append('\n' + text)
                lines.append('═' * len(text))
            elif kind == 'h2':
                lines.append('\n' + text)
                lines.append('─' * len(text))
            elif kind == 'h3':
                lines.append('\n' + text)
            elif kind == 'eq':
                lines.append('    ' + text)
            else:  # 'p'
                lines.append(text)
        
        plain_text = '\n'.join(lines) + '\n'
        
        # ── show in notebook ──────────────────────────────────────────
        if show_in_notebook:
            try:
                from IPython.display import HTML, display
                html = self._render_html(blocks)
                display(HTML(html))
            except ImportError:
                print(plain_text)
        
        # ── save DOCX ─────────────────────────────────────────────────
        docx_path = None
        if save_docx:
            try:
                from docx import Document
                from docx.shared import Pt, Inches
                from docx.enum.text import WD_ALIGN_PARAGRAPH
                
                if output_dir is None:
                    output_dir = Path(self.csv_path).parent
                output_dir = Path(output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                
                if docx_filename is None:
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    docx_filename = f'FEP_methods_{timestamp}.docx'
                
                docx_path = output_dir / docx_filename
                doc = Document()
                
                # Set default font
                style = doc.styles['Normal']
                font = style.font
                font.name = 'Times New Roman'
                font.size = Pt(11)
                
                for kind, text in blocks:
                    if kind == 'h1':
                        p = doc.add_heading(text, level=1)
                    elif kind == 'h2':
                        p = doc.add_heading(text, level=2)
                    elif kind == 'h3':
                        p = doc.add_heading(text, level=3)
                    elif kind == 'eq':
                        p = doc.add_paragraph(text)
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    else:  # 'p'
                        p = doc.add_paragraph(text)
                        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                
                doc.save(str(docx_path))
                print(f'\n[write_fep_methods] Saved: {docx_path}')
            
            except ImportError:
                print('[write_fep_methods] python-docx not installed. Skipping DOCX save.')
                print('  Install with: pip install python-docx')
        
        return plain_text, docx_path
    
    # ------------------------------------------------------------------ #
    # write_fep_results_discussion — results and discussion section      #
    # ------------------------------------------------------------------ #
    
    def write_fep_results_discussion(
        self,
        output_dir            = None,
        show_in_notebook:bool = True,
        save_docx:       bool = True,
        docx_filename:   str  = None,
        table_ref:       str  = 'Table 1',
        figure_ref:      str  = 'Figure 1',
        clay_type:       str  = 'montmorillonite (MMT)',
    ) -> tuple:
        """
        Write a manuscript-style Results and Discussion section analyzing
        the FEP-derived LogP values.
        
        Analyzes:
        - Hydrophobicity patterns from LogP(o/w)
        - Clay confinement preferences from LogP(w/c-bulk)
        - Surface adsorption affinities from LogP(w/c-ads)
        - Cross-comparison of the three LogP types
        
        Returns
        -------
        text : str
            Plain-text version
        docx_path : str or None
            Path to saved DOCX file (if save_docx=True)
        """
        from datetime import datetime
        from pathlib import Path
        import pandas as pd
        
        if self._fep_data is None:
            raise RuntimeError("Must call load() first.")
        
        # Ensure all LogP types are calculated
        has_ow = any('logP_ow' in d for d in self._fep_data.values())
        has_wcbl = any('logP_water_clay_bulklike' in d for d in self._fep_data.values())
        has_wcad = any('logP_water_clay_adsorbed' in d for d in self._fep_data.values())
        
        if not (has_ow and has_wcbl and has_wcad):
            print("Warning: Not all LogP types have been calculated.")
            print(f"  LogP(o/w): {has_ow},  LogP(w/c-bulk): {has_wcbl},  LogP(w/c-ads): {has_wcad}")
            print("  Call calculate_logP_ow(), calculate_logP_water_clay_bulklike(),")
            print("  and calculate_logP_water_clay_adsorbed() before generating discussion.")
        
        # Build data frame for analysis
        rows = []
        for compound, data in self._fep_data.items():
            row = {'compound': compound}
            
            if 'logP_ow' in data:
                row['logP_ow'] = data['logP_ow']['value']
                row['logP_ow_err'] = data['logP_ow']['error']
            
            if 'logP_water_clay_bulklike' in data:
                row['logP_wcbl'] = data['logP_water_clay_bulklike']['value']
                row['logP_wcbl_err'] = data['logP_water_clay_bulklike']['error']
            
            if 'logP_water_clay_adsorbed' in data:
                row['logP_wcad'] = data['logP_water_clay_adsorbed']['value']
                row['logP_wcad_err'] = data['logP_water_clay_adsorbed']['error']
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # Classify compounds by LogP(o/w)
        if 'logP_ow' in df.columns:
            df_ow = df[df['logP_ow'].notna()].copy()
            df_ow_sorted = df_ow.sort_values('logP_ow', ascending=False)
            
            hydrophobic = df_ow_sorted[df_ow_sorted['logP_ow'] > 0]
            hydrophilic = df_ow_sorted[df_ow_sorted['logP_ow'] <= 0]
        else:
            df_ow_sorted = df
            hydrophobic = pd.DataFrame()
            hydrophilic = pd.DataFrame()
        
        # Analyze clay partitioning
        if 'logP_wcbl' in df.columns and 'logP_wcad' in df.columns:
            df_clay = df[(df['logP_wcbl'].notna()) & (df['logP_wcad'].notna())].copy()
            df_clay['delta_clay'] = df_clay['logP_wcad'] - df_clay['logP_wcbl']
            df_clay_sorted = df_clay.sort_values('delta_clay', ascending=False)
        else:
            df_clay_sorted = pd.DataFrame()
        
        # ── build (kind, text) blocks ─────────────────────────────────
        blocks = [
            ('h1', 'Results and Discussion: FEP-Derived Partition Coefficients'),
            
            ('h2', 'Traditional Lipophilicity: LogP(octanol/water)'),
        ]
        
        if len(hydrophobic) > 0:
            top_hydrophobic = hydrophobic.head(3)
            names = ', '.join(top_hydrophobic['compound'].values)
            logP_range = f"{top_hydrophobic['logP_ow'].min():.2f} to {top_hydrophobic['logP_ow'].max():.2f}"
            
            blocks.append(('p',
                f'The FEP calculations revealed {len(hydrophobic)} hydrophobic compounds '
                f'with positive LogP(o/w) values, indicating preferential partitioning into '
                f'the octanol phase ({table_ref}). The most hydrophobic compounds were '
                f'{names}, with LogP(o/w) ranging from {logP_range}. These compounds '
                f'exhibit strong lipophilic character and are expected to accumulate in '
                f'hydrophobic environments such as lipid membranes.'))
        
        if len(hydrophilic) > 0:
            top_hydrophilic = hydrophilic.tail(3).sort_values('logP_ow')
            names = ', '.join(top_hydrophilic['compound'].values)
            logP_range = f"{top_hydrophilic['logP_ow'].min():.2f} to {top_hydrophilic['logP_ow'].max():.2f}"
            
            blocks.append(('p',
                f'Conversely, {len(hydrophilic)} compounds displayed hydrophilic behavior '
                f'with negative or near-zero LogP(o/w) values, indicating preferential '
                f'solvation in water. The most hydrophilic compounds were {names}, '
                f'with LogP(o/w) values between {logP_range}. These compounds are likely '
                f'to remain predominantly in aqueous solution.'))
        
        blocks.extend([
            ('h2', f'Clay Confinement Effects: LogP(water/{clay_type}-bulklike)'),
            ('p',
                f'The LogP(w/c-bulk) descriptor quantifies the tendency of compounds to '
                f'partition into the confined clay pore environment without direct surface '
                f'contact ({figure_ref}). This captures confinement effects arising from '
                f'the restricted interlayer space of {clay_type}.'),
        ])
        
        if 'logP_wcbl' in df.columns:
            df_wcbl = df[df['logP_wcbl'].notna()].copy()
            if len(df_wcbl) > 0:
                df_wcbl_sorted = df_wcbl.sort_values('logP_wcbl', ascending=False)
                
                # Check if any positive values (preference for clay)
                positive_wcbl = df_wcbl_sorted[df_wcbl_sorted['logP_wcbl'] > 0]
                
                if len(positive_wcbl) > 0:
                    # Some compounds prefer clay pore
                    top_confined = positive_wcbl.head(3)
                    names = ', '.join(top_confined['compound'].values)
                    logP_range = f"{top_confined['logP_wcbl'].min():.2f} to {top_confined['logP_wcbl'].max():.2f}"
                    
                    blocks.append(('p',
                        f'Among the {len(positive_wcbl)} compounds showing preference for the clay pore '
                        f'environment (positive LogP(w/c-bulk)), the strongest were {names}, with '
                        f'values from {logP_range}. Positive values indicate favorable confinement, '
                        f'which may result from reduced water activity, increased local polarity, or '
                        f'geometric fit within the interlayer space.'))
                else:
                    # All values negative - compounds prefer water
                    least_negative = df_wcbl_sorted.head(3)
                    names = ', '.join(least_negative['compound'].values)
                    logP_range = f"{least_negative['logP_wcbl'].max():.2f} to {least_negative['logP_wcbl'].min():.2f}"
                    
                    blocks.append(('p',
                        f'All compounds exhibited negative LogP(w/c-bulk) values, indicating '
                        f'preferential solvation in water over the confined clay pore environment. '
                        f'The compounds with the least unfavorable confinement were {names}, with '
                        f'LogP(w/c-bulk) values from {logP_range}. These negative values suggest that '
                        f'the confined interlayer space does not provide favorable interactions '
                        f'compared to bulk water for these drug molecules.'))
        
        blocks.extend([
            ('h2', f'Surface Adsorption: LogP(water/{clay_type}-adsorbed)'),
            ('p',
                f'The LogP(w/c-ads) descriptor measures the affinity for direct adsorption '
                f'onto the {clay_type} surface at the position of minimum PMF. Positive '
                f'values indicate favorable surface binding compared to bulk water, driven '
                f'by surface interactions such as electrostatics, hydrogen bonding, or '
                f'van der Waals forces.'),
        ])
        
        if 'logP_wcad' in df.columns:
            df_wcad = df[df['logP_wcad'].notna()].copy()
            if len(df_wcad) > 0:
                df_wcad_sorted = df_wcad.sort_values('logP_wcad', ascending=False)
                
                # Check if any positive values (preference for surface)
                positive_wcad = df_wcad_sorted[df_wcad_sorted['logP_wcad'] > 0]
                
                if len(positive_wcad) > 0:
                    # Some compounds prefer surface adsorption
                    top_adsorbed = positive_wcad.head(3)
                    names = ', '.join(top_adsorbed['compound'].values)
                    logP_range = f"{top_adsorbed['logP_wcad'].min():.2f} to {top_adsorbed['logP_wcad'].max():.2f}"
                    
                    blocks.append(('p',
                        f'Among the {len(positive_wcad)} compounds showing favorable surface '
                        f'adsorption (positive LogP(w/c-ads)), the strongest were {names}, '
                        f'exhibiting values from {logP_range}. These positive values reflect '
                        f'strong surface binding, likely dominated by direct interactions with '
                        f'the clay surface functional groups.'))
                else:
                    # All values negative - compounds prefer water
                    least_negative = df_wcad_sorted.head(3)
                    names = ', '.join(least_negative['compound'].values)
                    logP_range = f"{least_negative['logP_wcad'].max():.2f} to {least_negative['logP_wcad'].min():.2f}"
                    
                    blocks.append(('p',
                        f'All compounds exhibited negative LogP(w/c-ads) values, indicating '
                        f'preferential solvation in water over clay surface adsorption. The '
                        f'compounds with the least unfavorable surface binding were {names}, with '
                        f'LogP(w/c-ads) values from {logP_range}. These negative values suggest '
                        f'that direct surface adsorption is energetically unfavorable compared to '
                        f'remaining in bulk water, despite potential surface interactions.'))
        
        blocks.extend([
            ('h2', 'Comparison of Clay Confinement vs. Surface Adsorption'),
        ])
        
        if len(df_clay_sorted) > 0:
            surface_preference = df_clay_sorted[df_clay_sorted['delta_clay'] > 0]
            bulk_preference = df_clay_sorted[df_clay_sorted['delta_clay'] <= 0]
            
            blocks.append(('p',
                f'Comparing LogP(w/c-ads) and LogP(w/c-bulk) reveals whether compounds '
                f'preferentially adsorb to the surface or remain in the bulk pore environment. '
                f'Of {len(df_clay_sorted)} compounds analyzed, {len(surface_preference)} '
                f'exhibited stronger surface adsorption (\u0394LogP = LogP(w/c-ads) \u2212 LogP(w/c-bulk) > 0), '
                f'while {len(bulk_preference)} preferred the bulk pore environment (\u0394LogP \u2264 0).'))
            
            if len(surface_preference) > 0:
                top_surf = surface_preference.head(3)
                names = ', '.join(top_surf['compound'].values)
                blocks.append(('p',
                    f'The compounds with the strongest preference for surface binding '
                    f'(largest positive \u0394LogP) were {names}. This suggests that direct '
                    f'surface interactions dominate over confinement effects for these molecules.'))
            
            if len(bulk_preference) > 0:
                top_bulk = bulk_preference.tail(3)
                names = ', '.join(top_bulk['compound'].values)
                blocks.append(('p',
                    f'Conversely, {names} showed preference for the bulk pore environment '
                    f'over surface adsorption, potentially due to unfavorable surface interactions '
                    f'or geometric constraints at the adsorption site.'))
        
        blocks.append(('h2', 'Cross-Correlation of LogP Descriptors'))
        
        if 'logP_ow' in df.columns and 'logP_wcad' in df.columns:
            df_corr = df[(df['logP_ow'].notna()) & (df['logP_wcad'].notna())].copy()
            if len(df_corr) > 3:
                corr = df_corr['logP_ow'].corr(df_corr['logP_wcad'])
                
                if abs(corr) > 0.5:
                    corr_desc = 'strong positive' if corr > 0 else 'strong negative'
                    blocks.append(('p',
                        f'A {corr_desc} correlation (r = {corr:.2f}) was observed between '
                        f'LogP(o/w) and LogP(w/c-ads), indicating that hydrophobic compounds '
                        f'generally exhibit {"enhanced" if corr > 0 else "reduced"} clay surface '
                        f'binding affinity. This suggests that the surface interactions '
                        f'{"mirror" if corr > 0 else "oppose"} the octanol-water partitioning behavior.'))
                else:
                    blocks.append(('p',
                        f'Only weak correlation (r = {corr:.2f}) was found between '
                        f'LogP(o/w) and LogP(w/c-ads), suggesting that clay surface adsorption '
                        f'is governed by distinct molecular interactions beyond simple lipophilicity.'))
        
        blocks.append(('p',
            f'In summary, the FEP-derived LogP descriptors provide complementary insights '
            f'into compound partitioning behavior across three distinct environments: '
            f'octanol-water (lipophilicity), clay confinement (interlayer effects), and '
            f'clay surface (adsorption affinity). These metrics enable prediction of '
            f'environmental fate and pharmaceutical interactions with clay minerals.'))
        
        # ── render to plain text ──────────────────────────────────────
        lines = []
        for kind, text in blocks:
            if kind == 'h1':
                lines.append('\n' + text)
                lines.append('═' * min(len(text), 80))
            elif kind == 'h2':
                lines.append('\n' + text)
                lines.append('─' * min(len(text), 80))
            elif kind == 'h3':
                lines.append('\n' + text)
            elif kind == 'eq':
                lines.append('    ' + text)
            else:  # 'p'
                lines.append(text)
        
        plain_text = '\n'.join(lines) + '\n'
        
        # ── show in notebook ──────────────────────────────────────────
        if show_in_notebook:
            try:
                from IPython.display import HTML, display
                html = self._render_html(blocks)
                display(HTML(html))
            except ImportError:
                print(plain_text)
        
        # ── save DOCX ─────────────────────────────────────────────────
        docx_path = None
        if save_docx:
            try:
                from docx import Document
                from docx.shared import Pt, Inches
                from docx.enum.text import WD_ALIGN_PARAGRAPH
                
                if output_dir is None:
                    output_dir = Path(self.csv_path).parent
                output_dir = Path(output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                
                if docx_filename is None:
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    docx_filename = f'FEP_results_discussion_{timestamp}.docx'
                
                docx_path = output_dir / docx_filename
                doc = Document()
                
                # Set default font
                style = doc.styles['Normal']
                font = style.font
                font.name = 'Times New Roman'
                font.size = Pt(11)
                
                for kind, text in blocks:
                    if kind == 'h1':
                        p = doc.add_heading(text, level=1)
                    elif kind == 'h2':
                        p = doc.add_heading(text, level=2)
                    elif kind == 'h3':
                        p = doc.add_heading(text, level=3)
                    elif kind == 'eq':
                        p = doc.add_paragraph(text)
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    else:  # 'p'
                        p = doc.add_paragraph(text)
                        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                
                doc.save(str(docx_path))
                print(f'\n[write_fep_results_discussion] Saved: {docx_path}')
            
            except ImportError:
                print('[write_fep_results_discussion] python-docx not installed. Skipping DOCX save.')
                print('  Install with: pip install python-docx')
        
        return plain_text, docx_path
    
    # ------------------------------------------------------------------ #
    # _render_html — helper for notebook display                         #
    # ------------------------------------------------------------------ #
    
    def _render_html(self, blocks):
        """Render blocks as white-page HTML for notebook display."""
        html_parts = [
            '<div style="background:#fff; color:#000; padding:20px; '
            'font-family:\'Times New Roman\',serif; font-size:11pt; '
            'max-width:800px; margin:auto; border:1px solid #ccc;">'
        ]
        
        for kind, text in blocks:
            if kind == 'h1':
                html_parts.append(f'<h1 style="font-size:16pt; margin-top:20px; margin-bottom:10px;">{text}</h1>')
            elif kind == 'h2':
                html_parts.append(f'<h2 style="font-size:14pt; margin-top:15px; margin-bottom:8px;">{text}</h2>')
            elif kind == 'h3':
                html_parts.append(f'<h3 style="font-size:12pt; margin-top:10px; margin-bottom:5px;">{text}</h3>')
            elif kind == 'eq':
                html_parts.append(f'<p style="text-align:center; margin:10px 0; font-family:\'Courier New\',monospace;">{text}</p>')
            else:  # 'p'
                html_parts.append(f'<p style="text-align:justify; margin:10px 0;">{text}</p>')
        
        html_parts.append('</div>')
        return ''.join(html_parts)


# ============================================================================
# DrugDataMerger — Merge PMF and FEP datasets for correlation analysis
# ============================================================================

class DrugDataMerger:
    """
    Merge PMF and FEP datasets for correlation analysis.
    
    Handles:
    - Loading data from CSV files
    - Compound name normalization (e.g., "bromocriptine_methylate" ↔ "Bromocriptine Methylate")
    - Dataset merging with missing value handling
    - Comparison and visualization
    
    Parameters
    ----------
    pmf_csv : str
        Path to PMF_data.csv (from DrugPMFLoader)
    fep_spc_csv : str
        Path to FEP_SPC_data.csv (from DrugFEPLoader, SPC water model)
    fep_spce_csv : str
        Path to FEP_SPCE_data.csv (from DrugFEPLoader, SPCE water model)
    
    Usage
    -----
    >>> merger = DrugDataMerger(
    ...     pmf_csv      = '/path/to/PMF_data.csv',
    ...     fep_spc_csv  = '/path/to/FEP_SPC_data.csv',
    ...     fep_spce_csv = '/path/to/FEP_SPCE_data.csv',
    ... )
    >>> merged = merger.merge_datasets()
    >>> merger.summary()
    >>> merger.export_merged_csv('/path/to/output_dir')
    """
    
    def __init__(self, pmf_csv, fep_spc_csv, fep_spce_csv, 
                 fetch_mw=True, 
                 fetch_pubchem_logp=True,
                 fetch_chembl_logp=False,
                 auto_fetch_zinc_logp=None):  # Deprecated, use fetch_pubchem_logp
        
        # Handle deprecated parameter
        if auto_fetch_zinc_logp is not None:
            fetch_pubchem_logp = auto_fetch_zinc_logp
            print('[Deprecation Warning] auto_fetch_zinc_logp is deprecated. Use fetch_pubchem_logp instead.')
        
        self.pmf_csv              = str(pmf_csv)
        self.fep_spc_csv          = str(fep_spc_csv)
        self.fep_spce_csv         = str(fep_spce_csv)
        self.fetch_mw             = fetch_mw
        self.fetch_pubchem_logp   = fetch_pubchem_logp
        self._enable_chembl_logp  = fetch_chembl_logp
        self._merged_data         = None
        self._pmf_df              = None
        self._fep_spc_df          = None
        self._fep_spce_df         = None
        self._mw_cache            = {}
        self._pubchem_logp_cache  = {}
        self._chembl_logp_cache   = {}
    
    # ------------------------------------------------------------------ #
    # normalize_compound_name — unified name normalization                #
    # ------------------------------------------------------------------ #
    
    @staticmethod
    def normalize_compound_name(name):
        """
        Normalize compound names to lowercase with underscores.
        Handles common spelling variations.
        
        Examples
        --------
        "Bromocriptine Methylate" → "bromocriptine_methylate"
        "bromocriptine_methylate" → "bromocriptine_methylate"
        "Caffeine" → "caffeine"
        "apprepitant" → "aprepitant" (spelling variation)
        """
        # Known spelling variations (map to canonical form)
        spelling_map = {
            'apprepitant': 'aprepitant',              # double p → single p
            'probucole': 'probucol',                  # PubChem uses probucol (no 'e')
            'bromocriptine_methylate': 'bromocriptine_mesylate'  # methylate → mesylate (common typo)
        }
        
        normalized = str(name).strip().lower().replace(' ', '_').replace('-', '_')
        
        # Apply spelling corrections
        return spelling_map.get(normalized, normalized)
    
    # ------------------------------------------------------------------ #
    # fetch_molecular_weight — get MW from PubChem API                    #
    # ------------------------------------------------------------------ #
    
    def fetch_molecular_weight(self, compound_name):
        """
        Fetch molecular weight from PubChem API.
        
        Parameters
        ----------
        compound_name : str
            Drug compound name
        
        Returns
        -------
        float or None
            Molecular weight in g/mol, or None if not found
        """
        # Check cache first
        if compound_name in self._mw_cache:
            return self._mw_cache[compound_name]
        
        if not self.fetch_mw:
            return None
        
        try:
            import requests
            import time
            
            # Clean compound name for API query
            query_name = compound_name.replace('_', ' ').title()
            
            # PubChem REST API
            url = f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{query_name}/property/MolecularWeight/JSON'
            
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                mw = float(data['PropertyTable']['Properties'][0]['MolecularWeight'])
                self._mw_cache[compound_name] = mw
                time.sleep(0.2)  # Rate limiting
                return mw
            else:
                self._mw_cache[compound_name] = None
                return None
        
        except Exception as e:
            print(f'[Warning] Could not fetch MW for {compound_name}: {e}')
            self._mw_cache[compound_name] = None
            return None
    
    # ------------------------------------------------------------------ #
    # fetch_pubchem_xlogp — get computed XLogP3 from PubChem             #
    #                       (same value used by ZINC database)            #
    # ------------------------------------------------------------------ #
    
    def fetch_pubchem_xlogp(self, compound_name):
        """
        Fetch computed LogP (XLogP3) from PubChem.
        
        NOTE: This is the SAME XLogP3 value used by ZINC database.
        ZINC15/ZINC20 use PubChem's computed XLogP3 for LogP values.
        
        Parameters
        ----------
        compound_name : str
            Drug compound name
        
        Returns
        -------
        float or None
            Computed XLogP3 value (same as ZINC LogP), or None if not found
        """
        # Check cache first
        if compound_name in self._pubchem_logp_cache:
            return self._pubchem_logp_cache[compound_name]
        
        if not self.fetch_pubchem_logp:
            return None
        
        try:
            import requests
            import time
            
            # Normalize compound name (applies spelling corrections)
            normalized = self.normalize_compound_name(compound_name)
            
            # Strip common salt suffixes for PubChem queries
            # PubChem has base compounds, not always salt forms
            for suffix in ['_mesylate', '_methylate', '_hydrochloride', '_hcl', 
                          '_sulfate', '_citrate', '_maleate', '_succinate']:
                if normalized.endswith(suffix):
                    normalized = normalized.replace(suffix, '')
                    break
            
            # Clean compound name for API query
            query_name = normalized.replace('_', ' ').title()
            
            # PubChem REST API for XLogP3 (computed LogP widely used)
            # This is the same LogP used by ZINC database
            url = f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{query_name}/property/XLogP/JSON'
            
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                logp = float(data['PropertyTable']['Properties'][0]['XLogP'])
                self._pubchem_logp_cache[compound_name] = logp
                time.sleep(0.2)  # Rate limiting
                return logp
            else:
                self._pubchem_logp_cache[compound_name] = None
                return None
        
        except Exception as e:
            # Silent fail, cache None
            self._pubchem_logp_cache[compound_name] = None
            return None
    
    # ------------------------------------------------------------------ #
    # fetch_chembl_logp — get experimental LogP from ChEMBL API          #
    # ------------------------------------------------------------------ #
    
    def _fetch_chembl_logp_via_http(self, compound_name, verbose=False, max_retries=2):
        """
        Fallback: Fetch experimental LogP from ChEMBL using direct HTTP requests (v1 API).
        Called when chembl_webresource_client library fails.
        
        Parameters
        ----------
        compound_name : str
            Drug compound name (normalized)
        verbose : bool
            Print debug info if lookup fails
        max_retries : int
            Number of retries for HTTP failures (default 2)
        
        Returns
        -------
        float or None
            Experimental LogP value, or None if not found
        """
        import requests
        import time
        
        for attempt in range(max_retries):
            try:
                # Clean compound name for query
                query_name = compound_name.replace('_', ' ').title()
                
                # Try v1 API (simpler, sometimes more stable than JSON API)
                url = f'https://www.ebi.ac.uk/chembl/api/v1/molecule.json?name__iexact={query_name}'
                response = requests.get(url, timeout=10)
                
                if response.status_code == 200:
                    data = response.json()
                    if data.get('molecules'):
                        # Get ChEMBL ID from first match
                        chembl_id = data['molecules'][0].get('molecule_chembl_id')
                        if not chembl_id:
                            return None
                        
                        # Fetch molecule properties
                        props_url = f'https://www.ebi.ac.uk/chembl/api/v1/molecule/{chembl_id}.json'
                        props_response = requests.get(props_url, timeout=10)
                        
                        if props_response.status_code == 200:
                            props = props_response.json()
                            
                            # Try multiple property names
                            logp_val = props.get('alogp')
                            if logp_val is None:
                                logp_val = props.get('logp')
                            
                            if logp_val is not None:
                                logp = float(logp_val)
                                time.sleep(0.5)  # Rate limiting
                                if verbose:
                                    print(f"  [HTTP Fallback] {compound_name}: LogP_exp = {logp:.2f}")
                                return logp
                
                # Not found after successful query
                return None
            
            except Exception as e:
                is_server_error = '500' in str(e) or 'ConnectionPool' in str(e)
                
                if attempt < max_retries - 1 and is_server_error:
                    # Exponential backoff for server errors
                    wait_time = 2 ** attempt  # 1s, 2s
                    if verbose:
                        print(f"  [HTTP Fallback] {compound_name}: Server error on attempt {attempt + 1}, retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    if verbose:
                        print(f"  [HTTP Fallback] {compound_name}: Failed - {str(e)[:80]}")
                    return None
        
        return None
    
    def fetch_chembl_logp(self, compound_name, verbose=False, max_retries=5):
        """
        Fetch experimental LogP from ChEMBL database with retry logic.
        
        Parameters
        ----------
        compound_name : str
            Drug compound name
        verbose : bool
            Print debug info if lookup fails
        max_retries : int
            Number of retries for API failures (default 5)
        
        Returns
        -------
        float or None
            Experimental LogP value, or None if not found
        """
        # Check cache first
        if compound_name in self._chembl_logp_cache:
            return self._chembl_logp_cache[compound_name]
        
        if not self._enable_chembl_logp:
            return None
        
        from chembl_webresource_client.new_client import new_client
        import time
        
        # Retry loop with exponential backoff
        for attempt in range(max_retries):
            try:
                # Clean compound name for query
                query_name = compound_name.replace('_', ' ').title()
                
                # Search for molecule by name
                molecule = new_client.molecule
                results = molecule.filter(pref_name__iexact=query_name)
                
                if not results:
                    # Try synonym search
                    results = molecule.filter(molecule_synonyms__molecule_synonym__iexact=query_name)
                
                if results:
                    # Get the first matching molecule's ChEMBL ID
                    chembl_id = results[0]['molecule_chembl_id']
                    
                    # Fetch molecule properties including experimental LogP
                    mol_props = molecule.get(chembl_id)
                    
                    # Try multiple property names (API may vary)
                    if 'molecule_properties' in mol_props and mol_props['molecule_properties']:
                        props = mol_props['molecule_properties']
                        
                        # Try 'alogp' first (original name)
                        logp_val = props.get('alogp')
                        
                        # Try 'logp' if alogp not found
                        if logp_val is None:
                            logp_val = props.get('logp')
                        
                        # Try 'logp_experimental' if both above missing
                        if logp_val is None:
                            logp_val = props.get('logp_experimental')
                        
                        if logp_val is not None:
                            logp = float(logp_val)
                            self._chembl_logp_cache[compound_name] = logp
                            time.sleep(0.5)  # Rate limiting: increased delay
                            return logp
                        elif verbose:
                            print(f"  [DEBUG] {compound_name}: ChEMBL record found but no LogP property in {list(props.keys())}")
                
                # Not found after successful query
                self._chembl_logp_cache[compound_name] = None
                time.sleep(0.5)  # Rate limiting
                return None
            
            except Exception as e:
                is_server_error = '500' in str(e) or 'ConnectionPool' in str(e)
                
                if is_server_error and attempt < max_retries - 1:
                    # Server error but not on last attempt - retry with exponential backoff
                    wait_time = 2 ** attempt  # 1s, 2s, 4s, 8s
                    if verbose:
                        print(f"  [DEBUG] {compound_name}: Server error on attempt {attempt + 1}, retrying in {wait_time}s...")
                    time.sleep(wait_time)
                elif not is_server_error:
                    # Non-server error: compound genuinely not found or malformed response
                    if verbose:
                        print(f"  [DEBUG] {compound_name}: ChEMBL lookup error: {str(e)[:100]}")
                    self._chembl_logp_cache[compound_name] = None
                    return None
                # else: server error on last attempt - don't return here, let loop end and HTTP fallback will run
        
        # All retries exhausted with chembl_webresource_client library
        # Try fallback: direct HTTP to v1 API
        if verbose:
            print(f"  [Library exhausted] {compound_name}: Trying HTTP fallback...")
        
        logp = self._fetch_chembl_logp_via_http(compound_name, verbose=verbose, max_retries=2)
        if logp is not None:
            self._chembl_logp_cache[compound_name] = logp
            return logp
        
        # All fallbacks failed
        self._chembl_logp_cache[compound_name] = None
        return None
    
    # ------------------------------------------------------------------ #
    # clear_caches — reset lookup caches for retry                        #
    # ------------------------------------------------------------------ #
    
    def clear_caches(self):
        """
        Clear all lookup caches (MW, PubChem LogP, ChEMBL LogP).
        Use this to retry fetching after API failures.
        """
        self._mw_cache.clear()
        self._pubchem_logp_cache.clear()
        self._chembl_logp_cache.clear()
        print("All lookup caches cleared")
    
    # ------------------------------------------------------------------ #
    # load_datasets — read all three CSV files                            #
    # ------------------------------------------------------------------ #
    
    def load_datasets(self, force_reload=False):
        """
        Load PMF and FEP datasets from CSV files.
        
        Returns
        -------
        tuple of (pmf_df, fep_spc_df, fep_spce_df)
        """
        import pandas as pd
        
        if self._pmf_df is not None and not force_reload:
            return self._pmf_df, self._fep_spc_df, self._fep_spce_df
        
        # Load PMF data
        self._pmf_df = pd.read_csv(self.pmf_csv)
        self._pmf_df['Compound_normalized'] = self._pmf_df['Compound'].apply(
            self.normalize_compound_name
        )
        
        # Load FEP SPC data
        self._fep_spc_df = pd.read_csv(self.fep_spc_csv)
        self._fep_spc_df['Compound_normalized'] = self._fep_spc_df['Compound'].apply(
            self.normalize_compound_name
        )
        
        # Load FEP SPCE data
        self._fep_spce_df = pd.read_csv(self.fep_spce_csv)
        self._fep_spce_df['Compound_normalized'] = self._fep_spce_df['Compound'].apply(
            self.normalize_compound_name
        )
        
        return self._pmf_df, self._fep_spc_df, self._fep_spce_df
    
    # ------------------------------------------------------------------ #
    # merge_datasets — create unified dataset                             #
    # ------------------------------------------------------------------ #
    
    def merge_datasets(self, how='outer', force_reload=False):
        """
        Merge PMF and FEP datasets on normalized compound names.
        
        Parameters
        ----------
        how : str
            Pandas merge strategy: 'inner' (only matching compounds) or
            'outer' (all compounds, with NaN for missing).  Default 'outer'.
        force_reload : bool
            Re-read CSV files if True.
        
        Returns
        -------
        pd.DataFrame
            Merged dataset with columns from all three sources.
        """
        import pandas as pd
        
        if self._merged_data is not None and not force_reload:
            return self._merged_data
        
        # Load datasets
        pmf_df, fep_spc_df, fep_spce_df = self.load_datasets(force_reload=force_reload)
        
        # Merge PMF + FEP_SPC
        merged = pd.merge(
            pmf_df,
            fep_spc_df,
            on='Compound_normalized',
            how=how,
            suffixes=('_pmf', '_spc')
        )
        
        # Merge + FEP_SPCE
        merged = pd.merge(
            merged,
            fep_spce_df,
            on='Compound_normalized',
            how=how,
            suffixes=('', '_spce')
        )
        
        # Rename columns for clarity
        # Keep Compound_pmf as the primary compound name
        merged['Compound'] = merged['Compound_pmf'].fillna(
            merged['Compound_spc']
        ).fillna(
            merged.get('Compound_spce', merged['Compound_normalized'])
        )
        
        # Reorder columns: Compound first, then normalized, then all data
        cols = ['Compound', 'Compound_normalized']
        cols += [c for c in merged.columns if c not in cols]
        merged = merged[cols]
        
        # Add molecular weight column if requested
        if self.fetch_mw and 'MW' not in merged.columns:
            print('\n[Fetching Molecular Weights from PubChem...]')
            mw_values = []
            for compound in merged['Compound_normalized']:
                mw = self.fetch_molecular_weight(compound)
                mw_values.append(mw)
                if mw is not None:
                    print(f'  {compound}: {mw:.2f} g/mol')
                else:
                    print(f'  {compound}: not found')
            
            merged['MW'] = mw_values
            
            # Move MW to front
            cols = ['Compound', 'Compound_normalized', 'MW']
            cols += [c for c in merged.columns if c not in cols]
            merged = merged[cols]
        
        # Add PubChem XLogP column if requested (COMPUTED LogP)
        if self.fetch_pubchem_logp and 'LogP_PubChem' not in merged.columns:
            print('\n[Fetching Computed LogP from PubChem (XLogP3)...]')
            print('  Note: XLogP3 is a computed value, not experimental')
            logp_values = []
            for compound in merged['Compound_normalized']:
                logp = self.fetch_pubchem_xlogp(compound)
                logp_values.append(logp)
                if logp is not None:
                    print(f'  {compound}: XLogP = {logp:.2f}')
                else:
                    print(f'  {compound}: not found')
            
            merged['LogP_PubChem'] = logp_values
            
            # Move LogP_PubChem after MW (if MW exists)
            if 'MW' in merged.columns:
                cols = ['Compound', 'Compound_normalized', 'MW', 'LogP_PubChem']
            else:
                cols = ['Compound', 'Compound_normalized', 'LogP_PubChem']
            cols += [c for c in merged.columns if c not in cols]
            merged = merged[cols]
        
        # Add ChEMBL experimental LogP column if requested
        if self._enable_chembl_logp and 'LogP_ChEMBL' not in merged.columns:
            print('\n[Fetching Experimental LogP from ChEMBL database...]')
            print('  Note: This fetches EXPERIMENTAL values (may be sparse)')
            print('  Note: API may retry on server errors (500s)')
            try:
                import chembl_webresource_client
                logp_values = []
                for compound in merged['Compound_normalized']:
                    logp = self.fetch_chembl_logp(compound, verbose=True)
                    logp_values.append(logp)
                    if logp is not None:
                        print(f'  {compound}: LogP_exp = {logp:.2f}')
                    else:
                        print(f'  {compound}: not found')
                
                merged['LogP_ChEMBL'] = logp_values
                
                # Move LogP_ChEMBL after LogP_PubChem
                if 'LogP_PubChem' in merged.columns:
                    cols = [c for c in merged.columns if c not in ['LogP_ChEMBL']]
                    idx = cols.index('LogP_PubChem') + 1
                    cols.insert(idx, 'LogP_ChEMBL')
                    merged = merged[cols]
            except ImportError:
                print('  [Warning] chembl_webresource_client not installed.')
                print('  Install with: pip install chembl_webresource_client')
        
        self._merged_data = merged
        return merged
    
    # ------------------------------------------------------------------ #
    # summary — print dataset overview                                     #
    # ------------------------------------------------------------------ #
    
    def summary(self):
        """Print summary of loaded datasets and merge results."""
        import pandas as pd
        
        pmf_df, fep_spc_df, fep_spce_df = self.load_datasets()
        
        print('='*70)
        print('DrugDataMerger Summary')
        print('='*70)
        
        print(f'\n[PMF Dataset]')
        print(f'  File: {self.pmf_csv}')
        print(f'  Compounds: {len(pmf_df)}')
        print(f'  Columns: {len(pmf_df.columns)}')
        
        print(f'\n[FEP SPC Dataset]')
        print(f'  File: {self.fep_spc_csv}')
        print(f'  Compounds: {len(fep_spc_df)}')
        print(f'  Columns: {len(fep_spc_df.columns)}')
        
        print(f'\n[FEP SPCE Dataset]')
        print(f'  File: {self.fep_spce_csv}')
        print(f'  Compounds: {len(fep_spce_df)}')
        print(f'  Columns: {len(fep_spce_df.columns)}')
        
        # Check for common compounds
        pmf_compounds = set(pmf_df['Compound_normalized'])
        spc_compounds = set(fep_spc_df['Compound_normalized'])
        spce_compounds = set(fep_spce_df['Compound_normalized'])
        
        all_compounds = pmf_compounds | spc_compounds | spce_compounds
        common_all = pmf_compounds & spc_compounds & spce_compounds
        
        print(f'\n[Compound Coverage]')
        print(f'  Total unique compounds: {len(all_compounds)}')
        print(f'  PMF only: {len(pmf_compounds - spc_compounds - spce_compounds)}')
        print(f'  FEP SPC only: {len(spc_compounds - pmf_compounds - spce_compounds)}')
        print(f'  FEP SPCE only: {len(spce_compounds - pmf_compounds - spc_compounds)}')
        print(f'  Common to all three: {len(common_all)}')
        
        if pmf_compounds - common_all:
            print(f'\n[PMF compounds not in FEP]')
            for comp in sorted(pmf_compounds - common_all):
                print(f'    - {comp}')
        
        if (spc_compounds | spce_compounds) - common_all:
            print(f'\n[FEP compounds not in PMF]')
            for comp in sorted((spc_compounds | spce_compounds) - common_all):
                print(f'    - {comp}')
        
        if self._merged_data is not None:
            print(f'\n[Merged Dataset]')
            print(f'  Total rows: {len(self._merged_data)}')
            print(f'  Total columns: {len(self._merged_data.columns)}')
            
            # Check for MW column
            if 'MW' in self._merged_data.columns:
                missing_mw = self._merged_data['MW'].isna().sum()
                print(f'  Molecular weights: {len(self._merged_data) - missing_mw}/{len(self._merged_data)} found')
                if missing_mw > 0:
                    print(f'  Warning: Missing MW for {missing_mw} compounds')
            else:
                print(f'  Warning: MW column not present (set fetch_mw=True to auto-fetch)')
            
            # Check for LogP columns
            if 'LogP_PubChem' in self._merged_data.columns:
                missing_logp = self._merged_data['LogP_PubChem'].isna().sum()
                print(f'  Computed LogP (PubChem XLogP): {len(self._merged_data) - missing_logp}/{len(self._merged_data)} found')
                if missing_logp > 0:
                    print(f'  Warning: Missing LogP for {missing_logp} compounds')
            elif 'LogP_ZINC' in self._merged_data.columns:  # Backward compatibility
                missing_logp = self._merged_data['LogP_ZINC'].isna().sum()
                print(f'  Computed LogP (ZINC/PubChem): {len(self._merged_data) - missing_logp}/{len(self._merged_data)} found')
                if missing_logp > 0:
                    print(f'  Warning: Missing LogP for {missing_logp} compounds')
            else:
                print(f'  Warning: LogP column not present (set fetch_pubchem_logp=True to auto-fetch)')
            
            if 'LogP_ChEMBL' in self._merged_data.columns:
                missing_logp_chembl = self._merged_data['LogP_ChEMBL'].isna().sum()
                print(f'  Experimental LogP (ChEMBL): {len(self._merged_data) - missing_logp_chembl}/{len(self._merged_data)} found')
                if missing_logp_chembl > 0:
                    print(f'  Warning: Missing experimental LogP for {missing_logp_chembl} compounds')
            
            # Count missing values per compound
            missing_pmf = self._merged_data['d_min_A'].isna().sum()
            missing_spc = self._merged_data['logP_o_w'].isna().sum()
            missing_spce = self._merged_data['logP_o_w_spce'].isna().sum()
            
            print(f'  Missing PMF data: {missing_pmf} compounds')
            print(f'  Missing FEP SPC data: {missing_spc} compounds')
            print(f'  Missing FEP SPCE data: {missing_spce} compounds')
        
        print('='*70)
    
    # ------------------------------------------------------------------ #
    # export_merged_csv — save merged dataset                             #
    # ------------------------------------------------------------------ #
    
    def export_merged_csv(self, output_dir, filename='PMF_FEP_merged.csv'):
        """
        Export merged dataset to CSV.
        
        Parameters
        ----------
        output_dir : str
            Output directory path.
        filename : str
            Output filename.  Default 'PMF_FEP_merged.csv'.
        
        Returns
        -------
        str
            Path to saved CSV file.
        """
        import os
        
        if self._merged_data is None:
            self.merge_datasets()
        
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, filename)
        
        self._merged_data.to_csv(output_path, index=False, float_format='%.4f')
        
        print(f'\n[export_merged_csv] Saved: {output_path}')
        print(f'  Rows: {len(self._merged_data)}')
        print(f'  Columns: {len(self._merged_data.columns)}')
        
        return output_path
    
    # ------------------------------------------------------------------ #
    # get_correlation_subset — extract columns for correlation analysis   #
    # ------------------------------------------------------------------ #
    
    def get_correlation_subset(
        self,
        pmf_methods='all',
        fep_water_model='spc',
        drop_missing=True,
    ):
        """
        Extract subset of columns for correlation analysis.
        
        Parameters
        ----------
        pmf_methods : str or list
            'all' — all three Kd methods
            'method3' — only Method 3 (dG_KA_kJmol, Kd_henry_cm3g)
            list of column names — custom selection
        fep_water_model : str
            'spc', 'spce', or 'both' — which FEP LogP values to include
        drop_missing : bool
            Drop rows with any missing values.  Default True.
        
        Returns
        -------
        pd.DataFrame
            Subset with selected columns, ready for correlation analysis.
        """
        import pandas as pd
        
        if self._merged_data is None:
            self.merge_datasets()
        
        # Base columns
        cols = ['Compound', 'Compound_normalized']
        
        # PMF columns
        if pmf_methods == 'all':
            pmf_cols = [
                'd_min_A', 'dG_ads_kJmol',
                # Method 1
                'dG_pf_kJmol', 'Kd_M', 'Kd_uM',
                # Method 2
                'H_henry_A', 'Kd_henry_cm3g',
                # Method 3
                'KA_A', 'dG_KA_kJmol',
            ]
        elif pmf_methods == 'method3':
            pmf_cols = ['d_min_A', 'dG_ads_kJmol', 'KA_A', 'dG_KA_kJmol', 'Kd_henry_cm3g']
        elif isinstance(pmf_methods, (list, tuple)):
            pmf_cols = list(pmf_methods)
        else:
            raise ValueError(f"Invalid pmf_methods: {pmf_methods}")
        
        cols += pmf_cols
        
        # FEP columns
        if fep_water_model in ('spc', 'both'):
            cols += [
                'dG_octanol', 'dG_water', 'dG_clay_bulklike', 'dG_clay_adsorbed',
                'logP_o_w', 'logP_w_cbulk', 'logP_w_cads',
            ]
        
        if fep_water_model in ('spce', 'both'):
            cols += [
                'dG_octanol_spce', 'dG_water_spce', 
                'dG_clay_bulklike_spce', 'dG_clay_adsorbed_spce',
                'logP_o_w_spce', 'logP_w_cbulk_spce', 'logP_w_cads_spce',
            ]
        
        # Select existing columns
        available_cols = [c for c in cols if c in self._merged_data.columns]
        subset = self._merged_data[available_cols].copy()
        
        if drop_missing:
            subset = subset.dropna()
        
        return subset


# ============================================================================
# ClayPath
# ============================================================================

class ClayPath:
    """
    String-method MFEP on a 2-D W(r, θ) free energy surface.

    Parameters
    ----------
    pmf2d : ClayPMF2D
        A ``ClayPMF2D`` instance that has been through ``run_wham_2d()``.
        Must have ``pmf_2d``, ``r_centers``, and ``theta_centers`` set.
    n_images : int
        Number of string images (including the two fixed endpoints).
        Default 60.
    nan_penalty : float
        kJ/mol value added to the local maximum for filling NaN (unsampled)
        bins before building the spline interpolator, so the string
        naturally avoids poorly-sampled regions.  Default 50.0.

    Attributes (set after run_string_method)
    ----------------------------------------
    r_path : ndarray  (n_images,) nm
    theta_path : ndarray  (n_images,) degrees
    pmf_path : ndarray  (n_images,) kJ/mol
    arc_length : ndarray  (n_images,) normalised cumulative arc-length
    converged : bool
    n_iter : int
    final_disp : float   max image displacement on last iteration (normalised)
    """

    K_B = 8.314462618e-3  # kJ mol⁻¹ K⁻¹

    def __init__(self, pmf2d, n_images=60, nan_penalty=50.0):
        if not _SCIPY_AVAILABLE:
            raise ImportError(
                "scipy is required for ClayPath.  "
                "Install it with:  pip install scipy"
            )
        if pmf2d.pmf_2d is None:
            raise RuntimeError(
                "pmf2d.pmf_2d is None — call run_wham_2d() on the "
                "ClayPMF2D object first."
            )

        self.pmf2d       = pmf2d
        self.n_images    = int(n_images)
        self.nan_penalty = float(nan_penalty)

        # Axis arrays
        self.r_centers     = np.asarray(pmf2d.r_centers,     dtype=float)
        self.theta_centers = np.asarray(pmf2d.theta_centers, dtype=float)

        # Normalisation bounds (used to map both axes to [0, 1])
        self._r_lo    = float(self.r_centers[0])
        self._r_hi    = float(self.r_centers[-1])
        self._t_lo    = float(self.theta_centers[0])
        self._t_hi    = float(self.theta_centers[-1])
        self._r_range = max(self._r_hi - self._r_lo, 1e-15)
        self._t_range = max(self._t_hi - self._t_lo, 1e-15)

        # Build spline interpolator
        self._spline = self._build_spline(pmf2d.pmf_2d)

        # Endpoint storage
        self.r_start     = None
        self.theta_start = None
        self.r_end       = None
        self.theta_end   = None

        # Results (set by run_string_method)
        self.r_path     = None     # (n_images,) nm
        self.theta_path = None     # (n_images,) degrees
        self.pmf_path   = None     # (n_images,) kJ/mol
        self.arc_length = None     # (n_images,) normalised cumulative
        self.converged  = False
        self.n_iter     = 0
        self.final_disp = np.nan

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _build_spline(self, pmf_2d):
        """Construct the 2-D spline; NaN cells filled with large penalty."""
        pmf = np.array(pmf_2d, dtype=float)
        nan_mask = ~np.isfinite(pmf)
        if nan_mask.any():
            fill = float(np.nanmax(pmf)) + self.nan_penalty
            pmf[nan_mask] = fill
        return RectBivariateSpline(
            self.r_centers, self.theta_centers, pmf, kx=3, ky=3
        )

    def _to_norm(self, r, theta):
        """Convert physical (r, θ) to normalised (u, v) ∈ [0, 1]."""
        u = (np.asarray(r, dtype=float) - self._r_lo) / self._r_range
        v = (np.asarray(theta, dtype=float) - self._t_lo) / self._t_range
        return u, v

    def _from_norm(self, u, v):
        """Convert normalised (u, v) back to physical (r, θ)."""
        r     = np.asarray(u, dtype=float) * self._r_range + self._r_lo
        theta = np.asarray(v, dtype=float) * self._t_range + self._t_lo
        return r, theta

    def _reparameterise(self, u, v):
        """
        Re-interpolate (u, v) so images are equally spaced in normalised
        arc-length.  Endpoints are preserved exactly.
        """
        du = np.diff(u)
        dv = np.diff(v)
        ds = np.sqrt(du ** 2 + dv ** 2)
        s  = np.concatenate([[0.0], np.cumsum(ds)])
        s_total = s[-1]
        if s_total < 1e-15:
            return u.copy(), v.copy()
        s_unif = np.linspace(0.0, s_total, len(u))
        u_new  = np.interp(s_unif, s, u)
        v_new  = np.interp(s_unif, s, v)
        # Lock endpoints exactly to avoid drift from np.interp
        u_new[0],  v_new[0]  = u[0],  v[0]
        u_new[-1], v_new[-1] = u[-1], v[-1]
        return u_new, v_new

    def _norm_arc_length(self, u, v):
        """Cumulative normalised arc-length array (first entry = 0)."""
        du = np.diff(u)
        dv = np.diff(v)
        ds = np.sqrt(du ** 2 + dv ** 2)
        return np.concatenate([[0.0], np.cumsum(ds)])

    # ------------------------------------------------------------------ #
    # Minimum detection                                                    #
    # ------------------------------------------------------------------ #

    def find_minima(self, n_candidates=10):
        """
        Locate local minima in the 2-D PMF.

        Uses a 3 × 3 minimum filter to identify grid points that are lower
        than all 8 neighbours.

        Parameters
        ----------
        n_candidates : int
            Maximum number of minima to return.  Default 10.

        Returns
        -------
        list of dict
            Each entry has keys ``'r'``, ``'theta'``, ``'pmf'``,
            ``'ir'`` (r-bin index), ``'it'`` (θ-bin index).
            Sorted by PMF value (deepest first).
        """
        pmf_raw  = self.pmf2d.pmf_2d.copy()
        pmf_fill = np.where(np.isfinite(pmf_raw),
                            pmf_raw,
                            float(np.nanmax(pmf_raw)) + 100.0)

        local_min = (pmf_fill == minimum_filter(pmf_fill, size=3,
                                                mode='nearest'))
        local_min &= np.isfinite(pmf_raw)

        idx = np.argwhere(local_min)
        if len(idx) == 0:
            return []

        vals  = pmf_raw[idx[:, 0], idx[:, 1]]
        order = np.argsort(vals)
        idx   = idx[order]
        vals  = vals[order]

        out = []
        for k in range(min(n_candidates, len(idx))):
            ir, it = int(idx[k, 0]), int(idx[k, 1])
            out.append({
                'r':     float(self.r_centers[ir]),
                'theta': float(self.theta_centers[it]),
                'pmf':   float(vals[k]),
                'ir':    ir,
                'it':    it,
            })
        return out

    # ------------------------------------------------------------------ #
    # Endpoint setup                                                       #
    # ------------------------------------------------------------------ #

    def set_endpoints(self, r_start, theta_start, r_end, theta_end):
        """
        Set the two fixed endpoints of the MFEP search and initialise the
        string as a straight line between them.

        Parameters are clamped to the PMF grid boundaries automatically.

        Parameters
        ----------
        r_start, theta_start : float
            Start point (nm, degrees).  Typically the bulk position.
        r_end, theta_end : float
            End point (nm, degrees).  Typically the adsorption minimum.
        """
        r_start     = float(np.clip(r_start,     self._r_lo, self._r_hi))
        theta_start = float(np.clip(theta_start, self._t_lo, self._t_hi))
        r_end       = float(np.clip(r_end,       self._r_lo, self._r_hi))
        theta_end   = float(np.clip(theta_end,   self._t_lo, self._t_hi))

        self.r_start     = r_start
        self.theta_start = theta_start
        self.r_end       = r_end
        self.theta_end   = theta_end

        # Straight-line initial guess
        self.r_path     = np.linspace(r_start,     r_end,       self.n_images)
        self.theta_path = np.linspace(theta_start, theta_end,   self.n_images)
        self.pmf_path   = None
        self.arc_length = None
        self.converged  = False
        self.n_iter     = 0
        self.final_disp = np.nan

    def auto_endpoints(self, mode='adsorption'):
        """
        Automatically determine MFEP endpoints from the 2-D PMF topology.

        Parameters
        ----------
        mode : str
            ``'adsorption'`` (default) — start = outermost r-row minimum,
            end = global PMF minimum (deepest adsorption site).

            ``'minima'`` — start = global minimum, end = second deepest
            local minimum.  Useful for barrier-crossing paths between two
            adsorption states.

        Returns
        -------
        (r_start, theta_start, r_end, theta_end) : tuple of float

        Also calls ``set_endpoints()`` internally.
        """
        minima = self.find_minima(n_candidates=5)
        if len(minima) == 0:
            raise RuntimeError(
                "No local minima found in the 2-D PMF.  "
                "Check that run_wham_2d() produced a valid PMF."
            )

        if mode == 'minima':
            if len(minima) < 2:
                raise RuntimeError(
                    "Fewer than 2 local minima found — "
                    "use mode='adsorption' instead."
                )
            r_start     = minima[0]['r']
            theta_start = minima[0]['theta']
            r_end       = minima[1]['r']
            theta_end   = minima[1]['theta']

        else:  # 'adsorption'
            # End: deepest 2-D minimum (adsorbed state)
            r_end     = minima[0]['r']
            theta_end = minima[0]['theta']

            # Start: row with the smallest r value = bulk.
            # Bulk is at small r (r_centers[0] when ascending, r_centers[-1]
            # when descending).  Scan outward from the minimum-r end to find
            # the first row with at least one finite PMF value.
            _r_arr  = self.pmf2d.r_centers
            _n_rows = self.pmf2d.pmf_2d.shape[0]
            if float(_r_arr[0]) <= float(_r_arr[-1]):
                # ascending r: bulk = index 0, scan forward
                _scan = range(0, _n_rows)
            else:
                # descending r: bulk = index -1, scan backward
                _scan = range(-1, -_n_rows - 1, -1)

            bulk_row = None
            for _row_idx in _scan:
                _candidate = self.pmf2d.pmf_2d[_row_idx, :]
                if not np.all(np.isnan(_candidate)):
                    bulk_row = _candidate
                    _r_bulk  = float(self.pmf2d.r_centers[_row_idx])
                    break
            if bulk_row is None:
                raise RuntimeError(
                    "auto_endpoints: entire pmf_2d grid is NaN — "
                    "run run_wham_2d() before calling auto_endpoints()."
                )
            it_bulk     = int(np.nanargmin(bulk_row))
            r_start     = _r_bulk
            theta_start = float(self.theta_centers[it_bulk])

        self.set_endpoints(r_start, theta_start, r_end, theta_end)
        return r_start, theta_start, r_end, theta_end

    # ------------------------------------------------------------------ #
    # String method                                                        #
    # ------------------------------------------------------------------ #

    def run_string_method(self,
                          step_size=0.02,
                          max_iter=3000,
                          tol=1e-5,
                          verbose=True):
        """
        Run the simplified string method to find the MFEP.

        The string is evolved in normalised coordinate space
        ``(u, v) = (r/r_range, θ/θ_range) ∈ [0,1]²`` so that both axes
        contribute equally to arc-length.  At each iteration:

          1. Compute ∇W at every image via the cubic spline.
          2. Convert ∇W to normalised-space units and take a step of size
             *step_size* along the **unit** gradient vector (interior images
             only; endpoints are fixed).
          3. Re-parameterise the string to equal arc-length spacing.

        Parameters
        ----------
        step_size : float
            Step size in normalised units.  Both axes span [0, 1], so a
            step of 0.02 corresponds to 2 % of each axis's range per
            iteration.  Default 0.02.
        max_iter : int
            Maximum number of iterations.  Default 3000.
        tol : float
            Convergence threshold: maximum displacement of any interior
            image (in normalised units) on the last iteration.
            Default 1e-5.
        verbose : bool
            Print progress messages.  Default True.

        Returns
        -------
        r_path : ndarray  (n_images,) nm
        theta_path : ndarray  (n_images,) degrees

        Raises
        ------
        RuntimeError
            If ``set_endpoints()`` or ``auto_endpoints()`` has not been
            called first.
        """
        if self.r_path is None:
            raise RuntimeError(
                "Call set_endpoints() or auto_endpoints() before running "
                "the string method."
            )

        # Normalise initial path
        u, v = self._to_norm(self.r_path, self.theta_path)

        if verbose:
            print(
                f"String method: {self.n_images} images, "
                f"step_size={step_size}, tol={tol}, max_iter={max_iter}\n"
                f"  Start: r={self.r_start:.3f} nm, θ={self.theta_start:.1f}°\n"
                f"  End:   r={self.r_end:.3f} nm, θ={self.theta_end:.1f}°"
            )

        disp = np.nan
        for it in range(max_iter):
            r_now, theta_now = self._from_norm(u, v)

            # ── Gradient in physical space ──────────────────────────
            # dW/dr  [kJ mol⁻¹ nm⁻¹]   and   dW/dθ  [kJ mol⁻¹ deg⁻¹]
            g_r = self._spline.ev(r_now, theta_now, dx=1, dy=0)
            g_t = self._spline.ev(r_now, theta_now, dx=0, dy=1)

            # Convert to normalised-space gradient
            # u = r / r_range  →  dW/du = (dW/dr) * r_range
            # v = θ / θ_range  →  dW/dv = (dW/dθ) * θ_range
            g_u = g_r * self._r_range   # kJ/mol per normalised-r unit
            g_v = g_t * self._t_range   # kJ/mol per normalised-θ unit

            # Unit gradient in (u, v) space
            mag    = np.sqrt(g_u ** 2 + g_v ** 2)
            mag    = np.maximum(mag, 1e-10)
            g_u_hat = g_u / mag
            g_v_hat = g_v / mag

            # ── Gradient-descent step (interior images only) ─────────
            u_new = u.copy()
            v_new = v.copy()
            u_new[1:-1] = u[1:-1] - step_size * g_u_hat[1:-1]
            v_new[1:-1] = v[1:-1] - step_size * g_v_hat[1:-1]

            # Clamp interior images to valid grid range [0, 1]
            u_new[1:-1] = np.clip(u_new[1:-1], 0.0, 1.0)
            v_new[1:-1] = np.clip(v_new[1:-1], 0.0, 1.0)

            # ── Re-parameterise to equal arc-length ──────────────────
            u_new, v_new = self._reparameterise(u_new, v_new)

            # ── Convergence check ────────────────────────────────────
            disp = float(np.max(np.sqrt(
                (u_new[1:-1] - u[1:-1]) ** 2
                + (v_new[1:-1] - v[1:-1]) ** 2
            )))

            u, v = u_new, v_new

            if verbose and (it + 1) % 500 == 0:
                print(f"  iter {it + 1:5d}: max disp = {disp:.2e}")

            if disp < tol:
                self.converged  = True
                self.n_iter     = it + 1
                self.final_disp = disp
                if verbose:
                    print(
                        f"  Converged after {it + 1} iterations "
                        f"(max disp = {disp:.2e})"
                    )
                break
        else:
            self.n_iter     = max_iter
            self.final_disp = disp
            warnings.warn(
                f"String method did not converge after {max_iter} iterations "
                f"(final max disp = {disp:.2e}).  "
                "The path may not be the true MFEP — try increasing max_iter "
                "or reducing step_size.",
                RuntimeWarning,
                stacklevel=2,
            )
            if verbose:
                print(
                    f"  Did not converge after {max_iter} iterations "
                    f"(max disp = {disp:.2e})"
                )

        # ── Store results in physical coordinates ────────────────────
        self.r_path, self.theta_path = self._from_norm(u, v)
        self.pmf_path   = self._spline.ev(self.r_path, self.theta_path)
        self.arc_length = self._norm_arc_length(u, v)

        return self.r_path, self.theta_path

    # ------------------------------------------------------------------ #
    # Analysis                                                             #
    # ------------------------------------------------------------------ #

    def saddle_point(self):
        """
        Return the highest-energy point along the converged MFEP.

        Returns
        -------
        dict  with keys ``'r'`` (nm), ``'theta'`` (degrees),
              ``'pmf'`` (kJ/mol), ``'image_index'`` (int),
              ``'arc_length'`` (normalised).
        """
        self._require_path()
        idx = int(np.argmax(self.pmf_path))
        return {
            'r':           float(self.r_path[idx]),
            'theta':       float(self.theta_path[idx]),
            'pmf':         float(self.pmf_path[idx]),
            'image_index': idx,
            'arc_length':  float(self.arc_length[idx]),
        }

    def activation_energy(self):
        """
        Forward and reverse activation barriers along the MFEP.

        Returns
        -------
        dict
            ``'forward'``   : ΔG‡ from start to saddle (kJ/mol)
            ``'reverse'``   : ΔG‡ from end to saddle   (kJ/mol)
            ``'pmf_start'`` : PMF at start image        (kJ/mol)
            ``'pmf_end'``   : PMF at end image          (kJ/mol)
            ``'pmf_saddle'``: PMF at saddle             (kJ/mol)
        """
        self._require_path()
        pmf_start  = float(self.pmf_path[0])
        pmf_end    = float(self.pmf_path[-1])
        pmf_saddle = float(np.max(self.pmf_path))
        return {
            'forward':    pmf_saddle - pmf_start,
            'reverse':    pmf_saddle - pmf_end,
            'pmf_start':  pmf_start,
            'pmf_end':    pmf_end,
            'pmf_saddle': pmf_saddle,
        }

    def adsorption_energy(self):
        """
        Free energy change from start to end along the MFEP
        (PMF_end − PMF_start, in kJ/mol).  Negative = favourable adsorption.
        """
        self._require_path()
        return float(self.pmf_path[-1]) - float(self.pmf_path[0])

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def save(self, filepath):
        """
        Save the MFEP path and metadata to a compressed NumPy archive.

        Parameters
        ----------
        filepath : str
            Output ``.npz`` path (extension added if absent).
        """
        self._require_path()
        # pull z_clay_surface, T, pull_selection from pmf2d if available
        _p2d = self.pmf2d
        _z_surf        = float(getattr(_p2d, 'z_clay_surface', None) or np.nan)
        _T             = float(getattr(_p2d, 'T', None) or 298.15)
        _pull_sel_raw  = getattr(_p2d, 'pull_selection', None)
        _pull_sel      = str(_pull_sel_raw) if _pull_sel_raw is not None else 'both'
        np.savez_compressed(
            filepath,
            r_path        = self.r_path,
            theta_path    = self.theta_path,
            pmf_path      = self.pmf_path,
            arc_length    = self.arc_length,
            r_centers     = self.r_centers,
            theta_centers = self.theta_centers,
            # 0-d metadata arrays
            meta_n_images    = np.array(self.n_images),
            meta_converged   = np.array(self.converged),
            meta_n_iter      = np.array(self.n_iter),
            meta_final_disp  = np.array(self.final_disp),
            meta_r_start     = np.array(
                self.r_start if self.r_start is not None else np.nan),
            meta_theta_start = np.array(
                self.theta_start if self.theta_start is not None else np.nan),
            meta_r_end       = np.array(
                self.r_end if self.r_end is not None else np.nan),
            meta_theta_end   = np.array(
                self.theta_end if self.theta_end is not None else np.nan),
            meta_z_clay_surface = np.array(_z_surf),
            meta_T              = np.array(_T),
            meta_pull_selection = np.array(_pull_sel),
        )
        print(f"MFEP saved: {filepath}")

    @classmethod
    def load(cls, filepath):
        """
        Load a saved ClayPath from a ``.npz`` file.

        The original ``pmf2d`` object is **not** restored (set to None).
        The spline is also not rebuilt; call ``_rebuild_spline_from_grid()``
        if you need to re-run the string method from a loaded file.

        Parameters
        ----------
        filepath : str

        Returns
        -------
        ClayPath instance
        """
        data = np.load(filepath, allow_pickle=True)

        def _s(key):
            v = data[key]
            return v.item() if v.ndim == 0 else v

        inst = object.__new__(cls)
        inst.n_images     = int(_s('meta_n_images'))
        inst.nan_penalty  = 50.0
        inst.converged    = bool(_s('meta_converged'))
        inst.n_iter       = int(_s('meta_n_iter'))
        inst.final_disp   = float(_s('meta_final_disp'))
        inst.r_start      = float(_s('meta_r_start'))
        inst.theta_start  = float(_s('meta_theta_start'))
        inst.r_end        = float(_s('meta_r_end'))
        inst.theta_end    = float(_s('meta_theta_end'))

        inst.r_path        = data['r_path'].copy()
        inst.theta_path    = data['theta_path'].copy()
        inst.pmf_path      = data['pmf_path'].copy()
        inst.arc_length    = data['arc_length'].copy()
        inst.r_centers     = data['r_centers'].copy()
        inst.theta_centers = data['theta_centers'].copy()
        # optional fields added in later versions
        _zs = float(_s('meta_z_clay_surface')) if 'meta_z_clay_surface' in data else np.nan
        inst.z_clay_surface  = None if np.isnan(_zs) else _zs
        inst.T               = float(_s('meta_T')) if 'meta_T' in data else 298.15
        inst.pull_selection  = str(_s('meta_pull_selection')) if 'meta_pull_selection' in data else 'both'

        inst._r_lo    = float(inst.r_centers[0])
        inst._r_hi    = float(inst.r_centers[-1])
        inst._t_lo    = float(inst.theta_centers[0])
        inst._t_hi    = float(inst.theta_centers[-1])
        inst._r_range = max(inst._r_hi - inst._r_lo, 1e-15)
        inst._t_range = max(inst._t_hi - inst._t_lo, 1e-15)

        # pmf2d / spline not available from file alone
        inst.pmf2d   = None
        inst._spline = None
        return inst

    # ------------------------------------------------------------------ #
    # Reporting                                                            #
    # ------------------------------------------------------------------ #

    def print_summary(self):
        """Print a concise summary of the MFEP results."""
        self._require_path()
        ae  = self.activation_energy()
        sad = self.saddle_point()
        ads = self.adsorption_energy()

        print("=" * 56)
        print("  ClayPath  –  MFEP Summary")
        print("=" * 56)
        print(f"  Images           : {self.n_images}")
        print(f"  Converged        : {self.converged}  "
              f"(iter={self.n_iter}, disp={self.final_disp:.2e})")
        print(f"  Start            : r={self.r_start:.3f} nm, "
              f"θ={self.theta_start:.1f}°, "
              f"W={ae['pmf_start']:+.2f} kJ/mol")
        print(f"  End              : r={self.r_end:.3f} nm, "
              f"θ={self.theta_end:.1f}°, "
              f"W={ae['pmf_end']:+.2f} kJ/mol")
        print(f"  Saddle point     : r={sad['r']:.3f} nm, "
              f"θ={sad['theta']:.1f}°, "
              f"W={ae['pmf_saddle']:+.2f} kJ/mol")
        print(f"  ΔG‡ forward      : {ae['forward']:+.2f} kJ/mol")
        print(f"  ΔG‡ reverse      : {ae['reverse']:+.2f} kJ/mol")
        print(f"  ΔG_ads (end-start): {ads:+.2f} kJ/mol")
        print("=" * 56)

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _require_path(self):
        if self.pmf_path is None:
            raise RuntimeError(
                "No MFEP path available.  "
                "Run run_string_method() first."
            )

    # ------------------------------------------------------------------ #
    # Smoke test                                                           #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _smoke_test():
        """
        Self-contained smoke test on a synthetic 2-D double-well PMF.

        Potential: W(r, θ) = 4(r-1.0)² + 0.01(θ-45)² − 10·exp(−20(r-0.4)² − 0.003(θ-20)²)
        Grid: r ∈ [0, 1.8] nm (50 bins), θ ∈ [0°, 90°] (36 bins)

        Expected: string method should converge and produce a path from
        the bulk region to the adsorption minimum near (0.4 nm, 20°).
        """
        from types import SimpleNamespace

        n_r, n_theta = 50, 36
        r_c = np.linspace(0.05, 1.75, n_r)
        t_c = np.linspace(1.25, 88.75, n_theta)

        R, T = np.meshgrid(r_c, t_c, indexing='ij')
        pmf_2d = (
            4.0 * (R - 1.0) ** 2
            + 0.01 * (T - 45.0) ** 2
            - 10.0 * np.exp(-20.0 * (R - 0.4) ** 2 - 0.003 * (T - 20.0) ** 2)
        )

        mock = SimpleNamespace(
            pmf_2d        = pmf_2d,
            r_centers     = r_c,
            theta_centers = t_c,
        )

        cp = ClayPath(mock, n_images=40, nan_penalty=20.0)

        # Test auto-endpoints
        r_s, t_s, r_e, t_e = cp.auto_endpoints(mode='adsorption')
        assert r_s > r_e, "Start should be further from clay than end"

        # Run string method (relaxed tol for speed)
        r_path, theta_path = cp.run_string_method(
            step_size=0.03, max_iter=1000, tol=1e-4, verbose=False
        )

        assert r_path.shape == (40,),  "r_path shape mismatch"
        assert theta_path.shape == (40,), "theta_path shape mismatch"
        assert cp.pmf_path is not None, "pmf_path not set"
        assert cp.arc_length.shape == (40,), "arc_length shape mismatch"

        # Saddle / activation
        sad = cp.saddle_point()
        ae  = cp.activation_energy()
        assert ae['forward'] >= 0.0, "Forward barrier should be non-negative"

        # save / load round-trip
        with tempfile.TemporaryDirectory() as td:
            fpath = os.path.join(td, 'test_path')
            cp.save(fpath)
            cp2 = ClayPath.load(fpath + '.npz')
            assert np.allclose(cp.r_path,   cp2.r_path),   "r_path mismatch after load"
            assert np.allclose(cp.pmf_path, cp2.pmf_path), "pmf_path mismatch after load"

        print("Smoke test: PASS ")


# ============================================================================
# ClayKd — Dissociation constant from MFEP
# ============================================================================

class ClayKd:
    """
    Compute the standard binding free energy (ΔG°) and dissociation constant
    (Kd) for a molecule binding to a clay surface, from a 1-D MFEP produced
    by ClayPath.

    PATH CONVENTION (hard-coded):
        index 0   →  BULK   (large r, W ≈ 0 kJ/mol)
        index -1  →  SURFACE (small r, W negative)
        r[0] > r[-1]  (r decreases along the path)

    Two methods are implemented:

    **Endpoint method** (quick estimate)::

        ΔG°_ep  = W_surface - W_bulk          [kJ/mol]
        Kd_ep   = exp(ΔG°_ep / RT) × 1 M     [M]

    **Partition-function method** (Roux 2004, Biophys J 86:1087)::

        I_bound = ∫_{r_surface}^{r_saddle} exp(−W(r)/kT) dr   [nm]
        Kd_pf   = 1 / (c° × I_bound)                           [M]
        ΔG°_pf  = −RT ln(c° × I_bound)                         [kJ/mol]

    where r_saddle is the transition state (maximum PMF), and
    c° = 0.6022 nm⁻³ is the standard concentration (1 M in molecular units).

    Parameters
    ----------
    clay_path : ClayPath
        A ``ClayPath`` instance after ``run_string_method()`` has been called.
        Must satisfy r_path[0] > r_path[-1] (bulk at start, surface at end).
    T : float
        Temperature in Kelvin.  Default 298.15 K.
    c_standard : float or None
        Standard concentration in nm⁻³.  None → 0.6022 nm⁻³ (1 M).

    Usage
    -----
    >>> kd = ClayKd(clay_path)
    >>> results = kd.compute()
    >>> kd.summary()
    >>> kd.compare_with_experiment(Kd_exp_M=1e-5)
    >>> kd.bootstrap_uncertainty(n_bootstrap=200)
    """

    _K_B   = 8.314462618e-3   # kJ mol⁻¹ K⁻¹
    _C_STD = 0.6022           # nm⁻³  (1 M = N_A × 10⁻³ mol/nm³)

    # ------------------------------------------------------------------
    def __init__(self, clay_path, T=298.15, c_standard=None):
        if clay_path.pmf_path is None:
            raise RuntimeError(
                "clay_path.pmf_path is None — call run_string_method() first."
            )
        self.cp    = clay_path
        self.T     = float(T)
        self.c_std = float(c_standard) if c_standard is not None else self._C_STD

        self.r_raw = np.asarray(clay_path.r_path,   dtype=float)
        self.w_raw = np.asarray(clay_path.pmf_path, dtype=float)

        self._validate_convention()

        self._results  = None
        self.r         = None     # working copy (set during compute)
        self.pmf_ref   = None     # zero-referenced PMF
        self.bulk_mean = None     # mean W subtracted during referencing

    # ------------------------------------------------------------------
    def _validate_convention(self):
        """Warn if the path does not follow bulk→surface convention."""
        r = self.r_raw
        w = self.w_raw
        if len(r) >= 2 and r[0] <= r[-1]:
            warnings.warn(
                f"r_path: r[0]={r[0]:.3f} nm, r[-1]={r[-1]:.3f} nm. "
                "Convention expects r[0] > r[-1] (bulk at start, surface at end). "
                "Consider reversing: r = r[::-1], w = w[::-1]",
                RuntimeWarning, stacklevel=3,
            )
        if len(w) > 0 and w[-1] > 0:
            warnings.warn(
                f"PMF at last image W[-1]={w[-1]:.2f} kJ/mol is positive. "
                "Convention expects the surface end to be the adsorption well "
                "(negative). Check zero-referencing.",
                RuntimeWarning, stacklevel=3,
            )

    # ------------------------------------------------------------------
    def _zero_reference_to_bulk(self, n_bulk_points=5):
        """
        Zero-reference the PMF by subtracting the mean over the first
        ``n_bulk_points`` images (the bulk plateau).

        Sets ``self.pmf_ref``, ``self.r``, and ``self.bulk_mean``.
        """
        n_pts = max(1, min(int(n_bulk_points), len(self.w_raw)))
        self.bulk_mean = float(np.mean(self.w_raw[:n_pts]))
        self.pmf_ref   = self.w_raw - self.bulk_mean
        self.r         = self.r_raw.copy()

    # ------------------------------------------------------------------
    def _zero_reference_regression(self, n_bulk_points=10, verbose=False):
        """
        Zero-reference the PMF using a linear regression fit to the bulk
        plateau instead of a simple mean.

        Fits  W ≈ slope·r + intercept  over the first ``n_bulk_points``
        images (bulk region, large r) and evaluates the fitted line at the
        outermost bulk point (``r_raw[0]``) to obtain a noise-averaged
        estimate of the asymptotic PMF value.  That estimate is then
        subtracted as a constant shift — leaving the shape of the PMF
        intact while correcting for single-point noise at the boundary.

        Sets ``self.pmf_ref``, ``self.r``, ``self.bulk_mean``, and
        ``self._bulk_regression`` (diagnostic dict).

        Diagnostic keys
        ---------------
        slope_kJ_per_nm, intercept_kJ, r_ref_nm, w_ref_kJ,
        w_mean_kJ (raw mean for comparison), n_points, r_squared, rmse_kJ
        """
        n_pts = max(2, min(int(n_bulk_points), len(self.w_raw)))
        r_bulk = self.r_raw[:n_pts]
        w_bulk = self.w_raw[:n_pts]

        # Ordinary least-squares: [r, 1] · [slope, intercept]ᵀ = w
        A = np.column_stack([r_bulk, np.ones(n_pts)])
        coeff, _, _, _ = np.linalg.lstsq(A, w_bulk, rcond=None)
        slope = float(coeff[0])
        intercept = float(coeff[1])

        # Reference: evaluate fitted line at outermost bulk point
        r_ref = float(self.r_raw[0])
        w_ref = slope * r_ref + intercept

        # Diagnostics
        w_fit  = slope * r_bulk + intercept
        ss_res = float(np.sum((w_bulk - w_fit) ** 2))
        ss_tot = float(np.sum((w_bulk - float(np.mean(w_bulk))) ** 2))
        r_sq   = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0
        rmse   = float(np.sqrt(ss_res / n_pts))

        self.bulk_mean = float(w_ref)
        self.pmf_ref   = self.w_raw - self.bulk_mean
        self.r         = self.r_raw.copy()
        self._bulk_regression = dict(
            slope_kJ_per_nm=slope,
            intercept_kJ=intercept,
            r_ref_nm=r_ref,
            w_ref_kJ=float(w_ref),
            w_mean_kJ=float(np.mean(w_bulk)),
            n_points=n_pts,
            r_squared=r_sq,
            rmse_kJ=rmse,
        )

        if verbose:
            _delta = float(w_ref) - float(np.mean(w_bulk))
            print(f"  [Bulk regression]  slope = {slope:+.4f} kJ/mol/nm, "
                  f"intercept = {intercept:+.3f} kJ/mol")
            print(f"  R\u00b2 = {r_sq:.4f},  RMSE = {rmse:.4f} kJ/mol,  "
                  f"n = {n_pts} points")
            print(f"  ref: W_fit(r={r_ref:.3f} nm) = {float(w_ref):+.3f} kJ/mol  "
                  f"(raw mean = {float(np.mean(w_bulk)):+.3f} kJ/mol, "
                  f"delta = {_delta:+.4f} kJ/mol)")

        return self._bulk_regression

    # ------------------------------------------------------------------
    def _find_saddle(self, r_saddle=None):
        """
        Locate the saddle (maximum PMF) along the path.

        Returns (saddle_idx, r_saddle_val, w_saddle_val).
        Warns if the saddle lands at a path endpoint (poor sampling).
        """
        if self.pmf_ref is None:
            raise RuntimeError("Call _zero_reference_to_bulk() first.")

        if r_saddle is None:
            idx = int(np.argmax(self.pmf_ref))
        else:
            idx = int(np.argmin(np.abs(self.r - float(r_saddle))))

        r_val = float(self.r[idx])
        w_val = float(self.pmf_ref[idx])

        if idx == 0:
            warnings.warn(
                f"Saddle is at the first image (r={r_val:.3f} nm). "
                "The barrier may not be sampled — extend the path further into bulk.",
                RuntimeWarning, stacklevel=3,
            )
        if idx == len(self.r) - 1:
            warnings.warn(
                f"Saddle is at the last image (r={r_val:.3f} nm). "
                "The desorption barrier may not be sampled.",
                RuntimeWarning, stacklevel=3,
            )
        return idx, r_val, w_val

    # ------------------------------------------------------------------
    def _split_path_at_saddle(self, saddle_idx):
        """
        Split the path at the saddle into bound and bulk segments.

        With path convention (bulk=start, surface=end, r decreasing):
            bound region = images[saddle_idx :]  (saddle → surface)
            bulk  region = images[: saddle_idx+1] (bulk → saddle)

        Each segment is reversed so that r increases before integration.

        Returns
        -------
        r_bound, w_bound, r_bulk, w_bulk : ndarray
            Each array has r strictly increasing (surface→saddle or
            saddle→bulk), ready for trapezoidal integration.
        """
        # Bound: saddle to surface (r decreasing → reverse for integration)
        r_bound = self.r[saddle_idx:][::-1]
        w_bound = self.pmf_ref[saddle_idx:][::-1]

        # Bulk: bulk to saddle (r decreasing → reverse for integration)
        r_bulk = self.r[:saddle_idx + 1][::-1]
        w_bulk = self.pmf_ref[:saddle_idx + 1][::-1]

        if len(r_bound) < 2:
            raise RuntimeError(
                f"Bound region contains only {len(r_bound)} image(s) "
                f"(saddle at image {saddle_idx}, path length {len(self.r)}). "
                "Verify that the MFEP has converged and the saddle lies "
                "well within the path."
            )
        return r_bound, w_bound, r_bulk, w_bulk

    # ------------------------------------------------------------------
    @staticmethod
    def _log_integral(r, w, RT):
        """
        Compute ∫ exp(−w(r)/RT) dr using log-domain arithmetic for
        numerical stability (avoids underflow at large positive barriers).

        Parameters
        ----------
        r : ndarray  — coordinates (nm), must be strictly increasing
        w : ndarray  — PMF values (kJ/mol)
        RT : float   — thermal energy (kJ/mol)

        Returns
        -------
        float  — ∫ exp(−w/RT) dr  (nm)
        """
        if len(r) < 2:
            return 0.0

        # Remove duplicate r values
        unique_mask = np.concatenate([[True], np.diff(r) > 1e-8])
        if not np.all(unique_mask):
            r = r[unique_mask]
            w = w[unique_mask]
            if len(r) < 2:
                return 0.0

        log_f     = -w / RT
        max_log_f = np.max(log_f)
        f_scaled  = np.exp(log_f - max_log_f)         # scale to O(1)
        dr        = np.diff(r)
        integral  = (np.sum(0.5 * (f_scaled[:-1] + f_scaled[1:]) * dr)
                     * np.exp(max_log_f))
        return float(integral)

    # ------------------------------------------------------------------
    def compute(self, r_saddle=None, n_bulk_points=5, verbose=True,
                use_regression=False):
        """
        Compute ΔG° and Kd from the MFEP.

        Parameters
        ----------
        r_saddle : float or None
            r-coordinate (nm) of the dividing surface.  None → auto-detect
            as the maximum-PMF image.
        n_bulk_points : int
            Number of leading images used for the zero reference.  Default 5.
            When ``use_regression=True`` this is also the regression window;
            using at least 8–10 points is recommended.
        verbose : bool
            Print step-by-step diagnostics.
        use_regression : bool
            If True, use a linear regression fit to the bulk plateau for the
            zero reference (``_zero_reference_regression``) instead of the
            simple mean (``_zero_reference_to_bulk``).
            The regression removes bias from a linearly drifting plateau.

        Returns
        -------
        dict with keys:
            dG_pf_kJ, Kd_pf_M, I_bound_nm, I_bulk_nm,
            dG_ep_kJ, Kd_ep_M,
            r_saddle_nm, w_saddle_kJ, dG_fwd_kJ, dG_rev_kJ,
            T_K, c_std_nm3, n_bound, n_bulk, n_total,
            w_bulk_kJ, w_surface_kJ, bulk_shift_kJ
        """
        def _log(msg):
            if verbose:
                print(msg)

        RT = self._K_B * self.T

        _log(f"\n{'='*56}")
        _log("  ClayKd: Computing binding free energy and Kd")
        _log(f"  T = {self.T:.2f} K   kT = {RT:.4f} kJ/mol   "
             f"c° = {self.c_std:.4f} nm⁻³")
        _log(f"{'='*56}")

        # Step 1 – zero-reference
        if use_regression:
            n_reg = max(n_bulk_points, 5)
            reg = self._zero_reference_regression(
                n_bulk_points=n_reg, verbose=False)
            _delta = reg['w_ref_kJ'] - reg['w_mean_kJ']
            _rsq = reg['r_squared']
            _log(f"  [1] Bulk ref (regression, n={n_reg}): "
                 f"slope = {reg['slope_kJ_per_nm']:+.4f} kJ/mol/nm, "
                 f"R\u00b2 = {_rsq:.4f}, "
                 f"shift = {self.bulk_mean:.3f} kJ/mol "
                 f"(\u0394 vs mean = {_delta:+.4f} kJ/mol)  "
                 f"(PMF range: {self.pmf_ref.min():.2f} \u2026 "
                 f"{self.pmf_ref.max():.2f} kJ/mol)")
        else:
            self._zero_reference_to_bulk(n_bulk_points=n_bulk_points)
            _log(f"  [1] Bulk ref: averaged {min(n_bulk_points, len(self.w_raw))} images, "
                 f"shift = {self.bulk_mean:.3f} kJ/mol  "
                 f"(PMF range: {self.pmf_ref.min():.2f} \u2026 "
                 f"{self.pmf_ref.max():.2f} kJ/mol)")

        # Step 2 – saddle
        saddle_idx, r_saddle_val, w_saddle_val = self._find_saddle(r_saddle)
        _log(f"  [2] Saddle: image {saddle_idx}, r = {r_saddle_val:.3f} nm, "
             f"W = {w_saddle_val:+.2f} kJ/mol")

        # Step 3 – split
        r_bound, w_bound, r_bulk, w_bulk_arr = self._split_path_at_saddle(saddle_idx)
        _log(f"  [3] Bound region: {len(r_bound)} images, "
             f"r ∈ [{r_bound.min():.3f}, {r_bound.max():.3f}] nm")
        _log(f"      Bulk  region: {len(r_bulk)} images, "
             f"r ∈ [{r_bulk.min():.3f}, {r_bulk.max():.3f}] nm")

        # Step 4 – integrals (log-domain)
        I_bound = self._log_integral(r_bound, w_bound, RT)
        I_bulk  = self._log_integral(r_bulk, w_bulk_arr, RT) if len(r_bulk) >= 2 else 0.0
        _log(f"  [4] I_bound = {I_bound:.6f} nm   I_bulk = {I_bulk:.6f} nm")

        if I_bound <= 0.0:
            raise RuntimeError(
                f"I_bound = {I_bound:.6f} nm ≤ 0. "
                "Verify that the PMF in the bound region is negative "
                "(favorable adsorption) after zero-referencing."
            )

        # Step 5 – Kd / ΔG° from partition function
        Kd_pf = 1.0 / (self.c_std * I_bound)
        dG_pf = -RT * np.log(self.c_std * I_bound)
        _log(f"  [5] PF:  ΔG° = {dG_pf:+.2f} kJ/mol   "
             f"Kd = {self._fmt_kd(Kd_pf)}")

        # Step 6 – endpoint estimate
        w_bulk_end    = float(self.pmf_ref[0])
        w_surface_end = float(self.pmf_ref[-1])
        dG_ep = w_surface_end - w_bulk_end
        Kd_ep = float(np.exp(dG_ep / RT))
        _log(f"  [6] EP:  W_bulk={w_bulk_end:+.2f}, W_surf={w_surface_end:+.2f}  "
             f"→ ΔG° = {dG_ep:+.2f} kJ/mol   Kd = {self._fmt_kd(Kd_ep)}")

        # Step 7 – activation barriers
        dG_fwd = w_saddle_val - w_bulk_end
        dG_rev = w_saddle_val - w_surface_end
        _log(f"  [7] Barriers: fwd = {dG_fwd:+.2f} kJ/mol   "
             f"rev = {dG_rev:+.2f} kJ/mol")

        self._results = dict(
            dG_pf_kJ=float(dG_pf),
            Kd_pf_M=float(Kd_pf),
            I_bound_nm=float(I_bound),
            I_bulk_nm=float(I_bulk),
            dG_ep_kJ=float(dG_ep),
            Kd_ep_M=float(Kd_ep),
            r_saddle_nm=float(r_saddle_val),
            w_saddle_kJ=float(w_saddle_val),
            dG_fwd_kJ=float(dG_fwd),
            dG_rev_kJ=float(dG_rev),
            T_K=self.T,
            c_std_nm3=self.c_std,
            n_bound=len(r_bound),
            n_bulk=len(r_bulk),
            n_total=len(self.r),
            w_bulk_kJ=w_bulk_end,
            w_surface_kJ=w_surface_end,
            bulk_shift_kJ=float(self.bulk_mean),
        )
        return self._results

    # ------------------------------------------------------------------
    @staticmethod
    def _fmt_kd(Kd_M):
        """Return Kd formatted in the most readable sub-unit."""
        if   Kd_M >= 1e-3:  return f"{Kd_M * 1e3:.2f} mM"
        elif Kd_M >= 1e-6:  return f"{Kd_M * 1e6:.2f} \u03bcM"
        elif Kd_M >= 1e-9:  return f"{Kd_M * 1e9:.2f} nM"
        elif Kd_M >= 1e-12: return f"{Kd_M * 1e12:.2f} pM"
        else:                return f"{Kd_M:.3e} M"

    # ------------------------------------------------------------------
    def summary(self):
        """Print a formatted summary of all computed quantities."""
        if self._results is None:
            self.compute()
        res = self._results
        RT  = self._K_B * res['T_K']
        sep = "\u2500" * 58

        print(sep)
        print("  ClayKd \u2014 Binding Free Energy & Dissociation Constant")
        print(f"  Convention: bulk start (r={self.r[0]:.2f} nm) "
              f"\u2192 surface end (r={self.r[-1]:.2f} nm)")
        print(sep)

        print(f"  Simulation conditions")
        print(f"    Temperature          : {res['T_K']:.2f} K  "
              f"(kT = {RT:.4f} kJ/mol)")
        print(f"    c\u00b0                   : {res['c_std_nm3']:.4f} nm\u207b\u00b3  "
              f"({res['c_std_nm3'] / self._C_STD:.2f} \u00d7 1 M)")
        print(f"    Path images          : {res['n_total']} total  "
              f"({res['n_bound']} bound / {res['n_bulk']} bulk)")
        print(f"    Bulk shift applied   : {res['bulk_shift_kJ']:+.3f} kJ/mol")

        print(sep)
        print(f"  Transition state (saddle)")
        print(f"    r_saddle             : {res['r_saddle_nm']:.3f} nm")
        print(f"    W_saddle             : {res['w_saddle_kJ']:+.2f} kJ/mol")
        print(f"    \u0394G\u2021 forward            : {res['dG_fwd_kJ']:+.2f} kJ/mol  (bulk \u2192 TS)")
        print(f"    \u0394G\u2021 reverse            : {res['dG_rev_kJ']:+.2f} kJ/mol  (well \u2192 TS)")

        print(sep)
        print("  Partition-function method  (Roux 2004, Biophys J 86:1087)")
        print(f"    I_bound              : {res['I_bound_nm']:.6f} nm")
        print(f"    c\u00b0 \u00d7 I_bound          : {res['c_std_nm3'] * res['I_bound_nm']:.6f}")
        print(f"    \u0394G\u00b0_bind             : {res['dG_pf_kJ']:+.2f} kJ/mol")
        print(f"    Kd                   : {self._fmt_kd(res['Kd_pf_M'])}"
              f"   ({res['Kd_pf_M']:.3e} M)")

        print(sep)
        print("  Endpoint method  (\u0394G = W_surface \u2212 W_bulk)")
        print(f"    W_bulk               : {res['w_bulk_kJ']:+.2f} kJ/mol")
        print(f"    W_surface            : {res['w_surface_kJ']:+.2f} kJ/mol")
        print(f"    \u0394G\u00b0_bind             : {res['dG_ep_kJ']:+.2f} kJ/mol")
        print(f"    Kd                   : {self._fmt_kd(res['Kd_ep_M'])}"
              f"   ({res['Kd_ep_M']:.3e} M)")

        print(sep)
        ratio = (res['Kd_pf_M'] / res['Kd_ep_M']
                 if res['Kd_ep_M'] != 0 else float('inf'))
        flag  = "\u2713 good" if 0.1 < ratio < 10.0 else "\u26a0 large discrepancy"
        print(f"  Consistency  PF/EP Kd ratio: {ratio:.2f}  \u2192  {flag}")
        print(sep)

    # ------------------------------------------------------------------
    def compare_with_experiment(self, Kd_exp_M, temperature=None,
                                verbose=True):
        """
        Compare computed Kd with an experimental value.

        Parameters
        ----------
        Kd_exp_M : float
            Experimental dissociation constant (Molar).
        temperature : float or None
            Temperature of the experiment (K).  None → uses simulation T.
        verbose : bool
            Print the comparison table.

        Returns
        -------
        dict
            Comparison metrics (ΔΔG°, Kd ratios, within-factor flags).
        """
        if self._results is None:
            self.compute(verbose=False)

        T_exp  = float(temperature) if temperature is not None else self.T
        RT_exp = self._K_B * T_exp
        dG_exp = -RT_exp * np.log(float(Kd_exp_M))

        res = self._results
        dG_diff_pf = res['dG_pf_kJ'] - dG_exp
        dG_diff_ep = res['dG_ep_kJ'] - dG_exp

        ratio_pf = (max(res['Kd_pf_M'], Kd_exp_M)
                    / min(res['Kd_pf_M'], Kd_exp_M))
        ratio_ep = (max(res['Kd_ep_M'], Kd_exp_M)
                    / min(res['Kd_ep_M'], Kd_exp_M))

        out = dict(
            Kd_exp_M=Kd_exp_M,
            dG_exp_kJ=dG_exp,
            T_exp_K=T_exp,
            dG_diff_pf_kJ=dG_diff_pf,
            dG_diff_ep_kJ=dG_diff_ep,
            ratio_pf=ratio_pf,
            ratio_ep=ratio_ep,
            within_factor_2_pf=ratio_pf  < 2.0,
            within_factor_10_pf=ratio_pf < 10.0,
            within_factor_2_ep=ratio_ep  < 2.0,
            within_factor_10_ep=ratio_ep < 10.0,
        )

        if verbose:
            sep = "\u2500" * 58
            print(sep)
            print("  Comparison with experimental data")
            print(sep)
            print(f"  Experiment")
            print(f"    T                    : {T_exp:.2f} K")
            print(f"    Kd_exp               : {self._fmt_kd(Kd_exp_M)}")
            print(f"    \u0394G\u00b0_exp             : {dG_exp:+.2f} kJ/mol")
            print(sep)
            for label, dG_sim, ratio in (
                ("Partition-function", res['dG_pf_kJ'], ratio_pf),
                ("Endpoint",          res['dG_ep_kJ'], ratio_ep),
            ):
                flag = ("\u2713 within 2\u00d7" if ratio < 2.0 else
                        "\u2713 within 10\u00d7" if ratio < 10.0 else
                        "\u26a0 outside 10\u00d7")
                print(f"  {label}")
                print(f"    \u0394\u0394G\u00b0                 : {dG_sim - dG_exp:+.2f} kJ/mol")
                print(f"    Kd ratio             : {ratio:.1f}\u00d7  {flag}")
            print(sep)

        return out

    # ------------------------------------------------------------------
    def bootstrap_uncertainty(self, n_bootstrap=200, r_saddle=None,
                              n_bulk_points=5, verbose=True):
        """
        Estimate Kd / ΔG° uncertainty by bootstrap resampling of MFEP images.

        Images are resampled with replacement and sorted by descending r
        (preserving bulk→surface ordering) before each calculation.
        This gives a measure of sensitivity to individual path images.

        Parameters
        ----------
        n_bootstrap : int
            Number of bootstrap resamples.  Default 200.
        r_saddle : float or None
            Saddle r (nm); None → auto-detect per resample.
        n_bulk_points : int
            Bulk averaging points for zero-reference.
        verbose : bool
            Print progress and summary.

        Returns
        -------
        dict
            Keys: ``{quantity}_mean``, ``{quantity}_std``,
            ``{quantity}_ci95_lower``, ``{quantity}_ci95_upper``
            for each of dG_pf_kJ, Kd_pf_M, I_bound_nm,
            dG_ep_kJ, Kd_ep_M, r_saddle_nm, dG_fwd_kJ, dG_rev_kJ.
        """
        if verbose:
            print(f"\n  Bootstrap uncertainty  (n = {n_bootstrap})...")

        keys = ('dG_pf_kJ', 'Kd_pf_M', 'I_bound_nm',
                'dG_ep_kJ', 'Kd_ep_M', 'r_saddle_nm',
                'dG_fwd_kJ', 'dG_rev_kJ')
        boot = {k: [] for k in keys}

        r_orig = self.r_raw.copy()
        w_orig = self.w_raw.copy()

        for i in range(n_bootstrap):
            if verbose and (i + 1) % 50 == 0:
                print(f"    {i+1}/{n_bootstrap}")

            # Resample images, then sort descending r (bulk→surface order)
            idx_boot  = np.random.choice(len(r_orig), len(r_orig), replace=True)
            r_b       = r_orig[idx_boot]
            w_b       = w_orig[idx_boot]
            sort_desc = np.argsort(r_b)[::-1]
            self.r_raw = r_b[sort_desc]
            self.w_raw = w_b[sort_desc]

            try:
                res_b = self.compute(r_saddle=r_saddle,
                                     n_bulk_points=n_bulk_points,
                                     verbose=False)
                for k in keys:
                    boot[k].append(res_b[k])
            except Exception as exc:
                if verbose:
                    print(f"    Warning: bootstrap {i+1} failed: {exc}")
            finally:
                # Always restore original data, even on failure
                self.r_raw = r_orig
                self.w_raw = w_orig

        # Restore clean state with original data
        self.compute(r_saddle=r_saddle, n_bulk_points=n_bulk_points,
                     verbose=False)

        # Summarise
        uncertainty = {}
        for k in keys:
            vals = [v for v in boot[k] if np.isfinite(v)]
            if vals:
                uncertainty[f'{k}_mean']       = float(np.mean(vals))
                uncertainty[f'{k}_std']        = float(np.std(vals))
                uncertainty[f'{k}_ci95_lower'] = float(np.percentile(vals,  2.5))
                uncertainty[f'{k}_ci95_upper'] = float(np.percentile(vals, 97.5))
                uncertainty[f'{k}_values']     = np.array(vals)
            else:
                for suf in ('_mean', '_std', '_ci95_lower', '_ci95_upper'):
                    uncertainty[f'{k}{suf}'] = float('nan')
                uncertainty[f'{k}_values'] = np.empty(0)

        if verbose:
            def _ci(k):
                return (f"{uncertainty[f'{k}_mean']:.2f} "
                        f"\u00b1 {uncertainty[f'{k}_std']:.2f}  "
                        f"[{uncertainty[f'{k}_ci95_lower']:.2f}, "
                        f"{uncertainty[f'{k}_ci95_upper']:.2f}]")
            sep = "\u2500" * 58
            print(sep)
            print(f"  Bootstrap results  (n = {n_bootstrap})")
            print(sep)
            print(f"  \u0394G\u00b0_pf  (kJ/mol) : {_ci('dG_pf_kJ')}")
            print(f"  Kd_pf    (M)     : "
                  f"{uncertainty['Kd_pf_M_mean']:.3e} "
                  f"\u00b1 {uncertainty['Kd_pf_M_std']:.3e}")
            print(f"  r_saddle (nm)    : {_ci('r_saddle_nm')}")
            print(f"  \u0394G\u2021_fwd (kJ/mol) : {_ci('dG_fwd_kJ')}")
            print(sep)

        self._bootstrap_results = uncertainty
        return uncertainty

    # ------------------------------------------------------------------
    def _check_pmf_convergence(self, n_bulk_points=10, tol_slope=0.5,
                               tol_rms=0.5, verbose=True):
        """
        Check whether the PMF has converged to a flat bulk plateau.

        Fits a linear trend to the first ``n_bulk_points`` images (the
        bulk region) and reports:

        1. **Slope** (kJ mol⁻¹ nm⁻¹) — a non-zero slope means the PMF
           is still drifting; the zero-reference is biased.
        2. **RMS deviation** (kJ/mol) — large RMS indicates a noisy
           bulk plateau and an uncertain zero-reference.

        Parameters
        ----------
        n_bulk_points : int
            Number of leading path images to analyse.  Default 10.
        tol_slope : float
            Maximum acceptable |slope| in kJ mol⁻¹ nm⁻¹.  Default 0.5.
        tol_rms : float
            Maximum acceptable RMS deviation in kJ/mol.  Default 0.5.
        verbose : bool
            Print the convergence report.

        Returns
        -------
        dict
            slope, rms, w_range, converged_slope, converged_rms, converged
        """
        n = max(2, min(int(n_bulk_points), len(self.w_raw)))
        r_b = self.r_raw[:n]
        w_b = self.w_raw[:n]

        # Linear trend: w ≈ a·r + b
        coeffs = np.polyfit(r_b, w_b, 1)
        slope  = float(coeffs[0])                              # kJ/mol per nm
        w_fit  = np.polyval(coeffs, r_b)
        rms    = float(np.sqrt(np.mean((w_b - w_fit) ** 2)))  # kJ/mol
        w_rng  = float(w_b.max() - w_b.min())                 # kJ/mol

        conv_slope = abs(slope) <= tol_slope
        conv_rms   = rms       <= tol_rms
        converged  = conv_slope and conv_rms

        if verbose:
            _ok   = "\u2713"
            _warn = "\u26a0"
            sep = "\u2500" * 58
            print(sep)
            print(f"  PMF Bulk Convergence Check  (first {n} images)")
            print(sep)
            print(f"  Slope    : {slope:+.3f} kJ mol\u207b\u00b9 nm\u207b\u00b9  "
                  f"  {_ok if conv_slope else _warn} "
                  f"(tol = \u00b1{tol_slope:.1f})")
            print(f"  RMS dev  : {rms:.3f} kJ/mol  "
                  f"  {_ok if conv_rms else _warn} "
                  f"(tol = {tol_rms:.1f})")
            print(f"  Range    : {w_rng:.3f} kJ/mol  "
                  f"over r \u2208 [{r_b.min():.3f}, {r_b.max():.3f}] nm")
            if not converged:
                print(f"  \u26a0 Bulk plateau has NOT converged.")
                if not conv_slope:
                    drift_bias = abs(slope) * float(r_b.max() - r_b.min())
                    print(f"    Slope drift  \u2192 zero-reference bias "
                          f"\u2248 {drift_bias:.2f} kJ/mol over bulk region.")
                    print(f"    Recommendation: extend sampling to larger r "
                          f"(currently r_max = {r_b.max():.3f} nm).")
                if not conv_rms:
                    print(f"    RMS too large \u2192 zero-reference uncertainty "
                          f"\u2248 \u00b1{rms:.2f} kJ/mol.")
            else:
                print(f"  \u2713 Bulk plateau appears converged.")
            print(sep)

        return dict(slope=slope, rms=rms, w_range=w_rng,
                    converged_slope=conv_slope, converged_rms=conv_rms,
                    converged=converged)

    # ------------------------------------------------------------------
    def compute_surface(self, binding_site_area_nm2=1.0, r_saddle=None,
                        n_bulk_points=5, verbose=True):
        """
        Surface-corrected Kd for planar mineral binding.

        **Why this matters:**
        The standard ``compute()`` (Roux 2004 1D formula) evaluates:

            Kd_1D = 1 / (c° × I_bound)    [I_bound in nm]

        This is correct for a 3D confined pocket (e.g. protein).  For a
        *planar* mineral surface the ligand binds over a lateral footprint
        A_site on the surface.  The physical binding *volume* is:

            V_bind = A_site × I_bound      [nm³ = nm² × nm]

        and the corrected dissociation constant is:

            Kd_surf = 1 / (c° × A_site × I_bound)              [M]
            ΔG°_surf = −RT ln(c° × A_site × I_bound)    [kJ/mol]

        Relative to the 1D formula, the area correction shifts ΔG° by:

            ΔΔG°_area = −RT ln(A_site)    [kJ/mol]

        The standard ``compute()`` implicitly sets A_site = 1 nm².

        Parameters
        ----------
        binding_site_area_nm2 : float
            Footprint of one binding site on the mineral surface (nm²).
            Typical values for clay minerals:

            ============  ====================
            Species       A_site (nm²)
            ============  ====================
            H₂O, Na⁺      0.05 – 0.15
            Acetate        0.2  – 0.4
            CIP, drug      0.5  – 2.0
            Polymer        5    – 20
            ============  ====================

            Use ``sensitivity_to_area()`` to assess the impact of this
            choice on Kd before committing to a single value.
        r_saddle : float or None
            Saddle r (nm); None → auto-detect.
        n_bulk_points : int
            Bulk images for zero-reference.
        verbose : bool

        Returns
        -------
        dict
            All keys from ``compute()``, plus:
            ``Kd_surf_M``, ``dG_surf_kJ``, ``V_bind_nm3``,
            ``binding_site_area_nm2``, ``dG_area_correction_kJ``.
        """
        # Ensure base compute is fresh
        res = self.compute(r_saddle=r_saddle, n_bulk_points=n_bulk_points,
                           verbose=False)
        RT  = self._K_B * self.T
        A   = float(binding_site_area_nm2)
        I   = res['I_bound_nm']

        V_bind  = A * I                               # nm³
        Kd_surf = 1.0 / (self.c_std * V_bind)        # M
        dG_surf = -RT * np.log(self.c_std * V_bind)  # kJ/mol
        dG_corr = -RT * np.log(A)                    # kJ/mol vs 1D formula

        surf = dict(res)
        surf.update(
            Kd_surf_M=float(Kd_surf),
            dG_surf_kJ=float(dG_surf),
            V_bind_nm3=float(V_bind),
            binding_site_area_nm2=A,
            dG_area_correction_kJ=float(dG_corr),
        )
        self._surf_results = surf

        if verbose:
            sep = "\u2500" * 58
            print(sep)
            print("  ClayKd \u2014 Surface-Corrected Formula")
            print(f"  (Planar surface: V_bind = A_site \u00d7 I_bound)")
            print(sep)
            print(f"  Binding site area A_site : {A:.3f} nm\u00b2")
            print(f"  I_bound                  : {I:.4f} nm")
            print(f"  V_bind = A \u00d7 I           : {V_bind:.4f} nm\u00b3")
            print(sep)
            print(f"  1D formula (A=1 nm\u00b2) :")
            print(f"    \u0394G\u00b0_1D  = {res['dG_pf_kJ']:+.2f} kJ/mol   "
                  f"Kd_1D  = {self._fmt_kd(res['Kd_pf_M'])}")
            print(f"  Surface formula :")
            print(f"    \u0394G\u00b0_surf = {dG_surf:+.2f} kJ/mol   "
                  f"Kd_surf = {self._fmt_kd(Kd_surf)}")
            print(f"  Area correction \u0394\u0394G\u00b0 = \u2212RT\u00b7ln({A:.3f} nm\u00b2) "
                  f"= {dG_corr:+.2f} kJ/mol")
            print(sep)

        return surf

    # ------------------------------------------------------------------
    def sensitivity_to_area(self, area_range=(0.05, 20.0), n_points=10,
                             r_saddle=None, n_bulk_points=5, verbose=True):
        """
        Scan Kd and ΔG° over a range of binding site areas.

        Since A_site is often uncertain (it depends on the adsorption
        geometry and is not directly computed from the 1D MFEP), this
        method quantifies how sensitive Kd is to the assumed value.
        The spread across the table represents the irreducible geometric
        uncertainty of the 1D→3D projection.

        Parameters
        ----------
        area_range : tuple
            (min, max) binding site area in nm².  Default (0.05, 20.0).
        n_points : int
            Number of area values to evaluate (log-spaced).
        r_saddle, n_bulk_points : see compute()
        verbose : bool
            Print a formatted sensitivity table.

        Returns
        -------
        dict
            ``areas_nm2``, ``Kd_M``, ``dG_kJ`` (ndarrays, length n_points).
        """
        if self._results is None:
            self.compute(r_saddle=r_saddle, n_bulk_points=n_bulk_points,
                         verbose=False)

        RT    = self._K_B * self.T
        I     = self._results['I_bound_nm']
        areas = np.logspace(np.log10(float(area_range[0])),
                            np.log10(float(area_range[1])),
                            int(n_points))
        Kds   = np.array([1.0 / (self.c_std * A * I) for A in areas])
        dGs   = np.array([-RT * np.log(self.c_std * A * I) for A in areas])

        # Labelled marker sites for context
        _markers = [
            (0.10, "H\u2082O / Na\u207a"),
            (0.30, "acetate"),
            (0.70, "small drug"),
            (1.50, "CIP-size"),
            (5.00, "polymer"),
        ]

        if verbose:
            sep   = "\u2500" * 58
            _rule = "\u2500"
            _ha   = "A_site (nm\u00b2)"
            _hdg  = "\u0394G\u00b0 (kJ/mol)"
            print(sep)
            print("  Kd Sensitivity to Binding Site Area")
            print(f"  (I_bound = {I:.4f} nm,  T = {self.T:.1f} K)")
            print(sep)
            print(f"  {_ha:>14}  {_hdg:>14}  {'Kd':>12}  Note")
            print(f"  {_rule*14}  {_rule*14}  {_rule*12}  {_rule*16}")
            for A, dG, Kd in zip(areas, dGs, Kds):
                note = next((lbl for a_m, lbl in _markers
                             if abs(A - a_m) / a_m < 0.2), "")
                print(f"  {A:14.3f}  {dG:+14.2f}  "
                      f"{self._fmt_kd(Kd):>12}  {note}")
            print(sep)
            # ΔG range from A_site uncertainty alone
            dG_span = abs(float(dGs[0]) - float(dGs[-1]))
            print(f"  ΔG\u00b0 span from A_site uncertainty: "
                  f"{dG_span:.1f} kJ/mol  "
                  f"({area_range[0]}\u2013{area_range[1]} nm\u00b2)")
            print(f"  Kd range: "
                  f"{self._fmt_kd(float(Kds[-1]))} \u2013 "
                  f"{self._fmt_kd(float(Kds[0]))}")
            print(sep)

        return dict(areas_nm2=areas, Kd_M=Kds, dG_kJ=dGs)


# ============================================================================
# ClayKdImproved — surface-specific corrections on top of ClayKd
# ============================================================================

class ClayKdImproved(ClayKd):
    """
    ClayKd with two additional mineral-surface-specific corrections:

    1. **Translational entropy correction** (``compute_entropic_correction``,
       ``compute_with_entropy_correction``)

       When a ligand moves from 3-D bulk to a 2-D surface, it loses
       translational freedom in the direction perpendicular to the surface.
       The standard Roux PMF already captures the *enthalpic* binding well, but
       the reference-state volume comparison is sometimes adjusted explicitly:

           ΔG_conf = RT × ln(V_free / V_bound)   [kJ/mol, always ≥ 0]

       where  V_free  = 1/c°  ≈ 1.66 nm³  (volume per molecule at 1 M)
              V_bound = A_site × δ           (bound-layer volume)

       **Caveat**: the PMF integral already encodes the change in accessible
       volume along r; this correction is only meaningful when the PMF was
       computed in a geometry that did *not* fully sample the lateral (2-D)
       degrees of freedom and a separate bookkeeping term is required.
       Use it as a diagnostic, not a blind correction.

    2. **Orientation-averaged binding** (``compute_orientation_averaged_kd``)

       Correct Kd from a full 2-D PMF W(r, θ) by integrating over both r and
       the tilt angle θ with the appropriate sin(θ) Jacobian factor:

           I_bound_2D = ∫_{r_surf}^{r*} ∫_{0}^{π/2} exp(−βW(r,θ)) sin(θ) dθ dr
           Kd         = 1 / (c° × A_site × I_bound_2D)
    """

    # ------------------------------------------------------------------
    # 0. Quadrature helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _simpson_integral(r, w, RT):
        """
        Compute ∫ exp(−w(r)/RT) dr using composite Simpson's rule.

        More accurate than the trapezoidal ``_log_integral`` for PMFs with
        sharp features near the surface (4th-order vs 2nd-order accurate).
        ``scipy.integrate.simpson`` is used internally — it handles both
        uniform and non-uniform grids and any number of points (odd or even)
        without special-casing.  Log-domain scaling is retained for
        numerical stability.

        Falls back to ``_log_integral`` (trapezoidal) for fewer than 3 points.

        Parameters
        ----------
        r  : ndarray  — coordinates (nm), must be strictly increasing
        w  : ndarray  — PMF values (kJ/mol)
        RT : float    — thermal energy (kJ/mol)

        Returns
        -------
        float  — ∫ exp(−w/RT) dr  (nm)
        """
        if len(r) < 2:
            return 0.0

        # --- deduplicate (same guard as _log_integral) ---
        unique_mask = np.concatenate([[True], np.diff(r) > 1e-8])
        if not np.all(unique_mask):
            r = r[unique_mask]
            w = w[unique_mask]
            if len(r) < 2:
                return 0.0

        # --- trapezoidal fallback for very short arrays ---
        if len(r) < 3:
            return ClayKd._log_integral(r, w, RT)

        # --- log-domain scaling to avoid underflow ---
        log_f     = -w / RT
        max_log_f = float(np.max(log_f))
        f_scaled  = np.exp(log_f - max_log_f)

        # scipy.integrate.simpson handles non-uniform grids and odd/even n
        try:
            from scipy.integrate import simpson as _scipy_simpson
        except ImportError:                         # scipy < 1.6 fallback
            from scipy.integrate import simps as _scipy_simpson  # type: ignore
        integral_scaled = float(_scipy_simpson(f_scaled, x=r))
        return float(integral_scaled * np.exp(max_log_f))

    # ------------------------------------------------------------------
    # 1. Translational entropy correction
    # ------------------------------------------------------------------

    def compute_entropic_correction(
            self,
            A_site_nm2: float = 1.0,
            delta_nm: float   = 0.4,
            temperature=None) -> float:
        """
        Estimate the translational-entropy free-energy penalty for 3D→2D binding.

        The bound state confines the ligand to a volume
        ``V_bound = A_site × δ`` [nm³], whereas in the bulk the available
        volume per molecule is ``V_free = 1/c°`` ≈ 1.66 nm³.  The
        configurational free-energy *penalty* is:

            ΔG_conf = RT × ln(V_free / V_bound)   ≥ 0  [kJ/mol]

        A positive value means binding is *less* favourable after the
        correction (entropy is lost upon binding).

        Parameters
        ----------
        A_site_nm2 : float
            Lateral footprint of the binding site (nm²).  Default 1.0 nm².
        delta_nm : float
            Thickness of the bound layer (nm).  Typical clay value ≈ 0.3–0.5 nm.
            Default 0.4 nm.
        temperature : float or None
            Temperature (K).  None → uses ``self.T``.

        Returns
        -------
        dG_conf_kJ : float
            Configurational entropy penalty (kJ/mol, ≥ 0 when V_bound < V_free).
        """
        T   = self.T if temperature is None else float(temperature)
        RT  = self._K_B * T          # kJ/mol

        V_free  = 1.0 / self.c_std   # nm³  per molecule at c°
        V_bound = A_site_nm2 * delta_nm        # nm³

        # POSITIVE when V_bound < V_free (entropy loss upon binding)
        dG_conf = RT * np.log(V_free / V_bound)
        return float(dG_conf)

    def compute_with_entropy_correction(
            self,
            A_site_nm2: float = 1.0,
            delta_nm: float   = 0.4,
            r_saddle=None,
            n_bulk_points: int = 5,
            verbose: bool = True) -> dict:
        """
        Compute Kd and ΔG° with the translational entropy correction applied.

        Steps
        -----
        1. Run the standard Roux partition-function calculation (``compute``).
        2. Evaluate the configurational entropy penalty ``ΔG_conf``.
        3. Apply the surface area factor (same as ``compute_surface``).
        4. Add the entropy penalty to ΔG (makes binding *less* favourable):

               ΔG_corr = ΔG_surf + ΔG_conf

        Parameters
        ----------
        A_site_nm2 : float
            Binding site area (nm²).
        delta_nm : float
            Bound-layer thickness (nm).
        r_saddle, n_bulk_points, verbose : forwarded to ``compute``.

        Returns
        -------
        dict
            All keys from ``compute_surface()`` plus:
            ``dG_conf_kJ``, ``delta_nm``,
            ``dG_corrected_kJ``, ``Kd_corrected_M``.
        """
        RT = self._K_B * self.T

        # 1. Surface-corrected result
        surf = self.compute_surface(
            binding_site_area_nm2=A_site_nm2,
            r_saddle=r_saddle,
            n_bulk_points=n_bulk_points,
            verbose=False)

        # 2. Entropy penalty (always ≥ 0, opposes binding)
        dG_conf = self.compute_entropic_correction(
            A_site_nm2=A_site_nm2,
            delta_nm=delta_nm)

        # 3. Corrected quantities
        dG_corr = surf['dG_surf_kJ'] + dG_conf    # penalty → less negative
        Kd_corr = float(np.exp(dG_corr / RT))     # Kd_M = exp(ΔG/RT)

        result = dict(surf)
        result.update(
            dG_conf_kJ     = dG_conf,
            delta_nm       = delta_nm,
            dG_corrected_kJ = dG_corr,
            Kd_corrected_M  = Kd_corr,
        )

        if verbose:
            _line = "\u2500" * 58
            _ok   = "\u2713"
            print(_line)
            print("  ClayKdImproved \u2014 Surface + Entropy Correction")
            print(_line)
            print(f"  Binding site area    : {A_site_nm2:.3f} nm\u00b2")
            print(f"  Bound-layer \u03b4        : {delta_nm:.2f} nm  "
                  f"(V_bound = {A_site_nm2*delta_nm:.3f} nm\u00b3)")
            V_free = 1.0 / self.c_std
            print(f"  V_free  (1/c\u00b0)       : {V_free:.3f} nm\u00b3")
            print(_line)
            print(f"  \u0394G\u00b0_surf (no ent.)  : {surf['dG_surf_kJ']:+.2f} kJ/mol"
                  f"   Kd = {self._fmt_kd(surf['Kd_surf_M'])}")
            print(f"  \u0394G_conf (ent. pen.) : {dG_conf:+.2f} kJ/mol")
            print(f"  \u0394G\u00b0_corrected       : {dG_corr:+.2f} kJ/mol"
                  f"   Kd = {self._fmt_kd(Kd_corr)}")
            print(_line)
            if dG_conf > 3.0:
                print("  \u26a0  Large entropy penalty: V_bound << V_free.")
                print(f"     Check A_site and \u03b4; consider increasing A_site.")

        return result

    # ------------------------------------------------------------------
    # 2. Orientation-averaged Kd from 2D PMF
    # ------------------------------------------------------------------

    def compute_orientation_averaged_kd(
            self,
            pmf_2d,
            r_centers,
            theta_centers,
            r_saddle_nm=None,
            A_site_nm2: float = 1.0,
            verbose: bool     = True) -> dict:
        """
        Compute Kd from a full 2-D PMF W(r, θ) with orientational averaging.

        The partition function integral over the bound well is:

            I_bound_2D = ∫_{r_surf}^{r*} ∫_{0}^{θ_max}
                             exp(−βW(r,θ)) sin(θ) dθ dr

        and the dissociation constant is:

            Kd = 1 / (c° × A_site × I_bound_2D)

        Parameters
        ----------
        pmf_2d : ndarray, shape (n_r, n_theta)
            2-D PMF W(r, θ) [kJ/mol].  Must be zero-referenced to bulk.
        r_centers : array-like, shape (n_r,)
            r coordinates [nm], **increasing** from surface to bulk.
            (Opposite to ClayPath convention; pass np.flip if needed.)
        theta_centers : array-like, shape (n_theta,)
            θ coordinates [degrees], typically 0–90°.
        r_saddle_nm : float or None
            r cutoff for the bound region.  None → use ``self._results``
            saddle from the last ``compute()`` call (if available), otherwise
            midpoint of r_centers.
        A_site_nm2 : float
            Lateral area of the binding site [nm²].  Default 1.0 nm².
        verbose : bool

        Returns
        -------
        dict with keys: ``I_bound_2D_nm_rad``, ``dG_2D_kJ``, ``Kd_2D_M``,
        ``r_saddle_nm``, ``n_bound_r``, ``n_theta``.
        """
        pmf_2d      = np.asarray(pmf_2d,      dtype=float)
        r_centers   = np.asarray(r_centers,   dtype=float)
        theta_deg   = np.asarray(theta_centers, dtype=float)

        if pmf_2d.shape != (len(r_centers), len(theta_deg)):
            raise ValueError(
                f"pmf_2d shape {pmf_2d.shape} must be "
                f"(n_r={len(r_centers)}, n_theta={len(theta_deg)})")

        RT         = self._K_B * self.T
        theta_rad  = np.deg2rad(theta_deg)

        # --- determine saddle cutoff ---
        if r_saddle_nm is None:
            if self._results is not None:
                r_saddle_nm = self._results['r_saddle_nm']
            else:
                r_saddle_nm = float(np.median(r_centers))

        # bound region: r < r_saddle (surface side)
        bound_mask = r_centers <= r_saddle_nm
        r_bound    = r_centers[bound_mask]
        pmf_bound  = pmf_2d[bound_mask]              # (n_r_bound, n_theta)

        if len(r_bound) < 2:
            raise ValueError(
                f"r_saddle_nm={r_saddle_nm:.3f} leaves fewer than 2 bound "
                f"r points. Adjust r_saddle_nm.")

        # --- theta integration with sin(θ) Jacobian ---
        # theta_integrand[i_r] = ∫ exp(-W(r_i,θ)) sin(θ) dθ
        boltz          = np.exp(-pmf_bound / RT)          # (n_r_bound, n_theta)
        sin_w          = np.sin(theta_rad)                 # (n_theta,)
        theta_integrand = _trapezoid(boltz * sin_w[np.newaxis, :],
                                   theta_rad, axis=1)      # (n_r_bound,)

        # --- r integration ---
        I_bound_2D = float(_trapezoid(theta_integrand, r_bound))  # nm·rad

        dG_2D = float(-RT * np.log(self.c_std * A_site_nm2 * I_bound_2D))
        Kd_2D = float(np.exp(dG_2D / RT))   # Kd_M = exp(ΔG/RT)

        result = dict(
            I_bound_2D_nm_rad = I_bound_2D,
            dG_2D_kJ          = dG_2D,
            Kd_2D_M           = Kd_2D,
            r_saddle_nm       = r_saddle_nm,
            n_bound_r         = int(bound_mask.sum()),
            n_theta           = len(theta_deg),
        )

        if verbose:
            _line = "\u2500" * 58
            print(_line)
            print("  ClayKdImproved \u2014 2D Orientation-Averaged Kd")
            print(_line)
            print(f"  r range (bound)   : [{r_bound[0]:.3f}, {r_bound[-1]:.3f}] nm"
                  f"  ({result['n_bound_r']} points)")
            print(f"  \u03b8 range           : [{theta_deg[0]:.1f}, {theta_deg[-1]:.1f}]\u00b0"
                  f"  ({result['n_theta']} points)")
            print(f"  r_saddle          : {r_saddle_nm:.3f} nm")
            print(f"  A_site            : {A_site_nm2:.3f} nm\u00b2")
            print(_line)
            print(f"  I_bound_2D        : {I_bound_2D:.6f} nm\u00b7rad")
            print(f"  \u0394G\u00b0_2D            : {dG_2D:+.2f} kJ/mol")
            print(f"  Kd_2D             : {self._fmt_kd(Kd_2D)}")
            print(_line)

        return result

    # ------------------------------------------------------------------
    # 3. Cation-mediated binding correction
    # ------------------------------------------------------------------

    #: Clay-site binding constants K_c (M⁻¹) for montmorillonite.
    #: Monovalent cations bind outer-sphere (weak); divalent inner-sphere (strong).
    #: Sources: Sposito 1984; Nir et al. 1994; Tournassat et al. 2009.
    _CLAY_K_DEFAULT = {
        'Na': 1.0,    # M⁻¹  outer-sphere, weakly hydrated
        'K':  3.0,    # M⁻¹  less hydrated than Na⁺, slightly stronger
        'Mg': 30.0,   # M⁻¹  divalent, inner-sphere possible on smectites
        'Ca': 50.0,   # M⁻¹  divalent, strongest among common cations
    }

    #: Default ΔΔG corrections (kJ/mol) for the drug–cation–clay bridge
    #: relative to bare-clay binding.  Negative → bridge *stabilises* binding.
    #: Divalent cations form stronger bridges (higher charge density).
    #: Typical fluoroquinolone–clay estimates (Aristilde & Sposito 2010;
    #: Zhao et al. 2015).
    _CLAY_DDG_DEFAULT = {
        'Na':  -3.0,   # kJ/mol  monovalent bridge
        'K':   -4.0,   # kJ/mol  monovalent bridge (CIP K-complexes slightly stronger)
        'Mg': -10.0,   # kJ/mol  divalent bridge
        'Ca':  -8.0,   # kJ/mol  divalent bridge (Ca less charge-dense than Mg)
    }

    #: Readable labels for verbose output.
    _CATION_LABELS = {
        'Na': 'Na\u207a',
        'K':  'K\u207a',
        'Mg': 'Mg\u00b2\u207a',
        'Ca': 'Ca\u00b2\u207a',
    }

    def compute_cation_binding_contribution(
            self,
            cation_concentrations_M: dict,
            K_clay: dict       = None,
            dG_bridge_kJ: dict = None,
            verbose: bool      = True) -> dict:
        """
        Apparent drug Kd corrected for competing cation–clay occupancy.

        **Physical model** (montmorillonite)
        -------------------------------------
        Clay interlayer/surface sites are occupied by Na⁺, K⁺, Mg²⁺ or Ca²⁺
        in a competitive Langmuir equilibrium::

            Drug + Cation-Clay ⇌ Drug–Cation–Clay

        Site occupancies (competitive Langmuir):

            θ₀  = 1 / (1 + Σ_c K_c [c])            bare clay
            θ_c = K_c [c] / (1 + Σ_c K_c [c])      cation c occupies site

        Each cation state contributes a bridge ΔΔG_c (kJ/mol, ≤ 0).  The
        apparent partition function is:

            Z = θ₀ exp(−G₀/RT) + Σ_c θ_c exp(−(G₀ + ΔΔG_c)/RT)

        giving::

            ΔG_app  = −RT ln(Z)
            Kd_app  = exp(ΔG_app / RT)

        Parameters
        ----------
        cation_concentrations_M : dict
            Salt concentrations [M] for any subset of ``{'Na', 'K', 'Mg', 'Ca'}``.
            Example (montmorillonite + 0.1 M NaCl + 5 mM CaCl₂)::

                {'Na': 0.1, 'Ca': 0.005}

            Keys not listed default to 0 M.  Na⁺ is always present as the
            clay counter-ion (include it explicitly if relevant).
        K_clay : dict or None
            Override clay binding constants (M⁻¹).  Missing keys use
            ``_CLAY_K_DEFAULT``.
        dG_bridge_kJ : dict or None
            Override per-cation ΔΔG_bridge values (kJ/mol, should be ≤ 0).
            Missing keys use ``_CLAY_DDG_DEFAULT``.
        verbose : bool

        Returns
        -------
        dict
            ``dG_base_kJ``        — PMF-derived ΔG° (uncorrected)
            ``dG_app_kJ``         — apparent ΔG° at given cation concentrations
            ``Kd_base_M``         — uncorrected Kd
            ``Kd_app_M``          — apparent Kd
            ``theta``             — dict of site occupancies (θ₀ + Σθ_c = 1)
            ``K_clay``            — clay binding constants used
            ``dG_bridge_kJ``      — bridge ΔΔG values used
            ``cation_conc_M``     — cation concentrations used
        """
        _ALL_CATIONS = ('Na', 'K', 'Mg', 'Ca')

        # --- ensure base Kd is available ---
        if self._results is None:
            self.compute(verbose=False)
        dG_base = float(self._results['dG_pf_kJ'])
        Kd_base = float(self._results['Kd_pf_M'])
        RT = self._K_B * self.T

        # --- merge defaults with user overrides ---
        K_c   = dict(self._CLAY_K_DEFAULT)
        ddG_c = dict(self._CLAY_DDG_DEFAULT)
        if K_clay is not None:
            K_c.update(K_clay)
        if dG_bridge_kJ is not None:
            ddG_c.update(dG_bridge_kJ)

        # --- concentrations (M) for each cation ---
        conc = {c: float(cation_concentrations_M.get(c, 0.0))
                for c in _ALL_CATIONS}

        # --- competitive Langmuir site occupancy ---
        denom = 1.0 + sum(K_c[c] * conc[c] for c in _ALL_CATIONS)
        theta_0 = 1.0 / denom
        theta   = {c: K_c[c] * conc[c] / denom for c in _ALL_CATIONS}

        # --- apparent partition function (dimensionless) ---
        # each term: θ × exp(−G_state/RT) = θ × exp(−(G_base + ΔΔG_c)/RT)
        Z = theta_0 * np.exp(-dG_base / RT)
        for c in _ALL_CATIONS:
            if theta[c] > 0.0:
                Z += theta[c] * np.exp(-(dG_base + ddG_c[c]) / RT)

        dG_app = float(-RT * np.log(Z))
        Kd_app = float(np.exp(dG_app / RT))

        # --- pack result ---
        all_theta = {'0': theta_0}
        all_theta.update(theta)

        result = dict(
            dG_base_kJ   = dG_base,
            dG_app_kJ    = dG_app,
            Kd_base_M    = Kd_base,
            Kd_app_M     = Kd_app,
            theta        = all_theta,
            K_clay       = dict(K_c),
            dG_bridge_kJ = dict(ddG_c),
            cation_conc_M = dict(conc),
        )

        if verbose:
            _line = "\u2500" * 62
            _ok   = "\u2713"
            _lbl  = self._CATION_LABELS
            print(_line)
            print("  ClayKdImproved \u2014 Cation-Mediated Binding")
            print("  System: montmorillonite clay")
            print(_line)

            # --- cation occupancy table ---
            _h1   = "K_clay (M\u207b\u00b9)"
            _h2   = "\u0394\u0394G (kJ/mol)"
            _hth  = "\u03b8"
            _dash = "-"
            _zero = "0.00"
            _bare = "(bare)"
            _cat  = "Cation"
            _conc = "[c] (mM)"
            print(f"  {_cat:<8}  {_conc:>10}  "
                  f"{_h1:>14}  "
                  f"{_hth:>6}  "
                  f"{_h2:>14}")
            print(f"  {_dash*8}  {_dash*10}  {_dash*14}  {_dash*6}  {_dash*14}")
            # bare clay row
            _empty = ""
            print(f"  {_bare:<8}  {_empty:>10}  {_empty:>14}  "
                  f"{theta_0:>6.3f}  {_zero:>14}")
            for c in _ALL_CATIONS:
                label = _lbl.get(c, c)
                th    = theta[c]
                flag  = f"  {_ok}" if conc[c] > 0 else ""
                print(f"  {label:<8}  {conc[c]*1e3:>10.2f}  "
                      f"{K_c[c]:>14.1f}  "
                      f"{th:>6.3f}  "
                      f"{ddG_c[c]:>+14.2f}{flag}")
            print(_line)

            # --- free energy summary ---
            ddG_eff = dG_app - dG_base
            print(f"  ΔG°_base (PMF)       : {dG_base:+.2f} kJ/mol"
                  f"   Kd = {self._fmt_kd(Kd_base)}")
            print(f"  Effective ΔΔG_cation : {ddG_eff:+.2f} kJ/mol")
            print(f"  ΔG°_apparent         : {dG_app:+.2f} kJ/mol"
                  f"   Kd = {self._fmt_kd(Kd_app)}")
            print(_line)
            # warn if no cations given
            if all(conc[c] == 0 for c in _ALL_CATIONS):
                print("  \u26a0  All cation concentrations are 0. "
                      "Kd_app equals Kd_base.")
            # highlight dominant cation
            dominant = max(theta, key=lambda c: theta[c])
            if theta[dominant] > 0.5:
                print(f"  Dominant site state: {_lbl.get(dominant, dominant)}-clay"
                      f"  (\u03b8 = {theta[dominant]:.2f})")

        return result

    # ------------------------------------------------------------------
    # 4. Long-range electrostatic tail correction
    # ------------------------------------------------------------------

    def correct_long_range_tail(
            self,
            r_bulk_start=None,
            bulk_pmf_plateau=None,
            ionic_strength_M=0.1,
            verbose=True):
        """
        Correct the PMF tail when long-range clay electrostatics prevent
        full decay to zero in the bulk region.

        Convention (same as ClayKd): ``r[0]`` is bulk (large r, W≈0),
        ``r[-1]`` is surface (small r, W < 0).  ``r`` is the distance
        of the solute from the clay surface.

        Due to the finite simulation box, the PMF at large r (bulk) may
        carry a residual non-zero plateau rather than converging to 0.
        This method:

        1. Estimates the plateau from the bulk region (r ≥ r_bulk_start).
        2. Subtracts a tapered correction profile:

           .. code-block:: text

               correction(r) = W_plateau                          for r ≥ r_bulk_start
               correction(r) = W_plateau × exp(−(r_bulk_start−r)/λ_D)  for r < r_bulk_start

           This applies the full correction in the true bulk (large r) and
           smoothly decays toward zero near the surface (small r), where
           specific clay–solute interactions dominate and no correction is
           needed.

        3. Updates ``self.pmf_ref`` in-place.

        Parameters
        ----------
        r_bulk_start : float or None
            Distance (nm) above which the bulk region begins.  Defaults
            to the top 20 % of the r range (auto-detected).
        bulk_pmf_plateau : float or None
            Expected asymptotic PMF value in bulk.  If ``None``, computed
            as the mean of ``self.pmf_ref`` in the bulk region.
        ionic_strength_M : float
            Ionic strength (M) used for the Debye length calculation
            λ_D = 0.304 / √I  nm  (T ≈ 298 K, 1:1 electrolyte scaling).
        verbose : bool
            Print a short diagnostic table.

        Returns
        -------
        w_corrected : ndarray
            Corrected PMF (same shape as ``self.pmf_ref``).
        plateau_kJ_mol : float
            The plateau value that was subtracted in the bulk region.

        Notes
        -----
        For multi-valent salts (MgCl₂, CaCl₂) the effective ionic
        strength should include the contribution of divalent ions:
        ``I = 0.5 × (c_Na + c_K + 4×c_Mg + 4×c_Ca + c_Cl)``.
        """
        if self.pmf_ref is None:
            raise RuntimeError(
                "self.pmf_ref is None — call compute() first."
            )

        r = self.r
        w = self.pmf_ref.copy()

        # --- auto-detect bulk start ---
        if r_bulk_start is None:
            r_min, r_max = float(r.min()), float(r.max())
            r_bulk_start = r_min + 0.80 * (r_max - r_min)   # top 20 % of range

        # --- bulk mask: large r (far from surface) ---
        bulk_mask = r >= r_bulk_start

        if not np.any(bulk_mask):
            warnings.warn(
                f"No path points found with r ≥ {r_bulk_start:.3f} nm. "
                f"r range is [{r.min():.3f}, {r.max():.3f}] nm. "
                "Returning uncorrected PMF.",
                RuntimeWarning, stacklevel=2,
            )
            return w, 0.0

        # --- estimate plateau ---
        if bulk_pmf_plateau is None:
            bulk_pmf_plateau = float(np.mean(w[bulk_mask]))

        if bulk_pmf_plateau == 0.0:
            if verbose:
                print("  correct_long_range_tail: plateau = 0.00 kJ/mol — "
                      "no correction needed.")
            return w, 0.0

        # --- Debye length (nm) at T ≈ 298 K ---
        # λ_D = 0.304 / √(I/M)  nm  (1:1 electrolyte, Debye-Hückel)
        lambda_D = 0.304 / np.sqrt(max(ionic_strength_M, 1e-6))

        # --- tapered correction profile ---
        #   • Bulk region (r ≥ r_bulk_start): full plateau subtraction
        #   • Surface region (r < r_bulk_start): exponential taper to 0
        #     so the strong specific binding near the surface is untouched
        surface_decay = bulk_pmf_plateau * np.exp(
            -(r_bulk_start - r) / lambda_D
        )
        tail_correction = np.where(r >= r_bulk_start,
                                   bulk_pmf_plateau,
                                   surface_decay)

        w_corrected = w - tail_correction

        # --- store correction metadata ---
        self._tail_corr_meta = {
            'plateau_kJ_mol':    float(bulk_pmf_plateau),
            'r_bulk_start_nm':   float(r_bulk_start),
            'lambda_D_nm':       float(lambda_D),
            'ionic_strength_M':  float(ionic_strength_M),
            'n_bulk_points':     int(np.sum(bulk_mask)),
        }

        # --- update self.pmf_ref ---
        self.pmf_ref = w_corrected

        if verbose:
            _sep = "\u2500" * 62
            _lam = "λ_D"
            _pm  = "\u00b1"
            _delta = "\u0394"
            _w   = "W"
            print(_sep)
            print("  Debye-Hückel Tail Correction")
            print(_sep)
            _ion_str = f"  Ionic strength          : {ionic_strength_M:.4f} M"
            _lam_str = f"  {_lam}  (Debye length)    : {lambda_D:.3f} nm"
            _rbs_str = f"  Bulk region r ≥         : {r_bulk_start:.3f} nm"
            _nbs_str = f"  Bulk points used        : {int(np.sum(bulk_mask))}"
            _plt_str = f"  Plateau {_w}(bulk)         : {bulk_pmf_plateau:+.3f} kJ/mol"
            print(_ion_str)
            print(_lam_str)
            print(_rbs_str)
            print(_nbs_str)
            print(_plt_str)
            _bulk_new = float(np.mean(w_corrected[bulk_mask]))
            _surf_new = float(w_corrected[np.argmin(r)])
            _bulk_str = f"  {_w}(bulk) after correction : {_bulk_new:+.3f} kJ/mol"
            _surf_str = f"  {_w}(surface, r_min)        : {_surf_new:+.3f} kJ/mol"
            print(_bulk_str)
            print(_surf_str)
            _dg_old = float(self._results['dG_kJ_mol']) if self._results else float('nan')
            print(f"  Note: call compute() again to refresh Kd with corrected PMF.")
            print(_sep)

        return w_corrected, float(bulk_pmf_plateau)

    # ------------------------------------------------------------------
    def report_kd_with_confidence(self, confidence_level=0.95, verbose=True):
        """
        Report Kd with confidence intervals from bootstrap resampling.

        Kd is log-normally distributed (it is the exponential of ΔG/kT),
        so this method reports the **geometric mean** and **empirical
        percentile CI** — which correctly capture the asymmetric
        uncertainty instead of assuming a symmetric Gaussian.

        Calls ``bootstrap_uncertainty(n_bootstrap=200)`` automatically if
        it has not been run yet for this instance.

        Parameters
        ----------
        confidence_level : float
            Confidence level for the interval.  0.95 → 95% CI, 0.90 → 90%.
        verbose : bool
            Print the formatted report.

        Returns
        -------
        dict
            geometric_mean_M, ci_lower_M, ci_upper_M,
            multiplicative_factor, n_bootstrap, log_std.
        """
        if not hasattr(self, '_bootstrap_results'):
            if verbose:
                print("  Running bootstrap for uncertainty estimation...")
            self.bootstrap_uncertainty(n_bootstrap=200, verbose=verbose)

        br      = self._bootstrap_results
        kd_vals = br.get('Kd_pf_M_values')
        if kd_vals is None or len(kd_vals) == 0:
            raise RuntimeError(
                "No bootstrap Kd values available. "
                "Re-run bootstrap_uncertainty() to refresh.")

        # guard: Kd must be positive
        kd_vals = kd_vals[kd_vals > 0]
        if len(kd_vals) == 0:
            raise RuntimeError("All bootstrap Kd values are non-positive.")

        # --- log-space statistics (Kd ~ log-normal) ---
        log_kd   = np.log(kd_vals)
        log_mean = float(np.mean(log_kd))
        log_std  = float(np.std(log_kd, ddof=1))

        geometric_mean = float(np.exp(log_mean))

        # --- empirical percentile CI (no parametric assumption needed) ---
        alpha    = 1.0 - confidence_level
        pct_lo   = 100.0 * (alpha / 2.0)
        pct_hi   = 100.0 * (1.0 - alpha / 2.0)
        ci_lower = float(np.percentile(kd_vals, pct_lo))
        ci_upper = float(np.percentile(kd_vals, pct_hi))
        mult     = (ci_upper / geometric_mean
                    if geometric_mean > 0 else float('nan'))

        result = {
            'geometric_mean_M':      geometric_mean,
            'ci_lower_M':            ci_lower,
            'ci_upper_M':            ci_upper,
            'multiplicative_factor': mult,
            'n_bootstrap':           int(len(kd_vals)),
            'log_std':               log_std,
        }

        if verbose:
            _sep  = "\u2500" * 62
            _cl   = f"{confidence_level * 100:.0f}"
            _kd_g = self._fmt_kd(geometric_mean)
            _kd_l = self._fmt_kd(ci_lower)
            _kd_u = self._fmt_kd(ci_upper)
            _pct  = "%"
            print(_sep)
            print("  Kd Confidence Report  (bootstrap percentile CI)")
            print(_sep)
            print(f"  Bootstrap resamples     : {len(kd_vals)}")
            print(f"  Confidence level        : {_cl}{_pct}")
            print(f"  Geometric mean Kd       : {_kd_g}")
            print(f"  {_cl}{_pct} CI                  : [{_kd_l},  {_kd_u}]")
            print(f"  Multiplicative factor   : {mult:.2f}x")
            print(f"  log(Kd) std dev         : {log_std:.3f}")
            print(_sep)

        return result

    # ------------------------------------------------------------------
    # 6. Ensemble Kd from multiple independent paths
    # ------------------------------------------------------------------
    @classmethod
    def compute_ensemble_kd(
        cls,
        clay_kd_list,
        r_saddle=None,
        n_bulk_points=5,
        use_regression=False,
        confidence_level=0.95,
        verbose=True,
    ):
        """
        Compute an ensemble-averaged Kd from a list of independent
        ``ClayKd`` (or ``ClayKdImproved``) objects, each representing a
        separate MFEP run (different random seeds, initial conditions, or
        replicas).

        Unlike ``bootstrap_uncertainty`` — which resamples a *single* path
        to estimate statistical noise — this method captures *inter-replica*
        variability: how much Kd changes between independent simulations.

        Parameters
        ----------
        clay_kd_list : list of ClayKd
            Independent ``ClayKd``/``ClayKdImproved`` instances.  Each must
            have been constructed with ``ClayKd(clay_path, T=...)`` but need
            not have had ``compute()`` called yet — this method calls it.
        r_saddle : float or None
            Passed to each object's ``compute()``.  None = auto-detect.
        n_bulk_points : int
            Passed to each object's ``compute()``.  Default 5.
        use_regression : bool
            Use regression bulk reference for each path.  Default False.
        confidence_level : float
            Confidence level for the CI.  For small ensembles (n < 30) a
            Student-t interval on log(Kd) is used; for n ≥ 30 it falls back
            to a normal approximation.
        verbose : bool
            Print a summary table.

        Returns
        -------
        dict with keys:
            n_paths, Kd_geom_mean_M, Kd_geom_std_factor,
            Kd_ci_lower_M, Kd_ci_upper_M, Kd_values_M,
            dG_values_kJ, dG_mean_kJ, dG_std_kJ,
            confidence_level, log_kd_mean, log_kd_std
        """
        from scipy import stats as _stats

        if len(clay_kd_list) < 2:
            raise ValueError(
                "compute_ensemble_kd requires at least 2 independent paths; "
                f"got {len(clay_kd_list)}."
            )

        kd_vals  = []
        dg_vals  = []
        for i, kd_obj in enumerate(clay_kd_list):
            res = kd_obj.compute(
                r_saddle=r_saddle,
                n_bulk_points=n_bulk_points,
                verbose=False,
                use_regression=use_regression,
            )
            kd_vals.append(float(res["Kd_pf_M"]))
            dg_vals.append(float(res["dG_pf_kJ"]))

        kd_arr  = np.array(kd_vals)
        dg_arr  = np.array(dg_vals)
        log_kd  = np.log(kd_arr)
        n       = len(kd_arr)

        log_mean = float(np.mean(log_kd))
        log_std  = float(np.std(log_kd, ddof=1))
        geom_mean = float(np.exp(log_mean))
        geom_std  = float(np.exp(log_std))   # multiplicative factor

        # CI on log(Kd): t-distribution for small n, normal for n>=30
        alpha   = 1.0 - confidence_level
        log_sem = log_std / float(np.sqrt(n))
        if n < 30:
            t_crit = float(_stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
        else:
            t_crit = float(_stats.norm.ppf(1.0 - alpha / 2.0))
        ci_lo = float(np.exp(log_mean - t_crit * log_sem))
        ci_hi = float(np.exp(log_mean + t_crit * log_sem))

        dg_mean = float(np.mean(dg_arr))
        dg_std  = float(np.std(dg_arr, ddof=1))

        result = dict(
            n_paths=n,
            Kd_geom_mean_M=geom_mean,
            Kd_geom_std_factor=geom_std,
            Kd_ci_lower_M=ci_lo,
            Kd_ci_upper_M=ci_hi,
            Kd_values_M=kd_arr.tolist(),
            dG_values_kJ=dg_arr.tolist(),
            dG_mean_kJ=dg_mean,
            dG_std_kJ=dg_std,
            confidence_level=confidence_level,
            log_kd_mean=log_mean,
            log_kd_std=log_std,
        )

        if verbose:
            _cl      = int(round(confidence_level * 100))
            _pct     = "%"
            _sep     = "-" * 60
            _hdr_dg  = "\u0394G\u00b0 (kJ/mol)"   # pre-assign to avoid backslash in f-expr
            _lbl_dg  = "\u0394G\u00b0 mean \u00b1 std"
            _lbl_pm  = "\u00b1"
            print(_sep)
            print(f"  Ensemble Kd  ({n} independent paths)")
            print(_sep)
            _hdr_kd  = "Kd"
            _hdr_p   = "Path"
            print(f"  {_hdr_p:>6}  {_hdr_kd:>14}  {_hdr_dg:>16}")
            for idx, (kd_i, dg_i) in enumerate(zip(kd_vals, dg_vals)):
                _kd_str = ClayKd._fmt_kd(kd_i)
                print(f"  {idx+1:>6}  {_kd_str:>14}  {dg_i:>+16.2f}")
            print(_sep)
            _gm = ClayKd._fmt_kd(geom_mean)
            _lo = ClayKd._fmt_kd(ci_lo)
            _hi = ClayKd._fmt_kd(ci_hi)
            _ci_type = "t" if n < 30 else "normal"
            print(f"  Geometric mean Kd        : {_gm}")
            print(f"  Geometric std factor     : {geom_std:.2f}x")
            print(f"  {_cl}{_pct} CI ({_ci_type}-dist)        : [{_lo},  {_hi}]")
            print(f"  log(Kd) std dev          : {log_std:.3f}")
            print(f"  {_lbl_dg:24s} : "
                  f"{dg_mean:+.2f} {_lbl_pm} {dg_std:.2f} kJ/mol")
            print(_sep)

        return result

    # ------------------------------------------------------------------
    # 7. Written analysis report
    # ------------------------------------------------------------------

    def write_adsorption_analysis(
            self,
            compound_name:        str   = 'Compound',
            charge_type:          str   = 'neutral',   # 'positive','negative','neutral'
            clay_type:            str   = 'MMT',
            surface_area_m2g:     float = 750.0,
            output_dir                  = None,
            show_in_notebook:     bool  = True,
            save_docx:            bool  = True,
            docx_filename:        str   = None,
            figure_ref_pmf:       str   = 'Figure X',
            figure_ref_table:     str   = 'Table X',
            strong_threshold_kJ:  float = -15.0,
            moderate_threshold_kJ: float = -8.0,
    ) -> tuple:
        """
        Generate a written narrative analysis of single-compound adsorption
        thermodynamics using all results computed on this instance.

        Requires at minimum that ``compute()`` has been called.
        Optionally uses ``_bootstrap_results``, ``_surf_results`` if available.

        Returns
        -------
        analysis_text : str
        docx_path     : str or None
        """
        import numpy as np
        from pathlib import Path

        RT = self._K_B * self.T

        # ── pull computed quantities safely ──────────────────────────
        res  = getattr(self, '_results',           None)
        bres = getattr(self, '_bootstrap_results', None)
        sres = getattr(self, '_surf_results',      None)

        if res is None:
            raise RuntimeError("Call compute() before write_adsorption_analysis().")

        dG_pf    = float(res.get('dG_pf_kJ',   np.nan))
        Kd_M     = float(res.get('Kd_pf_M',    np.nan))
        dG_ep    = float(res.get('dG_ep_kJ',   np.nan))
        r_saddle = float(res.get('r_saddle_nm', np.nan))
        r_min    = float(res.get('r_min_nm',    np.nan))
        W_min    = float(res.get('W_min_kJ',    np.nan))

        Kd_uM = Kd_M * 1e6 if np.isfinite(Kd_M) else np.nan

        def _f(v, fmt='.2f', fallback='N/A'):
            try:
                return f'{float(v):{fmt}}' if np.isfinite(float(v)) else fallback
            except Exception:
                return fallback

        # ── classification ────────────────────────────────────────────
        if np.isfinite(dG_pf):
            if   dG_pf <= strong_threshold_kJ:   cls = 'strong'
            elif dG_pf <= moderate_threshold_kJ:  cls = 'moderate'
            elif dG_pf < 0:                       cls = 'weak'
            else:                                 cls = 'non-adsorbing (net unfavourable)'
        else:
            cls = 'unknown'

        # ── charge context ────────────────────────────────────────────
        _ctx = {
            'positive': (
                'positively charged (cationic)',
                'electrostatic attraction with the negatively charged clay surface',
                'enhanced by favourable Coulombic interactions',
            ),
            'negative': (
                'negatively charged (anionic)',
                'electrostatic repulsion from the negatively charged clay surface',
                'driven primarily by non-electrostatic (van der Waals / hydrophobic) interactions',
            ),
            'neutral': (
                'electrically neutral',
                'no net electrostatic force from the clay surface',
                'driven by van der Waals, hydrophobic, and hydrogen-bonding interactions',
            ),
        }.get(charge_type, ('unknown charge state', '', ''))
        charge_desc, elec_ctx, driving_force = _ctx

        # ── bootstrap uncertainty ─────────────────────────────────────
        boot_str = ''
        if bres is not None:
            dg_lo = bres.get('dG_ci_lower_kJ', np.nan)
            dg_hi = bres.get('dG_ci_upper_kJ', np.nan)
            cl    = bres.get('confidence_level', 0.95)
            if np.isfinite(dg_lo) and np.isfinite(dg_hi):
                boot_str = (f"Bootstrap {int(cl*100)}% CI on ΔG°: "
                            f"[{_f(dg_lo)}, {_f(dg_hi)}] kJ/mol.")

        # ── surface-area Kd ───────────────────────────────────────────
        surf_str = ''
        if sres is not None:
            kd_surf = sres.get('Kd_surface_M', np.nan)
            A_used  = sres.get('binding_site_area_nm2', np.nan)
            if np.isfinite(kd_surf):
                surf_str = (f"Surface-partition Kd (A_site = {_f(A_used)} nm²): "
                            f"{_f(kd_surf * 1e6)} µM.")

        # ── positive ΔG interpretation ────────────────────────────────
        pos_dg_str = ''
        if np.isfinite(dG_pf) and dG_pf > 0:
            crossover_A = 1.0 / (self._C_STD * 1.0)   # A_site=1 nm²=100Å², c° in nm⁻³
            pos_dg_str = (
                f"Note: ΔG°_pf > 0 does not mean {compound_name} never visits the surface. "
                f"It means the adsorption well is too narrow to overcome the entropic cost of "
                f"confining the molecule to a 1 nm² site at 1 M standard concentration. "
                f"The raw PMF minimum ΔG_ep = {_f(dG_ep)} kJ/mol confirms a genuine attractive "
                f"interaction; the standard-state penalty makes the net free energy unfavourable."
            )

        # ── distance interpretation ───────────────────────────────────
        if np.isfinite(r_min):
            r_min_A = r_min * 10.0
            if r_min_A < 4.0:
                geometry = 'inner-sphere (direct surface contact)'
            elif r_min_A < 8.0:
                geometry = 'outer-sphere (mediated by one or more water layers)'
            else:
                geometry = 'diffuse-layer association'
        else:
            r_min_A  = np.nan
            geometry = 'unknown'

        # ── assemble text ─────────────────────────────────────────────
        full_text = f"""
================================================================================
ADSORPTION THERMODYNAMICS REPORT — {compound_name.upper()}
================================================================================
Compound        : {compound_name}
Charge type     : {charge_desc}
Clay mineral    : {clay_type}  (S_m = {surface_area_m2g:.0f} m²/g)
Temperature     : {self.T:.2f} K
Standard state  : c° = {self._C_STD:.4f} nm⁻³  (1 M)
--------------------------------------------------------------------------------

1. CLASSIFICATION
   {compound_name} shows {cls} adsorption onto {clay_type}.
   Adsorption is {driving_force} ({elec_ctx}).

2. THERMODYNAMIC QUANTITIES
   ΔG_ep  (endpoint, raw well depth)  : {_f(dG_ep):>10} kJ/mol
   ΔG°_pf (partition-function method) : {_f(dG_pf):>10} kJ/mol
   Kd_pf                              : {_f(Kd_uM):>10} µM
   {boot_str}
   {surf_str}

3. MFEP GEOMETRY
   PMF minimum at r = {_f(r_min_A)} Å from the Si surface  →  {geometry}.
   Saddle point (transition state) at r = {_f(r_saddle * 10.0)} Å.
   PMF well depth W_min = {_f(W_min)} kJ/mol.

4. METHODS SUMMARY
   The PMF W(r, θ) was computed by umbrella sampling along the distance r
   from the clay surface and the tilt angle θ of the molecule.  The minimum
   free energy path was extracted by the simplified string method (E et al.
   2007) and projected onto the 1-D reaction coordinate r.

   ΔG°_pf is computed as:
       I_bound = ∫_{{r_surf}}^{{r_saddle}} exp(-W(r)/RT) dr   [nm]
       ΔG°_pf  = -RT ln(c° × I_bound)                       [kJ/mol]

   The saddle point r_saddle = {_f(r_saddle * 10.0)} Å is the first PMF maximum
   outward from the well minimum, used as the dividing surface.

{('5. POSITIVE ΔG° INTERPRETATION' + chr(10) + '   ' + pos_dg_str) if pos_dg_str else ''}

   See {figure_ref_pmf} for the PMF profile and {figure_ref_table} for
   the full thermodynamics table.
================================================================================
"""

        # ── display in notebook ───────────────────────────────────────
        if show_in_notebook:
            try:
                from IPython.display import display, HTML

                def _sec(title, body):
                    return (
                        f'<div style="margin-bottom:14px;">'
                        f'<h3 style="font-family:Calibri,Arial,sans-serif;font-size:12pt;'
                        f'color:#2e4057;border-bottom:2px solid #2e4057;padding-bottom:3px;">'
                        f'{title}</h3>'
                        f'<p style="font-family:Calibri,Arial,sans-serif;font-size:11pt;'
                        f'line-height:1.6;white-space:pre-wrap;">{body.strip()}</p></div>'
                    )

                overview = (
                    f"<b>{compound_name}</b> is a {charge_desc} compound. "
                    f"Adsorption classification: <b>{cls}</b>.<br>"
                    f"ΔG_ep = {_f(dG_ep)} kJ/mol &nbsp;|&nbsp; "
                    f"ΔG°_pf = {_f(dG_pf)} kJ/mol &nbsp;|&nbsp; "
                    f"Kd = {_f(Kd_uM)} µM<br>"
                    f"PMF minimum at {_f(r_min_A)} Å → {geometry}.<br>"
                    f"{boot_str}<br>{surf_str}"
                )
                methods = (
                    f"Umbrella sampling along r and θ; MFEP via simplified string method.\n"
                    f"ΔG°_pf = −RT ln(c° × I_bound),  c° = {self._C_STD} nm⁻³ (1 M),  "
                    f"saddle at r = {_f(r_saddle * 10.0)} Å.\n"
                    f"Driving force: {driving_force}."
                )
                html_body = (
                    f'<div style="max-width:860px;margin:auto;">'
                    f'<h2 style="font-family:Calibri,Arial,sans-serif;color:#2e4057;'
                    f'border-bottom:3px solid #2e4057;padding-bottom:5px;">'
                    f'Adsorption Report — {compound_name}</h2>'
                    + _sec('1. Overview & Classification', overview)
                    + _sec('2. Computational Methods', methods)
                    + (_sec('3. Positive ΔG° Interpretation', pos_dg_str) if pos_dg_str else '')
                    + f'<p style="font-family:Calibri;font-size:9pt;color:#777;">'
                      f'See {figure_ref_pmf} and {figure_ref_table}.</p>'
                    + '</div>'
                )
                display(HTML(html_body))
            except ImportError:
                print(full_text)

        # ── save Word document ────────────────────────────────────────
        docx_path = None
        if save_docx:
            try:
                from docx import Document
                from docx.shared import Pt, RGBColor

                if output_dir is None:
                    output_dir = Path.cwd()
                output_dir = Path(output_dir)
                if docx_filename is None:
                    docx_filename = f'adsorption_analysis_{compound_name.lower().replace(" ","_")}.docx'

                doc = Document()
                h = doc.add_heading(f'Adsorption Report — {compound_name}', level=1)
                for run in h.runs:
                    run.font.color.rgb = RGBColor(0x2e, 0x40, 0x57)

                def _para(text, size=11):
                    p = doc.add_paragraph()
                    r = p.add_run(text.strip())
                    r.font.size = Pt(size)
                    r.font.name = 'Calibri'

                def _h2(text):
                    h2 = doc.add_heading(text, level=2)
                    for run in h2.runs:
                        run.font.color.rgb = RGBColor(0x2e, 0x40, 0x57)

                _h2('1. Classification')
                _para(f'{compound_name} shows {cls} adsorption onto {clay_type}.\n'
                      f'Adsorption is {driving_force} ({elec_ctx}).')

                _h2('2. Thermodynamic Quantities')
                _para(f'ΔG_ep  (raw well depth)   : {_f(dG_ep)} kJ/mol\n'
                      f'ΔG°_pf (partition-function): {_f(dG_pf)} kJ/mol\n'
                      f'Kd_pf                     : {_f(Kd_uM)} µM\n'
                      f'{boot_str}\n{surf_str}')

                _h2('3. MFEP Geometry')
                _para(f'PMF minimum at r = {_f(r_min_A)} Å  →  {geometry}.\n'
                      f'Saddle point at r = {_f(r_saddle * 10.0)} Å.\n'
                      f'W_min = {_f(W_min)} kJ/mol.')

                _h2('4. Methods Summary')
                _para(f'Umbrella sampling along r and θ; MFEP via simplified string method '
                      f'(E et al. 2007).\n'
                      f'ΔG°_pf = −RT ln(c° × I_bound),  c° = {self._C_STD} nm⁻³ (1 M).\n'
                      f'Saddle at r = {_f(r_saddle * 10.0)} Å.\n'
                      f'See {figure_ref_pmf} and {figure_ref_table}.')

                if pos_dg_str:
                    _h2('5. Positive ΔG° Interpretation')
                    _para(pos_dg_str)

                out_path = output_dir / docx_filename
                doc.save(str(out_path))
                docx_path = str(out_path)
                print(f'Word saved: {out_path}')

            except ImportError:
                print('[write_adsorption_analysis] python-docx not installed.')

        return full_text, docx_path


# ============================================================================
# ClayKd1D — Kd from a bare 1-D PMF array (no ClayPath / 2D PMF required)
# ============================================================================

class ClayKd1D:
    """
    Compute standard adsorption free energy and Kd from a 1-D PMF W(d)
    supplied as a plain numpy array.

    Designed for workflows where the PMF is loaded from CSV / WHAM output
    rather than computed via ClayPath.

    Three quantities are computed (matching the notebook pipeline):

      ΔG_ads  — raw PMF minimum beyond the surface cutoff.
      ΔG°_pf  — partition-function free energy (Roux 2004):
                  I_bound = ∫_{cutoff}^{d_saddle} exp(-W/RT) dd   [Å]
                  ΔG°_pf  = -RT ln(c° · I_bound)
      K_d     — Henry-law surface partition coefficient:
                  H_A    = ∫ (exp(-W/RT) - 1) dd                  [Å]
                  K_d    = S_m · H_A · 1e-4                       [cm³/g]
      ΔG°_KA  — W<0 basin integral (dGfromPMF.m convention):
                  KA_A   = ∫_{W<0} exp(-W/RT) dd                  [Å]
                  ΔG°_KA = -RT ln(c° · A_site · KA_A)

    Parameters
    ----------
    d_A : array-like
        Distance from clay Si surface in Å (increasing away from surface).
    pmf : array-like
        PMF W(d) in kJ/mol, bulk-referenced (W → 0 far from surface).
    T : float
        Temperature in K.  Default 298.15.
    surf_cut_A : float
        Surface cutoff in Å — points closer than this are excluded.
        Default 2.5.
    S_m_m2g : float
        Clay specific surface area in m²/g for Henry-law Kd.  Default 750.
    A_site_nm2 : float
        Adsorption site area in nm² for ΔG°_KA.  Default 1.0.
    c_std_A3 : float
        Standard concentration in Å⁻³.  Default 6.022e-4 (1 M).

    Usage
    -----
    >>> kd1 = ClayKd1D(d_A, pmf)
    >>> results = kd1.compute()
    >>> kd1.summary()
    >>> text, docx = kd1.write_adsorption_analysis(
    ...     compound_name='Aspirin', charge_type='negative')
    """

    _K_B = 8.314462618e-3   # kJ mol⁻¹ K⁻¹

    def __init__(self, d_A, pmf, T=298.15,
                 surf_cut_A=2.5, S_m_m2g=750.0,
                 A_site_nm2=1.0, c_std_A3=6.022e-4):
        self.d_A        = np.asarray(d_A,  dtype=float)
        self.pmf        = np.asarray(pmf,  dtype=float)
        self.T          = float(T)
        self.surf_cut_A = float(surf_cut_A)
        self.S_m_m2g    = float(S_m_m2g)
        self.A_site_nm2 = float(A_site_nm2)
        self.c_std_A3   = float(c_std_A3)
        self._RT        = self._K_B * self.T
        self._results   = None

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _cut_arrays(self):
        mask  = self.d_A >= self.surf_cut_A
        d     = self.d_A[mask]
        w     = self.pmf[mask]
        order = np.argsort(d)
        return d[order], w[order]

    def _find_saddle(self, d, w):
        min_idx = int(np.nanargmin(w))
        for k in range(min_idx, len(w) - 1):
            if w[k] <= 0.0 and w[k + 1] >= 0.0:
                dw   = w[k + 1] - w[k]
                frac = -w[k] / dw if abs(dw) > 1e-14 else 0.0
                return float(d[k] + frac * (d[k + 1] - d[k])), min_idx
        return float(d[-1]), min_idx

    @staticmethod
    def _log_trapz(d, w, RT):
        if len(d) < 2:
            return 0.0
        lf   = -w / RT
        lmax = float(np.max(lf))
        fs   = np.exp(lf - lmax)
        dd   = np.diff(d)
        return float(np.sum(0.5 * (fs[:-1] + fs[1:]) * dd) * np.exp(lmax))

    @staticmethod
    def _fwhm(d, w):
        neg_w = -w
        peak  = float(np.nanmax(neg_w))
        if peak <= 0:
            return np.nan
        half = peak / 2.0
        above = neg_w >= half
        li = int(np.argmax(above))
        ri = len(above) - 1 - int(np.argmax(above[::-1]))
        if li >= ri:
            return np.nan
        def _interp(i0, i1):
            if i0 < 0 or i1 >= len(d):
                return np.nan
            f0, f1 = neg_w[i0], neg_w[i1]
            d0, d1 = d[i0], d[i1]
            if abs(f1 - f0) < 1e-14:
                return (d0 + d1) / 2.0
            return d0 + (half - f0) / (f1 - f0) * (d1 - d0)
        dl = _interp(li - 1, li)
        dr = _interp(ri, ri + 1)
        return float(dr - dl) if (np.isfinite(dl) and np.isfinite(dr)) else np.nan

    # ------------------------------------------------------------------ #
    # compute                                                              #
    # ------------------------------------------------------------------ #

    def compute(self, verbose=True):
        """
        Compute all Kd quantities.  Results stored in ``self._results``.

        Returns
        -------
        dict with keys: dG_ads_kJmol, d_min_A, dG_pf_kJmol, Kd_pf_M,
            Kd_pf_uM, I_bound_A, H_henry_A, Kd_henry_cm3g, KA_A,
            dG_KA_kJmol, d_saddle_A, well_fwhm_A
        """
        d, w = self._cut_arrays()
        if len(d) < 3:
            raise ValueError("Fewer than 3 PMF points beyond surf_cut_A.")

        idx_min  = int(np.nanargmin(w))
        dG_ads   = float(w[idx_min])
        d_min    = float(d[idx_min])

        d_saddle, _ = self._find_saddle(d, w)
        bnd = d <= d_saddle
        d_b, w_b = d[bnd], w[bnd]

        I_bound = self._log_trapz(d_b, w_b, self._RT) if len(d_b) >= 2 else 0.0
        if I_bound > 0:
            Kd_pf_M = 1.0 / (self.c_std_A3 * I_bound)
            dG_pf   = -self._RT * np.log(self.c_std_A3 * I_bound)
        else:
            Kd_pf_M = np.nan
            dG_pf   = np.nan

        H_A = float(_trapezoid(np.exp(-w_b / self._RT) - 1.0, d_b)) if len(d_b) >= 2 else np.nan
        Kd_henry = float(self.S_m_m2g * H_A * 1e-4) if (np.isfinite(H_A) and H_A > 0) else np.nan

        wlt0 = w_b < 0.0
        if wlt0.sum() >= 2:
            KA_A  = self._log_trapz(d_b[wlt0], w_b[wlt0], self._RT)
            A_A2  = self.A_site_nm2 * 100.0
            dG_KA = (-self._RT * np.log(self.c_std_A3 * A_A2 * KA_A)
                     if KA_A > 0 else np.nan)
        else:
            KA_A, dG_KA = np.nan, np.nan

        fwhm = self._fwhm(d_b, w_b)

        self._results = dict(
            dG_ads_kJmol  = round(dG_ads,   2),
            d_min_A       = round(d_min,     2),
            dG_pf_kJmol   = round(float(dG_pf),   2) if np.isfinite(dG_pf)   else np.nan,
            Kd_pf_M       = float(Kd_pf_M)           if np.isfinite(Kd_pf_M) else np.nan,
            Kd_pf_uM      = float(Kd_pf_M * 1e6)     if np.isfinite(Kd_pf_M) else np.nan,
            I_bound_A     = round(float(I_bound), 4),
            H_henry_A     = round(float(H_A),     4)  if np.isfinite(H_A)     else np.nan,
            Kd_henry_cm3g = round(float(Kd_henry),2)  if np.isfinite(Kd_henry)else np.nan,
            KA_A          = round(float(KA_A),    4)  if np.isfinite(KA_A)    else np.nan,
            dG_KA_kJmol   = round(float(dG_KA),  2)  if np.isfinite(dG_KA)   else np.nan,
            d_saddle_A    = round(float(d_saddle),2),
            well_fwhm_A   = round(float(fwhm),    2)  if np.isfinite(fwhm)    else np.nan,
        )

        if verbose:
            self.summary()

        return self._results

    # ------------------------------------------------------------------ #
    # summary                                                              #
    # ------------------------------------------------------------------ #

    def summary(self):
        """Print a concise results table."""
        r = self._results
        if r is None:
            print("Call compute() first.")
            return
        sep = '─' * 55
        print(sep)
        print(f"  ClayKd1D results  (T = {self.T:.2f} K)")
        print(sep)
        print(f"  ΔG_ads (raw minimum)       : {r['dG_ads_kJmol']:>+8.2f} kJ/mol")
        print(f"  d_min                      : {r['d_min_A']:>8.2f} Å")
        print(f"  d_saddle                   : {r['d_saddle_A']:>8.2f} Å")
        print(f"  I_bound                    : {r['I_bound_A']:>8.4f} Å")
        print(f"  ΔG°_pf  (M1)               : {r['dG_pf_kJmol']:>+8.2f} kJ/mol")
        print(f"  Kd_pf   (M1)               : {r['Kd_pf_uM']:>8.2f} µM")
        print(f"  H_A     (M2)               : {r['H_henry_A']:>8.4f} Å")
        print(f"  Kd_henry(M2)               : {r['Kd_henry_cm3g']:>8.2f} cm³/g")
        print(f"  KA_A    (M3)               : {r['KA_A']:>8.4f} Å")
        print(f"  ΔG°_KA  (M3)               : {r['dG_KA_kJmol']:>+8.2f} kJ/mol")
        print(f"  Well FWHM                  : {r['well_fwhm_A']:>8.2f} Å")
        print(sep)

    # ------------------------------------------------------------------ #
    # write_adsorption_analysis                                            #
    # ------------------------------------------------------------------ #

    def write_adsorption_analysis(
            self,
            compound_name:        str   = 'Compound',
            charge_type:          str   = 'neutral',
            clay_type:            str   = 'MMT',
            output_dir                  = None,
            show_in_notebook:     bool  = False,
            save_docx:            bool  = True,
            docx_filename:        str   = None,
            figure_ref_pmf:       str   = 'Figure X',
            figure_ref_table:     str   = 'Table X',
            strong_threshold_kJ:  float = -10.0,
            moderate_threshold_kJ: float = -5.0,
            # ── batch mode ────────────────────────────────────────────
            drug_pmf_collections:  dict = None,
            si_A:                  float = None,
    ) -> tuple:
        """
        Generate written narrative analysis from compute() results.

        Single-compound mode
        --------------------
        Call compute() first, then call this method.
        ``drug_pmf_collections`` should be None.

        Batch mode
        ----------
        Pass ``drug_pmf_collections`` (the dict from the notebook) and
        ``si_A`` (Si surface position in Å).  All compounds are processed
        and written into a single Word document.  ``compute()`` does NOT
        need to be called beforehand.

        Parameters
        ----------
        show_in_notebook : bool
            Display HTML in Jupyter.  Default False to avoid cluttering output.
        drug_pmf_collections : dict, optional
            If provided, runs batch mode over all compounds.
            Format: {name: {'all_reps': {'pmf': {'DRUG': {'z_centers': ..., 'pmf': ...}}}}}
        si_A : float, optional
            Si surface z-position in Å.  Required when drug_pmf_collections is given.

        Returns
        -------
        analysis_text : str  (concatenated for batch)
        docx_path     : str or None
        """
        from pathlib import Path

        # ── BATCH MODE ────────────────────────────────────────────────
        if drug_pmf_collections is not None:
            if si_A is None:
                raise ValueError("si_A must be provided in batch mode.")

            all_texts  = []
            batch_doc  = None
            docx_path  = None

            if save_docx:
                try:
                    from docx import Document
                    from docx.shared import Pt, RGBColor
                    batch_doc = Document()
                    h = batch_doc.add_heading(
                        f'Drug Adsorption Report — {charge_type.capitalize()} Compounds  '
                        f'({clay_type})', level=1)
                    for run in h.runs:
                        run.font.color.rgb = RGBColor(0x2e, 0x40, 0x57)
                except ImportError:
                    batch_doc = None

            for cname, data in drug_pmf_collections.items():
                ir   = data['all_reps']['pmf']['DRUG']
                d_z  = np.asarray(ir['z_centers'], dtype=float)
                pmf  = np.asarray(ir['pmf'],       dtype=float)
                mask = d_z <= 0.0
                d_A  = d_z[mask] + si_A
                w    = pmf[mask]

                inst = ClayKd1D(d_A, w,
                                T          = self.T,
                                surf_cut_A = self.surf_cut_A,
                                S_m_m2g    = self.S_m_m2g,
                                A_site_nm2 = self.A_site_nm2,
                                c_std_A3   = self.c_std_A3)
                try:
                    inst.compute(verbose=False)
                except Exception as exc:
                    print(f"  Warning: {cname}: skipped ({exc})")
                    continue

                txt, _ = inst.write_adsorption_analysis(
                    compound_name         = cname.replace('_', ' ').title(),
                    charge_type           = charge_type,
                    clay_type             = clay_type,
                    output_dir            = output_dir,
                    show_in_notebook      = show_in_notebook,
                    save_docx             = False,   # handled below
                    figure_ref_pmf        = figure_ref_pmf,
                    figure_ref_table      = figure_ref_table,
                    strong_threshold_kJ   = strong_threshold_kJ,
                    moderate_threshold_kJ = moderate_threshold_kJ,
                )
                all_texts.append(txt)

                # append this compound's section to the batch document
                if batch_doc is not None:
                    from docx.shared import Pt, RGBColor
                    batch_doc.add_page_break()
                    h2 = batch_doc.add_heading(
                        cname.replace('_', ' ').title(), level=2)
                    for run in h2.runs:
                        run.font.color.rgb = RGBColor(0x2e, 0x40, 0x57)
                    p = batch_doc.add_paragraph()
                    rn = p.add_run(txt.strip())
                    rn.font.size = Pt(10)
                    rn.font.name = 'Courier New'

            if batch_doc is not None:
                if output_dir is None:
                    output_dir = Path.cwd()
                output_dir = Path(output_dir)
                if docx_filename is None:
                    docx_filename = f'adsorption_analysis_{charge_type}_all.docx'
                out_path = output_dir / docx_filename
                batch_doc.save(str(out_path))
                docx_path = str(out_path)
                print(f'Batch Word saved: {out_path}')

            return '\n'.join(all_texts), docx_path

        # ── SINGLE-COMPOUND MODE ──────────────────────────────────────
        if self._results is None:
            raise RuntimeError("Call compute() before write_adsorption_analysis().")

        r = self._results

        def _f(v, fmt='.2f', fallback='N/A'):
            try:
                return f'{float(v):{fmt}}' if np.isfinite(float(v)) else fallback
            except Exception:
                return fallback

        # classification
        dG_ka = r['dG_KA_kJmol']
        if np.isfinite(dG_ka):
            if   dG_ka <= strong_threshold_kJ:    cls = 'strong'
            elif dG_ka <= moderate_threshold_kJ:   cls = 'moderate'
            elif dG_ka < 0:                        cls = 'weak'
            else:                                  cls = 'non-adsorbing (net unfavourable at standard state)'
        else:
            cls = 'unknown'

        # charge context
        _ctx = {
            'positive': (
                'positively charged (cationic)',
                'electrostatic attraction with the negatively charged clay surface',
                'enhanced by favourable Coulombic interactions',
            ),
            'negative': (
                'negatively charged (anionic)',
                'electrostatic repulsion from the negatively charged clay surface',
                'driven primarily by non-electrostatic (van der Waals / hydrophobic) interactions',
            ),
            'neutral': (
                'electrically neutral',
                'no net electrostatic force from the clay surface',
                'driven by van der Waals, hydrophobic, and hydrogen-bonding interactions',
            ),
        }.get(charge_type, ('unknown charge state', '', ''))
        charge_desc, elec_ctx, driving_force = _ctx

        # distance geometry
        d_min_A = r['d_min_A']
        if np.isfinite(d_min_A):
            if   d_min_A < 4.0:  geometry = 'inner-sphere (direct surface contact)'
            elif d_min_A < 8.0:  geometry = 'outer-sphere (one or more water layers)'
            else:                 geometry = 'diffuse-layer association'
        else:
            geometry = 'unknown'

        # positive ΔG° explanation
        pos_str = ''
        if np.isfinite(dG_ka) and dG_ka > 0:
            crossover = 1.0 / (self.c_std_A3 * self.A_site_nm2 * 100.0)
            pos_str = (
                f"Note: ΔG°_KA > 0 does not mean {compound_name} never visits the surface. "
                f"The raw PMF minimum ΔG_ads = {_f(r['dG_ads_kJmol'])} kJ/mol confirms a genuine "
                f"attractive well. The positive ΔG°_KA arises because the well is too narrow to "
                f"overcome the entropic cost of confinement to {self.A_site_nm2} nm² at 1 M "
                f"standard concentration. Crossover requires ∫W<0 exp(-W/RT)dd ≥ {crossover:.1f} Å."
            )

        full_text = f"""
================================================================================
ADSORPTION THERMODYNAMICS REPORT — {compound_name.upper()}
================================================================================
Compound        : {compound_name}
Charge type     : {charge_desc}
Clay mineral    : {clay_type}  (S_m = {self.S_m_m2g:.0f} m²/g)
Temperature     : {self.T:.2f} K
Surface cutoff  : {self.surf_cut_A:.1f} Å
Standard state  : c° = {self.c_std_A3:.4e} Å⁻³  (1 M),  A_site = {self.A_site_nm2} nm²
--------------------------------------------------------------------------------

1. CLASSIFICATION
   {compound_name} shows {cls} adsorption onto {clay_type}.
   Adsorption is {driving_force} ({elec_ctx}).

2. THERMODYNAMIC QUANTITIES
   ΔG_ads (raw PMF minimum)       : {_f(r['dG_ads_kJmol']):>10} kJ/mol
   d_min  (distance at minimum)   : {_f(r['d_min_A']):>10} Å  →  {geometry}
   d_saddle (dividing surface)    : {_f(r['d_saddle_A']):>10} Å

   Method 1 — Roux 2004 partition-function:
     I_bound                      : {_f(r['I_bound_A'], '.4f'):>10} Å
     ΔG°_pf                       : {_f(r['dG_pf_kJmol']):>10} kJ/mol
     Kd_pf                        : {_f(r['Kd_pf_uM']):>10} µM

   Method 2 — Henry-law surface partition:
     H_A                          : {_f(r['H_henry_A'], '.4f'):>10} Å
     Kd_henry                     : {_f(r['Kd_henry_cm3g']):>10} cm³/g

   Method 3 — W<0 basin (dGfromPMF convention):
     KA_A                         : {_f(r['KA_A'], '.4f'):>10} Å
     ΔG°_KA                       : {_f(r['dG_KA_kJmol']):>10} kJ/mol

   Well FWHM                      : {_f(r['well_fwhm_A']):>10} Å

3. METHODS SUMMARY
   PMF W(d) supplied as a 1-D profile along d (distance from Si surface, Å).
   Saddle point: first zero-crossing of W(d) outward from the PMF minimum.

   M1  ΔG°_pf  = -RT ln(c° · ∫_cut^saddle exp(-W/RT) dd)
   M2  Kd      = S_m · ∫(exp(-W/RT)-1) dd · 1e-4
   M3  ΔG°_KA  = -RT ln(c° · A_site · ∫_{{W<0}} exp(-W/RT) dd)

{('4. POSITIVE ΔG° INTERPRETATION' + chr(10) + '   ' + pos_str) if pos_str else ''}

   See {figure_ref_pmf} for the PMF profile and {figure_ref_table} for the full table.
================================================================================
"""

        if show_in_notebook:
            try:
                from IPython.display import display, HTML

                def _sec(title, body):
                    return (
                        f'<div style="margin-bottom:14px;">'
                        f'<h3 style="font-family:Calibri,Arial,sans-serif;font-size:12pt;'
                        f'color:#2e4057;border-bottom:2px solid #2e4057;padding-bottom:3px;">'
                        f'{title}</h3>'
                        f'<p style="font-family:Calibri,Arial,sans-serif;font-size:11pt;'
                        f'line-height:1.6;white-space:pre-wrap;">{body.strip()}</p></div>'
                    )

                overview = (
                    f"<b>{compound_name}</b> — {charge_desc}<br>"
                    f"Classification: <b>{cls}</b><br>"
                    f"ΔG_ads = {_f(r['dG_ads_kJmol'])} kJ/mol &nbsp;|&nbsp; "
                    f"d_min = {_f(r['d_min_A'])} Å ({geometry})<br>"
                    f"ΔG°_pf (M1) = {_f(r['dG_pf_kJmol'])} kJ/mol, Kd = {_f(r['Kd_pf_uM'])} µM<br>"
                    f"Kd_henry (M2) = {_f(r['Kd_henry_cm3g'])} cm³/g<br>"
                    f"ΔG°_KA (M3) = {_f(r['dG_KA_kJmol'])} kJ/mol"
                )
                html_body = (
                    f'<div style="max-width:860px;margin:auto;">'
                    f'<h2 style="font-family:Calibri,Arial,sans-serif;color:#2e4057;'
                    f'border-bottom:3px solid #2e4057;padding-bottom:5px;">'
                    f'Adsorption Report — {compound_name}</h2>'
                    + _sec('1. Overview & Classification', overview)
                    + _sec('2. Methods',
                           f'PMF W(d) along distance from Si surface.\n'
                           f'M1: Roux 2004 partition-function integral.\n'
                           f'M2: Henry-law surface partition (S_m={self.S_m_m2g} m²/g).\n'
                           f'M3: W<0 basin integral, A_site={self.A_site_nm2} nm².\n'
                           f'Driving force: {driving_force}.')
                    + (_sec('3. Positive ΔG° Interpretation', pos_str) if pos_str else '')
                    + f'<p style="font-family:Calibri;font-size:9pt;color:#777;">'
                      f'See {figure_ref_pmf} and {figure_ref_table}.</p>'
                    + '</div>'
                )
                display(HTML(html_body))
            except ImportError:
                print(full_text)

        docx_path = None
        if save_docx:
            try:
                from docx import Document
                from docx.shared import Pt, RGBColor

                if output_dir is None:
                    output_dir = Path.cwd()
                output_dir = Path(output_dir)
                if docx_filename is None:
                    docx_filename = (f'adsorption_analysis_'
                                     f'{compound_name.lower().replace(" ","_")}.docx')

                doc = Document()
                h = doc.add_heading(f'Adsorption Report — {compound_name}', level=1)
                for run in h.runs:
                    run.font.color.rgb = RGBColor(0x2e, 0x40, 0x57)

                def _para(text, size=11):
                    p = doc.add_paragraph()
                    rn = p.add_run(text.strip())
                    rn.font.size = Pt(size)
                    rn.font.name = 'Calibri'

                def _h2(text):
                    h2 = doc.add_heading(text, level=2)
                    for run in h2.runs:
                        run.font.color.rgb = RGBColor(0x2e, 0x40, 0x57)

                _h2('1. Classification')
                _para(f'{compound_name} shows {cls} adsorption onto {clay_type}.\n'
                      f'Adsorption is {driving_force} ({elec_ctx}).')

                _h2('2. Thermodynamic Quantities')
                _para(
                    f'ΔG_ads  : {_f(r["dG_ads_kJmol"])} kJ/mol  '
                    f'(d_min = {_f(r["d_min_A"])} Å, {geometry})\n'
                    f'ΔG°_pf (M1) : {_f(r["dG_pf_kJmol"])} kJ/mol  |  '
                    f'Kd = {_f(r["Kd_pf_uM"])} µM\n'
                    f'Kd_henry (M2) : {_f(r["Kd_henry_cm3g"])} cm³/g\n'
                    f'ΔG°_KA (M3) : {_f(r["dG_KA_kJmol"])} kJ/mol  |  '
                    f'FWHM = {_f(r["well_fwhm_A"])} Å'
                )

                _h2('3. Methods')
                _para(
                    f'1-D PMF along distance from Si surface.\n'
                    f'M1: Roux 2004, c° = {self.c_std_A3:.4e} Å⁻³.\n'
                    f'M2: Henry-law, S_m = {self.S_m_m2g} m²/g.\n'
                    f'M3: W<0 basin, A_site = {self.A_site_nm2} nm².\n'
                    f'Saddle at d = {_f(r["d_saddle_A"])} Å.\n'
                    f'See {figure_ref_pmf} and {figure_ref_table}.'
                )

                if pos_str:
                    _h2('4. Positive ΔG° Interpretation')
                    _para(pos_str)

                out_path = output_dir / docx_filename
                doc.save(str(out_path))
                docx_path = str(out_path)
                print(f'Word saved: {out_path}')

            except ImportError:
                print('[write_adsorption_analysis] python-docx not installed.')

        return full_text, docx_path

    # ------------------------------------------------------------------ #
    # write_kd_methods — manuscript-style methods section                 #
    # ------------------------------------------------------------------ #

    def write_kd_methods(
            self,
            charge_type:     str   = 'neutral',
            clay_type:       str   = 'MMT',
            output_dir             = None,
            show_in_notebook: bool = True,
            save_docx:        bool = True,
            docx_filename:    str  = None,
            figure_ref_pmf:   str  = 'Figure X',
    ) -> tuple:
        """
        Write a manuscript-style Methods section for the Kd analysis,
        following the methods_writer.py convention:
          - flowing prose paragraphs (past tense)
          - equations as centred unicode lines
          - Times New Roman, justified, Pt(11)
          - white-page HTML in notebook
          - timestamp in filename

        The methodology is identical for all compounds regardless of charge.
        charge_type only affects the one sentence about the driving force.
        compute() does NOT need to be called first.

        Returns
        -------
        text : str   (plain-text version)
        docx_path : str or None
        """
        from datetime import datetime
        from pathlib import Path

        # ── charge context (only used for the driving-force sentence) ─
        _ctx = {
            'positive': (
                'positively charged (cationic)',
                'electrostatic attraction with the negatively charged clay surface',
            ),
            'negative': (
                'negatively charged (anionic)',
                'electrostatic repulsion from the negatively charged clay surface',
            ),
            'neutral': (
                'electrically neutral',
                'non-electrostatic interactions (van der Waals, hydrophobic, hydrogen bonding)',
            ),
        }.get(charge_type, ('compound', 'surface interactions'))
        charge_desc, interaction_desc = _ctx

        # ── build (kind, text) blocks ─────────────────────────────────
        blocks = [
            ('h1', 'Methods: Adsorption Free Energy and Dissociation Constant'),

            ('h2', 'Potential of Mean Force'),
            ('p',
             f'The adsorption free energy of each drug compound onto the {clay_type} clay '
             f'surface was characterised from the one-dimensional potential of mean force '
             f'(PMF) W(d), where d denotes the distance from the silicon oxide layer of the '
             f'clay surface in \u00e5ngstr\u00f6m. '
             f'The PMF was referenced to zero in bulk solution (W \u2192 0 as d \u2192 \u221e), '
             f'and only values beyond a surface cutoff of d \u2265 {self.surf_cut_A:.1f} \u00c5 '
             f'were retained to exclude the steric repulsion wall of the clay lattice. '
             f'All calculations were performed at T = {self.T:.2f} K '
             f'(RT = {self._RT:.3f} kJ mol\u207b\u00b9). '
             f'The PMF profiles are shown in {figure_ref_pmf}.'),

            ('h2', 'Dividing Surface (Saddle Point)'),
            ('p',
             f'The dividing surface d* separating the bound and unbound states was identified '
             f'as the first zero-crossing of W(d) outward from the PMF minimum, '
             f'i.e., the smallest d > d_min for which W(d*) = 0. '
             f'If no zero-crossing was found, the last data point was used as d*. '
             f'The bound region was therefore defined as d \u2264 d*.'),

            ('h2', 'Method 1 — Partition-Function Free Energy (Roux 2004)'),
            ('p',
             f'The standard free energy of adsorption was computed using the '
             f'one-dimensional partition-function method (Roux, Biophys. J. 86, 2004). '
             f'The partition integral over the bound region was evaluated as'),
            ('eq',
             f'I_bound = \u222b_cut^d* exp(\u2212W(d)/RT) dd   [\u00c5]'),
            ('p',
             f'using the numerically stable log-sum-exp trapezoidal rule. '
             f'The standard free energy and dissociation constant were then obtained as'),
            ('eq',
             f'\u0394G\u00b0_pf = \u2212RT ln(c\u00b0 \u00b7 I_bound)   [kJ mol\u207b\u00b9]'),
            ('eq',
             f'Kd_pf = 1 / (c\u00b0 \u00b7 I_bound)   [M]'),
            ('p',
             f'where the standard concentration was c\u00b0 = {self.c_std_A3:.4e} \u00c5\u207b\u00b3 '
             f'(equivalent to 1 mol L\u207b\u00b9 in molecular units). '
             f'A negative \u0394G\u00b0_pf indicates thermodynamically favourable adsorption '
             f'at the standard state.'),

            ('h2', 'Method 2 — Henry-Law Surface Partition Coefficient'),
            ('p',
             f'The excess surface adsorption relative to bulk was quantified via the '
             f'Henry-law integral'),
            ('eq',
             f'H_A = \u222b_cut^d* [exp(\u2212W(d)/RT) \u2212 1] dd   [\u00c5]'),
            ('p',
             f'The surface-water partition coefficient Kd was obtained by multiplying '
             f'by the specific surface area of {clay_type} '
             f'(S_m = {self.S_m_m2g:.0f} m\u00b2 g\u207b\u00b9)'),
            ('eq',
             f'Kd = S_m \u00b7 H_A \u00b7 10\u207b\u2074   [cm\u00b3 g\u207b\u00b9]'),
            ('p',
             f'This formulation is analogous to the calcKdfromPMF.m convention '
             f'and yields values directly comparable to experimental batch-adsorption '
             f'measurements. A Kd value above {10.0:.0f} cm\u00b3 g\u207b\u00b9 indicates '
             f'strong surface affinity.'),

            ('h2', 'Method 3 — Bound-Basin Free Energy (dGfromPMF Convention)'),
            ('p',
             f'The free energy of adsorption was also computed by integrating exclusively '
             f'over the energetically favourable (W < 0) region of the bound basin'),
            ('eq',
             f'K_A = \u222b_{{W<0}} exp(\u2212W(d)/RT) dd   [\u00c5]'),
            ('eq',
             f'\u0394G\u00b0_KA = \u2212RT ln(c\u00b0 \u00b7 A_site \u00b7 K_A)   [kJ mol\u207b\u00b9]'),
            ('p',
             f'where A_site = {self.A_site_nm2:.1f} nm\u00b2 is the assumed adsorption site area '
             f'(converted to \u00c5\u00b2: {self.A_site_nm2 * 100.0:.0f} \u00c5\u00b2). '
             f'This approach, analogous to the dGfromPMF.m MATLAB script, '
             f'isolates the enthalpically favourable basin and is the most physically '
             f'meaningful quantity for comparing binding affinities across compounds '
             f'with wells of different width and depth. '
             f'A positive \u0394G\u00b0_KA indicates that the well is too narrow to overcome '
             f'the entropic cost of confinement at 1 M standard concentration, '
             f'even when the PMF minimum is negative.'),

            ('h2', 'Well Geometry'),
            ('p',
             f'The width of the adsorption well was characterised by the full width at '
             f'half maximum (FWHM) of the inverted PMF (\u2212W(d)), evaluated within the '
             f'bound region d \u2264 d*. The position of the PMF minimum d_min provides '
             f'the preferred adsorption distance: values below 4 \u00c5 indicate '
             f'inner-sphere (direct contact) binding, values between 4 and 8 \u00c5 indicate '
             f'outer-sphere binding mediated by one or more water layers, and larger '
             f'values indicate diffuse-layer association.'),
        ]

        # ── plain text version ────────────────────────────────────────
        text_lines = []
        for kind, content in blocks:
            if kind == 'h1':
                text_lines.append(f'\n{"="*70}\n{content}\n{"="*70}')
            elif kind == 'h2':
                text_lines.append(f'\n{content}\n{"-"*len(content)}')
            elif kind == 'eq':
                text_lines.append(f'\n    {content}\n')
            else:
                text_lines.append(content)
        full_text = '\n'.join(text_lines)

        # ── notebook display ──────────────────────────────────────────
        if show_in_notebook:
            try:
                from IPython.display import display, HTML

                css = """
<style>
.kd-methods-page {
    max-width: 860px; margin: 16px 0;
    padding: 32px 40px; background: #ffffff;
    border: 1px solid #d0d0d0; border-radius: 4px;
    font-family: "Times New Roman", Times, serif;
    font-size: 11pt; line-height: 1.7; color: #111;
}
.kd-methods-page h1 {
    font-size: 13pt; font-weight: bold;
    text-align: center; margin-bottom: 18px;
}
.kd-methods-page h2 {
    font-size: 11pt; font-weight: bold;
    margin-top: 16px; margin-bottom: 4px;
}
.kd-methods-page p  { text-align: justify; margin: 6px 0; }
.kd-methods-page .eq {
    text-align: center; font-style: italic;
    margin: 8px 0; padding: 4px 0;
}
</style>
"""
                html_parts = [css, '<div class="kd-methods-page">']
                for kind, content in blocks:
                    if kind == 'h1':
                        html_parts.append(f'<h1>{content}</h1>')
                    elif kind == 'h2':
                        html_parts.append(f'<h2>{content}</h2>')
                    elif kind == 'eq':
                        html_parts.append(f'<p class="eq">{content}</p>')
                    else:
                        html_parts.append(f'<p>{content}</p>')
                html_parts.append('</div>')
                display(HTML(''.join(html_parts)))
            except ImportError:
                print(full_text)

        # ── Word document ─────────────────────────────────────────────
        docx_path = None
        if save_docx:
            try:
                from docx import Document
                from docx.enum.text import WD_ALIGN_PARAGRAPH
                from docx.shared import Pt, RGBColor

                def _sanitize(s):
                    return ''.join(c for c in s if c in '\t\n\r' or ord(c) >= 32)

                if output_dir is None:
                    output_dir = Path.cwd()
                output_dir = Path(output_dir)
                if docx_filename is None:
                    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                    docx_filename = f'kd_methods_{ts}.docx'

                doc = Document()

                for sty in ('Heading 1', 'Heading 2'):
                    if sty in doc.styles:
                        doc.styles[sty].font.name  = 'Times New Roman'
                        doc.styles[sty].font.color.rgb = RGBColor(0, 0, 0)

                doc.styles['Normal'].font.name = 'Times New Roman'
                doc.styles['Normal'].font.size = Pt(11)

                for kind, content in blocks:
                    content = _sanitize(content)
                    if kind == 'h1':
                        h = doc.add_heading(content, level=1)
                        h.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        for run in h.runs:
                            run.font.name  = 'Times New Roman'
                            run.font.color.rgb = RGBColor(0, 0, 0)
                    elif kind == 'h2':
                        h = doc.add_heading(content, level=2)
                        for run in h.runs:
                            run.font.name  = 'Times New Roman'
                            run.font.color.rgb = RGBColor(0, 0, 0)
                    elif kind == 'eq':
                        p = doc.add_paragraph(content)
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        for run in p.runs:
                            run.font.name  = 'Times New Roman'
                            run.font.size  = Pt(11)
                            run.font.italic = True
                    else:
                        p = doc.add_paragraph(content)
                        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                        p.paragraph_format.space_after = Pt(6)
                        for run in p.runs:
                            run.font.name = 'Times New Roman'
                            run.font.size = Pt(11)

                out_path = output_dir / docx_filename
                doc.save(str(out_path))
                docx_path = str(out_path)
                print(f'\u2713 Methods Word saved: {out_path}')

            except ImportError:
                print('[write_kd_methods] python-docx not installed.')

        return full_text, docx_path


# ============================================================================
# DrugCorrelationPlotter
# ============================================================================

class DrugCorrelationPlotter:
    """
    Create publication-ready correlation plots between PMF and FEP data.
    
    Works with merged DataFrames from DrugDataMerger to visualize relationships
    between PMF-derived thermodynamics and FEP-derived LogP descriptors.
    
    Parameters
    ----------
    merged_df : pd.DataFrame
        Merged dataset from DrugDataMerger.merge_datasets()
    font_family : str
        Font for all text. Default 'DejaVu Sans'
    font_size : int
        Base font size in points. Default 18
    water_model : str
        Water model to use for FEP columns: 'spc' or 'spce'. Default 'spc'
        - 'spc': Uses columns without _spce suffix (logP_o_w, dG_water, etc.)
        - 'spce': Uses columns with _spce suffix (logP_o_w_spce, dG_water_spce, etc.)
    
    Usage
    -----
    >>> from ClayPath import DrugDataMerger, DrugCorrelationPlotter
    >>> merger = DrugDataMerger(pmf_csv, fep_spc_csv, fep_spce_csv)
    >>> merged_df = merger.merge_datasets()
    >>> 
    >>> # Use SPC water model (default - matches clay simulations)
    >>> plotter = DrugCorrelationPlotter(merged_df, font_family='Times New Roman', water_model='spc')
    >>> plotter.plot_correlation('dG_ads_kJmol', 'logP_o_w', color_by='MW')
    >>> 
    >>> # Use SPCE water model
    >>> plotter_spce = DrugCorrelationPlotter(merged_df, water_model='spce')
    >>> plotter_spce.plot_correlation('dG_ads_kJmol', 'logP_o_w_spce', color_by='MW')
    """
    
    def __init__(self, merged_df, font_family='DejaVu Sans', font_size=18, water_model='spc'):
        import pandas as pd
        import matplotlib.pyplot as plt
        
        self.df = merged_df.copy()
        self.font_family = font_family
        self.font_size = font_size
        self.water_model = water_model.lower()
        
        if self.water_model not in ['spc', 'spce']:
            raise ValueError(f"water_model must be 'spc' or 'spce', got '{water_model}'")
        
        # Apply font settings so plotter can override global rcParams
        plt.rcParams['font.family'] = font_family
        plt.rcParams['font.size'] = font_size
        plt.rcParams['mathtext.fontset'] = 'stix'
        plt.rcParams['axes.unicode_minus'] = False
    
    # ------------------------------------------------------------------ #
    # plot_correlation — single correlation plot with statistics         #
    # ------------------------------------------------------------------ #
    
    def plot_correlation(
        self,
        x_col,
        y_col,
        color_by=None,
        size_by=None,
        size_scale=1.0,
        x_err_col=None,
        y_err_col=None,
        xlabel=None,
        ylabel=None,
        title=None,
        cbar_label=None,
        colormap='viridis',
        show_fit=True,
        show_unity=False,
        fit_equation_loc='upper left',
        show_fit_equation=True,
        show_p_value=True,
        fit_equation_fontsize=None,
        fit_equation_fontweight='normal',
        fit_equation_bg_alpha=0.8,
        fit_equation_frame_on=True,
        fit_equation_frame_alpha=1.0,
        figsize=(10, 8),
        # typography
        show_title=True,
        title_fontsize=None,
        title_fontweight='bold',
        label_fontsize=None,
        label_fontweight='normal',
        tick_fontsize=None,
        tick_fontweight='normal',
        # legend
        show_legend=True,
        legend_loc='best',
        legend_ncol=1,
        legend_frameon=True,
        legend_framealpha=0.8,
        legend_fontsize=None,
        # grid
        show_grid=True,
        grid_alpha=0.3,
        # save
        output_path=None,
        individual_output_path=None,
        save_combined_figure=True,
        transparent_bg=False,
        dpi=300,
        show=True,
        annotate_compounds=False,
        compound_col='Compound',
        annotation_numbering_col=None,
        annotation_numbering_ascending=False,
        annotation_text_color='black',
        annotation_fill_color='white',
        annotation_fill_alpha=0.7,
        annotation_frame_color='black',
        annotation_frame_alpha=1.0,
        annotation_frame_linewidth=0.5,
        marker_fill_color='steelblue',
        marker_fill_alpha=0.7,
        marker_frame_color='black',
        marker_frame_alpha=1.0,
        marker_frame_linewidth=1.5,
    ):
        """
        Create scatter plot with linear regression and statistics.
        
        Parameters
        ----------
        x_col : str
            Column name for x-axis (e.g., 'dG_ads_kJmol')
        y_col : str
            Column name for y-axis (e.g., 'logP_o_w')
        color_by : str, optional
            Column name for color coding (e.g., 'MW', 'dG_water')
        size_by : str, optional
            Column name for marker size scaling (e.g., 'MW'). Default None (fixed size)
        size_scale : float
            Scaling factor for marker sizes when size_by is used. Default 1.0
        x_err_col : str, optional
            Column name for x-axis error bars
        y_err_col : str, optional
            Column name for y-axis error bars
        xlabel : str, optional
            Custom x-axis label (auto-generated if None)
        ylabel : str, optional
            Custom y-axis label (auto-generated if None)
        title : str, optional
            Plot title
        cbar_label : str, optional
            Colorbar label (if color_by is used)
        colormap : str
            Matplotlib colormap name. Default 'viridis'
        show_fit : bool
            Show linear regression fit and equation. Default True
        show_unity : bool
            Show y=x unity line. Default False
        fit_equation_loc : str
            Location for fit equation text. Default 'upper left'
        figsize : tuple
            Figure size (width, height) in inches. Default (10, 8)
        output_path : str, optional
            Save path for figure (e.g., 'correlation.png')
        dpi : int
            Resolution for saved figure. Default 300
        show : bool
            Display figure. Default True
        annotate_compounds : bool
            Add numbered annotations to each point. Default False
        compound_col : str
            Column name containing compound names. Default 'Compound'
        annotation_text_color : str
            Color of the annotation number text. Default 'black'
        annotation_fill_color : str
            Background color for annotation box. Default 'white'
        annotation_fill_alpha : float
            Transparency of annotation background (0=invisible, 1=opaque). Default 0.7
        annotation_frame_color : str
            Border color for annotation box. Default 'black'
        annotation_frame_alpha : float
            Transparency of annotation border (0=invisible, 1=opaque). Default 1.0
        annotation_frame_linewidth : float
            Width of annotation box border. Default 0.5
        marker_fill_color : str
            Fill color for scatter markers (used when color_by=None). Default 'steelblue'
        marker_fill_alpha : float
            Transparency of marker fill (0=invisible, 1=opaque). Default 0.7
        marker_frame_color : str
            Edge color for scatter markers. Default 'black'
        marker_frame_alpha : float
            Transparency of marker edge (0=invisible, 1=opaque). Default 1.0
        marker_frame_linewidth : float
            Width of marker edge. Default 1.5
        
        Returns
        -------
        fig, ax : matplotlib figure and axis
        stats : dict
            {'slope', 'intercept', 'r_value', 'p_value', 'std_err', 'n'}
        compound_key : dict (only if annotate_compounds=True)
            {1: 'compound_name_1', 2: 'compound_name_2', ...}
        """
        import matplotlib.pyplot as plt
        import numpy as np
        from scipy.stats import linregress
        
        # Drop rows with missing values in required columns
        required_cols = [x_col, y_col]
        if color_by:
            required_cols.append(color_by)
        if size_by:
            required_cols.append(size_by)
        if x_err_col:
            required_cols.append(x_err_col)
        if y_err_col:
            required_cols.append(y_err_col)
        if annotate_compounds and compound_col in self.df.columns:
            required_cols.append(compound_col)
        if annotate_compounds and annotation_numbering_col and annotation_numbering_col in self.df.columns:
            if annotation_numbering_col not in required_cols:
                required_cols.append(annotation_numbering_col)
        
        plot_df = self.df[required_cols].dropna()
        
        if len(plot_df) == 0:
            raise ValueError(f"No valid data for {x_col} vs {y_col}")
        
        # sort for annotation numbering only (scatter positions unaffected)
        if annotate_compounds and annotation_numbering_col and annotation_numbering_col in plot_df.columns:
            plot_df = plot_df.sort_values(annotation_numbering_col,
                                          ascending=annotation_numbering_ascending).reset_index(drop=True)
        
        x = plot_df[x_col].values
        y = plot_df[y_col].values
        
        # Get error bars if provided
        x_err = plot_df[x_err_col].values if x_err_col and x_err_col in plot_df.columns else None
        y_err = plot_df[y_err_col].values if y_err_col and y_err_col in plot_df.columns else None
        
        # Get color values
        colors = plot_df[color_by].values if color_by else None
        
        # Get marker sizes
        if size_by:
            sizes = plot_df[size_by].values * size_scale
        else:
            sizes = 150  # Default fixed size
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Prepare marker edge properties
        if marker_frame_alpha == 0:
            edge_color = 'none'
            edge_width = 0
        else:
            edge_color = marker_frame_color
            edge_width = marker_frame_linewidth
            # Adjust edge width for partial transparency
            if marker_frame_alpha < 1.0:
                edge_width = marker_frame_linewidth * marker_frame_alpha
        
        # Scatter plot
        if colors is not None:
            scatter = ax.scatter(
                x, y, 
                c=colors, 
                cmap=colormap,
                s=sizes, 
                alpha=marker_fill_alpha,
                edgecolors=edge_color,
                linewidth=edge_width,
            )
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label(cbar_label or color_by, fontsize=self.font_size)
        else:
            ax.scatter(
                x, y,
                s=sizes,
                alpha=marker_fill_alpha,
                edgecolors=edge_color,
                linewidth=edge_width,
                color=marker_fill_color,
            )
        
        # Error bars
        if x_err is not None or y_err is not None:
            ax.errorbar(
                x, y,
                xerr=x_err,
                yerr=y_err,
                fmt='none',
                ecolor='gray',
                alpha=0.5,
                capsize=3,
            )
        
        # Compound annotations
        compound_key = None
        if annotate_compounds and compound_col in plot_df.columns:
            compound_names = plot_df[compound_col].values
            compound_key = {i+1: name for i, name in enumerate(compound_names)}
            
            for i, (xi, yi) in enumerate(zip(x, y)):
                # Build bbox dict with user-specified styling
                bbox_dict = {
                    'boxstyle': 'round,pad=0.3',
                    'facecolor': annotation_fill_color,
                    'alpha': annotation_fill_alpha,
                    'linewidth': annotation_frame_linewidth,
                }
                
                # Handle frame visibility
                if annotation_frame_alpha == 0:
                    bbox_dict['edgecolor'] = 'none'
                else:
                    bbox_dict['edgecolor'] = annotation_frame_color
                    # Note: matplotlib bbox alpha affects both face and edge
                    # To make edge more/less visible, we adjust linewidth or use 'none'
                    if annotation_frame_alpha < 1.0:
                        # Reduce perceived frame opacity by thinning the line
                        bbox_dict['linewidth'] = annotation_frame_linewidth * annotation_frame_alpha
                
                ax.annotate(
                    str(i+1),
                    xy=(xi, yi),
                    xytext=(8, 8),
                    textcoords='offset points',
                    fontsize=self.font_size - 4,
                    color=annotation_text_color,
                    bbox=bbox_dict,
                )
        
        # Linear regression
        stats = {}
        if show_fit:
            slope, intercept, r_value, p_value, std_err = linregress(x, y)
            stats = {
                'slope': slope,
                'intercept': intercept,
                'r_value': r_value,
                'p_value': p_value,
                'std_err': std_err,
                'n': len(x),
            }
            
            # Fit line
            x_fit = np.linspace(x.min(), x.max(), 100)
            y_fit = slope * x_fit + intercept
            ax.plot(x_fit, y_fit, 'r--', linewidth=2, label='Linear fit')
            
            if show_fit_equation:
                eq_text = (
                    f'y = {slope:.3f}x + {intercept:.3f}\n'
                    f'R² = {r_value**2:.3f}'
                    + (f'\np = {p_value:.2e}' if show_p_value else '')
                )
                _eq_fs = fit_equation_fontsize if fit_equation_fontsize is not None else (tick_fontsize or (self.font_size - 2))
                if isinstance(fit_equation_loc, (tuple, list)):
                    _ex, _ey = fit_equation_loc[0] / 100.0, fit_equation_loc[1] / 100.0
                    _eha = 'right' if _ex > 0.5 else 'left'
                    _eva = 'top'   if _ey > 0.5 else 'bottom'
                else:
                    _ex  = 0.05 if 'left'  in fit_equation_loc else 0.95
                    _ey  = 0.95 if 'upper' in fit_equation_loc else 0.05
                    _eha = 'left'   if 'left'  in fit_equation_loc else 'right'
                    _eva = 'top'    if 'upper' in fit_equation_loc else 'bottom'
                _eq_bbox = (dict(boxstyle='round', facecolor='white',
                                 alpha=fit_equation_bg_alpha,
                                 edgecolor=(0, 0, 0, fit_equation_frame_alpha))
                            if fit_equation_frame_on else None)
                ax.text(_ex, _ey, eq_text, transform=ax.transAxes,
                        fontsize=_eq_fs, fontweight=fit_equation_fontweight,
                        verticalalignment=_eva, horizontalalignment=_eha,
                        bbox=_eq_bbox)
        
        # Unity line
        if show_unity:
            lims = [
                np.min([ax.get_xlim(), ax.get_ylim()]),
                np.max([ax.get_xlim(), ax.get_ylim()]),
            ]
            ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=1.5, label='y = x')
        
        # Labels
        _lfs = label_fontsize or self.font_size
        _tfs = tick_fontsize or (self.font_size - 2)
        _lgfs = legend_fontsize or (self.font_size - 2)
        _tifs = title_fontsize or (self.font_size + 2)
        ax.set_xlabel(xlabel or self._format_label(x_col), fontsize=_lfs, fontweight=label_fontweight)
        ax.set_ylabel(ylabel or self._format_label(y_col), fontsize=_lfs, fontweight=label_fontweight)
        if title and show_title:
            ax.set_title(title, fontsize=_tifs, fontweight=title_fontweight)
        elif not show_title:
            ax.set_title('')
        
        ax.grid(show_grid, alpha=grid_alpha, linestyle='--')
        ax.tick_params(labelsize=_tfs)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight(tick_fontweight)
        
        if show_legend and (show_fit or show_unity):
            ax.legend(fontsize=_lgfs, loc=legend_loc, ncol=legend_ncol,
                     frameon=legend_frameon, framealpha=legend_framealpha)
        
        plt.tight_layout()
        
        # Save
        if output_path and save_combined_figure:
            import os
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'Saved: {output_path}')
        
        if show:
            plt.show()
        else:
            plt.close(fig)
        
        if annotate_compounds and compound_key is not None:
            return fig, ax, stats, compound_key
        else:
            return fig, ax, stats
    
    # ------------------------------------------------------------------ #
    # plot_multipanel — compare multiple correlations in one figure      #
    # ------------------------------------------------------------------ #
    
    def plot_multipanel(
        self,
        correlations,
        nrows=2,
        ncols=2,
        figsize=(16, 14),
        individual_figsize=(8, 6),
        # typography
        show_title=True,
        title_fontsize=None,
        title_fontweight='bold',
        label_fontsize=None,
        label_fontweight='normal',
        tick_fontsize=None,
        tick_fontweight='normal',
        # legend
        show_legend=True,
        legend_loc='best',
        legend_ncol=1,
        legend_frameon=True,
        legend_framealpha=0.8,
        legend_fontsize=None,
        # grid
        show_grid=True,
        grid_alpha=0.3,
        # fit equation annotation
        show_fit_equation=True,
        show_p_value=True,
        fit_equation_loc='upper left',
        fit_equation_fontsize=None,
        fit_equation_fontweight='normal',
        fit_equation_bg_alpha=0.8,
        fit_equation_frame_on=True,
        fit_equation_frame_alpha=1.0,
        # save
        output_path=None,
        save_combined_figure=True,
        show_individual_figures=False,
        save_individual_figures=False,
        individual_output_dir=None,
        transparent_bg=False,
        dpi=300,
        show=True,
    ):
        """
        Create multi-panel figure comparing different correlations.
        
        Parameters
        ----------
        correlations : list of dict
            Each dict contains parameters for plot_correlation():
            [
                {'x_col': 'dG_ads_kJmol', 'y_col': 'logP_o_w', 'title': 'Panel A'},
                {'x_col': 'Kd_uM', 'y_col': 'logP_w_cads', 'title': 'Panel B'},
                ...
            ]
        nrows, ncols : int
            Grid layout. Default 2x2
        figsize : tuple
            Overall figure size. Default (16, 14)
        output_path : str, optional
            Save path for combined figure
        dpi : int
            Resolution. Default 300
        show : bool
            Display figure. Default True
        
        Returns
        -------
        fig, axes : matplotlib figure and array of axes
        all_stats : list of dict
            Statistics for each panel
        """
        import matplotlib.pyplot as plt
        import numpy as np
        import os
        from scipy.stats import linregress
        
        # Pre-compute typography sizes once
        _lfs  = label_fontsize  or (self.font_size - 2)
        _tfs  = tick_fontsize   or (self.font_size - 4)
        _lgfs = legend_fontsize or (self.font_size - 2)
        _tifs = title_fontsize  or self.font_size
        # Apply legend frame setting globally so seaborn can't override
        plt.rcParams['legend.frameon'] = legend_frameon
        
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        axes = np.atleast_1d(axes).flatten()
        all_stats = []
        
        for idx, (ax, corr_params) in enumerate(zip(axes, correlations)):
            x_col = corr_params['x_col'];  y_col    = corr_params['y_col']
            color_by   = corr_params.get('color_by')
            x_err_col  = corr_params.get('x_err_col')
            y_err_col  = corr_params.get('y_err_col')
            colormap_i = corr_params.get('colormap', 'viridis')
            cbar_lbl_i = corr_params.get('cbar_label') or color_by
            panel_title = corr_params.get('title', f'Panel {chr(65 + idx)}')
            
            # build column list — only include columns that actually exist
            required_cols = [c for c in [x_col, y_col, color_by, x_err_col, y_err_col]
                             if c and c in self.df.columns]
            missing = [c for c in [x_col, y_col] if c not in self.df.columns]
            if missing:
                ax.text(0.5, 0.5, f'Missing: {missing}', ha='center', va='center',
                       transform=ax.transAxes)
                continue
            
            plot_df = self.df[required_cols].dropna()
            if len(plot_df) == 0:
                ax.text(0.5, 0.5, f'No data\n{x_col} vs {y_col}',
                       ha='center', va='center', transform=ax.transAxes)
                continue
            
            x      = plot_df[x_col].values;    y      = plot_df[y_col].values
            colors = plot_df[color_by].values   if color_by  and color_by  in plot_df.columns else None
            x_err  = plot_df[x_err_col].values  if x_err_col and x_err_col in plot_df.columns else None
            y_err  = plot_df[y_err_col].values  if y_err_col and y_err_col in plot_df.columns else None
            
            slope, intercept, r_value, p_value, _ = linregress(x, y)
            all_stats.append({'panel': panel_title, 'x_col': x_col, 'y_col': y_col,
                              'slope': slope, 'intercept': intercept,
                              'r_value': r_value, 'p_value': p_value, 'n': len(x)})
            
            def _draw_panel(axi, add_cbar=True):
                if colors is not None:
                    sc = axi.scatter(x, y, c=colors, cmap=colormap_i,
                                    s=100, alpha=0.7, edgecolors='black', linewidth=1)
                    if add_cbar:
                        cb = axi.figure.colorbar(sc, ax=axi)
                        if cbar_lbl_i:
                            cb.set_label(cbar_lbl_i, fontsize=_lfs)
                else:
                    axi.scatter(x, y, s=100, alpha=0.7, edgecolors='black',
                               linewidth=1, color='steelblue')
                if x_err is not None or y_err is not None:
                    axi.errorbar(x, y, xerr=x_err, yerr=y_err,
                                fmt='none', ecolor='gray', alpha=0.5, capsize=3)
                x_fit = np.linspace(x.min(), x.max(), 100)
                axi.plot(x_fit, slope * x_fit + intercept, 'r--',
                        linewidth=2, label='Linear fit')
                if show_fit_equation:
                    eq = (f'R² = {r_value**2:.3f}'
                          + (f'\np = {p_value:.2e}' if show_p_value else ''))
                    _eq_fs = fit_equation_fontsize if fit_equation_fontsize is not None else _tfs
                    if isinstance(fit_equation_loc, (tuple, list)):
                        _ex, _ey = fit_equation_loc[0] / 100.0, fit_equation_loc[1] / 100.0
                        _eha = 'right' if _ex > 0.5 else 'left'
                        _eva = 'top'   if _ey > 0.5 else 'bottom'
                    else:
                        _ex  = 0.05 if 'left'  in fit_equation_loc else 0.95
                        _ey  = 0.95 if 'upper' in fit_equation_loc else 0.05
                        _eha = 'left'   if 'left'  in fit_equation_loc else 'right'
                        _eva = 'top'    if 'upper' in fit_equation_loc else 'bottom'
                    _eq_bbox = (dict(boxstyle='round', facecolor='white',
                                     alpha=fit_equation_bg_alpha,
                                     edgecolor=(0, 0, 0, fit_equation_frame_alpha))
                                if fit_equation_frame_on else None)
                    axi.text(_ex, _ey, eq, transform=axi.transAxes,
                             fontsize=_eq_fs, fontweight=fit_equation_fontweight,
                             verticalalignment=_eva, horizontalalignment=_eha,
                             bbox=_eq_bbox)
                _xl = corr_params.get('xlabel') or self._format_label(x_col)
                _yl = corr_params.get('ylabel') or self._format_label(y_col)
                axi.set_xlabel(_xl, fontsize=_lfs, fontweight=label_fontweight)
                axi.set_ylabel(_yl, fontsize=_lfs, fontweight=label_fontweight)
                if show_title:
                    axi.set_title(panel_title, fontsize=_tifs, fontweight=title_fontweight)
                else:
                    axi.set_title('')
                axi.grid(show_grid, alpha=grid_alpha, linestyle='--')
                axi.tick_params(labelsize=_tfs)
                for tick in axi.get_xticklabels() + axi.get_yticklabels():
                    tick.set_fontweight(tick_fontweight)
                if show_legend:
                    handles, labels = axi.get_legend_handles_labels()
                    if handles:
                        leg = axi.legend(fontsize=_lgfs, loc=legend_loc, ncol=legend_ncol,
                                        frameon=legend_frameon, framealpha=legend_framealpha)
                        if leg is not None:
                            leg.set_frame_on(legend_frameon)
            
            _draw_panel(ax, add_cbar=True)
            
            # Individual figure — plt.ioff() prevents Jupyter inline from auto-displaying
            if save_individual_figures or show_individual_figures:
                plt.ioff()
                fig_ind, ax_ind = plt.subplots(figsize=individual_figsize)
                try:
                    _draw_panel(ax_ind, add_cbar=True)
                    plt.tight_layout()
                    if save_individual_figures and individual_output_dir:
                        os.makedirs(individual_output_dir, exist_ok=True)
                        # replace ALL characters that are invalid in filenames
                        safe = (panel_title.replace(' ', '_').replace('$', '')
                                .replace('{','').replace('}','').replace('(','').replace(')','')
                                .replace('/','_').replace('\\','_').replace(':','').replace('*','')
                                .replace('?','').replace('"','').replace('<','').replace('>','')
                                .replace('|',''))
                        fname_i = os.path.join(individual_output_dir, f'panel_{safe}.png')
                        plt.savefig(fname_i, dpi=dpi, bbox_inches='tight', transparent=transparent_bg)
                        print(f'\u2713 Saved: {fname_i}')
                    if show_individual_figures:
                        plt.show()
                    else:
                        plt.close(fig_ind)
                except Exception as e:
                    print(f'\u26a0  panel {panel_title} individual figure failed: {e}')
                    plt.close(fig_ind)
                finally:
                    plt.ion()
        
        # Hide unused panels
        for idx in range(len(correlations), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        if output_path and save_combined_figure:
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'\u2713 Saved: {output_path}')
        if show:
            plt.show()
        else:
            plt.close(fig)
        
        return fig, axes, all_stats
    # plot_computed_vs_experimental_logP — FEP validation plot          #
    # ------------------------------------------------------------------ #
    
    def plot_computed_vs_experimental_logP(
        self,
        experimental_logP,
        computed_logP,
        solvation_energies=None,
        molecular_weights=None,
        errors=None,
        xlabel='Experimental LogP',
        ylabel='Computed LogP (FEP)',
        cbar_label='ΔG$_{water}$ (kJ/mol)',
        title='FEP LogP Validation',
        show_unity_line=True,
        show_fit=True,
        fit_equation_loc='upper left',
        figsize=(10, 8),
        output_path=None,
        dpi=300,
        show=True,
    ):
        """
        Plot computed LogP (FEP) against experimental/database LogP values.
        
        This method creates a validation plot comparing FEP-derived LogP values
        with experimental measurements or computational predictions (ChEMBL, XLogP3, etc).
        
        Parameters
        ----------
        experimental_logP : array-like
            Reference LogP values (experimental or computed from database)
        computed_logP : array-like
            FEP-derived LogP values
        solvation_energies : array-like, optional
            Solvation free energies for color-coding (e.g., ΔG_water)
        molecular_weights : array-like, optional
            Molecular weights for bubble sizing
        errors : array-like, optional
            Error bars for computed_logP (e.g., bootstrapped standard errors)
        xlabel : str
            Label for x-axis. Default 'Experimental LogP'
        ylabel : str
            Label for y-axis. Default 'Computed LogP (FEP)'
        cbar_label : str
            Colorbar label when solvation_energies is provided. Default 'ΔG$_{water}$ (kJ/mol)'
        title : str
            Plot title. Default 'FEP LogP Validation'
        show_unity_line : bool
            Show y=x reference line. Default True
        show_fit : bool
            Show linear regression fit. Default True
        fit_equation_loc : str
            Location for fit equation. Default 'upper left'
        figsize : tuple
            Figure dimensions. Default (10, 8)
        output_path : str, optional
            Path to save figure (e.g., 'fep_validation.png')
        dpi : int
            Resolution for saved figure. Default 300
        show : bool
            Display the figure. Default True
        
        Returns
        -------
        fig, ax : matplotlib figure and axis
        fit_params : dict
            Linear regression statistics: {'slope', 'intercept', 'r_value', 'p_value', 'std_err', 'n'}
        
        Examples
        --------
        >>> plotter = DrugCorrelationPlotter(merged_df, water_model='spc')
        >>> fig, ax, stats = plotter.plot_computed_vs_experimental_logP(
        ...     experimental_logP=chembl_logP,
        ...     computed_logP=merged_df['logP_o_w'].values,  # Uses SPC by water_model
        ...     solvation_energies=merged_df['dG_water'].values,
        ...     errors=merged_df['logP_o_w_error'].values,
        ...     xlabel='ChEMBL LogP (experimental)',
        ...     output_path='figures/fep_vs_chembl.png'
        ... )
        """
        import matplotlib.pyplot as plt
        import numpy as np
        from scipy.stats import linregress
        
        # Convert to arrays
        x = np.asarray(experimental_logP)
        y = np.asarray(computed_logP)
        
        if len(x) != len(y):
            raise ValueError(f"experimental_logP (n={len(x)}) and computed_logP (n={len(y)}) must have same length")
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Determine coloring scheme
        if solvation_energies is not None:
            c_vals = np.asarray(solvation_energies)
            if molecular_weights is not None:
                sizes = np.asarray(molecular_weights) * 3  # Scale for visibility
            else:
                sizes = 150
            
            scatter = ax.scatter(
                x, y,
                c=c_vals,
                s=sizes,
                cmap='viridis',
                alpha=0.7,
                edgecolors='black',
                linewidth=1.5,
            )
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label(cbar_label, fontsize=self.font_size)
        else:
            if molecular_weights is not None:
                sizes = np.asarray(molecular_weights) * 3
            else:
                sizes = 150
            
            ax.scatter(
                x, y,
                s=sizes,
                alpha=0.7,
                color='steelblue',
                edgecolors='black',
                linewidth=1.5,
            )
        
        # Add error bars if provided
        if errors is not None:
            err_vals = np.asarray(errors)
            ax.errorbar(
                x, y,
                yerr=err_vals,
                fmt='none',
                ecolor='gray',
                alpha=0.5,
                capsize=3,
            )
        
        # Unity line (y = x)
        if show_unity_line:
            lims = [
                np.min([ax.get_xlim(), ax.get_ylim()]),
                np.max([ax.get_xlim(), ax.get_ylim()]),
            ]
            ax.plot(lims, lims, 'k--', alpha=0.4, linewidth=1.5, label='y = x', zorder=0)
            ax.set_xlim(lims)
            ax.set_ylim(lims)
        
        # Linear regression fit
        fit_params = {}
        if show_fit:
            slope, intercept, r_value, p_value, std_err = linregress(x, y)
            fit_params = {
                'slope': slope,
                'intercept': intercept,
                'r_value': r_value,
                'p_value': p_value,
                'std_err': std_err,
                'n': len(x),
            }
            
            # Fit line
            x_fit = np.linspace(x.min(), x.max(), 100)
            y_fit = slope * x_fit + intercept
            ax.plot(x_fit, y_fit, 'r--', linewidth=2, label='Linear fit')
            
            # Equation text — controlled by show_fit_equation in plot_correlation; always shown here
            eq_text = (
                f'y = {slope:.3f}x + {intercept:.3f}\n'
                f'R² = {r_value**2:.3f}\n'
                f'p = {p_value:.2e}\n'
                f'n = {len(x)}'
            )
            ax.text(
                0.05 if 'left' in fit_equation_loc else 0.95,
                0.95 if 'upper' in fit_equation_loc else 0.05,
                eq_text,
                transform=ax.transAxes,
                fontsize=self.font_size - 2,
                verticalalignment='top' if 'upper' in fit_equation_loc else 'bottom',
                horizontalalignment='left' if 'left' in fit_equation_loc else 'right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
            )
        
        ax.set_xlabel(xlabel, fontsize=self.font_size)
        ax.set_ylabel(ylabel, fontsize=self.font_size)
        if title:
            ax.set_title(title, fontsize=self.font_size + 2)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=self.font_size - 2)
        
        plt.tight_layout()
        
        if output_path:
            import os
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
            print(f'Saved: {output_path}')
        
        if show:
            plt.show()
        
        return fig, ax, fit_params
    
    # ------------------------------------------------------------------ #
    # Helper: get column name for specified water model                  #
    # ------------------------------------------------------------------ #
    
    def _get_column_for_water_model(self, base_column):
        """
        Get the appropriate column name based on the water model setting.
        
        Parameters
        ----------
        base_column : str
            Base column name (e.g., 'logP_o_w', 'dG_water')
        
        Returns
        -------
        str
            Column name with appropriate suffix:
            - If water_model='spc': returns base_column (no suffix)
            - If water_model='spce': returns base_column + '_spce'
        
        Examples
        --------
        >>> plotter = DrugCorrelationPlotter(df, water_model='spc')
        >>> plotter._get_column_for_water_model('logP_o_w')
        'logP_o_w'
        
        >>> plotter = DrugCorrelationPlotter(df, water_model='spce')
        >>> plotter._get_column_for_water_model('logP_o_w')
        'logP_o_w_spce'
        """
        if self.water_model == 'spc':
            return base_column
        elif self.water_model == 'spce':
            return f"{base_column}_spce"
        else:
            raise ValueError(f"Invalid water_model: {self.water_model}")
    
    # ------------------------------------------------------------------ #
    # Helper: format column names for axis labels                        #
    # ------------------------------------------------------------------ #
    
    @staticmethod
    def _format_label(col_name):
        """Convert column names to publication-ready labels."""
        label_map = {
            'dG_ads_kJmol': 'ΔG$_{ads}$ (kJ/mol)',
            'dG_pf_kJmol': 'ΔG$_{pf}$ (kJ/mol)',
            'dG_KA_kJmol': 'ΔG$_{KA}$ (kJ/mol)',
            'Kd_M': 'K$_d$ (M)',
            'Kd_uM': 'K$_d$ (μM)',
            'Kd_henry_cm3g': 'K$_d$ (cm³/g)',
            'logP_o_w': 'LogP(o/w) FEP-SPC',
            'logP_w_cbulk': 'LogP(w/c$_{bulk}$) FEP-SPC',
            'logP_w_cads': 'LogP(w/c$_{ads}$) FEP-SPC',
            'logP_o_w_spce': 'LogP(o/w) FEP-SPCE',
            'logP_w_cbulk_spce': 'LogP(w/c$_{bulk}$) FEP-SPCE',
            'logP_w_cads_spce': 'LogP(w/c$_{ads}$) FEP-SPCE',
            'LogP_PubChem': 'XLogP (PubChem)',
            'LogP_ChEMBL': 'LogP (ChEMBL exp)',
            'LogP_ZINC': 'XLogP (PubChem)',  # Backward compatibility
            'd_min_A': 'd$_{min}$ (Å)',
            'd_saddle_A': 'd$_{saddle}$ (Å)',
            'H_henry_A': 'H$_{henry}$ (Å)',
            'KA_A': 'K$_A$ (Å)',
            'MW': 'Molecular Weight (g/mol)',
            'dG_water': 'ΔG$_{water}$ (kJ/mol)',
            'dG_octanol': 'ΔG$_{octanol}$ (kJ/mol)',
            'dG_clay_bulklike': 'ΔG$_{clay,bulk}$ (kJ/mol)',
            'dG_clay_adsorbed': 'ΔG$_{clay,ads}$ (kJ/mol)',
        }
        return label_map.get(col_name, col_name.replace('_', ' ').title())


if __name__ == '__main__':
    ClayPath._smoke_test()
