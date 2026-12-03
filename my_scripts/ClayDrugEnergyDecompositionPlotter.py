"""
ClayDrugEnergyDecompositionPlotter.py

Plotting class for drug-clay energy group decomposition analysis.
All matplotlib logic lives here; notebooks only call methods and set parameters.

Author: R.Swai
"""

import numpy as np
_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # np.trapz was removed in NumPy 2.4
import matplotlib.pyplot as plt
import pandas as pd
import os


class ClayDrugEnergyDecompositionPlotter:
    """
    Plots energy decomposition profiles from GROMACS energy group data.

    Parameters
    ----------
    get_energy_data : callable
        Function from select_compound_system.py
    get_available_cutoffs : callable
        Function from select_compound_system.py
    smooth_energy_curve : callable
        Function from select_compound_system.py
    output_dir : str
        Directory to save figures (default: 'figures')
    dpi : int
        Figure resolution (default: 150)
    """

    def __init__(self, get_energy_data, get_available_cutoffs,
                 smooth_energy_curve, get_smoothed_energy_data=None,
                 output_dir='figures', dpi=150):
        self.get_energy_data = get_energy_data
        self.get_available_cutoffs = get_available_cutoffs
        self.smooth_energy_curve = smooth_energy_curve
        self.get_smoothed_energy_data = get_smoothed_energy_data
        self.output_dir = output_dir
        self.dpi = dpi
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Plot 1: Energy decomposition 2x2 panel (Q, LJ, Total, overlay)
    # ------------------------------------------------------------------
    @staticmethod
    def _apply_range(dist, *arrays, plot_range=None):
        """Trim dist and all arrays to plot_range=(r_min, r_max) if given."""
        if plot_range is None:
            return (dist,) + arrays
        mask = (dist >= plot_range[0]) & (dist <= plot_range[1])
        return (dist[mask],) + tuple(a[mask] for a in arrays)

    @staticmethod
    def _apply_style(ax, xlabel=None, ylabel=None, title=None,
                     show_title=True, title_fontsize=14, title_fontweight='bold',
                     label_fontsize=13, label_fontweight='normal',
                     tick_fontsize=11, tick_fontweight='normal',
                     legend_fontsize=10, show_grid=True, grid_alpha=0.3):
        """Apply consistent typography and grid style to an axes object."""
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=label_fontsize, fontweight=label_fontweight)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=label_fontsize, fontweight=label_fontweight)
        if title:
            if show_title:
                ax.set_title(title, fontsize=title_fontsize, fontweight=title_fontweight)
            else:
                ax.set_title('')
        ax.tick_params(axis='both', labelsize=tick_fontsize, color='black')
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_fontweight(tick_fontweight)
        if ax.get_legend() is not None:
            plt.setp(ax.get_legend().get_texts(), fontsize=legend_fontsize)
        ax.grid(show_grid, alpha=grid_alpha)
        
        # Set spine (frame) colors to black and make visible
        for spine in ax.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(1.0)

    def plot_decomposition(self, excel_path, compound, system, c6c12_zero,
                           cutoff, smooth=False, plot_range=None,
                           figsize=(14, 10), linewidth=2,
                           # curve styling dictionaries
                           curve_colors=None, curve_linestyles=None, curve_alphas=None,
                           title_fontsize=14, title_fontweight='bold', show_title=True,
                           label_fontsize=13, label_fontweight='normal',
                           tick_fontsize=11, tick_fontweight='normal',
                           legend_fontsize=10, show_legend=True,
                           legend_frameon=True, legend_framealpha=0.8,
                           show_grid=True, grid_alpha=0.3,
                           individual_figsize=(8, 6),
                           show_individual_figures=False,
                           save_individual_figures=False,
                           save_combined_figure=True,
                           transparent_bg=False):
        """
        2×2 panel: Coulomb, LJ, Total, and Q+LJ overlay.

        Parameters
        ----------
        smooth                  : False | 'spline' | 'interp1d' | 'gaussian'
        plot_range              : (r_min, r_max) in nm, or None for all data
        curve_colors            : dict {'Q': 'b', 'LJ': 'r', 'Total': 'g'} or None for defaults
        curve_linestyles        : dict {'Q': '-', 'LJ': '--', 'Total': '-'} or None for defaults
        curve_alphas            : dict {'Q': 1.0, 'LJ': 1.0, 'Total': 1.0} or None for defaults
        show_individual_figures : show each panel as its own figure
        save_individual_figures : save each panel as a separate PNG
        save_combined_figure    : save the 2×2 combined figure
        """
        # Default styling
        if curve_colors is None:
            curve_colors = {'Q': 'b', 'LJ': 'r', 'Total': 'g'}
        if curve_linestyles is None:
            curve_linestyles = {'Q': '-', 'LJ': '-', 'Total': '-'}
        if curve_alphas is None:
            curve_alphas = {'Q': 1.0, 'LJ': 1.0, 'Total': 1.0}

        # Use cache to skip Excel read; trim raw data first, then smooth to avoid spline boundary artifacts
        if self.get_smoothed_energy_data is not None:
            data = self.get_smoothed_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff=cutoff, smooth=False)
            dist, q_energy, lj_energy, total_energy = (
                data['distance_raw'], data['q_raw'], data['lj_raw'], data['total_raw'])
        else:
            dist, q_energy, lj_energy, total_energy = self.get_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff)
        dist, q_energy, lj_energy, total_energy = self._apply_range(
            dist, q_energy, lj_energy, total_energy, plot_range=plot_range)
        dist_q,  q_plot     = self.smooth_energy_curve(dist, q_energy,     smooth=smooth)
        dist_lj, lj_plot    = self.smooth_energy_curve(dist, lj_energy,    smooth=smooth)
        dist_t,  total_plot = self.smooth_energy_curve(dist, total_energy, smooth=smooth)

        style = dict(title_fontsize=title_fontsize, title_fontweight=title_fontweight,
                     show_title=show_title, label_fontsize=label_fontsize,
                     label_fontweight=label_fontweight, tick_fontsize=tick_fontsize,
                     tick_fontweight=tick_fontweight, legend_fontsize=legend_fontsize,
                     show_grid=show_grid, grid_alpha=grid_alpha)

        # Panel definitions with style dictionaries
        panels = [
            ('Q', dist_q, q_plot, 'Coulomb (Q)', f'A. Coulomb Energy ({cutoff})'),
            ('LJ', dist_lj, lj_plot, 'LJ (C6 attr. only)', f'B. Lennard-Jones Energy ({cutoff})'),
            ('Total', dist_t, total_plot, 'Total', f'C. Total Adsorption Energy ({cutoff})'),
        ]

        # Optional individual figures
        if show_individual_figures or save_individual_figures:
            for key, dx, dy, lbl, ptitle in panels:
                fig_i, ax_i = plt.subplots(figsize=individual_figsize)
                ax_i.plot(dx, dy, 
                         color=curve_colors[key], 
                         linestyle=curve_linestyles[key],
                         linewidth=linewidth, 
                         alpha=curve_alphas[key],
                         label=lbl)
                ax_i.axhline(0, color='k', linestyle='--', alpha=0.3)
                if show_legend:
                    legend = ax_i.legend(fontsize=legend_fontsize, frameon=legend_frameon,
                                        framealpha=legend_framealpha)
                self._apply_style(ax_i, xlabel='Distance (Å)', ylabel='Energy (kJ/mol)',
                                  title=ptitle, **style)
                plt.tight_layout()
                if save_individual_figures:
                    tag = ptitle.split('.')[0].strip().replace(' ', '_').lower()
                    fname = (f'{self.output_dir}/{compound}_{system.replace(" ","_")}'
                             f'_decomp_{tag}.png')
                    plt.savefig(fname, dpi=self.dpi, bbox_inches='tight', transparent=transparent_bg)
                    print(f'Saved: {fname}')
                if show_individual_figures:
                    plt.show()
                else:
                    plt.close(fig_i)
            
            # D. Q + LJ = Total overlay panel
            fig_d, ax_d = plt.subplots(figsize=individual_figsize)
            ax_d.plot(dist_q, q_plot, 
                     color=curve_colors['Q'], linestyle=curve_linestyles['Q'],
                     linewidth=linewidth, alpha=curve_alphas.get('Q_overlay', 0.7), 
                     label='Q')
            ax_d.plot(dist_lj, lj_plot, 
                     color=curve_colors['LJ'], linestyle=curve_linestyles['LJ'],
                     linewidth=linewidth, alpha=curve_alphas.get('LJ_overlay', 0.7), 
                     label='LJ')
            ax_d.plot(dist_t, total_plot, 
                     color=curve_colors['Total'], linestyle=curve_linestyles['Total'],
                     linewidth=linewidth + 0.5, alpha=curve_alphas.get('Total_overlay', 1.0), 
                     label='Total')
            ax_d.axhline(0, color='k', linestyle='--', alpha=0.3)
            if show_legend:
                ax_d.legend(fontsize=legend_fontsize, frameon=legend_frameon,
                           framealpha=legend_framealpha)
            self._apply_style(ax_d, xlabel='Distance (Å)', ylabel='Energy (kJ/mol)',
                              title='D. Q + LJ = Total', **style)
            plt.tight_layout()
            if save_individual_figures:
                fname = (f'{self.output_dir}/{compound}_{system.replace(" ","_")}'
                         f'_decomp_d.png')
                plt.savefig(fname, dpi=self.dpi, bbox_inches='tight', transparent=transparent_bg)
                print(f'Saved: {fname}')
            if show_individual_figures:
                plt.show()
            else:
                plt.close(fig_d)

        # Combined 2×2 figure
        fig, axes = plt.subplots(2, 2, figsize=figsize)

        axes[0, 0].plot(dist_q, q_plot, 
                       color=curve_colors['Q'], linestyle=curve_linestyles['Q'],
                       linewidth=linewidth, alpha=curve_alphas['Q'], label='Coulomb (Q)')
        axes[0, 1].plot(dist_lj, lj_plot, 
                       color=curve_colors['LJ'], linestyle=curve_linestyles['LJ'],
                       linewidth=linewidth, alpha=curve_alphas['LJ'], label='LJ (C6 attraction only)')
        axes[1, 0].plot(dist_t, total_plot, 
                       color=curve_colors['Total'], linestyle=curve_linestyles['Total'],
                       linewidth=linewidth, alpha=curve_alphas['Total'], label='Total')
        axes[1, 1].plot(dist_q, q_plot, 
                       color=curve_colors['Q'], linestyle=curve_linestyles['Q'],
                       linewidth=linewidth, alpha=curve_alphas.get('Q_overlay', 0.7), label='Q')
        axes[1, 1].plot(dist_lj, lj_plot, 
                       color=curve_colors['LJ'], linestyle=curve_linestyles['LJ'],
                       linewidth=linewidth, alpha=curve_alphas.get('LJ_overlay', 0.7), label='LJ')
        axes[1, 1].plot(dist_t, total_plot, 
                       color=curve_colors['Total'], linestyle=curve_linestyles['Total'],
                       linewidth=linewidth + 0.5, alpha=curve_alphas.get('Total_overlay', 1.0), label='Total')

        for ax in axes.flat:
            ax.axhline(0, color='k', linestyle='--', alpha=0.3)

        panel_titles = [
            f'A. Coulomb Energy ({cutoff})', f'B. Lennard-Jones Energy ({cutoff})',
            f'C. Total Adsorption Energy ({cutoff})', 'D. Q + LJ = Total',
        ]
        for ax, ptitle in zip(axes.flat, panel_titles):
            if show_legend:
                ax.legend(fontsize=legend_fontsize, frameon=legend_frameon,
                         framealpha=legend_framealpha)
            self._apply_style(ax, xlabel='Distance (Å)', ylabel='Energy (kJ/mol)',
                              title=ptitle, **style)

        plt.tight_layout()
        if show_title:
            plt.suptitle(f'{compound} in {system} - Energy Decomposition',
                         y=1.00, fontsize=title_fontsize, fontweight=title_fontweight)

        if save_combined_figure:
            fname = f'{self.output_dir}/{compound}_{system.replace(" ", "_")}_decomposition.png'
            plt.savefig(fname, dpi=self.dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'Saved: {fname}')

        diff = np.abs(q_energy + lj_energy - total_energy)
        print(f'Validation: max|Q + LJ - Total| = {np.nanmax(diff):.10f} kJ/mol')

        plt.show()
        return fig, axes

    # ------------------------------------------------------------------
    # Plot 2: Cutoff sensitivity — 1×3 panels (Q, LJ, Total)
    # ------------------------------------------------------------------
    def plot_cutoff_comparison(self, excel_path, compound, system, c6c12_zero,
                               smooth=False, plot_range=None, figsize=(18, 5),
                               linewidth=2,
                               # cutoff-based styling dictionaries
                               curve_colors=None, curve_linestyles=None, curve_alphas=None,
                               title_fontsize=14, title_fontweight='bold', show_title=True,
                               label_fontsize=13, label_fontweight='normal',
                               tick_fontsize=11, tick_fontweight='normal',
                               legend_fontsize=8, show_legend=True,
                               legend_frameon=True, legend_framealpha=0.8,
                               legend_loc='best',
                               show_grid=True, grid_alpha=0.3,
                               individual_figsize=(8, 6),
                               show_individual_figures=False,
                               save_individual_figures=False,
                               save_combined_figure=True,
                               transparent_bg=False,
                               save=None):
        """
        1×3 panel showing Q, LJ, Total across all 8 cutoffs.

        Parameters
        ----------
        curve_colors : dict or None
            Dictionary mapping cutoff names to colors, e.g., {'r 0.8': 'blue', 'r 0.9': 'red', ...}
        curve_linestyles : dict or None
            Dictionary mapping cutoff names to linestyles, e.g., {'r 0.8': '-', 'r 0.9': '--', ...}
        curve_alphas : dict or None
            Dictionary mapping cutoff names to alpha values, e.g., {'r 0.8': 1.0, 'r 0.9': 0.8, ...}

        Returns
        -------
        fig, axes, df_stats  (DataFrame with min values per cutoff)
        """
        # Backward compatibility: save=True/False overrides save_combined_figure
        if save is not None:
            save_combined_figure = save
        
        cutoffs = self.get_available_cutoffs(excel_path, compound, system, c6c12_zero)
        print(f'Available cutoffs for {compound} in {system}: {cutoffs}')
        
        # Default styling dictionaries (use viridis colormap if not provided)
        if curve_colors is None:
            colors_array = plt.cm.viridis(np.linspace(0, 1, len(cutoffs)))
            curve_colors = {cutoff: colors_array[i] for i, cutoff in enumerate(cutoffs)}
        if curve_linestyles is None:
            curve_linestyles = {cutoff: '-' for cutoff in cutoffs}
        if curve_alphas is None:
            curve_alphas = {cutoff: 0.8 for cutoff in cutoffs}

        style = dict(title_fontsize=title_fontsize, title_fontweight=title_fontweight,
                     show_title=show_title, label_fontsize=label_fontsize,
                     label_fontweight=label_fontweight, tick_fontsize=tick_fontsize,
                     tick_fontweight=tick_fontweight, legend_fontsize=legend_fontsize,
                     show_grid=show_grid, grid_alpha=grid_alpha)

        fig, axes = plt.subplots(1, 3, figsize=figsize)
        cutoff_stats = []
        # Collect per-panel data for individual figures (all cutoffs together per panel)
        panel_data = {'Q': [], 'LJ': [], 'Total': []}

        for cutoff in cutoffs:
            try:
                # Use cache to skip Excel read; trim raw data first, then smooth to avoid spline boundary artifacts
                if self.get_smoothed_energy_data is not None:
                    data = self.get_smoothed_energy_data(
                        excel_path, compound, system, c6c12_zero, cutoff=cutoff, smooth=False)
                    dist_c, q, lj, total = (
                        data['distance_raw'], data['q_raw'], data['lj_raw'], data['total_raw'])
                else:
                    dist_c, q, lj, total = self.get_energy_data(
                        excel_path, compound, system, c6c12_zero, cutoff)
                dist_c, q, lj, total = self._apply_range(
                    dist_c, q, lj, total, plot_range=plot_range)
                dist_q,  q_plot  = self.smooth_energy_curve(dist_c, q,     smooth=smooth)
                dist_lj, lj_plot = self.smooth_energy_curve(dist_c, lj,    smooth=smooth)
                dist_t,  t_plot  = self.smooth_energy_curve(dist_c, total, smooth=smooth)

                color = curve_colors.get(cutoff, 'black')
                linestyle = curve_linestyles.get(cutoff, '-')
                alpha = curve_alphas.get(cutoff, 0.8)

                axes[0].plot(dist_q,  q_plot,  color=color, linestyle=linestyle,
                           linewidth=linewidth, label=cutoff, alpha=alpha)
                axes[1].plot(dist_lj, lj_plot, color=color, linestyle=linestyle,
                           linewidth=linewidth, label=cutoff, alpha=alpha)
                axes[2].plot(dist_t,  t_plot,  color=color, linestyle=linestyle,
                           linewidth=linewidth, label=cutoff, alpha=alpha)

                cutoff_stats.append({'cutoff': cutoff,
                                     'Q_min': np.nanmin(q),
                                     'LJ_min': np.nanmin(lj),
                                     'Total_min': np.nanmin(total)})

                # Accumulate data for per-panel individual figures
                panel_data['Q'].append((dist_q, q_plot, color, linestyle, alpha, cutoff))
                panel_data['LJ'].append((dist_lj, lj_plot, color, linestyle, alpha, cutoff))
                panel_data['Total'].append((dist_t, t_plot, color, linestyle, alpha, cutoff))

            except ValueError as e:
                print(f'Warning: Skipping {cutoff}: {e}')

        # Individual figures: one per panel (Q, LJ, Total), each with all cutoff curves
        if show_individual_figures or save_individual_figures:
            panel_labels = [
                ('Q',     'Coulomb Energy (kJ/mol)',    'Q (Coulomb)'),
                ('LJ',    'LJ Energy (kJ/mol)',         'LJ (van der Waals)'),
                ('Total', 'Total Energy (kJ/mol)',      'Total'),
            ]
            for key, ylabel, ptitle in panel_labels:
                fig_ind, ax_ind = plt.subplots(figsize=individual_figsize)
                for dist_plot, e_plot, color, linestyle, alpha, cutoff in panel_data[key]:
                    ax_ind.plot(dist_plot, e_plot, color=color, linestyle=linestyle,
                               linewidth=linewidth, alpha=alpha, label=cutoff)
                ax_ind.axhline(0, color='k', linestyle='--', alpha=0.3)
                if show_legend:
                    ax_ind.legend(fontsize=legend_fontsize, frameon=legend_frameon,
                                 framealpha=legend_framealpha, loc=legend_loc)
                self._apply_style(ax_ind, xlabel='Distance (Å)', ylabel=ylabel,
                                 title=ptitle, **style)
                plt.tight_layout()
                if save_individual_figures:
                    fname_ind = (f'{self.output_dir}/{compound}_{system.replace(" ", "_")}_'
                                f'cutoff_comparison_{key}.png')
                    plt.savefig(fname_ind, dpi=self.dpi, bbox_inches='tight', transparent=transparent_bg)
                    print(f'Saved: {fname_ind}')
                if show_individual_figures:
                    plt.show()
                else:
                    plt.close(fig_ind)

        for ax, ptitle in zip(axes, ['Q (Coulomb)', 'LJ (van der Waals)', 'Total']):
            ax.axhline(0, color='k', linestyle='--', alpha=0.3)
            if show_legend:
                ax.legend(fontsize=legend_fontsize, loc=legend_loc, frameon=legend_frameon,
                         framealpha=legend_framealpha)
            self._apply_style(ax, xlabel='Distance (Å)', ylabel='Energy (kJ/mol)',
                              title=ptitle, **style)

        plt.tight_layout()
        if show_title:
            plt.suptitle(f'{compound} in {system} - Cutoff Sensitivity',
                         y=1.00, fontsize=title_fontsize, fontweight=title_fontweight)

        if save_combined_figure:
            fname = f'{self.output_dir}/{compound}_{system.replace(" ", "_")}_cutoff_comparison.png'
            plt.savefig(fname, dpi=self.dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'Saved: {fname}')

        df_stats = pd.DataFrame(cutoff_stats)
        if not df_stats.empty:
            print(f'\nCutoff Sensitivity Statistics:')
            print('=' * 70)
            print(df_stats.to_string(index=False))

        plt.show()
        return fig, axes, df_stats

    # ------------------------------------------------------------------
    # Plot 3: All cutoffs overlay — single panel (Excel style)
    # ------------------------------------------------------------------
    def plot_cutoffs_overlay(self, excel_path, compound, system, c6c12_zero,
                             smooth=False, plot_range=None, d001_line=20.0,
                             figsize=(12, 7), linewidth=2.5,
                             # per-cutoff styling dictionaries
                             curve_colors=None, curve_linestyles=None, curve_alphas=None,
                             title_fontsize=14, title_fontweight='bold', show_title=True,
                             label_fontsize=13, label_fontweight='normal',
                             tick_fontsize=11, tick_fontweight='normal',
                             legend_fontsize=10, show_legend=True, legend_loc='best',
                             legend_frameon=True, legend_framealpha=0.8,
                             legend_ncol=2,
                             show_grid=True, grid_alpha=0.3,
                             # inset zoom
                             add_inset=False,
                             inset_xlim=None, inset_ylim=None,
                             inset_bbox=None,
                             inset_linewidth=None,
                             inset_tick_fontsize=None,
                             inset_tick_fontweight='normal',
                             indicate_zoom=True,
                             # save/show
                             save_combined_figure=True, save=None,
                             transparent_bg=False):
        """
        Single-panel Total energy for all cutoffs, with optional d001 marker and inset zoom.

        Parameters
        ----------
        smooth          : False | 'spline' | 'interp1d' | 'gaussian'
        plot_range      : (r_min, r_max) in nm, or None for all data
        d001_line       : float or None — vertical dashed line position (nm)
        curve_colors    : dict mapping cutoff name → color, e.g. {'r 0.8': 'purple', ...}
        curve_linestyles: dict mapping cutoff name → linestyle
        curve_alphas    : dict mapping cutoff name → alpha
        add_inset       : bool — draw a zoomed inset panel
        inset_xlim      : (x1, x2) — x-axis limits inside the inset
        inset_ylim      : (y1, y2) — y-axis limits inside the inset
        inset_bbox      : [xmin, xmax, ymin, ymax] in DATA coordinates — where to place the box
        inset_linewidth : linewidth for curves in inset (defaults to linewidth)
        inset_tick_fontsize : tick fontsize in inset (defaults to tick_fontsize - 4)
        indicate_zoom   : bool — draw connector lines from inset to zoomed region (default True)
        save_combined_figure : bool — save the figure
        """
        if save is not None:
            save_combined_figure = save

        cutoffs = self.get_available_cutoffs(excel_path, compound, system, c6c12_zero)

        # Default styling
        if curve_colors is None:
            colors_array = plt.cm.viridis(np.linspace(0, 1, len(cutoffs)))
            curve_colors = {c: colors_array[i] for i, c in enumerate(cutoffs)}
        if curve_linestyles is None:
            curve_linestyles = {c: '-' for c in cutoffs}
        if curve_alphas is None:
            curve_alphas = {c: 0.8 for c in cutoffs}

        fig, ax = plt.subplots(figsize=figsize)

        # Store plotted data for inset re-use
        plotted = []

        for cutoff in cutoffs:
            try:
                if self.get_smoothed_energy_data is not None:
                    data = self.get_smoothed_energy_data(
                        excel_path, compound, system, c6c12_zero, cutoff=cutoff, smooth=False)
                    dist, total_energy = data['distance_raw'], data['total_raw']
                else:
                    dist, _, _, total_energy = self.get_energy_data(
                        excel_path, compound, system, c6c12_zero, cutoff)
                dist, total_energy = self._apply_range(dist, total_energy, plot_range=plot_range)
                dist_plot, total_plot = self.smooth_energy_curve(dist, total_energy, smooth=smooth)

                color = curve_colors.get(cutoff, 'black')
                ls = curve_linestyles.get(cutoff, '-')
                alpha = curve_alphas.get(cutoff, 0.8)

                ax.plot(dist_plot, total_plot, color=color, linestyle=ls,
                        linewidth=linewidth, label=cutoff, alpha=alpha)
                plotted.append((dist_plot, total_plot, color, ls, alpha, cutoff))
            except ValueError as e:
                print(f'Warning: Skipping {cutoff}: {e}')

        if d001_line is not None:
            ax.axvline(d001_line, color='k', linestyle='--', linewidth=1.5, alpha=0.7)
        ax.axhline(0, color='gray', linestyle='-', alpha=0.4, linewidth=1)
        if show_legend:
            ax.legend(loc=legend_loc, fontsize=legend_fontsize, ncol=legend_ncol,
                     frameon=legend_frameon, framealpha=legend_framealpha)
        self._apply_style(ax,
                          xlabel='Distance (Å)', ylabel='Total Energy (kJ/mol)',
                          title=f'{compound} in {system} - All Cutoffs Overlay',
                          title_fontsize=title_fontsize, title_fontweight=title_fontweight,
                          show_title=show_title, label_fontsize=label_fontsize,
                          label_fontweight=label_fontweight, tick_fontsize=tick_fontsize,
                          tick_fontweight=tick_fontweight, legend_fontsize=legend_fontsize,
                          show_grid=show_grid, grid_alpha=grid_alpha)

        # --- Inset zoom ---
        if add_inset and inset_xlim is not None and inset_ylim is not None:
            if inset_bbox is not None:
                # Convert data coordinates to axes fraction
                xmin_b, xmax_b, ymin_b, ymax_b = inset_bbox
                xlim_curr = ax.get_xlim()
                ylim_curr = ax.get_ylim()
                left   = (xmin_b - xlim_curr[0]) / (xlim_curr[1] - xlim_curr[0])
                width  = (xmax_b - xmin_b)        / (xlim_curr[1] - xlim_curr[0])
                bottom = (ymin_b - ylim_curr[0]) / (ylim_curr[1] - ylim_curr[0])
                height = (ymax_b - ymin_b)        / (ylim_curr[1] - ylim_curr[0])
                ax_inset = ax.inset_axes([left, bottom, width, height])
            else:
                ax_inset = ax.inset_axes([0.55, 0.55, 0.35, 0.35])

            lw_inset = inset_linewidth if inset_linewidth is not None else linewidth
            fs_inset = inset_tick_fontsize if inset_tick_fontsize is not None else max(8, tick_fontsize - 4)

            for dist_plot, total_plot, color, ls, alpha, cutoff in plotted:
                ax_inset.plot(dist_plot, total_plot, color=color, linestyle=ls,
                             linewidth=lw_inset, alpha=alpha)

            ax_inset.set_xlim(inset_xlim)
            ax_inset.set_ylim(inset_ylim)
            ax_inset.axhline(0, color='gray', linestyle='-', alpha=0.4, linewidth=1)
            ax_inset.tick_params(labelsize=fs_inset, labelcolor='black')
            for label in ax_inset.get_xticklabels() + ax_inset.get_yticklabels():
                label.set_fontweight(inset_tick_fontweight)
            ax_inset.grid(show_grid, alpha=grid_alpha)

            from matplotlib.ticker import FormatStrFormatter
            ax_inset.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            ax_inset.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

            for spine in ax_inset.spines.values():
                spine.set_edgecolor('black')
                spine.set_linewidth(1.0)

            if indicate_zoom:
                ax.indicate_inset_zoom(ax_inset, edgecolor='black')

        plt.tight_layout()

        if save_combined_figure:
            fname = f'{self.output_dir}/{compound}_{system.replace(" ", "_")}_all_cutoffs_overlay.png'
            plt.savefig(fname, dpi=self.dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'Saved: {fname}')

        plt.show()
        return fig, ax

    # ------------------------------------------------------------------
    # Plot 4: Distance profile (focus range)
    # ------------------------------------------------------------------
    def plot_distance_profile(self, excel_path, compound, system, c6c12_zero,
                              cutoff, plot_range=(1.0, 10.0),
                              smooth=False, figsize=(12, 7),
                              linewidth=3, markersize=4,
                              # curve styling dictionaries
                              curve_colors=None, curve_linestyles=None, curve_alphas=None,
                              title_fontsize=16, title_fontweight='bold', show_title=True,
                              label_fontsize=14, label_fontweight='normal',
                              tick_fontsize=12, tick_fontweight='normal',
                              legend_fontsize=12, show_legend=True,
                              legend_loc='best', legend_ncol=1,
                              legend_frameon=True, legend_framealpha=0.8,
                              show_grid=True, grid_alpha=0.3,
                              # inset zoom
                              add_inset=False,
                              inset_xlim=None, inset_ylim=None,
                              inset_bbox=None,
                              inset_linewidth=None,
                              inset_tick_fontsize=None,
                              inset_tick_fontweight='normal',
                              indicate_zoom=True,
                              # axis labels
                              xlabel='Distance (Å)',
                              ylabel='Energy (kJ/mol)',
                              # save
                              save_combined_figure=True, save=None,
                              transparent_bg=False):
        """
        Q, LJ and Total energy within a distance range.

        Parameters
        ----------
        plot_range      : (r_min, r_max) in nm
        smooth          : False | 'spline' | 'interp1d' | 'gaussian'
        curve_colors    : dict {'Q': color, 'LJ': color, 'Total': color}
        curve_linestyles: dict {'Q': ls, 'LJ': ls, 'Total': ls}
        curve_alphas    : dict {'Q': alpha, 'LJ': alpha, 'Total': alpha}
        add_inset       : bool — draw a zoomed inset panel
        inset_xlim      : (x1, x2) — x-axis limits inside the inset
        inset_ylim      : (y1, y2) — y-axis limits inside the inset
        inset_bbox      : [xmin, xmax, ymin, ymax] in DATA coordinates — where to place the box
        indicate_zoom   : bool — draw connector lines from inset to zoomed region

        Returns
        -------
        fig, ax, dict  — dict with 'Q_min', 'LJ_min', 'Total_min'
        """
        if save is not None:
            save_combined_figure = save

        # Default styling
        if curve_colors is None:
            curve_colors = {'Q': 'b', 'LJ': 'r', 'Total': 'k'}
        if curve_linestyles is None:
            curve_linestyles = {'Q': '-', 'LJ': '-', 'Total': '-'}
        if curve_alphas is None:
            curve_alphas = {'Q': 1.0, 'LJ': 1.0, 'Total': 1.0}

        r_min, r_max = plot_range

        # Use cache to skip Excel read
        if self.get_smoothed_energy_data is not None:
            data = self.get_smoothed_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff=cutoff, smooth=False)
            dist_all = data['distance_raw']
            q_energy, lj_energy, total_energy = data['q_raw'], data['lj_raw'], data['total_raw']
        else:
            dist_all, q_energy, lj_energy, total_energy = self.get_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff)

        dist_focus, q_focus, lj_focus, total_focus = self._apply_range(
            dist_all, q_energy, lj_energy, total_energy, plot_range=plot_range)

        dist_qp,  q_plot     = self.smooth_energy_curve(dist_focus, q_focus,     smooth=smooth)
        dist_ljp, lj_plot    = self.smooth_energy_curve(dist_focus, lj_focus,    smooth=smooth)
        dist_tp,  total_plot = self.smooth_energy_curve(dist_focus, total_focus, smooth=smooth)

        mk_q  = 'o' if not smooth else None
        mk_lj = 's' if not smooth else None
        mk_t  = '^' if not smooth else None

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(dist_qp,  q_plot,     color=curve_colors['Q'],
                linestyle=curve_linestyles['Q'], alpha=curve_alphas['Q'],
                linewidth=linewidth, label='Q', marker=mk_q, markersize=markersize)
        ax.plot(dist_ljp, lj_plot,    color=curve_colors['LJ'],
                linestyle=curve_linestyles['LJ'], alpha=curve_alphas['LJ'],
                linewidth=linewidth, label='LJ', marker=mk_lj, markersize=markersize)
        ax.plot(dist_tp,  total_plot, color=curve_colors['Total'],
                linestyle=curve_linestyles['Total'], alpha=curve_alphas['Total'],
                linewidth=linewidth, label='Total', marker=mk_t, markersize=markersize)
        ax.axhline(0, color='k', linestyle='--', alpha=0.3)
        if show_legend:
            ax.legend(fontsize=legend_fontsize, loc=legend_loc, ncol=legend_ncol,
                     frameon=legend_frameon, framealpha=legend_framealpha)
        self._apply_style(ax,
                          xlabel=xlabel,
                          ylabel=ylabel,
                          title=f'{compound} in {system} - Distance Profile ({cutoff})',
                          title_fontsize=title_fontsize, title_fontweight=title_fontweight,
                          show_title=show_title, label_fontsize=label_fontsize,
                          label_fontweight=label_fontweight, tick_fontsize=tick_fontsize,
                          tick_fontweight=tick_fontweight, legend_fontsize=legend_fontsize,
                          show_grid=show_grid, grid_alpha=grid_alpha)

        # --- Inset zoom ---
        if add_inset and inset_xlim is not None and inset_ylim is not None:
            if inset_bbox is not None:
                xmin_b, xmax_b, ymin_b, ymax_b = inset_bbox
                xlim_curr = ax.get_xlim()
                ylim_curr = ax.get_ylim()
                left   = (xmin_b - xlim_curr[0]) / (xlim_curr[1] - xlim_curr[0])
                width  = (xmax_b - xmin_b)        / (xlim_curr[1] - xlim_curr[0])
                bottom = (ymin_b - ylim_curr[0]) / (ylim_curr[1] - ylim_curr[0])
                height = (ymax_b - ymin_b)        / (ylim_curr[1] - ylim_curr[0])
                ax_inset = ax.inset_axes([left, bottom, width, height])
            else:
                ax_inset = ax.inset_axes([0.55, 0.55, 0.35, 0.35])

            lw_inset = inset_linewidth if inset_linewidth is not None else linewidth
            fs_inset = inset_tick_fontsize if inset_tick_fontsize is not None else max(8, tick_fontsize - 4)

            ax_inset.plot(dist_qp,  q_plot,     color=curve_colors['Q'],
                         linestyle=curve_linestyles['Q'], linewidth=lw_inset,
                         alpha=curve_alphas['Q'])
            ax_inset.plot(dist_ljp, lj_plot,    color=curve_colors['LJ'],
                         linestyle=curve_linestyles['LJ'], linewidth=lw_inset,
                         alpha=curve_alphas['LJ'])
            ax_inset.plot(dist_tp,  total_plot, color=curve_colors['Total'],
                         linestyle=curve_linestyles['Total'], linewidth=lw_inset,
                         alpha=curve_alphas['Total'])
            ax_inset.axhline(0, color='k', linestyle='--', alpha=0.3)
            ax_inset.set_xlim(inset_xlim)
            ax_inset.set_ylim(inset_ylim)
            ax_inset.tick_params(labelsize=fs_inset, labelcolor='black')
            for label in ax_inset.get_xticklabels() + ax_inset.get_yticklabels():
                label.set_fontweight(inset_tick_fontweight)
            ax_inset.grid(show_grid, alpha=grid_alpha)
            from matplotlib.ticker import FormatStrFormatter
            ax_inset.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            ax_inset.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            for spine in ax_inset.spines.values():
                spine.set_edgecolor('black')
                spine.set_linewidth(1.0)
            if indicate_zoom:
                ax.indicate_inset_zoom(ax_inset, edgecolor='black')

        plt.tight_layout()

        if save_combined_figure:
            fname = f'{self.output_dir}/{compound}_{system.replace(" ", "_")}_distance_profile.png'
            plt.savefig(fname, dpi=self.dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'Saved: {fname}')

        stats = {
            'Q_min':     np.nanmin(q_focus),
            'LJ_min':    np.nanmin(lj_focus),
            'Total_min': np.nanmin(total_focus),
        }
        print(f'\nShort-range statistics ({r_min}–{r_max} nm):')
        print(f'  Q min:     {stats["Q_min"]:8.2f} kJ/mol')
        print(f'  LJ min:    {stats["LJ_min"]:8.2f} kJ/mol')
        print(f'  Total min: {stats["Total_min"]:8.2f} kJ/mol')

        plt.show()
        return fig, ax, stats

    # ------------------------------------------------------------------
    # Plot 5: Stacked percentage bar chart (Q% / LJ%)
    # ------------------------------------------------------------------
    def plot_percentage_bars(self, excel_path, compound, system, c6c12_zero,
                             cutoff, plot_range=None, figsize=(16, 6),
                             # bar colors
                             q_color='lightgreen', lj_color='white',
                             q_hatch=None, lj_hatch=None,
                             bar_edgecolor='black', bar_linewidth=0.5,
                             # suppress near-zero bins
                             contribution_min_abs=0,  # hide bars where |Q|+|LJ| < this (kJ/mol)
                             bar_xlim=None,           # (start_bin, end_bin) 1-based; None = show all
                             # legend
                             legend_loc='upper right', legend_ncol=1,
                             legend_fontsize=12, show_legend=True,
                             legend_frameon=True, legend_framealpha=0.8,
                             # axis labels
                             xlabel='Distance Bin', ylabel='Relative (%)',
                             # typography
                             title_fontsize=13, title_fontweight='bold', show_title=True,
                             label_fontsize=14, label_fontweight='normal',
                             tick_fontsize=11, tick_fontweight='normal',
                             # grid
                             show_grid=True, grid_alpha=0.3,
                             # save
                             save_combined_figure=True, save=None,
                             transparent_bg=False):
        """
        Stacked 100% bar chart: relative Q (green) and LJ (hatched) contributions.

        Parameters
        ----------
        plot_range : (r_min, r_max) in nm, or None for all data

        Returns
        -------
        fig, ax, df_stats
        """
        if self.get_smoothed_energy_data is not None:
            data = self.get_smoothed_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff=cutoff, smooth=False)
            dist, q_energy, lj_energy = (
                data['distance_raw'], data['q_raw'], data['lj_raw'])
        else:
            dist, q_energy, lj_energy, _ = self.get_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff)
        dist, q_energy, lj_energy = self._apply_range(
            dist, q_energy, lj_energy, plot_range=plot_range)

        q_abs     = np.abs(q_energy)
        lj_abs    = np.abs(lj_energy)
        total_abs = q_abs + lj_abs
        # mask bins where total absolute energy is below threshold — avoid spurious 50/50 noise
        noise_mask = total_abs < contribution_min_abs
        with np.errstate(invalid='ignore', divide='ignore'):
            q_pct  = np.where((total_abs > 0) & ~noise_mask, (q_abs  / total_abs) * 100, np.nan)
            lj_pct = np.where((total_abs > 0) & ~noise_mask, (lj_abs / total_abs) * 100, np.nan)

        x_pos = np.arange(len(dist))
        width = 0.8

        fig, ax = plt.subplots(figsize=figsize)
        ax.bar(x_pos, q_pct,  width, label='Q',
               color=q_color, edgecolor=bar_edgecolor, linewidth=bar_linewidth, hatch=q_hatch)
        ax.bar(x_pos, lj_pct, width, bottom=q_pct, label='LJ',
               color=lj_color, edgecolor=bar_edgecolor, linewidth=bar_linewidth, hatch=lj_hatch)

        ax.set_xticks(x_pos[::2])
        ax.set_xticklabels([f'{int(i+1)}' for i in x_pos[::2]])
        ax.set_ylim(0, 100)
        if bar_xlim is not None:
            xleft  = (bar_xlim[0] - 1) - 0.5 if bar_xlim[0] is not None else x_pos[0] - 0.5
            xright = (bar_xlim[1] - 1) + 0.5 if bar_xlim[1] is not None else x_pos[-1] + 0.5
            ax.set_xlim(xleft, xright)
        if show_legend:
            ax.legend(loc=legend_loc, ncol=legend_ncol, fontsize=legend_fontsize,
                     frameon=legend_frameon, framealpha=legend_framealpha)
        self._apply_style(ax,
                          xlabel=xlabel, ylabel=ylabel,
                          title=(f'Q vs LJ percentage contributions — {compound} in {system} ({cutoff})'),
                          title_fontsize=title_fontsize, title_fontweight=title_fontweight,
                          show_title=show_title, label_fontsize=label_fontsize,
                          label_fontweight=label_fontweight, tick_fontsize=tick_fontsize,
                          tick_fontweight=tick_fontweight, legend_fontsize=legend_fontsize,
                          show_grid=show_grid, grid_alpha=grid_alpha)
        # grid only on y-axis for bar charts
        ax.grid(show_grid, axis='y', alpha=grid_alpha)
        ax.grid(False, axis='x')

        plt.tight_layout()

        if save is not None:
            save_combined_figure = save
        if save_combined_figure:
            fname = (f'{self.output_dir}/{compound}_{system.replace(" ","_")}'
                     f'_percentage_bars.png')
            plt.savefig(fname, dpi=self.dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'Saved: {fname}')

        print(f'\n=== Percentage Contribution Statistics (cutoff {cutoff}) ===')
        print(f'Average Q contribution:  {np.nanmean(q_pct):5.1f}%')
        print(f'Average LJ contribution: {np.nanmean(lj_pct):5.1f}%')
        idx_min = np.nanargmin(q_energy + lj_energy)
        print(f'At minimum energy (bin {idx_min+1}, r={dist[idx_min]:.1f} nm):')
        print(f'  Q:  {q_pct[idx_min]:5.1f}%')
        print(f'  LJ: {lj_pct[idx_min]:5.1f}%')

        df_stats = pd.DataFrame({'distance': dist, 'Q_pct': q_pct, 'LJ_pct': lj_pct})
        plt.show()
        return fig, ax, df_stats

    # ------------------------------------------------------------------
    # Plot 6: Stacked energy bar chart with Total line overlay
    # ------------------------------------------------------------------
    def plot_stacked_bars_with_line(self, excel_path, compound, system, c6c12_zero,
                                    cutoff, plot_range=None, smooth=False,
                                    label_threshold=-50, label_every=3,
                                    figsize=(16, 7), linewidth=2.5,
                                    # bar styling
                                    q_color='lightgreen', lj_color='none',
                                    q_hatch=None, lj_hatch='///',
                                    bar_edgecolor='black', bar_linewidth=0.5,
                                    bar_width=0.8,
                                    # stacked_bars=True: LJ stacked on Q (use for charged compounds where Q dominates)
                                    # stacked_bars=False: each bar drawn from zero independently (use for neutral)
                                    stacked_bars=False,
                                    # total line styling
                                    total_color='black', total_linestyle='-',
                                    total_alpha=0.9,
                                    # value labels
                                    show_values=True, value_fontsize=None,
                                    value_fontweight='normal',
                                    value_fontcolor_pos='red',    # color for values >= 0 (repulsion)
                                    value_fontcolor_neg='green',  # color for values < 0 (attraction)
                                    value_offset=20,       # kJ/mol gap between line and label
                                    label_min_abs=0,       # skip labels where |total| < this (0 = show all)
                                    ylim_bottom_pad=None,  # extra kJ/mol below y_min for label room
                                    bar_xlim=None,         # (start_bin, end_bin) 1-based; None = show all
                                    # axis labels
                                    xlabel='Distance Bin', ylabel='Energy (kJ/mol)',
                                    # legend
                                    legend_loc='lower left', legend_ncol=1,
                                    legend_fontsize=12, show_legend=True,
                                    legend_frameon=True, legend_framealpha=0.8,
                                    # typography
                                    title_fontsize=13, title_fontweight='bold', show_title=True,
                                    label_fontsize=14, label_fontweight='normal',
                                    tick_fontsize=11, tick_fontweight='normal',
                                    # grid
                                    show_grid=True, grid_alpha=0.3,
                                    # save
                                    save_combined_figure=True, save=None,
                                    transparent_bg=False):
        """
        Stacked Q (green) + LJ (hatched) bars with Total energy line overlay.

        Parameters
        ----------
        plot_range       : (r_min, r_max) in nm, or None for all data
        smooth           : False | 'spline' | 'interp1d' | 'gaussian' (applied to Total line only)
        label_threshold  : only annotate bars where Total < this value (kJ/mol)
        label_every      : annotate every Nth bar

        Returns
        -------
        fig, ax
        """
        if self.get_smoothed_energy_data is not None:
            data = self.get_smoothed_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff=cutoff, smooth=False)
            dist = data['distance_raw']
            q_energy, lj_energy, total_energy = data['q_raw'], data['lj_raw'], data['total_raw']
        else:
            dist, q_energy, lj_energy, total_energy = self.get_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff)

        dist, q_energy, lj_energy, total_energy = self._apply_range(
            dist, q_energy, lj_energy, total_energy, plot_range=plot_range)

        # Replace NaN with 0 for bars (ensures all bars are drawn with proper fill)
        q_bars = np.nan_to_num(q_energy, nan=0.0)
        lj_bars = np.nan_to_num(lj_energy, nan=0.0)

        x_pos = np.arange(len(dist))
        width = bar_width

        fig, ax = plt.subplots(figsize=figsize)
        
        # Draw each component from zero independently — avoids LJ appearing in positive space
        # LJ drawn first so Q sits on top when they overlap (both negative case)
        if stacked_bars:
            # Stacked: Q from 0, LJ continues from Q — both visible even when Q dominates
            ax.bar(x_pos, q_bars, width, label='Q',
                   color=q_color, edgecolor=bar_edgecolor, linewidth=bar_linewidth,
                   hatch=q_hatch, zorder=3)
            ax.bar(x_pos, lj_bars, width, bottom=q_bars, label='LJ',
                   color=lj_color, edgecolor=bar_edgecolor, linewidth=bar_linewidth,
                   hatch=lj_hatch, zorder=2)
        else:
            # Independent from zero — good for neutral compounds where Q ≈ 0
            ax.bar(x_pos, lj_bars, width, label='LJ',
                   color=lj_color, edgecolor=bar_edgecolor, linewidth=bar_linewidth,
                   hatch=lj_hatch, zorder=2)
            ax.bar(x_pos, q_bars, width, label='Q',
                   color=q_color, edgecolor=bar_edgecolor, linewidth=bar_linewidth,
                   hatch=q_hatch, zorder=3)
        
        # Apply smoothing to Total line only
        if smooth:
            dist_smooth, total_smooth = self.smooth_energy_curve(
                dist, total_energy, smooth=smooth)
            x_smooth = np.interp(dist_smooth, dist, x_pos)
            ax.plot(x_smooth, total_smooth, color=total_color, linestyle=total_linestyle,
                    linewidth=linewidth, label='Total', alpha=total_alpha, zorder=5)
        else:
            ax.plot(x_pos, total_energy, color=total_color, linestyle=total_linestyle,
                    linewidth=linewidth, label='Total', alpha=total_alpha,
                    marker='o', markersize=4, zorder=5)

        _val_fontsize = value_fontsize if value_fontsize is not None else tick_fontsize
        if show_values:
            # Collect qualifying positions first for smart stagger
            candidates = []
            for i in range(0, len(x_pos), label_every):
                val = total_energy[i]
                if not np.isnan(val):
                    if (label_threshold is None or val < label_threshold) and abs(val) >= label_min_abs:
                        candidates.append((i, val))

            for idx, (i, val) in enumerate(candidates):
                # Stagger: if previous label is close, alternate deeper offset
                n_chars = len(f'{val:.0f}')
                if idx > 0:
                    prev_i, prev_val = candidates[idx - 1]
                    prev_chars = len(f'{prev_val:.0f}')
                    # rough estimate: each char ≈ 0.55 bin-widths at typical font sizes
                    min_safe_gap = (n_chars + prev_chars) * 0.55
                    stagger = (i - prev_i) < min_safe_gap
                else:
                    stagger = False
                depth = value_offset * 2.2 if stagger else value_offset
                color = value_fontcolor_pos if val >= 0 else value_fontcolor_neg
                ax.text(i, val - depth, f'{val:.0f}',
                        ha='center', va='top', fontsize=_val_fontsize,
                        fontweight=value_fontweight, color=color)

        # Extend y-axis bottom to prevent labels being clipped under the frame
        if ylim_bottom_pad is not None:
            cur_bottom, cur_top = ax.get_ylim()
            ax.set_ylim(bottom=cur_bottom - ylim_bottom_pad, top=cur_top)
        elif show_values:
            # Auto-pad: add 15% of the data range so labels don't get clipped
            cur_bottom, cur_top = ax.get_ylim()
            data_range = cur_top - cur_bottom
            ax.set_ylim(bottom=cur_bottom - 0.15 * data_range, top=cur_top)

        ax.axhline(0, color='k', linestyle='-', alpha=0.5, linewidth=0.5)
        ax.set_xticks(x_pos[::2])
        ax.set_xticklabels([f'{int(i+1)}' for i in x_pos[::2]])
        if bar_xlim is not None:
            # convert 1-based bin numbers to 0-based x_pos with 0.5 padding
            xleft  = (bar_xlim[0] - 1) - 0.5 if bar_xlim[0] is not None else x_pos[0] - 0.5
            xright = (bar_xlim[1] - 1) + 0.5 if bar_xlim[1] is not None else x_pos[-1] + 0.5
            ax.set_xlim(xleft, xright)
        if show_legend:
            ax.legend(loc=legend_loc, ncol=legend_ncol, fontsize=legend_fontsize,
                     frameon=legend_frameon, framealpha=legend_framealpha)
        self._apply_style(ax,
                          xlabel=xlabel, ylabel=ylabel,
                          title=(f'Energy Decomposition — {compound} in {system} ({cutoff})'),
                          title_fontsize=title_fontsize, title_fontweight=title_fontweight,
                          show_title=show_title, label_fontsize=label_fontsize,
                          label_fontweight=label_fontweight, tick_fontsize=tick_fontsize,
                          tick_fontweight=tick_fontweight, legend_fontsize=legend_fontsize,
                          show_grid=show_grid, grid_alpha=grid_alpha)
        ax.grid(show_grid, axis='y', alpha=grid_alpha)
        ax.grid(False, axis='x')

        plt.tight_layout()

        if save is not None:
            save_combined_figure = save
        if save_combined_figure:
            fname = (f'{self.output_dir}/{compound}_{system.replace(" ","_")}'
                     f'_stacked_bars_line.png')
            plt.savefig(fname, dpi=self.dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'Saved: {fname}')

        idx_min = np.nanargmin(total_energy)
        print(f'\n=== Stacked Bar Statistics (cutoff {cutoff}) ===')
        print(f'  Q:     {np.nanmin(q_energy):8.2f} to {np.nanmax(q_energy):8.2f} kJ/mol')
        print(f'  LJ:    {np.nanmin(lj_energy):8.2f} to {np.nanmax(lj_energy):8.2f} kJ/mol')
        print(f'  Total: {np.nanmin(total_energy):8.2f} to {np.nanmax(total_energy):8.2f} kJ/mol')
        print(f'Maximum attractive energy (bin {idx_min+1}, r={dist[idx_min]:.1f} nm):')
        print(f'  Q: {q_energy[idx_min]:8.2f}  LJ: {lj_energy[idx_min]:8.2f}  '
              f'Total: {total_energy[idx_min]:8.2f} kJ/mol')

        plt.show()
        return fig, ax

    # ------------------------------------------------------------------
    # Integrate energy over distance ranges (no plot)
    # ------------------------------------------------------------------
    def integrate_energy(self, excel_path, compound, system, c6c12_zero,
                         cutoff, integration_ranges=None,
                         results_dir='results', save=True,
                         # integration region plot
                         show_plot=False, save_plot=False,
                         figsize=(10, 6), smooth=False,
                         fill_colors=None, fill_alpha=0.20,
                         curve_colors=None, curve_linestyles=None,
                         linewidth=2.0,
                         show_title=True,
                         title_fontsize=14, title_fontweight='bold',
                         label_fontsize=13, label_fontweight='normal',
                         tick_fontsize=11, tick_fontweight='normal',
                         legend_fontsize=11,
                         show_grid=True, grid_alpha=0.3,
                         transparent_bg=False):
        """
        Trapezoidal integration of Q, LJ, and Total energy over distance ranges.

        Parameters
        ----------
        integration_ranges : list of (r_min, r_max, label) tuples
            Defaults to short / medium / long range if None.
        results_dir : str  directory to save CSV
        save        : bool write CSV to results_dir

        Returns
        -------
        df_integration : DataFrame with columns Range, r_min, r_max,
                         Q_integral, LJ_integral, Total_integral
        """
        if integration_ranges is None:
            integration_ranges = [
                (1.0,  5.0,  'Short-range (1-5 Å)'),
                (1.0, 10.0, 'Medium-range (1-10 Å)'),
                (1.0, 20.0, 'Long-range (1-20 Å)'),
            ]

        # Use cache to skip Excel read if available
        if self.get_smoothed_energy_data is not None:
            data = self.get_smoothed_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff=cutoff, smooth=False)
            dist       = data['distance_raw']
            q_energy   = data['q_raw']
            lj_energy  = data['lj_raw']
            total_energy = data['total_raw']
        else:
            dist, q_energy, lj_energy, total_energy = self.get_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff)

        print(f'\n=== Energy Integration ({cutoff}) ===')
        print(f'Compound: {compound}, System: {system}')
        print(f'Available distance range: {np.nanmin(dist):.2f} – {np.nanmax(dist):.2f} Å\n')

        rows = []
        for r_min, r_max, label in integration_ranges:
            try:
                range_mask = (dist >= r_min) & (dist <= r_max)
                if not np.any(range_mask):
                    print(f'{label}: no bins in range [{r_min}, {r_max}] Å — skipped')
                    continue

                # Filter NaN per energy type so missing bins don't corrupt the integral
                q_mask     = range_mask & ~np.isnan(q_energy)
                lj_mask    = range_mask & ~np.isnan(lj_energy)
                total_mask = range_mask & ~np.isnan(total_energy)

                q_int     = _trapezoid(q_energy[q_mask],     dist[q_mask])     if q_mask.sum() > 1 else np.nan
                lj_int    = _trapezoid(lj_energy[lj_mask],   dist[lj_mask])    if lj_mask.sum() > 1 else np.nan
                total_int = _trapezoid(total_energy[total_mask], dist[total_mask]) if total_mask.sum() > 1 else np.nan

                print(f'{label}  [{r_min}–{r_max} Å]  ({range_mask.sum()} bins, '
                      f'Q:{q_mask.sum()} LJ:{lj_mask.sum()} valid):')
                print(f'  Q integral:  {q_int:10.2f} kJ/mol·Å')
                print(f'  LJ integral: {lj_int:10.2f} kJ/mol·Å')
                print(f'  Total:       {total_int:10.2f} kJ/mol·Å')
                print()

                rows.append({
                    'Range': label, 'r_min': r_min, 'r_max': r_max,
                    'Q_integral': q_int, 'LJ_integral': lj_int,
                    'Total_integral': total_int,
                })
            except Exception as e:
                print(f'{label}: ERROR — {e}')

        df_integration = pd.DataFrame(rows)

        if save and not df_integration.empty:
            import os
            os.makedirs(results_dir, exist_ok=True)
            fname = (f'{results_dir}/{compound}_{system.replace(" ", "_")}'
                     f'_{cutoff.replace(" ", "")}_integration.csv')
            df_integration.to_csv(fname, index=False)
            print(f'Saved: {fname}')

        # ── Optional integration-region plot ──────────────────────────
        if show_plot or save_plot:
            _c = curve_colors or {'Q': 'red', 'LJ': 'green', 'Total': 'black'}
            _ls = curve_linestyles or {'Q': '--', 'LJ': '--', 'Total': '-'}

            # Blue gradient: light = bulk (small r), dark = clay (large r)
            _blue_gradient = [
                "#d9f3fc", "#b8eaf8", "#8fe0f4", "#5dd6f9", "#29caf7",
                "#1ab8e8", "#0199c4", "#017ca1", "#016b88", "#014d63", "#013d50",
            ]
            _grad = fill_colors if fill_colors is not None else _blue_gradient

            # Map each range's midpoint to a gradient color
            r_mids = np.array([(r_min + r_max) / 2.0
                               for r_min, r_max, _ in integration_ranges])
            r_lo, r_hi = r_mids.min(), r_mids.max()
            def _pick_color(mid):
                if r_hi == r_lo:
                    return _grad[len(_grad) // 2]
                norm = (mid - r_lo) / (r_hi - r_lo)
                return _grad[int(round(norm * (len(_grad) - 1)))]

            # Integration region spans: only within [r_start, r_end]
            r_start = min(r[0] for r in integration_ranges)
            r_end   = max(r[1] for r in integration_ranges)

            fig_int, ax_int = plt.subplots(figsize=figsize)

            # Clip raw data to integration span FIRST, then smooth — prevents boundary artifacts
            # Keep full dist for x-axis range (Option B: curves trimmed, x-axis shows full extent)
            _x_full_min, _x_full_max = np.nanmin(dist), np.nanmax(dist)
            raw_clip = (dist >= r_start) & (dist <= r_end)
            dist_c = dist[raw_clip]
            dist_q,  q_plot  = self.smooth_energy_curve(dist_c, q_energy[raw_clip],     smooth=smooth)
            dist_lj, lj_plot = self.smooth_energy_curve(dist_c, lj_energy[raw_clip],    smooth=smooth)
            dist_t,  t_plot  = self.smooth_energy_curve(dist_c, total_energy[raw_clip], smooth=smooth)

            ax_int.plot(dist_q,  q_plot,  color=_c['Q'],     linestyle=_ls['Q'],
                        linewidth=linewidth, label='Q',     zorder=4)
            ax_int.plot(dist_lj, lj_plot, color=_c['LJ'],    linestyle=_ls['LJ'],
                        linewidth=linewidth, label='LJ',    zorder=4)
            ax_int.plot(dist_t,  t_plot,  color=_c['Total'], linestyle=_ls['Total'],
                        linewidth=linewidth, label='Total', zorder=5)
            ax_int.axhline(0, color='gray', linestyle='-', alpha=0.4, linewidth=0.8)

            # Shade area under the Total curve within each integration range.
            # fill_between(x, y, 0) handles zero crossings naturally:
            # positive areas fill above zero (repulsion), negative below (attraction).
            for r_min, r_max, label in integration_ranges:
                color = _pick_color((r_min + r_max) / 2.0)
                # Use smoothed Total if available
                m = (dist_t >= r_min) & (dist_t <= r_max)
                if m.sum() > 1:
                    ax_int.fill_between(dist_t[m], t_plot[m], 0,
                                        alpha=fill_alpha, color=color,
                                        label=f'{label} [{r_min}–{r_max} Å]',
                                        zorder=2)

            # Collect unique boundary positions: first occurrence wins for shared r_min
            # so bulk boundary (r_min=1) keeps the lightest color, not the last/darkest
            boundaries = {}
            for r_min, r_max, _ in integration_ranges:
                color = _pick_color((r_min + r_max) / 2.0)
                if r_min not in boundaries:   # first (lightest) wins for shared left edge
                    boundaries[r_min] = color
                boundaries[r_max] = color     # r_max always gets its own range color
            for xval, color in boundaries.items():
                ax_int.axvline(xval, color=color, linewidth=1.0,
                               linestyle='--', alpha=0.7, zorder=3)

            self._apply_style(ax_int,
                              xlabel='Distance (Å)', ylabel='Energy (kJ/mol)',
                              title=f'Integration regions — {compound} in {system} ({cutoff})',
                              title_fontsize=title_fontsize, title_fontweight=title_fontweight,
                              show_title=show_title, label_fontsize=label_fontsize,
                              label_fontweight=label_fontweight, tick_fontsize=tick_fontsize,
                              tick_fontweight=tick_fontweight, legend_fontsize=legend_fontsize,
                              show_grid=show_grid, grid_alpha=grid_alpha)
            ax_int.legend(fontsize=legend_fontsize, frameon=False)
            # x-axis shows full raw data extent; curves stop at integration boundary
            ax_int.set_xlim(_x_full_min, _x_full_max)
            plt.tight_layout()

            if save_plot:
                fname_plot = (f'{self.output_dir}/{compound}_{system.replace(" ", "_")}'
                              f'_{cutoff.replace(" ", "")}_integration_regions.png')
                plt.savefig(fname_plot, dpi=self.dpi, bbox_inches='tight',
                            transparent=transparent_bg)
                print(f'Saved: {fname_plot}')
            if show_plot:
                plt.show()
            else:
                plt.close(fig_int)

        return df_integration

    # ------------------------------------------------------------------
    # Summary statistics export (publication-ready table)
    # ------------------------------------------------------------------
    def summary_export(self, excel_path, compound, system, c6c12_zero,
                       cutoff, results_dir='results', save=True,
                       contact_distance=None):
        """
        Build a publication-ready summary table and optionally save to CSV.

        Parameters
        ----------
        contact_distance : float or None
            Distance (Å) for "at contact" statistics. If None, uses the first bin.

        Returns
        -------
        df_summary : DataFrame with Parameter / Value / Unit columns
        """
        # Use cache to skip Excel read if available
        if self.get_smoothed_energy_data is not None:
            data = self.get_smoothed_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff=cutoff, smooth=False)
            dist, q, lj, total = (data['distance_raw'], data['q_raw'],
                                   data['lj_raw'], data['total_raw'])
        else:
            dist, q, lj, total = self.get_energy_data(
                excel_path, compound, system, c6c12_zero, cutoff)

        # "At contact" bin: closest to contact_distance, defaulting to first bin
        if contact_distance is not None:
            contact_idx = int(np.argmin(np.abs(dist - contact_distance)))
        else:
            contact_idx = 0
        contact_r = dist[contact_idx]

        df_summary = pd.DataFrame({
            'Parameter': [
                'Compound', 'System', 'Force Field', 'Cutoff radius',
                'Interaction group', 'Distance range', 'Number of bins',
                'Q minimum', 'LJ minimum', 'Total minimum',
                f'Q at contact ({contact_r:.1f} Å)',
                f'LJ at contact ({contact_r:.1f} Å)',
                f'Total at contact ({contact_r:.1f} Å)',
            ],
            'Value': [
                compound, system,
                'C6C12(0)' if c6c12_zero else 'Standard',
                cutoff, 'PULL1-MMT (drug-clay)',
                f'{dist[0]:.1f} – {dist[-1]:.1f}', len(dist),
                f'{np.nanmin(q):.2f}', f'{np.nanmin(lj):.2f}', f'{np.nanmin(total):.2f}',
                f'{q[contact_idx]:.2f}', f'{lj[contact_idx]:.2f}', f'{total[contact_idx]:.2f}',
            ],
            'Unit': [
                '-', '-', '-', '-', '-', 'Å', '-',
                'kJ/mol', 'kJ/mol', 'kJ/mol',
                'kJ/mol', 'kJ/mol', 'kJ/mol',
            ],
        })

        print('\n=== Analysis Summary ===\n')
        print(df_summary.to_string(index=False))

        if save:
            import os
            os.makedirs(results_dir, exist_ok=True)
            fname = f'{results_dir}/{compound}_{system.replace(" ", "_")}_summary.csv'
            df_summary.to_csv(fname, index=False)
            print(f'\nSaved: {fname}')

        print('\n' + '=' * 60)
        print('ANALYSIS COMPLETE')
        print('=' * 60)

        return df_summary

    # ------------------------------------------------------------------
    # Compare one compound across multiple salt systems
    # ------------------------------------------------------------------
    def plot_system_comparison(self, excel_path, compound, systems, c6c12_zero=False,
                               cutoff='r 0.8', smooth=False, plot_range=None,
                               figsize=(16, 5), individual_figsize=(8, 6), linewidth=2,
                               system_colors=None,
                               title_fontsize=14, title_fontweight='bold', show_title=True,
                               label_fontsize=13, label_fontweight='normal',
                               tick_fontsize=11, tick_fontweight='normal',
                               legend_fontsize=10, show_legend=True,
                               legend_loc='best', legend_ncol=1,
                               legend_frameon=True, legend_framealpha=0.8,
                               show_grid=True, grid_alpha=0.3,
                               xlim=None,
                               show_individual_figures=False,
                               save_individual_figures=False,
                               save_combined_figure=True, transparent_bg=False):
        """
        1×3 panel comparing Q, LJ, Total for one compound across multiple systems.

        Parameters
        ----------
        systems       : list of system name strings
        system_colors : dict mapping system name → color, or None for auto
        xlim          : (x_min, x_max) visible x-axis range in Å, independent of plot_range
        """
        auto_colors = plt.cm.tab10(np.linspace(0, 1, len(systems)))
        if system_colors is None:
            system_colors = {s: auto_colors[i] for i, s in enumerate(systems)}

        style = dict(title_fontsize=title_fontsize, title_fontweight=title_fontweight,
                     show_title=show_title, label_fontsize=label_fontsize,
                     label_fontweight=label_fontweight, tick_fontsize=tick_fontsize,
                     tick_fontweight=tick_fontweight, legend_fontsize=legend_fontsize,
                     show_grid=show_grid, grid_alpha=grid_alpha)

        fig, axes = plt.subplots(1, 3, figsize=figsize)
        _full_xmin, _full_xmax = None, None  # track full data extent across all systems

        for system in systems:
            color = system_colors.get(system, None)
            try:
                if self.get_smoothed_energy_data is not None:
                    data = self.get_smoothed_energy_data(
                        excel_path, compound, system, c6c12_zero, cutoff=cutoff, smooth=False)
                    dist, q, lj, total = (data['distance_raw'], data['q_raw'],
                                          data['lj_raw'], data['total_raw'])
                else:
                    dist, q, lj, total = self.get_energy_data(
                        excel_path, compound, system, c6c12_zero, cutoff)
                dist, q, lj, total = self._apply_range(dist, q, lj, total, plot_range=plot_range)
                dist_q, q_s   = self.smooth_energy_curve(dist, q,     smooth=smooth)
                dist_lj, lj_s = self.smooth_energy_curve(dist, lj,    smooth=smooth)
                dist_t, tot_s = self.smooth_energy_curve(dist, total, smooth=smooth)
                axes[0].plot(dist_q,  q_s,   color=color, linewidth=linewidth, label=system)
                axes[1].plot(dist_lj, lj_s,  color=color, linewidth=linewidth, label=system)
                axes[2].plot(dist_t,  tot_s, color=color, linewidth=linewidth, label=system)
            except Exception as e:
                print(f'Warning: Skipping {system}: {e}')

        for ax, ylabel, ptitle in zip(axes,
                ['Q Energy (kJ/mol)', 'LJ Energy (kJ/mol)', 'Total Energy (kJ/mol)'],
                [f'{compound}: Q (Coulomb)', f'{compound}: LJ', f'{compound}: Total']):
            ax.axhline(0, color='k', linestyle='--', alpha=0.3)
            if show_legend:
                ax.legend(loc=legend_loc, ncol=legend_ncol, fontsize=legend_fontsize,
                         frameon=legend_frameon, framealpha=legend_framealpha)
            self._apply_style(ax, xlabel='Distance (Å)', ylabel=ylabel,
                              title=ptitle, **style)
            # x-axis: full raw extent; curves: trimmed to plot_range
            _xlo = xlim[0] if xlim else _full_xmin
            _xhi = xlim[1] if xlim else _full_xmax
            if _xlo is not None:
                ax.set_xlim(_xlo, _xhi)

        plt.tight_layout()
        if save_individual_figures or show_individual_figures:
            for ax_src, key, ylabel_ind in zip(axes,
                    ['Q', 'LJ', 'Total'],
                    ['Q Energy (kJ/mol)', 'LJ Energy (kJ/mol)', 'Total Energy (kJ/mol)']):
                fig_ind, ax_ind = plt.subplots(figsize=individual_figsize)
                for line in ax_src.get_lines():
                    ax_ind.plot(line.get_xdata(), line.get_ydata(),
                               color=line.get_color(), linewidth=line.get_linewidth(),
                               linestyle=line.get_linestyle(), label=line.get_label())
                ax_ind.axhline(0, color='k', linestyle='--', alpha=0.3)
                if show_legend:
                    ax_ind.legend(loc=legend_loc, ncol=legend_ncol, fontsize=legend_fontsize,
                                 frameon=legend_frameon, framealpha=legend_framealpha)
                self._apply_style(ax_ind, xlabel='Distance (Å)', ylabel=ylabel_ind,
                                  title=f'{compound}: {key}', **style)
                # apply xlim only when explicitly set
                if xlim is not None:
                    ax_ind.set_xlim(*xlim)
                elif _full_xmin is not None:
                    ax_ind.set_xlim(_full_xmin, _full_xmax)
                plt.tight_layout()
                if save_individual_figures:
                    fname_ind = (f'{self.output_dir}/{compound}_{cutoff.replace(" ", "")}'
                                 f'_system_comparison_{key}.png')
                    plt.savefig(fname_ind, dpi=self.dpi, bbox_inches='tight',
                                transparent=transparent_bg)
                    print(f'Saved: {fname_ind}')
                if show_individual_figures:
                    plt.show()
                else:
                    plt.close(fig_ind)
        if save_combined_figure:
            fname = (f'{self.output_dir}/{compound}_{cutoff.replace(" ", "")}'
                     f'_system_comparison.png')
            plt.savefig(fname, dpi=self.dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'Saved: {fname}')
        plt.show()
        return fig, axes

    # ------------------------------------------------------------------
    # Compare multiple compounds in one system
    # ------------------------------------------------------------------
    def plot_compound_comparison(self, excel_path, compounds, system, c6c12_zero=False,
                                 cutoff='r 0.8', smooth=False, plot_range=None,
                                 figsize=(16, 5), individual_figsize=(8, 6), linewidth=2,
                                 compound_colors=None,
                                 title_fontsize=14, title_fontweight='bold', show_title=True,
                                 label_fontsize=13, label_fontweight='normal',
                                 tick_fontsize=11, tick_fontweight='normal',
                                 legend_fontsize=10, show_legend=True,
                                 legend_loc='best', legend_ncol=1,
                                 legend_frameon=True, legend_framealpha=0.8,
                                 show_grid=True, grid_alpha=0.3,
                                 xlim=None,
                                 show_individual_figures=False,
                                 save_individual_figures=False,
                                 save_combined_figure=True, transparent_bg=False,
                                 print_summary=True):
        """
        1×3 panel comparing Q, LJ, Total for multiple compounds in one system.

        Parameters
        ----------
        compounds        : list of compound name strings
        compound_colors  : dict mapping compound name → color, or None for auto
        xlim             : (x_min, x_max) visible x-axis range in Å, independent of plot_range
        print_summary    : bool — print minimum Total energy table after plotting
        """
        auto_colors = plt.cm.tab10(np.linspace(0, 1, len(compounds)))
        if compound_colors is None:
            compound_colors = {c: auto_colors[i] for i, c in enumerate(compounds)}

        style = dict(title_fontsize=title_fontsize, title_fontweight=title_fontweight,
                     show_title=show_title, label_fontsize=label_fontsize,
                     label_fontweight=label_fontweight, tick_fontsize=tick_fontsize,
                     tick_fontweight=tick_fontweight, legend_fontsize=legend_fontsize,
                     show_grid=show_grid, grid_alpha=grid_alpha)

        fig, axes = plt.subplots(1, 3, figsize=figsize)
        summary_rows = []
        _full_xmin2, _full_xmax2 = None, None  # track full data extent across all compounds

        for compound in compounds:
            color = compound_colors.get(compound, None)
            try:
                if self.get_smoothed_energy_data is not None:
                    data = self.get_smoothed_energy_data(
                        excel_path, compound, system, c6c12_zero, cutoff=cutoff, smooth=False)
                    dist, q, lj, total = (data['distance_raw'], data['q_raw'],
                                          data['lj_raw'], data['total_raw'])
                else:
                    dist, q, lj, total = self.get_energy_data(
                        excel_path, compound, system, c6c12_zero, cutoff)
                # capture full extent before trimming
                if _full_xmin2 is None or np.nanmin(dist) < _full_xmin2: _full_xmin2 = np.nanmin(dist)
                if _full_xmax2 is None or np.nanmax(dist) > _full_xmax2: _full_xmax2 = np.nanmax(dist)
                dist, q, lj, total = self._apply_range(dist, q, lj, total, plot_range=plot_range)
                dist_q, q_s   = self.smooth_energy_curve(dist, q,     smooth=smooth)
                dist_lj, lj_s = self.smooth_energy_curve(dist, lj,    smooth=smooth)
                dist_t, tot_s = self.smooth_energy_curve(dist, total, smooth=smooth)
                axes[0].plot(dist_q,  q_s,   color=color, linewidth=linewidth, label=compound)
                axes[1].plot(dist_lj, lj_s,  color=color, linewidth=linewidth, label=compound)
                axes[2].plot(dist_t,  tot_s, color=color, linewidth=linewidth, label=compound)
                if print_summary:
                    idx_min = np.nanargmin(total)
                    summary_rows.append((compound, np.nanmin(total), dist[idx_min]))
            except Exception as e:
                print(f'Warning: Skipping {compound}: {e}')

        for ax, ylabel, ptitle in zip(axes,
                ['Q Energy (kJ/mol)', 'LJ Energy (kJ/mol)', 'Total Energy (kJ/mol)'],
                [f'Q — {system}', f'LJ — {system}', f'Total — {system}']):
            ax.axhline(0, color='k', linestyle='--', alpha=0.3)
            if show_legend:
                ax.legend(loc=legend_loc, ncol=legend_ncol, fontsize=legend_fontsize,
                         frameon=legend_frameon, framealpha=legend_framealpha)
            self._apply_style(ax, xlabel='Distance (Å)', ylabel=ylabel,
                              title=ptitle, **style)
            # x-axis: full raw extent; curves: trimmed to plot_range
            _xlo2 = xlim[0] if xlim else _full_xmin2
            _xhi2 = xlim[1] if xlim else _full_xmax2
            if _xlo2 is not None:
                ax.set_xlim(_xlo2, _xhi2)

        plt.tight_layout()
        if save_individual_figures or show_individual_figures:
            for ax_src, key, ylabel_ind in zip(axes,
                    ['Q', 'LJ', 'Total'],
                    ['Q Energy (kJ/mol)', 'LJ Energy (kJ/mol)', 'Total Energy (kJ/mol)']):
                fig_ind, ax_ind = plt.subplots(figsize=individual_figsize)
                for line in ax_src.get_lines():
                    ax_ind.plot(line.get_xdata(), line.get_ydata(),
                               color=line.get_color(), linewidth=line.get_linewidth(),
                               linestyle=line.get_linestyle(), label=line.get_label())
                ax_ind.axhline(0, color='k', linestyle='--', alpha=0.3)
                if show_legend:
                    ax_ind.legend(loc=legend_loc, ncol=legend_ncol, fontsize=legend_fontsize,
                                 frameon=legend_frameon, framealpha=legend_framealpha)
                self._apply_style(ax_ind, xlabel='Distance (Å)', ylabel=ylabel_ind,
                                  title=f'{system}: {key}', **style)
                if xlim is not None:
                    ax_ind.set_xlim(*xlim)
                elif _full_xmin2 is not None:
                    ax_ind.set_xlim(_full_xmin2, _full_xmax2)
                plt.tight_layout()
                if save_individual_figures:
                    fname_ind = (f'{self.output_dir}/{system.replace(" ", "_")}'
                                 f'_{cutoff.replace(" ", "")}'
                                 f'_compound_comparison_{key}.png')
                    plt.savefig(fname_ind, dpi=self.dpi, bbox_inches='tight',
                                transparent=transparent_bg)
                    print(f'Saved: {fname_ind}')
                if show_individual_figures:
                    plt.show()
                else:
                    plt.close(fig_ind)
        if save_combined_figure:
            fname = (f'{self.output_dir}/{system.replace(" ", "_")}_{cutoff.replace(" ", "")}'
                     f'_compound_comparison.png')
            plt.savefig(fname, dpi=self.dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'Saved: {fname}')
        plt.show()

        if print_summary and summary_rows:
            print(f'\nMinimum Total Energy — {system} ({cutoff}):')
            print('=' * 55)
            for compound, min_e, min_d in sorted(summary_rows, key=lambda x: x[1]):
                print(f'  {compound:20s}: {min_e:8.2f} kJ/mol at {min_d:.1f} Å')

        return fig, axes