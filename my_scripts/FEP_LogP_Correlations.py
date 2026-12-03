#!/usr/bin/env python3
"""
FEP LogP Correlation Plots
===========================
Create publication-quality correlation plots for LogP analysis:
1. Adsorption vs LogP (colored by solvation energy)
2. Computed LogP vs Experimental LogP (ZINC database validation)

Usage:
    plotter = LogP_CorrelationPlotter()
    
    # Plot 1: Adsorption vs LogP
    plotter.plot_adsorption_vs_logP(
        logP_values, adsorption_energies, solvation_energies, 
        molecular_weights, errors=adsorption_errors
    )
    
    # Plot 2: Computed vs Experimental LogP
    plotter.plot_computed_vs_experimental_logP(
        experimental_logP, computed_logP, solvation_energies,
        molecular_weights, errors=computed_errors
    )
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Circle
from scipy import stats


class LogP_CorrelationPlotter:
    """
    Generate correlation plots for LogP analysis with bubble plots.
    """
    
    def __init__(
        self,
        font_family=None,
        font_size=18,
        grid_style='--',
        grid_alpha=0.5,
        colormap='jet',
    ):
        """
        Initialize plotter with consistent style settings.
        
        Parameters
        ----------
        font_family : str
            Font family for all text (default: 'Times New Roman')
        font_size : int
            Base font size for axes labels (default: 18)
        grid_style : str
            Grid line style (default: '--')
        grid_alpha : float
            Grid transparency (default: 0.5)
        colormap : str
            Matplotlib colormap name (default: 'jet')
        """
        self.font_family = font_family
        self.font_size = font_size
        self.grid_style = grid_style
        self.grid_alpha = grid_alpha
        self.colormap = colormap
        
        # only override global font if explicitly requested
        if font_family is not None:
            mpl.rcParams['font.family'] = font_family
        mpl.rcParams['font.size'] = font_size
        mpl.rcParams['axes.unicode_minus'] = False
    
    
    def _create_bubble_legend(self, ax, molecular_weights, scale_factor=0.18,
                               fontsize=None, frameon=False, framealpha=0.0,
                               loc='lower right', ncol=1):
        """
        Create manual legend for bubble sizes based on molecular weight.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to add legend to
        molecular_weights : array-like
            Molecular weights for all compounds
        scale_factor : float
            Scaling factor for bubble sizes (default: 0.18)
        
        Returns
        -------
        legend : matplotlib.legend.Legend
            The created legend object
        """
        _fs = fontsize or (self.font_size - 4)
        mw_scaled = np.array(molecular_weights) * scale_factor
        # Create 5 evenly-spaced representative sizes
        min_size = np.round(np.min(mw_scaled), -1)
        max_size = np.round(np.max(mw_scaled), -1)
        bubble_sizes = np.arange(min_size, max_size + 15, 15)
        
        legend_elements = []
        for size in bubble_sizes:
            legend_elements.append(
                plt.scatter([], [], s=size, marker='o',
                           edgecolors='k', facecolors='none', linewidths=1.5)
            )
        
        if isinstance(loc, (tuple, list)):
            # convert 0-100 percentage coords to 0-1 axes fraction (same convention as fit_equation_loc)
            leg_kw = dict(loc='lower left', bbox_to_anchor=(loc[0] / 100.0, loc[1] / 100.0))
        else:
            leg_kw = dict(loc=loc)
        legend = ax.legend(
            legend_elements,
            [f'{int(s)}' for s in bubble_sizes],
            title='MW/0.18\n(g/mol)',
            frameon=frameon,
            framealpha=framealpha,
            scatterpoints=1,
            fontsize=_fs,
            title_fontsize=_fs + 2,
            ncol=ncol,
            **leg_kw,
        )
        
        return legend
    
    
    def plot_adsorption_vs_logP(
        self,
        logP_values=None,
        adsorption_energies=None,
        solvation_energies=None,
        molecular_weights=None,
        errors=None,
        df=None,
        water_model='spc',
        xlabel='Corrected LogP',
        ylabel='Adsorption Free Energy (kJ/mol)',
        cbar_label='Solvation Free Energy (kJ/mol)',
        show_cbar=True,
        cbar_fontsize=None,
        title=None,
        show_title=True,
        title_fontsize=None,
        title_fontweight='bold',
        label_fontsize=None,
        label_fontweight='normal',
        tick_fontsize=None,
        tick_fontweight='normal',
        show_grid=True,
        grid_alpha=None,
        show_legend=True,
        legend_loc='lower right',
        legend_ncol=1,
        legend_fontsize=None,
        legend_frameon=False,
        legend_framealpha=0.0,
        xlim=None,
        ylim=None,
        bubble_scale=0.18,
        scatter_alpha=0.8,
        scatter_edgecolor='k',
        scatter_linewidth=0.5,
        show_fit=False,
        abs_energies=True,
        verbose=False,
        compound_names=None,
        show_fit_equation=True,
        show_p_value=True,
        fit_equation_loc='upper left',
        fit_equation_fontsize=None,
        fit_equation_fontweight='normal',
        fit_equation_bg_alpha=0.8,
        fit_equation_frame_on=True,
        fit_equation_frame_alpha=1.0,
        figsize=(10, 8),
        transparent_bg=False,
        output_path=None,
        dpi=300,
        show=True,
    ):
        """
        Plot adsorption energy vs LogP with bubble size by MW and color by solvation energy.
        
        Parameters
        ----------
        logP_values : array-like, optional
            Computed or corrected LogP values (X-axis).
            If None, must provide df and will extract from df['logP_w_cads'] or df['logP_w_cads_spce']
        adsorption_energies : array-like, optional
            Adsorption free energies in kJ/mol (Y-axis).
            If None, must provide df and will extract from df['dG_ads_mean']
        solvation_energies : array-like, optional
            Solvation free energies for color mapping.
            If None, must provide df and will extract from df['dG_water'] or df['dG_water_spce']
        molecular_weights : array-like, optional
            Molecular weights (for bubble size).
            If None, must provide df and will extract from df['MW']
        errors : array-like, optional
            Error bars for Y-axis (adsorption energies).
            If None and df provided, will try df['dG_ads_sd']
        df : pd.DataFrame, optional
            DataFrame containing the data. If provided, will extract columns based on water_model.
        water_model : str
            Water model to use when extracting from df: 'spc' or 'spce' (default: 'spc')
            - 'spc': Uses logP_w_cads, dG_water, etc. (no suffix)
            - 'spce': Uses logP_w_cads_spce, dG_water_spce, etc. (with _spce suffix)
        xlabel : str
            X-axis label
        ylabel : str
            Y-axis label
        cbar_label : str
            Colorbar label
        title : str, optional
            Plot title
        figsize : tuple
            Figure size (width, height)
        output_path : str, optional
            Save figure to this path
        dpi : int
            Resolution for saved figure
        show : bool
            Display the figure
        
        Returns
        -------
        fig : matplotlib.figure.Figure
        ax : matplotlib.axes.Axes
        
        Examples
        --------
        # Method 1: Pass arrays directly (original method)
        >>> plotter.plot_adsorption_vs_logP(
        ...     logP_values=logP_w_cads,
        ...     adsorption_energies=dG_ads,
        ...     solvation_energies=solvation_water,
        ...     molecular_weights=mw
        ... )
        
        # Method 2: Pass DataFrame and specify water model (NEW)
        >>> plotter.plot_adsorption_vs_logP(
        ...     df=merged_df,
        ...     water_model='spc',  # or 'spce'
        ...     xlabel='LogP(w/c_ads) FEP-SPC'
        ... )
        """
        # Validate water_model
        if water_model.lower() not in ['spc', 'spce']:
            raise ValueError(f"water_model must be 'spc' or 'spce', got '{water_model}'")
        
        water_model = water_model.lower()
        
        # IMPORTANT: Warn if user passes arrays AND specifies non-default water_model
        # (water_model only works when df is provided, not when arrays are passed directly)
        if df is None and logP_values is not None and water_model != 'spc':
            raise ValueError(
                f"water_model='{water_model}' has NO EFFECT when passing arrays directly!\n"
                f"  → You passed logP_values array, so water_model is ignored.\n"
                f"  → To use water_model parameter, pass df=your_dataframe instead.\n"
                f"  → OR extract the correct columns yourself: plot_df['logP_w_cads_spce'].values"
            )
        
        # Extract data from DataFrame if provided
        if df is not None:
            suffix = '' if water_model == 'spc' else '_spce'
            
            if logP_values is None:
                col = f'logP_w_cads{suffix}'
                if col not in df.columns:
                    raise KeyError(f"Column '{col}' not found in DataFrame. Available: {list(df.columns)}")
                logP_values = df[col].values
            
            if adsorption_energies is None:
                if 'dG_ads_mean' in df.columns:
                    adsorption_energies = df['dG_ads_mean'].values
                elif 'dG_ads_kJmol' in df.columns:
                    adsorption_energies = df['dG_ads_kJmol'].values
                else:
                    raise KeyError("Neither 'dG_ads_mean' nor 'dG_ads_kJmol' found in DataFrame")
            
            if solvation_energies is None:
                col = f'dG_water{suffix}'
                if col not in df.columns:
                    raise KeyError(f"Column '{col}' not found in DataFrame. Available: {list(df.columns)}")
                solvation_energies = df[col].values
            
            if molecular_weights is None:
                if 'MW' in df.columns:
                    molecular_weights = df['MW'].values
                else:
                    raise KeyError("Column 'MW' not found in DataFrame")
            
            if errors is None:
                if 'dG_ads_sd' in df.columns:
                    errors = df['dG_ads_sd'].values
        
        # Validate required data
        if logP_values is None:
            raise ValueError("Must provide either logP_values array or df parameter")
        if adsorption_energies is None:
            raise ValueError("Must provide either adsorption_energies array or df parameter")
        if solvation_energies is None:
            raise ValueError("Must provide either solvation_energies array or df parameter")
        if molecular_weights is None:
            raise ValueError("Must provide either molecular_weights array or df parameter")
        
        adsorption_energies = np.asarray(adsorption_energies, dtype=float)
        if abs_energies:
            adsorption_energies = np.abs(adsorption_energies)
        
        if verbose:
            import pandas as pd
            _names = (list(compound_names) if compound_names is not None
                      else [str(i) for i in range(len(logP_values))])
            _tbl = {'Compound': _names,
                    'X (logP)': np.round(logP_values, 4),
                    'Y (energy)': np.round(adsorption_energies, 4)}
            if errors is not None:
                _tbl['±error'] = np.round(errors, 4)
            _tbl['Color'] = np.round(solvation_energies, 3)
            _tbl['MW'] = np.round(molecular_weights, 1)
            print('plot_adsorption_vs_logP — data used in plot')
            print(f'  abs_energies={abs_energies}', end='')
            if abs_energies is False and np.all(np.asarray(adsorption_energies) >= 0):
                print('  ⚠ WARNING: all Y values are already ≥ 0 — '
                      'you may have called np.abs() on your array before passing it. '
                      'abs_energies=False has no effect on pre-absolute data.', end='')
            print()
            print(pd.DataFrame(_tbl).to_string(index=False))
            print()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        _lfs  = label_fontsize  or self.font_size
        _tfs  = tick_fontsize   or (self.font_size - 2)
        _tifs = title_fontsize  or (self.font_size + 2)
        _cfs  = cbar_fontsize   or (self.font_size - 2)
        _lgfs = legend_fontsize or (self.font_size - 4)
        _ga   = grid_alpha if grid_alpha is not None else self.grid_alpha
        
        # Scale bubble sizes
        bubble_sizes = np.round(np.array(molecular_weights) * bubble_scale, -1)
        
        # Create color array (normalize solvation energies)
        colors = np.linspace(1, 100, len(solvation_energies))
        
        # Main scatter plot
        scatter = ax.scatter(
            logP_values, adsorption_energies,
            s=bubble_sizes,
            c=solvation_energies,
            cmap=self.colormap,
            edgecolors=scatter_edgecolor,
            linewidths=scatter_linewidth,
            alpha=scatter_alpha,
            zorder=3
        )
        
        # Error bars
        if errors is not None:
            ax.errorbar(
                logP_values, adsorption_energies, yerr=errors,
                fmt='none', ecolor='black', elinewidth=1,
                capsize=3, capthick=1, alpha=0.6, zorder=2
            )
        
        # Colorbar
        if show_cbar:
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label(cbar_label, rotation=270, labelpad=25, fontsize=_cfs)
            cbar.ax.tick_params(labelsize=_cfs - 2)
        
        # Bubble size legend
        if show_legend:
            self._create_bubble_legend(ax, molecular_weights, scale_factor=bubble_scale,
                                       fontsize=_lgfs, frameon=legend_frameon,
                                       framealpha=legend_framealpha, loc=legend_loc,
                                       ncol=legend_ncol)
        
        # Linear fit (optional)
        if show_fit:
            from scipy.stats import linregress
            _x, _y = np.asarray(logP_values), np.asarray(adsorption_energies)
            mask = np.isfinite(_x) & np.isfinite(_y)
            slope, intercept, r_value, p_value, _ = linregress(_x[mask], _y[mask])
            x_fit = np.linspace(_x[mask].min(), _x[mask].max(), 100)
            ax.plot(x_fit, slope * x_fit + intercept, 'r--', linewidth=2, label='Linear fit', zorder=5)
            if show_fit_equation:
                eq = (f'y = {slope:.3f}x + {intercept:.3f}\nR\u00b2 = {r_value**2:.3f}'
                      + (f'\np = {p_value:.2e}' if show_p_value else ''))
                _eq_fs = fit_equation_fontsize or _tfs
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
                ax.text(_ex, _ey, eq, transform=ax.transAxes,
                        fontsize=_eq_fs, fontweight=fit_equation_fontweight,
                        verticalalignment=_eva, horizontalalignment=_eha,
                        bbox=_eq_bbox)
        
        # Axes labels & title
        ax.set_xlabel(xlabel, fontsize=_lfs, fontweight=label_fontweight)
        ax.set_ylabel(ylabel, fontsize=_lfs, fontweight=label_fontweight)
        if title and show_title:
            ax.set_title(title, fontsize=_tifs, fontweight=title_fontweight)
        
        ax.grid(show_grid, linestyle=self.grid_style, alpha=_ga, color=[0, 0.5, 0.5], zorder=1)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=_tfs)
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontweight(tick_fontweight)
        
        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'\u2713 Saved \u2192 {output_path}')
        
        if show:
            plt.show()
        
        return fig, ax
    
    
    def plot_computed_vs_experimental_logP(
        self,
        experimental_logP,
        computed_logP=None,
        solvation_energies=None,
        molecular_weights=None,
        errors=None,
        df=None,
        water_model='spc',
        xlabel='ZINC LogP (Experimental)',
        ylabel='Computed LogP (FEP)',
        cbar_label='Solvation Free Energy (kJ/mol)',
        show_cbar=True,
        cbar_fontsize=None,
        title=None,
        show_title=True,
        title_fontsize=None,
        title_fontweight='bold',
        label_fontsize=None,
        label_fontweight='normal',
        tick_fontsize=None,
        tick_fontweight='normal',
        show_grid=True,
        grid_alpha=None,
        show_legend=True,
        legend_loc='lower right',
        legend_ncol=1,
        legend_fontsize=None,
        legend_frameon=False,
        legend_framealpha=0.0,
        xlim=None,
        ylim=None,
        bubble_scale=0.18,
        scatter_alpha=0.8,
        scatter_edgecolor='k',
        scatter_linewidth=0.5,
        show_unity_line=True,
        show_fit=True,
        show_fit_equation=True,
        show_p_value=True,
        fit_equation_loc='upper left',
        fit_equation_fontsize=None,
        fit_equation_fontweight='normal',
        fit_equation_bg_alpha=0.8,
        fit_equation_frame_on=True,
        fit_equation_frame_alpha=1.0,
        figsize=(10, 8),
        transparent_bg=False,
        output_path=None,
        dpi=300,
        show=True,
    ):
        """
        Plot computed vs experimental LogP with linear fit and validation.
        
        Parameters
        ----------
        experimental_logP : array-like
            Experimental LogP values from database (X-axis)
        computed_logP : array-like, optional
            Computed LogP values from FEP (Y-axis). 
            If None, must provide df and will extract from df['logP_o_w'] or df['logP_o_w_spce']
        solvation_energies : array-like, optional
            Solvation free energies for color mapping.
            If None, must provide df and will extract from df['dG_water'] or df['dG_water_spce']
        molecular_weights : array-like, optional
            Molecular weights (for bubble size).
            If None, must provide df and will extract from df['MW']
        errors : array-like, optional
            Error bars for Y-axis (computed LogP, typically 95% CI).
            If None and df provided, will try df['logP_o_w_error'] or df['logP_o_w_error_spce']
        df : pd.DataFrame, optional
            DataFrame containing the data. If provided, will extract columns based on water_model.
        water_model : str
            Water model to use when extracting from df: 'spc' or 'spce' (default: 'spc')
            - 'spc': Uses logP_o_w, dG_water, etc. (no suffix)
            - 'spce': Uses logP_o_w_spce, dG_water_spce, etc. (with _spce suffix)
        xlabel : str
            X-axis label
        ylabel : str
            Y-axis label
        cbar_label : str
            Colorbar label
        title : str, optional
            Plot title
        show_unity_line : bool
            Show y=x reference line (perfect agreement)
        show_fit : bool
            Show linear regression fit
        fit_equation_loc : str
            Location for fit equation text box
        figsize : tuple
            Figure size (width, height)
        output_path : str, optional
            Save figure to this path
        dpi : int
            Resolution for saved figure
        show : bool
            Display the figure
        
        Returns
        -------
        fig : matplotlib.figure.Figure
        ax : matplotlib.axes.Axes
        fit_params : dict
            {'slope', 'intercept', 'r_value', 'p_value', 'std_err'}
        
        Examples
        --------
        # Method 1: Pass arrays directly (original method)
        >>> plotter.plot_computed_vs_experimental_logP(
        ...     experimental_logP=chembl_logP,
        ...     computed_logP=logP_fep_ow,
        ...     solvation_energies=solvation_water,
        ...     molecular_weights=mw
        ... )
        
        # Method 2: Pass DataFrame and specify water model (NEW)
        >>> plotter.plot_computed_vs_experimental_logP(
        ...     experimental_logP=chembl_logP,
        ...     df=merged_df,
        ...     water_model='spc',  # or 'spce'
        ...     xlabel='ChEMBL LogP'
        ... )
        """
        # Validate water_model
        if water_model.lower() not in ['spc', 'spce']:
            raise ValueError(f"water_model must be 'spc' or 'spce', got '{water_model}'")
        
        water_model = water_model.lower()
        
        # IMPORTANT: Warn if user passes arrays AND specifies non-default water_model
        # (water_model only works when df is provided, not when arrays are passed directly)
        if df is None and computed_logP is not None and water_model != 'spc':
            raise ValueError(
                f"water_model='{water_model}' has NO EFFECT when passing arrays directly!\n"
                f"  → You passed computed_logP array, so water_model is ignored.\n"
                f"  → To use water_model parameter, pass df=your_dataframe instead.\n"
                f"  → OR extract the correct columns yourself: plot_df['logP_o_w_spce'].values"
            )
        
        # Extract data from DataFrame if provided
        if df is not None:
            suffix = '' if water_model == 'spc' else '_spce'
            
            if computed_logP is None:
                col = f'logP_o_w{suffix}'
                if col not in df.columns:
                    raise KeyError(f"Column '{col}' not found in DataFrame. Available: {list(df.columns)}")
                computed_logP = df[col].values
            
            if solvation_energies is None:
                col = f'dG_water{suffix}'
                if col not in df.columns:
                    raise KeyError(f"Column '{col}' not found in DataFrame. Available: {list(df.columns)}")
                solvation_energies = df[col].values
            
            if molecular_weights is None:
                if 'MW' in df.columns:
                    molecular_weights = df['MW'].values
                else:
                    raise KeyError("Column 'MW' not found in DataFrame")
            
            if errors is None:
                col = f'logP_o_w_error{suffix}'
                if col in df.columns:
                    errors = df[col].values
        
        # Validate required data
        if computed_logP is None:
            raise ValueError("Must provide either computed_logP array or df parameter")
        if solvation_energies is None:
            raise ValueError("Must provide either solvation_energies array or df parameter")
        if molecular_weights is None:
            raise ValueError("Must provide either molecular_weights array or df parameter")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        _lfs  = label_fontsize  or self.font_size
        _tfs  = tick_fontsize   or (self.font_size - 2)
        _tifs = title_fontsize  or (self.font_size + 2)
        _cfs  = cbar_fontsize   or (self.font_size - 2)
        _lgfs = legend_fontsize or (self.font_size - 4)
        _ga   = grid_alpha if grid_alpha is not None else self.grid_alpha
        
        # Scale bubble sizes
        bubble_sizes = np.round(np.array(molecular_weights) * bubble_scale, -1)
        
        # Main scatter plot
        scatter = ax.scatter(
            experimental_logP, computed_logP,
            s=bubble_sizes,
            c=solvation_energies,
            cmap=self.colormap,
            edgecolors=scatter_edgecolor,
            linewidths=scatter_linewidth,
            alpha=scatter_alpha,
            zorder=3
        )
        
        # Error bars
        if errors is not None:
            ax.errorbar(
                experimental_logP, computed_logP, yerr=errors,
                fmt='none', ecolor='black', elinewidth=1,
                capsize=3, capthick=1, alpha=0.6, zorder=2
            )
        
        # Linear fit
        fit_params = {}
        if show_fit:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                experimental_logP, computed_logP
            )
            fit_params = {
                'slope': slope,
                'intercept': intercept,
                'r_value': r_value,
                'p_value': p_value,
                'std_err': std_err,
            }
            
            # Plot fit line
            x_fit = np.array([min(experimental_logP), max(experimental_logP)])
            y_fit = slope * x_fit + intercept
            ax.plot(x_fit, y_fit, 'r-.', linewidth=2, label='Linear fit', zorder=4)
            
            # Add equation text
            if show_fit_equation:
                eqn_text = (f'y = {slope:.3f}x + {intercept:.3f}\n$R^2$ = {r_value**2:.3f}'
                            + (f'\np = {p_value:.2e}' if show_p_value else ''))
                _eq_fs = fit_equation_fontsize or _tfs
                if isinstance(fit_equation_loc, (tuple, list)):
                    _ex, _ey = fit_equation_loc[0] / 100.0, fit_equation_loc[1] / 100.0
                    _eha = 'right' if _ex > 0.5 else 'left'
                    _eva = 'top'   if _ey > 0.5 else 'bottom'
                else:
                    _ex  = 0.05 if 'left'  in fit_equation_loc.lower() else 0.95
                    _ey  = 0.95 if 'upper' in fit_equation_loc.lower() else 0.05
                    _eha = 'left'   if 'left'  in fit_equation_loc.lower() else 'right'
                    _eva = 'top'    if 'upper' in fit_equation_loc.lower() else 'bottom'
                _eq_bbox = (dict(boxstyle='round', facecolor='white',
                                 alpha=fit_equation_bg_alpha,
                                 edgecolor=(0, 0, 0, fit_equation_frame_alpha))
                            if fit_equation_frame_on else None)
                ax.text(_ex, _ey, eqn_text, transform=ax.transAxes,
                        fontsize=_eq_fs, fontweight=fit_equation_fontweight,
                        verticalalignment=_eva, horizontalalignment=_eha,
                        bbox=_eq_bbox)
        
        # Unity line (perfect agreement)
        if show_unity_line:
            lims = [
                min(min(experimental_logP), min(computed_logP)),
                max(max(experimental_logP), max(computed_logP))
            ]
            ax.plot(lims, lims, 'k--', alpha=0.3, linewidth=1.5, 
                   label='Perfect agreement', zorder=1)
        
        # Colorbar
        if show_cbar:
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label(cbar_label, rotation=270, labelpad=25, fontsize=_cfs)
            cbar.ax.tick_params(labelsize=_cfs - 2)
        
        # Bubble size legend
        if show_legend:
            self._create_bubble_legend(ax, molecular_weights, scale_factor=bubble_scale,
                                       fontsize=_lgfs, frameon=legend_frameon,
                                       framealpha=legend_framealpha, loc=legend_loc,
                                       ncol=legend_ncol)
        
        # Axes labels & title
        ax.set_xlabel(xlabel, fontsize=_lfs, fontweight=label_fontweight)
        ax.set_ylabel(ylabel, fontsize=_lfs, fontweight=label_fontweight)
        if title and show_title:
            ax.set_title(title, fontsize=_tifs, fontweight=title_fontweight)
        
        ax.grid(show_grid, linestyle=self.grid_style, alpha=_ga, color=[0, 0.5, 0.5], zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=_tfs)
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_fontweight(tick_fontweight)
        
        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)
        
        # Make axes equal for better comparison
        ax.set_aspect('equal', adjustable='box')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=dpi, bbox_inches='tight', transparent=transparent_bg)
            print(f'\u2713 Saved \u2192 {output_path}')
        
        if show:
            plt.show()
        
        return fig, ax, fit_params


# ══════════════════════════════════════════════════════════════════════
# EXAMPLE USAGE (matches your MATLAB script data)
# ══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    
    print("="*70)
    print("FEP LogP Correlation Plots - Example Usage")
    print("="*70)
    
    # Initialize plotter
    plotter = LogP_CorrelationPlotter(
        font_family='Times New Roman',
        font_size=18,
        colormap='jet'
    )
    
    # ─────────────────────────────────────────────────────────────────
    # PLOT 1: Adsorption Free Energy vs LogP
    # ─────────────────────────────────────────────────────────────────
    
    # Data from MATLAB script (Plot 1)
    logP_corrected = np.array([2.00, 4.26, 0.27, 0.84, 4.08, 2.90, 6.14, 5.07, 
                               1.39, 3.99, -0.28, 10.19, 4.81, 2.12, 5.01, 0.65])
    
    adsorption_energy = np.array([16.65, 2.93, 25.97, 11.90, 19.46, 27.86, 20.04, 
                                  16.65, 16.82, 21.36, 11.27, 17.44, 29.83, 17.08, 
                                  14.98, 18.07])
    
    adsorption_errors = np.array([0.77, 1.44, 1.04, 1.20, 1.17, 1.19, 0.28, 2.07, 
                                  0.17, 3.11, 0.24, 2.29, 0.91, 1.32, 2.00, 0.67])
    
    molecular_weights = np.array([265.34, 534.43, 194.19, 236.27, 331.35, 346.47, 
                                  337.46, 384.26, 306.28, 352.77, 151.17, 516.86, 
                                  314.47, 389.41, 291.44, 290.32])
    
    solvation_octanol = np.array([77.88, 86.51, 87.38, 79.91, 431.81, 105.49, 64.19, 
                                  85.11, 78.30, 75.64, 76.02, 44.05, 72.44, 123.57, 
                                  47.55, 93.88])
    
    print("\n1. Creating Adsorption vs LogP plot...")
    fig1, ax1 = plotter.plot_adsorption_vs_logP(
        logP_values=logP_corrected,
        adsorption_energies=adsorption_energy,
        solvation_energies=solvation_octanol,
        molecular_weights=molecular_weights,
        errors=adsorption_errors,
        xlabel='Corrected LogP',
        ylabel='Adsorption Free Energy (kJ/mol)',
        cbar_label='Solvation Free Energy (kJ/mol)',
        output_path=None,  # Set to save: '/path/to/output.png'
        show=False
    )
    
    # ─────────────────────────────────────────────────────────────────
    # PLOT 2: Computed vs Experimental LogP (ZINC validation)
    # ─────────────────────────────────────────────────────────────────
    
    # Data from MATLAB script (Plot 2)
    zinc_logP = np.array([2.67, 4.95, -1.03, 3.39, 1.58, 2.67, 4.22, 3.96, 
                          0.74, 2.81, 2.00, 9.91, 4.72, 2.21, 4.88, 1.26])
    
    computed_logP = np.array([2.00, 4.26, 0.27, 0.84, 4.08, 2.90, 6.14, 5.07, 
                              1.39, 3.99, -0.28, 10.19, 4.81, 2.12, 5.01, 0.65])
    
    computed_errors = np.array([0.10, 0.04, 0.01, 0.33, 0.36, 0.18, 0.15, 0.30, 
                                0.02, 0.01, 0.26, 0.04, 0.18, 0.41, 0.008, 0.23])
    
    solvation_water = np.array([84.81, 1.27, 1.61, 83.16, 1.07, 85.74, 1.40, 1.01, 
                                83.98, 1.09, 1.55, 95.69, 1.29, 97.84, 2.03, 96.76])
    
    print("\n2. Creating Computed vs Experimental LogP plot...")
    fig2, ax2, fit_params = plotter.plot_computed_vs_experimental_logP(
        experimental_logP=zinc_logP,
        computed_logP=computed_logP,
        solvation_energies=solvation_water,
        molecular_weights=molecular_weights,
        errors=computed_errors,
        xlabel='ZINC LogP (Experimental)',
        ylabel='Computed LogP (FEP)',
        cbar_label='Solvation Free Energy (kJ/mol)',
        show_unity_line=True,
        show_fit=True,
        fit_equation_loc='upper left',
        output_path=None,  # Set to save: '/path/to/output.png'
        show=False
    )
    
    print(f"\n   Linear fit: y = {fit_params['slope']:.3f}x + {fit_params['intercept']:.3f}")
    print(f"   R² = {fit_params['r_value']**2:.3f}")
    print(f"   p-value = {fit_params['p_value']:.2e}")
    
    print("\n" + "="*70)
    print("✓ Plots created successfully!")
    print("="*70)
    
    plt.show()
