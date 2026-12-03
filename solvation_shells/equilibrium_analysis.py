# Adapted from solvation_shells by Nate Schwindt,
# https://github.com/schwinns/solvation_shells (commit 5df5452), file solvation_shells/equilibrium_analysis.py.
# Changes by Rogers E. Swai.
# See CREDITS.md in the repository root.

# EquilibriumAnalysis class to perform analysis on unbiased MD

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import MDAnalysis as mda
from MDAnalysis.analysis import distances
from MDAnalysis.analysis.base import Results

import multiprocessing
from multiprocessing import Pool
from functools import partial

from scipy.spatial import ConvexHull
from scipy.signal import find_peaks
from sklearn.decomposition import PCA

from solvation_analysis.solute import Solute

from utils.linear_algebra import *
from utils.file_rw import vdW_radii
from utils.ParallelMDAnalysis import ParallelInterRDF as InterRDF

class EquilibriumAnalysis:

    def __init__(self, top, traj, water='type OW', cation='resname NA', anion='resname CL'):
        '''
        Initialize the equilibrium analysis object with a topology and a trajectory from
        a production simulation with standard MD
        
        Parameters
        ----------
        top : str
            Name of the topology file (e.g. tpr, gro, pdb)
        traj : str or list of str
            Name(s) of the trajectory file(s) (e.g. xtc)
        water : str
            MDAnalysis selection language for the water oxygen, default='type OW'
        cation : str
            MDAnalysis selection language for the cation, default='resname NA'
        anion : str
            MDAnalysis selection language for the anion, default='resname CL'
            
        '''

        self.universe = mda.Universe(top, traj)
        self.n_frames = len(self.universe.trajectory)
        self.waters = self.universe.select_atoms(water)
        self.cations = self.universe.select_atoms(cation)
        self.anions = self.universe.select_atoms(anion)

        if len(self.waters) == 0:
            raise ValueError(f'No waters found with selection {water}')
        if len(self.cations) == 0:
            raise ValueError(f'No cations found with selection {cation}')
        if len(self.anions) == 0:
            raise ValueError(f'No anions found with selection {anion}')

        self.vdW_radii = vdW_radii().get_dict()

        
    def __repr__(self):
        return f'EquilibriumAnalysis object with {len(self.waters)} waters, {len(self.cations)} cations, and {len(self.anions)} anions over {self.n_frames} frames'
    

    def _find_peaks_wrapper(self, bins, data, **kwargs):
        '''Wrapper for scipy.signal.find_peaks to use with SolvationAnalysis to find cutoff'''
        
        peaks, _  = find_peaks(-data, **kwargs)
        radii = bins[peaks[0]]
        return radii
    

    def initialize_Solutes(self, step=1, **kwargs):
        '''
        Initialize the Solute objects from SolvationAnalysis for the ions. Saves the solutes
        in attributes `solute_ci` (cation) and `solute_ai` (anion). 
        
        Parameters
        ----------
        step : int
            Trajectory step for which to run the Solute
        
        '''
        
        self.solute_ci = Solute.from_atoms(self.cations, {'water' : self.waters, 'coion' : self.anions}, 
                                           solute_name='Cation', rdf_kernel=self._find_peaks_wrapper, 
                                           kernel_kwargs={'distance':5}, **kwargs)
        self.solute_ai = Solute.from_atoms(self.anions, {'water' : self.waters, 'coion' : self.cations}, 
                                  solute_name='Anion', rdf_kernel=self._find_peaks_wrapper, 
                                  kernel_kwargs={'distance':5}, **kwargs)

        self.solute_ci.run(step=step)
        self.solute_ai.run(step=step)

        print(f"\nHydration shell cutoff for cation-water = {self.solute_ci.radii['water']:.6f}")
        print(f"Hydration shell cutoff for anion-water = {self.solute_ai.radii['water']:.6f}")

    def generate_rdfs(self, bin_width=0.05, range=(0,20), step=1, filename=None, njobs=1, water_step=None):
        '''
        Calculate radial distributions for the solution. This method calculates the RDFs for cation-water,
        anion-water, water-water, and cation-anion using MDAnalysis InterRDF. It saves the data in a 
        dictionary attribute `rdfs` with keys 'ci-w', 'ai-w', 'w-w', and 'ci-ai'.

        Parameters
        ----------
        bin_width : float
            Width of the bins for the RDFs, default=0.05 Angstroms
        range : array-like
            Range over which to calculate the RDF, default=(0,20)
        step : int
            Trajectory step for which to calculate the RDF, default=1
        water_step : int
            Specific trajectory step for water-water RDF calculation, default=None uses step value
        filename : str
            Filename to save RDF data, default=None means do not save to file
        njobs : int
            Number of CPUs to run on, default=1

        Returns
        -------
        rdfs : dict
            Dictionary with all the results from InterRDF
        
        '''

        nbins = int((range[1] - range[0]) / bin_width)
        self.rdfs = {}
        
        # Set water_step to 1 if not specified
        if water_step is None:
            water_step = 100

        print('\nCalculating cation-water RDF...')
        ci_w = InterRDF(self.cations, self.waters, nbins=nbins, range=range, norm='rdf', verbose=True)
        ci_w.run(step=step, njobs=njobs)
        self.rdfs['ci-w'] = ci_w.results

        print('\nCalculating anion-water RDF...')
        ai_w = InterRDF(self.anions, self.waters, nbins=nbins, range=range, norm='rdf', verbose=True)
        ai_w.run(step=step, njobs=njobs)
        self.rdfs['ai-w'] = ai_w.results

        print(f'\nCalculating water-water RDF (step={water_step})...')
        w_w = InterRDF(self.waters, self.waters, nbins=nbins, range=range, norm='rdf', verbose=True)
        w_w.run(step=water_step, njobs=njobs)
        self.rdfs['w-w'] = w_w.results

        print('\nCalculating cation-anion RDF...')
        ci_ai = InterRDF(self.cations, self.anions, nbins=nbins, range=range, norm='rdf', verbose=True)
        ci_ai.run(step=step, njobs=njobs)
        self.rdfs['ci-ai'] = ci_ai.results

        if filename is not None:
            data = np.vstack([ci_w.results.bins, ci_w.results.rdf, ai_w.results.rdf, w_w.results.rdf, ci_ai.results.rdf]).T
            np.savetxt(filename, data, header='r (Angstroms), cation-water g(r), anion-water g(r), water-water g(r), cation-anion g(r)')

        return self.rdfs


    def get_coordination_numbers(self, step=1):
        '''
        Calculate the water coordination number as a function of time for both cations and anions.
        
        Parameters
        ----------
        step : int
            Trajectory step for which to calculate coordination numbers
        
        Returns
        -------
        avg_CN : np.array
            Average coordination number over the trajectory for [cations, anions]
        
        '''
    
        try:
            self.solute_ci
        except NameError:
            print('Solutes not initialized. Try `initialize_Solutes()` first')

        # initialize coordination number as a function of time
        self.coordination_numbers = np.zeros((2,len(self.universe.trajectory[::step])))

        for i,ts in enumerate(self.universe.trajectory[::step]):
            # first for cations
            d = distances.distance_array(self.cations, self.waters, box=ts.dimensions)
            n_coordinating = (d <= self.solute_ci.radii['water']).sum()
            self.coordination_numbers[0,i] = n_coordinating / len(self.cations)

            # then for anions
            d = distances.distance_array(self.anions, self.waters, box=ts.dimensions)
            n_coordinating = (d <= self.solute_ai.radii['water']).sum()
            self.coordination_numbers[1,i] = n_coordinating / len(self.anions)

        return self.coordination_numbers.mean(axis=1)

    # def determine_ion_pairing_cutoffs(self, find_peaks_kwargs={'distance' : 5, 'height' : -1.1}, plot=True):
    #     '''
    #     Calculate the cation-anion radial distributions using SolvationAnalysis and identify the cutoffs for
    #     ion pairing events. Should plot to ensure the cutoff regimes visually look correct, since these are 
    #     sensitive to the peak detection algorithm. 

    #     Parameters
    #     ----------
    #     find_peak_kwargs : dict
    #         Keyword arguments for `scipy.find_peaks` used to find the first 3 minima in the cation-anion RDF,
    #         default={'distance' : 5, 'height' : -1.1} worked well for NaCl at 0.6 M with OPC3 water
    #     plot : bool
    #         Whether to plot the RDF with the regions shaded, default=True

    #     '''

    #     try:
    #         self.solute_ci
    #     except NameError:
    #         print('Solutes not initialized. Try `initialize_Solutes()` first')

    #     r = self.solute_ci.rdf_data['Cation']['coion'][0]
    #     rdf = self.solute_ci.rdf_data['Cation']['coion'][1]
    #     mins, min_props = find_peaks(-rdf, **find_peaks_kwargs)

    #     self.ion_pairs = Results()
    #     self.ion_pairs['CIP'] = (0,r[mins[0]])
    #     self.ion_pairs['SIP'] = (r[mins[0]],r[mins[1]])
    #     self.ion_pairs['DSIP'] = (r[mins[1]],r[mins[2]])
    #     self.ion_pairs['FI'] = (r[mins[2]],np.inf)

    #     if plot:
    #         fig, ax = plt.subplots(1,1)
    #         ax.plot(r, rdf, color='k')

    #         # Calculate dynamic y-limits based on data
    #         y_min = 0
    #         y_max = np.max(rdf) * 1.1  # Add 10% padding above max value
            
    #         # Adjust text position based on actual y-range
    #         text_y_pos = y_max * 0.8  # Position text at 80% of max height

    #         le = 2
    #         for i,m in enumerate(mins[:3]):
    #             ax.fill_betweenx(np.linspace(y_min, y_max), le, r[m], alpha=0.25)
    #             ax.text((le+r[m]) / 2, text_y_pos, list(self.ion_pairs.keys())[i], ha='center')
    #             le = r[m]

    #         ax.fill_betweenx(np.linspace(y_min, y_max), le, 10, alpha=0.25)
    #         ax.text((le+10) / 2, text_y_pos, list(self.ion_pairs.keys())[-1])
            
    #         # ax.set_xlabel('r ($\mathrm{\AA}$)')
    #         ax.set_xlabel(r'r ($\mathrm{\AA}$)')
    #         ax.set_ylabel('g(r)')
    #         ax.set_xlim(2,10)
    #         ax.set_ylim(y_min, y_max)  # Use dynamic y-limits
    #         fig.savefig('ion_pairing_cutoffs.png')
    #         plt.show()

    #     return self.ion_pairs

    def determine_ion_pairing_cutoffs(self, find_peaks_kwargs={'distance': 5, 'height': -1.1, 'prominence': 0.1}, plot=True, use_extended_rdf=False, plot_range=None):
        '''
        Calculate the cation-anion radial distributions using SolvationAnalysis and identify the cutoffs for
        ion pairing events. Should plot to ensure the cutoff regimes visually look correct, since these are 
        sensitive to the peak detection algorithm. 

        Parameters
        ----------
        find_peak_kwargs : dict
            Keyword arguments for `scipy.find_peaks` used to find the first 3 minima in the cation-anion RDF,
            default={'distance' : 5, 'height' : -1.1} worked well for NaCl at 0.6 M with OPC3 water
        plot : bool
            Whether to plot the RDF with the regions shaded, default=True
        use_extended_rdf : bool
            Whether to use extended RDF data from generate_rdfs() instead of SolvationAnalysis data, default=False
        plot_range : float
            Maximum r value for plotting. If None, uses 10 for standard RDF or max range for extended RDF

        '''

        if use_extended_rdf:
            try:
                # Use the extended RDF data from generate_rdfs
                r = self.rdfs['ci-ai'].bins
                rdf = self.rdfs['ci-ai'].rdf
                print(f"Using extended RDF data: {r.min():.2f} - {r.max():.2f} Å")
                if plot_range is None:
                    plot_range = min(20, r.max())  # Default to 20 Å or max range if smaller
            except (AttributeError, KeyError):
                print('Extended RDFs not generated. Run `generate_rdfs()` first or set use_extended_rdf=False')
                return None
        else:
            try:
                # Use the standard SolvationAnalysis data
                r = self.solute_ci.rdf_data['Cation']['coion'][0]
                rdf = self.solute_ci.rdf_data['Cation']['coion'][1]
                print(f"Using SolvationAnalysis RDF data: {r.min():.2f} - {r.max():.2f} Å")
                if plot_range is None:
                    plot_range = 10  # Default for standard range
            except AttributeError:
                print('Solutes not initialized. Try `initialize_Solutes()` first')
                return None

        mins, min_props = find_peaks(-rdf, **find_peaks_kwargs)

        # DEBUG: Print information about found peaks
        print(f"Found {len(mins)} minima at positions: {r[mins]}")
        print(f"RDF values at minima: {rdf[mins]}")

        self.ion_pairs = Results()
        
        # Handle cases with different numbers of minima
        if len(mins) >= 3:
            # Standard case with 3+ minima
            self.ion_pairs['CIP'] = (0, r[mins[0]])
            self.ion_pairs['SIP'] = (r[mins[0]], r[mins[1]])
            self.ion_pairs['DSIP'] = (r[mins[1]], r[mins[2]])
            self.ion_pairs['FI'] = (r[mins[2]], np.inf)
            plot_mins = mins[:3]  # Use first 3 minima for plotting
        elif len(mins) == 2:
            # Only 2 minima found - merge DSIP into SIP
            print("Warning: Only 2 minima found. Combining SIP and DSIP regions.")
            self.ion_pairs['CIP'] = (0, r[mins[0]])
            self.ion_pairs['SIP'] = (r[mins[0]], r[mins[1]])
            self.ion_pairs['FI'] = (r[mins[1]], np.inf)
            plot_mins = mins  # Use both minima for plotting
        elif len(mins) == 1:
            # Only 1 minimum found - simple CIP/FI division
            print("Warning: Only 1 minimum found. Using simple CIP/FI division.")
            self.ion_pairs['CIP'] = (0, r[mins[0]])
            self.ion_pairs['FI'] = (r[mins[0]], np.inf)
            plot_mins = mins  # Use the single minimum for plotting
        else:
            # No minima found - use default cutoffs
            print("Warning: No minima found. Using default cutoffs.")
            self.ion_pairs['CIP'] = (0, 4.0)
            self.ion_pairs['SIP'] = (4.0, 7.0)
            self.ion_pairs['FI'] = (7.0, np.inf)
            plot_mins = []  # No minima to plot

        if plot:
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))
            ax.plot(r, rdf, color='k', linewidth=2, label='g(r)')

            # Calculate dynamic y-limits based on data
            y_min = 0
            y_max = np.max(rdf) * 1.1
            text_y_pos = y_max * 0.95

            # Plot regions based on what was actually found
            colors = ['red', 'green', 'blue', 'orange']
            le = 2
            for i, (key, (start, end)) in enumerate(self.ion_pairs.items()):
                end_plot = min(end, plot_range) if not np.isinf(end) else plot_range
                ax.fill_betweenx(np.linspace(y_min, y_max), max(le, start), end_plot, 
                            alpha=0.25, color=colors[i % len(colors)], label=key)
                ax.text((max(le, start) + end_plot) / 2, text_y_pos, key, ha='center', 
                    fontweight='bold', fontsize=11)
                le = end_plot

            # Mark the found minima with red triangles
            if len(plot_mins) > 0:
                ax.scatter(r[plot_mins], rdf[plot_mins], color='red', s=100, zorder=5, 
                        marker='v', edgecolor='black', linewidth=2, label='Detected minima')
            
            ax.set_xlabel(r'r ($\mathrm{\AA}$)', fontsize=12)
            ax.set_ylabel('g(r)', fontsize=12)
            ax.set_xlim(2, plot_range)
            ax.set_ylim(y_min, y_max)
            # ax.legend(loc='upper right')
            # ax.grid(True, alpha=0.3)
            
            # Add title indicating which RDF data is used
            # rdf_type = "Extended Range" if use_extended_rdf else "Standard Range"
            # ax.set_title(f'Cation-Anion RDF with Ion Pairing Regions ({rdf_type})', 
            #             fontsize=14, fontweight='bold')
            
            filename = f'ion_pairing_cutoffs_{"extended" if use_extended_rdf else "standard"}.png'
            fig.savefig(filename, dpi=300, bbox_inches='tight')
            plt.show()

        return self.ion_pairs

    def determine_ion_solvation_shells(self, find_peaks_kwargs={'distance': 5, 'height': -1.1, 'prominence': 0.1}, plot=True, plot_range=12, use_extended_rdf=False):
        '''
        Calculate the cation-water and anion-water radial distributions using SolvationAnalysis and identify the cutoffs for
        solvation shell regions dynamically based on minima found. Shell numbers are assigned based on the number of minima detected.
        Uses the same peak finding method as determine_ion_pairing_cutoffs. If no minima are found, uses hydration shell cutoffs
        from initialize_Solutes.

        Parameters
        ----------
        find_peak_kwargs : dict
            Keyword arguments for `scipy.find_peaks` used to find minima in the ion-water RDFs,
            default={'distance': 5, 'height': -1.1} - same as ion pairing method
        plot : bool
            Whether to plot the RDFs with the regions shaded, default=True
        plot_range : float
            Maximum r value for plotting, default=12
        use_extended_rdf : bool
            Whether to use extended RDF data from generate_rdfs() instead of SolvationAnalysis data, default=False

        '''

        if use_extended_rdf:
            try:
                # Use the extended RDF data from generate_rdfs
                r_cat = self.rdfs['ci-w'].bins
                rdf_cat = self.rdfs['ci-w'].rdf
                r_an = self.rdfs['ai-w'].bins
                rdf_an = self.rdfs['ai-w'].rdf
                print(f"Using extended RDF data: {r_cat.min():.2f} - {r_cat.max():.2f} Å")
                if plot_range < r_cat.max():
                    print(f"Note: Plot range ({plot_range} Å) is less than data range ({r_cat.max():.2f} Å)")
            except (AttributeError, KeyError):
                print('Extended RDFs not generated. Run `generate_rdfs()` first or set use_extended_rdf=False')
                return None, None
        else:
            try:
                # Use the standard SolvationAnalysis data
                self.solute_ci
                r_cat = self.solute_ci.rdf_data['Cation']['water'][0]
                rdf_cat = self.solute_ci.rdf_data['Cation']['water'][1]
                r_an = self.solute_ai.rdf_data['Anion']['water'][0]
                rdf_an = self.solute_ai.rdf_data['Anion']['water'][1]
                print(f"Using SolvationAnalysis RDF data: {r_cat.min():.2f} - {r_cat.max():.2f} Å")
            except (NameError, AttributeError):
                print('Solutes not initialized. Try `initialize_Solutes()` first')
                return None, None

        # Find peaks in both RDFs
        mins_cat, min_props_cat = find_peaks(-rdf_cat, **find_peaks_kwargs)
        mins_an, min_props_an = find_peaks(-rdf_an, **find_peaks_kwargs)

        # DEBUG: Print information about found peaks
        print(f"Cation-water: Found {len(mins_cat)} minima at positions: {r_cat[mins_cat]}")
        print(f"Cation-water RDF values at minima: {rdf_cat[mins_cat]}")
        print(f"Anion-water: Found {len(mins_an)} minima at positions: {r_an[mins_an]}")
        print(f"Anion-water RDF values at minima: {rdf_an[mins_an]}")
        
        # Handle cation solvation shells dynamically
        self.cation_solvation_shells = Results()
        
        if len(mins_cat) == 0:
            # No minima found - use hydration shell cutoff from SolvationAnalysis if available
            if not use_extended_rdf:
                cation_cutoff = self.solute_ci.radii['water']
            else:
                cation_cutoff = 3.15  # Default fallback for extended RDF
            print(f"Warning: No minima found for cation-water. Using cutoff at {cation_cutoff:.3f} Å.")
            setattr(self.cation_solvation_shells, 'shell_1', (0, cation_cutoff))
            setattr(self.cation_solvation_shells, 'bulk', (cation_cutoff, np.inf))
            cation_shell_names = ['Shell 1', 'Bulk']
            cation_shell_attrs = ['shell_1', 'bulk']
        else:
            # Create shells based on number of minima found
            cation_shell_names = []
            cation_shell_attrs = []
            
            # First shell always starts at 0
            setattr(self.cation_solvation_shells, 'shell_1', (0, r_cat[mins_cat[0]]))
            cation_shell_names.append('Shell 1')
            cation_shell_attrs.append('shell_1')
            
            # Create intermediate shells between consecutive minima
            for i in range(1, len(mins_cat)):
                shell_attr = f'shell_{i+1}'
                setattr(self.cation_solvation_shells, shell_attr, (r_cat[mins_cat[i-1]], r_cat[mins_cat[i]]))
                cation_shell_names.append(f'Shell {i+1}')
                cation_shell_attrs.append(shell_attr)
            
            # Bulk region starts after the last minimum
            setattr(self.cation_solvation_shells, 'bulk', (r_cat[mins_cat[-1]], np.inf))
            cation_shell_names.append('Bulk')
            cation_shell_attrs.append('bulk')

        # Handle anion solvation shells dynamically
        self.anion_solvation_shells = Results()
        
        if len(mins_an) == 0:
            # No minima found - use hydration shell cutoff from SolvationAnalysis if available
            if not use_extended_rdf:
                anion_cutoff = self.solute_ai.radii['water']
            else:
                anion_cutoff = 3.75  # Default fallback for extended RDF
            print(f"Warning: No minima found for anion-water. Using cutoff at {anion_cutoff:.3f} Å.")
            setattr(self.anion_solvation_shells, 'shell_1', (0, anion_cutoff))
            setattr(self.anion_solvation_shells, 'bulk', (anion_cutoff, np.inf))
            anion_shell_names = ['Shell 1', 'Bulk']
            anion_shell_attrs = ['shell_1', 'bulk']
        else:
            # Create shells based on number of minima found
            anion_shell_names = []
            anion_shell_attrs = []
            
            # First shell always starts at 0
            setattr(self.anion_solvation_shells, 'shell_1', (0, r_an[mins_an[0]]))
            anion_shell_names.append('Shell 1')
            anion_shell_attrs.append('shell_1')
            
            # Create intermediate shells between consecutive minima
            for i in range(1, len(mins_an)):
                shell_attr = f'shell_{i+1}'
                setattr(self.anion_solvation_shells, shell_attr, (r_an[mins_an[i-1]], r_an[mins_an[i]]))
                anion_shell_names.append(f'Shell {i+1}')
                anion_shell_attrs.append(shell_attr)
            
            # Bulk region starts after the last minimum
            setattr(self.anion_solvation_shells, 'bulk', (r_an[mins_an[-1]], np.inf))
            anion_shell_names.append('Bulk')
            anion_shell_attrs.append('bulk')

        # Print summary of shells found
        print(f"\nCation solvation structure: {len(mins_cat)} minima → {len(cation_shell_names)} regions")
        for name, attr in zip(cation_shell_names, cation_shell_attrs):
            start, end = getattr(self.cation_solvation_shells, attr)
            end_str = f"{end:.2f}" if not np.isinf(end) else "∞"
            print(f"  {name}: {start:.2f} - {end_str} Å")
        
        print(f"\nAnion solvation structure: {len(mins_an)} minima → {len(anion_shell_names)} regions")
        for name, attr in zip(anion_shell_names, anion_shell_attrs):
            start, end = getattr(self.anion_solvation_shells, attr)
            end_str = f"{end:.2f}" if not np.isinf(end) else "∞"
            print(f"  {name}: {start:.2f} - {end_str} Å")

        if plot:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Define sea blue color gradient (darker to lighter)
            def get_sea_blue_colors(n_shells):
                """Generate sea blue colors from dark to light"""
                if n_shells == 1:
                    return ['#2E8B57']
                elif n_shells == 2:
                    return ['#2E8B57', '#87CEEB']
                elif n_shells == 3:
                    return ['#2E8B57', '#4682B4', '#87CEEB']
                elif n_shells == 4:
                    return ['#2E8B57', '#4682B4', '#5F9EA0', '#87CEEB']
                else:
                    colors = ['#2E8B57', '#4682B4', '#5F9EA0', '#87CEEB', '#B0E0E6']
                    n_colors = min(n_shells, len(colors))
                    return colors[:n_colors] + ['#B0E0E6'] * max(0, n_shells - n_colors)
            
            # Plot cation-water RDF
            ax1.plot(r_cat, rdf_cat, color='k', linewidth=2)
            ax1.set_title('Cation-Water RDF', fontsize=12, fontweight='bold')
            
            # Calculate dynamic y-limits based on data
            y_min = 0
            y_max = np.max(rdf_cat) * 1.1
            text_y_pos = y_max * 0.95
            
            # Generate sea blue colors for cation shells
            colors = get_sea_blue_colors(len(cation_shell_names))
            
            # Plot regions for cations
            le = 0
            for i, (attr, name) in enumerate(zip(cation_shell_attrs, cation_shell_names)):
                start, end = getattr(self.cation_solvation_shells, attr)
                end_plot = min(end, plot_range) if not np.isinf(end) else plot_range
                ax1.fill_betweenx(np.linspace(y_min, y_max), max(le, start), end_plot, 
                                alpha=0.4, color=colors[i])
                ax1.text((max(le, start) + end_plot) / 2, text_y_pos, name, 
                        ha='center', va='center', fontsize=9, fontweight='bold')
                le = end_plot
            
            # Mark the found minima for cations
            if len(mins_cat) > 0:
                ax1.scatter(r_cat[mins_cat], rdf_cat[mins_cat], color='red', s=80, zorder=5, 
                        marker='v', edgecolor='black', linewidth=1)
            
            ax1.set_xlabel(r'r ($\mathrm{\AA}$)', fontsize=11)
            ax1.set_ylabel('g(r)', fontsize=11)
            ax1.set_xlim(0, plot_range)
            ax1.set_ylim(y_min, y_max)
            
            # Plot anion-water RDF
            ax2.plot(r_an, rdf_an, color='k', linewidth=2)
            ax2.set_title('Anion-Water RDF', fontsize=12, fontweight='bold')
            
            # Calculate dynamic y-limits based on data
            y_min_an = 0
            y_max_an = np.max(rdf_an) * 1.1
            text_y_pos_an = y_max_an * 0.95
            
            # Generate sea blue colors for anion shells
            colors_an = get_sea_blue_colors(len(anion_shell_names))
            
            # Plot regions for anions
            le = 0
            for i, (attr, name) in enumerate(zip(anion_shell_attrs, anion_shell_names)):
                start, end = getattr(self.anion_solvation_shells, attr)
                end_plot = min(end, plot_range) if not np.isinf(end) else plot_range
                ax2.fill_betweenx(np.linspace(y_min_an, y_max_an), max(le, start), end_plot, 
                                alpha=0.4, color=colors_an[i])
                ax2.text((max(le, start) + end_plot) / 2, text_y_pos_an, name, 
                        ha='center', va='center', fontsize=9, fontweight='bold')
                le = end_plot
            
            # Mark the found minima for anions
            if len(mins_an) > 0:
                ax2.scatter(r_an[mins_an], rdf_an[mins_an], color='red', s=80, zorder=5,
                        marker='v', edgecolor='black', linewidth=1)
            
            ax2.set_xlabel(r'r ($\mathrm{\AA}$)', fontsize=11)
            ax2.set_ylabel('g(r)', fontsize=11)
            ax2.set_xlim(0, plot_range)
            ax2.set_ylim(y_min_an, y_max_an)
            
            plt.tight_layout()
            
            # Add suffix to filename to indicate data source
            rdf_type = "extended" if use_extended_rdf else "standard"
            fig.savefig(f'ion_solvation_shells_{rdf_type}.png', dpi=300, bbox_inches='tight')
            plt.show()

        return self.cation_solvation_shells, self.anion_solvation_shells 
 
    def remove_ion_shell(self, ion_type='cation', shell_to_remove='shell_2', merge_option='expand_previous'):
        '''
        Remove a specific solvation shell from the determined shells and update the results.
        This allows manual curation of shells if automated peak detection finds spurious minima.
        
        Parameters
        ----------
        ion_type : str
            Type of ion to modify, options are 'cation' or 'anion', default='cation'
        shell_to_remove : str
            Shell attribute to remove (e.g., 'shell_2', 'shell_3'), default='shell_2'
        merge_option : str
            How to handle the removal:
            - 'expand_previous': Expand the previous shell to include the removed shell's range
            - 'expand_next': Expand the next shell to include the removed shell's range
            default='expand_previous'
        
        Returns
        -------
        success : bool
            Whether the shell was successfully removed
        '''
        
        try:
            if ion_type == 'cation':
                shells = self.cation_solvation_shells
            elif ion_type == 'anion':
                shells = self.anion_solvation_shells
            else:
                print("Error: ion_type must be 'cation' or 'anion'")
                return False
        except AttributeError:
            print(f"Error: {ion_type} solvation shells not found. Run determine_ion_solvation_shells() first")
            return False
        
        # Get all shell attributes
        available_shells = list(shells.data.keys())
        
        # Check if the shell exists
        if shell_to_remove not in available_shells:
            print(f"Error: Shell '{shell_to_remove}' not found in {ion_type} shells")
            print(f"Available shells: {available_shells}")
            return False
        
        # Get shell numbers only (exclude bulk)
        shell_attrs = [attr for attr in available_shells if attr.startswith('shell_')]
        shell_attrs.sort()
        
        # Find the shell index
        shell_idx = shell_attrs.index(shell_to_remove)
        shell_start, shell_end = shells.data[shell_to_remove]
        
        print(f"Removing {ion_type} {shell_to_remove}: {shell_start:.2f} - {shell_end:.2f} Å")
        print(f"Using merge option: {merge_option}")
        
        # Handle edge cases
        is_first_shell = (shell_to_remove == 'shell_1')
        is_last_shell = (shell_idx == len(shell_attrs) - 1)
        
        if is_first_shell and merge_option == 'expand_previous':
            print("Warning: Cannot expand previous shell for shell_1 (no previous shell exists)")
            print("Switching to 'expand_next' option")
            merge_option = 'expand_next'
        
        # Don't switch for last shell anymore - we'll handle bulk expansion
        if is_last_shell and merge_option == 'expand_next':
            print(f"Note: {shell_to_remove} is the last shell. Will expand bulk region.")
        
        # Create new shell structure
        new_shells_data = {}
        
        if merge_option == 'expand_previous':
            print("DEBUG: Using expand_previous logic")
            # Copy all shells except the one to remove
            for attr in shell_attrs:
                if attr != shell_to_remove:
                    if shell_attrs.index(attr) == shell_idx - 1:  # Previous shell
                        # Expand previous shell to include removed shell's end
                        prev_start, prev_end = shells.data[attr]
                        new_bounds = (prev_start, shell_end)
                        new_shells_data[attr] = new_bounds
                        print(f"  Expanded {attr}: {prev_start:.2f} - {shell_end:.2f} Å")
                    else:
                        # Keep other shells unchanged
                        new_shells_data[attr] = shells.data[attr]
            
            # Keep bulk unchanged for expand_previous
            if 'bulk' in shells.data:
                new_shells_data['bulk'] = shells.data['bulk']
        
        elif merge_option == 'expand_next':
            print("DEBUG: Using expand_next logic")
            
            if is_last_shell:
                # Special case: removing last shell, expand bulk
                for attr in shell_attrs:
                    if attr != shell_to_remove:
                        # Keep all other shells unchanged
                        new_shells_data[attr] = shells.data[attr]
                
                # Expand bulk to start where removed shell started
                if 'bulk' in shells.data:
                    bulk_start, bulk_end = shells.data['bulk']
                    new_shells_data['bulk'] = (shell_start, bulk_end)
                    print(f"  Expanded bulk: {shell_start:.2f} - ∞ Å")
            else:
                # Normal case: expand the next shell
                for attr in shell_attrs:
                    if attr != shell_to_remove:
                        if shell_attrs.index(attr) == shell_idx + 1:  # Next shell
                            # Expand next shell to include removed shell's start
                            next_start, next_end = shells.data[attr]
                            new_bounds = (shell_start, next_end)
                            new_shells_data[attr] = new_bounds
                            print(f"  Expanded {attr}: {shell_start:.2f} - {next_end:.2f} Å")
                        else:
                            # Keep other shells unchanged
                            new_shells_data[attr] = shells.data[attr]
                
                # Keep bulk unchanged for normal expand_next
                if 'bulk' in shells.data:
                    new_shells_data['bulk'] = shells.data['bulk']
        
        # Renumber shells sequentially
        final_shells = Results()
        final_shells.data = {}
        
        # Get remaining shell attributes (excluding bulk)
        remaining_shell_attrs = [attr for attr in new_shells_data.keys() if attr.startswith('shell_')]
        remaining_shell_attrs.sort()
        
        # Renumber sequentially
        for i, old_attr in enumerate(remaining_shell_attrs, 1):
            new_attr = f'shell_{i}'
            bounds = new_shells_data[old_attr]
            final_shells.data[new_attr] = bounds
            setattr(final_shells, new_attr, bounds)
        
        # Add bulk back
        if 'bulk' in new_shells_data:
            final_shells.data['bulk'] = new_shells_data['bulk']
            setattr(final_shells, 'bulk', new_shells_data['bulk'])
        
        # Update the class attribute
        if ion_type == 'cation':
            self.cation_solvation_shells = final_shells
        else:
            self.anion_solvation_shells = final_shells
        
        # Print updated shell structure
        final_shell_attrs = [attr for attr in final_shells.data.keys() if attr.startswith('shell_')]
        final_shell_attrs.sort()
        if 'bulk' in final_shells.data:
            final_shell_attrs.append('bulk')
        
        print(f"\nUpdated {ion_type} solvation structure:")
        for attr in final_shell_attrs:
            start, end = final_shells.data[attr]
            end_str = f"{end:.2f}" if not np.isinf(end) else "∞"
            name = attr.replace('_', ' ').title()
            print(f"  {name}: {start:.2f} - {end_str} Å")
        
        return True

    def replot_ion_solvation_shells(self, plot_range=12, use_extended_rdf=False):
        '''
        Replot the ion solvation shells after manual modification (e.g., after removing shells).
        Uses the current solvation shell definitions and marks the updated shell boundaries.
        
        Parameters
        ----------
        plot_range : float
            Maximum r value for plotting, default=12
        use_extended_rdf : bool
            Whether to use extended RDF data from generate_rdfs(), default=False
        '''
        
        try:
            self.cation_solvation_shells
            self.anion_solvation_shells
        except AttributeError:
            print('Solvation shells not found. Run determine_ion_solvation_shells() first')
            return
        
        # Get RDF data
        if use_extended_rdf:
            try:
                r_cat = self.rdfs['ci-w'].bins
                rdf_cat = self.rdfs['ci-w'].rdf
                r_an = self.rdfs['ai-w'].bins
                rdf_an = self.rdfs['ai-w'].rdf
                print(f"Using extended RDF data: {r_cat.min():.2f} - {r_cat.max():.2f} Å")
            except (AttributeError, KeyError):
                print('Extended RDFs not found. Run generate_rdfs() first or set use_extended_rdf=False')
                return
        else:
            try:
                r_cat = self.solute_ci.rdf_data['Cation']['water'][0]
                rdf_cat = self.solute_ci.rdf_data['Cation']['water'][1]
                r_an = self.solute_ai.rdf_data['Anion']['water'][0]
                rdf_an = self.solute_ai.rdf_data['Anion']['water'][1]
                print(f"Using SolvationAnalysis RDF data: {r_cat.min():.2f} - {r_cat.max():.2f} Å")
            except (NameError, AttributeError):
                print('Solutes not initialized. Try initialize_Solutes() first')
                return
        
        # Get shell attributes and extract boundary positions
        def get_shell_info_and_boundaries(shells, r_data, rdf_data):
            # Use data dictionary if available, otherwise fall back to dir()
            if hasattr(shells, 'data') and shells.data:
                shell_attrs = list(shells.data.keys())
                shell_attrs = [attr for attr in shell_attrs if attr.startswith('shell_')]
                shell_attrs.sort()
                if 'bulk' in shells.data:
                    shell_attrs.append('bulk')
            else:
                # Fallback to using dir() if data dict doesn't exist
                shell_attrs = [attr for attr in dir(shells) if attr.startswith('shell_')]
                shell_attrs.sort()
                if hasattr(shells, 'bulk'):
                    shell_attrs.append('bulk')
            
            shell_names = []
            boundary_positions = []
            boundary_rdf_values = []
            
            for attr in shell_attrs:
                if attr == 'bulk':
                    shell_names.append('Bulk')
                    # Don't add boundary for bulk (it goes to infinity)
                else:
                    shell_names.append(attr.replace('_', ' ').title())
                    
                    # Get shell bounds
                    if hasattr(shells, 'data') and attr in shells.data:
                        start, end = shells.data[attr]
                    else:
                        start, end = getattr(shells, attr)
                    
                    # Add the END boundary of each shell (except bulk)
                    if not np.isinf(end) and end <= plot_range:
                        # Find the closest r value to the boundary
                        boundary_idx = np.argmin(np.abs(r_data - end))
                        boundary_positions.append(r_data[boundary_idx])
                        boundary_rdf_values.append(rdf_data[boundary_idx])
            
            return shell_attrs, shell_names, boundary_positions, boundary_rdf_values
        
        cation_shell_attrs, cation_shell_names, cat_boundaries, cat_boundary_rdf = get_shell_info_and_boundaries(
            self.cation_solvation_shells, r_cat, rdf_cat)
        anion_shell_attrs, anion_shell_names, an_boundaries, an_boundary_rdf = get_shell_info_and_boundaries(
            self.anion_solvation_shells, r_an, rdf_an)
        
        # DEBUG: Print what shells and boundaries were found
        print(f"Found cation shells: {cation_shell_attrs}")
        print(f"Found anion shells: {anion_shell_attrs}")
        print(f"Cation shell boundaries at: {cat_boundaries}")
        print(f"Anion shell boundaries at: {an_boundaries}")
        
        # Plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Define sea blue color gradient
        def get_sea_blue_colors(n_shells):
            if n_shells == 1:
                return ['#2E8B57']
            elif n_shells == 2:
                return ['#2E8B57', '#87CEEB']
            elif n_shells == 3:
                return ['#2E8B57', '#4682B4', '#87CEEB']
            elif n_shells == 4:
                return ['#2E8B57', '#4682B4', '#5F9EA0', '#87CEEB']
            else:
                colors = ['#2E8B57', '#4682B4', '#5F9EA0', '#87CEEB', '#B0E0E6']
                n_colors = min(n_shells, len(colors))
                return colors[:n_colors] + ['#B0E0E6'] * max(0, n_shells - n_colors)
        
        # Plot cation-water RDF
        ax1.plot(r_cat, rdf_cat, color='k', linewidth=2)
        ax1.set_title('Cation-Water RDF (Modified)', fontsize=12, fontweight='bold')
        
        y_min = 0
        y_max = np.max(rdf_cat) * 1.1
        text_y_pos = y_max * 0.95
        
        colors = get_sea_blue_colors(len(cation_shell_names))
        
        le = 0
        for i, (attr, name) in enumerate(zip(cation_shell_attrs, cation_shell_names)):
            # Get bounds from data dictionary if available, otherwise from attribute
            if hasattr(self.cation_solvation_shells, 'data') and attr in self.cation_solvation_shells.data:
                start, end = self.cation_solvation_shells.data[attr]
            else:
                start, end = getattr(self.cation_solvation_shells, attr)
            
            end_plot = min(end, plot_range) if not np.isinf(end) else plot_range
            ax1.fill_betweenx(np.linspace(y_min, y_max), max(le, start), end_plot, 
                            alpha=0.4, color=colors[i])
            ax1.text((max(le, start) + end_plot) / 2, text_y_pos, name, 
                    ha='center', va='center', fontsize=9, fontweight='bold')
            le = end_plot
        
        # Mark the current shell boundaries for cations with red triangles
        if len(cat_boundaries) > 0:
            ax1.scatter(cat_boundaries, cat_boundary_rdf, color='red', s=80, zorder=5, 
                    marker='v', edgecolor='black', linewidth=1, 
                    label=f'{len(cat_boundaries)} shell boundaries')
            # ax1.legend(loc='upper right', fontsize=10)
        
        ax1.set_xlabel(r'r ($\mathrm{\AA}$)', fontsize=11)
        ax1.set_ylabel('g(r)', fontsize=11)
        ax1.set_xlim(0, plot_range)
        ax1.set_ylim(y_min, y_max)
        
        # Plot anion-water RDF
        ax2.plot(r_an, rdf_an, color='k', linewidth=2)
        ax2.set_title('Anion-Water RDF (Modified)', fontsize=12, fontweight='bold')
        
        y_min_an = 0
        y_max_an = np.max(rdf_an) * 1.1
        text_y_pos_an = y_max_an * 0.95
        
        colors_an = get_sea_blue_colors(len(anion_shell_names))
        
        le = 0
        for i, (attr, name) in enumerate(zip(anion_shell_attrs, anion_shell_names)):
            # Get bounds from data dictionary if available, otherwise from attribute
            if hasattr(self.anion_solvation_shells, 'data') and attr in self.anion_solvation_shells.data:
                start, end = self.anion_solvation_shells.data[attr]
            else:
                start, end = getattr(self.anion_solvation_shells, attr)
            
            end_plot = min(end, plot_range) if not np.isinf(end) else plot_range
            ax2.fill_betweenx(np.linspace(y_min_an, y_max_an), max(le, start), end_plot, 
                            alpha=0.4, color=colors_an[i])
            ax2.text((max(le, start) + end_plot) / 2, text_y_pos_an, name, 
                    ha='center', va='center', fontsize=9, fontweight='bold')
            le = end_plot
        
        # Mark the current shell boundaries for anions with red triangles
        if len(an_boundaries) > 0:
            ax2.scatter(an_boundaries, an_boundary_rdf, color='red', s=80, zorder=5,
                    marker='v', edgecolor='black', linewidth=1,
                    label=f'{len(an_boundaries)} shell boundaries')
            # ax2.legend(loc='upper right', fontsize=10)
        
        ax2.set_xlabel(r'r ($\mathrm{\AA}$)', fontsize=11)
        ax2.set_ylabel('g(r)', fontsize=11)
        ax2.set_xlim(0, plot_range)
        ax2.set_ylim(y_min_an, y_max_an)
        
        plt.tight_layout()
        
        rdf_type = "extended" if use_extended_rdf else "standard"
        fig.savefig(f'ion_solvation_shells_{rdf_type}_modified.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Replotted with modified shell structure and {len(cat_boundaries) + len(an_boundaries)} total boundaries marked")

    def list_ion_shells(self):
        '''
        List all current ion shells for both cations and anions.
        Useful for seeing what shells are available before removing them.
        '''
        
        try:
            print("CURRENT ION SOLVATION SHELLS")
            print("="*40)
            
            print("\nCATION SHELLS:")
            print("-" * 20)
            
            # Get shells from the data dictionary instead of using dir()
            if hasattr(self.cation_solvation_shells, 'data'):
                cation_attrs = list(self.cation_solvation_shells.data.keys())
            else:
                # Fallback to using dir() if data dict doesn't exist
                cation_attrs = [attr for attr in dir(self.cation_solvation_shells) 
                            if attr.startswith('shell_') or attr == 'bulk']
            
            cation_attrs.sort()
            
            for attr in cation_attrs:
                if hasattr(self.cation_solvation_shells, 'data'):
                    start, end = self.cation_solvation_shells.data[attr]
                else:
                    start, end = getattr(self.cation_solvation_shells, attr)
                end_str = f"{end:.2f}" if not np.isinf(end) else "∞"
                name = attr.replace('_', ' ').title()
                print(f"  {attr:>8s}: {start:.2f} - {end_str} Å  ({name})")
            
            print("\nANION SHELLS:")
            print("-" * 20)
            
            # Get shells from the data dictionary instead of using dir()
            if hasattr(self.anion_solvation_shells, 'data'):
                anion_attrs = list(self.anion_solvation_shells.data.keys())
            else:
                # Fallback to using dir() if data dict doesn't exist
                anion_attrs = [attr for attr in dir(self.anion_solvation_shells) 
                            if attr.startswith('shell_') or attr == 'bulk']
            
            anion_attrs.sort()
            
            for attr in anion_attrs:
                if hasattr(self.anion_solvation_shells, 'data'):
                    start, end = self.anion_solvation_shells.data[attr]
                else:
                    start, end = getattr(self.anion_solvation_shells, attr)
                end_str = f"{end:.2f}" if not np.isinf(end) else "∞"
                name = attr.replace('_', ' ').title()
                print(f"  {attr:>8s}: {start:.2f} - {end_str} Å  ({name})")
                
        except AttributeError:
            print('Solvation shells not found. Run determine_ion_solvation_shells() first')  


    def get_coordination_numbers_by_shell(self, step=1, use_extended_shells=False):
        '''
        Calculate the water coordination number for each solvation shell as a function of time for both cations and anions.
        Excludes the bulk region from the analysis.
        
        Parameters
        ----------
        step : int
            Trajectory step for which to calculate coordination numbers
        use_extended_shells : bool
            Whether to use solvation shells from extended RDF analysis, default=False
        
        Returns
        -------
        results : dict
            Dictionary containing coordination numbers and shell bounds for each ion type and shell (excluding bulk)
        
        '''

        if not use_extended_shells:
            try:
                self.solute_ci
            except NameError:
                print('Solutes not initialized. Try `initialize_Solutes()` first')
        
        try:
            self.cation_solvation_shells
            self.anion_solvation_shells
        except AttributeError:
            if use_extended_shells:
                print('Extended solvation shells not determined. Try `determine_ion_solvation_shells(use_extended_rdf=True)` first')
            else:
                print('Solvation shells not determined. Try `determine_ion_solvation_shells()` first')
            return None

        # Get shell attributes from the Results.data dictionary - EXCLUDE BULK
        def get_shell_attrs(solvation_shells):
            shell_attrs = list(solvation_shells.data.keys())
            # Only get shell_ attributes, exclude bulk
            shells = [attr for attr in shell_attrs if attr.startswith('shell_')]
            return sorted(shells)  # Only return sorted shells, no bulk
        
        cation_shell_attrs = get_shell_attrs(self.cation_solvation_shells)
        anion_shell_attrs = get_shell_attrs(self.anion_solvation_shells)
        
        # DEBUG: Print found attributes and data source
        rdf_type = "extended" if use_extended_shells else "standard"
        print(f"Using {rdf_type} solvation shells for coordination number analysis")
        print(f"Found cation shell attributes (excluding bulk): {cation_shell_attrs}")
        print(f"Found anion shell attributes (excluding bulk): {anion_shell_attrs}")
        
        # Initialize storage for coordination numbers
        n_frames = len(self.universe.trajectory[::step])
        
        # Dictionary to store all results
        results = {}
        
        # Initialize arrays for cation shells
        results['cation'] = {}
        for attr in cation_shell_attrs:
            shell_bounds = self.cation_solvation_shells.data[attr]  # Access via .data
            results['cation'][attr] = {
                'bounds': shell_bounds,
                'coordination_numbers': np.zeros(n_frames),
                'name': attr.replace('_', ' ').title()
            }
        
        # Initialize arrays for anion shells
        results['anion'] = {}
        for attr in anion_shell_attrs:
            shell_bounds = self.anion_solvation_shells.data[attr]  # Access via .data
            results['anion'][attr] = {
                'bounds': shell_bounds,
                'coordination_numbers': np.zeros(n_frames),
                'name': attr.replace('_', ' ').title()
            }

        data_source = f"Calculating coordination numbers by shell using {rdf_type} solvation shells (excluding bulk)..."
        print(data_source)
        for i, ts in enumerate(tqdm(self.universe.trajectory[::step])):
            
            # Calculate for cations
            d_cat = distances.distance_array(self.cations, self.waters, box=ts.dimensions)
            
            for attr in cation_shell_attrs:
                start, end = results['cation'][attr]['bounds']
                # Count waters within this shell (between start and end distances)
                # Since we excluded bulk, end should never be infinite here
                in_shell = (d_cat >= start) & (d_cat < end)
                
                n_coordinating = in_shell.sum()
                results['cation'][attr]['coordination_numbers'][i] = n_coordinating / len(self.cations)
            
            # Calculate for anions
            d_an = distances.distance_array(self.anions, self.waters, box=ts.dimensions)
            
            for attr in anion_shell_attrs:
                start, end = results['anion'][attr]['bounds']
                # Count waters within this shell (between start and end distances)
                # Since we excluded bulk, end should never be infinite here
                in_shell = (d_an >= start) & (d_an < end)
                
                n_coordinating = in_shell.sum()
                results['anion'][attr]['coordination_numbers'][i] = n_coordinating / len(self.anions)

        # Calculate averages and standard errors
        print("\n" + "="*70)
        print(f"COORDINATION NUMBERS BY SOLVATION SHELL ({rdf_type.upper()}) - EXCLUDING BULK")
        print("="*70)
        
        print("\nCATION SOLVATION:")
        print("-" * 50)
        for attr in cation_shell_attrs:
            data = results['cation'][attr]
            avg_cn = data['coordination_numbers'].mean()
            std_err = data['coordination_numbers'].std() / np.sqrt(len(data['coordination_numbers']))
            start, end = data['bounds']
            end_str = f"{end:.2f}" if not np.isinf(end) else "∞"
            
            print(f"{data['name']:12s}: {start:.2f} - {end_str:>6s} Å  |  CN = {avg_cn:.2f} ± {std_err:.2f}")
            
            # Store averages in results
            data['average'] = avg_cn
            data['std_error'] = std_err
        
        print("\nANION SOLVATION:")
        print("-" * 50)
        for attr in anion_shell_attrs:
            data = results['anion'][attr]
            avg_cn = data['coordination_numbers'].mean()
            std_err = data['coordination_numbers'].std() / np.sqrt(len(data['coordination_numbers']))
            start, end = data['bounds']
            end_str = f"{end:.2f}" if not np.isinf(end) else "∞"
            
            print(f"{data['name']:12s}: {start:.2f} - {end_str:>6s} Å  |  CN = {avg_cn:.2f} ± {std_err:.2f}")
            
            # Store averages in results
            data['average'] = avg_cn
            data['std_error'] = std_err
        
        # Store results as class attribute with suffix to indicate data source
        attr_name = f"coordination_by_shell_{'extended' if use_extended_shells else 'standard'}"
        setattr(self, attr_name, results)
        
        # Also store in the standard attribute name for backwards compatibility
        self.coordination_by_shell = results
        
        return results


    def plot_coordination_by_shell(self, save_fig=True):
        '''
        Plot the coordination numbers by shell for visual analysis.
        
        Parameters
        ----------
        save_fig : bool
            Whether to save the figure, default=True
        '''
        
        try:
            results = self.coordination_by_shell
        except AttributeError:
            print('Coordination by shell not calculated. Run `get_coordination_numbers_by_shell()` first')
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot cation coordination
        cation_shells = list(results['cation'].keys())
        cation_avgs = [results['cation'][shell]['average'] for shell in cation_shells]
        cation_errs = [results['cation'][shell]['std_error'] for shell in cation_shells]
        cation_names = [results['cation'][shell]['name'] for shell in cation_shells]
        
        bars1 = ax1.bar(range(len(cation_shells)), cation_avgs, yerr=cation_errs, 
                    capsize=5, alpha=0.7, color='steelblue', edgecolor='black')
        ax1.set_xlabel('Solvation Shell')
        ax1.set_ylabel('Average Coordination Number')
        ax1.set_title('Cation Coordination Numbers by Shell')
        ax1.set_xticks(range(len(cation_shells)))
        ax1.set_xticklabels(cation_names, rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, avg, err in zip(bars1, cation_avgs, cation_errs):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + err + 0.1,
                    f'{avg:.2f}±{err:.2f}', ha='center', va='bottom', fontsize=9)
        
        # Plot anion coordination
        anion_shells = list(results['anion'].keys())
        anion_avgs = [results['anion'][shell]['average'] for shell in anion_shells]
        anion_errs = [results['anion'][shell]['std_error'] for shell in anion_shells]
        anion_names = [results['anion'][shell]['name'] for shell in anion_shells]
        
        bars2 = ax2.bar(range(len(anion_shells)), anion_avgs, yerr=anion_errs,
                    capsize=5, alpha=0.7, color='crimson', edgecolor='black')
        ax2.set_xlabel('Solvation Shell')
        ax2.set_ylabel('Average Coordination Number')
        ax2.set_title('Anion Coordination Numbers by Shell')
        ax2.set_xticks(range(len(anion_shells)))
        ax2.set_xticklabels(anion_names, rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, avg, err in zip(bars2, anion_avgs, anion_errs):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + err + 0.1,
                    f'{avg:.2f}±{err:.2f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_fig:
            plt.savefig('coordination_numbers_by_shell.png', dpi=300, bbox_inches='tight')
        
        plt.show()


    # def shell_probabilities(self, plot=False):
    #     '''
    #     Calculate the shell probabilities for each ion. Must first initialize the SolvationAnalysis Solutes.
        
    #     Parameters
    #     ----------
    #     plot : bool
    #         Whether to plot the distributions of shells, default=False
            
    #     '''

    #     try:
    #         self.solute_ci
    #     except NameError:
    #         print('Solutes not initialized. Try `initialize_Solutes()` first')

    #     df1 = self.solute_ci.speciation.speciation_fraction
    #     shell = []
    #     for i in range(df1.shape[0]):
    #         row = df1.iloc[i]
    #         shell.append(f'{row.coion:.0f}-{row.water:.0f}')

    #     df1['shell'] = shell
    #     self.cation_shells = df1

    #     df2 = self.solute_ai.speciation.speciation_fraction
    #     shell = []
    #     for i in range(df2.shape[0]):
    #         row = df2.iloc[i]
    #         shell.append(f'{row.coion:.0f}-{row.water:.0f}')

    #     df2['shell'] = shell
    #     self.anion_shells = df2
        
    #     if plot:
    #         df = df1.merge(df2, on='shell', how='outer')
    #         df.plot(x='shell', y=['count_x', 'count_y'], kind='bar', legend=False)
    #         plt.legend(['Cation', 'Anion'])
    #         plt.ylabel('probability')
    #         plt.savefig('shell_probabilities.png')
    #         plt.show()

    def shell_probabilities(self, plot=False):
        '''
        Calculate the shell probabilities for each ion. Must first initialize the SolvationAnalysis Solutes.
        
        Parameters
        ----------
        plot : bool
            Whether to plot the distributions of shells, default=False
            
        '''

        try:
            self.solute_ci
        except NameError:
            print('Solutes not initialized. Try `initialize_Solutes()` first')

        # Get cation shell data
        df1 = self.solute_ci.speciation.speciation_fraction.copy()
        shell = []
        for i in range(df1.shape[0]):
            row = df1.iloc[i]
            shell.append(f'{row.coion:.0f}-{row.water:.0f}')

        df1['shell'] = shell
        
        # Ensure fraction column exists - use the existing fraction or calculate from count
        if 'fraction' not in df1.columns:
            if 'count' in df1.columns:
                df1['fraction'] = df1['count'] / df1['count'].sum()
            else:
                # If neither fraction nor count exists, create equal probabilities
                df1['fraction'] = 1.0 / len(df1)
        
        self.cation_shells = df1

        # Get anion shell data
        df2 = self.solute_ai.speciation.speciation_fraction.copy()
        shell = []
        for i in range(df2.shape[0]):
            row = df2.iloc[i]
            shell.append(f'{row.coion:.0f}-{row.water:.0f}')

        df2['shell'] = shell
        
        # Ensure fraction column exists - use the existing fraction or calculate from count
        if 'fraction' not in df2.columns:
            if 'count' in df2.columns:
                df2['fraction'] = df2['count'] / df2['count'].sum()
            else:
                # If neither fraction nor count exists, create equal probabilities
                df2['fraction'] = 1.0 / len(df2)
        
        self.anion_shells = df2
        
        # Debug: Print available columns
        print("Cation shells columns:", df1.columns.tolist())
        print("Anion shells columns:", df2.columns.tolist())
        # print("Sample cation data:")
        # print(df1.head())
        
        if plot:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Plot cation shell distribution
            bars1 = ax1.bar(range(len(df1)), df1['fraction'] * 100, 
                            color='steelblue', alpha=0.7, edgecolor='black')
            ax1.set_xlabel('Shell Type')
            ax1.set_ylabel('Probability (%)')
            ax1.set_title('Cation Shell Distribution', fontweight='bold')
            ax1.set_xticks(range(len(df1)))
            ax1.set_xticklabels(df1['shell'], rotation=45)
            
            # Plot anion shell distribution  
            bars2 = ax2.bar(range(len(df2)), df2['fraction'] * 100,
                            color='crimson', alpha=0.7, edgecolor='black')
            ax2.set_xlabel('Shell Type')
            ax2.set_ylabel('Probability (%)')
            ax2.set_title('Anion Shell Distribution', fontweight='bold')
            ax2.set_xticks(range(len(df2)))
            ax2.set_xticklabels(df2['shell'], rotation=45)
            
            plt.tight_layout()
            plt.savefig('shell_probabilities.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return df1, df2


    def find_representative_frames_by_shell(self, ion='cation', max_shells=5, max_frames_to_scan=100):
        '''
        Find representative frame numbers for different shell types (coordination environments).
        Scans through multiple frames to find ions with each shell type configuration.
        
        Parameters
        ----------
        ion : str
            Ion type to analyze, options are 'cation' or 'anion', default='cation'
        max_shells : int
            Maximum number of shell types to find, default=5
        max_frames_to_scan : int
            Maximum number of frames to scan when looking for representative ions, default=100
        
        Returns
        -------
        representative_frames : dict
            Dictionary with shell types as keys and frame numbers as values
            Format: {'shell_type': frame_number}
        '''
        
        try:
            if ion == 'cation':
                shell_data = self.cation_shells
                ions = self.cations
                r0 = self.solute_ci.radii['water']
            elif ion == 'anion':
                shell_data = self.anion_shells
                ions = self.anions
                r0 = self.solute_ai.radii['water']
            else:
                raise ValueError("ion must be 'cation' or 'anion'")
        except AttributeError:
            print('Shell probabilities not calculated. Run `shell_probabilities()` first')
            return None
        
        # Get the most common shell types
        top_shells = shell_data.nlargest(max_shells, 'fraction')['shell'].values
        print(f"Searching for representative frames for top {len(top_shells)} {ion} shell types:")
        for i, shell in enumerate(top_shells):
            fraction = shell_data[shell_data['shell'] == shell]['fraction'].iloc[0]
            print(f"  {i+1}. Shell {shell}: {fraction:.1%} probability")
        
        # Dictionary to store shell type -> frame number mapping
        representative_frames = {}
        
        # Determine how many frames to scan (don't exceed trajectory length)
        frames_to_scan = min(max_frames_to_scan, len(self.universe.trajectory))
        frame_indices = np.linspace(0, len(self.universe.trajectory)-1, frames_to_scan, dtype=int)
        
        print(f"\nScanning {frames_to_scan} frames to find representative ions...")
        
        # Scan frames to find representative ions for each shell type
        for frame_idx in tqdm(frame_indices, desc="Scanning frames"):
            self.universe.trajectory[frame_idx]
            
            for shell_type in top_shells:
                # Skip if we already found a representative for this shell type
                if shell_type in representative_frames:
                    continue
                    
                # Parse shell type (e.g., '0-6' means 0 counter-ions, 6 waters)
                coion_count, water_count = map(int, shell_type.split('-'))
                
                # Look for an ion with this shell configuration
                for ion_atom in ions:
                    # Get coordinated species
                    shell_atoms = self.universe.select_atoms(f'sphzone {r0} index {ion_atom.index}')
                    
                    if ion == 'cation':
                        coordinated_waters = (shell_atoms & self.waters)
                        coordinated_coions = (shell_atoms & self.anions)
                    else:
                        coordinated_waters = (shell_atoms & self.waters)
                        coordinated_coions = (shell_atoms & self.cations)
                    
                    if len(coordinated_waters) == water_count and len(coordinated_coions) == coion_count:
                        representative_frames[shell_type] = frame_idx
                        print(f"  Found shell type {shell_type} in frame {frame_idx}")
                        break
            
            # Break early if we found all shell types
            if len(representative_frames) == len(top_shells):
                print(f"Found all {len(top_shells)} shell types!")
                break
        
        # Report results
        found_shells = list(representative_frames.keys())
        missing_shells = [shell for shell in top_shells if shell not in found_shells]
        
        print(f"\n{'='*50}")
        print(f"REPRESENTATIVE FRAMES FOR {ion.upper()} SHELL TYPES")
        print(f"{'='*50}")
        
        for shell_type in found_shells:
            frame_num = representative_frames[shell_type]
            fraction = shell_data[shell_data['shell'] == shell_type]['fraction'].iloc[0]
            print(f"Shell {shell_type:>4s}: Frame {frame_num:>5d} ({fraction:.1%} probability)")
        
        if missing_shells:
            print(f"\nWarning: Could not find representative ions for shell types: {missing_shells}")
            print("These shell types may be rare or require scanning more frames.")
        
        print(f"\nSummary: Found {len(found_shells)}/{len(top_shells)} shell types")
        
        return representative_frames


    def get_shell_type_statistics(self):
        '''
        Print detailed statistics about shell types for both cations and anions.
        Must be run after shell_probabilities().
        
        Returns
        -------
        stats : dict
            Dictionary containing statistics for both ion types
        '''
        
        try:
            cation_shells = self.cation_shells
            anion_shells = self.anion_shells
        except AttributeError:
            print('Shell probabilities not calculated. Run `shell_probabilities()` first')
            return None
        
        stats = {
            'cation': {
                'total_shells': len(cation_shells),
                'shells': cation_shells.copy()
            },
            'anion': {
                'total_shells': len(anion_shells),
                'shells': anion_shells.copy()
            }
        }
        
        print(f"\n{'='*60}")
        print(f"SHELL TYPE STATISTICS")
        print(f"{'='*60}")
        
        print(f"\nCATION (Na⁺) SHELL TYPES ({len(cation_shells)} total):")
        print("-" * 40)
        for i, row in cation_shells.iterrows():
            coion, water = map(int, row['shell'].split('-'))
            print(f"Shell {row['shell']:>4s}: {row['fraction']:>6.1%}  |  {coion} counter-ions, {water} waters")
        
        print(f"\nANION (Cl⁻) SHELL TYPES ({len(anion_shells)} total):")
        print("-" * 40)
        for i, row in anion_shells.iterrows():
            coion, water = map(int, row['shell'].split('-'))
            print(f"Shell {row['shell']:>4s}: {row['fraction']:>6.1%}  |  {coion} counter-ions, {water} waters")
        
        return stats




    def water_dipole_distribution(self, ion='cation', radius=None, step=1):
        '''
        Calculate the distribution of angles between the water dipole and the oxygen-ion vector

        Parameters
        ----------
        ion : str
            Ion to calculate the distribution for. Options are 'cation' and 'anion'. default='cation'
        radius : float
            Hydration shell cutoff in Angstroms to select waters within hydration shell only, default=None 
            means pull from SolvationAnalysis.solute.Solute
        step : int
            Step to iterate the trajectory when running the analysis, default=10

        Returns
        -------
        angles : np.array
            Angles for all waters coordinated with all ions, averaged over the number of frames

        '''

        # parse arguments
        if ion == 'cation':
            ions = self.cations
        elif ion == 'anion':
            ions = self.anions
        else:
            raise NameError("Options for kwarg ion are 'cation' or 'anion'")
        
        if radius is None:
            if ion == 'cation':
                radius = self.solute_ci.radii['water']
            elif ion == 'anion':
                radius = self.solute_ai.radii['water']

        # loop through frames and ions to get angle distributions 
        angles = []
        for i, ts in enumerate(self.universe.trajectory[::step]):
            for ci in ions:
                my_atoms = self.universe.select_atoms(f'sphzone {radius} index {ci.index}') - ci
                my_waters = my_atoms & self.waters # intersection operator to get the OW from my_atoms

                for ow in my_waters:

                    dist = ci.position - ow.position

                    # if the water is on the other side of the box, move it back
                    for d in range(3):
                        v = np.array([0,0,0])
                        v[d] = 1
                        if dist[d] >= ts.dimensions[d]/2:
                            ow.residue.atoms.translate(v*ts.dimensions[d])
                        elif dist[d] <= -ts.dimensions[d]/2:
                            ow.residue.atoms.translate(-v*ts.dimensions[d])

                    # calculate and save angles
                    pos = ow.position
                    bonded_Hs = ow.bonded_atoms
                    tmp_pt = bonded_Hs.positions.mean(axis=0)

                    v1 = ci.position - pos
                    v2 = pos - tmp_pt
                    ang = get_angle(v1, v2)*180/np.pi
                    angles.append(ang)
        
        return np.array(angles)
    

    def polyhedron_size(self, ion='cation', r0=None, njobs=1, step=1):
        '''
        Construct a polyhedron from the atoms in a hydration shell and calculate the volume of the polyhedron
        and the maximum cross-sectional area of the polyhedron. The cross-sections are taken along the first 
        principal component of the vertices of the polyhedron.

        Parameters
        ----------
        ion : str
            Whether to calculate the volumes and areas for the cations or anions, options are `cation` and `anion`
        r0 : float
            Hydration shell cutoff in Angstroms, default=None means will calculate using `self.initialize_Solutes()`
        njobs : int
            How many processors to run the calculation with, default=1. If greater than 1, use multiprocessing to
            distribute the analysis. If -1, use all available processors.
        step : int
            Trajectory step for analysis

        Returns
        -------
        results : MDAnalysis.analysis.base.Results object
            Volume and area time series, saved in `volumes` and `areas` attributes
        
        '''

        if ion == 'cation':
            ions = self.cations
            if r0 is None:
                try:
                    r0 = self.solute_ci.radii['water']
                except NameError:
                    print('Solutes not initialized. Try `initialize_Solutes()` first')

        elif ion == 'anion':
            ions = self.anions
            if r0 is None:
                try:
                    r0 = self.solute_ai.radii['water']
                except NameError:
                    print('Solutes not initialized. Try `initialize_Solutes()` first')

        else:
            raise NameError("Options for kwarg ion are 'cation' or 'anion'")
        
        # Prepare the Results object
        results = Results()
        results.areas = np.zeros((len(ions), len(self.universe.trajectory[::step])))
        results.volumes = np.zeros((len(ions), len(self.universe.trajectory[::step])))

        if njobs == 1: # run on 1 CPU

            for i,ts in tqdm(enumerate(self.universe.trajectory[::step])):
                a,v = self._polyhedron_size_per_frame(i, ions, r0=r0)
                results.areas[:,i] = a
                results.volumes[:,i] = v

        else: # run in parallel
            
            if njobs == -1:
                n = multiprocessing.cpu_count()
            else:
                n = njobs

            run_per_frame = partial(self._polyhedron_size_per_frame,
                                    ions=ions,
                                    r0=r0)
            frame_values = np.arange(self.universe.trajectory.n_frames, step=step)

            with Pool(n) as worker_pool:
                result = worker_pool.map(run_per_frame, frame_values)

            result = np.asarray(result)
            results.areas = result[:,0,:].T
            results.volumes = result[:,1,:].T

        return results
    

    def _polyhedron_size_per_frame(self, frame_idx, ions, r0):
        '''
        Construct a polyhedron from the atoms in a hydration shell and calculate the volume of the polyhedron
        and the maximum cross-sectional area of the polyhedron. The cross-sections are taken along the first 
        principal component of the vertices of the polyhedron.

        Parameters
        ----------
        frame_idx : int
            Index of the frame
        ions : MDAnalysis.AtomGroup
            Ions in the simulation to calculate polyhedrons for
        r0 : float
            Hydration shell cutoff for the biased ion in Angstroms, default=3.15

        Returns
        -------
        area, volume : np.ndarray
            Volumes and maximum cross-sectional areas for the polyhedrons for each ion, shape is len(ions)
        
        '''

        # initialize the frame
        self.universe.trajectory[frame_idx]

        volumes = np.zeros(len(ions))
        areas = np.zeros(len(ions))

        for j,ion in enumerate(ions):

            # Unwrap the shell
            shell = self.universe.select_atoms(f'(sphzone {r0} index {ion.index})')
            pos = self._unwrap_shell(ion, r0)
            shell.positions = pos
            pos = self._points_on_atomic_radius(shell, n_points=200)
            center = ion.position

            # Create the polyhedron with a ConvexHull and save volume
            hull = ConvexHull(pos)
            volumes[j] = hull.volume

            # Get the major axis (first principal component)
            pca = PCA(n_components=3).fit(pos[hull.vertices])

            # Find all the edges of the convex hull
            edges = []
            for simplex in hull.simplices:
                for s in range(len(simplex)):
                    edge = tuple(sorted((simplex[s], simplex[(s + 1) % len(simplex)])))
                    edges.append(edge)

            # Create a line through the polyhedron along the principal component
            d = distances.distance_array(shell, shell, box=ions.universe.dimensions)
            t_values = np.linspace(-d.max()/2, d.max()/2, 100)
            center_line = np.array([center + t*pca.components_[0,:] for t in t_values])

            # Find the maximum cross-sectional area along the line through polyhedron
            area = 0
            for pt in center_line:
                # Find the plane normal to the principal component
                A, B, C, D = create_plane_from_point_and_normal(pt, pca.components_[0,:])

                # Find the intersection points of the hull edges with the slicing plane
                intersection_points = []
                for edge in edges:
                    p1 = pos[edge[0]]
                    p2 = pos[edge[1]]
                    intersection_point = line_plane_intersection(p1, p2, A, B, C, D)
                    if intersection_point is not None:
                        intersection_points.append(intersection_point)

                # If a slicing plane exists and its area is larger than any other, save
                if len(intersection_points) > 0:
                    intersection_points = np.array(intersection_points)
                    projected_points, rot_mat, mean_point = project_to_plane(intersection_points)
                    intersection_hull = ConvexHull(projected_points)

                    if intersection_hull.volume > area:
                        area = intersection_hull.volume
            
            areas[j] = area

        return areas, volumes


    def _unwrap_shell(self, ion, r0):
        '''
        Unwrap the hydration shell, so all coordinated groups are on the same side of the box as ion.

        Parameters
        ----------
        ion : MDAnalysis.Atom
            Ion whose shell to unwrap
        r0 : float
            Hydration shell radius for the ion

        Returns
        -------
        positions : np.ndarray
            Unwrapped coordinates for the shell

        '''

        dims = self.universe.dimensions
        shell = self.universe.select_atoms(f'(sphzone {r0} index {ion.index})')
        dist = ion.position - shell.positions

        correction = np.where(np.abs(dist) > dims[:3]/2, # check if beyond half-box distance
                              np.sign(dist) * dims[:3],  # add or subtract box size based on sign of dist
                              0)                         # otherwise, do not move

        return shell.positions + correction
    

    def _points_on_atomic_radius(self, shell, n_points=200):
        '''
        Generate points on the "surface" of the atoms, so we have points that encompass the volume of the atoms.

        Parameters
        ----------
        shell : MDAnalysis.AtomGroup
            Hydration shell with all atoms to generate points

        Returns
        -------
        positions : np.ndarray
            Points on the "surface" of the atoms
        '''

        # get all radii
        radii = np.array([self.vdW_radii[atom.element] for atom in shell])
            
        # randomly sample theta and phi angles
        rng = np.random.default_rng()
        theta = np.arccos(rng.uniform(-1,1, (len(shell),n_points)))
        phi = rng.uniform(0,2*np.pi, (len(shell),n_points))

        # convert to Cartesian coordinates
        x = radii[:,None] * np.sin(theta) * np.cos(phi) + shell.positions[:,0,None]
        y = radii[:,None] * np.sin(theta) * np.sin(phi) + shell.positions[:,1,None]
        z = radii[:,None] * np.cos(theta) + shell.positions[:,2,None]

        positions = np.stack((x,y,z), axis=-1)
        return positions.reshape(-1,3)