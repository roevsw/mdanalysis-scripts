"""
Clay-Organic-Ion-Water (CIP) Interaction Analysis

This module provides comprehensive analysis tools for studying interactions between
clay surfaces, organic molecules, ions, and water in molecular dynamics simulations.

Author: Swai
Date: December 2025
"""

import hashlib
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # np.trapz was removed in NumPy 2.4
import pandas as pd
import networkx as nx

import MDAnalysis as mda
from MDAnalysis.analysis import distances
from MDAnalysis.lib.distances import distance_array as mda_distance_array
from MDAnalysis.analysis.rdf import InterRDF
from MDAnalysis.analysis.base import AnalysisBase
from MDAnalysis.analysis.density import DensityAnalysis

from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.optimize import curve_fit

warnings.filterwarnings('ignore')


# Module-level class for RDF results (must be picklable for multiprocessing)
class _RDFResult:
    """Simple container for RDF results that can be pickled."""
    def __init__(self, bins, rdf, count, edges):
        self.bins = bins
        self.rdf = rdf
        self.count = count
        self.edges = edges


def _calculate_rdf_worker(top_file, traj_file, g1_sel_str, g2_sel_str, 
                         bin_width, range_val, step, center_method, normalize,
                         save_cache, cache_dir, force_rerun, label):
    """
    Worker function for parallel RDF calculation.
    
    This function is executed in a separate process and must be at module level
    to be picklable by multiprocessing.
    
    Parameters
    ----------
    top_file : str
        Path to topology file
    traj_file : str
        Path to trajectory file
    g1_sel_str : str
        Selection string for group 1
    g2_sel_str : str
        Selection string for group 2
    bin_width : float
        Width of each bin in Å
    range_val : tuple
        (min, max) distance range in Å
    step : int
        Frame step size
    center_method : str
        'COM' or 'COG' for center calculation
    normalize : bool
        Whether to normalize RDF
    save_cache : bool
        Whether to save cache file
    cache_dir : str
        Directory for cache files
    force_rerun : bool
        Whether to force recalculation
    label : str
        Label for this RDF (e.g., 'Na-O_water')
        
    Returns
    -------
    tuple
        (label, rdf_result) where rdf_result contains bins, rdf, count, edges
    """
    # Recreate universe in this worker process
    u = mda.Universe(top_file, traj_file)
    
    # Create atom groups from selection strings
    g1 = u.select_atoms(g1_sel_str)
    g2 = u.select_atoms(g2_sel_str)
    
    # Generate cache filename
    cache_params = f"{g1_sel_str}_{g2_sel_str}_{bin_width}_{range_val}_{step}_{center_method}"
    cache_hash = hashlib.md5(cache_params.encode()).hexdigest()
    cache_file = os.path.join(cache_dir, f"rdf_cache_{cache_hash}.npz")
    
    # Check cache first (unless force_rerun)
    if not force_rerun and os.path.exists(cache_file):
        try:
            cached_data = np.load(cache_file)
            # Create result object mimicking InterRDF output
            result = _RDFResult(
                bins=cached_data['bins'],
                rdf=cached_data['rdf'],
                count=cached_data['count'],
                edges=cached_data['edges']
            )
            return (label, result)
        except Exception:
            pass  # Cache load failed, recalculate
    
    # Convert boolean normalize to InterRDF norm parameter
    norm_value = 'rdf' if normalize else 'none'
    
    # Calculate RDF using InterRDF
    # Note: InterRDF always uses atomistic distances, center_method is handled in main method
    rdf_analysis = InterRDF(g1, g2, nbins=int((range_val[1] - range_val[0]) / bin_width),
                           range=range_val, norm=norm_value)
    rdf_analysis.run(step=step)
    
    # Save cache if requested
    if save_cache:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez(cache_file,
                    bins=rdf_analysis.results.bins,
                    rdf=rdf_analysis.results.rdf,
                    count=rdf_analysis.results.count,
                    edges=rdf_analysis.results.edges)
        except Exception:
            pass  # Cache save failed, not critical
    
    return (label, rdf_analysis.results)


def _calculate_edl_density_worker(top_file, traj_file, frame_range,
                                  ion_sel_dict, charge_dict, z_bins, box_x, box_y, z_bin_width, z_offset, analysis_z_range=None):
    """
    Worker function for parallel EDL density calculation.
    
    Processes a chunk of frames and calculates ion densities and charge density.
    Must be at module level to be picklable by multiprocessing.
    
    Parameters
    ----------
    top_file : str
        Path to topology file
    traj_file : str
        Path to trajectory file
    frame_range : tuple
        (start, stop, step) for this worker's frame range
    ion_sel_dict : dict
        {ion_name: selection_string}
    charge_dict : dict
        {ion_name: charge_value}
    z_bins : np.ndarray
        Bin edges for z-direction
    box_x, box_y : float
        Box dimensions in x and y
    z_bin_width : float
        Width of each z-bin
    z_offset : float
        Offset to apply for box centering (box_z/2 if centering, else 0)
    analysis_z_range : tuple of (float, float), optional
        (z_min, z_max) to restrict ion analysis
        
    Returns
    -------
    dict
        Results with ion_densities and charge_density arrays
    """
    # Recreate universe in this worker process
    u = mda.Universe(top_file, traj_file)
    
    # Recreate ion AtomGroups
    ions = {name: u.select_atoms(sel_str) for name, sel_str in ion_sel_dict.items()}
    
    # Initialize storage arrays
    n_bins = len(z_bins) - 1
    ion_densities = {ion_name: np.zeros(n_bins) for ion_name in ions.keys()}
    charge_density = np.zeros(n_bins)
    
    # Helper function to get ion charge
    def get_ion_charge(ion_name):
        ion_normalized = ''.join(c for c in ion_name.upper() if c.isalpha())
        if ion_normalized in charge_dict:
            return charge_dict[ion_normalized]
        # Substring matching
        for key, value in charge_dict.items():
            if ion_normalized.startswith(key) or key.startswith(ion_normalized):
                return value
        return 0.0
    
    # Process frames
    start, stop, step = frame_range
    n_frames = 0
    
    for ts in u.trajectory[start:stop:step]:
        for ion_name, ion_atoms in ions.items():
            if len(ion_atoms) == 0:
                continue
            
            # Get ion z-positions and apply centering offset
            ion_z = ion_atoms.positions[:, 2] - z_offset
            
            # Apply z-range filter if specified
            if analysis_z_range is not None:
                z_min_analysis, z_max_analysis = analysis_z_range
                mask = (ion_z >= z_min_analysis) & (ion_z <= z_max_analysis)
                ion_z = ion_z[mask]
            
            # Bin ions
            hist, _ = np.histogram(ion_z, bins=z_bins)
            
            # Convert to number density (ions/Å³)
            bin_volume = box_x * box_y * z_bin_width
            density = hist / bin_volume
            
            ion_densities[ion_name] += density
            
            # Add to charge density
            ion_charge = get_ion_charge(ion_name)
            charge_density += density * ion_charge
        
        n_frames += 1
    
    return {
        'ion_densities': ion_densities,
        'charge_density': charge_density,
        'n_frames': n_frames
    }


def _calculate_competitive_adsorption_worker(top_file, traj_file, frame_range, 
                                             target_sel_dict, ion_sel_dict, organic_sel_dict,
                                             distance_ranges, store_per_atom_organics):
    """
    Worker function for parallel competitive adsorption calculation.
    
    Processes a chunk of frames and returns time series data.
    Must be at module level to be picklable by multiprocessing.
    
    Parameters
    ----------
    top_file : str
        Path to topology file
    traj_file : str
        Path to trajectory file
    frame_range : tuple
        (start, stop, step) for this worker's frame range
    target_sel_dict : dict
        {target_name: selection_string}
    ion_sel_dict : dict
        {ion_name: selection_string}
    organic_sel_dict : dict
        {organic_name: selection_string}
    distance_ranges : dict
        {label: (min_dist, max_dist)}
    store_per_atom_organics : bool
        Whether to store per-atom data for organics
        
    Returns
    -------
    dict
        Results for this frame chunk with time series lists
    """
    # Recreate universe in this worker process
    u = mda.Universe(top_file, traj_file)
    
    # Recreate target AtomGroups
    targets = {name: u.select_atoms(sel_str) for name, sel_str in target_sel_dict.items()}
    
    # Recreate ion AtomGroups
    ions = {name: u.select_atoms(sel_str) for name, sel_str in ion_sel_dict.items()}
    
    # Recreate organic AtomGroups
    organics = {name: u.select_atoms(sel_str) for name, sel_str in organic_sel_dict.items()}
    
    # Initialize results structure
    results = {
        'ions': {},
        'organics': {}
    }
    
    # Initialize ion storage
    for ion_name in ions.keys():
        results['ions'][ion_name] = {}
        for target_name in targets.keys():
            results['ions'][ion_name][target_name] = {label: [] for label in distance_ranges.keys()}
    
    # Initialize organic storage
    for org_name in organics.keys():
        results['organics'][org_name] = {}
        for target_name in targets.keys():
            if store_per_atom_organics:
                results['organics'][org_name][target_name] = {label: {} for label in distance_ranges.keys()}
            else:
                results['organics'][org_name][target_name] = {label: [] for label in distance_ranges.keys()}
    
    # Process frames
    start, stop, step = frame_range
    for ts in u.trajectory[start:stop:step]:
        # Loop over each target
        for target_name, target_atoms in targets.items():
            target_positions = target_atoms.positions
            
            # Analyze ions
            for ion_name, ion_atoms in ions.items():
                if len(ion_atoms) == 0:
                    continue
                
                ion_positions = ion_atoms.positions
                distances_matrix = mda_distance_array(ion_positions, target_positions, box=ts.dimensions)
                min_distances = np.min(distances_matrix, axis=1)
                
                for label, (min_dist, max_dist) in distance_ranges.items():
                    count = np.sum((min_distances >= min_dist) & (min_distances < max_dist))
                    results['ions'][ion_name][target_name][label].append(count)
            
            # Analyze organics
            for org_name, org_atoms in organics.items():
                if len(org_atoms) == 0:
                    continue
                
                org_positions = org_atoms.positions
                distances_matrix = mda_distance_array(org_positions, target_positions, box=ts.dimensions)
                min_distances = np.min(distances_matrix, axis=1)
                
                if store_per_atom_organics:
                    # Store per-atom data
                    for atom, min_dist in zip(org_atoms, min_distances):
                        atom_name = atom.name
                        
                        for label, (range_min, range_max) in distance_ranges.items():
                            if atom_name not in results['organics'][org_name][target_name][label]:
                                results['organics'][org_name][target_name][label][atom_name] = []
                            
                            in_range = 1 if (min_dist >= range_min and min_dist < range_max) else 0
                            results['organics'][org_name][target_name][label][atom_name].append(in_range)
                else:
                    # Aggregate all atoms
                    for label, (min_dist, max_dist) in distance_ranges.items():
                        count = np.sum((min_distances >= min_dist) & (min_distances < max_dist))
                        results['organics'][org_name][target_name][label].append(count)
    
    return results


class ClayOrganicIonWaterAnalysis:
    """
    Comprehensive analysis class for clay-organic-ion-water systems.
    
    This class provides methods to analyze:
    - Competitive adsorption between ions and organics
    - Multi-component radial distribution functions
    - Organic molecule conformations and orientations
    - Network topology and bridging effects
    - Water-mediated interactions
    - Spatial organization and layering
    - Dynamic exchange processes
    - Thermodynamic properties
    """
    
    def __init__(self, top, traj, solute_sel, solvent_sel, 
                 cation_sel=None, anion_sel=None, clay_sel=None, center_method='COM'):
        """
        Initialize the analysis object.
        
        Parameters:
        -----------
        top : str
            Path to topology file (e.g., 'nvt.tpr')
        traj : str
            Path to trajectory file (e.g., 'nvt.trr')
        solute_sel : str
            MDAnalysis selection string for organic/solute molecules (e.g., 'resname api')
        solvent_sel : str
            MDAnalysis selection string for water molecules (e.g., 'resname SOL or resname WAT')
        cation_sel : dict, optional
            Dictionary of cation selections {'ion_name': 'selection_string'}
            Example: {'Na': 'name NA', 'K': 'name K', 'Mg': 'name MG', 'Ca': 'name CA'}
        anion_sel : str or dict, optional
            Anion selection string or dictionary {'ion_name': 'selection_string'}
            Example: 'name CL' or {'Cl': 'name CL'}
        clay_sel : str, optional
            MDAnalysis selection string for clay atoms (e.g., 'resname MMT')
            If None, can be defined later using define_selections()
        center_method : str, default='COM'
            Method for centering calculations ('COM', 'COG', or 'centroid')
        """
        # Store file paths for parallel processing
        self.top = top
        self.traj = traj
        
        # Load trajectory
        self.u = mda.Universe(top, traj)
        
        # Store center method
        self.center_method = center_method
        
        # Initialize main selections
        organic_name = self._parse_organic_name(solute_sel, default='solute')
        self.organics = {organic_name: self.u.select_atoms(solute_sel)}
        self.water = self.u.select_atoms(solvent_sel)
        
        # Handle clay selection; the string is kept for methods that select clay atoms by name
        self._clay_sel_str = clay_sel
        if clay_sel is not None:
            self.clay = self.u.select_atoms(clay_sel)
        else:
            self.clay = self.u.select_atoms('resid 0')  # Empty selection, will be defined later
        
        # Handle ion selections
        self.ions = {}
        if cation_sel is not None:
            if isinstance(cation_sel, dict):
                for name, sel in cation_sel.items():
                    self.ions[name] = self.u.select_atoms(sel)
            else:
                self.ions['cation'] = self.u.select_atoms(cation_sel)
        
        if anion_sel is not None:
            if isinstance(anion_sel, dict):
                for name, sel in anion_sel.items():
                    self.ions[name] = self.u.select_atoms(sel)
            else:
                # Extract element name from selection string (e.g., 'name CL' -> 'Cl')
                ion_name = self._parse_ion_name(anion_sel, default='anion')
                self.ions[ion_name] = self.u.select_atoms(anion_sel)
        
        # Storage for custom selections
        self.custom_selections = {}
        
        # Map AtomGroup IDs to custom names for reliable labeling
        self._atomgroup_to_name = {}
        
        # Storage for analysis results
        self.results = {}
        self.rdf_results = {}
        self.density_results = {}
        self.network_results = {}
        self.dynamics_results = {}
        
        # Analysis parameters
        self.rdf_range = (0.0, 15.0)
        self.rdf_nbins = 150
        self.density_bin_size = 0.5
    
    def _parse_ion_name(self, selection_string, default='ion'):
        """
        Extract ion name from selection string.
        
        Parameters:
        -----------
        selection_string : str
            MDAnalysis selection string (e.g., 'name CL' or 'name NA')
        default : str
            Default name if parsing fails
            
        Returns:
        --------
        str : Capitalized ion name (e.g., 'Cl', 'Na')
        """
        import re
        # Try to extract from "name XXX" pattern
        match = re.search(r'name\s+([A-Za-z]+)', selection_string, re.IGNORECASE)
        if match:
            ion_name = match.group(1)
            # Capitalize properly (e.g., CL -> Cl, NA -> Na)
            return ion_name.capitalize()
        return default
    
    def _parse_organic_name(self, selection_string, default='solute'):
        """
        Extract organic/residue name from selection string.
        
        Parameters:
        -----------
        selection_string : str
            MDAnalysis selection string (e.g., 'resname api' or 'resname CIP')
        default : str
            Default name if parsing fails
            
        Returns:
        --------
        str : Lowercase organic name (e.g., 'api', 'cip')
        """
        import re
        # Try to extract from "resname XXX" pattern
        match = re.search(r'resname\s+([A-Za-z0-9_-]+)', selection_string, re.IGNORECASE)
        if match:
            organic_name = match.group(1)
            # Keep lowercase for consistency
            return organic_name.lower()
        return default
    
    def define_selections(self, selections_dict):
        """
        Define custom atom selections for different molecular components.
        
        Parameters:
        -----------
        selections_dict : dict
            Nested dictionary of selections. Structure:
            {
                'group_name': {
                    'subgroup_name': 'selection_string',
                    ...
                },
                ...
            }
            
        Example:
        --------
        analysis.define_selections({
            'CIP_parts': {
                'quinolone': 'resname api and (name N1 or name C)',
                'piperazine': 'resname api and (name N or name N2)'
            },
            'MMT_surface': {
                'surface_oxygen': 'resname MMT and name Ob',
                'surface_silicon': 'resname MMT and name Si'
            },
            'solvent': {
                'water_oxygen': 'resname SOL WAT and (name OW or name Ow)',
                'water_hydrogen': 'resname SOL WAT and (name HW1 or name HW2)'
            }
        })
        
        Returns:
        --------
        None : Updates self.custom_selections with AtomGroup objects
        """
        for group_name, subgroups in selections_dict.items():
            if group_name not in self.custom_selections:
                self.custom_selections[group_name] = {}
            
            for subgroup_name, selection_string in subgroups.items():
                try:
                    atoms = self.u.select_atoms(selection_string)
                    # Store the selection string as attribute
                    atoms._selection_string = selection_string
                    atoms._custom_name = subgroup_name  # Store as attribute (may not persist)
                    
                    # ALSO store in persistent mapping using id(atoms)
                    self._atomgroup_to_name[id(atoms)] = subgroup_name
                    
                    self.custom_selections[group_name][subgroup_name] = atoms
                    print(f"Defined {group_name}.{subgroup_name}: {len(atoms)} atoms")
                    
                    # Special handling for clay/MMT surface
                    if group_name == 'MMT_surface' and len(self.clay) == 0:
                        # Combine all MMT selections to create clay selection
                        all_mmt_atoms = self.u.select_atoms(' or '.join(
                            [f'({sel})' for sel in subgroups.values()]
                        ))
                        self.clay = all_mmt_atoms
                        print(f"  → Updated clay selection: {len(self.clay)} atoms")
                        
                except Exception as e:
                    print(f"Warning: Could not define {group_name}.{subgroup_name}: {e}")
        
        print(f"\nSelection definitions complete")
        print(f"  Groups defined: {list(self.custom_selections.keys())}")
    
    def get_selection(self, path):
        """
        Retrieve a custom selection by path.
        
        Parameters:
        -----------
        path : str
            Selection path in 'group.subgroup' format
            Example: 'CIP_parts.quinolone' or 'solvent.water_oxygen'
        
        Returns:
        --------
        AtomGroup : The selected atoms
        
        Example:
        --------
        >>> quinolone = analysis.get_selection('CIP_parts.quinolone')
        >>> water_oxygen = analysis.get_selection('solvent.water_oxygen')
        """
        if '.' not in path:
            raise ValueError(f"Path must be in 'group.subgroup' format, got: {path}")
        
        group, subgroup = path.split('.', 1)
        if group not in self.custom_selections:
            raise KeyError(f"Group '{group}' not found. Available: {list(self.custom_selections.keys())}")
        if subgroup not in self.custom_selections[group]:
            raise KeyError(f"Subgroup '{subgroup}' not found in '{group}'. Available: {list(self.custom_selections[group].keys())}")
        
        return self.custom_selections[group][subgroup]
    
    def get_selections(self, *paths):
        """
        Retrieve multiple custom selections at once.
        
        Parameters:
        -----------
        *paths : str
            Variable number of selection paths
        
        Returns:
        --------
        tuple : AtomGroups for each path
        
        Example:
        --------
        >>> quinolone, piperazine, water = analysis.get_selections(
        ...     'CIP_parts.quinolone',
        ...     'CIP_parts.piperazine',
        ...     'solvent.water_oxygen'
        ... )
        """
        return tuple(self.get_selection(path) for path in paths)
    
    def _extract_label_from_atomgroup(self, atomgroup_or_sel, return_selection_string=False):
        """
        Extract a label from an AtomGroup or selection string.
        
        Parameters:
        -----------
        atomgroup_or_sel : AtomGroup or str
            AtomGroup object or selection string
        return_selection_string : bool
            If True, also return the selection string for reporting
        
        Returns:
        --------
        str or tuple : Label for the group, optionally with selection string
        """
        import re
        
        selection_string = None
        label = None
        
        # If it's a string (selection path), extract from it
        if isinstance(atomgroup_or_sel, str):
            if '.' in atomgroup_or_sel:
                # Custom selection path like 'CIP_parts.quinolone'
                label = atomgroup_or_sel.split('.')[1]
                # Try to get the actual selection string
                try:
                    group, subgroup = atomgroup_or_sel.split('.')
                    if group in self.custom_selections and subgroup in self.custom_selections[group]:
                        ag = self.custom_selections[group][subgroup]
                        selection_string = getattr(ag, '_selection_string', None)
                except:
                    pass
            else:
                # Try to extract from selection string - prioritize atom name over resname
                selection_string = atomgroup_or_sel
                
                # First try to get atom name (most specific)
                name_match = re.search(r'\bname\s+(\S+)', atomgroup_or_sel, re.IGNORECASE)
                if name_match:
                    label = name_match.group(1)
                else:
                    # Fall back to resname
                    resname_match = re.search(r'\bresname\s+(\S+)', atomgroup_or_sel, re.IGNORECASE)
                    if resname_match:
                        label = resname_match.group(1)
                    else:
                        label = atomgroup_or_sel[:20]
        else:
            # If it's an AtomGroup, try to get meaningful name
            try:
                # SMART LABELING: Use custom name only for multi-atom groups (3+ atom types)
                # For single-atom-type groups, use the atom name for brevity
                
                # First, check if this is a multi-atom group
                unique_atom_names = None
                if hasattr(atomgroup_or_sel, 'names') and len(atomgroup_or_sel) > 0:
                    # Only check first 100 atoms to avoid performance hit
                    sample_size = min(len(atomgroup_or_sel), 100)
                    unique_atom_names = set(atomgroup_or_sel[:sample_size].names)
                
                # PRIORITY 1: For multi-atom groups (3+), use custom name if available
                if unique_atom_names and len(unique_atom_names) >= 3:
                    atomgroup_id = id(atomgroup_or_sel)
                    if hasattr(self, '_atomgroup_to_name') and atomgroup_id in self._atomgroup_to_name:
                        label = self._atomgroup_to_name[atomgroup_id]
                    elif hasattr(atomgroup_or_sel, '_custom_name'):
                        label = atomgroup_or_sel._custom_name
                
                # PRIORITY 2: For single/dual atom groups, extract atom name directly
                if not label and unique_atom_names and len(unique_atom_names) <= 2:
                    # Use atom name(s) directly for single/dual atom groups
                    label = '_'.join(sorted(unique_atom_names))
                
                # PRIORITY 3: Try selection string if no atom names found
                if not label and hasattr(atomgroup_or_sel, '_selection_string'):
                    selection_string = atomgroup_or_sel._selection_string
                    
                    # Try to extract from selection string - prioritize atom name over resname
                    name_match = re.search(r'\bname\s+(\S+)', selection_string, re.IGNORECASE)
                    if name_match:
                        label = name_match.group(1)
                    else:
                        # Fall back to resname
                        resname_match = re.search(r'\bresname\s+(\S+)', selection_string, re.IGNORECASE)
                        if resname_match:
                            label = resname_match.group(1)
                
                # PRIORITY 4: Check residue name (fallback)
                if not label and hasattr(atomgroup_or_sel, 'resnames'):
                    # Sample a few residues instead of all (faster for large groups)
                    if len(atomgroup_or_sel) <= 100:
                        unique_resnames = set(atomgroup_or_sel.resnames)
                    else:
                        # For large groups, sample first 100 atoms only
                        unique_resnames = set(atomgroup_or_sel[:100].resnames)
                    
                    if len(unique_resnames) == 1:
                        label = list(unique_resnames)[0]
                        if not selection_string:
                            selection_string = f"resname {label}"
                
                # PRIORITY 5: Generic fallback for large groups
                if not label:
                    if unique_atom_names:
                        sorted_names = sorted(unique_atom_names)
                        label = '_'.join(sorted_names[:3]) + f'_etc{len(unique_atom_names)}atoms'
                    elif len(atomgroup_or_sel) > 100:
                        label = f"group_{len(atomgroup_or_sel)}"
                    else:
                        label = f"group_{len(atomgroup_or_sel)}"
                    
            except Exception:
                label = f"group_{len(atomgroup_or_sel)}"
        
        # Ensure we have a selection string for reporting
        if not selection_string:
            try:
                # Try to reconstruct selection string from AtomGroup properties
                if not isinstance(atomgroup_or_sel, str):
                    # Check if all atoms have the same name (common for simple ions)
                    if hasattr(atomgroup_or_sel, 'names') and len(atomgroup_or_sel) > 0:
                        unique_names = set(atomgroup_or_sel.names)
                        if len(unique_names) == 1:
                            # Single atom type - use "name XXX"
                            atom_name = list(unique_names)[0]
                            selection_string = f"name {atom_name}"
                        elif len(unique_names) <= 3:
                            # Few atom types - use "name XXX or name YYY"
                            selection_string = " or ".join([f"name {n}" for n in sorted(unique_names)])
                        else:
                            # Many atom types - use index-based selection
                            indices = ' '.join(map(str, atomgroup_or_sel.indices))
                            selection_string = f"index {indices}"
                    else:
                        # Last resort: use indices
                        indices = ' '.join(map(str, atomgroup_or_sel.indices))
                        selection_string = f"index {indices}"
                else:
                    selection_string = atomgroup_or_sel
            except:
                selection_string = "unknown selection"
        
        # Always return consistently based on return_selection_string
        if return_selection_string:
            return label, selection_string
        return label
        
    def calculate_multi_component_rdfs(self, components=None, atom_types=None):
        """
        Calculate radial distribution functions between all component pairs.
        
        Parameters:
        -----------
        components : list, optional
            List of component names to include. If None, includes all components.
        atom_types : dict, optional
            Dictionary specifying atom types for each component
        
        Returns:
        --------
        dict : RDF results for each component pair
        """
        print("Calculating multi-component RDFs...")
        
        if components is None:
            all_components = {'clay': self.clay}
            all_components.update(self.ions)
            all_components.update(self.organics)
            all_components['water'] = self.water
        else:
            all_components = {comp: getattr(self, comp) if hasattr(self, comp) 
                            else self.ions.get(comp, self.organics.get(comp)) 
                            for comp in components}
        
        rdf_results = {}
        
        for i, (comp1, atoms1) in enumerate(all_components.items()):
            for j, (comp2, atoms2) in enumerate(all_components.items()):
                if i <= j:  # Avoid duplicates
                    pair_name = f"{comp1}-{comp2}"
                    print(f"  Computing RDF for {pair_name}")
                    
                    try:
                        rdf_analysis = rdf.InterRDF(atoms1, atoms2,
                                                  nbins=self.rdf_nbins,
                                                  range=self.rdf_range)
                        rdf_analysis.run()
                        
                        rdf_results[pair_name] = {
                            'r': rdf_analysis.bins,
                            'gr': rdf_analysis.rdf,
                            'coordination_number': np.cumsum(rdf_analysis.rdf * 
                                                           rdf_analysis.bins**2 * 
                                                           4 * np.pi * 
                                                           (rdf_analysis.bins[1] - rdf_analysis.bins[0]))
                        }
                    except Exception as e:
                        print(f"    Warning: Could not calculate RDF for {pair_name}: {e}")
        
        self.rdf_results.update(rdf_results)
        return rdf_results
    
    def molecular_rdf(self, group1_sel, group2_sel, bin_width=0.05, range=(0, 15), 
                     step=1, njobs=1, center_method=None, normalize=True,
                     save_cache=True, cache_file=None, force_rerun=False,
                     store_per_atom=False):
        '''
        Calculate RDF between arbitrary molecular groups with flexible centering options.
        Supports lists for batch RDF calculations. Now includes automatic ion type handling 
        and caching support.
        
        Parameters
        ----------
        group1_sel : str or list of str
            Selection string(s) for first group. If list, calculates RDF for each selection.
        group2_sel : str or list of str
            Selection string(s) for second group. If list, calculates RDF for each selection.
        bin_width : float
            Width of RDF bins in Angstroms
        range : tuple
            (min, max) distance range for RDF
        step : int
            Trajectory frame step
        njobs : int
            Number of parallel jobs
        center_method : str or None
            'COM', 'COG', 'atom', or None (uses self.center_method)
        normalize : bool
            Whether to normalize RDF
        save_cache : bool
            Whether to save results to cache file
        cache_file : str or None
            Custom cache filename. If None, auto-generates from parameters.
            Ignored when using lists (each RDF gets its own cache).
        force_rerun : bool
            Force recalculation even if cache exists
        store_per_atom : bool, default=False
            If True, for multi-atom selections (3+ unique atom types), calculate and 
            store RDF for each individual atom in addition to the grouped RDF.
            Results stored as: 'Ob-piperazine' (grouped) + 'Ob-N13', 'Ob-N16', etc. (individual)
        
        Returns
        -------
        results : object or dict
            If both selections are strings: Returns RDF results object with 
            .bins, .rdf, .count, .edges attributes (backward compatible).
            
            If one or both selections are lists: Returns dictionary with format
            {label: rdf_results} where labels are extracted from selection strings.
        '''
        
        import hashlib
        import os
        
        # Check if either parameter is a list
        is_group1_list = isinstance(group1_sel, list)
        is_group2_list = isinstance(group2_sel, list)
        
        # If lists provided, calculate multiple RDFs and return dictionary
        if is_group1_list or is_group2_list:
            print("Batch RDF calculation mode activated")
            
            # Convert single strings to lists for uniform handling
            group1_list = group1_sel if is_group1_list else [group1_sel]
            group2_list = group2_sel if is_group2_list else [group2_sel]
            
            results_dict = {}
            total_rdfs = len(group1_list) * len(group2_list)
            
            # Auto-adjust njobs to avoid wasting workers
            actual_njobs = min(njobs, total_rdfs) if njobs > 1 else 1
            
            # Parallel execution if njobs > 1
            if actual_njobs > 1:
                # Prepare cache directory
                cache_dir = os.path.join(os.path.dirname(self.traj), '.rdf_cache')
                
                # Collect all tasks with their parameters (grouped RDFs)
                grouped_tasks = []
                per_atom_tasks = []
                
                for g1_sel in group1_list:
                    g1_label, g1_sel_str = self._extract_label_from_atomgroup(g1_sel, return_selection_string=True)
                    
                    for g2_sel in group2_list:
                        g2_label, g2_sel_str = self._extract_label_from_atomgroup(g2_sel, return_selection_string=True)
                        label = f"{g1_label}-{g2_label}"
                        
                        # Always add grouped RDF task
                        grouped_tasks.append({
                            'label': label,
                            'g1_sel_str': g1_sel_str,
                            'g2_sel_str': g2_sel_str,
                            'g1_label': g1_label,
                            'g2_label': g2_label,
                            'g1_sel': g1_sel,
                            'g2_sel': g2_sel,
                            'is_per_atom': False
                        })
                        
                        # If store_per_atom, also add per-atom tasks
                        if store_per_atom:
                            # Get the actual AtomGroup
                            if not isinstance(g2_sel, str):
                                g2_group = g2_sel
                            else:
                                g2_group = self.u.select_atoms(g2_sel_str)
                            
                            # Add per-atom task for each unique atom name
                            unique_atom_names = set(g2_group.names)
                            for atom_name in sorted(unique_atom_names):
                                # Get selection string for this atom
                                atom_sel_str = f"({g2_sel_str}) and name {atom_name}"
                                atom_label = f"{g1_label}-{atom_name}"
                                
                                per_atom_tasks.append({
                                    'label': atom_label,
                                    'g1_sel_str': g1_sel_str,
                                    'g2_sel_str': atom_sel_str,
                                    'g1_label': g1_label,
                                    'g2_label': g2_label,
                                    'parent_group': g2_label,
                                    'is_per_atom': True
                                })
                
                # Combine all tasks
                all_tasks = grouped_tasks + per_atom_tasks
                total_all_rdfs = len(all_tasks)
                
                # Re-adjust njobs for total task count and available CPUs
                available_cpus = os.cpu_count() or 1  # Fallback to 1 if None
                actual_njobs = min(njobs, total_all_rdfs, available_cpus) if njobs > 1 else 1
                
                if len(per_atom_tasks) > 0:
                    print(f"Parallel mode: Using {actual_njobs} workers for {total_all_rdfs} RDFs")
                    print(f"   ({len(grouped_tasks)} grouped + {len(per_atom_tasks)} per-atom)")
                    if actual_njobs < njobs:
                        if actual_njobs == available_cpus:
                            print(f"   ℹ Auto-scaled from njobs={njobs} to {actual_njobs} (CPU limit)")
                        else:
                            print(f"   ℹ Auto-scaled from njobs={njobs} to {actual_njobs} (task count limit)")
                else:
                    print(f"Parallel mode: Using {actual_njobs} workers for {total_all_rdfs} RDFs")
                    if actual_njobs < njobs:
                        if actual_njobs == available_cpus:
                            print(f"   ℹ Auto-scaled from njobs={njobs} to {actual_njobs} (CPU limit)")
                        else:
                            print(f"   ℹ Auto-scaled from njobs={njobs} to {actual_njobs} (task count limit)")
                
                # Submit tasks to ProcessPoolExecutor
                try:
                    with ProcessPoolExecutor(max_workers=actual_njobs) as executor:
                        # Submit all RDF calculations
                        future_to_task = {}
                        for task in all_tasks:
                            future = executor.submit(
                                _calculate_rdf_worker,
                                self.top,
                                self.traj,
                                task['g1_sel_str'],
                                task['g2_sel_str'],
                                bin_width,
                                range,
                                step,
                                center_method if center_method is not None else self.center_method,
                                normalize,
                                save_cache,
                                cache_dir,
                                force_rerun,
                                task['label']
                            )
                            future_to_task[future] = task
                        
                        # Collect results as they complete
                        completed = 0
                        for future in as_completed(future_to_task):
                            task = future_to_task[future]
                            label, rdf_result = future.result()
                            
                            # Add parent group metadata for per-atom RDFs
                            if task['is_per_atom']:
                                if not hasattr(rdf_result, '_parent_group'):
                                    rdf_result._parent_group = task['parent_group']
                            
                            results_dict[label] = rdf_result
                            
                            completed += 1
                            task_type = "per-atom" if task['is_per_atom'] else "grouped"
                            print(f"[{completed}/{total_all_rdfs}] {label} ({task_type})")
                
                except Exception as e:
                    print(f"Warning: Parallel execution failed: {e}")
                    print("  Falling back to sequential execution...")
                    actual_njobs = 1  # Fall back to sequential
            
            # Sequential execution (fallback or njobs=1)
            if actual_njobs == 1:
                print(f"Sequential mode: Processing {total_rdfs} RDFs")
                current_rdf = 0
                
                for g1_sel in group1_list:
                    g1_label, g1_sel_str = self._extract_label_from_atomgroup(g1_sel, return_selection_string=True)
                    
                    for g2_sel in group2_list:
                        g2_label, g2_sel_str = self._extract_label_from_atomgroup(g2_sel, return_selection_string=True)
                        label = f"{g1_label}-{g2_label}"
                        
                        current_rdf += 1
                        print(f"\n[{current_rdf}/{total_rdfs}] Calculating RDF: {label}")
                        print(f"  Group 1: {g1_sel_str}")
                        print(f"  Group 2: {g2_sel_str}")
                        
                        rdf_result = self.molecular_rdf(
                            g1_sel, g2_sel,
                            bin_width=bin_width,
                            range=range,
                            step=step,
                            njobs=1,
                            center_method=center_method,
                            normalize=normalize,
                            save_cache=save_cache,
                            cache_file=None,
                            force_rerun=force_rerun,
                            store_per_atom=store_per_atom
                        )
                        
                        results_dict[label] = rdf_result
                    
                    # If store_per_atom is True, check if group2 has multiple atoms
                    # and calculate individual RDFs for each atom
                    if store_per_atom:
                        # Get the actual AtomGroup
                        if not isinstance(g2_sel, str):
                            g2_group = g2_sel
                        else:
                            g2_group = self.u.select_atoms(g2_sel)
                        
                        # Check if it has 3+ unique atom types (multi-atom functional group)
                        unique_atom_names = set(g2_group.names)
                        if len(unique_atom_names) >= 3:
                            print(f"  Calculating per-atom RDFs for {g2_label} ({len(unique_atom_names)} atom types)")
                            
                            # Calculate RDF for each unique atom type
                            for atom_name in sorted(unique_atom_names):
                                # Create selection for this specific atom
                                atom_indices = [i for i, name in enumerate(g2_group.names) if name == atom_name]
                                atom_group = g2_group[atom_indices]
                                
                                # Create label for individual atom
                                atom_label = f"{g1_label}-{atom_name}"
                                
                                print(f"    → {atom_label} ({len(atom_group)} atoms)")
                                
                                # Calculate RDF for this atom
                                atom_rdf = self.molecular_rdf(
                                    g1_sel, atom_group,
                                    bin_width=bin_width,
                                    range=range,
                                    step=step,
                                    njobs=njobs,
                                    center_method=center_method,
                                    normalize=normalize,
                                    save_cache=save_cache,
                                    cache_file=None,
                                    force_rerun=force_rerun,
                                    store_per_atom=False  # Don't recurse
                                )
                                
                                # Store with metadata about parent group
                                if not hasattr(atom_rdf, '_parent_group'):
                                    atom_rdf._parent_group = g2_label
                                results_dict[atom_label] = atom_rdf
            
            print(f"\nBatch RDF calculation complete! Generated {len(results_dict)} RDFs")
            print(f"   Labels: {list(results_dict.keys())}")
            return results_dict
        
        # Original single RDF calculation (backward compatible)
        if center_method is None:
            center_method = self.center_method
        
        # Resolve AtomGroups if needed
        if not isinstance(group1_sel, str):
            # It's an AtomGroup - use it directly
            group1 = group1_sel
        else:
            group1 = self.u.select_atoms(group1_sel)
            
        if not isinstance(group2_sel, str):
            # It's an AtomGroup - use it directly  
            group2 = group2_sel
        else:
            group2 = self.u.select_atoms(group2_sel)
        
        # Generate cache filename if not provided
        if cache_file is None:
            # Create hash from parameters for unique cache filename
            param_str = f"{len(group1)}_{len(group2)}_bw{bin_width}_r{range[0]}-{range[1]}_s{step}_cm{center_method}_n{normalize}"
            param_hash = hashlib.md5(param_str.encode()).hexdigest()[:8]
            cache_file = f"rdf_cache_{param_hash}.npz"
        
        # Check for existing cache
        if save_cache and not force_rerun and os.path.exists(cache_file):
            print(f"Found existing RDF cache: {cache_file}")
            try:
                print("   Loading cached RDF results...")
                cached_data = np.load(cache_file, allow_pickle=True)
                
                # Reconstruct results object
                class RDFResults:
                    def __init__(self, bins, rdf, count, edges):
                        self.bins = bins
                        self.rdf = rdf
                        self.count = count
                        self.edges = edges
                
                results = RDFResults(
                    bins=cached_data['bins'],
                    rdf=cached_data['rdf'],
                    count=cached_data['count'],
                    edges=cached_data['edges']
                )
                
                print(f"   Loaded cached RDF successfully!")
                print(f"   RDF range: {results.bins[0]:.2f} - {results.bins[-1]:.2f} Å")
                return results
                
            except Exception as e:
                print(f"   Warning: Failed to load cache: {e}")
                print(f"   Recalculating RDF...")
        
        # Perform RDF calculation
        if len(group1) == 0 or len(group2) == 0:
            raise ValueError("One or both atom groups are empty")
        
        print(f"  Starting RDF calculation: {len(group1)} × {len(group2)} atoms")
        nbins = int((range[1] - range[0]) / bin_width)
        print(f"  Using {nbins} bins, method: {center_method}")
        
        # Use different calculation methods based on center_method
        if center_method in ['COM', 'COG']:
            # Use center-based RDF calculation
            print(f"  Using custom center-based RDF calculation")
            results = self._rdf_with_centers(group1, group2, nbins, range, step, 
                                            njobs, center_method, normalize)
        else:
            # Use standard InterRDF calculation
            print(f"  Initializing MDAnalysis InterRDF...")
            rdf_analysis = InterRDF(group1, group2, nbins=nbins, range=range, 
                          norm='rdf' if normalize else 'none', verbose=True)
            print(f"  ▶Running InterRDF.run(step={step}, njobs={njobs})...")
            
            # Run with multiprocessing support and fallback
            # Note: InterRDF does not support parallel processing in any MDAnalysis version
            # The njobs parameter is accepted but ignored, and the fallback ensures compatibility
            if njobs == 1:
                rdf_analysis.run(step=step)
            else:
                try:
                    rdf_analysis.run(step=step, njobs=njobs)
                except Exception as e:
                    print(f"  Warning: Multiprocessing not supported by InterRDF - using single thread")
                    rdf_analysis.run(step=step)
            
            print(f"  InterRDF calculation complete!")
            results = rdf_analysis.results
        
        # Save to cache if requested
        if save_cache:
            print(f"\nSaving RDF to cache: {cache_file}")
            try:
                np.savez(cache_file,
                        bins=results.bins,
                        rdf=results.rdf,
                        count=results.count,
                        edges=results.edges,
                        # Metadata
                        bin_width=bin_width,
                        range=range,
                        step=step,
                        center_method=center_method,
                        normalize=normalize)
                print(f"   Cache saved successfully!")
                print(f"   File: {cache_file}")
            except Exception as e:
                print(f"   Warning: Failed to save cache: {e}")
                print(f"   Continuing without cache...")
        
        return results
    
    def _rdf_with_centers(self, group1, group2, nbins, range_rdf, step, njobs, center_method, normalize):
        '''
        Calculate RDF using molecular centers (COM or COG).
        
        Treats group1 as ONE molecular entity (single center point).
        Calculates distances from that center to all group2 atoms.
        '''
        
        from scipy.spatial import distance as scipy_distance
        from tqdm import tqdm
        
        print(f"\nCalculating {center_method}-based RDF:")
        print(f"  Group1: {len(group1)} atoms -> 1 center point")
        print(f"  Group2: {len(group2)} atoms")
        
        # Initialize RDF calculation
        dr = (range_rdf[1] - range_rdf[0]) / nbins
        bins = np.linspace(range_rdf[0], range_rdf[1], nbins + 1)
        bin_centers = 0.5 * (bins[1:] + bins[:-1])
        rdf_hist = np.zeros(nbins)
        n_frames = 0
        
        # Get box dimensions for volume (assuming orthorhombic box)
        box_vol = np.prod(self.u.dimensions[:3])
        
        # Calculate number density of group2
        n_group2 = len(group2)
        number_density = n_group2 / box_vol
        
        print(f"  Processing trajectory (step={step})...")
        
        # Calculate RDF over trajectory
        for ts in tqdm(self.u.trajectory[::step], desc="Computing RDF"):
            # Calculate center for group1 (single point)
            if center_method == 'COM':
                center1 = group1.center_of_mass().reshape(1, 3)
            else:  # COG
                center1 = group1.center_of_geometry().reshape(1, 3)
            
            # Get positions for group2 (all atoms)
            positions2 = group2.positions
            
            # Calculate distances from group1 center to all group2 atoms
            distances_array = scipy_distance.cdist(center1, positions2, metric='euclidean').flatten()
            
            # Bin the distances
            hist, _ = np.histogram(distances_array, bins=bins)
            rdf_hist += hist
            n_frames += 1
        
        # Normalize the RDF
        if normalize:
            # Calculate shell volumes
            shell_volumes = (4.0/3.0) * np.pi * (bins[1:]**3 - bins[:-1]**3)
            
            # Normalize: g(r) = (histogram) / (n_frames * number_density * shell_volume)
            rdf = rdf_hist / (n_frames * number_density * shell_volumes)
        else:
            rdf = rdf_hist / n_frames
        
        # Create results object matching InterRDF format
        class RDFResults:
            def __init__(self, bins, rdf, hist, edges):
                self.bins = bins
                self.rdf = rdf
                self.count = hist
                self.edges = edges
        
        results = RDFResults(bin_centers, rdf, rdf_hist, bins)
        
        print(f"Complete! Processed {n_frames} frames")
        print(f"  First peak: {bin_centers[np.argmax(rdf[:50])]:.2f} Å (g(r)={np.max(rdf[:50]):.3f})")
        
        return results
    
    def analyze_competitive_adsorption(self, target_sel, ion_types=None, organic_parts=None,
                                       distance_cutoff=None, save_cache=True, cache_file=None, 
                                       force_rerun=False, step=1, store_per_atom_organics=False,
                                       njobs=1):
        """
        Analyze competitive adsorption with distance-range categorization.
        
        Counts how many ions/atoms fall into each distance range (CIP, SIP, DSIP, etc.)
        relative to target surface atoms. Supports multiple separate targets for comparison.
        
        Parameters:
        -----------
        target_sel : AtomGroup, list of AtomGroups, or dict of AtomGroups
            Clay surface atoms to measure distances to. Can be:
            - Single AtomGroup: e.g., octahedral_hydroxyl
            - List: [octahedral_mg, octahedral_hydroxyl] - analyzed separately
            - Dict: {'Mgo': octahedral_mg, 'OH': octahedral_hydroxyl} - with custom names
        ion_types : list of str, optional
            Ion names to analyze (e.g., ['Na', 'Mg']). If None, analyzes all ions in self.ions.
        organic_parts : dict, optional
            Dictionary of organic parts to analyze: {'part_name': AtomGroup}.
            Example: {'quinolone': quinolone_atoms, 'piperazine': piperazine_atoms}
            If None, SKIPS organic analysis (changed from previous behavior).
        distance_cutoff : dict
            Distance ranges with labels. Format:
            {'CIP': '3', 'SIP': '3-6', 'DSIP': '6-9'}
            where '3' means 0-3 Å, '3-6' means 3-6 Å, etc.
        save_cache : bool, default=True
            Whether to save results to cache file
        cache_file : str, optional
            Custom cache filename. If None, auto-generates.
        force_rerun : bool, default=False
            Force recalculation even if cache exists
        step : int, default=1
            Trajectory frame step
        store_per_atom_organics : bool, default=False
            If True, stores per-atom data for organic molecules (e.g., O1, O3, C2 separately).
            If False, aggregates all atoms in each organic moiety.
            Useful for understanding which specific atoms drive binding interactions.
        njobs : int, default=1
            Number of parallel workers for trajectory processing.
            If njobs > 1, splits frames across multiple processes.
            Use njobs=-1 to use all available CPU cores.
            Recommended for large trajectories (>1000 frames).
        
        Returns:
        --------
        dict : Competitive adsorption results with structure:
            {
                'ions': {
                    'Na': {
                        'Ohmg': {'CIP': {...}, 'SIP': {...}},
                        'Mgo': {'CIP': {...}, 'SIP': {...}}
                    },
                    'Mg': {...}
                },
                'organics': {
                    'quinolone': {
                        'Ohmg': {'CIP': {...}, 'SIP': {...}},
                        'Mgo': {'CIP': {...}, 'SIP': {...}}
                    }
                }
            }
            Each range contains: {'mean': float, 'std': float, 'time_series': array}
            
            If store_per_atom_organics=True, organic structure changes to:
            'organics': {
                'quinolone': {
                    'Ohmg': {
                        'CIP': {
                            'O1': {'mean': ..., 'std': ..., 'time_series': ...},
                            'C2': {'mean': ..., 'std': ..., 'time_series': ...}
                        }
                    }
                }
            }
        
        Example:
        --------
        >>> # Multiple targets analyzed separately
        >>> results = analysis.analyze_competitive_adsorption(
        ...     target_sel=[octahedral_mg, octahedral_hydroxyl],
        ...     ion_types=['Na', 'Mg'],
        ...     organic_parts={'quinolone': quinolone, 'carboxylic_acid': carboxylic_acid},
        ...     distance_cutoff={'CIP': '3', 'SIP': '3-6', 'DSIP': '6-9'}
        ... )
        >>> # Access: results['ions']['Na']['Ohmg']['CIP']['mean']
        >>> 
        >>> # Skip organics (new default behavior)
        >>> results = analysis.analyze_competitive_adsorption(
        ...     target_sel=surface_oxygen,
        ...     ion_types=['Na', 'Mg'],
        ...     distance_cutoff={'CIP': '3', 'SIP': '3-6'}
        ... )  # organic_parts=None skips organics
        """
        from tqdm import tqdm
        import hashlib
        
        print("="*60)
        print("Analyzing Competitive Adsorption with Distance Ranges")
        print("="*60)
        
        # Validate distance_cutoff
        if distance_cutoff is None:
            raise ValueError("distance_cutoff dictionary is required. Example: {'CIP': '3', 'SIP': '3-6'}")
        
        # Process target_sel into target_dict {name: AtomGroup}
        if isinstance(target_sel, dict):
            # Already a dict with custom names
            target_dict = target_sel
            print(f"  Analyzing {len(target_dict)} separate targets (dict provided)")
        elif isinstance(target_sel, list):
            # List of AtomGroups - generate names from atom types
            target_dict = {}
            for i, target_atoms in enumerate(target_sel):
                # Try to extract meaningful name from atom names
                target_name = self._extract_label_from_atomgroup(target_atoms)
                target_dict[target_name] = target_atoms
            print(f"  Analyzing {len(target_dict)} separate targets (list provided)")
        else:
            # Single AtomGroup - extract name
            target_name = self._extract_label_from_atomgroup(target_sel)
            target_dict = {target_name: target_sel}
            print(f"  Analyzing 1 target: {target_name}")
        
        # Print target details
        for target_name, target_atoms in target_dict.items():
            print(f"    {target_name}: {len(target_atoms)} atoms")
        
        # Parse distance ranges
        distance_ranges = {}
        for label, range_str in distance_cutoff.items():
            if '-' in range_str:
                # Range like '3-6'
                parts = range_str.split('-')
                min_dist = float(parts[0])
                max_dist = float(parts[1])
            else:
                # Single value like '3' means 0-3
                min_dist = 0.0
                max_dist = float(range_str)
            distance_ranges[label] = (min_dist, max_dist)
            print(f"  {label}: {min_dist:.1f} - {max_dist:.1f} Å")
        
        # Determine which ions to analyze
        if ion_types is None:
            # Skip ions (only analyze what's explicitly requested)
            ion_types = []
            print(f"  Skipping ions (ion_types=None)")
        else:
            print(f"  Analyzing ions: {ion_types}")
        
        # Determine which organics to analyze
        if organic_parts is None:
            # Skip organics (only analyze what's explicitly requested)
            organic_parts = {}
            print(f"  Skipping organics (organic_parts=None)")
        else:
            print(f"  Analyzing organic parts: {list(organic_parts.keys())}")
        
        # Generate cache filenames for ions and organics separately
        if cache_file is None:
            total_target_atoms = sum(len(atoms) for atoms in target_dict.values())
            target_str = '-'.join(target_dict.keys())
            
            # Separate cache for ions
            if ion_types:
                ion_param_str = f"comp_ads_ions_{total_target_atoms}_{target_str}_{'-'.join(ion_types)}_s{step}"
                ion_hash = hashlib.md5(ion_param_str.encode()).hexdigest()[:8]
                ion_cache_file = f"competitive_adsorption_ions_{ion_hash}.npz"
            else:
                ion_cache_file = None
            
            # Separate cache for organics (include per-atom flag)
            if organic_parts:
                org_str = '-'.join(organic_parts.keys())
                per_atom_str = "per_atom" if store_per_atom_organics else "aggregate"
                org_param_str = f"comp_ads_org_{total_target_atoms}_{target_str}_{org_str}_{per_atom_str}_s{step}"
                org_hash = hashlib.md5(org_param_str.encode()).hexdigest()[:8]
                org_cache_file = f"competitive_adsorption_org_{org_hash}.npz"
            else:
                org_cache_file = None
        else:
            # User provided custom cache file - use it for both
            ion_cache_file = cache_file if ion_types else None
            org_cache_file = cache_file if organic_parts else None
        
        # Initialize results structure
        results = {
            'ions': {},
            'organics': {},
            'metadata': {
                'distance_ranges': distance_ranges,
                'targets': {name: len(atoms) for name, atoms in target_dict.items()},
                'n_frames': 0
            }
        }
        
        # Load existing ion cache if available
        ion_cached = False
        if save_cache and not force_rerun and ion_cache_file and os.path.exists(ion_cache_file):
            print(f"\nFound existing ion cache: {ion_cache_file}")
            try:
                print("   Loading cached ion results...")
                cached_data = np.load(ion_cache_file, allow_pickle=True)
                cached_results = cached_data['results'].item()
                results['ions'] = cached_results.get('ions', {})
                if 'metadata' in cached_results:
                    results['metadata']['n_frames'] = cached_results['metadata'].get('n_frames', 0)
                print(f"   Loaded {len(results['ions'])} ion types from cache")
                ion_cached = True
            except Exception as e:
                print(f"   Warning: Failed to load ion cache: {e}")
                results['ions'] = {}
        
        # Load existing organic cache if available
        org_cached = False
        if save_cache and not force_rerun and org_cache_file and os.path.exists(org_cache_file):
            print(f"\nFound existing organic cache: {org_cache_file}")
            try:
                print("   Loading cached organic results...")
                cached_data = np.load(org_cache_file, allow_pickle=True)
                cached_results = cached_data['results'].item()
                results['organics'] = cached_results.get('organics', {})
                if 'metadata' in cached_results and results['metadata']['n_frames'] == 0:
                    results['metadata']['n_frames'] = cached_results['metadata'].get('n_frames', 0)
                print(f"   Loaded {len(results['organics'])} organic parts from cache")
                org_cached = True
            except Exception as e:
                print(f"   Warning: Failed to load organic cache: {e}")
                results['organics'] = {}
        
        # If both are cached, return merged results
        if ion_cached and org_cached:
            print(f"\nBoth ions and organics loaded from cache - returning merged results")
            self.results['competitive_adsorption'] = results
            return results
        
        # If ions are cached and no organics requested, return ion results
        if ion_cached and not organic_parts:
            print(f"\nIon data loaded from cache, no organics requested - returning results")
            self.results['competitive_adsorption'] = results
            return results
        
        # If organics are cached and no ions requested, return organic results
        if org_cached and not ion_types:
            print(f"\nOrganic data loaded from cache, no ions requested - returning results")
            self.results['competitive_adsorption'] = results
            return results
        
        # If only analyzing ions and they're cached, just need organics
        if ion_types and ion_cached and organic_parts:
            print(f"\nIon data loaded from cache, will calculate organics only")
            ion_types = []  # Skip ion calculation
        
        # If only analyzing organics and they're cached, just need ions
        if organic_parts and org_cached and ion_types:
            print(f"\nOrganic data loaded from cache, will calculate ions only")
            organic_parts = {}  # Skip organic calculation
        
        # Initialize storage for each ion type (ion -> target -> range)
        # Only initialize as lists if we need to calculate (not if already cached as dicts)
        for ion_name in ion_types:
            if ion_name not in self.ions:
                print(f"  Warning: Ion '{ion_name}' not found in self.ions")
                continue
            if ion_name not in results['ions']:
                # New ion - create structure
                results['ions'][ion_name] = {}
                for target_name in target_dict.keys():
                    results['ions'][ion_name][target_name] = {label: [] for label in distance_ranges.keys()}
            else:
                # Ion exists from cache - check if we need to reinitialize for calculation
                for target_name in target_dict.keys():
                    if target_name not in results['ions'][ion_name]:
                        results['ions'][ion_name][target_name] = {label: [] for label in distance_ranges.keys()}
                    else:
                        # Check if data is in dict format (cached) - convert to list for recalculation
                        for label in distance_ranges.keys():
                            if label in results['ions'][ion_name][target_name]:
                                data = results['ions'][ion_name][target_name][label]
                                if isinstance(data, dict):
                                    # Cached data - reinitialize as list for new calculation
                                    results['ions'][ion_name][target_name][label] = []
        
        # Initialize storage for each organic part (organic -> target -> range -> [atom])
        for org_name in organic_parts.keys():
            if org_name not in results['organics']:
                # New organic - create structure
                results['organics'][org_name] = {}
                for target_name in target_dict.keys():
                    if store_per_atom_organics:
                        # Per-atom: organic -> target -> range -> atom -> list
                        results['organics'][org_name][target_name] = {label: {} for label in distance_ranges.keys()}
                    else:
                        # Aggregated: organic -> target -> range -> list
                        results['organics'][org_name][target_name] = {label: [] for label in distance_ranges.keys()}
            else:
                # Organic exists from cache - check if we need to reinitialize
                for target_name in target_dict.keys():
                    if target_name not in results['organics'][org_name]:
                        if store_per_atom_organics:
                            results['organics'][org_name][target_name] = {label: {} for label in distance_ranges.keys()}
                        else:
                            results['organics'][org_name][target_name] = {label: [] for label in distance_ranges.keys()}
                    else:
                        # Check if data is in dict format (cached) - convert to list/dict for recalculation
                        for label in distance_ranges.keys():
                            if label in results['organics'][org_name][target_name]:
                                data = results['organics'][org_name][target_name][label]
                                if isinstance(data, dict) and not store_per_atom_organics:
                                    # Cached aggregated data - reinitialize as list for new calculation
                                    results['organics'][org_name][target_name][label] = []
                                elif isinstance(data, dict) and store_per_atom_organics:
                                    # Might be per-atom cache - check if has 'mean' key (cached stats) or atom names
                                    if data and len(data) > 0:
                                        first_value = list(data.values())[0]
                                        if isinstance(first_value, dict) and 'mean' in first_value:
                                            # Cached per-atom stats - reinitialize as dict of lists
                                            results['organics'][org_name][target_name][label] = {}
                                elif isinstance(data, list) and store_per_atom_organics:
                                    # Cached aggregated but now want per-atom - reinitialize
                                    results['organics'][org_name][target_name][label] = {}
        
        # Check if we need to process trajectory at all
        need_calculation = bool(ion_types) or bool(organic_parts)
        
        if not need_calculation:
            print(f"\nAll requested data loaded from cache - no calculation needed")
            self.results['competitive_adsorption'] = results
            return results
        
        # Determine actual number of workers
        total_frames = len(self.u.trajectory[::step])
        if njobs == -1:
            import multiprocessing
            actual_njobs = multiprocessing.cpu_count()
        else:
            actual_njobs = min(njobs, total_frames) if njobs > 1 else 1
        
        # Process trajectory
        if actual_njobs > 1:
            print(f"\nParallel mode: Using {actual_njobs} workers for {total_frames} frames")
            
            # Prepare selection strings for workers
            target_sel_dict = {}
            for target_name, target_atoms in target_dict.items():
                # Create selection string from atom indices
                indices_str = ' '.join(map(str, target_atoms.indices))
                target_sel_dict[target_name] = f"index {indices_str}"
            
            ion_sel_dict = {}
            for ion_name in ion_types:
                if ion_name in self.ions:
                    indices_str = ' '.join(map(str, self.ions[ion_name].indices))
                    ion_sel_dict[ion_name] = f"index {indices_str}"
            
            organic_sel_dict = {}
            for org_name, org_atoms in organic_parts.items():
                indices_str = ' '.join(map(str, org_atoms.indices))
                organic_sel_dict[org_name] = f"index {indices_str}"
            
            # Split frames into chunks for each worker
            frames = list(range(0, len(self.u.trajectory), step))
            chunk_size = len(frames) // actual_njobs
            frame_chunks = []
            
            for i in range(actual_njobs):
                start_idx = i * chunk_size
                if i == actual_njobs - 1:
                    # Last worker gets remaining frames
                    end_idx = len(frames)
                else:
                    end_idx = (i + 1) * chunk_size
                
                start_frame = frames[start_idx]
                end_frame = frames[end_idx - 1] + step if end_idx < len(frames) else len(self.u.trajectory)
                frame_chunks.append((start_frame, end_frame, step))
            
            # Submit tasks to ProcessPoolExecutor
            try:
                from concurrent.futures import ProcessPoolExecutor, as_completed
                
                with ProcessPoolExecutor(max_workers=actual_njobs) as executor:
                    futures = []
                    for chunk_idx, frame_range in enumerate(frame_chunks):
                        future = executor.submit(
                            _calculate_competitive_adsorption_worker,
                            self.top,
                            self.traj,
                            frame_range,
                            target_sel_dict,
                            ion_sel_dict,
                            organic_sel_dict,
                            distance_ranges,
                            store_per_atom_organics
                        )
                        futures.append(future)
                    
                    # Collect results from workers
                    worker_results = []
                    for future in as_completed(futures):
                        worker_result = future.result()
                        worker_results.append(worker_result)
                        print(f"  Worker completed ({len(worker_results)}/{actual_njobs})")
                
                # Merge results from all workers
                print("\n  Merging results from workers...")
                for worker_result in worker_results:
                    # Merge ion results
                    for ion_name in worker_result['ions']:
                        for target_name in worker_result['ions'][ion_name]:
                            for label in worker_result['ions'][ion_name][target_name]:
                                results['ions'][ion_name][target_name][label].extend(
                                    worker_result['ions'][ion_name][target_name][label]
                                )
                    
                    # Merge organic results
                    for org_name in worker_result['organics']:
                        for target_name in worker_result['organics'][org_name]:
                            for label in worker_result['organics'][org_name][target_name]:
                                if store_per_atom_organics:
                                    # Merge per-atom data
                                    for atom_name in worker_result['organics'][org_name][target_name][label]:
                                        if atom_name not in results['organics'][org_name][target_name][label]:
                                            results['organics'][org_name][target_name][label][atom_name] = []
                                        results['organics'][org_name][target_name][label][atom_name].extend(
                                            worker_result['organics'][org_name][target_name][label][atom_name]
                                        )
                                else:
                                    # Merge aggregated data
                                    results['organics'][org_name][target_name][label].extend(
                                        worker_result['organics'][org_name][target_name][label]
                                    )
                
                n_frames = total_frames
                
            except Exception as e:
                print(f"\nWarning: Parallel execution failed: {e}")
                print("  Falling back to sequential mode...")
                actual_njobs = 1
        
        # Sequential execution (fallback or njobs=1)
        if actual_njobs == 1:
            print(f"\nSequential mode: Processing {total_frames} frames (step={step})...")
            n_frames = 0
            
            for ts in tqdm(self.u.trajectory[::step], desc="Computing distances"):
                # Loop over each target separately
                for target_name, target_atoms in target_dict.items():
                    target_positions = target_atoms.positions
                    
                    # Analyze ions for this target
                    for ion_name in ion_types:
                        if ion_name not in self.ions:
                            continue
                            
                        ion_atoms = self.ions[ion_name]
                        if len(ion_atoms) == 0:
                            continue
                        
                        ion_positions = ion_atoms.positions
                        
                        # Calculate minimum distance from each ion to any atom in THIS target
                        distances_matrix = mda_distance_array(ion_positions, target_positions, box=ts.dimensions)
                        min_distances = np.min(distances_matrix, axis=1)  # Min distance per ion
                        
                        # Count ions in each distance range for this target
                        for label, (min_dist, max_dist) in distance_ranges.items():
                            count = np.sum((min_distances >= min_dist) & (min_distances < max_dist))
                            results['ions'][ion_name][target_name][label].append(count)
                    
                    # Analyze organics for this target
                    for org_name, org_atoms in organic_parts.items():
                        if len(org_atoms) == 0:
                            continue
                        
                        org_positions = org_atoms.positions
                        
                        # Calculate minimum distance from each organic atom to any atom in THIS target
                        distances_matrix = mda_distance_array(org_positions, target_positions, box=ts.dimensions)
                        min_distances = np.min(distances_matrix, axis=1)  # Min distance per atom
                        
                        if store_per_atom_organics:
                            # Store per-atom data
                            for atom_idx, (atom, min_dist) in enumerate(zip(org_atoms, min_distances)):
                                atom_name = atom.name
                                
                                # Count this atom in appropriate distance range
                                for label, (range_min, range_max) in distance_ranges.items():
                                    # Initialize atom entry if first time seeing it
                                    if atom_name not in results['organics'][org_name][target_name][label]:
                                        results['organics'][org_name][target_name][label][atom_name] = []
                                    
                                    # Check if this atom is in range (1 if yes, 0 if no)
                                    in_range = 1 if (min_dist >= range_min and min_dist < range_max) else 0
                                    results['organics'][org_name][target_name][label][atom_name].append(in_range)
                        else:
                            # Aggregate all atoms (original behavior)
                            for label, (min_dist, max_dist) in distance_ranges.items():
                                count = np.sum((min_distances >= min_dist) & (min_distances < max_dist))
                                results['organics'][org_name][target_name][label].append(count)
                
                n_frames += 1
        
        results['metadata']['n_frames'] = max(n_frames, results['metadata']['n_frames'])
        
        # Calculate statistics (mean, std, time_series)
        print("\n  Calculating statistics...")
        
        # Ion statistics: ion -> target -> range (only for newly calculated data)
        for ion_name in results['ions'].keys():
            for target_name in results['ions'][ion_name].keys():
                for label in distance_ranges.keys():
                    # Check if this is raw list data (newly calculated) or dict (cached)
                    data = results['ions'][ion_name][target_name][label]
                    if isinstance(data, list):
                        time_series = np.array(data)
                        results['ions'][ion_name][target_name][label] = {
                            'mean': np.mean(time_series),
                            'std': np.std(time_series),
                            'time_series': time_series
                        }
                    # If it's already a dict, it was loaded from cache - skip
        
        # Organic statistics: organic -> target -> range (only for newly calculated data)
        for org_name in results['organics'].keys():
            for target_name in results['organics'][org_name].keys():
                for label in distance_ranges.keys():
                    data = results['organics'][org_name][target_name][label]
                    
                    if store_per_atom_organics and isinstance(data, dict):
                        # Per-atom mode: process each atom
                        for atom_name in list(data.keys()):
                            atom_data = data[atom_name]
                            if isinstance(atom_data, list) and len(atom_data) > 0:
                                time_series = np.array(atom_data)
                                results['organics'][org_name][target_name][label][atom_name] = {
                                    'mean': np.mean(time_series),
                                    'std': np.std(time_series),
                                    'time_series': time_series
                                }
                    elif isinstance(data, list) and len(data) > 0:
                        # Aggregated mode: original behavior
                        time_series = np.array(data)
                        results['organics'][org_name][target_name][label] = {
                            'mean': np.mean(time_series),
                            'std': np.std(time_series),
                            'time_series': time_series
                        }
                    # If it's already a dict with 'mean' key, it was loaded from cache - skip
        
        # Save to cache if requested (save ions and organics separately)
        if save_cache:
            # Save ion cache if we have ion data
            if ion_cache_file and results['ions']:
                print(f"\nSaving ion results to cache: {ion_cache_file}")
                try:
                    ion_results = {
                        'ions': results['ions'],
                        'metadata': results['metadata']
                    }
                    np.savez(ion_cache_file, results=ion_results)
                    print(f"   Ion cache saved successfully!")
                except Exception as e:
                    print(f"   Warning: Failed to save ion cache: {e}")
            
            # Save organic cache if we have organic data
            if org_cache_file and results['organics']:
                print(f"\nSaving organic results to cache: {org_cache_file}")
                try:
                    org_results = {
                        'organics': results['organics'],
                        'metadata': results['metadata']
                    }
                    np.savez(org_cache_file, results=org_results)
                    print(f"   Organic cache saved successfully!")
                except Exception as e:
                    print(f"   Warning: Failed to save organic cache: {e}")
        
        # Print summary
        print("\n" + "="*80)
        print("SUMMARY: Competitive Adsorption Results")
        print("="*80)
        
        # Print IONS table
        if results['ions']:
            print("\nIONS:")
            # Collect all data for table
            ion_data = []
            for ion_name in sorted(results['ions'].keys()):
                for target_name in sorted(results['ions'][ion_name].keys()):
                    row = [ion_name, target_name]
                    for label in distance_ranges.keys():
                        mean_val = results['ions'][ion_name][target_name][label]['mean']
                        std_val = results['ions'][ion_name][target_name][label]['std']
                        row.append(f"{mean_val:.2f} ± {std_val:.2f}")
                    ion_data.append(row)
            
            # Print table
            if ion_data:
                # Header
                header = ["Ion", "Target"] + list(distance_ranges.keys())
                col_widths = [max(8, max(len(str(row[i])) for row in [header] + ion_data)) 
                             for i in range(len(header))]
                
                # Print header
                header_str = "  " + " | ".join(f"{header[i]:<{col_widths[i]}}" for i in range(len(header)))
                print(header_str)
                print("  " + "-" * (sum(col_widths) + 3 * (len(header) - 1)))
                
                # Print rows
                for row in ion_data:
                    row_str = "  " + " | ".join(f"{str(row[i]):<{col_widths[i]}}" for i in range(len(row)))
                    print(row_str)
        
        # Print ORGANICS table
        if results['organics']:
            print("\nORGANICS:")
            
            # Check if data is per-atom or aggregated by examining first entry
            first_org = list(results['organics'].keys())[0]
            first_target = list(results['organics'][first_org].keys())[0]
            first_label = list(results['organics'][first_org][first_target].keys())[0]
            first_data = results['organics'][first_org][first_target][first_label]
            
            # Check if per-atom: dict without 'mean' key directly, or dict with atom names as keys
            is_per_atom = isinstance(first_data, dict) and 'mean' not in first_data
            
            if is_per_atom:
                print("  (Per-Atom Analysis)")
                # For per-atom, show each atom separately
                for org_name in sorted(results['organics'].keys()):
                    print(f"\n  {org_name.upper()}:")
                    for target_name in sorted(results['organics'][org_name].keys()):
                        print(f"    Target: {target_name}")
                        
                        # Get all unique atoms across all distance ranges for this org-target pair
                        all_atoms = set()
                        for label in distance_ranges.keys():
                            all_atoms.update(results['organics'][org_name][target_name][label].keys())
                        all_atoms = sorted(all_atoms)
                        
                        # Build table data
                        atom_data = []
                        for atom_name in all_atoms:
                            row = [atom_name]
                            for label in distance_ranges.keys():
                                if atom_name in results['organics'][org_name][target_name][label]:
                                    stats = results['organics'][org_name][target_name][label][atom_name]
                                    row.append(f"{stats['mean']:.2f} ± {stats['std']:.2f}")
                                else:
                                    row.append("N/A")
                            atom_data.append(row)
                        
                        # Print table
                        if atom_data:
                            header = ["Atom"] + list(distance_ranges.keys())
                            col_widths = [max(8, max(len(str(row[i])) for row in [header] + atom_data)) 
                                         for i in range(len(header))]
                            
                            # Print header
                            header_str = "      " + " | ".join(f"{header[i]:<{col_widths[i]}}" for i in range(len(header)))
                            print(header_str)
                            print("      " + "-" * (sum(col_widths) + 3 * (len(header) - 1)))
                            
                            # Print rows
                            for row in atom_data:
                                row_str = "      " + " | ".join(f"{str(row[i]):<{col_widths[i]}}" for i in range(len(row)))
                                print(row_str)
                        print()
            else:
                # Aggregated data: original table format
                org_data = []
                for org_name in sorted(results['organics'].keys()):
                    for target_name in sorted(results['organics'][org_name].keys()):
                        row = [org_name, target_name]
                        for label in distance_ranges.keys():
                            data = results['organics'][org_name][target_name][label]
                            # Safety check: make sure this is aggregated data with 'mean' key
                            if isinstance(data, dict) and 'mean' in data:
                                mean_val = data['mean']
                                std_val = data['std']
                                row.append(f"{mean_val:.2f} ± {std_val:.2f}")
                            else:
                                # Shouldn't happen, but handle gracefully
                                row.append("N/A")
                        org_data.append(row)
                
                # Print table
                if org_data:
                    # Header
                    header = ["Organic", "Target"] + list(distance_ranges.keys())
                    col_widths = [max(15, max(len(str(row[i])) for row in [header] + org_data)) 
                                 for i in range(len(header))]
                    
                    # Print header
                    header_str = "  " + " | ".join(f"{header[i]:<{col_widths[i]}}" for i in range(len(header)))
                    print(header_str)
                    print("  " + "-" * (sum(col_widths) + 3 * (len(header) - 1)))
                    
                    # Print rows
                    for row in org_data:
                        row_str = "  " + " | ".join(f"{str(row[i]):<{col_widths[i]}}" for i in range(len(row)))
                        print(row_str)
        
        print("\n" + "="*80)
        
        # Merge results with existing data instead of replacing
        if 'competitive_adsorption' in self.results:
            existing = self.results['competitive_adsorption']
            
            # Merge ions: update only the ions that were analyzed this run
            for ion_name in results['ions'].keys():
                if ion_name not in existing['ions']:
                    existing['ions'][ion_name] = {}
                existing['ions'][ion_name].update(results['ions'][ion_name])
            
            # Merge organics: update only the organics that were analyzed this run
            for org_name in results['organics'].keys():
                if org_name not in existing['organics']:
                    existing['organics'][org_name] = {}
                existing['organics'][org_name].update(results['organics'][org_name])
            
            # Update metadata (keep max frame count)
            existing['metadata']['n_frames'] = max(
                existing['metadata'].get('n_frames', 0),
                results['metadata']['n_frames']
            )
            existing['metadata']['distance_ranges'] = results['metadata']['distance_ranges']
            # Update timestamp if present (may not exist in older cached data)
            if 'last_updated' in results['metadata']:
                existing['metadata']['last_updated'] = results['metadata']['last_updated']
        else:
            # First time running - just store results directly
            self.results['competitive_adsorption'] = results
        
        return self.results['competitive_adsorption']
    
    def analyze_organic_conformations(self):
        """
        Analyze organic molecule conformations and orientations.
        
        Returns:
        --------
        dict : Organic conformation analysis results
        """
        print("Analyzing organic conformations...")
        
        results = {}
        
        for org_name, org_atoms in self.organics.items():
            if len(org_atoms) == 0:
                continue
                
            print(f"  Analyzing {org_name} conformations")
            
            # Get bonds/angles if topology information is available
            try:
                # Calculate radius of gyration
                rg_values = []
                # Calculate aspect ratios
                aspect_ratios = []
                # Calculate principal axes
                principal_axes = []
                
                for ts in self.u.trajectory:
                    positions = org_atoms.positions
                    
                    # Radius of gyration
                    center_of_mass = np.mean(positions, axis=0)
                    rg = np.sqrt(np.mean(np.sum((positions - center_of_mass)**2, axis=1)))
                    rg_values.append(rg)
                    
                    # Principal component analysis for shape
                    centered_positions = positions - center_of_mass
                    cov_matrix = np.cov(centered_positions.T)
                    eigenvals, eigenvecs = np.linalg.eig(cov_matrix)
                    eigenvals = np.sort(eigenvals)[::-1]  # Sort in descending order
                    
                    # Aspect ratio (largest/smallest eigenvalue)
                    if eigenvals[-1] > 0:
                        aspect_ratio = eigenvals[0] / eigenvals[-1]
                        aspect_ratios.append(aspect_ratio)
                    
                    principal_axes.append(eigenvecs)
                
                results[org_name] = {
                    'radius_of_gyration': {
                        'mean': np.mean(rg_values),
                        'std': np.std(rg_values),
                        'time_series': np.array(rg_values)
                    },
                    'aspect_ratio': {
                        'mean': np.mean(aspect_ratios),
                        'std': np.std(aspect_ratios),
                        'time_series': np.array(aspect_ratios)
                    },
                    'principal_axes': np.array(principal_axes)
                }
                
            except Exception as e:
                print(f"    Warning: Could not analyze {org_name} conformations: {e}")
        
        self.results['organic_conformations'] = results
        return results
    
    def analyze_three_component_bridges(self, bridge_cutoff=4.0):
        """
        Analyze three-component bridges (clay-ion-organic, clay-water-ion, etc.).
        
        Parameters:
        -----------
        bridge_cutoff : float
            Maximum distance for bridge formation (Angstrom)
        
        Returns:
        --------
        dict : Bridge analysis results
        """
        print("Analyzing three-component bridges...")
        
        bridge_types = {
            'clay-ion-organic': [],
            'clay-water-ion': [],
            'clay-water-organic': [],
            'ion-water-organic': []
        }
        
        for ts in self.u.trajectory:
            frame_bridges = {key: 0 for key in bridge_types.keys()}
            
            # Clay-ion-organic bridges
            for ion_name, ion_atoms in self.ions.items():
                for org_name, org_atoms in self.organics.items():
                    if len(ion_atoms) > 0 and len(org_atoms) > 0:
                        # Find ions near clay
                        ion_clay_dist = cdist(ion_atoms.positions, self.clay.positions)
                        ions_near_clay = np.any(ion_clay_dist < bridge_cutoff, axis=1)
                        
                        # Find organics near the same clay atoms that ions are near
                        for i, ion_near in enumerate(ions_near_clay):
                            if ion_near:
                                clay_indices = np.where(ion_clay_dist[i] < bridge_cutoff)[0]
                                clay_positions = self.clay.positions[clay_indices]
                                
                                org_clay_dist = cdist(org_atoms.positions, clay_positions)
                                if np.any(org_clay_dist < bridge_cutoff):
                                    # Check if ion and organic are also close to each other
                                    ion_org_dist = cdist([ion_atoms.positions[i]], org_atoms.positions)
                                    if np.any(ion_org_dist < bridge_cutoff * 1.5):
                                        frame_bridges['clay-ion-organic'] += 1
            
            # Clay-water-ion bridges
            for ion_name, ion_atoms in self.ions.items():
                if len(ion_atoms) > 0:
                    water_positions = self.water.positions[::3]  # Assuming water oxygens every 3rd atom
                    
                    # Find water molecules that bridge clay and ions
                    water_clay_dist = cdist(water_positions, self.clay.positions)
                    water_ion_dist = cdist(water_positions, ion_atoms.positions)
                    
                    water_near_clay = np.any(water_clay_dist < bridge_cutoff, axis=1)
                    water_near_ion = np.any(water_ion_dist < bridge_cutoff, axis=1)
                    
                    bridges = water_near_clay & water_near_ion
                    frame_bridges['clay-water-ion'] += np.sum(bridges)
            
            # Clay-water-organic bridges
            for org_name, org_atoms in self.organics.items():
                if len(org_atoms) > 0:
                    water_positions = self.water.positions[::3]
                    
                    water_clay_dist = cdist(water_positions, self.clay.positions)
                    water_org_dist = cdist(water_positions, org_atoms.positions)
                    
                    water_near_clay = np.any(water_clay_dist < bridge_cutoff, axis=1)
                    water_near_org = np.any(water_org_dist < bridge_cutoff, axis=1)
                    
                    bridges = water_near_clay & water_near_org
                    frame_bridges['clay-water-organic'] += np.sum(bridges)
            
            # Ion-water-organic bridges
            for ion_name, ion_atoms in self.ions.items():
                for org_name, org_atoms in self.organics.items():
                    if len(ion_atoms) > 0 and len(org_atoms) > 0:
                        water_positions = self.water.positions[::3]
                        
                        water_ion_dist = cdist(water_positions, ion_atoms.positions)
                        water_org_dist = cdist(water_positions, org_atoms.positions)
                        
                        water_near_ion = np.any(water_ion_dist < bridge_cutoff, axis=1)
                        water_near_org = np.any(water_org_dist < bridge_cutoff, axis=1)
                        
                        bridges = water_near_ion & water_near_org
                        frame_bridges['ion-water-organic'] += np.sum(bridges)
            
            for bridge_type in bridge_types:
                bridge_types[bridge_type].append(frame_bridges[bridge_type])
        
        # Calculate statistics
        results = {}
        for bridge_type, counts in bridge_types.items():
            counts = np.array(counts)
            results[bridge_type] = {
                'mean': np.mean(counts),
                'std': np.std(counts),
                'max': np.max(counts),
                'time_series': counts
            }
        
        self.results['three_component_bridges'] = results
        return results
    
    def analyze_hydration_shell_competition(self, shell_cutoffs=[3.5, 5.0]):
        """
        Analyze how organics and ions compete for water coordination.
        
        Parameters:
        -----------
        shell_cutoffs : list
            Distance cutoffs for first and second hydration shells
        
        Returns:
        --------
        dict : Hydration shell competition results
        """
        print("Analyzing hydration shell competition...")
        
        results = {
            'ion_hydration': {},
            'organic_hydration': {},
            'water_coordination_competition': {}
        }
        
        water_oxygens = self.water.select_atoms('name O* or name OW')
        
        for cutoff in shell_cutoffs:
            shell_name = f'shell_{cutoff}A'
            results['ion_hydration'][shell_name] = {}
            results['organic_hydration'][shell_name] = {}
            
            for ion_name, ion_atoms in self.ions.items():
                if len(ion_atoms) == 0:
                    continue
                    
                hydration_numbers = []
                
                for ts in self.u.trajectory:
                    distances = cdist(ion_atoms.positions, water_oxygens.positions)
                    coordinated_waters = np.sum(distances < cutoff, axis=1)
                    hydration_numbers.append(np.mean(coordinated_waters))
                
                results['ion_hydration'][shell_name][ion_name] = {
                    'mean': np.mean(hydration_numbers),
                    'std': np.std(hydration_numbers),
                    'time_series': np.array(hydration_numbers)
                }
            
            for org_name, org_atoms in self.organics.items():
                if len(org_atoms) == 0:
                    continue
                    
                hydration_numbers = []
                
                for ts in self.u.trajectory:
                    distances = cdist(org_atoms.positions, water_oxygens.positions)
                    coordinated_waters = np.sum(distances < cutoff, axis=1)
                    hydration_numbers.append(np.mean(coordinated_waters))
                
                results['organic_hydration'][shell_name][org_name] = {
                    'mean': np.mean(hydration_numbers),
                    'std': np.std(hydration_numbers),
                    'time_series': np.array(hydration_numbers)
                }
        
        self.results['hydration_shell_competition'] = results
        return results
    
    def analyze_stratified_adsorption(self, z_direction='z', bin_size=0.5):
        """
        Analyze stratified (layered) adsorption of components.
        
        Parameters:
        -----------
        z_direction : str
            Direction perpendicular to clay surface ('x', 'y', or 'z')
        bin_size : float
            Bin size for density profiles (Angstrom)
        
        Returns:
        --------
        dict : Stratified adsorption analysis results
        """
        print("Analyzing stratified adsorption...")
        
        # Determine clay surface position
        clay_positions = []
        for ts in self.u.trajectory:
            clay_positions.append(self.clay.positions)
        
        clay_positions = np.concatenate(clay_positions, axis=0)
        
        if z_direction == 'x':
            coord_index = 0
        elif z_direction == 'y':
            coord_index = 1
        else:
            coord_index = 2
        
        clay_surface_z = np.mean(clay_positions[:, coord_index])
        
        # Define bins
        all_positions = []
        for component in [self.clay] + list(self.ions.values()) + list(self.organics.values()) + [self.water]:
            for ts in self.u.trajectory:
                if len(component) > 0:
                    all_positions.extend(component.positions[:, coord_index])
        
        z_min = min(all_positions)
        z_max = max(all_positions)
        bins = np.arange(z_min, z_max + bin_size, bin_size)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        
        # Calculate density profiles
        density_profiles = {}
        
        # Clay density
        clay_densities = []
        for ts in self.u.trajectory:
            hist, _ = np.histogram(self.clay.positions[:, coord_index], bins=bins)
            clay_densities.append(hist)
        density_profiles['clay'] = np.mean(clay_densities, axis=0)
        
        # Ion densities
        for ion_name, ion_atoms in self.ions.items():
            if len(ion_atoms) == 0:
                continue
            ion_densities = []
            for ts in self.u.trajectory:
                hist, _ = np.histogram(ion_atoms.positions[:, coord_index], bins=bins)
                ion_densities.append(hist)
            density_profiles[ion_name] = np.mean(ion_densities, axis=0)
        
        # Organic densities
        for org_name, org_atoms in self.organics.items():
            if len(org_atoms) == 0:
                continue
            org_densities = []
            for ts in self.u.trajectory:
                hist, _ = np.histogram(org_atoms.positions[:, coord_index], bins=bins)
                org_densities.append(hist)
            density_profiles[org_name] = np.mean(org_densities, axis=0)
        
        # Water density
        water_densities = []
        water_oxygens = self.water.select_atoms('name O* or name OW')
        for ts in self.u.trajectory:
            hist, _ = np.histogram(water_oxygens.positions[:, coord_index], bins=bins)
            water_densities.append(hist)
        density_profiles['water'] = np.mean(water_densities, axis=0)
        
        results = {
            'bin_centers': bin_centers,
            'clay_surface_position': clay_surface_z,
            'density_profiles': density_profiles,
            'relative_positions': bin_centers - clay_surface_z
        }
        
        self.results['stratified_adsorption'] = results
        return results
    
    def analyze_exchange_kinetics(self, distance_cutoff=4.0, time_step=None):
        """
        Analyze adsorption-desorption kinetics for each component.
        
        Parameters:
        -----------
        distance_cutoff : float
            Distance cutoff for surface binding
        time_step : float, optional
            Time step between frames (ps)
        
        Returns:
        --------
        dict : Exchange kinetics analysis results
        """
        print("Analyzing exchange kinetics...")
        
        if time_step is None:
            time_step = self.u.trajectory.dt
        
        results = {
            'residence_times': {},
            'exchange_rates': {},
            'binding_events': {}
        }
        
        # Analyze ion exchange kinetics
        for ion_name, ion_atoms in self.ions.items():
            if len(ion_atoms) == 0:
                continue
                
            print(f"  Analyzing {ion_name} exchange kinetics")
            
            bound_states = []  # Track which ions are bound at each frame
            
            for ts in self.u.trajectory:
                distances = cdist(ion_atoms.positions, self.clay.positions)
                is_bound = np.any(distances < distance_cutoff, axis=1)
                bound_states.append(is_bound)
            
            bound_states = np.array(bound_states)
            
            # Calculate residence times
            residence_times = []
            for ion_idx in range(len(ion_atoms)):
                ion_trajectory = bound_states[:, ion_idx]
                
                # Find bound periods
                bound_periods = []
                in_bound_period = False
                start_time = 0
                
                for frame, is_bound in enumerate(ion_trajectory):
                    if is_bound and not in_bound_period:
                        start_time = frame
                        in_bound_period = True
                    elif not is_bound and in_bound_period:
                        bound_periods.append(frame - start_time)
                        in_bound_period = False
                
                # Handle case where simulation ends while ion is still bound
                if in_bound_period:
                    bound_periods.append(len(ion_trajectory) - start_time)
                
                residence_times.extend(bound_periods)
            
            if residence_times:
                residence_times = np.array(residence_times) * time_step
                results['residence_times'][ion_name] = {
                    'mean': np.mean(residence_times),
                    'std': np.std(residence_times),
                    'distribution': residence_times
                }
                
                # Calculate exchange rate (events per unit time)
                total_time = len(bound_states) * time_step
                n_events = len(residence_times)
                results['exchange_rates'][ion_name] = n_events / total_time
        
        # Analyze organic exchange kinetics
        for org_name, org_atoms in self.organics.items():
            if len(org_atoms) == 0:
                continue
                
            print(f"  Analyzing {org_name} exchange kinetics")
            
            bound_states = []
            
            for ts in self.u.trajectory:
                distances = cdist(org_atoms.positions, self.clay.positions)
                is_bound = np.any(distances < distance_cutoff, axis=1)
                bound_states.append(is_bound)
            
            bound_states = np.array(bound_states)
            
            # Similar analysis as for ions
            residence_times = []
            for org_idx in range(len(org_atoms)):
                org_trajectory = bound_states[:, org_idx]
                
                bound_periods = []
                in_bound_period = False
                start_time = 0
                
                for frame, is_bound in enumerate(org_trajectory):
                    if is_bound and not in_bound_period:
                        start_time = frame
                        in_bound_period = True
                    elif not is_bound and in_bound_period:
                        bound_periods.append(frame - start_time)
                        in_bound_period = False
                
                if in_bound_period:
                    bound_periods.append(len(org_trajectory) - start_time)
                
                residence_times.extend(bound_periods)
            
            if residence_times:
                residence_times = np.array(residence_times) * time_step
                results['residence_times'][org_name] = {
                    'mean': np.mean(residence_times),
                    'std': np.std(residence_times),
                    'distribution': residence_times
                }
                
                total_time = len(bound_states) * time_step
                n_events = len(residence_times)
                results['exchange_rates'][org_name] = n_events / total_time
        
        self.results['exchange_kinetics'] = results
        return results
    
    def _surface_contacts(self, adsorption_data, kind, contact_range=None):
        """Mean number of surface contacts per species, from analyze_competitive_adsorption results.

        A contact is a count in ``contact_range`` (default: the first, closest distance range of
        the analysis, for example 'CIP'), summed over all targets. ``kind`` is 'ions' or
        'organics'. Returns {name: {'mean': value}}.
        """
        labels = list(adsorption_data.get('metadata', {}).get('distance_ranges', {}).keys())
        if not labels:
            return {}
        label = contact_range if contact_range is not None else labels[0]
        contacts = {}
        for name, targets in adsorption_data.get(kind, {}).items():
            total = 0.0
            for ranges in targets.values():
                stats = ranges.get(label) if isinstance(ranges, dict) else None
                if isinstance(stats, dict) and 'mean' in stats:
                    total += float(stats['mean'])
            contacts[name] = {'mean': total}
        return contacts

    def calculate_selectivity_coefficients(self, contact_range=None):
        """
        Calculate selectivity coefficients for competitive binding.

        The coefficient of A against B is the ratio of their mean surface contacts, where a contact
        is a count in ``contact_range`` (default: the closest distance range of
        analyze_competitive_adsorption, for example 'CIP'), summed over all targets.
        Requires analyze_competitive_adsorption() to have been run.

        Returns:
        --------
        dict : Selectivity coefficient results
        """
        print("Calculating selectivity coefficients...")
        
        if 'competitive_adsorption' not in self.results:
            raise ValueError("Run analyze_competitive_adsorption(target_sel, distance_cutoff=...) "
                             "before calculate_selectivity_coefficients().")
        
        adsorption_data = self.results['competitive_adsorption']
        ion_contacts = self._surface_contacts(adsorption_data, 'ions', contact_range)
        organic_contacts = self._surface_contacts(adsorption_data, 'organics', contact_range)
        
        selectivity_coefficients = {}
        
        # Calculate ion vs ion selectivity
        ion_names = list(ion_contacts.keys())
        for i, ion1 in enumerate(ion_names):
            for j, ion2 in enumerate(ion_names):
                if i < j:
                    contact1 = ion_contacts[ion1]['mean']
                    contact2 = ion_contacts[ion2]['mean']
                    
                    if contact2 > 0:
                        selectivity = contact1 / contact2
                        selectivity_coefficients[f'{ion1}_vs_{ion2}'] = selectivity
        
        # Calculate organic vs organic selectivity
        org_names = list(organic_contacts.keys())
        for i, org1 in enumerate(org_names):
            for j, org2 in enumerate(org_names):
                if i < j:
                    contact1 = organic_contacts[org1]['mean']
                    contact2 = organic_contacts[org2]['mean']
                    
                    if contact2 > 0:
                        selectivity = contact1 / contact2
                        selectivity_coefficients[f'{org1}_vs_{org2}'] = selectivity
        
        # Calculate ion vs organic selectivity
        for ion_name in ion_names:
            for org_name in org_names:
                contact_ion = ion_contacts[ion_name]['mean']
                contact_org = organic_contacts[org_name]['mean']
                
                if contact_org > 0:
                    selectivity = contact_ion / contact_org
                    selectivity_coefficients[f'{ion_name}_vs_{org_name}'] = selectivity
        
        self.results['selectivity_coefficients'] = selectivity_coefficients
        return selectivity_coefficients
    
    def analyze_electrical_double_layer_complete(self, clay_surface_sel, 
                                                 z_bin_width=0.5,
                                                 charge_dict=None,
                                                 dielectric_constant=78.0,
                                                 temperature=300.0,
                                                 bulk_reference_distance=None,
                                                 bulk_span=2.0,
                                                 identify_stern_layer=True,
                                                 calculate_debye_length=True,
                                                 compare_gouy_chapman=True,
                                                 classify_adsorption_modes=True,
                                                 use_manual_peaks=False,
                                                 step=1,
                                                 njobs=1,
                                                 save_cache=True,
                                                 cache_file=None,
                                                 force_rerun=False,
                                                 center_box=True,
                                                 clay_surface_charge=None,
                                                 n_clay_layers=1,
                                                 save_charge_profiles_csv=False,
                                                 include_clay_charge_density=False,
                                                 include_organic_charge_density=False,
                                                 summary_report=False,
                                                 analysis_z_range=None,
                                                 debye_fit_method='default'):
        """
        Comprehensive electrical double layer (EDL) analysis near clay surface.
        
        Calculates all key EDL properties including:
        - Charge density profile ρ(z)
        - Electrostatic potential ψ(z) via Poisson equation
        - Electric field E(z) = -dψ/dz
        - Debye screening length λ_D
        - Stern layer thickness (inner vs outer Helmholtz planes)
        - Surface charge density σ_surface
        - Ion adsorption modes (inner-sphere, outer-sphere, diffuse layer)
        - Comparison with Gouy-Chapman theory
        
        Parameters
        ----------
        clay_surface_sel : AtomGroup
            Selection of clay surface atoms for reference positioning
        z_bin_width : float, default=0.5
            Bin width for z-direction discretization (Å)
        charge_dict : dict, optional
            Dictionary of ion charges in elementary charge units
            Example: {'NA': 1.0, 'MG': 2.0, 'CL': -1.0}
            If None, uses common defaults
        dielectric_constant : float, default=78.0
            Relative permittivity of water (ε_r)
        temperature : float, default=300.0
            System temperature in Kelvin
        bulk_reference_distance : float or None, default=None
            If None (default): Uses automatic detection based on system geometry.
              - Two-surface centered systems: entire interlayer with edge buffers
              - Single-surface systems: region away from surface
            If float: Explicitly sets the z-coordinate center of the bulk region (Å).
              Bulk region will span from (bulk_reference_distance - bulk_span) to
              (bulk_reference_distance + bulk_span). Example: bulk_reference_distance=0,
              bulk_span=5 → bulk from -5 to +5 Å.
        bulk_span : float, default=2.0
            For automatic mode: Edge buffer distance (Å) to exclude boundary artifacts.
            For manual mode: Half-width of bulk region (Å) around bulk_reference_distance.
            Example: bulk_span=5 with bulk_reference_distance=0 → bulk from -5 to +5 Å.
        identify_stern_layer : bool, default=True
            Calculate Stern layer thickness from ion density minima
        calculate_debye_length : bool, default=True
            Calculate Debye screening length from exponential fit
        compare_gouy_chapman : bool, default=True
            Compare MD results with Gouy-Chapman theory predictions
        classify_adsorption_modes : bool, default=True
            Classify ions into inner-sphere, outer-sphere, and diffuse layer
        use_manual_peaks : bool, default=False
            If True, use manual peak positions from analyze_ion_peaks_manual() for IHP/OHP.
            If False, use automatic peak finding from ion density profiles.
            Only takes effect if manual peaks have been previously set via analyze_ion_peaks_manual().
        step : int, default=1
            Analyze every nth frame
        njobs : int, default=1
            Number of parallel jobs for frame processing. Use -1 for all CPUs.
        save_cache : bool, default=True
            Save results to cache file for faster subsequent analysis
        cache_file : str, optional
            Custom cache filename. If None, auto-generates from parameters.
        force_rerun : bool, default=False
            Force recalculation even if cache exists
        center_box : bool, default=True
            If True, center the simulation box so z=0 is at box center.
            This allows proper use of 'prop z > 0' and 'prop z < 0' selections
            for top and bottom surfaces.
        clay_surface_charge : float, optional
            Total charge of the clay surface in elementary charge units (e).
            If None, calculated from clay_surface_sel atom charges.
            For charged clays (e.g., montmorillonite), this should be negative.
            Example: For 0.01 e/Å² and 3000 Å² area, use -30.0 e
        save_charge_profiles_csv : bool, default=False
            If True, saves charge density profiles to 'charge_density_profiles.csv'
            in the current working directory. CSV contains z-position, charge density
            and number density for each ion type, plus total charge density.
        include_clay_charge_density : bool, default=False
            If True, calculates and reports clay charge density alongside mobile ion
            charge density. Shows hierarchical breakdown: mobile ions, clay (static),
            and total system charge. Useful for comparing static vs mobile screening.
            Note: EDL analysis (Poisson, Stern, Debye) still uses mobile charge only.
        include_organic_charge_density : bool, default=False
            If True, calculates per-atom partial-charge density profile of all organic
            molecules (from self.organics) and includes it in the Poisson equation for
            the electrostatic potential. This corrects the charge neutrality check when
            charged organics (e.g., CIP at net -1e) are present alongside the mobile
            salt ions. Uses the same trajectory step as ions (full sampling).
            Requires partial charges available in the topology (e.g., from a .tpr file).
            Note: Stern layer, Debye length and adsorption-mode analyses still use
            ion densities only; only the Poisson potential is affected.
        summary_report : bool, default=False
            If True, prints a formatted summary table of all EDL analysis results
            at the end, including surface properties, Stern layer, Debye length,
            bulk concentrations, and ion adsorption modes in easy-to-read tables.
        analysis_z_range : tuple of (float, float), optional
            (z_min, z_max) range in Å to restrict ion analysis. Only ions within this
            z-range will be included in density profiles.
            If None (default), automatically determines range based on clay_surface_sel position:
            - For centered box (center_box=True):
              * Top surface (z > 5): analyzes ions from 0 to z_max
              * Bottom surface (z < -5): analyzes ions from z_min to 0
            - For non-centered box: analyzes ±30 Å from surface
            Manual override useful for custom analysis regions.
        
        Returns
        -------
        dict
            Comprehensive EDL analysis results with keys:
            - 'z_centers': z-position array (Å)
            - 'charge_density': ρ(z) in e/Å³ (mobile ions only)
            - 'electrostatic_potential': ψ(z) in kT/e
            - 'electric_field': E(z) in kT/e/Å
            - 'ion_densities': {ion_type: density(z)} in ions/Å³
            - 'surface_position': z-coordinate of clay surface (Å)
            - 'surface_charge_density': σ_surface in e/Å²
            - 'stern_layer': dict with IHP, OHP positions and thicknesses
            - 'debye_length': dict with theoretical and fitted values (Å)
            - 'adsorption_modes': ion counts in each region (if requested)
            - 'gouy_chapman_comparison': theory vs MD (if requested)
            - 'clay_charge_density': ρ_clay(z) in e/Å³ (if include_clay_charge_density=True)
            - 'clay_number_density': clay atom density (if include_clay_charge_density=True)
            - 'organic_charge_density': ρ_org(z) in e/Å³ (if include_organic_charge_density=True)
            - 'organic_number_density': organic atom density (if include_organic_charge_density=True)
            - 'total_charge_density': ρ_mobile [+ ρ_clay] [+ ρ_organic] (all enabled components)
            - 'metadata': calculation parameters and diagnostics
        """
        
        print("\n" + "="*80)
        print("ELECTRICAL DOUBLE LAYER ANALYSIS")
        print("="*80)
        
        # Default charge dictionary
        if charge_dict is None:
            charge_dict = {
                'NA': 1.0, 'K': 1.0, 'LI': 1.0, 'RB': 1.0, 'CS': 1.0,
                'MG': 2.0, 'CA': 2.0, 'SR': 2.0, 'BA': 2.0,
                'CL': -1.0, 'BR': -1.0, 'I': -1.0, 'F': -1.0
            }
        
        # Get box dimensions (needed for z_offset calculation)
        box_x = self.u.dimensions[0]
        box_y = self.u.dimensions[1]
        box_z = self.u.dimensions[2]
        
        # Determine z-offset for centering
        if center_box:
            z_offset = box_z / 2
        else:
            z_offset = 0.0
        
        # Quickly determine surface position for cache key (need this before cache check)
        # Sample first frame only for cache differentiation
        self.u.trajectory[0]
        clay_z_raw = clay_surface_sel.positions[:, 2]
        clay_z_centered = clay_z_raw - z_offset
        surface_position_approx = np.mean(clay_z_centered)
        
        # === CACHE SETUP ===
        # Generate cache filename based on parameters
        if cache_file is None:
            # Create hash from key parameters including surface position to differentiate top/bottom
            z_range_str = f"zr{analysis_z_range[0]:.0f}to{analysis_z_range[1]:.0f}" if analysis_z_range else f"surf{surface_position_approx:.0f}"
            cache_params = (
                f"zbw{z_bin_width}_step{step}_T{temperature}_"
                f"eps{dielectric_constant}_center{center_box}_{z_range_str}_"
                f"ions{'_'.join(sorted(self.ions.keys()))}_"
                f"orgCharge{include_organic_charge_density}"
            )
            cache_hash = hashlib.md5(cache_params.encode()).hexdigest()[:12]
            cache_dir = os.path.join(os.path.dirname(self.traj), '.edl_cache')
            os.makedirs(cache_dir, exist_ok=True)
            cache_file = os.path.join(cache_dir, f"edl_analysis_{cache_hash}.npz")
        
        # Check cache
        if not force_rerun and os.path.exists(cache_file):
            try:
                print(f"\nLoading cached EDL analysis from: {cache_file}")
                cached_data = np.load(cache_file, allow_pickle=True)
                
                # Reconstruct results dictionary
                results = {
                    'z_centers': cached_data['z_centers'],
                    'charge_density': cached_data['charge_density'],
                    'electrostatic_potential': cached_data['electrostatic_potential'],
                    'electric_field': cached_data['electric_field'],
                    'ion_densities': cached_data['ion_densities'].item(),
                    'surface_position': float(cached_data['surface_position']),
                    'surface_position_std': float(cached_data['surface_position_std']),
                    'surface_charge_density': float(cached_data['surface_charge_density']),
                    'metadata': cached_data['metadata'].item()
                }
                
                # Load optional analyses if present
                if 'stern_layer' in cached_data:
                    results['stern_layer'] = cached_data['stern_layer'].item()
                if 'debye_length' in cached_data:
                    results['debye_length'] = cached_data['debye_length'].item()
                if 'adsorption_modes' in cached_data:
                    results['adsorption_modes'] = cached_data['adsorption_modes'].item()
                if 'gouy_chapman_comparison' in cached_data:
                    results['gouy_chapman_comparison'] = cached_data['gouy_chapman_comparison'].item()
                if 'organic_charge_density' in cached_data:
                    results['organic_charge_density'] = cached_data['organic_charge_density']
                if 'organic_number_density' in cached_data:
                    results['organic_number_density'] = cached_data['organic_number_density']
                if 'total_charge_density' in cached_data:
                    results['total_charge_density'] = cached_data['total_charge_density']
                
                self.results['edl_analysis'] = results
                print("Cached data loaded successfully!")
                return results
                
            except Exception as e:
                print(f"Warning: Cache load failed ({e}), recalculating...")
        
        # Physical constants
        k_B = 1.381e-23  # J/K
        e = 1.602e-19    # C
        epsilon_0 = 8.854e-12  # F/m
        N_A = 6.022e23   # Avogadro's number
        
        # box_x, box_y, box_z, z_offset already calculated before cache check
        # (moved earlier to enable surface-specific cache keys)
        box_volume = box_x * box_y * box_z  # Å³
        
        if center_box:
            print(f"  Centering box: z_offset = {z_offset:.2f} Å")
        
        # Determine z-range and create bins
        if center_box:
            # Center box around z=0
            half_box = box_z / 2
            z_min = -half_box
            z_max = half_box
        else:
            # Use original coordinate system
            z_min = 0
            z_max = box_z
        
        z_bins = np.arange(z_min, z_max + z_bin_width, z_bin_width)
        z_centers = (z_bins[:-1] + z_bins[1:]) / 2
        n_bins = len(z_centers)
        
        print(f"\nSystem configuration:")
        print(f"  Box dimensions: {box_x:.1f} × {box_y:.1f} × {box_z:.1f} Å")
        print(f"  Box centering: {'Enabled (z=0 at center)' if center_box else 'Disabled (original coordinates)'}")
        print(f"  Z-range: {z_min:.2f} to {z_max:.2f} Å")
        print(f"  Z-bin width: {z_bin_width} Å")
        print(f"  Number of z-bins: {n_bins}")
        print(f"  Temperature: {temperature} K")
        print(f"  Dielectric constant: {dielectric_constant}")
        
        # Print clay surface selection info
        n_clay_atoms = len(clay_surface_sel)
        print(f"\nClay surface selection:")
        print(f"  Number of atoms: {n_clay_atoms}")
        if n_clay_atoms == 0:
            raise ValueError("No atoms found in clay_surface_sel! Check your selection string.")
        
        # Determine clay surface position (average z-position)
        clay_surface_positions = []
        for ts in self.u.trajectory[::step]:
            clay_z_raw = clay_surface_sel.positions[:, 2]
            # Apply centering offset
            clay_z_centered = clay_z_raw - z_offset
            clay_surface_positions.append(np.mean(clay_z_centered))
        
        surface_position = np.mean(clay_surface_positions)
        surface_std = np.std(clay_surface_positions)
        
        print(f"\nClay surface analysis:")
        print(f"  Average z-position: {surface_position:.2f} ± {surface_std:.2f} Å")
        
        # Print z-range of clay atoms for verification
        self.u.trajectory[0]  # Go to first frame
        clay_z_positions = clay_surface_sel.positions[:, 2] - z_offset
        z_min_clay = np.min(clay_z_positions)
        z_max_clay = np.max(clay_z_positions)
        print(f"  Z-range: {z_min_clay:.2f} to {z_max_clay:.2f} Å (spread: {z_max_clay - z_min_clay:.2f} Å)")
        
        # Use manual z-range if provided, otherwise analyze entire box
        if analysis_z_range is not None:
            print(f"  Manual z-range override: analyzing ions from {analysis_z_range[0]:.2f} to {analysis_z_range[1]:.2f} Å")
        else:
            # Analyze entire box (both surface EDLs included)
            print(f"  Analyzing full z-range: {z_min:.1f} to {z_max:.1f} Å (includes both surface interaction regions)")
        
        # Warn if selection might span both surfaces
        spread = z_max_clay - z_min_clay
        if spread > (box_z / 3):
            print(f"  WARNING: Clay selection spans {spread:.1f} Å")
            print(f"     This might include BOTH top and bottom surfaces!")
            if center_box:
                print(f"     With centering enabled, use 'prop z > 0' (top) or 'prop z < 0' (bottom).")
            else:
                print(f"     Enable center_box=True to use 'prop z > 0' / 'prop z < 0' selections.")
        
        # Initialize storage arrays
        ion_densities = {ion_name: np.zeros(n_bins) for ion_name in self.ions.keys()}
        charge_density = np.zeros(n_bins)
        
        # Calculate ion density and charge density profiles
        print(f"\nCalculating ion density profiles...")
        
        # === PARALLEL PROCESSING ===
        total_frames = len(self.u.trajectory[::step])
        
        # Determine number of jobs
        if njobs == -1:
            import multiprocessing
            njobs = multiprocessing.cpu_count()
        
        # Use parallel processing if njobs > 1
        if njobs > 1 and total_frames > njobs:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            
            print(f"  Using {njobs} parallel workers for {total_frames} frames")
            
            # Create ion selection dictionary for workers
            ion_sel_dict = {}
            for ion_name, ion_atoms in self.ions.items():
                # Skip empty ion groups
                if len(ion_atoms) == 0:
                    continue
                # Reconstruct selection using atom indices (most reliable)
                indices_str = ' '.join(map(str, ion_atoms.indices))
                ion_sel_dict[ion_name] = f"index {indices_str}"
            
            # Split frames into chunks
            frame_indices = list(range(0, len(self.u.trajectory), step))
            chunk_size = max(1, len(frame_indices) // njobs)
            frame_chunks = []
            
            for i in range(0, len(frame_indices), chunk_size):
                chunk_indices = frame_indices[i:i+chunk_size]
                if len(chunk_indices) > 0:
                    start_frame = chunk_indices[0]
                    end_frame = chunk_indices[-1] + step
                    frame_chunks.append((start_frame, end_frame, step))
            
            # Execute workers in parallel
            with ProcessPoolExecutor(max_workers=njobs) as executor:
                # Submit all tasks
                futures = []
                for chunk in frame_chunks:
                    future = executor.submit(
                        _calculate_edl_density_worker,
                        self.top, self.traj, chunk,
                        ion_sel_dict, charge_dict, z_bins,
                        box_x, box_y, z_bin_width, z_offset,
                        analysis_z_range
                    )
                    futures.append(future)
                
                # Collect results
                completed = 0
                n_frames = 0
                for future in as_completed(futures):
                    result = future.result()
                    
                    # Accumulate densities
                    for ion_name in result['ion_densities'].keys():
                        ion_densities[ion_name] += result['ion_densities'][ion_name]
                    charge_density += result['charge_density']
                    n_frames += result['n_frames']
                    
                    completed += 1
                    print(f"    Worker {completed}/{len(futures)} completed ({result['n_frames']} frames)")
            
            # Average over frames
            for ion_name in ion_densities.keys():
                ion_densities[ion_name] /= n_frames
            charge_density /= n_frames
            
        else:
            # Serial processing
            if njobs > 1:
                print(f"  Using serial processing (insufficient frames for parallelization)")
            
            n_frames = 0
            for ts in self.u.trajectory[::step]:
                for ion_name, ion_atoms in self.ions.items():
                    if len(ion_atoms) == 0:
                        continue
                    
                    # Get ion z-positions and apply centering offset
                    ion_z = ion_atoms.positions[:, 2] - z_offset
                    
                    # Apply z-range filter if specified
                    if analysis_z_range is not None:
                        z_min_analysis, z_max_analysis = analysis_z_range
                        mask = (ion_z >= z_min_analysis) & (ion_z <= z_max_analysis)
                        ion_z = ion_z[mask]
                    
                    # Bin ions
                    hist, _ = np.histogram(ion_z, bins=z_bins)
                    
                    # Convert to number density (ions/Å³)
                    bin_volume = box_x * box_y * z_bin_width
                    density = hist / bin_volume
                    
                    ion_densities[ion_name] += density
                    
                    # Add to charge density
                    ion_charge = self._get_ion_charge(ion_name, charge_dict)
                    charge_density += density * ion_charge
                
                n_frames += 1
            
            # Average over frames
            for ion_name in ion_densities.keys():
                ion_densities[ion_name] /= n_frames
            charge_density /= n_frames
        
        print(f"  Processed {n_frames} frames")
        
        # === CLAY CHARGE DENSITY (OPTIONAL) ===
        clay_charge_density = None
        clay_number_density = None
        total_clay_charge = None
        
        if include_clay_charge_density:
            print(f"\nCalculating clay charge density profile...")
            
            # Method 1: Use ALL clay atoms from initialization (preferred)
            all_clay_atoms = None
            if hasattr(self, 'clay_sel') and self.clay_sel is not None:
                all_clay_atoms = self.clay_sel
                print(f"  Using clay selection from initialization: all clay atoms")
                print(f"  Total clay atoms: {len(all_clay_atoms)}")
            else:
                # Method 2: Fallback - extract resname from clay_surface_sel
                print("  Clay selection not found in initialization, attempting fallback...")
                clay_resnames = np.unique(clay_surface_sel.resnames)
                if len(clay_resnames) > 0:
                    clay_resname = clay_resnames[0]
                    print(f"  Extracted clay resname: {clay_resname}")
                    try:
                        all_clay_atoms = self.u.select_atoms(f"resname {clay_resname}")
                        print(f"  Total clay atoms: {len(all_clay_atoms)}")
                    except Exception as e:
                        print(f"  Warning: Could not select clay atoms by resname: {e}")
                else:
                    print("  Warning: Could not determine clay resname from surface selection")
            
            # Calculate clay charge density if we have atoms
            if all_clay_atoms is not None and len(all_clay_atoms) > 0:
                try:
                    # Get total clay charge (use first frame - clay doesn't move)
                    self.u.trajectory[0]
                    total_clay_charge_sum = np.sum(all_clay_atoms.charges)
                    total_clay_charge = total_clay_charge_sum  # Store for later use
                    print(f"  Total clay charge: {total_clay_charge:+.4f} e")
                    
                    # Calculate clay density and charge density profiles (average over a few frames)
                    clay_number_density = np.zeros(n_bins)
                    clay_charge_density = np.zeros(n_bins)
                    
                    # Sample only a few frames for clay (it doesn't move much)
                    clay_sample_frames = min(100, n_frames)  # Sample 100 frames max
                    clay_step = max(1, n_frames // clay_sample_frames)
                    
                    n_clay_frames = 0
                    for ts in self.u.trajectory[::clay_step]:
                        # Get clay z-positions and apply centering
                        clay_z = all_clay_atoms.positions[:, 2] - z_offset
                        clay_charges = all_clay_atoms.charges
                        
                        # Bin clay atoms for number density
                        hist, _ = np.histogram(clay_z, bins=z_bins)
                        bin_volume = box_x * box_y * z_bin_width
                        clay_number_density += hist / bin_volume
                        
                        # Bin clay charge density
                        charge_hist, _ = np.histogram(clay_z, bins=z_bins, weights=clay_charges)
                        clay_charge_density += charge_hist / bin_volume
                        
                        n_clay_frames += 1
                    
                    # Average over sampled frames
                    clay_number_density /= n_clay_frames
                    clay_charge_density /= n_clay_frames
                    
                    print(f"  Sampled {n_clay_frames} frames for density profile")
                    print(f"  Clay charge density range: {np.min(clay_charge_density):.6f} to {np.max(clay_charge_density):.6f} e/Å³")
                    
                except Exception as e:
                    print(f"  Warning: Could not calculate clay charge density: {e}")
                    clay_charge_density = None
                    clay_number_density = None
            else:
                print("  Warning: Skipping clay charge density calculation (no clay atoms found)")
        
        # === ORGANIC CHARGE DENSITY (OPTIONAL) ===
        organic_charge_density = None
        organic_number_density = None
        total_organic_charge = None
        
        if include_organic_charge_density:
            print(f"\nCalculating organic charge density profile...")
            
            all_organic_atoms = None
            if hasattr(self, 'organics') and self.organics:
                org_list = list(self.organics.values())
                all_organic_atoms = org_list[0]
                for ag in org_list[1:]:
                    all_organic_atoms = all_organic_atoms + ag
                print(f"  Organic molecule types: {list(self.organics.keys())}")
                print(f"  Total organic atoms: {len(all_organic_atoms)}")
            
            if all_organic_atoms is not None and len(all_organic_atoms) > 0:
                try:
                    self.u.trajectory[0]
                    total_organic_charge = float(np.sum(all_organic_atoms.charges))
                    print(f"  Total organic charge: {total_organic_charge:+.4f} e")
                    
                    organic_number_density = np.zeros(n_bins)
                    organic_charge_density = np.zeros(n_bins)
                    
                    # Organics move — sample all frames using same step as ions
                    n_org_frames = 0
                    bin_volume_org = box_x * box_y * z_bin_width
                    for ts in self.u.trajectory[::step]:
                        org_z = all_organic_atoms.positions[:, 2] - z_offset
                        org_charges = all_organic_atoms.charges
                        
                        hist, _ = np.histogram(org_z, bins=z_bins)
                        organic_number_density += hist / bin_volume_org
                        
                        charge_hist, _ = np.histogram(org_z, bins=z_bins, weights=org_charges)
                        organic_charge_density += charge_hist / bin_volume_org
                        
                        n_org_frames += 1
                    
                    organic_number_density /= n_org_frames
                    organic_charge_density /= n_org_frames
                    
                    print(f"  Sampled {n_org_frames} frames for organic density profile")
                    print(f"  Organic charge density range: {np.min(organic_charge_density):.6f} to {np.max(organic_charge_density):.6f} e/Å³")
                    
                except Exception as e:
                    print(f"  Warning: Could not calculate organic charge density: {e}")
                    organic_charge_density = None
                    organic_number_density = None
            else:
                print("  Warning: Skipping organic charge density calculation (no organic atoms found)")
        
        # Determine bulk region for concentration calculation
        z_min = np.min(z_centers)
        z_max = np.max(z_centers)
        
        if bulk_reference_distance is not None:
            # MANUAL MODE: User explicitly defines bulk region center and span
            bulk_mask = (z_centers > (bulk_reference_distance - bulk_span)) & \
                       (z_centers < (bulk_reference_distance + bulk_span))
            print(f"  Manual bulk region: {bulk_reference_distance - bulk_span:.1f} to {bulk_reference_distance + bulk_span:.1f} Å")
        else:
            # AUTOMATIC MODE: Detect bulk region based on system geometry
            if abs(surface_position) > 10.0:  # Centered system with two surfaces
                # Bulk spans entire interlayer between both surfaces, excluding edges
                # This gives same bulk concentration for both top and bottom surface analyses
                bulk_mask = (z_centers > (z_min + bulk_span)) & (z_centers < (z_max - bulk_span))
                print(f"  Automatic bulk region (full interlayer): {z_min + bulk_span:.1f} to {z_max - bulk_span:.1f} Å")
            else:  # Asymmetric single-surface system
                # Bulk is region away from the single surface
                if surface_position < (z_min + z_max) / 2:  # Surface on bottom
                    bulk_mask = (z_centers > (surface_position + 10.0)) & (z_centers < (z_max - bulk_span))
                else:  # Surface on top
                    bulk_mask = (z_centers < (surface_position - 10.0)) & (z_centers > (z_min + bulk_span))
                print(f"  Automatic bulk region (away from surface): {z_centers[bulk_mask].min():.1f} to {z_centers[bulk_mask].max():.1f} Å")
        
        if not np.any(bulk_mask):
            # Fallback
            if surface_position > 0:
                bulk_mask = z_centers < (surface_position - 5.0)
            else:
                bulk_mask = z_centers > (surface_position + 5.0)
            if not np.any(bulk_mask):
                bulk_mask = np.abs(z_centers - surface_position) > 5.0
        
        # Avogadro's number for concentration conversion
        N_A = 6.02214076e23
        
        # Print ion density statistics
        print(f"\nIon density statistics:")
        for ion_name, density in ion_densities.items():
            if np.max(density) > 0:
                charge = self._get_ion_charge(ion_name, charge_dict)
                
                # Max peak density
                max_density = np.max(density)
                max_molar = max_density * (1e10)**3 / N_A / 1000
                
                # Bulk average density
                bulk_density = np.mean(density[bulk_mask])
                bulk_molar = bulk_density * (1e10)**3 / N_A / 1000
                
                print(f"  {ion_name} (q={charge:+.0f}e):")
                print(f"    Peak:  density = {max_density:.6f} ions/Å³,  concentration = {max_molar:.4f} M")
                print(f"    Bulk:  density = {bulk_density:.6f} ions/Å³,  concentration = {bulk_molar:.4f} M")
        
        # Create charge density breakdown table
        print(f"\nCharge density breakdown:")
        print("="*80)
        
        # Calculate charge density contribution for each ion
        ion_charge_densities = {}
        mobile_breakdown_table = []
        
        for ion_name, density in ion_densities.items():
            charge = self._get_ion_charge(ion_name, charge_dict)
            ion_charge_density = density * charge  # e/Å³
            ion_charge_densities[ion_name] = ion_charge_density
            
            # Calculate statistics
            integrated_charge = _trapezoid(ion_charge_density, dx=z_bin_width)
            max_charge_density = np.max(np.abs(ion_charge_density))
            
            mobile_breakdown_table.append({
                'Ion': ion_name,
                'Charge': f'{charge:+.0f}e',
                'Integrated_Charge_eA': integrated_charge,
                'Max_Charge_Density_e_per_A3': max_charge_density,
                'Contribution_%': 0.0  # Will calculate after total
            })
        
        # Calculate mobile ion percentages (relative to mobile total)
        mobile_total_abs_charge = sum(abs(row['Integrated_Charge_eA']) for row in mobile_breakdown_table)
        for row in mobile_breakdown_table:
            if mobile_total_abs_charge > 0:
                row['Contribution_%'] = 100 * abs(row['Integrated_Charge_eA']) / mobile_total_abs_charge
        
        # Calculate mobile subtotal
        mobile_total_charge = sum(row['Integrated_Charge_eA'] for row in mobile_breakdown_table)
        
        # Print hierarchical breakdown
        import pandas as pd
        
        # Calculate total charge in electrons (multiply by XY area)
        xy_area = box_x * box_y
        mobile_total_charge_electrons = mobile_total_charge * xy_area
        
        print("\n" + "="*80)
        print("MOBILE IONS (standard EDL analysis):")
        print("-"*80)
        df_mobile = pd.DataFrame(mobile_breakdown_table)
        print(df_mobile.to_string(index=False))
        print("-"*80)
        print(f"Mobile subtotal (per area):  {mobile_total_charge:+.6f} e/Å²")
        print(f"Mobile subtotal (total):     {mobile_total_charge_electrons:+.2f} e  (over {xy_area:.1f} Å² area)")
        print("="*80)
        
        # Add clay charge density if requested
        if include_clay_charge_density and clay_charge_density is not None:
            # Use actual total clay charge (not integrated from profile)
            clay_total_charge_electrons = total_clay_charge  # Direct sum, already in electrons
            clay_integrated_charge = total_clay_charge / xy_area  # Convert to charge per area
            clay_max_charge_density = np.max(clay_charge_density)  # Most positive
            clay_min_charge_density = np.min(clay_charge_density)  # Most negative
            
            # Find z-positions of max and min charge densities
            max_idx = np.argmax(clay_charge_density)
            min_idx = np.argmin(clay_charge_density)
            z_at_max = z_centers[max_idx]
            z_at_min = z_centers[min_idx]
            distance_max_from_surface = abs(z_at_max - surface_position)
            distance_min_from_surface = abs(z_at_min - surface_position)
            
            print("\nSTATIC CHARGES (clay atoms):")
            print("-"*80)
            print(f"{'Type':<6} {'Charge':<8} {'Integrated_Charge_eA':>22} {'Max_Density (e/Å³)':>22} {'Min_Density (e/Å³)':>22}")
            print(f"{'Clay':<6} {'varies':<8} {clay_integrated_charge:>22.6f} {clay_max_charge_density:>22.6f} {clay_min_charge_density:>22.6f}")
            print("-"*80)
            print(f"  Max density location: z = {z_at_max:+.2f} Å  ({distance_max_from_surface:.2f} Å from surface at {surface_position:+.2f} Å)")
            print(f"  Min density location: z = {z_at_min:+.2f} Å  ({distance_min_from_surface:.2f} Å from surface at {surface_position:+.2f} Å)")
            print("-"*80)
            print(f"Clay subtotal (per area):    {clay_integrated_charge:+.6f} e/Å²")
            print(f"Clay subtotal (total):       {clay_total_charge_electrons:+.6f} e")
            print("="*80)
        
        # Add organic charge density if requested
        if include_organic_charge_density and organic_charge_density is not None:
            org_integrated_charge = total_organic_charge / xy_area
            org_max_charge_density = np.max(organic_charge_density)
            org_min_charge_density = np.min(organic_charge_density)
            max_idx_org = np.argmax(organic_charge_density)
            min_idx_org = np.argmin(organic_charge_density)
            z_at_org_max = z_centers[max_idx_org]
            z_at_org_min = z_centers[min_idx_org]
            
            print("\nMOBILE ORGANIC CHARGES (per-atom partial charges):")
            print("-"*80)
            print(f"{'Type':<12} {'Net_Charge':>12} {'Integrated_eÅ':>16} {'Max_ρ (e/Å³)':>16} {'Min_ρ (e/Å³)':>16}")
            org_names_str = '+'.join(self.organics.keys())
            print(f"{org_names_str:<12} {total_organic_charge:>+12.4f} {org_integrated_charge:>16.6f} {org_max_charge_density:>16.6f} {org_min_charge_density:>16.6f}")
            print("-"*80)
            print(f"  Max density location: z = {z_at_org_max:+.2f} Å  ({abs(z_at_org_max - surface_position):.2f} Å from surface)")
            print(f"  Min density location: z = {z_at_org_min:+.2f} Å  ({abs(z_at_org_min - surface_position):.2f} Å from surface)")
            print("-"*80)
            print(f"Organic subtotal (per area): {org_integrated_charge:+.6f} e/Å²")
            print(f"Organic subtotal (total):    {total_organic_charge:+.6f} e")
            print("="*80)
        
        # Grand total — always print, using whatever components are enabled
        _have_clay = include_clay_charge_density and clay_charge_density is not None
        _have_org  = include_organic_charge_density and organic_charge_density is not None
        
        if _have_clay or _have_org:
            _total_per_area = mobile_total_charge
            _total_electrons = mobile_total_charge_electrons
            _abs_total = abs(mobile_total_charge)
            _label_parts = ['Mobile']
            
            if _have_clay:
                _clay_int = total_clay_charge / xy_area
                _total_per_area += _clay_int
                _total_electrons += total_clay_charge
                _abs_total += abs(_clay_int)
                _label_parts.append('Clay')
            
            if _have_org:
                _org_int = total_organic_charge / xy_area
                _total_per_area += _org_int
                _total_electrons += total_organic_charge
                _abs_total += abs(_org_int)
                _label_parts.append('Organic')
            
            _mobile_pct = (abs(mobile_total_charge) / _abs_total * 100) if _abs_total > 0 else 0.0
            
            print(f"\nTOTAL SYSTEM CHARGE ({' + '.join(_label_parts)}):")
            print("-"*80)
            print(f"Integrated (per area):   {_total_per_area:+.6f} e/Å²")
            if _have_clay:
                print(f"Total charge:            {_total_electrons:+.2f} e  (should be ≈0 for neutral system)")
            else:
                print(f"Total charge:            {_total_electrons:+.2f} e  (Clay not included — should ≈ −clay charge)")
            print(f"Mobile ions contribute:  {_mobile_pct:5.1f}% of total absolute charge")
            if _have_clay:
                _clay_pct = (abs(total_clay_charge / xy_area) / _abs_total * 100) if _abs_total > 0 else 0.0
                print(f"Clay contributes:        {_clay_pct:5.1f}% of total absolute charge")
            if _have_org:
                _org_pct = (abs(total_organic_charge / xy_area) / _abs_total * 100) if _abs_total > 0 else 0.0
                print(f"Organic contributes:     {_org_pct:5.1f}% of total absolute charge")
            print("="*80)
        else:
            # Show only mobile total (current behavior when neither clay nor organic included)
            mobile_total_charge_electrons = mobile_total_charge * xy_area
            print(f"\nTotal mobile charge (per area): {mobile_total_charge:+.6f} e/Å²")
            print(f"Total mobile charge (total):    {mobile_total_charge_electrons:+.2f} e")
            print("="*80)
        
        # Save detailed charge density profiles to CSV
        csv_filename = 'charge_density_profiles.csv'
        print(f"\nSaving detailed charge density profiles to: {csv_filename}")
        
        # Create dataframe with z-positions and all charge densities
        profile_data = {'z_position_A': z_centers}
        
        # Add each ion's charge density contribution
        for ion_name, ion_charge_dens in ion_charge_densities.items():
            charge = self._get_ion_charge(ion_name, charge_dict)
            profile_data[f'{ion_name}_charge_density_e_per_A3'] = ion_charge_dens
            profile_data[f'{ion_name}_number_density_per_A3'] = ion_densities[ion_name]
        
        # Add mobile total charge density
        profile_data['Mobile_charge_density_e_per_A3'] = charge_density
        
        # Add clay charge density if calculated
        if include_clay_charge_density and clay_charge_density is not None:
            profile_data['Clay_charge_density_e_per_A3'] = clay_charge_density
            profile_data['Clay_number_density_per_A3'] = clay_number_density
        
        # Add organic charge density if calculated
        if include_organic_charge_density and organic_charge_density is not None:
            profile_data['Organic_charge_density_e_per_A3'] = organic_charge_density
            profile_data['Organic_number_density_per_A3'] = organic_number_density
        
        # Total charge density: sum all available components
        _total_cd = charge_density.copy()
        if include_clay_charge_density and clay_charge_density is not None:
            _total_cd = _total_cd + clay_charge_density
        if include_organic_charge_density and organic_charge_density is not None:
            _total_cd = _total_cd + organic_charge_density
        profile_data['Total_charge_density_e_per_A3'] = _total_cd
        
        # Save CSV if requested
        if save_charge_profiles_csv:
            df_profiles = pd.DataFrame(profile_data)
            df_profiles.to_csv(csv_filename, index=False, float_format='%.8e')
            print(f"  Saved charge density profiles to: {csv_filename}")
            print(f"  ({len(z_centers)} z-positions, columns: z_position, {', '.join([f'{ion}_charge_density' for ion in ion_charge_densities.keys()])}, Total)")
        
        # Determine charge density for Poisson equation:
        # mobile ions + organic (both are mobile charges).
        # Clay is a fixed background handled via the surface charge boundary condition.
        if include_organic_charge_density and organic_charge_density is not None:
            poisson_charge_density = charge_density + organic_charge_density
        else:
            poisson_charge_density = charge_density
        
        # Check charge neutrality — include clay to assess full-system balance
        total_charge = _trapezoid(poisson_charge_density, dx=z_bin_width)
        xy_area = box_x * box_y

        # Get clay charge for the neutrality check (use already-computed value if available,
        # otherwise read it directly from atom charges).
        _clay_q_for_check = total_clay_charge  # already a float if include_clay_charge_density=True
        if _clay_q_for_check is None and self.clay is not None and len(self.clay) > 0:
            try:
                _clay_q_for_check = float(np.sum(self.clay.charges))
            except Exception:
                _clay_q_for_check = None

        # Full-system integrated charge (per area): mobile+organic + clay
        if _clay_q_for_check is not None:
            total_charge_full = total_charge + _clay_q_for_check / xy_area
            _clay_note = f" + clay ({_clay_q_for_check:+.2f} e)"
        else:
            total_charge_full = total_charge
            _clay_note = ""

        print(f"\nCharge neutrality check:")
        print(f"  Mobile+Organic integrated charge (per area): {total_charge:+.6f} e/Å²")
        if _clay_note:
            print(f"  Full system charge (mobile+organic{_clay_note}): {total_charge_full:+.6f} e/Å²")
        if include_organic_charge_density and organic_charge_density is not None:
            print(f"  (Mobile+organic includes salt ions + organic partial charges)")

        if abs(total_charge_full) * xy_area > 0.5:
            print(f"  Warning: System not charge neutral!")
        else:
            print(f"  System is approximately charge neutral")
        
        # Calculate electrostatic potential via Poisson equation
        print(f"\nSolving Poisson equation for electrostatic potential...")
        potential, electric_field = self._solve_poisson_1d_edl(
            poisson_charge_density, z_bin_width, dielectric_constant, temperature
        )
        # Store for charge_decay Debye fit method
        self._last_charge_density = charge_density
        
        print(f"  Potential range: {np.min(potential):.3f} to {np.max(potential):.3f} kT/e")
        print(f"  Electric field range: {np.min(electric_field):.3f} to {np.max(electric_field):.3f} kT/e/Å")
        
        # Calculate surface charge density
        surface_bin_idx = np.argmin(np.abs(z_centers - surface_position))
        
        # Calculate surface charge density
        print(f"\nClay surface charge analysis:")
        print(f"  Surface area: {xy_area:.2f} Å² ({box_x:.2f} × {box_y:.2f})")
        
        # Method 1: From clay atom charges (preferred)
        if clay_surface_charge is None:
            try:
                # For montmorillonite (and any symmetric 2:1 clay) wrapped across the
                # periodic boundary, the entire clay layer contributes equally to both
                # the top and bottom face.  Splitting atoms by z > 0 / z < 0 is an
                # arbitrary geometric cut that gives wildly different partial charges
                # for the two halves (e.g. +47 e vs -91 e) — these are artefacts of
                # which atoms happen to sit above/below the box midplane, not physical.
                #
                # Correct approach:
                #   σ = Q_total_layer / (n_faces × A_face)
                # For a single clay layer with PBC (one layer, two exposed faces):
                #   σ = Q_total / (2 × xy_area)
                self.u.trajectory[0]
                clay_resname = clay_surface_sel.resnames[0]
                
                clay_full_sel = self.u.select_atoms(f"resname {clay_resname}")
                
                print(f"  Surface selection: {len(clay_surface_sel)} atoms ({clay_surface_sel.names[0]} type)")
                print(f"  Total clay atoms: {len(clay_full_sel)} atoms (all types)")
                print(f"  Atom types: {np.unique(clay_full_sel.names)}")
                
                total_layer_charge = np.sum(clay_full_sel.charges)
                # Each face sees half the total layer charge per layer.
                # n_clay_layers accounts for multi-layer simulation boxes.
                n_faces_total = 2 * n_clay_layers
                total_clay_charge = total_layer_charge / n_faces_total
                print(f"  Source: All clay atoms (resname {clay_resname}), {n_clay_layers} layer(s), {n_faces_total} faces")
                print(f"  Total layer charge: {total_layer_charge:.4f} e")
                print(f"  Per-face charge (layer / {n_faces_total}): {total_clay_charge:.4f} e")
            except Exception as e:
                print(f"  Warning: Could not calculate clay surface charge ({e})")
                print(f"     Assuming neutral clay (σ=0). Specify clay_surface_charge parameter.")
                total_clay_charge = 0.0
        else:
            total_clay_charge = clay_surface_charge
            print(f"  Source: User-specified")
            print(f"  Total charge: {total_clay_charge:.4f} e")
        
        # Surface charge density: per-face charge / face area
        surface_charge_density = total_clay_charge / xy_area
        
        _uc_area = 46.72  # Å² per montmorillonite unit cell
        print(f"  Surface charge density:")
        print(f"    σ_surface = {surface_charge_density:.6f} e/Å²")
        print(f"    σ_surface = {surface_charge_density * _uc_area:.4f} e/unit cell  (a_uc = {_uc_area} Å²)")
        print(f"    σ_surface = {surface_charge_density * 1.602e-19 / (1e-10)**2:.6f} C/m²")
        
        # Initialize results dictionary
        results = {
            'z_centers': z_centers,
            'charge_density': charge_density,  # Mobile ions only (backward compat)
            'electrostatic_potential': potential,
            'electric_field': electric_field,
            'ion_densities': ion_densities,
            'surface_position': surface_position,
            'surface_position_std': surface_std,
            'surface_charge_density': surface_charge_density,
            'metadata': {
                'n_frames': n_frames,
                'z_bin_width': z_bin_width,
                'temperature': temperature,
                'dielectric_constant': dielectric_constant,
                'box_dimensions': (box_x, box_y, box_z),
                'charge_dict': charge_dict,
                'charge_neutrality': abs(total_charge) < 1e-3,
                'include_clay_charge_density': include_clay_charge_density,
                'include_organic_charge_density': include_organic_charge_density
            }
        }
        
        # Add clay charge density if calculated
        if include_clay_charge_density and clay_charge_density is not None:
            results['clay_charge_density'] = clay_charge_density
            results['clay_number_density'] = clay_number_density
        
        # Add organic charge density if calculated
        if include_organic_charge_density and organic_charge_density is not None:
            results['organic_charge_density'] = organic_charge_density
            results['organic_number_density'] = organic_number_density
        
        # Build total_charge_density from all enabled components
        _total_cd = charge_density.copy()
        if include_clay_charge_density and clay_charge_density is not None:
            _total_cd = _total_cd + clay_charge_density
        if include_organic_charge_density and organic_charge_density is not None:
            _total_cd = _total_cd + organic_charge_density
        if include_clay_charge_density or include_organic_charge_density:
            results['total_charge_density'] = _total_cd
        
        # 1. STERN LAYER IDENTIFICATION
        if identify_stern_layer:
            print(f"\n" + "-"*80)
            print("STERN LAYER ANALYSIS")
            print("-"*80)
            stern_layer_results = self._identify_stern_layer(
                z_centers, ion_densities, surface_position, charge_dict, use_manual_peaks
            )
            results['stern_layer'] = stern_layer_results
        
        # 2. DEBYE LENGTH CALCULATION
        if calculate_debye_length:
            print(f"\n" + "-"*80)
            print("DEBYE LENGTH CALCULATION")
            print("-"*80)
            
            # Use OHP position if Stern layer was identified, otherwise use default
            ohp_distance = 5.0  # Default
            if identify_stern_layer and 'stern_layer' in results and 'ohp_position' in results['stern_layer']:
                ohp_distance = abs(results['stern_layer']['ohp_position'] - surface_position)
                print(f"  Using OHP position ({ohp_distance:.1f} Å from surface) to define diffuse layer start")
            else:
                print(f"  Using default diffuse layer start ({ohp_distance:.1f} Å from surface)")
            
            debye_results = self._calculate_debye_length(
                z_centers, potential, ion_densities, surface_position,
                temperature, dielectric_constant, charge_dict, bulk_reference_distance,
                ohp_distance, fit_method=debye_fit_method
            )
            results['debye_length'] = debye_results
        
        # 3. ADSORPTION MODE CLASSIFICATION
        if classify_adsorption_modes and identify_stern_layer:
            print(f"\n" + "-"*80)
            print("ION ADSORPTION MODE CLASSIFICATION")
            print("-"*80)
            adsorption_results = self._classify_adsorption_modes(
                ion_densities, z_centers, surface_position,
                stern_layer_results, n_frames, box_x, box_y, z_bin_width
            )
            results['adsorption_modes'] = adsorption_results
        
        # 4. GOUY-CHAPMAN COMPARISON
        if compare_gouy_chapman:
            print(f"\n" + "-"*80)
            print("GOUY-CHAPMAN THEORY COMPARISON")
            print("-"*80)
            gc_results = self._compare_gouy_chapman_theory(
                z_centers, potential, ion_densities, surface_position,
                surface_charge_density, temperature, dielectric_constant,
                charge_dict, bulk_reference_distance
            )
            results['gouy_chapman_comparison'] = gc_results
        
        # Store results
        self.results['edl_analysis'] = results
        
        # === SAVE CACHE ===
        if save_cache:
            try:
                print(f"\nSaving results to cache: {cache_file}")
                
                # Prepare data for saving
                save_dict = {
                    'z_centers': results['z_centers'],
                    'charge_density': results['charge_density'],
                    'electrostatic_potential': results['electrostatic_potential'],
                    'electric_field': results['electric_field'],
                    'ion_densities': results['ion_densities'],
                    'surface_position': results['surface_position'],
                    'surface_position_std': results['surface_position_std'],
                    'surface_charge_density': results['surface_charge_density'],
                    'metadata': results['metadata']
                }
                
                # Add optional analyses if computed
                if 'stern_layer' in results:
                    save_dict['stern_layer'] = results['stern_layer']
                if 'debye_length' in results:
                    save_dict['debye_length'] = results['debye_length']
                if 'adsorption_modes' in results:
                    save_dict['adsorption_modes'] = results['adsorption_modes']
                if 'gouy_chapman_comparison' in results:
                    save_dict['gouy_chapman_comparison'] = results['gouy_chapman_comparison']
                if 'organic_charge_density' in results:
                    save_dict['organic_charge_density'] = results['organic_charge_density']
                if 'organic_number_density' in results:
                    save_dict['organic_number_density'] = results['organic_number_density']
                if 'total_charge_density' in results:
                    save_dict['total_charge_density'] = results['total_charge_density']
                
                # Save to npz file
                np.savez_compressed(cache_file, **save_dict)
                print(f"Cache saved successfully!")
                
            except Exception as e:
                print(f"Warning: Cache save failed: {e}")
        
        # === PRINT SUMMARY REPORT ===
        if summary_report:
            self._print_edl_summary_report(results)

        # === SCIENTIFIC HIGHLIGHTS (always shown) ===
        self._print_scientific_highlights(results)

        print(f"\n" + "="*80)
        print("ELECTRICAL DOUBLE LAYER ANALYSIS COMPLETE")
        print("="*80)
        
        return results

    def analyze_electrical_double_layer_complete_OLD(self, clay_surface_sel, 
                                                    z_bin_width=0.5,
                                                    charge_dict=None,
                                                    dielectric_constant=78.0,
                                                    temperature=300.0,
                                                    bulk_reference_distance=0.0,
                                                    identify_stern_layer=True,
                                                    calculate_debye_length=True,
                                                    compare_gouy_chapman=True,
                                                    classify_adsorption_modes=True,
                                                    use_manual_peaks=False,
                                                    step=1,
                                                    njobs=1,
                                                    save_cache=True,
                                                    cache_file=None,
                                                    force_rerun=False,
                                                    center_box=True,
                                                    clay_surface_charge=None,
                                                    save_charge_profiles_csv=False,
                                                    include_clay_charge_density=False,
                                                    summary_report=False):
            """
            Comprehensive electrical double layer (EDL) analysis near clay surface.
            
            Calculates all key EDL properties including:
            - Charge density profile ρ(z)
            - Electrostatic potential ψ(z) via Poisson equation
            - Electric field E(z) = -dψ/dz
            - Debye screening length λ_D
            - Stern layer thickness (inner vs outer Helmholtz planes)
            - Surface charge density σ_surface
            - Ion adsorption modes (inner-sphere, outer-sphere, diffuse layer)
            - Comparison with Gouy-Chapman theory
            
            Parameters
            ----------
            clay_surface_sel : AtomGroup
                Selection of clay surface atoms for reference positioning
            z_bin_width : float, default=0.5
                Bin width for z-direction discretization (Å)
            charge_dict : dict, optional
                Dictionary of ion charges in elementary charge units
                Example: {'NA': 1.0, 'MG': 2.0, 'CL': -1.0}
                If None, uses common defaults
            dielectric_constant : float, default=78.0
                Relative permittivity of water (ε_r)
            temperature : float, default=300.0
                System temperature in Kelvin
            bulk_reference_distance : float, default=0.0
                Distance from surface considered as "bulk" reference (Å)
            identify_stern_layer : bool, default=True
                Calculate Stern layer thickness from ion density minima
            calculate_debye_length : bool, default=True
                Calculate Debye screening length from exponential fit
            compare_gouy_chapman : bool, default=True
                Compare MD results with Gouy-Chapman theory predictions
            classify_adsorption_modes : bool, default=True
                Classify ions into inner-sphere, outer-sphere, and diffuse layer
            use_manual_peaks : bool, default=False
                If True, use manual peak positions from analyze_ion_peaks_manual() for IHP/OHP.
                If False, use automatic peak finding from ion density profiles.
                Only takes effect if manual peaks have been previously set via analyze_ion_peaks_manual().
            step : int, default=1
                Analyze every nth frame
            njobs : int, default=1
                Number of parallel jobs for frame processing. Use -1 for all CPUs.
            save_cache : bool, default=True
                Save results to cache file for faster subsequent analysis
            cache_file : str, optional
                Custom cache filename. If None, auto-generates from parameters.
            force_rerun : bool, default=False
                Force recalculation even if cache exists
            center_box : bool, default=True
                If True, center the simulation box so z=0 is at box center.
                This allows proper use of 'prop z > 0' and 'prop z < 0' selections
                for top and bottom surfaces.
            clay_surface_charge : float, optional
                Total charge of the clay surface in elementary charge units (e).
                If None, calculated from clay_surface_sel atom charges.
                For charged clays (e.g., montmorillonite), this should be negative.
                Example: For 0.01 e/Å² and 3000 Å² area, use -30.0 e
            save_charge_profiles_csv : bool, default=False
                If True, saves charge density profiles to 'charge_density_profiles.csv'
                in the current working directory. CSV contains z-position, charge density
                and number density for each ion type, plus total charge density.
            include_clay_charge_density : bool, default=False
                If True, calculates and reports clay charge density alongside mobile ion
                charge density. Shows hierarchical breakdown: mobile ions, clay (static),
                and total system charge. Useful for comparing static vs mobile screening.
                Note: EDL analysis (Poisson, Stern, Debye) still uses mobile charge only.
            summary_report : bool, default=False
                If True, prints a formatted summary table of all EDL analysis results
                at the end, including surface properties, Stern layer, Debye length,
                bulk concentrations, and ion adsorption modes in easy-to-read tables.
            
            Returns
            -------
            dict
                Comprehensive EDL analysis results with keys:
                - 'z_centers': z-position array (Å)
                - 'charge_density': ρ(z) in e/Å³ (mobile ions only)
                - 'electrostatic_potential': ψ(z) in kT/e
                - 'electric_field': E(z) in kT/e/Å
                - 'ion_densities': {ion_type: density(z)} in ions/Å³
                - 'surface_position': z-coordinate of clay surface (Å)
                - 'surface_charge_density': σ_surface in e/Å²
                - 'stern_layer': dict with IHP, OHP positions and thicknesses
                - 'debye_length': dict with theoretical and fitted values (Å)
                - 'adsorption_modes': ion counts in each region (if requested)
                - 'gouy_chapman_comparison': theory vs MD (if requested)
                - 'clay_charge_density': ρ_clay(z) in e/Å³ (if include_clay_charge_density=True)
                - 'clay_number_density': clay atom density (if include_clay_charge_density=True)
                - 'total_charge_density': ρ_mobile + ρ_clay (if include_clay_charge_density=True)
                - 'metadata': calculation parameters and diagnostics
                - 'metadata': calculation parameters and diagnostics
            """
            
            print("\n" + "="*80)
            print("ELECTRICAL DOUBLE LAYER ANALYSIS")
            print("="*80)
            
            # Default charge dictionary
            if charge_dict is None:
                charge_dict = {
                    'NA': 1.0, 'K': 1.0, 'LI': 1.0, 'RB': 1.0, 'CS': 1.0,
                    'MG': 2.0, 'CA': 2.0, 'SR': 2.0, 'BA': 2.0,
                    'CL': -1.0, 'BR': -1.0, 'I': -1.0, 'F': -1.0
                }
            
            # === CACHE SETUP ===
            # Generate cache filename based on parameters
            if cache_file is None:
                # Create hash from key parameters
                cache_params = (
                    f"zbw{z_bin_width}_step{step}_T{temperature}_"
                    f"eps{dielectric_constant}_center{center_box}_"
                    f"ions{'_'.join(sorted(self.ions.keys()))}"
                )
                cache_hash = hashlib.md5(cache_params.encode()).hexdigest()[:12]
                cache_dir = os.path.join(os.path.dirname(self.traj), '.edl_cache')
                os.makedirs(cache_dir, exist_ok=True)
                cache_file = os.path.join(cache_dir, f"edl_analysis_{cache_hash}.npz")
            
            # Check cache
            if not force_rerun and os.path.exists(cache_file):
                try:
                    print(f"\nLoading cached EDL analysis from: {cache_file}")
                    cached_data = np.load(cache_file, allow_pickle=True)
                    
                    # Reconstruct results dictionary
                    results = {
                        'z_centers': cached_data['z_centers'],
                        'charge_density': cached_data['charge_density'],
                        'electrostatic_potential': cached_data['electrostatic_potential'],
                        'electric_field': cached_data['electric_field'],
                        'ion_densities': cached_data['ion_densities'].item(),
                        'surface_position': float(cached_data['surface_position']),
                        'surface_position_std': float(cached_data['surface_position_std']),
                        'surface_charge_density': float(cached_data['surface_charge_density']),
                        'metadata': cached_data['metadata'].item()
                    }
                    
                    # Load optional analyses if present
                    if 'stern_layer' in cached_data:
                        results['stern_layer'] = cached_data['stern_layer'].item()
                    if 'debye_length' in cached_data:
                        results['debye_length'] = cached_data['debye_length'].item()
                    if 'adsorption_modes' in cached_data:
                        results['adsorption_modes'] = cached_data['adsorption_modes'].item()
                    if 'gouy_chapman_comparison' in cached_data:
                        results['gouy_chapman_comparison'] = cached_data['gouy_chapman_comparison'].item()
                    
                    self.results['edl_analysis'] = results
                    print("Cached data loaded successfully!")
                    return results
                    
                except Exception as e:
                    print(f"Warning: Cache load failed ({e}), recalculating...")
            
            # Physical constants
            k_B = 1.381e-23  # J/K
            e = 1.602e-19    # C
            epsilon_0 = 8.854e-12  # F/m
            N_A = 6.022e23   # Avogadro's number
            
            # Get box dimensions
            box_x = self.u.dimensions[0]
            box_y = self.u.dimensions[1]
            box_z = self.u.dimensions[2]
            box_volume = box_x * box_y * box_z  # Å³
            
            # Calculate z-offset for centering
            if center_box:
                z_offset = box_z / 2
                print(f"  Centering box: z_offset = {z_offset:.2f} Å")
            else:
                z_offset = 0.0
            
            # Determine z-range and create bins
            if center_box:
                # Center box around z=0
                half_box = box_z / 2
                z_min = -half_box
                z_max = half_box
            else:
                # Use original coordinate system
                z_min = 0
                z_max = box_z
            
            z_bins = np.arange(z_min, z_max + z_bin_width, z_bin_width)
            z_centers = (z_bins[:-1] + z_bins[1:]) / 2
            n_bins = len(z_centers)
            
            print(f"\nSystem configuration:")
            print(f"  Box dimensions: {box_x:.1f} × {box_y:.1f} × {box_z:.1f} Å")
            print(f"  Box centering: {'Enabled (z=0 at center)' if center_box else 'Disabled (original coordinates)'}")
            print(f"  Z-range: {z_min:.2f} to {z_max:.2f} Å")
            print(f"  Z-bin width: {z_bin_width} Å")
            print(f"  Number of z-bins: {n_bins}")
            print(f"  Temperature: {temperature} K")
            print(f"  Dielectric constant: {dielectric_constant}")
            
            # Print clay surface selection info
            n_clay_atoms = len(clay_surface_sel)
            print(f"\nClay surface selection:")
            print(f"  Number of atoms: {n_clay_atoms}")
            if n_clay_atoms == 0:
                raise ValueError("No atoms found in clay_surface_sel! Check your selection string.")
            
            # Determine clay surface position (average z-position)
            clay_surface_positions = []
            for ts in self.u.trajectory[::step]:
                clay_z_raw = clay_surface_sel.positions[:, 2]
                # Apply centering offset
                clay_z_centered = clay_z_raw - z_offset
                clay_surface_positions.append(np.mean(clay_z_centered))
            
            surface_position = np.mean(clay_surface_positions)
            surface_std = np.std(clay_surface_positions)
            
            print(f"\nClay surface analysis:")
            print(f"  Average z-position: {surface_position:.2f} ± {surface_std:.2f} Å")
            
            # Print z-range of clay atoms for verification
            self.u.trajectory[0]  # Go to first frame
            clay_z_positions = clay_surface_sel.positions[:, 2] - z_offset
            z_min_clay = np.min(clay_z_positions)
            z_max_clay = np.max(clay_z_positions)
            print(f"  Z-range: {z_min_clay:.2f} to {z_max_clay:.2f} Å (spread: {z_max_clay - z_min_clay:.2f} Å)")
            
            # Warn if selection might span both surfaces
            spread = z_max_clay - z_min_clay
            if spread > (box_z / 3):
                print(f"  WARNING: Clay selection spans {spread:.1f} Å")
                print(f"     This might include BOTH top and bottom surfaces!")
                if center_box:
                    print(f"     With centering enabled, use 'prop z > 0' (top) or 'prop z < 0' (bottom).")
                else:
                    print(f"     Enable center_box=True to use 'prop z > 0' / 'prop z < 0' selections.")
            
            # Initialize storage arrays
            ion_densities = {ion_name: np.zeros(n_bins) for ion_name in self.ions.keys()}
            charge_density = np.zeros(n_bins)
            
            # Calculate ion density and charge density profiles
            print(f"\nCalculating ion density profiles...")
            
            # === PARALLEL PROCESSING ===
            total_frames = len(self.u.trajectory[::step])
            
            # Determine number of jobs
            if njobs == -1:
                import multiprocessing
                njobs = multiprocessing.cpu_count()
            
            # Use parallel processing if njobs > 1
            if njobs > 1 and total_frames > njobs:
                from concurrent.futures import ProcessPoolExecutor, as_completed
                
                print(f"  Using {njobs} parallel workers for {total_frames} frames")
                
                # Create ion selection dictionary for workers
                ion_sel_dict = {}
                for ion_name, ion_atoms in self.ions.items():
                    # Skip empty ion groups
                    if len(ion_atoms) == 0:
                        continue
                    # Reconstruct selection using atom indices (most reliable)
                    indices_str = ' '.join(map(str, ion_atoms.indices))
                    ion_sel_dict[ion_name] = f"index {indices_str}"
                
                # Split frames into chunks
                frame_indices = list(range(0, len(self.u.trajectory), step))
                chunk_size = max(1, len(frame_indices) // njobs)
                frame_chunks = []
                
                for i in range(0, len(frame_indices), chunk_size):
                    chunk_indices = frame_indices[i:i+chunk_size]
                    if len(chunk_indices) > 0:
                        start_frame = chunk_indices[0]
                        end_frame = chunk_indices[-1] + step
                        frame_chunks.append((start_frame, end_frame, step))
                
                # Execute workers in parallel
                with ProcessPoolExecutor(max_workers=njobs) as executor:
                    # Submit all tasks
                    futures = []
                    for chunk in frame_chunks:
                        future = executor.submit(
                            _calculate_edl_density_worker,
                            self.top, self.traj, chunk,
                            ion_sel_dict, charge_dict, z_bins,
                            box_x, box_y, z_bin_width, z_offset
                        )
                        futures.append(future)
                    
                    # Collect results
                    completed = 0
                    n_frames = 0
                    for future in as_completed(futures):
                        result = future.result()
                        
                        # Accumulate densities
                        for ion_name in result['ion_densities'].keys():
                            ion_densities[ion_name] += result['ion_densities'][ion_name]
                        charge_density += result['charge_density']
                        n_frames += result['n_frames']
                        
                        completed += 1
                        print(f"    Worker {completed}/{len(futures)} completed ({result['n_frames']} frames)")
                
                # Average over frames
                for ion_name in ion_densities.keys():
                    ion_densities[ion_name] /= n_frames
                charge_density /= n_frames
                
            else:
                # Serial processing
                if njobs > 1:
                    print(f"  Using serial processing (insufficient frames for parallelization)")
                
                n_frames = 0
                for ts in self.u.trajectory[::step]:
                    for ion_name, ion_atoms in self.ions.items():
                        if len(ion_atoms) == 0:
                            continue
                        
                        # Get ion z-positions and apply centering offset
                        ion_z = ion_atoms.positions[:, 2] - z_offset
                        
                        # Bin ions
                        hist, _ = np.histogram(ion_z, bins=z_bins)
                        
                        # Convert to number density (ions/Å³)
                        bin_volume = box_x * box_y * z_bin_width
                        density = hist / bin_volume
                        
                        ion_densities[ion_name] += density
                        
                        # Add to charge density
                        ion_charge = self._get_ion_charge(ion_name, charge_dict)
                        charge_density += density * ion_charge
                    
                    n_frames += 1
                
                # Average over frames
                for ion_name in ion_densities.keys():
                    ion_densities[ion_name] /= n_frames
                charge_density /= n_frames
            
            print(f"  Processed {n_frames} frames")
            
            # === CLAY CHARGE DENSITY (OPTIONAL) ===
            clay_charge_density = None
            clay_number_density = None
            total_clay_charge = None
            
            if include_clay_charge_density:
                print(f"\nCalculating clay charge density profile...")
                
                # Method 1: Use ALL clay atoms from initialization (preferred)
                all_clay_atoms = None
                if hasattr(self, 'clay_sel') and self.clay_sel is not None:
                    all_clay_atoms = self.clay_sel
                    print(f"  Using clay selection from initialization: all clay atoms")
                    print(f"  Total clay atoms: {len(all_clay_atoms)}")
                else:
                    # Method 2: Fallback - extract resname from clay_surface_sel
                    print("  Clay selection not found in initialization, attempting fallback...")
                    clay_resnames = np.unique(clay_surface_sel.resnames)
                    if len(clay_resnames) > 0:
                        clay_resname = clay_resnames[0]
                        print(f"  Extracted clay resname: {clay_resname}")
                        try:
                            all_clay_atoms = self.u.select_atoms(f"resname {clay_resname}")
                            print(f"  Total clay atoms: {len(all_clay_atoms)}")
                        except Exception as e:
                            print(f"  Warning: Could not select clay atoms by resname: {e}")
                    else:
                        print("  Warning: Could not determine clay resname from surface selection")
                
                # Calculate clay charge density if we have atoms
                if all_clay_atoms is not None and len(all_clay_atoms) > 0:
                    try:
                        # Get total clay charge (use first frame - clay doesn't move)
                        self.u.trajectory[0]
                        total_clay_charge_sum = np.sum(all_clay_atoms.charges)
                        total_clay_charge = total_clay_charge_sum  # Store for later use
                        print(f"  Total clay charge: {total_clay_charge:+.4f} e")
                        
                        # Calculate clay density and charge density profiles (average over a few frames)
                        clay_number_density = np.zeros(n_bins)
                        clay_charge_density = np.zeros(n_bins)
                        
                        # Sample only a few frames for clay (it doesn't move much)
                        clay_sample_frames = min(100, n_frames)  # Sample 100 frames max
                        clay_step = max(1, n_frames // clay_sample_frames)
                        
                        n_clay_frames = 0
                        for ts in self.u.trajectory[::clay_step]:
                            # Get clay z-positions and apply centering
                            clay_z = all_clay_atoms.positions[:, 2] - z_offset
                            clay_charges = all_clay_atoms.charges
                            
                            # Bin clay atoms for number density
                            hist, _ = np.histogram(clay_z, bins=z_bins)
                            bin_volume = box_x * box_y * z_bin_width
                            clay_number_density += hist / bin_volume
                            
                            # Bin clay charge density
                            charge_hist, _ = np.histogram(clay_z, bins=z_bins, weights=clay_charges)
                            clay_charge_density += charge_hist / bin_volume
                            
                            n_clay_frames += 1
                        
                        # Average over sampled frames
                        clay_number_density /= n_clay_frames
                        clay_charge_density /= n_clay_frames
                        
                        print(f"  Sampled {n_clay_frames} frames for density profile")
                        print(f"  Clay charge density range: {np.min(clay_charge_density):.6f} to {np.max(clay_charge_density):.6f} e/Å³")
                        
                    except Exception as e:
                        print(f"  Warning: Could not calculate clay charge density: {e}")
                        clay_charge_density = None
                        clay_number_density = None
                else:
                    print("  Warning: Skipping clay charge density calculation (no clay atoms found)")
            
            # Determine bulk region for concentration calculation
            z_min = np.min(z_centers)
            z_max = np.max(z_centers)
            if abs(surface_position) > 10.0:  # Centered system
                if surface_position > 0:  # Top surface
                    bulk_mask = (z_centers < (surface_position - bulk_reference_distance)) & \
                            (z_centers > z_min + 2.0)
                else:  # Bottom surface
                    bulk_mask = (z_centers > (surface_position + bulk_reference_distance)) & \
                            (z_centers < z_max - 2.0)
            else:  # Asymmetric system
                bulk_mask = (z_centers > (surface_position + bulk_reference_distance)) & \
                        (z_centers < z_max - 2.0)
            
            if not np.any(bulk_mask):
                # Fallback
                if surface_position > 0:
                    bulk_mask = z_centers < (surface_position - 5.0)
                else:
                    bulk_mask = z_centers > (surface_position + 5.0)
                if not np.any(bulk_mask):
                    bulk_mask = np.abs(z_centers - surface_position) > 5.0
            
            # Avogadro's number for concentration conversion
            N_A = 6.02214076e23
            
            # Print ion density statistics
            print(f"\nIon density statistics:")
            for ion_name, density in ion_densities.items():
                if np.max(density) > 0:
                    charge = self._get_ion_charge(ion_name, charge_dict)
                    
                    # Max peak density
                    max_density = np.max(density)
                    max_molar = max_density * (1e10)**3 / N_A / 1000
                    
                    # Bulk average density
                    bulk_density = np.mean(density[bulk_mask])
                    bulk_molar = bulk_density * (1e10)**3 / N_A / 1000
                    
                    print(f"  {ion_name} (q={charge:+.0f}e):")
                    print(f"    Peak:  density = {max_density:.6f} ions/Å³,  concentration = {max_molar:.4f} M")
                    print(f"    Bulk:  density = {bulk_density:.6f} ions/Å³,  concentration = {bulk_molar:.4f} M")
            
            # Create charge density breakdown table
            print(f"\nCharge density breakdown:")
            print("="*80)
            
            # Calculate charge density contribution for each ion
            ion_charge_densities = {}
            mobile_breakdown_table = []
            
            for ion_name, density in ion_densities.items():
                charge = self._get_ion_charge(ion_name, charge_dict)
                ion_charge_density = density * charge  # e/Å³
                ion_charge_densities[ion_name] = ion_charge_density
                
                # Calculate statistics
                integrated_charge = _trapezoid(ion_charge_density, dx=z_bin_width)
                max_charge_density = np.max(np.abs(ion_charge_density))
                
                mobile_breakdown_table.append({
                    'Ion': ion_name,
                    'Charge': f'{charge:+.0f}e',
                    'Integrated_Charge_eA': integrated_charge,
                    'Max_Charge_Density_e_per_A3': max_charge_density,
                    'Contribution_%': 0.0  # Will calculate after total
                })
            
            # Calculate mobile ion percentages (relative to mobile total)
            mobile_total_abs_charge = sum(abs(row['Integrated_Charge_eA']) for row in mobile_breakdown_table)
            for row in mobile_breakdown_table:
                if mobile_total_abs_charge > 0:
                    row['Contribution_%'] = 100 * abs(row['Integrated_Charge_eA']) / mobile_total_abs_charge
            
            # Calculate mobile subtotal
            mobile_total_charge = sum(row['Integrated_Charge_eA'] for row in mobile_breakdown_table)
            
            # Print hierarchical breakdown
            import pandas as pd
            
            # Calculate total charge in electrons (multiply by XY area)
            xy_area = box_x * box_y
            mobile_total_charge_electrons = mobile_total_charge * xy_area
            
            print("\n" + "="*80)
            print("MOBILE IONS (standard EDL analysis):")
            print("-"*80)
            df_mobile = pd.DataFrame(mobile_breakdown_table)
            print(df_mobile.to_string(index=False))
            print("-"*80)
            print(f"Mobile subtotal (per area):  {mobile_total_charge:+.6f} e/Å²")
            print(f"Mobile subtotal (total):     {mobile_total_charge_electrons:+.2f} e  (over {xy_area:.1f} Å² area)")
            print("="*80)
            
            # Add clay charge density if requested
            if include_clay_charge_density and clay_charge_density is not None:
                # Use actual total clay charge (not integrated from profile)
                clay_total_charge_electrons = total_clay_charge  # Direct sum, already in electrons
                clay_integrated_charge = total_clay_charge / xy_area  # Convert to charge per area
                clay_max_charge_density = np.max(clay_charge_density)  # Most positive
                clay_min_charge_density = np.min(clay_charge_density)  # Most negative
                
                # Find z-positions of max and min charge densities
                max_idx = np.argmax(clay_charge_density)
                min_idx = np.argmin(clay_charge_density)
                z_at_max = z_centers[max_idx]
                z_at_min = z_centers[min_idx]
                distance_max_from_surface = abs(z_at_max - surface_position)
                distance_min_from_surface = abs(z_at_min - surface_position)
                
                print("\nSTATIC CHARGES (clay atoms):")
                print("-"*80)
                print(f"{'Type':<6} {'Charge':<8} {'Integrated_Charge_eA':>22} {'Max_Density (e/Å³)':>22} {'Min_Density (e/Å³)':>22}")
                print(f"{'Clay':<6} {'varies':<8} {clay_integrated_charge:>22.6f} {clay_max_charge_density:>22.6f} {clay_min_charge_density:>22.6f}")
                print("-"*80)
                print(f"  Max density location: z = {z_at_max:+.2f} Å  ({distance_max_from_surface:.2f} Å from surface at {surface_position:+.2f} Å)")
                print(f"  Min density location: z = {z_at_min:+.2f} Å  ({distance_min_from_surface:.2f} Å from surface at {surface_position:+.2f} Å)")
                print("-"*80)
                print(f"Clay subtotal (per area):    {clay_integrated_charge:+.6f} e/Å²")
                print(f"Clay subtotal (total):       {clay_total_charge_electrons:+.6f} e")
                print("="*80)
                
                # Grand total
                total_system_charge_per_area = mobile_total_charge + clay_integrated_charge
                total_system_charge_electrons = mobile_total_charge_electrons + clay_total_charge_electrons
                total_abs_charge = abs(mobile_total_charge) + abs(clay_integrated_charge)
                mobile_contribution = (abs(mobile_total_charge) / total_abs_charge * 100) if total_abs_charge > 0 else 0.0
                clay_contribution = (abs(clay_integrated_charge) / total_abs_charge * 100) if total_abs_charge > 0 else 0.0
                
                print("\nTOTAL SYSTEM CHARGE (neutrality check):")
                print("-"*80)
                print(f"Integrated (per area):   {total_system_charge_per_area:+.6f} e/Å²")
                print(f"Total charge:            {total_system_charge_electrons:+.2f} e  (should be ≈0)")
                print(f"Mobile contributes:      {mobile_contribution:5.1f}% of total absolute charge")
                print(f"Clay contributes:        {clay_contribution:5.1f}% of total absolute charge")
                print("="*80)
            else:
                # Show only mobile total (current behavior when clay not included)
                mobile_total_charge_electrons = mobile_total_charge * xy_area
                print(f"\nTotal mobile charge (per area): {mobile_total_charge:+.6f} e/Å²")
                print(f"Total mobile charge (total):    {mobile_total_charge_electrons:+.2f} e")
                print("="*80)
            
            # Save detailed charge density profiles to CSV
            csv_filename = 'charge_density_profiles.csv'
            print(f"\nSaving detailed charge density profiles to: {csv_filename}")
            
            # Create dataframe with z-positions and all charge densities
            profile_data = {'z_position_A': z_centers}
            
            # Add each ion's charge density contribution
            for ion_name, ion_charge_dens in ion_charge_densities.items():
                charge = self._get_ion_charge(ion_name, charge_dict)
                profile_data[f'{ion_name}_charge_density_e_per_A3'] = ion_charge_dens
                profile_data[f'{ion_name}_number_density_per_A3'] = ion_densities[ion_name]
            
            # Add mobile total charge density
            profile_data['Mobile_charge_density_e_per_A3'] = charge_density
            
            # Add clay charge density if calculated
            if include_clay_charge_density and clay_charge_density is not None:
                profile_data['Clay_charge_density_e_per_A3'] = clay_charge_density
                profile_data['Clay_number_density_per_A3'] = clay_number_density
                profile_data['Total_charge_density_e_per_A3'] = charge_density + clay_charge_density
            else:
                profile_data['Total_charge_density_e_per_A3'] = charge_density
            
            # Save CSV if requested
            if save_charge_profiles_csv:
                df_profiles = pd.DataFrame(profile_data)
                df_profiles.to_csv(csv_filename, index=False, float_format='%.8e')
                print(f"  Saved charge density profiles to: {csv_filename}")
                print(f"  ({len(z_centers)} z-positions, columns: z_position, {', '.join([f'{ion}_charge_density' for ion in ion_charge_densities.keys()])}, Total)")
            
            # Check charge neutrality
            total_charge = _trapezoid(charge_density, dx=z_bin_width)
            xy_area = box_x * box_y
            print(f"\nCharge neutrality check:")
            print(f"  Total integrated charge: {total_charge:.6f} e·Å")
            print(f"  Charge per area: {total_charge/xy_area:.6f} e/Å²")
            
            if abs(total_charge) > 1e-3:
                print(f"  Warning: System not charge neutral!")
            else:
                print(f"  System is approximately charge neutral")
            
            # Calculate electrostatic potential via Poisson equation
            print(f"\nSolving Poisson equation for electrostatic potential...")
            potential, electric_field = self._solve_poisson_1d_edl(
                charge_density, z_bin_width, dielectric_constant, temperature
            )
            
            print(f"  Potential range: {np.min(potential):.3f} to {np.max(potential):.3f} kT/e")
            print(f"  Electric field range: {np.min(electric_field):.3f} to {np.max(electric_field):.3f} kT/e/Å")
            
            # Calculate surface charge density
            surface_bin_idx = np.argmin(np.abs(z_centers - surface_position))
            
            # Calculate surface charge density
            print(f"\nClay surface charge analysis:")
            print(f"  Surface area: {xy_area:.2f} Å² ({box_x:.2f} × {box_y:.2f})")
            
            # Method 1: From clay atom charges (preferred)
            if clay_surface_charge is None:
                try:
                    # Sum ALL clay atom charges (entire layer, including wrapped portions).
                    # For a symmetric clay (montmorillonite, smectite) with PBC, the layer
                    # charge is shared equally between the two exposed faces:
                    #   σ = Q_total_layer / (2 × A_face)
                    self.u.trajectory[0]
                    clay_resname = clay_surface_sel.resnames[0]
                    
                    clay_full_sel = self.u.select_atoms(f"resname {clay_resname}")
                    
                    print(f"  Surface selection: {len(clay_surface_sel)} atoms ({clay_surface_sel.names[0]} type)")
                    print(f"  Total clay atoms: {len(clay_full_sel)} atoms (all types)")
                    print(f"  Atom types: {np.unique(clay_full_sel.names)}")
                    
                    total_layer_charge = np.sum(clay_full_sel.charges)
                    # Each face sees half the total layer charge
                    total_clay_charge = total_layer_charge / 2.0
                    print(f"  Source: All clay atoms (resname {clay_resname}), shared equally between 2 faces")
                    print(f"  Total layer charge: {total_layer_charge:.4f} e")
                    print(f"  Per-face charge (layer / 2): {total_clay_charge:.4f} e")
                except Exception as e:
                    print(f"  Warning: Could not calculate clay surface charge ({e})")
                    print(f"     Assuming neutral clay (σ=0). Specify clay_surface_charge parameter.")
                    total_clay_charge = 0.0
            else:
                total_clay_charge = clay_surface_charge
                print(f"  Source: User-specified")
                print(f"  Total charge: {total_clay_charge:.4f} e")
            
            # Surface charge density: per-face charge / face area
            surface_charge_density = total_clay_charge / xy_area
            
            _uc_area = 46.72  # Å² per montmorillonite unit cell
            print(f"  Surface charge density:")
            print(f"    σ_surface = {surface_charge_density:.6f} e/Å²")
            print(f"    σ_surface = {surface_charge_density * _uc_area:.4f} e/unit cell  (a_uc = {_uc_area} Å²)")
            print(f"    σ_surface = {surface_charge_density * 1.602e-19 / (1e-10)**2:.6f} C/m²")
            
            # Initialize results dictionary
            results = {
                'z_centers': z_centers,
                'charge_density': charge_density,  # Mobile ions only
                'electrostatic_potential': potential,
                'electric_field': electric_field,
                'ion_densities': ion_densities,
                'surface_position': surface_position,
                'surface_position_std': surface_std,
                'surface_charge_density': surface_charge_density,
                'metadata': {
                    'n_frames': n_frames,
                    'z_bin_width': z_bin_width,
                    'temperature': temperature,
                    'dielectric_constant': dielectric_constant,
                    'box_dimensions': (box_x, box_y, box_z),
                    'charge_dict': charge_dict,
                    'charge_neutrality': abs(total_charge) < 1e-3,
                    'include_clay_charge_density': include_clay_charge_density
                }
            }
            
            # Add clay charge density if calculated
            if include_clay_charge_density and clay_charge_density is not None:
                results['clay_charge_density'] = clay_charge_density
                results['clay_number_density'] = clay_number_density
                results['total_charge_density'] = charge_density + clay_charge_density  # Mobile + clay
            
            # 1. STERN LAYER IDENTIFICATION
            if identify_stern_layer:
                print(f"\n" + "-"*80)
                print("STERN LAYER ANALYSIS")
                print("-"*80)
                stern_layer_results = self._identify_stern_layer(
                    z_centers, ion_densities, surface_position, charge_dict, use_manual_peaks
                )
                results['stern_layer'] = stern_layer_results
            
            # 2. DEBYE LENGTH CALCULATION
            if calculate_debye_length:
                print(f"\n" + "-"*80)
                print("DEBYE LENGTH CALCULATION")
                print("-"*80)
                
                # Use OHP position if Stern layer was identified, otherwise use default
                ohp_distance = 5.0  # Default
                if identify_stern_layer and 'stern_layer' in results and 'ohp_position' in results['stern_layer']:
                    ohp_distance = abs(results['stern_layer']['ohp_position'] - surface_position)
                    print(f"  Using OHP position ({ohp_distance:.1f} Å from surface) to define diffuse layer start")
                else:
                    print(f"  Using default diffuse layer start ({ohp_distance:.1f} Å from surface)")
                
                debye_results = self._calculate_debye_length(
                    z_centers, potential, ion_densities, surface_position,
                    temperature, dielectric_constant, charge_dict, bulk_reference_distance,
                    ohp_distance
                )
                results['debye_length'] = debye_results
            
            # 3. ADSORPTION MODE CLASSIFICATION
            if classify_adsorption_modes and identify_stern_layer:
                print(f"\n" + "-"*80)
                print("ION ADSORPTION MODE CLASSIFICATION")
                print("-"*80)
                adsorption_results = self._classify_adsorption_modes(
                    ion_densities, z_centers, surface_position,
                    stern_layer_results, n_frames, box_x, box_y, z_bin_width
                )
                results['adsorption_modes'] = adsorption_results
            
            # 4. GOUY-CHAPMAN COMPARISON
            if compare_gouy_chapman:
                print(f"\n" + "-"*80)
                print("GOUY-CHAPMAN THEORY COMPARISON")
                print("-"*80)
                gc_results = self._compare_gouy_chapman_theory(
                    z_centers, potential, ion_densities, surface_position,
                    surface_charge_density, temperature, dielectric_constant,
                    charge_dict, bulk_reference_distance
                )
                results['gouy_chapman_comparison'] = gc_results
            
            # Store results
            self.results['edl_analysis'] = results
            
            # === SAVE CACHE ===
            if save_cache:
                try:
                    print(f"\nSaving results to cache: {cache_file}")
                    
                    # Prepare data for saving
                    save_dict = {
                        'z_centers': results['z_centers'],
                        'charge_density': results['charge_density'],
                        'electrostatic_potential': results['electrostatic_potential'],
                        'electric_field': results['electric_field'],
                        'ion_densities': results['ion_densities'],
                        'surface_position': results['surface_position'],
                        'surface_position_std': results['surface_position_std'],
                        'surface_charge_density': results['surface_charge_density'],
                        'metadata': results['metadata']
                    }
                    
                    # Add optional analyses if computed
                    if 'stern_layer' in results:
                        save_dict['stern_layer'] = results['stern_layer']
                    if 'debye_length' in results:
                        save_dict['debye_length'] = results['debye_length']
                    if 'adsorption_modes' in results:
                        save_dict['adsorption_modes'] = results['adsorption_modes']
                    if 'gouy_chapman_comparison' in results:
                        save_dict['gouy_chapman_comparison'] = results['gouy_chapman_comparison']
                    
                    # Save to npz file
                    np.savez_compressed(cache_file, **save_dict)
                    print(f"Cache saved successfully!")
                    
                except Exception as e:
                    print(f"Warning: Cache save failed: {e}")
            
            # === PRINT SUMMARY REPORT ===
            if summary_report:
                self._print_edl_summary_report(results)
            
            print(f"\n" + "="*80)
            print("ELECTRICAL DOUBLE LAYER ANALYSIS COMPLETE")
            print("="*80)
            




    def analyze_edl_both_surfaces(self, clay_surface_top, clay_surface_bottom,
                                  top_peak_positions=None, bottom_peak_positions=None,
                                  print_comparison=True,
                                  debye_fit_method='default',
                                  **edl_params):
        """
        Analyze EDL for both top and bottom clay surfaces and compare results.
        
        Convenience method that runs analyze_electrical_double_layer_complete() for
        both surfaces with automatic peak detection setup and returns organized results.
        
        Parameters
        ----------
        clay_surface_top : AtomGroup
            Selection of top clay surface atoms
        clay_surface_bottom : AtomGroup
            Selection of bottom clay surface atoms
        top_peak_positions : dict, optional
            Manual peak positions for top surface, e.g. {'Na': [21.9, 19.7], 'Cl': [15.1]}
            If None, uses automatic peak detection
        bottom_peak_positions : dict, optional
            Manual peak positions for bottom surface, e.g. {'Na': [-23.7, -22.1], 'Cl': [-15.3]}
            If None, uses automatic peak detection
        print_comparison : bool, default=True
            If True, prints side-by-side comparison of key metrics
        debye_fit_method : str, default='default'
            How to fit the Debye length.  Passed to
            analyze_electrical_double_layer_complete as ``debye_fit_method``.
            Options (see _calculate_debye_length for full docs):
            'default'          – full-diffuse-layer exponential fit (original)
            'theoretical_only' – no fitting; report λ_D,theory only
                                 **RECOMMENDED** for I ≥ 0.34 M (Bourg & Sposito 2011 §3.4)
            'fit_far'          – exponential fit beyond 12 Å
            'gouy_chapman'     – non-linear Gouy-Chapman fit
            'charge_decay'     – log-linear fit of |ρ(z)|
        **edl_params : dict
            Additional parameters passed to analyze_electrical_double_layer_complete()
            Common parameters: z_bin_width, temperature, dielectric_constant, step, njobs, etc.
            
        Returns
        -------
        dict
            Results dictionary with keys 'top' and 'bottom', each containing full EDL analysis
            
        Examples
        --------
        >>> results = occ_analysis.analyze_edl_both_surfaces(
        ...     clay_surface_top=clay_surface_top,
        ...     clay_surface_bottom=clay_surface_bottom,
        ...     top_peak_positions={'Na': [21.9, 19.7], 'Cl': [15.1]},
        ...     bottom_peak_positions={'Na': [-23.7, -22.1], 'Cl': [-15.3]},
        ...     debye_fit_method='theoretical_only',
        ...     center_box=True,
        ...     z_bin_width=0.2,
        ...     njobs=5
        ... )
        >>> print(results['top']['surface_charge_density'])
        >>> print(results['bottom']['surface_charge_density'])
        """
        
        print("\n" + "="*80)
        print("DUAL SURFACE EDL ANALYSIS")
        print("="*80)

        # inject debye_fit_method so both surface calls pick it up
        edl_params['debye_fit_method'] = debye_fit_method

        if debye_fit_method == 'theoretical_only':
            print("  ℹ debye_fit_method='theoretical_only' — λ_D,theory only (no fit).")
            print("      Recommended for I ≥ 0.34 M (Bourg & Sposito 2011, §3.4).")
        elif debye_fit_method != 'default':
            print(f"  ℹ debye_fit_method='{debye_fit_method}'")

        # Set manual peaks for bottom surface if provided
        if bottom_peak_positions is not None:
            print("\nSetting manual peaks for BOTTOM surface...")
            self.analyze_ion_peaks_manual(
                peak_positions_dict=bottom_peak_positions,
                show_plot=False
            )
        
        # Analyze bottom surface
        print("\n" + "="*80)
        print("ANALYZING BOTTOM SURFACE")
        print("="*80)
        edl_bottom = self.analyze_electrical_double_layer_complete(
            clay_surface_sel=clay_surface_bottom,
            use_manual_peaks=(bottom_peak_positions is not None),
            **edl_params
        )
        
        # Set manual peaks for top surface if provided
        if top_peak_positions is not None:
            print("\nSetting manual peaks for TOP surface...")
            self.analyze_ion_peaks_manual(
                peak_positions_dict=top_peak_positions,
                show_plot=False
            )
        
        # Analyze top surface
        print("\n" + "="*80)
        print("ANALYZING TOP SURFACE")
        print("="*80)
        edl_top = self.analyze_electrical_double_layer_complete(
            clay_surface_sel=clay_surface_top,
            use_manual_peaks=(top_peak_positions is not None),
            **edl_params
        )
        
        # Organize results
        results = {
            'top': edl_top,
            'bottom': edl_bottom
        }
        
        # Print comparison if requested
        if print_comparison:
            self._print_edl_comparison(edl_top, edl_bottom)
        
        return results
    
    def _print_edl_comparison(self, edl_top, edl_bottom):
        """Print side-by-side comparison of top and bottom EDL analyses"""
        
        print("\n" + "="*80)
        print("EDL COMPARISON: Top vs Bottom Surfaces".center(80))
        print("="*80)
        
        # Surface properties
        print(f"\n{'Property':<35} {'Bottom':>20} {'Top':>20}")
        print("-"*80)
        print(f"{'Surface position (Å)':<35} {edl_bottom['surface_position']:>20.2f} {edl_top['surface_position']:>20.2f}")
        print(f"{'Surface charge density (e/Å²)':<35} {edl_bottom['surface_charge_density']:>20.6f} {edl_top['surface_charge_density']:>20.6f}")
        
        # Stern layer
        if 'stern_layer' in edl_bottom and 'stern_layer' in edl_top:
            print(f"\n{'Stern Layer':<35} {'Bottom':>20} {'Top':>20}")
            print("-"*80)
            
            ihp_dist_bottom = abs(edl_bottom['stern_layer']['ihp_position'] - edl_bottom['surface_position'])
            ihp_dist_top = abs(edl_top['stern_layer']['ihp_position'] - edl_top['surface_position'])
            print(f"{'IHP distance from surface (Å)':<35} {ihp_dist_bottom:>20.2f} {ihp_dist_top:>20.2f}")
            
            print(f"{'Stern thickness (Å)':<35} {edl_bottom['stern_layer']['stern_thickness']:>20.2f} {edl_top['stern_layer']['stern_thickness']:>20.2f}")
        
        # Debye length
        if 'debye_length' in edl_bottom and 'debye_length' in edl_top:
            print(f"\n{'Debye Length':<35} {'Bottom':>20} {'Top':>20}")
            print("-"*80)
            print(f"{'Theoretical (Å)':<35} {edl_bottom['debye_length']['lambda_D_theoretical']:>20.2f} {edl_top['debye_length']['lambda_D_theoretical']:>20.2f}")
            if edl_bottom['debye_length'].get('lambda_D_fitted') and edl_top['debye_length'].get('lambda_D_fitted'):
                print(f"{'Fitted (Å)':<35} {edl_bottom['debye_length']['lambda_D_fitted']:>20.2f} {edl_top['debye_length']['lambda_D_fitted']:>20.2f}")
        
        # Symmetry assessment
        print(f"\n{'Symmetry Assessment':<35}")
        print("-"*80)
        charge_diff = abs(edl_top['surface_charge_density'] - edl_bottom['surface_charge_density'])
        charge_avg = (abs(edl_top['surface_charge_density']) + abs(edl_bottom['surface_charge_density'])) / 2
        if charge_avg > 0:
            symmetry = (1 - charge_diff / charge_avg) * 100
            print(f"{'Charge density symmetry (%)':<35} {symmetry:>20.1f}")
        
        print("="*80)

    # -------------------------------------------------------------------------

    def _print_scientific_highlights(self, results):
        """
        Print a concise scientific-highlights box at the end of each EDL analysis.

        Two key findings are reported unconditionally (when data are available):

        [1]  ORGANIC ADSORPTION MODE
             Determines whether the organic molecule (CIP or any organic) is
             sitting in the inner-sphere, outer-sphere, or diffuse-layer position
             relative to the IHP/OHP identified by Stern-layer analysis.
             Inner-sphere adsorption (d_peak ≤ IHP) is the key result for the
             paper: the organic directly displaces cations at the clay surface.

        [2]  DEBYE LENGTH RELIABILITY
             At I ≥ 0.34 M (Bourg & Sposito 2011 §3.4) Ca²⁺ causes charge
             inversion, making ψ(z) non-monotonic.  Fitting a single exponential
             always gives an inflated λ_D in that regime.  The screening function
             Γ(d) [compute_gibbs_excess / validate_against_bourg2011] is the
             correct primary diagnostic for these concentrated systems.
        """
        highlights = []

        # ------------------------------------------------------------------ #
        # 1.  Organic adsorption mode                                         #
        # ------------------------------------------------------------------ #
        org_density = results.get('organic_number_density', None)
        stern       = results.get('stern_layer', None)
        z_centers   = results.get('z_centers', None)
        z_surf      = results.get('surface_position', None)

        if (org_density is not None and z_centers is not None
                and z_surf is not None and np.max(org_density) > 0):

            peak_idx = np.argmax(org_density)
            z_peak   = z_centers[peak_idx]
            d_peak   = abs(z_peak - z_surf)

            org_names = '+'.join(self.organics.keys()) if self.organics else 'organic'

            # Classify relative to IHP / OHP (if Stern layer was identified)
            if stern is not None:
                ihp_z = stern.get('ihp_position', None)
                ohp_z = stern.get('ohp_position', None)
                d_ihp = abs(ihp_z - z_surf) if ihp_z is not None else None
                d_ohp = abs(ohp_z - z_surf) if ohp_z is not None else None
            else:
                d_ihp = d_ohp = None

            if d_ihp is not None:
                if d_peak <= d_ihp:
                    mode = 'INNER-SPHERE'
                    interp = (f"Peak ({d_peak:.2f} Å) is AT or INSIDE the IHP ({d_ihp:.2f} Å). "
                              f"Direct surface coordination — no intervening water layer. "
                              f"The organic competes with Ca²⁺/Na⁺ for inner-sphere sites.")
                elif d_ohp is not None and d_peak <= d_ohp:
                    mode = 'OUTER-SPHERE'
                    interp = (f"Peak ({d_peak:.2f} Å) is between IHP ({d_ihp:.2f} Å) "
                              f"and OHP ({d_ohp:.2f} Å). "
                              f"One water shell separates organic from clay surface.")
                else:
                    ohp_str = f" {d_ohp:.2f} Å" if d_ohp is not None else ""
                    mode = 'DIFFUSE LAYER'
                    interp = (f"Peak ({d_peak:.2f} Å) is beyond OHP ({ohp_str} Å). "
                              f"Weakly associated, not directly adsorbed.")
            else:
                mode = 'UNKNOWN (no IHP data)'
                interp = f"Peak at {d_peak:.2f} Å from surface (Stern layer not available)."

            body = [
                f"  Organic molecule:  {org_names}",
                f"  Peak z-position:   {z_peak:+.2f} Å  ({d_peak:.2f} Å from surface at {z_surf:+.2f} Å)",
            ]
            if d_ihp is not None:
                body.append(f"  IHP distance:      {d_ihp:.2f} Å from surface")
            if d_ohp is not None:
                body.append(f"  OHP distance:      {d_ohp:.2f} Å from surface")
            body += [
                f"  Adsorption mode:   {mode}",
                f"  Interpretation:    {interp}",
            ]
            highlights.append({'title': f'ORGANIC ADSORPTION: {org_names}', 'status': mode, 'body': body})

        # ------------------------------------------------------------------ #
        # 2.  Debye length reliability                                        #
        # ------------------------------------------------------------------ #
        dl = results.get('debye_length', None)
        if dl is not None:
            lam_th  = dl.get('lambda_D_theoretical', None)
            lam_fit = dl.get('lambda_D_fitted', None)
            I_M     = dl.get('ionic_strength_M', None)

            body = []
            if lam_th is not None and lam_th != np.inf:
                body.append(f"  λ_D (theory):  {lam_th:.2f} Å")
            if lam_fit is not None:
                body.append(f"  λ_D (fitted):  {lam_fit:.2f} Å")
                if lam_th is not None and lam_th != np.inf and lam_fit > 0:
                    body.append(f"  theory/fitted: {lam_th/lam_fit:.2f}")
            if I_M is not None:
                body.append(f"  Ionic strength: {I_M:.4f} M")

            reliable = True
            if I_M is not None and I_M >= 0.34:
                reliable = False
                body += [
                    "",
                    f"  Warning: I = {I_M:.3f} M ≥ 0.34 M  →  CHARGE INVERSION REGIME",
                    f"     (Bourg & Sposito 2011, Section 3.4 + Fig. 8)",
                    f"",
                    f"     At this ionic strength Ca²⁺ over-compensates the clay charge.",
                    f"     ψ(z) is NON-MONOTONIC: it crosses zero before reaching the",
                    f"     midplane, so fitting a single exponential has no meaning.",
                    f"     The fitted λ_D simply reflects the width of the inversion",
                    f"     feature, NOT the electrostatic screening length.",
                    f"",
                    f"      Recommended diagnostic:  Γ(d) screening function",
                    f"        → call  validate_against_bourg2011(edl_combined, {I_M:.2f})",
                    f"           and  plot_screening_function(bourg_result, units='per_uc')",
                    f"",
                    f"     Why Bourg & Sposito do NOT report a fitted λ_D:",
                    f"       Table 2  →  peak positions only",
                    f"       Table 3  →  Gibbs excess Γ (e/unit cell)",
                    f"       Fig. 8   →  Γ(d) profile showing overcompensation",
                ]
            elif lam_fit is not None and lam_th is not None and lam_th != np.inf:
                ratio = lam_th / lam_fit
                if ratio < 0.5 or ratio > 2.0:
                    reliable = False
                    body += [
                        "",
                        f"  Warning: theory/fitted = {ratio:.2f}  (outside 0.5–2.0 expected range)",
                        f"     Large discrepancy may indicate charge inversion or ion correlations.",
                        f"     Consider using Γ(d) as primary diagnostic.",
                    ]
                else:
                    body.append(f"   Fit appears reliable (I < 0.34 M, ratio within bounds).")

            status = 'RELIABLE' if reliable else 'NOT RELIABLE — use Γ(d) instead'
            highlights.append({'title': 'DEBYE LENGTH RELIABILITY', 'status': status, 'body': body})

        # ------------------------------------------------------------------ #
        # Print                                                                #
        # ------------------------------------------------------------------ #
        if not highlights:
            return

        w = 80
        print(f"\n{'★'*w}")
        print("  SCIENTIFIC HIGHLIGHTS".center(w))
        print(f"{'★'*w}")
        for i, h in enumerate(highlights, 1):
            print(f"\n  [{i}]  {h['title']}")
            print(f"       Status: {h['status']}")
            print(f"       {'─'*65}")
            for line in h['body']:
                print(f"       {line}")
        print(f"{'★'*w}\n")

    def combine_edl_surfaces(self, edl_top, edl_bottom):
        """
        Fold the top and bottom EDL results onto a shared distance-from-surface axis
        and return a combined profile with doubled statistics.

        The two surfaces face the same solution region (a pore).  Rather than
        working in absolute z-coordinates we convert each surface to a
        distance axis  d >= 0  where d=0 is the clay surface itself:

            bottom surface (z_surf < 0):  d = z - z_surf   (positive toward bulk)
            top    surface (z_surf > 0):  d = z_surf - z   (positive toward bulk)

        Both density profiles are then interpolated onto the same uniform d-grid
        and averaged bin-by-bin.  This is the correct way to double statistics
        without introducing sign or offset errors.

        Adsorption counts (inner-sphere, outer-sphere, diffuse) are summed across
        both surfaces, and fractions are recomputed from those combined counts so
        they reflect the whole clay layer, not just one face.

        The Debye length reported is the arithmetic mean of the two fitted values
        (they should be nearly identical for a symmetric pore); the theoretical
        value is the same for both since it depends only on bulk concentration.

        The surface charge density reported is the mean of the two per-face values
        (which are now computed correctly by the earlier fix).

        Parameters
        ----------
        edl_top : dict
            Result dict from analyze_electrical_double_layer_complete for top surface.
        edl_bottom : dict
            Result dict from analyze_electrical_double_layer_complete for bottom surface.

        Returns
        -------
        dict with keys:
            'd_centers'         : 1-D array, distance from surface (Å), uniform spacing
            'ion_densities'     : dict ion_name -> 1-D density array (ions/Å³)
            'charge_density'    : 1-D total mobile charge density (e/Å³)
            'electrostatic_potential' : 1-D potential (kT/e), folded & averaged
            'surface_charge_density'  : mean σ of top and bottom faces (e/Å²)
            'stern_layer'       : dict, IHP/OHP distances from surface (Å)
            'debye_length'      : dict, theoretical and mean fitted λ_D
            'adsorption_modes'  : dict ion -> combined counts and recomputed fractions
            'n_surfaces'        : 2  (number of surfaces combined)
        """
        import numpy as np

        # ------------------------------------------------------------------ #
        # 1. Build distance axes from absolute z arrays                       #
        # ------------------------------------------------------------------ #
        z_top    = edl_top['z_centers']
        z_bot    = edl_bottom['z_centers']
        zs_top   = edl_top['surface_position']   # positive value
        zs_bot   = edl_bottom['surface_position']  # negative value

        # Distance from surface, increasing toward bulk
        # Top surface: ions are BELOW surface → d = z_surf - z  (d>0 for z < z_surf)
        # Bottom surface: ions are ABOVE surface → d = z - z_surf (d>0 for z > z_surf)
        d_top = zs_top - z_top    # positive in the solution region below top surface
        d_bot = z_bot - zs_bot    # positive in the solution region above bottom surface

        # ------------------------------------------------------------------ #
        # 2. Choose a common d-grid covering [0, d_max] at the same bin width #
        # ------------------------------------------------------------------ #
        z_bin_width = edl_top['metadata']['z_bin_width']

        # Only keep bins where d >= 0 (i.e. solution side)
        # and trim to the shorter of the two to avoid extrapolation
        d_max_top = np.max(d_top[d_top >= 0])
        d_max_bot = np.max(d_bot[d_bot >= 0])
        d_max = min(d_max_top, d_max_bot)

        d_grid = np.arange(0, d_max + z_bin_width / 2, z_bin_width)

        def interp_to_grid(d_raw, values):
            """Interpolate values(d_raw) onto d_grid; NaN outside range → 0."""
            # Sort by d ascending before interpolating
            order = np.argsort(d_raw)
            d_s = d_raw[order]
            v_s = values[order]
            # Only keep d >= 0
            mask = d_s >= 0
            d_s = d_s[mask]
            v_s = v_s[mask]
            return np.interp(d_grid, d_s, v_s, left=0.0, right=0.0)

        # ------------------------------------------------------------------ #
        # 3. Fold and average ion density profiles                            #
        # ------------------------------------------------------------------ #
        ion_names = set(edl_top['ion_densities'].keys()) & set(edl_bottom['ion_densities'].keys())
        combined_ion_densities = {}
        for ion in sorted(ion_names):
            rho_top = interp_to_grid(d_top, edl_top['ion_densities'][ion])
            rho_bot = interp_to_grid(d_bot, edl_bottom['ion_densities'][ion])
            combined_ion_densities[ion] = (rho_top + rho_bot) / 2.0

        # ------------------------------------------------------------------ #
        # 4. Fold and average total mobile charge density                     #
        # ------------------------------------------------------------------ #
        cd_top = interp_to_grid(d_top, edl_top['charge_density'])
        cd_bot = interp_to_grid(d_bot, edl_bottom['charge_density'])
        combined_charge_density = (cd_top + cd_bot) / 2.0

        # ------------------------------------------------------------------ #
        # 5. Fold and average electrostatic potential                         #
        # ------------------------------------------------------------------ #
        pot_top = interp_to_grid(d_top, edl_top['electrostatic_potential'])
        pot_bot = interp_to_grid(d_bot, edl_bottom['electrostatic_potential'])
        combined_potential = (pot_top + pot_bot) / 2.0

        # ------------------------------------------------------------------ #
        # 6. Surface charge density — mean of the two per-face values        #
        # ------------------------------------------------------------------ #
        sigma_top = edl_top['surface_charge_density']
        sigma_bot = edl_bottom['surface_charge_density']
        sigma_combined = (sigma_top + sigma_bot) / 2.0

        print(f"\nSurface charge density:")
        print(f"  Top face:    {sigma_top:.6f} e/Å²  ({sigma_top * 1.602e-19 / 1e-20:.4f} C/m²)")
        print(f"  Bottom face: {sigma_bot:.6f} e/Å²  ({sigma_bot * 1.602e-19 / 1e-20:.4f} C/m²)")
        print(f"  Mean:        {sigma_combined:.6f} e/Å²  ({sigma_combined * 1.602e-19 / 1e-20:.4f} C/m²)")

        # ------------------------------------------------------------------ #
        # 7. Stern layer — express IHP/OHP as distances from surface          #
        # ------------------------------------------------------------------ #
        combined_stern = {}
        for label, edl, z_surf in [('top', edl_top, zs_top), ('bottom', edl_bottom, zs_bot)]:
            sl = edl.get('stern_layer', {})
            if sl.get('ihp_position') is not None:
                combined_stern[label] = {
                    'ihp_distance': abs(sl['ihp_position'] - z_surf),
                    'ohp_distance': abs(sl['ohp_position'] - z_surf),
                    'stern_thickness': sl['stern_thickness'],
                    'dominant_cation': sl.get('dominant_cation'),
                }

        mean_ihp = np.mean([v['ihp_distance'] for v in combined_stern.values()])
        mean_ohp = np.mean([v['ohp_distance'] for v in combined_stern.values()])
        mean_stern_thickness = np.mean([v['stern_thickness'] for v in combined_stern.values()])

        combined_stern['mean'] = {
            'ihp_distance': mean_ihp,
            'ohp_distance': mean_ohp,
            'stern_thickness': mean_stern_thickness,
        }

        # ------------------------------------------------------------------ #
        # 8. Debye length — theoretical is identical; average the fitted      #
        # ------------------------------------------------------------------ #
        dl_top = edl_top.get('debye_length', {})
        dl_bot = edl_bottom.get('debye_length', {})

        lambda_theory = dl_top.get('lambda_D_theoretical')  # same for both

        fitted_values = [v for v in [
            dl_top.get('lambda_D_fitted'),
            dl_bot.get('lambda_D_fitted'),
        ] if v is not None]
        lambda_fitted_mean = float(np.mean(fitted_values)) if fitted_values else None

        combined_debye = {
            'lambda_D_theoretical': lambda_theory,
            'lambda_D_fitted_mean': lambda_fitted_mean,
            'lambda_D_fitted_top': dl_top.get('lambda_D_fitted'),
            'lambda_D_fitted_bottom': dl_bot.get('lambda_D_fitted'),
            'ionic_strength': dl_top.get('ionic_strength'),
            'bulk_concentrations': dl_top.get('bulk_concentrations'),
        }

        # ------------------------------------------------------------------ #
        # 9. Adsorption modes — sum raw counts, recompute fractions           #
        # ------------------------------------------------------------------ #
        # Fractions must NOT be averaged directly: the correct combined       #
        # fraction is (count_top + count_bot) / (total_top + total_bot).     #
        # Averaging fractions would give wrong results if the two surfaces    #
        # have different total ion counts.                                    #
        # ------------------------------------------------------------------ #
        am_top = edl_top.get('adsorption_modes', {})
        am_bot = edl_bottom.get('adsorption_modes', {})
        all_ions = set(am_top.keys()) | set(am_bot.keys())
        combined_adsorption = {}

        for ion in sorted(all_ions):
            t = am_top.get(ion, {})
            b = am_bot.get(ion, {})

            n_inner   = t.get('inner_sphere_count', 0.0)  + b.get('inner_sphere_count', 0.0)
            n_outer   = t.get('outer_sphere_count', 0.0)  + b.get('outer_sphere_count', 0.0)
            n_diffuse = t.get('diffuse_layer_count', 0.0) + b.get('diffuse_layer_count', 0.0)
            n_total   = n_inner + n_outer + n_diffuse

            if n_total > 0:
                f_inner   = n_inner   / n_total
                f_outer   = n_outer   / n_total
                f_diffuse = n_diffuse / n_total
            else:
                f_inner = f_outer = f_diffuse = 0.0

            combined_adsorption[ion] = {
                'inner_sphere_count':   n_inner,
                'outer_sphere_count':   n_outer,
                'diffuse_layer_count':  n_diffuse,
                'total_count':          n_total,
                'fraction_inner_sphere':  f_inner,
                'fraction_outer_sphere':  f_outer,
                'fraction_diffuse_layer': f_diffuse,
            }

        # ------------------------------------------------------------------ #
        # 10. Print summary                                                   #
        # ------------------------------------------------------------------ #
        print("\n" + "="*80)
        print("COMBINED EDL (BOTH SURFACES FOLDED)".center(80))
        print("="*80)
        print(f"\nStern layer (mean distances from surface):")
        print(f"  IHP: {mean_ihp:.2f} Å,  OHP: {mean_ohp:.2f} Å,  thickness: {mean_stern_thickness:.2f} Å")
        if lambda_theory is not None:
            print(f"\nDebye length:")
            print(f"  Theoretical:   {lambda_theory:.2f} Å")
            if lambda_fitted_mean is not None:
                print(f"  Fitted (mean): {lambda_fitted_mean:.2f} Å  (top={dl_top.get('lambda_D_fitted'):.2f}, bottom={dl_bot.get('lambda_D_fitted'):.2f})")
        print(f"\nIon adsorption (combined both surfaces):")
        print(f"{'Ion':<8} {'Inner (%)':>12} {'Outer (%)':>12} {'Diffuse (%)':>12} {'Total ions':>12}")
        print("-"*56)
        for ion, v in combined_adsorption.items():
            print(f"{ion:<8} {v['fraction_inner_sphere']*100:>11.1f}% "
                  f"{v['fraction_outer_sphere']*100:>11.1f}% "
                  f"{v['fraction_diffuse_layer']*100:>11.1f}% "
                  f"{v['total_count']:>11.2f}")
        print("="*80)

        return {
            'd_centers': d_grid,
            'ion_densities': combined_ion_densities,
            'charge_density': combined_charge_density,
            'electrostatic_potential': combined_potential,
            'surface_charge_density': sigma_combined,
            'surface_charge_density_top': sigma_top,
            'surface_charge_density_bottom': sigma_bot,
            'stern_layer': combined_stern,
            'debye_length': combined_debye,
            'adsorption_modes': combined_adsorption,
            'n_surfaces': 2,
        }

    # =========================================================================
    # Bourg & Sposito (2011) inspired analysis methods
    # =========================================================================

    def compute_gibbs_excess(self, edl_result, unit_cell_area_A2=46.72,
                              bulk_start_A=None, bulk_end_A=None):
        """
        Compute Gibbs surface excess (Γ_i) for each ion in mol per unit cell,
        and convert ion densities from ions/Å³ to mol/dm³ (= mol/L = M).

        The Gibbs excess is defined as:
            Γ_i = ∫₀^∞ [ρ_i(d) - ρ_i^bulk] dd   (ions/Å²)
        divided by the unit-cell area to give ions/unit-cell.

        Bourg & Sposito (2011) Table 3 benchmark values (mol/unit-cell):
            0.34 M:  Na=+0.110, Ca=+0.140, Cl=-0.049
            0.67 M:  Na=+0.061, Ca=+0.143, Cl=-0.101
            1.25 M:  Na=+0.085, Ca=+0.110, Cl=-0.138
            1.83 M:  Na=+0.006, Ca=+0.125, Cl=-0.183
        Structural clay charge: -0.444 e/unit-cell per surface.

        Parameters
        ----------
        edl_result : dict
            Output from combine_edl_surfaces() or analyze_electrical_double_layer_complete().
            Must contain 'd_centers' (or 'z_centers') and 'ion_densities'.
        unit_cell_area_A2 : float, default=46.72
            Area of one clay unit cell in Å². MMT: a=5.18 Å, b=9.02 Å → 46.72 Å².
        bulk_start_A : float or None
            Start of bulk averaging region (Å from surface). If None, uses last 25% of profile.
        bulk_end_A : float or None
            End of bulk averaging region (Å from surface). If None, uses last 25% of profile.

        Returns
        -------
        dict with keys:
            'ion_densities_mol_per_L'   : dict ion -> array in mol/dm³
            'bulk_concentrations_mol_L' : dict ion -> scalar bulk concentration (M)
            'gibbs_excess_ions_per_A2'  : dict ion -> Γ in ions/Å²
            'gibbs_excess_mol_per_uc'   : dict ion -> Γ in mol/unit-cell (compare with Bourg Table 3)
        """
        import numpy as np

        # Avogadro's number
        N_A = 6.02214076e23

        # Conversion factor: ions/Å³ → mol/dm³ (mol/L)
        # 1 Å³ = 1e-30 m³ = 1e-27 L
        # ρ [ions/Å³] × (1/N_A) [mol/ion] / 1e-27 [L/Å³] = ρ × 1e27/N_A mol/L
        IONSPERAA3_TO_MOL_L = 1e27 / N_A  # ≈ 1660.54 mol·L⁻¹ / (ions·Å⁻³)

        # Determine distance axis: combine_edl_surfaces uses 'd_centers';
        # analyze_electrical_double_layer_complete uses 'z_centers' (absolute).
        if 'd_centers' in edl_result:
            d = np.asarray(edl_result['d_centers'])
        else:
            # Absolute z-coordinates: convert to distance from surface
            z = np.asarray(edl_result['z_centers'])
            z_surf = edl_result['surface_position']
            d = np.abs(z - z_surf)
            # Sort by distance
            order = np.argsort(d)
            d = d[order]

        dd = np.gradient(d)  # bin widths (Å)

        # Determine bulk region
        if bulk_start_A is None:
            bulk_start_A = d[-1] * 0.75
        if bulk_end_A is None:
            bulk_end_A = d[-1]

        bulk_mask = (d >= bulk_start_A) & (d <= bulk_end_A)
        if bulk_mask.sum() < 3:
            bulk_mask = d >= (d[-1] * 0.6)

        results = {
            'ion_densities_mol_per_L': {},
            'bulk_concentrations_mol_L': {},
            'gibbs_excess_ions_per_A2': {},
            'gibbs_excess_mol_per_uc': {},
        }

        ion_densities = edl_result['ion_densities']

        for ion, rho_raw in ion_densities.items():
            rho = np.asarray(rho_raw)

            # If we had to sort for z_centers, apply same ordering
            if 'd_centers' not in edl_result:
                rho = rho[order]

            # Convert to mol/L
            rho_mol_L = rho * IONSPERAA3_TO_MOL_L
            results['ion_densities_mol_per_L'][ion] = rho_mol_L

            # Bulk concentration (average over bulk region)
            rho_bulk = np.mean(rho[bulk_mask])
            rho_bulk_mol_L = rho_bulk * IONSPERAA3_TO_MOL_L
            results['bulk_concentrations_mol_L'][ion] = float(rho_bulk_mol_L)

            # Gibbs excess (ions/Å²)
            gamma_ions_per_A2 = np.sum((rho - rho_bulk) * dd)
            results['gibbs_excess_ions_per_A2'][ion] = float(gamma_ions_per_A2)

            # Convert to mol/unit-cell
            gamma_mol_per_uc = gamma_ions_per_A2 * unit_cell_area_A2 / N_A
            # Convert from mol (absolute) to mol/unit-cell via N_A cancellation:
            # γ [ions/Å²] × UC_area [Å²/uc] = ions/uc → divide by N_A → mol/uc
            # Actually: γ [ions/Å²] × UC_area [Å²/uc] gives ions/uc directly.
            # For comparison with Bourg Table 3 which uses ions/uc (not mol/uc):
            gamma_ions_per_uc = gamma_ions_per_A2 * unit_cell_area_A2
            results['gibbs_excess_mol_per_uc'][ion] = float(gamma_ions_per_uc)

        return results

    # -------------------------------------------------------------------------

    _BOURG2011_TABLE3 = {
        # concentration (mol/dm³): {ion: (excess_ions_per_uc, error_ions_per_uc)}
        # Structural charge: -0.444 e/unit-cell per surface
        # Negative excess = co-ion exclusion
        0.34: {'Na': (0.110, 0.035), 'Ca': (0.140, 0.026), 'Cl': (-0.049, 0.022)},
        0.67: {'Na': (0.061, 0.026), 'Ca': (0.143, 0.019), 'Cl': (-0.101, 0.012)},
        1.25: {'Na': (0.085, 0.091), 'Ca': (0.110, 0.045), 'Cl': (-0.138, 0.022)},
        1.83: {'Na': (0.006, 0.078), 'Ca': (0.125, 0.031), 'Cl': (-0.183, 0.011)},
    }

    def validate_against_bourg2011(self, edl_result, concentration_mol_L,
                                    unit_cell_area_A2=46.72,
                                    bulk_start_A=None, bulk_end_A=None):
        """
        Compute Gibbs excess, compare with Bourg & Sposito (2011) Table 3,
        detect charge inversion via the screening function Γ(d), and compute
        co-ion exclusion fraction.

        Parameters
        ----------
        edl_result : dict
            Output from combine_edl_surfaces() — must have 'd_centers',
            'ion_densities', 'charge_density', 'surface_charge_density'.
        concentration_mol_L : float
            Nominal bulk concentration (mol/L). Used to find the nearest
            Bourg benchmark entry.
        unit_cell_area_A2 : float, default=46.72
            Area of one MMT unit cell (Å²).
        bulk_start_A, bulk_end_A : float or None
            Bulk region limits passed to compute_gibbs_excess().

        Returns
        -------
        dict with keys:
            'gibbs_excess'          : output of compute_gibbs_excess()
            'screening_function'    : Γ(d) array and charge inversion info
            'co_ion_exclusion'      : dict with exclusion fraction and percentage
            'bourg_comparison'      : per-ion comparison with Table 3
            'pb_validity'           : Poisson-Boltzmann validity assessment
        """
        import numpy as np

        results = {}

        # ------------------------------------------------------------------
        # 1. Gibbs excess
        # ------------------------------------------------------------------
        gibbs = self.compute_gibbs_excess(
            edl_result,
            unit_cell_area_A2=unit_cell_area_A2,
            bulk_start_A=bulk_start_A,
            bulk_end_A=bulk_end_A,
        )
        results['gibbs_excess'] = gibbs

        # ------------------------------------------------------------------
        # 2. Screening function Γ(d) = σ_surf + ∫₀^d ρ_q(d') dd'
        #    Positive values → charge overcompensation (inversion)
        # ------------------------------------------------------------------
        d = np.asarray(edl_result['d_centers'])
        rho_q = np.asarray(edl_result['charge_density'])   # e/Å³
        sigma_surf = float(edl_result['surface_charge_density'])  # e/Å² (negative for MMT)

        dd = np.gradient(d)
        gamma = sigma_surf + np.cumsum(rho_q * dd)

        inversion_d = None
        sign_changes = np.where(np.diff(np.sign(gamma)))[0]
        for idx in sign_changes:
            if gamma[idx + 1] > 0:
                g1, g2 = gamma[idx], gamma[idx + 1]
                d1, d2 = d[idx], d[idx + 1]
                inversion_d = d1 - g1 * (d2 - d1) / (g2 - g1) if (g2 - g1) != 0 else d1
                break

        overcompensation_factor = float(np.max(gamma) / abs(sigma_surf)) if sigma_surf != 0 else 0.0

        results['screening_function'] = {
            'd_centers': d,
            'gamma': gamma,
            'surface_charge_density': sigma_surf,
            'inversion_distance_A': inversion_d,
            'max_gamma': float(np.max(gamma)),
            'overcompensation_factor': overcompensation_factor,
            'charge_inversion_detected': inversion_d is not None,
        }

        # ------------------------------------------------------------------
        # 3. Co-ion exclusion fraction
        #    The fraction of structural charge balanced by anion exclusion
        #    Bourg 2011: at 1.83 M, 42% balanced by Cl⁻ exclusion
        # ------------------------------------------------------------------
        anion_ions = [ion for ion, val in gibbs['gibbs_excess_mol_per_uc'].items()
                      if val < 0]
        cation_ions = [ion for ion, val in gibbs['gibbs_excess_mol_per_uc'].items()
                       if val > 0]

        total_anion_exclusion = sum(
            abs(gibbs['gibbs_excess_mol_per_uc'][ion]) for ion in anion_ions
        )
        total_cation_adsorption = sum(
            gibbs['gibbs_excess_mol_per_uc'][ion] for ion in cation_ions
        )
        structural_charge_per_uc = abs(sigma_surf * unit_cell_area_A2)  # e/uc (positive)

        anion_excl_fraction = total_anion_exclusion / structural_charge_per_uc if structural_charge_per_uc > 0 else 0.0

        results['co_ion_exclusion'] = {
            'anion_exclusion_ions_per_uc': total_anion_exclusion,
            'cation_adsorption_ions_per_uc': total_cation_adsorption,
            'structural_charge_e_per_uc': structural_charge_per_uc,
            'anion_exclusion_fraction': anion_excl_fraction,
            'anion_exclusion_percentage': anion_excl_fraction * 100.0,
            'anions_excluded': anion_ions,
        }

        # ------------------------------------------------------------------
        # 4. Compare with Bourg & Sposito (2011) Table 3
        # ------------------------------------------------------------------
        # Find nearest concentration in the benchmark table
        available_concs = sorted(self._BOURG2011_TABLE3.keys())
        nearest_conc = min(available_concs, key=lambda c: abs(c - concentration_mol_L))
        bench = self._BOURG2011_TABLE3[nearest_conc]

        comparison = {}
        for ion, (bench_val, bench_err) in bench.items():
            calc_val = gibbs['gibbs_excess_mol_per_uc'].get(ion)
            if calc_val is not None:
                deviation = ((calc_val - bench_val) / bench_val * 100) if bench_val != 0 else float('inf')
                within_err = abs(calc_val - bench_val) <= bench_err
                comparison[ion] = {
                    'calculated_ions_per_uc': calc_val,
                    'bourg_ions_per_uc': bench_val,
                    'bourg_error': bench_err,
                    'deviation_%': deviation,
                    'within_bourg_error': within_err,
                }

        results['bourg_comparison'] = {
            'matched_concentration_M': nearest_conc,
            'requested_concentration_M': concentration_mol_L,
            'per_ion': comparison,
        }

        # ------------------------------------------------------------------
        # 5. PB validity — compare fitted vs theoretical Debye length
        # ------------------------------------------------------------------
        dl = edl_result.get('debye_length', {})
        lambda_theory = dl.get('lambda_D_theoretical')
        lambda_fitted = dl.get('lambda_D_fitted_mean') or dl.get('lambda_D_fitted')

        if lambda_theory and lambda_fitted:
            dev = abs(lambda_fitted - lambda_theory) / lambda_theory
            results['pb_validity'] = {
                'lambda_D_theoretical_A': lambda_theory,
                'lambda_D_fitted_A': lambda_fitted,
                'deviation_fraction': dev,
                'pb_likely_valid': dev <= 0.20,
                'warning': (
                    f"Warning: PB deviation = {dev*100:.1f}% (>20%). "
                    "Charge inversion or ion pairing effects likely."
                    if dev > 0.20 else None
                ),
            }
        else:
            results['pb_validity'] = {'pb_likely_valid': None, 'warning': 'No Debye length available'}

        # ------------------------------------------------------------------
        # 6. Print summary
        # ------------------------------------------------------------------
        print("\n" + "="*80)
        print("BOURG & SPOSITO (2011) VALIDATION".center(80))
        print("="*80)

        print(f"\nConcentration: {concentration_mol_L:.3f} M  "
              f"(matched to Bourg benchmark at {nearest_conc:.2f} M)")

        print(f"\n── Bulk concentrations (mol/dm³) ──────────────────────────")
        for ion, conc in gibbs['bulk_concentrations_mol_L'].items():
            print(f"   {ion:<6}: {conc:.4f} M")

        print(f"\n── Gibbs surface excess vs Bourg Table 3 ─────────────────")
        print(f"   {'Ion':<6} {'Calc (ions/uc)':>16} {'Bourg (ions/uc)':>17} "
              f"{'Error':>9} {'Dev%':>8} {'OK?':>6}")
        print("   " + "-"*62)
        for ion, cmp in comparison.items():
            ok = "yes" if cmp['within_bourg_error'] else "no"
            print(f"   {ion:<6} {cmp['calculated_ions_per_uc']:>16.3f} "
                  f"{cmp['bourg_ions_per_uc']:>17.3f} "
                  f"±{cmp['bourg_error']:>7.3f} "
                  f"{cmp['deviation_%']:>7.1f}% {ok:>6}")

        print(f"\n── Co-ion exclusion ───────────────────────────────────────")
        print(f"   Structural charge:    {structural_charge_per_uc:.3f} e/uc")
        print(f"   Anion exclusion:      {total_anion_exclusion:.3f} ions/uc  "
              f"({anion_excl_fraction*100:.1f}% of structural charge)")
        print(f"   [Bourg 1.83 M:  42% balanced by Cl⁻ exclusion]")

        print(f"\n── Charge inversion (Γ(d) screening function) ────────────")
        if inversion_d is not None:
            print(f"   Warning: CHARGE INVERSION DETECTED at d = {inversion_d:.2f} Å from surface")
            print(f"   Overcompensation factor: {overcompensation_factor:.2f}×σ_surf")
        else:
            print(f"   No charge inversion detected (Γ(d) stays negative)")
        print(f"   Γ_max = {float(np.max(gamma)):.6f} e/Å²")

        pb = results['pb_validity']
        print(f"\n── Poisson-Boltzmann validity ─────────────────────────────")
        if pb.get('lambda_D_theoretical_A'):
            print(f"   λ_D theoretical: {pb['lambda_D_theoretical_A']:.2f} Å")
            print(f"   λ_D fitted:      {pb['lambda_D_fitted_A']:.2f} Å")
            print(f"   Deviation:       {pb['deviation_fraction']*100:.1f}%  "
                  f"{'PB likely valid' if pb['pb_likely_valid'] else 'PB may be invalid'}")
            if pb.get('warning'):
                print(f"   {pb['warning']}")
        else:
            print(f"   {pb.get('warning', 'N/A')}")

        print("="*80)

        return results

    # -------------------------------------------------------------------------
    # Cache I/O helpers for combined EDL results
    # (the per-surface .npz cache is handled by analyze_electrical_double_layer_complete;
    #  these helpers cover combine_edl_surfaces() and validate_against_bourg2011() output)
    # -------------------------------------------------------------------------

    @staticmethod
    def load_edl_surface_cache(npz_path):
        """
        Load a single-surface EDL cache file (.npz) saved by
        analyze_electrical_double_layer_complete() into a plain dict
        that can be passed directly to combine_edl_surfaces().

        Parameters
        ----------
        npz_path : str
            Path to the .npz file (inside a .edl_cache/ directory).

        Returns
        -------
        dict  Same structure as the live result dict from analyze_electrical_double_layer_complete().
        """
        import numpy as np
        data = np.load(npz_path, allow_pickle=True)
        result = {}
        for k in data.files:
            v = data[k]
            result[k] = v.item() if v.ndim == 0 else v
        # Nested dicts are stored as 0-d object arrays by np.savez
        for k in ('ion_densities', 'stern_layer', 'debye_length',
                  'adsorption_modes', 'gouy_chapman_comparison', 'metadata'):
            if k in result and isinstance(result[k], np.ndarray):
                result[k] = result[k].item()
        return result

    @staticmethod
    def save_combined_edl(combined_edl, path):
        """
        Pickle a combine_edl_surfaces() result dict so it can be reloaded
        without re-running the trajectory or combine step.

        Parameters
        ----------
        combined_edl : dict
            Output of combine_edl_surfaces().
        path : str
            Destination file path (e.g. 'NaCl_05M_combined_edl.pkl').
        """
        import pickle, os
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(combined_edl, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Combined EDL saved: {path}")

    @staticmethod
    def load_combined_edl(path):
        """
        Load a combined EDL dict previously saved by save_combined_edl().

        Parameters
        ----------
        path : str

        Returns
        -------
        dict  Output of combine_edl_surfaces(), ready for validate_against_bourg2011()
              or plot_screening_function().
        """
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)

    def plot_screening_function(self, bourg_results,
                                # --- figure layout ---
                                figsize=(7, 4),
                                # --- units ---
                                units='per_A2',          # 'per_A2' or 'per_uc'
                                unit_cell_area_A2=46.72, # Å² per unit cell (montmorillonite default)
                                # --- line styles ---
                                gamma_color='b', gamma_lw=2, gamma_linestyle='-',
                                zero_color='k', zero_lw=1, zero_linestyle='--', zero_alpha=0.5,
                                inversion_color='r', inversion_lw=1.5, inversion_linestyle='--',
                                # --- axis labels ---
                                xlabel='Distance from surface (Å)',
                                ylabel=None,             # auto-set from units if None
                                xlabel_fontsize=13, ylabel_fontsize=13,
                                # --- title ---
                                title='Screening function — charge inversion check\n(Bourg & Sposito 2011)',
                                title_fontsize=13,
                                # --- legend / grid ---
                                legend_fontsize=11,
                                grid_alpha=0.3,
                                # --- x/y limits (None = auto) ---
                                xlim=None,
                                ylim=None,
                                # --- bulk concentration printout ---
                                print_bulk_concentrations=True,
                                # --- save ---
                                save_plot=False,
                                filename='screening_function.png',
                                dpi=150,
                                # --- return ---
                                return_fig=False):
        """
        Plot the Γ(d) electrostatic screening function from validate_against_bourg2011()
        and optionally print bulk ion concentrations in mol/dm³.

        Γ(d) = σ_surf + ∫₀ᵈ ρ_q(d') dd'
        - Negative → normal EDL (surface charge not yet screened)
        - Crosses zero → charge inversion point
        - Positive → overscreening (relevant for divalent/mixed electrolytes)

        Parameters
        ----------
        bourg_results : dict
            Output of validate_against_bourg2011(). Must contain
            'screening_function' and (if print_bulk_concentrations=True)
            'gibbs_excess' → 'bulk_concentrations_mol_L'.
        figsize : tuple, default (7, 4)
        gamma_color, gamma_lw, gamma_linestyle : Γ(d) line style.
        zero_color, zero_lw, zero_linestyle, zero_alpha : horizontal zero line.
        inversion_color, inversion_lw, inversion_linestyle : vertical inversion line.
        xlabel, ylabel : axis label text.
        xlabel_fontsize, ylabel_fontsize, title_fontsize, legend_fontsize : font sizes.
        title : plot title string.
        grid_alpha : transparency of the background grid.
        xlim, ylim : (lo, hi) tuples or None for auto.
        print_bulk_concentrations : bool
            Print bulk ion concentrations below the plot.
        save_plot : bool
        filename : str
        dpi : int
        return_fig : bool
            If True, return (fig, ax) instead of calling plt.show().
        """
        import matplotlib.pyplot as plt

        scr    = bourg_results['screening_function']
        d      = scr['d_centers']
        g      = scr['gamma']
        inv    = scr.get('inversion_distance_A')
        sigma  = scr.get('surface_charge_density')

        # --- unit conversion ---
        if units == 'per_uc':
            scale  = unit_cell_area_A2        # e/Å² → e/unit-cell
            _ylabel = 'Γ(d)  (e/unit cell)'
            _sigma_label = lambda s: f'σ_surf = {s * unit_cell_area_A2:.4f} e/uc'
            _inv_label   = lambda inv_d: f'Inversion at {inv_d:.2f} Å'
        else:                                  # default: per_A2
            scale  = 1.0
            _ylabel = 'Γ(d)  (e/Å²)'
            _sigma_label = lambda s: f'σ_surf = {s:.5f} e/Å²'
            _inv_label   = lambda inv_d: f'Inversion at {inv_d:.2f} Å'

        if ylabel is None:
            ylabel = _ylabel

        g_plot     = g * scale
        sigma_plot = sigma * scale if sigma is not None else None

        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(d, g_plot, color=gamma_color, linewidth=gamma_lw,
                linestyle=gamma_linestyle, label='Γ(d)')
        ax.axhline(0, color=zero_color, linestyle=zero_linestyle,
                   linewidth=zero_lw, alpha=zero_alpha)

        if inv is not None:
            ax.axvline(inv, color=inversion_color, linestyle=inversion_linestyle,
                       linewidth=inversion_lw,
                       label=_inv_label(inv))

        if sigma_plot is not None:
            ax.axhline(sigma_plot, color='gray', linestyle=':', linewidth=1.0, alpha=0.6,
                       label=_sigma_label(sigma))

        ax.set_xlabel(xlabel, fontsize=xlabel_fontsize)
        ax.set_ylabel(ylabel, fontsize=ylabel_fontsize)
        ax.set_title(title, fontsize=title_fontsize)
        ax.legend(fontsize=legend_fontsize)
        ax.grid(True, alpha=grid_alpha)

        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)

        plt.tight_layout()

        if save_plot:
            fig.savefig(filename, dpi=dpi, bbox_inches='tight')
            print(f"Saved: {filename}")

        if return_fig:
            return fig, ax

        plt.show()

        if print_bulk_concentrations:
            bulk = bourg_results.get('gibbs_excess', {}).get('bulk_concentrations_mol_L', {})
            if bulk:
                print("\nBulk ion concentrations (mol/dm³):")
                for ion, c in bulk.items():
                    print(f"  {ion}: {c:.4f} M")

    def compute_solvation_density_map(self,
                                      ref_ion_sel,
                                      probe_sel,
                                      edl_surface,
                                      adsorption_state,
                                      # --- binning ---
                                      d_range=(0.0, 12.0),
                                      r_range=(0.0, 8.0),
                                      d_bin=0.1,
                                      r_bin=0.1,
                                      # --- bulk normalization region ---
                                      bulk_d_min=15.0,
                                      bulk_d_max=25.0,
                                      # --- opposite surface guard (two-surface systems) ---
                                      # Pass the z-coordinate of the OTHER clay surface so bulk
                                      # probes that are actually near it are excluded.
                                      z_surface_opposite=None,
                                      # --- trajectory ---
                                      step=1,
                                      center_box=True,
                                      # --- raw position collection (for Bourg scatter style) ---
                                      collect_raw_positions=False,
                                      max_raw_positions=500_000,
                                      max_r_collect=5.0,   # only collect raw positions within this lateral distance
                                      # --- caching ---
                                      save_cache=True,
                                      cache_file=None,
                                      force_rerun=False):
        """
        Compute a 2D solvation density map around a reference ion at a specific
        adsorption state, following the methodology of Bourg & Sposito (2011)
        Figs. 5 and 6.

        For each trajectory frame, reference ions whose absolute distance from
        the clay surface falls within the target adsorption-state window are
        identified.  For each such ion, the probe-atom density is accumulated
        as a function of:

            d_probe  = |z_probe - z_surface|  [distance of probe from clay surface]
            r_lateral = sqrt(Δx² + Δy²)       [lateral distance from probe to ion, PBC-wrapped]

        The 2D histogram is normalised by the cylindrical bin volume
        (2π · r_center · dr · d_bin) and divided by the bulk probe density
        (computed from the slab region d ∈ [bulk_d_min, bulk_d_max]) to give
        a dimensionless density ratio ρ / ρ_bulk.

        Parameters
        ----------
        ref_ion_sel : MDAnalysis AtomGroup
            Atoms to use as the reference (e.g. Na or K selection).
        probe_sel : MDAnalysis AtomGroup
            Atoms whose density to map (e.g. water O, Cl⁻).
        edl_surface : dict
            Single-surface result dict from analyze_electrical_double_layer_complete
            (edl_top or edl_bottom — NOT the combined result).  Must contain
            'surface_position' and 'stern_layer' with 'ihp_position', 'ohp_position'.
        adsorption_state : str
            One of 'issc', 'ossc', 'diffuse', 'bulk'.
            Selects reference ions whose distance from the surface falls in:
              issc    : (0,        ihp_distance)
              ossc    : (ihp_dist, ohp_dist)
              diffuse : (ohp_dist, ohp_dist + 7 Å)
              bulk    : (bulk_d_min, bulk_d_max)
        d_range : tuple (d_min, d_max), default (0, 12)
            Z-axis range for the map in Å (absolute distance of probe from surface).
        r_range : tuple (r_min, r_max), default (0, 8)
            Lateral axis range in Å.
        d_bin : float, default 0.1
            Bin width along d-axis (Å).
        r_bin : float, default 0.1
            Bin width along r-axis (Å).
        bulk_d_min, bulk_d_max : float
            Distance range used to compute the bulk probe density for normalisation.
        step : int, default 1
            Frame stride.
        center_box : bool, default True
            Whether the box was centred at z=0 (consistent with EDL analysis).
        save_cache : bool, default True
            Save the result dict as a .npz file so subsequent calls with the
            same parameters load instantly instead of re-running the trajectory.
        cache_file : str or None
            Path of the cache file.  If None, a name is auto-generated from a
            hash of all parameters and stored next to the trajectory file.
        force_rerun : bool, default False
            If True, ignore any existing cache and always recompute.

        Returns
        -------
        dict with keys:
            'd_edges', 'r_edges'   : bin edges
            'd_centers', 'r_centers' : bin centres
            'density_ratio'        : 2D array (n_d, n_r), ρ/ρ_bulk
            'bulk_density'         : probe bulk number density (ions/Å³)
            'n_ref_ion_frames'     : total (frame, ion) pairs accumulated
            'adsorption_state'     : label string
        """
        import numpy as np
        import hashlib, os
        from tqdm import tqdm

        # ------------------------------------------------------------------ #
        # 0. Cache: try to load a previously saved result                     #
        # ------------------------------------------------------------------ #
        _cache_params = dict(
            ref_ion_sel=ref_ion_sel.n_atoms,
            probe_sel=probe_sel.n_atoms,
            z_surface=edl_surface['surface_position'],
            adsorption_state=adsorption_state,
            d_range=d_range, r_range=r_range, d_bin=d_bin, r_bin=r_bin,
            bulk_d_min=bulk_d_min, bulk_d_max=bulk_d_max,
            step=step, center_box=center_box,
            collect_raw_positions=collect_raw_positions,
            max_r_collect=max_r_collect,
            traj=str(getattr(self, 'traj', '')),
        )
        _cache_hash = hashlib.md5(str(sorted(_cache_params.items())).encode()).hexdigest()[:12]
        _cache_dir = os.path.join(os.path.dirname(getattr(self, 'traj', '.') or '.'),
                                  '.solv_cache')
        if cache_file is None:
            cache_file = os.path.join(_cache_dir,
                                      f"solv_{adsorption_state}_{_cache_hash}.npz")

        if not force_rerun and os.path.exists(cache_file):
            try:
                cached = np.load(cache_file, allow_pickle=True)
                result = {k: cached[k] for k in cached.files}
                # np.load wraps scalars / strings in 0-d arrays; unwrap them
                for k in ('adsorption_state', 'n_ref_ion_frames', 'bulk_frames',
                          'n_bulk_probes_raw', 'z_surface', 'ihp_distance',
                          'ohp_distance', 'bulk_density', 'slab_volume', 'mean_ion_d'):
                    if k in result and result[k].ndim == 0:
                        result[k] = result[k].item()
                # raw_d / raw_r were saved as object arrays when None
                for k in ('raw_d', 'raw_r'):
                    if k in result and result[k].dtype == object:
                        result[k] = None
                print(f"  Loaded cache: {os.path.basename(cache_file)}")
                return result
            except Exception as e:
                print(f"  Warning: Cache load failed ({e}), recomputing …")

        # ------------------------------------------------------------------ #
        # 1. Extract surface geometry and state boundaries                    #
        # ------------------------------------------------------------------ #
        z_surface = edl_surface['surface_position']
        # True for top surface (z_surface > 0), ions below; else bottom (ions above)
        is_top = z_surface > 0

        sl = edl_surface.get('stern_layer', {})
        ihp_pos = sl.get('ihp_position')
        ohp_pos = sl.get('ohp_position')

        if ihp_pos is None or ohp_pos is None:
            raise ValueError("edl_surface['stern_layer'] must contain ihp_position and ohp_position.")

        ihp_d = abs(ihp_pos - z_surface)   # e.g. 2.88 Å
        ohp_d = abs(ohp_pos - z_surface)   # e.g. 4.88 Å

        state = adsorption_state.lower()
        if state == 'issc':
            d_lo, d_hi = 0.0,     ihp_d
        elif state == 'ossc':
            d_lo, d_hi = ihp_d,   ohp_d
        elif state == 'diffuse':
            d_lo, d_hi = ohp_d,   ohp_d + 7.0
        elif state == 'bulk':
            d_lo, d_hi = bulk_d_min, bulk_d_max
        else:
            raise ValueError(f"Unknown adsorption_state '{adsorption_state}'. "
                             "Choose from: issc, ossc, diffuse, bulk.")

        print(f"  Surface z = {z_surface:.2f} Å  ({'top' if is_top else 'bottom'})")
        print(f"  IHP dist = {ihp_d:.2f} Å,  OHP dist = {ohp_d:.2f} Å")
        print(f"  State '{state}' window: d ∈ [{d_lo:.2f}, {d_hi:.2f}] Å from surface")

        # ------------------------------------------------------------------ #
        # 2. Set up 2D histogram bins                                         #
        # ------------------------------------------------------------------ #
        d_edges = np.arange(d_range[0], d_range[1] + d_bin / 2, d_bin)
        r_edges = np.arange(r_range[0], r_range[1] + r_bin / 2, r_bin)
        n_d = len(d_edges) - 1
        n_r = len(r_edges) - 1

        # Accumulator: [d_bins, r_bins]
        hist2d    = np.zeros((n_d, n_r), dtype=np.float64)
        n_ref_ion_frames = 0

        # Bulk density accumulated in the same pass (avoids a second trajectory read)
        n_bulk_probes = 0.0
        bulk_frames   = 0

        # Optional raw position accumulators (for Bourg scatter plot style)
        raw_d_list = [] if collect_raw_positions else None
        raw_r_list = [] if collect_raw_positions else None
        _raw_count  = 0
        _ion_d_sum  = 0.0  # for computing mean ion d_surface

        # ------------------------------------------------------------------ #
        # 3. Box centering offset (must match EDL analysis)                   #
        # ------------------------------------------------------------------ #
        ts0 = self.u.trajectory[0]
        box_x = ts0.dimensions[0]
        box_y = ts0.dimensions[1]
        box_z = ts0.dimensions[2]
        z_offset = box_z / 2.0 if center_box else 0.0

        # Safety check: r_range[1] must be ≤ half the smallest lateral dimension.
        # If it exceeds this, the minimum-image PBC wrapping is insufficient and
        # the same probe atom can be counted multiple times (artificial peaks at r > L/2).
        _r_max = r_range[1]
        _half_xy = min(box_x, box_y) / 2.0
        if _r_max > _half_xy:
            import warnings
            warnings.warn(
                f"r_range[1] = {_r_max:.2f} Å exceeds half the box lateral dimension "
                f"({_half_xy:.2f} Å). Lateral PBC minimum-image is only valid for "
                f"r < L_xy/2. Reduce r_range[1] to ≤ {_half_xy:.1f} Å to avoid "
                f"double-counting artefacts.",
                UserWarning, stacklevel=2
            )

        # ------------------------------------------------------------------ #
        # 4. Main loop over trajectory                                        #
        # ------------------------------------------------------------------ #
        n_frames = len(self.u.trajectory[::step])

        for ts in tqdm(self.u.trajectory[::step], desc=f"Density map ({state})", total=n_frames):
            bx = ts.dimensions[0]
            by = ts.dimensions[1]

            # Get positions, apply z centering
            ref_pos   = ref_ion_sel.positions.copy()
            probe_pos = probe_sel.positions.copy()
            ref_pos[:, 2]   -= z_offset
            probe_pos[:, 2] -= z_offset

            # Absolute distance of each ref ion from the surface
            ref_d_surface = np.abs(ref_pos[:, 2] - z_surface)

            # Absolute distance of all probe atoms from the surface
            # (computed unconditionally so bulk accumulation covers every frame)
            probe_d_surface = np.abs(probe_pos[:, 2] - z_surface)

            # Bulk probe count — every frame contributes, regardless of whether
            # any ref ions are in the adsorption-state window this frame.
            # This avoids biasing ρ_bulk toward frames correlated with surface ions.
            _bulk_dist_mask = (probe_d_surface >= bulk_d_min) & (probe_d_surface < bulk_d_max)
            # Guard: if the opposite surface position is known, exclude probes
            # that are actually close to that surface (they are not "bulk").
            if z_surface_opposite is not None:
                probe_d_opposite = np.abs(probe_pos[:, 2] - z_surface_opposite)
                _bulk_dist_mask &= (probe_d_opposite >= bulk_d_min)
            n_bulk_probes += np.sum(_bulk_dist_mask)
            bulk_frames += 1

            # Select ref ions in the target adsorption-state window
            state_mask = (ref_d_surface >= d_lo) & (ref_d_surface < d_hi)
            selected_ref = ref_pos[state_mask]

            if len(selected_ref) == 0:
                continue

            # Accumulate mean ion distance from surface
            _ion_d_sum += ref_d_surface[state_mask].sum()

            # For each selected ref ion, accumulate probe density
            for ion_pos in selected_ref:
                # --- lateral distance with minimum image convention ---
                dx = probe_pos[:, 0] - ion_pos[0]
                dy = probe_pos[:, 1] - ion_pos[1]
                dx -= bx * np.round(dx / bx)
                dy -= by * np.round(dy / by)
                r_lat = np.sqrt(dx**2 + dy**2)

                # 2D histogram: (d_probe_surface, r_lateral)
                in_d = (probe_d_surface >= d_range[0]) & (probe_d_surface < d_range[1])
                in_r = r_lat < r_range[1]
                mask = in_d & in_r

                if np.any(mask):
                    h, _, _ = np.histogram2d(
                        probe_d_surface[mask], r_lat[mask],
                        bins=[d_edges, r_edges]
                    )
                    hist2d += h

                    # Optionally collect raw (d, r) positions for scatter rendering
                    # Only keep positions within max_r_collect to bias toward near-ion structure
                    if collect_raw_positions and (max_raw_positions is None or _raw_count < max_raw_positions):
                        collect_mask = mask & (r_lat < max_r_collect)
                        if np.any(collect_mask):
                            raw_d_list.append(probe_d_surface[collect_mask])
                            raw_r_list.append(r_lat[collect_mask])
                            _raw_count += int(np.sum(collect_mask))

                n_ref_ion_frames += 1

        if n_ref_ion_frames == 0:
            print(f"  Warning: No reference ions found in state '{state}'. "
                  "Check adsorption state boundaries vs your data.")
            return None

        print(f"  Accumulated {n_ref_ion_frames} (frame × ion) pairs.")

        # ------------------------------------------------------------------ #
        # 5. Normalise by cylindrical bin volume and ref-ion-frame count      #
        # ------------------------------------------------------------------ #
        # Bin volumes: 2π · r_center · dr · dz  (cylindrical shell)
        # Special case r=0 bin: use area of disk πr_max² · dz / n_r  → or just
        # use r_center = r_bin/2 which naturally gives the correct area.
        r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
        d_centers = 0.5 * (d_edges[:-1] + d_edges[1:])

        # For r=0 centre the bin area is π * (r_bin/2)² * 2 = π r_bin² / 2 ... 
        # But we use the general formula 2π*r_c*dr consistently; for the very 
        # first bin r_c = r_bin/2 and 2π*(r_bin/2)*dr = π*r_bin*dr which is 
        # approximately correct for a thin annulus at small r.
        bin_volumes = 2.0 * np.pi * r_centers[np.newaxis, :] * r_bin * d_bin
        # Guard against exact r=0
        bin_volumes = np.where(bin_volumes > 0, bin_volumes, 1.0)

        # Density: probes per Å³ per (frame×ion)
        density_3d = hist2d / (bin_volumes * n_ref_ion_frames)

        # ------------------------------------------------------------------ #
        # 6. Bulk probe density from bulk region (accumulated in the main loop)#
        # ------------------------------------------------------------------ #
        # bulk_frames and n_bulk_probes were filled during the single trajectory
        # pass above — no second loop needed.
        slab_volume = box_x * box_y * (bulk_d_max - bulk_d_min)
        bulk_density = (n_bulk_probes / bulk_frames) / slab_volume
        mean_ion_d = _ion_d_sum / n_ref_ion_frames
        print(f"  Mean ion d_surface: {mean_ion_d:.2f} Å  (used for ion marker in plot)")
        print(f"  Bulk probe density: {bulk_density:.6f} molecules/Å³  "
              f"({bulk_density * 1e27 / 6.02214076e23:.4f} mol/dm³)")

        # ------------------------------------------------------------------ #
        # 7. Density ratio                                                    #
        # ------------------------------------------------------------------ #
        density_ratio = density_3d / bulk_density

        # Consolidate raw positions
        if collect_raw_positions and raw_d_list:
            raw_d = np.concatenate(raw_d_list) if max_raw_positions is None else np.concatenate(raw_d_list)[:max_raw_positions]
            raw_r = np.concatenate(raw_r_list) if max_raw_positions is None else np.concatenate(raw_r_list)[:max_raw_positions]
        else:
            raw_d = None
            raw_r = None

        return_dict = {
            'd_edges':            d_edges,
            'r_edges':            r_edges,
            'd_centers':          d_centers,
            'r_centers':          r_centers,
            'density_ratio':      density_ratio,
            'density_abs':        density_3d,
            'hist2d_raw':         hist2d,          # raw counts (for combining surfaces)
            'n_ref_ion_frames':   n_ref_ion_frames,
            'bulk_density':       bulk_density,
            'n_bulk_probes_raw':  n_bulk_probes,   # raw bulk counts (for combining)
            'bulk_frames':        bulk_frames,
            'slab_volume':        slab_volume,
            'bin_volumes':        bin_volumes,
            'adsorption_state':   state,
            'ihp_distance':       ihp_d,
            'ohp_distance':       ohp_d,
            'mean_ion_d':         mean_ion_d,
            'z_surface':          z_surface,
            'raw_d':              raw_d,           # scatter positions (None if not collected)
            'raw_r':              raw_r,
        }

        # ------------------------------------------------------------------ #
        # 8. Save cache                                                       #
        # ------------------------------------------------------------------ #
        if save_cache:
            try:
                import os
                os.makedirs(os.path.dirname(cache_file), exist_ok=True)
                save_dict = {k: v for k, v in return_dict.items()
                             if v is not None}
                # raw_d / raw_r may be None; store placeholder so npz round-trips cleanly
                if return_dict.get('raw_d') is None:
                    save_dict['raw_d'] = np.array(None, dtype=object)
                if return_dict.get('raw_r') is None:
                    save_dict['raw_r'] = np.array(None, dtype=object)
                np.savez(cache_file, **save_dict)
                print(f"  Cache saved: {os.path.basename(cache_file)}")
            except Exception as e:
                print(f"  Warning: Cache save failed: {e}")

        return return_dict

    def combine_solvation_maps(self, m_top, m_bot):
        """
        Combine two solvation density maps from the top and bottom clay surfaces
        into a single map with doubled statistics.

        Works by summing the raw histogram counts and raw bulk probe counts from
        both surfaces, then recomputing density_abs, bulk_density, and
        density_ratio from scratch — identical to how combine_edl_surfaces()
        handles 1D profiles.

        Parameters
        ----------
        m_top : dict
            Result from compute_solvation_density_map(..., edl_surface=edl_top).
        m_bot : dict
            Result from compute_solvation_density_map(..., edl_surface=edl_bottom).
            Must have the same d_bin, r_bin, d_range, r_range as m_top.

        Returns
        -------
        dict  Same structure as a single compute_solvation_density_map() result,
              with doubled statistics and 'z_surface' = None.
        """
        import numpy as np

        if m_top['adsorption_state'] != m_bot['adsorption_state']:
            raise ValueError("Top and bottom maps have different adsorption states.")

        # If grids differ, clip both to the common (smaller) range
        d_edges = m_top['d_edges']
        r_edges = m_top['r_edges']

        def _clip(m, de, re):
            """Return hist2d_raw clipped to de x re grid."""
            d_mask = (m['d_centers'] >= de[0]) & (m['d_centers'] <= de[-1])
            r_mask = (m['r_centers'] >= re[0]) & (m['r_centers'] <= re[-1])
            h = m['hist2d_raw'][np.ix_(d_mask, r_mask)]
            return h

        if not (len(m_top['d_edges']) == len(m_bot['d_edges']) and
                len(m_top['r_edges']) == len(m_bot['r_edges']) and
                np.allclose(m_top['d_edges'], m_bot['d_edges']) and
                np.allclose(m_top['r_edges'], m_bot['r_edges'])):
            # Use the intersection of both grids
            d_min = max(m_top['d_edges'][0],  m_bot['d_edges'][0])
            d_max = min(m_top['d_edges'][-1], m_bot['d_edges'][-1])
            r_min = max(m_top['r_edges'][0],  m_bot['r_edges'][0])
            r_max = min(m_top['r_edges'][-1], m_bot['r_edges'][-1])
            # Rebuild edges from top map's spacing (same d_bin/r_bin assumed)
            d_step = m_top['d_edges'][1] - m_top['d_edges'][0]
            r_step = m_top['r_edges'][1] - m_top['r_edges'][0]
            d_edges = np.arange(d_min, d_max + d_step / 2, d_step)
            r_edges = np.arange(r_min, r_max + r_step / 2, r_step)
            hist_top = _clip(m_top, d_edges, r_edges)
            hist_bot = _clip(m_bot, d_edges, r_edges)
            print(f"  Warning: Grid mismatch — clipped to common range: "
                  f"d=[{d_edges[0]:.1f},{d_edges[-1]:.1f}] "
                  f"r=[{r_edges[0]:.1f},{r_edges[-1]:.1f}]")
        else:
            hist_top = m_top['hist2d_raw']
            hist_bot = m_bot['hist2d_raw']

        d_centers = 0.5 * (d_edges[:-1] + d_edges[1:])
        r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])

        # Recompute bin_volumes from the (possibly clipped) r_centers
        r_bin = r_edges[1] - r_edges[0]
        d_bin = d_edges[1] - d_edges[0]
        bin_volumes = 2.0 * np.pi * r_centers[np.newaxis, :] * r_bin * d_bin
        bin_volumes = np.where(bin_volumes > 0, bin_volumes, 1.0)

        # Sum raw histogram counts and ref-ion-frame counts
        hist2d_combined = hist_top + hist_bot
        n_ref_combined  = m_top['n_ref_ion_frames'] + m_bot['n_ref_ion_frames']

        # Recompute density_abs: probes / Å³ / (frame × ion)
        density_3d  = hist2d_combined / (bin_volumes * n_ref_combined)

        # Bulk density: pool raw bulk counts from both surfaces then normalise
        n_bulk_combined = m_top['n_bulk_probes_raw'] + m_bot['n_bulk_probes_raw']
        slab_vol_avg   = 0.5 * (m_top['slab_volume'] + m_bot['slab_volume'])
        bulk_frames    = m_bot['bulk_frames']
        bulk_density   = (n_bulk_combined / bulk_frames) / (2.0 * slab_vol_avg)

        density_ratio = density_3d / bulk_density

        # IHP/OHP: average of both surfaces (they should be very close)
        ihp_d = 0.5 * (m_top['ihp_distance'] + m_bot['ihp_distance'])
        ohp_d = 0.5 * (m_top['ohp_distance'] + m_bot['ohp_distance'])

        # Helper: concatenate two optional arrays (either may be None)
        def _combine_arrays(a, b):
            if a is None and b is None:
                return None
            if a is None:
                return b
            if b is None:
                return a
            return np.concatenate([a, b])

        print(f"  Combined: {m_top['n_ref_ion_frames']} (top) + "
              f"{m_bot['n_ref_ion_frames']} (bottom) = {n_ref_combined} pairs")
        # Weighted mean ion d_surface (fall back to IHP/OHP midpoint for old dicts)
        if 'mean_ion_d' in m_top and 'mean_ion_d' in m_bot:
            mean_ion_d = (
                m_top['mean_ion_d'] * m_top['n_ref_ion_frames'] +
                m_bot['mean_ion_d'] * m_bot['n_ref_ion_frames']
            ) / n_ref_combined
        else:
            mean_ion_d = 0.5 * (ihp_d + ohp_d)

        print(f"  Combined bulk density: {bulk_density:.6f} molecules/Å³  "
              f"({bulk_density * 1e27 / 6.02214076e23:.4f} mol/dm³)")
        print(f"  Combined mean ion d_surface: {mean_ion_d:.2f} Å")

        return {
            'd_edges':            d_edges,
            'r_edges':            r_edges,
            'd_centers':          d_centers,
            'r_centers':          r_centers,
            'density_ratio':      density_ratio,
            'density_abs':        density_3d,
            'hist2d_raw':         hist2d_combined,
            'n_ref_ion_frames':   n_ref_combined,
            'bulk_density':       bulk_density,
            'n_bulk_probes_raw':  n_bulk_combined,
            'bulk_frames':        bulk_frames,
            'slab_volume':        slab_vol_avg,
            'bin_volumes':        bin_volumes,
            'adsorption_state':   m_bot['adsorption_state'],
            'ihp_distance':       ihp_d,
            'ohp_distance':       ohp_d,
            'mean_ion_d':         mean_ion_d,
            'z_surface':          None,  # combined: no single surface z
            'raw_d':              _combine_arrays(m_top.get('raw_d'), m_bot.get('raw_d')),
            'raw_r':              _combine_arrays(m_top.get('raw_r'), m_bot.get('raw_r')),
        }

    def plot_bourg_density_map(self, m,
                               # --- ion annotation ---
                               ion_label='K',            # used in axis label and title
                               state_label=None,         # e.g. 'OSSC'; defaults to m['adsorption_state']
                               # --- 3-color thresholds (ρ/ρ_bulk) ---
                               low_thresh=1.0,           # boundary between white and red
                               high_thresh=3.0,          # boundary between red and black
                               colors=('white', 'red', 'black'),  # colors for <low, low–high, >high
                               # --- minimum raw counts to show (sparse cells → NaN / white) ---
                               min_count=5,
                               # --- ion ball ---
                               show_ion_ball=True,
                               ion_ball_color='#2255ee',
                               ion_ball_radius=0.85,
                               # --- IHP / OHP lines ---
                               show_stern_lines=True,
                               ihp_color='gray', ihp_linestyle='--', ihp_lw=0.8,
                               ohp_color='gray', ohp_linestyle=':', ohp_lw=0.8,
                               # --- axis limits ---
                               xlim=(0.5, 14.0),
                               ylim=(0.0, 8.0),
                               # --- font sizes ---
                               xlabel_fontsize=12, ylabel_fontsize=12,
                               title_fontsize=12, tick_fontsize=10,
                               cbar_fontsize=10,
                               # --- colorbar ---
                               show_colorbar=True,
                               cbar_labels=('<1× bulk', '1–3× bulk', '>3× bulk'),
                               # --- scatter mode (authentic Bourg style: raw atom positions as dots) ---
                               plot_mode='imshow',       # 'imshow' | 'scatter' | 'auto'
                                                         #   auto → scatter if raw_d available AND scatter_mode=True
                               scatter_mode=False,       # legacy alias; ignored when plot_mode != 'auto'
                               scatter_dot_size=0.3,     # marker size in pts² (try 0.1–1.0)
                               scatter_color='black',    # dot color ('black' closest to paper Fig. 5)
                               scatter_alpha=0.4,        # dot opacity
                               scatter_max_points=300_000,  # subsample to this many points (avoids solid-blob crowding)
                               add_jitter=True,          # add tiny spatial jitter to break lattice-spacing artefacts
                               jitter_amount=0.02,       # jitter σ in Å (0.02 is sub-bin, physically negligible)
                               scatter_contours=False,   # overlay ρ/ρ_bulk contours on scatter
                               scatter_contour_levels=(1.0, 3.0),  # contour thresholds
                               # --- anti-pixelation: pre-smooth ratio before applying 3-color norm ---
                               smooth_sigma=0.2,   # Gaussian sigma in bins (try 0.5–1.5); 0 = off
                               # --- anti-pixelation: add grain noise before display (imshow mode only) ---
                               noise_sigma=0.0,   # scale of noise added to ratio (try 0.15–0.4)
                               noise_mode='laplacian',  # 'laplacian' | 'gaussian' | 'uniform'
                               # --- figure layout ---
                               figsize=(11, 4.2),
                               # --- save ---
                               save_plot=True,
                               filename=None,
                               dpi=300,
                               # --- return ---
                               return_fig=False):
        """
        Plot a single combined solvation-density map in Bourg & Sposito (2011)
        Fig. 5 style: 3-color ListedColormap (white / red / black), blue ion
        ball at mean_ion_d, gray IHP/OHP lines.

        Parameters
        ----------
        m : dict
            Output of combine_solvation_maps() or compute_solvation_density_map().
        ion_label : str
            Ion symbol used in the y-axis label and title (e.g. 'K', 'Na', 'Ca').
        state_label : str or None
            Adsorption-state label for the title.  Defaults to m['adsorption_state'].upper().
        low_thresh, high_thresh : float
            ρ/ρ_bulk boundaries for the 3 color bands.
        colors : 3-tuple of str
            Colors for the three bands: below low_thresh, between thresholds, above high_thresh.
        min_count : int
            Bins with fewer raw counts are masked (displayed as white/NaN).
        show_ion_ball : bool
            Draw a filled circle at (mean_ion_d, 0) to mark the average ion position.
        ion_ball_color, ion_ball_radius : appearance of the ion marker.
        show_stern_lines : bool
            Draw vertical lines at IHP and OHP distances.
        ihp_color, ihp_linestyle, ihp_lw : IHP line style.
        ohp_color, ohp_linestyle, ohp_lw : OHP line style.
        xlim : (float, float)
            x-axis limits in Å.
        ylim : (float, float)
            y-axis limits in Å.
        xlabel_fontsize, ylabel_fontsize, title_fontsize, tick_fontsize, cbar_fontsize : int
            Font sizes for the respective elements.
        cbar_labels : 3-tuple of str
            Tick labels for the three color bands.
        figsize : (float, float)
            Figure size in inches.
        save_plot : bool
            Save the figure to disk if True.
        filename : str or None
            Output filename.  Defaults to '<ion_label>_water_<state>_bourg.png'.
        dpi : int
            Resolution for saved figure.
        return_fig : bool
            If True, return (fig, ax) instead of calling plt.show().
        """
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors

        state = state_label if state_label is not None else m['adsorption_state'].upper()

        bourg_cmap = mcolors.ListedColormap(list(colors))
        bourg_cmap.set_bad('white')
        bourg_norm = mcolors.BoundaryNorm(
            boundaries=[0, low_thresh, high_thresh, 1e6], ncolors=3)

        ratio = m['density_ratio'].copy().T          # shape (n_r, n_d)
        raw   = m['hist2d_raw'].T
        ratio[raw < min_count] = np.nan              # mask sparse cells

        # Pre-smooth to remove staircase edges on the 3-color boundaries.
        # Uses NaN-aware Gaussian: smooth numerator and denominator separately
        # so masked cells don't bleed into valid data.
        if smooth_sigma > 0:
            from scipy.ndimage import gaussian_filter
            valid = np.isfinite(ratio).astype(float)
            ratio_filled = np.where(np.isfinite(ratio), ratio, 0.0)
            ratio_sm  = gaussian_filter(ratio_filled, sigma=smooth_sigma)
            weight_sm = gaussian_filter(valid,        sigma=smooth_sigma)
            ratio = np.where(weight_sm > 0.1, ratio_sm / weight_sm, np.nan)

        # Optional grain noise (preserves hard 3-color boundaries while
        # breaking up pixelated block appearance — NOT a smooth blur)
        if noise_sigma > 0:
            rng = np.random.default_rng(42)
            if noise_mode == 'laplacian':
                noise = rng.laplace(0, noise_sigma, size=ratio.shape)
            elif noise_mode == 'uniform':
                noise = rng.uniform(-noise_sigma, noise_sigma, size=ratio.shape)
            else:  # 'gaussian'
                noise = rng.normal(0, noise_sigma, size=ratio.shape)
            ratio = ratio + noise   # NaN cells stay NaN (nan+x = nan)

        ion_d = m['mean_ion_d']

        if filename is None:
            filename = f"{ion_label}_water_{state}_bourg.png"

        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
        ax.set_facecolor('white')

        # Resolve plot_mode: 'auto' picks scatter only if scatter_mode=True AND raw_d is populated
        _has_raw = m.get('raw_d') is not None and len(m.get('raw_d', [])) > 0
        if plot_mode == 'auto':
            _use_scatter = scatter_mode and _has_raw
        elif plot_mode == 'scatter':
            _use_scatter = True
        else:  # 'imshow'
            _use_scatter = False

        if _use_scatter:
            # ---- Authentic Bourg approach: scatter raw atom positions ----
            raw_d = m.get('raw_d')
            raw_r = m.get('raw_r')
            if raw_d is None or len(raw_d) == 0:
                raise ValueError(
                    "scatter / auto mode requires compute_solvation_density_map(..., "
                    "collect_raw_positions=True).  raw_d is empty or None.")
            # Subsample to avoid solid-blob overcrowding
            n_pts = len(raw_d)
            rng = np.random.default_rng(42)
            if scatter_max_points and n_pts > scatter_max_points:
                idx = rng.choice(n_pts, scatter_max_points, replace=False)
                plot_d = raw_d[idx].copy()
                plot_r = raw_r[idx].copy()
                print(f"  Scatter: subsampled {scatter_max_points:,} / {n_pts:,} points")
            else:
                plot_d = raw_d.copy()
                plot_r = raw_r.copy()
            # Jitter: breaks up lattice-spacing clusters from repeated frame positions.
            # 0.02 Å is well below any bin width so it does not misrepresent positions.
            if add_jitter and jitter_amount > 0:
                plot_d += rng.normal(0, jitter_amount, size=len(plot_d))
                plot_r += rng.normal(0, jitter_amount, size=len(plot_r))
                plot_r = np.abs(plot_r)   # r must stay non-negative after jitter
            ax.scatter(plot_d, plot_r, s=scatter_dot_size, c=scatter_color,
                       alpha=scatter_alpha, linewidths=0, rasterized=True)
            im = None  # no imshow to attach colorbar to
            if scatter_contours and scatter_contour_levels:
                # Draw ρ/ρ_bulk contour lines from the histogram on top
                _r = m['density_ratio'].T   # (n_r, n_d)
                _r_masked = np.where(m['hist2d_raw'].T >= min_count, _r, np.nan)
                ax.contour(
                    m['d_centers'], m['r_centers'], _r_masked,
                    levels=list(scatter_contour_levels),
                    colors='black', linewidths=0.8)
        else:
            # ---- Histogram imshow path ----
            im = ax.imshow(
                ratio,
                origin='lower',
                aspect='auto',
                extent=[m['d_centers'][0], m['d_centers'][-1],
                        m['r_centers'][0], m['r_centers'][-1]],
                cmap=bourg_cmap,
                norm=bourg_norm,
                interpolation='nearest',
            )

        if show_ion_ball:
            ax.add_patch(plt.Circle(
                (ion_d, 0), radius=ion_ball_radius,
                color=ion_ball_color, zorder=5, clip_on=True))

        if show_stern_lines:
            ax.axvline(m['ihp_distance'], color=ihp_color,
                       linestyle=ihp_linestyle, linewidth=ihp_lw, label='IHP')
            ax.axvline(m['ohp_distance'], color=ohp_color,
                       linestyle=ohp_linestyle, linewidth=ohp_lw, label='OHP')

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel('z* distance from clay surface (Å)', fontsize=xlabel_fontsize)
        ax.set_ylabel(
            rf'$\Delta_{{xy}}$ from {ion_label}$^+$ (Å)', fontsize=ylabel_fontsize)
        ax.set_title(
            rf'{ion_label}$^+$ {state} — water O density (Bourg Fig. 5 style)',
            fontsize=title_fontsize, fontweight='bold')
        ax.tick_params(labelsize=tick_fontsize)

        if show_colorbar and im is not None:
            cbar = fig.colorbar(im, ax=ax,
                                ticks=[low_thresh * 0.5,
                                       0.5 * (low_thresh + high_thresh),
                                       high_thresh + 0.5],
                                shrink=0.8)
            cbar.ax.set_yticklabels(list(cbar_labels), fontsize=cbar_fontsize)

        if save_plot:
            fig.savefig(filename, dpi=dpi, bbox_inches='tight')
            print(f"Saved: {filename}  "
                  f"(ion_d={ion_d:.2f} Å, IHP={m['ihp_distance']:.2f} Å, "
                  f"OHP={m['ohp_distance']:.2f} Å)")

        if return_fig:
            return fig, ax

        plt.show()

    def plot_solvation_density_map(self, maps,
                                   # --- layout ---
                                   panel_labels=None,
                                   figsize=None,
                                   # --- 3-color mode (overrides cmap/vmin/vmax when set) ---
                                   colors=None,            # e.g. ('white','#4a90d9','#003580'); None = use cmap
                                   low_thresh=1.0,         # ρ/ρ_bulk boundary: white → mid color
                                   high_thresh=3.0,        # ρ/ρ_bulk boundary: mid → dark color
                                   min_count=0,            # mask bins with fewer raw counts (0 = off)
                                   cbar_labels=None,       # e.g. ('<1× bulk','1–3× bulk','>3× bulk')
                                   # --- continuous color scale (used when colors=None) ---
                                   vmin=0.0, vmax=5.0,
                                   cmap='hot_r',
                                   # --- Bourg scatter-style rendering ---
                                   scatter_style=False,     # True = scatter plot like Bourg Fig. 5
                                   scatter_color='red',     # dot color
                                   scatter_size=0.3,        # marker size (pts²)
                                   scatter_alpha=1.0,       # dot opacity
                                   # --- contour thresholds ---
                                   show_contours=True,
                                   contour_levels=(0.5, 1.0, 3.0),
                                   contour_colors=('gray', 'black', 'black'),
                                   contour_linewidths=(0.6, 1.0, 1.2),
                                   # --- colormap style (used when scatter_style=False) ---
                                   smooth_sigma=0.0,
                                   interpolation='bilinear',
                                   # --- clip d-axis to hide noisy bulk tail ---
                                   d_max_plot=None,
                                   # --- axis labels ---
                                   xlabel_fontsize=12, ylabel_fontsize=12,
                                   title_fontsize=11, tick_fontsize=10,
                                   cbar_fontsize=10,
                                   # --- IHP/OHP lines ---
                                   show_stern_lines=True,
                                   # --- save ---
                                   save_plot=True,
                                   filename='solvation_density_map.png',
                                   dpi=200,
                                   return_fig=False):
        """
        Plot 2D solvation density maps from compute_solvation_density_map().

        Reproduces the style of Bourg & Sposito (2011) Figs. 5 and 6:
        - X-axis: absolute distance of probe from clay surface (Å)
        - Y-axis: lateral distance from reference ion (Å)
        - Color: ρ/ρ_bulk

        Parameters
        ----------
        maps : dict or list of dict
            Single result dict from compute_solvation_density_map(), or a list
            of such dicts for a multi-panel figure (one panel per adsorption state).
        panel_labels : list of str, optional
            Labels for each panel (e.g. ['bulk', 'diffuse', 'OSSC', 'ISSC']).
        figsize : tuple, optional
            Figure size.  If None, auto-sized based on number of panels.
        scatter_style : bool, default False
            If True, reproduce Bourg & Sposito (2011) Fig. 5 style: scatter raw
            water O positions as tiny dots on a white background, with black
            contour lines at contour_levels.  Requires compute_solvation_density_map
            was called with collect_raw_positions=True.
        scatter_color, scatter_size, scatter_alpha : dot appearance.
        contour_levels : tuple
            ρ/ρ_bulk thresholds for contour lines.  In scatter_style the
            contours are drawn in black to match Bourg.
        vmin, vmax : float
            Color scale limits for ρ/ρ_bulk (used when scatter_style=False).
        cmap : str, default 'hot_r'
            Matplotlib colormap (used when scatter_style=False).
        smooth_sigma : float, default 0.0
            Optional Gaussian pre-smoothing (in bins) before display.
        interpolation : str, default 'bilinear'
            imshow interpolation method (used when scatter_style=False).
        d_max_plot : float or None
            Clip the x-axis to this distance to hide the noisy bulk tail.
        show_stern_lines : bool, default True
            Draw vertical dashed lines at IHP and OHP distances on each panel.
        save_plot, filename, dpi : as usual.
        return_fig : bool, default False
        """
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        from matplotlib.colors import Normalize

        if isinstance(maps, dict):
            maps = [maps]

        n_panels = len(maps)
        if figsize is None:
            figsize = (4.5 * n_panels, 4.5)

        if panel_labels is None:
            panel_labels = [m['adsorption_state'].upper() for m in maps]

        fig, axes = plt.subplots(1, n_panels, figsize=figsize,
                                 sharey=True, constrained_layout=True)
        if n_panels == 1:
            axes = [axes]

        # Choose between 3-color discrete mode and continuous colormap mode
        use_3color = colors is not None
        if use_3color:
            _cmap = mcolors.ListedColormap(list(colors))
            _cmap.set_bad('white')
            norm = mcolors.BoundaryNorm(
                boundaries=[0, low_thresh, high_thresh, 1e6], ncolors=3)
        else:
            _cmap = cmap
            norm = Normalize(vmin=vmin, vmax=vmax)
        im_last = None

        for ax, m, label in zip(axes, maps, panel_labels):
            d = m['d_centers']
            r = m['r_centers']
            Z = m['density_ratio'].T   # shape (n_r, n_d)

            # Optional Gaussian pre-smoothing
            if smooth_sigma > 0:
                from scipy.ndimage import gaussian_filter
                Z = gaussian_filter(Z, sigma=smooth_sigma)

            # Clip to d_max_plot if requested
            d_edges = m['d_edges']
            r_edges = m['r_edges']
            d_lo_plot = d_edges[0]
            d_hi_plot = d_max_plot if d_max_plot is not None else d_edges[-1]
            if d_max_plot is not None:
                d_mask = d <= d_hi_plot
                d_plot = d[d_mask]
                Z_plot = Z[:, d_mask]
                d_ext = d_edges[d_edges <= d_hi_plot + (d_edges[1] - d_edges[0])]
            else:
                d_plot = d
                Z_plot = Z
                d_ext = d_edges

            # Apply min_count mask in 3-color mode
            if use_3color and min_count > 0 and 'hist2d_raw' in m:
                raw_counts = m['hist2d_raw'].T
                if raw_counts.shape == Z_plot.shape:
                    Z_plot = Z_plot.copy()
                    Z_plot[raw_counts[:, :Z_plot.shape[1]] < min_count] = np.nan

            # Use imshow for smooth bilinear interpolation (colormap style)
            if scatter_style:
                # ---- Bourg scatter style: raw positions as tiny red dots ----
                ax.set_facecolor('white')
                raw_d = m.get('raw_d')
                raw_r = m.get('raw_r')
                if raw_d is None or len(raw_d) == 0:
                    # Fall back to a fake scatter using the histogram:
                    # re-expand bins to approximate individual positions
                    print(f"  Warning: No raw positions in map '{label}'. "
                          "Re-run compute_solvation_density_map with "
                          "collect_raw_positions=True for Bourg scatter style.")
                    # Render dense imshow as fallback
                    im = ax.imshow(Z_plot, origin='lower', aspect='auto',
                                   extent=[d_lo_plot, d_hi_plot, r_edges[0], r_edges[-1]],
                                   cmap=_cmap, norm=norm, interpolation='nearest')
                    im_last = im
                else:
                    # Clip scatter points to d_max_plot if set
                    if d_max_plot is not None:
                        pmask = raw_d <= d_hi_plot
                        rd, rr = raw_d[pmask], raw_r[pmask]
                    else:
                        rd, rr = raw_d, raw_r
                    ax.scatter(rd, rr,
                               s=scatter_size, c=scatter_color,
                               alpha=scatter_alpha, linewidths=0, rasterized=True)
                    im_last = None  # no colorbar for scatter
            else:
                _interp = 'nearest' if use_3color else interpolation
                im = ax.imshow(
                    Z_plot,
                    origin='lower',
                    aspect='auto',
                    extent=[d_lo_plot, d_hi_plot, r_edges[0], r_edges[-1]],
                    cmap=_cmap,
                    norm=norm,
                    interpolation=_interp,
                )
                im_last = im

            # Contour lines at user-specified thresholds
            if show_contours and len(contour_levels) > 0:
                D, R = np.meshgrid(d_plot, r)
                lws = contour_linewidths if len(contour_linewidths) == len(contour_levels) \
                      else [0.8] * len(contour_levels)
                for level, color, lw in zip(contour_levels, contour_colors, lws):
                    try:
                        ax.contour(D, R, Z_plot, levels=[level],
                                   colors=[color], linewidths=lw)
                    except Exception:
                        pass

            # IHP / OHP vertical lines
            if show_stern_lines:
                line_color = 'black' if scatter_style else 'cyan'
                line_color2 = 'black' if scatter_style else 'lime'
                ax.axvline(m['ihp_distance'], color=line_color, linestyle='--',
                           linewidth=0.9, alpha=0.8, label=f"IHP {m['ihp_distance']:.1f} Å")
                ax.axvline(m['ohp_distance'], color=line_color2, linestyle=':',
                           linewidth=0.9, alpha=0.8, label=f"OHP {m['ohp_distance']:.1f} Å")

            ax.set_xlim(d_lo_plot, d_hi_plot)
            ax.set_ylim(r_edges[0], r_edges[-1])
            ax.set_xlabel('Distance from surface (Å)', fontsize=xlabel_fontsize)
            ax.tick_params(labelsize=tick_fontsize)
            ax.set_title(label, fontsize=title_fontsize, fontweight='bold')

        axes[0].set_ylabel(r'$\Delta_{xy}$ lateral distance from ion (Å)',
                           fontsize=ylabel_fontsize)

        # Shared colorbar (only for colormap style)
        if not scatter_style and im_last is not None:
            cbar = fig.colorbar(im_last, ax=axes, shrink=0.8, pad=0.02)
            if use_3color and cbar_labels is not None:
                # Place ticks at the midpoint of each color band
                _mids = [low_thresh / 2,
                         (low_thresh + high_thresh) / 2,
                         high_thresh + (high_thresh - low_thresh) / 2]
                cbar.set_ticks(_mids)
                cbar.set_ticklabels(list(cbar_labels))
            else:
                cbar.set_label(r'$\rho\,/\,\rho_\mathrm{bulk}$', fontsize=cbar_fontsize)
            cbar.ax.tick_params(labelsize=cbar_fontsize)

        if save_plot:
            fig.savefig(filename, dpi=dpi, bbox_inches='tight')
            print(f"Plot saved: {filename}")

        if return_fig:
            return fig, axes

        plt.show()

    def plot_combined_edl(self, combined,
                          # --- unit control ---
                          y_units='mol/dm3',
                          # --- ions to include ---
                          ions=None,
                          # --- axis limits ---
                          xlim=None, ylim=None,
                          # --- figure layout ---
                          figsize=(8, 5),
                          # --- font sizes ---
                          xlabel_fontsize=12, ylabel_fontsize=12,
                          title_fontsize=13, legend_fontsize=10, tick_fontsize=10,
                          # --- font weights ---
                          xlabel_fontweight='normal', ylabel_fontweight='normal',
                          title_fontweight='bold', tick_fontweight='normal',
                          # --- legend ---
                          show_legend=True,
                          legend_loc='upper right',
                          legend_framealpha=0.7,
                          # --- title ---
                          show_title=True,
                          title=None,
                          # --- IHP / OHP markers ---
                          show_stern_planes=True,
                          stern_linestyle='--',
                          stern_linewidth=0.8,
                          stern_alpha=0.6,
                          # --- ion colours (override defaults) ---
                          ion_colors=None,
                          # --- line style ---
                          linewidth=1.8,
                          # --- save ---
                          save_plot=True,
                          filename='combined_edl_density.png',
                          dpi=200,
                          # --- return figure ---
                          return_fig=False):
        """
        Plot folded ion density profiles from combine_edl_surfaces().

        Parameters
        ----------
        combined : dict
            Output of combine_edl_surfaces().
        y_units : str
            Y-axis unit.  One of:
              'mol/dm3'   – molar concentration (mol dm⁻³ = M)  [Bourg-style]
              'ions/A3'   – raw number density (ions Å⁻³)
              'ions/nm3'  – number density in nm⁻³
        ions : list of str, optional
            Which ions to plot.  If None, plots all ions in combined['ion_densities'].
        xlim : tuple (xmin, xmax), optional
            X-axis limits in Å.
        ylim : tuple (ymin, ymax), optional
            Y-axis limits (in chosen y_units).
        figsize : tuple, default (8, 5)
        xlabel_fontsize : int, default 12
        ylabel_fontsize : int, default 12
        title_fontsize  : int, default 13
        legend_fontsize : int, default 10
        tick_fontsize   : int, default 10
        show_legend : bool, default True
        legend_loc : str, default 'upper right'
        legend_framealpha : float, default 0.7
        show_title : bool, default True
        title : str, optional
            Custom title.  If None and show_title=True, a default title is used.
        show_stern_planes : bool, default True
            Draw vertical dashed lines at mean IHP and OHP distances.
        stern_linestyle : str, default '--'
        stern_linewidth : float, default 0.8
        stern_alpha : float, default 0.6
        ion_colors : dict, optional
            Map ion name → matplotlib colour string.  Unspecified ions use defaults.
        linewidth : float, default 1.8
        save_plot : bool, default True
        filename : str, default 'combined_edl_density.png'
        dpi : int, default 200
        return_fig : bool, default False
            If True, returns (fig, ax) so the caller can further customise.

        Returns
        -------
        None, or (fig, ax) if return_fig=True.
        """
        import numpy as np
        import matplotlib.pyplot as plt

        NA = 6.02214076e23  # mol⁻¹

        # Unit conversion factor and y-label
        _units = y_units.lower().replace(' ', '')
        if _units in ('mol/dm3', 'moldm3', 'm', 'molar'):
            # 1 ion/Å³ × (1 Å³/1e-30 m³) / NA / (1e3 dm³/m³)
            # = 1e-30 / NA / 1e-3  = 1e-27 / NA
            # So:  c [mol/dm³] = ρ [ions/Å³] * 1e-27 * NA  ... wait:
            # ρ ions/Å³  →  ρ * 1e30 ions/m³  →  ρ * 1e30 / NA mol/m³
            #             →  ρ * 1e30 / NA / 1e3 mol/dm³
            #             = ρ * 1e27 / NA
            conv = 1e27 / NA       # ≈ 1660.54
            ylabel = r'$c$ (mol dm$^{-3}$)'
        elif _units in ('ions/nm3', 'ionsnm3', 'nm-3'):
            conv = 1e3             # 1 Å⁻³ = 1000 nm⁻³
            ylabel = r'$\rho$ (ions nm$^{-3}$)'
        else:  # default: ions/Å³
            conv = 1.0
            ylabel = r'$\rho$ (ions Å$^{-3}$)'

        # Default ion colour palette
        _default_colors = {
            'Na': 'darkblue',  'NA': 'darkblue',
            'K':  'purple',    'K' : 'purple',
            'Ca': 'orange',    'CA': 'orange',
            'Mg': 'green',     'MG': 'green',
            'Cl': 'red',       'CL': 'red',
        }
        if ion_colors is not None:
            _default_colors.update(ion_colors)

        d = combined['d_centers']
        ions_to_plot = ions if ions is not None else sorted(combined['ion_densities'].keys())

        fig, ax = plt.subplots(figsize=figsize)

        for ion in ions_to_plot:
            if ion not in combined['ion_densities']:
                print(f"  Warning: Ion '{ion}' not found in combined data — skipping.")
                continue
            rho = combined['ion_densities'][ion] * conv
            color = _default_colors.get(ion, None)
            ax.plot(d, rho, label=ion, linewidth=linewidth,
                    color=color if color else None)

        # IHP / OHP vertical lines
        if show_stern_planes and 'stern_layer' in combined:
            sl = combined['stern_layer'].get('mean', {})
            ihp_d = sl.get('ihp_distance')
            ohp_d = sl.get('ohp_distance')
            if ihp_d is not None:
                ax.axvline(ihp_d, color='grey', linestyle=stern_linestyle,
                           linewidth=stern_linewidth, alpha=stern_alpha,
                           label=f'IHP ({ihp_d:.1f} Å)')
            if ohp_d is not None:
                ax.axvline(ohp_d, color='black', linestyle=stern_linestyle,
                           linewidth=stern_linewidth, alpha=stern_alpha,
                           label=f'OHP ({ohp_d:.1f} Å)')

        ax.set_xlabel('Distance from surface (Å)', fontsize=xlabel_fontsize,
                     fontweight=xlabel_fontweight)
        ax.set_ylabel(ylabel, fontsize=ylabel_fontsize,
                     fontweight=ylabel_fontweight)
        ax.tick_params(labelsize=tick_fontsize)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_fontweight(tick_fontweight)

        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)

        if show_title:
            _title = title if title is not None else 'Ion density profiles (both surfaces combined)'
            ax.set_title(_title, fontsize=title_fontsize, fontweight=title_fontweight)

        if show_legend:
            ax.legend(fontsize=legend_fontsize, loc=legend_loc,
                      framealpha=legend_framealpha)

        plt.tight_layout()

        if save_plot:
            fig.savefig(filename, dpi=dpi, bbox_inches='tight')
            print(f"Plot saved: {filename}")

        if return_fig:
            return fig, ax

        plt.show()

    def _print_edl_summary_report(self, results):
        """Print formatted summary table of EDL analysis results"""
        
        print("\n" + "="*80)
        print("EDL ANALYSIS SUMMARY REPORT".center(80))
        print("="*80)
        
        # Surface Properties Table
        print("\n" + "─"*80)
        print("SURFACE PROPERTIES".center(80))
        print("─"*80)
        print(f"{'Property':<40} {'Value':>20} {'Unit':>15}")
        print("─"*80)
        print(f"{'Surface charge density':<40} {results['surface_charge_density']:>20.6f} {'e/Å²':>15}")
        print("─"*80)
        
        # Stern Layer Table
        if 'stern_layer' in results:
            stern = results['stern_layer']
            print("\n" + "─"*80)
            print("STERN LAYER".center(80))
            print("─"*80)
            print(f"{'Parameter':<40} {'Value':>20} {'Unit':>15}")
            print("─"*80)
            print(f"{'Inner Helmholtz Plane (IHP)':<40} {stern['ihp_position']:>20.2f} {'Å':>15}")
            print(f"{'Outer Helmholtz Plane (OHP)':<40} {stern['ohp_position']:>20.2f} {'Å':>15}")
            print(f"{'Stern layer thickness':<40} {stern['stern_thickness']:>20.2f} {'Å':>15}")
            if 'ihp_density' in stern:
                print(f"{'IHP peak density':<40} {stern['ihp_density']:>20.4f} {'1/Å³':>15}")
            if 'ohp_density' in stern:
                print(f"{'OHP peak density':<40} {stern['ohp_density']:>20.4f} {'1/Å³':>15}")
            print("─"*80)
        
        # Debye Length Table
        if 'debye_length' in results:
            debye = results['debye_length']
            print("\n" + "─"*80)
            print("DEBYE SCREENING LENGTH".center(80))
            print("─"*80)
            print(f"{'Parameter':<40} {'Value':>20} {'Unit':>15}")
            print("─"*80)
            print(f"{'Theoretical (from bulk conc.)':<40} {debye['lambda_D_theoretical']:>20.2f} {'Å':>15}")
            if debye.get('lambda_D_fitted'):
                print(f"{'Fitted (from potential decay)':<40} {debye['lambda_D_fitted']:>20.2f} {'Å':>15}")
            else:
                print(f"{'Fitted (from potential decay)':<40} {'N/A':>20} {'':>15}")
            print("─"*80)
            
            # Bulk Concentrations Table
            print("\n" + "─"*80)
            print("BULK ION CONCENTRATIONS".center(80))
            print("─"*80)
            print(f"{'Ion':<15} {'Concentration (M)':>25} {'Concentration (mM)':>25}")
            print("─"*80)
            for ion, data in sorted(debye['bulk_concentrations'].items()):
                conc_M = data['concentration_M']
                conc_mM = conc_M * 1000
                print(f"{ion:<15} {conc_M:>25.4f} {conc_mM:>25.2f}")
            print("─"*80)
        
        # Ion Adsorption Modes Table
        if 'adsorption_modes' in results:
            print("\n" + "─"*80)
            print("ION ADSORPTION MODES".center(80))
            print("─"*80)
            print(f"{'Ion':<10} {'Inner-sphere (%)':>20} {'Outer-sphere (%)':>20} {'Diffuse layer (%)':>20}")
            print("─"*80)
            for ion, modes in sorted(results['adsorption_modes'].items()):
                inner = modes['fraction_inner_sphere'] * 100
                outer = modes['fraction_outer_sphere'] * 100
                diffuse = modes['fraction_diffuse_layer'] * 100
                print(f"{ion:<10} {inner:>20.1f} {outer:>20.1f} {diffuse:>20.1f}")
            print("─"*80)
            
            # Detailed counts
            print("\n" + "─"*80)
            print("ION COUNTS BY REGION".center(80))
            print("─"*80)
            print(f"{'Ion':<10} {'Inner-sphere':>20} {'Outer-sphere':>20} {'Diffuse layer':>20} {'Total':>15}")
            print("─"*80)
            for ion, modes in sorted(results['adsorption_modes'].items()):
                inner_count = modes['inner_sphere_count']
                outer_count = modes['outer_sphere_count']
                diffuse_count = modes['diffuse_layer_count']
                total = modes['total_count']
                print(f"{ion:<10} {inner_count:>20.2f} {outer_count:>20.2f} {diffuse_count:>20.2f} {total:>15.2f}")
            print("─"*80)
    
    def _get_ion_charge(self, ion_name, charge_dict):
        """Helper to get ion charge with flexible matching"""
        ion_normalized = ''.join(c for c in ion_name.upper() if c.isalpha())
        
        if ion_normalized in charge_dict:
            return charge_dict[ion_normalized]
        
        # Substring matching
        for key, value in charge_dict.items():
            if key.upper() in ion_name.upper() or ion_name.upper() in key.upper():
                return value
        
        return 0.0
    
    def _solve_poisson_1d_edl(self, charge_density_per_angstrom3, dz, epsilon_r, T):
        """Solve 1D Poisson equation for EDL — full-box geometry.

        The z-array spans the complete simulation box from inside the bottom
        clay layer to inside the top clay layer, with the water/ion region in
        between.  The physically correct boundary conditions for this geometry
        are:

          i=0   (inside bottom clay): Neumann  dφ/dz = 0
                  Electric field is zero deep inside the clay.
          i=n-1 (inside top clay):   Neumann  dφ/dz = 0
                  Same reason.
          i=mid (midplane, z≈0):     Dirichlet φ = 0
                  The midplane between two symmetric surfaces is the natural
                  bulk reference (φ_bulk ≡ 0).

        Neumann at both ends makes the system singular (underdetermined by an
        additive constant).  The Dirichlet constraint at the midpoint removes
        the singularity and pins the reference without distorting the profile.

        The previous implementation used periodic BC which is only correct for
        truly periodic systems.  The one-sided Neumann+Dirichlet approach used
        briefly after the first fix was wrong because it placed φ=0 inside one
        of the clay layers rather than at the midplane.
        """
        from scipy.sparse import lil_matrix
        from scipy.sparse.linalg import spsolve

        n = len(charge_density_per_angstrom3)

        # --- Unit conversions ---
        e          = 1.602e-19   # C
        epsilon_0  = 8.854e-12   # F/m
        k_B        = 1.381e-23   # J/K
        dz_m       = dz * 1e-10  # Å → m

        charge_density_SI = charge_density_per_angstrom3 * e / (1e-10)**3
        rhs = -charge_density_SI / (epsilon_0 * epsilon_r)

        # --- Build FD matrix ---
        inv_dz2 = 1.0 / dz_m**2
        A = lil_matrix((n, n), dtype=np.float64)

        # Interior rows: standard second-order central difference
        for i in range(1, n - 1):
            A[i, i - 1] =  inv_dz2
            A[i, i]     = -2.0 * inv_dz2
            A[i, i + 1] =  inv_dz2

        # Row 0 — Neumann dφ/dz = 0 at left edge (inside bottom clay):
        #   one-sided first-order: (φ[1] - φ[0]) / dz = 0
        A[0, 0] = -1.0 / dz_m
        A[0, 1] =  1.0 / dz_m
        rhs[0]  =  0.0

        # Row n-1 — Neumann dφ/dz = 0 at right edge (inside top clay):
        #   one-sided first-order: (φ[n-1] - φ[n-2]) / dz = 0
        A[n - 1, n - 2] = -1.0 / dz_m
        A[n - 1, n - 1] =  1.0 / dz_m
        rhs[n - 1]      =  0.0

        # Midplane row — Dirichlet φ = 0 (removes the additive-constant null space
        # that Neumann-Neumann leaves and pins the physical bulk reference):
        mid = n // 2
        A[mid, :]   = 0.0
        A[mid, mid] = 1.0
        rhs[mid]    = 0.0

        A = A.tocsr()

        # --- Solve ---
        potential_SI = spsolve(A, rhs)

        # Convert to kT/e units (dimensionless reduced potential)
        potential_kTe = potential_SI * e / (k_B * T)

        # Electric field: E = -dφ/dz  (kT/(e·Å))
        electric_field_kTe = -np.gradient(potential_kTe, dz)

        return potential_kTe, electric_field_kTe
    
    def _identify_stern_layer(self, z_centers, ion_densities, surface_position, charge_dict, use_manual_peaks=False):
        """Identify Stern layer from ion density minima"""
        
        # Check if manual peak data exists and user wants to use it
        manual_peaks = None
        if use_manual_peaks and 'ion_peak_analysis' in self.results:
            manual_peaks = self.results['ion_peak_analysis']
            print("  ℹ Using MANUAL peak data for IHP/OHP (use_manual_peaks=True)")
        elif use_manual_peaks and 'ion_peak_analysis' not in self.results:
            print("  Warning: use_manual_peaks=True but no manual peaks found - using automatic detection")
        
        # Find first minimum in total cation density after surface
        cation_density = np.zeros_like(z_centers)
        anion_density = np.zeros_like(z_centers)
        
        for ion_name, density in ion_densities.items():
            charge = self._get_ion_charge(ion_name, charge_dict)
            if charge > 0:
                cation_density += density
            elif charge < 0:
                anion_density += density
        
        # Detect surface direction: ions accumulate INWARD toward box center
        # Top surface (z > 0): ions are BELOW surface (z < surface)
        # Bottom surface (z < 0): ions are ABOVE surface (z > surface)
        is_top_surface = surface_position > 0
        
        # If manual peaks exist, use them for IHP/OHP
        if manual_peaks is not None:
            # Find dominant cation (highest charge * peak density across all peaks)
            dominant_cation = None
            best_peaks = None
            max_total_weight = 0
            
            for ion_name, peak_data in manual_peaks.items():
                charge = self._get_ion_charge(ion_name, charge_dict)
                if charge > 0 and peak_data.get('n_peaks', 0) >= 2:  # Cation with at least 2 peaks
                    peak_positions = peak_data['peak_positions']
                    peak_densities = peak_data['peak_densities']
                    
                    # Calculate total weight (charge × sum of top 2 peak densities)
                    if len(peak_positions) >= 2:
                        total_weight = charge * np.sum(sorted(peak_densities, reverse=True)[:2])
                        if total_weight > max_total_weight:
                            max_total_weight = total_weight
                            dominant_cation = ion_name
                            best_peaks = (peak_positions, peak_densities)
            
            if best_peaks is not None:
                peak_positions, peak_densities = best_peaks
                
                # Sort peaks by DISTANCE FROM SURFACE (closest first = IHP, next = OHP)
                # Do NOT sort by density: for some ions (e.g. K+), the outer-sphere peak
                # has higher density than the inner-sphere peak, which would swap IHP/OHP.
                distances = np.abs(np.array(peak_positions) - surface_position)
                sorted_indices = np.argsort(distances)  # Ascending: closest to surface first
                sorted_positions = np.array(peak_positions)[sorted_indices]
                sorted_densities = np.array(peak_densities)[sorted_indices]
                
                # IHP = closest peak to surface (inner sphere), OHP = next closest (outer sphere)
                ihp_position = sorted_positions[0]
                ihp_density = sorted_densities[0]
                ohp_position = sorted_positions[1]
                ohp_density = sorted_densities[1]
                
                stern_thickness = abs(ihp_position - ohp_position)
                
                print(f"  Stern layer from MANUAL peaks (selected by distance from surface):")
                print(f"    Dominant cation: {dominant_cation}")
                print(f"    Inner Helmholtz Plane (IHP): {ihp_position:.2f} Å (closest to surface, density={ihp_density:.4f})")
                print(f"    Outer Helmholtz Plane (OHP): {ohp_position:.2f} Å (next closest, density={ohp_density:.4f})")
                print(f"    Stern layer thickness: {stern_thickness:.2f} Å")
                
                return {
                    'ihp_position': ihp_position,
                    'ohp_position': ohp_position,
                    'stern_thickness': stern_thickness,
                    'method': 'manual_peaks',
                    'dominant_cation': dominant_cation,
                    'ihp_density': ihp_density,
                    'ohp_density': ohp_density
                }
        
        # Fall back to automatic peak finding if no manual peaks
        if is_top_surface:
            # Top surface: look for ions BELOW (toward center)
            beyond_surface_idx = z_centers < surface_position
        else:
            # Bottom surface: look for ions ABOVE (toward center)
            beyond_surface_idx = z_centers > surface_position
        
        if not np.any(beyond_surface_idx):
            print("  Warning: No data points toward solution from surface")
            return {'ihp_position': None, 'ohp_position': None}
        
        # Limit search to reasonable distance from surface (max 15 Å)
        # This prevents finding features from the opposite surface
        max_search_distance = 15.0  # Å
        
        if is_top_surface:
            # Top surface: look 15 Å below surface
            search_region_idx = (z_centers < surface_position) & (z_centers > surface_position - max_search_distance)
        else:
            # Bottom surface: look 15 Å above surface
            search_region_idx = (z_centers > surface_position) & (z_centers < surface_position + max_search_distance)
        
        if not np.any(search_region_idx):
            print(f"  Warning: No data in search region ({max_search_distance} Å from surface)")
            # Fall back to estimates
            if is_top_surface:
                ihp_position = surface_position - 2.5
                ohp_position = surface_position - 5.0
            else:
                ihp_position = surface_position + 2.5
                ohp_position = surface_position + 5.0
            return {
                'ihp_position': ihp_position,
                'ohp_position': ohp_position,
                'stern_thickness': abs(ohp_position - ihp_position),
                'note': 'Estimated values (insufficient search region)'
            }
        
        # Find first minimum for cations (typically closer to negatively charged surface)
        z_search = z_centers[search_region_idx]
        cation_search = cation_density[search_region_idx]
        
        # Sort data from surface toward bulk for consistent peak detection
        # Top surface: sort descending (high z to low z, surface to center)
        # Bottom surface: sort ascending (low z to high z, surface to center)
        if is_top_surface:
            sort_idx = np.argsort(z_search)[::-1]  # Descending
        else:
            sort_idx = np.argsort(z_search)  # Ascending
        
        z_search = z_search[sort_idx]
        cation_search = cation_search[sort_idx]
        
        # Look for first minimum
        from scipy.signal import argrelextrema
        minima_idx = argrelextrema(cation_search, np.less)[0]
        
        if len(minima_idx) > 0 and minima_idx[0] > 0:
            # Inner Helmholtz Plane (IHP) - first peak position before first minimum
            first_peak_idx = argrelextrema(cation_search[:minima_idx[0]], np.greater)[0]
            if len(first_peak_idx) > 0:
                ihp_idx = first_peak_idx[-1]
                ihp_position = z_search[ihp_idx]
            else:
                # Use surface ± typical ion radius if no peak found
                if is_top_surface:
                    ihp_position = surface_position - 2.5
                else:
                    ihp_position = surface_position + 2.5
            
            # Outer Helmholtz Plane (OHP) - first minimum
            ohp_idx = minima_idx[0]
            ohp_position = z_search[ohp_idx]
            
            stern_thickness = abs(ohp_position - ihp_position)
            
            print(f"  Stern layer identified:")
            print(f"    Inner Helmholtz Plane (IHP): {ihp_position:.2f} Å")
            print(f"    Outer Helmholtz Plane (OHP): {ohp_position:.2f} Å")
            print(f"    Stern layer thickness: {stern_thickness:.2f} Å")
            
            return {
                'ihp_position': ihp_position,
                'ohp_position': ohp_position,
                'stern_thickness': stern_thickness,
                'cation_density_at_ihp': cation_density[np.argmin(np.abs(z_centers - ihp_position))],
                'cation_density_at_ohp': cation_density[np.argmin(np.abs(z_centers - ohp_position))]
            }
        else:
            print("  Warning: Could not identify clear Stern layer minimum")
            # Estimate based on typical values
            # Top surface: subtract (ions below), Bottom surface: add (ions above)
            is_top_surface = surface_position > 0
            if is_top_surface:
                ihp_position = surface_position - 2.5
                ohp_position = surface_position - 5.0
            else:
                ihp_position = surface_position + 2.5
                ohp_position = surface_position + 5.0
            
            return {
                'ihp_position': ihp_position,
                'ohp_position': ohp_position,
                'stern_thickness': abs(ohp_position - ihp_position),
                'note': 'Estimated values (no clear minimum found)'
            }
    
    def _calculate_debye_length(self, z_centers, potential, ion_densities,
                                surface_position, T, epsilon_r, charge_dict,
                                bulk_reference_distance, diffuse_layer_start=5.0,
                                fit_method='default'):
        """Calculate Debye length from theory and (optionally) fit.
        
        Parameters
        ----------
        diffuse_layer_start : float
            Distance from surface where diffuse layer begins (typically OHP position).
            Default is 5.0 Å if Stern layer not identified.
        fit_method : str, default='default'
            How to fit λ_D from the MD potential:
            'default'           – exponential fit over full diffuse layer (original behaviour)
            'theoretical_only'  – skip fitting; return only theoretical λ_D (recommended for
                                  I ≥ 0.34 M where charge inversion makes fits meaningless)
            'fit_far'           – exponential fit restricted to d > 12 Å (beyond inversion)
            'gouy_chapman'      – non-linear Gouy-Chapman fit (good for ψ₀ > 25 mV)
            'charge_decay'      – log-linear fit of |ρ(z)| decay (least sensitive to ψ ref)
        """
        
        # Physical constants
        k_B = 1.381e-23  # J/K
        e = 1.602e-19    # C
        epsilon_0 = 8.854e-12  # F/m
        N_A = 6.022e23
        
        # 1. Theoretical Debye length from bulk concentrations
        # Find bulk region (far from surface, but within box)
        z_min = np.min(z_centers)
        z_max = np.max(z_centers)
        
        # Determine bulk region based on system geometry
        # For centered systems, bulk is near z=0 (center)
        # For asymmetric systems, bulk is far from surface
        if abs(surface_position) > 10.0:  # Likely a centered system with surface away from z=0
            # Bulk is toward the center, away from surface
            if surface_position > 0:  # Top surface
                # Bulk is below surface, toward z=0
                bulk_mask = (z_centers < (surface_position - bulk_reference_distance)) & \
                           (z_centers > z_min + 2.0)
            else:  # Bottom surface
                # Bulk is above surface, toward z=0
                bulk_mask = (z_centers > (surface_position + bulk_reference_distance)) & \
                           (z_centers < z_max - 2.0)
        else:
            # Asymmetric system or surface near origin
            # Bulk is far from surface in positive direction
            bulk_mask = (z_centers > (surface_position + bulk_reference_distance)) & \
                       (z_centers < z_max - 2.0)
        
        if not np.any(bulk_mask):
            print(f"  Warning: No bulk region found with bulk_reference_distance={bulk_reference_distance:.1f} Å")
            print(f"     Surface at {surface_position:.1f} Å, box range: [{z_min:.1f}, {z_max:.1f}] Å")
            # Fallback: use region far from surface (either direction)
            if surface_position > 0:
                bulk_mask = z_centers < (surface_position - 5.0)
            else:
                bulk_mask = z_centers > (surface_position + 5.0)
            
        if not np.any(bulk_mask):
            print("  Warning: Still no bulk region, using all regions away from immediate surface")
            bulk_mask = np.abs(z_centers - surface_position) > 5.0
        
        # Calculate ionic strength: I = 0.5 * Σ c_i z_i²
        ionic_strength_SI = 0.0
        bulk_concentrations = {}
        
        for ion_name, density in ion_densities.items():
            charge = self._get_ion_charge(ion_name, charge_dict)
            if charge != 0:
                # Bulk concentration in ions/Å³
                c_bulk = np.mean(density[bulk_mask])
                
                # Convert to mol/L (M)
                # ions/Å³ → ions/m³ → mol/m³ → mol/L
                c_bulk_M = c_bulk * (1e10)**3 / N_A / 1000
                
                # Convert to ions/m³ for SI calculation
                c_bulk_SI = c_bulk * (1e10)**3
                
                ionic_strength_SI += 0.5 * c_bulk_SI * charge**2
                
                bulk_concentrations[ion_name] = {
                    'density': c_bulk,
                    'concentration_M': c_bulk_M,
                    'charge': charge
                }
        
        # Ionic strength in mol/L — used for charge-inversion regime check
        # I_SI is in ions/m³ (half-sum c_i z_i²); 1 mol/L = N_A * 1000 ions/m³
        ionic_strength_M = ionic_strength_SI / (N_A * 1000)

        # Debye length: λ_D = sqrt(ε₀ ε_r k_B T / (e² Σ c_i z_i²))
        if ionic_strength_SI > 0:
            lambda_D_theory = np.sqrt(epsilon_0 * epsilon_r * k_B * T / (e**2 * 2 * ionic_strength_SI))
            lambda_D_theory_angstrom = lambda_D_theory * 1e10
        else:
            lambda_D_theory_angstrom = np.inf
        
        print(f"  Theoretical Debye length:")
        print(f"    λ_D = {lambda_D_theory_angstrom:.2f} Å")
        print(f"    Ionic strength: {ionic_strength_M:.4f} M")
        if ionic_strength_M >= 0.34:
            print(f"    Warning: I ≥ 0.34 M — charge inversion regime (Bourg & Sposito 2011 §3.4)")
            print(f"       Exponential λ_D fit will not be physically meaningful.")
            print(f"       See SCIENTIFIC HIGHLIGHTS at end of output for details.")
        print(f"  Bulk ion concentrations:")
        for ion_name, data in bulk_concentrations.items():
            # Only print ions with measurable concentration (> 0.0001 M)
            if data['concentration_M'] > 0.0001:
                print(f"    {ion_name}: {data['concentration_M']:.4f} M (z={data['charge']:+.0f})")

        # ---- alternative fit methods (Solutions A / B / C / D) ----
        _base = {
            'lambda_D_theoretical': lambda_D_theory_angstrom,
            'ionic_strength': 2 * ionic_strength_SI,
            'ionic_strength_M': ionic_strength_M,
            'bulk_concentrations': bulk_concentrations,
        }

        if fit_method == 'theoretical_only':
            print(f"  fit_method='theoretical_only': skipping exponential fit.")
            return {**_base, 'lambda_D_fitted': None, 'fit_successful': False,
                    'note': 'Theoretical only (Bourg & Sposito 2011 §3.4)'}

        if fit_method == 'fit_far':
            res = self._debye_fit_far(z_centers, potential, surface_position,
                                      lambda_D_theory_angstrom)
            if res:
                return {**_base, 'lambda_D_fitted': res[0], 'r_squared': res[1],
                        'fit_successful': True, 'fit_method': 'fit_far'}
            return {**_base, 'lambda_D_fitted': None, 'fit_successful': False}

        if fit_method == 'gouy_chapman':
            res = self._debye_gouy_chapman(z_centers, potential, surface_position,
                                           lambda_D_theory_angstrom, T)
            if res:
                return {**_base, 'lambda_D_fitted': res[0], 'r_squared': res[1],
                        'psi0_fitted_mV': res[2], 'fit_successful': True,
                        'fit_method': 'gouy_chapman'}
            return {**_base, 'lambda_D_fitted': None, 'fit_successful': False}

        if fit_method == 'charge_decay':
            charge_density = results['charge_density'] if hasattr(self, '_last_charge_density') else None
            # fall back gracefully if charge density not passed
            try:
                _cd = self._last_charge_density
            except AttributeError:
                print("  Warning: charge_decay: charge density not available, falling back to default fit")
                fit_method = 'default'
            else:
                res = self._debye_charge_decay(z_centers, _cd, surface_position,
                                               lambda_D_theory_angstrom)
                if res:
                    return {**_base, 'lambda_D_fitted': res[0], 'r_squared': res[1],
                            'fit_successful': True, 'fit_method': 'charge_decay'}
                return {**_base, 'lambda_D_fitted': None, 'fit_successful': False}

        # ---- default: full-diffuse-layer exponential fit ----
        # 2. Fitted Debye length from potential decay
        # Fit over the full available diffuse layer — from the OHP out to
        # 2 Å before the midplane (z=0).  The old 7 Å window covered only
        # ~1.5 × λ_D, which is too short for a reliable exponential fit.
        # The diffuse layer in this box is ~19 Å wide (OHP at ~7 Å from surface,
        # midplane at ~26 Å from surface), so extending to the midplane gives
        # ~4 × λ_D — enough to characterize the decay accurately.
        is_top_surface = surface_position > 0

        _midplane_buffer = 2.0   # Å — avoid the midplane node (φ pinned to 0)

        if is_top_surface:
            # Top surface: diffuse layer runs from (surface − OHP) toward z=0
            z_diff_near = surface_position - diffuse_layer_start   # OHP z-coord
            z_diff_far  = _midplane_buffer                          # near midplane
            fit_mask = (z_centers < z_diff_near) & (z_centers > z_diff_far)
        else:
            # Bottom surface: diffuse layer runs from (surface + OHP) toward z=0
            z_diff_near = surface_position + diffuse_layer_start   # OHP z-coord
            z_diff_far  = -_midplane_buffer                         # near midplane
            fit_mask = (z_centers > z_diff_near) & (z_centers < z_diff_far)
        
        if np.sum(fit_mask) > 5:
            # Use absolute distance from surface for fitting
            z_fit = np.abs(z_centers[fit_mask] - surface_position)
            psi_fit = np.abs(potential[fit_mask])
            
            # Check if there's meaningful potential variation
            psi_range = np.max(psi_fit) - np.min(psi_fit)
            
            if psi_range < 0.01:  # Very flat potential, skip fitting
                print(f"  Warning: Potential too flat in diffuse layer (range: {psi_range:.4f} kT/e)")
                print(f"      Cannot reliably fit Debye length")
                lambda_D_fitted = None
                fit_successful = False
            else:
                # Fit exponential decay: ψ(z) = ψ_0 * exp(-z/λ_D)
                try:
                    from scipy.optimize import curve_fit
                    
                    def exp_decay(z, psi0, lambda_d):
                        return psi0 * np.exp(-z / lambda_d)
                    
                    # Initial guess
                    p0 = [np.max(psi_fit), lambda_D_theory_angstrom if lambda_D_theory_angstrom < np.inf else 10.0]
                    
                    # Set bounds to prevent unreasonable values
                    # Debye length should be between 0.5 Å and 100 Å for typical systems
                    bounds = ([0, 0.5], [np.inf, 100.0])
                    
                    popt, pcov = curve_fit(exp_decay, z_fit, psi_fit, p0=p0, bounds=bounds, maxfev=10000)
                    lambda_D_fitted = popt[1]
                    
                    # Check if fit is reasonable
                    if lambda_D_fitted > 50.0:
                        print(f"  Warning: Fitted Debye length unusually large ({lambda_D_fitted:.2f} Å)")
                        print(f"      Potential may be too flat for reliable fitting")
                    
                    print(f"  Fitted Debye length from potential decay:")
                    print(f"    λ_D,fit = {lambda_D_fitted:.2f} Å")
                    print(f"    Ratio (theory/fitted): {lambda_D_theory_angstrom/lambda_D_fitted:.2f}")
                    fit_successful = True
                    
                    return {
                        'lambda_D_theoretical': lambda_D_theory_angstrom,
                        'lambda_D_fitted': lambda_D_fitted,
                        'ionic_strength': 2 * ionic_strength_SI,
                        'ionic_strength_M': ionic_strength_M,
                        'bulk_concentrations': bulk_concentrations,
                        'fit_successful': fit_successful
                    }
                except Exception as e:
                    print(f"  Warning: Exponential fit failed: {e}")
                    lambda_D_fitted = None
                    fit_successful = False
                    
            return {
                'lambda_D_theoretical': lambda_D_theory_angstrom,
                'lambda_D_fitted': lambda_D_fitted,
                'ionic_strength': 2 * ionic_strength_SI,
                'ionic_strength_M': ionic_strength_M,
                'bulk_concentrations': bulk_concentrations,
                'fit_successful': fit_successful
            }
        else:
            print("  Warning: Insufficient data for Debye length fitting")
            return {
                'lambda_D_theoretical': lambda_D_theory_angstrom,
                'lambda_D_fitted': None,
                'ionic_strength_M': ionic_strength_M if 'ionic_strength_M' in dir() else None,
                'bulk_concentrations': bulk_concentrations,
                'fit_successful': False
            }

    # -- alternative fitting helpers (Solutions B / C / D from Bourg guide) --

    def _debye_fit_far(self, z_centers, potential, surface_position,
                       lambda_D_theory_angstrom):
        """Fit λ_D using only the region d > 12 Å from surface.

        Solution B (Bourg & Sposito 2011 guide): charge inversion from Fig. 8
        typically resolves within ~12 Å; fitting beyond that gives a cleaner
        exponential.  Still unreliable at I ≥ 0.34 M but better than fitting
        from the OHP.
        """
        from scipy.optimize import curve_fit

        FIT_START = 12.0   # Å — beyond typical charge-inversion distance
        FIT_END   = 25.0   # Å — before the opposite-surface contribution

        is_top = surface_position > 0
        d_all  = surface_position - z_centers if is_top else z_centers - surface_position
        mask   = (d_all >= FIT_START) & (d_all <= FIT_END)

        if np.sum(mask) < 10:
            print(f"  Warning: fit_far: only {np.sum(mask)} points in [{FIT_START},{FIT_END}] Å — skipping")
            return None

        d_fit   = d_all[mask]
        psi_fit = np.abs(potential[mask])

        if not np.all(np.diff(psi_fit) <= 0):
            print(f"  Warning: fit_far: |ψ| not monotonic beyond {FIT_START} Å — charge inversion persists")

        def _exp(d, psi0, lam): return psi0 * np.exp(-d / lam)
        try:
            p0     = [psi_fit[0], lambda_D_theory_angstrom if np.isfinite(lambda_D_theory_angstrom) else 10.0]
            popt, _= curve_fit(_exp, d_fit, psi_fit, p0=p0, bounds=([0, 1.0], [np.inf, 50.0]), maxfev=10000)
            lam_fit = popt[1]
            psi_pred = _exp(d_fit, *popt)
            ss_res = np.sum((psi_fit - psi_pred)**2)
            ss_tot = np.sum((psi_fit - np.mean(psi_fit))**2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            print(f"  fit_far  λ_D = {lam_fit:.2f} Å  (R²={r2:.3f}, region {FIT_START}–{FIT_END} Å)")
            if r2 < 0.9:
                print(f"  Warning: fit_far: R²={r2:.3f} < 0.9 — potential may still be non-exponential")
            return lam_fit, r2
        except Exception as exc:
            print(f"  Warning: fit_far failed: {exc}")
            return None

    def _debye_gouy_chapman(self, z_centers, potential, surface_position,
                             lambda_D_theory_angstrom, T=300.0):
        """Fit λ_D using the non-linear Gouy-Chapman equation.

        Solution C: for ψ₀ > 25 mV the linearised Poisson-Boltzmann breaks
        down and the full GC form should be used.  For symmetric 1:1
        electrolytes:

            ψ(d) = (4kT/e) · atanh[ γ · exp(−κd) ]
            γ    = tanh(eψ₀ / 4kT)
            κ    = 1/λ_D
        """
        from scipy.optimize import curve_fit

        kT_e  = 8.617e-5 * T   # kT in eV  (= kT/e in Volts)

        def _gc(d, psi0_kTe, kappa):
            """d in Å, psi0 in kT/e units, kappa in 1/Å; returns kT/e."""
            gamma = np.tanh(psi0_kTe / 4.0)
            # clip exp to avoid overflow before tanh rescues it
            arg   = np.clip(-kappa * d, -50.0, 50.0)
            return 4.0 * np.arctanh(np.clip(gamma * np.exp(arg), -0.9999, 0.9999))

        is_top = surface_position > 0
        d_all  = surface_position - z_centers if is_top else z_centers - surface_position
        mask   = (d_all > 5.0) & (d_all < 25.0)

        if np.sum(mask) < 10:
            print(f"  Warning: gouy_chapman: insufficient points in fit window — skipping")
            return None

        d_fit   = d_all[mask]
        psi_fit = potential[mask]   # already in kT/e from Poisson solver

        kappa0 = 1.0 / lambda_D_theory_angstrom if np.isfinite(lambda_D_theory_angstrom) else 0.1
        p0 = [np.max(np.abs(psi_fit)), kappa0]
        try:
            popt, _ = curve_fit(_gc, d_fit, psi_fit, p0=p0,
                                bounds=([0, 0.01], [20.0, 2.0]), maxfev=10000)
            psi0_fit, kappa_fit = popt
            lam_fit = 1.0 / kappa_fit
            psi_pred = _gc(d_fit, *popt)
            ss_res = np.sum((psi_fit - psi_pred)**2)
            ss_tot = np.sum((psi_fit - np.mean(psi_fit))**2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            psi0_mV = psi0_fit * kT_e * 1000          # convert kT/e → mV
            print(f"  gouy_chapman  λ_D = {lam_fit:.2f} Å  ψ₀ = {psi0_mV:.1f} mV  (R²={r2:.3f})")
            if psi0_mV < 25:
                print(f"  ℹ gouy_chapman: ψ₀ < 25 mV — linear PB may be adequate")
            return lam_fit, r2, psi0_mV
        except Exception as exc:
            print(f"  Warning: gouy_chapman fit failed: {exc}")
            return None

    def _debye_charge_decay(self, z_centers, charge_density, surface_position,
                             lambda_D_theory_angstrom):
        """Fit λ_D from log-linear decay of |ρ(z)|.

        Solution D: charge density decays to zero independently of the
        potential reference, making it less sensitive to the Dirichlet
        midplane condition.  Fits are restricted to d ∈ [12, 25] Å to
        avoid the charge-inversion region.
        """
        from scipy import stats as _stats

        FIT_START = 12.0
        FIT_END   = 25.0

        is_top = surface_position > 0
        d_all  = surface_position - z_centers if is_top else z_centers - surface_position
        mask   = (d_all >= FIT_START) & (d_all <= FIT_END)

        if np.sum(mask) < 10:
            print(f"  Warning: charge_decay: only {np.sum(mask)} points in [{FIT_START},{FIT_END}] Å — skipping")
            return None

        d_fit  = d_all[mask]
        rho    = np.abs(charge_density[mask])
        rho    = np.where(rho < 1e-10, 1e-10, rho)   # guard log(0)
        slope, intercept, r, *_ = _stats.linregress(d_fit, np.log(rho))

        if slope >= 0:
            print(f"  Warning: charge_decay: slope={slope:.4f} ≥ 0 (charge density not decaying)")
            return None

        lam_fit = -1.0 / slope
        r2 = r**2
        print(f"  charge_decay  λ_D = {lam_fit:.2f} Å  (R²={r2:.3f}, region {FIT_START}–{FIT_END} Å)")
        if r2 < 0.9:
            print(f"  Warning: charge_decay: R²={r2:.3f} < 0.9 — decay may not be exponential")
        if lam_fit > 2 * lambda_D_theory_angstrom or lam_fit < 0.5 * lambda_D_theory_angstrom:
            print(f"  Warning: charge_decay: λ_D = {lam_fit:.2f} Å deviates > 2× from theory — charge inversion likely")
        return lam_fit, r2

    def _classify_adsorption_modes(self, ion_densities, z_centers, surface_position,
                                   stern_layer, n_frames, box_x, box_y, z_bin_width):
        """Classify ions into inner-sphere, outer-sphere, and diffuse layer"""
        
        ihp = stern_layer.get('ihp_position', surface_position + 2.5)
        ohp = stern_layer.get('ohp_position', surface_position + 5.0)
        
        # Get box limits
        z_max = np.max(z_centers)
        z_min = np.min(z_centers)
        
        print(f"  Surface position: {surface_position:.2f} Å")
        print(f"  Z-data range: {z_min:.2f} to {z_max:.2f} Å")
        print(f"  IHP: {ihp:.2f} Å, OHP: {ohp:.2f} Å")
        
        # Detect surface direction from IHP position relative to surface
        # Top surface: IHP < surface (ions below), Bottom surface: IHP > surface (ions above)
        is_top_surface = ihp < surface_position
        
        # Clip IHP/OHP to box boundaries based on surface direction
        if is_top_surface:
            # Top surface: clip upper bounds
            ihp_clipped = min(ihp, z_max - 0.1)
            ohp_clipped = min(ohp, z_max - 0.1)
        else:
            # Bottom surface: clip lower bounds
            ihp_clipped = max(ihp, z_min + 0.1)
            ohp_clipped = max(ohp, z_min + 0.1)
        
        if ihp != ihp_clipped or ohp != ohp_clipped:
            print(f"  Warning: Stern layer positions exceed box boundary!")
            if ihp != ihp_clipped:
                print(f"     IHP clipped: {ihp:.2f} → {ihp_clipped:.2f} Å")
            if ohp != ohp_clipped:
                print(f"     OHP clipped: {ohp:.2f} → {ohp_clipped:.2f} Å")
        
        # Limit diffuse layer to box boundaries
        # Top surface: ions below surface, diffuse extends downward from OHP
        # Bottom surface: ions above surface, diffuse extends upward from OHP
        if is_top_surface:
            # Diffuse layer extends from OHP toward bulk (lower z)
            # Limit to avoid opposite surface (at least 15 Å from OHP or box edge)
            diffuse_layer_end = max(ohp_clipped - 15.0, z_min + 0.5)
        else:
            # Diffuse layer extends from OHP toward bulk (higher z)
            diffuse_layer_end = min(ohp_clipped + 15.0, z_max - 0.5)
        
        results = {}
        
        for ion_name, density in ion_densities.items():
            # Define regions based on surface direction
            if is_top_surface:
                # Top surface: ions BELOW surface (lower z), regions extend DOWNWARD
                # Surface (highest z) → IHP → OHP → diffuse (lowest z)
                inner_sphere_mask = (z_centers <= surface_position) & (z_centers > ihp_clipped)
                
                if ohp_clipped < ihp_clipped - 0.1:
                    outer_sphere_mask = (z_centers <= ihp_clipped) & (z_centers > ohp_clipped)
                else:
                    outer_sphere_mask = np.zeros_like(z_centers, dtype=bool)
                
                if diffuse_layer_end < ohp_clipped - 0.1:
                    diffuse_layer_mask = (z_centers <= ohp_clipped) & (z_centers > diffuse_layer_end)
                else:
                    diffuse_layer_mask = np.zeros_like(z_centers, dtype=bool)
            else:
                # Bottom surface: ions ABOVE surface (higher z), regions extend UPWARD
                # Surface (lowest z) → IHP → OHP → diffuse (highest z)
                inner_sphere_mask = (z_centers >= surface_position) & (z_centers < ihp_clipped)
                
                if ohp_clipped > ihp_clipped + 0.1:
                    outer_sphere_mask = (z_centers >= ihp_clipped) & (z_centers < ohp_clipped)
                else:
                    outer_sphere_mask = np.zeros_like(z_centers, dtype=bool)
                
                if diffuse_layer_end > ohp_clipped + 0.1:
                    diffuse_layer_mask = (z_centers >= ohp_clipped) & (z_centers < diffuse_layer_end)
                else:
                    diffuse_layer_mask = np.zeros_like(z_centers, dtype=bool)
            
            # Integrate to get average number of ions in each region
            bin_volume = box_x * box_y * z_bin_width
            
            n_inner_sphere = np.sum(density[inner_sphere_mask]) * bin_volume
            n_outer_sphere = np.sum(density[outer_sphere_mask]) * bin_volume
            n_diffuse_layer = np.sum(density[diffuse_layer_mask]) * bin_volume
            
            total = n_inner_sphere + n_outer_sphere + n_diffuse_layer
            
            # Skip ions with negligible or zero counts
            if total < 0.01:  # Less than 0.01 ions means essentially none
                print(f"  {ion_name}: total = {total:.4f} ions (skipped, < 0.01)")
                continue
            
            if total > 0:
                frac_inner = n_inner_sphere / total
                frac_outer = n_outer_sphere / total
                frac_diffuse = n_diffuse_layer / total
            else:
                frac_inner = frac_outer = frac_diffuse = 0.0
            
            results[ion_name] = {
                'inner_sphere_count': n_inner_sphere,
                'outer_sphere_count': n_outer_sphere,
                'diffuse_layer_count': n_diffuse_layer,
                'total_count': total,
                'fraction_inner_sphere': frac_inner,
                'fraction_outer_sphere': frac_outer,
                'fraction_diffuse_layer': frac_diffuse
            }
            
            print(f"  {ion_name}:")
            if is_top_surface:
                print(f"    Inner-sphere ({ihp_clipped:.1f} < z < {surface_position:.1f} Å): {n_inner_sphere:.2f} ions ({frac_inner*100:.1f}%)")
                print(f"    Outer-sphere ({ohp_clipped:.1f} < z < {ihp_clipped:.1f} Å): {n_outer_sphere:.2f} ions ({frac_outer*100:.1f}%)")
                print(f"    Diffuse layer ({diffuse_layer_end:.1f} < z < {ohp_clipped:.1f} Å): {n_diffuse_layer:.2f} ions ({frac_diffuse*100:.1f}%)")
            else:
                print(f"    Inner-sphere ({surface_position:.1f} < z < {ihp_clipped:.1f} Å): {n_inner_sphere:.2f} ions ({frac_inner*100:.1f}%)")
                print(f"    Outer-sphere ({ihp_clipped:.1f} < z < {ohp_clipped:.1f} Å): {n_outer_sphere:.2f} ions ({frac_outer*100:.1f}%)")
                print(f"    Diffuse layer ({ohp_clipped:.1f} < z < {diffuse_layer_end:.1f} Å): {n_diffuse_layer:.2f} ions ({frac_diffuse*100:.1f}%)")
        
        return results
    
    def _calculate_capacitance_profile(self, z_centers, charge_density, potential,
                                       dz, surface_position, epsilon_r):
        """Calculate differential capacitance C(z) = dσ/dψ"""
        
        # Integrate charge to get surface charge as function of position
        surface_idx = np.argmin(np.abs(z_centers - surface_position))
        
        # Calculate cumulative charge from surface
        sigma_cumulative = np.zeros_like(charge_density)
        for i in range(surface_idx, len(z_centers)):
            sigma_cumulative[i] = _trapezoid(charge_density[surface_idx:i+1], dx=dz)
        
        # Differential capacitance: C = dσ/dψ
        # Use numerical differentiation
        dpsi = np.gradient(potential, dz)
        dsigma = np.gradient(sigma_cumulative, dz)
        
        # Avoid division by zero
        capacitance = np.zeros_like(z_centers)
        mask = np.abs(dpsi) > 1e-10
        capacitance[mask] = dsigma[mask] / dpsi[mask]
        
        # Convert to SI units (F/m²)
        # Current: e/Å per (kT/e) = e² Å/kT
        # Need: F/m²
        k_B = 1.381e-23  # J/K
        e = 1.602e-19    # C
        T = 300.0  # K (from metadata if needed)
        
        # e²/(kT·Å) → C²/(J·m) = F/m
        # Then divide by Å to get F/m²
        capacitance_SI = capacitance * (e**2) / (k_B * T * 1e-10**2)
        
        # Calculate integral capacitance at specific distance (e.g., 10 Å from surface)
        distance_10A_idx = np.argmin(np.abs(z_centers - (surface_position + 10.0)))
        
        if distance_10A_idx > surface_idx:
            sigma_at_10A = sigma_cumulative[distance_10A_idx]
            psi_at_10A = potential[distance_10A_idx]
            
            if abs(psi_at_10A) > 1e-6:
                C_integral_10A = sigma_at_10A / psi_at_10A
                C_integral_10A_SI = C_integral_10A * (e**2) / (k_B * T * 1e-10**2)
            else:
                C_integral_10A_SI = 0.0
        else:
            C_integral_10A_SI = 0.0
        
        print(f"  Capacitance calculated:")
        print(f"    Peak differential capacitance: {np.max(np.abs(capacitance_SI)):.3e} F/m²")
        print(f"    Integral capacitance at 10 Å: {C_integral_10A_SI:.3e} F/m²")
        
        return {
            'capacitance_profile': capacitance_SI,
            'integral_capacitance_10A': C_integral_10A_SI,
            'surface_charge_cumulative': sigma_cumulative
        }
    
    def _compare_gouy_chapman_theory(self, z_centers, potential_MD, ion_densities,
                                     surface_position, sigma_surface, T, epsilon_r,
                                     charge_dict, bulk_distance):
        """Compare MD results with Gouy-Chapman theory"""
        
        # Get bulk concentrations
        bulk_mask = z_centers > (surface_position + bulk_distance)
        
        if not np.any(bulk_mask):
            bulk_mask = z_centers > (surface_position + 20.0)
        
        k_B = 1.381e-23  # J/K
        e = 1.602e-19    # C
        
        # Gouy-Chapman predictions for ion concentrations
        gc_ion_densities = {}
        
        print(f"  Gouy-Chapman theory comparison:")
        
        for ion_name, density_MD in ion_densities.items():
            charge = self._get_ion_charge(ion_name, charge_dict)
            
            if charge == 0:
                continue
            
            # Bulk concentration
            c_bulk = np.mean(density_MD[bulk_mask])
            
            # Gouy-Chapman: c(z) = c_bulk * exp(-charge * ψ(z))
            # ψ in kT/e. Clip the argument to [-50, 50] to prevent float64
            # overflow (exp > 5e21) and underflow: at |arg|=50 the factor is
            # already 5e21 / 2e-22, far outside any physical density range.
            _gc_arg = np.clip(-charge * potential_MD, -50.0, 50.0)
            c_GC = c_bulk * np.exp(_gc_arg)
            
            gc_ion_densities[ion_name] = c_GC
            
            # Calculate deviation
            deviation_mask = z_centers > surface_position
            if np.any(deviation_mask):
                rmsd = np.sqrt(np.mean((density_MD[deviation_mask] - c_GC[deviation_mask])**2))
                max_deviation = np.max(np.abs(density_MD[deviation_mask] - c_GC[deviation_mask]))
                
                # Only print if there's measurable density (skip if rmsd is nan or negligible)
                if not np.isnan(rmsd) and np.max(density_MD[deviation_mask]) > 1e-6:
                    print(f"    {ion_name}:")
                    print(f"      RMSD (MD vs GC): {rmsd:.6f} ions/Å³")
                    print(f"      Max deviation: {max_deviation:.6f} ions/Å³")
        
        return {
            'gouy_chapman_ion_densities': gc_ion_densities,
            'md_ion_densities': ion_densities
        }
    
    def create_comprehensive_summary(self):
        """
        Create a comprehensive summary of all analysis results.
        
        Returns:
        --------
        dict : Summary of all analysis results
        """
        summary = {
            'system_composition': {
                'n_clay_atoms': len(self.clay),
                'n_ions': {name: len(atoms) for name, atoms in self.ions.items()},
                'n_organics': {name: len(atoms) for name, atoms in self.organics.items()},
                'n_water_molecules': len(self.water) // 3,  # Assuming 3 atoms per water
                'n_frames': len(self.u.trajectory)
            },
            'analysis_completed': list(self.results.keys()),
            'key_findings': {}
        }
        
        # Extract key findings from each analysis
        if 'competitive_adsorption' in self.results:
            ca_data = self.results['competitive_adsorption']
            ion_contacts = self._surface_contacts(ca_data, 'ions')
            organic_contacts = self._surface_contacts(ca_data, 'organics')
            summary['key_findings']['most_adsorbed_ion'] = max(
                ion_contacts.items(),
                key=lambda x: x[1]['mean']
            )[0] if ion_contacts else None
            
            summary['key_findings']['most_adsorbed_organic'] = max(
                organic_contacts.items(),
                key=lambda x: x[1]['mean']
            )[0] if organic_contacts else None
        
        if 'three_component_bridges' in self.results:
            bridge_data = self.results['three_component_bridges']
            summary['key_findings']['dominant_bridge_type'] = max(
                bridge_data.items(),
                key=lambda x: x[1]['mean']
            )[0]
        
        if 'selectivity_coefficients' in self.results:
            sc_data = self.results['selectivity_coefficients']
            summary['key_findings']['highest_selectivity'] = max(
                sc_data.items(),
                key=lambda x: x[1]
            ) if sc_data else None
        
        return summary
    
    def run_full_analysis(self, save_results=True, output_file=None, target_sel=None,
                          distance_cutoff=None):
        """
        Run all analysis methods in sequence.
        
        Parameters:
        -----------
        save_results : bool
            Whether to save results to file
        output_file : str, optional
            Output file path for results
        target_sel, distance_cutoff : optional
            Passed to analyze_competitive_adsorption(). When either is None, the competitive
            adsorption and the selectivity coefficients are skipped.
        
        Returns:
        --------
        dict : Complete analysis results
        """
        print("="*60)
        print("Running comprehensive clay-organic-ion-water analysis")
        print("="*60)
        
        # Run all analyses
        self.calculate_multi_component_rdfs()
        run_adsorption = target_sel is not None and distance_cutoff is not None
        if run_adsorption:
            self.analyze_competitive_adsorption(target_sel, distance_cutoff=distance_cutoff)
        else:
            print("Skipping competitive adsorption and selectivity: pass target_sel and distance_cutoff")
        self.analyze_organic_conformations()
        self.analyze_three_component_bridges()
        self.analyze_hydration_shell_competition()
        self.analyze_stratified_adsorption()
        self.analyze_exchange_kinetics()
        if run_adsorption:
            self.calculate_selectivity_coefficients()
        
        # Create summary
        summary = self.create_comprehensive_summary()
        
        print("\n" + "="*60)
        print("Analysis completed successfully!")
        print(f"Analyzed {summary['system_composition']['n_frames']} frames")
        print(f"Completed analyses: {', '.join(summary['analysis_completed'])}")
        print("="*60)
        
        if save_results:
            if output_file is None:
                output_file = 'clay_organic_ion_water_analysis_results.npz'
            
            # Save results
            np.savez_compressed(output_file, 
                              results=self.results,
                              rdf_results=self.rdf_results,
                              summary=summary)
            print(f"Results saved to: {output_file}")
        
        return {
            'results': self.results,
            'rdf_results': self.rdf_results,
            'summary': summary
        }
    
    def _detect_si_hexagonal_rings(self, si_positions, si_si_threshold=4.5, 
                                   min_ring_size=6, max_ring_size=6):
        """
        Detect Si hexagonal rings (cavities) in clay structure using graph-based approach.
        
        Parameters
        ----------
        si_positions : np.ndarray, shape (N, 3)
            XYZ coordinates of Si atoms
        si_si_threshold : float, default=4.5
            Maximum Si-Si distance (Å) to consider atoms as neighbors
        min_ring_size : int, default=6
            Minimum ring size to detect
        max_ring_size : int, default=6
            Maximum ring size to detect
        
        Returns
        -------
        dict
            - 'ring_centers': np.ndarray, shape (M, 3) - XYZ coordinates of ring centers
            - 'ring_indices': list of lists - Si atom indices forming each ring
            - 'ring_radii': np.ndarray, shape (M,) - Average radius of each ring
        """
        # Build neighbor graph based on distance
        n_si = len(si_positions)
        distances = cdist(si_positions, si_positions)
        
        # Create graph with Si atoms as nodes
        G = nx.Graph()
        for i in range(n_si):
            G.add_node(i, pos=si_positions[i])
        
        # Add edges for Si atoms within threshold distance
        for i in range(n_si):
            for j in range(i+1, n_si):
                if distances[i, j] < si_si_threshold:
                    G.add_edge(i, j)
        
        # Find all simple cycles (rings) of specified size
        all_rings = []
        try:
            # Find cycles between min and max size
            for cycle in nx.simple_cycles(G.to_directed(), length_bound=max_ring_size):
                if min_ring_size <= len(cycle) <= max_ring_size:
                    # Store canonical form (smallest index first, clockwise)
                    cycle_sorted = tuple(sorted(cycle))
                    if cycle_sorted not in [tuple(sorted(r)) for r in all_rings]:
                        all_rings.append(list(cycle))
        except:
            # Fallback: find cycles using cycle_basis (may miss some rings)
            cycles = nx.cycle_basis(G)
            for cycle in cycles:
                if min_ring_size <= len(cycle) <= max_ring_size:
                    all_rings.append(cycle)
        
        if len(all_rings) == 0:
            print("WARNING: No Si hexagonal rings detected. Check si_si_threshold parameter.")
            return {
                'ring_centers': np.array([]),
                'ring_indices': [],
                'ring_radii': np.array([])
            }
        
        # Calculate ring centers and radii
        ring_centers = []
        ring_radii = []
        
        for ring_indices in all_rings:
            # Get positions of Si atoms in this ring
            ring_positions = si_positions[ring_indices]
            
            # Calculate center as mean position
            center = np.mean(ring_positions, axis=0)
            ring_centers.append(center)
            
            # Calculate average radius (distance from center to ring atoms)
            radii = np.linalg.norm(ring_positions - center, axis=1)
            avg_radius = np.mean(radii)
            ring_radii.append(avg_radius)
        
        return {
            'ring_centers': np.array(ring_centers),
            'ring_indices': all_rings,
            'ring_radii': np.array(ring_radii)
        }
    
    def _print_cavity_report(self, cavity_data, z_slice_centers, 
                            si_si_threshold, cavity_radius, cavity_height,
                            center_box, z_offset):
        """Print detailed cavity analysis report"""
        print("\n" + "="*80)
        print("CAVITY ANALYSIS RESULTS")
        print("="*80)
        
        print(f"\nAnalysis Parameters:")
        print(f"  Si-Si threshold: {si_si_threshold} Å")
        print(f"  Cavity radius (for ion counting): {cavity_radius} Å")
        print(f"  Cavity height: {cavity_height} Å")
        print(f"  Center box: {center_box}")
        if center_box:
            print(f"  Z-offset: {z_offset:.2f} Å")
        
        print(f"\n{'='*80}")
        print("DETECTED CAVITIES BY Z-SLICE")
        print(f"{'='*80}")
        
        for z_center in z_slice_centers:
            if z_center not in cavity_data:
                print(f"\nZ = {z_center:.2f} Å: No Si atoms found in this slice")
                continue
            
            cavity_info = cavity_data[z_center]
            ring_centers = cavity_info['ring_centers']
            ring_radii = cavity_info['ring_radii']
            ring_indices = cavity_info['ring_indices']
            
            n_cavities = len(ring_centers)
            
            print(f"\n{'─'*80}")
            print(f"Z-slice: {z_center:.2f} Å")
            print(f"Number of cavities: {n_cavities}")
            print(f"{'─'*80}")
            
            if n_cavities == 0:
                print("  No hexagonal cavities detected")
                continue
            
            # Print statistics
            print(f"\nCavity radius statistics:")
            print(f"  Mean: {np.mean(ring_radii):.3f} Å")
            print(f"  Std:  {np.std(ring_radii):.3f} Å")
            print(f"  Min:  {np.min(ring_radii):.3f} Å")
            print(f"  Max:  {np.max(ring_radii):.3f} Å")
            
            # Print individual cavities
            print(f"\nIndividual cavity details:")
            print(f"  {'Cavity':<8} {'Center (x, y, z)':<30} {'Radius':<10} {'Si atoms'}")
            print(f"  {'-'*70}")
            
            for i, (center, radius, indices) in enumerate(zip(ring_centers, ring_radii, ring_indices)):
                center_str = f"({center[0]:6.2f}, {center[1]:6.2f}, {center[2]:6.2f})"
                indices_str = f"{len(indices)} atoms"
                print(f"  {i+1:<8} {center_str:<30} {radius:6.3f} Å   {indices_str}")
            
            # Show first cavity atom indices as example
            if n_cavities > 0:
                print(f"\n  Example (Cavity 1 Si atom indices): {ring_indices[0]}")
        
        print(f"\n{'='*80}")
    
    def analyze_cavity_ion_binding(self, ion_types=None, z_slice_centers=None,
                                   z_slice_width=2.0, cavity_radius=3.0, 
                                   cavity_height=6.0, si_si_threshold=4.5,
                                   compute_per_cavity_timeseries=True,
                                   compute_avg_occupancy=True,
                                   compute_preferential_sites=True,
                                   compute_spatial_correlation=True,
                                   compute_xy_spatial=False,
                                   xy_grid_size=0.5,
                                   use_weighted_cavity_interpolation=False,
                                   step=1, save_cache=True, force_rerun=False,
                                   cache_file=None, verbose=True,
                                   center_box=False, show_cavity_report=False):
        """
        Analyze ion binding to Si hexagonal ring cavities in clay surface.
        
        This method:
        1. Detects Si hexagonal rings (cavities) in each z-slice
        2. Counts ions within cylindrical regions above each cavity
        3. Calculates occupancy statistics over time
        4. Identifies preferential binding sites
        
        Parameters
        ----------
        ion_types : list of str, optional
            Ion names to analyze (e.g., ['NA', 'MG']). If None, uses all ions.
        z_slice_centers : list of float, optional
            Z-positions to analyze (Å). If None, auto-detects clay layers.
            Note: If center_box=True, use centered coordinates (e.g., [-20, 0, 20])
        z_slice_width : float, default=2.0
            Width of z-slice for Si atom selection (Å)
        cavity_radius : float, default=3.0
            Radius of cylindrical region extending from cavity center (Å)
        cavity_height : float, default=6.0
            Height of cylindrical region extending toward box center (Å)
            For upper surface (z>0): extends downward; for lower surface (z<0): extends upward
        si_si_threshold : float, default=4.5
            Maximum Si-Si distance for ring detection (Å)
        compute_per_cavity_timeseries : bool, default=True
            Calculate ion count timeseries for each cavity
        compute_avg_occupancy : bool, default=True
            Calculate average occupancy per cavity
        compute_preferential_sites : bool, default=True
            Identify cavities with highest occupancy
        compute_spatial_correlation : bool, default=True
            Analyze correlation between cavity position and ion density
        compute_xy_spatial : bool, default=False
            Compute 2D spatial distribution in XY plane showing:
            - Ion density grid (ions per Å²)
            - Cavity occupancy grid (mapped to XY space)
            Creates heatmaps for visualizing spatial binding patterns
        xy_grid_size : float, default=0.5
            Grid spacing for XY spatial analysis (Å)
            Only used if compute_xy_spatial=True
        use_weighted_cavity_interpolation : bool, default=True
            Method for creating cavity occupancy grid:
            - True: Distance-weighted interpolation from all cavities (smooth gradients,
              occupancy decreases with distance from cavity centers)
            - False: Nearest-neighbor assignment (each grid point gets occupancy of
              nearest cavity, creates discrete regions)
        step : int, default=1
            Frame step size
        save_cache : bool, default=True
            Save results to cache file for faster subsequent analysis
        force_rerun : bool, default=False
            Force recalculation even if cache exists
        cache_file : str, optional
            Custom cache filename. If None, auto-generates from parameters.
        verbose : bool, default=True
            Print progress messages
        center_box : bool, default=False
            If True, center the simulation box so z=0 is at box center.
            This matches the centering used in EDL analysis and allows
            consistent coordinate systems across different methods.
        show_cavity_report : bool, default=False
            If True, print detailed cavity report with individual cavity
            positions and radii. Always shows summary statistics.
        
        Returns
        -------
        dict
            Results stored in self.results['cavity_ion_binding']:
            - 'z_slice_centers': np.ndarray - Z-positions analyzed
            - 'cavity_data': dict - Per z-slice cavity information
                - z_center: dict with 'ring_centers', 'ring_indices', 'ring_radii'
            - 'ion_data': dict - Per ion type binding data
                - ion_type: dict with:
                    - z_center: dict with:
                        - 'per_cavity_timeseries': np.ndarray (n_cavities, n_frames)
                        - 'avg_occupancy': np.ndarray (n_cavities,)
                        - 'std_occupancy': np.ndarray (n_cavities,)
                        - 'max_occupancy': np.ndarray (n_cavities,)
                        - 'occupancy_fraction': np.ndarray (n_cavities,)
            - 'preferential_sites': dict - Most occupied cavities per ion per z-slice
            - 'metadata': dict - Analysis parameters
        """
        if verbose:
            print("\n" + "="*60)
            print("Analyzing Cavity-Specific Ion Binding")
            print("="*60)
        
        # Validate ion types
        if ion_types is None:
            ion_types = list(self.ions.keys())
        elif isinstance(ion_types, str):
            ion_types = [ion_types]
        
        # Calculate z-offset for centering
        box_z = self.u.dimensions[2]
        if center_box:
            z_offset = box_z / 2
            if verbose:
                print(f"  Box centering: Enabled (z=0 at center, z_offset = {z_offset:.2f} Å)")
        else:
            z_offset = 0.0
            if verbose:
                print(f"  Box centering: Disabled (using original coordinates)")
        
        # Auto-detect z-slices if not provided
        if z_slice_centers is None:
            # Get Si z-positions from first frame
            self.u.trajectory[0]
            si_atoms = self.clay.select_atoms('name Si or name SI or name Sio or name SIO or name Sit or name SIT')
            si_z_raw = si_atoms.positions[:, 2]
            # Apply centering offset
            si_z = si_z_raw - z_offset
            
            # Find peaks in Si z-distribution (clay layers)
            hist, edges = np.histogram(si_z, bins=50)
            bin_centers = (edges[:-1] + edges[1:]) / 2
            
            # Simple peak detection: find local maxima
            peaks = []
            for i in range(1, len(hist)-1):
                if hist[i] > hist[i-1] and hist[i] > hist[i+1] and hist[i] > np.max(hist)*0.2:
                    peaks.append(bin_centers[i])
            
            z_slice_centers = sorted(peaks)
            if verbose:
                print(f"Auto-detected {len(z_slice_centers)} clay layers at z = {z_slice_centers}")
        
        # Cache management
        if save_cache or cache_file:
            import hashlib
            import os
            
            # Generate cache filename if not provided
            if cache_file is None:
                # Create cache directory
                cache_dir = '.cavity_cache'
                os.makedirs(cache_dir, exist_ok=True)
                
                # Create a hash of key parameters
                param_str = f"{ion_types}_{z_slice_centers}_{z_slice_width}_{cavity_radius}_{cavity_height}_{si_si_threshold}_{center_box}_{step}_{compute_xy_spatial}_{xy_grid_size}"
                cache_hash = hashlib.md5(param_str.encode()).hexdigest()[:12]
                cache_file = os.path.join(cache_dir, f'cavity_analysis_{cache_hash}.npz')
            
            # Try to load from cache
            if not force_rerun and os.path.exists(cache_file):
                if verbose:
                    print(f"\n  Loading cached results from: {cache_file}")
                
                try:
                    cached = np.load(cache_file, allow_pickle=True)
                    
                    # Reconstruct cavity_data (use float keys to match the analysis code)
                    cavity_data = {}
                    for z_slice in cached['z_slice_centers']:
                        z_key = f"z_{z_slice:.1f}"
                        cavity_data[z_slice] = {  # Use float key, not string
                            'ring_centers': cached[f'{z_key}_ring_centers'],
                            'ring_indices': cached[f'{z_key}_ring_indices'],
                            'ring_radii': cached[f'{z_key}_ring_radii']
                        }
                    
                    # Reconstruct ion_data (use float keys to match the analysis code)
                    ion_data = {}
                    for ion_type in ion_types:
                        ion_data[ion_type] = {}
                        for z_slice in cached['z_slice_centers']:
                            z_key = f"z_{z_slice:.1f}"
                            ion_data[ion_type][z_slice] = {}  # Use float key, not string
                            
                            # Load all available keys for this ion/z-slice combination
                            if f'{ion_type}_{z_key}_per_cavity_timeseries' in cached:
                                ion_data[ion_type][z_slice]['per_cavity_timeseries'] = cached[f'{ion_type}_{z_key}_per_cavity_timeseries']
                            if f'{ion_type}_{z_key}_avg_occupancy' in cached:
                                ion_data[ion_type][z_slice]['avg_occupancy'] = cached[f'{ion_type}_{z_key}_avg_occupancy']
                            if f'{ion_type}_{z_key}_std_occupancy' in cached:
                                ion_data[ion_type][z_slice]['std_occupancy'] = cached[f'{ion_type}_{z_key}_std_occupancy']
                            if f'{ion_type}_{z_key}_max_occupancy' in cached:
                                ion_data[ion_type][z_slice]['max_occupancy'] = cached[f'{ion_type}_{z_key}_max_occupancy']
                            if f'{ion_type}_{z_key}_occupancy_fraction' in cached:
                                ion_data[ion_type][z_slice]['occupancy_fraction'] = cached[f'{ion_type}_{z_key}_occupancy_fraction']
                            
                            # Load xy_spatial data if present
                            if f'{ion_type}_{z_key}_xy_ion_density' in cached:
                                ion_data[ion_type][z_slice]['xy_spatial'] = {
                                    'ion_density_grid': cached[f'{ion_type}_{z_key}_xy_ion_density'],
                                    'cavity_occupancy_grid': cached[f'{ion_type}_{z_key}_xy_cavity_occupancy'],
                                    'x_centers': cached[f'{ion_type}_{z_key}_xy_x_centers'],
                                    'y_centers': cached[f'{ion_type}_{z_key}_xy_y_centers'],
                                    'x_edges': cached[f'{ion_type}_{z_key}_xy_x_edges'],
                                    'y_edges': cached[f'{ion_type}_{z_key}_xy_y_edges'],
                                    'grid_dimensions': tuple(cached[f'{ion_type}_{z_key}_xy_grid_dims']),
                                    'box_dimensions': tuple(cached[f'{ion_type}_{z_key}_xy_box_dims']),
                                    'surface_type': str(cached[f'{ion_type}_{z_key}_xy_surface_type']),
                                    'cavity_centers_xy': cached[f'{ion_type}_{z_key}_xy_cavity_centers'],
                                    'n_frames': int(cached[f'{ion_type}_{z_key}_xy_n_frames'])
                                }
                    
                    # Reconstruct preferential_sites (safe handling for object arrays)
                    if 'preferential_sites' in cached:
                        pref_sites = cached['preferential_sites']
                        if isinstance(pref_sites, np.ndarray) and pref_sites.dtype == object:
                            preferential_sites = pref_sites.item() if pref_sites.size == 1 else pref_sites
                        else:
                            preferential_sites = pref_sites
                    else:
                        preferential_sites = {}
                    
                    # Construct result
                    result = {
                        'z_slice_centers': z_slice_centers,
                        'cavity_data': cavity_data,
                        'ion_data': ion_data,
                        'preferential_sites': preferential_sites,
                        'metadata': {
                            'ion_types': ion_types,
                            'z_slice_centers': z_slice_centers,
                            'z_slice_width': z_slice_width,
                            'cavity_radius': cavity_radius,
                            'cavity_height': cavity_height,
                            'si_si_threshold': si_si_threshold,
                            'center_box': center_box,
                            'n_frames': len(self.u.trajectory)
                        }
                    }
                    
                    # Store in self.results before returning
                    self.results['cavity_ion_binding'] = result
                    
                    if verbose:
                        print("  Successfully loaded from cache")
                    
                    return result
                    
                except Exception as e:
                    if verbose:
                        print(f"  Warning: Failed to load cache: {e}")
                        print("  Proceeding with full analysis...")
        
        # Initialize results
        cavity_data = {}
        ion_data = {ion_type: {} for ion_type in ion_types}
        preferential_sites = {ion_type: {} for ion_type in ion_types}
        
        # Detect cavities in each z-slice
        if verbose:
            print(f"\nDetecting Si hexagonal ring cavities...")
            print(f"   Si-Si threshold: {si_si_threshold} Å")
            print(f"   Z-slices: {len(z_slice_centers)}")
        
        self.u.trajectory[0]
        si_atoms = self.clay.select_atoms('name Si or name SI or name Sio or name SIO or name Sit or name SIT')
        
        for z_center in z_slice_centers:
            # Select Si atoms in this z-slice (apply z-offset to raw positions)
            si_z_centered = si_atoms.positions[:, 2] - z_offset
            z_mask = np.abs(si_z_centered - z_center) <= z_slice_width / 2
            si_positions_raw = si_atoms.positions[z_mask]
            
            # Apply z-offset to positions for centered coordinates
            si_positions = si_positions_raw.copy()
            si_positions[:, 2] -= z_offset
            
            if len(si_positions) < 6:
                if verbose:
                    print(f"   WARNING: Only {len(si_positions)} Si atoms in slice z={z_center:.1f}, skipping.")
                continue
            
            # Detect hexagonal rings
            ring_data = self._detect_si_hexagonal_rings(
                si_positions, 
                si_si_threshold=si_si_threshold,
                min_ring_size=6,
                max_ring_size=6
            )
            
            cavity_data[z_center] = ring_data
            
            if verbose:
                n_rings = len(ring_data['ring_centers'])
                print(f"   z = {z_center:6.1f} Å: Found {n_rings} hexagonal ring cavities")
                
                # Print cavity radius statistics
                if n_rings > 0:
                    ring_radii = ring_data['ring_radii']
                    print(f"      Cavity radius: Mean={np.mean(ring_radii):.3f} Å, "
                          f"Std={np.std(ring_radii):.3f} Å, "
                          f"Min={np.min(ring_radii):.3f} Å, "
                          f"Max={np.max(ring_radii):.3f} Å")
        
        # Print detailed cavity report if requested
        if show_cavity_report and len(cavity_data) > 0:
            self._print_cavity_report(cavity_data, z_slice_centers, 
                                     si_si_threshold, cavity_radius, 
                                     cavity_height, center_box, z_offset)
        
        # Analyze ion binding to each cavity over trajectory
        if verbose:
            print(f"\nAnalyzing ion binding to cavities...")
            print(f"   Cavity radius: {cavity_radius} Å")
            print(f"   Cavity height: {cavity_height} Å")
            print(f"   Ion types: {', '.join(ion_types)}")
        
        n_frames = len(self.u.trajectory[::step])
        
        for ion_type in ion_types:
            if verbose:
                print(f"\n   Processing {ion_type}...")
            
            ion_atoms = self.ions[ion_type]
            
            for z_center in z_slice_centers:
                if z_center not in cavity_data:
                    continue
                
                ring_centers = cavity_data[z_center]['ring_centers']
                n_cavities = len(ring_centers)
                
                if n_cavities == 0:
                    continue
                
                # Initialize storage arrays
                if compute_per_cavity_timeseries:
                    per_cavity_ts = np.zeros((n_cavities, n_frames))
                
                # Analyze each frame
                for frame_idx, ts in enumerate(self.u.trajectory[::step]):
                    ion_positions_raw = ion_atoms.positions
                    # Apply z-offset for centered coordinates
                    ion_positions = ion_positions_raw.copy()
                    ion_positions[:, 2] -= z_offset
                    
                    # Count ions in each cavity
                    for cavity_idx, cavity_center in enumerate(ring_centers):
                        # Define cylindrical region extending toward box center (z=0)
                        # Check XY distance (radius)
                        xy_distance = np.linalg.norm(
                            ion_positions[:, :2] - cavity_center[:2], axis=1
                        )
                        
                        # Check Z distance - cylinder extends toward z=0 (box center)
                        # For upper surface (z>0): ions should be below the cavity (negative z_distance)
                        # For lower surface (z<0): ions should be above the cavity (positive z_distance)
                        z_distance = ion_positions[:, 2] - cavity_center[2]
                        
                        # Determine cylinder direction based on surface position
                        if cavity_center[2] > 0:  # Upper surface
                            # Cylinder extends downward (toward z=0)
                            in_cavity_mask = (xy_distance <= cavity_radius) & \
                                            (z_distance <= 0) & \
                                            (z_distance >= -cavity_height)
                        else:  # Lower surface
                            # Cylinder extends upward (toward z=0)
                            in_cavity_mask = (xy_distance <= cavity_radius) & \
                                            (z_distance >= 0) & \
                                            (z_distance <= cavity_height)
                        
                        n_ions_in_cavity = np.sum(in_cavity_mask)
                        
                        if compute_per_cavity_timeseries:
                            per_cavity_ts[cavity_idx, frame_idx] = n_ions_in_cavity
                
                # Calculate statistics
                ion_data[ion_type][z_center] = {}
                
                if compute_per_cavity_timeseries:
                    ion_data[ion_type][z_center]['per_cavity_timeseries'] = per_cavity_ts
                
                if compute_avg_occupancy:
                    ion_data[ion_type][z_center]['avg_occupancy'] = np.mean(per_cavity_ts, axis=1)
                    ion_data[ion_type][z_center]['std_occupancy'] = np.std(per_cavity_ts, axis=1)
                    ion_data[ion_type][z_center]['max_occupancy'] = np.max(per_cavity_ts, axis=1)
                    
                    # Occupancy fraction: fraction of frames where cavity is occupied
                    ion_data[ion_type][z_center]['occupancy_fraction'] = \
                        np.sum(per_cavity_ts > 0, axis=1) / n_frames
                
                if compute_preferential_sites:
                    # Find cavities with highest average occupancy
                    avg_occ = ion_data[ion_type][z_center]['avg_occupancy']
                    top_indices = np.argsort(avg_occ)[::-1][:5]  # Top 5 cavities
                    
                    preferential_sites[ion_type][z_center] = {
                        'cavity_indices': top_indices,
                        'cavity_positions': ring_centers[top_indices],
                        'avg_occupancy': avg_occ[top_indices]
                    }
                
                if verbose:
                    avg_total = np.mean(np.sum(per_cavity_ts, axis=0))
                    print(f"      z = {z_center:6.1f} Å: {n_cavities} cavities, "
                          f"avg {avg_total:.2f} ions bound to cavities")
        
        # Compute XY spatial distribution if requested
        if compute_xy_spatial:
            if verbose:
                print(f"\nComputing XY spatial distributions...")
                print(f"   Grid size: {xy_grid_size} Å")
            
            # Get box dimensions
            box_x = self.u.dimensions[0]
            box_y = self.u.dimensions[1]
            
            # Create XY grid
            n_x = int(np.ceil(box_x / xy_grid_size))
            n_y = int(np.ceil(box_y / xy_grid_size))
            x_edges = np.linspace(0, box_x, n_x + 1)
            y_edges = np.linspace(0, box_y, n_y + 1)
            x_centers = (x_edges[:-1] + x_edges[1:]) / 2
            y_centers = (y_edges[:-1] + y_edges[1:]) / 2
            X_grid, Y_grid = np.meshgrid(x_centers, y_centers)
            
            if verbose:
                print(f"   Grid dimensions: {n_x} × {n_y} bins")
                print(f"   Box size: {box_x:.1f} × {box_y:.1f} Å")
            
            # Process each z-slice
            for z_center in z_slice_centers:
                if z_center not in cavity_data:
                    continue
                
                ring_centers = cavity_data[z_center]['ring_centers']
                n_cavities = len(ring_centers)
                
                if n_cavities == 0:
                    continue
                
                # Determine surface type based on z position
                surface_type = 'top' if z_center > 0 else 'bottom'
                
                # Process each ion type
                for ion_type in ion_types:
                    if ion_type not in self.ions or z_center not in ion_data[ion_type]:
                        continue
                    
                    # Initialize grids
                    ion_density_grid = np.zeros((n_y, n_x))
                    cavity_occupancy_grid = np.zeros((n_y, n_x))
                    
                    # Get ion group
                    ion_group = self.ions[ion_type]
                    
                    # Calculate ion density grid from trajectory
                    # Use the same z-range as cavity ion binding: cylindrical region toward box center
                    # Upper surface (z>0): extend downward; Lower surface (z<0): extend upward
                    if z_center > 0:  # Upper surface
                        z_min_slice = z_center - cavity_height
                        z_max_slice = z_center
                    else:  # Lower surface
                        z_min_slice = z_center
                        z_max_slice = z_center + cavity_height
                    
                    for frame_idx, ts in enumerate(self.u.trajectory[::step]):
                        ion_positions_raw = ion_group.positions
                        ion_positions = ion_positions_raw.copy()
                        ion_positions[:, 2] -= z_offset
                        
                        # Select ions in z-slice
                        z_positions = ion_positions[:, 2]
                        in_slice = (z_positions >= z_min_slice) & (z_positions < z_max_slice)
                        
                        if np.any(in_slice):
                            ions_in_slice = ion_positions[in_slice]
                            
                            # Bin ion XY positions
                            for ion_pos in ions_in_slice:
                                x, y = ion_pos[0] % box_x, ion_pos[1] % box_y
                                x_idx = int(x / xy_grid_size)
                                y_idx = int(y / xy_grid_size)
                                
                                if 0 <= x_idx < n_x and 0 <= y_idx < n_y:
                                    ion_density_grid[y_idx, x_idx] += 1
                    
                    # Get frame count
                    frame_count = len(self.u.trajectory[::step])
                    
                    # Normalize ion density by number of frames and grid area
                    grid_area = xy_grid_size ** 2
                    ion_density_grid = ion_density_grid / (frame_count * grid_area)
                    
                    # Create BOTH cavity occupancy grids for comparison
                    # Always compute both methods so user can choose which to plot
                    cavity_occupancy_grid_weighted = np.zeros((n_y, n_x))
                    cavity_occupancy_grid_nearest = np.zeros((n_y, n_x))
                    
                    if 'avg_occupancy' in ion_data[ion_type][z_center]:
                        avg_occupancy = ion_data[ion_type][z_center]['avg_occupancy']
                        
                        # COMPUTE WEIGHTED INTERPOLATION
                        for i in range(n_y):
                            for j in range(n_x):
                                grid_x = x_centers[j]
                                grid_y = y_centers[i]
                                
                                # Calculate distance to all cavities (with PBC)
                                dx = ring_centers[:, 0] - grid_x
                                dy = ring_centers[:, 1] - grid_y
                                
                                # Apply periodic boundary conditions
                                dx = dx - box_x * np.round(dx / box_x)
                                dy = dy - box_y * np.round(dy / box_y)
                                
                                distances = np.sqrt(dx**2 + dy**2)
                                
                                # Weight by inverse distance squared (with small constant to avoid division by zero)
                                epsilon = 0.1  # Small constant (Å)
                                weights = 1.0 / (distances**2 + epsilon**2)
                                
                                # Weighted average of cavity occupancies
                                cavity_occupancy_grid_weighted[i, j] = np.sum(weights * avg_occupancy) / np.sum(weights)
                                
                                # Also compute nearest-neighbor for comparison
                                nearest_cavity = np.argmin(distances)
                                cavity_occupancy_grid_nearest[i, j] = avg_occupancy[nearest_cavity]
                    
                    # Store XY spatial results with BOTH cavity occupancy methods
                    ion_data[ion_type][z_center]['xy_spatial'] = {
                        'ion_density_grid': ion_density_grid,
                        'cavity_occupancy_grid_weighted': cavity_occupancy_grid_weighted,
                        'cavity_occupancy_grid_nearest': cavity_occupancy_grid_nearest,
                        # Backward compatibility: default to weighted
                        'cavity_occupancy_grid': cavity_occupancy_grid_weighted,
                        'x_centers': x_centers,
                        'y_centers': y_centers,
                        'x_edges': x_edges,
                        'y_edges': y_edges,
                        'grid_dimensions': (n_x, n_y),
                        'box_dimensions': (box_x, box_y),
                        'surface_type': surface_type,
                        'cavity_centers_xy': ring_centers[:, :2],
                        'n_frames': frame_count
                    }
                
                if verbose:
                    print(f"      z = {z_center:6.1f} Å ({surface_type} surface): XY grids computed")
        
        # Store results
        self.results['cavity_ion_binding'] = {
            'z_slice_centers': np.array(z_slice_centers),
            'cavity_data': cavity_data,
            'ion_data': ion_data,
            'preferential_sites': preferential_sites,
            'metadata': {
                'ion_types': ion_types,
                'z_slice_width': z_slice_width,
                'cavity_radius': cavity_radius,
                'cavity_height': cavity_height,
                'si_si_threshold': si_si_threshold,
                'n_frames': n_frames,
                'step': step,
                'center_box': center_box,
                'z_offset': z_offset
            }
        }
        
        if verbose:
            print("\n" + "="*60)
            print("Cavity ion binding analysis completed!")
            print("="*60)
        
        # Save to cache if requested
        if save_cache and cache_file:
            try:
                if verbose:
                    print(f"\n  Saving results to cache: {cache_file}")
                
                # Prepare data for saving
                save_dict = {
                    'z_slice_centers': z_slice_centers,
                    'ion_types': ion_types
                }
                
                # Save cavity_data (use float keys from cavity_data dict)
                for z_slice in z_slice_centers:
                    z_key = f"z_{z_slice:.1f}"
                    save_dict[f'{z_key}_ring_centers'] = cavity_data[z_slice]['ring_centers']
                    save_dict[f'{z_key}_ring_indices'] = cavity_data[z_slice]['ring_indices']
                    save_dict[f'{z_key}_ring_radii'] = cavity_data[z_slice]['ring_radii']
                
                # Save ion_data (use float keys from ion_data dict)
                for ion_type in ion_types:
                    for z_slice in z_slice_centers:
                        z_key = f"z_{z_slice:.1f}"
                        ion_slice_data = ion_data[ion_type][z_slice]
                        
                        # Save all available keys for this ion/z-slice combination
                        if 'per_cavity_timeseries' in ion_slice_data:
                            save_dict[f'{ion_type}_{z_key}_per_cavity_timeseries'] = ion_slice_data['per_cavity_timeseries']
                        if 'avg_occupancy' in ion_slice_data:
                            save_dict[f'{ion_type}_{z_key}_avg_occupancy'] = ion_slice_data['avg_occupancy']
                        if 'std_occupancy' in ion_slice_data:
                            save_dict[f'{ion_type}_{z_key}_std_occupancy'] = ion_slice_data['std_occupancy']
                        if 'max_occupancy' in ion_slice_data:
                            save_dict[f'{ion_type}_{z_key}_max_occupancy'] = ion_slice_data['max_occupancy']
                        if 'occupancy_fraction' in ion_slice_data:
                            save_dict[f'{ion_type}_{z_key}_occupancy_fraction'] = ion_slice_data['occupancy_fraction']
                        
                        # Save xy_spatial data if present
                        if 'xy_spatial' in ion_slice_data:
                            xy_data = ion_slice_data['xy_spatial']
                            save_dict[f'{ion_type}_{z_key}_xy_ion_density'] = xy_data['ion_density_grid']
                            save_dict[f'{ion_type}_{z_key}_xy_cavity_occupancy'] = xy_data['cavity_occupancy_grid']
                            save_dict[f'{ion_type}_{z_key}_xy_x_centers'] = xy_data['x_centers']
                            save_dict[f'{ion_type}_{z_key}_xy_y_centers'] = xy_data['y_centers']
                            save_dict[f'{ion_type}_{z_key}_xy_x_edges'] = xy_data['x_edges']
                            save_dict[f'{ion_type}_{z_key}_xy_y_edges'] = xy_data['y_edges']
                            save_dict[f'{ion_type}_{z_key}_xy_grid_dims'] = xy_data['grid_dimensions']
                            save_dict[f'{ion_type}_{z_key}_xy_box_dims'] = xy_data['box_dimensions']
                            save_dict[f'{ion_type}_{z_key}_xy_surface_type'] = xy_data['surface_type']
                            save_dict[f'{ion_type}_{z_key}_xy_cavity_centers'] = xy_data['cavity_centers_xy']
                            save_dict[f'{ion_type}_{z_key}_xy_n_frames'] = xy_data['n_frames']
                
                # Save preferential_sites
                save_dict['preferential_sites'] = preferential_sites
                
                # Save with compression
                np.savez_compressed(cache_file, **save_dict)
                
                if verbose:
                    print("  Cache saved successfully")
                    
            except Exception as e:
                if verbose:
                    print(f"  Warning: Failed to save cache: {e}")
        
        return self.results['cavity_ion_binding']
    
    def analyze_cavity_organic_binding(self, functional_groups=None, z_slice_centers=None,
                                       z_slice_width=2.0, cavity_radius=3.0, 
                                       cavity_height=6.0, si_si_threshold=4.5,
                                       compute_occupancy_lifetime=True,
                                       compute_avg_occupancy=True,
                                       compute_preferential_sites=True,
                                       compute_spatial_correlation=True,
                                       compute_xy_spatial=False,
                                       compute_orientation=True,
                                       xy_grid_size=0.5,
                                       step=1, save_cache=True, force_rerun=False,
                                       cache_file=None, verbose=True,
                                       center_box=False, show_cavity_report=False):
        """
        Analyze organic functional group binding to Si hexagonal ring cavities in clay surface.
        
        Similar to analyze_cavity_ion_binding() but treats each functional group independently,
        allowing analysis of which parts of CIP (or other organic molecules) preferentially
        bind to clay surface cavities.
        
        This method:
        1. Detects Si hexagonal rings (cavities) in each z-slice
        2. Counts atoms from each functional group within cylindrical regions above each cavity
        3. Calculates occupancy statistics over time
        4. Identifies preferential binding sites for each functional group
        5. Optionally analyzes orientation (which functional group faces the surface)
        
        Parameters
        ----------
        functional_groups : list of str or None, optional
            Names of functional groups to analyze (must match keys in self.custom_selections['CIP_parts']).
            Examples: ['quinolone', 'piperazine', 'carboxylic_acid', 'cyclopropyl', 'O_ketone', 'fluoride']
            If None, analyzes all available functional groups from custom_selections['CIP_parts'].
        z_slice_centers : list of float, optional
            Z-positions to analyze (Å). If None, auto-detects clay layers.
            Note: If center_box=True, use centered coordinates (e.g., [-20, 0, 20])
        z_slice_width : float, default=2.0
            Width of z-slice for Si atom selection (Å)
        cavity_radius : float, default=3.0
            Radius of cylindrical region extending from cavity center (Å)
        cavity_height : float, default=6.0
            Height of cylindrical region extending toward box center (Å)
            For upper surface (z>0): extends downward; for lower surface (z<0): extends upward
        si_si_threshold : float, default=4.5
            Maximum Si-Si distance for ring detection (Å)
        compute_occupancy_lifetime : bool, default=True
            Calculate functional group count timeseries for each cavity
        compute_avg_occupancy : bool, default=True
            Calculate average occupancy per cavity
        compute_preferential_sites : bool, default=True
            Identify cavities with highest occupancy for each functional group
        compute_spatial_correlation : bool, default=True
            Analyze correlation between cavity position and functional group density
        compute_xy_spatial : bool, default=False
            Compute 2D spatial distribution in XY plane showing:
            - Functional group density grid (atoms per Å²)
            - Cavity occupancy grid (mapped to XY space)
            Creates heatmaps for visualizing spatial binding patterns
        compute_orientation : bool, default=True
            Analyze which functional group is closest to cavities (orientation analysis)
            Helps determine molecular orientation at the surface
        xy_grid_size : float, default=0.5
            Grid spacing for XY spatial analysis (Å)
            Only used if compute_xy_spatial=True
        step : int, default=1
            Frame step size
        save_cache : bool, default=True
            Save results to cache file for faster subsequent analysis
        force_rerun : bool, default=False
            Force recalculation even if cache exists
        cache_file : str, optional
            Custom cache filename. If None, auto-generates from parameters.
        verbose : bool, default=True
            Print progress messages
        center_box : bool, default=False
            If True, center the simulation box so z=0 is at box center.
            This matches the centering used in EDL analysis.
        show_cavity_report : bool, default=False
            If True, print detailed cavity report with individual cavity
            positions and radii.
        
        Returns
        -------
        dict
            Results stored in self.results['cavity_organic_binding']:
            - 'z_slice_centers': np.ndarray - Z-positions analyzed
            - 'cavity_data': dict - Per z-slice cavity information
                - z_center: dict with 'ring_centers', 'ring_indices', 'ring_radii'
            - 'functional_group_data': dict - Per functional group binding data
                - group_name: dict with:
                    - z_center: dict with:
                        - 'per_cavity_lifetime': np.ndarray (n_cavities, n_frames)
                        - 'avg_occupancy': np.ndarray (n_cavities,)
                        - 'std_occupancy': np.ndarray (n_cavities,)
                        - 'max_occupancy': np.ndarray (n_cavities,)
                        - 'occupancy_fraction': np.ndarray (n_cavities,)
                        - 'xy_spatial': dict (if compute_xy_spatial=True)
            - 'preferential_sites': dict - Most occupied cavities per group per z-slice
            - 'orientation_data': dict - Which functional group is closest to each cavity (if compute_orientation=True)
            - 'metadata': dict - Analysis parameters
        
        Examples
        --------
        >>> # Basic analysis of all CIP functional groups
        >>> occ_analysis.analyze_cavity_organic_binding()
        
        >>> # Analyze specific functional groups with spatial distribution
        >>> occ_analysis.analyze_cavity_organic_binding(
        ...     functional_groups=['quinolone', 'carboxylic_acid', 'piperazine'],
        ...     compute_xy_spatial=True,
        ...     compute_orientation=True,
        ...     center_box=True
        ... )
        
        >>> # High-resolution spatial analysis
        >>> occ_analysis.analyze_cavity_organic_binding(
        ...     xy_grid_size=0.3,
        ...     cavity_radius=4.0,
        ...     cavity_height=8.0,
        ...     compute_xy_spatial=True
        ... )
        """
        if verbose:
            print("\n" + "="*70)
            print("Analyzing Cavity-Specific Organic Functional Group Binding")
            print("="*70)
        
        # Validate functional groups
        if not hasattr(self, 'custom_selections') or 'CIP_parts' not in self.custom_selections:
            raise ValueError("No 'CIP_parts' defined in custom_selections. Please call define_selections() first.")
        
        if functional_groups is None:
            functional_groups = list(self.custom_selections['CIP_parts'].keys())
        elif isinstance(functional_groups, str):
            functional_groups = [functional_groups]
        
        # Validate that all requested groups exist
        missing_groups = [g for g in functional_groups if g not in self.custom_selections['CIP_parts']]
        if missing_groups:
            raise ValueError(f"Functional groups not found in CIP_parts: {missing_groups}")
        
        if verbose:
            print(f"  Functional groups to analyze: {', '.join(functional_groups)}")
        
        # Calculate z-offset for centering
        box_z = self.u.dimensions[2]
        if center_box:
            z_offset = box_z / 2
            if verbose:
                print(f"  Box centering: Enabled (z=0 at center, z_offset = {z_offset:.2f} Å)")
        else:
            z_offset = 0.0
            if verbose:
                print(f"  Box centering: Disabled (using original coordinates)")
        
        # Auto-detect z-slices if not provided (same logic as ion binding)
        if z_slice_centers is None:
            self.u.trajectory[0]
            si_atoms = self.clay.select_atoms('name Si or name SI or name Sio or name SIO or name Sit or name SIT')
            si_z_raw = si_atoms.positions[:, 2]
            si_z = si_z_raw - z_offset
            
            hist, edges = np.histogram(si_z, bins=50)
            bin_centers = (edges[:-1] + edges[1:]) / 2
            
            peaks = []
            for i in range(1, len(hist)-1):
                if hist[i] > hist[i-1] and hist[i] > hist[i+1] and hist[i] > np.max(hist)*0.2:
                    peaks.append(bin_centers[i])
            
            z_slice_centers = sorted(peaks)
            if verbose:
                print(f"  Auto-detected {len(z_slice_centers)} clay layers at z = {z_slice_centers}")
        
        # Cache management (similar to ion binding)
        if save_cache or cache_file:
            import hashlib
            import os
            
            if cache_file is None:
                cache_dir = '.cavity_cache'
                os.makedirs(cache_dir, exist_ok=True)
                
                param_str = f"organic_{functional_groups}_{z_slice_centers}_{z_slice_width}_{cavity_radius}_{cavity_height}_{si_si_threshold}_{center_box}_{step}_{compute_xy_spatial}_{xy_grid_size}"
                cache_hash = hashlib.md5(param_str.encode()).hexdigest()[:12]
                cache_file = os.path.join(cache_dir, f'cavity_organic_{cache_hash}.npz')
            
            # Try to load from cache
            if not force_rerun and os.path.exists(cache_file):
                if verbose:
                    print(f"\n  Loading cached results from: {cache_file}")
                
                try:
                    cached = np.load(cache_file, allow_pickle=True)
                    
                    # Reconstruct data structures (similar to ion binding cache loading)
                    cavity_data = {}
                    for z_slice in cached['z_slice_centers']:
                        z_key = f"z_{z_slice:.1f}"
                        cavity_data[z_slice] = {
                            'ring_centers': cached[f'{z_key}_ring_centers'],
                            'ring_indices': cached[f'{z_key}_ring_indices'],
                            'ring_radii': cached[f'{z_key}_ring_radii']
                        }
                    
                    functional_group_data = {}
                    for group_name in functional_groups:
                        functional_group_data[group_name] = {}
                        for z_slice in cached['z_slice_centers']:
                            z_key = f"z_{z_slice:.1f}"
                            functional_group_data[group_name][z_slice] = {}
                            
                            if f'{group_name}_{z_key}_per_cavity_lifetime' in cached:
                                functional_group_data[group_name][z_slice]['per_cavity_lifetime'] = cached[f'{group_name}_{z_key}_per_cavity_lifetime']
                            if f'{group_name}_{z_key}_avg_occupancy' in cached:
                                functional_group_data[group_name][z_slice]['avg_occupancy'] = cached[f'{group_name}_{z_key}_avg_occupancy']
                            if f'{group_name}_{z_key}_std_occupancy' in cached:
                                functional_group_data[group_name][z_slice]['std_occupancy'] = cached[f'{group_name}_{z_key}_std_occupancy']
                            if f'{group_name}_{z_key}_max_occupancy' in cached:
                                functional_group_data[group_name][z_slice]['max_occupancy'] = cached[f'{group_name}_{z_key}_max_occupancy']
                            if f'{group_name}_{z_key}_occupancy_fraction' in cached:
                                functional_group_data[group_name][z_slice]['occupancy_fraction'] = cached[f'{group_name}_{z_key}_occupancy_fraction']
                            
                            # Load xy_spatial data if present
                            if f'{group_name}_{z_key}_xy_density' in cached:
                                functional_group_data[group_name][z_slice]['xy_spatial'] = {
                                    'functional_group_density_grid': cached[f'{group_name}_{z_key}_xy_density'],
                                    'cavity_occupancy_grid': cached[f'{group_name}_{z_key}_xy_cavity_occupancy'],
                                    'x_centers': cached[f'{group_name}_{z_key}_xy_x_centers'],
                                    'y_centers': cached[f'{group_name}_{z_key}_xy_y_centers'],
                                    'x_edges': cached[f'{group_name}_{z_key}_xy_x_edges'],
                                    'y_edges': cached[f'{group_name}_{z_key}_xy_y_edges'],
                                    'grid_dimensions': tuple(cached[f'{group_name}_{z_key}_xy_grid_dims']),
                                    'box_dimensions': tuple(cached[f'{group_name}_{z_key}_xy_box_dims']),
                                    'surface_type': str(cached[f'{group_name}_{z_key}_xy_surface_type']),
                                    'cavity_centers_xy': cached[f'{group_name}_{z_key}_xy_cavity_centers'],
                                    'n_frames': int(cached[f'{group_name}_{z_key}_xy_n_frames'])
                                }
                    
                    # Load preferential_sites - handle both dict and object array storage
                    if 'preferential_sites' in cached:
                        pref_sites = cached['preferential_sites']
                        if isinstance(pref_sites, np.ndarray) and pref_sites.dtype == object:
                            preferential_sites = pref_sites.item() if pref_sites.size == 1 else pref_sites
                        else:
                            preferential_sites = pref_sites
                    else:
                        preferential_sites = {}
                    
                    # Load orientation_data - handle both dict and object array storage
                    if 'orientation_data' in cached:
                        orient_data = cached['orientation_data']
                        if isinstance(orient_data, np.ndarray) and orient_data.dtype == object:
                            orientation_data = orient_data.item() if orient_data.size == 1 else orient_data
                        else:
                            orientation_data = orient_data
                    else:
                        orientation_data = {}
                    
                    result = {
                        'cavity_data': cavity_data,
                        'functional_group_data': functional_group_data,
                        'preferential_sites': preferential_sites,
                        'orientation_data': orientation_data,
                        'metadata': {
                            'functional_groups': functional_groups,
                            'z_slice_centers': z_slice_centers,
                            'z_slice_width': z_slice_width,
                            'cavity_radius': cavity_radius,
                            'cavity_height': cavity_height,
                            'si_si_threshold': si_si_threshold,
                            'center_box': center_box,
                            'n_frames': self.u.trajectory.n_frames
                        }
                    }
                    
                    self.results['cavity_organic_binding'] = result
                    
                    if verbose:
                        print("  Successfully loaded from cache")
                    
                    return result
                    
                except Exception as e:
                    if verbose:
                        print(f"  Warning: Failed to load cache: {e}")
                        print("  Proceeding with full analysis...")
        
        # Initialize results
        cavity_data = {}
        functional_group_data = {group: {} for group in functional_groups}
        preferential_sites = {group: {} for group in functional_groups}
        orientation_data = {} if compute_orientation else None
        
        # Detect cavities in each z-slice (reuse same logic)
        if verbose:
            print(f"\nDetecting Si hexagonal ring cavities...")
            print(f"   Si-Si threshold: {si_si_threshold} Å")
            print(f"   Z-slices: {len(z_slice_centers)}")
        
        self.u.trajectory[0]
        si_atoms = self.clay.select_atoms('name Si or name SI or name Sio or name SIO or name Sit or name SIT')
        
        for z_center in z_slice_centers:
            si_z_centered = si_atoms.positions[:, 2] - z_offset
            z_mask = np.abs(si_z_centered - z_center) <= z_slice_width / 2
            si_positions_raw = si_atoms.positions[z_mask]
            
            si_positions = si_positions_raw.copy()
            si_positions[:, 2] -= z_offset
            
            if len(si_positions) < 6:
                if verbose:
                    print(f"   WARNING: Only {len(si_positions)} Si atoms in slice z={z_center:.1f}, skipping.")
                continue
            
            ring_data = self._detect_si_hexagonal_rings(
                si_positions, 
                si_si_threshold=si_si_threshold,
                min_ring_size=6,
                max_ring_size=6
            )
            
            cavity_data[z_center] = ring_data
            
            if verbose:
                n_rings = len(ring_data['ring_centers'])
                print(f"   z = {z_center:6.1f} Å: Found {n_rings} hexagonal ring cavities")
                
                if n_rings > 0:
                    ring_radii = ring_data['ring_radii']
                    print(f"      Cavity radius: Mean={np.mean(ring_radii):.3f} Å, "
                          f"Std={np.std(ring_radii):.3f} Å")
        
        # Print detailed cavity report if requested
        if show_cavity_report and len(cavity_data) > 0:
            self._print_cavity_report(cavity_data, z_slice_centers, 
                                     si_si_threshold, cavity_radius, 
                                     cavity_height, center_box, z_offset)
        
        # Analyze functional group binding to cavities
        if verbose:
            print(f"\nAnalyzing functional group binding to cavities...")
            print(f"   Cavity radius: {cavity_radius} Å")
            print(f"   Cavity height: {cavity_height} Å")
            print(f"   Functional groups: {', '.join(functional_groups)}")
        
        n_frames = len(self.u.trajectory[::step])
        
        # Create atom selections for each functional group
        functional_group_atoms = {}
        for group_name in functional_groups:
            selection_or_group = self.custom_selections['CIP_parts'][group_name]
            
            # Check if it's a string (selection) or already an AtomGroup
            if isinstance(selection_or_group, str):
                functional_group_atoms[group_name] = self.u.select_atoms(selection_or_group)
            else:
                # It's already an AtomGroup from define_selections()
                functional_group_atoms[group_name] = selection_or_group
            
            if verbose:
                print(f"\n   {group_name}: {len(functional_group_atoms[group_name])} atoms")
        
        # Process each functional group
        for group_name in functional_groups:
            if verbose:
                print(f"\n   Processing {group_name}...")
            
            group_atoms = functional_group_atoms[group_name]
            
            for z_center in z_slice_centers:
                if z_center not in cavity_data:
                    continue
                
                ring_centers = cavity_data[z_center]['ring_centers']
                n_cavities = len(ring_centers)
                
                if n_cavities == 0:
                    continue
                
                # Initialize storage
                if compute_occupancy_lifetime:
                    per_cavity_lifetime = np.zeros((n_cavities, n_frames))
                
                if compute_orientation:
                    # Store closest functional group for each cavity at each frame
                    if z_center not in orientation_data:
                        orientation_data[z_center] = {
                            'closest_group_per_cavity': np.zeros((n_cavities, n_frames), dtype=object),
                            'closest_distance_per_cavity': np.full((n_cavities, n_frames), np.inf)
                        }
                
                # Analyze each frame
                for frame_idx, ts in enumerate(self.u.trajectory[::step]):
                    group_positions_raw = group_atoms.positions
                    group_positions = group_positions_raw.copy()
                    group_positions[:, 2] -= z_offset
                    _box_x = ts.dimensions[0]
                    _box_y = ts.dimensions[1]
                    
                    # Count atoms in each cavity
                    for cavity_idx, cavity_center in enumerate(ring_centers):
                        # Calculate center of mass of functional group atoms
                        if len(group_positions) > 0:
                            group_com = np.mean(group_positions, axis=0)
                            
                            # XY distance from cavity center (PBC minimum image)
                            _dx = group_positions[:, 0] - cavity_center[0]
                            _dy = group_positions[:, 1] - cavity_center[1]
                            _dx -= _box_x * np.round(_dx / _box_x)
                            _dy -= _box_y * np.round(_dy / _box_y)
                            xy_distance = np.sqrt(_dx**2 + _dy**2)
                            
                            # Z distance - cylinder extends toward z=0
                            z_distance = group_positions[:, 2] - cavity_center[2]
                            
                            # Apply cylindrical mask (same logic as ion binding)
                            if cavity_center[2] > 0:  # Upper surface
                                in_cavity_mask = (xy_distance <= cavity_radius) & \
                                                (z_distance <= 0) & \
                                                (z_distance >= -cavity_height)
                            else:  # Lower surface
                                in_cavity_mask = (xy_distance <= cavity_radius) & \
                                                (z_distance >= 0) & \
                                                (z_distance <= cavity_height)
                            
                            n_atoms_in_cavity = np.sum(in_cavity_mask)
                            
                            if compute_occupancy_lifetime:
                                per_cavity_lifetime[cavity_idx, frame_idx] = n_atoms_in_cavity
                            
                            # Orientation analysis: track closest functional group to each cavity
                            if compute_orientation and n_atoms_in_cavity > 0:
                                # Find minimum distance from any atom in this group to cavity center
                                atoms_in_cavity = group_positions[in_cavity_mask]
                                _delta = atoms_in_cavity - cavity_center
                                _delta[:, 0] -= _box_x * np.round(_delta[:, 0] / _box_x)
                                _delta[:, 1] -= _box_y * np.round(_delta[:, 1] / _box_y)
                                distances_to_cavity = np.linalg.norm(_delta, axis=1)
                                min_distance = np.min(distances_to_cavity)
                                
                                # Update if this is closer than previous groups
                                if min_distance < orientation_data[z_center]['closest_distance_per_cavity'][cavity_idx, frame_idx]:
                                    orientation_data[z_center]['closest_distance_per_cavity'][cavity_idx, frame_idx] = min_distance
                                    orientation_data[z_center]['closest_group_per_cavity'][cavity_idx, frame_idx] = group_name
                
                # Calculate statistics
                functional_group_data[group_name][z_center] = {}
                
                if compute_occupancy_lifetime:
                    functional_group_data[group_name][z_center]['per_cavity_lifetime'] = per_cavity_lifetime
                
                if compute_avg_occupancy:
                    functional_group_data[group_name][z_center]['avg_occupancy'] = np.mean(per_cavity_lifetime, axis=1)
                    functional_group_data[group_name][z_center]['std_occupancy'] = np.std(per_cavity_lifetime, axis=1)
                    functional_group_data[group_name][z_center]['max_occupancy'] = np.max(per_cavity_lifetime, axis=1)
                    functional_group_data[group_name][z_center]['occupancy_fraction'] = \
                        np.sum(per_cavity_lifetime > 0, axis=1) / n_frames
                
                if compute_preferential_sites:
                    avg_occ = functional_group_data[group_name][z_center]['avg_occupancy']
                    top_indices = np.argsort(avg_occ)[::-1][:5]
                    
                    preferential_sites[group_name][z_center] = {
                        'cavity_indices': top_indices,
                        'cavity_positions': ring_centers[top_indices],
                        'avg_occupancy': avg_occ[top_indices]
                    }
                
                if verbose:
                    avg_total = np.mean(np.sum(per_cavity_lifetime, axis=0))
                    print(f"      z = {z_center:6.1f} Å: {n_cavities} cavities, "
                          f"avg {avg_total:.2f} {group_name} atoms in cavities")
        
        # Compute orientation statistics
        if compute_orientation and orientation_data:
            if verbose:
                print(f"\nComputing orientation statistics...")
            
            for z_center in orientation_data.keys():
                closest_groups = orientation_data[z_center]['closest_group_per_cavity']
                
                # Count frequency of each functional group being closest
                orientation_data[z_center]['group_frequency'] = {}
                for group_name in functional_groups:
                    # Count how many times this group was closest across all cavities and frames
                    count = np.sum(closest_groups == group_name)
                    total = closest_groups.size
                    orientation_data[z_center]['group_frequency'][group_name] = count / total if total > 0 else 0.0
                
                if verbose:
                    print(f"   z = {z_center:6.1f} Å:")
                    for group_name, freq in orientation_data[z_center]['group_frequency'].items():
                        print(f"      {group_name}: {freq*100:.1f}% of cavity-frames")
        
        # Compute XY spatial distribution if requested
        if compute_xy_spatial:
            if verbose:
                print(f"\nComputing XY spatial distributions for functional groups...")
                print(f"   Grid size: {xy_grid_size} Å")
            
            box_x = self.u.dimensions[0]
            box_y = self.u.dimensions[1]
            
            n_x = int(np.ceil(box_x / xy_grid_size))
            n_y = int(np.ceil(box_y / xy_grid_size))
            x_edges = np.linspace(0, box_x, n_x + 1)
            y_edges = np.linspace(0, box_y, n_y + 1)
            x_centers = (x_edges[:-1] + x_edges[1:]) / 2
            y_centers = (y_edges[:-1] + y_edges[1:]) / 2
            
            if verbose:
                print(f"   Grid dimensions: {n_x} × {n_y} bins")
                print(f"   Box size: {box_x:.1f} × {box_y:.1f} Å")
            
            for z_center in z_slice_centers:
                if z_center not in cavity_data:
                    continue
                
                ring_centers = cavity_data[z_center]['ring_centers']
                n_cavities = len(ring_centers)
                
                if n_cavities == 0:
                    continue
                
                surface_type = 'top' if z_center > 0 else 'bottom'
                
                # Determine z-range for spatial analysis
                if z_center > 0:
                    z_min_slice = z_center - cavity_height
                    z_max_slice = z_center
                else:
                    z_min_slice = z_center
                    z_max_slice = z_center + cavity_height
                
                for group_name in functional_groups:
                    if z_center not in functional_group_data[group_name]:
                        continue
                    
                    group_atoms = functional_group_atoms[group_name]
                    
                    # Initialize grids
                    functional_group_density_grid = np.zeros((n_y, n_x))
                    cavity_occupancy_grid = np.zeros((n_y, n_x))
                    
                    # Calculate density grid from trajectory
                    for frame_idx, ts in enumerate(self.u.trajectory[::step]):
                        group_positions_raw = group_atoms.positions
                        group_positions = group_positions_raw.copy()
                        group_positions[:, 2] -= z_offset
                        
                        z_positions = group_positions[:, 2]
                        in_slice = (z_positions >= z_min_slice) & (z_positions < z_max_slice)
                        
                        if np.any(in_slice):
                            atoms_in_slice = group_positions[in_slice]
                            
                            for atom_pos in atoms_in_slice:
                                x, y = atom_pos[0] % box_x, atom_pos[1] % box_y
                                x_idx = int(x / xy_grid_size)
                                y_idx = int(y / xy_grid_size)
                                
                                if 0 <= x_idx < n_x and 0 <= y_idx < n_y:
                                    functional_group_density_grid[y_idx, x_idx] += 1
                    
                    # Normalize density
                    grid_area = xy_grid_size ** 2
                    functional_group_density_grid = functional_group_density_grid / (n_frames * grid_area)
                    
                    # Create cavity occupancy grid
                    if 'avg_occupancy' in functional_group_data[group_name][z_center]:
                        avg_occupancy = functional_group_data[group_name][z_center]['avg_occupancy']
                        
                        for i in range(n_y):
                            for j in range(n_x):
                                grid_x = x_centers[j]
                                grid_y = y_centers[i]
                                
                                dx = ring_centers[:, 0] - grid_x
                                dy = ring_centers[:, 1] - grid_y
                                
                                dx = dx - box_x * np.round(dx / box_x)
                                dy = dy - box_y * np.round(dy / box_y)
                                
                                distances = np.sqrt(dx**2 + dy**2)
                                nearest_cavity_idx = np.argmin(distances)
                                cavity_occupancy_grid[i, j] = avg_occupancy[nearest_cavity_idx]
                    
                    # Store spatial data
                    functional_group_data[group_name][z_center]['xy_spatial'] = {
                        'functional_group_density_grid': functional_group_density_grid,
                        'cavity_occupancy_grid': cavity_occupancy_grid,
                        'x_centers': x_centers,
                        'y_centers': y_centers,
                        'x_edges': x_edges,
                        'y_edges': y_edges,
                        'grid_dimensions': (n_x, n_y),
                        'box_dimensions': (box_x, box_y),
                        'surface_type': surface_type,
                        'cavity_centers_xy': ring_centers[:, :2],
                        'n_frames': n_frames
                    }
                    
                    if verbose:
                        print(f"   {group_name} @ z={z_center:.1f} Å: "
                              f"density range [{np.min(functional_group_density_grid):.4f}, "
                              f"{np.max(functional_group_density_grid):.4f}]")
        
        # Store results
        self.results['cavity_organic_binding'] = {
            'cavity_data': cavity_data,
            'functional_group_data': functional_group_data,
            'preferential_sites': preferential_sites,
            'orientation_data': orientation_data,
            'metadata': {
                'functional_groups': functional_groups,
                'z_slice_centers': z_slice_centers,
                'z_slice_width': z_slice_width,
                'cavity_radius': cavity_radius,
                'cavity_height': cavity_height,
                'si_si_threshold': si_si_threshold,
                'center_box': center_box,
                'n_frames': self.u.trajectory.n_frames,
                'step': step,
                'xy_grid_size': xy_grid_size if compute_xy_spatial else None
            }
        }
        
        # Save cache if requested
        if save_cache and cache_file:
            if verbose:
                print(f"\nSaving cache to: {cache_file}")
            
            try:
                save_dict = {
                    'z_slice_centers': z_slice_centers,
                    'preferential_sites': preferential_sites,
                    'orientation_data': orientation_data if orientation_data else {}
                }
                
                # Save cavity data
                for z_slice in z_slice_centers:
                    if z_slice in cavity_data:
                        z_key = f"z_{z_slice:.1f}"
                        save_dict[f'{z_key}_ring_centers'] = cavity_data[z_slice]['ring_centers']
                        save_dict[f'{z_key}_ring_indices'] = cavity_data[z_slice]['ring_indices']
                        save_dict[f'{z_key}_ring_radii'] = cavity_data[z_slice]['ring_radii']
                
                # Save functional group data
                for group_name in functional_groups:
                    for z_slice in z_slice_centers:
                        if z_slice in functional_group_data[group_name]:
                            z_key = f"z_{z_slice:.1f}"
                            group_data = functional_group_data[group_name][z_slice]
                            
                            if 'per_cavity_lifetime' in group_data:
                                save_dict[f'{group_name}_{z_key}_per_cavity_lifetime'] = group_data['per_cavity_lifetime']
                            if 'avg_occupancy' in group_data:
                                save_dict[f'{group_name}_{z_key}_avg_occupancy'] = group_data['avg_occupancy']
                            if 'std_occupancy' in group_data:
                                save_dict[f'{group_name}_{z_key}_std_occupancy'] = group_data['std_occupancy']
                            if 'max_occupancy' in group_data:
                                save_dict[f'{group_name}_{z_key}_max_occupancy'] = group_data['max_occupancy']
                            if 'occupancy_fraction' in group_data:
                                save_dict[f'{group_name}_{z_key}_occupancy_fraction'] = group_data['occupancy_fraction']
                            
                            # Save xy_spatial data
                            if 'xy_spatial' in group_data:
                                xy = group_data['xy_spatial']
                                save_dict[f'{group_name}_{z_key}_xy_density'] = xy['functional_group_density_grid']
                                save_dict[f'{group_name}_{z_key}_xy_cavity_occupancy'] = xy['cavity_occupancy_grid']
                                save_dict[f'{group_name}_{z_key}_xy_x_centers'] = xy['x_centers']
                                save_dict[f'{group_name}_{z_key}_xy_y_centers'] = xy['y_centers']
                                save_dict[f'{group_name}_{z_key}_xy_x_edges'] = xy['x_edges']
                                save_dict[f'{group_name}_{z_key}_xy_y_edges'] = xy['y_edges']
                                save_dict[f'{group_name}_{z_key}_xy_grid_dims'] = xy['grid_dimensions']
                                save_dict[f'{group_name}_{z_key}_xy_box_dims'] = xy['box_dimensions']
                                save_dict[f'{group_name}_{z_key}_xy_surface_type'] = xy['surface_type']
                                save_dict[f'{group_name}_{z_key}_xy_cavity_centers'] = xy['cavity_centers_xy']
                                save_dict[f'{group_name}_{z_key}_xy_n_frames'] = xy['n_frames']
                
                np.savez_compressed(cache_file, **save_dict)
                
                if verbose:
                    print("  Cache saved successfully")
                    
            except Exception as e:
                if verbose:
                    print(f"  Warning: Failed to save cache: {e}")
        
        if verbose:
            print("\n" + "="*70)
            print("Analysis Complete!")
            print("="*70)
            print(f"Results stored in self.results['cavity_organic_binding']")
            print(f"Functional groups analyzed: {', '.join(functional_groups)}")
            print(f"Z-slices: {len(z_slice_centers)}")
            if compute_orientation:
                print("Orientation analysis: Enabled")
            if compute_xy_spatial:
                print(f"XY spatial grids: Generated ({xy_grid_size} Å resolution)")
        
        return self.results['cavity_organic_binding']
    
    def analyze_ion_peaks_manual(self, ion_densities_dict=None, z_centers=None,
                                 peak_positions_dict=None,
                                 peak_height_threshold=0.1,
                                 peak_distance=5.0,
                                 save_plots=True,
                                 show_plot=True,
                                 figsize=(15, 10),
                                 filename='ion_peak_analysis_manual.png',
                                 show_clay_boundaries=True,
                                 save_table=False,
                                 table_filename='ion_peaks_table.csv',
                                 print_table=True):
        """
        Flexible ion peak analysis with manual control over input data and peak positions.
        
        This method allows you to:
        1. Pass custom ion density profiles (instead of auto-calculating from trajectory)
        2. Override automatic peak finding with manual peak positions
        3. Analyze peaks with full control over the input data
        
        Parameters
        ----------
        ion_densities_dict : dict, optional
            Manual ion density data. Format: {'NA': density_array, 'CL': density_array}
            If None, uses self.results['edl_analysis']['ion_densities']
        z_centers : array_like, optional
            Z-position array corresponding to density data
            If None, uses self.results['edl_analysis']['z_centers']
        peak_positions_dict : dict, optional
            Manual peak positions for each ion. Format: {'NA': [24.5, 12.3], 'CL': [22.1]}
            If provided, overrides automatic peak finding for that ion
            If None or ion not in dict, uses automatic peak finding
        peak_height_threshold : float, default=0.1
            Minimum peak height for automatic peak finding (only used if peak_positions_dict not provided)
        peak_distance : float, default=5.0
            Minimum distance between peaks in Angstroms (for automatic finding)
        save_plots : bool, default=True
            Save plots to file
        show_plot : bool, default=True
            Display the plot interactively. Set to False to suppress plot display.
        figsize : tuple, default=(15, 10)
            Figure size for plots
        filename : str, default='ion_peak_analysis_manual.png'
            Output filename for plots
        show_clay_boundaries : bool, default=True
            Show clay surface boundaries on plots
        save_table : bool, default=False
            Save peak table to CSV file
        table_filename : str, default='ion_peaks_table.csv'
            Output filename for CSV table
        print_table : bool, default=True
            Print formatted peak table to console
        
        Returns
        -------
        dict
            Dictionary containing peak data for each ion type with keys:
            - 'peak_positions': array of z-positions of peaks
            - 'peak_densities': array of density values at peaks
            - 'peak_heights': array of peak heights
            - 'source': 'manual' or 'automatic' indicating how peaks were determined
        
        Examples
        --------
        # Example 1: Use EDL analysis results with automatic peak finding
        peaks = occ.analyze_ion_peaks_manual()
        
        # Example 2: Use EDL results but manually specify peak positions for Na
        peaks = occ.analyze_ion_peaks_manual(
            peak_positions_dict={'NA': [24.5, 18.2, 12.3]}
        )
        
        # Example 3: Provide completely custom density data
        custom_densities = {'NA': my_na_density, 'CL': my_cl_density}
        custom_z = np.linspace(-30, 30, 100)
        peaks = occ.analyze_ion_peaks_manual(
            ion_densities_dict=custom_densities,
            z_centers=custom_z
        )
        
        # Example 4: Full manual control - custom data AND custom peaks
        peaks = occ.analyze_ion_peaks_manual(
            ion_densities_dict=custom_densities,
            z_centers=custom_z,
            peak_positions_dict={'NA': [24.5], 'CL': [22.1]}
        )
        """
        
        from scipy.signal import find_peaks
        import matplotlib.pyplot as plt
        import pandas as pd
        
        # Get ion density data
        if ion_densities_dict is None or z_centers is None:
            # Calculate ion densities independently
            print("Calculating ion density profiles from trajectory...")
            
            # Get box dimensions
            self.u.trajectory[0]
            box_dims = self.u.dimensions
            if box_dims is None:
                raise ValueError("Universe has no box dimensions. Cannot calculate densities.")
            
            box_x, box_y, box_z = box_dims[:3]
            
            # Determine centering offset (same logic as EDL analysis)
            center_box = True  # Default to centering for consistency
            if center_box:
                z_offset = box_z / 2
                z_min = -box_z / 2
                z_max = box_z / 2
            else:
                z_offset = 0
                z_min = 0
                z_max = box_z
            
            # Create bins
            z_bin_width = 0.2  # Default bin width
            z_bins = np.arange(z_min, z_max + z_bin_width, z_bin_width)
            z_centers_calc = (z_bins[:-1] + z_bins[1:]) / 2
            n_bins = len(z_centers_calc)
            
            print(f"  Box: {box_x:.1f} × {box_y:.1f} × {box_z:.1f} Å")
            print(f"  Z-range: {z_min:.2f} to {z_max:.2f} Å (centered at z=0)")
            print(f"  Bin width: {z_bin_width} Å, n_bins: {n_bins}")
            
            # Initialize storage
            ion_densities_calc = {}
            for ion_name in self.ions.keys():
                ion_densities_calc[ion_name] = np.zeros(n_bins)
            
            # Calculate densities over trajectory
            n_frames = 0
            step = 1  # Analyze every frame
            
            for ts in self.u.trajectory[::step]:
                for ion_name, ion_atoms in self.ions.items():
                    if len(ion_atoms) == 0:
                        continue
                    
                    # Get ion z-positions and apply centering
                    ion_z = ion_atoms.positions[:, 2] - z_offset
                    
                    # Bin the ions
                    hist, _ = np.histogram(ion_z, bins=z_bins)
                    
                    # Convert counts to density (ions/Å³)
                    bin_volume = box_x * box_y * z_bin_width
                    density = hist / bin_volume
                    
                    # Accumulate
                    ion_densities_calc[ion_name] += density
                
                n_frames += 1
            
            # Average over frames
            for ion_name in ion_densities_calc.keys():
                ion_densities_calc[ion_name] /= n_frames
            
            print(f"  Processed {n_frames} frames")
            
            # Use calculated values
            if ion_densities_dict is None:
                ion_densities_dict = ion_densities_calc
            if z_centers is None:
                z_centers = z_centers_calc
        
        elif ion_densities_dict is None:
            # Try to get from EDL analysis results
            if 'edl_analysis' in self.results and 'ion_densities' in self.results['edl_analysis']:
                ion_densities_dict = self.results['edl_analysis']['ion_densities']
                print("Using ion densities from EDL analysis")
            else:
                raise ValueError("No ion density data available. Provide ion_densities_dict or run EDL analysis first.")
        
        # Get z_centers if still None
        if z_centers is None:
            if 'edl_analysis' in self.results and 'z_centers' in self.results['edl_analysis']:
                z_centers = self.results['edl_analysis']['z_centers']
            else:
                raise ValueError("No z_centers data available. Provide z_centers parameter.")
        
        z_centers = np.array(z_centers)
        ion_types = list(ion_densities_dict.keys())
        
        # Create subplots for each ion
        n_ions = len(ion_types)
        ncols = min(2, n_ions)
        nrows = (n_ions + ncols - 1) // ncols
        
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
        if n_ions == 1:
            axes = [axes]
        elif nrows == 1:
            axes = list(axes)
        else:
            axes = axes.flatten()
        
        # Initialize peak data storage
        peak_summary = {}
        all_peaks_data = []  # For CSV table
        
        # Get surface position for boundaries (if available)
        surface_position = None
        if 'edl_analysis' in self.results and 'surface_position' in self.results['edl_analysis']:
            surface_position = self.results['edl_analysis']['surface_position']
        
        for idx, ion_type in enumerate(ion_types):
            ax = axes[idx]
            density = np.array(ion_densities_dict[ion_type])
            
            # Plot density profile
            ax.plot(z_centers, density, 'b-', linewidth=2, label=f'{ion_type} density')
            
            # Determine peaks: manual or automatic
            if peak_positions_dict is not None and ion_type in peak_positions_dict:
                # Use manual peak positions
                manual_peak_positions = np.array(peak_positions_dict[ion_type])
                peak_positions = manual_peak_positions
                
                # Find closest z_centers indices for density values
                peak_indices = []
                for pos in manual_peak_positions:
                    idx_closest = np.argmin(np.abs(z_centers - pos))
                    peak_indices.append(idx_closest)
                peak_indices = np.array(peak_indices)
                
                peak_densities = density[peak_indices]
                peak_heights = peak_densities  # For manual, height = density value
                peak_source = 'manual'
                
                print(f"\n{ion_type}: Using {len(peak_positions)} manual peak positions")
            else:
                # Automatic peak finding
                # Debug: print density stats
                print(f"\n{ion_type} density statistics:")
                print(f"  Min: {np.min(density):.6e}, Max: {np.max(density):.6e}")
                print(f"  Mean: {np.mean(density):.6e}, Std: {np.std(density):.6e}")
                print(f"  Threshold: {peak_height_threshold:.6e}")
                print(f"  Distance: {peak_distance} Å ({int(peak_distance / np.mean(np.diff(z_centers)))} bins)")
                
                peaks_idx, properties = find_peaks(
                    density,
                    height=peak_height_threshold,
                    distance=int(peak_distance / np.mean(np.diff(z_centers)))
                )
                
                if len(peaks_idx) > 0:
                    peak_positions = z_centers[peaks_idx]
                    peak_densities = density[peaks_idx]
                    peak_heights = properties['peak_heights']
                    peak_source = 'automatic'
                    
                    print(f"  Found {len(peak_positions)} peaks automatically")
                else:
                    peak_positions = np.array([])
                    peak_densities = np.array([])
                    peak_heights = np.array([])
                    peak_source = 'automatic'
                    
                    print(f"  No peaks found (max density {np.max(density):.6e} < threshold {peak_height_threshold:.6e}?)")
            
            # Plot peaks if any exist
            if len(peak_positions) > 0:
                ax.plot(peak_positions, peak_densities, 'ro', markersize=8,
                       markeredgecolor='black', markeredgewidth=1, label='Peaks')
                
                # Annotate peaks
                for i, (pos, dens) in enumerate(zip(peak_positions, peak_densities)):
                    ax.annotate(f'P{i+1}\n{pos:.1f}Å\n{dens:.4f}',
                               xy=(pos, dens),
                               xytext=(10, 10),
                               textcoords='offset points',
                               fontsize=8,
                               bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
                    
                    # Store for table
                    all_peaks_data.append({
                        'Ion': ion_type,
                        'Peak_Number': i+1,
                        'Z_Position_A': pos,
                        'Density': dens,
                        'Height': peak_heights[i] if i < len(peak_heights) else dens,
                        'Source': peak_source
                    })
                
                # Store summary
                peak_summary[ion_type] = {
                    'peak_positions': peak_positions,
                    'peak_densities': peak_densities,
                    'peak_heights': peak_heights,
                    'source': peak_source,
                    'n_peaks': len(peak_positions)
                }
            else:
                peak_summary[ion_type] = {
                    'peak_positions': np.array([]),
                    'peak_densities': np.array([]),
                    'peak_heights': np.array([]),
                    'source': peak_source,
                    'n_peaks': 0
                }
            
            # Show clay boundaries if available
            if show_clay_boundaries and surface_position is not None:
                ax.axvline(surface_position, color='brown', linestyle='--',
                          linewidth=2, alpha=0.7, label=f'Surface ({surface_position:.1f}Å)')
            
            # Formatting
            ax.set_xlabel('Z-position (Å)', fontsize=12)
            ax.set_ylabel('Ion Density', fontsize=12)
            ax.set_title(f'{ion_type} Ion Density Profile', fontsize=14, fontweight='bold')
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for idx in range(n_ions, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"\nPeak analysis plot saved: {filename}")
        
        if show_plot:
            plt.show()
        else:
            plt.close()
        
        # Create and display table
        if len(all_peaks_data) > 0:
            df = pd.DataFrame(all_peaks_data)
            
            if print_table:
                print("\n" + "="*80)
                print("ION PEAK ANALYSIS SUMMARY")
                print("="*80)
                print(df.to_string(index=False))
                print("="*80)
            
            if save_table:
                df.to_csv(table_filename, index=False)
                print(f"\nPeak table saved: {table_filename}")
        else:
            print("\nWarning: No peaks found or specified for any ion type")
        
        # Store results for use by other methods (e.g., EDL analysis)
        self.results['ion_peak_analysis'] = peak_summary
        
        return peak_summary

    def calculate_clay_spatial_distribution_xy(self, 
                                            z_slice_centers=None,
                                            z_slice_width=2.0,
                                            xy_grid_size=0.5,
                                            mg_vdw_radius=0.72,
                                            si_vdw_radius=1.11,
                                            mg_vdw_scaling=2.0,
                                            si_vdw_scaling=1.5,
                                            step=1,
                                            max_frames=None,
                                            combine_mg_layers=True,
                                            center_box=False,
                                            save_cache=True,
                                            force_rerun=False,
                                            cache_file=None):
        """
        Calculate clay spatial distribution for contour overlay plots.
        
        This method calculates 2D density grids for Mg and Si atoms from clay layers,
        which can be used to overlay clay structure on ion distribution plots.
        
        Parameters
        ----------
        z_slice_centers : array-like, optional
            Z-positions for slice centers. If None, uses default range (-30 to 30 Å).
        z_slice_width : float, default=2.0
            Width of each z-slice (Å)
        xy_grid_size : float, default=0.5
            Grid spacing for XY plane (Å)
        mg_vdw_radius : float, default=0.72
            Base Van der Waals radius for Mg atoms (Å)
        si_vdw_radius : float, default=1.11
            Base Van der Waals radius for Si atoms (Å)
        mg_vdw_scaling : float, default=2.0
            Scaling factor for Mg VdW radius
        si_vdw_scaling : float, default=1.5
            Scaling factor for Si VdW radius
        step : int, default=1
            Frame sampling interval
        max_frames : int, optional
            Maximum number of frames to analyze
        combine_mg_layers : bool, default=True
            If True, combines Mg atoms from both clay layers in all z-slices.
        center_box : bool, default=False
            If True, centers coordinates around z=0 by subtracting box_center_z
        save_cache : bool, default=True
            Save results to cache file
        force_rerun : bool, default=False
            Force reanalysis even if cache exists
        cache_file : str, optional
            Custom cache filename. If None, auto-generates from parameters
        
        Returns
        -------
        dict
            Clay spatial distribution results with Mg and Si grids for each z-slice
            
        Example
        -------
        >>> # Calculate clay distribution for contour overlays
        >>> clay_results = analysis.calculate_clay_spatial_distribution_xy(
        ...     z_slice_centers=[-27, 27],
        ...     xy_grid_size=0.5,
        ...     mg_vdw_scaling=2.0
        ... )
        >>> 
        >>> # Use in plotting
        >>> plotter.plot_cavity_occupancy(
        ...     overlay_clay_contours=True,
        ...     clay_contour_results=clay_results
        ... )
        """
        
        # Generate cache filename if not provided
        if cache_file is None:
            z_str = 'all' if z_slice_centers is None else f"{len(z_slice_centers)}slices"
            cache_file = f".clay_spatial_xy_{z_str}_grid{xy_grid_size}_mg{mg_vdw_scaling}_si{si_vdw_scaling}_combined{combine_mg_layers}.npz"
        
        # Try to load from cache
        if not force_rerun and os.path.exists(cache_file):
            print(f"Loading clay spatial distribution from cache: {cache_file}")
            try:
                cached = np.load(cache_file, allow_pickle=True)
                
                # Reconstruct results dict
                results = {
                    'z_slice_width': float(cached['z_slice_width']),
                    'xy_grid_size': float(cached['xy_grid_size']),
                    'mg_vdw_scaling': float(cached['mg_vdw_scaling']),
                    'si_vdw_scaling': float(cached['si_vdw_scaling']),
                    'mg_vdw_radius': float(cached['mg_vdw_radius']),
                    'si_vdw_radius': float(cached['si_vdw_radius']),
                    'combine_mg_layers': bool(cached['combine_mg_layers']),
                    'z_slices': []
                }
                
                # Reconstruct z_slices
                n_slices = int(cached['n_slices'])
                for i in range(n_slices):
                    z_slice_data = {
                        'z_center': float(cached[f'z{i}_center']),
                        'x_centers': cached[f'z{i}_x_centers'],
                        'y_centers': cached[f'z{i}_y_centers'],
                        'x_edges': cached[f'z{i}_x_edges'],
                        'y_edges': cached[f'z{i}_y_edges'],
                        'mg_grid': cached[f'z{i}_mg_grid'],
                        'si_grid': cached[f'z{i}_si_grid'],
                        'combined_grid': cached[f'z{i}_combined_grid']
                    }
                    results['z_slices'].append(z_slice_data)
                
                print(f"Loaded {n_slices} z-slices from cache")
                return results
                
            except Exception as e:
                print(f"Warning: Cache loading failed: {e}")
                print(f"   Proceeding with fresh analysis...")
        
        print(f"\nClay Spatial Distribution Analysis")
        print(f"{'='*50}")
        print(f"  Grid approach: Fast vectorized operations")
        print(f"  Mg VdW scaling: {mg_vdw_scaling}x")
        print(f"  Si VdW scaling: {si_vdw_scaling}x")
        
        if combine_mg_layers:
            print(f"  Mg layer combination: ENABLED (both clay layers)")
        else:
            print(f"  Mg layer combination: DISABLED (separate by layer)")
        
        # Get clay atoms
        try:
            # Mg atoms
            mg_atoms = self.u.select_atoms(f"({self._clay_sel_str or 'resname MMT'}) and (name Mgo or name MGO)")
            print(f"Found {len(mg_atoms)} Mg atoms")
            
            # Si atoms  
            si_atoms = self.u.select_atoms(f"({self._clay_sel_str or 'resname MMT'}) and (name Si or name SI or name Sio or name SIO or name Sit or name SIT)")
            print(f"Found {len(si_atoms)} Si atoms")
            
            if len(mg_atoms) == 0 and len(si_atoms) == 0:
                print("No clay atoms found!")
                return None
                
        except Exception as e:
            print(f"Error selecting clay atoms: {e}")
            return None
        
        # Set up z-slices
        if z_slice_centers is None:
            z_slice_centers = np.arange(-30, 31, z_slice_width)
        
        print(f"Processing {len(z_slice_centers)} z-slices...")
        
        # Mg and Si parameters
        scaled_mg_radius = mg_vdw_radius * mg_vdw_scaling
        scaled_si_radius = si_vdw_radius * si_vdw_scaling
        
        # Determine frame range
        total_frames = len(self.u.trajectory)
        if max_frames is not None:
            frames_to_process = min(max_frames, total_frames)
        else:
            frames_to_process = total_frames
        
        frame_indices = range(0, frames_to_process, step)
        print(f"Processing {len(frame_indices)} frames (step={step})")
        
        # Get box dimensions from first frame
        self.u.trajectory[0]
        box_dims = self.u.dimensions
        box_x, box_y = box_dims[0], box_dims[1]
        box_center_z = box_dims[2] / 2 if center_box else 0
        
        # Create XY grid
        x_edges = np.arange(0, box_x + xy_grid_size, xy_grid_size)
        y_edges = np.arange(0, box_y + xy_grid_size, xy_grid_size)
        x_centers = (x_edges[:-1] + x_edges[1:]) / 2
        y_centers = (y_edges[:-1] + y_edges[1:]) / 2
        
        print(f"XY grid: {len(x_centers)} × {len(y_centers)} points")
        
        # Initialize results
        results = {
            'z_slices': [],
            'z_slice_width': z_slice_width,
            'xy_grid_size': xy_grid_size,
            'mg_vdw_scaling': mg_vdw_scaling,
            'si_vdw_scaling': si_vdw_scaling,
            'mg_vdw_radius': mg_vdw_radius,
            'si_vdw_radius': si_vdw_radius,
            'combine_mg_layers': combine_mg_layers
        }
        
        # Process each z-slice
        for z_idx, z_center in enumerate(z_slice_centers):
            print(f"  Processing z-slice {z_idx+1}/{len(z_slice_centers)}: z = {z_center:.1f} Å")
            
            z_slice_data = {
                'z_center': z_center,
                'x_centers': x_centers,
                'y_centers': y_centers,
                'x_edges': x_edges,
                'y_edges': y_edges,
                'mg_grid': np.zeros((len(y_centers), len(x_centers))),
                'si_grid': np.zeros((len(y_centers), len(x_centers))),
                'combined_grid': np.zeros((len(y_centers), len(x_centers)))
            }
            
            # Process frames for this z-slice
            mg_positions_all = []
            si_positions_all = []
            
            for frame_idx in frame_indices:
                self.u.trajectory[frame_idx]
                
                # Get Mg positions in this z-slice
                if len(mg_atoms) > 0:
                    mg_positions = mg_atoms.positions.copy()
                    if center_box:
                        mg_positions[:, 2] -= box_center_z
                    
                    if combine_mg_layers:
                        # Include ALL Mg atoms regardless of z-position
                        mg_in_slice = mg_positions
                    else:
                        # Filter by z-slice (layer separation)
                        z_mask = np.abs(mg_positions[:, 2] - z_center) <= (z_slice_width / 2)
                        mg_in_slice = mg_positions[z_mask]
                    
                    if len(mg_in_slice) > 0:
                        # Apply PBC
                        mg_in_slice[:, 0] = mg_in_slice[:, 0] % box_x
                        mg_in_slice[:, 1] = mg_in_slice[:, 1] % box_y
                        mg_positions_all.extend(mg_in_slice[:, :2])  # Only XY
                
                # Get Si positions in this z-slice
                if len(si_atoms) > 0:
                    si_positions = si_atoms.positions.copy()
                    if center_box:
                        si_positions[:, 2] -= box_center_z
                    
                    # Filter by z-slice
                    z_mask = np.abs(si_positions[:, 2] - z_center) <= (z_slice_width / 2)
                    si_in_slice = si_positions[z_mask]
                    
                    if len(si_in_slice) > 0:
                        # Apply PBC
                        si_in_slice[:, 0] = si_in_slice[:, 0] % box_x
                        si_in_slice[:, 1] = si_in_slice[:, 1] % box_y
                        si_positions_all.extend(si_in_slice[:, :2])  # Only XY
            
            # Create 2D histograms
            if mg_positions_all:
                mg_array = np.array(mg_positions_all)
                mg_hist, _, _ = np.histogram2d(mg_array[:, 1], mg_array[:, 0], 
                                            bins=[y_edges, x_edges])
                z_slice_data['mg_grid'] = mg_hist
                
                # Apply Gaussian smoothing based on VdW radius
                if scaled_mg_radius > 0:
                    from scipy.ndimage import gaussian_filter
                    sigma = scaled_mg_radius / xy_grid_size  # Convert to grid units
                    z_slice_data['mg_grid'] = gaussian_filter(z_slice_data['mg_grid'], sigma=sigma)
            
            if si_positions_all:
                si_array = np.array(si_positions_all)
                si_hist, _, _ = np.histogram2d(si_array[:, 1], si_array[:, 0],
                                            bins=[y_edges, x_edges])
                z_slice_data['si_grid'] = si_hist
                
                # Apply Gaussian smoothing based on VdW radius
                if scaled_si_radius > 0:
                    from scipy.ndimage import gaussian_filter
                    sigma = scaled_si_radius / xy_grid_size  # Convert to grid units
                    z_slice_data['si_grid'] = gaussian_filter(z_slice_data['si_grid'], sigma=sigma)
            
            # Create combined grid
            z_slice_data['combined_grid'] = z_slice_data['mg_grid'] * 2.0 + z_slice_data['si_grid']
            
            results['z_slices'].append(z_slice_data)
            
            print(f"    Mg grid max: {np.max(z_slice_data['mg_grid']):.2f}")
            print(f"    Si grid max: {np.max(z_slice_data['si_grid']):.2f}")
        
        print(f"Clay spatial distribution complete")
        
        # Save cache if requested
        if save_cache and cache_file:
            print(f"Saving cache to {cache_file}")
            try:
                cache_dict = {
                    'z_slice_width': z_slice_width,
                    'xy_grid_size': xy_grid_size,
                    'mg_vdw_scaling': mg_vdw_scaling,
                    'si_vdw_scaling': si_vdw_scaling,
                    'mg_vdw_radius': mg_vdw_radius,
                    'si_vdw_radius': si_vdw_radius,
                    'combine_mg_layers': combine_mg_layers,
                    'n_slices': len(results['z_slices'])
                }
                
                # Save each z-slice data
                for i, z_slice_data in enumerate(results['z_slices']):
                    cache_dict[f'z{i}_center'] = z_slice_data['z_center']
                    cache_dict[f'z{i}_x_centers'] = z_slice_data['x_centers']
                    cache_dict[f'z{i}_y_centers'] = z_slice_data['y_centers']
                    cache_dict[f'z{i}_x_edges'] = z_slice_data['x_edges']
                    cache_dict[f'z{i}_y_edges'] = z_slice_data['y_edges']
                    cache_dict[f'z{i}_mg_grid'] = z_slice_data['mg_grid']
                    cache_dict[f'z{i}_si_grid'] = z_slice_data['si_grid']
                    cache_dict[f'z{i}_combined_grid'] = z_slice_data['combined_grid']
                
                np.savez(cache_file, **cache_dict)
                print(f"   Cache saved successfully")
                
            except Exception as e:
                print(f"   Warning: Cache saving failed: {e}")
        
        return results
    
    def calculate_clay_interface_boundaries(self, n_frames_average=50):
        """
        Calculate clay interface boundaries with configurable frame averaging for cleaved clay systems.
        
        Analyzes Si and Mg atom positions across multiple frames to determine the average z-positions
        of the upper and lower clay surfaces. This is useful for understanding the clay structure
        and identifying where ions should be located relative to the clay surfaces.
        
        Parameters
        ----------
        n_frames_average : int, default=50
            Number of frames to average around frame 100 for boundary calculation.
            More frames provide more stable statistics but increase computation time.
        
        Returns
        -------
        dict or None
            Dictionary containing clay interface boundaries with keys:
            - 'system_type': Type of clay system (e.g., 'cleaved_clay')
            - 'clay_average_z_positive': Average z-position of upper clay surface (Å)
            - 'clay_average_z_negative': Average z-position of lower clay surface (Å)
            - 'si_average_z_positive': Average z-position of upper Si layer (Å)
            - 'si_average_z_negative': Average z-position of lower Si layer (Å)
            - 'mgo_average_z_positive': Average z-position of upper Mg layer (Å)
            - 'mgo_average_z_negative': Average z-position of lower Mg layer (Å)
            - 'mg_distribution': Mg distribution pattern ('split', 'upper_only', 'lower_only', 'none_found')
            - 'n_si_upper', 'n_si_lower': Number of Si atoms in each region
            - 'n_mg_upper', 'n_mg_lower': Number of Mg atoms in each region
            - 'frames_averaged': Actual number of frames used
            Returns None if clay detection fails.
        
        Examples
        --------
        >>> boundaries = analysis.calculate_clay_interface_boundaries(n_frames_average=100)
        >>> print(f"Upper clay surface at z = {boundaries['clay_average_z_positive']:.2f} Å")
        >>> print(f"Lower clay surface at z = {boundaries['clay_average_z_negative']:.2f} Å")
        """
        
        print("\nCALCULATING CLAY INTERFACE BOUNDARIES...")
        print("="*50)
        
        # Determine centering setting from cavity results if available
        center_box = False
        if 'cavity_ion_binding' in self.results:
            cavity_results = self.results['cavity_ion_binding']
            # Check metadata first (standard location)
            if 'metadata' in cavity_results:
                center_box = cavity_results['metadata'].get('center_box', False)
                print(f"Detected center_box={center_box} from cavity analysis metadata")
            # Fallback to analysis_parameters
            elif 'analysis_parameters' in cavity_results:
                center_box = cavity_results['analysis_parameters'].get('center_box', False)
                print(f"Detected center_box={center_box} from cavity analysis parameters")
            # Last resort: top-level
            elif 'center_box' in cavity_results:
                center_box = cavity_results.get('center_box', False)
                print(f"Detected center_box={center_box} from cavity analysis results")
        
        # Fallback: check if it's an instance attribute
        if not center_box and hasattr(self, 'center_box'):
            center_box = getattr(self, 'center_box', False)
            print(f"Using center_box={center_box} from instance attribute")
        
        if not center_box:
            print(f"WARNING: center_box not detected from previous analysis")
            print(f"   If your cavity analysis used center_box=True, clay boundaries may be incorrect")
        
        print(f"   Box centering: {'ENABLED (z=0 at box center)' if center_box else 'DISABLED (original coordinates)'}")
        
        original_frame = self.u.trajectory.ts.frame
        
        try:
            # COLLECT BOTH SI AND MG POSITIONS FROM MULTIPLE FRAMES
            all_si_positions = []
            all_mg_positions = []
            
            # Use frames around frame 100 (centered on frame 100)
            center_frame = min(100, len(self.u.trajectory) - 1)
            start_frame = max(0, center_frame - n_frames_average//2)
            end_frame = min(len(self.u.trajectory), center_frame + n_frames_average//2)
            
            # Ensure we have the requested number of frames (or close to it)
            actual_frames = end_frame - start_frame
            
            print(f"Frame averaging configuration:")
            print(f"   Requested frames: {n_frames_average}")
            print(f"   Center frame: {center_frame}")
            print(f"   Frame range: {start_frame} to {end_frame-1}")
            print(f"   Actual frames: {actual_frames}")
            
            for frame_idx in range(start_frame, end_frame):
                self.u.trajectory[frame_idx]
                
                # Get Si atoms (always split between upper/lower in cleaved systems)
                si_atoms = self.u.select_atoms(f"({self._clay_sel_str or 'resname MMT'}) and (name Si or name SI or name Sio or name SIO or name Sit or name SIT)")
                
                # Get Mg atoms (variable distribution between frames)
                mg_atoms = self.u.select_atoms(f"({self._clay_sel_str or 'resname MMT'}) and (name Mgo or name MGO)")
                
                if len(si_atoms) > 0:
                    si_z = si_atoms.positions[:, 2].copy()
                    
                    # Apply centering if enabled
                    if center_box:
                        si_z -= self.u.dimensions[2] / 2.0
                    
                    all_si_positions.extend(si_z)
                
                if len(mg_atoms) > 0:
                    mg_z = mg_atoms.positions[:, 2].copy()
                    
                    # Apply centering if enabled
                    if center_box:
                        mg_z -= self.u.dimensions[2] / 2.0
                    
                    all_mg_positions.extend(mg_z)
            
            # Convert to arrays
            si_positions = np.array(all_si_positions) if all_si_positions else np.array([])
            mg_positions = np.array(all_mg_positions) if all_mg_positions else np.array([])
            
            # CHECK FOR CLAY DETECTION FAILURE
            if len(si_positions) == 0 and len(mg_positions) == 0:
                print("CLAY DETECTION FAILED: No Si or Mg atoms found")
                print("   Checked atom selections:")
                print(f"   - Si: '({self._clay_sel_str or 'resname MMT'}) and (name Si or name SI or name Sio or name SIO or name Sit or name SIT)'")
                print(f"   - Mg: '({self._clay_sel_str or 'resname MMT'}) and (name Mgo or name MGO)'")
                return None
            
            print(f"Found clay atoms:")
            print(f"   Si positions analyzed: {len(si_positions)} (from {actual_frames} frames)")
            print(f"   Mg positions analyzed: {len(mg_positions)} (from {actual_frames} frames)")
            
            # ANALYZE SI ATOMS (PRIMARY REFERENCE - ALWAYS SPLIT)
            si_upper = si_positions[si_positions >= 0] if len(si_positions) > 0 else np.array([])
            si_lower = si_positions[si_positions < 0] if len(si_positions) > 0 else np.array([])
            
            # ANALYZE MG ATOMS (VARIABLE DISTRIBUTION)
            mg_upper = mg_positions[mg_positions >= 0] if len(mg_positions) > 0 else np.array([])
            mg_lower = mg_positions[mg_positions < 0] if len(mg_positions) > 0 else np.array([])
            
            # Print distribution analysis
            print(f"\nCleaved clay distribution analysis:")
            print(f"   Si atoms (always split):")
            print(f"     Upper region: {len(si_upper)} atoms")
            print(f"     Lower region: {len(si_lower)} atoms")
            print(f"   Mg atoms (variable):")
            print(f"     Upper region: {len(mg_upper)} atoms")
            print(f"     Lower region: {len(mg_lower)} atoms")
            
            # ADDITIONAL VALIDATION: Check if we have reasonable clay distribution
            if len(si_positions) > 0:
                # For cleaved clay, we should have Si in both regions
                if len(si_upper) == 0 or len(si_lower) == 0:
                    print("WARNING: Si atoms found only in one region")
                    print("   This might indicate:")
                    print("   1. Non-cleaved clay system")
                    print("   2. Unusual clay orientation")
                    print("   3. Insufficient sampling frames")
            
            # CALCULATE BOUNDARIES USING KEYS EXPECTED BY PLOTTING METHOD
            boundaries = {
                'system_type': 'cleaved_clay',
                'si_distribution': 'always_split',
                'mg_distribution': 'variable'
            }
            
            # Overall clay boundaries (using Si as primary reference)
            boundaries['clay_average_z_positive'] = np.mean(si_upper) if len(si_upper) > 0 else None
            boundaries['clay_average_z_negative'] = np.mean(si_lower) if len(si_lower) > 0 else None
            
            # Si layer boundaries (same as clay for cleaved systems)
            boundaries['si_average_z_positive'] = boundaries['clay_average_z_positive']
            boundaries['si_average_z_negative'] = boundaries['clay_average_z_negative']
            
            # Mg layer boundaries (supplementary information)
            boundaries['mgo_average_z_positive'] = np.mean(mg_upper) if len(mg_upper) > 0 else None
            boundaries['mgo_average_z_negative'] = np.mean(mg_lower) if len(mg_lower) > 0 else None
            
            # Additional boundaries for compatibility with plotting method
            boundaries['upper_clay_avg'] = boundaries['clay_average_z_positive']  # Alias
            boundaries['lower_clay_avg'] = boundaries['clay_average_z_negative']  # Alias
            boundaries['upper_si_above'] = boundaries['si_average_z_positive']    # Alias
            boundaries['lower_si_below'] = boundaries['si_average_z_negative']    # Alias
            boundaries['upper_mgo'] = boundaries['mgo_average_z_positive']        # Alias
            boundaries['lower_mgo'] = boundaries['mgo_average_z_negative']        # Alias
            
            # Min/max boundaries for each region
            boundaries['clay_min_z_positive'] = np.min(si_upper) if len(si_upper) > 0 else None
            boundaries['clay_max_z_positive'] = np.max(si_upper) if len(si_upper) > 0 else None
            boundaries['clay_min_z_negative'] = np.min(si_lower) if len(si_lower) > 0 else None
            boundaries['clay_max_z_negative'] = np.max(si_lower) if len(si_lower) > 0 else None
            
            # Mg distribution characterization
            if len(mg_upper) > 0 and len(mg_lower) > 0:
                boundaries['mg_distribution'] = 'split'
            elif len(mg_upper) > 0:
                boundaries['mg_distribution'] = 'upper_only'
            elif len(mg_lower) > 0:
                boundaries['mg_distribution'] = 'lower_only'
            else:
                boundaries['mg_distribution'] = 'none_found'
            
            # Store additional statistics
            boundaries['n_si_upper'] = len(si_upper)
            boundaries['n_si_lower'] = len(si_lower)
            boundaries['n_mg_upper'] = len(mg_upper)
            boundaries['n_mg_lower'] = len(mg_lower)
            boundaries['n_si_atoms'] = len(si_positions)
            boundaries['n_mgo_atoms'] = len(mg_positions)
            boundaries['n_total_clay_atoms'] = len(si_positions) + len(mg_positions)
            boundaries['frames_averaged'] = actual_frames
            boundaries['n_frames_requested'] = n_frames_average
            boundaries['center_frame'] = center_frame
            
            # Store in results
            self.results['clay_interface_boundaries'] = boundaries
            
            # Print summary with proper handling of None values
            print(f"\nCLAY INTERFACE BOUNDARIES SUMMARY:")
            print(f"   System type: Cleaved clay (Si always split)")
            print(f"   Upper region (z > 0):")
            print(f"     Si layer average:     {boundaries['si_average_z_positive']:.2f} Å" if boundaries['si_average_z_positive'] is not None else "     Si layer average:     No Si atoms found")
            print(f"     Mg layer average:     {boundaries['mgo_average_z_positive']:.2f} Å" if boundaries['mgo_average_z_positive'] is not None else "     Mg layer average:     No Mg atoms found")
            print(f"     Overall clay average: {boundaries['clay_average_z_positive']:.2f} Å" if boundaries['clay_average_z_positive'] is not None else "     Overall clay average: No atoms found")
            print(f"   Lower region (z < 0):")
            print(f"     Si layer average:     {boundaries['si_average_z_negative']:.2f} Å" if boundaries['si_average_z_negative'] is not None else "     Si layer average:     No Si atoms found")
            print(f"     Mg layer average:     {boundaries['mgo_average_z_negative']:.2f} Å" if boundaries['mgo_average_z_negative'] is not None else "     Mg layer average:     No Mg atoms found")
            print(f"     Overall clay average: {boundaries['clay_average_z_negative']:.2f} Å" if boundaries['clay_average_z_negative'] is not None else "     Overall clay average: No atoms found")
            print(f"   Mg distribution: {boundaries['mg_distribution']}")
            print(f"   Frame averaging: {actual_frames} frames (requested: {n_frames_average})")
            print(f"Clay interface boundaries calculation completed!")
            
            return boundaries
            
        except Exception as e:
            print(f"CLAY DETECTION FAILED: {e}")
            print("   Error occurred during clay boundary calculation")
            import traceback
            traceback.print_exc()
            return None
            
        finally:
            # Restore original frame
            self.u.trajectory[original_frame]
