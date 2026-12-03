#!/usr/bin/env python3
"""
ClayDrugEnergyDecomposition: Parse and analyze GROMACS energy group decomposition data.

This module provides tools to analyze drug-clay adsorption energies from GROMACS
umbrella sampling simulations with energy group decomposition. It parses the
Data_drugs_energy_groups.xlsx file containing Coulomb (Q) and Lennard-Jones (LJ)
interaction energies as a function of drug-clay distance and various cutoff radii.

Key Features:
- Parse hierarchical Excel structure with metadata and energy data
- Extract Q (Coulomb electrostatic) and LJ (van der Waals) contributions
- Analyze multiple systems (NoSalt, NaCl, KCl, CaCl2, MgCl2)
- Compare cutoff sensitivity (r = 0.8 to 1.5 nm)
- Distance-resolved energy profiles
- Integration for binding energy calculations

Data Structure:
- Row 1-2: Metadata (pull groups, systems)
- Row 6: Column headers (Energy, Group, Cut-off, distance bins...)
- Rows 7+: Energy data with repeating pattern:
    * 6 energy types: Q, LJ, Total, Total (Abs), Relative Q (%), Relative LJ (%)
    * 8 cutoffs per type: r 0.8, r 0.9, r 0.10, r 0.11, r 0.12, r 0.13, r 0.14, r 0.15
- Distance bins: 1 nm to ~78 nm (columns 10+)

Units:
- All energies in kJ/mol (GROMACS default)
- Distance bins in nm
- C6-only LJ potential (C12_mixed=0 for cross-interactions)

Usage Example:
    >>> from ClayDrugEnergyDecomposition import ClayDrugEnergyDecomposition
    >>> 
    >>> # Load data
    >>> decomp = ClayDrugEnergyDecomposition(
    ...     excel_path='Data_drugs_energy_groups.xlsx',
    ...     sheet_name='Data'
    ... )
    >>> 
    >>> # Extract Coulomb energy for NoSalt system at r=0.8 cutoff
    >>> dist, q_energy = decomp.get_coulomb_energy(
    ...     system='No Salt',
    ...     cutoff='r 0.8',
    ...     interaction_group='PULL1-MMT'
    ... )
    >>> 
    >>> # Extract LJ energy (C6 attraction only)
    >>> dist, lj_energy = decomp.get_lj_energy(
    ...     system='No Salt',
    ...     cutoff='r 0.8',
    ...     interaction_group='PULL1-MMT'
    ... )
    >>> 
    >>> # Get total adsorption energy profile
    >>> dist, total_energy = decomp.get_total_energy(
    ...     system='No Salt',
    ...     cutoff='r 0.8',
    ...     interaction_group='PULL1-MMT'
    ... )
    >>> 
    >>> # Compare multiple cutoffs
    >>> cutoffs = ['r 0.8', 'r 0.10', 'r 0.12', 'r 0.15']
    >>> for cutoff in cutoffs:
    ...     dist, energy = decomp.get_total_energy('No Salt', cutoff, 'PULL1-MMT')
    ...     print(f"{cutoff}: min energy = {energy.min():.2f} kJ/mol")

Author: Generated for clay-drug adsorption analysis
Date: 2025
"""

import numpy as np
_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # np.trapz was removed in NumPy 2.4
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Union

# Boltzmann constant in kJ mol⁻¹ K⁻¹
K_B = 8.314462618e-3


class ClayDrugEnergyDecomposition:
    """
    Parse and analyze GROMACS energy group decomposition data from umbrella sampling.
    
    This class handles the hierarchical Excel file structure containing Coulomb and
    Lennard-Jones interaction energies between drug molecules and clay surfaces as a
    function of distance and cutoff radius.
    
    Parameters
    ----------
    excel_path : str or Path
        Path to the Excel file (Data_drugs_energy_groups.xlsx)
    sheet_name : str, optional
        Name of the sheet to load (default: 'Data')
    verbose : bool, optional
        Print diagnostic information during parsing (default: True)
    
    Attributes
    ----------
    df : pandas.DataFrame
        Raw DataFrame loaded from Excel
    metadata : dict
        Parsed metadata including systems, pull groups, and cutoffs
    distance_bins : numpy.ndarray
        Distance bins in nm (from column headers)
    energy_types : list
        Available energy types ['Q', 'LJ', 'Total', 'Total (Abs)', 'Relative Q (%)', 'Relative LJ (%)']
    cutoff_values : list
        Available cutoff radii ['r 0.8', 'r 0.9', ..., 'r 0.15']
    interaction_groups : list
        Available interaction groups (e.g., ['PULL1-MMT', 'PULL1-Water', ...])
    
    Methods
    -------
    get_coulomb_energy(system, cutoff, interaction_group)
        Extract Coulomb (Q) energy profile
    get_lj_energy(system, cutoff, interaction_group)
        Extract Lennard-Jones (LJ) energy profile
    get_total_energy(system, cutoff, interaction_group)
        Extract total (Q + LJ) energy profile
    integrate_energy(distance, energy, r_min, r_max)
        Integrate energy over distance range
    plot_energy_profile(...)
        Plot energy vs distance
    """
    
    def __init__(
        self,
        excel_path: Union[str, Path],
        sheet_name: str = 'Data',
        verbose: bool = True
    ):
        """
        Initialize ClayDrugEnergyDecomposition parser.
        
        Parameters
        ----------
        excel_path : str or Path
            Path to Data_drugs_energy_groups.xlsx
        sheet_name : str, optional
            Sheet name to parse (default: 'Data')
        verbose : bool, optional
            Print diagnostic messages (default: True)
        """
        self.excel_path = Path(excel_path)
        self.sheet_name = sheet_name
        self.verbose = verbose
        
        # Verify file exists
        if not self.excel_path.exists():
            raise FileNotFoundError(f"Excel file not found: {self.excel_path}")
        
        # Load data
        if self.verbose:
            print(f"Loading {self.excel_path.name}, sheet='{sheet_name}'...")
        
        self.df = pd.read_excel(self.excel_path, sheet_name=sheet_name, header=None)
        
        if self.verbose:
            print(f"  Loaded shape: {self.df.shape}")
        
        # Parse structure
        self._parse_metadata()
        self._parse_distance_bins()
        self._parse_energy_types()
        self._parse_cutoffs()
        self._parse_interaction_groups()
        
        if self.verbose:
            print(f"  Energy types: {len(self.energy_types)}")
            print(f"  Cutoff values: {len(self.cutoff_values)}")
            print(f"  Interaction groups: {len(self.interaction_groups)}")
            print(f"  Distance bins: {len(self.distance_bins)}")
            print("Initialization complete.")
    
    def _parse_metadata(self):
        """Parse metadata from rows 1-2 (pull groups and systems)."""
        self.metadata = {
            'pull_groups': [],
            'systems': [],
            'column_map': {}  # Maps (system, pull_group) -> column indices
        }
        
        # Scan row 1 (pull groups) and row 2 (systems)
        for col in range(self.df.shape[1]):
            pull = self.df.iloc[0, col] if col < self.df.shape[1] else None
            system_row1 = self.df.iloc[1, col] if col < self.df.shape[1] else None
            system_row2 = self.df.iloc[2, col] if col < self.df.shape[1] else None
            
            # Pull group appears in row 1, system in row 2
            if pd.notna(system_row1) and str(system_row1) not in ['nan', 'System']:
                if system_row1 not in self.metadata['pull_groups']:
                    self.metadata['pull_groups'].append(system_row1)
            
            if pd.notna(system_row2) and str(system_row2) not in ['nan', 'System']:
                if system_row2 not in self.metadata['systems']:
                    self.metadata['systems'].append(system_row2)
    
    def _parse_distance_bins(self):
        """Parse distance bins from row 6 (column headers)."""
        # Row 6 contains headers: Energy, Group, Cut-off, then distance bins
        # Distance bins start at column 10
        header_row = 6
        distance_start_col = 10
        
        bins = []
        for col in range(distance_start_col, self.df.shape[1]):
            val = self.df.iloc[header_row, col]
            if pd.notna(val):
                try:
                    bins.append(float(val))
                except (ValueError, TypeError):
                    # Stop at first non-numeric value
                    break
        
        self.distance_bins = np.array(bins)
    
    def _parse_energy_types(self):
        """Parse available energy types from data rows."""
        energy_types_found = []
        for row in range(7, min(100, self.df.shape[0])):  # Check first 100 rows
            etype = self.df.iloc[row, 7]  # Column 7 is Energy
            if pd.notna(etype) and etype not in energy_types_found:
                energy_types_found.append(etype)
        
        # Expected order
        self.energy_types = ['Q', 'LJ', 'Total', 'Total (Abs)', 'Relative Q (%)', 'Relative LJ (%)']
        
        # Verify all were found
        for etype in self.energy_types:
            if etype not in energy_types_found:
                if self.verbose:
                    print(f"  Warning: Energy type '{etype}' not found in data")
    
    def _parse_cutoffs(self):
        """Parse available cutoff values."""
        cutoffs_found = set()
        for row in range(7, min(200, self.df.shape[0])):  # Check first 200 rows
            cutoff = self.df.iloc[row, 9]  # Column 9 is Cut-off
            if pd.notna(cutoff) and isinstance(cutoff, str) and cutoff.startswith('r '):
                cutoffs_found.add(cutoff)
        
        self.cutoff_values = sorted(cutoffs_found, key=lambda x: float(x.split()[1]))
    
    def _parse_interaction_groups(self):
        """Parse available interaction groups (e.g., PULL1-MMT, PULL1-Water)."""
        groups_found = set()
        for row in range(7, self.df.shape[0]):
            group = self.df.iloc[row, 8]  # Column 8 is Group
            if pd.notna(group) and isinstance(group, str):
                groups_found.add(group)
        
        self.interaction_groups = sorted(groups_found)
    
    def _find_energy_row(
        self,
        energy_type: str,
        cutoff: str,
        interaction_group: str
    ) -> Optional[int]:
        """
        Find row index for specified energy type, cutoff, and interaction group.
        
        The data is organized with:
        - First row: Energy type label + first cutoff (r 0.8)
        - Next 7 rows: Continuation rows (NaN in energy/group) with remaining cutoffs
        
        Parameters
        ----------
        energy_type : str
            Energy type ('Q', 'LJ', 'Total', etc.')
        cutoff : str
            Cutoff radius (e.g., 'r 0.8')
        interaction_group : str
            Interaction group (e.g., 'PULL1-MMT')
        
        Returns
        -------
        int or None
            Row index if found, None otherwise
        """
        # Find base row (has energy type label and interaction group)
        base_row = None
        for row in range(7, self.df.shape[0]):
            row_energy = self.df.iloc[row, 7]  # Column 7: Energy
            row_group = self.df.iloc[row, 8]   # Column 8: Group
            
            if row_energy == energy_type and row_group == interaction_group:
                base_row = row
                break
        
        if base_row is None:
            return None
        
        # Now search forward from base row for the specified cutoff
        # Check base row first (should have r 0.8)
        for offset in range(8):  # 8 cutoffs total
            check_row = base_row + offset
            if check_row >= self.df.shape[0]:
                break
            
            row_cutoff = self.df.iloc[check_row, 9]  # Column 9: Cut-off
            if row_cutoff == cutoff:
                return check_row
        
        return None
    
    def _extract_energy_profile(
        self,
        energy_type: str,
        cutoff: str,
        interaction_group: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract energy profile for specified parameters.
        
        Parameters
        ----------
        energy_type : str
            Energy type ('Q', 'LJ', 'Total', etc.)
        cutoff : str
            Cutoff radius (e.g., 'r 0.8')
        interaction_group : str
            Interaction group (e.g., 'PULL1-MMT')
        
        Returns
        -------
        distance : numpy.ndarray
            Distance bins in nm
        energy : numpy.ndarray
            Energy values in kJ/mol
        """
        row_idx = self._find_energy_row(energy_type, cutoff, interaction_group)
        
        if row_idx is None:
            raise ValueError(
                f"Could not find data for: energy_type='{energy_type}', "
                f"cutoff='{cutoff}', interaction_group='{interaction_group}'"
            )
        
        # Extract energy values from columns 10 onwards (distance bins)
        energy_values = []
        for col in range(10, 10 + len(self.distance_bins)):
            val = self.df.iloc[row_idx, col]
            if pd.notna(val):
                energy_values.append(float(val))
            else:
                energy_values.append(np.nan)
        
        energy = np.array(energy_values)
        
        return self.distance_bins[:len(energy)], energy
    
    def get_coulomb_energy(
        self,
        system: Optional[str] = None,
        cutoff: str = 'r 0.8',
        interaction_group: str = 'PULL1-MMT'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract Coulomb (electrostatic) energy profile.
        
        Parameters
        ----------
        system : str, optional
            System type (e.g., 'No Salt', '0.5 M NaCl'). Currently not implemented
            in column filtering - returns data for first available block.
        cutoff : str, optional
            Cutoff radius (default: 'r 0.8')
        interaction_group : str, optional
            Interaction group (default: 'PULL1-MMT')
        
        Returns
        -------
        distance : numpy.ndarray
            Distance bins in nm
        energy : numpy.ndarray
            Coulomb energy in kJ/mol
        """
        return self._extract_energy_profile('Q', cutoff, interaction_group)
    
    def get_lj_energy(
        self,
        system: Optional[str] = None,
        cutoff: str = 'r 0.8',
        interaction_group: str = 'PULL1-MMT'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract Lennard-Jones (van der Waals) energy profile.
        
        Note: With C12_mixed=0, this represents only the C6 (attraction) term
        for cross-interactions in the adsorption analysis.
        
        Parameters
        ----------
        system : str, optional
            System type (e.g., 'No Salt', '0.5 M NaCl'). Currently not implemented
            in column filtering - returns data for first available block.
        cutoff : str, optional
            Cutoff radius (default: 'r 0.8')
        interaction_group : str, optional
            Interaction group (default: 'PULL1-MMT')
        
        Returns
        -------
        distance : numpy.ndarray
            Distance bins in nm
        energy : numpy.ndarray
            LJ energy in kJ/mol (C6 attraction only for cross-interactions)
        """
        return self._extract_energy_profile('LJ', cutoff, interaction_group)
    
    def get_total_energy(
        self,
        system: Optional[str] = None,
        cutoff: str = 'r 0.8',
        interaction_group: str = 'PULL1-MMT'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract total (Q + LJ) energy profile.
        
        Parameters
        ----------
        system : str, optional
            System type (e.g., 'No Salt', '0.5 M NaCl'). Currently not implemented
            in column filtering - returns data for first available block.
        cutoff : str, optional
            Cutoff radius (default: 'r 0.8')
        interaction_group : str, optional
            Interaction group (default: 'PULL1-MMT')
        
        Returns
        -------
        distance : numpy.ndarray
            Distance bins in nm
        energy : numpy.ndarray
            Total energy in kJ/mol
        """
        return self._extract_energy_profile('Total', cutoff, interaction_group)
    
    def integrate_energy(
        self,
        distance: np.ndarray,
        energy: np.ndarray,
        r_min: float,
        r_max: float
    ) -> float:
        """
        Integrate energy profile over specified distance range.
        
        Uses trapezoidal rule for integration.
        
        Parameters
        ----------
        distance : numpy.ndarray
            Distance bins in nm
        energy : numpy.ndarray
            Energy values in kJ/mol
        r_min : float
            Minimum distance for integration (nm)
        r_max : float
            Maximum distance for integration (nm)
        
        Returns
        -------
        float
            Integrated energy in kJ/mol·nm
        """
        # Filter to integration range
        mask = (distance >= r_min) & (distance <= r_max) & ~np.isnan(energy)
        r_int = distance[mask]
        e_int = energy[mask]
        
        if len(r_int) < 2:
            raise ValueError(f"Insufficient data points in range [{r_min}, {r_max}]")
        
        # Trapezoidal integration
        integral = _trapezoid(e_int, r_int)
        
        return integral
    
    def __repr__(self):
        """String representation."""
        return (
            f"ClayDrugEnergyDecomposition(\n"
            f"  file='{self.excel_path.name}',\n"
            f"  sheet='{self.sheet_name}',\n"
            f"  shape={self.df.shape},\n"
            f"  energy_types={len(self.energy_types)},\n"
            f"  cutoffs={len(self.cutoff_values)},\n"
            f"  groups={len(self.interaction_groups)},\n"
            f"  distance_bins={len(self.distance_bins)}\n"
            f")"
        )
