import subprocess
import os
import re
import json
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import pandas as pd

try:
    import py3Dmol
    HAS_PY3DMOL = True
except ImportError:
    HAS_PY3DMOL = False

try:
    import nglview
    HAS_NGLVIEW = True
except ImportError:
    HAS_NGLVIEW = False

try:
    from IPython.display import display, HTML
    HAS_IPYTHON = True
except ImportError:
    HAS_IPYTHON = False

class VMDMoleculeRenderer:
    '''
    Render molecular structures from VMD with bounding boxes and dimension reporting.

    This class automates the discovery of molecule files, generation of VMD TCL scripts,
    rendering with bounding boxes, and extraction of molecular dimensions.
    '''

    def __init__(self, base_dir: str, replicate_num: int = 1, subfolder: str = "EM", output_dir: Optional[str] = None):
        '''
        Initialize VMDMoleculeRenderer.

        Parameters
        ----------
        base_dir : str
            Base directory containing replicate folders (e.g., FEP_replicates/vacuum)
        replicate_num : int, optional
            Which replicate to process (1, 2, or 3). Default is 1.
        subfolder : str, optional
            Subfolder to search within compound directories (e.g., "EM", "MMT_clayff"). Default is "EM".
        output_dir : str, optional
            Directory to save rendered images and output. If None, creates molecule_renders in base_dir.
        '''
        self.base_dir = Path(base_dir)
        self.replicate_num = replicate_num
        self.subfolder = subfolder

        if output_dir is None:
            self.output_dir = self.base_dir / "molecule_renders"
        else:
            self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.molecules = []
        self.results = []
        self.dimensions = {}
        self.box_tcl_path = self.output_dir / "box_molecule.tcl"

        # Rotation angles (degrees) - can be adjusted by user
        self.rotation_x = 45
        self.rotation_y = 45
        self.rotation_z = 45

        # Bounding box color - can be adjusted by user
        self.box_color = "white"

        # Zoom factor after "scale to fit all" - 1.0 means no extra zoom, >1.0 zooms in (may clip edge atoms)
        self.zoom_factor = 1.0

        # Molecule rendering parameters
        self.drawing_method = "Licorice"  # VMD drawing method (Licorice, CPK, VDW, Lines, Bonds, etc.)
        self.coloring_method = "Name"     # VMD coloring method (Name, Element, Type, ResName, etc.)
        self.bond_radius = 0.3            # Bond radius for methods like Licorice (default 0.3, VMD default is 0.5)
        
        # Label parameters
        self.label_size = 1.0   # Text size for dimension labels
        self.label_thickness = 1  # Text thickness for dimension labels

        # Auto-crop margin (pixels) kept around the molecule when cropping rendered PNGs
        self.crop_margin = 20

        # Create box_molecule.tcl on initialization
        self._create_box_molecule_tcl()

    def _create_box_molecule_tcl(self):
        '''Create the box_molecule.tcl helper script in output directory.'''
        box_molecule_code = '''## Enhanced box_molecule function with dimension labels
proc box_molecule {args} {
    # Delete any existing box first
    delete_box

    # Parse arguments (default: molid=top, seltext="all")
    set molid top
    set seltext "all"
    set color red
    set thickness 1
    set show_labels 1
    set label_size 1.0
    set label_thickness 1

    # Handle different argument combinations
    # Args: molid seltext color thickness show_labels label_size label_thickness
    if {[llength $args] >= 1} {
        set molid [lindex $args 0]
        if {[llength $args] >= 2} {
            set seltext [lindex $args 1]
            if {[llength $args] >= 3} {
                set color [lindex $args 2]
                if {[llength $args] >= 4} {
                    set thickness [lindex $args 3]
                    if {[llength $args] >= 5} {
                        set show_labels [lindex $args 4]
                        if {[llength $args] >= 6} {
                            set label_size [lindex $args 5]
                            if {[llength $args] >= 7} {
                                set label_thickness [lindex $args 6]
                            }
                        }
                    }
                }
            }
        }
    }

    # Get the min/max coordinates using measure minmax (more robust)
    set sel [atomselect $molid $seltext]
    if {[$sel num] == 0} {
        $sel delete
        error "Selection '$seltext' contains no atoms"
        return
    }

    # Use measure minmax for accurate bounding box
    lassign [measure minmax $sel] mincoord maxcoord
    lassign $mincoord minx miny minz
    lassign $maxcoord maxx maxy maxz
    
    $sel delete

    # Calculate dimensions
    set lengthx [expr {$maxx - $minx}]
    set lengthy [expr {$maxy - $miny}]
    set lengthz [expr {$maxz - $minz}]

    puts "BOX_DIMENSIONS: X=$lengthx Y=$lengthy Z=$lengthz"
    puts "BOX_VOLUME: [expr {$lengthx * $lengthy * $lengthz}]"

    # Draw the box with specified style - use Opaque material to avoid Tachyon shading artifacts
    draw material Opaque
    draw color $color

    # Store line IDs for later deletion
    lappend ::box_lines [draw line "$minx $miny $minz" "$maxx $miny $minz" width $thickness]
    lappend ::box_lines [draw line "$minx $miny $minz" "$minx $maxy $minz" width $thickness]
    lappend ::box_lines [draw line "$minx $miny $minz" "$minx $miny $maxz" width $thickness]

    lappend ::box_lines [draw line "$maxx $miny $minz" "$maxx $maxy $minz" width $thickness]
    lappend ::box_lines [draw line "$maxx $miny $minz" "$maxx $miny $maxz" width $thickness]

    lappend ::box_lines [draw line "$minx $maxy $minz" "$maxx $maxy $minz" width $thickness]
    lappend ::box_lines [draw line "$minx $maxy $minz" "$minx $maxy $maxz" width $thickness]

    lappend ::box_lines [draw line "$minx $miny $maxz" "$maxx $miny $maxz" width $thickness]
    lappend ::box_lines [draw line "$minx $miny $maxz" "$minx $maxy $maxz" width $thickness]

    lappend ::box_lines [draw line "$maxx $maxy $maxz" "$maxx $maxy $minz" width $thickness]
    lappend ::box_lines [draw line "$maxx $maxy $maxz" "$minx $maxy $maxz" width $thickness]
    lappend ::box_lines [draw line "$maxx $maxy $maxz" "$maxx $miny $maxz" width $thickness]

    # Add dimension labels only if requested
    if {$show_labels} {
        # Add dimension labels at midpoints of edges (no special characters for VMD compatibility)
        set labelx [format "X: %.2f A" $lengthx]
        set labely [format "Y: %.2f A" $lengthy]
        set labelz [format "Z: %.2f A" $lengthz]
        
        # Calculate midpoints
        set midx [expr {($minx + $maxx) / 2.0}]
        set midy [expr {($miny + $maxy) / 2.0}]
        set midz [expr {($minz + $maxz) / 2.0}]
        
        # Offset for text positioning (slightly outside the box)
        set offset 1.5
        
        # X dimension label (bottom front edge) - use list format for coordinates
        set text_pos_x [list $midx [expr {$miny - $offset}] $minz]
        lappend ::box_lines [draw text $text_pos_x $labelx size $label_size thickness $label_thickness]
        
        # Y dimension label (left front edge)  
        set text_pos_y [list [expr {$minx - $offset}] $midy $minz]
        lappend ::box_lines [draw text $text_pos_y $labely size $label_size thickness $label_thickness]
        
        # Z dimension label (left bottom edge)
        set text_pos_z [list [expr {$minx - $offset}] $miny $midz]
        lappend ::box_lines [draw text $text_pos_z $labelz size $label_size thickness $label_thickness]
    }

    return [list [list $minx $miny $minz] [list $maxx $maxy $maxz]]
}

set ::box_lines {}
proc delete_box {} {
    foreach line $::box_lines {
        catch {draw delete $line}
    }
    set ::box_lines {}
}
'''
        with open(self.box_tcl_path, 'w') as f:
            f.write(box_molecule_code)

    def find_molecule_files(self) -> List[Tuple[str, str]]:
        '''
        Discover all preem.gro files in the specified replicate and subfolder.

        Returns
        -------
        List[Tuple[str, str]]
            List of tuples: (compound_name, full_path_to_gro)
        '''
        molecules = []
        replicate_dir = self.base_dir / f"Fep_neutral_vacuum_replicate_{self.replicate_num}"

        if not replicate_dir.exists():
            print(f"ERROR: Replicate {self.replicate_num} directory not found: {replicate_dir}")
            return molecules

        # Walk through compound folders
        for compound_folder in replicate_dir.iterdir():
            if not compound_folder.is_dir():
                continue

            # Look in the specified subfolder
            target_path = compound_folder / self.subfolder
            gro_file = target_path / "preem.gro"

            if gro_file.exists():
                compound_name = compound_folder.name.split("_")[0]
                molecules.append((compound_name, str(gro_file)))

        molecules.sort(key=lambda x: x[0])
        self.molecules = molecules
        return molecules

    def generate_vmd_tcl_script(self, gro_file: str, output_png: str, compound_name: str, show_dimension_labels: bool = True, transparent_png: bool = False, drawing_method: Optional[str] = None, coloring_method: Optional[str] = None, bond_radius: Optional[float] = None, label_size: Optional[float] = None, label_thickness: Optional[int] = None, selection: str = "all", draw_box: bool = True) -> str:
        '''
        Generate TCL script for VMD to render molecule with bounding box.

        Parameters
        ----------
        gro_file : str
            Path to the .gro file
        output_png : str
            Path where PNG should be saved
        compound_name : str
            Name of the compound (for logging)
        show_dimension_labels : bool, optional
            Whether to show dimension labels on the bounding box (default: True)
        transparent_png : bool, optional
            If True, use black background for PNG transparency. If False, use white background (default: False)
        drawing_method : str, optional
            VMD drawing method: Licorice, CPK, VDW, Lines, Bonds, etc. (default: use self.drawing_method)
        coloring_method : str, optional
            VMD coloring method: Name, Element, Type, ResName, etc. (default: use self.coloring_method)
        bond_radius : float, optional
            Radius for Licorice bonds (default: use self.bond_radius)
        label_size : float, optional
            Size of dimension labels (default: use self.label_size)
        label_thickness : int, optional
            Thickness of dimension labels (default: use self.label_thickness)
        selection : str, optional
            VMD atom selection (default: "all"). Use "resname api" to select only drug molecule.
        draw_box : bool, optional
            Whether to draw the bounding box around the selection (default: True)

        Returns
        -------
        str
            TCL script content
        '''
        rotation_x = self.rotation_x
        rotation_y = self.rotation_y
        rotation_z = self.rotation_z
        box_color = self.box_color
        zoom_factor = self.zoom_factor
        label_flag = 1 if show_dimension_labels else 0
        background_color = "black" if transparent_png else "white"
        
        # Use provided parameters or fall back to instance defaults
        draw_method = drawing_method if drawing_method is not None else self.drawing_method
        color_method = coloring_method if coloring_method is not None else self.coloring_method
        bond_r = bond_radius if bond_radius is not None else self.bond_radius
        lbl_size = label_size if label_size is not None else self.label_size
        lbl_thick = label_thickness if label_thickness is not None else self.label_thickness

        # Conditional zoom line - only if zoom_factor != 1.0
        zoom_line = f"scale by {zoom_factor}" if zoom_factor != 1.0 else "# No extra zoom applied"

        # Conditional bounding box line
        if draw_box:
            box_line = f'box_molecule $molid "{selection}" {box_color} 2 {label_flag} {lbl_size} {lbl_thick}'
        else:
            box_line = "# Bounding box disabled (draw_box=False)"

        tcl_script = f"""#!/usr/bin/env tclsh
# Load box_molecule procedure
source {self.box_tcl_path}

# VMD rendering script for {compound_name}

# Load molecule
mol new {gro_file} type gro
set molid [molinfo top]

# Clear default representation
mol delrep 0 $molid

# Add representation with chosen drawing and coloring methods
mol addrep $molid
mol modselect 0 $molid "{selection}"
mol modstyle 0 $molid {draw_method} {bond_r} 16 16
mol modcolor 0 $molid {color_method}

# Set display parameters
display projection Orthographic
display depthcue off
display shadows off
display ambientocclusion off
display backgroundgradient off
color Display Background {background_color}

# Center and zoom tightly to molecule
display resetview
translate to center
scale to fit all
{zoom_line}
molinfo top set center_matrix [molinfo top get center_matrix]

# Measure dimensions to determine longest axis
set sel_all [atomselect $molid "all"]
lassign [measure minmax $sel_all] min_coords max_coords
$sel_all delete
lassign $min_coords minx miny minz
lassign $max_coords maxx maxy maxz
set dimx [expr {{$maxx - $minx}}]
set dimy [expr {{$maxy - $miny}}]
set dimz [expr {{$maxz - $minz}}]

# Auto-orient: rotate so longest dimension is horizontal (X-axis in view)
if {{$dimy > $dimx && $dimy > $dimz}} {{
    # Y is longest - rotate 90 deg around Z to make Y horizontal
    rotate z by 90
}} elseif {{$dimz > $dimx && $dimz > $dimy}} {{
    # Z is longest - rotate 90 deg around Y to make Z horizontal  
    rotate y by 90
}}

# Apply user custom rotations on top of auto-orientation
rotate x by {rotation_x}
rotate y by {rotation_y}
rotate z by {rotation_z}

# Draw bounding box around selection (with label size and thickness)
{box_line}

# Render using Tachyon
render Tachyon {output_png}

# Print completion message
puts "RENDER_COMPLETE"

# Exit VMD
quit
"""
        return tcl_script

    def render_molecule_with_vmd(self, compound_name: str, gro_file: str, output_png: str, show_dimension_labels: bool = True, transparent_png: bool = False, drawing_method: Optional[str] = None, coloring_method: Optional[str] = None, bond_radius: Optional[float] = None, label_size: Optional[float] = None, label_thickness: Optional[int] = None, selection: str = "all", draw_box: bool = True, auto_crop: bool = True) -> Tuple[bool, Dict, Optional[str]]:
        '''
        Launch VMD to render molecule with bounding box, then convert to PNG.

        Workflow:
        1. Generate Tachyon script with bounding box
        2. Render Tachyon script to PNG with tachyon_MACOSXX86_64
        3. Convert to PNG with optional transparency (only if transparent_png=True)

        Parameters
        ----------
        compound_name : str
            Name of the compound
        gro_file : str
            Path to .gro file
        output_png : str
            Path where PNG should be saved
        show_dimension_labels : bool, optional
            Whether to show dimension labels on the bounding box (default: True)
        transparent_png : bool, optional
            If True, convert black background to transparent. If False, keep white background (default: False)
        drawing_method : str, optional
            VMD drawing method: Licorice, CPK, VDW, Lines, Bonds, etc. (default: use self.drawing_method)
        coloring_method : str, optional
            VMD coloring method: Name, Element, Type, ResName, etc. (default: use self.coloring_method)
        bond_radius : float, optional
            Radius for Licorice bonds (default: use self.bond_radius)
        label_size : float, optional
            Size of dimension labels (default: use self.label_size)
        label_thickness : int, optional
            Thickness of dimension labels (default: use self.label_thickness)
        selection : str, optional
            VMD atom selection (default: "all"). Use "resname api" to select only drug molecule.
        draw_box : bool, optional
            Whether to draw the bounding box around the selection (default: True).
            Note: dimensions are reported by the box procedure, so draw_box=False returns no dimensions.
        auto_crop : bool, optional
            Crop the final PNG to the molecule content plus self.crop_margin pixels,
            removing the empty viewport border (default: True)

        Returns
        -------
        Tuple[bool, Dict, Optional[str]]
            (success, dimensions_dict, error_message)
        '''
        vmd_path = "/Applications/VMD 1.9.4a51-x86_64-Rev9.app/Contents/vmd/vmd_MACOSXX86_64"
        tachyon_path = "/Applications/VMD 1.9.4a51-x86_64-Rev9.app/Contents/vmd/tachyon_MACOSXX86_64"

        temp_tcl = self.output_dir / f"temp_{compound_name}.tcl"
        temp_tachyon = self.output_dir / f"temp_{compound_name}.tachyon"
        temp_ppm = self.output_dir / f"temp_{compound_name}.ppm"

        tcl_content = self.generate_vmd_tcl_script(gro_file, str(temp_tachyon), compound_name, show_dimension_labels, transparent_png, drawing_method, coloring_method, bond_radius, label_size, label_thickness, selection, draw_box)

        with open(temp_tcl, 'w') as f:
            f.write(tcl_content)

        try:
            from PIL import Image as PILImage

            # Step 1: Run VMD to generate Tachyon script with bounding box
            cmd_vmd = [vmd_path, "-dispdev", "none", "-e", str(temp_tcl)]

            result_vmd = subprocess.run(cmd_vmd, capture_output=True, text=True, timeout=120)

            if result_vmd.returncode != 0 or not temp_tachyon.exists():
                return False, {}, f"VMD rendering failed: {result_vmd.stderr}"

            # Step 2: Run Tachyon to render Tachyon script to PPM
            cmd_tachyon = [tachyon_path, "-format", "PPM", "-o", str(temp_ppm), str(temp_tachyon)]

            result_tachyon = subprocess.run(cmd_tachyon, capture_output=True, text=True, timeout=120)

            if result_tachyon.returncode != 0 or not temp_ppm.exists():
                return False, {}, f"Tachyon rendering failed: {result_tachyon.stderr}"

            # Step 3: Convert PPM to PNG
            try:
                ppm_img = PILImage.open(str(temp_ppm))

                if transparent_png:
                    # Convert black background to transparent
                    ppm_rgba = ppm_img.convert('RGBA')
                    data = ppm_rgba.getdata()

                    # Replace black (0, 0, 0) background with transparent, keep white hydrogens visible
                    new_data = []
                    for item in data:
                        # If pixel is black or near-black, make transparent
                        if item[0] < 15 and item[1] < 15 and item[2] < 15:
                            new_data.append((0, 0, 0, 0))  # Transparent
                        else:
                            new_data.append(item)

                    ppm_rgba.putdata(new_data)
                    final_img = ppm_rgba
                else:
                    final_img = ppm_img

                # Auto-crop to molecule content plus margin (removes empty viewport border)
                if auto_crop:
                    if transparent_png:
                        # Bounding box of non-transparent pixels
                        bbox = final_img.getbbox()
                    else:
                        # Bounding box of pixels that differ from the white background
                        from PIL import ImageChops
                        bg = PILImage.new('RGB', final_img.size, (255, 255, 255))
                        bbox = ImageChops.difference(final_img.convert('RGB'), bg).getbbox()

                    if bbox:
                        m = self.crop_margin
                        left = max(bbox[0] - m, 0)
                        upper = max(bbox[1] - m, 0)
                        right = min(bbox[2] + m, final_img.width)
                        lower = min(bbox[3] + m, final_img.height)
                        final_img = final_img.crop((left, upper, right, lower))

                final_img.save(output_png, "PNG")
            except Exception as e:
                return False, {}, f"PPM to PNG conversion failed: {e}"

            # Parse dimensions from VMD output
            dimensions = {}
            lines = result_vmd.stdout.split('\n') + result_vmd.stderr.split('\n')

            for line in lines:
                if 'BOX_DIMENSIONS' in line:
                    match = re.search(r'X=(\d+\.?\d*) Y=(\d+\.?\d*) Z=(\d+\.?\d*)', line)
                    if match:
                        dimensions['X'] = float(match.group(1))
                        dimensions['Y'] = float(match.group(2))
                        dimensions['Z'] = float(match.group(3))
                elif 'BOX_VOLUME' in line:
                    match = re.search(r'BOX_VOLUME: (\d+\.?\d*)', line)
                    if match:
                        dimensions['volume'] = float(match.group(1))

            return True, dimensions, None

        except subprocess.TimeoutExpired:
            return False, {}, "Rendering process timed out"
        except FileNotFoundError as e:
            return False, {}, f"Executable not found: {e}"
        except Exception as e:
            return False, {}, str(e)
        finally:
            # Clean up temp files
            for tmp_file in [temp_tcl, temp_tachyon, temp_ppm]:
                if tmp_file.exists():
                    tmp_file.unlink()

    def process_all_molecules(self, show_dimension_labels: bool = True, transparent_png: bool = False, drawing_method: Optional[str] = None, coloring_method: Optional[str] = None, bond_radius: Optional[float] = None, label_size: Optional[float] = None, label_thickness: Optional[int] = None, selection: str = "all", draw_box: bool = True, auto_crop: bool = True, additional_compounds: Optional[List[Tuple[str, str]]] = None) -> List[Dict]:
        '''
        Process all discovered molecules through VMD rendering.

        Parameters
        ----------
        show_dimension_labels : bool, optional
            Whether to show dimension labels on the bounding box (default: True)
        transparent_png : bool, optional
            If True, convert black background to transparent. If False, use white background (default: False)
        drawing_method : str, optional
            VMD drawing method: Licorice, CPK, VDW, Lines, Bonds, etc. (default: "Licorice")
        coloring_method : str, optional
            VMD coloring method: Name, Element, Type, ResName, etc. (default: "Name")
        bond_radius : float, optional
            Radius for Licorice bonds (default: 0.3). Smaller = thinner bonds.
        label_size : float, optional
            Size of dimension labels (default: 1.0). Larger = bigger text.
        label_thickness : int, optional
            Thickness of dimension labels (default: 1). Higher = bolder text.
        selection : str, optional
            VMD atom selection (default: "all"). Use "resname api" to select only drug molecule.
        draw_box : bool, optional
            Whether to draw the bounding box (default: True). When False, output files are
            named {compound}_nobox.png so existing boxed renders are not overwritten.
        auto_crop : bool, optional
            Crop each PNG to the molecule content plus self.crop_margin pixels (default: True)
        additional_compounds : list of tuples, optional
            Additional compounds to render beyond self.molecules. Each tuple is (compound_name, gro_file_path).
            Example: [("aspirin-", "/path/to/aspirin.gro"), ("ibuprofen-", "/path/to/ibuprofen.gro")]

        Returns
        -------
        List[Dict]
            List of result dictionaries with rendering status and dimensions
        '''
        # Clear previous results for fresh processing
        self.results = []
        self.dimensions = {}

        # Combine discovered molecules with any additional ones
        all_molecules = list(self.molecules)
        if additional_compounds:
            all_molecules.extend(additional_compounds)

        if not all_molecules:
            print("No molecules found. Run find_molecule_files() first.")
            return []

        # Separate filename suffix so boxed and no-box renders coexist
        suffix = "_box" if draw_box else "_nobox"

        print(f"Processing {len(all_molecules)} molecules...\n")

        for i, (compound_name, gro_file) in enumerate(all_molecules, 1):
            print(f"[{i}/{len(all_molecules)}] {compound_name}")

            output_png = self.output_dir / f"{compound_name}{suffix}.png"

            if not Path(gro_file).exists():
                print(f"  ERROR: File not found: {gro_file}")
                self.results.append({
                    'compound': compound_name,
                    'status': 'FAILED',
                    'error': 'GRO file not found',
                    'dimensions': {}
                })
                continue

            success, dimensions, error = self.render_molecule_with_vmd(compound_name, gro_file, str(output_png), show_dimension_labels, transparent_png, drawing_method, coloring_method, bond_radius, label_size, label_thickness, selection, draw_box, auto_crop)

            if success:
                print(f"  ✓ Render successful")
                if dimensions:
                    print(f"    X: {dimensions.get('X', 'N/A'):.2f} Å")
                    print(f"    Y: {dimensions.get('Y', 'N/A'):.2f} Å")
                    print(f"    Z: {dimensions.get('Z', 'N/A'):.2f} Å")
                    print(f"    Volume: {dimensions.get('volume', 'N/A'):.2f} Å³")
                    self.dimensions[compound_name] = dimensions
                self.results.append({
                    'compound': compound_name,
                    'status': 'SUCCESS',
                    'png_path': str(output_png),
                    'dimensions': dimensions
                })
            else:
                print(f"  ✗ Render failed: {error}")
                self.results.append({
                    'compound': compound_name,
                    'status': 'FAILED',
                    'error': error,
                    'dimensions': {}
                })

            print()

        return self.results

    def display_molecule_3d(self, compound_name: str) -> None:
        '''
        Display a molecule in 3D using py3Dmol viewer (interactive in Jupyter notebook).

        Parameters
        ----------
        compound_name : str
            Name of the compound to display (e.g., "Albendazole")
        '''
        if not HAS_PY3DMOL:
            print("ERROR: py3Dmol not installed. Install with: pip install py3Dmol")
            return

        if not HAS_IPYTHON:
            print("ERROR: IPython not installed (required for Jupyter)")
            return

        # Find the gro file for this compound
        gro_file = None
        for cname, gfile in self.molecules:
            if cname == compound_name:
                gro_file = gfile
                break

        if gro_file is None:
            print(f"Compound '{compound_name}' not found. Available compounds:")
            for cname, _ in self.molecules:
                print(f"  - {cname}")
            return

        # Read the gro file
        try:
            with open(gro_file, 'r') as f:
                gro_data = f.read()
        except FileNotFoundError:
            print(f"ERROR: Could not read file: {gro_file}")
            return

        # Create py3Dmol viewer
        try:
            view = py3Dmol.view(width=700, height=500)
            view.addModel(gro_data, "gro")
            view.setStyle({}, {
                'cartoon': {'color': 'spectrum'},
                'stick': {'colorscheme': 'Jmol'},
                'sphere': {'scale': 0.3}
            })
            view.zoomTo()
            view.show()

            # Print dimensions if available
            if compound_name in self.dimensions:
                dims = self.dimensions[compound_name]
                print(f"\n{'='*50}")
                print(f"{compound_name} - Bounding Box Dimensions")
                print(f"{'='*50}")
                print(f"  X: {dims.get('X', 'N/A'):.2f} Å")
                print(f"  Y: {dims.get('Y', 'N/A'):.2f} Å")
                print(f"  Z: {dims.get('Z', 'N/A'):.2f} Å")
                print(f"  Volume: {dims.get('volume', 'N/A'):.2f} Å³")
                print(f"{'='*50}")
            else:
                print(f"\nNote: No dimension data for {compound_name}. Run process_all_molecules() first.")

        except Exception as e:
            print(f"ERROR displaying molecule: {e}")

    def display_molecule_nglviewer(self, compound_name: str) -> None:
        '''
        Display a molecule in 3D using NGLViewer (professional molecular viewer in Jupyter).

        NGLViewer is more advanced than py3Dmol with better rendering and customization.

        Parameters
        ----------
        compound_name : str
            Name of the compound to display (e.g., "Albendazole")
        '''
        if not HAS_NGLVIEW:
            print("ERROR: nglview not installed. Install with: pip install nglview")
            print("       After installation, restart Jupyter notebook")
            return

        if not HAS_IPYTHON:
            print("ERROR: IPython not installed (required for Jupyter)")
            return

        # Find the gro file for this compound
        gro_file = None
        for cname, gfile in self.molecules:
            if cname == compound_name:
                gro_file = gfile
                break

        if gro_file is None:
            print(f"Compound '{compound_name}' not found. Available compounds:")
            for cname, _ in self.molecules:
                print(f"  - {cname}")
            return

        # Read the gro file
        try:
            with open(gro_file, 'r') as f:
                gro_data = f.read()
        except FileNotFoundError:
            print(f"ERROR: Could not read file: {gro_file}")
            return

        # Create temporary file for NGLViewer (it needs a file, not string data)
        import tempfile
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.gro', delete=False) as tmp:
                tmp.write(gro_data)
                tmp_path = tmp.name

            # Create NGLViewer
            view = nglview.show_file(tmp_path, gui=True)
            view.camera = 'perspective'
            view.background = 'white'

            # Set representation
            view.clear_representations()
            view.add_cartoon(color='spectrum')
            view.add_licorice()

            display(view)

            # Clean up temp file
            os.unlink(tmp_path)

            # Print dimensions if available
            if compound_name in self.dimensions:
                dims = self.dimensions[compound_name]
                print(f"\n{'='*50}")
                print(f"{compound_name} - Bounding Box Dimensions (NGLViewer)")
                print(f"{'='*50}")
                print(f"  X: {dims.get('X', 'N/A'):.2f} Å")
                print(f"  Y: {dims.get('Y', 'N/A'):.2f} Å")
                print(f"  Z: {dims.get('Z', 'N/A'):.2f} Å")
                print(f"  Volume: {dims.get('volume', 'N/A'):.2f} Å³")
                print(f"{'='*50}")
            else:
                print(f"\nNote: No dimension data for {compound_name}. Run process_all_molecules() first.")

        except Exception as e:
            print(f"ERROR displaying molecule with NGLViewer: {e}")
            print("Try using display_molecule_3d() instead (py3Dmol)")

    def save_results(self) -> Tuple[str, str]:
        '''
        Save dimensions and summary to files.

        Returns
        -------
        Tuple[str, str]
            Paths to saved JSON and CSV files
        '''
        # Save dimensions to JSON
        json_file = self.base_dir / "molecule_dimensions.json"
        with open(json_file, 'w') as f:
            json.dump(self.dimensions, f, indent=2)

        # Create summary DataFrame
        summary_data = []
        for result in self.results:
            row = {
                'Compound': result['compound'],
                'Status': result['status'],
                'X (Å)': result['dimensions'].get('X', None),
                'Y (Å)': result['dimensions'].get('Y', None),
                'Z (Å)': result['dimensions'].get('Z', None),
                'Volume (Å³)': result['dimensions'].get('volume', None)
            }
            if 'error' in result:
                row['Error'] = result['error']
            summary_data.append(row)

        summary_df = pd.DataFrame(summary_data)

        # Save to CSV
        csv_file = self.base_dir / "molecule_render_summary.csv"
        summary_df.to_csv(csv_file, index=False)

        # Print summary
        print("="*80)
        print("PROCESSING SUMMARY")
        print("="*80)
        print(summary_df.to_string(index=False))

        # Print statistics
        successful = len([r for r in self.results if r['status'] == 'SUCCESS'])
        failed = len([r for r in self.results if r['status'] == 'FAILED'])
        print(f"\n✓ Successful: {successful}/{len(self.results)}")
        print(f"✗ Failed: {failed}/{len(self.results)}")
        print(f"\nResults saved to: {json_file}")
        print(f"Summary saved to: {csv_file}")

        return str(json_file), str(csv_file)

    # ═══════════════════════════════════════════════════════════════════
    # MOLECULAR STRUCTURE DATABASE FETCHING
    # ═══════════════════════════════════════════════════════════════════

    @staticmethod
    def _normalize_compound_name(compound_name: str) -> str:
        """
        Normalize compound name for database queries.
        
        Handles spelling variations and salt forms.
        
        Parameters
        ----------
        compound_name : str
            Raw compound name
        
        Returns
        -------
        str
            Normalized compound name
        
        Examples
        --------
        "Probucole" → "probucol" (PubChem spelling)
        "Bromocriptine_methylate" → "bromocriptine"
        "Aprepitant" → "aprepitant"
        """
        # Step 1: Known spelling variations (map to canonical form)
        spelling_map = {
            'apprepitant': 'aprepitant',              # double p → single p
            'probucole': 'probucol',                  # PubChem uses probucol (no 'e')
            'bromocriptine_methylate': 'bromocriptine_mesylate'  # methylate → mesylate
        }
        
        # Normalize to lowercase and replace spaces/hyphens
        normalized = compound_name.lower().strip().replace(' ', '_').replace('-', '_')
        
        # Apply spelling corrections
        normalized = spelling_map.get(normalized, normalized)
        
        # Step 2: Remove common salt suffixes for database queries
        # Databases typically store base compounds, not salt forms
        for suffix in ['_mesylate', '_methylate', '_hydrochloride', '_hcl', 
                       '_sulfate', '_citrate', '_maleate', '_succinate']:
            if normalized.endswith(suffix):
                normalized = normalized.replace(suffix, '')
                break
        
        return normalized

    def fetch_pubchem_smiles(self, compound_name: str, cache: Dict = None) -> Optional[str]:
        """
        Fetch canonical SMILES from PubChem REST API.
        
        Parameters
        ----------
        compound_name : str
            Compound name to search
        cache : dict, optional
            Cache dictionary to avoid repeat queries
        
        Returns
        -------
        str or None
            Canonical SMILES string, or None if not found
        """
        import requests
        import time
        
        if cache is not None and compound_name in cache:
            return cache[compound_name]
        
        try:
            # Normalize and clean name
            normalized = self._normalize_compound_name(compound_name)
            query_name = normalized.replace('_', ' ').title()
            
            # PubChem REST API - get canonical SMILES
            url = f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{query_name}/property/CanonicalSMILES/JSON'
            
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                smiles = data['PropertyTable']['Properties'][0]['CanonicalSMILES']
                
                if cache is not None:
                    cache[compound_name] = smiles
                
                time.sleep(0.2)  # Rate limiting
                return smiles
            else:
                if cache is not None:
                    cache[compound_name] = None
                return None
        
        except Exception as e:
            if cache is not None:
                cache[compound_name] = None
            return None

    def fetch_chembl_smiles(self, compound_name: str, cache: Dict = None) -> Optional[str]:
        """
        Fetch canonical SMILES from ChEMBL API.
        
        Parameters
        ----------
        compound_name : str
            Compound name to search
        cache : dict, optional
            Cache dictionary to avoid repeat queries
        
        Returns
        -------
        str or None
            Canonical SMILES string, or None if not found
        """
        import time
        
        if cache is not None and compound_name in cache:
            return cache[compound_name]
        
        try:
            from chembl_webresource_client.new_client import new_client
            
            # Normalize name
            normalized = self._normalize_compound_name(compound_name)
            query_name = normalized.replace('_', ' ').title()
            
            # Search for molecule by name
            molecule = new_client.molecule
            results = molecule.filter(pref_name__iexact=query_name)
            
            if not results:
                # Try synonym search
                results = molecule.filter(molecule_synonyms__molecule_synonym__iexact=query_name)
            
            if results:
                # Get canonical SMILES
                mol_data = results[0]
                smiles = mol_data.get('molecule_structures', {}).get('canonical_smiles')
                
                if smiles:
                    if cache is not None:
                        cache[compound_name] = smiles
                    
                    time.sleep(0.2)  # Rate limiting
                    return smiles
            
            if cache is not None:
                cache[compound_name] = None
            return None
        
        except Exception as e:
            if cache is not None:
                cache[compound_name] = None
            return None

    def fetch_zinc_code(self, compound_name: str, smiles: Optional[str] = None, cache: Dict = None) -> Optional[str]:
        """
        Fetch ZINC ID from ZINC database using SMILES or compound name.
        
        ZINC database preferentially searches by SMILES for better accuracy.
        
        Parameters
        ----------
        compound_name : str
            Compound name to search
        smiles : str, optional
            SMILES string for more accurate search
        cache : dict, optional
            Cache dictionary to avoid repeat queries
        
        Returns
        -------
        str or None
            ZINC ID (e.g., 'ZINC000000001234'), or None if not found
        """
        import requests
        import time
        import re
        
        if cache is not None and compound_name in cache:
            return cache[compound_name]
        
        try:
            # Method 1: Search by SMILES (most reliable)
            if smiles:
                # ZINC20 API - search by structure
                url = 'https://zinc20.docking.org/substances/search/'
                params = {
                    'structure': smiles,
                    'structure-search-type': 'exact',
                    'count': 1
                }
                
                try:
                    response = requests.get(url, params=params, timeout=10)
                    if response.status_code == 200:
                        # Try to extract ZINC ID from response
                        zinc_pattern = r'ZINC\d{12,15}'
                        matches = re.findall(zinc_pattern, response.text)
                        if matches:
                            zinc_id = matches[0]
                            if cache is not None:
                                cache[compound_name] = zinc_id
                            time.sleep(0.3)
                            return zinc_id
                except:
                    pass
            
            # Method 2: Try PubChem CID to ZINC mapping
            # Get PubChem CID first
            try:
                normalized = self._normalize_compound_name(compound_name)
                query_name = normalized.replace('_', ' ').title()
                
                pc_url = f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{query_name}/cids/JSON'
                response = requests.get(pc_url, timeout=5)
                
                if response.status_code == 200:
                    data = response.json()
                    cid = data['IdentifierList']['CID'][0]
                    
                    # Search ZINC by PubChem CID
                    zinc_url = f'https://zinc20.docking.org/substances/search/?pubchem={cid}'
                    response = requests.get(zinc_url, timeout=10)
                    
                    if response.status_code == 200:
                        zinc_pattern = r'ZINC\d{12,15}'
                        matches = re.findall(zinc_pattern, response.text)
                        if matches:
                            zinc_id = matches[0]
                            if cache is not None:
                                cache[compound_name] = zinc_id
                            time.sleep(0.3)
                            return zinc_id
            except:
                pass
            
            # Method 3: Simple name search fallback
            try:
                normalized = self._normalize_compound_name(compound_name)
                query_name = normalized.replace('_', '%20')
                
                zinc_url = f'https://zinc20.docking.org/substances/search/?q={query_name}'
                response = requests.get(zinc_url, timeout=10)
                
                if response.status_code == 200:
                    zinc_pattern = r'ZINC\d{12,15}'
                    matches = re.findall(zinc_pattern, response.text)
                    if matches:
                        zinc_id = matches[0]
                        if cache is not None:
                            cache[compound_name] = zinc_id
                        time.sleep(0.3)
                        return zinc_id
            except:
                pass
            
            if cache is not None:
                cache[compound_name] = None
            return None
        
        except Exception as e:
            if cache is not None:
                cache[compound_name] = None
            return None

    def fetch_smiles_for_compounds(self, prefer_source: str = 'pubchem', fetch_zinc: bool = True, 
                                   additional_compounds: Optional[List[str]] = None, verbose: bool = True) -> Dict[str, Dict]:
        """
        Fetch SMILES and ZINC codes for all discovered molecules.
        
        Uses molecules already discovered by find_molecule_files(), plus any additional compounds specified.
        
        Parameters
        ----------
        prefer_source : str, optional
            Preferred database: 'pubchem' or 'chembl'. Default is 'pubchem'.
        fetch_zinc : bool, optional
            Also fetch ZINC database IDs. Default is True.
        additional_compounds : list of str, optional
            Additional compound names to search (even if not found in file discovery).
            Example: ['aspirin', 'ibuprofen', 'diclofenac']
        verbose : bool, optional
            Print progress. Default is True.
        
        Returns
        -------
        dict
            Dictionary mapping compound names to {'smiles': str, 'source': str, 'zinc_code': str}
        """
        if verbose:
            print("="*70)
            print("Fetching molecular structures (SMILES) from databases...")
            print("="*70)
        
        # Initialize caches
        pubchem_cache = {}
        chembl_cache = {}
        zinc_cache = {}
        
        # Store results
        structure_data = {}
        
        # Extract compound names from discovered molecules
        compound_names = [comp for comp, path in self.molecules] if self.molecules else []
        
        # Add additional compounds if provided
        if additional_compounds:
            for comp in additional_compounds:
                if comp not in compound_names:
                    compound_names.append(comp)
        
        if not compound_names:
            print("⚠ No compounds to search. Run find_molecule_files() first or provide additional_compounds.")
            return {}
        
        if verbose:
            print(f"\nFetching structures for {len(compound_names)} compounds...\n")
        
        for compound in compound_names:
            if prefer_source == 'pubchem':
                # Try PubChem first
                smiles = self.fetch_pubchem_smiles(compound, pubchem_cache)
                source = 'PubChem' if smiles else None
                
                # Fallback to ChEMBL
                if not smiles:
                    smiles = self.fetch_chembl_smiles(compound, chembl_cache)
                    source = 'ChEMBL' if smiles else 'none'
            else:
                # Try ChEMBL first
                smiles = self.fetch_chembl_smiles(compound, chembl_cache)
                source = 'ChEMBL' if smiles else None
                
                # Fallback to PubChem
                if not smiles:
                    smiles = self.fetch_pubchem_smiles(compound, pubchem_cache)
                    source = 'PubChem' if smiles else 'none'
            
            # Fetch ZINC code if requested
            zinc_code = None
            if fetch_zinc and smiles:
                zinc_code = self.fetch_zinc_code(compound, smiles=smiles, cache=zinc_cache)
            
            structure_data[compound] = {
                'smiles': smiles,
                'source': source,
                'zinc_code': zinc_code
            }
            
            if verbose:
                if smiles:
                    zinc_info = f" | ZINC: {zinc_code}" if zinc_code else " | ZINC: ✗"
                    print(f"  ✓ {compound:25s} → {source}{zinc_info}")
                else:
                    print(f"  ✗ {compound:25s} → NOT FOUND")
        
        if verbose:
            found_count = sum(1 for d in structure_data.values() if d['smiles'])
            print(f"\n{'='*70}")
            print(f"Summary: {found_count} / {len(compound_names)} structures found")
            print(f"{'='*70}")
        
        return structure_data

    def save_structure_data(self, structure_data: Dict[str, Dict], filename: str = 'compound_structures.csv') -> Path:
        """
        Save SMILES structure data to CSV file.
        
        Parameters
        ----------
        structure_data : dict
            Dictionary from fetch_smiles_for_compounds()
        filename : str, optional
            Output filename. Default is 'compound_structures.csv'.
        
        Returns
        -------
        Path
            Path to saved file
        """
        # Create DataFrame
        smiles_df = pd.DataFrame([
            {
                'Compound': comp,
                'SMILES': data['smiles'],
                'Source': data['source'],
                'ZINC_Code': data.get('zinc_code', None)
            }
            for comp, data in structure_data.items()
        ])
        
        # Save to output directory
        output_file = self.output_dir / filename
        smiles_df.to_csv(output_file, index=False)
        
        print(f"✓ Saved structure data to: {output_file}")
        return output_file

    def render_2d_structures(self, structure_data: Dict[str, Dict], size: Tuple[int, int] = (600, 600),
                             bond_line_width: float = 1.5, atom_label_size: float = 0.8,
                             highlight_atoms: bool = False, include_atom_indices: bool = False,
                             bg_color: Tuple[int, int, int] = (255, 255, 255),
                             draw_highlight_radius: float = 0.3, aromatic_style: str = "circle",
                             verbose: bool = True) -> Dict[str, 'PIL.Image.Image']:
        """
        Render 2D chemical structures from SMILES using RDKit with styling options.

        Parameters
        ----------
        structure_data : dict
            Dictionary from fetch_smiles_for_compounds()
        size : tuple, optional
            Image size (width, height). Default is (600, 600).
        bond_line_width : float, optional
            Bond line thickness (default: 1.5). Increase for thicker bonds.
        atom_label_size : float, optional
            Font size for atom labels (default: 0.8).
        highlight_atoms : bool, optional
            Highlight atoms with circles (default: False).
        include_atom_indices : bool, optional
            Show atom indices in the structure (default: False).
        bg_color : tuple, optional
            Background color as RGB tuple (default: white = (255, 255, 255)).
        draw_highlight_radius : float, optional
            Radius of highlight circles around atoms (default: 0.3).
        aromatic_style : str, optional
            How to draw aromatic rings: "circle" (default) or "wedge".
        verbose : bool, optional
            Print progress. Default is True.

        Returns
        -------
        dict
            Dictionary mapping compound names to PIL Image objects
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import Draw, AllChem
            from PIL import Image
        except ImportError:
            print("✗ RDKit not installed. Install with: pip install rdkit pillow")
            return {}

        if verbose:
            print("Rendering 2D chemical structures...")
            print("="*70)

        structure_images = {}

        for compound, data in structure_data.items():
            smiles = data['smiles']

            if not smiles:
                if verbose:
                    print(f"  ⊘ {compound} - no SMILES available")
                continue

            try:
                # Parse SMILES
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    if verbose:
                        print(f"  ✗ {compound} - invalid SMILES")
                    continue

                # Generate 2D coordinates
                AllChem.Compute2DCoords(mol)

                # Draw molecule (simple approach that works)
                img = Draw.MolToImage(mol, size=size)

                # Save to file
                output_path = self.output_dir / f"{compound}_2D_structure.png"
                img.save(output_path)

                structure_images[compound] = img

                if verbose:
                    print(f"  ✓ {compound}")

            except Exception as e:
                if verbose:
                    print(f"  ✗ {compound} - rendering failed: {e}")

        if verbose:
            print(f"{'='*70}")
            print(f"✓ Rendered {len(structure_images)} / {len(structure_data)} structures")
            print(f"  Saved to: {self.output_dir}")

        return structure_images
