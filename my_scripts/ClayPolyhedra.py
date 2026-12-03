"""
ClayPolyhedra.py
================
Interactive 3D polyhedra visualiser for clay mineral structures.

Replicates the ``polyhedra`` rendering style from *show_atom.m*
(atom_v3.0, M. Holmboe, Umeå University) in pure Python using
**MDAnalysis** for structure loading and **Plotly** for interactive
3D visualisation.

Core algorithm
--------------
For each *centre* atom (Si, Al, Mg …):
  1. Find all *ligand* atoms (O) within *bond_cutoff* Å.
  2. Consider every triplet (k, l, m) of those ligands.
  3. Accept the triplet as a triangular face when all three pairwise
     O–O distances are < *face_cutoff* Å.
  4. Render accepted faces as a ``Mesh3d`` trace with Gouraud shading.

This naturally gives tetrahedra (4 triangular faces) for Si/Al and
octahedra (8 triangular faces) for Mg/Al.

Usage
-----
    from ClayPolyhedra import ClayPolyhedraVisualizer

    # --- Option A: MDAnalysis Universe (recommended) ---
    import MDAnalysis as mda
    u = mda.Universe('npt.gro', 'npt.trr')
    viz = ClayPolyhedraVisualizer(u, frame=-1)
    fig = viz.show()
    fig.show()                        # display in browser / notebook
    fig.write_html('polyhedra.html')  # save as interactive HTML

    # --- Option B: single structure file ---
    viz = ClayPolyhedraVisualizer('structure.gro')
    fig = viz.show(alpha=0.8)
    fig.show()

    # --- Customise colours ---
    fig = viz.show(element_colors={'Si': '#FFA500', 'Mg': '#00CC44'})
"""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import plotly.graph_objects as go

try:
    import MDAnalysis as mda
    from MDAnalysis.lib.distances import capped_distance
    HAS_MDA = True
except ImportError:
    HAS_MDA = False


# ── Default element colours (r, g, b) in [0, 1] ──────────────────────────
# Approximately matching element_color.m from atom_v3.0
_ELEMENT_COLORS: dict[str, tuple[float, float, float]] = {
    'H':  (1.00, 1.00, 1.00),
    'C':  (0.40, 0.40, 0.40),
    'N':  (0.10, 0.10, 0.90),
    'O':  (0.90, 0.05, 0.05),
    'Si': (0.90, 0.65, 0.00),  # golden
    'Sit': (0.90, 0.65, 0.00),
    'Al': (0.75, 0.55, 0.55),  # pinkish-grey
    'Mg': (0.10, 0.75, 0.10),  # green
    'Fe': (0.70, 0.35, 0.05),  # rust
    'Na': (0.60, 0.30, 0.90),  # violet
    'K':  (0.50, 0.20, 0.80),
    'Ca': (0.15, 0.95, 0.00),
    'Cl': (0.10, 0.85, 0.10),
    'F':  (0.60, 0.95, 0.95),
    'S':  (0.95, 0.95, 0.10),
}
_DEFAULT_COLOR = (0.65, 0.65, 0.65)


# ── Helpers ───────────────────────────────────────────────────────────────

def _element_from_name(atom_name: str) -> str:
    """
    Guess the element symbol from an MDAnalysis atom name.

    Strips trailing digits and underscores, then tries 2-char then
    1-char matches against the known element table.
    """
    stripped = re.sub(r'[0-9_]', '', atom_name).strip()
    for length in (3, 2, 1):
        candidate = stripped[:length].capitalize()
        if candidate in _ELEMENT_COLORS:
            return candidate
    return stripped[:1].upper() if stripped else '?'


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    r, g, b = (int(np.clip(x, 0, 1) * 255) for x in rgb)
    return f'#{r:02x}{g:02x}{b:02x}'


def _parse_color(c) -> tuple[float, float, float]:
    """Accept hex string, CSS colour name, or (r, g, b) 0-1 tuple."""
    if isinstance(c, (tuple, list, np.ndarray)):
        return tuple(float(x) for x in c[:3])
    if isinstance(c, str):
        import matplotlib.colors as mcolors
        return mcolors.to_rgb(c)
    raise ValueError(f"Cannot parse colour: {c!r}")


def _face_color(element_rgb: tuple) -> tuple:
    """
    Replicate MATLAB's poly_color = color_temp .^ 0.5  (element-wise sqrt).
    This lightens the face colour slightly relative to the atom colour.
    """
    return tuple(float(np.sqrt(np.clip(v, 0.0, 1.0))) for v in element_rgb)


def _edge_color(element_rgb: tuple) -> tuple:
    """Replicate MATLAB's poly_color_edge = color_temp ./ 5."""
    return tuple(float(np.clip(v / 5.0, 0.0, 1.0)) for v in element_rgb)


def _compute_ditrigonal_alpha(
    o_pos: np.ndarray,
) -> tuple[float, np.ndarray]:
    """
    Compute the ditrigonal rotation angle α for a 6-membered hexagonal
    ring of bridging O atoms.

    α = mean absolute deviation of the six interior angles from 120°.
    In an ideal hexagonal arrangement all interior angles equal 120°;
    ditrigonal distortion causes alternating +δ / -δ deviations.

    Parameters
    ----------
    o_pos : (6, 3) array – ordered bridging O positions around the ring.

    Returns
    -------
    alpha_mean  : float   – mean |angle_i - 120°| in degrees
    per_vertex  : (6,) ndarray – signed (angle_i - 120°) for each vertex
    """
    n = len(o_pos)  # always 6
    angles = np.empty(n)
    for k in range(n):
        v1 = o_pos[(k - 1) % n] - o_pos[k]
        v2 = o_pos[(k + 1) % n] - o_pos[k]
        d1, d2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if d1 < 1e-10 or d2 < 1e-10:
            angles[k] = 120.0
        else:
            cos_a = np.clip(np.dot(v1, v2) / (d1 * d2), -1.0, 1.0)
            angles[k] = np.degrees(np.arccos(cos_a))
    per_vertex = angles - 120.0          # signed deviation
    alpha_mean = float(np.mean(np.abs(per_vertex)))
    return alpha_mean, per_vertex


# ── GLB (Blender) exporter ────────────────────────────────────────────────

def _write_glb(fig: go.Figure, path: str) -> None:
    """
    Export all Mesh3d traces in *fig* as a binary glTF (.glb) file that
    Blender can import directly (File → Import → glTF 2.0).

    Each Mesh3d trace becomes a separate named mesh object with a PBR
    material whose base-colour and alpha are taken from the trace's
    ``color`` / ``opacity`` fields.

    Requires ``pygltflib`` (pip install pygltflib).
    """
    try:
        import pygltflib
    except ImportError:
        raise ImportError(
            "pygltflib is required for GLB export. "
            "Install it with:  pip install pygltflib"
        )

    import struct as _struct

    gltf = pygltflib.GLTF2()
    gltf.asset = pygltflib.Asset(version="2.0",
                                  generator="ClayPolyhedra.py / pygltflib")
    scene = pygltflib.Scene(nodes=[])
    gltf.scenes.append(scene)
    gltf.scene = 0

    all_bin: list[bytes] = []   # accumulate binary buffer chunks
    byte_offset = 0             # running offset inside the single BIN blob

    def _add_chunk(data: bytes) -> int:
        """Append *data* to all_bin; return its start byte-offset."""
        nonlocal byte_offset
        # glTF requires 4-byte alignment for buffer views
        pad = (4 - len(data) % 4) % 4
        all_bin.append(data + b'\x00' * pad)
        start = byte_offset
        byte_offset += len(data) + pad
        return start

    def _hex_or_name_to_rgba(color_val, opacity: float
                              ) -> tuple[float, float, float, float]:
        """Convert a Plotly color value → (r, g, b, a) in [0, 1]."""
        if color_val is None:
            return (0.7, 0.7, 0.7, opacity)
        if isinstance(color_val, str):
            c = color_val.strip()
            # hex #rrggbb or #rgb
            if c.startswith('#'):
                c = c.lstrip('#')
                if len(c) == 3:
                    c = ''.join(x * 2 for x in c)
                r, g, b = (int(c[i:i+2], 16) / 255 for i in (0, 2, 4))
                return (r, g, b, opacity)
            # rgb(...) / rgba(...)
            nums = re.findall(r'[\d.]+', c)
            if len(nums) >= 3:
                r, g, b = (float(nums[i]) / 255 for i in range(3))
                a = float(nums[3]) if len(nums) >= 4 else opacity
                return (r, g, b, a)
        if isinstance(color_val, (list, tuple)) and len(color_val) == 3:
            return (*color_val, opacity)
        return (0.7, 0.7, 0.7, opacity)

    mesh_count = 0
    for trace in fig.data:
        if not isinstance(trace, go.Mesh3d):
            continue

        x = np.asarray(trace.x, dtype=np.float32)
        y = np.asarray(trace.y, dtype=np.float32)
        z = np.asarray(trace.z, dtype=np.float32)
        ii = np.asarray(trace.i, dtype=np.uint32)
        jj = np.asarray(trace.j, dtype=np.uint32)
        kk = np.asarray(trace.k, dtype=np.uint32)

        if len(x) == 0 or len(ii) == 0:
            continue

        # ---- Build vertex buffer: interleaved XYZ float32 ----
        vertices = np.column_stack([x, y, z]).astype(np.float32)   # (N, 3)
        vert_bytes = vertices.tobytes()

        # ---- Build index buffer: face triples → flat uint32 ----
        faces = np.column_stack([ii, jj, kk]).astype(np.uint32)    # (F, 3)
        idx_bytes = faces.tobytes()

        # ---- BufferViews ----
        vert_offset = _add_chunk(vert_bytes)
        idx_offset  = _add_chunk(idx_bytes)

        bv_vert = pygltflib.BufferView(
            buffer=0,
            byteOffset=vert_offset,
            byteLength=len(vert_bytes),
            target=pygltflib.ARRAY_BUFFER,
        )
        bv_idx = pygltflib.BufferView(
            buffer=0,
            byteOffset=idx_offset,
            byteLength=len(idx_bytes),
            target=pygltflib.ELEMENT_ARRAY_BUFFER,
        )
        bv_vert_idx = len(gltf.bufferViews)
        gltf.bufferViews.extend([bv_vert, bv_idx])

        # ---- Accessors ----
        vmin = vertices.min(axis=0).tolist()
        vmax = vertices.max(axis=0).tolist()

        acc_vert = pygltflib.Accessor(
            bufferView=bv_vert_idx,
            byteOffset=0,
            componentType=pygltflib.FLOAT,
            count=len(vertices),
            type=pygltflib.VEC3,
            min=vmin,
            max=vmax,
        )
        acc_idx = pygltflib.Accessor(
            bufferView=bv_vert_idx + 1,
            byteOffset=0,
            componentType=pygltflib.UNSIGNED_INT,
            count=len(faces) * 3,
            type=pygltflib.SCALAR,
        )
        acc_vert_idx = len(gltf.accessors)
        gltf.accessors.extend([acc_vert, acc_idx])

        # ---- Material (PBR metallic-roughness) ----
        opacity  = float(trace.opacity) if trace.opacity is not None else 1.0
        rgba     = _hex_or_name_to_rgba(trace.color, opacity)
        mat_name = trace.name or f"material_{mesh_count}"
        mat = pygltflib.Material(
            name=mat_name,
            pbrMetallicRoughness=pygltflib.PbrMetallicRoughness(
                baseColorFactor=list(rgba),
                metallicFactor=0.0,
                roughnessFactor=0.65,
            ),
            alphaMode="BLEND" if rgba[3] < 1.0 else "OPAQUE",
            doubleSided=True,
        )
        mat_idx = len(gltf.materials)
        gltf.materials.append(mat)

        # ---- Mesh primitive ----
        prim = pygltflib.Primitive(
            attributes=pygltflib.Attributes(POSITION=acc_vert_idx),
            indices=acc_vert_idx + 1,
            material=mat_idx,
            mode=pygltflib.TRIANGLES,
        )
        mesh_name = trace.name or f"mesh_{mesh_count}"
        mesh = pygltflib.Mesh(name=mesh_name, primitives=[prim])
        mesh_idx = len(gltf.meshes)
        gltf.meshes.append(mesh)

        # ---- Node ----
        node = pygltflib.Node(name=mesh_name, mesh=mesh_idx)
        node_idx = len(gltf.nodes)
        gltf.nodes.append(node)
        scene.nodes.append(node_idx)

        mesh_count += 1

    if mesh_count == 0:
        raise ValueError("No Mesh3d traces found in figure — nothing to export.")

    # ---- Single binary buffer ----
    combined = b''.join(all_bin)
    gltf.buffers.append(pygltflib.Buffer(byteLength=len(combined)))
    gltf.set_binary_blob(combined)

    gltf.save_binary(path)


# ── Surface GLB export ────────────────────────────────────────────────────

def export_surface_glb(
    results,
    path: str,
    z_slice_index: int | None = None,
    use_negative: bool = True,
    z_scale: float = 1.0,
    z_clip: float | None = None,
    colormap: str = 'RdYlBu_r',
    vmin: float | None = None,
    vmax: float | None = None,
    mesh_name: str = 'ElectrostaticSurface',
) -> None:
    """
    Export an electrostatic-potential surface to a Blender-ready GLB file.

    Parameters
    ----------
    results : dict
        Return value of ``calculate_electrostatic_potential_spatial_distribution_xy``.
        Must have been called with ``return_surface_peaks=True`` (for a single
        peak-composite surface) **or** you can pick a specific z-slice via
        *z_slice_index*.
    path : str
        Output file path, e.g. ``'electrostatic_surface.glb'``.
    z_slice_index : int or None
        * ``None`` (default) – use ``results['surface_peaks']['peak_surface']``
          (the envelope surface across all z-slices, requires
          ``return_surface_peaks=True``).
        * ``int`` – use ``results['z_slices'][z_slice_index]``, picking either
          ``negative_potential_grid`` (if *use_negative* is True) or
          ``potential_grid``.
    use_negative : bool, default True
        When reading a per-slice grid, use ``negative_potential_grid``
        (higher values = more negative potential, better for visual emphasis).
    z_scale : float, default 1.0
        Vertical exaggeration.  ``1.0`` = true scale (Å).  Increase to make
        surface relief more visible (e.g. ``5.0``).
    colormap : str, default ``'RdYlBu_r'``
        Matplotlib colormap name for vertex colouring.
    vmin, vmax : float or None
        Clamp the colour scale.  ``None`` → use data min/max.
    mesh_name : str
        Name of the mesh object inside the GLB.

    Requires
    --------
    ``pygltflib`` (``pip install pygltflib``).

    Example
    -------
    >>> from ClayPolyhedra import export_surface_glb
    >>> export_surface_glb(results, 'electrostatic_surface.glb', z_scale=3.0)
    """
    try:
        import pygltflib
    except ImportError:
        raise ImportError(
            "pygltflib is required.  Install with:  pip install pygltflib"
        )

    import matplotlib.pyplot as _plt
    import matplotlib.colors as _mc

    # ── 1. Pull grid data ─────────────────────────────────────────────────
    if z_slice_index is None:
        # Peak-composite surface
        if 'surface_peaks' not in results:
            raise KeyError(
                "'surface_peaks' not found in results.  "
                "Re-run with return_surface_peaks=True, or pass z_slice_index."
            )
        sp   = results['surface_peaks']
        Xg   = np.asarray(sp['X_grid'],      dtype=np.float32)
        Yg   = np.asarray(sp['Y_grid'],      dtype=np.float32)
        Zg   = np.asarray(sp['peak_surface'], dtype=np.float32)
    else:
        # Accept a float OR an integer z-value (anything outside valid index range)
        n_slices = len(results['z_slices'])
        if isinstance(z_slice_index, float) or not (-n_slices <= z_slice_index < n_slices):
            z_centers = [sl['z_center'] for sl in results['z_slices']]
            z_slice_index = int(np.argmin(np.abs(np.array(z_centers) - z_slice_index)))
            print(f"  z_slice_index resolved to index {z_slice_index} "
                  f"(z = {results['z_slices'][z_slice_index]['z_center']:.2f} Å)")
        sl   = results['z_slices'][z_slice_index]
        key  = 'negative_potential_grid' if use_negative else 'potential_grid'
        Zg   = np.asarray(sl[key], dtype=np.float32)
        xc   = np.asarray(results['x_centers'], dtype=np.float32)
        yc   = np.asarray(results['y_centers'], dtype=np.float32)
        Xg, Yg = np.meshgrid(xc, yc, indexing='ij')
        Xg   = Xg.astype(np.float32)
        Yg   = Yg.astype(np.float32)

    # Ensure same shape — Z may be stored (ny, nx) while meshgrid is (nx, ny)
    if Zg.shape == (Xg.shape[1], Xg.shape[0]):
        Zg = Zg.T
    if Xg.shape != Zg.shape or Yg.shape != Zg.shape:
        raise ValueError(
            f"Grid shape mismatch: X{Xg.shape}, Y{Yg.shape}, Z{Zg.shape}"
        )

    nx, ny = Xg.shape

    # Clip potential values before scaling (matches z_axis_limit in the plotter)
    if z_clip is not None:
        Zg = np.clip(Zg, None, float(z_clip))

    # Normalize to [0, 1] so z_scale gives a predictable physical height in Blender
    # (the plotter stretches the axis the same way — z_scale=5.0 → surface spans 5 Å)
    z_range = Zg.max() - Zg.min()
    if z_range > 0:
        Zg = (Zg - Zg.min()) / z_range
    print(f"  Z range after clip/norm: [{Zg.min():.4f}, {Zg.max():.4f}]  → ×{z_scale} = 0 to {z_scale} Å in Blender")

    Zg_scaled = Zg * z_scale

    # ── 2. Vertex array ───────────────────────────────────────────────────
    # shape (nx*ny, 3)
    vertices = np.column_stack([
        Xg.ravel(), Yg.ravel(), Zg_scaled.ravel()
    ]).astype(np.float32)

    # ── 3. Vertex colours via colormap ────────────────────────────────────
    z_vals = Zg.ravel()
    _vmin  = float(vmin) if vmin is not None else float(z_vals.min())
    _vmax  = float(vmax) if vmax is not None else float(z_vals.max())
    norm   = _mc.Normalize(vmin=_vmin, vmax=_vmax, clip=True)
    cmap   = _plt.get_cmap(colormap)
    rgba_f = cmap(norm(z_vals)).astype(np.float32)   # (N, 4)  [0..1]

    # ── 4. Face index buffer (two triangles per quad cell) ─────────────────
    # vertex index for (i, j) = i*ny + j
    i_idx = np.arange(nx - 1, dtype=np.uint32)
    j_idx = np.arange(ny - 1, dtype=np.uint32)
    ii, jj = np.meshgrid(i_idx, j_idx, indexing='ij')
    ii = ii.ravel(); jj = jj.ravel()
    v00 = ii * ny + jj
    v01 = ii * ny + jj + 1
    v10 = (ii + 1) * ny + jj
    v11 = (ii + 1) * ny + jj + 1
    # triangle 1: v00, v10, v01   triangle 2: v10, v11, v01
    tri1 = np.column_stack([v00, v10, v01])
    tri2 = np.column_stack([v10, v11, v01])
    faces = np.vstack([tri1, tri2]).astype(np.uint32)   # (F, 3)

    # ── 5. Build GLB ──────────────────────────────────────────────────────
    gltf       = pygltflib.GLTF2()
    gltf.asset = pygltflib.Asset(version="2.0",
                                  generator="ClayPolyhedra.export_surface_glb")
    scene      = pygltflib.Scene(nodes=[])
    gltf.scenes.append(scene)
    gltf.scene = 0

    all_bin: list[bytes] = []
    byte_offset = 0

    def _chunk(data: bytes) -> int:
        nonlocal byte_offset
        pad = (4 - len(data) % 4) % 4
        all_bin.append(data + b'\x00' * pad)
        start = byte_offset
        byte_offset += len(data) + pad
        return start

    def _bv(offset, length, target):
        return pygltflib.BufferView(buffer=0, byteOffset=offset,
                                     byteLength=length, target=target)

    def _acc(bv_idx, ctype, count, acc_type, min_=None, max_=None):
        kw = dict(bufferView=bv_idx, byteOffset=0,
                  componentType=ctype, count=count, type=acc_type)
        if min_ is not None: kw['min'] = min_
        if max_ is not None: kw['max'] = max_
        return pygltflib.Accessor(**kw)

    # positions
    vert_bytes  = vertices.tobytes()
    vert_off    = _chunk(vert_bytes)
    # colours (FLOAT VEC4)
    col_bytes   = rgba_f.tobytes()
    col_off     = _chunk(col_bytes)
    # indices
    idx_bytes   = faces.tobytes()
    idx_off     = _chunk(idx_bytes)

    bv_vert = _bv(vert_off,  len(vert_bytes), pygltflib.ARRAY_BUFFER)
    bv_col  = _bv(col_off,   len(col_bytes),  pygltflib.ARRAY_BUFFER)
    bv_idx  = _bv(idx_off,   len(idx_bytes),  pygltflib.ELEMENT_ARRAY_BUFFER)

    bvi = len(gltf.bufferViews)
    gltf.bufferViews.extend([bv_vert, bv_col, bv_idx])

    vmin3 = vertices.min(axis=0).tolist()
    vmax3 = vertices.max(axis=0).tolist()

    acc_pos = _acc(bvi,     pygltflib.FLOAT,         len(vertices),
                   pygltflib.VEC3,  vmin3, vmax3)
    acc_col = _acc(bvi + 1, pygltflib.FLOAT,         len(rgba_f),
                   pygltflib.VEC4)
    acc_idx = _acc(bvi + 2, pygltflib.UNSIGNED_INT,  len(faces) * 3,
                   pygltflib.SCALAR)

    ai = len(gltf.accessors)
    gltf.accessors.extend([acc_pos, acc_col, acc_idx])

    mat = pygltflib.Material(
        name=mesh_name,
        pbrMetallicRoughness=pygltflib.PbrMetallicRoughness(
            metallicFactor=0.0, roughnessFactor=0.8),
        doubleSided=True,
    )
    gltf.materials.append(mat)

    prim = pygltflib.Primitive(
        attributes=pygltflib.Attributes(POSITION=ai, COLOR_0=ai + 1),
        indices=ai + 2,
        material=0,
        mode=pygltflib.TRIANGLES,
    )
    mesh = pygltflib.Mesh(name=mesh_name, primitives=[prim])
    gltf.meshes.append(mesh)
    node = pygltflib.Node(name=mesh_name, mesh=0)
    gltf.nodes.append(node)
    scene.nodes.append(0)

    combined = b''.join(all_bin)
    gltf.buffers.append(pygltflib.Buffer(byteLength=len(combined)))
    gltf.set_binary_blob(combined)
    gltf.save_binary(path)

    n_verts = len(vertices)
    n_faces = len(faces)
    print(f"  ✓ Surface GLB saved → {path}")
    print(f"    {n_verts:,} vertices  |  {n_faces:,} triangles  |  z_scale={z_scale}")


# ── Cavity surface GLB export ─────────────────────────────────────────────

def export_cavity_surface_glb(
    cavity_results,
    path: str,
    ion_type: str | None = None,
    functional_group: str | None = None,
    z_slice_index: int | float = 0,
    grid_type: str = 'density',
    z_scale: float = 5.0,
    z_clip: float | None = None,
    smoothing: bool = False,
    smoothing_sigma: float = 1.0,
    colormap: str = 'hot',
    vmin: float | None = None,
    vmax: float | None = None,
    mesh_name: str | None = None,
) -> None:
    """
    Export a cavity ion-binding surface from ``analyze_cavity_ion_binding``
    results to a Blender-ready GLB file.

    Reads the pre-computed XY grids from ``results['cavity_ion_binding']``
    and calls the same triangulation/export logic as ``export_surface_glb``.

    Parameters
    ----------
    cavity_results : dict
        Return value of ``analyze_cavity_ion_binding(compute_xy_spatial=True)``.
        Pass the full ``results`` dict (not ``results['cavity_ion_binding']``).
    path : str
        Output .glb path.
    ion_type : str, default ``'Na'``
        Ion to export (must match a key in the results).
    z_slice_index : int or float, default 0
        Index into the z-slice list, **or** a z-value in Å (float or
        out-of-range int → nearest slice).
    grid_type : str, default ``'density'``
        Which grid to export.
        - For ions: ``'density'`` (= ion_density_grid) or ``'cavity_occupancy'``
        - For functional groups: ``'density'`` (= functional_group_density_grid) or ``'cavity_occupancy'``
    z_scale : float, default 5.0
        Vertical exaggeration after normalisation.
    z_clip : float or None
        Clip values above this threshold before normalising (matches
        ``z_axis_limit`` from the plotter).
    smoothing : bool, default False
        Apply Gaussian smoothing — same as ``surface_smoothing`` in the plotter.
    smoothing_sigma : float, default 1.0
        Smoothing sigma — same as ``surface_smoothing_sigma`` in the plotter.
    colormap : str, default ``'hot'``
        Matplotlib colormap.
    vmin, vmax : float or None
        Colour-scale clamp (applied to the raw, un-clipped data for colouring).
    mesh_name : str or None
        Name of the mesh in Blender.

    Example
    -------
    >>> from ClayPolyhedra import export_cavity_surface_glb
    >>> # Ion binding
    >>> export_cavity_surface_glb(
    ...     results, 'cavity_Na_density.glb',
    ...     ion_type='Na', z_slice_index=-26.33,
    ...     grid_type='density', z_scale=10.0, z_clip=0.5, smoothing=True,
    ... )
    >>> # Organic / functional group binding
    >>> export_cavity_surface_glb(
    ...     results, 'cavity_quinolone.glb',
    ...     functional_group='quinolone', z_slice_index=-26.33,
    ...     grid_type='density', z_scale=10.0, smoothing=True,
    ... )
    """
    # ── 1. Pull the right data source ────────────────────────────────────
    use_organic = functional_group is not None

    if use_organic:
        # Organic / functional group path
        if 'cavity_organic_binding' in cavity_results:
            fg_data = cavity_results['cavity_organic_binding']['functional_group_data']
        elif 'functional_group_data' in cavity_results:
            fg_data = cavity_results['functional_group_data']
        else:
            raise KeyError("Cannot find 'functional_group_data'. "
                           "Pass the full return value of analyze_cavity_organic_binding().")
        available = list(fg_data.keys())
        matched = functional_group
        if functional_group not in available:
            for k in available:
                if k.lower() == functional_group.lower():
                    matched = k
                    break
            else:
                raise KeyError(f"Functional group '{functional_group}' not in results. "
                               f"Available: {available}")
        species_data = fg_data[matched]
        density_grid_key = 'functional_group_density_grid'
        label = matched
    else:
        # Ion path (original behaviour)
        if ion_type is None:
            raise ValueError("Provide either ion_type= or functional_group=")
        if 'cavity_ion_binding' in cavity_results:
            ion_data = cavity_results['cavity_ion_binding']['ion_data']
        elif 'ion_data' in cavity_results:
            ion_data = cavity_results['ion_data']
        else:
            raise KeyError("Cannot find 'ion_data'. "
                           "Pass the full return value of analyze_cavity_ion_binding().")
        available = list(ion_data.keys())
        matched = ion_type
        if ion_type not in available:
            for k in available:
                if k.upper() == ion_type.upper():
                    matched = k
                    break
            else:
                raise KeyError(f"Ion '{ion_type}' not in results. Available: {available}")
        species_data = ion_data[matched]
        density_grid_key = 'ion_density_grid'
        label = matched

    slices = species_data       # dict keyed by z_center float
    z_keys = sorted(slices.keys())

    # Resolve z_slice_index → z_key
    n = len(z_keys)
    if isinstance(z_slice_index, float) or not (-n <= z_slice_index < n):
        z_key = z_keys[int(np.argmin(np.abs(np.array(z_keys) - z_slice_index)))]
        print(f"  z resolved to z_center = {z_key:.2f} Å")
    else:
        z_key = z_keys[z_slice_index]

    xy = slices[z_key].get('xy_spatial')
    if xy is None:
        raise KeyError(
            f"No 'xy_spatial' data for '{matched}' at z={z_key}. "
            "Re-run with compute_xy_spatial=True.")

    # Map generic grid_type → actual dict key
    if grid_type in ('density', 'ion_density', 'functional_group_density'):
        grid_key = density_grid_key
    else:
        grid_key = 'cavity_occupancy_grid'

    if grid_key not in xy:
        raise KeyError(f"Grid '{grid_key}' not found. Available: {list(xy.keys())}")

    # Build a minimal fake-results dict in the shape export_surface_glb expects
    xc = np.asarray(xy['x_centers'])
    yc = np.asarray(xy['y_centers'])
    grid = np.asarray(xy[grid_key], dtype=np.float32)

    # Optional Gaussian smoothing — same as plot_cavity_occupancy surface mode
    if smoothing:
        from scipy.ndimage import gaussian_filter as _gf
        grid = _gf(grid, sigma=smoothing_sigma).astype(np.float32)
        print(f"  Gaussian smoothing applied (sigma={smoothing_sigma})")

    fake_results = {
        'x_centers': xc,    # export_surface_glb reads these at top level
        'y_centers': yc,
        'z_slices': [{
            'z_center':       float(z_key),
            'x_centers':      xc,
            'y_centers':      yc,
            # map the chosen grid to both potential_grid and negative_potential_grid
            'potential_grid':          grid,
            'negative_potential_grid': grid,
        }]
    }

    if mesh_name is None:
        mesh_name = f"{label}_{grid_type}"

    export_surface_glb(
        fake_results,
        path,
        z_slice_index=0,
        use_negative=False,        # both grids are the same; pick potential_grid
        z_scale=z_scale,
        z_clip=z_clip,
        colormap=colormap,
        vmin=vmin,
        vmax=vmax,
        mesh_name=mesh_name,
    )


# ── Clay network GLB export ───────────────────────────────────────────────

def export_clay_network_glb(
    clay_results,
    path: str,
    universe=None,
    z_slice_index: int = 0,
    clay_z_tolerance: float = 5.0,
    center_box: bool = True,
    si_threshold: float = 0.10,
    mg_threshold: float = 0.15,
    si_connection_threshold: float = 4.5,
    si_color: tuple = (1.0, 0.65, 0.0, 1.0),
    mg_color: tuple = (0.0, 0.39, 0.0, 1.0),
    contour_color: tuple = (0.0, 0.39, 0.0, 0.7),
    si_disc_radius: float = 0.6,
    mg_disc_radius: float = 1.2,
    connection_width: float = 0.25,
    contour_width: float = 0.15,
    n_contour_levels: int = 10,
    z_offset: float = 0.0,
    n_disc_sides: int = 12,
    combine_mg_layers: bool = True,  # Combine Mg atoms from both clay layers
    additional_formats=None,  # e.g. ['svg', 'pdf', 'png'] for 2D views with transparent background
    # Font control for 2D exports
    show_title: bool = True,
    title_fontsize: int = 14,
    title_fontweight: str = 'bold',
    label_fontsize: int = 12,
    label_fontweight: str = 'normal',
    tick_fontsize: int = 10,
) -> None:
    """
    Export the Si hexagonal network and Mg atom positions to a Blender-ready GLB.

    Uses the same atom-selection logic as the plotter when *universe* is provided
    (most accurate). Falls back to grid-based peak detection when *universe* is None.

    Parameters
    ----------
    clay_results : dict
        Return value of ``calculate_clay_spatial_distribution_xy``.
        Used for Mg contour lines (always) and as fallback for atom positions.
    path : str
        Output .glb file path.
    universe : MDAnalysis.Universe, optional
        Pass ``z_analysis.universe`` for exact atom positions (same as the plotter).
        When None, atom positions are estimated from the density grids.
    z_slice_index : int or float, default 0
        Z-slice to use.  Float or out-of-range int → treated as z-value in Å.
    clay_z_tolerance : float, default 5.0
        Z-tolerance (Å) for filtering atoms around the slice centre.
        Only used when *universe* is provided.  Match the plotter's ``clay_z_tolerance``.
    center_box : bool, default True
        Whether the universe positions are centred (subtract box_z/2 from z).
        Set to match the ``center_box`` setting of your ``ZDirectionalAnalysis``.
    combine_mg_layers : bool, default True
        If True, combines Mg atoms from both upper and lower clay layers (treats as one layer).
        If False, filters Mg atoms by z-slice (separates layers).
        The clay is one layer that's been cleaved - set True to show all Mg atoms.
    si_connection_threshold : float, default 4.5
        Max Si–Si distance (Å) for drawing a bond — match ``si_connection_threshold``
        from the plotter.
    si_color, mg_color, contour_color : tuple(4 floats)
        RGBA colours in [0, 1].
    si_disc_radius, mg_disc_radius : float
        Disc radii in Å.
    connection_width, contour_width : float
        Half-widths of ribbon geometry in Å.
    n_contour_levels : int
        Number of Mg density contour levels.
    z_offset : float
        Z-height of the overlay in Blender (Å).  Use a small positive value
        (e.g. 0.5) to sit above a surface mesh without z-fighting.
    n_disc_sides : int
        Number of sides for atom disc polygons.
    additional_formats : list of str, optional
        Additional 2D formats to export (e.g. ['svg', 'pdf', 'png']).
        Creates a matplotlib top-down view with transparent background at 300 DPI.
        Supports any matplotlib-compatible format: 'svg', 'pdf', 'png', 'eps', etc.
    show_title : bool, default True
        Whether to show title on 2D exports.
    title_fontsize : int, default 14
        Font size for the title in 2D exports.
    title_fontweight : str, default 'bold'
        Font weight for the title ('normal', 'bold', 'heavy', 'light', etc.).
    label_fontsize : int, default 12
        Font size for axis labels in 2D exports.
    label_fontweight : str, default 'normal'
        Font weight for axis labels.
    tick_fontsize : int, default 10
        Font size for axis tick labels in 2D exports.

    Example
    -------
    >>> from ClayPolyhedra import export_clay_network_glb
    >>> export_clay_network_glb(
    ...     clay_results, 'clay_network.glb',
    ...     universe=z_analysis.universe,    # same as the plotter
    ...     z_slice_index=-22,
    ...     clay_z_tolerance=60.0,           # match plotter param
    ...     si_connection_threshold=4.5,
    ...     combine_mg_layers=True,          # combine both clay layers
    ...     additional_formats=['svg', 'png'],  # export SVG and PNG
    ...     show_title=False,                # hide title
    ...     label_fontsize=22,               # larger axis labels
    ...     tick_fontsize=18                 # larger tick labels
    ... )
    """
    try:
        import pygltflib
    except ImportError:
        raise ImportError("pygltflib required.  pip install pygltflib")

    # ── helpers ──────────────────────────────────────────────────────────

    def _disc(cx, cy, cz, radius, n_sides, color):
        angles = np.linspace(0, 2 * np.pi, n_sides, endpoint=False)
        verts  = np.zeros((n_sides + 1, 3), dtype=np.float32)
        verts[0] = [cx, cy, cz]
        verts[1:, 0] = cx + radius * np.cos(angles)
        verts[1:, 1] = cy + radius * np.sin(angles)
        verts[1:, 2] = cz
        faces  = np.zeros((n_sides, 3), dtype=np.uint32)
        for i in range(n_sides):
            faces[i] = [0, i + 1, (i % n_sides) + 2 if i < n_sides - 1 else 1]
        return verts, faces, np.tile(np.array(color, dtype=np.float32), (len(verts), 1))

    def _ribbon(x1, y1, x2, y2, z, half_w, color):
        dx, dy = x2 - x1, y2 - y1
        length = np.sqrt(dx*dx + dy*dy)
        if length < 1e-6:
            return None, None, None
        nx, ny = -dy / length * half_w, dx / length * half_w
        verts = np.array([[x1+nx, y1+ny, z], [x1-nx, y1-ny, z],
                           [x2-nx, y2-ny, z], [x2+nx, y2+ny, z]], dtype=np.float32)
        return verts, np.array([[0,1,2],[0,2,3]], dtype=np.uint32), \
               np.tile(np.array(color, dtype=np.float32), (4, 1))

    def _merge(parts):
        all_v, all_f, all_c, offset = [], [], [], 0
        for v, f, c in parts:
            if v is None: continue
            all_v.append(v); all_f.append(f + offset); all_c.append(c)
            offset += len(v)
        if not all_v:
            return None, None, None
        return (np.vstack(all_v).astype(np.float32),
                np.vstack(all_f).astype(np.uint32),
                np.vstack(all_c).astype(np.float32))

    # ── 1. Resolve z-slice ────────────────────────────────────────────────
    n_slices = len(clay_results['z_slices'])
    if isinstance(z_slice_index, float) or not (-n_slices <= z_slice_index < n_slices):
        z_vals = [sl.get('z_center', i) for i, sl in enumerate(clay_results['z_slices'])]
        z_slice_index = int(np.argmin(np.abs(np.array(z_vals, dtype=float) - z_slice_index)))
    sl = clay_results['z_slices'][z_slice_index]
    z_center = sl.get('z_center', 0.0)
    xc = np.asarray(sl['x_centers'], dtype=np.float32)
    yc = np.asarray(sl['y_centers'], dtype=np.float32)
    print(f"  Using z-slice index {z_slice_index}  (z_center = {z_center:.2f} Å)")
    
    if combine_mg_layers:
        print(f"  🔗 Mg layer combination: ENABLED (showing Mg from both clay layers)")
    else:
        print(f"  🔗 Mg layer combination: DISABLED (separating Mg by layer)")

    # ── 2. Get Si / Mg XY positions ───────────────────────────────────────
    # Priority: direct atom selection from universe (same as plotter) → grid fallback
    si_xy = mg_xy = None

    if universe is not None:
        try:
            si_ag  = universe.select_atoms(
                "resname MMT and (name Si or name SI or name Sio or name SIO)")
            mgo_ag = universe.select_atoms(
                "resname MMT and (name Mgo or name MGO or name Mg or name MG)")

            def _filter_xy(ag, z_c, z_tol, cbox, skip_z_filter=False):
                """Filter atoms by XY position, optionally skipping z-filtering.
                
                Parameters
                ----------
                skip_z_filter : bool
                    If True, includes ALL atoms regardless of z-position (for combine_mg_layers).
                    If False, filters by z-slice (normal behavior).
                """
                if len(ag) == 0:
                    return np.empty((0, 2), dtype=np.float32)
                pos = ag.positions.copy()
                if cbox:
                    pos[:, 2] -= universe.dimensions[2] / 2.0
                
                if skip_z_filter:
                    # Include ALL atoms regardless of z-position
                    mask = np.ones(len(pos), dtype=bool)
                else:
                    # Original filtering: by hemisphere and z-tolerance
                    is_pos = z_c >= 0
                    region = pos[:, 2] >= 0 if is_pos else pos[:, 2] < 0
                    close  = np.abs(pos[:, 2] - z_c) <= z_tol
                    mask   = region & close
                
                return pos[mask, :2].astype(np.float32)

            # Si atoms: always filter by z-slice (remain layer-separated)
            si_xy  = _filter_xy(si_ag,  z_center, clay_z_tolerance, center_box, skip_z_filter=False)
            
            # Mg atoms: combine layers if requested
            mg_xy  = _filter_xy(mgo_ag, z_center, clay_z_tolerance, center_box, skip_z_filter=combine_mg_layers)
            
            print(f"  [universe] Si atoms: {len(si_xy)}  |  Mg atoms: {len(mg_xy)}")
        except Exception as e:
            print(f"  Warning: universe atom selection failed ({e}), falling back to grid")
            si_xy = mg_xy = None

    if si_xy is None:
        # Grid-based fallback
        from scipy.ndimage import label, center_of_mass as _com
        def _grid_xy(grid, thr):
            g = np.asarray(grid, dtype=np.float32)
            gmax = g.max()
            if gmax == 0: return np.empty((0,2), dtype=np.float32)
            lbl, n = label(g > gmax * thr)
            if n == 0: return np.empty((0,2), dtype=np.float32)
            pts = _com(g, lbl, range(1, n+1))
            return np.array([[xc[min(int(round(col)), len(xc)-1)],
                               yc[min(int(round(row)), len(yc)-1)]]
                              for row, col in pts], dtype=np.float32)
        si_xy = _grid_xy(sl.get('si_grid'), si_threshold)
        mg_xy = _grid_xy(sl.get('mg_grid'), mg_threshold)
        print(f"  [grid] Si atoms: {len(si_xy)}  |  Mg atoms: {len(mg_xy)}")

    # ── 3. Build geometry ─────────────────────────────────────────────────
    meshes = {}

    meshes['Si_atoms'] = _merge([_disc(x, y, z_offset, si_disc_radius,
                                        n_disc_sides, si_color) for x,y in si_xy])

    conn_parts = [_ribbon(si_xy[i,0], si_xy[i,1], si_xy[j,0], si_xy[j,1],
                          z_offset, connection_width, si_color)
                  for i in range(len(si_xy))
                  for j in range(i+1, len(si_xy))
                  if np.linalg.norm(si_xy[i] - si_xy[j]) <= si_connection_threshold]
    print(f"  Si connections: {len(conn_parts)}")
    meshes['Si_connections'] = _merge(conn_parts)

    meshes['Mg_atoms'] = _merge([_disc(x, y, z_offset+0.05, mg_disc_radius,
                                        n_disc_sides, mg_color) for x,y in mg_xy])

    mg_grid = np.asarray(sl.get('mg_grid'), dtype=np.float32)
    contour_parts = []
    if mg_grid is not None and mg_grid.max() > 0:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as _plt
        fig_c, ax_c = _plt.subplots()
        cs = ax_c.contour(xc, yc, mg_grid, levels=n_contour_levels)
        _plt.close(fig_c)
        for level_segs in cs.allsegs:
            for seg in level_segs:
                if len(seg) < 2:
                    continue
                for k in range(len(seg)-1):
                    contour_parts.append(
                        _ribbon(seg[k,0], seg[k,1], seg[k+1,0], seg[k+1,1],
                                z_offset+0.1, contour_width, contour_color))
    print(f"  Mg contour segments: {len(contour_parts)}")
    meshes['Mg_contours'] = _merge(contour_parts)

    # ── 3. Write GLB ──────────────────────────────────────────────────────
    gltf       = pygltflib.GLTF2()
    gltf.asset = pygltflib.Asset(version="2.0",
                                  generator="ClayPolyhedra.export_clay_network_glb")
    scene      = pygltflib.Scene(nodes=[])
    gltf.scenes.append(scene)
    gltf.scene = 0

    all_bin: list[bytes] = []
    byte_offset = 0

    def _chunk(data: bytes) -> int:
        nonlocal byte_offset
        pad = (4 - len(data) % 4) % 4
        all_bin.append(data + b'\x00' * pad)
        start = byte_offset
        byte_offset += len(data) + pad
        return start

    mesh_idx_counter = 0
    for mesh_name, (verts, faces, cols) in meshes.items():
        if verts is None or len(verts) == 0:
            continue

        vert_off  = _chunk(verts.tobytes())
        col_off   = _chunk(cols.tobytes())
        idx_off   = _chunk(faces.tobytes())

        bv_v = pygltflib.BufferView(buffer=0, byteOffset=vert_off,
                                     byteLength=len(verts.tobytes()),
                                     target=pygltflib.ARRAY_BUFFER)
        bv_c = pygltflib.BufferView(buffer=0, byteOffset=col_off,
                                     byteLength=len(cols.tobytes()),
                                     target=pygltflib.ARRAY_BUFFER)
        bv_i = pygltflib.BufferView(buffer=0, byteOffset=idx_off,
                                     byteLength=len(faces.tobytes()),
                                     target=pygltflib.ELEMENT_ARRAY_BUFFER)
        bvi = len(gltf.bufferViews)
        gltf.bufferViews.extend([bv_v, bv_c, bv_i])

        vmin3 = verts.min(axis=0).tolist()
        vmax3 = verts.max(axis=0).tolist()
        ai = len(gltf.accessors)
        gltf.accessors.append(pygltflib.Accessor(
            bufferView=bvi,   byteOffset=0, componentType=pygltflib.FLOAT,
            count=len(verts), type=pygltflib.VEC3, min=vmin3, max=vmax3))
        gltf.accessors.append(pygltflib.Accessor(
            bufferView=bvi+1, byteOffset=0, componentType=pygltflib.FLOAT,
            count=len(cols),  type=pygltflib.VEC4))
        gltf.accessors.append(pygltflib.Accessor(
            bufferView=bvi+2, byteOffset=0, componentType=pygltflib.UNSIGNED_INT,
            count=len(faces)*3, type=pygltflib.SCALAR))

        mat = pygltflib.Material(
            name=mesh_name,
            pbrMetallicRoughness=pygltflib.PbrMetallicRoughness(
                metallicFactor=0.0, roughnessFactor=0.8),
            doubleSided=True,
        )
        gltf.materials.append(mat)

        prim = pygltflib.Primitive(
            attributes=pygltflib.Attributes(POSITION=ai, COLOR_0=ai+1),
            indices=ai+2, material=len(gltf.materials)-1,
            mode=pygltflib.TRIANGLES)
        mesh = pygltflib.Mesh(name=mesh_name, primitives=[prim])
        gltf.meshes.append(mesh)
        node = pygltflib.Node(name=mesh_name, mesh=mesh_idx_counter)
        gltf.nodes.append(node)
        scene.nodes.append(len(gltf.nodes) - 1)
        mesh_idx_counter += 1

    combined = b''.join(all_bin)
    gltf.buffers.append(pygltflib.Buffer(byteLength=len(combined)))
    gltf.set_binary_blob(combined)
    gltf.save_binary(path)
    print(f"  ✓ Clay network GLB saved → {path}")
    print(f"    Meshes: {[n for n, (v,_,_) in meshes.items() if v is not None]}")

    # ── 4. Export additional 2D formats (SVG/PDF) ─────────────────────────
    if additional_formats:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle
        from matplotlib.collections import LineCollection
        import os
        
        # Create 2D top-down view
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Plot Si-Si connections
        if len(si_xy) > 1:
            si_connections = []
            for i in range(len(si_xy)):
                for j in range(i+1, len(si_xy)):
                    if np.linalg.norm(si_xy[i] - si_xy[j]) <= si_connection_threshold:
                        si_connections.append([si_xy[i], si_xy[j]])
            if si_connections:
                lc = LineCollection(si_connections, colors=si_color[:3], 
                                  linewidths=connection_width*2, alpha=si_color[3])
                ax.add_collection(lc)
                print(f"  2D view: {len(si_connections)} Si connections")
        
        # Plot Mg contours
        if mg_grid is not None and mg_grid.max() > 0:
            contour_set = ax.contour(xc, yc, mg_grid, levels=n_contour_levels,
                                    colors=[mg_color[:3]], alpha=mg_color[3],
                                    linewidths=contour_width*2)
            print(f"  2D view: {n_contour_levels} Mg contour levels")
        
        # Plot Si atoms
        for x, y in si_xy:
            circle = Circle((x, y), si_disc_radius, color=si_color[:3], 
                          alpha=si_color[3], zorder=10)
            ax.add_patch(circle)
        
        # Plot Mg atoms
        for x, y in mg_xy:
            circle = Circle((x, y), mg_disc_radius, color=mg_color[:3], 
                          alpha=mg_color[3], zorder=5)
            ax.add_patch(circle)
        
        print(f"  2D view: {len(si_xy)} Si atoms, {len(mg_xy)} Mg atoms")
        
        # Set axis properties
        ax.set_aspect('equal')
        ax.set_xlabel('X (Å)', fontsize=label_fontsize, fontweight=label_fontweight)
        ax.set_ylabel('Y (Å)', fontsize=label_fontsize, fontweight=label_fontweight)
        ax.tick_params(axis='both', which='major', labelsize=tick_fontsize)
        
        if show_title:
            ax.set_title(f'Clay Network (z = {z_center:.2f} Å)', 
                        fontsize=title_fontsize, fontweight=title_fontweight)
        
        # Auto-scale with small margin
        if len(si_xy) > 0 or len(mg_xy) > 0:
            all_xy = np.vstack([si_xy, mg_xy]) if len(mg_xy) > 0 else si_xy
            margin = 5.0  # Angstrom
            ax.set_xlim(all_xy[:, 0].min() - margin, all_xy[:, 0].max() + margin)
            ax.set_ylim(all_xy[:, 1].min() - margin, all_xy[:, 1].max() + margin)
        
        # Save additional formats
        base, _ = os.path.splitext(path)
        for fmt in additional_formats:
            fmt_filename = f"{base}.{fmt}"
            plt.savefig(fmt_filename, dpi=300, bbox_inches='tight', transparent=True)
            print(f"  ✓ Clay network {fmt.upper()} saved → {fmt_filename}")
        
        plt.close(fig)


# ── Main class ────────────────────────────────────────────────────────────

class ClayPolyhedraVisualizer:
    """
    Interactive 3D polyhedra visualiser for clay mineral structures.

    Parameters
    ----------
    source : str | MDAnalysis.Universe
        * A file path to a ``.gro`` or ``.pdb`` structure file, **or**
        * an already-loaded ``MDAnalysis.Universe`` (optionally with a
          multi-frame trajectory).
    frame : int, default -1
        Frame index to snapshot.  ``-1`` = last frame (most equilibrated
        in an NPT run).  Ignored for single-frame files.
    center_box : bool, default True
        Shift all coordinates so the box midpoint maps to the origin
        (z = 0 at the centre of the slab, consistent with ZDirectionalAnalysis).
    """

    def __init__(self, source, frame: int = -1, center_box: bool = True,
                 center_mgo: bool = False,
                 unwrap_clay: bool = False,
                 clay_selection: str = 'resname MMT or resname MM001',
                 mgo_selection: str = '(resname MMT or resname MM001) and (name Mgo or name MGO or name MGo or name mgo or name MG1 or name MG2 or name MG3 or name MG4 or name MG5 or name MG6 or name Al or name Alt or name ALT or name Ale or name ALE or name AL1 or name AL2 or name AL3 or name AL4)'):
        """
        center_mgo : bool
            When True, shift so the mean z of Mg/Al octahedral atoms = 0.
            Useful for cleaved/wrapped systems where the clay layer spans the
            full periodic box and water is in the middle. Takes precedence over
            center_box when both are True.
        unwrap_clay : bool, default False
            When True, detect if the clay slab is split across the z PBC
            boundary (clay at top + bottom of box, water in the middle) and
            shift the minority fragment so all clay atoms form one continuous
            slab. Apply this BEFORE center_box / center_mgo shifts.
        clay_selection : str
            MDAnalysis selection used to identify clay atoms for unwrap_clay.
        mgo_selection : str
            MDAnalysis selection used to find the octahedral atoms for centering.
        """
        if not HAS_MDA:
            raise ImportError(
                "MDAnalysis is required.  Install with:  pip install MDAnalysis"
            )

        # -- Load or accept the Universe --
        if isinstance(source, str):
            self.universe = mda.Universe(source)
            self._source_label = source
        elif hasattr(source, 'trajectory'):          # Universe
            self.universe = source
            self._source_label = 'MDAnalysis.Universe'
        elif hasattr(source, 'universe'):            # AtomGroup
            self.universe = source.universe
            self._source_label = 'MDAnalysis.AtomGroup'
        else:
            raise TypeError(
                f"source must be a file path or MDAnalysis Universe, got {type(source)}"
            )

        # -- Jump to the requested frame --
        n_frames = len(self.universe.trajectory)
        self.frame = frame if frame >= 0 else max(0, n_frames + frame)
        self.universe.trajectory[self.frame]

        self.center_box = center_box
        self._box = self.universe.dimensions[:3].copy()   # (lx, ly, lz)

        # -- Unwrap clay split across the z PBC boundary and center it --
        # Strategy: (1) join the two halves by shifting the minority fragment by ±lz,
        #           (2) shift ALL clay atoms so the slab centre sits at z = lz/2,
        #           (3) store the per-group corrections; apply them in show() via ts.positions.
        # With center_box=True the display shift is lz/2, so clay ends up at z=0 in display.
        self._unwrap_indices      = None   # minority-fragment atom indices
        self._unwrap_dz           = 0.0   # step-1 shift (±lz) for minority atoms
        self._clay_all_indices    = None   # ALL clay atom indices
        self._clay_center_dz      = 0.0   # step-2 shift applied to every clay atom
        if unwrap_clay:
            lz = self._box[2]
            _clay_ag = self.universe.select_atoms(clay_selection)
            if len(_clay_ag) > 0:
                _clay_z = _clay_ag.positions[:, 2]
                _z_spread = _clay_z.max() - _clay_z.min()
                if _z_spread > lz * 0.5:
                    # Identify minority fragment (smaller of the two halves)
                    _median_z = lz / 2.0
                    _lower    = _clay_ag[_clay_z < _median_z]
                    _upper    = _clay_ag[_clay_z >= _median_z]
                    if len(_lower) <= len(_upper):
                        self._unwrap_indices = _lower.indices
                        self._unwrap_dz      = lz          # shift lower UP
                    else:
                        self._unwrap_indices = _upper.indices
                        self._unwrap_dz      = -lz         # shift upper DOWN

                    # Compute mean z of the JOINED clay so we can center it at lz/2
                    _joined_z = np.where(
                        np.isin(np.arange(len(_clay_ag)), np.searchsorted(_clay_ag.indices, self._unwrap_indices)),
                        _clay_z + self._unwrap_dz,
                        _clay_z
                    )
                    _clay_center  = float(_joined_z.mean())
                    # Step-2: translation to put clay centre at lz/2
                    self._clay_center_dz   = lz / 2.0 - _clay_center
                    self._clay_all_indices = _clay_ag.indices

                    print(f"  unwrap_clay: minority fragment = {len(self._unwrap_indices)} atoms, "
                          f"step-1 dz = {self._unwrap_dz:+.2f} Å")
                    print(f"  unwrap_clay: clay centre after join = {_clay_center:.2f} Å → "
                          f"step-2 dz = {self._clay_center_dz:+.2f} Å  (target = {lz/2:.2f} Å)")
                else:
                    print(f"  unwrap_clay: no split detected (z-spread = {_z_spread:.1f} Å), skipping")
            else:
                print(f"  unwrap_clay: no clay atoms matched '{clay_selection}', skipping")

        # center_mgo / center_box set the x-y origin; z is always lz/2 when unwrap_clay
        # has been applied (clay will sit at lz/2 → display z = 0 after center_box shift).
        if center_mgo and self._unwrap_indices is None:
            # Only use center_mgo when clay is NOT being unwrapped (normal centred systems)
            _mgo_ag = self.universe.select_atoms(mgo_selection)
            if len(_mgo_ag) == 0:
                import warnings
                warnings.warn(
                    "center_mgo=True but no atoms matched mgo_selection "
                    f"'{mgo_selection}'. Falling back to center_box."
                )
                self._shift = self._box / 2.0 if center_box else np.zeros(3)
            else:
                _mean_z = float(_mgo_ag.positions[:, 2].mean())
                _xy_shift = self._box / 2.0 if center_box else np.zeros(3)
                self._shift = np.array([_xy_shift[0], _xy_shift[1], _mean_z])
                print(f"  center_mgo: Mg/Al mean z = {_mean_z:.2f} Å → used as z-origin")
        else:
            self._shift = self._box / 2.0 if center_box else np.zeros(3)

    # ── Primary public method ─────────────────────────────────────────────

    def show(
        self,
        # ---- Atom selections ----
        center_selection: str = (
            'resname MMT and (name Si or name Sit or name SIT or name Sio or name SIO '
            'or name Al or name Alt or name ALT or name Alo or name ALO '
            'or name Mg or name MG or name Mgo or name MGO)'
        ),
        ligand_selection: str = 'resname MMT and (name O* or name o*)',
        extra_selection: str | None = None,

        # ---- Spatial filters (A1/A2/A3) ----
        z_min: float | None = None,     # show only atoms with z ≥ z_min (centred coords)
        z_max: float | None = None,     # show only atoms with z ≤ z_max (centred coords)
        x_range: tuple | None = None,   # (xlo, xhi) in centred coords
        y_range: tuple | None = None,   # (ylo, yhi) in centred coords
        n_cells_x: int | None = None,   # convenience: show N unit cells along x
        n_cells_y: int | None = None,   # convenience: show N unit cells along y

        # ---- Geometry ----
        bond_cutoff: float = 2.3,         # Å  centre–O bond search radius
        face_cutoff_factor: float = 1.5,  # × bond_cutoff  → O–O edge threshold

        # ---- Appearance ----
        alpha: float = 0.75,              # polyhedra face opacity
        show_center_atoms: bool = True,   # render centre atoms as spheres
        show_ligand_atoms: bool = False,  # render O atoms as tiny spheres
        show_atoms: bool = True,          # master toggle: False hides all atom spheres
        atom_scale: float = 0.25,         # legacy size multiplier (centre=atom_scale×8, ligand=atom_scale×5)
        center_atom_size: float | None = None,  # direct marker size in Plotly units (overrides atom_scale×8; default≈2)
        ligand_atom_size: float | None = None,  # direct marker size in Plotly units (overrides atom_scale×5; default≈1.25)
        show_box: bool = True,            # draw unit-cell wireframe
        show_edge_lines: bool = False,     # C1: thin Scatter3d outlines on every triangle edge
        edge_line_width: float = 1.0,      # C1: global edge line width (pt)
        edge_line_color: str | None = None, # C1: global edge colour (None = auto-darken face colour)

        # ---- Ditrigonal cavity analysis (D1–D5) ----
        show_cavity_rings: bool = False,     # D1+D2: detect rings & render hexagonal outlines
        cavity_line_color: str = 'black',    # D2: ring outline colour
        cavity_line_width: float = 2.0,      # D2: ring outline width (pt)
        show_cavity_fill: bool = False,      # D4: fill rings coloured by α distortion
        cavity_fill_alpha: float = 0.35,     # D4: fill opacity
        cavity_fill_cmap: str = 'RdYlGn',   # D4: Plotly colorscale name for α → colour
        show_cavity_colorbar: bool = True,   # D4: show/hide the α colorbar
        show_cavity_labels: bool = False,    # D5: text label α at each cavity centroid
        cavity_label_fontsize: int = 10,     # D5: label font size (pt)

        background_color: str = 'white',   # C2: pass 'dark' for poster-art dark background

        # ---- Per-element colour overrides ----
        element_colors: dict | None = None,       # e.g. {'Si': '#FFA500', 'Mg': 'green'}
        element_alpha:  dict | None = None,       # e.g. {'Sit': 1.0, 'Mg': 0.5}  (falls back to alpha)
        element_edge_width: dict | None = None,   # e.g. {'Sit': 2.0, 'Mg': 0.5}  (falls back to edge_line_width)
        element_edge_color: dict | None = None,   # e.g. {'Sit': '#222200'}  (falls back to edge_line_color / auto)

        # ---- Figure layout ----
        width: int = 950,
        height: int = 700,
        title: str = 'Clay Polyhedra',
        camera: str | None = None,         # C3: 'top' | 'side' | 'iso'  (None = Plotly auto)
        show_axes: bool = True,            # False = hide all axes/labels/ticks/title for poster art
        save_png: str | None = None,        # path to save a transparent-background PNG via kaleido
        save_png_camera: str | None = None, # camera preset used only for the PNG (overrides 'camera')
        save_glb: str | None = None,        # path to save a Blender-ready GLB (glTF binary) file
        z_exclude: tuple | None = None,     # (z_lo, z_hi) exclude this z range (water in middle of cleaved systems)
    ) -> go.Figure:
        """
        Build and return a Plotly Figure containing the polyhedra mesh.

        Parameters
        ----------
        center_selection : str
            MDAnalysis selection string for the *central* atoms of each
            polyhedron (Si, Al, Mg …).
        ligand_selection : str
            MDAnalysis selection string for the *vertex* atoms of the
            polyhedra (typically all O atoms in the clay layer).
        extra_selection : str or None
            Optional additional atoms to render as spheres (e.g. ions,
            water oxygens).  Accepts an MDAnalysis selection string.
        bond_cutoff : float
            Maximum centre–ligand distance (Å) for building a bond.
            Default 2.3 Å covers both Si–O (~1.62 Å) and Mg/Al–O (~2.1 Å).
        face_cutoff_factor : float
            Multiplied by *bond_cutoff* to give the O–O distance threshold
            for accepting a triangular face.  Default 1.5 → 3.45 Å.
        alpha : float
            Polyhedra face transparency (0 = invisible, 1 = opaque).
        show_center_atoms : bool
            Render Si/Al/Mg centre atoms as coloured spheres on top of
            the polyhedra.
        show_ligand_atoms : bool
            Render O ligand atoms as small spheres.
        atom_scale : float
            Scaling factor for sphere marker sizes.
        show_box : bool
            Draw the unit-cell box as a black wireframe.
        element_colors : dict, optional
            Override default colours per element, e.g.
            ``{'Si': '#FFA500', 'Mg': (0.2, 0.8, 0.2)}``.
        width, height : int
            Plotly figure dimensions in pixels.
        title : str
            Figure title.

        Returns
        -------
        plotly.graph_objects.Figure
        """
        # Ensure we are at the right frame
        self.universe.trajectory[self.frame]

        # Re-apply clay unwrap + centering (positions reset each frame load)
        # Step 1: join the two clay halves (minority fragment)
        if self._unwrap_indices is not None and len(self._unwrap_indices) > 0:
            self.universe.trajectory.ts.positions[self._unwrap_indices, 2] += self._unwrap_dz
        # Step 2: translate all clay atoms so the slab sits at z = lz/2
        if self._clay_all_indices is not None and self._clay_center_dz != 0.0:
            self.universe.trajectory.ts.positions[self._clay_all_indices, 2] += self._clay_center_dz

        # Merge colour overrides
        elt_colors = dict(_ELEMENT_COLORS)
        if element_colors:
            for k, v in element_colors.items():
                elt_colors[k.capitalize()] = _parse_color(v)

        # Merge per-element alpha overrides (B1)
        elt_alpha: dict[str, float] = {}
        if element_alpha:
            for k, v in element_alpha.items():
                elt_alpha[k.capitalize()] = float(v)

        # Merge per-element edge-width overrides
        elt_edge_width: dict[str, float] = {}
        if element_edge_width:
            for k, v in element_edge_width.items():
                elt_edge_width[k.capitalize()] = float(v)

        # Merge per-element edge-colour overrides
        elt_edge_color: dict[str, str] = {}
        if element_edge_color:
            for k, v in element_edge_color.items():
                elt_edge_color[k.capitalize()] = _rgb_to_hex(_parse_color(v))

        lx, ly, lz = self._box
        shift = self._shift

        # Select atom groups
        center_ag = self.universe.select_atoms(center_selection)
        ligand_ag = self.universe.select_atoms(ligand_selection)

        if len(center_ag) == 0:
            raise ValueError(
                f"No atoms matched center_selection='{center_selection}'\n"
                "Try inspecting atom names with:  u.select_atoms('resname MMT').names"
            )
        if len(ligand_ag) == 0:
            raise ValueError(
                f"No atoms matched ligand_selection='{ligand_selection}'"
            )

        print(f"📐 ClayPolyhedraVisualizer  (frame {self.frame})")
        print(f"  Box          : {lx:.2f} × {ly:.2f} × {lz:.2f} Å")
        print(f"  Centre atoms : {len(center_ag)}")
        print(f"  Ligand atoms : {len(ligand_ag)}")
        print(f"  bond_cutoff  : {bond_cutoff:.2f} Å")
        print(f"  face_cutoff  : {bond_cutoff * face_cutoff_factor:.2f} Å")

        center_pos = center_ag.positions - shift
        ligand_pos = ligand_ag.positions - shift

        # ── Apply minimum-image convention in z after centering ──────────────
        # Needed when the clay layer straddles the PBC boundary (cleaved/wrapped
        # systems with center_mgo=True).  Maps any z outside [-lz/2, +lz/2]
        # back into that range (e.g. raw z=84 with lz=87 → -3 Å).
        # This is a no-op for atoms already inside [-lz/2, +lz/2].
        center_pos[:, 2] -= lz * np.round(center_pos[:, 2] / lz)
        ligand_pos[:, 2] -= lz * np.round(ligand_pos[:, 2] / lz)

        # ── A3: resolve n_cells shortcuts → x_range / y_range ──────────────
        # Estimate unit cell dimensions from the simulation box.
        # MMT a ≈ 5.18 Å, b ≈ 9.0 Å — derive by rounding box / expected cell.
        if n_cells_x is not None and x_range is None:
            _a = lx / max(1, round(lx / 5.18))
            x_range = (-lx / 2, -lx / 2 + n_cells_x * _a)
        if n_cells_y is not None and y_range is None:
            _b = ly / max(1, round(ly / 9.0))
            y_range = (-ly / 2, -ly / 2 + n_cells_y * _b)

        # ── A1 + A2: spatial filtering of centre atoms ───────────────────────
        # Ligands get extra padding = bond_cutoff so that centre atoms near
        # a boundary still find all their oxygens.
        _pad = bond_cutoff
        c_mask = np.ones(len(center_ag), dtype=bool)
        if z_min   is not None: c_mask &= (center_pos[:, 2] >= z_min)
        if z_max   is not None: c_mask &= (center_pos[:, 2] <= z_max)
        if x_range is not None: c_mask &= (center_pos[:, 0] >= x_range[0]) & (center_pos[:, 0] <= x_range[1])
        if y_range is not None: c_mask &= (center_pos[:, 1] >= y_range[0]) & (center_pos[:, 1] <= y_range[1])
        # Exclude the middle water region in cleaved/wrapped systems
        if z_exclude is not None:
            c_mask &= ~((center_pos[:, 2] >= z_exclude[0]) & (center_pos[:, 2] <= z_exclude[1]))

        if not np.any(c_mask):
            raise ValueError(
                "No centre atoms remain after spatial filtering. "
                "Check z_min/z_max/x_range/y_range values."
            )

        center_ag  = center_ag[c_mask]
        center_pos = center_pos[c_mask]

        l_mask = np.ones(len(ligand_ag), dtype=bool)
        if z_min   is not None: l_mask &= (ligand_pos[:, 2] >= z_min   - _pad)
        if z_max   is not None: l_mask &= (ligand_pos[:, 2] <= z_max   + _pad)
        # NOTE: x_range / y_range are intentionally NOT applied to the ligand
        # mask.  A crop boundary may bisect a unit cell: the PBC image of a
        # ligand (e.g. near +lx/2 for a centre near -lx/2) would be excluded
        # by a simple Cartesian bound even with _pad.  capped_distance uses
        # box-PBC internally, and the minimum-image unwrap in
        # _build_polyhedra_traces ensures correct vertex placement, so all
        # ligands must remain available for edge-crop centres to build
        # complete polyhedra.

        ligand_ag  = ligand_ag[l_mask]
        ligand_pos = ligand_pos[l_mask]

        if any(v is not None for v in (z_min, z_max, x_range, y_range)):
            print(f"  → After spatial filter: {len(center_ag)} centres, {len(ligand_ag)} ligands")

        # ---- Build polyhedra ----
        face_cutoff = bond_cutoff * face_cutoff_factor
        poly_traces = self._build_polyhedra_traces(
            center_ag, center_pos, ligand_pos,
            bond_cutoff, face_cutoff, alpha, elt_colors, elt_alpha,
            show_edge_lines=show_edge_lines,
            edge_line_width=edge_line_width,
            edge_line_color=edge_line_color,
            elt_edge_width=elt_edge_width,
            elt_edge_color=elt_edge_color,
        )

        traces: list = poly_traces

        # ---- Optional atom spheres ----
        _c_size = center_atom_size if center_atom_size is not None else atom_scale * 8
        _l_size = ligand_atom_size  if ligand_atom_size  is not None else atom_scale * 5
        if show_atoms and show_center_atoms:
            traces += self._atom_spheres(
                center_ag, center_pos, elt_colors,
                size=_c_size, opacity=0.95, group='centres',
            )
        if show_atoms and show_ligand_atoms:
            traces += self._atom_spheres(
                ligand_ag, ligand_pos, elt_colors,
                size=_l_size, opacity=0.7, group='ligands',
            )

        # ---- Extra atoms ----
        if extra_selection is not None:
            extra_ag = self.universe.select_atoms(extra_selection)
            extra_pos = extra_ag.positions - shift
            traces += self._atom_spheres(
                extra_ag, extra_pos, elt_colors,
                size=atom_scale * 8, opacity=0.9, group='extra',
            )
            print(f"  Extra atoms  : {len(extra_ag)}")

        # ---- Unit cell box ----
        if show_box:
            _zc = (z_min, z_max) if (z_min is not None or z_max is not None) else None
            traces.append(self._box_trace(lx, ly, lz, shift,
                                          z_clamp=_zc,
                                          x_clamp=x_range,
                                          y_clamp=y_range))

        # ---- Ditrigonal cavity analysis (D1–D5) ----
        if show_cavity_rings:
            _rings = self._find_ditrigonal_rings(
                center_ag, center_pos, ligand_pos, bond_cutoff
            )
            if _rings:
                _av = [r['alpha'] for r in _rings]
                print(f"  Ditrigonal rings : {len(_rings)} cavities  "
                      f"α = {min(_av):.1f}°–{max(_av):.1f}°  "
                      f"(mean {sum(_av)/len(_av):.1f}°)")
                traces += self._build_cavity_traces(
                    _rings,
                    cavity_line_color=cavity_line_color,
                    cavity_line_width=cavity_line_width,
                    show_fill=show_cavity_fill,
                    fill_alpha=cavity_fill_alpha,
                    fill_cmap=cavity_fill_cmap,
                    show_colorbar=show_cavity_colorbar,
                    show_labels=show_cavity_labels,
                    label_fontsize=cavity_label_fontsize,
                )
            else:
                print("  ⚠ No 6-membered Si rings detected. "
                      "Ensure Si atoms are included in center_selection.")

        # ---- Build scene axis kwargs (honour spatial filters) ----
        _xax = dict(title='X (Å)', showbackground=True, backgroundcolor='rgb(240,240,255)')
        _yax = dict(title='Y (Å)', showbackground=True, backgroundcolor='rgb(240,255,240)')
        _zax = dict(title='Z (Å)', showbackground=True, backgroundcolor='rgb(255,245,245)')
        _margin = 1.5   # small padding around the clipped region (Å)
        if z_min is not None or z_max is not None:
            _z0 = (z_min if z_min is not None else -lz / 2) - _margin
            _z1 = (z_max if z_max is not None else  lz / 2) + _margin
            _zax['range'] = [_z0, _z1]
        if x_range is not None:
            _xax['range'] = [x_range[0] - _margin, x_range[1] + _margin]
        if y_range is not None:
            _yax['range'] = [y_range[0] - _margin, y_range[1] + _margin]

        # ---- C2: background_color preset ----
        _bg = '#080820' if background_color == 'dark' else background_color
        if background_color == 'dark':
            _xax.update(backgroundcolor='rgb(15,15,40)',
                        gridcolor='rgba(140,140,180,0.35)',
                        zerolinecolor='rgba(140,140,180,0.35)')
            _yax.update(backgroundcolor='rgb(15,40,15)',
                        gridcolor='rgba(140,140,180,0.35)',
                        zerolinecolor='rgba(140,140,180,0.35)')
            _zax.update(backgroundcolor='rgb(40,15,15)',
                        gridcolor='rgba(140,140,180,0.35)',
                        zerolinecolor='rgba(140,140,180,0.35)')
            _legend_style = dict(x=0.02, y=0.98,
                                 bgcolor='rgba(20,20,50,0.85)',
                                 font=dict(color='white'))
        else:
            _legend_style = dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.8)')

        # ---- C3: camera preset ----
        _CAMERA_PRESETS: dict[str, dict] = {
            'top':  dict(eye=dict(x=0,    y=0,    z=2.5),
                         up=dict(x=0, y=1, z=0),
                         center=dict(x=0, y=0, z=0)),
            'side': dict(eye=dict(x=0,    y=-2.5, z=0.3),
                         up=dict(x=0, y=0, z=1),
                         center=dict(x=0, y=0, z=0)),
            'iso':  dict(eye=dict(x=1.25, y=1.25, z=1.25),
                         up=dict(x=0, y=0, z=1),
                         center=dict(x=0, y=0, z=0)),
        }
        _scene_camera: dict = {}
        if camera is not None:
            _cam_key = camera.lower()
            if _cam_key not in _CAMERA_PRESETS:
                raise ValueError(
                    f"camera={camera!r} not recognised. "
                    f"Choose from: {list(_CAMERA_PRESETS)}"
                )
            _scene_camera = _CAMERA_PRESETS[_cam_key]

        # ---- Assemble figure ----
        fig = go.Figure(data=traces)
        _scene_kw = dict(
            xaxis=_xax,
            yaxis=_yax,
            zaxis=_zax,
            aspectmode='data',
        )
        if _scene_camera:
            _scene_kw['camera'] = _scene_camera

        # ---- Poster mode: hide all axes, labels, ticks, legend, title ----
        if not show_axes:
            _hidden_ax = dict(visible=False, showbackground=False)
            _scene_kw['xaxis'] = _hidden_ax
            _scene_kw['yaxis'] = _hidden_ax
            _scene_kw['zaxis'] = _hidden_ax

        fig.update_layout(
            title=dict(text='' if not show_axes else title, font=dict(size=16)),
            width=width,
            height=height,
            paper_bgcolor=_bg,
            scene=_scene_kw,
            legend=_legend_style if show_axes else dict(visible=False),
            showlegend=show_axes,
            margin=dict(l=0, r=0, b=0, t=0 if not show_axes else 45),
        )

        # ---- PNG export with transparent background ----
        if save_png is not None:
            try:
                import kaleido  # noqa: F401 — presence check only
            except ImportError:
                raise ImportError(
                    "kaleido is required for PNG export. "
                    "Install it with:  pip install kaleido"
                )
            # Temporarily override paper_bgcolor to transparent for the export,
            # then restore so the returned figure still looks correct in the
            # notebook.
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)')
            # Optionally override the camera just for this PNG
            if save_png_camera is not None:
                _PNG_CAM_KEY = save_png_camera.lower()
                if _PNG_CAM_KEY not in _CAMERA_PRESETS:
                    raise ValueError(
                        f"save_png_camera={save_png_camera!r} not recognised. "
                        f"Choose from: {list(_CAMERA_PRESETS)}"
                    )
                fig.update_layout(scene_camera=_CAMERA_PRESETS[_PNG_CAM_KEY])
            fig.write_image(save_png)
            # Restore original appearance
            fig.update_layout(paper_bgcolor=_bg)
            if save_png_camera is not None:
                fig.update_layout(scene_camera=_scene_camera if _scene_camera else {})
            print(f"  💾 Saved transparent PNG → {save_png}")

        # ---- GLB export for Blender ----
        if save_glb is not None:
            _write_glb(fig, save_glb)
            print(f"  💾 Saved Blender GLB → {save_glb}")

        return fig

    # ── Private helpers ────────────────────────────────────────────────────

    def _build_polyhedra_traces(
        self,
        center_ag,
        center_pos: np.ndarray,
        ligand_pos: np.ndarray,
        bond_cutoff: float,
        face_cutoff: float,
        alpha: float,
        elt_colors: dict,
        elt_alpha: dict,
        show_edge_lines: bool = False,
        edge_line_width: float = 1.0,
        edge_line_color: str | None = None,
        elt_edge_width: dict | None = None,
        elt_edge_color: dict | None = None,
    ) -> list:
        """
        Core polyhedra builder.

        For each centre atom:
          1. Collect its ligand neighbours (within bond_cutoff).
          2. Enumerate all triplets of those neighbours.
          3. Accept triplets where all O–O distances < face_cutoff.
          4. Accumulate vertices + face indices, grouped by element.
        """
        box = self.universe.dimensions   # needed for capped_distance

        # Re-derive raw (unshifted) positions from the already-shifted arrays.
        # center_pos = center_ag.positions - shift  →  raw = center_pos + shift
        c_pos_raw = center_pos + self._shift
        l_pos_raw = ligand_pos + self._shift

        # Recalculate with shifted positions for display but search with raw
        # (avoids wrapping artefacts; clay O atoms are compact)
        pairs, _d = capped_distance(c_pos_raw, l_pos_raw, bond_cutoff, box=box)

        if len(pairs) == 0:
            print("  ⚠ No centre–ligand bonds found.  "
                  f"Increase bond_cutoff (current: {bond_cutoff:.2f} Å).")
            return []

        # Group ligand indices by centre index
        c2l: dict[int, list[int]] = defaultdict(list)
        for ci, li in pairs:
            c2l[int(ci)].append(int(li))

        # Accumulate per-element mesh data
        mesh: dict[str, dict] = defaultdict(
            lambda: dict(vx=[], vy=[], vz=[], fi=[], fj=[], fk=[])
        )
        n_poly_total = 0

        for ci, lig_idx in c2l.items():
            if len(lig_idx) < 3:
                continue

            element = _element_from_name(center_ag[ci].name)
            n_lig = len(lig_idx)

            # Ligand positions (shifted/centred) — unwrapped relative to the
            # centre atom using the minimum-image convention so that polyhedra
            # spanning the periodic box boundary are built correctly.
            # Replicates show_atom.m:  dr = l_pos - c_pos;
            #                          dr = dr - box .* round(dr ./ box);
            c_center = center_pos[ci]                          # (3,)
            delta = ligand_pos[lig_idx] - c_center             # (n_lig, 3)
            delta -= self._box * np.round(delta / self._box)   # minimum image
            lpos = c_center + delta                            # unwrapped (3,)

            # Pairwise O–O distances — correct for all polyhedra including edge ones
            diff = lpos[:, None, :] - lpos[None, :, :]   # (n, n, 3)
            d_lig = np.sqrt((diff ** 2).sum(axis=-1))      # (n, n)

            # Triangular face enumeration
            md = mesh[element]
            base = len(md['vx'])

            for pos in lpos:
                md['vx'].append(float(pos[0]))
                md['vy'].append(float(pos[1]))
                md['vz'].append(float(pos[2]))

            for ik in range(n_lig):
                for il in range(ik + 1, n_lig):
                    if d_lig[ik, il] >= face_cutoff:
                        continue
                    for im in range(il + 1, n_lig):
                        if (d_lig[ik, im] < face_cutoff and
                                d_lig[il, im] < face_cutoff):
                            md['fi'].append(base + ik)
                            md['fj'].append(base + il)
                            md['fk'].append(base + im)

            n_poly_total += 1

        print(f"  Polyhedra built: {n_poly_total} centres, "
              f"{sum(len(m['fi']) for m in mesh.values())} triangular faces")

        # ---- Convert to Plotly Mesh3d traces ----
        # Si tetrahedra MUST be rendered last so WebGL alpha blending keeps
        # them visible when Al/Mg octahedra overlap in the same spatial region.
        # Elements rendered later are drawn "on top" in Plotly's WebGL pipeline.
        _RENDER_PRIORITY = {'Mg': 0, 'Mgo': 0, 'Al': 1, 'Alt': 1, 'Ale': 1, 'Alo': 1,
                            'Si': 2, 'Sit': 2, 'Sio': 2}
        render_order = sorted(mesh.keys(), key=lambda e: _RENDER_PRIORITY.get(e, 1))
        traces = []
        for element in render_order:
            md = mesh[element]
            if not md['fi']:
                continue
            rgb      = elt_colors.get(element, _DEFAULT_COLOR)
            f_color  = _face_color(rgb)
            e_color  = _edge_color(rgb)
            opacity  = elt_alpha.get(element, alpha)   # per-element override or global fallback

            traces.append(go.Mesh3d(
                x=md['vx'], y=md['vy'], z=md['vz'],
                i=md['fi'], j=md['fj'], k=md['fk'],
                color=_rgb_to_hex(f_color),
                opacity=opacity,
                flatshading=False,
                lighting=dict(
                    ambient=0.45,
                    diffuse=0.65,
                    specular=0.25,
                    roughness=0.55,
                    fresnel=0.15,
                ),
                lightposition=dict(x=200, y=400, z=500),
                name=f'{element} polyhedra',
                showlegend=True,
                hoverinfo='skip',
            ))

            # C1: edge outlines — one Scatter3d per element, unique edges only
            if show_edge_lines:
                edge_set: set[tuple[int, int]] = set()
                for fi, fj, fk in zip(md['fi'], md['fj'], md['fk']):
                    edge_set.add((min(fi, fj), max(fi, fj)))
                    edge_set.add((min(fj, fk), max(fj, fk)))
                    edge_set.add((min(fi, fk), max(fi, fk)))
                vx, vy, vz = md['vx'], md['vy'], md['vz']
                xs: list = []
                ys: list = []
                zs: list = []
                for a, b in edge_set:
                    xs += [vx[a], vx[b], None]
                    ys += [vy[a], vy[b], None]
                    zs += [vz[a], vz[b], None]
                # Resolve per-element width (fallback to global)
                _ew = (elt_edge_width or {}).get(element, edge_line_width)
                # Resolve per-element colour (per-element → global → auto-darken face)
                if (elt_edge_color or {}).get(element):
                    _ec = elt_edge_color[element]   # already normalised to hex in show()
                elif edge_line_color is not None:
                    _ec = edge_line_color
                else:
                    _ec = _rgb_to_hex(tuple(c * 0.55 for c in f_color))
                traces.append(go.Scatter3d(
                    x=xs, y=ys, z=zs,
                    mode='lines',
                    line=dict(color=_ec, width=_ew),
                    name=f'{element} edges',
                    showlegend=False,
                    hoverinfo='skip',
                ))

        return traces

    # ── Ditrigonal cavity helpers (D1–D5) ─────────────────────────────────

    def _find_ditrigonal_rings(
        self,
        center_ag,
        center_pos: np.ndarray,   # shifted (centred) Si+Al+Mg positions
        ligand_pos: np.ndarray,   # shifted (centred) O positions
        bond_cutoff: float,
    ) -> list[dict]:
        """
        Detect all 6-membered rings of Si tetrahedra (ditrigonal cavities).

        Algorithm
        ---------
        1. Filter centre atoms for Si-type elements only.
        2. Build Si → ligand-O neighbour map via capped_distance (PBC-aware).
        3. Build Si–Si adjacency: two Si are connected when they share ≥1 O.
        4. Enumerate all 6-cycles with iterative DFS (each cycle found once
           by starting only from the minimum-index node).
        5. For each cycle extract the 6 bridging O atoms (one per Si–Si edge)
           with minimum-image unwrapping so the hexagon is spatially coherent.
        6. Compute ditrigonal rotation angle α.

        Returns
        -------
        list of dicts, each containing:
          'si_cycle'   – list[int] of 6 centre-array indices (Si only)
          'o_positions' – (6, 3) ndarray of ordered bridging-O positions
          'centroid'   – (3,) ring centroid
          'alpha'      – mean |interior_angle − 120°| in degrees
          'alpha_per_vertex' – (6,) signed deviations from 120°
        """
        _SI_ELEMENTS = {'Si', 'Sit', 'Sio'}

        # --- 1. Identify Si atoms within the (filtered) centre array ---
        si_local = np.array(
            [i for i, a in enumerate(center_ag)
             if _element_from_name(a.name) in _SI_ELEMENTS],
            dtype=int,
        )
        if len(si_local) < 6:
            return []

        si_pos  = center_pos[si_local]              # (n_si, 3) centred
        n_si    = len(si_local)

        # --- 2. Si → O neighbour sets (PBC-aware capped_distance) ---
        box      = self.universe.dimensions
        si_raw   = si_pos  + self._shift
        lig_raw  = ligand_pos + self._shift
        pairs, _ = capped_distance(si_raw, lig_raw, bond_cutoff, box=box)

        si_to_o: dict[int, set[int]] = {i: set() for i in range(n_si)}
        for si_loc, o_loc in pairs:
            si_to_o[int(si_loc)].add(int(o_loc))

        # --- 3. Si–Si adjacency via shared O ---
        adj: dict[int, list[int]] = {i: [] for i in range(n_si)}
        shared_o_lookup: dict[tuple[int, int], int] = {}  # (i,j) -> o_idx
        for i in range(n_si):
            for j in range(i + 1, n_si):
                shared = si_to_o[i] & si_to_o[j]
                if shared:
                    adj[i].append(j)
                    adj[j].append(i)
                    # Store the bridging O index (take first if ambiguous)
                    o_idx = next(iter(shared))
                    shared_o_lookup[(i, j)] = o_idx
                    shared_o_lookup[(j, i)] = o_idx

        # --- 4. Iterative DFS: find all 6-cycles ---
        seen_canonical: set[tuple[int, ...]] = set()
        raw_cycles: list[list[int]] = []

        for start in range(n_si):
            stack: list[list[int]] = [[start]]
            while stack:
                path = stack.pop()
                node = path[-1]
                depth = len(path)
                if depth == 6:
                    if start in adj.get(node, []):
                        canonical = tuple(sorted(path))
                        if canonical not in seen_canonical:
                            seen_canonical.add(canonical)
                            raw_cycles.append(list(path))
                    continue
                for nbr in adj.get(node, []):
                    if nbr > start and nbr not in path:
                        stack.append(path + [nbr])

        # --- 5. Extract ordered O positions for each ring ---
        rings: list[dict] = []
        for cycle in raw_cycles:
            n = len(cycle)  # always 6
            o_pos_list: list[np.ndarray] = []
            valid = True
            for k in range(n):
                si_i, si_j = cycle[k], cycle[(k + 1) % n]
                pair = (si_i, si_j)
                if pair not in shared_o_lookup:
                    valid = False
                    break
                o_idx   = shared_o_lookup[pair]
                # Minimum-image unwrap O relative to its Si
                c_si    = si_pos[si_i]
                delta   = ligand_pos[o_idx] - c_si
                delta  -= self._box * np.round(delta / self._box)
                o_pos_list.append(c_si + delta)

            if not valid:
                continue

            o_pos = np.array(o_pos_list)  # (6, 3)

            # Ensure all O atoms are spatially coherent (unwrap relative to O_0)
            for k in range(1, 6):
                delta   = o_pos[k] - o_pos[0]
                delta  -= self._box * np.round(delta / self._box)
                o_pos[k] = o_pos[0] + delta

            centroid = o_pos.mean(axis=0)

            # --- 6. Compute α ---
            alpha, alpha_pv = _compute_ditrigonal_alpha(o_pos)

            rings.append(dict(
                si_cycle=cycle,
                o_positions=o_pos,
                centroid=centroid,
                alpha=alpha,
                alpha_per_vertex=alpha_pv,
            ))

        return rings

    def _build_cavity_traces(
        self,
        rings: list[dict],
        cavity_line_color: str,
        cavity_line_width: float,
        show_fill: bool,
        fill_alpha: float,
        fill_cmap: str,
        show_colorbar: bool = True,
        show_labels: bool = False,
        label_fontsize: int = 10,
    ) -> list:
        """
        Build Plotly traces for ditrigonal cavity visualisation.

        D2  – closed Scatter3d ring outlines
        D4  – Mesh3d fill triangulated from centroid, intensity = α
        D5  – Scatter3d text labels at centroids
        """
        if not rings:
            return []

        traces: list = []

        # ── D2: ring outlines ─────────────────────────────────────────────
        xs: list = []
        ys: list = []
        zs: list = []
        for ring in rings:
            o = ring['o_positions']    # (6, 3)
            for k in range(6):
                xs.append(float(o[k, 0]))
                ys.append(float(o[k, 1]))
                zs.append(float(o[k, 2]))
            # close polygon
            xs.append(float(o[0, 0]))
            ys.append(float(o[0, 1]))
            zs.append(float(o[0, 2]))
            # separator between rings
            xs.append(None); ys.append(None); zs.append(None)

        traces.append(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode='lines',
            line=dict(color=cavity_line_color, width=cavity_line_width),
            name='ditrigonal cavities',
            showlegend=True,
            hoverinfo='skip',
        ))

        # ── D4: cavity fill (single Mesh3d with α intensity colorscale) ──
        if show_fill:
            all_alphas = [r['alpha'] for r in rings]
            cmin = float(min(all_alphas))
            cmax = float(max(all_alphas))
            if cmax <= cmin:
                cmax = cmin + 1.0

            vx_f: list = []
            vy_f: list = []
            vz_f: list = []
            fi_f: list = []
            fj_f: list = []
            fk_f: list = []
            inten: list = []

            for r_idx, ring in enumerate(rings):
                o   = ring['o_positions']    # (6, 3)
                cen = ring['centroid']       # (3,)
                a   = ring['alpha']
                base = r_idx * 7             # 6 O vertices + 1 centroid

                for k in range(6):
                    vx_f.append(float(o[k, 0]))
                    vy_f.append(float(o[k, 1]))
                    vz_f.append(float(o[k, 2]))
                    inten.append(a)
                vx_f.append(float(cen[0]))
                vy_f.append(float(cen[1]))
                vz_f.append(float(cen[2]))
                inten.append(a)

                # 6 triangles: centroid(base+6) – O_k(base+k) – O_{k+1}(base+(k+1)%6)
                for k in range(6):
                    fi_f.append(base + 6)
                    fj_f.append(base + k)
                    fk_f.append(base + (k + 1) % 6)

            traces.append(go.Mesh3d(
                x=vx_f, y=vy_f, z=vz_f,
                i=fi_f, j=fj_f, k=fk_f,
                intensity=inten,
                intensitymode='vertex',
                colorscale=fill_cmap,
                cmin=cmin,
                cmax=cmax,
                opacity=fill_alpha,
                flatshading=True,
                showscale=show_colorbar,
                colorbar=dict(
                    title=dict(text='α (°)', side='right'),
                    thickness=12,
                    len=0.45,
                    x=1.02,
                ),
                name='cavity fill (α)',
                showlegend=False,
                hoverinfo='skip',
            ))

        # ── D5: α text labels at centroids ─────────────────────────────
        if show_labels:
            cx = [float(r['centroid'][0]) for r in rings]
            cy = [float(r['centroid'][1]) for r in rings]
            cz = [float(r['centroid'][2]) for r in rings]
            texts = [f"{r['alpha']:.1f}°" for r in rings]
            traces.append(go.Scatter3d(
                x=cx, y=cy, z=cz,
                mode='text',
                text=texts,
                textfont=dict(size=label_fontsize, color='white'),
                name='α labels',
                showlegend=False,
                hoverinfo='skip',
            ))

        return traces

    @staticmethod
    def _atom_spheres(
        ag,
        positions: np.ndarray,
        elt_colors: dict,
        size: float,
        opacity: float,
        group: str,
    ) -> list:
        """One Scatter3d marker trace per unique element."""
        by_el: dict[str, dict] = defaultdict(lambda: dict(x=[], y=[], z=[], names=[]))

        for i, atom in enumerate(ag):
            el = _element_from_name(atom.name)
            by_el[el]['x'].append(float(positions[i, 0]))
            by_el[el]['y'].append(float(positions[i, 1]))
            by_el[el]['z'].append(float(positions[i, 2]))
            by_el[el]['names'].append(atom.name)

        traces = []
        for el, d in by_el.items():
            rgb = elt_colors.get(el, _DEFAULT_COLOR)
            traces.append(go.Scatter3d(
                x=d['x'], y=d['y'], z=d['z'],
                mode='markers',
                marker=dict(
                    size=size,
                    color=_rgb_to_hex(rgb),
                    opacity=opacity,
                    line=dict(width=0),
                ),
                text=d['names'],
                hovertemplate='%{text}<br>(%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>',
                name=f'{el} ({group})',
                showlegend=True,
            ))
        return traces

    @staticmethod
    def _box_trace(lx: float, ly: float, lz: float, shift: np.ndarray,
                   z_clamp=None, x_clamp=None, y_clamp=None) -> go.Scatter3d:
        """Unit cell wireframe, optionally clamped to a spatial sub-region."""
        x0, y0, z0 = -shift
        x1, y1, z1 = lx - shift[0], ly - shift[1], lz - shift[2]
        if z_clamp is not None:
            if z_clamp[0] is not None: z0 = z_clamp[0]
            if z_clamp[1] is not None: z1 = z_clamp[1]
        if x_clamp is not None:
            x0, x1 = x_clamp[0], x_clamp[1]
        if y_clamp is not None:
            y0, y1 = y_clamp[0], y_clamp[1]

        # 12 edges of a cuboid, drawn as one broken polyline
        corners = np.array([
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [x0, y0, z1],
            [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1],
            [x0, y1, z1], [x0, y1, z0],
        ])
        return go.Scatter3d(
            x=corners[:, 0], y=corners[:, 1], z=corners[:, 2],
            mode='lines',
            line=dict(color='black', width=2),
            name='unit cell',
            showlegend=False,
            hoverinfo='skip',
        )
