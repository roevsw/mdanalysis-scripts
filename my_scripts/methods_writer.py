"""Reusable methods-text generation and Word export utilities.

This module is designed to be extensible: add new builder functions and
register them in `get_default_methods_writer()`.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor
from IPython.display import HTML, Markdown, display

Builder = Callable[[Dict[str, Any]], str]


def _fmt(value: Any) -> str:
    """Return a compact numeric string when possible."""
    try:
        return f"{float(value):g}"
    except Exception:
        return str(value)


def _sanitize_xml_text(value: str) -> str:
    """Remove XML-incompatible control characters before writing .docx."""
    return "".join(ch for ch in value if ch in "\t\n\r" or ord(ch) >= 32)


# ── Word equation-editor (OMML) support ──────────────────────────────────────

def _add_omml_para(doc, omml_xml: str) -> None:
    """Insert a centred Word equation-editor paragraph (OMML) into *doc*.

    Falls back to a centred plain-text paragraph when lxml is unavailable.
    The OMML string must be a self-contained ``<m:oMathPara>`` element with
    its namespace declaration included.
    """
    try:
        from lxml import etree
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        p = doc.add_paragraph()
        pPr = OxmlElement("w:pPr")
        jc = OxmlElement("w:jc")
        jc.set(qn("w:val"), "center")
        pPr.append(jc)
        p._p.insert(0, pPr)
        omml_elem = etree.fromstring(omml_xml.encode("utf-8"))
        p._p.append(omml_elem)
    except Exception:
        p = doc.add_paragraph(omml_xml)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER


# Pre-written OMML strings for the key equations.  Each is a standalone
# <m:oMathPara> element with its namespace declared.  The Word equation
# editor renders these as proper typeset equations.

_M = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'

# V_i(r) = ½ k (r − r_{0,i})²
_OMML_WHAM_BIAS = (
    f'<m:oMathPara {_M}><m:oMath>'
    '<m:sSub><m:e><m:r><m:t>V</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t xml:space="preserve">(r) = </m:t></m:r>'
    '<m:f><m:num><m:r><m:t>1</m:t></m:r></m:num>'
    '<m:den><m:r><m:t>2</m:t></m:r></m:den></m:f>'
    '<m:r><m:t xml:space="preserve"> k </m:t></m:r>'
    '<m:sSup>'
    '<m:e><m:d><m:dPr><m:begChr m:val="("/><m:endChr m:val=")"/></m:dPr>'
    '<m:e><m:r><m:t xml:space="preserve">r \u2212 </m:t></m:r>'
    '<m:sSub><m:e><m:r><m:t>r</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>0,i</m:t></m:r></m:sub></m:sSub>'
    '</m:e></m:d></m:e>'
    '<m:sup><m:r><m:t>2</m:t></m:r></m:sup>'
    '</m:sSup>'
    '</m:oMath></m:oMathPara>'
)

# P(r) = Σ_i H_i(r) / Σ_i N_i exp(f_i − β V_i(r))
_OMML_WHAM_P = (
    f'<m:oMathPara {_M}><m:oMath>'
    '<m:r><m:t xml:space="preserve">P(r) = </m:t></m:r>'
    '<m:f>'
    '<m:num>'
    '<m:nary><m:naryPr><m:chr m:val="\u2211"/><m:limLoc m:val="undOvr"/>'
    '<m:subHide m:val="0"/><m:supHide m:val="1"/></m:naryPr>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub><m:sup><m:r><m:t/></m:r></m:sup>'
    '<m:e><m:sSub><m:e><m:r><m:t>H</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t>(r)</m:t></m:r></m:e>'
    '</m:nary>'
    '</m:num>'
    '<m:den>'
    '<m:nary><m:naryPr><m:chr m:val="\u2211"/><m:limLoc m:val="undOvr"/>'
    '<m:subHide m:val="0"/><m:supHide m:val="1"/></m:naryPr>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub><m:sup><m:r><m:t/></m:r></m:sup>'
    '<m:e>'
    '<m:sSub><m:e><m:r><m:t>N</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t xml:space="preserve"> exp(</m:t></m:r>'
    '<m:sSub><m:e><m:r><m:t>f</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t xml:space="preserve"> \u2212 \u03b2</m:t></m:r>'
    '<m:sSub><m:e><m:r><m:t>V</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t>(r))</m:t></m:r>'
    '</m:e>'
    '</m:nary>'
    '</m:den>'
    '</m:f>'
    '</m:oMath></m:oMathPara>'
)

# exp(−f_i) = Σ_r P(r) exp(−β V_i(r)) Δr
_OMML_WHAM_SELF = (
    f'<m:oMathPara {_M}><m:oMath>'
    '<m:func><m:fName><m:r><m:rPr><m:sty m:val="p"/></m:rPr>'
    '<m:t>exp</m:t></m:r></m:fName>'
    '<m:e><m:d><m:dPr><m:begChr m:val="("/><m:endChr m:val=")"/></m:dPr>'
    '<m:e><m:r><m:t xml:space="preserve">\u2212</m:t></m:r>'
    '<m:sSub><m:e><m:r><m:t>f</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
    '</m:e></m:d></m:e></m:func>'
    '<m:r><m:t xml:space="preserve"> = </m:t></m:r>'
    '<m:nary><m:naryPr><m:chr m:val="\u2211"/><m:limLoc m:val="undOvr"/>'
    '<m:subHide m:val="0"/><m:supHide m:val="1"/></m:naryPr>'
    '<m:sub><m:r><m:t>r</m:t></m:r></m:sub><m:sup><m:r><m:t/></m:r></m:sup>'
    '<m:e>'
    '<m:r><m:t xml:space="preserve">P(r) </m:t></m:r>'
    '<m:func><m:fName><m:r><m:rPr><m:sty m:val="p"/></m:rPr>'
    '<m:t>exp</m:t></m:r></m:fName>'
    '<m:e><m:d><m:dPr><m:begChr m:val="("/><m:endChr m:val=")"/></m:dPr>'
    '<m:e><m:r><m:t xml:space="preserve">\u2212\u03b2</m:t></m:r>'
    '<m:sSub><m:e><m:r><m:t>V</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t>(r)</m:t></m:r>'
    '</m:e></m:d></m:e></m:func>'
    '<m:r><m:t xml:space="preserve"> \u0394r</m:t></m:r>'
    '</m:e></m:nary>'
    '</m:oMath></m:oMathPara>'
)

# θ = arccos( |n̂·ẑ| / |n̂| )
_OMML_TILT = (
    f'<m:oMathPara {_M}><m:oMath>'
    '<m:r><m:t xml:space="preserve">\u03b8 = </m:t></m:r>'
    '<m:func><m:fName><m:r><m:rPr><m:sty m:val="p"/></m:rPr>'
    '<m:t>arccos</m:t></m:r></m:fName>'
    '<m:e><m:d><m:dPr><m:begChr m:val="("/><m:endChr m:val=")"/></m:dPr>'
    '<m:e><m:f>'
    '<m:num><m:r><m:t xml:space="preserve">|n\u0302\u00b7z\u0302|</m:t></m:r></m:num>'
    '<m:den><m:r><m:t xml:space="preserve">|n\u0302|</m:t></m:r></m:den>'
    '</m:f></m:e></m:d></m:e></m:func>'
    '</m:oMath></m:oMathPara>'
)

# P(r,θ) = H_{2D}(r,θ) / D(r)
_OMML_2D_PROB = (
    f'<m:oMathPara {_M}><m:oMath>'
    '<m:r><m:t xml:space="preserve">P(r, \u03b8) = </m:t></m:r>'
    '<m:f>'
    '<m:num>'
    '<m:sSub><m:e><m:r><m:t>H</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>2D</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t xml:space="preserve">(r, \u03b8)</m:t></m:r>'
    '</m:num>'
    '<m:den><m:r><m:t>D(r)</m:t></m:r></m:den>'
    '</m:f>'
    '</m:oMath></m:oMathPara>'
)

# D(r) = Σ_i N_i exp(f_i − β V_i(r))
_OMML_2D_DENOM = (
    f'<m:oMathPara {_M}><m:oMath>'
    '<m:r><m:t xml:space="preserve">D(r) = </m:t></m:r>'
    '<m:nary><m:naryPr><m:chr m:val="\u2211"/><m:limLoc m:val="undOvr"/>'
    '<m:subHide m:val="0"/><m:supHide m:val="1"/></m:naryPr>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub><m:sup><m:r><m:t/></m:r></m:sup>'
    '<m:e>'
    '<m:sSub><m:e><m:r><m:t>N</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t xml:space="preserve"> exp(</m:t></m:r>'
    '<m:sSub><m:e><m:r><m:t>f</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t xml:space="preserve"> \u2212 \u03b2</m:t></m:r>'
    '<m:sSub><m:e><m:r><m:t>V</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t>(r))</m:t></m:r>'
    '</m:e></m:nary>'
    '</m:oMath></m:oMathPara>'
)

# w_n = exp[ −log Σ_k N_k exp(f_k − u_{kn}) ]
_OMML_MBAR_WEIGHT = (
    f'<m:oMathPara {_M}><m:oMath>'
    '<m:sSub><m:e><m:r><m:t>w</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>n</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t xml:space="preserve"> = </m:t></m:r>'
    '<m:func><m:fName><m:r><m:rPr><m:sty m:val="p"/></m:rPr>'
    '<m:t>exp</m:t></m:r></m:fName>'
    '<m:e><m:d><m:dPr><m:begChr m:val="["/><m:endChr m:val="]"/></m:dPr>'
    '<m:e>'
    '<m:r><m:t xml:space="preserve">\u2212</m:t></m:r>'
    '<m:func><m:fName><m:r><m:rPr><m:sty m:val="p"/></m:rPr>'
    '<m:t>log</m:t></m:r></m:fName>'
    '<m:e>'
    '<m:nary><m:naryPr><m:chr m:val="\u2211"/><m:limLoc m:val="undOvr"/>'
    '<m:subHide m:val="0"/><m:supHide m:val="1"/></m:naryPr>'
    '<m:sub><m:r><m:t>k</m:t></m:r></m:sub><m:sup><m:r><m:t/></m:r></m:sup>'
    '<m:e>'
    '<m:sSub><m:e><m:r><m:t>N</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>k</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t xml:space="preserve"> exp(</m:t></m:r>'
    '<m:sSub><m:e><m:r><m:t>f</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>k</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t xml:space="preserve"> \u2212 </m:t></m:r>'
    '<m:sSub><m:e><m:r><m:t>u</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>kn</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t>)</m:t></m:r>'
    '</m:e></m:nary>'
    '</m:e></m:func>'
    '</m:e></m:d></m:e></m:func>'
    '</m:oMath></m:oMathPara>'
)

# W^{MBAR}(r,θ) = −k_B T ln P̂(r,θ)
_OMML_MBAR_PMF2D = (
    f'<m:oMathPara {_M}><m:oMath>'
    '<m:sSup>'
    '<m:e><m:r><m:t>W</m:t></m:r></m:e>'
    '<m:sup><m:r><m:t>MBAR</m:t></m:r></m:sup>'
    '</m:sSup>'
    '<m:r><m:t xml:space="preserve">(r, \u03b8) = \u2212</m:t></m:r>'
    '<m:sSub><m:e><m:r><m:t>k</m:t></m:r></m:e>'
    '<m:sub><m:r><m:t>B</m:t></m:r></m:sub></m:sSub>'
    '<m:r><m:t xml:space="preserve">T </m:t></m:r>'
    '<m:func><m:fName><m:r><m:rPr><m:sty m:val="p"/></m:rPr>'
    '<m:t>ln</m:t></m:r></m:fName>'
    '<m:e><m:r><m:t xml:space="preserve">P\u0302(r, \u03b8)</m:t></m:r></m:e>'
    '</m:func>'
    '</m:oMath></m:oMathPara>'
)


def build_water_spatial_methods_text(params: Dict[str, Any]) -> str:
    """Build methods text for calculate_water_spatial_distribution_xy as prose paragraphs.

    Follows Schimel LD (Lead → Development) structure: flowing prose paragraphs,
    no numbered subsection headers, equations referenced inline, past tense throughout.
    """
    z_centers = params.get("z_slice_centers", [])
    z_slice_width = params.get("z_slice_width", "N/A")
    xy_grid_size = params.get("xy_grid_size", "N/A")
    water_vdw_radius = params.get("water_vdw_radius", "N/A")
    hydrogen_vdw_radius = params.get("hydrogen_vdw_radius", "N/A")
    step = params.get("step", "N/A")

    z_centers_str = ", ".join(_fmt(v) for v in z_centers) if z_centers else "N/A"

    lines = [
        "## Methods: Three-Atom Electron-Weighted Disk Projection",
        "",
        # --- Paragraph 1: overview and slab assignment ---
        rf"The projected areal water density $\rho_{{\mathrm{{proj}}}}(x_i, y_j;\, z_k)$ was computed "
        rf"using a three-atom electron-weighted disk-projection algorithm. "
        rf"Water molecules were assigned to discrete $z$-slabs of thickness "
        rf"$\Delta z = {_fmt(z_slice_width)}$ Å centred at $z_k \in \{{{z_centers_str}\}}$ Å, "
        r"based on the $z$-coordinate of the oxygen atom. A molecule $m$ was included in slab $k$ "
        r"when its oxygen coordinate satisfied",
        "",
        "$$",
        r"\left| z_O^{(m)} - z_k \right| \le \frac{\Delta z}{2}",
        "$$",
        "",
        rf"For each slab, a uniform 2D grid with spacing $\Delta_{{xy}} = {_fmt(xy_grid_size)}$ Å "
        r"was constructed over the $xy$ extent of the simulation box, "
        r"yielding a set of equally spaced grid points $\{(x_i, y_j)\}$.",
        "",
        # --- Paragraph 2: atom disks and electron weights ---
        rf"Each atom $\alpha \in \{{\mathrm{{O}}, \mathrm{{H}}_1, \mathrm{{H}}_2\}}$ of a water molecule "
        rf"was represented as a disk of radius $r_\alpha$ projected onto the $xy$ plane, "
        rf"where $r_O = {_fmt(water_vdw_radius)}$ Å and $r_H = {_fmt(hydrogen_vdw_radius)}$ Å. "
        r"A grid cell $(x_i, y_j)$ was marked as occupied by atom $\alpha$ when the minimum-image "
        r"distance between the cell centre and the atom's $xy$ projection satisfied "
        r"$|\mathbf{r}_{ij} - \mathbf{r}_\alpha^{xy}|_{\mathrm{MIC}} \le r_\alpha$. "
        r"Electron weights ($w_O = 8$, $w_H = 1$, $w_{\mathrm{tot}} = 10$) were assigned to reflect "
        r"the relative scattering contribution of each atom type. "
        r"The weighted areal contribution from atom $\alpha$ was",
        "",
        "$$",
        r"C_\alpha(x_i, y_j) = \frac{w_\alpha}{\pi r_\alpha^2}\,\chi_\alpha(x_i, y_j)",
        "$$",
        "",
        r"where $\chi_\alpha(x_i, y_j) \in \{0, 1\}$ is the disk-occupancy indicator function.",
        "",
        # --- Paragraph 3: per-molecule contribution and frame averaging ---
        r"The per-molecule contribution to each grid cell was obtained by summing the "
        r"electron-weighted atom contributions and normalising by $w_{\mathrm{tot}}$:",
        "",
        "$$",
        r"c_m(x_i, y_j) = \frac{1}{10}\left["
        r"\frac{8\,\chi_O(x_i, y_j)}{\pi r_O^2}"
        r"+ \frac{\chi_{H_1}(x_i, y_j)}{\pi r_H^2}"
        r"+ \frac{\chi_{H_2}(x_i, y_j)}{\pi r_H^2}\right]",
        "$$",
        "",
        rf"The projected areal density was then computed as the average over all $N_f$ trajectory frames, "
        rf"sampled every $\mathrm{{step}} = {_fmt(step)}$ frames, by accumulating per-molecule contributions "
        r"from all water molecules in slab $k$ across each frame:",
        "",
        "$$",
        r"\rho_{\mathrm{proj}}(x_i, y_j;\, z_k) = "
        r"\frac{1}{N_f}\sum_{f=1}^{N_f}\sum_{m \in \mathrm{slab}_k,\,f} c_m(x_i, y_j)",
        "$$",
        "",
        r"The resulting $\rho_{\mathrm{proj}}$ is reported in units of molecules/Å$^2$ "
        r"(projected 2D areal density).",
    ]

    return "\n".join(lines)


def build_water_spatial_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build manuscript-friendly prose blocks for Word output (no raw LaTeX).

    Follows Schimel LD structure: three flowing paragraphs with equations
    referenced inline by number. No numbered subsection headers. Past tense.
    """
    z_centers = params.get("z_slice_centers", [])
    z_slice_width = params.get("z_slice_width", "N/A")
    xy_grid_size = params.get("xy_grid_size", "N/A")
    water_vdw_radius = params.get("water_vdw_radius", "N/A")
    hydrogen_vdw_radius = params.get("hydrogen_vdw_radius", "N/A")
    step = params.get("step", "N/A")

    z_centers_str = ", ".join(_fmt(v) for v in z_centers) if z_centers else "N/A"

    return [
        # --- Paragraph 1: overview and slab assignment ---
        (
            "p",
            f"The projected areal water density \u03c1_proj(x\u1d62, y\u2c7c;\u2003z_k) was computed "
            f"using a three-atom electron-weighted disk-projection algorithm. "
            f"Water molecules were assigned to discrete z-slabs of thickness "
            f"\u0394z\u2009=\u2009{_fmt(z_slice_width)} \u00c5 centred at "
            f"z_k \u2208 {{{z_centers_str}}} \u00c5, based on the z-coordinate of the oxygen atom. "
            f"A molecule m was included in slab k when its oxygen coordinate satisfied "
            f"|z_O(m) \u2212 z_k| \u2264 \u0394z/2 (Eq.\u20091). "
            f"For each slab, a uniform 2D grid with spacing "
            f"\u0394_xy\u2009=\u2009{_fmt(xy_grid_size)} \u00c5 was constructed over the xy extent "
            f"of the simulation box, yielding a set of equally spaced grid points {{(x\u1d62, y\u2c7c)}}.",
        ),
        ("eq", "(Eq.\u20091)\u2003|z_O(m) \u2212 z_k| \u2264 \u0394z/2"),
        # --- Paragraph 2: atom disks and electron weighting ---
        (
            "p",
            f"Each atom \u03b1 \u2208 {{O, H\u2081, H\u2082}} of a water molecule was represented as a disk "
            f"of radius r_\u03b1 projected onto the xy plane, where r_O\u2009=\u2009{_fmt(water_vdw_radius)} \u00c5 "
            f"and r_H\u2009=\u2009{_fmt(hydrogen_vdw_radius)} \u00c5. "
            f"A grid cell (x\u1d62, y\u2c7c) was marked as occupied by atom \u03b1 when the "
            f"minimum-image distance between the cell centre and the atom\u2019s xy projection "
            f"was at most r_\u03b1 (Eq.\u20092). Electron weights (w_O\u2009=\u20098, w_H\u2009=\u20091, "
            f"w_tot\u2009=\u200910) were assigned to reflect the relative scattering contribution of each "
            f"atom type. The weighted areal contribution from atom \u03b1 to a grid cell was "
            f"computed as shown in Eq.\u20093.",
        ),
        ("eq", "(Eq.\u20092)\u2003\u03c7_\u03b1(x\u1d62, y\u2c7c) = 1 if |r_ij \u2212 r_\u03b1^xy|_MIC \u2264 r_\u03b1, else 0"),
        ("eq", "(Eq.\u20093)\u2003C_\u03b1(x\u1d62, y\u2c7c) = [w_\u03b1\u2009/\u2009(\u03c0 r_\u03b1\u00b2)] \u00b7 \u03c7_\u03b1(x\u1d62, y\u2c7c)"),
        # --- Paragraph 3: per-molecule contribution and frame averaging ---
        (
            "p",
            f"The per-molecule contribution to each grid cell was obtained by summing the "
            f"electron-weighted atom contributions and normalising by the total electron count "
            f"of a water molecule (w_tot\u2009=\u200910), as given by Eq.\u20094. The projected areal "
            f"water density \u03c1_proj was then computed as the average over all N_f trajectory "
            f"frames, sampled every {_fmt(step)} frames, by accumulating per-molecule "
            f"contributions from all water molecules in slab k across each frame (Eq.\u20095). "
            f"The resulting \u03c1_proj is reported in units of molecules/\u00c5\u00b2 "
            f"(projected 2D areal density).",
        ),
        ("eq", "(Eq.\u20094)\u2003c_m(x\u1d62, y\u2c7c) = (1/10) \u00b7 [8\u03c7_O/(\u03c0r_O\u00b2) + \u03c7_H\u2081/(\u03c0r_H\u00b2) + \u03c7_H\u2082/(\u03c0r_H\u00b2)]"),
        ("eq", "(Eq.\u20095)\u2003\u03c1_proj(x\u1d62, y\u2c7c;\u2003z_k) = (1/N_f) \u00b7 \u2211_f \u2211_{m\u2208slab_k} c_m(x\u1d62, y\u2c7c)"),
    ]


@dataclass
class MethodsWriter:
    """Generic writer for notebook display + Word export from registered builders."""

    builders: Dict[str, Builder] = field(default_factory=dict)

    def register_builder(self, name: str, builder: Builder) -> None:
        self.builders[name] = builder

    def generate(
        self,
        method_name: str,
        params: Dict[str, Any],
        output_dir: Optional[Path] = None,
        show_in_notebook: bool = True,
        save_docx: bool = True,
        filename_prefix: Optional[str] = None,
        doc_title: Optional[str] = None,
    ) -> Tuple[str, Optional[Path]]:
        if method_name not in self.builders:
            available = ", ".join(sorted(self.builders)) or "<none>"
            raise ValueError(f"Unknown method '{method_name}'. Available: {available}")

        text = self.builders[method_name](params)
        text = _sanitize_xml_text(text)

        if show_in_notebook:
            self._show_text(text)

        saved_path = None
        if save_docx:
            out_dir = Path(output_dir) if output_dir else Path.cwd()
            out_dir.mkdir(parents=True, exist_ok=True)

            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            prefix = filename_prefix or method_name
            saved_path = out_dir / f"{prefix}_{ts}.docx"

            title = doc_title or method_name.replace("_", " ").title()
            self._save_docx(text, saved_path, title)
            print(f"Word file saved -> {saved_path}")

        return text, saved_path

    @staticmethod
    def _show_text(text: str) -> None:
        # Render as Markdown so LaTeX equations display as real math in notebooks.
        display(Markdown(text))

    @staticmethod
    def _save_docx(text: str, out_path: Path, title: str) -> None:
        doc = Document()

        # Force heading colors to black to avoid Word theme blue defaults.
        for heading_style_name in ("Heading 1", "Heading 2"):
            if heading_style_name in doc.styles:
                doc.styles[heading_style_name].font.name = "Times New Roman"
                doc.styles[heading_style_name].font.color.rgb = RGBColor(0, 0, 0)

        heading = doc.add_heading(title, level=1)
        heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in heading.runs:
            run.font.name = "Times New Roman"
            run.font.color.rgb = RGBColor(0, 0, 0)

        for block in text.split("\n\n"):
            line = _sanitize_xml_text(block.strip())
            if not line:
                continue
            if line.startswith("## "):
                continue
            if line.startswith("### "):
                h2 = doc.add_heading(line[4:].strip(), level=2)
                for run in h2.runs:
                    run.font.name = "Times New Roman"
                    run.font.color.rgb = RGBColor(0, 0, 0)
                continue

            p = doc.add_paragraph(line)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_after = Pt(8)
            for run in p.runs:
                run.font.name = "Times New Roman"
                run.font.size = Pt(11)

        style = doc.styles["Normal"]
        style.font.name = "Times New Roman"
        style.font.size = Pt(12)

        doc.save(str(out_path))


def get_default_methods_writer() -> MethodsWriter:
    """Return a writer preconfigured with built-in builders."""
    writer = MethodsWriter()
    writer.register_builder("water_spatial_projection_methods", build_water_spatial_methods_text)
    writer.register_builder("water_dipole_z_methods", build_water_dipole_z_methods_text)
    writer.register_builder("water_dipole_xy_methods", build_water_dipole_xy_methods_text)
    writer.register_builder("ion_spatial_xy_methods", build_ion_spatial_xy_methods_text)
    writer.register_builder(
        "electrostatic_potential_methods", build_electrostatic_potential_methods_text
    )
    writer.register_builder(
        "coordination_shells_methods", build_coordination_shells_methods_text
    )
    writer.register_builder(
        "rdf_vs_z_methods", build_rdf_vs_z_methods_text
    )
    return writer


def write_water_spatial_methods(
    results_obj: Any = None,
    params: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    show_in_notebook: bool = True,
    save_docx: bool = True,
):
    """Compatibility wrapper for notebook use.

    results_obj is accepted for API stability, even if unused in this text builder.
    """
    del results_obj

    if params is None:
        params = globals().get("water_spatial_kwargs", {})

    if not params:
        raise ValueError("No water_spatial_kwargs found. Run the calculation cell first.")

    markdown_text = build_water_spatial_methods_text(params)
    if show_in_notebook:
        blocks = build_water_spatial_methods_manuscript_blocks(params)
        _show_methods_as_white_page(
            title="Methods: Three-Atom Electron-Weighted Disk Projection",
            blocks=blocks,
        )

    saved_path = None
    if save_docx:
        out_dir = Path(output_dir) if output_dir else Path.cwd()
        out_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = out_dir / f"water_spatial_projection_methods_{ts}.docx"

        doc = Document()

        # Force heading colors to black to avoid Word theme blue defaults.
        for heading_style_name in ("Heading 1", "Heading 2"):
            if heading_style_name in doc.styles:
                doc.styles[heading_style_name].font.name = "Times New Roman"
                doc.styles[heading_style_name].font.color.rgb = RGBColor(0, 0, 0)

        heading = doc.add_heading("Methods: Three-Atom Electron-Weighted Disk Projection", level=1)
        heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in heading.runs:
            run.font.name = "Times New Roman"
            run.font.color.rgb = RGBColor(0, 0, 0)

        for kind, text in build_water_spatial_methods_manuscript_blocks(params):
            line = _sanitize_xml_text(text)
            if not line:
                continue

            if kind == "h2":
                h2 = doc.add_heading(line, level=2)
                for run in h2.runs:
                    run.font.name = "Times New Roman"
                    run.font.color.rgb = RGBColor(0, 0, 0)
                continue

            p = doc.add_paragraph(line)
            if kind == "eq":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(11)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_after = Pt(8)
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(11)

        style = doc.styles["Normal"]
        style.font.name = "Times New Roman"
        style.font.size = Pt(12)

        doc.save(str(saved_path))
        print(f"Word file saved -> {saved_path}")

    return markdown_text, saved_path


def _show_methods_as_white_page(title: str, blocks) -> None:
        """Render manuscript text as a white page in notebook output (theme-independent)."""
        html_parts = [
                """
<style>
.methods-page {
    max-width: 900px;
    margin: 16px 0;
    padding: 34px 42px;
    border: 1px solid #d8d8d8;
    border-radius: 4px;
    background: #ffffff !important;
    color: #111111 !important;
    box-shadow: 0 2px 10px rgba(0,0,0,0.08);
    font-family: "Times New Roman", Georgia, serif;
    line-height: 1.6;
}
.methods-page h1 {
    margin: 0 0 16px 0;
    text-align: left;
    font-size: 24px;
    font-weight: 700;
    color: #111111;
}
.methods-page h2 {
    margin: 18px 0 8px 0;
    font-size: 18px;
    font-weight: 700;
    color: #111111;
}
.methods-page p {
    margin: 8px 0;
    font-size: 15px;
    color: #111111;
    text-align: justify;
}
.methods-page .eq {
    margin: 10px 0;
    text-align: center;
    font-size: 16px;
    color: #111111;
    font-family: "Cambria Math", "STIX Two Math", "Times New Roman", serif;
}
</style>
"""
        ]

        html_parts.append("<div class='methods-page'>")
        html_parts.append(f"<h1>{escape(title)}</h1>")

        for kind, text in blocks:
                safe = escape(str(text))
                if kind == "h2":
                        html_parts.append(f"<h2>{safe}</h2>")
                elif kind == "eq":
                        html_parts.append(f"<div class='eq'>{safe}</div>")
                elif kind == "omml":
                        pass  # Word equation editor only; "eq" companion handles notebook display
                else:
                        html_parts.append(f"<p>{safe}</p>")

        html_parts.append("</div>")
        display(HTML("".join(html_parts)))


# ──────────────────────────────────────────────────────────────────────────────
# WATER DIPOLE ORIENTATION — Z-PROFILE (2D Heatmap)
# ──────────────────────────────────────────────────────────────────────────────

def build_water_dipole_z_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for water dipole orientation vs z (2D heatmap).

    Follows Schimel LD structure: two flowing prose paragraphs, equations
    referenced inline, past tense throughout.
    """
    bin_size = params.get("bin_size", 2.0)
    angle_bin_size = params.get("angle_bin_size", 5)

    lines = [
        "## Methods: Water Dipole Orientation Along the Channel Normal",
        "",
        # --- Paragraph 1: dipole vector definition and angle ---
        r"The orientation of water molecule dipoles as a function of position along the "
        r"channel normal ($z$-axis) was characterised by computing, for every water "
        r"molecule in every trajectory frame, the molecular dipole vector $\mathbf{d}$ "
        r"defined as the displacement from the mean hydrogen position to the oxygen atom:",
        "",
        "$$",
        r"\mathbf{d} = \mathbf{r}_O - \tfrac{1}{2}\left(\mathbf{r}_{H_1} + \mathbf{r}_{H_2}\right)",
        "$$",
        "",
        r"This convention aligns $\mathbf{d}$ with the direction of the permanent molecular "
        r"dipole moment (from the partial-positive hydrogen end toward the partial-negative "
        r"oxygen). The angle $\theta$ between the unit dipole vector $\hat{\mathbf{d}}$ and "
        r"the positive $z$-axis was then obtained as",
        "",
        "$$",
        r"\theta = \arccos\!\left(\hat{\mathbf{d}} \cdot \hat{\mathbf{z}}\right), "
        r"\quad \hat{\mathbf{d}} = \frac{\mathbf{d}}{|\mathbf{d}|}",
        "$$",
        "",
        r"yielding values in the range $0^\circ$–$180^\circ$. A value of $\theta = 90^\circ$ "
        r"corresponds to a randomly oriented dipole; $\theta < 90^\circ$ indicates preferential "
        r"alignment of the oxygen toward the positive-$z$ clay surface; $\theta > 90^\circ$ "
        r"signals preferential anti-alignment.",
        "",
        # --- Paragraph 2: 2D histogram accumulation ---
        rf"The joint distribution $P(z,\,\theta)$ was accumulated as a two-dimensional "
        rf"histogram over all water molecules and all trajectory frames, with $z$-bins of "
        rf"width $\Delta z_\mathrm{{bin}} = {_fmt(bin_size)}$ Å and angular bins of "
        rf"$\Delta\theta = {_fmt(angle_bin_size)}^\circ$. Each bin records the total count "
        r"of molecule–frame observations falling within the corresponding "
        r"$(z,\,\theta)$ interval, reflecting sampling frequency across the trajectory "
        r"rather than a normalised probability density. The $z$-coordinate of the oxygen "
        r"atom was used to assign each molecule to its $z$-bin, after applying a "
        r"box-centring offset so that $z = 0$ corresponds to the geometric centre of the "
        r"simulation cell.",
        "",
        # --- Paragraph 3: top vs bottom surface interpretation ---
        r"Because the histogram spans the full $z$-range of the simulation cell, it "
        r"captures the dipole distribution near both clay\u2013water interfaces "
        r"simultaneously. With $z = 0$ at the channel midpoint, the upper clay surface "
        r"occupies $z > 0$ and the lower clay surface occupies $z < 0$. The angle "
        r"$\theta$ is referenced to the same global $+z$ direction throughout, so its "
        r"physical meaning is surface-dependent: near the upper surface ($z > 0$), "
        r"$\theta < 90^\circ$ indicates that the oxygen end of the dipole is directed "
        r"toward the clay above; near the lower surface ($z < 0$), the clay lies in the "
        r"$-z$ direction, so the same oxygen-toward-clay orientation corresponds to "
        r"$\theta > 90^\circ$. Consequently, if both surfaces are structurally "
        r"equivalent, the angular distributions at symmetric positions $+z_k$ and "
        r"$-z_k$ are mirror-complementary about $\theta = 90^\circ$.",
    ]
    return "\n".join(lines)


def build_water_dipole_z_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build Word-friendly Unicode prose blocks for dipole-vs-z methods.

    Two LD-structure paragraphs, equations referenced inline, no sub-headers.
    """
    bin_size = params.get("bin_size", 2.0)
    angle_bin_size = params.get("angle_bin_size", 5)

    return [
        (
            "p",
            "The orientation of water molecule dipoles as a function of position along "
            "the channel normal (z-axis) was characterised by computing, for every water "
            "molecule in every trajectory frame, the molecular dipole vector d defined as "
            "the displacement from the mean hydrogen position to the oxygen atom (Eq.\u20091). "
            "This convention aligns d with the direction of the permanent molecular dipole "
            "moment, pointing from the partial-positive hydrogen end toward the "
            "partial-negative oxygen. The angle \u03b8 between the unit dipole vector d\u0302 "
            "and the positive z-axis was obtained as \u03b8 = arccos(d\u0302 \u00b7 \u1e91) "
            "(Eq.\u20092), yielding values in the range 0\u00b0\u2013180\u00b0. "
            "A value of \u03b8 = 90\u00b0 corresponds to a randomly oriented dipole; "
            "\u03b8 < 90\u00b0 indicates preferential alignment of the oxygen toward the "
            "positive-z clay surface; \u03b8 > 90\u00b0 signals preferential anti-alignment.",
        ),
        ("eq", "(Eq.\u20091)\u2003d = r_O \u2212 \u00bd(r_H\u2081 + r_H\u2082)"),
        ("eq", "(Eq.\u20092)\u2003\u03b8 = arccos(d\u0302 \u00b7 \u1e91),\u2003d\u0302 = d / |d|"),
        (
            "p",
            f"The joint distribution P(z, \u03b8) was accumulated as a two-dimensional "
            f"histogram over all water molecules and all trajectory frames, with z-bins of "
            f"width \u0394z\u209c = {_fmt(bin_size)} \u00c5 and angular bins of "
            f"\u0394\u03b8 = {_fmt(angle_bin_size)}\u00b0. Each bin records the total count "
            "of molecule\u2013frame observations falling within the corresponding "
            "(z, \u03b8) interval, reflecting sampling frequency across the trajectory "
            "rather than a normalised probability density. The z-coordinate of the oxygen "
            "atom was used to assign each molecule to its z-bin, after applying a "
            "box-centring offset so that z = 0 corresponds to the geometric centre of the "
            "simulation cell.",
        ),
        (
            "p",
            "Because the histogram spans the full z-range of the simulation cell, it "
            "captures the dipole distribution near both clay\u2013water interfaces "
            "simultaneously. With z\u00a0=\u00a00 at the channel midpoint, the upper clay "
            "surface occupies z\u00a0>\u00a00 and the lower clay surface occupies z\u00a0<\u00a00. "
            "The angle \u03b8 is referenced to the same global +z direction throughout, so "
            "its physical meaning is surface-dependent: near the upper surface (z\u00a0>\u00a00), "
            "\u03b8\u00a0<\u00a090\u00b0 indicates that the oxygen end of the dipole is directed toward "
            "the clay above; near the lower surface (z\u00a0<\u00a00), the clay lies in the \u2212z "
            "direction, so the same oxygen-toward-clay orientation corresponds to "
            "\u03b8\u00a0>\u00a090\u00b0. Consequently, if both surfaces are structurally equivalent, the "
            "angular distributions at symmetric positions +z\u2096 and \u2212z\u2096 are "
            "mirror-complementary about \u03b8\u00a0=\u00a090\u00b0.",
        ),
    ]


# ──────────────────────────────────────────────────────────────────────────────
# WATER DIPOLE ORIENTATION — XY PLANAR MAPS
# ──────────────────────────────────────────────────────────────────────────────

def _dipole_xy_spatial_paragraph_text(params: Dict[str, Any]) -> tuple:
    """Return (markdown_paragraph, [unicode_blocks]) for the spatial-assignment step."""
    xy_projection = params.get("xy_projection", False)
    smoothing_method = params.get("smoothing_method", "none")
    projection_method = params.get("projection_method", "elliptical")
    water_vdw_radius = params.get("water_vdw_radius", 1.52)
    hydrogen_vdw_radius = params.get("hydrogen_vdw_radius", 1.2)
    projection_radius = params.get("projection_radius", 2.8)
    ellipse_aspect_ratio = params.get("ellipse_aspect_ratio", 2.0)

    if xy_projection:
        if projection_method == "three_atom":
            md = (
                r"The molecular footprint on the $xy$ grid was assigned using a three-atom "
                r"disk-projection scheme. Each of the three atoms — O, H$_1$, H$_2$ — "
                r"was projected as a filled disk of its respective van der Waals radius "
                rf"($r_O = {_fmt(water_vdw_radius)}$ Å, $r_H = {_fmt(hydrogen_vdw_radius)}$ Å). "
                r"Grid cells within the disk of atom $\alpha$ received a contribution "
                r"proportional to the atomic electron count ($w_O = 8$, $w_H = 1$), "
                r"normalised by the total electron count per molecule ($w_\mathrm{tot} = 10$). "
                r"The orientation value was then distributed across all occupied cells in "
                r"proportion to these normalised weights, ensuring that the molecular footprint "
                r"reflects the electron-density distribution of the water molecule."
            )
            ub = [(
                "p",
                f"The molecular footprint on the xy grid was assigned using a three-atom "
                f"disk-projection scheme. Each atom (O, H\u2081, H\u2082) was projected as a "
                f"filled disk of its van der Waals radius "
                f"(r_O = {_fmt(water_vdw_radius)} \u00c5, r_H = {_fmt(hydrogen_vdw_radius)} \u00c5). "
                "Grid cells within each disk received a contribution weighted by the atomic "
                "electron count (w_O = 8, w_H = 1), normalised by the total electron count "
                "per molecule (w_tot = 10). The orientation value was distributed across all "
                "occupied cells in proportion to these normalised weights, so that the "
                "molecular footprint reflects the electron-density profile of the water molecule.",
            )]
        elif projection_method == "elliptical":
            b = _fmt(projection_radius)
            a = _fmt(float(projection_radius) * float(ellipse_aspect_ratio))
            md = (
                r"The molecular footprint was projected onto the $xy$ plane as a "
                r"dipole-oriented ellipse. The major axis of the ellipse was aligned with "
                r"the $xy$ projection of the dipole vector $\hat{\mathbf{d}}$, with "
                rf"semi-major length $a = {a}$ Å and semi-minor length $b = {b}$ Å "
                rf"(aspect ratio $a/b = {_fmt(ellipse_aspect_ratio)}$). "
                r"All grid cells falling within the ellipse received a uniform contribution "
                r"from that molecule, normalised by the number of occupied cells. "
                r"For dipoles with a negligible $xy$ component ($|\hat{\mathbf{d}}_{xy}| < 0.01$), "
                r"a circular footprint of radius $b$ was substituted as a fallback."
            )
            ub = [(
                "p",
                f"The molecular footprint was projected onto the xy plane as a "
                f"dipole-oriented ellipse. The major axis was aligned with the xy projection "
                f"of the dipole vector, with semi-major length a = {a} \u00c5 "
                f"and semi-minor length b = {b} \u00c5 (aspect ratio {_fmt(ellipse_aspect_ratio)}). "
                "All grid cells within the ellipse received a uniform contribution, normalised "
                "by the cell count. For dipoles with a negligible xy component, a circular "
                f"footprint of radius b = {b} \u00c5 was used as a fallback.",
            )]
        else:  # circular
            md = (
                rf"Each water molecule was projected onto the $xy$ grid as a uniform disk of "
                rf"radius $r_\mathrm{{proj}} = {_fmt(projection_radius)}$ Å centred on the "
                r"oxygen position. All grid cells within this disk received an equal "
                r"contribution from that molecule, normalised by the number of occupied cells."
            )
            ub = [(
                "p",
                f"Each water molecule was projected onto the xy grid as a uniform disk of "
                f"projected radius r_proj = {_fmt(projection_radius)} \u00c5 centred on the oxygen "
                "position. All grid cells within this disk received an equal contribution, "
                "normalised by the cell count.",
            )]
    else:
        if smoothing_method == "none":
            md = (
                r"Each water molecule contributed its orientation value to a single grid cell "
                r"determined by digitising the periodic oxygen $xy$ position into the "
                r"nearest bin of the grid. No spatial smoothing was applied; each grid cell "
                r"therefore accumulated the raw count and summed orientation value of all "
                r"molecules assigned to it across all sampled frames."
            )
            ub = [(
                "p",
                "Each water molecule contributed its orientation value to a single grid cell "
                "determined by digitising the periodic oxygen xy position into the nearest bin. "
                "No spatial smoothing was applied; each grid cell accumulated the raw count "
                "and orientation sum of all molecules assigned to it across all sampled frames.",
            )]
        elif smoothing_method == "vdw":
            md = (
                rf"Each water molecule was spread over the $xy$ grid using a Gaussian "
                rf"weight profile centred on the oxygen position, with width parameter "
                rf"$\sigma = r_O = {_fmt(water_vdw_radius)}$ Å equal to the oxygen van der Waals "
                r"radius. Contributions were truncated at a cutoff of $3\sigma$. "
                r"The orientation value was accumulated as the product of this weight "
                r"and the scalar orientation metric at each grid cell."
            )
            ub = [(
                "p",
                f"Each water molecule was spread over the xy grid using a Gaussian weight "
                f"profile centred on the oxygen position, with \u03c3 = r_O = "
                f"{_fmt(water_vdw_radius)} \u00c5 (oxygen van der Waals radius). Contributions were "
                "truncated at 3\u03c3. The orientation value was accumulated as the product of "
                "the Gaussian weight and the scalar orientation metric at each grid cell.",
            )]
        elif smoothing_method == "molecular_vdw":
            oh_bond = 0.96
            r_mol = float(water_vdw_radius) + oh_bond + float(hydrogen_vdw_radius)
            md = (
                rf"Spatial smoothing used the effective molecular van der Waals radius "
                rf"$r_\mathrm{{mol}} = r_O + d_{{OH}} + r_H = "
                rf"{_fmt(water_vdw_radius)} + {_fmt(oh_bond)} + {_fmt(hydrogen_vdw_radius)} "
                rf"= {r_mol:.2f}$ Å, treating the water molecule as a single composite sphere. "
                r"A Gaussian weight centred on the oxygen position with $\sigma = r_\mathrm{mol}$ "
                r"and a cutoff at $3\sigma$ was used to distribute the orientation value "
                r"across the grid."
            )
            ub = [(
                "p",
                f"Spatial smoothing used the effective molecular van der Waals radius "
                f"r_mol = r_O + d_OH + r_H = {_fmt(water_vdw_radius)} + {_fmt(oh_bond)} + "
                f"{_fmt(hydrogen_vdw_radius)} = {r_mol:.2f} \u00c5, treating the water molecule as "
                "a single composite sphere. A Gaussian weight centred on the oxygen position "
                "with \u03c3 = r_mol and a cutoff at 3\u03c3 was applied to distribute the "
                "orientation value across the grid.",
            )]
        elif smoothing_method == "three_point":
            md = (
                r"Spatial smoothing was performed at all three atomic positions (O, H$_1$, H$_2$) "
                r"simultaneously. A Gaussian weight with atom-specific width "
                rf"($\sigma_O = {_fmt(water_vdw_radius)}$ Å, "
                rf"$\sigma_H = {_fmt(hydrogen_vdw_radius)}$ Å) "
                r"and a $3\sigma$ hard cutoff was centred at each atom. Atomic contributions "
                r"were weighted by physical importance factors ($w_O = 2.0$, $w_H = 0.5$) "
                r"and summed; the result was normalised by the total weight ($w_\mathrm{tot} = 3.0$) "
                r"before being added to the orientation and count grids."
            )
            ub = [(
                "p",
                f"Spatial smoothing was performed at all three atomic positions (O, H\u2081, H\u2082) "
                f"simultaneously. A Gaussian weight with atom-specific width "
                f"(\u03c3_O = {_fmt(water_vdw_radius)} \u00c5, "
                f"\u03c3_H = {_fmt(hydrogen_vdw_radius)} \u00c5) "
                "and a 3\u03c3 hard cutoff was centred at each atom. Contributions were "
                "weighted by physical importance factors (w_O = 2.0, w_H = 0.5), summed, "
                "and normalised by the total weight (w_tot = 3.0) before accumulation.",
            )]
        else:  # elliptical
            md = (
                r"Smoothing used a dipole-oriented elliptical Gaussian centred on the oxygen, "
                rf"with major semi-axis $a = r_O \times {_fmt(ellipse_aspect_ratio)} $ Å along the "
                r"$xy$ projection of the dipole and minor semi-axis $b = r_O$ perpendicular to it. "
                r"A $3\sigma$ elliptical cutoff (in units of $a$ and $b$ respectively) was applied. "
                r"For dipoles with negligible $xy$ component, a circular Gaussian of width "
                r"$\sigma = r_O$ was substituted."
            )
            ub = [(
                "p",
                f"Smoothing used a dipole-oriented elliptical Gaussian centred on the oxygen, "
                f"with major semi-axis a = r_O \u00d7 {_fmt(ellipse_aspect_ratio)} \u00c5 along the "
                "xy projection of the dipole and minor semi-axis b = r_O perpendicular to it. "
                "A 3\u03c3 elliptical cutoff was applied. For dipoles with a negligible xy "
                "component, a circular Gaussian of width \u03c3 = r_O was substituted.",
            )]

    return md, ub


def _dipole_xy_metric_sentence(orientation_metric: str) -> tuple:
    """Return (markdown_sentence, unicode_sentence) for the orientation metric."""
    if orientation_metric == "angle_to_z":
        md = (
            r"The orientation metric mapped to each grid cell was the dipole angle "
            r"$\theta = \arccos(\hat{\mathbf{d}} \cdot \hat{\mathbf{z}})$ in degrees "
            r"(Eq.\,3), ranging from $0^\circ$ (oxygen pointing along +z) to "
            r"$180^\circ$ (oxygen pointing along \textminus z), with $90^\circ$ "
            r"representing a horizontal, randomly oriented dipole."
        )
        ub = (
            "The orientation metric mapped to each grid cell was the dipole angle "
            "\u03b8 = arccos(d\u0302 \u00b7 \u1e91) in degrees (Eq.\u20093), ranging from "
            "0\u00b0 (oxygen pointing along +z) to 180\u00b0 (oxygen pointing along \u2212z), "
            "with 90\u00b0 representing a horizontal, randomly oriented dipole."
        )
        eq_md = r"$$\theta = \arccos\!\left(\hat{\mathbf{d}} \cdot \hat{\mathbf{z}}\right)$$"
        eq_ub = "(Eq.\u20093)\u2003\u03b8 = arccos(d\u0302 \u00b7 \u1e91)"
    elif orientation_metric == "order_parameter":
        md = (
            r"The orientation metric was the second-rank orientational order parameter "
            r"$S = \tfrac{1}{2}(3\cos^2\theta - 1)$ (Eq.\,3), ranging from $-0.5$ "
            r"(dipole perpendicular to $z$) through $0$ (random) to $1.0$ (fully aligned)."
        )
        ub = (
            "The orientation metric was the second-rank orientational order parameter "
            "S = \u00bd(3cos\u00b2\u03b8 \u2212 1) (Eq.\u20093), ranging from \u22120.5 "
            "(dipole perpendicular to z) through 0 (random) to 1.0 (fully aligned)."
        )
        eq_md = r"$$S = \frac{1}{2}\left(3\cos^2\theta - 1\right)$$"
        eq_ub = "(Eq.\u20093)\u2003S = \u00bd(3cos\u00b2\u03b8 \u2212 1)"
    else:  # vector_field
        md = (
            r"The orientation metric was the three Cartesian components of the unit dipole "
            r"vector $\hat{\mathbf{d}} = (d_x,\, d_y,\, d_z)$, each accumulated and "
            r"averaged independently on the grid, yielding a spatially resolved vector field "
            r"of mean dipole orientation (Eq.\,3)."
        )
        ub = (
            "The orientation metric was the three Cartesian components of the unit dipole "
            "vector d\u0302 = (d_x, d_y, d_z), each accumulated and averaged independently, "
            "yielding a spatially resolved vector field of mean dipole orientation (Eq.\u20093)."
        )
        eq_md = r"$$\hat{\mathbf{d}} = \left(d_x,\, d_y,\, d_z\right) / |\mathbf{d}|$$"
        eq_ub = "(Eq.\u20093)\u2003d\u0302 = (d_x, d_y, d_z) / |d|"

    return md, ub, eq_md, eq_ub


def build_water_dipole_xy_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for the planar XY dipole orientation maps.

    Three LD-structure prose paragraphs, past tense, equations referenced inline.
    """
    z_centers = params.get("z_slice_centers", [])
    z_slice_width = params.get("z_slice_width", 2.0)
    xy_grid_size = params.get("xy_grid_size", 0.5)
    step = params.get("step", 1)
    orientation_metric = params.get("orientation_metric", "angle_to_z")
    water_vdw_radius = params.get("water_vdw_radius", 1.52)
    hydrogen_vdw_radius = params.get("hydrogen_vdw_radius", 1.2)

    z_centers_str = ", ".join(_fmt(v) for v in z_centers) if z_centers else "auto-detected"
    n_slices = len(z_centers) if z_centers else "N"

    metric_md, _, eq_md, _ = _dipole_xy_metric_sentence(orientation_metric)
    spatial_md, _ = _dipole_xy_spatial_paragraph_text(params)

    lines = [
        "## Methods: Planar Water Dipole Orientation Maps",
        "",
        # --- Paragraph 1: slab geometry and grid setup ---
        rf"The spatial distribution of water dipole orientation in the $xy$ plane was "
        rf"computed at {n_slices} discrete $z$-slices centred at "
        rf"$z_k \in \{{{z_centers_str}\}}$ Å. "
        rf"Within each slab of thickness $\Delta z = {_fmt(z_slice_width)}$ Å, molecules "
        r"whose oxygen $z$-coordinate satisfied",
        "",
        "$$",
        r"\left| z_O - z_k \right| \le \frac{\Delta z}{2}",
        "$$",
        "",
        rf"were selected for analysis (Eq.\,1). A uniform $xy$ grid of spacing "
        rf"$\Delta_{{xy}} = {_fmt(xy_grid_size)}$ Å was constructed over the full "
        r"periodic box, and the dipole vector $\mathbf{d}$ was computed for each "
        r"selected molecule from",
        "",
        "$$",
        r"\mathbf{d} = \mathbf{r}_O - \tfrac{1}{2}\left(\mathbf{r}_{H_1} + "
        r"\mathbf{r}_{H_2}\right)",
        "$$",
        "",
        r"consistent with the direction of the permanent dipole moment (Eq.\,2). "
        + metric_md,
        "",
        eq_md,
        "",
        # --- Paragraph 2: spatial assignment ---
        spatial_md,
        "",
        # --- Paragraph 3: frame averaging ---
        rf"The trajectory was sampled at every {_fmt(step)} frame(s). For each grid cell, "
        r"the final orientation value $\bar{V}(x_i, y_j;\, z_k)$ was obtained as the "
        r"weighted average over all accumulated contributions:",
        "",
        "$$",
        r"\bar{V}(x_i, y_j;\, z_k) = \frac{\displaystyle\sum_{f,m} w_{f,m}(x_i,y_j)\, "
        r"V_{f,m}}{\displaystyle\sum_{f,m} w_{f,m}(x_i,y_j)}",
        "$$",
        "",
        r"where $V_{f,m}$ is the orientation metric of molecule $m$ in frame $f$, "
        r"$w_{f,m}(x_i, y_j)$ is the spatial weight assigned to cell $(x_i, y_j)$, "
        r"and the sums run over all molecules in the slab across all analysed frames. "
        r"Grid cells with no contributing molecules were left at zero and excluded from "
        r"visualisation.",
        "",
        # --- Paragraph 4: top vs bottom surface interpretation ---
        r"Slices were placed near both clay\u2013water interfaces. Where slice centres "
        r"were auto-detected from the clay interface boundaries, slices at the upper "
        r"surface (positive-$z$ side) were positioned at $z_k = z_\mathrm{surf}^+ - \delta$ "
        r"(water immediately below the upper clay), and slices at the lower surface "
        r"(negative-$z$ side) at $z_k = z_\mathrm{surf}^- + \delta$, where "
        r"$\delta \in \{2, 5\}$ \AA{}. The channel midpoint ($z = 0$) was also "
        r"included as a reference slice. Because the dipole angle $\theta$ is always "
        r"measured against the global $+z$ axis, its directional meaning is "
        r"surface-dependent: at slices near the upper clay, $\theta < 90^\circ$ "
        r"indicates preferential oxygen alignment toward that surface; at slices near "
        r"the lower clay, $\theta > 90^\circ$ signals the same orientation relative to "
        r"the surface below. Consequently, maps from the two surfaces display "
        r"complementary colour distributions when the colourmap is centred at $90^\circ$.",
    ]
    return "\n".join(lines)


def build_water_dipole_xy_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build Word-friendly Unicode prose blocks for the XY dipole orientation methods.

    Three LD-structure paragraphs, equations referenced by number, no sub-headers.
    """
    z_centers = params.get("z_slice_centers", [])
    z_slice_width = params.get("z_slice_width", 2.0)
    xy_grid_size = params.get("xy_grid_size", 0.5)
    step = params.get("step", 1)
    orientation_metric = params.get("orientation_metric", "angle_to_z")

    z_centers_str = ", ".join(_fmt(v) for v in z_centers) if z_centers else "auto-detected"
    n_slices = len(z_centers) if z_centers else "N"

    _, metric_ub, _, eq_ub = _dipole_xy_metric_sentence(orientation_metric)
    _, spatial_ubs = _dipole_xy_spatial_paragraph_text(params)

    p1 = (
        "p",
        f"The spatial distribution of water dipole orientation in the xy plane was "
        f"computed at {n_slices} discrete z-slices centred at "
        f"z_k \u2208 {{{z_centers_str}}} \u00c5. "
        f"Within each slab of thickness \u0394z = {_fmt(z_slice_width)} \u00c5, "
        "molecules whose oxygen z-coordinate satisfied |z_O \u2212 z_k| \u2264 \u0394z/2 "
        "(Eq.\u20091) were selected for analysis. "
        "A uniform xy grid of spacing "
        f"\u0394_xy = {_fmt(xy_grid_size)} \u00c5 was constructed over the full periodic box. "
        "The molecular dipole vector d was computed from the oxygen position and the mean "
        "hydrogen position (Eq.\u20092), consistent with the direction of the permanent "
        "dipole moment. " + metric_ub,
    )

    eq1 = ("eq", "(Eq.\u20091)\u2003|z_O \u2212 z_k| \u2264 \u0394z/2")
    eq2 = ("eq", "(Eq.\u20092)\u2003d = r_O \u2212 \u00bd(r_H\u2081 + r_H\u2082),\u2003d\u0302 = d / |d|")
    eq3 = ("eq", eq_ub)

    p3 = (
        "p",
        f"The trajectory was sampled at every {_fmt(step)} frame(s). For each grid cell, "
        "the final orientation value was obtained as the weighted average of all accumulated "
        "contributions (Eq.\u20094): the numerator sums the product of the spatial weight "
        "and orientation metric over all molecule\u2013frame pairs in the slab; the "
        "denominator sums the corresponding weights. Grid cells with no contributing "
        "molecules were excluded from visualisation.",
    )
    eq4 = (
        "eq",
        "(Eq.\u20094)\u2003V\u0305(x\u1d62, y\u2c7c; z\u2096) = "
        "\u03a3_{f,m} w_{f,m}\u00b7V_{f,m} / \u03a3_{f,m} w_{f,m}",
    )
    p4 = (
        "p",
        "Slices were placed near both clay\u2013water interfaces. Where slice centres were "
        "auto-detected from the clay interface boundaries, slices at the upper surface "
        "(positive-z side) were positioned at z\u2096 = z\u209a\u2091\u1d63\u1da0 \u2212 \u03b4 "
        "(water immediately below the upper clay), and slices at the lower surface "
        "(negative-z side) at z\u2096 = z\u209a\u2091\u1d63\u1da0 + \u03b4, where "
        "\u03b4 \u2208 {2, 5} \u00c5. The channel midpoint (z\u00a0=\u00a00) was also "
        "included as a reference slice. Because the dipole angle \u03b8 is always "
        "measured against the global +z axis, its directional meaning is surface-dependent: "
        "at slices near the upper clay, \u03b8\u00a0<\u00a090\u00b0 indicates preferential "
        "oxygen alignment toward that surface; at slices near the lower clay, "
        "\u03b8\u00a0>\u00a090\u00b0 signals the same orientation relative to the surface below. "
        "Consequently, maps from the two surfaces display complementary colour distributions "
        "when the colourmap is centred at 90\u00b0.",
    )

    return [p1, eq1, eq2, eq3] + spatial_ubs + [p3, eq4, p4]


# ──────────────────────────────────────────────────────────────────────────────
# TOP-LEVEL ENTRY POINT — WATER DIPOLE METHODS
# ──────────────────────────────────────────────────────────────────────────────

def write_water_dipole_methods(
    results_obj: Any = None,
    dipole_z_params: Optional[Dict[str, Any]] = None,
    dipole_xy_params: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    show_in_notebook: bool = True,
    save_docx: bool = True,
):
    """Generate methods text for both water dipole orientation analyses.

    Parameters
    ----------
    results_obj : ignored (kept for API consistency)
    dipole_z_params : dict with keys: bin_size, angle_bin_size
    dipole_xy_params : dict with keys: z_slice_centers, z_slice_width, xy_grid_size,
        step, orientation_metric, smoothing_method, water_vdw_radius, hydrogen_vdw_radius,
        xy_projection, projection_method, projection_radius, ellipse_aspect_ratio
    output_dir : Path for saving .docx
    show_in_notebook : bool
    save_docx : bool

    Returns
    -------
    (z_text, xy_text, saved_path)
    """
    del results_obj

    if dipole_z_params is None:
        dipole_z_params = {}
    if dipole_xy_params is None:
        dipole_xy_params = {}

    z_md = build_water_dipole_z_methods_text(dipole_z_params)
    xy_md = build_water_dipole_xy_methods_text(dipole_xy_params)

    if show_in_notebook:
        z_blocks = build_water_dipole_z_methods_manuscript_blocks(dipole_z_params)
        _show_methods_as_white_page(
            title="Methods: Water Dipole Orientation — z-Profile",
            blocks=z_blocks,
        )
        xy_blocks = build_water_dipole_xy_methods_manuscript_blocks(dipole_xy_params)
        _show_methods_as_white_page(
            title="Methods: Water Dipole Orientation — Planar XY Maps",
            blocks=xy_blocks,
        )

    saved_path = None
    if save_docx:
        out_dir = Path(output_dir) if output_dir else Path.cwd()
        out_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = out_dir / f"water_dipole_orientation_methods_{ts}.docx"

        doc = Document()

        for heading_style_name in ("Heading 1", "Heading 2"):
            if heading_style_name in doc.styles:
                doc.styles[heading_style_name].font.name = "Times New Roman"
                doc.styles[heading_style_name].font.color.rgb = RGBColor(0, 0, 0)

        for section_title, blocks in [
            (
                "Methods: Water Dipole Orientation \u2014 z-Profile",
                build_water_dipole_z_methods_manuscript_blocks(dipole_z_params),
            ),
            (
                "Methods: Water Dipole Orientation \u2014 Planar XY Maps",
                build_water_dipole_xy_methods_manuscript_blocks(dipole_xy_params),
            ),
        ]:
            heading = doc.add_heading(section_title, level=1)
            heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for run in heading.runs:
                run.font.name = "Times New Roman"
                run.font.color.rgb = RGBColor(0, 0, 0)

            for kind, text in blocks:
                line = _sanitize_xml_text(text)
                if not line:
                    continue
                p = doc.add_paragraph(line)
                if kind == "eq":
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in p.runs:
                        run.font.name = "Times New Roman"
                        run.font.size = Pt(11)
                else:
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    p.paragraph_format.space_after = Pt(8)
                    for run in p.runs:
                        run.font.name = "Times New Roman"
                        run.font.size = Pt(11)

        doc.styles["Normal"].font.name = "Times New Roman"
        doc.styles["Normal"].font.size = Pt(12)

        doc.save(str(saved_path))
        print(f"Word file saved -> {saved_path}")

    return z_md, xy_md, saved_path


# ──────────────────────────────────────────────────────────────────────────────
# ION SPATIAL DISTRIBUTION — XY PLANAR MAPS
# ──────────────────────────────────────────────────────────────────────────────

def build_ion_spatial_xy_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for ion spatial distribution XY heatmaps.

    Three LD-structure paragraphs, past tense, equations inline.
    Adapts to projection_mode: 'point', 'vdw_radius', 'solvation_shell',
    'hydrated_radius'.
    """
    ion_types        = params.get("ion_types", ["NA"])
    z_slice_centers  = params.get("z_slice_centers", [])
    z_slice_width    = params.get("z_slice_width", 5.0)
    xy_grid_size     = params.get("xy_grid_size", 1.0)
    step             = params.get("step", None)
    projection_mode  = params.get("projection_mode", "vdw_radius")
    vdw_radii        = params.get("vdw_radii", {})
    solvation_radii  = params.get("solvation_radii", {})
    hydrated_radii   = params.get("hydrated_radii", {})

    ion_str = ", ".join(ion_types) if ion_types else "ions"
    z_centers_str = (
        ", ".join(_fmt(v) for v in z_slice_centers) if z_slice_centers else "auto-detected"
    )
    n_slices = len(z_slice_centers) if z_slice_centers else "N"
    step_str = f"{_fmt(step)}" if step else "all"

    # --- Projection-mode-specific paragraph ---
    if projection_mode == "point":
        proj_para = (
            r"For each ion in the slab, the ion's $xy$ position was assigned to the "
            r"nearest grid cell using a two-dimensional histogram, so that each "
            r"ion–frame observation contributed a unit count to exactly one cell. "
            r"The accumulated histogram therefore represents the total number of "
            r"ion–frame observations per cell across the trajectory."
        )
        proj_ub = (
            "For each ion in the slab, the ion's xy position was assigned to the "
            "nearest grid cell using a two-dimensional histogram, so that each "
            "ion\u2013frame observation contributed a unit count to exactly one cell. "
            "The accumulated histogram represents the total number of ion\u2013frame "
            "observations per cell across the trajectory."
        )
    elif projection_mode == "vdw_radius":
        radii_str = (
            "; ".join(f"{k}: {v}\u00a0\u00c5" for k, v in vdw_radii.items())
            if vdw_radii else "literature values"
        )
        proj_para = (
            r"Rather than treating each ion as a point, a Gaussian footprint of "
            r"width equal to the ionic van der Waals radius $r_\mathrm{vdW}$ was "
            r"distributed over the grid. For ion $i$ at position $(x_i, y_i)$, the "
            r"contribution to grid cell $(x_c, y_c)$ was",
            "",
            "$$",
            r"w(x_c, y_c) = \exp\!\left(-\frac{d^2}{2\,r_\mathrm{vdW}^2}\right), "
            r"\quad d = \sqrt{(x_c-x_i)^2+(y_c-y_i)^2}",
            "$$",
            "",
            rf"where $w$ was set to zero for cells with $w < 0.01$ (i.e., beyond "
            rf"$\approx 3\,r_\mathrm{{vdW}}$). Periodic boundary conditions were "
            rf"applied to $d$ in both lateral dimensions. "
            rf"The van der Waals radii used were: {radii_str}."
        )
        proj_ub = (
            "Rather than treating each ion as a point, a Gaussian footprint of "
            "width equal to the ionic van der Waals radius r\u1d5a\u1d48\u1d42 was "
            "distributed over the grid. For ion i at position (x\u1d62, y\u1d62), the "
            "contribution to grid cell (x\u1d9c, y\u1d9c) was w = exp(\u22120.5\u00b7d\u00b2/r\u00b2) "
            "(Eq.\u20091), where d is the periodic-image-corrected distance to the cell centre. "
            "Contributions below 1% of the peak (w < 0.01) were discarded. "
            f"The van der Waals radii used were: {radii_str}."
        )
    elif projection_mode == "solvation_shell":
        radii_str = (
            "; ".join(f"{k}: {v}\u00a0\u00c5" for k, v in solvation_radii.items())
            if solvation_radii else "literature values"
        )
        proj_para = (
            r"The projected footprint of each ion was Gaussian-weighted with the radius "
            r"of its first solvation shell $r_\mathrm{sol}$. This choice captures the "
            r"spatial extent of the ion's immediate hydration layer rather than the "
            r"bare ionic size. For ion $i$ the grid contribution was",
            "",
            "$$",
            r"w(x_c, y_c) = \exp\!\left(-\frac{d^2}{2\,r_\mathrm{sol}^2}\right)",
            "$$",
            "",
            rf"with periodic-boundary-corrected distance $d$ and a cutoff at "
            rf"$w < 0.01$. Solvation shell radii used were: {radii_str}."
        )
        proj_ub = (
            "The projected footprint of each ion was Gaussian-weighted with the radius "
            "of its first solvation shell r\u209b\u2092\u2097. For ion i the grid "
            "contribution was w = exp(\u22120.5\u00b7d\u00b2/r\u00b2) (Eq.\u20091), "
            "with periodic-boundary-corrected distance d and a cutoff at w < 0.01. "
            f"Solvation shell radii used were: {radii_str}."
        )
    else:  # hydrated_radius
        radii_str = (
            "; ".join(f"{k}: {v}\u00a0\u00c5" for k, v in hydrated_radii.items())
            if hydrated_radii else "literature values"
        )
        proj_para = (
            r"Each ion was projected onto the $xy$ grid using a Gaussian footprint "
            r"parameterised by the effective hydrated ionic radius $r_\mathrm{hyd}$, "
            r"which represents the average size of the ion together with its tightly "
            r"bound hydration shells. The contribution to grid cell $(x_c, y_c)$ was",
            "",
            "$$",
            r"w(x_c, y_c) = \exp\!\left(-\frac{d^2}{2\,r_\mathrm{hyd}^2}\right)",
            "$$",
            "",
            rf"with periodic-boundary-corrected distance $d$ and a cutoff at "
            rf"$w < 0.01$. Hydrated radii used were: {radii_str}."
        )
        proj_ub = (
            "Each ion was projected onto the xy grid using a Gaussian footprint "
            "parameterised by the effective hydrated ionic radius r\u02b0\u02b8\u1d48. "
            "The grid contribution was w = exp(\u22120.5\u00b7d\u00b2/r\u00b2) (Eq.\u20091), "
            "with periodic-boundary-corrected distance d and a cutoff at w < 0.01. "
            f"Hydrated radii used were: {radii_str}."
        )

    # Build proj paragraph lines (point mode is a plain string; others are tuples)
    if projection_mode == "point":
        proj_lines = [proj_para]
    else:
        proj_lines = list(proj_para)

    lines = [
        "## Methods: Ion Spatial Distribution in the XY Plane",
        "",
        # --- Paragraph 1: slab selection and grid ---
        r"The in-plane spatial distribution of ions was characterised at "
        rf"{n_slices} discrete $z$-slice{'s' if n_slices != 1 else ''} whose centres "
        rf"$z_k \in \{{{z_centers_str}\}}$\,Å were identified as the dominant peaks "
        r"in the one-dimensional ion number-density profile along the channel normal. "
        r"Peak positions were located by analysing the $z$-density distribution across "
        r"the trajectory and retaining peaks that exceeded a minimum height threshold and "
        r"a minimum separation distance. "
        rf"For each slab of thickness $\Delta z = {_fmt(z_slice_width)}$\,Å, "
        r"an ion at $z$-position $z_\alpha$ was included when",
        "",
        "$$",
        r"\left| z_\alpha - z_k \right| \le \frac{\Delta z}{2}",
        "$$",
        "",
        rf"A uniform $xy$ grid of spacing $\Delta_{{xy}} = {_fmt(xy_grid_size)}$\,Å "
        r"was constructed to span the full periodic box dimensions, and ion coordinates "
        r"were referenced to the box-centred frame ($z = 0$ at the channel midpoint). "
        rf"The trajectory was sampled every {step_str} frame(s), "
        r"and the accumulated grid for each z-slice was divided by the total number of "
        r"analysed frames to yield the mean ion count per cell.",
        "",
        # --- Paragraph 2: projection-mode-specific ---
    ] + proj_lines + [
        "",
        # --- Paragraph 3: top/bottom surface interpretation ---
        r"Slices were placed at both clay–water interfaces simultaneously. "
        r"A slice at positive $z_k$ samples water near the upper (positive-$z$) clay "
        r"surface, while a slice at negative $z_k$ samples water near the lower clay "
        r"surface. Because the same global coordinate system is used throughout, "
        r"comparing maps at $+z_k$ and $-z_k$ directly reveals any asymmetry in "
        r"ion adsorption between the two clay surfaces. If both surfaces are "
        r"crystallographically equivalent, the two maps are expected to display the "
        r"same spatial pattern of ion accumulation relative to the underlying clay "
        r"lattice sites.",
    ]
    return "\n".join(lines)


def build_ion_spatial_xy_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build Word-friendly Unicode prose blocks for ion spatial XY methods."""
    ion_types        = params.get("ion_types", ["NA"])
    z_slice_centers  = params.get("z_slice_centers", [])
    z_slice_width    = params.get("z_slice_width", 5.0)
    xy_grid_size     = params.get("xy_grid_size", 1.0)
    step             = params.get("step", None)
    projection_mode  = params.get("projection_mode", "vdw_radius")
    vdw_radii        = params.get("vdw_radii", {})
    solvation_radii  = params.get("solvation_radii", {})
    hydrated_radii   = params.get("hydrated_radii", {})

    ion_str = ", ".join(ion_types) if ion_types else "ions"
    z_centers_str = (
        ", ".join(_fmt(v) for v in z_slice_centers) if z_slice_centers else "auto-detected"
    )
    n_slices = len(z_slice_centers) if z_slice_centers else "N"
    step_str = f"{_fmt(step)}" if step else "all"

    p1 = (
        "p",
        f"The in-plane spatial distribution of ions was characterised at "
        f"{n_slices} discrete z-slice{'s' if n_slices != 1 else ''} whose centres "
        f"z\u2096 \u2208 {{{z_centers_str}}} \u00c5 were identified as the dominant "
        "peaks in the one-dimensional ion number-density profile along the channel "
        "normal. Peak positions were located by analysing the z-density distribution "
        "across the trajectory and retaining peaks that exceeded a minimum height "
        "threshold and a minimum separation distance (Eq.\u20091). "
        f"For each slab of thickness \u0394z = {_fmt(z_slice_width)} \u00c5, "
        "an ion was included when |z\u03b1 \u2212 z\u2096| \u2264 \u0394z/2. "
        f"A uniform xy grid of spacing \u0394_xy = {_fmt(xy_grid_size)} \u00c5 "
        "was constructed over the full periodic box. Ion coordinates were referenced "
        "to the box-centred frame (z\u00a0=\u00a00 at the channel midpoint). "
        f"The trajectory was sampled every {step_str} frame(s), and each accumulated "
        "grid was divided by the number of analysed frames to yield the mean ion "
        "count per cell.",
    )
    eq1 = ("eq", "(Eq.\u20091)\u2003|z\u03b1 \u2212 z\u2096| \u2264 \u0394z/2")

    if projection_mode == "point":
        p2 = (
            "p",
            "For each ion in the slab, the ion's xy position was assigned to the "
            "nearest grid cell using a two-dimensional histogram, so that each "
            "ion\u2013frame observation contributed a unit count to exactly one cell. "
            "The accumulated histogram represents the total number of ion\u2013frame "
            "observations per cell across the trajectory.",
        )
        proj_blocks = [p2]
    else:
        if projection_mode == "vdw_radius":
            radii_dict = vdw_radii
            radius_label = "van der Waals"
            r_sym = "r\u1d5a\u1d48\u1d42"
        elif projection_mode == "solvation_shell":
            radii_dict = solvation_radii
            radius_label = "first solvation shell"
            r_sym = "r\u209b\u2092\u2097"
        else:
            radii_dict = hydrated_radii
            radius_label = "hydrated ionic"
            r_sym = "r\u02b0\u02b8\u1d48"
        radii_str = (
            "; ".join(f"{k}: {v}\u00a0\u00c5" for k, v in radii_dict.items())
            if radii_dict else "literature values"
        )
        p2 = (
            "p",
            f"Rather than treating each ion as a point, a Gaussian footprint parameterised "
            f"by the ionic {radius_label} radius {r_sym} was distributed over the grid. "
            f"For ion i at position (x\u1d62, y\u1d62), the contribution to grid cell "
            "(x\u1d9c, y\u1d9c) was w = exp(\u22120.5\u00b7d\u00b2/r\u00b2) (Eq.\u20092), "
            "where d is the periodic-image-corrected lateral distance. "
            "Contributions below 1% of the peak (w < 0.01) were discarded. "
            f"{radius_label.capitalize()} radii used: {radii_str}.",
        )
        eq2 = (
            "eq",
            "(Eq.\u20092)\u2003w(x\u1d9c, y\u1d9c) = exp(\u22120.5\u00b7d\u00b2/"
            + r_sym + "\u00b2),\u2003d = \u221a[(x\u1d9c\u2212x\u1d62)\u00b2+(y\u1d9c\u2212y\u1d62)\u00b2]",
        )
        proj_blocks = [p2, eq2]

    p3 = (
        "p",
        "Slices were placed at both clay\u2013water interfaces simultaneously. "
        "A slice at positive z\u2096 samples ions near the upper (positive-z) clay "
        "surface, while a slice at negative z\u2096 samples ions near the lower clay "
        "surface. Because the same global coordinate system is used throughout, "
        "comparing maps at +z\u2096 and \u2212z\u2096 directly reveals any asymmetry in "
        "ion adsorption between the two clay surfaces. If both surfaces are "
        "crystallographically equivalent, the two maps display the same spatial "
        "pattern of ion accumulation relative to the underlying clay lattice sites.",
    )

    return [p1, eq1] + proj_blocks + [p3]


def write_ion_spatial_xy_methods(
    results_obj: Any = None,
    params: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    show_in_notebook: bool = True,
    save_docx: bool = True,
):
    """Generate methods text for the ion spatial distribution XY analysis.

    Parameters
    ----------
    results_obj : ignored (kept for API consistency)
    params : dict with keys: ion_types, z_slice_centers, z_slice_width,
        xy_grid_size, step, projection_mode, vdw_radii, solvation_radii,
        hydrated_radii
    output_dir : Path for saving .docx
    show_in_notebook : bool
    save_docx : bool

    Returns
    -------
    (text, saved_path)
    """
    del results_obj
    if params is None:
        params = {}

    md = build_ion_spatial_xy_methods_text(params)

    if show_in_notebook:
        blocks = build_ion_spatial_xy_methods_manuscript_blocks(params)
        _show_methods_as_white_page(
            title="Methods: Ion Spatial Distribution — Planar XY Maps",
            blocks=blocks,
        )

    saved_path = None
    if save_docx:
        out_dir = Path(output_dir) if output_dir else Path.cwd()
        out_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = out_dir / f"ion_spatial_xy_methods_{ts}.docx"

        doc = Document()

        for heading_style_name in ("Heading 1", "Heading 2"):
            if heading_style_name in doc.styles:
                doc.styles[heading_style_name].font.name = "Times New Roman"
                doc.styles[heading_style_name].font.color.rgb = RGBColor(0, 0, 0)

        heading = doc.add_heading(
            "Methods: Ion Spatial Distribution \u2014 Planar XY Maps", level=1
        )
        heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for run in heading.runs:
            run.font.name = "Times New Roman"
            run.font.color.rgb = RGBColor(0, 0, 0)

        for kind, text in build_ion_spatial_xy_methods_manuscript_blocks(params):
            line = _sanitize_xml_text(text)
            if not line:
                continue
            p = doc.add_paragraph(line)
            if kind == "eq":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(11)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_after = Pt(8)
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(11)

        doc.styles["Normal"].font.name = "Times New Roman"
        doc.styles["Normal"].font.size = Pt(12)

        doc.save(str(saved_path))
        print(f"Word file saved -> {saved_path}")

    return md, saved_path


# ──────────────────────────────────────────────────────────────────────────────
# ELECTROSTATIC POTENTIAL — XY PLANAR MAPS + 3D HISTOGRAM SURFACE
# ──────────────────────────────────────────────────────────────────────────────

def build_electrostatic_potential_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for electrostatic potential XY maps + 3D histogram.

    Three LD-structure paragraphs, past tense, equations referenced inline.
    """
    z_centers = params.get("z_slice_centers", [])
    z_slice_width = params.get("z_slice_width", 2.0)
    xy_grid_size = params.get("xy_grid_size", 0.5)
    step = params.get("step", 1)
    potential_calculation_method = params.get("potential_calculation_method", "point_charges")
    dielectric_screening = params.get("dielectric_screening", True)
    relative_permittivity = params.get("relative_permittivity", 78.0)
    cutoff_distance = params.get("cutoff_distance", 15.0)
    gaussian_smoothing = params.get("gaussian_smoothing", True)
    smoothing_sigma = params.get("smoothing_sigma", None)
    if smoothing_sigma is None:
        smoothing_sigma = xy_grid_size
    return_negative_potential = params.get("return_negative_potential", True)
    surface_peak_method = params.get("surface_peak_method", "global_max")
    return_surface_peaks = params.get("return_surface_peaks", False)

    z_centers_str = ", ".join(_fmt(v) for v in z_centers) if z_centers else "auto-detected"
    n_slices = len(z_centers) if z_centers else "N"
    step_str = _fmt(step) if step else "1"

    # screening sentence
    screening_str = (
        rf", after dividing all pairwise contributions by the relative permittivity "
        rf"$\varepsilon_r = {_fmt(relative_permittivity)}$ of bulk water "
        r"to account for dielectric screening in the aqueous medium"
        if dielectric_screening else ""
    )

    # smoothing sentence
    smoothing_str = (
        rf" The potential grids were subsequently smoothed with an isotropic "
        rf"Gaussian kernel of width $\sigma = {_fmt(smoothing_sigma)}$ Å to suppress "
        r"fluctuations arising from finite ion sampling."
        if gaussian_smoothing else ""
    )

    # sign convention sentence
    if return_negative_potential:
        sign_str = (
            r" For visualisation, the sign-inverted potential "
            r"$\Phi = -\langle\varphi\rangle$ was used so that regions of strong "
            r"negative electrostatic potential (attracting cations) appear as peaks "
            r"of large positive height."
        )
    else:
        sign_str = ""

    # surface peak sentence
    if return_surface_peaks:
        peak_method_str = {
            "global_max": "the global maximum across all $z$-slices",
            "weighted_average": "a frame-count-weighted average across $z$-slices",
        }.get(surface_peak_method, f"the '{surface_peak_method}' method")
        peak_str = (
            rf" A memory-efficient surface representation was derived by taking, "
            rf"at each $(x_i, y_j)$ position, {peak_method_str} of "
            rf"$\Phi(x_i, y_j;\, z_k)$ to yield a single projected surface "
            r"$\Phi_\mathrm{surf}(x_i, y_j)$."
        )
    else:
        peak_str = ""

    lines = [
        "## Methods: Electrostatic Potential Spatial Distribution",
        "",
        # --- Paragraph 1: grid geometry and ion slab assignment ---
        rf"The lateral distribution of the electrostatic potential generated by dissolved "
        rf"ions was mapped in the $xy$ plane at {n_slices} discrete $z$-positions. "
        rf"Each $z$-slice of thickness $\Delta z = {_fmt(z_slice_width)}$ Å was centred at "
        rf"$z_k \in \{{{z_centers_str}\}}$ Å, and ions falling within $|z \!-\! z_k| "
        r"\le \Delta z / 2$ were included in that slice. "
        rf"A uniform two-dimensional grid with spacing $\Delta_{{xy}} = {_fmt(xy_grid_size)}$ Å "
        r"was constructed over the full periodic $xy$ box for each slice, and the trajectory "
        rf"was sampled every {step_str} frame(s).",
        "",
        # --- Paragraph 2: Coulomb summation, screening, smoothing, averaging ---
        r"For each sampled frame, the electrostatic potential $\varphi(\mathbf{r}_g;\, z_k)$ "
        r"at every grid point $\mathbf{r}_g = (x_i, y_j)$ was evaluated as a direct "
        r"Coulomb sum over all ions within the cutoff "
        rf"$r_\mathrm{{cut}} = {_fmt(cutoff_distance)}$ Å{screening_str}:",
        "",
        "$$",
        r"\varphi(x_i, y_j;\, z_k) = \sum_{n:\,r_{n,g} \le r_{\mathrm{cut}}} "
        r"\frac{q_n}{r_{n,g}}",
        "$$",
        "",
        r"where $q_n$ is the partial charge of ion $n$ and $r_{n,g}$ is the "
        r"minimum-image distance from $n$ to grid point $g$. "
        r"Frame-level grids were accumulated and normalised by the total number of "
        r"sampled frames to give the time-averaged potential "
        r"$\langle\varphi\rangle(x_i, y_j;\, z_k)$."
        + smoothing_str
        + sign_str,
        "",
        # --- Paragraph 3: 2D maps, 3D histogram bars, surface projection ---
        r"The time-averaged potential was visualised in two complementary ways. "
        r"First, per-slice two-dimensional heatmaps of "
        r"$\Phi(x_i, y_j;\, z_k)$ were produced to reveal the lateral pattern of "
        r"electrostatic attraction and repulsion at each selected $z$-plane. "
        r"Second, three-dimensional histogram surfaces were constructed in which the "
        r"height of each bar is proportional to $\Phi$ at that grid position, with "
        r"bars coloured by potential magnitude; the clay framework was overlaid as "
        r"isocontour lines of the Si and MgOH atom density. "
        + peak_str
        + r" Together, the 2D maps and 3D histogram surfaces show how the "
        r"electrostatic landscape is modulated by the periodic arrangement of the "
        r"ditrigonal cavities in the clay tetrahedral sheet.",
    ]

    return "\n".join(lines)


def build_electrostatic_potential_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build Word-friendly Unicode prose blocks for the electrostatic potential methods.

    Three LD-structure paragraphs with equations referenced inline, past tense.
    """
    z_centers = params.get("z_slice_centers", [])
    z_slice_width = params.get("z_slice_width", 2.0)
    xy_grid_size = params.get("xy_grid_size", 0.5)
    step = params.get("step", 1)
    potential_calculation_method = params.get("potential_calculation_method", "point_charges")
    dielectric_screening = params.get("dielectric_screening", True)
    relative_permittivity = params.get("relative_permittivity", 78.0)
    cutoff_distance = params.get("cutoff_distance", 15.0)
    gaussian_smoothing = params.get("gaussian_smoothing", True)
    smoothing_sigma = params.get("smoothing_sigma", None)
    if smoothing_sigma is None:
        smoothing_sigma = xy_grid_size
    return_negative_potential = params.get("return_negative_potential", True)
    surface_peak_method = params.get("surface_peak_method", "global_max")
    return_surface_peaks = params.get("return_surface_peaks", False)

    z_centers_str = ", ".join(_fmt(v) for v in z_centers) if z_centers else "auto-detected"
    n_slices = len(z_centers) if z_centers else "N"
    step_str = _fmt(step) if step else "1"

    screening_ub = (
        f", after dividing all pairwise contributions by the relative permittivity "
        f"\u03b5_r\u2009=\u2009{_fmt(relative_permittivity)} of bulk water "
        "to account for dielectric screening"
        if dielectric_screening else ""
    )
    smoothing_ub = (
        f" Each potential grid was subsequently smoothed with an isotropic Gaussian "
        f"kernel of width \u03c3\u2009=\u2009{_fmt(smoothing_sigma)}\u2009\u00c5 to "
        "suppress sampling fluctuations."
        if gaussian_smoothing else ""
    )
    sign_ub = (
        " For visualisation the sign-inverted potential \u03a6 = \u2212\u27e8\u03c6\u27e9 "
        "was used so that regions of strong negative electrostatic potential "
        "(attracting cations) appear as high-magnitude peaks."
        if return_negative_potential else ""
    )
    if return_surface_peaks:
        peak_method_str = {
            "global_max": "the global maximum across all z-slices",
            "weighted_average": "a frame-count-weighted average across z-slices",
        }.get(surface_peak_method, f"the '{surface_peak_method}' method")
        peak_ub = (
            f" A projected surface \u03a6_surf(x\u1d62, y\u2c7c) was derived by taking "
            f"{peak_method_str} of \u03a6 at each xy position."
        )
    else:
        peak_ub = ""

    return [
        # --- Paragraph 1 ---
        (
            "p",
            f"The lateral distribution of the electrostatic potential generated by dissolved "
            f"ions was mapped in the xy plane at {n_slices} discrete z-positions. "
            f"Each z-slice of thickness \u0394z\u2009=\u2009{_fmt(z_slice_width)}\u2009\u00c5 "
            f"was centred at z_k \u2208 {{{z_centers_str}}}\u2009\u00c5, and ions falling within "
            f"|\u2009z \u2212 z_k\u2009| \u2264 \u0394z/2 were included in that slice. "
            f"A uniform xy grid with spacing \u0394_xy\u2009=\u2009{_fmt(xy_grid_size)}\u2009\u00c5 "
            f"was constructed over the full periodic box, and the trajectory was sampled every "
            f"{step_str} frame(s).",
        ),
        # --- Equation 1 ---
        (
            "eq",
            "(Eq.\u20091)\u2003\u03c6(x\u1d62, y\u2c7c;\u2003z_k) = "
            "\u2211_n  q_n / r_{n,g}    (sum over ions with r_{n,g} \u2264 r_cut)",
        ),
        # --- Paragraph 2 ---
        (
            "p",
            f"For each sampled frame, the electrostatic potential \u03c6(r_g;\u2003z_k) at every "
            f"grid point r_g\u2009=\u2009(x\u1d62, y\u2c7c) was evaluated as a direct Coulomb sum "
            f"(Eq.\u20091) over all ions within the cutoff r_cut\u2009=\u2009{_fmt(cutoff_distance)}\u2009\u00c5"
            f"{screening_ub}. "
            f"Frame-level grids were accumulated and normalised by the total number of sampled "
            f"frames to give the time-averaged potential \u27e8\u03c6\u27e9(x\u1d62, y\u2c7c;\u2003z_k)."
            + smoothing_ub
            + sign_ub,
        ),
        # --- Paragraph 3 ---
        (
            "p",
            "The time-averaged potential was visualised in two complementary ways. "
            "First, per-slice two-dimensional heatmaps of \u03a6(x\u1d62, y\u2c7c;\u2003z_k) revealed "
            "the lateral pattern of electrostatic attraction and repulsion at each selected z-plane. "
            "Second, three-dimensional histogram surfaces were constructed in which the height of "
            "each bar is proportional to \u03a6 at that grid position, with bars coloured by "
            "potential magnitude; the clay framework was overlaid as isocontour lines of the "
            "Si and MgOH atom density."
            + peak_ub
            + " Together, the 2D maps and 3D histogram surfaces show how the electrostatic "
            "landscape is modulated by the periodic arrangement of the ditrigonal cavities in "
            "the clay tetrahedral sheet.",
        ),
    ]


def write_electrostatic_potential_methods(
    results_obj=None,
    params: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    show_in_notebook: bool = True,
    save_docx: bool = True,
):
    """Convenience wrapper: write electrostatic potential methods for notebook use.

    Parameters
    ----------
    results_obj : ignored (accepted for API symmetry)
    params : dict
        Keys drawn from ``calculate_electrostatic_potential_spatial_distribution_xy``
        and ``plot_electrostatic_potential_3d_histograms_flipped3`` parameters.
        Commonly used keys: z_slice_centers, z_slice_width, xy_grid_size, step,
        potential_calculation_method, dielectric_screening, relative_permittivity,
        cutoff_distance, gaussian_smoothing, smoothing_sigma, return_negative_potential,
        return_surface_peaks, surface_peak_method.
    output_dir : Path-like, optional
    show_in_notebook : bool
    save_docx : bool

    Returns
    -------
    (text, saved_path)
    """
    del results_obj
    if params is None:
        params = {}

    md = build_electrostatic_potential_methods_text(params)

    if show_in_notebook:
        blocks = build_electrostatic_potential_methods_manuscript_blocks(params)
        _show_methods_as_white_page(
            title="Methods: Electrostatic Potential Spatial Distribution",
            blocks=blocks,
        )

    saved_path = None
    if save_docx:
        out_dir = Path(output_dir) if output_dir else Path.cwd()
        out_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = out_dir / f"electrostatic_potential_methods_{ts}.docx"

        doc = Document()

        for heading_style_name in ("Heading 1", "Heading 2"):
            if heading_style_name in doc.styles:
                doc.styles[heading_style_name].font.name = "Times New Roman"
                doc.styles[heading_style_name].font.color.rgb = RGBColor(0, 0, 0)

        heading = doc.add_heading(
            "Methods: Electrostatic Potential Spatial Distribution", level=1
        )
        heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for run in heading.runs:
            run.font.name = "Times New Roman"
            run.font.color.rgb = RGBColor(0, 0, 0)

        for kind, text in build_electrostatic_potential_methods_manuscript_blocks(params):
            line = _sanitize_xml_text(text)
            if not line:
                continue
            p = doc.add_paragraph(line)
            if kind == "eq":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(11)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_after = Pt(8)
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(11)

        doc.styles["Normal"].font.name = "Times New Roman"
        doc.styles["Normal"].font.size = Pt(12)

        doc.save(str(saved_path))
        print(f"Word file saved -> {saved_path}")

    return md, saved_path


# ──────────────────────────────────────────────────────────────────────────────
# WATER COORDINATION / SOLVATION SHELLS VS Z + 3D SURFACE VISUALISATION
# ──────────────────────────────────────────────────────────────────────────────

def build_coordination_shells_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for solvation-shell coordination analysis + 3D surfaces."""

    # ---- calculation params ----
    shell_radii = params.get("shell_radii", [3.5, 6.0, 9.0])
    ion_specific_radii = params.get("ion_specific_radii", {})
    step = params.get("step", 1)
    target_z_values = params.get("target_z_values", [])
    z_slice_width = params.get("z_slice_width", 1.0)
    xy_grid_size = params.get("xy_grid_size", 1.0)
    ion_types = params.get("ion_types", [])

    # ---- surface creation params ----
    smoothing = params.get("smoothing", True)
    smoothing_sigma = params.get("smoothing_sigma", 1.0)
    z_scale_factor = params.get("z_scale_factor", 1.0)
    shell_selection = params.get("shell_selection", ["first_shell", "second_shell", "third_shell"])

    # ---- helpers ----
    def _radii_str(radii):
        return ", ".join(_fmt(r) for r in radii)

    ion_str = ", ".join(ion_types) if ion_types else "all ions"
    z_centers_str = ", ".join(_fmt(v) for v in target_z_values) if target_z_values else "auto-detected"
    n_slices = len(target_z_values) if target_z_values else "N"
    n_shells = len(shell_selection)

    # default radii sentence
    default_radii_str = _radii_str(shell_radii)
    shell_bounds = []
    for i, r in enumerate(shell_radii):
        lo = _fmt(shell_radii[i - 1]) if i > 0 else "0"
        shell_bounds.append(rf"shell {i+1}: {lo}–{_fmt(r)} Å")

    # ion-specific radii sentences
    ion_radii_lines = []
    for ion, radii in ion_specific_radii.items():
        bounds = []
        for i, r in enumerate(radii):
            lo = _fmt(radii[i - 1]) if i > 0 else "0"
            bounds.append(rf"{lo}–{_fmt(r)} Å")
        ion_radii_lines.append(rf"  - {ion}: {'; '.join(bounds)}")
    ion_radii_block = ("\n".join(ion_radii_lines) + "\n") if ion_radii_lines else ""

    smoothing_str = (
        rf" A Gaussian kernel of width $\sigma = {_fmt(smoothing_sigma)}$ (in grid units) "
        r"was applied to each coordination surface to suppress single-frame sampling noise."
        if smoothing else ""
    )

    shell_names_latex = {"first_shell": r"first", "second_shell": r"second", "third_shell": r"third"}
    shell_list_str = ", ".join(shell_names_latex.get(s, s) for s in shell_selection)

    lines = [
        "## Methods: Ion Hydration Shells vs. z — Spatial Analysis and 3D Coordination Surfaces",
        "",
        # ---- Para 1: radial shell definitions ----
        rf"The hydration structure around dissolved ions ({ion_str}) was quantified as a "
        rf"function of the lateral position and $z$-distance from the clay surface. "
        rf"Solvation shells were defined by concentric radial cutoffs: "
        + "; ".join(shell_bounds)
        + r" from each ion centre. "
        + (
            r"Ion-specific radii were used where applicable: "
            + "; ".join(
                f"{ion}: " + "/".join(_fmt(r) for r in radii) + " Å"
                for ion, radii in ion_specific_radii.items()
            )
            + r" (in order, first–third shell)."
            if ion_specific_radii else ""
        ),
        "",
        # ---- Para 2: z-layer sampling + water counting ----
        rf"The trajectory was sampled every {_fmt(step)} frame(s) and, at each frame, "
        rf"a $z$-slab of thickness $\Delta z = {_fmt(z_slice_width)}$ Å centred at "
        rf"$z_k \in \{{{z_centers_str}\}}$ Å was interrogated. "
        r"Ions falling within $|z - z_k| \le \Delta z/2$ were identified and, for each "
        r"such ion, the number of water oxygen atoms (OW) within each concentric radial "
        r"shell was counted using the minimum-image distance metric. "
        r"The per-ion coordination numbers $\bar{n}_\mathrm{shell}$ were then "
        r"projected onto a uniform two-dimensional grid "
        rf"(spacing $\Delta_{{xy}} = {_fmt(xy_grid_size)}$ Å, "
        r"dimensions set by the $xy$ simulation box) by binning each ion's lateral "
        r"position $(x, y)$ — giving a mean coordination-number map "
        r"$\langle n_\mathrm{shell} \rangle(x_i, y_j;\, z_k)$ for each slice and shell.",
        "",
        # ---- Para 3: height surfaces + visualisation ----
        rf"Spatially resolved coordination maps were converted to "
        rf"three-dimensional height surfaces in which the surface elevation at "
        r"$(x_i, y_j)$ directly encodes the local coordination number, scaled by "
        rf"a factor of {_fmt(z_scale_factor)}."
        + smoothing_str
        + rf" Surfaces for the {shell_list_str} shells "
        r"were visualised using distinct colour maps per shell, revealing "
        r"how the clay ditrigonal cavity pattern modulates the hydration "
        r"structure of near-surface ions.",
    ]

    return "\n".join(lines)


def build_coordination_shells_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build Word-friendly Unicode blocks for coordination-shell methods."""

    shell_radii = params.get("shell_radii", [3.5, 6.0, 9.0])
    ion_specific_radii = params.get("ion_specific_radii", {})
    step = params.get("step", 1)
    target_z_values = params.get("target_z_values", [])
    z_slice_width = params.get("z_slice_width", 1.0)
    xy_grid_size = params.get("xy_grid_size", 1.0)
    ion_types = params.get("ion_types", [])
    smoothing = params.get("smoothing", True)
    smoothing_sigma = params.get("smoothing_sigma", 1.0)
    z_scale_factor = params.get("z_scale_factor", 1.0)
    shell_selection = params.get("shell_selection", ["first_shell", "second_shell", "third_shell"])

    ion_str = ", ".join(ion_types) if ion_types else "all ions"
    z_centers_str = ", ".join(_fmt(v) for v in target_z_values) if target_z_values else "auto-detected"

    shell_bounds = []
    for i, r in enumerate(shell_radii):
        lo = _fmt(shell_radii[i - 1]) if i > 0 else "0"
        shell_bounds.append(f"shell {i+1}: {lo}\u2013{_fmt(r)}\u2009\u00c5")

    ion_radii_bits = []
    for ion, radii in ion_specific_radii.items():
        ion_radii_bits.append(f"{ion}: " + "/".join(_fmt(r) for r in radii) + "\u2009\u00c5")

    smoothing_ub = (
        f" A Gaussian kernel of width \u03c3\u2009=\u2009{_fmt(smoothing_sigma)} (grid units) "
        "was applied to each coordination surface to suppress sampling noise."
        if smoothing else ""
    )

    shell_name_map = {"first_shell": "first", "second_shell": "second", "third_shell": "third"}
    shell_list_str = ", ".join(shell_name_map.get(s, s) for s in shell_selection)

    return [
        (
            "p",
            f"The hydration structure around dissolved ions ({ion_str}) was quantified as a "
            f"function of lateral position and z-distance from the clay surface. "
            f"Solvation shells were defined by concentric radial cutoffs: "
            + "; ".join(shell_bounds)
            + "."
            + (
                " Ion-specific radii were applied where available: "
                + "; ".join(ion_radii_bits)
                + " (first through third shell)."
                if ion_radii_bits else ""
            ),
        ),
        (
            "p",
            f"The trajectory was sampled every {_fmt(step)} frame(s). At each frame, "
            f"a z-slab of thickness \u0394z\u2009=\u2009{_fmt(z_slice_width)}\u2009\u00c5 centred at "
            f"z_k \u2208 {{{z_centers_str}}}\u2009\u00c5 was interrogated. "
            f"For each ion within the slab, the number of water oxygen (OW) atoms "
            f"within each radial shell was counted using the minimum-image convention. "
            f"Per-ion coordination numbers were binned onto a uniform xy grid "
            f"(\u0394_xy\u2009=\u2009{_fmt(xy_grid_size)}\u2009\u00c5) by each ion\u2019s "
            f"lateral (x, y) position, yielding a mean coordination-number map "
            f"\u27e8n_shell\u27e9(x\u1d62, y\u2c7c;\u2003z_k) per slice and shell.",
        ),
        (
            "p",
            f"Spatially resolved coordination maps were rendered as three-dimensional "
            f"height surfaces in which elevation encodes local coordination number "
            f"(scale factor {_fmt(z_scale_factor)})."
            + smoothing_ub
            + f" Surfaces for the {shell_list_str} shells were displayed with "
            f"per-shell colour maps, revealing how the clay ditrigonal cavity pattern "
            f"modulates the hydration structure of near-surface ions.",
        ),
    ]


def write_coordination_shells_methods(
    results_obj=None,
    params: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    show_in_notebook: bool = True,
    save_docx: bool = True,
):
    """Convenience wrapper: write coordination-shell methods for notebook use.

    Parameters
    ----------
    results_obj : ignored
    params : dict
        Keys drawn from ``calculate_solvation_shells_vs_z_detailed`` and
        ``create_coordination_height_surfaces`` / ``plot_coordination_height_surfaces``.
        Recommended keys: shell_radii, ion_specific_radii, step, target_z_values,
        z_slice_width, xy_grid_size, ion_types, smoothing, smoothing_sigma,
        z_scale_factor, shell_selection.
    output_dir : Path-like, optional
    show_in_notebook : bool
    save_docx : bool

    Returns
    -------
    (text, saved_path)
    """
    del results_obj
    if params is None:
        params = {}

    md = build_coordination_shells_methods_text(params)

    if show_in_notebook:
        blocks = build_coordination_shells_methods_manuscript_blocks(params)
        _show_methods_as_white_page(
            title="Methods: Ion Hydration Shells \u2014 Spatial Analysis and 3D Surfaces",
            blocks=blocks,
        )

    saved_path = None
    if save_docx:
        out_dir = Path(output_dir) if output_dir else Path.cwd()
        out_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = out_dir / f"coordination_shells_methods_{ts}.docx"

        doc = Document()

        for heading_style_name in ("Heading 1", "Heading 2"):
            if heading_style_name in doc.styles:
                doc.styles[heading_style_name].font.name = "Times New Roman"
                doc.styles[heading_style_name].font.color.rgb = RGBColor(0, 0, 0)

        heading = doc.add_heading(
            "Methods: Ion Hydration Shells \u2014 Spatial Analysis and 3D Surfaces", level=1
        )
        heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for run in heading.runs:
            run.font.name = "Times New Roman"
            run.font.color.rgb = RGBColor(0, 0, 0)

        for kind, text in build_coordination_shells_methods_manuscript_blocks(params):
            line = _sanitize_xml_text(text)
            if not line:
                continue
            p = doc.add_paragraph(line)
            if kind == "eq":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_after = Pt(8)
            for run in p.runs:
                run.font.name = "Times New Roman"
                run.font.size = Pt(11)

        doc.styles["Normal"].font.name = "Times New Roman"
        doc.styles["Normal"].font.size = Pt(12)

        doc.save(str(saved_path))
        print(f"Word file saved -> {saved_path}")

    return md, saved_path


# ──────────────────────────────────────────────────────────────────────────────
# RDF vs Z-POSITION — ION–WATER AND ION–ION PAIRS
# ──────────────────────────────────────────────────────────────────────────────

def build_rdf_vs_z_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for g(r,z) RDF analysis."""

    ion_pairs        = params.get("ion_pairs", [])
    r_max            = params.get("r_max", 12.0)
    dr               = params.get("dr", 0.1)
    z_bin_width      = params.get("z_bin_width", 1.0)
    step             = params.get("step", 1)
    density_mode     = params.get("density_mode", "global")
    ion_pair_radii   = params.get("ion_pair_radii", {})   # pairing boundaries dict

    # Classify pairs
    water_pairs = [p for p in ion_pairs if p.split("-")[-1].upper() in ("OW", "O", "WATER")]
    ion_ion_pairs = [p for p in ion_pairs if p not in water_pairs]

    water_str    = ", ".join(water_pairs)   if water_pairs    else "none"
    ion_ion_str  = ", ".join(ion_ion_pairs) if ion_ion_pairs  else "none"

    density_desc = {
        "global":       (r"bulk density of the simulation cell (total water molecules "
                         r"divided by total cell volume)"),
        "local":        r"local z-slice density (water molecules in each slab divided by slab volume)",
        "water_region": r"density of the water-containing region only",
    }.get(density_mode, rf"'{density_mode}' density")

    # Ion-pairing boundary sentence
    pairing_str = ""
    if ion_pair_radii:
        pairs_listed = "; ".join(
            f"{pair}: " + "/".join(_fmt(r) for r in radii) + " Å"
            for pair, radii in ion_pair_radii.items()
        )
        pairing_str = (
            r" Boundaries separating contact ion pairs (CIP), "
            r"solvent-shared ion pairs (SIP), and doubly solvent-separated "
            r"ion pairs (DSIP) were drawn at: "
            + pairs_listed + r"."
        )

    n_r = int(round(r_max / dr))

    lines = [
        "## Methods: Radial Distribution Functions vs. z-Position",
        "",
        # --- Para 1: g(r,z) definition and z-slice setup ---
        rf"Radial distribution functions (RDFs) were calculated as a function of "
        rf"$z$-distance from the clay surface to characterise the local solvation "
        rf"structure and ion-pairing state of dissolved species. "
        rf"The simulation box was divided into $z$-slabs of thickness "
        rf"$\Delta z = {_fmt(z_bin_width)}$ Å, and the trajectory was sampled every "
        rf"{_fmt(step)} frame(s). "
        rf"For each reference ion found within a given slab, distances to all target "
        rf"atoms in the entire simulation box were computed using the minimum-image "
        rf"convention with full periodic boundary conditions, retaining distances "
        rf"$0 < r \le {_fmt(r_max)}$ Å in {n_r} bins of width $\Delta r = {_fmt(dr)}$ Å.",
        "",
        # --- Para 2: normalisation ---
        r"The pair correlation function was obtained from the standard normalisation",
        "",
        "$$",
        r"g(r;\,z_k) = \frac{\langle n(r,\Delta r;\,z_k)\rangle / N_\mathrm{ref}(z_k)}"
        r"{\rho_\mathrm{ref} \cdot 4\pi r^2 \Delta r}",
        "$$",
        "",
        rf"where $\langle n(r,\Delta r;\,z_k)\rangle$ is the mean number of target atoms "
        rf"found in the shell $[r, r+\Delta r)$ around a reference ion in slab $k$, "
        rf"$N_{{\mathrm{{ref}}}}(z_k)$ is the number of reference ions in that slab, and "
        rf"$\rho_{{\mathrm{{ref}}}}$ is the {density_desc}. "
        rf"Ion–ion pairs always used the local z-slice density of the target species. "
        rf"Pairs analysed: ion–water ({water_str}); ion–ion ({ion_ion_str}).",
        "",
        # --- Para 3: ion-pairing classification (only if boundaries given) ---
        *(
            [
                r"For cation–anion pairs, the $g(r;\,z)$ profiles were interpreted "
                r"in terms of ion-pairing speciation. "
                r"Contact ion pairs (CIP) correspond to direct cation–anion contact, "
                r"solvent-shared ion pairs (SIP) to a pair separated by a single "
                r"water molecule, and doubly solvent-separated ion pairs (DSIP) to "
                r"pairs separated by two solvent layers."
                + pairing_str
                + r" The $g(r;\,z)$ heat maps were displayed with boundaries shown as "
                r"dashed vertical lines to indicate changes in pairing state as a "
                r"function of proximity to the clay surface.",
            ]
            if ion_ion_pairs else []
        ),
    ]

    return "\n".join(lines)


def build_rdf_vs_z_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build Word-friendly Unicode blocks for g(r,z) RDF methods."""

    ion_pairs        = params.get("ion_pairs", [])
    r_max            = params.get("r_max", 12.0)
    dr               = params.get("dr", 0.1)
    z_bin_width      = params.get("z_bin_width", 1.0)
    step             = params.get("step", 1)
    density_mode     = params.get("density_mode", "global")
    ion_pair_radii   = params.get("ion_pair_radii", {})

    water_pairs   = [p for p in ion_pairs if p.split("-")[-1].upper() in ("OW","O","WATER")]
    ion_ion_pairs = [p for p in ion_pairs if p not in water_pairs]
    water_str    = ", ".join(water_pairs)   if water_pairs    else "none"
    ion_ion_str  = ", ".join(ion_ion_pairs) if ion_ion_pairs  else "none"

    density_desc = {
        "global":       "bulk density of the simulation cell",
        "local":        "local z-slice density",
        "water_region": "density of the water-containing region",
    }.get(density_mode, density_mode)

    n_r = int(round(r_max / dr))

    pairing_str = ""
    if ion_pair_radii:
        pairs_listed = "; ".join(
            f"{pair}: " + "/".join(_fmt(r) for r in radii) + "\u2009\u00c5"
            for pair, radii in ion_pair_radii.items()
        )
        pairing_str = (
            " Boundaries between CIP, SIP, and DSIP states were drawn at: "
            + pairs_listed + "."
        )

    blocks = [
        (
            "p",
            f"Radial distribution functions (RDFs) were calculated as a function of "
            f"z-distance from the clay surface. The simulation box was divided into "
            f"z-slabs of thickness \u0394z\u2009=\u2009{_fmt(z_bin_width)}\u2009\u00c5, "
            f"and the trajectory was sampled every {_fmt(step)} frame(s). "
            f"For each reference ion within a slab, distances to all target atoms were "
            f"computed with the minimum-image convention (PBC), retaining distances "
            f"0\u2009<\u2009r\u2009\u2264\u2009{_fmt(r_max)}\u2009\u00c5 in {n_r} "
            f"bins of width \u0394r\u2009=\u2009{_fmt(dr)}\u2009\u00c5.",
        ),
        (
            "eq",
            "(Eq.\u20091)\u2003g(r;\u2003z_k) = "
            "[\u27e8n(r,\u0394r;\u2003z_k)\u27e9 / N_ref(z_k)] / "
            "[\u03c1_ref \u00b7 4\u03c0r\u00b2\u0394r]",
        ),
        (
            "p",
            f"The pair correlation function g(r;\u2003z_k) (Eq.\u20091) was normalised "
            f"using \u03c1_ref = {density_desc} for ion\u2013water pairs, and the "
            f"local z-slice density of the target species for ion\u2013ion pairs. "
            f"Pairs analysed: ion\u2013water ({water_str}); ion\u2013ion ({ion_ion_str}).",
        ),
    ]

    if ion_ion_pairs:
        blocks.append(
            (
                "p",
                "For cation\u2013anion pairs, g(r;\u2003z) profiles were interpreted "
                "in terms of ion-pairing speciation: contact ion pairs (CIP) represent "
                "direct cation\u2013anion contact; solvent-shared ion pairs (SIP) "
                "are separated by one water molecule; and doubly solvent-separated ion "
                "pairs (DSIP) are separated by two solvent layers."
                + pairing_str
                + " Pairing boundaries were indicated as dashed lines on the g(r;\u2003z) "
                "heat maps.",
            )
        )

    return blocks


# ──────────────────────────────────────────────────────────────────────────────
# PMF VS Z — 1-D PROFILE
# ──────────────────────────────────────────────────────────────────────────────

def build_pmf_vs_z_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for calculate_pmf_vs_z."""
    ion_types = params.get("ion_types", [])
    temperature = params.get("temperature", 298.15)
    units = params.get("units", "kJ_mol")
    reference_region = params.get("reference_region", None)
    bulk_region_z = params.get("bulk_region_z", 0.0)
    shift_pmf = params.get("shift_pmf", True)
    noise_region = params.get("noise_region", None)
    flag_noise = params.get("flag_noise", False)
    symmetrize = params.get("symmetrize", False)
    symmetrize_method = params.get("symmetrize_method", "average")
    smoothing = params.get("smoothing", False)
    smoothing_method = params.get("smoothing_method", "gaussian")
    limit_pmf_range = params.get("limit_pmf_range", False)
    max_pmf_value = params.get("max_pmf_value", None)
    replace_high_pmf_method = params.get("replace_high_pmf_method", "cap")

    ion_str = ", ".join(ion_types) if ion_types else "N/A"
    units_label = "kJ mol\u207b\u00b9" if "kJ" in str(units) else "kcal mol\u207b\u00b9"
    ref_str = (
        f"a custom reference region $z \\in [{_fmt(reference_region[0])},\\ {_fmt(reference_region[1])}]$ \u00c5 "
        f"(bulk centre at $z = {_fmt(bulk_region_z)}$ \u00c5)"
        if reference_region else "the bulk region"
    )

    lines = [
        "## Methods: Potential of Mean Force Along the Channel Normal",
        "",
        rf"The one-dimensional potential of mean force (PMF) $W(z)$ along the channel normal "
        rf"was computed from the ion number-density profile $\rho(z)$ via the relation",
        "",
        "$$",
        rf"W(z) = -k_\mathrm{{B}}\,T\,\ln\!\left[\frac{{\rho(z)}}{{\rho_\mathrm{{ref}}}}\right]",
        "$$",
        "",
        rf"where $k_\mathrm{{B}}$ is the Boltzmann constant, $T = {_fmt(temperature)}$ K, and "
        rf"$\rho_\mathrm{{ref}}$ is the reference density evaluated at {ref_str}. "
        rf"PMF values are reported in {units_label} for ion types: {ion_str}.",
        "",
    ]

    if shift_pmf:
        lines += [rf"The PMF profile was shifted so that the reference region equals zero ({ref_str}).", ""]

    if flag_noise and noise_region:
        lines += [
            rf"Bins within the noise-flagging region "
            rf"$z \in [{_fmt(noise_region[0])},\\ {_fmt(noise_region[1])}]$ \u00c5 were excluded "
            rf"from analysis due to low ion sampling density in the channel centre.",
            "",
        ]

    if symmetrize:
        lines += [
            rf"The PMF was symmetrised with respect to $z = 0$ using the "
            rf"'{symmetrize_method}' method, exploiting the physical equivalence of the two "
            rf"clay\u2013water interfaces.",
            "",
        ]

    if smoothing:
        lines += [
            rf"A '{smoothing_method}' smoothing kernel was applied to reduce statistical noise "
            rf"while preserving the principal features of the free-energy landscape.",
            "",
        ]

    if limit_pmf_range and max_pmf_value is not None:
        lines += [
            rf"Extremely high PMF values exceeding {_fmt(max_pmf_value)} {units_label} — "
            rf"arising in regions of vanishing ion density — were {replace_high_pmf_method}ped "
            rf"to avoid artefacts in downstream visualisation.",
            "",
        ]

    return "\n".join(lines)


def build_pmf_vs_z_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build manuscript-friendly prose blocks for Word output."""
    ion_types = params.get("ion_types", [])
    temperature = params.get("temperature", 298.15)
    units = params.get("units", "kJ_mol")
    reference_region = params.get("reference_region", None)
    bulk_region_z = params.get("bulk_region_z", 0.0)
    shift_pmf = params.get("shift_pmf", True)
    noise_region = params.get("noise_region", None)
    flag_noise = params.get("flag_noise", False)
    symmetrize = params.get("symmetrize", False)
    symmetrize_method = params.get("symmetrize_method", "average")
    smoothing = params.get("smoothing", False)
    smoothing_method = params.get("smoothing_method", "gaussian")
    limit_pmf_range = params.get("limit_pmf_range", False)
    max_pmf_value = params.get("max_pmf_value", None)
    replace_high_pmf_method = params.get("replace_high_pmf_method", "cap")

    ion_str = ", ".join(ion_types) if ion_types else "N/A"
    units_label = "kJ mol\u207b\u00b9" if "kJ" in str(units) else "kcal mol\u207b\u00b9"
    ref_str = (
        f"a custom reference region z \u2208 [{_fmt(reference_region[0])}, {_fmt(reference_region[1])}] \u00c5 "
        f"(bulk centre at z\u2009=\u2009{_fmt(bulk_region_z)} \u00c5)"
        if reference_region else "the bulk region"
    )

    body = (
        f"The one-dimensional potential of mean force (PMF) W(z) along the channel normal "
        f"was computed from the ion number-density profile \u03c1(z) via the Boltzmann relation "
        f"W(z)\u2009=\u2009\u2212k\u1d2eT\u2009ln[\u03c1(z)/\u03c1_ref] (Eq.\u20091), "
        f"where T\u2009=\u2009{_fmt(temperature)} K and \u03c1_ref is the reference density "
        f"evaluated at {ref_str}. PMF values are reported in {units_label} for ion types: {ion_str}."
    )
    if shift_pmf:
        body += " The profile was shifted so that the reference region equals zero."
    if flag_noise and noise_region:
        body += (
            f" Bins within z \u2208 [{_fmt(noise_region[0])}, {_fmt(noise_region[1])}] \u00c5 "
            f"were excluded due to low ion sampling density."
        )
    if symmetrize:
        body += (
            f" The PMF was symmetrised about z\u2009=\u20090 using the '{symmetrize_method}' "
            f"method, exploiting the equivalence of the two clay\u2013water interfaces."
        )
    if smoothing:
        body += f" A '{smoothing_method}' smoothing kernel was applied to reduce statistical noise."
    if limit_pmf_range and max_pmf_value is not None:
        body += (
            f" PMF values exceeding {_fmt(max_pmf_value)} {units_label} were "
            f"{replace_high_pmf_method}ped to avoid visualisation artefacts."
        )

    return [
        ("p", body),
        ("eq", "(Eq.\u20091)\u2003W(z) = \u2212k\u1d2eT \u00b7 ln[\u03c1(z)\u2009/\u2009\u03c1_ref]"),
    ]


# ──────────────────────────────────────────────────────────────────────────────
# PMF VS Z FROM ION DENSITY — PLANAR XY SLABS
# ──────────────────────────────────────────────────────────────────────────────

def build_pmf_vs_z_from_ion_density_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for calculate_pmf_vs_z_from_ion_density."""
    ion_types = params.get("ion_types", [])
    target_z_values = params.get("target_z_values", [])
    z_slice_width = params.get("z_slice_width", 1.0)
    xy_grid_size = params.get("xy_grid_size", 1.0)
    temperature = params.get("temperature", 298.15)
    use_cache = params.get("use_cache", True)

    ion_str = ", ".join(ion_types) if ion_types else "N/A"
    z_vals_str = ", ".join(_fmt(v) for v in target_z_values) if target_z_values else "N/A"

    lines = [
        "## Methods: Potential of Mean Force from Ion Density \u2014 Planar XY Slabs",
        "",
        rf"The planar PMF $W(x, y;\, z_k)$ was derived from the local ion areal density "
        rf"$\rho_{{2D}}(x, y;\, z_k)$ computed within discrete $z$-slabs of half-width "
        rf"$\Delta z / 2 = {_fmt(z_slice_width / 2)}$ \u00c5 centred at "
        rf"$z_k \in \{{{z_vals_str}\}}$ \u00c5 for ion types: {ion_str}.",
        "",
        rf"A uniform 2D grid with spacing $\Delta_{{xy}} = {_fmt(xy_grid_size)}$ \u00c5 was "
        rf"constructed over the $xy$ extent of the simulation box. The resulting 2D density "
        rf"was converted to a local PMF via",
        "",
        "$$",
        rf"W(x_i, y_j;\, z_k) = -k_\mathrm{{B}}\,T\,\ln\!\left["
        rf"\frac{{\rho_{{2D}}(x_i, y_j;\, z_k)}}{{\langle\rho_{{2D}}\rangle_{{k}}}}\right]",
        "$$",
        "",
        rf"where $T = {_fmt(temperature)}$ K and $\langle\rho_{{2D}}\rangle_k$ is the "
        rf"spatial average over the full $xy$ grid within slab $k$.",
        "",
    ]

    if use_cache:
        lines += [
            r"Intermediate density arrays were stored in a persistent cache to avoid "
            r"redundant trajectory processing on repeated calls.",
            "",
        ]

    return "\n".join(lines)


def build_pmf_vs_z_from_ion_density_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build manuscript-friendly prose blocks for Word output."""
    ion_types = params.get("ion_types", [])
    target_z_values = params.get("target_z_values", [])
    z_slice_width = params.get("z_slice_width", 1.0)
    xy_grid_size = params.get("xy_grid_size", 1.0)
    temperature = params.get("temperature", 298.15)
    use_cache = params.get("use_cache", True)

    ion_str = ", ".join(ion_types) if ion_types else "N/A"
    z_vals_str = ", ".join(_fmt(v) for v in target_z_values) if target_z_values else "N/A"

    body = (
        f"The planar PMF W(x,\u2009y;\u2009z_k) was derived from the local ion areal density "
        f"\u03c1_2D(x,\u2009y;\u2009z_k) within z-slabs of half-width "
        f"\u0394z/2\u2009=\u2009{_fmt(z_slice_width / 2)} \u00c5 centred at "
        f"z_k \u2208 {{{z_vals_str}}} \u00c5 for ion types: {ion_str}. "
        f"A uniform 2D grid with spacing \u0394_xy\u2009=\u2009{_fmt(xy_grid_size)} \u00c5 "
        f"was used; ion counts were accumulated over all frames and converted to a local "
        f"PMF via the Boltzmann relation (Eq.\u20091), with T\u2009=\u2009{_fmt(temperature)} K "
        f"and the lateral spatial average \u27e8\u03c1_2D\u27e9_k as reference."
    )
    if use_cache:
        body += (
            " Intermediate density arrays were stored in a persistent cache to avoid "
            "redundant trajectory processing on repeated calls."
        )

    return [
        ("p", body),
        (
            "eq",
            "(Eq.\u20091)\u2003W(x\u1d62,\u2009y\u2c7c;\u2003z_k) = "
            "\u2212k\u1d2eT \u00b7 ln[\u03c1_2D(x\u1d62,\u2009y\u2c7c;\u2009z_k)\u2009/\u2009\u27e8\u03c1_2D\u27e9_k]",
        ),
    ]


# ──────────────────────────────────────────────────────────────────────────────
# PMF HEIGHT SURFACES — 3D ISOSURFACE RECONSTRUCTION
# ──────────────────────────────────────────────────────────────────────────────

def build_pmf_height_surfaces_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for create_pmf_height_surfaces."""
    ion_types = params.get("ion_types", [])
    z_surface_values = params.get("z_surface_values", [])
    smoothing = params.get("smoothing", True)
    z_scale_factor = params.get("z_scale_factor", None)
    grid_upsampling_factor = params.get("grid_upsampling_factor", 2)
    nan_handling = params.get("nan_handling", "interpolate")

    ion_str = ", ".join(ion_types) if ion_types else "N/A"
    z_surf_str = ", ".join(_fmt(v) for v in z_surface_values) if z_surface_values else "N/A"
    scale_str = "determined automatically from the data range" if z_scale_factor is None else f"fixed at {_fmt(z_scale_factor)}"

    lines = [
        "## Methods: PMF Height Surfaces \u2014 3D Isosurface Reconstruction",
        "",
        rf"Three-dimensional PMF height surfaces were constructed from the planar PMF grids "
        rf"$W(x, y;\, z_k)$ at reference planes $z_k \in \{{{z_surf_str}\}}$ \u00c5 for ion "
        rf"types: {ion_str}. The height surface maps the local free-energy value to an "
        rf"elevation above the reference plane, providing a topographic visualisation of "
        rf"energetically preferred and unfavourable regions.",
        "",
        rf"The $xy$ grid was upsampled by a factor of {grid_upsampling_factor} "
        rf"to enhance spatial resolution prior to surface construction. "
        rf"The $z$-scaling factor was {scale_str}.",
        "",
    ]

    if smoothing:
        lines += [
            r"A Gaussian smoothing kernel was applied to the PMF height field to suppress "
            r"high-frequency statistical noise while preserving the dominant topographic features.",
            "",
        ]

    if nan_handling == "interpolate":
        lines += [
            r"Grid cells with undefined PMF values (arising from zero ion count) were filled "
            r"by bilinear interpolation from neighbouring cells before surface construction.",
            "",
        ]
    else:
        lines += [rf"Grid cells with undefined PMF values were handled using the '{nan_handling}' strategy.", ""]

    return "\n".join(lines)


def build_pmf_height_surfaces_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build manuscript-friendly prose blocks for Word output."""
    ion_types = params.get("ion_types", [])
    z_surface_values = params.get("z_surface_values", [])
    smoothing = params.get("smoothing", True)
    z_scale_factor = params.get("z_scale_factor", None)
    grid_upsampling_factor = params.get("grid_upsampling_factor", 2)
    nan_handling = params.get("nan_handling", "interpolate")

    ion_str = ", ".join(ion_types) if ion_types else "N/A"
    z_surf_str = ", ".join(_fmt(v) for v in z_surface_values) if z_surface_values else "N/A"
    scale_str = "determined automatically from the data range" if z_scale_factor is None else f"fixed at {_fmt(z_scale_factor)}"

    body = (
        f"Three-dimensional PMF height surfaces were constructed from the planar PMF grids "
        f"W(x,\u2009y;\u2009z_k) at reference planes z_k \u2208 {{{z_surf_str}}} \u00c5 "
        f"for ion types: {ion_str}. The height surface maps the local free-energy value "
        f"to an elevation above the reference plane. "
        f"The xy grid was upsampled by a factor of {grid_upsampling_factor}; "
        f"the z-scaling factor was {scale_str}."
    )
    if smoothing:
        body += (
            " A Gaussian smoothing kernel was applied to suppress high-frequency statistical "
            "noise while preserving the dominant topographic features."
        )
    if nan_handling == "interpolate":
        body += (
            " Grid cells with undefined PMF values were filled by bilinear interpolation "
            "from neighbouring cells before surface construction."
        )
    else:
        body += f" Undefined PMF cells were handled using the '{nan_handling}' strategy."

    return [("p", body)]


# ──────────────────────────────────────────────────────────────────────────────
# NEURAL ENSEMBLE PMF — ClayPMF3D + ClayPMFNeuralEnsemble
# ──────────────────────────────────────────────────────────────────────────────

def build_neural_ensemble_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for the ClayPMFNeuralEnsemble workflow.

    Covers: WHAM self-consistency equations, neural network architecture and
    input normalisation, Approach-A (pooled grid) and Approach-B (importance-
    weighted frames) loss functions, marginal-consistency regulariser, cosine
    annealing schedule, hyperparameter tuning, ensemble statistics, and
    coupling free-energy analysis.
    """
    n_replicates      = params.get("n_replicates", 5)
    temperature       = params.get("temperature", 298.15)
    k_spring          = params.get("k_spring", 1000.0)
    equil_skip_ps     = params.get("equil_skip_ps", 1000.0)
    n_r_bins          = params.get("n_r_bins", 50)
    n_theta_bins      = params.get("n_theta_bins", 18)
    theta_range       = params.get("theta_range", (0.0, 90.0))
    cation_cutoff     = params.get("cation_cutoff", 0.5)
    cation_name       = params.get("cation_name", [])
    cation_range      = params.get("cation_range", (0, 4))
    hidden_sizes      = params.get("hidden_sizes", [128, 128, 64])
    n_layers          = len(hidden_sizes)
    seed              = params.get("seed", 42)
    salt              = params.get("salt", "")
    n_salt            = params.get("n_salt", None)
    fit_a             = params.get("fit_a", {})
    fit_b             = params.get("fit_b", {})
    lambda_marg       = params.get("lambda_marg", 1.0)
    val_frac          = params.get("val_frac", 0.15)
    tune_cv_epochs    = params.get("tune_cv_epochs", 150)
    tune_cv_patience  = params.get("tune_cv_patience", 30)
    zero_at           = params.get("zero_at", "bulk")
    pmf_max           = fit_a.get("pmf_max", params.get("pmf_max", 20.0))
    r_min             = fit_a.get("r_min", params.get("r_min", 0.20))
    lr_max_a          = fit_a.get("lr", 3e-4)
    lr_min_a          = fit_a.get("lr_min", 1e-6)
    epochs_a          = fit_a.get("epochs", 50000)
    l2_a              = fit_a.get("l2", 1e-5)
    batch_a           = fit_a.get("batch_size", 256)
    lr_max_b          = fit_b.get("lr", 3e-4)
    epochs_b          = fit_b.get("epochs", 50000)
    l2_b              = fit_b.get("l2", 1e-4)
    batch_b           = fit_b.get("batch_size", 512)
    n_r_b             = fit_b.get("n_r_bins", 80)
    n_t_b             = fit_b.get("n_theta_bins", 36)

    cat_str   = ", ".join(cation_name) if isinstance(cation_name, list) else str(cation_name)
    hs_str    = " \u2192 ".join(str(h) for h in hidden_sizes)
    salt_str  = f" ({salt}, {n_salt} molecules)" if salt and n_salt is not None else ""
    kT        = 8.314472e-3 * temperature   # kJ/mol
    beta      = 1.0 / kT

    lines = [
        "## Methods: Neural Ensemble PMF \u2014 Three-Dimensional Free-Energy Surface",
        "",
        # ── Section 1: Umbrella sampling and histogram accumulation ──────────
        "### 2.1 Umbrella Sampling and 3D Histogram",
        "",
        rf"The three-dimensional potential of mean force (PMF) "
        rf"$W(r, \theta, n_\mathrm{{cat}})$ was computed from {n_replicates} independent "
        rf"umbrella-sampling (US) replicates{salt_str} at $T = {_fmt(temperature)}$ K. "
        rf"A harmonic bias potential",
        "",
        "$$",
        r"V_i^{\mathrm{bias}}(r) = \tfrac{1}{2}\,k\,(r - r_i^0)^2",
        "$$",
        "",
        rf"with spring constant $k = {_fmt(k_spring)}$ kJ mol$^{{-1}}$ nm$^{{-2}}$ "
        rf"restrained the solute along the surface-normal reaction coordinate $r$ "
        rf"centred at window position $r_i^0$. "
        rf"The first {_fmt(equil_skip_ps)} ps of each window were discarded as equilibration "
        rf"before histogram accumulation. "
        rf"A three-dimensional histogram $H(r, \theta, n_\mathrm{{cat}})$ was built using "
        rf"$n_r = {n_r_bins}$ radial bins and $n_\theta = {n_theta_bins}$ angular bins "
        rf"over $\theta \in [{_fmt(theta_range[0])}^\circ,\, {_fmt(theta_range[1])}^\circ]$, "
        rf"where $\theta$ is the tilt angle of the CIP long axis relative to the clay-surface normal. "
        rf"The cation-coordination number $n_\mathrm{{cat}}$ counted {cat_str} ions "
        rf"within {_fmt(cation_cutoff)} nm of the CIP carboxylate oxygen atoms, "
        rf"discretised to integer values in $[{cation_range[0]},\, {cation_range[1]}]$.",
        "",
        # ── Section 2: WHAM self-consistency ────────────────────────────────
        "### 2.2 Weighted Histogram Analysis Method (WHAM)",
        "",
        rf"The unbiased probability density $\rho(\mathbf{{x}})$ over the collective "
        rf"coordinate $\mathbf{{x}} = (r, \theta, n_\mathrm{{cat}})$ was recovered by "
        rf"solving the WHAM self-consistency equations iteratively:",
        "",
        "$$",
        r"\rho(\mathbf{x}) = \frac{\displaystyle\sum_{i=1}^{N_w} n_i(\mathbf{x})}",
        r"{\displaystyle\sum_{i=1}^{N_w} N_i\,\exp\!\bigl[-\beta\,V_i^{\mathrm{bias}}(\mathbf{x}) + f_i\bigr]}",
        "$$",
        "",
        "$$",
        r"e^{-f_i} = \sum_{\mathbf{x}} \rho(\mathbf{x})\,\exp\!\bigl[-\beta\,V_i^{\mathrm{bias}}(\mathbf{x})\bigr]",
        "$$",
        "",
        rf"where $N_w$ is the number of US windows, $n_i(\mathbf{{x}})$ is the raw "
        rf"count in bin $\mathbf{{x}}$ from window $i$, $N_i$ is the total frame count "
        rf"in window $i$, $\beta = 1/k_\mathrm{{B}}T = {beta:.4f}$ (kJ mol$^{{-1}}$)$^{{-1}}$, "
        rf"and $f_i$ are dimensionless free-energy offsets updated self-consistently until "
        rf"$|\Delta f_i| < 10^{{-6}}$. "
        rf"The PMF was then obtained as",
        "",
        "$$",
        r"W(\mathbf{x}) = -k_\mathrm{B}T\,\ln\rho(\mathbf{x}) + C",
        "$$",
        "",
        rf"where the additive constant $C$ was chosen so that $W = 0$ in the "
        rf"{zero_at} region. "
        rf"Bins with $r < {_fmt(r_min)}$ nm were masked as inaccessible, and "
        rf"$W$ was clipped at $W_\mathrm{{max}} = {_fmt(pmf_max)}$ kJ mol$^{{-1}}$ to "
        rf"suppress divergences in sparsely visited grid cells. "
        rf"This procedure was repeated independently for each of the {n_replicates} replicates.",
        "",
        # ── Section 3: Neural network architecture ───────────────────────────
        "### 2.3 Neural Network Architecture and Input Normalisation",
        "",
        rf"To smooth WHAM noise and propagate inter-replicate uncertainty, each WHAM "
        rf"surface was fitted with a fully connected feed-forward neural network "
        rf"$\hat{{W}}_\phi : \mathbb{{R}}^3 \to \mathbb{{R}}$ with {n_layers} hidden layers "
        rf"of widths {hs_str} and tanh activations (linear output layer). "
        rf"The scalar output is the predicted PMF value. "
        rf"Networks were initialised with Xavier uniform weights (global seed {seed}). "
        rf"The three input features were $z$-score normalised before training:",
        "",
        "$$",
        r"\tilde{r} = \frac{r - \mu_r}{\sigma_r}, \quad"
        r"\tilde{\theta} = \frac{\theta - \mu_\theta}{\sigma_\theta}, \quad"
        r"\tilde{n} = \frac{n_\mathrm{cat} - \mu_n}{\sigma_n}",
        "$$",
        "",
        rf"where $\mu$ and $\sigma$ are the mean and standard deviation computed over "
        rf"all visited grid cells, ensuring that all three inputs contribute equally "
        rf"to the gradient signal during training regardless of their physical scales.",
        "",
        # ── Section 4: Approach A ─────────────────────────────────────────────
        "### 2.4 Training Approach A \u2014 Pooled WHAM Grid Cells",
        "",
        rf"In Approach~A, the network was trained to reproduce the WHAM PMF at every "
        rf"visited grid cell $\mathbf{{x}} \in \mathcal{{C}}$. "
        rf"The primary loss was the mean-squared error (MSE):",
        "",
        "$$",
        r"\mathcal{L}_A = \frac{1}{|\mathcal{C}|}\sum_{\mathbf{x}\in\mathcal{C}}"
        r"\bigl[\hat{W}_\phi(\mathbf{x}) - W_\mathrm{WHAM}(\mathbf{x})\bigr]^2",
        r"+ \lambda_{\mathrm{L_2}}\|\phi\|^2",
        r"+ \lambda_{\mathrm{marg}}\,\mathcal{R}_{\mathrm{marg}}",
        "$$",
        "",
        rf"with $\lambda_{{\mathrm{{L_2}}}} = {_fmt(l2_a)}$ (L$_2$ weight decay) and "
        rf"$\lambda_{{\mathrm{{marg}}}} = {_fmt(lambda_marg)}$ (marginal-correction blending factor). "
        rf"Rather than adding a penalty term to the loss function, marginal consistency "
        rf"was enforced by a pre-training target correction: "
        rf"for each radial bin $r_i$, the 3-D training targets were shifted by "
        rf"$\delta(r_i) = \lambda_{{\mathrm{{marg}}}}\,[W^{{1D}}_{{\mathrm{{WHAM}}}}(r_i) - W^{{1D}}_{{\mathrm{{ref}}}}(r_i)]$ "
        rf"before any gradient step, where $W^{{1D}}_{{\mathrm{{ref}}}}(r_i)$ is the "
        rf"log-sum-exp r-marginal of the original WHAM 3-D surface:",
        "",
        "$$",
        r"W^{1D}_{\mathrm{ref}}(r_i) = -k_\mathrm{B}T\,\ln\!\sum_{j,k}"
        r"\exp\!\Bigl(-\frac{W_{\mathrm{WHAM}}(r_i,\theta_j,n_k)}{k_\mathrm{B}T}\Bigr)",
        "$$",
        "",
        rf"This shifts every target in bin $r_i$ by the same constant $\delta(r_i)$, "
        rf"so the corrected targets already satisfy "
        rf"$W^{{1D}}(r_i) = W^{{1D}}_{{\mathrm{{WHAM}}}}(r_i)$ exactly when $\lambda_{{\mathrm{{marg}}}} = 1$. "
        rf"The NN then minimises plain MSE on these corrected targets. "
        rf"Training used the Adam optimiser for {epochs_a:,} epochs with batch size "
        rf"{batch_a} and a cosine annealing learning-rate schedule:",
        "",
        "$$",
        rf"\eta(t) = \eta_{{\min}} + \tfrac{{1}}{{2}}\,(\eta_{{\max}} - \eta_{{\min}})"
        rf"\left[1 + \cos\!\left(\frac{{\pi\,t}}{{T}}\right)\right]",
        "$$",
        "",
        rf"with $\eta_{{\max}} = {_fmt(lr_max_a)}$, $\eta_{{\min}} = {_fmt(lr_min_a)}$, "
        rf"and $T = {epochs_a:,}$ total epochs. "
        rf"A validation split (`val_split`) of grid cells was held out "
        rf"for early-stopping monitoring.",
        "",
        # ── Section 5: Approach B ─────────────────────────────────────────────
        "### 2.5 Training Approach B \u2014 WHAM-Weighted Histogram PMF",
        "",
        rf"Approach~B constructed a fine-grid PMF by accumulating trajectory frames "
        rf"with per-frame WHAM weights $w_f$, then trained the NN on that weighted PMF "
        rf"with plain MSE. "
        rf"The per-frame weights were computed from the converged WHAM free-energy offsets $f_i$:",
        "",
        "$$",
        r"w_f = "
        r"\frac{\exp\!\bigl[-\beta V_{i(f)}^{\mathrm{bias}}(r_f) - f_{i(f)}\bigr]}"
        r"{\displaystyle\sum_{i=1}^{N_w} N_i\,\exp\!\bigl[-\beta V_i^{\mathrm{bias}}(r_f) + f_i\bigr]}",
        "$$",
        "",
        rf"where $i(f)$ is the window from which frame $f$ was drawn. "
        rf"These weights were then used to fill a finer 3-D histogram "
        rf"($n_r = {n_r_b}$, $n_\theta = {n_t_b}$, same $n_\mathrm{{cat}}$ bins), "
        rf"yielding an unbiased probability density $P_{{\mathrm{{fine}}}}$ and a "
        rf"corresponding fine-resolution PMF $W_{{\mathrm{{fine}}}}(\mathbf{{x}}) = -k_\mathrm{{B}}T\,\ln P_{{\mathrm{{fine}}}}$. "
        rf"The NN was then trained on this fine-grid PMF by minimising plain MSE:",
        "",
        "$$",
        r"\mathcal{L}_B = \frac{1}{|\mathcal{C}_\mathrm{fine}|}"
        r"\sum_{\mathbf{x}\in\mathcal{C}_\mathrm{fine}}"
        r"\bigl[\hat{W}_\phi(\mathbf{x}) - W_{\mathrm{fine}}(\mathbf{x})\bigr]^2"
        r"+ \lambda_{\mathrm{L_2}}\|\phi\|^2",
        "$$",
        "",
        rf"The finer histogram resolution better resolves the contact-layer structure "
        rf"and implicitly up-weights configurations with high unbiased probability. "
        rf"Training used Adam for {epochs_b:,} epochs (batch {batch_b}, "
        rf"$\lambda_{{\mathrm{{L_2}}}} = {_fmt(l2_b)}$) "
        rf"with the same cosine schedule as Approach~A ($\eta_{{\max}} = {_fmt(lr_max_b)}$).",
        "",
        # ── Section 6: Hyperparameter tuning ──────────────────────────────────
        "### 2.6 Hyperparameter Optimisation",
        "",
        rf"For Approach~A, the network width, learning rate, and $\lambda_{{\mathrm{{L_2}}}}$ "
        rf"were selected by $k$-fold cross-validation ($k = 5$) over a grid of candidates "
        rf"(hidden sizes, lr, L$_2$). "
        rf"Each combination was trained for {tune_cv_epochs} epochs and the configuration "
        rf"minimising the mean validation MSE across folds was used for production. "
        rf"For Approach~B, which operates on the fine-grid PMF, "
        rf"hyperparameters were selected by a single held-out validation split "
        rf"with early stopping (patience = {tune_cv_patience} epochs), "
        rf"since $k$-fold cross-validation is not supported for the frame-reweighted workflow. "
        rf"The optimal configuration per approach was then used to train one network per "
        rf"replicate, yielding an ensemble of {n_replicates} models.",
        "",
        # ── Section 7: Ensemble statistics and uncertainty ────────────────────
        "### 2.7 Ensemble Mean, Uncertainty, and Coupling Free Energies",
        "",
        rf"After training, the ensemble mean and sample standard deviation of the "
        rf"PMF were computed point-wise across the {n_replicates} trained networks:",
        "",
        "$$",
        r"\langle W \rangle(\mathbf{x}) = \frac{1}{M}\sum_{m=1}^M \hat{W}^{(m)}_\phi(\mathbf{x})",
        "$$",
        "",
        "$$",
        r"\sigma_W(\mathbf{x}) = \sqrt{\frac{1}{M-1}\sum_{m=1}^M"
        r"\bigl[\hat{W}^{(m)}_\phi(\mathbf{x}) - \langle W \rangle(\mathbf{x})\bigr]^2}",
        "$$",
        "",
        rf"where $M = {n_replicates}$. "
        rf"The standard deviation field $\sigma_W$ provides a spatially resolved "
        rf"estimate of the inter-replicate statistical uncertainty, "
        rf"and is larger in sparsely sampled or geometrically frustrated regions. "
        rf"One-dimensional marginal profiles "
        rf"$\langle W \rangle(r)$, $\langle W \rangle(\theta)$, and "
        rf"$\langle W \rangle(n_\mathrm{{cat}})$ were obtained from the ensemble mean "
        rf"by Boltzmann marginalisation over the remaining coordinates. "
        rf"To quantify synergistic contributions of radial distance $r$ and tilt "
        rf"angle $\theta$ to the adsorption free energy, the coupling free energy was defined as",
        "",
        "$$",
        r"\Delta\Delta W(r,\theta) = \langle W \rangle(r,\theta)"
        r"- W(r) - W(\theta) + W_0",
        "$$",
        "",
        rf"where $W(r) = -k_\mathrm{{B}}T \ln \sum_j \exp(-\langle W \rangle(r,\theta_j)/k_\mathrm{{B}}T)$, "
        rf"$W(\theta) = -k_\mathrm{{B}}T \ln \sum_i \exp(-\langle W \rangle(r_i,\theta)/k_\mathrm{{B}}T)$, "
        rf"and $W_0$ is a bulk-referencing constant. "
        rf"A positive $\Delta\Delta W$ indicates that the two coordinates are "
        rf"anticorrelated (the system cannot simultaneously optimise both), "
        rf"while a negative value indicates synergistic stabilisation.",
        "",
    ]

    return "\n".join(lines)


def build_neural_ensemble_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build manuscript-friendly prose+equation blocks for Word output.

    Seven subsections mirroring build_neural_ensemble_methods_text:
    US/histogram, WHAM equations, NN architecture, Approach A loss,
    Approach B loss, hyperparameter tuning, ensemble statistics.
    """
    n_replicates      = params.get("n_replicates", 5)
    temperature       = params.get("temperature", 298.15)
    k_spring          = params.get("k_spring", 1000.0)
    equil_skip_ps     = params.get("equil_skip_ps", 1000.0)
    n_r_bins          = params.get("n_r_bins", 50)
    n_theta_bins      = params.get("n_theta_bins", 18)
    theta_range       = params.get("theta_range", (0.0, 90.0))
    cation_cutoff     = params.get("cation_cutoff", 0.5)
    cation_name       = params.get("cation_name", [])
    cation_range      = params.get("cation_range", (0, 4))
    hidden_sizes      = params.get("hidden_sizes", [128, 128, 64])
    n_layers          = len(hidden_sizes)
    seed              = params.get("seed", 42)
    salt              = params.get("salt", "")
    n_salt            = params.get("n_salt", None)
    fit_a             = params.get("fit_a", {})
    fit_b             = params.get("fit_b", {})
    lambda_marg       = params.get("lambda_marg", 1.0)
    val_frac          = params.get("val_frac", 0.15)
    tune_cv_epochs    = params.get("tune_cv_epochs", 150)
    tune_cv_patience  = params.get("tune_cv_patience", 30)
    zero_at           = params.get("zero_at", "bulk")
    pmf_max           = fit_a.get("pmf_max", params.get("pmf_max", 20.0))
    r_min             = fit_a.get("r_min", params.get("r_min", 0.20))
    lr_max_a          = fit_a.get("lr", 3e-4)
    lr_min_a          = fit_a.get("lr_min", 1e-6)
    epochs_a          = fit_a.get("epochs", 50000)
    l2_a              = fit_a.get("l2", 1e-5)
    batch_a           = fit_a.get("batch_size", 256)
    lr_max_b          = fit_b.get("lr", 3e-4)
    epochs_b          = fit_b.get("epochs", 50000)
    l2_b              = fit_b.get("l2", 1e-4)
    batch_b           = fit_b.get("batch_size", 512)
    n_r_b             = fit_b.get("n_r_bins", 80)
    n_t_b             = fit_b.get("n_theta_bins", 36)

    cat_str  = ", ".join(cation_name) if isinstance(cation_name, list) else str(cation_name)
    hs_str   = " \u2192 ".join(str(h) for h in hidden_sizes)
    salt_str = f" ({salt}, {n_salt} molecules)" if salt and n_salt is not None else ""
    kT       = 8.314472e-3 * temperature
    beta     = 1.0 / kT

    # ── P1: US histogram ────────────────────────────────────────────────────
    p1 = (
        f"The three-dimensional PMF W(r,\u2009\u03b8,\u2009n_cat) was computed from "
        f"{n_replicates} independent umbrella-sampling replicates{salt_str} at "
        f"T\u2009=\u2009{_fmt(temperature)}\u2009K using a harmonic bias "
        f"V_i(r)\u2009=\u2009\u00bd\u2009k(r\u2009\u2212\u2009r_i\u2070)\u00b2 with "
        f"k\u2009=\u2009{_fmt(k_spring)}\u2009kJ\u2009mol\u207b\u00b9\u2009nm\u207b\u00b2 "
        f"(Eq.\u20091). The first {_fmt(equil_skip_ps)}\u2009ps were discarded as "
        f"equilibration. A 3D histogram was built over "
        f"{n_r_bins}\u2009radial \u00d7 {n_theta_bins}\u2009angular bins "
        f"(\u03b8\u2009\u2208\u2009[{_fmt(theta_range[0])}\u00b0,\u2009"
        f"{_fmt(theta_range[1])}\u00b0]), with n_cat counting {cat_str} ions "
        f"within {_fmt(cation_cutoff)}\u2009nm of the CIP carboxylate "
        f"(n_cat\u2009\u2208\u2009[{cation_range[0]},\u2009{cation_range[1]}])."
    )

    # ── P2: WHAM ────────────────────────────────────────────────────────────
    p2 = (
        f"The unbiased probability density \u03c1(x) was recovered by solving the "
        f"WHAM self-consistency equations (Eq.\u20092\u20133) iteratively until "
        f"|\u0394f_i|\u2009<\u200910\u207b\u2076, where f_i are dimensionless free-energy "
        f"offsets for each window. "
        f"\u03b2\u2009=\u2009{beta:.4f}\u2009(kJ\u2009mol\u207b\u00b9)\u207b\u00b9 "
        f"at {_fmt(temperature)}\u2009K. "
        f"The PMF was obtained as W(x)\u2009=\u2009\u2212k\u1d2eT\u2009ln\u2009\u03c1(x) (Eq.\u20094), "
        f"referenced to zero at the {zero_at} region, clipped at "
        f"{_fmt(pmf_max)}\u2009kJ\u2009mol\u207b\u00b9, and restricted to r\u2009\u2265\u2009{_fmt(r_min)}\u2009nm."
    )

    # ── P3: NN architecture ─────────────────────────────────────────────────
    p3 = (
        f"Per-replicate WHAM surfaces were smoothed with a neural ensemble of "
        f"{n_replicates} feed-forward networks ({n_layers}\u2009hidden layers: "
        f"{hs_str}, tanh hidden activations, linear output, Xavier initialisation, seed\u2009{seed}). "
        f"The three inputs (r,\u2009\u03b8,\u2009n_cat) were z-score normalised before "
        f"training (Eq.\u20095) so that all coordinates contribute equally to the "
        f"gradient signal regardless of their physical scales."
    )

    # ── P4: Approach A ──────────────────────────────────────────────────────
    p4 = (
        f"Approach\u2009A minimised MSE over all visited WHAM grid cells C "
        f"with L\u2082 weight decay (\u03bb_L2\u2009=\u2009{_fmt(l2_a)}). "
        f"Before training, a per-r-bin target correction (\u03bb_marg\u2009=\u2009{_fmt(lambda_marg)}) "
        f"shifted each 3D training target by \u03b4(r_i)\u2009=\u2009\u03bb_marg\u2009[W\u00b9\u1d30(r_i)\u2009\u2212\u2009W\u00b9\u1d30_ref(r_i)], "
        f"where W\u00b9\u1d30_ref is the log-sum-exp r-marginal of the WHAM surface (Eq.\u20097). "
        f"This ensures the corrected targets satisfy W\u00b9\u1d30(r)\u2009=\u2009W\u00b9\u1d30_WHAM(r) exactly (\u03bb=1). "
        f"Training: Adam, {epochs_a:,}\u2009epochs, batch\u2009{batch_a}, "
        f"cosine annealing \u03b7_max\u2009=\u2009{_fmt(lr_max_a)}, \u03b7_min\u2009=\u2009{_fmt(lr_min_a)} (Eq.\u20098)."
    )

    # ── P5: Approach B ──────────────────────────────────────────────────────
    p5 = (
        f"Approach\u2009B first built a fine-grid PMF by filling a {n_r_b}\u2009r\u2009\u00d7\u2009{n_t_b}\u2009\u03b8 "
        f"histogram with per-frame WHAM weights w_f (Eq.\u20099), then trained the NN "
        f"on that weighted PMF with plain MSE (Eq.\u200910). "
        f"The fine grid implicitly up-weights contact-layer configurations that carry "
        f"high unbiased probability. "
        f"Training: Adam, {epochs_b:,}\u2009epochs, batch\u2009{batch_b}, "
        f"\u03bb_L2\u2009=\u2009{_fmt(l2_b)}, \u03b7_max\u2009=\u2009{_fmt(lr_max_b)}."
    )

    # ── P6: Tuning ──────────────────────────────────────────────────────────
    p6 = (
        f"For Approach\u2009A, network width, lr, and \u03bb_L2 were selected by "
        f"5-fold cross-validation ({tune_cv_epochs}\u2009epochs per fold) over a "
        f"predefined grid. "
        f"For Approach\u2009B, hyperparameters were selected by a single held-out "
        f"validation split with early stopping (patience\u2009=\u2009{tune_cv_patience}\u2009epochs), "
        f"since k-fold CV is not supported for the frame-reweighted workflow. "
        f"The best configuration per approach was used to train one network per "
        f"replicate, yielding {n_replicates} models per approach."
    )

    # ── P7: Ensemble statistics ─────────────────────────────────────────────
    p7 = (
        f"The ensemble mean \u27e8W\u27e9(x) and sample standard deviation \u03c3_W(x) "
        f"were computed across the {n_replicates} trained networks (Eq.\u200910\u201311), "
        f"providing spatially resolved inter-replicate uncertainty. "
        f"One-dimensional marginal profiles W(r), W(\u03b8), and W(n_cat) were obtained "
        f"by Boltzmann marginalisation of \u27e8W\u27e9 over the remaining coordinates. "
        f"Coupling free energies \u0394\u0394W(r,\u03b8)\u2009=\u2009\u27e8W\u27e9(r,\u03b8)\u2009"
        f"\u2212\u2009W(r)\u2009\u2212\u2009W(\u03b8)\u2009+\u2009W\u2080 (Eq.\u200912) "
        f"quantified synergistic contributions of distance and tilt to the adsorption free energy: "
        f"positive values indicate anticorrelation; negative values indicate cooperative stabilisation."
    )

    return [
        ("p", p1),
        ("eq", "(Eq.\u20091)\u2003V_i(r) = \u00bd\u2009k\u2009(r \u2212 r_i\u2070)\u00b2"),
        ("p", p2),
        ("eq", "(Eq.\u20092)\u2003\u03c1(x) = [\u03a3_i n_i(x)] / [\u03a3_i N_i exp(\u2212\u03b2 V_i(x) + f_i)]"),
        ("eq", "(Eq.\u20093)\u2003exp(\u2212f_i) = \u03a3_x \u03c1(x) exp(\u2212\u03b2 V_i(x))"),
        ("eq", "(Eq.\u20094)\u2003W(x) = \u2212k\u1d2eT ln \u03c1(x) + C"),
        ("p", p3),
        ("eq", "(Eq.\u20095)\u2003\u1e7d = (v \u2212 \u03bc_v) / \u03c3_v  \u2003for v \u2208 {r, \u03b8, n_cat}"),
        ("p", p4),
        ("eq", "(Eq.\u20096)\u2003L_A = (1/|C|)\u2009\u03a3_{x\u2208C} [W\u0302(x) \u2212 W_WHAM(x)]\u00b2 + \u03bb_L2\u2009\u2016\u03d5\u2016\u00b2"),
        ("eq", "(Eq.\u20097)\u2003W\u00b9\u1d30_ref(r_i) = \u2212k\u1d2eT ln \u03a3_{j,k} exp(\u2212W_WHAM(r_i,\u03b8_j,n_k)/k\u1d2eT)"),
        ("eq", "(Eq.\u20098)\u2003\u03b7(t) = \u03b7_min + \u00bd(\u03b7_max \u2212 \u03b7_min)[1 + cos(\u03c0t/T)]"),
        ("p", p5),
        ("eq", "(Eq.\u20099)\u2003w_f = exp[\u2212\u03b2 V_{i(f)}(r_f) \u2212 f_{i(f)}] / \u03a3_i N_i exp[\u2212\u03b2 V_i(r_f) + f_i]"),
        ("eq", "(Eq.\u200910)\u2003L_B = (1/|C_fine|) \u03a3_{x\u2208C_fine} [W\u0302(x) \u2212 W_fine(x)]\u00b2 + \u03bb_L2\u2009\u2016\u03d5\u2016\u00b2"),
        ("p", p6),
        ("p", p7),
        ("eq", "(Eq.\u200910)\u2003\u27e8W\u27e9(x) = (1/M) \u03a3_{m=1}^M W\u0302\u1d50(x)"),
        ("eq", "(Eq.\u200911)\u2003\u03c3_W(x) = \u221a[(1/(M\u22121)) \u03a3_m (W\u0302\u1d50(x) \u2212 \u27e8W\u27e9(x))\u00b2]"),
        ("eq", "(Eq.\u200912)\u2003\u0394\u0394W(r,\u03b8) = \u27e8W\u27e9(r,\u03b8) \u2212 W(r) \u2212 W(\u03b8) + W\u2080"),
    ]


# \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
# PMF 1-D MARGINALS \u2014 W(r), W(\u03b8), W(n_cat)
# \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def build_pmf_marginals_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for 1-D marginal PMF analysis.

    Covers: Boltzmann marginalisation of W(r,\u03b8,n_cat), comparison with an
    external 1-D WHAM reference PMF, symmetrisation, and unit conversion.
    """
    temperature         = params.get("temperature", 298.15)
    zero_at             = params.get("zero_at", "bulk")
    bulk_frac           = params.get("bulk_frac", 0.2)
    r_min               = params.get("r_min", 0.20)
    reference_source    = params.get("reference_pmf_source", "csv")
    ref_energy_units    = params.get("reference_energy_units", "kT")
    symmetrize_ref      = params.get("symmetrize_reference", True)
    pmf_max             = params.get("pmf_max", 20.0)
    salt                = params.get("salt", "")
    n_salt              = params.get("n_salt", None)
    n_replicates        = params.get("n_replicates", 5)

    salt_str = f" ({salt}, {n_salt} molecules)" if salt and n_salt is not None else ""
    kT_val   = 8.314472e-3 * temperature

    lines = [
        "## Methods: One-Dimensional PMF Marginals",
        "",
        # \u2500\u2500 Para 1: Boltzmann marginalisation \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        rf"One-dimensional marginal free-energy profiles were extracted from the "
        rf"ensemble-mean 3D PMF $\langle W(r, \theta, n_\mathrm{{cat}})\rangle$ "
        rf"by Boltzmann marginalisation. "
        rf"The marginal along the surface-normal coordinate $r$ was obtained as",
        "",
        "$$",
        r"W(r) = -k_\mathrm{B}\,T\,\ln\!\left["
        r"\sum_{j,k} \exp\!\left(-\frac{\langle W(r,\theta_j,n_k)\rangle}{k_\mathrm{B}T}\right)\right]",
        "$$",
        "",
        rf"and analogously for $W(\theta)$ and $W(n_\mathrm{{cat}})$ by summing over "
        rf"the remaining dimensions. "
        rf"Only bins visited by at least one trajectory frame were included "
        rf"(\texttt{{mask\_unvisited=True}}). "
        rf"All profiles were referenced to zero in the outermost "
        rf"{int(bulk_frac * 100)}\\% of the radial range (\texttt{{zero\_at='{zero_at}'}}), "
        rf"and values at $r < {_fmt(r_min)}$ nm were excluded. "
        rf"Profiles were computed independently for WHAM (mean $\pm$ inter-replicate "
        rf"standard deviation across {n_replicates} replicates), "
        rf"Approach-A neural network, and Approach-B neural network, "
        rf"allowing direct visual comparison of the three free-energy estimates.",
        "",
        # \u2500\u2500 Para 2: Reference PMF \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
    ]

    if reference_source == "csv":
        lines += [
            rf"An external one-dimensional reference PMF{salt_str} was loaded from "
            rf"a pre-computed WHAM output file. "
            rf"Energies were originally reported in units of $k_\mathrm{{B}}T$ and "
            rf"converted to kJ mol$^{{-1}}$ by multiplying by "
            rf"$k_\mathrm{{B}}T = {_fmt(kT_val)}$ kJ mol$^{{-1}}$ at $T = {_fmt(temperature)}$ K.",
            "",
        ]

    if symmetrize_ref:
        lines += [
            r"Because the simulation employs two equivalent clay surfaces at $\pm z$, "
            r"the reference PMF was symmetrised by averaging the profiles obtained from "
            r"the positive- and negative-$z$ branches:",
            "",
            "$$",
            r"W_\mathrm{sym}(r) = \tfrac{1}{2}\left[W(r) + W(-r)\right]",
            "$$",
            "",
            rf"after interpolating the negative branch onto the positive-$r$ grid. "
            rf"The symmetrised profile was subsequently clipped at "
            rf"$W_\mathrm{{max}} = {_fmt(pmf_max)}$ kJ mol$^{{-1}}$ "
            rf"and bulk-referenced to zero.",
            "",
        ]

    return "\n".join(lines)


def build_pmf_marginals_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build manuscript-friendly prose blocks for Word output."""
    temperature      = params.get("temperature", 298.15)
    zero_at          = params.get("zero_at", "bulk")
    bulk_frac        = params.get("bulk_frac", 0.2)
    r_min            = params.get("r_min", 0.20)
    reference_source = params.get("reference_pmf_source", "csv")
    symmetrize_ref   = params.get("symmetrize_reference", True)
    pmf_max          = params.get("pmf_max", 20.0)
    salt             = params.get("salt", "")
    n_salt           = params.get("n_salt", None)
    n_replicates     = params.get("n_replicates", 5)

    salt_str = f" ({salt}, {n_salt} molecules)" if salt and n_salt is not None else ""
    kT_val   = 8.314472e-3 * temperature

    p1 = (
        f"One-dimensional marginal free-energy profiles W(r), W(\u03b8), and W(n_cat) "
        f"were extracted from the ensemble-mean 3D PMF by Boltzmann marginalisation "
        f"(Eq.\u20091), summing over the two remaining dimensions at each grid point. "
        f"Only bins visited by at least one trajectory frame were included. "
        f"All profiles were bulk-referenced (outermost {int(bulk_frac * 100)}\u202f\u0025 of "
        f"the radial range) and restricted to r \u2265 {_fmt(r_min)} nm. "
        f"WHAM mean \u00b1 inter-replicate standard deviation ({n_replicates} replicates), "
        f"Approach-A NN, and Approach-B NN profiles were plotted together for direct comparison."
    )

    p2 = ""
    if reference_source == "csv":
        p2 = (
            f"An external 1-D reference PMF{salt_str} was loaded from a pre-computed WHAM output. "
            f"Energies were converted from k\u1d2eT to kJ mol\u207b\u00b9 "
            f"(k\u1d2eT\u2009=\u2009{_fmt(kT_val)} kJ mol\u207b\u00b9 at {_fmt(temperature)} K)."
        )
        if symmetrize_ref:
            p2 += (
                f" The profile was symmetrised by averaging the \u00b1z branches (Eq.\u20092) "
                f"and clipped at {_fmt(pmf_max)} kJ mol\u207b\u00b9 before bulk-referencing."
            )

    blocks = [
        ("p", p1),
        ("eq", "(Eq.\u20091)\u2003W(r) = \u2212k\u1d2eT \u00b7 ln[\u03a3_{j,k} exp(\u2212\u27e8W(r,\u03b8_j,n_k)\u27e9 / k\u1d2eT)]"),
    ]
    if p2:
        blocks.append(("p", p2))
    if symmetrize_ref and reference_source == "csv":
        blocks.append(("eq", "(Eq.\u20092)\u2003W_sym(r) = \u00bd\u2009[W(r) + W(\u2212r)]"))
    return blocks


# \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
# MINIMUM FREE ENERGY PATH (MFEP)
# \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500

def build_mfep_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for Minimum Free Energy Path (MFEP) analysis.

    The MFEP is the lowest-free-energy trajectory through W(r, \u03b8), connecting
    the bulk state to the adsorbed state.
    """
    temperature   = params.get("temperature", 298.15)
    n_cat_slice   = params.get("n_cat_slice", 0)
    zero_at       = params.get("zero_at", "bulk")
    r_min         = params.get("r_min", 0.20)
    method        = params.get("method", "steepest_descent")
    n_images      = params.get("n_images", 50)
    convergence   = params.get("convergence_threshold", 1e-4)
    pmf_max       = params.get("pmf_max", 20.0)
    smooth_sigma  = params.get("smooth_sigma", None)

    method_str = {
        "steepest_descent": "steepest-descent gradient following on the smoothed PMF surface",
        "neb": "nudged elastic band (NEB) method",
        "string": "string method with reparametrisation",
    }.get(method, method)

    lines = [
        "## Methods: Minimum Free Energy Path",
        "",
        # \u2500\u2500 Para 1: definition \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        rf"The minimum free energy path (MFEP) through the two-dimensional PMF "
        rf"$W(r, \theta)$ was identified to characterise the dominant adsorption "
        rf"mechanism of CIP at the clay surface. "
        rf"The 2D surface was obtained by marginalising the ensemble-mean 3D PMF "
        rf"at $n_\mathrm{{cat}} = {n_cat_slice}$ "
        rf"(with {zero_at}-referenced energies, $r \geq {_fmt(r_min)}$ nm, "
        rf"clipped at {_fmt(pmf_max)} kJ mol$^{{-1}}$). "
    ]

    if smooth_sigma is not None:
        lines += [
            rf"Prior to path tracing, the surface was smoothed with a Gaussian kernel "
            rf"of bandwidth $\sigma = {_fmt(smooth_sigma)}$ to remove grid-scale "
            rf"numerical noise without altering the principal landscape topology.",
            "",
        ]
    else:
        lines += [""]  # blank line separator

    lines += [
        # \u2500\u2500 Para 2: MFEP algorithm \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        rf"The MFEP was traced using {method_str} "
        rf"with {n_images} path images discretising the path between the bulk "
        rf"reference state ($r \to r_\mathrm{{max}}$) and the adsorbed energy minimum. "
        rf"Convergence was declared when the maximum displacement of any image "
        rf"between successive iterations fell below "
        rf"$\epsilon = {convergence}$ (in reduced grid units). "
        rf"The path was parameterised by arc length $s \in [0, 1]$, "
        rf"with $s = 0$ at the bulk end and $s = 1$ at the adsorption minimum, "
        rf"and the PMF profile along the path, $W(s)$, "
        rf"was extracted by bilinear interpolation of the underlying $W(r, \theta)$ grid.",
        "",
        # \u2500\u2500 Para 3: physical interpretation \u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500
        rf"The MFEP encodes the most probable adsorption pathway: the sequence of "
        rf"$(r, \theta)$ configurations that a molecule traverses as it moves from "
        rf"bulk solution to the clay surface at minimal free-energy cost. "
        rf"The barrier height $\Delta W^\ddagger = \max_s W(s) - W(s=0)$ "
        rf"was taken as the kinetic adsorption barrier, and the adsorption free energy "
        rf"$\Delta W_\mathrm{{ads}} = W(s=1) - W(s=0)$ as the thermodynamic driving force. "
        rf"Both quantities were compared across salt types and concentrations "
        rf"to assess the role of the ionic environment in mediating CIP–clay binding.",
        "",
    ]

    return "\n".join(lines)


def build_mfep_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build manuscript-friendly prose blocks for Word output."""
    temperature   = params.get("temperature", 298.15)
    n_cat_slice   = params.get("n_cat_slice", 0)
    zero_at       = params.get("zero_at", "bulk")
    r_min         = params.get("r_min", 0.20)
    method        = params.get("method", "steepest_descent")
    n_images      = params.get("n_images", 50)
    convergence   = params.get("convergence_threshold", 1e-4)
    pmf_max       = params.get("pmf_max", 20.0)
    smooth_sigma  = params.get("smooth_sigma", None)

    method_str = {
        "steepest_descent": "steepest-descent gradient following",
        "neb": "nudged elastic band (NEB)",
        "string": "string method with reparametrisation",
    }.get(method, method)

    p1 = (
        f"The minimum free energy path (MFEP) through the 2D PMF W(r,\u2009\u03b8) "
        f"was identified to characterise the dominant CIP adsorption mechanism. "
        f"The surface was obtained by fixing n_cat\u2009=\u2009{n_cat_slice} and "
        f"marginalising the ensemble-mean 3D PMF ({zero_at}-referenced, "
        f"r \u2265 {_fmt(r_min)} nm, clipped at {_fmt(pmf_max)} kJ mol\u207b\u00b9)."
    )
    if smooth_sigma is not None:
        p1 += (
            f" A Gaussian smoothing kernel (\u03c3\u2009=\u2009{_fmt(smooth_sigma)}) "
            f"was applied before path tracing to suppress grid-scale noise."
        )

    p2 = (
        f"The MFEP was traced via {method_str} using {n_images} path images "
        f"connecting the bulk reference (r \u2192 r_max) to the adsorption minimum. "
        f"Convergence was declared when the maximum image displacement fell below "
        f"\u03b5\u2009=\u2009{convergence} (reduced grid units). "
        f"The path was parameterised by arc length s \u2208 [0,\u20091], and the PMF "
        f"profile W(s) was extracted by bilinear interpolation of the W(r,\u03b8) grid."
    )

    p3 = (
        f"The adsorption barrier \u0394W\u2021\u2009=\u2009max_s W(s) \u2212 W(s=0) "
        f"and adsorption free energy \u0394W_ads\u2009=\u2009W(s=1) \u2212 W(s=0) "
        f"were extracted from W(s) and compared across salt types and concentrations "
        f"to assess the ionic environment\u2019s role in mediating CIP\u2013clay binding."
    )

    return [
        ("p", p1),
        ("p", p2),
        ("p", p3),
    ]


# ──────────────────────────────────────────────────────────────────────────────
# 1D WHAM — UMBRELLA SAMPLING FREE-ENERGY PROFILE W(r)
# ──────────────────────────────────────────────────────────────────────────────

def build_wham_1d_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for 1D WHAM via ClayPMF."""
    temperature   = params.get("temperature",   298.15)
    n_windows     = params.get("n_windows",     30)
    k             = params.get("k",             1000.0)
    n_bins        = params.get("n_bins",        200)
    tolerance     = params.get("tolerance",     1e-6)
    max_iter      = params.get("max_iter",      50000)
    equil_skip_ps = params.get("equil_skip_ps", 2000.0)
    spacing_nm    = params.get("spacing_nm",    None)
    r_range       = params.get("r_range",       None)
    bulk_fraction = params.get("bulk_fraction", 0.2)
    ion_name      = params.get("ion_name",      "CIP")

    beta = 1.0 / (8.314462618e-3 * temperature)

    spacing_str = (
        f" separated by {_fmt(spacing_nm)}\u2009nm" if spacing_nm else ""
    )
    r_range_str = (
        f" over $r \\in [{_fmt(r_range[0])},\\ {_fmt(r_range[1])}]$\u2009nm"
        if r_range else ""
    )

    lines = [
        "## Methods: One-Dimensional PMF via Umbrella Sampling and WHAM",
        "",
        rf"The one-dimensional potential of mean force (PMF) $W(r)$ as a function of "
        rf"the separation $r$ between the {ion_name} molecule and the clay surface was "
        rf"computed by umbrella sampling (Torrie \& Valleau, 1977) combined with the "
        rf"Weighted Histogram Analysis Method (WHAM; Kumar et al.\, 1992).",
        "",
        rf"**Umbrella windows.** A total of $K = {n_windows}$ independent umbrella windows "
        rf"were simulated{spacing_str}{r_range_str}. In each window $i$ a harmonic "
        rf"restraint",
        "",
        r"$$",
        rf"V_i(r) = \tfrac{{1}}{{2}}\,k\,(r - r_{{0,i}})^2",
        r"$$",
        "",
        rf"with spring constant $k = {_fmt(k)}$\u2009kJ\u2009mol\u207b\u00b9\u2009nm\u207b\u00b2 "
        rf"was applied to the {ion_name} pull coordinate. "
        rf"Because each GROMACS \texttt{{pullx}} file contains two independent "
        rf"{ion_name} molecules, every window yielded two independent time series, "
        rf"giving $R = 2K = {2 * n_windows}$ pseudo-windows in total. "
        rf"The first {_fmt(equil_skip_ps)}\u2009ps of each trajectory were discarded "
        rf"as equilibration.",
        "",
        r"**WHAM self-consistency.** The unbiased probability density was obtained "
        r"by solving the WHAM equations iteratively (Kumar et al.\, 1992):",
        "",
        r"$$",
        r"P(r) = \frac{\displaystyle\sum_{i=1}^{R} H_i(r)}",
        r"           {\displaystyle\sum_{i=1}^{R} N_i \exp\!\bigl(f_i - \beta\,V_i(r)\bigr)}",
        r"$$",
        "",
        r"where $H_i(r)$ is the histogram of window $i$ in bin $r$, $N_i$ is the "
        r"total number of samples in window $i$, $f_i$ are the dimensionless WHAM "
        rf"free energies, and $\beta = 1/(k_\mathrm{{B}}T) = {beta:.4f}$\u2009(kJ\u2009mol\u207b\u00b9)\u207b\u00b9 "
        rf"at $T = {_fmt(temperature)}$\u2009K. "
        rf"The histogram grid contained {n_bins} equally spaced bins. "
        rf"The $f_i$ were updated self-consistently via",
        "",
        r"$$",
        r"\exp(-f_i) = \sum_{r} P(r)\,\exp\!\bigl(-\beta\,V_i(r)\bigr)\,\Delta r",
        r"$$",
        "",
        rf"until $\max_i |f_i^{{(n+1)}} - f_i^{{(n)}}| < {tolerance}$ (kJ\u2009mol\u207b\u00b9), "
        rf"or a maximum of {max_iter:,} iterations was reached. "
        r"The $f_i$ were mean-centred after each iteration to prevent drift.",
        "",
        r"**PMF and bulk reference.** The PMF was computed as $W(r) = -k_\mathrm{B}T\,\ln P(r)$, "
        rf"then shifted so that the mean of $W$ over the lowest {int(bulk_fraction * 100)}\% "
        r"of the $r$-axis (the pore centre, bulk-like region) equals zero.",
        "",
    ]
    return "\n".join(lines)


def build_wham_1d_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build manuscript-friendly prose blocks for Word output."""
    temperature   = params.get("temperature",   298.15)
    n_windows     = params.get("n_windows",     30)
    k             = params.get("k",             1000.0)
    n_bins        = params.get("n_bins",        200)
    tolerance     = params.get("tolerance",     1e-6)
    max_iter      = params.get("max_iter",      50000)
    equil_skip_ps = params.get("equil_skip_ps", 2000.0)
    spacing_nm    = params.get("spacing_nm",    None)
    r_range       = params.get("r_range",       None)
    bulk_fraction = params.get("bulk_fraction", 0.2)
    ion_name      = params.get("ion_name",      "CIP")

    beta = 1.0 / (8.314462618e-3 * temperature)

    spacing_str = f", separated by {_fmt(spacing_nm)}\u2009nm," if spacing_nm else ""
    r_range_str = (
        f" over r \u2208 [{_fmt(r_range[0])}, {_fmt(r_range[1])}]\u2009nm"
        if r_range else ""
    )

    p1 = (
        f"The one-dimensional potential of mean force (PMF) W(r) describing the "
        f"distance-dependent free energy of {ion_name} adsorption on the clay surface "
        f"was computed by umbrella sampling combined with the Weighted Histogram "
        f"Analysis Method (WHAM; Kumar et al., 1992). A total of K\u2009=\u2009{n_windows} "
        f"independent umbrella windows were simulated{spacing_str}{r_range_str}, each "
        f"restrained by a harmonic bias V\u1d62(r)\u2009=\u2009\u00bdk(r\u2212r\u2080\u1d62)\u00b2 "
        f"with spring constant k\u2009=\u2009{_fmt(k)}\u2009kJ\u2009mol\u207b\u00b9\u2009nm\u207b\u00b2. "
        f"Because each GROMACS pullx file records two independent {ion_name} molecules, "
        f"every window contributed two independent trajectories, giving "
        f"R\u2009=\u20092K\u2009=\u2009{2 * n_windows} pseudo-windows in total. "
        f"The first {_fmt(equil_skip_ps)}\u2009ps of each window were discarded as equilibration."
    )

    p2 = (
        f"The WHAM self-consistency equations (Eq.\u20091\u20132) were solved iteratively "
        f"on a {n_bins}-bin histogram grid until the maximum change in any dimensionless "
        f"free energy f\u1d62 fell below \u03b5\u2009=\u2009{tolerance} (max. "
        f"{max_iter:,} iterations). "
        f"The inverse thermal energy was \u03b2\u2009=\u2009{beta:.4f}\u2009(kJ\u2009mol\u207b\u00b9)\u207b\u00b9 "
        f"at T\u2009=\u2009{_fmt(temperature)}\u2009K. "
        f"The PMF W(r)\u2009=\u2009\u2212k\u1d2eT\u2009ln\u2009P(r) was shifted so that "
        f"the mean over the lowest {int(bulk_fraction * 100)}\u2009% of the r-axis "
        f"(the bulk-like pore centre) equals zero."
    )

    eq1 = (
        "(Eq.\u20091)\u2003P(r) = \u03a3\u1d62 H\u1d62(r) / "
        "\u03a3\u1d62 N\u1d62 exp(f\u1d62 \u2212 \u03b2 V\u1d62(r))"
    )
    eq2 = (
        "(Eq.\u20092)\u2003exp(\u2212f\u1d62) = \u03a3_r P(r) exp(\u2212\u03b2 V\u1d62(r)) \u0394r"
    )

    return [
        ("p", p1),
        ("eq", eq1),
        ("omml", _OMML_WHAM_P),
        ("eq", eq2),
        ("omml", _OMML_WHAM_SELF),
        ("p", p2),
    ]


# ──────────────────────────────────────────────────────────────────────────────
# 2D WHAM — JOINT DISTANCE–TILT PMF W(r, θ)
# ──────────────────────────────────────────────────────────────────────────────

def build_wham_2d_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for 2D WHAM via ClayPMF2D."""
    temperature    = params.get("temperature",    298.15)
    n_windows      = params.get("n_windows",      30)
    k              = params.get("k",              1000.0)
    n_r_bins       = params.get("n_r_bins",       50)
    n_theta_bins   = params.get("n_theta_bins",   36)
    theta_range    = params.get("theta_range",    (0.0, 90.0))
    ring_selection = params.get("ring_selection", "quinolone ring atoms")
    n_ring_atoms   = params.get("n_ring_atoms",   10)
    equil_skip_ps  = params.get("equil_skip_ps",  2000.0)
    stride         = params.get("stride",         1)
    tolerance      = params.get("tolerance",      1e-6)
    max_iter       = params.get("max_iter",       50000)
    bulk_fraction  = params.get("bulk_fraction",  0.2)
    ion_name       = params.get("ion_name",       "CIP")

    theta_min, theta_max = theta_range
    theta_step = (theta_max - theta_min) / n_theta_bins

    lines = [
        "## Methods: Two-Dimensional PMF \u2014 Distance\u2013Tilt Free-Energy Surface W(r,\u202f\u03b8)",
        "",
        rf"The umbrella sampling free-energy calculation was extended to the joint "
        rf"coordinate $(r, \theta)$, yielding the two-dimensional PMF "
        rf"$W(r,\theta)$ (ClayPMF2D; two-step 2D WHAM). "
        rf"Here $r$ is the separation between the {ion_name} centre-of-mass and the clay "
        rf"surface, and $\theta \in [{_fmt(theta_min)}^\circ,\, {_fmt(theta_max)}^\circ]$ "
        rf"is the tilt angle of the {ion_name} aromatic ring with respect to the clay "
        rf"surface normal.",
        "",
        rf"**Tilt-angle computation.** For every trajectory frame, the tilt angle "
        rf"$\theta$ was computed from the Cartesian positions of the {n_ring_atoms} "
        rf"{ring_selection} atoms via singular-value decomposition (SVD). "
        rf"The atomic positions were centred on their centroid; the last right "
        rf"singular vector of the centred coordinate matrix gives the direction of "
        rf"minimum variance, which equals the plane normal $\hat{{n}}$ of the "
        rf"best-fitting aromatic plane. The tilt angle was then obtained as",
        "",
        r"$$",
        r"\theta = \arccos\!\left(\frac{|\hat{n} \cdot \hat{z}|}{|\hat{n}|}\right)",
        r"$$",
        "",
        rf"so that $\theta = 0^\circ$ corresponds to the ring lying flat "
        rf"(normal parallel to $z$) and $\theta = 90^\circ$ to an edge-on orientation. "
        rf"Whole-molecule PBC unwrapping (\texttt{{mol.unwrap()}}) was applied "
        rf"frame-by-frame using the \textit{{MDAnalysis}} bond graph (TPR topology), "
        rf"and inter-frame discontinuities were suppressed by the NoJump trajectory "
        "transformation (MDAnalysis \u2265 2.1). "
        f"Trajectories were read at every {stride}\u02e2\u1d57 frame after discarding "
        f"the first {_fmt(equil_skip_ps)}\u2009ps of equilibration. "
        "\u03b8 arrays were cached on disk to avoid re-reading XTC files.",
        "",
        rf"**Two-step 2D WHAM.** Because the harmonic bias $V_i(r) = \tfrac{{1}}{{2}}k(r-r_{{0,i}})^2$ "
        rf"($k = {_fmt(k)}$\u2009kJ\u2009mol\u207b\u00b9\u2009nm\u207b\u00b2) acts only "
        rf"on $r$ and not on $\theta$, the WHAM free energies $\{{f_i\}}$ can be "
        rf"obtained from the one-dimensional marginal histograms $H_{{1\mathrm{{D}},i}}(r)$ "
        rf"alone. The algorithm proceeds in two steps:",
        "",
        rf"**How the 2D surface is filled by thermal sampling.** "
        rf"The continuous joint PMF $W(r,\theta)$ arises entirely from thermal sampling "
        rf"and requires no interpolation or fitting. Because the harmonic bias acts "
        rf"exclusively on $r$, the {ion_name} molecule is free to rotate to any tilt "
        rf"angle in every window. Each window $i$, pinned near $r_{{0,i}}$, therefore "
        rf"thermally explores the full $\theta \in [0^\circ, 90^\circ]$ range and fills "
        rf"a narrow horizontal stripe in the $(r,\theta)$ grid: narrow in $r$ (the "
        rf"harmonic spring confines sampling to a few tenths of a nanometre around "
        rf"$r_{{0,i}}$) but spanning all tilt angles. The $K = {n_windows}$ windows "
        rf"are spaced to tile and overlap along the $r$ axis, so their combined "
        rf"stripes cover the entire ${{n_r_bins}}\u202f\times\u202f{n_theta_bins}$ "
        rf"grid without gaps. WHAM (Steps\u20091\u20132 below) debiases each stripe "
        rf"and stitches all of them into a single, globally consistent "
        rf"$P(r,\theta)$. The optional Gaussian smoothing ($\sigma = 0.8$ grid units) "
        rf"applied before display is a purely cosmetic post-processing step that "
        rf"has no effect on the derived free energies. No neural network is "
        rf"involved in constructing this surface.",
        "",
        rf"*Step 1 — solve for $f_i$ using 1D marginals.* "
        rf"The 1D unbiased probability $P(r)$ and free energies $\{{f_i\}}$ are "
        rf"computed by the standard WHAM iteration on the marginal counts "
        rf"$H_{{1\mathrm{{D}},i}}(r) = \sum_{{\theta}} H_{{2\mathrm{{D}},i}}(r,\theta)$, "
        rf"exactly as described in the 1D WHAM section above "
        rf"(tolerance $= {tolerance}$, max.\u2009iter.\u2009$= {max_iter:,}$).",
        "",
        rf"*Step 2 — construct $P(r,\theta)$ using the converged $f_i$.* "
        rf"The unbiased joint probability density is obtained analytically from the "
        rf"total 2D histogram $H_{{2\mathrm{{D}}}}(r,\theta) = \sum_i H_{{2\mathrm{{D}},i}}(r,\theta)$ "
        rf"and the denominator $D(r) = \sum_i N_i \exp(f_i - \beta V_i(r))$ which "
        rf"depends only on $r$ (because $V_i$ depends only on $r$):",
        "",
        r"$$",
        r"P(r,\theta) = \frac{H_{\mathrm{2D}}(r,\theta)}{D(r)}, \qquad",
        r"D(r) = \sum_{i=1}^{R} N_i\,\exp\!\bigl(f_i - \beta\,V_i(r)\bigr)",
        r"$$",
        "",
        rf"The joint probability was normalised so that "
        rf"$\sum_{{r,\theta}} P(r,\theta)\,\Delta r\,\Delta\theta = 1$ "
        rf"over the grid of {n_r_bins} $r$-bins $\times$ {n_theta_bins} "
        rf"$\theta$-bins ($\Delta\theta = {theta_step:.1f}^\circ$ per bin). "
        rf"The 2D PMF was then computed as $W(r,\theta) = -k_\mathrm{{B}}T\ln P(r,\theta)$, "
        rf"with the zero reference set to the global minimum. A subsequent bulk "
        rf"reference correction shifted the entire surface so that the mean of "
        rf"$W$ over the lowest {int(bulk_fraction * 100)}\% of the $r$-axis equals zero.",
        "",
        r"**Marginal PMFs.** One-dimensional marginals were recovered by Boltzmann "
        r"integration: $P(r) = \sum_\theta P(r,\theta)\,\Delta\theta$ and "
        r"$P(\theta) = \sum_r P(r,\theta)\,\Delta r$, from which "
        r"$W(r) = -k_\mathrm{B}T\ln P(r)$ and $W(\theta) = -k_\mathrm{B}T\ln P(\theta)$.",
        "",
    ]
    return "\n".join(lines)


def build_wham_2d_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build manuscript-friendly prose blocks for Word output."""
    temperature    = params.get("temperature",    298.15)
    n_windows      = params.get("n_windows",      30)
    k              = params.get("k",              1000.0)
    n_r_bins       = params.get("n_r_bins",       50)
    n_theta_bins   = params.get("n_theta_bins",   36)
    theta_range    = params.get("theta_range",    (0.0, 90.0))
    ring_selection = params.get("ring_selection", "quinolone ring atoms")
    n_ring_atoms   = params.get("n_ring_atoms",   10)
    equil_skip_ps  = params.get("equil_skip_ps",  2000.0)
    stride         = params.get("stride",         1)
    tolerance      = params.get("tolerance",      1e-6)
    max_iter       = params.get("max_iter",       50000)
    bulk_fraction  = params.get("bulk_fraction",  0.2)
    ion_name       = params.get("ion_name",       "CIP")

    theta_min, theta_max = theta_range
    theta_step = (theta_max - theta_min) / n_theta_bins

    p1 = (
        f"The umbrella sampling framework was extended to the joint coordinate "
        f"(r, \u03b8), yielding the two-dimensional PMF W(r,\u2009\u03b8) via a "
        f"two-step 2D WHAM algorithm (ClayPMF2D). Here r is the "
        f"{ion_name}\u2013clay separation and \u03b8 \u2208 [{_fmt(theta_min)}\u00b0,"
        f"\u2009{_fmt(theta_max)}\u00b0] is the tilt angle of the {ion_name} aromatic "
        f"ring relative to the clay surface normal. For each trajectory frame, "
        f"\u03b8 was computed from the positions of the {n_ring_atoms} {ring_selection} atoms "
        f"by singular-value decomposition (SVD): the atomic positions were centred "
        f"on their centroid and the last right singular vector of the coordinate matrix "
        f"was taken as the ring-plane normal \u0144. The tilt angle was then "
        f"\u03b8\u2009=\u2009arccos(|\u0144\u00b7\u1e91|/|\u0144|), so \u03b8\u2009=\u20090\u00b0 "
        f"denotes a flat-lying ring and \u03b8\u2009=\u200990\u00b0 an edge-on orientation. "
        f"Whole-molecule PBC unwrapping (MDAnalysis TPR topology) and the NoJump "
        f"inter-frame transformation were applied to ensure geometrical continuity. "
        f"Trajectories were sampled at every {stride}\u02e2\u1d57 frame after "
        f"discarding {_fmt(equil_skip_ps)}\u2009ps of equilibration; \u03b8 arrays "
        f"were cached on disk."
    )

    eq_tilt = (
        "\u03b8 = arccos( |n\u0302\u00b7z\u0302| / |n\u0302| )"
    )

    p_surface = (
        f"The joint free-energy surface W(r,\u2009\u03b8) is densely filled by "
        f"thermal sampling and requires no interpolation. Because the harmonic bias "
        f"acts only on r, the {ion_name} molecule freely explores all tilt angles "
        f"in every window. Each window i, pinned near r\u2080\u1d62, fills a "
        f"complete horizontal stripe in the (r,\u2009\u03b8) grid (narrow in r, "
        f"spanning all \u03b8), and the K\u2009=\u2009{n_windows} windows tile the "
        f"r axis with overlapping stripes that together cover the entire "
        f"{n_r_bins}\u2009\u00d7\u2009{n_theta_bins} grid. "
        f"WHAM (Steps 1\u20132) debiases each stripe and stitches all of them into "
        f"a single, globally consistent P(r,\u2009\u03b8). The optional Gaussian "
        f"smoothing (\u03c3\u2009=\u20090.8 grid units) applied at the display stage "
        f"is cosmetic only and has no effect on the derived free energies. "
        f"No neural network is involved."
    )

    p2 = (
        f"Because the harmonic bias V\u1d62(r)\u2009=\u2009\u00bdk(r\u2212r\u2080\u1d62)\u00b2 "
        f"(k\u2009=\u2009{_fmt(k)}\u2009kJ\u2009mol\u207b\u00b9\u2009nm\u207b\u00b2) "
        f"acts only on r, the WHAM free energies {{f\u1d62}} were first determined "
        f"from the marginal 1D histograms H\u2081\u1d30(r) by the standard WHAM "
        f"iteration (tolerance {tolerance}, max.\u2009{max_iter:,}\u2009iter.; Eq.\u20091\u20132 above). "
        f"The 2D unbiased probability was then constructed analytically as "
        f"P(r,\u03b8)\u2009=\u2009H\u2082\u1d30(r,\u03b8)\u2009/\u2009D(r), where "
        f"D(r)\u2009=\u2009\u03a3\u1d62 N\u1d62 exp(f\u1d62\u2212\u03b2V\u1d62(r)) "
        f"(Eq.\u20093). The surface was computed on a {n_r_bins}\u2009r-bins "
        f"\u00d7 {n_theta_bins}\u2009\u03b8-bins grid "
        f"(\u0394\u03b8\u2009=\u2009{theta_step:.1f}\u00b0) and shifted so that "
        f"the mean W over the lowest {int(bulk_fraction * 100)}\u2009% of the r-axis "
        f"(bulk reference) equals zero. One-dimensional marginals W(r) and W(\u03b8) "
        f"were recovered by Boltzmann integration over the complementary coordinate."
    )

    eq3 = (
        "(Eq.\u20093)\u2003P(r,\u03b8) = H\u2082\u1d30(r,\u03b8) / D(r),\u2003"
        "D(r) = \u03a3\u1d62 N\u1d62 exp(f\u1d62 \u2212 \u03b2 V\u1d62(r))"
    )

    return [
        ("p", p1),
        ("eq", eq_tilt),
        ("omml", _OMML_TILT),
        ("p", p_surface),
        ("p", p2),
        ("eq", eq3),
        ("omml", _OMML_2D_PROB),
        ("omml", _OMML_2D_DENOM),
    ]


# ──────────────────────────────────────────────────────────────────────────────
# MBAR 2D — CROSS-VALIDATION OF W(r, θ) VIA MBAR REWEIGHTING
# ──────────────────────────────────────────────────────────────────────────────

def build_mbar_2d_methods_text(params: Dict[str, Any]) -> str:
    """Build Markdown/LaTeX methods text for MBAR 1D + 2D via ClayMBAR."""
    temperature    = params.get("temperature",    298.15)
    n_windows      = params.get("n_windows",      30)
    n_bins_mbar    = params.get("n_bins_mbar",    200)
    n_r_bins       = params.get("n_r_bins",       50)
    n_theta_bins   = params.get("n_theta_bins",   36)
    theta_range    = params.get("theta_range",    (0.0, 90.0))
    bulk_fraction  = params.get("bulk_fraction",  0.2)
    smooth         = params.get("smooth",         True)
    smooth_sigma   = params.get("smooth_sigma",   0.8)
    solver         = params.get("solver_protocol", "robust")
    ion_name       = params.get("ion_name",       "CIP")
    chunk_size     = params.get("chunk_size",      50000)

    theta_min, theta_max = theta_range

    lines = [
        "## Methods: MBAR Cross-Validation of the 2D Free-Energy Surface",
        "",
        rf"To cross-validate the 2D WHAM result, the Multistate Bennett Acceptance "
        rf"Ratio (MBAR; Shirts \& Chodera, 2008) was applied to the same umbrella "
        rf"sampling dataset using the \textit{{pymbar}} library (v\,4+) via the "
        rf"\texttt{{ClayMBAR}} class.",
        "",
        rf"**1D MBAR.** The full reduced-energy matrix $u_{{kn}}$ was assembled from "
        rf"the $R = 2K = {2 * n_windows}$ pseudo-windows, where "
        rf"$u_{{kn}} = \beta V_k(r_n) = \beta\tfrac{{1}}{{2}}k(r_n - r_{{0,k}})^2$ "
        rf"is the reduced bias of state $k$ evaluated at sample $r_n$. MBAR was "
        rf"solved via \texttt{{pymbar.FES}} (solver protocol: \textit{{{solver}}}) to "
        rf"obtain the optimal dimensionless free energies $f_k$ and the 1D PMF "
        rf"$W^\mathrm{{MBAR}}(r)$ on a {n_bins_mbar}-bin histogram grid.",
        "",
        rf"**2D MBAR reweighting.** The converged $f_k$ were reused without "
        rf"re-optimisation to project the $N_\mathrm{{total}}$ samples onto a "
        rf"two-dimensional $(r,\theta)$ grid ({n_r_bins} $r$-bins $\times$ "
        rf"{n_theta_bins} $\theta$-bins, $\theta \in "
        rf"[{_fmt(theta_min)}^\circ,\, {_fmt(theta_max)}^\circ]$). "
        rf"For each sample $n$ the unnormalised MBAR weight is",
        "",
        r"$$",
        r"w_n = \exp\!\left[-\log\!\sum_{k=1}^{R} N_k\,\exp\!\bigl(f_k - u_{kn}\bigr)\right]",
        r"$$",
        "",
        rf"The weighted 2D histogram $\hat{{P}}(r,\theta) \propto \sum_n w_n\,\delta_{{r_n,r}}\,\delta_{{\theta_n,\theta}}$ "
        rf"was accumulated in chunks of {chunk_size:,} samples (log-space shift for "
        rf"numerical stability) to keep peak memory at $O(K \times \mathrm{{chunk}})$. "
        rf"Bins never directly visited by any sample were masked as NaN (identified "
        rf"from the unweighted count histogram) to distinguish genuine zero-probability "
        rf"regions from MBAR extrapolation artefacts.",
        "",
        rf"The 2D MBAR PMF was then obtained as $W^\mathrm{{MBAR}}(r,\theta) = "
        rf"-k_\mathrm{{B}}T\ln\hat{{P}}(r,\theta)$ and zero-referenced to the bulk "
        rf"(lowest {int(bulk_fraction * 100)}\% of the $r$-axis, corresponding to the "
        rf"pore centre).",
        "",
        rf"**Smoothing and visualisation.** The {ion_name} tilt angles $\theta$ used "
        rf"in both 2D WHAM and 2D MBAR were extracted from the GROMACS XTC trajectories "
        rf"by \texttt{{ClayPMF2D.load\_theta\_data()}} as described above. "
        rf"As with the 2D WHAM surface, the 2D MBAR surface is densely filled by "
        rf"thermal sampling without interpolation: the harmonic bias acts only on $r$, "
        rf"so every window explores the full $\theta$ range, and the {n_windows} "
        rf"windows together tile the entire $(r,\theta)$ grid "
        rf"(see \S\,Two-Dimensional PMF for details). "
        rf"For display, both the WHAM and MBAR surfaces were optionally smoothed with "
        rf"a NaN-aware isotropic Gaussian kernel ($\sigma = {_fmt(smooth_sigma)}$ grid "
        rf"units, \texttt{{scipy.ndimage.gaussian\_filter}}).",
        "",
        r"\noindent\textit{Note: this smoothing is a post-hoc visualisation step only. "
        r"It is entirely independent of the neural-network PMF reconstruction "
        r"(\S\,Neural Ensemble PMF), which applies to the three-dimensional surface "
        r"W(r,\,\theta,\,n_\mathrm{cat}) and is not used here.}",
        "",
        rf"**Side-by-side comparison.** The figure \texttt{{plot\_mbar\_2d(compare\_wham=True)}} "
        rf"renders two filled-contour panels on a shared colour scale: the left panel "
        rf"shows $W^\mathrm{{WHAM}}(r,\theta)$ and the right panel $W^\mathrm{{MBAR}}(r,\theta)$, "
        rf"both in kJ\u2009mol\u207b\u00b9. Agreement between the two methods provides "
        rf"a consistency check that the PMF landscape is robust to the choice of "
        rf"free-energy estimator.",
        "",
    ]
    return "\n".join(lines)


def build_mbar_2d_methods_manuscript_blocks(params: Dict[str, Any]):
    """Build manuscript-friendly prose blocks for Word output."""
    temperature    = params.get("temperature",    298.15)
    n_windows      = params.get("n_windows",      30)
    n_bins_mbar    = params.get("n_bins_mbar",    200)
    n_r_bins       = params.get("n_r_bins",       50)
    n_theta_bins   = params.get("n_theta_bins",   36)
    theta_range    = params.get("theta_range",    (0.0, 90.0))
    bulk_fraction  = params.get("bulk_fraction",  0.2)
    smooth_sigma   = params.get("smooth_sigma",   0.8)
    solver         = params.get("solver_protocol", "robust")
    ion_name       = params.get("ion_name",       "CIP")
    chunk_size     = params.get("chunk_size",     50000)

    theta_min, theta_max = theta_range
    R = 2 * n_windows

    p1 = (
        f"To cross-validate the 2D WHAM surface, the same umbrella sampling dataset "
        f"was re-analysed with the Multistate Bennett Acceptance Ratio "
        f"(MBAR; Shirts & Chodera, 2008) implemented in the pymbar library (v4+) "
        f"through the ClayMBAR class. The full reduced-energy matrix u\u2096\u2099 "
        f"was assembled from R\u2009=\u2009{R} pseudo-windows and solved via "
        f"pymbar.FES (solver: {solver}) to obtain the optimal dimensionless free "
        f"energies f\u2096 and the 1D MBAR PMF W\u1d39\u1d2e\u1d2e\u1d35\u1d3f(r) "
        f"on a {n_bins_mbar}-bin grid."
    )

    p2 = (
        f"The converged f\u2096 were reused without re-optimisation to construct "
        f"the 2D MBAR surface W\u1d39\u1d2e\u1d2e\u1d35\u1d3f(r,\u2009\u03b8) by "
        f"post-hoc reweighting (Eq.\u20094). Each sample n received an unnormalised "
        f"MBAR weight w\u2099\u2009=\u2009exp[\u2212log\u2009\u03a3\u2096 N\u2096 "
        f"exp(f\u2096\u2212u\u2096\u2099)], and the weights were accumulated into a "
        f"{n_r_bins}\u2009r-bins \u00d7 {n_theta_bins}\u2009\u03b8-bins "
        f"(\u03b8 \u2208 [{_fmt(theta_min)}\u00b0, {_fmt(theta_max)}\u00b0]) histogram "
        f"in chunks of {chunk_size:,} samples for memory efficiency. "
        f"Bins with zero unweighted counts were masked as NaN to distinguish "
        f"unsampled regions from MBAR extrapolation. The PMF was zero-referenced "
        f"to the lowest {int(bulk_fraction * 100)}\u2009% of the r-axis (pore centre, "
        f"bulk-like)."
    )

    p3 = (
        f"For visualisation, both surfaces were smoothed with a NaN-aware isotropic "
        f"Gaussian kernel (\u03c3\u2009=\u2009{_fmt(smooth_sigma)}\u2009grid units; "
        f"scipy.ndimage.gaussian_filter). This smoothing is strictly a post-hoc "
        f"display step and is entirely independent of the neural-network PMF "
        f"reconstruction, which applies only to the three-dimensional surface "
        f"W(r,\u2009\u03b8,\u2009n_cat) and was not used in computing W(r,\u2009\u03b8). "
        f"As with the 2D WHAM surface, the MBAR 2D surface is densely filled by "
        f"thermal sampling without interpolation: the harmonic bias acts only on r, "
        f"so every window thermally explores the full \u03b8 range, and the "
        f"K\u2009=\u2009{n_windows} windows together tile the entire (r,\u03b8) grid "
        f"(see Two-Dimensional PMF section for the detailed explanation). "
        f"The figure plot_mbar_2d(compare_wham=True) renders W\u1d42\u1d34\u1d2e\u1d39(r,\u03b8) "
        f"and W\u1d39\u1d2e\u1d2e\u1d35\u1d3f(r,\u03b8) side-by-side on a shared colour "
        f"scale, providing a direct consistency check between the two free-energy estimators."
    )

    eq4 = (
        "(Eq.\u20094)\u2003w\u2099 = exp[\u2212log \u03a3\u2096 N\u2096 exp(f\u2096 \u2212 u\u2096\u2099)],\u2003"
        "W\u1d39\u1d2e\u1d2e\u1d35\u1d3f(r,\u03b8) = \u2212k\u1d2eT ln P\u0302(r,\u03b8)"
    )

    return [
        ("p", p1),
        ("p", p2),
        ("eq", eq4),
        ("omml", _OMML_MBAR_WEIGHT),
        ("omml", _OMML_MBAR_PMF2D),
        ("p", p3),
    ]


def write_rdf_vs_z_methods(
    results_obj=None,
    params: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    show_in_notebook: bool = True,
    save_docx: bool = True,
):
    """Convenience wrapper: write RDF vs z methods for notebook use.

    Parameters
    ----------
    results_obj : ignored
    params : dict
        Keys drawn from ``calculate_rdf_vs_z`` and ``plot_rdf_vs_z``.
        Key fields: ion_pairs, r_max, dr, z_bin_width, step, density_mode,
        ion_pair_radii (dict {pair: [r1, r2, r3]}).
    output_dir : Path-like, optional
    show_in_notebook : bool
    save_docx : bool

    Returns
    -------
    (text, saved_path)
    """
    del results_obj
    if params is None:
        params = {}

    md = build_rdf_vs_z_methods_text(params)

    if show_in_notebook:
        blocks = build_rdf_vs_z_methods_manuscript_blocks(params)
        _show_methods_as_white_page(
            title="Methods: Radial Distribution Functions vs. z-Position",
            blocks=blocks,
        )

    saved_path = None
    if save_docx:
        out_dir = Path(output_dir) if output_dir else Path.cwd()
        out_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = out_dir / f"rdf_vs_z_methods_{ts}.docx"

        doc = Document()

        for heading_style_name in ("Heading 1", "Heading 2"):
            if heading_style_name in doc.styles:
                doc.styles[heading_style_name].font.name = "Times New Roman"
                doc.styles[heading_style_name].font.color.rgb = RGBColor(0, 0, 0)

        heading = doc.add_heading(
            "Methods: Radial Distribution Functions vs. z-Position", level=1
        )
        heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for run in heading.runs:
            run.font.name = "Times New Roman"
            run.font.color.rgb = RGBColor(0, 0, 0)

        for kind, text in build_rdf_vs_z_methods_manuscript_blocks(params):
            line = _sanitize_xml_text(text)
            if not line:
                continue
            p = doc.add_paragraph(line)
            if kind == "eq":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_after = Pt(8)
            for run in p.runs:
                run.font.name = "Times New Roman"
                run.font.size = Pt(11)

        doc.styles["Normal"].font.name = "Times New Roman"
        doc.styles["Normal"].font.size = Pt(12)

        doc.save(str(saved_path))
        print(f"Word file saved -> {saved_path}")

    return md, saved_path


def write_all_methods(
    params: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    show_in_notebook: bool = True,
    save_docx: bool = True,
    doc_title: str = "Methods: Solvation-Shell Analysis",
):
    """Write a combined methods summary for all analyses performed in the notebook.

    Each active sub-dict is rendered as its own titled section inside one
    HTML white-page (notebook) and one combined Word document.

    Parameters
    ----------
    params : dict with optional sub-dicts:
        - ``"water_spatial"``   → passed to water spatial projection builders
        - ``"water_dipole_z"``  → passed to water dipole z-profile builders
        - ``"water_dipole_xy"`` → passed to water dipole XY map builders
        - ``"ion_spatial_xy"``  → passed to ion spatial XY distribution builders
        - ``"electrostatic"``   → passed to electrostatic potential builders
        - ``"coordination"``    → passed to coordination-shells builders
        - ``"rdf_vs_z"``        → passed to RDF vs z builders
    output_dir : Path-like, optional.  Defaults to cwd.
    show_in_notebook : bool
    save_docx : bool
    doc_title : str
        Title printed at the top of the combined document / HTML page.

    Returns
    -------
    (combined_markdown : str, saved_path : Path | None)
    """
    if params is None:
        params = {}

    SECTIONS = [
        (
            "water_spatial",
            "Water Spatial Distribution \u2014 Planar XY Maps",
            build_water_spatial_methods_manuscript_blocks,
            build_water_spatial_methods_text,
        ),
        (
            "water_dipole_z",
            "Water Dipole Orientation \u2014 z-Profile",
            build_water_dipole_z_methods_manuscript_blocks,
            build_water_dipole_z_methods_text,
        ),
        (
            "water_dipole_xy",
            "Water Dipole Orientation \u2014 Planar XY Maps",
            build_water_dipole_xy_methods_manuscript_blocks,
            build_water_dipole_xy_methods_text,
        ),
        (
            "ion_spatial_xy",
            "Ion Spatial Distribution \u2014 Planar XY Maps",
            build_ion_spatial_xy_methods_manuscript_blocks,
            build_ion_spatial_xy_methods_text,
        ),
        (
            "electrostatic",
            "Electrostatic Potential Spatial Distribution",
            build_electrostatic_potential_methods_manuscript_blocks,
            build_electrostatic_potential_methods_text,
        ),
        (
            "coordination",
            "Ion Hydration Shells \u2014 Spatial Analysis and 3D Surfaces",
            build_coordination_shells_methods_manuscript_blocks,
            build_coordination_shells_methods_text,
        ),
        (
            "rdf_vs_z",
            "Radial Distribution Functions vs. z-Position",
            build_rdf_vs_z_methods_manuscript_blocks,
            build_rdf_vs_z_methods_text,
        ),
        (
            "pmf_vs_z",
            "Potential of Mean Force Along the Channel Normal",
            build_pmf_vs_z_methods_manuscript_blocks,
            build_pmf_vs_z_methods_text,
        ),
        (
            "pmf_vs_z_from_ion_density",
            "Potential of Mean Force from Ion Density \u2014 Planar XY Slabs",
            build_pmf_vs_z_from_ion_density_methods_manuscript_blocks,
            build_pmf_vs_z_from_ion_density_methods_text,
        ),
        (
            "pmf_height_surfaces",
            "PMF Height Surfaces \u2014 3D Isosurface Reconstruction",
            build_pmf_height_surfaces_methods_manuscript_blocks,
            build_pmf_height_surfaces_methods_text,
        ),
        (
            "neural_ensemble",
            "Neural Ensemble PMF \u2014 Three-Dimensional Free-Energy Surface",
            build_neural_ensemble_methods_manuscript_blocks,
            build_neural_ensemble_methods_text,
        ),
        (
            "pmf_marginals",
            "One-Dimensional PMF Marginals \u2014 W(r), W(\u03b8), W(n_cat)",
            build_pmf_marginals_methods_manuscript_blocks,
            build_pmf_marginals_methods_text,
        ),
        (
            "mfep",
            "Minimum Free Energy Path",
            build_mfep_methods_manuscript_blocks,
            build_mfep_methods_text,
        ),
        (
            "wham_1d",
            "One-Dimensional PMF via Umbrella Sampling and WHAM",
            build_wham_1d_methods_manuscript_blocks,
            build_wham_1d_methods_text,
        ),
        (
            "wham_2d",
            "Two-Dimensional PMF \u2014 Distance\u2013Tilt Free-Energy Surface W(r,\u202f\u03b8)",
            build_wham_2d_methods_manuscript_blocks,
            build_wham_2d_methods_text,
        ),
        (
            "mbar_2d",
            "MBAR Cross-Validation of the 2D Free-Energy Surface",
            build_mbar_2d_methods_manuscript_blocks,
            build_mbar_2d_methods_text,
        ),
    ]

    combined_blocks: list = []
    md_parts: list = []

    for key, section_title, blocks_fn, text_fn in SECTIONS:
        sec_params = params.get(key)
        if not sec_params:
            continue
        combined_blocks.append(("h2", section_title))
        combined_blocks.extend(blocks_fn(sec_params))
        md_parts.append(text_fn(sec_params))

    combined_md = "\n\n---\n\n".join(md_parts)

    if show_in_notebook and combined_blocks:
        _show_methods_as_white_page(title=doc_title, blocks=combined_blocks)

    saved_path = None
    if save_docx and md_parts:
        out_dir = Path(output_dir) if output_dir else Path.cwd()
        out_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_path = out_dir / f"all_methods_{ts}.docx"

        # Use pandoc to convert Markdown+LaTeX → Word with proper equation editor.
        # The combined_md already contains ## headers and $$...$$ math blocks.
        full_md = f"# {doc_title}\n\n" + combined_md

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8"
        ) as _tmp:
            _tmp.write(full_md)
            _tmp_path = _tmp.name

        _pandoc_candidates = [
            "/opt/anaconda3/bin/pandoc",
            "pandoc",
        ]
        _pandoc_bin = None
        for _candidate in _pandoc_candidates:
            try:
                subprocess.run(
                    [_candidate, "--version"],
                    capture_output=True, check=True,
                )
                _pandoc_bin = _candidate
                break
            except (FileNotFoundError, subprocess.CalledProcessError):
                pass

        try:
            if _pandoc_bin is None:
                raise RuntimeError(
                    "pandoc not found. Install with: "
                    "conda install -c conda-forge pandoc"
                )
            _result = subprocess.run(
                [
                    _pandoc_bin,
                    _tmp_path,
                    "--from=markdown+tex_math_dollars",
                    "--to=docx",
                    f"--output={saved_path}",
                ],
                capture_output=True, text=True,
            )
            if _result.returncode != 0:
                raise RuntimeError(_result.stderr.strip())
            print(f"Combined methods Word file saved -> {saved_path}")
        finally:
            Path(_tmp_path).unlink(missing_ok=True)

    return combined_md, saved_path


__all__ = [
    "MethodsWriter",
    "build_water_spatial_methods_text",
    "build_water_dipole_z_methods_text",
    "build_water_dipole_z_methods_manuscript_blocks",
    "build_water_dipole_xy_methods_text",
    "build_water_dipole_xy_methods_manuscript_blocks",
    "build_ion_spatial_xy_methods_text",
    "build_ion_spatial_xy_methods_manuscript_blocks",
    "build_electrostatic_potential_methods_text",
    "build_electrostatic_potential_methods_manuscript_blocks",
    "build_coordination_shells_methods_text",
    "build_coordination_shells_methods_manuscript_blocks",
    "build_rdf_vs_z_methods_text",
    "build_rdf_vs_z_methods_manuscript_blocks",
    "build_pmf_vs_z_methods_text",
    "build_pmf_vs_z_methods_manuscript_blocks",
    "build_pmf_vs_z_from_ion_density_methods_text",
    "build_pmf_vs_z_from_ion_density_methods_manuscript_blocks",
    "build_pmf_height_surfaces_methods_text",
    "build_pmf_height_surfaces_methods_manuscript_blocks",
    "build_neural_ensemble_methods_text",
    "build_neural_ensemble_methods_manuscript_blocks",
    "build_pmf_marginals_methods_text",
    "build_pmf_marginals_methods_manuscript_blocks",
    "build_mfep_methods_text",
    "build_mfep_methods_manuscript_blocks",
    "build_wham_1d_methods_text",
    "build_wham_1d_methods_manuscript_blocks",
    "build_wham_2d_methods_text",
    "build_wham_2d_methods_manuscript_blocks",
    "build_mbar_2d_methods_text",
    "build_mbar_2d_methods_manuscript_blocks",
    "get_default_methods_writer",
    "write_water_spatial_methods",
    "write_water_dipole_methods",
    "write_ion_spatial_xy_methods",
    "write_electrostatic_potential_methods",
    "write_coordination_shells_methods",
    "write_rdf_vs_z_methods",
    "write_all_methods",
    "write_drug_adsorption_results",
]


# ============================================================================
# write_drug_adsorption_results
# ============================================================================

def write_drug_adsorption_results(
    csv_neutral:  str = None,
    csv_negative: str = None,
    csv_positive: str = None,
    output_dir:   str = None,
    show_in_notebook: bool = True,
    save_docx:    bool = True,
    docx_filename: str = None,
    clay_type:    str = 'montmorillonite (MMT)',
    table_ref:    str = 'Table 1',
    figure_ref:   str = 'Figure 1',
) -> tuple:
    """
    Write a manuscript-style Results and Discussion section for drug adsorption
    on clay from the three thermo_drugs_*.csv files.

    Reads whichever CSVs are provided (any combination of neutral/negative/positive).
    Produces one Word document with:
      - Overview section (clay context, methods used for ranking)
      - One section per charge group (ranked results, within-group variation)
      - Cross-group comparison section

    Column name differences between CSVs are handled internally.

    Parameters
    ----------
    csv_neutral / csv_negative / csv_positive : str or None
        Paths to the CSV files.  Pass None to skip that group.
    output_dir : str or None
        Output directory.  Defaults to directory of the first CSV provided.
    show_in_notebook : bool
    save_docx : bool
    docx_filename : str or None
        Auto-generated with timestamp if None.
    clay_type : str
        Full clay mineral name used in prose.
    table_ref / figure_ref : str
        Reference tags used in the text.

    Returns
    -------
    text : str
    docx_path : str or None
    """
    import pandas as pd
    import numpy as np
    from datetime import datetime
    from pathlib import Path

    # ── helpers ───────────────────────────────────────────────────────
    def _safe(val, fmt='.2f', fallback='N/A'):
        try:
            v = float(val)
            return f'{v:{fmt}}' if np.isfinite(v) else fallback
        except Exception:
            return fallback

    def _sd(row, col):
        sd_col = f'{col}_sd'
        try:
            v = float(row[sd_col])
            return v if np.isfinite(v) and v > 0 else None
        except Exception:
            return None

    def _fmt_mean_sd(row, col, fmt='.2f'):
        try:
            val = float(row[col])
            if not np.isfinite(val):
                return 'N/A'
            sd = _sd(row, col)
            if sd:
                return f'{val:{fmt}} \u00b1 {sd:.2f}'
            return f'{val:{fmt}}'
        except Exception:
            return 'N/A'

    def _load(path, charge):
        """Load CSV and normalise column names to a common schema."""
        df = pd.read_csv(path)
        # dG_ads
        if 'dG_ads_mean' in df.columns:
            df['_dG_ads'] = df['dG_ads_mean']
            df['_dG_ads_sd'] = df.get('dG_ads_sd', pd.Series(np.nan, index=df.index))
        elif 'dG_ads_kJmol' in df.columns:
            df['_dG_ads'] = df['dG_ads_kJmol']
            df['_dG_ads_sd'] = np.nan
        else:
            df['_dG_ads'] = np.nan
            df['_dG_ads_sd'] = np.nan
        # d_min
        if 'd_min_mean' in df.columns:
            df['_d_min'] = df['d_min_mean']
            df['_d_min_sd'] = df.get('d_min_sd', pd.Series(np.nan, index=df.index))
        elif 'd_min_A' in df.columns:
            df['_d_min'] = df['d_min_A']
            df['_d_min_sd'] = np.nan
        else:
            df['_d_min'] = np.nan
            df['_d_min_sd'] = np.nan
        # dG_KA
        df['_dG_KA'] = df.get('dG_KA_kJmol', pd.Series(np.nan, index=df.index))
        df['_dG_KA_sd'] = df.get('dG_KA_kJmol_sd', pd.Series(np.nan, index=df.index))
        # Kd_henry
        df['_Kd_henry'] = df.get('Kd_henry_cm3g', pd.Series(np.nan, index=df.index))
        df['_Kd_henry_sd'] = df.get('Kd_henry_cm3g_sd', pd.Series(np.nan, index=df.index))
        # Kd_uM
        df['_Kd_uM'] = df.get('Kd_uM', pd.Series(np.nan, index=df.index))
        df['_Kd_uM_sd'] = df.get('Kd_uM_sd', pd.Series(np.nan, index=df.index))
        df['_charge'] = charge
        return df

    # ── load data ─────────────────────────────────────────────────────
    groups = {}
    first_path = None
    for path, charge in [(csv_neutral, 'neutral'),
                          (csv_negative, 'negative'),
                          (csv_positive, 'positive')]:
        if path is not None:
            groups[charge] = _load(path, charge)
            if first_path is None:
                first_path = Path(path)

    if not groups:
        raise ValueError("At least one CSV path must be provided.")

    if output_dir is None:
        output_dir = first_path.parent
    output_dir = Path(output_dir)

    # ── charge context ────────────────────────────────────────────────
    _charge_info = {
        'positive': {
            'desc': 'cationic (positively charged)',
            'mechanism': (
                'electrostatic attraction between the positively charged drug '
                'and the permanently negatively charged clay surface. '
                'The surface charge of MMT arises from isomorphous substitution of '
                'Al\u00b3\u207a by Mg\u00b2\u207a in the octahedral layer, generating a '
                'net layer charge of approximately \u22120.33 e per formula unit. '
                'This direct Coulombic attraction drives strong and consistent adsorption '
                'across cationic compounds.'
            ),
            'expected': 'strongest',
        },
        'neutral': {
            'desc': 'electrically neutral',
            'mechanism': (
                'non-electrostatic interactions, principally van der Waals dispersion '
                'forces, hydrophobic effects, and hydrogen bonding with surface silanol '
                'and hydroxyl groups. In the absence of net charge, the adsorption '
                'strength is governed by molecular size, hydrophobicity (log P), '
                'and the complementarity of the molecular geometry with the clay surface topology.'
            ),
            'expected': 'intermediate',
        },
        'negative': {
            'desc': 'anionic (negatively charged)',
            'mechanism': (
                'non-electrostatic interactions despite the electrostatic repulsion '
                'between the negatively charged drug and the negatively charged clay surface. '
                'Any adsorption observed is therefore driven purely by van der Waals '
                'and hydrophobic interactions, and is expected to be weaker than for '
                'neutral or cationic compounds.'
            ),
            'expected': 'weakest',
        },
    }

    # ── build blocks ──────────────────────────────────────────────────
    all_dg = pd.concat([
        df[['Compound', '_dG_KA', '_charge']].assign(charge=charge)
        for charge, df in groups.items()
    ], ignore_index=True)
    overall_best = all_dg.loc[all_dg['_dG_KA'].idxmin()] if all_dg['_dG_KA'].notna().any() else None
    n_total = sum(len(df) for df in groups.values())

    blocks = [
        ('h1', 'Results and Discussion: Drug Adsorption onto Clay'),

        ('h2', 'Overview'),
        ('p',
         f'The adsorption thermodynamics of {n_total} pharmaceutical compounds onto '
         f'{clay_type} clay were characterised from one-dimensional potentials of mean '
         f'force (PMF) computed by umbrella sampling molecular dynamics simulations. '
         f'Compounds were classified by their charge state at physiological pH into '
         f'cationic, neutral, and anionic groups, comprising '
         f'{len(groups.get("positive", pd.DataFrame()))} cationic, '
         f'{len(groups.get("neutral", pd.DataFrame()))} neutral, and '
         f'{len(groups.get("negative", pd.DataFrame()))} anionic compounds. '
         f'Three independent thermodynamic quantities were extracted from each PMF profile '
         f'(see {table_ref} and {figure_ref}): the raw PMF minimum \u0394G_ads '
         f'(well depth), the standard free energy \u0394G\u00b0_KA from the W\u00a0<\u00a00 '
         f'basin integral referenced to a 1\u00a0nm\u00b2 site area at 1\u00a0M standard '
         f'concentration (Method\u00a03, analogous to dGfromPMF), and the Henry-law surface '
         f'partition coefficient K_d (Method\u00a02, S_m\u00a0=\u00a0750\u00a0m\u00b2\u00a0g\u207b\u00b9). '
         f'Adsorption strength was ranked by \u0394G\u00b0_KA; more negative values indicate '
         f'thermodynamically stronger adsorption at the standard state.'),
    ]

    # ── per-group sections ────────────────────────────────────────────
    order = ['positive', 'neutral', 'negative']
    for charge in order:
        if charge not in groups:
            continue
        df = groups[charge].copy()
        info = _charge_info[charge]
        df_sorted = df.sort_values('_dG_KA')
        n = len(df_sorted)

        # strongest and weakest adsorbers
        valid = df_sorted.dropna(subset=['_dG_KA'])
        if len(valid) == 0:
            continue
        strongest = valid.iloc[0]
        weakest   = valid.iloc[-1]

        s_name = strongest['Compound'].replace('_', ' ').title()
        w_name = weakest['Compound'].replace('_', ' ').title()
        s_dg   = _fmt_mean_sd(strongest, '_dG_KA')
        w_dg   = _fmt_mean_sd(weakest,   '_dG_KA')
        s_kd   = _fmt_mean_sd(strongest, '_Kd_henry')
        w_kd   = _fmt_mean_sd(weakest,   '_Kd_henry')
        s_dmin = _fmt_mean_sd(strongest, '_d_min')
        w_dmin = _fmt_mean_sd(weakest,   '_d_min')

        # geometry classification
        def _geom(row):
            try:
                d = float(row['_d_min'])
                if d < 4.0:   return 'inner-sphere (direct contact)'
                if d < 8.0:   return 'outer-sphere'
                return 'diffuse-layer'
            except Exception:
                return 'unknown'

        s_geom = _geom(strongest)
        w_geom = _geom(weakest)

        # within-group spread
        dg_vals = valid['_dG_KA'].values
        dg_range = float(np.nanmax(dg_vals) - np.nanmin(dg_vals))

        # positive-dG compounds
        pos_dg = valid[valid['_dG_KA'] > 0]
        neg_dg = valid[valid['_dG_KA'] <= 0]

        section_title = {
            'positive': 'Cationic Drug Compounds',
            'neutral':  'Neutral Drug Compounds',
            'negative': 'Anionic Drug Compounds',
        }[charge]

        blocks.append(('h2', section_title))
        blocks.append(('p',
            f'The {n} {info["desc"]} compounds exhibited adsorption '
            f'driven by {info["mechanism"]} '
            f'The standard free energy \u0394G\u00b0_KA ranged from '
            f'{_safe(np.nanmin(dg_vals), "+.2f")} to '
            f'{_safe(np.nanmax(dg_vals), "+.2f")}\u00a0kJ\u00a0mol\u207b\u00b9, '
            f'spanning {dg_range:.1f}\u00a0kJ\u00a0mol\u207b\u00b9 across the group '
            f'({len(neg_dg)} compounds showed net-favourable adsorption with \u0394G\u00b0_KA\u00a0<\u00a00, '
            f'{len(pos_dg)} showed net-unfavourable values despite having a negative PMF well). '
            f'The strongest adsorber was {s_name} '
            f'(\u0394G\u00b0_KA\u00a0=\u00a0{s_dg}\u00a0kJ\u00a0mol\u207b\u00b9, '
            f'K_d\u00a0=\u00a0{s_kd}\u00a0cm\u00b3\u00a0g\u207b\u00b9, '
            f'd_min\u00a0=\u00a0{s_dmin}\u00a0\u00c5, {s_geom} configuration), '
            f'while the weakest was {w_name} '
            f'(\u0394G\u00b0_KA\u00a0=\u00a0{w_dg}\u00a0kJ\u00a0mol\u207b\u00b9, '
            f'K_d\u00a0=\u00a0{w_kd}\u00a0cm\u00b3\u00a0g\u207b\u00b9, '
            f'd_min\u00a0=\u00a0{w_dmin}\u00a0\u00c5, {w_geom} configuration).'))

        # within-group variation explanation
        if charge == 'positive':
            blocks.append(('p',
                f'The within-group variation of {dg_range:.1f}\u00a0kJ\u00a0mol\u207b\u00b9 '
                f'among cationic compounds reflects differences in molecular size, '
                f'charge localisation, and conformational flexibility. Larger, more '
                f'planar molecules can maximise van der Waals contact with the clay basal '
                f'plane in addition to the electrostatic contribution, leading to deeper '
                f'and wider adsorption wells. The FWHM of the PMF well provides a direct '
                f'measure of this additional contribution: compounds with larger FWHM '
                f'values exhibit broader wells that contribute more to the partition '
                f'integral and yield lower (more negative) \u0394G\u00b0_KA.'))
        elif charge == 'neutral':
            blocks.append(('p',
                f'The substantial within-group spread of {dg_range:.1f}\u00a0kJ\u00a0mol\u207b\u00b9 '
                f'among neutral compounds underscores the dominant role of molecular '
                f'hydrophobicity and size. Compounds with high octanol-water partition '
                f'coefficients (log\u00a0P) or large aromatic surface areas tend to show '
                f'stronger adsorption because their partial desolvation cost is lower and '
                f'their van der Waals interaction with the ditrigonal cavities of the '
                f'siloxane surface is larger. Compounds showing positive \u0394G\u00b0_KA '
                f'despite a negative PMF well have wells that are too narrow to overcome '
                f'the entropic cost of confinement to the 1\u00a0nm\u00b2 standard site '
                f'at 1\u00a0M concentration; they do transiently visit the surface but '
                f'do not accumulate thermodynamically.'))
        elif charge == 'negative':
            blocks.append(('p',
                f'The observation that {len(neg_dg)} anionic compounds still exhibit '
                f'net-favourable adsorption (\u0394G\u00b0_KA\u00a0<\u00a00) despite '
                f'electrostatic repulsion from the clay surface demonstrates that '
                f'van der Waals and hydrophobic forces can overcome the electrostatic '
                f'penalty for sufficiently hydrophobic molecules. The adsorption distances '
                f'd_min are systematically larger than for cationic compounds, consistent '
                f'with outer-sphere or diffuse-layer configurations where the molecule '
                f'is screened from the surface charge by one or more water layers.'))

        # ranked list (top 5)
        blocks.append(('p',
            f'Ranked by \u0394G\u00b0_KA (most favourable first), the top compounds were: '
            + ', '.join(
                f'{row["Compound"].replace("_"," ").title()} '
                f'({_safe(row["_dG_KA"], "+.1f")}\u00a0kJ\u00a0mol\u207b\u00b9)'
                for _, row in df_sorted.head(min(5, len(df_sorted))).iterrows()
                if pd.notna(row['_dG_KA'])
            ) + '.'))

    # ── cross-group comparison ────────────────────────────────────────
    if len(groups) > 1:
        blocks.append(('h2', 'Cross-Group Comparison'))

        means = {}
        for charge, df in groups.items():
            vals = df['_dG_KA'].dropna().values
            if len(vals):
                means[charge] = float(np.mean(vals))

        trend_text = (
            f'As expected for {clay_type}, the mean \u0394G\u00b0_KA followed the trend '
        )
        sorted_charges = sorted(means, key=lambda c: means[c])
        trend_parts = [
            f'{c} ({means[c]:+.2f}\u00a0kJ\u00a0mol\u207b\u00b9)'
            for c in sorted_charges
        ]
        trend_text += ' < '.join(trend_parts) + '.'

        blocks.append(('p',
            trend_text + ' '
            f'The stronger adsorption of cationic compounds is consistent with the '
            f'permanent negative layer charge of {clay_type}, which provides a direct '
            f'electrostatic driving force absent for neutral and anionic species. '
            f'The partial adsorption of anionic compounds suggests that, for the '
            f'compounds studied, hydrophobic and van der Waals interactions are '
            f'sufficient to partially compensate the electrostatic repulsion, '
            f'particularly for large polycyclic or amphiphilic molecules. '
            f'This hierarchy has practical implications for the retention of '
            f'pharmaceutical pollutants in clay-containing soils: cationic drugs '
            f'are most effectively immobilised by MMT, while anionic drugs show '
            f'higher mobility and are at greater risk of leaching into groundwater.'))

        blocks.append(('p',
            f'The Henry-law partition coefficient K_d provides a quantity directly '
            f'comparable to experimental batch-adsorption measurements. The simulation-derived '
            f'K_d values reported here were obtained at zero ionic strength (no co-ions), '
            f'representing an upper bound; in realistic soil pore water, electrostatic '
            f'screening by background electrolytes would reduce K_d for cationic species '
            f'while having a smaller effect on neutral and anionic compounds. '
            f'The PMF minimum distance d_min offers additional mechanistic insight: '
            f'compounds with d_min\u00a0<\u00a04\u00a0\u00c5 form inner-sphere surface '
            f'complexes in direct contact with the clay surface, while those with '
            f'd_min\u00a0=\u00a04\u20138\u00a0\u00c5 adopt outer-sphere configurations '
            f'mediated by interfacial water layers, consistent with the known surface '
            f'hydration structure of {clay_type}.'))

    # ── plain text ────────────────────────────────────────────────────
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

    # ── notebook display ──────────────────────────────────────────────
    if show_in_notebook:
        try:
            from IPython.display import display as _display, HTML
            css = """
<style>
.drug-results-page {
    max-width:880px; margin:16px 0; padding:32px 40px;
    background:#fff; border:1px solid #d0d0d0; border-radius:4px;
    font-family:"Times New Roman",Times,serif;
    font-size:11pt; line-height:1.7; color:#111;
}
.drug-results-page h1 {font-size:13pt;font-weight:bold;text-align:center;margin-bottom:18px;}
.drug-results-page h2 {font-size:11pt;font-weight:bold;margin-top:16px;margin-bottom:4px;}
.drug-results-page p  {text-align:justify;margin:6px 0;}
</style>
"""
            html_parts = [css, '<div class="drug-results-page">']
            for kind, content in blocks:
                if kind == 'h1':
                    html_parts.append(f'<h1>{content}</h1>')
                elif kind == 'h2':
                    html_parts.append(f'<h2>{content}</h2>')
                else:
                    html_parts.append(f'<p>{content}</p>')
            html_parts.append('</div>')
            _display(HTML(''.join(html_parts)))
        except ImportError:
            print(full_text)

    # ── Word document ─────────────────────────────────────────────────
    docx_path = None
    if save_docx:
        try:
            from docx import Document
            from docx.enum.text import WD_ALIGN_PARAGRAPH
            from docx.shared import Pt, RGBColor

            def _san(s):
                return ''.join(c for c in s if c in '\t\n\r' or ord(c) >= 32)

            if docx_filename is None:
                ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                docx_filename = f'drug_adsorption_results_{ts}.docx'

            doc = Document()
            for sty in ('Heading 1', 'Heading 2'):
                if sty in doc.styles:
                    doc.styles[sty].font.name  = 'Times New Roman'
                    doc.styles[sty].font.color.rgb = RGBColor(0, 0, 0)
            doc.styles['Normal'].font.name = 'Times New Roman'
            doc.styles['Normal'].font.size = Pt(11)

            for kind, content in blocks:
                content = _san(content)
                if kind == 'h1':
                    h = doc.add_heading(content, level=1)
                    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for run in h.runs:
                        run.font.name = 'Times New Roman'
                        run.font.color.rgb = RGBColor(0, 0, 0)
                elif kind == 'h2':
                    h = doc.add_heading(content, level=2)
                    for run in h.runs:
                        run.font.name = 'Times New Roman'
                        run.font.color.rgb = RGBColor(0, 0, 0)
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
            print(f'\u2713 Results Word saved: {out_path}')

        except ImportError:
            print('[write_drug_adsorption_results] python-docx not installed.')

    return full_text, docx_path
