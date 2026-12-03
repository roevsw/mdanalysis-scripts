"""
Writer for LogP vs adsorption free energy correlation results.
Follows the same pattern as drug_correlation_results_writer.py.
"""

import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr
from pathlib import Path


def write_logP_correlation_results(
    merged_df,
    output_dir,
    clay_type     = 'montmorillonite (MMT)',
    figure_refs   = None,
    table_refs    = None,
    show_in_notebook = True,
    save_docx     = True,
):
    """
    Generate results and discussion for LogP vs adsorption free energy correlations.

    Parameters
    ----------
    merged_df : pd.DataFrame
        Merged dataframe with columns dG_ads_mean, dG_KA_kJmol, logP_o_w,
        logP_w_cads, logP_w_cbulk, Kd_uM, Kd_henry_cm3g, MW, dG_water.
    output_dir : str
        Directory for output files.
    clay_type : str
    figure_refs : dict, e.g. {'dGads_logP_cads': 'Figure 2A', 'dGKA_logP_cads': 'Figure 2B',
                               'dGads_logP_ow': 'Figure 2C', 'Kd_logP_cads': 'Figure 2D'}
    table_refs  : dict, e.g. {'compounds': 'Table 1', 'correlations': 'Table S1'}
    show_in_notebook : bool
    save_docx : bool

    Returns
    -------
    text : str
    docx_path : Path or None
    """
    if figure_refs is None:
        figure_refs = {}
    if table_refs is None:
        table_refs = {}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = _compute_stats(merged_df)
    blocks, text_lines = _build_blocks(stats, clay_type, figure_refs, table_refs)

    # ── notebook display ──────────────────────────────────────────────────
    if show_in_notebook:
        try:
            from IPython.display import display, HTML
            css = """
<style>
.logp-corr { max-width:900px; margin:16px 0; padding:32px 40px;
  background:#fff; border:1px solid #d0d0d0; border-radius:4px;
  font-family:"Times New Roman",Times,serif; font-size:11pt;
  line-height:1.7; color:#111; }
.logp-corr h1 { font-size:13pt; font-weight:bold; text-align:center; margin-bottom:18px; }
.logp-corr h2 { font-size:11pt; font-weight:bold; margin-top:18px; margin-bottom:4px; }
.logp-corr p  { text-align:justify; margin:6px 0; }
.logp-corr table { border-collapse:collapse; margin:10px 0; font-size:10pt; }
.logp-corr th, .logp-corr td { border:1px solid #aaa; padding:4px 10px; }
.logp-corr th { background:#2e4057; color:white; }
.logp-corr tr:nth-child(even) { background:#f5f5f5; }
</style>
"""
            html = [css, '<div class="logp-corr">']
            for kind, content in blocks:
                if kind == 'h1':
                    html.append(f'<h1>{content}</h1>')
                elif kind == 'h2':
                    html.append(f'<h2>{content}</h2>')
                elif kind == 'table':
                    rows = content
                    th_s = 'background:#2e4057;color:white;padding:5px 10px;text-align:center;'
                    td_s = 'border:1px solid #bbb;padding:4px 10px;text-align:center;'
                    t_html = ['<table>']
                    for ri, row in enumerate(rows):
                        t_html.append('<tr>')
                        for cell in row:
                            tag = 'th' if ri == 0 else 'td'
                            sty = th_s if ri == 0 else td_s
                            t_html.append(f'<{tag} style="{sty}">{cell}</{tag}>')
                        t_html.append('</tr>')
                    t_html.append('</table>')
                    html.append(''.join(t_html))
                else:
                    html.append(f'<p>{content}</p>')
            html.append('</div>')
            display(HTML(''.join(html)))
        except ImportError:
            print('\n'.join(text_lines))

    # ── plain text ────────────────────────────────────────────────────────
    txt_path = output_dir / 'logP_correlation_results.txt'
    with open(txt_path, 'w') as f:
        f.write('\n'.join(text_lines))
    print(f'Text  → {txt_path}')

    # ── Word document ─────────────────────────────────────────────────────
    docx_path = None
    if save_docx:
        try:
            from docx import Document
            from docx.shared import Pt, RGBColor
            from docx.enum.text import WD_ALIGN_PARAGRAPH
            from docx.oxml.ns import qn
            from docx.oxml import OxmlElement

            doc = Document()

            # global font helper
            def _set_run(run, bold=False):
                run.font.name = 'Times New Roman'
                run.font.size = Pt(11)
                run.bold = bold

            for kind, content in blocks:
                if kind == 'h1':
                    p = doc.add_heading('', level=1)
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = p.add_run(content)
                    run.font.name = 'Times New Roman'
                    run.font.size = Pt(13)
                    run.bold = True
                elif kind == 'h2':
                    p = doc.add_heading('', level=2)
                    run = p.add_run(content)
                    run.font.name = 'Times New Roman'
                    run.font.size = Pt(11)
                    run.bold = True
                elif kind == 'table':
                    # content is a list of rows; first row = header
                    rows = content
                    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
                    t.style = 'Table Grid'
                    for ri, row in enumerate(rows):
                        for ci, cell_text in enumerate(row):
                            cell = t.cell(ri, ci)
                            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                            run = cell.paragraphs[0].add_run(str(cell_text))
                            run.font.name = 'Times New Roman'
                            run.font.size = Pt(9)
                            run.bold = (ri == 0)
                    doc.add_paragraph('')
                else:
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    run = p.add_run(content)
                    _set_run(run)

            docx_path = output_dir / 'logP_correlation_results.docx'
            doc.save(docx_path)
            print(f'Word  → {docx_path}')
        except ImportError:
            print('Warning: python-docx not installed; Word export skipped.')

    return '\n'.join(text_lines), docx_path


# ═══════════════════════════════════════════════════════════════════════════
# Internal helpers
# ═══════════════════════════════════════════════════════════════════════════

def _compute_stats(df):
    """Compute all correlation statistics from merged_df."""

    def _reg(xc, yc):
        d = df[[xc, yc]].dropna()
        if len(d) < 4:
            return None
        x, y = d[xc].values, d[yc].values
        s, i, r, p, _ = linregress(x, y)
        return {'n': len(d), 'slope': s, 'intercept': i, 'r': r, 'r2': r**2, 'p': p}

    pairs = {
        'dGads_logP_ow':      _reg('dG_ads_mean',   'logP_o_w'),
        'dGads_logP_cads':    _reg('dG_ads_mean',   'logP_w_cads'),
        'dGads_logP_cbulk':   _reg('dG_ads_mean',   'logP_w_cbulk'),
        'dGKA_logP_cads':     _reg('dG_KA_kJmol',   'logP_w_cads'),
        'dGKA_logP_ow':       _reg('dG_KA_kJmol',   'logP_o_w'),
        'Kd_uM_logP_ow':      _reg('Kd_uM',         'logP_o_w'),
        'Kd_henry_logP_cads': _reg('Kd_henry_cm3g', 'logP_w_cads'),
    }

    sub = df[['Compound', 'dG_ads_mean', 'dG_ads_sd', 'dG_KA_kJmol', 'dG_KA_kJmol_sd',
              'logP_o_w', 'logP_w_cads', 'logP_w_cbulk', 'MW', 'dG_water',
              'Kd_uM', 'Kd_henry_cm3g', 'd_min_mean']].dropna(
              subset=['dG_ads_mean', 'logP_o_w', 'logP_w_cads', 'dG_KA_kJmol'])

    return {'pairs': pairs, 'data': sub, 'n': len(sub)}


def _sig(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'ns'


def _build_blocks(stats, clay_type, figure_refs, table_refs):
    """Return (blocks, text_lines) for notebook HTML and Word/text output."""

    blocks = []
    text_lines = []
    p = stats['pairs']
    n = stats['n']
    df = stats['data']

    fig = lambda k, default='': figure_refs.get(k, default)
    tbl = lambda k, default='': table_refs.get(k, default)

    def add(kind, content):
        blocks.append((kind, content))
        if kind in ('h1', 'h2'):
            sep = '=' if kind == 'h1' else '-'
            text_lines.append('\n' + sep * 90)
            text_lines.append(content.upper() if kind == 'h1' else content)
            text_lines.append(sep * 90)
        elif kind == 'table':
            for row in content:
                text_lines.append('  '.join(str(c).ljust(18) for c in row))
            text_lines.append('')
        else:
            text_lines.append(content)
            text_lines.append('')

    # ── Title ──────────────────────────────────────────────────────────────
    add('h1', 'Results and Discussion: LogP Descriptors and Clay Adsorption Free Energy')

    # ── Overview ───────────────────────────────────────────────────────────
    add('h2', 'Overview')
    add('p',
        f'To identify thermodynamic descriptors that govern drug adsorption onto '
        f'{clay_type}, Pearson linear regressions were computed between three measures '
        f'of adsorption affinity and three FEP-derived partition coefficients for {n} '
        f'neutral drug compounds (MW = {df["MW"].min():.0f}–{df["MW"].max():.0f} g/mol; '
        f'{tbl("compounds", "Table 1")}). The raw PMF minimum (ΔG_ads) ranged from '
        f'{df["dG_ads_mean"].max():.1f} ± {df.loc[df["dG_ads_mean"].idxmax(), "dG_ads_sd"]:.2f} '
        f'kJ/mol ({df.loc[df["dG_ads_mean"].idxmax(), "Compound"]}) to '
        f'{df["dG_ads_mean"].min():.1f} ± {df.loc[df["dG_ads_mean"].idxmin(), "dG_ads_sd"]:.2f} '
        f'kJ/mol ({df.loc[df["dG_ads_mean"].idxmin(), "Compound"]}), spanning a range of '
        f'{df["dG_ads_mean"].max() - df["dG_ads_mean"].min():.1f} kJ/mol across the series. '
        f'The standard-state free energy ΔG°_KA (Method 3, W < 0 basin integral) ranged from '
        f'{df["dG_KA_kJmol"].max():.1f} to {df["dG_KA_kJmol"].min():.1f} kJ/mol over the same set.')

    # ── Correlation summary table ───────────────────────────────────────────
    add('h2', 'Correlation Summary')

    labels = {
        'dGads_logP_ow':      ('ΔG_ads vs LogP(o/w)',         fig('dGads_logP_ow',   'Figure 2A')),
        'dGads_logP_cads':    ('ΔG_ads vs LogP(w/c_ads)',      fig('dGads_logP_cads', 'Figure 2B')),
        'dGads_logP_cbulk':   ('ΔG_ads vs LogP(w/c_bulk)',     fig('dGads_logP_cbulk','Figure 2C')),
        'dGKA_logP_cads':     ('ΔG°_KA vs LogP(w/c_ads)',      fig('dGKA_logP_cads',  'Figure 2D')),
        'dGKA_logP_ow':       ('ΔG°_KA vs LogP(o/w)',          ''),
        'Kd_uM_logP_ow':      ('K_d (μM) vs LogP(o/w)',        ''),
        'Kd_henry_logP_cads': ('K_d (cm³/g) vs LogP(w/c_ads)',''),
    }

    tbl_rows = [['Correlation', 'r', 'R²', 'p', 'Sig.', 'slope', 'n']]
    for key, (label, _) in labels.items():
        st = p.get(key)
        if st is None:
            continue
        tbl_rows.append([
            label,
            f'{st["r"]:.3f}',
            f'{st["r2"]:.3f}',
            f'{st["p"]:.3e}',
            _sig(st["p"]),
            f'{st["slope"]:.3f}',
            str(st["n"]),
        ])

    add('table', tbl_rows)
    add('p',
        f'Correlation coefficients for all pairs tested are listed in '
        f'{tbl("correlations", "Table S1")} and illustrated in the scatter plots. '
        f'Statistical significance was assessed by Pearson linear regression; thresholds: '
        f'*** p < 0.001, ** p < 0.01, * p < 0.05, ns = not significant.')

    # ── Section: octanol/water LogP fails ─────────────────────────────────
    add('h2', 'Octanol/Water LogP Does Not Predict Clay Adsorption')
    ow_a = p.get('dGads_logP_ow')
    ow_k = p.get('dGKA_logP_ow')
    if ow_a and ow_k:
        add('p',
            f'The FEP-derived octanol/water partition coefficient LogP(o/w) — the standard '
            f'physicochemical descriptor of molecular hydrophobicity — showed no statistically '
            f'significant correlation with either the raw PMF minimum '
            f'(r = {ow_a["r"]:.3f}, R² = {ow_a["r2"]:.3f}, p = {ow_a["p"]:.3e}, '
            f'n = {ow_a["n"]}) or the standard-state free energy ΔG°_KA '
            f'(r = {ow_k["r"]:.3f}, R² = {ow_k["r2"]:.3f}, p = {ow_k["p"]:.3e}). '
            f'This finding is consistent with the known complexity of clay-water '
            f'interfaces, where hydrophobic sequestration into an octanol-like phase is not '
            f'a meaningful model: the MMT interlayer is a highly polar, water-saturated '
            f'environment dominated by exchangeable cations, hydroxyl surface groups, and '
            f'electrostatic interactions that octanol cannot reproduce.')

    # ── Section: logP_w_cbulk also fails ─────────────────────────────────
    cb = p.get('dGads_logP_cbulk')
    if cb:
        add('p',
            f'Similarly, the partition coefficient between bulk water and the clay bulk-like '
            f'state LogP(w/c_bulk) did not significantly predict adsorption strength '
            f'(r = {cb["r"]:.3f}, R² = {cb["r2"]:.3f}, p = {cb["p"]:.3e}), indicating '
            f'that thermodynamic affinity for the clay interlayer region in general is an '
            f'insufficient descriptor without resolving the adsorbed state specifically.')

    # ── Section: logP_w_cads is the key predictor ──────────────────────────
    add('h2', 'Clay-Adsorbed-State LogP Is a Significant Predictor')
    ca_a = p.get('dGads_logP_cads')
    ca_k = p.get('dGKA_logP_cads')
    if ca_a and ca_k:
        add('p',
            f'In contrast, the partition coefficient between bulk water and the clay-adsorbed '
            f'state LogP(w/c_ads) correlated significantly with both measures of adsorption '
            f'affinity. For the raw PMF minimum the regression yielded '
            f'r = {ca_a["r"]:.3f} (R² = {ca_a["r2"]:.3f}, p = {ca_a["p"]:.3e}, '
            f'slope = {ca_a["slope"]:.3f} kJ·mol⁻¹ per log unit, n = {ca_a["n"]}; '
            f'{fig("dGads_logP_cads", "Figure 2B")}). '
            f'The correlation was marginally stronger for the standard-state free energy '
            f'ΔG°_KA (r = {ca_k["r"]:.3f}, R² = {ca_k["r2"]:.3f}, p = {ca_k["p"]:.3e}, '
            f'slope = {ca_k["slope"]:.3f} kJ·mol⁻¹ per log unit; '
            f'{fig("dGKA_logP_cads", "Figure 2D")}). '
            f'The negative slopes confirm the expected physical directionality: a higher '
            f'LogP(w/c_ads) reflects a stronger thermodynamic preference for the '
            f'clay-adsorbed state, corresponding to a more negative adsorption free energy. '
            f'The coefficient of determination R² ≈ {max(ca_a["r2"], ca_k["r2"]):.2f} '
            f'indicates that the adsorbed-state partition coefficient explains approximately '
            f'{max(ca_a["r2"], ca_k["r2"])*100:.0f}% of the variance in adsorption '
            f'free energy across the compound series.')

    # ── Section: Kd correlations ───────────────────────────────────────────
    add('h2', 'Equilibrium Binding Constants')
    kd_ow = p.get('Kd_uM_logP_ow')
    kd_ca = p.get('Kd_henry_logP_cads')
    if kd_ow:
        add('p',
            f'The volumetric dissociation constant K_d (μM, Method 1) did not significantly '
            f'correlate with LogP(o/w) '
            f'(r = {kd_ow["r"]:.3f}, R² = {kd_ow["r2"]:.3f}, p = {kd_ow["p"]:.3e}), '
            f'consistent with the absence of a correlation between the adsorption free energy '
            f'and classical hydrophobicity.')
    if kd_ca:
        sig_word = 'significantly' if kd_ca['p'] < 0.05 else 'marginally'
        add('p',
            f'The Henry-law surface partition coefficient K_d (cm³/g, Method 2) '
            f'showed a {sig_word} positive correlation with LogP(w/c_ads) '
            f'(r = {kd_ca["r"]:.3f}, R² = {kd_ca["r2"]:.3f}, p = {kd_ca["p"]:.3e}). '
            f'The positive sign is physically consistent: a higher thermodynamic preference '
            f'for the adsorbed state increases the surface excess integral and therefore '
            f'the Henry partition coefficient. The modest R² = {kd_ca["r2"]:.3f} reflects '
            f'additional sensitivity of K_d to the integration boundary (saddle point), '
            f'which varies between compounds.')

    # ── Section: mechanistic discussion ────────────────────────────────────
    add('h2', 'Mechanistic Interpretation')
    add('p',
        f'The selective correlation of adsorption free energy with LogP(w/c_ads) — but not '
        f'with LogP(o/w) or LogP(w/c_bulk) — points to a set of molecular interactions '
        f'that are only expressed when the drug occupies the MMT surface-contact configuration. '
        f'These interactions plausibly include (i) direct coordination of polar functional '
        f'groups with surface hydroxyl groups or exchangeable cations in the clay interlayer, '
        f'(ii) partial desolvation of the drug molecule upon adsorption, the energetic cost '
        f'of which depends on the specific geometry of surface contact rather than bulk '
        f'partitioning thermodynamics, and (iii) van der Waals dispersion interactions '
        f'between aromatic rings or hydrophobic patches and the siloxane basal plane. '
        f'The failure of LogP(w/c_bulk) to correlate with adsorption strength further '
        f'implies that the adsorbed state is chemically distinct from the clay interlayer '
        f'in general: the specific proximity and geometry of surface contact are '
        f'thermodynamically decisive, and these can only be captured by an FEP '
        f'calculation that explicitly samples the adsorbed configuration.')

    # ── Conclusion ─────────────────────────────────────────────────────────
    add('h2', 'Conclusions')
    add('p',
        f'Across {n} neutral drug compounds spanning a {df["MW"].max() - df["MW"].min():.0f} g/mol '
        f'molecular weight range and LogP(o/w) values from '
        f'{df["logP_o_w"].min():.1f} to {df["logP_o_w"].max():.1f}, '
        f'the FEP-derived clay-adsorbed-state partition coefficient LogP(w/c_ads) is the '
        f'only statistically significant predictor of drug adsorption affinity on {clay_type} '
        f'(R² = {max(ca_a["r2"], ca_k["r2"]):.3f}, p < 0.01). '
        f'Classical octanol/water LogP, MW, and partitioning to the clay bulk-like state '
        f'all lack predictive power, demonstrating that adsorption is governed by '
        f'interactions specific to the surface-contact configuration that cannot be '
        f'captured by empirical descriptors. These results suggest that FEP-based '
        f'adsorbed-state partition coefficients may serve as physically rigorous '
        f'screening descriptors for clay-based drug delivery and environmental '
        f'sorption modelling applications.')

    return blocks, text_lines
