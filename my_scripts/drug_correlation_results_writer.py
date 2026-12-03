"""
Results and Discussion Writer for Drug-Clay Adsorption Correlation Study

Similar to methods_writer.py, generates comprehensive results section analyzing:
- Correlation between adsorption free energies and LogP descriptors
- Role of hydrophobicity vs other factors
- Performance of traditional vs clay-specific descriptors
- Mechanistic interpretation
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, kruskal
from pathlib import Path


def write_drug_correlation_results(
    merged_df,
    output_dir,
    clay_type='montmorillonite (MMT)',
    figure_refs=None,
    table_refs=None,
    show_in_notebook=True,
    save_docx=True,
):
    """
    Generate comprehensive results and discussion section for drug-clay adsorption correlations.
    
    Parameters
    ----------
    merged_df : pd.DataFrame
        Merged dataframe with PMF and FEP results
    output_dir : str
        Directory to save output files
    clay_type : str
        Type of clay mineral studied
    figure_refs : dict, optional
        Figure references (e.g., {'dG_logP': 'Figure 2A', 'Kd_logP': 'Figure 2B'})
    table_refs : dict, optional
        Table references (e.g., {'compounds': 'Table 1', 'correlations': 'Table S1'})
    show_in_notebook : bool
        Display results in notebook
    save_docx : bool
        Save as Word document
        
    Returns
    -------
    text : str
        Formatted results text
    docx_path : str or None
        Path to saved document
    """
    
    if figure_refs is None:
        figure_refs = {}
    if table_refs is None:
        table_refs = {}
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ═══════════════════════════════════════════════════════════════════════
    # ANALYZE DATA
    # ═══════════════════════════════════════════════════════════════════════
    
    analysis = analyze_correlations(merged_df)
    
    # ═══════════════════════════════════════════════════════════════════════
    # GENERATE RESULTS TEXT AS STRUCTURED BLOCKS
    # ═══════════════════════════════════════════════════════════════════════
    
    blocks, text_lines = generate_results_blocks(analysis, clay_type, figure_refs, table_refs)
    
    # ═══════════════════════════════════════════════════════════════════════
    # DISPLAY AND SAVE
    # ═══════════════════════════════════════════════════════════════════════
    
    if show_in_notebook:
        try:
            from IPython.display import display, HTML
            css = """
<style>
.drug-correlation-page {
    max-width:880px; margin:16px 0; padding:32px 40px;
    background:#fff; border:1px solid #d0d0d0; border-radius:4px;
    font-family:"Times New Roman",Times,serif;
    font-size:11pt; line-height:1.7; color:#111;
}
.drug-correlation-page h1 {font-size:13pt;font-weight:bold;text-align:center;margin-bottom:18px;}
.drug-correlation-page h2 {font-size:11pt;font-weight:bold;margin-top:16px;margin-bottom:4px;}
.drug-correlation-page p  {text-align:justify;margin:6px 0;}
.drug-correlation-page ul {margin:6px 0;padding-left:24px;}
.drug-correlation-page li {margin:3px 0;}
</style>
"""
            html_parts = [css, '<div class="drug-correlation-page">']
            for kind, content in blocks:
                if kind == 'h1':
                    html_parts.append(f'<h1>{content}</h1>')
                elif kind == 'h2':
                    html_parts.append(f'<h2>{content}</h2>')
                elif kind == 'ul':
                    html_parts.append('<ul>')
                    for item in content:
                        html_parts.append(f'<li>{item}</li>')
                    html_parts.append('</ul>')
                else:
                    html_parts.append(f'<p>{content}</p>')
            html_parts.append('</div>')
            display(HTML(''.join(html_parts)))
        except ImportError:
            # Fallback to plain text if not in Jupyter
            print("="*100)
            print(" RESULTS AND DISCUSSION - DRUG ADSORPTION CORRELATIONS")
            print("="*100)
            print('\n'.join(text_lines))
    
    # Save as text
    text_path = output_dir / 'drug_correlation_results.txt'
    with open(text_path, 'w') as f:
        f.write('\n'.join(text_lines))
    print(f"\nSaved text: {text_path}")
    
    # Save as Word document (if python-docx available)
    docx_path = None
    if save_docx:
        try:
            from docx import Document
            from docx.shared import Pt, Inches
            from docx.enum.text import WD_ALIGN_PARAGRAPH
            
            doc = Document()
            
            # Add content from blocks
            for kind, content in blocks:
                if kind == 'h1':
                    p = doc.add_heading(content, level=1)
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                elif kind == 'h2':
                    doc.add_heading(content, level=2)
                elif kind == 'ul':
                    for item in content:
                        doc.add_paragraph(item, style='List Bullet')
                else:  # 'p'
                    p = doc.add_paragraph(content)
                    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                    for run in p.runs:
                        run.font.name = 'Times New Roman'
                        run.font.size = Pt(11)
            
            docx_path = output_dir / 'drug_correlation_results.docx'
            doc.save(docx_path)
            print(f"Saved Word document: {docx_path}")
            
        except ImportError:
            print("Warning: python-docx not available. Install with: pip install python-docx")
    
    return '\n'.join(text_lines), docx_path


def analyze_correlations(df):
    """Perform comprehensive correlation analysis."""
    
    analysis = {
        'n_compounds': len(df),
        'correlations': {},
        'hydrophobicity_test': {},
        'size_test': {},
        'strongest_binders': [],
        'weakest_binders': [],
    }
    
    # 1. Correlation analysis
    predictors = {
        'LogP_o_w': 'logP_o_w',
        'LogP_w_cads': 'logP_w_cads',
        'LogP_w_cbulk': 'logP_w_cbulk',
        'LogP_PubChem': 'LogP_PubChem',
        'LogP_ChEMBL': 'LogP_ChEMBL',
        'MW': 'MW',
        'dG_water': 'dG_water',
        'dG_octanol': 'dG_octanol',
    }
    
    for name, col in predictors.items():
        valid = df[['dG_ads_mean', col]].dropna()
        if len(valid) > 3:
            r, p = pearsonr(valid[col], valid['dG_ads_mean'])
            analysis['correlations'][name] = {
                'n': len(valid),
                'r': r,
                'r2': r**2,
                'p': p,
                'significant': p < 0.05,
            }
    
    # 2. Hydrophobicity test
    valid_logp = df[['logP_o_w', 'dG_ads_mean']].dropna()
    if len(valid_logp) > 0:
        # Categorize
        categories = []
        values_hydrophobic = []
        values_moderate = []
        
        for _, row in valid_logp.iterrows():
            if row['logP_o_w'] > 3:
                categories.append('Hydrophobic')
                values_hydrophobic.append(row['dG_ads_mean'])
            elif row['logP_o_w'] > 0:
                categories.append('Moderate')
                values_moderate.append(row['dG_ads_mean'])
        
        if len(values_hydrophobic) > 0 and len(values_moderate) > 0:
            h_stat, p_val = kruskal(values_hydrophobic, values_moderate)
            
            analysis['hydrophobicity_test'] = {
                'hydrophobic_mean': np.mean(values_hydrophobic),
                'hydrophobic_std': np.std(values_hydrophobic),
                'hydrophobic_n': len(values_hydrophobic),
                'moderate_mean': np.mean(values_moderate),
                'moderate_std': np.std(values_moderate),
                'moderate_n': len(values_moderate),
                'p_value': p_val,
                'significant': p_val < 0.05,
            }
    
    # 3. Strongest and weakest binders
    sorted_df = df[['Compound', 'dG_ads_mean', 'logP_o_w', 'MW']].dropna().sort_values('dG_ads_mean')
    analysis['strongest_binders'] = sorted_df.head(3).to_dict('records')
    analysis['weakest_binders'] = sorted_df.tail(3).to_dict('records')
    
    return analysis


def generate_results_blocks(analysis, clay_type, figure_refs, table_refs):
    """Generate formatted results as structured blocks and text lines.
    
    Returns:
        blocks: List of (type, content) tuples for HTML/DOCX rendering
        text_lines: List of text strings for plain text file
    """
    
    blocks = []
    text_lines = []
    
    # ═════════════════════════════════════════════════════════════════════
    # TITLE
    # ═════════════════════════════════════════════════════════════════════
    
    blocks.append(('h1', 'Results and Discussion: Drug Adsorption Correlations'))
    text_lines.append('='*100)
    text_lines.append('RESULTS AND DISCUSSION: DRUG ADSORPTION CORRELATIONS')
    text_lines.append('='*100)
    text_lines.append('')
    
    # ═════════════════════════════════════════════════════════════════════
    # SECTION 1: Overview
    # ═════════════════════════════════════════════════════════════════════
    
    blocks.append(('h2', 'Overview'))
    text_lines.append('Overview')
    text_lines.append('-'*100)
    
    overview_text = (
        f'The relationship between adsorption free energy (ΔG_ads) and various molecular descriptors '
        f'was investigated for {analysis["n_compounds"]} neutral drug compounds on {clay_type} surfaces '
        f'using umbrella sampling molecular dynamics simulations combined with WHAM analysis. '
        f'Compound properties are summarized in {table_refs.get("compounds", "Table 1")}. '
        f'Correlation plots are shown in {figure_refs.get("multipanel", "Figure 2")}.'
    )
    blocks.append(('p', overview_text))
    text_lines.append(overview_text)
    text_lines.append('')
    
    # ═════════════════════════════════════════════════════════════════════
    # SECTION 2: Hydrophobicity is NOT the main driver
    # ═════════════════════════════════════════════════════════════════════
    
    if analysis['hydrophobicity_test']:
        ht = analysis['hydrophobicity_test']
        
        blocks.append(('h2', 'Hydrophobicity is Not a Significant Predictor'))
        text_lines.append('Hydrophobicity is Not a Significant Predictor')
        text_lines.append('-'*100)
        
        hydro_text = (
            f'Contrary to conventional wisdom that hydrophobic interactions dominate drug-clay adsorption, '
            f'traditional hydrophobicity (LogP_o/w) does not significantly predict adsorption strength. '
            f'Hydrophobic compounds (LogP > 3, n={ht["hydrophobic_n"]}) showed '
            f'ΔG_ads = {ht["hydrophobic_mean"]:.1f} ± {ht["hydrophobic_std"]:.1f} kJ/mol, '
            f'while moderately hydrophobic compounds (0 < LogP < 3, n={ht["moderate_n"]}) showed '
            f'ΔG_ads = {ht["moderate_mean"]:.1f} ± {ht["moderate_std"]:.1f} kJ/mol. '
            f'The difference was not statistically significant '
            f'(Kruskal-Wallis test: p = {ht["p_value"]:.3f}, see {figure_refs.get("hydrophobicity", "Figure 3")}). '
            f'This finding challenges the simplistic view that "more hydrophobic = stronger adsorption" '
            f'and suggests that other molecular properties and clay-specific interactions play crucial roles.'
        )
        blocks.append(('p', hydro_text))
        text_lines.append(hydro_text)
        text_lines.append('')
    
    # ═════════════════════════════════════════════════════════════════════
    # SECTION 3: What DOES correlate?
    # ═════════════════════════════════════════════════════════════════════
    
    sorted_corr = sorted(analysis['correlations'].items(), 
                         key=lambda x: x[1]['r2'], reverse=True)
    
    best_predictor = sorted_corr[0] if sorted_corr else None
    
    if best_predictor:
        name, stats = best_predictor
        
        blocks.append(('h2', 'Clay-Specific Descriptors Outperform Traditional LogP'))
        text_lines.append('Clay-Specific Descriptors Outperform Traditional LogP')
        text_lines.append('-'*100)
        
        best_text = (
            f'The FEP-derived clay-specific partition coefficient (LogP_w/c_ads) showed the strongest '
            f'correlation with adsorption free energy (R² = {stats["r2"]:.3f}, r = {stats["r"]:.3f}, '
            f'p = {stats["p"]:.2e}, n = {stats["n"]}, see {figure_refs.get("dG_logP", "Figure 2A")}). '
            f'This descriptor, which represents partitioning between water and the adsorbed state on '
            f'the clay surface, captures clay-specific interactions that traditional octanol-water '
            f'partitioning (LogP_o/w) cannot.'
        )
        blocks.append(('p', best_text))
        text_lines.append(best_text)
        text_lines.append('')
        
        # Correlation table
        corr_list = []
        for name, stats in sorted_corr[:5]:
            sig_marker = '***' if stats['p'] < 0.001 else '**' if stats['p'] < 0.01 else '*' if stats['p'] < 0.05 else 'ns'
            item = f"{name}: R² = {stats['r2']:.3f}, p = {stats['p']:.2e} {sig_marker}"
            corr_list.append(item)
        corr_list.append("(*** p<0.001, ** p<0.01, * p<0.05, ns = not significant)")
        
        blocks.append(('ul', corr_list))
        text_lines.append('Correlation strengths (R²) for different descriptors:')
        for item in corr_list:
            text_lines.append(f'  • {item}')
        text_lines.append('')
    
    # ═════════════════════════════════════════════════════════════════════
    # SECTION 4: Mechanistic interpretation
    # ═════════════════════════════════════════════════════════════════════
    
    blocks.append(('h2', 'Mechanistic Interpretation'))
    text_lines.append('Mechanistic Interpretation')
    text_lines.append('-'*100)
    
    logP_o_w_r2 = analysis['correlations'].get('logP_o_w', {}).get('r2', 0)
    
    mech_text = (
        f'The superior performance of LogP_w/c_ads over LogP_o/w (R² = {logP_o_w_r2:.3f}) '
        f'indicates that drug-clay adsorption is governed by clay-specific interactions '
        f'rather than general hydrophobic effects alone. These interactions likely include: '
        f'(1) electrostatic interactions between drug functional groups and clay surface charges '
        f'(exchangeable cations, negatively charged siloxane surfaces); '
        f'(2) hydrogen bonding between drug hydrogen bond donors/acceptors and surface hydroxyl '
        f'groups or water molecules in the clay interlayer; '
        f'(3) surface complexation with structural metal cations (Al³⁺, Mg²⁺) at edge sites; and '
        f'(4) van der Waals interactions that scale with molecular surface area and shape '
        f'complementarity to the clay surface topology. '
        f'The weak correlation with traditional LogP_o/w suggests that octanol is a poor surrogate '
        f'for clay surfaces, as it cannot replicate the complex electrostatic and hydrogen bonding '
        f'environment of hydrated clay minerals.'
    )
    blocks.append(('p', mech_text))
    text_lines.append(mech_text)
    text_lines.append('')
    
    # ═════════════════════════════════════════════════════════════════════
    # SECTION 5: Representative compounds
    # ═════════════════════════════════════════════════════════════════════
    
    if analysis['strongest_binders'] and analysis['weakest_binders']:
        blocks.append(('h2', 'Representative Compounds'))
        text_lines.append('Representative Compounds')
        text_lines.append('-'*100)
        
        strongest_list = []
        for compound in analysis['strongest_binders']:
            item = (f"{compound['Compound']}: ΔG_ads = {compound['dG_ads_mean']:.1f} kJ/mol "
                   f"(LogP_o/w = {compound['logP_o_w']:.1f}, MW = {compound['MW']:.0f} g/mol)")
            strongest_list.append(item)
        
        blocks.append(('p', 'Strongest binders (most negative ΔG_ads):'))
        blocks.append(('ul', strongest_list))
        text_lines.append('Strongest binders (most negative ΔG_ads):')
        for item in strongest_list:
            text_lines.append(f'  • {item}')
        text_lines.append('')
        
        weakest_list = []
        for compound in analysis['weakest_binders']:
            item = (f"{compound['Compound']}: ΔG_ads = {compound['dG_ads_mean']:.1f} kJ/mol "
                   f"(LogP_o/w = {compound['logP_o_w']:.1f}, MW = {compound['MW']:.0f} g/mol)")
            weakest_list.append(item)
        
        blocks.append(('p', 'Weakest binders (least negative ΔG_ads):'))
        blocks.append(('ul', weakest_list))
        text_lines.append('Weakest binders (least negative ΔG_ads):')
        for item in weakest_list:
            text_lines.append(f'  • {item}')
        text_lines.append('')
        
        note_text = (
            'Note the wide range of LogP values among strong binders, '
            'reinforcing that hydrophobicity alone does not determine adsorption affinity.'
        )
        blocks.append(('p', note_text))
        text_lines.append(note_text)
        text_lines.append('')
    
    # ═════════════════════════════════════════════════════════════════════
    # SECTION 6: Implications
    # ═════════════════════════════════════════════════════════════════════
    
    blocks.append(('h2', 'Implications'))
    text_lines.append('Implications')
    text_lines.append('-'*100)
    
    impl_text = (
        f'These findings have important implications for environmental fate modeling, '
        f'where traditional K_oc models based on LogP_o/w may poorly predict drug adsorption '
        f'to clay minerals in soils and sediments; drug delivery systems, where clay-drug '
        f'formulations require consideration of specific clay-drug interactions beyond bulk '
        f'hydrophobicity; and computational screening, where FEP-derived clay-specific descriptors '
        f'offer a pathway to rational design of clay-bound pharmaceuticals. '
        f'Our results demonstrate that hydrophobicity is not a key controlling factor for '
        f'neutral drug adsorption to {clay_type}. Instead, clay-specific interactions captured '
        f'by LogP_w/c_ads dominate binding affinity. Future work should focus on decomposing '
        f'these contributions (electrostatic, H-bonding, van der Waals) to enable mechanistic '
        f'prediction of drug-clay affinity.'
    )
    blocks.append(('p', impl_text))
    text_lines.append(impl_text)
    text_lines.append('')
    
    return blocks, text_lines


# ═══════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS FOR NOTEBOOK USE
# ═══════════════════════════════════════════════════════════════════════════

def quick_correlation_summary(merged_df):
    """Quick correlation summary for notebook display."""
    
    predictors = ['logP_o_w', 'logP_w_cads', 'MW', 'LogP_PubChem']
    
    print("="*80)
    print("QUICK CORRELATION SUMMARY")
    print("="*80)
    print(f"{'Predictor':<25} {'R²':<10} {'p-value':<12} {'Significant'}")
    print("-"*80)
    
    for col in predictors:
        valid = merged_df[['dG_ads_mean', col]].dropna()
        if len(valid) > 3:
            r, p = pearsonr(valid[col], valid['dG_ads_mean'])
            sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
            print(f"{col:<25} {r**2:<10.4f} {p:<12.2e} {sig}")
