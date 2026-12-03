"""
Generate a Word document with PMF methodology text and editable equations.
Uses python-docx to create Microsoft Word compatible equations.
"""

from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls


def add_equation(paragraph, equation_text):
    """
    Add an editable equation to a paragraph using Office Math ML.
    
    Parameters
    ----------
    paragraph : docx.text.paragraph.Paragraph
        Paragraph to add equation to.
    equation_text : str
        LaTeX-like equation text.
    """
    # This is a simplified approach; for complex equations we use formatted text
    run = paragraph.add_run(equation_text)
    run.font.italic = True


def create_pmf_methods_document(output_path='PMF_Methods_Equations.docx'):
    """Create Word document with PMF equations and methodology."""
    
    doc = Document()
    
    # Title
    title = doc.add_heading('Electrostatic Potential and Coulomb Energy', level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # ---- Section 1: Introduction ----
    doc.add_heading('1. Coulombic Interactions and Electrostatic Potential', level=2)
    
    p = doc.add_paragraph()
    p.add_run('The potential energy of a molecule due to coulombic interactions can be computed from the standard Coulomb\'s law. To do this we need charges, which can be obtained from the electronic wave function, ')
    p.add_run('ψ').font.italic = True
    p.add_run(', by solving the Schrödinger equation. This computation gives the electron density, ')
    p.add_run('ρ').font.italic = True
    p.add_run(', at different points in a molecule. An integration of the probability region of finding an electron (electronic orbitals), ')
    
    # Add inline equation: ρ = ψ × ψ*
    run = p.add_run()
    run.italic = True
    run.font.color.rgb = RGBColor(0, 128, 0)
    run.text = 'ρ = ψ × ψ*'
    
    p.add_run(', gives the partial charges of the molecule, i.e. around each atom of a given molecule. Summing the partial charges over all the electronic orbitals of all the atoms gives the net charge of the molecule. The electrostatic potential can be calculated at some point ')
    p.add_run('r').font.italic = True
    p.add_run(' due to all the available nuclei in the system, and the electrons as:')
    
    # ---- Equation 1: Electrostatic Potential ----
    eq1_para = doc.add_paragraph()
    eq1_para.paragraph_format.left_indent = Inches(0.5)
    eq1_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    
    run = eq1_para.add_run('φₑₚ(r) = Σᵢ ')
    run.font.size = Pt(12)
    
    run = eq1_para.add_run('Zᵢ')
    run.font.italic = True
    run.font.size = Pt(12)
    
    run = eq1_para.add_run(' / |Rᵢ – r| – ∫ ')
    run.font.size = Pt(12)
    
    run = eq1_para.add_run('Ψ*(r')
    run.font.italic = True
    run.font.size = Pt(10)
    run.superscript = True
    
    run = eq1_para.add_run(')Ψ(r')
    run.font.italic = True
    run.font.size = Pt(10)
    run.superscript = True
    
    run = eq1_para.add_run(') dr')
    run.font.italic = True
    run.font.size = Pt(10)
    run.superscript = True
    
    run = eq1_para.add_run(' / |r')
    run.font.size = Pt(12)
    
    run = eq1_para.add_run('′ – r|')
    run.font.italic = True
    run.font.size = Pt(12)
    
    # ---- Explanation of Equation 1 ----
    p = doc.add_paragraph()
    p.add_run('Where ')
    p.add_run('Zᵢ').italic = True
    p.add_run(' is the nuclear charge of atom ')
    p.add_run('i').italic = True
    p.add_run(' (the atomic number), ')
    p.add_run('Rᵢ – r').italic = True
    p.add_run(' position of atom ')
    p.add_run('i').italic = True
    p.add_run(' nucleus with respect to the point at ')
    p.add_run('r').italic = True
    p.add_run('. ')
    p.add_run('Ψ(r)').italic = True
    p.add_run(' is the wave function, ')
    p.add_run('ψ*(r')
    run = p.add_run('′')
    run.superscript = True
    p.add_run(') its complex conjugate, ')
    
    p.add_run('Ψ*(r)Ψ(r')
    run = p.add_run('′')
    run.superscript = True
    p.add_run(')').italic = True
    p.add_run(' gives the probability of finding an electron at some position ')
    p.add_run('r').italic = True
    run = p.add_run('′')
    run.superscript = True
    p.add_run('. ')
    p.add_run('r')
    run = p.add_run('′')
    run.superscript = True
    p.add_run(' – r').italic = True
    p.add_run(' is the separation between some electron position and point ')
    p.add_run('r').italic = True
    p.add_run('. Knowing ')
    
    run = p.add_run('ρₑₚ')
    run.font.color.rgb = RGBColor(0, 200, 0)
    run.bold = True
    p.add_run(', the ')
    run = p.add_run('RESP procedure')
    run.font.color.rgb = RGBColor(0, 200, 0)
    run.bold = True
    p.add_run(' picks atomic charges that best reproduce the ')
    
    run = p.add_run('ρₑₚ')
    run.font.color.rgb = RGBColor(0, 200, 0)
    run.bold = True
    p.add_run(' in space. The partial charges around the atoms will interact with the neighboring atom partial charges through Coulomb\'s law.')
    
    # ---- Equation 2: Coulomb Energy ----
    doc.add_paragraph()  # Spacing
    eq2_para = doc.add_paragraph()
    eq2_para.paragraph_format.left_indent = Inches(0.5)
    eq2_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    
    run = eq2_para.add_run('E')
    run.font.italic = True
    run = eq2_para.add_run('coulombic')
    run.font.italic = True
    run.subscript = True
    
    run = eq2_para.add_run(' = ')
    run.font.size = Pt(12)
    
    run = eq2_para.add_run('qᵢ · qⱼ')
    run.font.italic = True
    run.font.size = Pt(12)
    
    run = eq2_para.add_run(' / 4πε₀εᵣᵢⱼ = ')
    run.font.size = Pt(12)
    
    run = eq2_para.add_run('k')
    run.font.italic = True
    run.font.size = Pt(12)
    
    run = eq2_para.add_run('coulomb · (qᵢ · qⱼ)')
    run.font.italic = True
    run.font.size = Pt(12)
    
    run = eq2_para.add_run(' / ε · rᵢⱼ')
    run.font.italic = True
    run.font.size = Pt(12)
    
    run = eq2_para.add_run('                                                           (2.1)')
    run.font.size = Pt(10)
    
    # ---- Explanation of Equation 2 ----
    p = doc.add_paragraph()
    p.add_run('Where ')
    p.add_run('qᵢ').italic = True
    p.add_run(' and ')
    p.add_run('qⱼ').italic = True
    p.add_run(' are the fractional partial electronic charges, ')
    p.add_run('rᵢⱼ').italic = True
    p.add_run(' is the separation between the charges, ')
    p.add_run('ε₀').italic = True
    p.add_run(' is the vacuum permittivity, ')
    p.add_run('ε').italic = True
    p.add_run(' is the relative dielectric constant of the medium, and the constant ')
    p.add_run('k_Coul').italic = True
    p.add_run(' = 332 gives the energy in units of kcal/mol.')
    
    # Save document
    doc.save(output_path)
    print(f'✓ Word document created: {output_path}')
    return output_path


if __name__ == '__main__':
    create_pmf_methods_document()
