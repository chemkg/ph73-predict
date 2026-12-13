"""Rule-independent detection of ionisable groups.

These detectors are deliberately broad and are *not* the prediction rules. They
are used to (a) flag IUPAC entries whose pKa list is incomplete, (b) find
single-site molecules in the measured pKa data, and (c) find the ionisable
groups whose charge the reaction-invariance scorer compares across a reaction.

A *group* is the ionisable atom plus, for oxyacids and amidines, the central
atom and its heteroatom neighbours, so that charge placed on either O of a
carboxylate (or either N of an amidinium) counts as the same group.

>>> m = Chem.MolFromSmiles("NCC(=O)O")  # glycine
>>> sorted(sorted(g) for g in ionisable_groups(m))
[[0], [2, 3, 4]]
>>> m = Chem.MolFromSmiles("NC(N)=NCCC")  # a guanidine
>>> [sorted(g) for g in ionisable_groups(m)]
[[0, 1, 2, 3]]
>>> m = Chem.MolFromSmiles("OP(=O)(O)OP(=O)(O)O")  # diphosphate: one merged group
>>> [len(g) for g in ionisable_groups(m)]
[9]
"""

from rdkit import Chem

# (SMARTS, acid/base); atom 0 is the ionisable atom
SITES = [(Chem.MolFromSmarts(s), k) for s, k in [
    ("[OX2H1][CX3,SX4,SX3,PX4,AsX4]=[O,S]", "acid"),  # carboxylic, sulfonic, sulfinic, phosphorus OH
    ("[SX2H1][#6,P]", "acid"),                        # thiols, thioacids
    ("[OX2H1]c", "acid"),                             # phenols
    ("[OX2H1][CX3]=[CX3]", "acid"),                   # enols
    ("[OX2H1][NX3,NX2]", "acid"),                     # hydroxamic acids, oximes
    # activated N-H only; plain amide, pyrrole and imidazole N-H have pKa > 12
    ("[NX3H1;$(N(C=O)C=O),$(NS(=O)=O)]", "acid"),     # imide, sulfonamide NH
    ("[nH;$([nH](c=O)c=O),$([nH]1nnnc1),$([nH]1nncc1),$([nH]1ncnc1)]", "acid"),  # ring imide, tetrazole, triazole
    ("[CX4H1,CX4H2;$(C([N+](=O)[O-])[N+](=O)[O-]),$(C(C=O)C=O)]", "acid"),  # C-H acids
    ("[NX3;H2,H1,H0;+0;!$(N[a]);!$(N[#6,#16,#15]=[#7,#8,#16]);!$(N[#7,#8])]", "base"),  # sp3 amine
    ("[NX3;H2,H1,H0;+0;$(Nc);!$(N[#6,#16]=[#7,#8,#16])]", "base"),  # aniline-type N
    ("[NX2;+0;!$(N[#8,#7])]=[CX3]", "base"),          # imines, amidines, guanidines
    ("[nX2;+0]", "base"),                              # pyridine-type N
]]

# The narrower detector used to flag IUPAC entries with fewer pKas than groups
IUPAC_SITES = [Chem.MolFromSmarts(s) for s in [
    "[OX2H1][CX3,SX4,PX4,AsX4]=O",          # carboxylic, sulfonic, phosphoric OH
    "[OX2H1]c", "[SX2H1]",                  # phenol, thiol
    "[NX3;!$(N[a]);!$(N[#6,#16,#15]=[#7,#8,#16]);!$(N[#7,#8])]",  # sp3 amine
    "[NX2]=[CX3][NX3]", "[nX2]",            # amidine/guanidine, aromatic N
    "[NX3H1](C=O)C=O",                      # imide
]]

# Central atoms whose heteroatom neighbours share one charge
_CENTRES = Chem.MolFromSmarts("[$([CX3](=[O,S,N])[O,S,N]),$([P,S,As](=[O,S])[O,S])]")


def sites(mol: Chem.Mol) -> set:
    """``{(atom index, 'acid'|'base')}`` for every ionisable atom.

    >>> sorted(sites(Chem.MolFromSmiles("NCC(=O)O")))
    [(0, 'base'), (4, 'acid')]
    """
    return {(mt[0], kind) for pat, kind in SITES for mt in mol.GetSubstructMatches(pat)}


def ionisable_groups(mol: Chem.Mol) -> list:
    """Groups (frozensets of atom indices) on a neutral molecule; overlapping ones merged."""
    centres = {mt[0] for mt in mol.GetSubstructMatches(_CENTRES)}
    groups = []
    for idx, _ in sites(mol):
        g = {idx}
        for n in mol.GetAtomWithIdx(idx).GetNeighbors():
            if n.GetIdx() in centres:
                g.add(n.GetIdx())
                g.update(x.GetIdx() for x in n.GetNeighbors() if x.GetAtomicNum() in (7, 8, 16))
        groups.append(g)
    merged = []
    for g in groups:
        for other in [m for m in merged if m & g]:
            merged.remove(other)
            g |= other
        merged.append(g)
    return [frozenset(g) for g in sorted(merged, key=min)]
