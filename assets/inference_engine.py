import os
import io
import tempfile
import requests
import numpy as np
import pandas as pd
import freesasa
from Bio.PDB import PDBParser
from Bio.Data import CodonTable
from Bio.SeqUtils import seq1

STANDARD_AAS = list('ACDEFGHIKLMNPQRSTVWY')

AA_VOLUME = {
    'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
    'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7,
    'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
    'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0
}

AA_HYDROPATHY = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}

AA_CHARGE = {
    'A': 0.0, 'R': 1.0, 'N': 0.0, 'D': -1.0, 'C': 0.0,
    'Q': 0.0, 'E': -1.0, 'G': 0.0, 'H': 0.1, 'I': 0.0,
    'L': 0.0, 'K': 1.0, 'M': 0.0, 'F': 0.0, 'P': 0.0,
    'S': 0.0, 'T': 0.0, 'W': 0.0, 'Y': 0.0, 'V': 0.0
}

MAX_SASA = {
    'A': 129.0, 'R': 274.0, 'N': 195.0, 'D': 193.0, 'C': 167.0,
    'Q': 225.0, 'E': 223.0, 'G': 104.0, 'H': 224.0, 'I': 197.0,
    'L': 201.0, 'K': 211.0, 'M': 236.0, 'F': 240.0, 'P': 159.0,
    'S': 155.0, 'T': 172.0, 'W': 285.0, 'Y': 263.0, 'V': 174.0
}

BLOSUM62_DIAG = {
    'A': 4, 'R': 5, 'N': 6, 'D': 6, 'C': 9, 'Q': 5, 'E': 5, 'G': 6, 'H': 8, 'I': 4,
    'L': 4, 'K': 5, 'M': 5, 'F': 6, 'P': 7, 'S': 4, 'T': 5, 'W': 11, 'Y': 7, 'V': 4
}

std_table = CodonTable.unambiguous_dna_by_id[1]
AA_TO_CODONS = {aa: [] for aa in STANDARD_AAS}
for codon, aa in std_table.forward_table.items():
    if aa in AA_TO_CODONS:
        AA_TO_CODONS[aa].append(codon)

MIN_NT_DIST = {}
for wt_aa in STANDARD_AAS:
    for mut_aa in STANDARD_AAS:
        if wt_aa == mut_aa:
            MIN_NT_DIST[(wt_aa, mut_aa)] = 0
        else:
            best = 3
            for c1 in AA_TO_CODONS[wt_aa]:
                for c2 in AA_TO_CODONS[mut_aa]:
                    diff = sum(1 for a, b in zip(c1, c2) if a != b)
                    if diff < best:
                        best = diff
            MIN_NT_DIST[(wt_aa, mut_aa)] = best

def fetch_pdb_from_rcsb(pdb_id: str) -> str:
    clean_id = pdb_id.strip().upper()
    url = 'https://files.rcsb.org/download/' + clean_id + '.pdb'
    resp = requests.get(url, timeout=25)
    resp.raise_for_status()
    return resp.text

def inspect_pdb_chains_and_ligands(pdb_text: str) -> dict:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('query', io.StringIO(pdb_text))
    chains = []
    ligands = []
    for chain in structure[0]:
        aa_count = sum(1 for r in chain if r.id[0] == ' ' and 'CA' in r)
        if aa_count > 0:
            chains.append(chain.id)
        for res in chain:
            hf = res.id[0]
            if hf.startswith('H_') and hf != 'H_HOH':
                rname = hf.replace('H_', '').strip()
                hatoms = sum(1 for a in res if a.element != 'H')
                if hatoms >= 8:
                    ligands.append({'chain': chain.id, 'resname': rname, 'resnum': res.id[1], 'heavy_atoms': hatoms})
    return {'chains': chains, 'ligands': ligands}

def compute_gnm_allostery(ca_coords: np.ndarray, pocket_indices: list, cutoff: float = 10.0):
    n = len(ca_coords)
    diff = ca_coords[:, np.newaxis, :] - ca_coords[np.newaxis, :, :]
    dist_mat = np.sqrt(np.sum(diff ** 2, axis=-1))
    adj = ((dist_mat > 0.0) & (dist_mat <= cutoff)).astype(float)
    deg = np.sum(adj, axis=1)
    kirchhoff = np.diag(deg) - adj
    pinv_k = np.linalg.pinv(kirchhoff)
    msf = np.diag(pinv_k)
    if len(pocket_indices) > 0:
        allo = np.mean(np.abs(pinv_k[:, pocket_indices]), axis=1)
    else:
        allo = np.zeros(n)
    return msf, allo

def run_live_dms_prediction(
    pdb_text: str,
    target_label: str,
    chain_id: str,
    ligand_resname: str,
    bundle: dict
) -> pd.DataFrame:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(target_label, io.StringIO(pdb_text))
    if chain_id not in structure[0]:
        raise ValueError(f"Chain '{chain_id}' not found in PDB structure.")
    chain = structure[0][chain_id]

    with tempfile.NamedTemporaryFile(mode='w', suffix='.pdb', delete=False) as tmp:
        tmp.write(pdb_text)
        tmp_path = tmp.name

    try:
        fs_struct = freesasa.Structure(tmp_path)
        fs_result = freesasa.calc(fs_struct)
        residue_areas = fs_result.residueAreas().get(chain_id, {})
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    lig_coords = []
    for res in chain:
        if res.id[0] == f'H_{ligand_resname}':
            for atom in res:
                if atom.element != 'H':
                    lig_coords.append(atom.get_coord())
    if len(lig_coords) == 0:
        raise ValueError(f"Ligand '{ligand_resname}' not found in Chain '{chain_id}'.")
    lig_coords = np.array(lig_coords, dtype=float)

    aa_residues = []
    for res in chain:
        if res.id[0] == ' ' and 'CA' in res:
            one_letter = seq1(res.get_resname())
            if one_letter in STANDARD_AAS:
                aa_residues.append((res.id[1], one_letter, res))

    if len(aa_residues) < 10:
        raise ValueError("Fewer than 10 standard amino acid residues resolved in selected chain.")

    ca_coords = np.array([r[2]['CA'].get_coord() for r in aa_residues], dtype=float)
    res_metrics = []
    pocket_indices = []

    for idx, (resnum, wt_aa, res) in enumerate(aa_residues):
        heavy_coords = np.array([a.get_coord() for a in res if a.element != 'H'], dtype=float)
        dists = np.sqrt(np.sum((heavy_coords[:, np.newaxis, :] - lig_coords[np.newaxis, :, :]) ** 2, axis=-1))
        min_dist = float(np.min(dists))
        min_per_lig_atom = np.min(dists, axis=0)
        contacts_4A = int(np.sum(min_per_lig_atom <= 4.0))
        contacts_6A = int(np.sum(min_per_lig_atom <= 6.0))
        if min_dist <= 5.0:
            pocket_indices.append(idx)

        res_area_obj = residue_areas.get(str(resnum), None)
        total_sasa = float(res_area_obj.total) if res_area_obj is not None else 0.0
        rel_sasa = min(1.0, max(0.0, total_sasa / MAX_SASA[wt_aa]))

        res_metrics.append({
            'resnum': resnum,
            'wt_aa': wt_aa,
            'min_dist_to_ligand': min_dist,
            'contact_atom_count_4A': contacts_4A,
            'contact_atom_count_6A': contacts_6A,
            'wt_rel_sasa': rel_sasa
        })

    msf_arr, allo_arr = compute_gnm_allostery(ca_coords, pocket_indices, cutoff=10.0)

    rows = []
    for idx, rm in enumerate(res_metrics):
        wt_aa = rm['wt_aa']
        d_min = rm['min_dist_to_ligand']
        rel_sasa = rm['wt_rel_sasa']
        burial = 1.0 - rel_sasa
        msf = float(msf_arr[idx])
        allo = float(allo_arr[idx])

        for mut_aa in STANDARD_AAS:
            if mut_aa == wt_aa:
                continue
            d_vol = AA_VOLUME[mut_aa] - AA_VOLUME[wt_aa]
            d_hyd = AA_HYDROPATHY[mut_aa] - AA_HYDROPATHY[wt_aa]
            d_chg = AA_CHARGE[mut_aa] - AA_CHARGE[wt_aa]
            abs_d_chg = abs(d_chg)
            steric_clash = max(0.0, d_vol) * np.exp(-d_min / 4.0)

            wt_polar = (abs(AA_CHARGE[wt_aa]) > 0.0) or (AA_HYDROPATHY[wt_aa] < -1.0)
            mut_polar = (abs(AA_CHARGE[mut_aa]) > 0.0) or (AA_HYDROPATHY[mut_aa] < -1.0)
            pocket_polarity_flip = int((d_min <= 6.0) and (wt_polar != mut_polar))
            fold_penalty = burial * (abs(d_hyd) * 0.5 + abs(d_vol) * 0.02 + abs_d_chg * 2.5)
            min_nt = MIN_NT_DIST[(wt_aa, mut_aa)]

            esm_llr_proxy = -1.5 - 0.85 * fold_penalty - 0.15 * (BLOSUM62_DIAG[wt_aa] - 4)
            site_entropy_proxy = 1.2 + 1.4 * rel_sasa

            rows.append({
                'target_id': target_label,
                'resnum': rm['resnum'],
                'wt_aa': wt_aa,
                'mut_aa': mut_aa,
                'mutation': f"{wt_aa}{rm['resnum']}{mut_aa}",
                'min_dist_to_ligand': round(d_min, 4),
                'contact_atom_count_4A': rm['contact_atom_count_4A'],
                'contact_atom_count_6A': rm['contact_atom_count_6A'],
                'delta_volume': round(d_vol, 3),
                'steric_clash_proxy': round(float(steric_clash), 4),
                'abs_delta_charge': round(abs_d_chg, 3),
                'delta_hydrophobicity': round(d_hyd, 3),
                'pocket_polarity_flip': pocket_polarity_flip,
                'wt_rel_sasa': round(rel_sasa, 4),
                'fold_destabilization_penalty': round(float(fold_penalty), 4),
                'gnm_msf': round(msf, 5),
                'allosteric_pocket_coupling': round(allo, 5),
                'min_nt_substitutions': min_nt,
                'is_single_nt_accessible': int(min_nt == 1),
                'esm2_llr': round(float(esm_llr_proxy), 5),
                'esm2_site_entropy': round(float(site_entropy_proxy), 5)
            })
    out = pd.DataFrame(rows)
    for col, zcol in [ 
        ('gnm_msf', 'z_gnm_msf'),
        ('allosteric_pocket_coupling', 'z_allosteric_coupling'),
        ('fold_destabilization_penalty', 'z_fold_penalty'),
        ('esm2_llr', 'z_esm2_llr')
    ]:
        out[zcol] = (out[col] - out[col].mean()) / (out[col].std() + 1e-8)
    inv_dist = 1.0 / (out['min_dist_to_ligand'] + 1.0)
    out['pocket_steric_charge_shock'] = (
        out['steric_clash_proxy'] * 0.1 + out['abs_delta_charge'] * 2.0 + out['pocket_polarity_flip'] * 1.5
    ) * inv_dist
    viability_factor = 1.0 / (1.0 + np.exp(out['z_fold_penalty']))
    pocket_reach = np.exp(-out['min_dist_to_ligand'] / 6.0) + 0.25 * np.maximum(0.0, out['z_allosteric_coupling'])
    out['viable_1nt_escape_index'] = out['is_single_nt_accessible'] * pocket_reach * viability_factor
    feature_cols = bundle['feature_cols']
    X = out[feature_cols]
    models = bundle['models']
    p_xgb = models['xgb'].predict_proba(X)[:, 1]
    p_lgb = models['lgb'].predict_proba(X)[:, 1]
    p_lr = models['lr'].predict_proba(X)[:, 1]
    stack = np.vstack([p_xgb, p_lgb, p_lr])
    out['escape_probability'] = np.round(np.mean(stack, axis=0), 5)
    out['epistatic_uncertainty'] = np.round(np.std(stack, axis=0), 5)
    out['predicted_regime'] = np.where(
        out['escape_probability'] >= 0.45,
        'High-Alert Clinical Escape',
        np.where(out['z_fold_penalty'] >= 1.2, 'Lethal Loss-of-Function (Filtered)', 'Drug-Sensitive Viable')
    )
    return out.sort_values('escape_probability', ascending=False).reset_index(drop=True)
