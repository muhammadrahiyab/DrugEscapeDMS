import os
import io
import json
import base64
import joblib
import py3Dmol
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import plotly.express as px
import streamlit.components.v1 as components

from inference_engine import fetch_pdb_from_rcsb, inspect_pdb_chains_and_ligands, run_live_dms_prediction
from adaptive_updater import quality_gate_filter, incremental_adaptive_update

st.set_page_config(
    page_title='DrugEscapeDMS | Dual-Constraint In Silico Resistance Simulator',
    page_icon='🧬',
    layout='wide',
    initial_sidebar_state='expanded'
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, 'assets')
BUNDLE_PATH = os.path.join(ASSETS_DIR, 'drugescape_adaptive_ensemble_v2.joblib')
BENCH_CSV_PATH = os.path.join(ASSETS_DIR, 'benchmark_labeled_dms_v4.csv')

@st.cache_resource
def load_model_bundle():
    return joblib.load(BUNDLE_PATH)

@st.cache_data
def load_benchmark_data():
    df = pd.read_csv(BENCH_CSV_PATH)
    bundle = load_model_bundle()
    X = df[bundle['feature_cols']]
    models = bundle['models']
    stack = np.vstack([
        models['xgb'].predict_proba(X)[:, 1],
        models['lgb'].predict_proba(X)[:, 1],
        models['lr'].predict_proba(X)[:, 1]
    ])
    df['escape_probability'] = np.round(np.mean(stack, axis=0), 5)
    df['epistatic_uncertainty'] = np.round(np.std(stack, axis=0), 5)
    return df

def render_3d_escape_viewer(pdb_text: str, highlight_residues: list, ligand_resname: str):
    hot_res = [int(r) for r in highlight_residues[:12]]
    view = py3Dmol.view(width=520, height=440)
    view.addModel(pdb_text, 'pdb')
    view.setStyle({}, {'cartoon': {'color': '#cbd5e1', 'opacity': 0.85}})
    view.setStyle({'resn': ligand_resname}, {'stick': {'colorscheme': 'greenCarbon', 'radius': 0.25}})
    if hot_res:
        view.setStyle({'resi': hot_res}, {'stick': {'color': '#e63946', 'radius': 0.22}, 'cartoon': {'color': '#e63946'}})
        for r in hot_res:
            view.addResLabels({'resi': r, 'atom': 'CA'}, {'fontSize': 11, 'fontColor': 'black', 'backgroundColor': '#ffe5ec', 'backgroundOpacity': 0.8})
    view.zoomTo({'resn': ligand_resname})
    components.html(view._make_html(), height=455)

def build_mutation_mechanistic_card(row: pd.Series, target_label: str) -> tuple[bytes, str]:
    prox_score = float(np.clip(np.exp(-row['min_dist_to_ligand'] / 6.0), 0.0, 1.0))
    steric_score = float(np.clip(row['steric_clash_proxy'] / 25.0, 0.0, 1.0))
    fold_keep = float(np.clip(1.0 / (1.0 + np.exp(row['z_fold_penalty'])), 0.0, 1.0))
    allo_score = float(np.clip((row['z_allosteric_coupling'] + 1.5) / 4.0, 0.0, 1.0))
    codon_score = float(row['is_single_nt_accessible'])

    pillars = [
        '3D Pocket Proximity',
        'Steric / Clash Shock',
        'Native Fold Viability',
        'GNM Allosteric Coupling',
        '1-nt Codon Accessibility'
    ]
    vals = [prox_score, steric_score, fold_keep, allo_score, codon_score]
    colors = ['#1b4965', '#e63946', '#2a9d8f', '#6a4c93', '#f4a261']

    fig, ax = plt.subplots(figsize=(6.8, 3.2), dpi=300)
    bars = ax.barh(pillars[::-1], vals[::-1], color=colors[::-1], edgecolor='black', linewidth=0.6)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel('Normalized Mechanistic Contribution (0 to 1)')
    ax.set_title(f"{target_label} | Variant {row['mutation']} (Escape Prob = {row['escape_probability']:.3f})", fontsize=10, fontweight='bold')
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.02, b.get_y() + b.get_height()/2, f'{w:.2f}', va='center', fontsize=8.5)
    ax.grid(True, axis='x', linestyle=':', alpha=0.4)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    reasons = []
    if row['min_dist_to_ligand'] <= 5.0:
        reasons.append(f"direct drug-pocket contact ({row['min_dist_to_ligand']:.2f} A)")
    else:
        reasons.append(f"distal/allosteric position ({row['min_dist_to_ligand']:.2f} A from ligand)")
    if row['steric_clash_proxy'] >= 10.0:
        reasons.append(f"strong steric occlusion ({row['steric_clash_proxy']:.1f})")
    if row['is_single_nt_accessible'] == 1:
        reasons.append("accessible via a single-nucleotide point mutation (1-nt)")
    else:
        reasons.append(f"requires {int(row['min_nt_substitutions'])} nucleotide substitutions")
    if fold_keep >= 0.5:
        reasons.append("preserves native protein fold stability")
    else:
        reasons.append("carries elevated core fold-destabilization penalty")

    verdict = f"Mechanistic Interpretation for {row['mutation']}: Characterized by " + ", ".join(reasons) + "."
    return buf.getvalue(), verdict

def persist_community_csv_to_github(new_clean_df: pd.DataFrame) -> tuple[bool, str]:
    token = st.secrets.get('GITHUB_TOKEN', None) if hasattr(st, 'secrets') else None
    if not token:
        return False, 'GITHUB_TOKEN not configured in Streamlit Secrets (session-only update active).'
    repo = 'muhammadrahiyab/DrugEscapeDMS'
    path = 'assets/community_verified_contributions.csv'
    api_url = f'https://github.com/{repo}/contents/{path}'
    headers = {'Authorization': f'token {token}', 'Accept': 'application/vnd.github.v3+json'}

    sha = None
    existing_df = pd.DataFrame()
    r = requests.get(api_url, headers=headers, timeout=20)
    if r.status_code == 200:
        payload = r.json()
        sha = payload.get('sha')
        raw_csv = base64.b64decode(payload['content']).decode('utf-8')
        existing_df = pd.read_csv(io.StringIO(raw_csv))

    merged = pd.concat([existing_df, new_clean_df], ignore_index=True).drop_duplicates(subset=['target_id', 'mutation'], keep='last')
    csv_bytes = merged.to_csv(index=False).encode('utf-8')
    b64_content = base64.b64encode(csv_bytes).decode('utf-8')

    commit_body = {
        'message': f'Adaptive continual learning update: +{len(new_clean_df)} quality-gated variants',
        'content': b64_content,
        'branch': 'main'
    }
    if sha:
        commit_body['sha'] = sha

    put_r = requests.put(api_url, headers=headers, json=commit_body, timeout=25)
    if put_r.status_code in (200, 201):
        return True, f'Persisted {len(merged)} verified community variants to GitHub ({path}).'
    return False, f'GitHub API returned HTTP {put_r.status_code}: {put_r.text[:160]}'

bundle = load_model_bundle()
bench_df = load_benchmark_data()

with st.sidebar:
    st.title('🧬 DrugEscapeDMS')
    st.caption('Dual-Constraint In Silico Drug-Resistance Deep Mutational Scanning')
    st.markdown('---')
    st.metric('Active Model Version', bundle.get('model_version', 'v2.0.0'))
    st.metric('Mean LOPO ROC-AUC', '0.9375', '+9.1% vs. 3D Proximity')
    st.metric('Top-1% Enrichment (EF@1%)', '31.83x', 'Over Random Selection')
    st.markdown('---')
    st.info(
        'Dual-Constraint Innovation: Separates true clinical drug escape from lethal loss-of-function mutations '
        'by coupling 3D steric/electrostatic pocket shock, Gaussian Elastic Network allostery, '
        'evolutionary fitness preservation, and single-nucleotide genetic accessibility.'
    )

st.title('DrugEscapeDMS: Virtual Drug-Resistance Deep Mutational Scanning')
st.markdown(
    'Simulate complete L x 19 single-amino-acid drug-resistance landscapes in seconds, inspect single-mutation '
    'mechanistic drivers, and compare drug resilience across targeted oncology inhibitors.'
)

tab1, tab2, tab3, tab4 = st.tabs([
    '1. Cancer Benchmark & Variant Explainer',
    '2. Live Custom Target-Drug Simulator',
    '3. Adaptive Continual Learning Portal',
    '4. Multi-Drug Resilience & Methodology'
])

# -------------------------------------------------------------------------
# TAB 1: BENCHMARK EXPLORER + SINGLE-MUTATION MECHANISTIC EXPLAINER
# -------------------------------------------------------------------------
with tab1:
    col_sel1, col_sel2, col_sel3 = st.columns([2, 1, 1])
    with col_sel1:
        selected_target = st.selectbox(
            'Select Validated Cancer Drug-Target Complex:',
            options=bench_df['target_id'].unique().tolist(),
            format_func=lambda x: x.replace('_', ' + ')
        )
    sub_df = bench_df[bench_df['target_id'] == selected_target].sort_values('escape_probability', ascending=False).copy()
    top1_cut = max(1, int(np.ceil(len(sub_df) * 0.01)))
    vuln_index = round(float(sub_df.head(top1_cut)['escape_probability'].mean() * 100), 1)

    with col_sel2:
        st.metric('Total Variants Screened', f"{len(sub_df):,}")
    with col_sel3:
        st.metric('Drug Escape Vulnerability Index', f"{vuln_index} / 100")

    c1, c2 = st.columns([1.35, 1.0])
    with c1:
        st.subheader('L x 19 Mutational Escape Landscape Heatmap')
        piv = sub_df.pivot(index='mut_aa', columns='resnum', values='escape_probability')
        fig_hm = px.imshow(
            piv,
            color_continuous_scale='RdYlBu_r',
            aspect='auto',
            labels=dict(x='Residue Position', y='Mutant Amino Acid', color='Escape Prob.')
        )
        fig_hm.update_layout(height=450, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_hm, use_container_width=True)

    with c2:
        st.subheader('3D Structural Escape Hotspots')
        pdb_map = {'EGFR_Gefitinib': ('2ITY', 'IRE'), 'ABL1_Imatinib': ('1IEP', 'STI'),
                   'MAPK1_Ulixertinib': ('6GDQ', 'EVK'), 'BRAF_Vemurafenib': ('3OG7', '032')}
        p_code, l_code = pdb_map[selected_target]
        with open(os.path.join(ASSETS_DIR, f'{p_code}.pdb'), 'r') as f:
            pdb_str = f.read()
        top_hotspots = sub_df.head(25)['resnum'].drop_duplicates().tolist()
        render_3d_escape_viewer(pdb_str, top_hotspots, l_code)
        
    st.markdown('---')
    st.subheader('Single-Mutation Mechanistic Driver Explainer')
    mut_choice = st.selectbox(
        'Inspect Biophysical & Evolutionary Drivers for Specific Mutation:',
        options=sub_df['mutation'].tolist(),
        index=0
    )
    chosen_row = sub_df[sub_df['mutation'] == mut_choice].iloc[0]
    card_png, verdict_txt = build_mutation_mechanistic_card(chosen_row, selected_target)
    mc1, mc2 = st.columns([1.25, 1.0])
    with mc1:
        st.image(card_png, use_container_width=True)
    with mc2:
        st.info(verdict_txt)
        st.metric('Predicted Escape Probability', f"{chosen_row['escape_probability']:.4f}", f"Uncertainty ±{chosen_row['epistatic_uncertainty']:.4f}")
        st.download_button(
            label=f'Download 300 DPI Mechanistic Card ({mut_choice}.png)',
            data=card_png,
            file_name=f'{selected_target}_{mut_choice}_mechanistic_300dpi.png',
            mime='image/png'
        )
        
    st.subheader('Top Ranked Predicted Clinical Escape Mutations')
    display_cols = [
        'mutation', 'escape_probability', 'epistatic_uncertainty', 'viable_1nt_escape_index',
        'min_dist_to_ligand', 'steric_clash_proxy', 'is_single_nt_accessible', 'esm2_llr', 'biophysical_regime'
    ]
    st.dataframe(sub_df[display_cols].head(30), use_container_width=True)
    st.download_button(
        label=f'Download Full {selected_target} Virtual DMS Matrix (CSV)',
        data=sub_df.to_csv(index=False).encode('utf-8'),
        file_name=f'{selected_target}_DrugEscapeDMS_full.csv',
        mime='text/csv'
    )

# -------------------------------------------------------------------------
# TAB 2: LIVE CUSTOM PDB + DRUG SIMULATOR
# -------------------------------------------------------------------------
with tab2:
    st.subheader('Run Live In Silico Drug-Resistance DMS on Any Protein-Ligand Complex')
    st.caption('Note: Live custom uploads execute fast CPU biophysical + BLOSUM62/FreeSASA evolutionary approximation (<10s) alongside the full 3-model ML ensemble.')
    src_mode = st.radio('Structure Input Source:', ['Fetch by RCSB PDB ID', 'Upload Custom .PDB File'], horizontal=True)
    custom_pdb_text = None
    default_label = 'Custom_Target'
    
    if src_mode == 'Fetch by RCSB PDB ID':
        pdb_query = st.text_input('Enter 4-character RCSB PDB ID (e.g., 4HJO, 1M17, 3PP0):', value='4HJO')
        if st.button('Load PDB Structure'):
            try:
                custom_pdb_text = fetch_pdb_from_rcsb(pdb_query)
                st.session_state['loaded_pdb'] = custom_pdb_text
                st.session_state['loaded_label'] = pdb_query.upper()
                st.success(f'Loaded {pdb_query.upper()} from RCSB PDB!')
            except Exception as e:
                st.error(f'Could not fetch PDB {pdb_query}: {e}')
        custom_pdb_text = st.session_state.get('loaded_pdb', None)
        default_label = st.session_state.get('loaded_label', 'Custom_Target')
    else:
        up_file = st.file_uploader('Upload Protein-Ligand Complex (.pdb)', type=['pdb'])
        if up_file is not None:
            custom_pdb_text = up_file.read().decode('utf-8', errors='ignore')
            default_label = up_file.name.replace('.pdb', '')
            
    if custom_pdb_text:
        meta = inspect_pdb_chains_and_ligands(custom_pdb_text)
        if not meta['chains'] or not meta['ligands']:
            st.warning('No valid protein chain + organic ligand (>= 8 heavy atoms) detected in this PDB.')
        else:
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                sel_chain = st.selectbox('Protein Chain ID:', meta['chains'])
            with col_b:
                lig_options = [l['resname'] for l in meta['ligands'] if l['chain'] == sel_chain] or [l['resname'] for l in meta['ligands']]
                sel_lig = st.selectbox('Bound Drug Ligand Code:', list(dict.fromkeys(lig_options)))
            with col_c:
                run_name = st.text_input('Run Label:', value=f'{default_label}_{sel_lig}')
                
            if st.button('Simulate Full L x 19 Resistance Landscape', type='primary'):
                with st.spinner('Computing FreeSASA burial, 3D steric/electrostatic shock, GNM allostery & ML ensemble...'):
                    try:
                        live_df = run_live_dms_prediction(custom_pdb_text, run_name, sel_chain, sel_lig, bundle)
                        st.session_state['live_results'] = live_df
                        st.session_state['live_pdb'] = custom_pdb_text
                        st.session_state['live_lig'] = sel_lig
                        st.session_state['live_name'] = run_name
                    except Exception as err:
                        st.error(f'Simulation error: {err}')
                        
    if 'live_results' in st.session_state:
        live_df = st.session_state['live_results']
        live_pdb = st.session_state['live_pdb']
        live_lig = st.session_state['live_lig']
        live_name = st.session_state['live_name']
        
        top1_c = max(1, int(np.ceil(len(live_df) * 0.01)))
        cust_vuln = round(float(live_df.head(top1_c)['escape_probability'].mean() * 100), 1)
        high_alert_cnt = int((live_df['predicted_regime'] == 'High-Alert Clinical Escape').sum())
        
        m1, m2, m3 = st.columns(3)
        m1.metric('Variants Simulated', f"{len(live_df):,}")
        m2.metric('Drug Escape Vulnerability Index', f"{cust_vuln} / 100")
        m3.metric('High-Alert Escape Variants', f"{high_alert_cnt}")
        
        lc1, lc2 = st.columns([1.35, 1.0])
        with lc1:
            st.subheader(f'Custom L x 19 Escape Heatmap ({live_name})')
            piv_live = live_df.pivot(index='mut_aa', columns='resnum', values='escape_probability')
            fig_live_hm = px.imshow(
                piv_live,
                color_continuous_scale='RdYlBu_r',
                aspect='auto',
                labels=dict(x='Residue Position', y='Mutant Amino Acid', color='Escape Prob.')
            )
            fig_live_hm.update_layout(height=440, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_live_hm, use_container_width=True)
            
        with lc2:
            st.subheader('3D Structural Escape Hotspots')
            live_hotspots = live_df.head(25)['resnum'].drop_duplicates().tolist()
            render_3d_escape_viewer(live_pdb, live_hotspots, live_lig)
            
        rc1, rc2 = st.columns([1.4, 1.0])
        with rc1:
            st.subheader('Per-Residue Mean Escape Vulnerability Profile')
            res_prof = live_df.groupby('resnum', as_index=False)['escape_probability'].mean()
            fig_prof = px.bar(
                res_prof, x='resnum', y='escape_probability',
                labels={'resnum': 'Residue Position', 'escape_probability': 'Mean Escape Probability'},
                color='escape_probability', color_continuous_scale='Reds'
            )
            fig_prof.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_prof, use_container_width=True)
            
        with rc2:
            st.subheader('Biophysical Regime Distribution')
            reg_counts = live_df['predicted_regime'].value_counts().reset_index()
            reg_counts.columns = ['Regime', 'Count']
            fig_pie = px.pie(
                reg_counts, names='Regime', values='Count', hole=0.42,
                color='Regime',
                color_discrete_map={
                    'High-Alert Clinical Escape': '#e63946',
                    'Drug-Sensitive Viable': '#457b9d',
                    'Lethal Loss-of-Function (Filtered)': '#adb5bd'
                }
            )
            fig_pie.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)
            
        st.subheader('Custom Single-Mutation Mechanistic Explainer')
        cust_mut = st.selectbox('Select Custom Variant to Explain:', options=live_df['mutation'].tolist(), index=0)
        cust_row = live_df[live_df['mutation'] == cust_mut].iloc[0]
        c_png, c_verdict = build_mutation_mechanistic_card(cust_row, live_name)
        cc1, cc2 = st.columns([1.25, 1.0])
        with cc1:
            st.image(c_png, use_container_width=True)
        with cc2:
            st.info(c_verdict)
            st.download_button(
                label=f'Download 300 DPI Card ({cust_mut}.png)',
                data=c_png,
                file_name=f'{live_name}_{cust_mut}_300dpi.png',
                mime='image/png'
            )
            
        st.subheader('Top Ranked Custom Escape Mutations')
        st.dataframe(
            live_df[['mutation', 'escape_probability', 'epistatic_uncertainty', 'min_dist_to_ligand',
                     'steric_clash_proxy', 'is_single_nt_accessible', 'predicted_regime']].head(30),
            use_container_width=True
        )
        st.download_button(
            label=f'Download Full {live_name} Virtual DMS Predictions (CSV)',
            data=live_df.to_csv(index=False).encode('utf-8'),
            file_name=f'{live_name}_DrugEscapeDMS_results.csv',
            mime='text/csv'
        )

# -------------------------------------------------------------------------
# TAB 3: ADAPTIVE CONTINUAL LEARNING PORTAL
# -------------------------------------------------------------------------
with tab3:
    st.subheader('Quality-Gated Continual Learning & Model Self-Calibration')
    st.markdown(
        'Researchers with newly validated wet-lab resistance variants can submit labeled feature tables (escape_label in {0, 1}). '
        'Every submission passes through our 4-Stage Biophysical Quality Gate and 99% LOPO Regression Guard '
        'before updating the ensemble.'
    )
    sample_template = bench_df[bundle['feature_cols'] + ['target_id', 'mutation', 'wt_aa', 'mut_aa', 'escape_label']].head(10)
    st.download_button(
        label='Download Community Submission Template (CSV)',
        data=sample_template.to_csv(index=False).encode('utf-8'),
        file_name='DrugEscapeDMS_Community_Submission_Template.csv',
        mime='text/csv'
    )
    comm_file = st.file_uploader('Upload Experimental Validation Table (.csv)', type=['csv'])
    if comm_file is not None:
        sub_comm_df = pd.read_csv(comm_file)
        st.write(f'Uploaded {len(sub_comm_df)} rows. Running Quality Gate verification...')
        clean_df, gate_rep = quality_gate_filter(sub_comm_df, bundle['feature_cols'])
        st.json(gate_rep)
        if len(clean_df) > 0 and st.button('Run Confidence-Weighted Incremental Update', type='primary'):
            out_ckpt = os.path.join('/tmp', 'drugescape_adaptive_updated.joblib')
            res = incremental_adaptive_update(bench_df, clean_df, BUNDLE_PATH, out_ckpt)
            st.json(res)
            if res.get('status') == 'COMMITTED_NEW_VERSION':
                ok_gh, gh_msg = persist_community_csv_to_github(clean_df)
                if ok_gh:
                    st.success(gh_msg)
                else:
                    st.warning(gh_msg)
                if os.path.exists(out_ckpt):
                    with open(out_ckpt, 'rb') as f_ckpt:
                        st.download_button(
                            label='Download Updated Adaptive Model Checkpoint (.joblib)',
                            data=f_ckpt.read(),
                            file_name='drugescape_adaptive_v2_1.joblib'
                        )

# -------------------------------------------------------------------------
# TAB 4: MULTI-DRUG RESILIENCE COMPARATOR & METHODOLOGY
# -------------------------------------------------------------------------
with tab4:
    st.subheader('Cross-Inhibitor Resistance Resilience Comparison')
    comp_rows = []
    for tid, grp in bench_df.groupby('target_id', sort=False):
        s_grp = grp.sort_values('escape_probability', ascending=False)
        k1 = max(1, int(np.ceil(len(s_grp) * 0.01)))
        v_idx = round(float(s_grp.head(k1)['escape_probability'].mean() * 100), 2)
        n_high = int((s_grp['escape_probability'] >= 0.45).sum())
        comp_rows.append({
            'Target_Drug_System': tid.replace('_', ' + '),
            'Variants_Evaluated': len(s_grp),
            'Vulnerability_Index_0_100': v_idx,
            'High_Alert_Escape_Variants': n_high,
            'Mean_Escape_Probability': round(float(s_grp['escape_probability'].mean()), 5)
        })
    comp_df = pd.DataFrame(comp_rows)
    
    cc_left, cc_right = st.columns([1.2, 1.0])
    with cc_left:
        fig_comp = px.bar(
            comp_df, x='Target_Drug_System', y='Vulnerability_Index_0_100',
            color='Vulnerability_Index_0_100', color_continuous_scale='Tealrose',
            text='Vulnerability_Index_0_100',
            labels={'Target_Drug_System': 'Cancer Target + Inhibitor', 'Vulnerability_Index_0_100': 'Escape Vulnerability Index (0-100)'},
            title='Resistance Vulnerability Comparison Across Clinical Inhibitors'
        )
        fig_comp.update_layout(height=360)
        st.plotly_chart(fig_comp, use_container_width=True)
    with cc_right:
        st.dataframe(comp_df, use_container_width=True)
        
    st.markdown('---')
    st.subheader('Architectural Summary & Leave-One-Protein-Out (LOPO) Validation')
    st.markdown("""
    * Dual-Constraint Formulation: Models the joint probability that a point mutation simultaneously (1) disrupts small-molecule drug binding via direct steric clash, electrostatic shift, or Gaussian Elastic Network (GNM) allosteric pocket perturbation, and (2) preserves native protein folding (FreeSASA burial constraints) and evolutionary function (ESM-2 masked marginal log-likelihoods), constrained by single-nucleotide genetic code accessibility.
    * Strict LOPO Cross-Validation Performance: Across 22,040 single-amino-acid variants in 4 unseen cancer kinase-drug systems (EGFR + Gefitinib, ABL1 + Imatinib, MAPK1 + Ulixertinib, BRAF + Vemurafenib), DrugEscape-Net v2.0 achieves Mean ROC-AUC = 0.9375 and Top-1% Enrichment Factor = 31.83x, outperforming 3D pocket proximity alone (AUC = 0.8464, EF@1% = 7.44x) and sequence-only evolutionary models (ESM-2 AUC = 0.4975).
    """)
    st.dataframe(pd.DataFrame(bundle['lopo_summary']), use_container_width=True)
