import os
import json
import joblib
import numpy as np
import pandas as pd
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

def render_3d_escape_viewer(pdb_text: str, highlight_residues: list, ligand_resname: str, div_id: str = 'viewer_3d'):
    res_js = json.dumps([int(r) for r in highlight_residues[:12]])
    pdb_escaped = json.dumps(pdb_text)
    html = f"""
    <div id="{div_id}" style="height: 440px; width: 100%; position: relative; border: 1px solid #d0d7de; border-radius: 8px;"></div>
    <script src="https://3dmol.org"></script>
    <script>
      let viewer = $3Dmol.createViewer("{div_id}", {{backgroundColor: "white"}});
      let pdbData = {pdb_escaped};
      viewer.addModel(pdbData, "pdb");
      viewer.setStyle({{}}, {{cartoon: {{color: "#cbd5e1", opacity: 0.85}}}});
      viewer.setStyle({{resn: "{ligand_resname}"}}, {{stick: {{colorscheme: "greenCarbon", radius: 0.25}}}});
      let hotRes = {res_js};
      viewer.setStyle({{resi: hotRes}}, {{stick: {{color: "#e63946", radius: 0.2}}, cartoon: {{color: "#e63946"}}}});
      for (let r of hotRes) {{
          viewer.addResLabels({{resi: r, atom: "CA"}}, {{fontSize: 11, fontColor: "black", backgroundColor: "#ffe5ec", backgroundOpacity: 0.8}});
      }}
      viewer.zoomTo({{resn: "{ligand_resname}"}});
      viewer.render();
    </script>
    """
    components.html(html, height=455)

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
        'Core Scientific Innovation: Separates true clinical drug escape from lethal loss-of-function mutations '
        'by coupling 3D steric/electrostatic pocket shock, Gaussian Elastic Network allostery, '
        'evolutionary fitness preservation, and single-nucleotide genetic accessibility.'
    )

st.title('DrugEscapeDMS: Virtual Drug-Resistance Deep Mutational Scanning')
st.markdown(
    'Simulate complete L x 19 single-amino-acid drug-resistance landscapes in seconds, identifying '
    'viable clinical escape hotspots and scoring drug resilience before wet-lab synthesis.'
)

tab1, tab2, tab3, tab4 = st.tabs([
    '1. Cancer Benchmark Explorer',
    '2. Live Custom Target-Drug Simulator',
    '3. Adaptive Continual Learning Portal',
    '4. Methodology & Validation'
])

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
        render_3d_escape_viewer(pdb_str, top_hotspots, l_code, div_id='viewer_tab1')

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

with tab2:
    st.subheader('Run Live In Silico Drug-Resistance DMS on Any Protein-Ligand Complex')
    st.markdown('Fetch any crystal structure directly from RCSB PDB or upload a custom .pdb file (including docked poses) to generate a complete visual and quantitative resistance report.')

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
            render_3d_escape_viewer(live_pdb, live_hotspots, live_lig, div_id='viewer_tab2')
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

with tab3:
    st.subheader('Quality-Gated Continual Learning & Model Self-Calibration')
    st.markdown(
        'Researchers with newly validated wet-lab resistance variants can submit labeled feature tables (escape_label in {0,1}). '
        'Every submission passes through our 4-Stage Biophysical Quality Gate and Automated LOPO Regression Guard '
        'before updating the ensemble.'
    )
    comm_file = st.file_uploader('Upload Experimental Validation Table (.csv)', type=['csv'])
    if comm_file is not None:
        sub_comm_df = pd.read_csv(comm_file)
        st.write(f'Uploaded {len(sub_comm_df)} rows. Running Quality Gate verification...')
        clean_df, gate_rep = quality_gate_filter(sub_comm_df, bundle['feature_cols'])
        st.json(gate_rep)
        if len(clean_df) > 0 and st.button('Run Confidence-Weighted Incremental Update'):
            out_ckpt = os.path.join('/tmp', 'drugescape_adaptive_updated.joblib')
            res = incremental_adaptive_update(bench_df, clean_df, BUNDLE_PATH, out_ckpt)
            st.json(res)
            if res.get('status') == 'COMMITTED_NEW_VERSION' and os.path.exists(out_ckpt):
                with open(out_ckpt, 'rb') as f_ckpt:
                    st.download_button(
                        label='Download Updated Adaptive Model Checkpoint (.joblib)',
                        data=f_ckpt.read(),
                        file_name='drugescape_adaptive_v2_1.joblib'
                    )

with tab4:
    st.subheader('Architectural Summary & Leave-One-Protein-Out (LOPO) Validation')
    st.markdown("""
    * Dual-Constraint Formulation: Models the joint probability that a point mutation simultaneously (1) disrupts small-molecule drug binding via direct steric clash, electrostatic shift, or Gaussian Elastic Network (GNM) allosteric pocket perturbation, and (2) preserves native protein folding (FreeSASA burial constraints) and evolutionary function (ESM-2 masked marginal log-likelihoods), constrained by single-nucleotide genetic code accessibility.
    * Strict LOPO Cross-Validation Performance: Across 22,040 single-amino-acid variants in 4 unseen cancer kinase-drug systems (EGFR + Gefitinib, ABL1 + Imatinib, MAPK1 + Ulixertinib, BRAF + Vemurafenib), DrugEscape-Net v2.0 achieves Mean ROC-AUC = 0.9375 and Top-1% Enrichment Factor = 31.83x, outperforming 3D pocket proximity alone (AUC = 0.8464, EF@1% = 7.44x) and sequence-only evolutionary models (ESM-2 AUC = 0.4975).
    """)
    st.dataframe(pd.DataFrame(bundle['lopo_summary']), use_container_width=True)
