import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import streamlit.components.v1 as components

from inference_engine import fetch_pdb_from_rcsb, inspect_pdb_chains_and_ligands, run_live_dms_prediction
from adaptive_updater import quality_gate_filter, incremental_adaptive_update
from home_tab import render_home_tab
from ui_components import (
    render_interactive_3d_viewer,
    build_scientific_heatmap_plotly,
    generate_900dpi_heatmap_png,
    generate_900dpi_profile_png,
    generate_900dpi_regime_png,
    build_mutation_mechanistic_card_900dpi,
    generate_900dpi_multidrug_png,
    render_professional_escape_table,
    persist_community_csv_to_github
)

st.set_page_config(
    page_title='DrugEscapeDMS | Virtual Drug Resistance Deep Mutational Scanning',
    page_icon='💊',
    layout='wide',
    initial_sidebar_state='collapsed'
)

st.markdown("""
<style>
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }
    .block-container {
        padding-top: 2.2rem !important;
        padding-left: 2.8rem !important;
        padding-right: 2.8rem !important;
        max-width: 100% !important;
    }
    .top-brand-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 0.75rem;
        margin-bottom: 0.4rem;
        border-bottom: 1px solid #e2e8f0;
    }
    .top-brand-title { display: inline-flex; align-items: center; gap: 8px; font-size: 1.28rem; font-weight: 800; color: #0f172a; letter-spacing: -0.02em; line-height: 1.5; padding: 4px 0; overflow: visible; }
    .top-brand-meta {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748b;
    }
    .editorial-kicker {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #0f766e;
        margin-bottom: 0.5rem;
    }
    .editorial-h1 {
        font-size: 2.35rem;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.03em;
        line-height: 1.15;
        margin: 0 0 0.85rem 0;
    }
    .editorial-lead {
        font-size: 1.03rem;
        color: #334155;
        line-height: 1.65;
        margin: 0 0 1.1rem 0;
    }
    .editorial-meta-line {
        font-size: 0.84rem;
        color: #64748b;
        padding-top: 0.8rem;
        border-top: 1px solid #e2e8f0;
    }
    .editorial-sec-title {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748b;
        margin: 1.8rem 0 0.9rem 0;
        padding-bottom: 0.45rem;
        border-bottom: 1px solid #e2e8f0;
    }
    .mod-item {
        padding: 0.25rem 0.6rem 0.25rem 0;
    }
    .mod-num {
        font-size: 0.78rem;
        font-weight: 700;
        color: #0f766e;
        letter-spacing: 0.06em;
        margin-bottom: 0.25rem;
    }
    .mod-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 0.4rem 0;
    }
    .mod-desc {
        font-size: 0.92rem;
        color: #475569;
        line-height: 1.6;
        margin: 0;
    }
    .stat-strip {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        border-top: 1px solid #e2e8f0;
        border-bottom: 1px solid #e2e8f0;
        padding: 1.25rem 0;
        margin: 0.6rem 0 1.4rem 0;
    }
    .stat-cell {
        padding: 0 1.2rem;
        border-right: 1px solid #e2e8f0;
    }
    .stat-cell:first-child { padding-left: 0; }
    .stat-cell:last-child { border-right: none; }
    .stat-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        margin-bottom: 0.3rem;
    }
    .stat-val {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0f172a;
        letter-spacing: -0.02em;
        line-height: 1.1;
    }
    .stat-note {
        font-size: 0.82rem;
        color: #0f766e;
        font-weight: 500;
        margin-top: 0.3rem;
    }
    .principle-block {
        border-left: 3px solid #0f766e;
        padding: 0.35rem 0 0.35rem 1.1rem;
        margin-top: 0.6rem;
        color: #334155;
        font-size: 0.94rem;
        line-height: 1.65;
    }
    .section-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0f766e;
        padding: 0.9rem 1.2rem;
        border-radius: 8px;
        margin-bottom: 1.0rem;
        color: #1e293b;
        font-size: 0.94rem;
        line-height: 1.5;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 0.85rem 1.0rem;
        border-radius: 10px;
    }
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.93rem !important;
    }

    .editorial-sec-title { font-size: 1.08rem !important; font-weight: 700 !important; text-transform: none !important; letter-spacing: -0.01em !important; color: #0f172a !important; margin: 1.9rem 0 0.95rem 0 !important; padding-bottom: 0.45rem !important; border-bottom: 1.5px solid #cbd5e1 !important; }
    .stat-label { font-size: 0.88rem !important; font-weight: 600 !important; text-transform: none !important; letter-spacing: 0 !important; color: #0f172a !important; margin-bottom: 0.35rem !important; }

    
    
    div[data-testid="stTabs"] [role="tablist"],
    div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
        background-color: #000000 !important;
        padding: 10px 16px !important;
        border-radius: 10px !important;
        gap: 12px !important;
        border: none !important;
        margin-bottom: 1.15rem !important;
    }
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] [data-baseweb="tab-border"] {
        display: none !important;
        height: 0 !important;
        background: transparent !important;
    }
    div[data-testid="stTabs"] button[role="tab"],
    div[data-testid="stTabs"] button[data-baseweb="tab"] {
        background-color: transparent !important;
        color: #ffffff !important;
        border: 1px solid transparent !important;
        border-radius: 7px !important;
        padding: 0.45rem 1.15rem !important;
        transition: background-color 0.18s ease !important;
    }
    div[data-testid="stTabs"] button[role="tab"] div,
    div[data-testid="stTabs"] button[role="tab"] p,
    div[data-testid="stTabs"] button[role="tab"] span,
    div[data-testid="stTabs"] button[data-baseweb="tab"] [data-testid="stMarkdownContainer"] p {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 0.96rem !important;
        letter-spacing: 0.01em !important;
    }
    div[data-testid="stTabs"] button[role="tab"]:hover,
    div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
        background-color: rgba(255, 255, 255, 0.16) !important;
    }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #0f766e !important;
        border: 1px solid #14b8a6 !important;
    }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] div,
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p,
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] span,
    div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] [data-testid="stMarkdownContainer"] p {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 700 !important;
    }

    html body .stApp div[data-testid="stTabs"] [role="tablist"],
    html body .stApp .stTabs [data-baseweb="tab-list"] {
        background-color: #000000 !important;
        padding: 10px 16px !important;
        border-radius: 10px !important;
        gap: 12px !important;
        border: none !important;
        margin-bottom: 1.15rem !important;
    }
    html body .stApp div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
    html body .stApp div[data-testid="stTabs"] [data-baseweb="tab-border"],
    html body .stApp .stTabs [data-baseweb="tab-highlight"],
    html body .stApp .stTabs [data-baseweb="tab-border"] {
        display: none !important;
        height: 0px !important;
        background: transparent !important;
    }
    html body .stApp div[data-testid="stTabs"] button[role="tab"],
    html body .stApp .stTabs button[data-baseweb="tab"] {
        background-color: transparent !important;
        color: #ffffff !important;
        border: 1px solid transparent !important;
        border-radius: 7px !important;
        padding: 0.45rem 1.15rem !important;
        transition: background-color 0.18s ease !important;
    }
    html body .stApp div[data-testid="stTabs"] button[role="tab"] p,
    html body .stApp div[data-testid="stTabs"] button[role="tab"] span,
    html body .stApp div[data-testid="stTabs"] button[role="tab"] div,
    html body .stApp .stTabs button[data-baseweb="tab"] p,
    html body .stApp .stTabs button[data-baseweb="tab"] span,
    html body .stApp .stTabs button[data-baseweb="tab"] div {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 0.96rem !important;
        letter-spacing: 0.01em !important;
    }
    html body .stApp div[data-testid="stTabs"] button[role="tab"]:hover,
    html body .stApp .stTabs button[data-baseweb="tab"]:hover {
        background-color: rgba(255, 255, 255, 0.16) !important;
    }
    html body .stApp div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
    html body .stApp .stTabs button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #0f766e !important;
        border: 1px solid #14b8a6 !important;
    }
    html body .stApp div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p,
    html body .stApp div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] span,
    html body .stApp div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] div,
    html body .stApp .stTabs button[data-baseweb="tab"][aria-selected="true"] p,
    html body .stApp .stTabs button[data-baseweb="tab"][aria-selected="true"] span,
    html body .stApp .stTabs button[data-baseweb="tab"][aria-selected="true"] div {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 700 !important;
    }

    /* Solid Black Navigation Bar with Bold White Text */
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        background-color: #000000 !important;
        padding: 10px 16px !important;
        border-radius: 10px !important;
        display: flex !important;
        flex-wrap: wrap !important;
        gap: 10px !important;
        align-items: center !important;
        margin-bottom: 1.2rem !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.14) !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label {
        background-color: transparent !important;
        padding: 7px 16px !important;
        border-radius: 7px !important;
        margin: 0 !important;
        cursor: pointer !important;
        border: 1px solid transparent !important;
        transition: background-color 0.18s ease !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label p,
    div[data-testid="stRadio"] > div[role="radiogroup"] > label span,
    div[data-testid="stRadio"] > div[role="radiogroup"] > label div {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 0.96rem !important;
        letter-spacing: 0.01em !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
        background-color: rgba(255, 255, 255, 0.16) !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        background-color: #0f766e !important;
        border: 1px solid #14b8a6 !important;
    }
</style>
""", unsafe_allow_html=True)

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
    if 'predicted_regime' not in df.columns:
        df['predicted_regime'] = np.where(
            df['escape_probability'] >= 0.45,
            'High-Alert Clinical Escape',
            np.where(df['z_fold_penalty'] >= 1.2, 'Lethal Loss-of-Function (Filtered)', 'Drug-Sensitive Viable')
        )
    return df

bundle = load_model_bundle()
bench_df = load_benchmark_data()

st.markdown("""
<div class="top-brand-bar">
  <div class="top-brand-title"><span style="font-size:1.42rem;line-height:1.4;display:inline-block;">💊</span><span>DrugEscapeDMS</span></div>
  <div class="top-brand-meta">Virtual Drug Resistance Deep Mutational Scanning &middot; v2.3.0</div>
</div>
""", unsafe_allow_html=True)

nav_choice = st.radio(
    'Navigation',
    [
        'Home',
        'Variant Explorer',
        'Custom Simulator',
        'Adaptive Learning',
        'Multi-Drug Comparison',
        'Methodology'
    ],
    horizontal=True,
    label_visibility='collapsed',
    key='main_top_nav'
)

if nav_choice == 'Home':
    render_home_tab(bench_df)

elif nav_choice == 'Variant Explorer':
    st.markdown('Variant Explorer: Explore gold-standard oncology kinase-inhibitor landscapes with full ESM-2 evolutionary log-likelihoods, biochemically grouped heatmaps, interactive 3D structure exports, and single-variant mechanistic diagnostics.', unsafe_allow_html=True)
    col_sel1, col_sel2, col_sel3, col_sel4 = st.columns([1.8, 1.1, 1.0, 1.0])
    with col_sel1:
        selected_target = st.selectbox(
            'Validated Oncology Target-Drug Complex:',
            options=bench_df['target_id'].unique().tolist(),
            format_func=lambda x: x.replace('_', ' + ')
        )
    with col_sel2:
        hm_scope_t1 = st.selectbox(
            'Heatmap Residue Window:',
            options=[35, 55, 80, 0],
            index=0,
            format_func=lambda v: f'Top {v} Escape Hotspot Positions' if v > 0 else 'Full Resolved Domain (All Positions)'
        )
    sub_df = bench_df[bench_df['target_id'] == selected_target].sort_values('escape_probability', ascending=False).copy()
    top1_cut = max(1, int(np.ceil(len(sub_df) * 0.01)))
    vuln_index = round(float(sub_df.head(top1_cut)['escape_probability'].mean() * 100), 1)
    high_cnt_t1 = int((sub_df['escape_probability'] >= 0.45).sum())
    with col_sel3:
        st.metric('Mutational Space Screened', f"{len(sub_df):,}")
    with col_sel4:
        st.metric('Escape Vulnerability Index', f"{vuln_index} / 100", f"{high_cnt_t1} High-Alert")
    c1, c2 = st.columns([1.28, 1.0])
    with c1:
        fig_hm1, piv1 = build_scientific_heatmap_plotly(
            sub_df,
            title_label=f"{selected_target.replace('_', ' + ')} | Biochemically Grouped Escape Landscape",
            top_n_positions=hm_scope_t1
        )
        st.plotly_chart(fig_hm1, use_container_width=True)
        hm1_png = generate_900dpi_heatmap_png(piv1.values, piv1.columns.tolist(), piv1.index.tolist(), selected_target.replace('_', ' + '))
        st.download_button(
            label='Export Escape Heatmap (900 DPI PNG)',
            data=hm1_png,
            file_name=f'{selected_target}_Escape_Heatmap_900dpi.png',
            mime='image/png',
            key='dl_hm_t1'
        )
    with c2:
        pdb_map = {
            'EGFR_Gefitinib': ('2ITY', 'IRE'),
            'ABL1_Imatinib': ('1IEP', 'STI'),
            'MAPK1_Ulixertinib': ('6GDQ', 'EVK'),
            'BRAF_Vemurafenib': ('3OG7', '032')
        }
        p_code, l_code = pdb_map[selected_target]
        with open(os.path.join(ASSETS_DIR, f'{p_code}.pdb'), 'r') as f:
            pdb_str = f.read()
        top_hotspots = sub_df.head(25)['resnum'].drop_duplicates().tolist()
        render_interactive_3d_viewer(pdb_str, top_hotspots, l_code, selected_target, viewer_key='v3d_tab1')
    p_col1, p_col2 = st.columns([1.35, 1.0])
    with p_col1:
        res_grp1 = sub_df.groupby('resnum', as_index=False).agg(
            mean_prob=('escape_probability', 'mean'),
            max_prob=('escape_probability', 'max')
        ).sort_values('resnum')
        fig_p1 = px.area(
            res_grp1, x='resnum', y='mean_prob',
            title='Per-Residue Mean Escape Vulnerability Profile',
            labels={'resnum': 'Residue Sequence Position', 'mean_prob': 'Mean Escape Probability'}
        )
        fig_p1.update_traces(line_color='#1d4ed8', fillcolor='rgba(59, 130, 246, 0.25)')
        fig_p1.update_layout(height=330, margin=dict(l=10, r=10, t=38, b=10))
        st.plotly_chart(fig_p1, use_container_width=True)
        prof1_png = generate_900dpi_profile_png(
            res_grp1['resnum'].tolist(), res_grp1['mean_prob'].tolist(), res_grp1['max_prob'].tolist(), selected_target
        )
        st.download_button(
            label='Export Vulnerability Profile (900 DPI PNG)',
            data=prof1_png,
            file_name=f'{selected_target}_Residue_Profile_900dpi.png',
            mime='image/png',
            key='dl_prof_t1'
        )
    with p_col2:
        reg1 = sub_df['biophysical_regime'].value_counts().reset_index()
        reg1.columns = ['Regime', 'Count']
        fig_r1 = px.pie(
            reg1, names='Regime', values='Count', hole=0.45,
            title='Biophysical Mutational Regime Breakdown',
            color='Regime',
            color_discrete_map={
                'True_Functional_Escape': '#e11d48',
                'Drug_Sensitive_Viable': '#2563eb',
                'Lethal_Loss_of_Function': '#94a3b8'
            }
        )
        fig_r1.update_layout(height=330, margin=dict(l=10, r=10, t=38, b=10))
        st.plotly_chart(fig_r1, use_container_width=True)
        reg1_png = generate_900dpi_regime_png(reg1['Regime'].tolist(), reg1['Count'].tolist(), selected_target)
        st.download_button(
            label='Export Regime Distribution (900 DPI PNG)',
            data=reg1_png,
            file_name=f'{selected_target}_Regime_Distribution_900dpi.png',
            mime='image/png',
            key='dl_reg_t1'
        )
    st.markdown('---')
    st.subheader('Single-Variant Mechanistic Biomarker Explainer')
    mut_choice = st.selectbox(
        'Select Any Variant to Inspect Its 5-Pillar Biophysical & Evolutionary Fingerprint:',
        options=sub_df['mutation'].tolist(),
        index=0,
        key='mut_sel_t1'
    )
    chosen_row = sub_df[sub_df['mutation'] == mut_choice].iloc[0]
    card_png, verdict_txt = build_mutation_mechanistic_card_900dpi(chosen_row, selected_target)
    mc1, mc2 = st.columns([1.25, 1.0])
    with mc1:
        st.image(card_png, use_container_width=True)
    with mc2:
        st.info(verdict_txt)
        m_a, m_b = st.columns(2)
        m_a.metric('Escape Probability', f"{chosen_row['escape_probability']:.4f}")
        m_b.metric('Ensemble Uncertainty (+/-SD)', f"+/-{chosen_row['epistatic_uncertainty']:.4f}")
    st.download_button(
        label=f'Export {mut_choice} Mechanistic Card (900 DPI PNG)',
        data=card_png,
        file_name=f'{selected_target}_{mut_choice}_Mechanistic_900dpi.png',
        mime='image/png',
        key='dl_card_t1'
    )
    st.markdown('---')
    st.subheader('Top-Ranked Predicted Clinical Escape Mutations')
    render_professional_escape_table(sub_df, top_k=30)
    st.download_button(
        label=f'Download Complete {selected_target} Virtual DMS Matrix (CSV)',
        data=sub_df.to_csv(index=False).encode('utf-8'),
        file_name=f'{selected_target}_DrugEscapeDMS_Full_Matrix.csv',
        mime='text/csv',
        key='dl_csv_t1'
    )

elif nav_choice == 'Custom Simulator':
    st.markdown('Custom Simulator: Fetch any co-crystal structure from RCSB PDB or upload your own docked protein-ligand .pdb complex to compute a complete L &times; 19 virtual DMS resistance landscape with 900 DPI publication figures and exact-pose 900 DPI 3D structural exports.', unsafe_allow_html=True)
    src_mode = st.radio('Select Structure Input Method:', ['Fetch Directly by RCSB PDB ID', 'Upload Custom Protein-Ligand (.pdb)'], horizontal=True)
    custom_pdb_text = None
    default_label = 'Custom_Complex'
    if src_mode == 'Fetch Directly by RCSB PDB ID':
        c_in1, c_in2 = st.columns([2, 1])
        with c_in1:
            pdb_query = st.text_input('Enter 4-Character RCSB PDB ID (e.g., 4HJO for EGFR+Erlotinib, 3PP0, 1M17):', value='4HJO')
        with c_in2:
            st.write('')
            st.write('')
            if st.button('Fetch Structure from RCSB', use_container_width=True):
                try:
                    fetched = fetch_pdb_from_rcsb(pdb_query)
                    st.session_state['loaded_pdb'] = fetched
                    st.session_state['loaded_label'] = pdb_query.strip().upper()
                    st.success(f'Successfully retrieved {pdb_query.strip().upper()} from RCSB PDB!')
                except Exception as e:
                    st.error(f'Failed to retrieve PDB {pdb_query}: {e}')
        custom_pdb_text = st.session_state.get('loaded_pdb', None)
        default_label = st.session_state.get('loaded_label', 'Custom_Complex')
    else: 
        up_file = st.file_uploader('Upload Co-Crystal or Docked Protein-Ligand Structure (.pdb)', type=['pdb'])
        if up_file is not None:
            custom_pdb_text = up_file.read().decode('utf-8', errors='ignore')
            default_label = up_file.name.replace('.pdb', '')
    if custom_pdb_text:
        meta = inspect_pdb_chains_and_ligands(custom_pdb_text)
        if not meta['chains'] or not meta['ligands']:
            st.warning('No valid protein chain paired with a drug-like HETATM ligand (>= 8 heavy atoms) was detected in this PDB file.')
        else:
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                sel_chain = st.selectbox('Target Protein Chain ID:', meta['chains'])
            with col_b:
                lig_options = [l['resname'] for l in meta['ligands'] if l['chain'] == sel_chain] or [l['resname'] for l in meta['ligands']]
                sel_lig = st.selectbox('Bound Drug / Inhibitor Code:', list(dict.fromkeys(lig_options)))
            with col_c:
                run_name = st.text_input('Analysis Job Identifier:', value=f'{default_label}_{sel_lig}')
            if st.button('Run Complete L x 19 Virtual DMS Simulation', type='primary', use_container_width=True):
                with st.spinner('Executing FreeSASA core burial, 3D steric/electrostatic shock, Gaussian Elastic Network allostery & ML ensemble...'):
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
        one_nt_high = int(((live_df['predicted_regime'] == 'High-Alert Clinical Escape') & (live_df['is_single_nt_accessible'] == 1)).sum())
        st.markdown('---')
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Variants Simulated', f"{len(live_df):,}")
        m2.metric('Drug Escape Vulnerability Index', f"{cust_vuln} / 100")
        m3.metric('High-Alert Escape Variants', f"{high_alert_cnt}")
        m4.metric('1-nt Accessible High-Alert', f"{one_nt_high}")
        hm_scope_t2 = st.selectbox(
            'Custom Heatmap Display Scope:',
            options=[35, 55, 80, 0],
            index=0,
            format_func=lambda v: f'Top {v} Most Vulnerable Residue Positions (Clear & Readable)' if v > 0 else 'Entire Protein Chain (All Positions)',
            key='hm_scope_live'
        )
        lc1, lc2 = st.columns([1.28, 1.0])
        with lc1:
            fig_live_hm, piv_live = build_scientific_heatmap_plotly(
                live_df,
                title_label=f'{live_name} | Custom Biochemically Grouped Escape Heatmap',
                top_n_positions=hm_scope_t2
            )
            st.plotly_chart(fig_live_hm, use_container_width=True)
            live_hm_png = generate_900dpi_heatmap_png(piv_live.values, piv_live.columns.tolist(), piv_live.index.tolist(), live_name)
            st.download_button(
                label='Export Custom Escape Heatmap (900 DPI PNG)',
                data=live_hm_png,
                file_name=f'{live_name}_Custom_Escape_Heatmap_900dpi.png',
                mime='image/png',
                key='dl_hm_t2'
            )
        with lc2:
            live_hotspots = live_df.head(25)['resnum'].drop_duplicates().tolist()
            render_interactive_3d_viewer(live_pdb, live_hotspots, live_lig, live_name, viewer_key='v3d_tab2')
        rc1, rc2 = st.columns([1.35, 1.0])
        with rc1:
            res_prof = live_df.groupby('resnum', as_index=False).agg(
                mean_prob=('escape_probability', 'mean'),
                max_prob=('escape_probability', 'max')
            ).sort_values('resnum')
            fig_prof = px.area(
                res_prof, x='resnum', y='mean_prob',
                title=f'{live_name} | Per-Residue Mean Escape Vulnerability',
                labels={'resnum': 'Residue Position', 'mean_prob': 'Mean Escape Probability'}
            )
            fig_prof.update_traces(line_color='#dc2626', fillcolor='rgba(239, 68, 68, 0.22)')
            fig_prof.update_layout(height=330, margin=dict(l=10, r=10, t=38, b=10))
            st.plotly_chart(fig_prof, use_container_width=True)
            live_prof_png = generate_900dpi_profile_png(
                res_prof['resnum'].tolist(), res_prof['mean_prob'].tolist(), res_prof['max_prob'].tolist(), live_name
            )
            st.download_button(
                label='Export Custom Vulnerability Profile (900 DPI PNG)',
                data=live_prof_png,
                file_name=f'{live_name}_Vulnerability_Profile_900dpi.png',
                mime='image/png',
                key='dl_prof_t2'
            )
        with rc2:
            reg_counts = live_df['predicted_regime'].value_counts().reset_index()
            reg_counts.columns = ['Regime', 'Count']
            fig_pie = px.pie(
                reg_counts, names='Regime', values='Count', hole=0.45,
                title=f'{live_name} | Biophysical Regime Distribution',
                color='Regime',
                color_discrete_map={
                    'High-Alert Clinical Escape': '#e11d48',
                    'Drug-Sensitive Viable': '#2563eb',
                    'Lethal Loss-of-Function (Filtered)': '#94a3b8'
                }
            )
            fig_pie.update_layout(height=330, margin=dict(l=10, r=10, t=38, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)
            live_reg_png = generate_900dpi_regime_png(reg_counts['Regime'].tolist(), reg_counts['Count'].tolist(), live_name)
            st.download_button(
                label='Export Custom Regime Distribution (900 DPI PNG)',
                data=live_reg_png,
                file_name=f'{live_name}_Regime_Distribution_900dpi.png',
                mime='image/png',
                key='dl_reg_t2'
            )
        st.markdown('---')
        st.subheader('Custom Single-Mutation Mechanistic Explainer')
        cust_mut = st.selectbox('Choose Any Simulated Variant to Generate Its 900 DPI Mechanistic Fingerprint:', options=live_df['mutation'].tolist(), index=0, key='mut_sel_t2')
        cust_row = live_df[live_df['mutation'] == cust_mut].iloc[0]
        c_png, c_verdict = build_mutation_mechanistic_card_900dpi(cust_row, live_name)
        cc1, cc2 = st.columns([1.25, 1.0])
        with cc1:
            st.image(c_png, use_container_width=True)
        with cc2:
            st.info(c_verdict)
            ca, cb = st.columns(2)
            ca.metric('Escape Probability', f"{cust_row['escape_probability']:.4f}")
            cb.metric('Ensemble Uncertainty (+/-SD)', f"+/-{cust_row['epistatic_uncertainty']:.4f}")
            st.download_button(
                label=f'Export {cust_mut} Mechanistic Card (900 DPI PNG)',
                data=c_png,
                file_name=f'{live_name}_{cust_mut}_Mechanistic_900dpi.png',
                mime='image/png',
                key='dl_card_t2'
            )
        st.markdown('---')
        st.subheader('Top-Ranked Custom Escape Mutations')
        render_professional_escape_table(live_df, top_k=30)
        st.download_button(
            label=f'Download Complete {live_name} Virtual DMS Dataset (CSV)',
            data=live_df.to_csv(index=False).encode('utf-8'),
            file_name=f'{live_name}_DrugEscapeDMS_Full_Results.csv',
            mime='text/csv',
            key='dl_csv_t2'
        )

elif nav_choice == 'Adaptive Learning':
    st.markdown('Adaptive Learning: Contribute experimentally confirmed resistance or sensitivity variants to progressively calibrate DrugEscapeDMS. Every submission is screened by an automated 4-Stage Biophysical Quality Gate and a 99% LOPO Cross-Validation Regression Guard.', unsafe_allow_html=True)
    g1, g2, g3, g4 = st.columns(4)
    g1.metric('Stage 1 Gate', 'Schema & NaN Filter', 'Completeness Check')
    g2.metric('Stage 2 Gate', 'Canonical AA Check', '20 Standard Residues')
    g3.metric('Stage 3 Gate', '3D Geometry Bounds', '0.8 A - 150 A & SASA')
    g4.metric('Stage 4 Guard', '99% LOPO AUC Retention', 'Anti-Forgetting Lock')
    sample_template = bench_df[bundle['feature_cols'] + ['target_id', 'mutation', 'wt_aa', 'mut_aa', 'escape_label']].head(12)
    st.download_button(
        label='Download Standardized Experimental Submission Template (CSV)',
        data=sample_template.to_csv(index=False).encode('utf-8'),
        file_name='DrugEscapeDMS_Adaptive_Submission_Template.csv',
        mime='text/csv'
    )
    comm_file = st.file_uploader('Upload Experimentally Validated Variant Table (.csv)', type=['csv'])
    if comm_file is not None:
        sub_comm_df = pd.read_csv(comm_file)
        st.write(f'Received {len(sub_comm_df)} candidate rows. Executing 4-Stage Biophysical Quality Gate...')
        clean_df, gate_rep = quality_gate_filter(sub_comm_df, bundle['feature_cols'])
        qc1, qc2, qc3 = st.columns(3)
        qc1.metric('Submitted Rows', gate_rep.get('initial_rows', len(sub_comm_df)))
        qc2.metric('Passed Quality Gate', gate_rep.get('accepted_rows', len(clean_df)))
        qc3.metric('Filtered / Rejected', gate_rep.get('rejected_rows', 0))
        with st.expander('View Detailed Quality Gate Diagnostic JSON'):
            st.json(gate_rep)
        if len(clean_df) > 0 and st.button('Execute Confidence-Weighted Adaptive Calibration', type='primary'):
            out_ckpt = os.path.join('/tmp', 'drugescape_adaptive_updated.joblib')
            res = incremental_adaptive_update(bench_df, clean_df, BUNDLE_PATH, out_ckpt)
            if res.get('status') == 'COMMITTED_NEW_VERSION':
                st.success(f"Calibration Accepted! Updated LOPO ROC-AUC = {res.get('updated_lopo_auc')} (Baseline = {res.get('baseline_lopo_auc')}).")
                ok_gh, gh_msg = persist_community_csv_to_github(clean_df)
                if ok_gh:
                    st.success(gh_msg)
                else:
                    st.info(gh_msg)
                if os.path.exists(out_ckpt):
                    with open(out_ckpt, 'rb') as f_ckpt:
                        st.download_button(
                            label='Download Calibrated Adaptive Ensemble Checkpoint (.joblib)',
                            data=f_ckpt.read(),
                            file_name='drugescape_adaptive_v2_3_calibrated.joblib'
                        )
            else:
                st.error(f"Update Blocked by Regression Guard: {res.get('status')}")
                st.json(res)

elif nav_choice == 'Multi-Drug Comparison':
    st.markdown('Multi-Drug Comparison: Compare escape vulnerability indices, viable 1-nt escape burdens, and predicted high-alert mutation overlaps across targeted oncology inhibitors to guide therapy selection and next-generation drug design.', unsafe_allow_html=True)
    comp_rows = []
    for tid, grp in bench_df.groupby('target_id', sort=False):
        s_grp = grp.sort_values('escape_probability', ascending=False)
        k1 = max(1, int(np.ceil(len(s_grp) * 0.01)))
        v_idx = round(float(s_grp.head(k1)['escape_probability'].mean() * 100), 2)
        n_high = int((s_grp['escape_probability'] >= 0.45).sum())
        n_1nt = int(((s_grp['escape_probability'] >= 0.45) & (s_grp['is_single_nt_accessible'] == 1)).sum())
        top_mut = s_grp.iloc[0]['mutation']
        comp_rows.append({
            'Oncology System': tid.replace('_', ' + '),
            'Mutational Space': len(s_grp),
            'Vulnerability Index (0-100)': v_idx,
            'High-Alert Escape Variants': n_high,
            '1-nt Clinical Escape Burden': n_1nt,
            'Primary Escape Sentinel': top_mut
        })
    if 'live_results' in st.session_state:
        l_df = st.session_state['live_results']
        l_name = st.session_state['live_name']
        k1_l = max(1, int(np.ceil(len(l_df) * 0.01)))
        comp_rows.append({
            'Oncology System': f'{l_name} (Live Custom)',
            'Mutational Space': len(l_df),
            'Vulnerability Index (0-100)': round(float(l_df.head(k1_l)['escape_probability'].mean() * 100), 2),
            'High-Alert Escape Variants': int((l_df['escape_probability'] >= 0.45).sum()),
            '1-nt Clinical Escape Burden': int(((l_df['escape_probability'] >= 0.45) & (l_df['is_single_nt_accessible'] == 1)).sum()),
            'Primary Escape Sentinel': l_df.iloc[0]['mutation']
        })
    comp_df = pd.DataFrame(comp_rows)
    md_c1, md_c2 = st.columns([1.2, 1.0])
    with md_c1:
        fig_comp = px.bar(
            comp_df,
            x='Oncology System',
            y='Vulnerability Index (0-100)',
            color='1-nt Clinical Escape Burden',
            color_continuous_scale='Bluered',
            text='Vulnerability Index (0-100)',
            title='Cross-Inhibitor Escape Vulnerability & 1-nt Clinical Burden'
        )
        fig_comp.update_layout(height=385, margin=dict(l=10, r=10, t=42, b=20))
        st.plotly_chart(fig_comp, use_container_width=True)
        md_png = generate_900dpi_multidrug_png(
            comp_df['Oncology System'].tolist(),
            comp_df['Vulnerability Index (0-100)'].tolist(),
            comp_df['High-Alert Escape Variants'].tolist()
        )
        st.download_button(
            label='Export Multi-Drug Comparison Figure (900 DPI PNG)',
            data=md_png,
            file_name='DrugEscapeDMS_MultiDrug_Comparison_900dpi.png',
            mime='image/png'
        )
    with md_c2:
        st.subheader('Comparative Inhibitor Resilience Matrix')
        st.dataframe(
            comp_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                'Vulnerability Index (0-100)': st.column_config.ProgressColumn(
                    'Vulnerability Index', format='%.1f / 100', min_value=0.0, max_value=100.0
                )
            }
        )
        st.download_button(
            label='Download Comparative Resilience Table (CSV)',
            data=comp_df.to_csv(index=False).encode('utf-8'),
            file_name='DrugEscapeDMS_MultiDrug_Comparison.csv',
            mime='text/csv'
        )

elif nav_choice == 'Methodology':
    st.markdown('Methodology & Validation Architecture: Complete mathematical formulation, Dual-Constraint biophysical & evolutionary coupling, machine-learning ensemble specifications, and strict 4-Fold Leave-One-Protein-Out (LOPO) cross-validation benchmarks.', unsafe_allow_html=True)
    m_left, m_right = st.columns([1.15, 1.0])
    with m_left:
        st.markdown("""
### 1. Dual-Constraint Biophysical & Evolutionary Formulation
Traditional variant effect predictors evaluate either sequence conservation alone (ignoring ligand structure) or protein-ligand binding affinity alone (misclassifying lethal, unfolded core mutations as drug-resistant). DrugEscapeDMS resolves this paradox by modeling two simultaneous biological constraints across all $L \times 19$ single-amino-acid substitutions:
* Drug-Binding Perturbation Constraint: Quantifies direct heavy-atom pocket contact shells ($4\text{ \AA}$ and $6\text{ \AA}$), exponential proximity-weighted side-chain steric volume clash, formal charge shifts, binding-cleft polarity inversions, and long-range mechanical pocket coupling computed from the Moore-Penrose pseudoinverse ($\Gamma^+$) of the $C_\alpha$ Gaussian Elastic Network Model ($r_c = 10.0\text{ \AA}$).
* Native Fold & Evolutionary Viability Constraint: Quantifies wild-type relative solvent-accessible surface area (FreeSASA Lee-Richards probe $1.4\text{ \AA}$), hydrophobic core destabilization penalties, pre-trained deep protein language model log-likelihood ratios (ESM-2, esm2_t33_650M_UR50D), and vertebrate genetic-code minimum nucleotide substitution paths ($1\text{-nt}$ vs. $2/3\text{-nt}$ clinical reachability).
### 2. Scale-Invariant Hybrid Machine Learning Ensemble
To prevent cross-protein domain-length drift, structural and elastic-network descriptors undergo within-protein standardization (z-score transformation) prior to inference by a calibrated 3-Model Supervised Ensemble:
1. Regularized Extreme Gradient Boosting (XGBoost): Depth-constrained trees (max_depth=2, L1/L2 regularized, $\sqrt{N_-/N_+}$ class-balanced) capturing non-linear steric-allosteric interactions.
2. Leaf-Wise Gradient Boosting (LightGBM): Independent leaf-wise decision ensemble (num_leaves=4, min_child_samples=15).
3. Standardized L2-Penalized Logistic Meta-Classifier: Smooth probability calibration, yielding both mean Escape Probability and inter-model Epistatic Uncertainty ($\pm\text{SD}$).
""")
    with m_right:
        st.markdown('### 3. Leave-One-Protein-Out (LOPO) Generalization Benchmark')
        st.markdown(
            'Evaluated across 22,040 single-amino-acid variants spanning four distinct oncology kinase-inhibitor '
            'co-crystal systems (EGFR + Gefitinib, ABL1 + Imatinib, MAPK1 + Ulixertinib, BRAF + Vemurafenib), '
            'where each entire protein and drug are held out during training:'
        )
        lopo_disp = pd.DataFrame(bundle['lopo_summary'])
        st.dataframe(lopo_disp, use_container_width=True, hide_index=True)
        st.success(
            'Summary Benchmark Verdict: DrugEscape-Net v2.0 achieves Mean LOPO ROC-AUC = 0.9375 and '
            'Mean Top-1% Enrichment Factor (EF@1%) = 31.83x, decisively outperforming 3D Pocket Proximity '
            'alone (ROC-AUC = 0.8464, EF@1% = 7.44x), Codon Accessibility alone (ROC-AUC = 0.7947), '
            'and ESM-2 sequence conservation alone (ROC-AUC = 0.4975).'
        )
