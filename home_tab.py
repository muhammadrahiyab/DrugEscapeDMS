import os
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HERO_FIG_PATH = os.path.join(BASE_DIR, "assets", "hero_egfr_2ity.png")
HERO_HTML = '<div style="padding-top:0.65rem;"><div class="editorial-kicker">Computational Oncology &amp; Structural Bioinformatics</div><h1 class="editorial-h1">DrugEscapeDMS:<br>Virtual Drug Resistance Deep Mutational Scanning</h1><p class="editorial-lead">A physics-informed, evolutionary, and adaptive machine-learning platform for decoding complete <i>L &times; 19</i> single-amino-acid drug-escape landscapes, 3D structural resistance hotspots, and multi-inhibitor vulnerability profiles across targeted cancer therapies.</p></div>'
SEC1_HTML = '<div class="editorial-sec-title">Core Analytical Modules</div>'
MOD1_HTML = '<div class="mod-item"><div class="mod-title">Oncology Benchmark Landscapes</div><p class="mod-desc">Inspect validated kinase-inhibitor systems with biochemically grouped mutational heatmaps, interactive 3D binding-pocket pose capture (900 DPI PNG), and single-variant mechanistic diagnostics.</p></div>'
MOD2_HTML = '<div class="mod-item"><div class="mod-title">Live Target-Drug Virtual DMS</div><p class="mod-desc">Retrieve any RCSB PDB co-crystal structure or upload a custom docked .pdb complex to compute complete <i>L &times; 19</i> resistance landscapes, residue vulnerability profiles, and downloadable CSV matrices.</p></div>'
MOD3_HTML = '<div class="mod-item"><div class="mod-title">Continual Calibration &amp; Realignment</div><p class="mod-desc">Submit experimentally confirmed variants through a 4-stage biophysical quality gate and 99% LOPO regression guard, and compare escape vulnerability across clinical inhibitors side-by-side.</p></div>'
SEC2_HTML = '<div class="editorial-sec-title">Platform Summary &amp; Validated Benchmark Performance</div>'
STAT_TEMPLATE = '<div class="stat-strip"><div class="stat-cell"><div class="stat-label">Platform release</div><div class="stat-val">v2.3.0</div><div class="stat-note">Open-access production server</div></div><div class="stat-cell"><div class="stat-label">LOPO cross-validation AUC</div><div class="stat-val">0.9375</div><div class="stat-note">+9.1% vs. 3D proximity baseline</div></div><div class="stat-cell"><div class="stat-label">Top-1% escape enrichment</div><div class="stat-val">31.83&times;</div><div class="stat-note">Over random mutational screening</div></div><div class="stat-cell"><div class="stat-label">Benchmark variants evaluated</div><div class="stat-val">__N_VAR__</div><div class="stat-note">4 validated oncology complexes</div></div></div>'

def render_home_tab(bench_df):
    hero_left, hero_right = st.columns([1.22, 1.0], gap="large")
    with hero_left:
        st.markdown(HERO_HTML, unsafe_allow_html=True)
    with hero_right:
        st.image(HERO_FIG_PATH, use_container_width=True)

    st.markdown(SEC1_HTML, unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3, gap="large")
    with m1:
        st.markdown(MOD1_HTML, unsafe_allow_html=True)
    with m2:
        st.markdown(MOD2_HTML, unsafe_allow_html=True)
    with m3:
        st.markdown(MOD3_HTML, unsafe_allow_html=True)
    st.markdown(SEC2_HTML, unsafe_allow_html=True)
    st.markdown(STAT_TEMPLATE.replace("__N_VAR__", f"{len(bench_df):,}"), unsafe_allow_html=True)
