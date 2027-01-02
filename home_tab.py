import os
import json
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDB_2ITY_PATH = os.path.join(BASE_DIR, "assets", "2ITY.pdb")
HERO_3D_TEMPLATE = '<!DOCTYPE html><html><head><meta charset="utf-8"><script src="https://cdn.jsdelivr.net/npm/3dmol@2.1.0/build/3Dmol-min.js"></script><style>* { box-sizing:border-box; }body { margin:0; padding:0; background:#ffffff; overflow:hidden; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }.hero-3d-frame { position:relative; width:100%; height:338px; border:1px solid #e2e8f0; border-radius:12px; background:#ffffff; overflow:hidden; box-shadow:0 4px 16px rgba(15,23,42,0.04); }#heroMol3D { width:100%; height:302px; position:relative; }.top-tag { position:absolute; top:10px; left:12px; z-index:10; background:rgba(255,255,255,0.92); border:1px solid #e2e8f0; padding:3px 10px; border-radius:6px; font-size:11px; font-weight:600; color:#0f172a; }.bot-bar { display:flex; justify-content:space-between; align-items:center; padding:6px 14px; height:36px; border-top:1px solid #e2e8f0; background:#fafafa; font-size:11px; color:#0f172a; font-weight:500; }.leg { display:flex; gap:12px; align-items:center; white-space:nowrap; }.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:5px; vertical-align:middle; }</style></head><body><div class="hero-3d-frame"><div class="top-tag">EGFR Kinase Domain &middot; Gefitinib (PDB: 2ITY)</div><div id="heroMol3D"></div><div class="bot-bar"><div class="leg"><span><span class="dot" style="background:#94a3b8;"></span>Kinase Surface &amp; Ribbon</span><span><span class="dot" style="background:#16a34a;"></span>Gefitinib Inhibitor</span><span><span class="dot" style="background:#e11d48;"></span>Clinical Escape Hotspots</span></div><span style="color:#64748b;font-size:10.5px;white-space:nowrap;">Drag to Rotate &middot; Scroll to Zoom</span></div></div><script>const PDB_DATA = __PDB_JSON__;\n\nwindow.addEventListener("load", function() {\n  const el = document.getElementById("heroMol3D");\n  const viewer = $3Dmol.createViewer(el, { backgroundColor: "white", antialias: true });\n  viewer.addModel(PDB_DATA, "pdb");\n  viewer.setStyle({}, { cartoon: { color: "#94a3b8", opacity: 0.88 } });\n  viewer.addSurface($3Dmol.SurfaceType.SES, { opacity: 0.16, color: "#cbd5e1" }, { hetflag: false });\n  viewer.setStyle({ resn: "IRE" }, { stick: { colorscheme: "greenCarbon", radius: 0.30 }, sphere: { scale: 0.28, colorscheme: "greenCarbon" } });\n  const escapeSites = [719, 743, 790, 796];\n  viewer.setStyle({ resi: escapeSites }, {\n    stick: { color: "#e11d48", radius: 0.22 },\n    cartoon: { color: "#e11d48" }\n  });\n  viewer.zoomTo({ resn: "IRE" });\n  viewer.zoom(0.76);\n  viewer.spin("y", 0.35);\n  viewer.render();\n});\n</script></body></html>'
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
        with open(PDB_2ITY_PATH, "r", encoding="utf-8") as _pf:
            _pdb_str = _pf.read()
        components.html(HERO_3D_TEMPLATE.replace("__PDB_JSON__", json.dumps(_pdb_str)), height=348)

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
