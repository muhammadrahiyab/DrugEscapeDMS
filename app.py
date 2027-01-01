import os
import io
import json
import base64
import joblib
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import streamlit.components.v1 as components

from inference_engine import fetch_pdb_from_rcsb, inspect_pdb_chains_and_ligands, run_live_dms_prediction
from adaptive_updater import quality_gate_filter, incremental_adaptive_update

st.set_page_config(
    page_title='DrugEscapeDMS | Virtual Drug Resistance Deep Mutational Scanning',
    page_icon='🧬',
    layout='wide',
    initial_sidebar_state='expanded'
)

EXPORT_DPI = 680

AA_BIOCHEM_ORDER = ['G', 'A', 'V', 'L', 'I', 'M', 'P', 'F', 'W', 'Y', 'S', 'T', 'C', 'N', 'Q', 'K', 'R', 'H', 'D', 'E']
AA_GROUP_LABELS = {
    'G': 'G (Special)', 'P': 'P (Special)', 'C': 'C (Special)',
    'A': 'A (Hydrophobic)', 'V': 'V (Hydrophobic)', 'L': 'L (Hydrophobic)', 'I': 'I (Hydrophobic)', 'M': 'M (Hydrophobic)',
    'F': 'F (Aromatic)', 'W': 'W (Aromatic)', 'Y': 'Y (Aromatic)',
    'S': 'S (Polar)', 'T': 'T (Polar)', 'N': 'N (Polar)', 'Q': 'Q (Polar)',
    'K': 'K (+ Charged)', 'R': 'R (+ Charged)', 'H': 'H (+ Charged)',
    'D': 'D (- Charged)', 'E': 'E (- Charged)'
}

st.markdown("""
<style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #0d9488 100%);
        padding: 1.7rem 2.1rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.16);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #e2e8f0;
        margin: 0;
        line-height: 1.5;
    }
    .hero-badges {
        margin-top: 0.85rem;
        display: flex;
        gap: 0.6rem;
        flex-wrap: wrap;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.25);
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #f8fafc;
    }
    .section-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0d9488;
        padding: 0.9rem 1.15rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 0.85rem 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        font-size: 0.93rem !important;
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

def render_interactive_3d_viewer(pdb_text: str, highlight_residues: list, ligand_resname: str, target_name: str, viewer_key: str = 'v3d_1'):
    hot_res = [int(r) for r in highlight_residues[:12]]
    res_js = json.dumps(hot_res)
    pdb_js = json.dumps(pdb_text)
    safe_name = target_name.replace(' ', '_')

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <script src=\"https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.1/3Dmol-min.js\" > </script>
      <style>
        body {{ margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, sans-serif; background: #ffffff; }}
        .toolbar {{ 
          display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 10px;
          background: #f1f5f9; border: 1px solid #cbd5e1; border-bottom: none;
          border-radius: 10px 10px 0 0; align-items: center; justify-content: space-between;
        }}
        .btn-group {{ display: flex; flex-wrap: wrap; gap: 5px; }}
        .tbtn {{ 
          background: #ffffff; border: 1px solid #cbd5e1; color: #0f172a;
          padding: 5px 99999px; border-radius: 6px; font-size: 11.5px; font-weight: 600;
          cursor: pointer; transition: all 0.15s ease;
        }}
        .tbtn:hover {{ background: #e2e8f0; border-color: #94a3b8; }}
        .tbtn-export {{ 
          background: #0f766e; border: 1px solid #0f766e; color: #ffffff;
        }}
        .tbtn-export:hover {{ background: #115e59; color: #ffffff; }}
        #container_{viewer_key} {{ 
          width: 100%; height: 430px; position: relative;
          border: 1px solid #cbd5e1; border-radius: 0 0 10px 10px; overflow: hidden;
        }}
        .legend-bar {{ 
          display: flex; gap: 14px; font-size: 11px; color: #334155; padding: 5px 10px;
          background: #f8fafc; border: 1px solid #cbd5e1; border-top: none; border-radius: 0 0 8px 8px;
        }}
        .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }}
      </style>
    </head>
    <body>
      <div class="toolbar">
        <div class="btn-group">
          <button class="tbtn" onclick="zoomIn()">➕ Zoom In</button>
          <button class="tbtn" onclick="zoomOut()">➖ Zoom Out</button>
          <button class="tbtn" onclick="resetCamera()">🎯 Reset View</button>
          <button class="tbtn" onclick="toggleSpin()" id="spinBtn">🔄 Spin: Off</button>
          <button class="tbtn" onclick="toggleLabels()" id="lblBtn">🏷️ Labels: On</button>
        </div>
        <div class="btn-group">
          <button class="tbtn tbtn-export" onclick="exportSnapshot(1209, 680, '680p')">📸 Export 680p PNG</button>
          <button class="tbtn tbtn-export" onclick="exportSnapshot(1920, 1080, '1080p')">📸 Export 1080p PNG</button>
        </div>
      </div>
      <div id="container_{viewer_key}"></div>
      <div class="legend-bar">
        <span><span class="dot" style="background:#94a3b8;"></span>Protein Backbone (Drag to Rotate, Scroll to Zoom)</span>
        <span><span class="dot" style="background:#16a34a;"></span>Bound Drug ({ligand_resname})</span>
        <span><span class="dot" style="background:#e11d48;"></span>Top Escape Hotspots</span>
      </div>
      <script>
        let viewer = null;
        let spinning = false;
        let labelsVisible = true;
        let hotResidues = {res_js};
        let pdbString = {pdb_js};

        function drawLabels() {{
          viewer.removeAllLabels();
          if (labelsVisible) {{
            for (let r of hotResidues) {{
              viewer.addResLabels({{resi: r, atom: "CA"}}, {{ 
                fontSize: 11, fontColor: "#0f172a", 
                backgroundColor: "#ffe4e6", backgroundOpacity: 0.88,
                borderThickness: 1, borderColor: "#e11d48"
              }});
            }}
          }}
        }}

        function applyStyles() {{
          viewer.setStyle({{}}, {{cartoon: {{color: "#cbd5e1", opacity: 0.88}}}});
          viewer.setStyle({{resn: "{ligand_resname}"}}, {{stick: {{colorscheme: "greenCarbon", radius: 0.26}}}});
          if (hotResidues.length > 0) {{
            viewer.setStyle({{resi: hotResidues}}, {{ 
              stick: {{color: "#e11d48", radius: 0.22}},
              cartoon: {{color: "#e11d48", opacity: 0.95}} 
            }});
          }}
          drawLabels();
          viewer.render();
        }}

        window.addEventListener("load", function() {{
          let el = document.getElementById("container_{viewer_key}");
          viewer = $3Dmol.createViewer(el, {{ 
            backgroundColor: "white", 
            antialias: true,
            preserveDrawingBuffer: true
          }});
          viewer.addModel(pdbString, "pdb");
          applyStyles();
          viewer.zoomTo({{resn: "{ligand_resname}"}});
          viewer.zoom(0.88);
          viewer.render();
        }});

        function zoomIn() {{ if (viewer) {{ viewer.zoom(1.22); viewer.render(); }} }}
        function zoomOut() {{ if (viewer) {{ viewer.zoom(0.82); viewer.render(); }} }}
        function resetCamera() {{ 
          if (viewer) {{ 
            viewer.zoomTo({{resn: "{ligand_resname}"}});
            viewer.zoom(0.88);
            viewer.render(); 
          }}
        }}
        function toggleSpin() {{
          if (!viewer) return;
          spinning = !spinning;
          viewer.spin(spinning ? "y" : false);
          document.getElementById("spinBtn").innerText = spinning ? "🔄 Spin: On" : "🔄 Spin: Off";
        }}
        function toggleLabels() {{
          if (!viewer) return;
          labelsVisible = !labelsVisible;
          drawLabels();
          viewer.render();
          document.getElementById("lblBtn").innerText = labelsVisible ? "🏷️ Labels: On" : "🏷️ Labels: Off";
        }}
        function exportSnapshot(targetW, targetH, tag) {{
          if (!viewer) return;
          viewer.render();
          let srcCanvas = document.querySelector("#container_{viewer_key} canvas");
          if (!srcCanvas) return;
          let outCanvas = document.createElement("canvas");
          outCanvas.width = targetW;
          outCanvas.height = targetH;
          let ctx = outCanvas.getContext("2d");
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(0, 0, targetW, targetH);
          let scale = Math.min(targetW / srcCanvas.width, targetH / srcCanvas.height);
          let drawW = srcCanvas.width * scale;
          let drawH = srcCanvas.height * scale;
          let offsetX = (targetW - drawW) / 2;
          let offsetY = (targetH - drawH) / 2;
          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = "high";
          ctx.drawImage(srcCanvas, offsetX, offsetY, drawW, drawH);
          ctx.fillStyle = "#0f172a";
          ctx.font = "bold " + Math.round(targetH * 0.024) + "px Arial";
          ctx.fillText("DrugEscapeDMS 3D Structural Escape Map | {safe_name} (" + tag + ")", 24, targetH - 22);
          let dataUrl = outCanvas.toDataURL("image/png");
          let a = document.createElement("a");
          a.href = dataUrl;
          a.download = "{safe_name}_3D_Structure_" + tag + ".png";
          document.body.appendChild(a);
          a.click();
          document.body.removeChild(a);
        }}
      </script>
    </body>
    </html>
    """
    components.html(html, height=515)

def build_scientific_heatmap_plotly(df_sub: pd.DataFrame, title_label: str, top_n_positions: int = 45):
    res_rank = df_sub.groupby(['resnum', 'wt_aa'], as_index=False)['escape_probability'].max()
    if top_n_positions > 0 and len(res_rank) > top_n_positions:
        selected_res = res_rank.sort_values('escape_probability', ascending=False).head(top_n_positions).sort_values('resnum')
    else:
        selected_res = res_rank.sort_values('resnum')
    keep_resnums = selected_res['resnum'].tolist()
    col_labels = [f"{row['wt_aa']}{int(row['resnum'])}" for _, row in selected_res.iterrows()]
    res_to_label = dict(zip(keep_resnums, col_labels))
    filt = df_sub[df_sub['resnum'].isin(keep_resnums)].copy()
    filt['pos_label'] = filt['resnum'].map(res_to_label)
    filt['aa_biochem'] = filt['mut_aa'].map(AA_GROUP_LABELS)
    ordered_y = [AA_GROUP_LABELS[a] for a in AA_BIOCHEM_ORDER if a in AA_GROUP_LABELS]
    piv = filt.pivot(index='aa_biochem', columns='pos_label', values='escape_probability')
    piv = piv.reindex(index=ordered_y, columns=col_labels)
    fig = go.Figure(data=go.Heatmap(
        z=piv.values,
        x=piv.columns.tolist(),
        y=piv.index.tolist(),
        colorscale=[
            [0.0, '#1d3557'],
            [0.25, '#457b9d'],
            [0.50, '#f1faee'],
            [0.72, '#f4a261'],
            [1.0, '#d62828']
        ],
        zmin=0.0,
        zmax=max(0.80, float(np.nanmax(piv.values)) if piv.size > 0 else 0.8),
        xgap=1.2,
        ygap=1.2,
        colorbar=dict(title='Escape Prob.', thickness=14, len=0.9),
        hovertemplate='Wild-Type Position: %{x}<br>Mutant Residue: %{y}<br>Escape Probability: %{z:.4f}'
    ))
    fig.update_layout(
        title=dict(text=title_label, font=dict(size=14)),
        xaxis=dict(title='Wild-Type Residue & Position (Ordered Along Sequence)', tickangle=-45, tickfont=dict(size=10)),
        yaxis=dict(title='Substituted Amino Acid (Biochemical Group)', tickfont=dict(size=10), autorange='reversed'),
        height=495,
        margin=dict(l=10, r=10, t=42, b=55),
        plot_bgcolor='#e2e8f0'
    )
    return fig, piv

@st.cache_data(show_spinner=False)
def generate_680dpi_heatmap_png(piv_values: np.ndarray, x_labels: list, y_labels: list, title_text: str) -> bytes:
    w_in = max(8.5, min(16.0, len(x_labels) * 0.22 + 2.5))
    fig, ax = plt.subplots(figsize=(w_in, 6.2), dpi=EXPORT_DPI)
    masked = np.ma.masked_invalid(piv_values)
    cmap = plt.cm.RdYlBu_r
    cmap.set_bad(color='#cbd5e1')
    im = ax.imshow(masked, aspect='auto', cmap=cmap, vmin=0.0, vmax=max(0.8, float(np.nanmax(piv_values)) if piv_values.size else 0.8))
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=60, ha='right', fontsize=7.5)
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.set_xlabel('Wild-Type Residue & Sequence Position', fontsize=10, fontweight='bold', labelpad=8)
    ax.set_ylabel('Mutant Amino Acid (Grouped by Biochemistry)', fontsize=10, fontweight='bold')
    ax.set_title(f'{title_text} (680 DPI Export)', fontsize=11.5, fontweight='bold', pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label('Predicted Drug-Escape Probability', fontsize=9.5, fontweight='bold')
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=EXPORT_DPI, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()

@st.cache_data(show_spinner=False)
def generate_680dpi_profile_png(resnums: list, mean_probs: list, max_probs: list, target_label: str) -> bytes:
    fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=EXPORT_DPI)
    ax.fill_between(resnums, mean_probs, color='#93c5fd', alpha=0.35, label='Mean Positional Escape Probability')
    ax.plot(resnums, mean_probs, color='#1d4ed8', lw=1.4)
    ax.plot(resnums, max_probs, color='#dc2626', lw=1.1, alpha=0.85, label='Peak Positional Escape Probability')
    ax.axhline(0.45, color='#991b1b', ls='--', lw=1.0, label='High-Alert Clinical Escape Threshold (0.45)')
    ax.set_xlabel('Protein Residue Position', fontsize=10, fontweight='bold')
    ax.set_ylabel('Escape Probability', fontsize=10, fontweight='bold')
    ax.set_title(f'{target_label} | Per-Residue Drug-Escape Vulnerability Profile', fontsize=11, fontweight='bold')
    ax.set_ylim(0, min(1.02, max(max_probs) * 1.15 if max_probs else 1.0))
    ax.legend(loc='upper right', fontsize=8, frameon=True)
    ax.grid(True, linestyle=':', alpha=0.45)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=EXPORT_DPI, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()

@st.cache_data(show_spinner=False)
def generate_680dpi_regime_png(regimes: list, counts: list, target_label: str) -> bytes:
    color_map = {
        'High-Alert Clinical Escape': '#e11d48',
        'True_Functional_Escape': '#e11d48',
        'Drug-Sensitive Viable': '#2563eb',
        'Drug_Sensitive_Viable': '#2563eb',
        'Lethal Loss-of-Function (Filtered)': '#94a3b8',
        'Lethal_Loss_of_Function': '#94a3b8'
    }
    colors = [color_map.get(r, '#0d9488') for r in regimes]
    clean_labels = [r.replace('_', ' ') for r in regimes]
    total = max(1, sum(counts))
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=EXPORT_DPI)
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=None,
        autopct=lambda pct: f'{pct:.1f}%' if pct >= 2.0 else '',
        pctdistance=0.76,
        startangle=140,
        colors=colors,
        wedgeprops=dict(width=0.44, edgecolor='white', linewidth=1.5)
    )
    for at in autotexts:
        at.set_fontsize(8.5)
        at.set_fontweight('bold')
        at.set_color('white')
    legend_labels = [f'{lbl}: {cnt:,} ({cnt/total*100:.2f}%)' for lbl, cnt in zip(clean_labels, counts)]
    ax.legend(wedges, legend_labels, title='Biophysical Regimes', loc='center left', bbox_to_anchor=(0.95, 0.5), fontsize=8.5)
    ax.set_title(f'{target_label} | Biophysical Mutational Regime Distribution', fontsize=10.5, fontweight='bold')
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=EXPORT_DPI, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()

def build_mutation_mechanistic_card_680dpi(row: pd.Series, target_label: str):
    prox_score = float(np.clip(np.exp(-row['min_dist_to_ligand'] / 6.0), 0.0, 1.0))
    steric_score = float(np.clip(row['steric_clash_proxy'] / 25.0, 0.0, 1.0))
    fold_keep = float(np.clip(1.0 / (1.0 + np.exp(row['z_fold_penalty'])), 0.0, 1.0))
    allo_score = float(np.clip((row['z_allosteric_coupling'] + 1.5) / 4.0, 0.0, 1.0))
    codon_score = float(row['is_single_nt_accessible'])
    pillars = ['3D Pocket Proximity', 'Steric / Clash Shock', 'Native Fold Viability', 'GNM Allosteric Coupling', '1-nt Codon Accessibility']
    vals = [prox_score, steric_score, fold_keep, allo_score, codon_score]
    colors = ['#1e3a8a', '#e11d48', '#0d9488', '#7c3aed', '#ea580c']
    fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=EXPORT_DPI)
    bars = ax.barh(pillars[::-1], vals[::-1], color=colors[::-1], edgecolor='#0f172a', linewidth=0.7, height=0.62)
    ax.set_xlim(0, 1.16)
    ax.set_xlabel('Normalized Biophysical & Evolutionary Contribution (0 to 1)', fontsize=9.5, fontweight='bold')
    ax.set_title(f"{target_label} | Variant {row['mutation']} (Escape Prob = {row['escape_probability']:.4f})", fontsize=10.5, fontweight='bold')
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.02, b.get_y() + b.get_height()/2, f'{w:.2f}', va='center', fontsize=8.5, fontweight='bold')
    ax.grid(True, axis='x', linestyle=':', alpha=0.45)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=EXPORT_DPI, bbox_inches='tight')
    plt.close(fig)
    reasons = []
    if row['min_dist_to_ligand'] <= 5.0:
        reasons.append(f"direct binding-pocket contact ({row['min_dist_to_ligand']:.2f} Å from drug)")
    else:
        reasons.append(f"distal allosteric coupling ({row['min_dist_to_ligand']:.2f} Å from drug)")
    if row['steric_clash_proxy'] >= 10.0:
        reasons.append(f"pronounced steric volume occlusion (score {row['steric_clash_proxy']:.1f})")
    if row['is_single_nt_accessible'] == 1:
        reasons.append("clinically reachable via a single-nucleotide substitution (1-nt)")
    else:
        reasons.append(f"requires {int(row['min_nt_substitutions'])} nucleotide substitutions (lower spontaneous incidence)")
    if fold_keep >= 0.5:
        reasons.append("preserves native hydrophobic core folding")
    else:
        reasons.append("incurs elevated structural destabilization penalty")
    verdict = f"Mechanistic Verdict ({row['mutation']}): Driven by " + ", ".join(reasons) + "."
    return buf.getvalue(), verdict

@st.cache_data(show_spinner=False)
def generate_680dpi_multidrug_png(systems: list, vuln_scores: list, high_counts: list) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=EXPORT_DPI)
    x = np.arange(len(systems))
    b1 = ax1.bar(x, vuln_scores, color=['#0f766e', '#1d4ed8', '#d97706', '#be123c'][:len(systems)], edgecolor='#0f172a', width=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(systems, rotation=18, ha='right', fontsize=8.5, fontweight='bold')
    ax1.set_ylabel('Escape Vulnerability Index (0 - 100)', fontsize=9.5, fontweight='bold')
    ax1.set_title('A. Drug Escape Vulnerability Index', fontsize=10.5, fontweight='bold')
    ax1.set_ylim(0, max(vuln_scores) * 1.18 if vuln_scores else 100)
    for b in b1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2, h + 1.0, f'{h:.1f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax1.grid(True, axis='y', linestyle=':', alpha=0.45)

    b2 = ax2.bar(x, high_counts, color='#e11d48', alpha=0.88, edgecolor='#0f172a', width=0.55)
    ax2.set_xticks(x)
    ax2.set_xticklabels(systems, rotation=18, ha='right', fontsize=8.5, fontweight='bold')
    ax2.set_ylabel('High-Alert Clinical Escape Variants (Count)', fontsize=9.5, fontweight='bold')
    ax2.set_title('B. Viable High-Alert Escape Burden', fontsize=10.5, fontweight='bold')
    ax2.set_ylim(0, max(high_counts) * 1.18 if high_counts else 50)
    for b in b2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2, h + 0.8, f'{int(h)}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax2.grid(True, axis='y', linestyle=':', alpha=0.45)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=EXPORT_DPI, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()

def render_professional_escape_table(df_source: pd.DataFrame, top_k: int = 30):
    sub = df_source.head(top_k).copy().reset_index(drop=True)
    sub.insert(0, 'Rank', np.arange(1, len(sub) + 1))
    regime_col = 'predicted_regime' if 'predicted_regime' in sub.columns else 'biophysical_regime'
    sub['Codon_Path'] = np.where(sub['is_single_nt_accessible'] == 1, '1-nt (High Clinical Risk)', sub['min_nt_substitutions'].astype(str) + '-nt (Multi-Step)')
    sub['Regime_Badge'] = sub[regime_col].astype(str).str.replace('_', ' ')
    cols_to_show = [
        'Rank', 'mutation', 'escape_probability', 'epistatic_uncertainty',
        'min_dist_to_ligand', 'steric_clash_proxy', 'Codon_Path', 'Regime_Badge'
    ]
    st.dataframe(
        sub[cols_to_show],
        use_container_width=True,
        hide_index=True,
        column_config={
            'Rank': st.column_config.NumberColumn('Rank', format='#%d', width='small'),
            'mutation': st.column_config.TextColumn('Variant', width='small'),
            'escape_probability': st.column_config.ProgressColumn(
                'Escape Probability',
                help='Calibrated Dual-Constraint ML Ensemble Probability (0 to 1)',
                format='%.4f',
                min_value=0.0,
                max_value=1.0
            ),
            'epistatic_uncertainty': st.column_config.NumberColumn('Ensemble SD (±)', format='%.4f'),
            'min_dist_to_ligand': st.column_config.NumberColumn('Drug Distance (Å)', format='%.2f Å'),
            'steric_clash_proxy': st.column_config.NumberColumn('Steric Clash Index', format='%.2f'),
            'Codon_Path': st.column_config.TextColumn('Genetic Accessibility'),
            'Regime_Badge': st.column_config.TextColumn('Biophysical Classification')
        }
    )

def persist_community_csv_to_github(new_clean_df: pd.DataFrame):
    token = st.secrets.get('GITHUB_TOKEN', None) if hasattr(st, 'secrets') else None
    if not token:
        return False, 'GITHUB_TOKEN not configured in Streamlit Secrets (session-level calibration active; checkpoint ready for download).'
    repo = 'muhammadrahiyab/DrugEscapeDMS'
    path = 'assets/community_verified_contributions.csv'
    api_url = f'https://api.github.com/repos/{repo}/contents/{path}'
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
    b64_content = base64.b64encode(merged.to_csv(index=False).encode('utf-8')).decode('utf-8')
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
    return False, f'GitHub API HTTP {put_r.status_code}: {put_r.text[:160]}'

bundle = load_model_bundle()
bench_df = load_benchmark_data()

with st.sidebar:
    st.markdown('## 🧬 DrugEscapeDMS')
    st.caption('Virtual Drug Resistance Deep Mutational Scanning Platform')
    st.markdown('---')
    st.metric('Platform Release', 'v2.2.0 (Production)')
    st.metric('LOPO Cross-Validation AUC', '0.9375', '+9.1% vs. 3D Proximity')
    st.metric('Top-1% Escape Enrichment', '31.83x', 'Over Random Screening')
    st.metric('Default Figure Export Quality', '680 DPI PNG', 'Publication Grade')
    st.markdown('---')
    st.info(
        'Dual-Constraint Principle: True clinical resistance requires simultaneously ' 
        'disrupting drug binding (steric, electrostatic, or allosteric shock) while ' 
        'preserving native protein folding and single-nucleotide genetic accessibility.'
    )

st.markdown("""
<div class="hero-banner">
    <h1 class="hero-title">🧬 DrugEscapeDMS: Virtual Drug Resistance Deep Mutational Scanning</h1>
    <p class="hero-subtitle">Physics-informed, evolutionary, and adaptive machine-learning platform for decoding complete L × 19 single-amino-acid drug-escape landscapes, 3D structural resistance hotspots, and multi-inhibitor vulnerability profiles.</p>
    <div class="hero-badges">
        <span class="hero-badge">✓ Dual-Constraint ML Ensemble</span>
        <span class="hero-badge">✓ Interactive 3D 680p & 1080p Structure Capture</span>
        <span class="hero-badge">✓ Guaranteed 680 DPI Publication Figures</span>
        <span class="hero-badge">✓ Quality-Gated Continual Learning</span>
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    '🧬 1. Cancer Biomarker & Variant Explainer',
    '🔬 2. Live Custom Target–Drug Simulator',
    '🧠 3. Adaptive Continuous Learning Portal',
    '⚖️ 4. Multi-Drug Resistance Realignment',
    '📖 5. Methodology'
])

# =========================================================================
# TAB 1: CANCER BIOMARKER & VARIANT EXPLAINER
# =========================================================================
with tab1:
    st.markdown('<div class="section-card"><strong>Cancer Biomarker & Variant Explainer:</strong> Explore gold-standard oncology kinase–inhibitor landscapes with full ESM-2 evolutionary log-likelihoods, biochemically grouped heatmaps, interactive 3D structure exports, and single-variant mechanistic diagnostics.</div>', unsafe_allow_html=True)
    col_sel1, col_sel2, col_sel3, col_sel4 = st.columns([1.8, 1.1, 1.0, 1.0])
    with col_sel1:
        selected_target = st.selectbox(
            'Validated Oncology Target–Drug Complex:',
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
        hm1_png = generate_680dpi_heatmap_png(piv1.values, piv1.columns.tolist(), piv1.index.tolist(), selected_target.replace('_', ' + '))
        st.download_button(
            label=f'⬇️ Download Escape Heatmap (680 DPI PNG)',
            data=hm1_png,
            file_name=f'{selected_target}_Escape_Heatmap_680dpi.png',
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
        prof1_png = generate_680dpi_profile_png(
            res_grp1['resnum'].tolist(), res_grp1['mean_prob'].tolist(), res_grp1['max_prob'].tolist(), selected_target
        )
        st.download_button(
            label='⬇️ Download Vulnerability Profile (680 DPI PNG)',
            data=prof1_png,
            file_name=f'{selected_target}_Residue_Profile_680dpi.png',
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
        reg1_png = generate_680dpi_regime_png(reg1['Regime'].tolist(), reg1['Count'].tolist(), selected_target)
        st.download_button(
            label='⬇️ Download Regime Distribution (680 DPI PNG)',
            data=reg1_png,
            file_name=f'{selected_target}_Regime_Distribution_680dpi.png',
            mime='image/png',
            key='dl_reg_t1'
        )

    st.markdown('---')
    st.subheader('🔍 Single-Variant Mechanistic Biomarker Explainer')
    mut_choice = st.selectbox(
        'Select Any Variant to Inspect Its 5-Pillar Biophysical & Evolutionary Fingerprint:',
        options=sub_df['mutation'].tolist(),
        index=0,
        key='mut_sel_t1'
    )
    chosen_row = sub_df[sub_df['mutation'] == mut_choice].iloc[0]
    card_png, verdict_txt = build_mutation_mechanistic_card_680dpi(chosen_row, selected_target)
    mc1, mc2 = st.columns([1.25, 1.0])
    with mc1:
        st.image(card_png, use_container_width=True)
    with mc2:
        st.info(verdict_txt)
        m_a, m_b = st.columns(2)
        m_a.metric('Escape Probability', f"{chosen_row['escape_probability']:.4f}")
        m_b.metric('Ensemble Uncertainty (±SD)', f"±{chosen_row['epistatic_uncertainty']:.4f}")
        st.download_button(
            label=f'⬇️ Download {mut_choice} Mechanistic Card (680 DPI PNG)',
            data=card_png,
            file_name=f'{selected_target}_{mut_choice}_Mechanistic_680dpi.png',
            mime='image/png',
            key='dl_card_t1'
        )

    st.markdown('---')
    st.subheader('🏆 Top-Ranked Predicted Clinical Escape Mutations')
    render_professional_escape_table(sub_df, top_k=30)
    st.download_button(
        label=f'⬇️ Download Complete {selected_target} Virtual DMS Matrix (CSV)',
        data=sub_df.to_csv(index=False).encode('utf-8'),
        file_name=f'{selected_target}_DrugEscapeDMS_Full_Matrix.csv',
        mime='text/csv',
        key='dl_csv_t1'
    )

# =========================================================================
# TAB 2: LIVE CUSTOM TARGET-DRUG SIMULATOR
# =========================================================================
with tab2:
    st.markdown('<div class="section-card"><strong>Live Custom Target–Drug Simulator:</strong> Fetch any co-crystal structure from RCSB PDB or upload your own docked protein–ligand .pdb complex to compute a complete L × 19 virtual DMS resistance landscape with 680 DPI publication figures and 680p/1080p 3D structural exports.</div>', unsafe_allow_html=True)
    src_mode = st.radio('Select Structure Input Method:', ['Fetch Directly by RCSB PDB ID', 'Upload Custom Protein–Ligand (.pdb)'], horizontal=True)
    custom_pdb_text = None
    default_label = 'Custom_Complex'
    if src_mode == 'Fetch Directly by RCSB PDB ID':
        c_in1, c_in2 = st.columns([2, 1])
        with c_in1:
            pdb_query = st.text_input('Enter 4-Character RCSB PDB ID (e.g., 4HJO for EGFR+Erlotinib, 3PP0, 1M17):', value='4HJO')
        with c_in2:
            st.write('')
            st.write('')
            if st.button('📥 Fetch Structure from RCSB', use_container_width=True):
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
        up_file = st.file_uploader('Upload Co-Crystal or Docked Protein–Ligand Structure (.pdb)', type=['pdb'])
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

            if st.button('🚀 Run Complete L × 19 Virtual DMS Simulation', type='primary', use_container_width=True):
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
            live_hm_png = generate_680dpi_heatmap_png(piv_live.values, piv_live.columns.tolist(), piv_live.index.tolist(), live_name)
            st.download_button(
                label=f'⬇️ Download Custom Escape Heatmap (680 DPI PNG)',
                data=live_hm_png,
                file_name=f'{live_name}_Custom_Escape_Heatmap_680dpi.png',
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
            live_prof_png = generate_680dpi_profile_png(
                res_prof['resnum'].tolist(), res_prof['mean_prob'].tolist(), res_prof['max_prob'].tolist(), live_name
            )
            st.download_button(
                label='⬇️ Download Custom Vulnerability Profile (680 DPI PNG)',
                data=live_prof_png,
                file_name=f'{live_name}_Vulnerability_Profile_680dpi.png',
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
            live_reg_png = generate_680dpi_regime_png(reg_counts['Regime'].tolist(), reg_counts['Count'].tolist(), live_name)
            st.download_button(
                label='⬇️ Download Custom Regime Distribution (680 DPI PNG)',
                data=live_reg_png,
                file_name=f'{live_name}_Regime_Distribution_680dpi.png',
                mime='image/png',
                key='dl_reg_t2'
            )

        st.markdown('---')
        st.subheader('🔍 Custom Single-Mutation Mechanistic Explainer')
        cust_mut = st.selectbox('Choose Any Simulated Variant to Generate Its 680 DPI Mechanistic Fingerprint:', options=live_df['mutation'].tolist(), index=0, key='mut_sel_t2')
        cust_row = live_df[live_df['mutation'] == cust_mut].iloc[0]
        c_png, c_verdict = build_mutation_mechanistic_card_680dpi(cust_row, live_name)
        cc1, cc2 = st.columns([1.25, 1.0])
        with cc1:
            st.image(c_png, use_container_width=True)
        with cc2:
            st.info(c_verdict)
            ca, cb = st.columns(2)
            ca.metric('Escape Probability', f"{cust_row['escape_probability']:.4f}")
            cb.metric('Ensemble Uncertainty (±SD)', f"±{cust_row['epistatic_uncertainty']:.4f}")
            st.download_button(
                label=f'⬇️ Download {cust_mut} Mechanistic Card (680 DPI PNG)',
                data=c_png,
                file_name=f'{live_name}_{cust_mut}_Mechanistic_680dpi.png',
                mime='image/png',
                key='dl_card_t2'
            )

        st.markdown('---')
        st.subheader('🏆 Top-Ranked Custom Escape Mutations')
        render_professional_escape_table(live_df, top_k=30)
        st.download_button(
            label=f'⬇️ Download Complete {live_name} Virtual DMS Dataset (CSV)',
            data=live_df.to_csv(index=False).encode('utf-8'),
            file_name=f'{live_name}_DrugEscapeDMS_Full_Results.csv',
            mime='text/csv',
            key='dl_csv_t2'
        )

# =========================================================================
# TAB 3: ADAPTIVE CONTINUOUS LEARNING PORTAL
# =========================================================================
with tab3:
    st.markdown('<div class="section-card"><strong>Adaptive Continuous Learning Portal:</strong> Contribute experimentally confirmed resistance or sensitivity variants to progressively calibrate DrugEscapeDMS. Every submission is screened by an automated 4-Stage Biophysical Quality Gate and a 99% LOPO Cross-Validation Regression Guard to guarantee zero model poisoning.</div>', unsafe_allow_html=True)
    g1, g2, g3, g4 = st.columns(4)
    g1.metric('Stage 1 Gate', 'Schema & NaN Filter', 'Completeness Check')
    g2.metric('Stage 2 Gate', 'Canonical AA Check', '20 Standard Residues')
    g3.metric('Stage 3 Gate', '3D Geometry Bounds', '0.8 Å - 150 Å & SASA')
    g4.metric('Stage 4 Guard', '99% LOPO AUC Retention', 'Anti-Forgetting Lock')

    sample_template = bench_df[bundle['feature_cols'] + ['target_id', 'mutation', 'wt_aa', 'mut_aa', 'escape_label']].head(12)
    st.download_button(
        label='📄 Download Standardized Experimental Submission Template (CSV)',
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

        if len(clean_df) > 0 and st.button('⚡ Execute Confidence-Weighted Adaptive Calibration', type='primary'):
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
                            label='⬇️ Download Calibrated Adaptive Ensemble Checkpoint (.joblib)',
                            data=f_ckpt.read(),
                            file_name='drugescape_adaptive_v2_2_calibrated.joblib'
                        )
            else:
                st.error(f"Update Blocked by Regression Guard: {res.get('status')}")
                st.json(res)

# =========================================================================
# TAB 4: MULTI-DRUG RESISTANCE REALIGNMENT
# =========================================================================
with tab4:
    st.markdown('<div class="section-card"><strong>Multi-Drug Resistance Realignment:</strong> Compare escape vulnerability indices, viable 1-nt escape burdens, and predicted high-alert mutation overlaps across targeted oncology inhibitors to guide therapy selection and next-generation drug design.</div>', unsafe_allow_html=True)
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
        md_png = generate_680dpi_multidrug_png(
            comp_df['Oncology System'].tolist(),
            comp_df['Vulnerability Index (0-100)'].tolist(),
            comp_df['High-Alert Escape Variants'].tolist()
        )
        st.download_button(
            label='⬇/️ Download Multi-Drug Realignment Figure (680 DPI PNG)',
            data=md_png,
            file_name='DrugEscapeDMS_MultiDrug_Realignment_680dpi.png',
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
            label='⬇️ Download Comparative Resilience Table (CSV)',
            data=comp_df.to_csv(index=False).encode('utf-8'),
            file_name='DrugEscapeDMS_MultiDrug_Comparison.csv',
            mime='text/csv'
        )

# =========================================================================
# TAB 5: METHODOLOGY
# =========================================================================
with tab5:
    st.markdown('Methodology & Validation Architecture: Complete mathematical formulation, Dual-Constraint biophysical & evolutionary coupling, machine-learning ensemble specifications, and strict 4-Fold Leave-One-Protein-Out (LOPO) cross-validation benchmarks.', unsafe_allow_html=True)
    m_left, m_right = st.columns([1.15, 1.0])
    with m_left:
        st.markdown("\n### 1. Dual-Constraint Biophysical & Evolutionary Formulation\nTraditional variant effect predictors evaluate either sequence conservation alone (ignoring ligand structure) or protein–ligand binding affinity alone (misclassifying lethal, unfolded core mutations as drug-resistant). DrugEscapeDMS resolves this paradox by modeling two simultaneous biological constraints across all \\(L \\\\times 19\\) single-amino-acid substitutions:\n* Drug-Binding Perturbation Constraint: Quantifies direct heavy-atom pocket contact shells (\\(4\\\\text{{ Å}}\\) and \\(6\\\\text{{ Å}}\\)), exponential proximity-weighted side-chain steric volume clash, formal charge shifts, binding-cleft polarity inversions, and long-range mechanical pocket coupling computed from the Moore–Penrose pseudoinverse (\\(\\\\Gamma ^{+}\\\)) of the \\(C_{\\\\alpha }\\) Gaussian Elastic Network Model (\\(r_c = 10.0\\\\text{{ Å}}\\)).\n* Native Fold & Evolutionary Viability Constraint: Quantifies wild-type relative solvent-accessible surface area (FreeSASA Lee–Richards probe \\(1.4\\\\text{{ Å}}\\)), hydrophobic core destabilization penalties, pre-trained deep protein language model log-likelihood ratios (ESM-2, esm2_t33_650M_UR50D), and vertebrate genetic-code minimum nucleotide substitution paths (\\(1\\\\text{{-nt}}\\) vs. \\(2/3\\\\text{{-nt}}\\) clinical reachability).\n### 2. Scale-Invariant Hybrid Machine Learning Ensemble\nTo prevent cross-protein domain-length drift, structural and elastic-network descriptors undergo within-protein standardization (z-score transformation) prior to inference by a calibrated 3-Model Supervised Ensemble:\n1. Regularized Extreme Gradient Boosting (XGBoost): Depth-constrained trees (max_depth=2, L₁/L₂ regularized, \\(\\\\sqrt{{N_{{-}}/N_{{+}}}}\\) class-balanced) capturing non-linear steric–allosteric interactions.\n2. Leaf-Wise Gradient Boosting (LightGBM): Independent leaf-wise decision ensemble (num_leaves=4, min_child_samples=15).\n3. Standardized L₂-Penalized Logistic Meta-Classifier: Smooth probability calibration, yielding both mean Escape Probability and inter-model Epistatic Uncertainty (\\(\\\\pm \\\\text{{SD}}\\)).\n")
    with m_right:
        st.markdown('### 3. Leave-One-Protein-Out (LOPO) Generalization Benchmark')
        st.markdown(
            'Evaluated across 22,040 single-amino-acid variants spanning four distinct oncology kinase–inhibitor '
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
