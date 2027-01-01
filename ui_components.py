import io
import json
import base64
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st
import plotly.graph_objects as go
import streamlit.components.v1 as components

EXPORT_DPI = 900

AA_BIOCHEM_ORDER = [
    'G', 'A', 'V', 'L', 'I', 'M', 'P',
    'F', 'W', 'Y',
    'S', 'T', 'C', 'N', 'Q',
    'K', 'R', 'H',
    'D', 'E'
]

AA_GROUP_LABELS = {
    'G': 'G (Special)', 'P': 'P (Special)', 'C': 'C (Special)',
    'A': 'A (Hydrophobic)', 'V': 'V (Hydrophobic)', 'L': 'L (Hydrophobic)',
    'I': 'I (Hydrophobic)', 'M': 'M (Hydrophobic)',
    'F': 'F (Aromatic)', 'W': 'W (Aromatic)', 'Y': 'Y (Aromatic)',
    'S': 'S (Polar)', 'T': 'T (Polar)', 'N': 'N (Polar)', 'Q': 'Q (Polar)',
    'K': 'K (+ Charged)', 'R': 'R (+ Charged)', 'H': 'H (+ Charged)',
    'D': 'D (- Charged)', 'E': 'E (- Charged)'
}


def render_interactive_3d_viewer(pdb_text: str, highlight_residues: list, ligand_resname: str, target_name: str, viewer_key: str = 'v3d_1'):
    hot_res = [int(r) for r in highlight_residues[:12]]
    res_js = json.dumps(hot_res)
    pdb_js = json.dumps(pdb_text)
    safe_name = target_name.replace(' ', '_')
    cdn_3dmol = 'https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.1/3Dmol-min.js'

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<script src="{{cdn_3dmol}}"></script>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #ffffff; }}
  .toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 6px; padding: 7px 10px; background: #f8fafc;
    border: 1px solid #cbd5e1; border-bottom: none; border-radius: 10px 10px 0 0;
  }}
  .btn-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 5px; }}
  .tbtn {{
    display: inline-flex; align-items: center; justify-content: center;
    width: auto !important; height: 28px; padding: 0 10px;
    background: #ffffff; border: 1px solid #cbd5e1; color: #0f172a;
    border-radius: 6px; font-size: 11.5px; font-weight: 600; cursor: pointer;
  }}
  .tbtn:hover {{ background: #e2e8f0; }}
  .tbtn-exp {{
    background: #0f766e; border: 1px solid #0f766e; color: #ffffff;
  }}
  .tbtn-exp:hover {{ background: #115e59; }}
  #container_{{viewer_key}} {{
    width: 100%; height: 425px; position: relative;
    border: 1px solid #cbd5e1; overflow: hidden; background: #ffffff;
  }}
  .legend-bar {{
    display: flex; flex-wrap: wrap; gap: 14px; font-size: 11px; color: #334155;
    padding: 6px 10px; background: #f8fafc;
    border: 1px solid #cbd5e1; border-top: none; border-radius: 0 0 10px 10px;
  }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }}
</style>
</head>
<body>
  <div class="toolbar">
    <div class="btn-row">
      <button class="tbtn" onclick="zoomIn()">+ Zoom In</button>
      <button class="tbtn" onclick="zoomOut()">- Zoom Out</button>
      <button class="tbtn" onclick="resetCam()">Reset View</button>
      <button class="tbtn" onclick="toggleSpin()" id="spinBtn">Spin: Off</button>
      <button class="tbtn" onclick="toggleLbl()" id="lblBtn">Labels: On</button>
    </div>
    <div class="btn-row">
      <button class="tbtn tbtn-exp" onclick="exportExactPose900DPI()">Download Exact View (900 DPI PNG)</button>
    </div>
  </div>
  <div id="container_{viewer_key}"></div>
  <div class="legend-bar">
    <span><span class="dot" style="background:#94a3b8;"></span>Protein (Left-Drag: Rotate | Scroll: Zoom | Right-Drag: Pan)</span>
    <span><span class="dot" style="background:#16a34a;"></span>Drug ({{ligand_resname}})</span>
    <span><span class="dot" style="background:#e11d48;"></span>Top Escape Hotspots</span>
  </div>
<script>
  let viewer = null, spinning = false, labelsOn = true;
  let hotRes = {{res_js}};
  let pdbData = {{pdb_js}};

  function drawLabels() {{
    viewer.removeAllLabels();
    if (labelsOn) {{
      for (let r of hotRes) {{
        viewer.addResLabels({{resi: r, atom: "CA"}}, {{
          fontSize: 11, fontColor: "#0f172a",
          backgroundColor: "#ffe4e6", backgroundOpacity: 0.88,
          borderThickness: 1, borderColor: "#e11d48"
        }});
      }}
    }}
  }}

  window.addEventListener("load", function() {{
    let el = document.getElementById("container_{viewer_key}");
    viewer = $3Dmol.createViewer(el, {{
      backgroundColor: "white",
      antialias: true,
      preserveDrawingBuffer: true
    }});
    viewer.addModel(pdbData, "pdb");
    viewer.setStyle({{}}, {{cartoon: {{color: "#cbd5e1", opacity: 0.88}}}});
    viewer.setStyle({{resn: "{ligand_resname}"}}, {{stick: {{colorscheme: "greenCarbon", radius: 0.26}}}});
    if (hotRes.length > 0) {{
      viewer.setStyle({{resi: hotRes}}, {{
        stick: {{color: "#e11d48", radius: 0.22}},
        cartoon: {{color: "#e11d48", opacity: 0.95}}
      }});
    }}
    drawLabels();
    viewer.zoomTo({{resn: "{ligand_resname}"}});
    viewer.zoom(0.88);
    viewer.render();
  }});

  function zoomIn() {{ if (viewer) {{ viewer.zoom(1.22); viewer.render(); }} }}
  function zoomOut() {{ if (viewer) {{ viewer.zoom(0.82); viewer.render(); }} }}
  function resetCam() {{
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
    document.getElementById("spinBtn").innerText = spinning ? "Spin: On" : "Spin: Off";
  }}
  function toggleLbl() {{
    if (!viewer) return;
    labelsOn = !labelsOn;
    drawLabels();
    viewer.render();
    document.getElementById("lblBtn").innerText = labelsOn ? "Labels: On" : "Labels: Off";
  }}

  function crc32(buf) {{
    let c = -1;
    for (let i = 0; i < buf.length; i++) {{
      c = (c >>> 8) ^ crcTable[(c ^ buf[i]) & 0xff];
    }}
    return (c ^ (-1)) >>> 0;
  }}
  const crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {{
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    crcTable[n] = c >>> 0;
  }}

  function inject900DpiPhysChunk(pngBytes) {{
    const ppm = 35433;
    const chunk = new Uint8Array(21);
    const dv = new DataView(chunk.buffer);
    dv.setUint32(0, 9);
    chunk[4] = 112; chunk[5] = 72; chunk[6] = 89; chunk[7] = 115; // 'pHYs'
    dv.setUint32(8, ppm);
    dv.setUint32(12, ppm);
    chunk[16] = 1; // meters
    const crc = crc32(chunk.subarray(4, 17));
    dv.setUint32(17, crc);

    const out = new Uint8Array(pngBytes.length + chunk.length);
    out.set(pngBytes.subarray(0, 33), 0);
    out.set(chunk, 33);
    out.set(pngBytes.subarray(33), 33 + chunk.length);
    return out;
  }}

  function exportExactPose900DPI() {{
    if (!viewer) return;
    viewer.render();
    let srcCanvas = document.querySelector("#container_{viewer_key} canvas");
    if (!srcCanvas) return;

    const targetW = 3600;
    const targetH = 2700;
    let outCanvas = document.createElement("canvas");
    outCanvas.width = targetW;
    outCanvas.height = targetH;
    let ctx = outCanvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, targetW, targetH);

    let sc = Math.min(targetW / srcCanvas.width, targetH / srcCanvas.height);
    let dw = srcCanvas.width * sc;
    let dh = srcCanvas.height * sc;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(srcCanvas, (targetW - dw) / 2, (targetH - dh) / 2, dw, dh);

    let dataUrl = outCanvas.toDataURL("image/png");
    let binStr = atob(dataUrl.split(",")[1]);
    let rawBytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) rawBytes[i] = binStr.charCodeAt(i);
    let dpiBytes = inject900DpiPhysChunk(rawBytes);

    let blob = new Blob([dpiBytes], {{type: "image/png"}});
    let url = URL.createObjectURL(blob);
    let a = document.createElement("a");
    a.href = url;
    a.download = "{safe_name}_3D_CustomPose_900dpi.png";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }}
</script>
</body>
</html>"""
    components.html(html, height=505)


def build_scientific_heatmap_plotly(df_sub: pd.DataFrame, title_label: str, top_n_positions: int = 35):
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
        xaxis=dict(title='Wild-Type Residue & Position', tickangle=-45, tickfont=dict(size=10)),
        yaxis=dict(title='Substituted Amino Acid (Biochemical Group)', tickfont=dict(size=10), autorange='reversed'),
        height=495,
        margin=dict(l=10, r=10, t=42, b=55),
        plot_bgcolor='#e2e8f0'
    )
    return fig, piv

@st.cache_data(show_spinner=False)
def generate_900dpi_heatmap_png(piv_values: np.ndarray, x_labels: list, y_labels: list, title_text: str) -> bytes:
    w_in = max(8.5, min(14.5, len(x_labels) * 0.22 + 2.5))
    fig, ax = plt.subplots(figsize=(w_in, 5.8), dpi=900)
    masked = np.ma.masked_invalid(piv_values)
    cmap = plt.cm.RdYlBu_r
    cmap.set_bad(color='#cbd5e1')
    im = ax.imshow(masked, aspect='auto', cmap=cmap, vmin=0.0, vmax=max(0.8, float(np.nanmax(piv_values)) if piv_values.size else 0.8))
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=60, ha='right', fontsize=7.5)
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.set_xlabel('Wild-Type Residue & Sequence Position', fontsize=10, fontweight='bold', labelpad=8)
    ax.set_ylabel('Mutant Amino Acid (Biochemical Group)', fontsize=10, fontweight='bold')
    ax.set_title(f'{title_text}', fontsize=11.5, fontweight='bold', pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label('Predicted Drug-Escape Probability', fontsize=9.5, fontweight='bold')
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=900, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()

@st.cache_data(show_spinner=False)
def generate_900dpi_profile_png(resnums: list, mean_probs: list, max_probs: list, target_label: str) -> bytes:
    fig, ax = plt.subplots(figsize=(9.2, 3.8), dpi=900)
    ax.fill_between(resnums, mean_probs, color='#93c5fd', alpha=0.35, label='Mean Positional Escape Probability')
    ax.plot(resnums, mean_probs, color='#1d4ed8', lw=1.4)
    ax.plot(resnums, max_probs, color='#dc2626', lw=1.1, alpha=0.85, label='Peak Positional Escape Probability')
    ax.axhline(0.45, color='#991b1b', ls='--', lw=1.0, label='High-Alert Clinical Threshold (0.45)')
    ax.set_xlabel('Protein Residue Position', fontsize=10, fontweight='bold')
    ax.set_ylabel('Escape Probability', fontsize=10, fontweight='bold')
    ax.set_title(f'{target_label} | Per-Residue Drug-Escape Vulnerability Profile', fontsize=11, fontweight='bold')
    ax.set_ylim(0, min(1.02, max(max_probs) * 1.15 if max_probs else 1.0))
    ax.legend(loc='upper right', fontsize=8, frameon=True)
    ax.grid(True, linestyle=':', alpha=0.45)
    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=900, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()

@st.cache_data(show_spinner=False)
def generate_900dpi_regime_png(regimes: list, counts: list, target_label: str) -> bytes:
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
    fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=900)
    wedges, _, autotexts = ax.pie(
        counts, labels=None,
        autopct=lambda pct: f'{pct:.1f}%' if pct >= 2.0 else '',
        pctdistance=0.76, startangle=140, colors=colors,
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
    fig.savefig(buf, format='png', dpi=900, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()

def build_mutation_mechanistic_card_900dpi(row: pd.Series, target_label: str):
    prox_score = float(np.clip(np.exp(-row['min_dist_to_ligand'] / 6.0), 0.0, 1.0))
    steric_score = float(np.clip(row['steric_clash_proxy'] / 25.0, 0.0, 1.0))
    fold_keep = float(np.clip(1.0 / (1.0 + np.exp(row['z_fold_penalty'])), 0.0, 1.0))
    allo_score = float(np.clip((row['z_allosteric_coupling'] + 1.5) / 4.0, 0.0, 1.0))
    codon_score = float(row['is_single_nt_accessible'])
    pillars = ['3D Pocket Proximity', 'Steric / Clash Shock', 'Native Fold Viability', 'GNM Allosteric Coupling', '1-nt Codon Accessibility']
    vals = [prox_score, steric_score, fold_keep, allo_score, codon_score]
    colors = ['#1e3a8a', '#e11d48', '#0d9488', '#7c3aed', '#ea580c']
    fig, ax = plt.subplots(figsize=(6.8, 3.3), dpi=900)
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
    fig.savefig(buf, format='png', dpi=900, bbox_inches='tight')
    plt.close(fig)
    reasons = []
    if row['min_dist_to_ligand'] <= 5.0:
        reasons.append(f"direct binding-pocket contact ({row['min_dist_to_ligand']:.2f} Å from drug)")
    else:
        reasons.append(f"distal allosteric coupling ({row['min_dist_to_ligand']:.2f} Å from drug)")
    if row['steric_clash_proxy'] >= 10.0:
        reasons.append(f"pronounced steric occlusion (score {row['steric_clash_proxy']:.1f})")
    if row['is_single_nt_accessible'] == 1:
        reasons.append("clinically reachable via a single-nucleotide substitution (1-nt)")
    else:
        reasons.append(f"requires {int(row['min_nt_substitutions'])} nucleotide substitutions")
    if fold_keep >= 0.5:
        reasons.append("preserves native hydrophobic core folding")
    else:
        reasons.append("incurs elevated structural destabilization penalty")
    verdict = f"Mechanistic Verdict ({row['mutation']}): Driven by " + ", ".join(reasons) + "."
    return buf.getvalue(), verdict

@st.cache_data(show_spinner=False)
def generate_900dpi_multidrug_png(systems: list, vuln_scores: list, high_counts: list) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2), dpi=900)
    x = np.arange(len(systems))
    bar_cols = ['#0f766e', '#1d4ed8', '#d97706', '#be123c', '#7c3aed']
    b1 = ax1.bar(x, vuln_scores, color=bar_cols[:len(systems)], edgecolor='#0f172a', width=0.55)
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
    fig.savefig(buf, format='png', dpi=900, bbox_inches='tight')
    plt.close(fig)
    return buf.getvalue()

def render_professional_escape_table(df_source: pd.DataFrame, top_k: int = 30):
    sub = df_source.head(top_k).copy().reset_index(drop=True)
    sub.insert(0, 'Rank', np.arange(1, len(sub) + 1))
    regime_col = 'predicted_regime' if 'predicted_regime' in sub.columns else 'biophysical_regime'
    sub['Codon_Path'] = np.where(sub['is_single_nt_accessible'] == 1, '1-nt (High Clinical Risk)', sub['min_nt_substitutions'].astype(str) + '-nt (Multi-Step)')
    sub['Regime_Badge'] = sub[regime_col].astype(str).str.replace('_', ' ')
    cols = ['Rank', 'mutation', 'escape_probability', 'epistatic_uncertainty', 'min_dist_to_ligand', 'steric_clash_proxy', 'Codon_Path', 'Regime_Badge']
    st.dataframe(
        sub[cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            'Rank': st.column_config.NumberColumn('Rank', format='#%d', width='small'),
            'mutation': st.column_config.TextColumn('Variant', width='small'),
            'escape_probability': st.column_config.ProgressColumn('Escape Probability', format='%.4f', min_value=0.0, max_value=1.0),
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
    api_url = 'github.com'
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
    commit_body = {'message': f'Adaptive continual learning update: +{len(new_clean_df)} quality-gated variants', 'content': b64_content, 'branch': 'main'}
    if sha:
        commit_body['sha'] = sha
    put_r = requests.put(api_url, headers=headers, json=commit_body, timeout=25)
    if put_r.status_code in (200, 201):
        return True, f'Persisted {len(merged)} verified community variants to GitHub.'
    return False, f'GitHub API HTTP {put_r.status_code}: {put_r.text[:160]}'
