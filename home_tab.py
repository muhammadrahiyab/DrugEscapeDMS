import streamlit as st
import streamlit.components.v1 as components

SCIENTIFIC_ANIM_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset='utf-8'>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; padding: 0; background: #ffffff; overflow: hidden; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  .viz-box { position: relative; width: 100%; height: 315px; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; }
  canvas { display: block; width: 100%; height: 278px; }
  .viz-footer { display: flex; justify-content: space-between; align-items: center; padding: 6px 14px; border-top: 1px solid #f1f5f9; background: #fafafa; border-radius: 0 0 10px 10px; font-size: 11px; color: #334155; font-weight: 500; }
  .leg { display: flex; gap: 14px; align-items: center; }
  .sw { display: inline-block; width: 10px; height: 3px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }
  .sw-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }
</style>
</head>
<body>
<div class='viz-box'>
  <canvas id='sciCanvas'></canvas>
  <div class='viz-footer'>
    <div class='leg'>
      <span><span class='sw' style='background:#1e3a5f;'></span>Kinase Cleft Ribbon</span>
      <span><span class='sw-dot' style='background:#0f766e;'></span>Inhibitor</span>
      <span><span class='sw-dot' style='background:#be123c;'></span>Gatekeeper Steric Escape</span>
    </div>
    <span style='color:#64748b; font-size:10.5px;'>Dual-Constraint Mechanism</span>
  </div>
</div>
<script>
const canvas = document.getElementById('sciCanvas');
const ctx = canvas.getContext('2d');
let W, H;
function resize() {
  const dpr = window.devicePixelRatio || 1;
  W = canvas.clientWidth; H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
resize(); window.addEventListener('resize', resize);

const ribbonPts = [];
const N_RIB = 72;
for (let i = 0; i < N_RIB; i++) {
  const t = i / (N_RIB - 1);
  const arc = -Math.PI * 0.85 + t * Math.PI * 1.7;
  const helixAng = t * Math.PI * 7.5;
  const R = 78 + 14 * Math.sin(t * Math.PI);
  const x = R * Math.cos(arc) + 9 * Math.cos(helixAng);
  const y = R * Math.sin(arc) * 0.72 + 12 * Math.sin(helixAng);
  const z = 28 * Math.sin(arc * 1.5) + 10 * Math.cos(helixAng);
  ribbonPts.push({x, y, z, t});
}

const drugAtoms = [
  {x:-24, y:-8, z:2}, {x:-12, y:-18, z:4}, {x:2, y:-12, z:2},
  {x:2, y:4, z:-2}, {x:-12, y:12, z:-4}, {x:-24, y:4, z:-1},
  {x:16, y:-19, z:5}, {x:28, y:-9, z:3}, {x:28, y:7, z:-1}, {x:16, y:13, z:-3}
];
const drugBonds = [[0,1],[1,2],[2,3],[3,4],[4,5],[5,0],[2,6],[6,7],[7,8],[8,9],[9,3]];

const GK_IDX = 34;
const ALLO_IDX = 56;

function project(p, rotY, rotX) {
  const cy = Math.cos(rotY), sy = Math.sin(rotY);
  const cx = Math.cos(rotX), sx = Math.sin(rotX);
  const x1 = p.x * cy - p.z * sy;
  const z1 = p.x * sy + p.z * cy;
  const y2 = p.y * cx - z1 * sx;
  const z2 = p.y * sx + z1 * cx;
  const fov = 380 / (380 + z2);
  return { px: W * 0.5 + x1 * fov, py: H * 0.5 + y2 * fov, z: z2, fov };
}

let tick = 0;
function draw() {
  ctx.clearRect(0, 0, W, H);
  tick += 0.012;
  const rotY = Math.sin(tick * 0.45) * 0.42;
  const rotX = 0.22 + Math.cos(tick * 0.35) * 0.12;
  const escapePhase = 0.5 + 0.5 * Math.sin(tick * 1.15);

  const pRib = ribbonPts.map(p => project(p, rotY, rotX));
  const recoilX = escapePhase * 9.5;
  const recoilY = -escapePhase * 3.5;
  const pDrug = drugAtoms.map(a => project({x: a.x + recoilX, y: a.y + recoilY, z: a.z}, rotY, rotX));

  ctx.strokeStyle = 'rgba(226, 232, 240, 0.45)';
  ctx.lineWidth = 0.6;
  for (let gx = 40; gx < W; gx += 40) { ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }
  for (let gy = 40; gy < H; gy += 40) { ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }

  for (let i = 0; i < pRib.length - 1; i++) {
    const a = pRib[i], b = pRib[i + 1];
    const depthAlpha = Math.max(0.28, Math.min(0.95, 0.72 - (a.z / 160)));
    const distToGK = Math.abs(i - GK_IDX);
    ctx.beginPath();
    ctx.moveTo(a.px, a.py);
    ctx.lineTo(b.px, b.py);
    if (distToGK < 5) {
      ctx.strokeStyle = 'rgba(190, 18, 60, ' + (0.45 + 0.5 * escapePhase) + ')';
      ctx.lineWidth = 7.5 * a.fov;
    } else {
      ctx.strokeStyle = 'rgba(30, 58, 95, ' + depthAlpha.toFixed(2) + ')';
      ctx.lineWidth = 6.2 * a.fov;
    }
    ctx.lineCap = 'round';
    ctx.stroke();
  }

  const gk = pRib[GK_IDX];
  const dAnchor = pDrug[0];
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(gk.px, gk.py);
  ctx.lineTo(dAnchor.px, dAnchor.py);
  ctx.strokeStyle = 'rgba(15, 118, 110, ' + (0.85 * (1 - escapePhase * 0.8)).toFixed(2) + ')';
  ctx.lineWidth = 1.6;
  ctx.stroke();
  ctx.restore();

  const allo = pRib[ALLO_IDX];
  ctx.save();
  ctx.setLineDash([2, 3]);
  ctx.beginPath();
  ctx.moveTo(gk.px, gk.py);
  ctx.quadraticCurveTo(W * 0.5, H * 0.85, allo.px, allo.py);
  ctx.strokeStyle = 'rgba(100, 116, 139, 0.45)';
  ctx.lineWidth = 1.1;
  ctx.stroke();
  ctx.restore();

  ctx.strokeStyle = '#0f766e';
  ctx.lineWidth = 2.4;
  for (let [i, j] of drugBonds) {
    ctx.beginPath();
    ctx.moveTo(pDrug[i].px, pDrug[i].py);
    ctx.lineTo(pDrug[j].px, pDrug[j].py);
    ctx.stroke();
  }
  for (let a of pDrug) {
    ctx.beginPath();
    ctx.arc(a.px, a.py, 4.0 * a.fov, 0, Math.PI * 2);
    ctx.fillStyle = '#0d9488';
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.1;
    ctx.stroke();
  }

  const stericR = 9 + escapePhase * 15;
  ctx.beginPath();
  ctx.arc(gk.px, gk.py, stericR, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(190, 18, 60, ' + (0.08 + 0.14 * escapePhase).toFixed(2) + ')';
  ctx.fill();
  ctx.strokeStyle = 'rgba(190, 18, 60, ' + (0.35 + 0.45 * escapePhase).toFixed(2) + ')';
  ctx.lineWidth = 1.2;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(gk.px, gk.py, 5.5 * gk.fov, 0, Math.PI * 2);
  ctx.fillStyle = '#be123c';
  ctx.fill();

  ctx.fillStyle = '#0f172a';
  ctx.font = '600 10.5px -apple-system, BlinkMacSystemFont, sans-serif';
  ctx.fillText('Gatekeeper Escape', gk.px - 44, gk.py - stericR - 6);
  ctx.fillStyle = '#0f766e';
  ctx.fillText('Inhibitor', pDrug[7].px + 8, pDrug[7].py + 3);

  requestAnimationFrame(draw);
}
draw();
</script>
</body>
</html>"""

def render_home_tab(bench_df):
    hero_left, hero_right = st.columns([1.22, 1.0], gap='large')
    with hero_left:
        st.markdown("""<div style='padding-top:0.65rem;'>
          <div class='editorial-kicker'>Computational Oncology &amp; Structural Bioinformatics</div>
          <h1 class='editorial-h1'>DrugEscapeDMS:<br>Virtual Drug Resistance Deep Mutational Scanning</h1>
          <p class='editorial-lead'>A physics-informed, evolutionary, and adaptive machine-learning platform for decoding complete <i>L &times; 19</i> single-amino-acid drug-escape landscapes, 3D structural resistance hotspots, and multi-inhibitor vulnerability profiles across targeted cancer therapies.</p>
        </div>""", unsafe_allow_html=True)
    with hero_right:
        components.html(SCIENTIFIC_ANIM_HTML, height=325)

    st.markdown('<div class="editorial-sec-title">Core Analytical Modules</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3, gap='large')
    with m1:
        st.markdown("""<div class='mod-item'><div class='mod-title'>Oncology Benchmark Landscapes</div><p class='mod-desc'>Inspect validated kinase-inhibitor systems with biochemically grouped mutational heatmaps, interactive 3D binding-pocket pose capture (900 DPI PNG), and single-variant mechanistic diagnostics.</p></div>""", unsafe_allow_html=True)
    with m2:
        st.markdown("""<div class='mod-item'><div class='mod-title'>Live Target-Drug Virtual DMS</div><p class='mod-desc'>Retrieve any RCSB PDB co-crystal structure or upload a custom docked .pdb complex to compute complete L &times; 19 resistance landscapes, residue vulnerability profiles, and downloadable CSV matrices.</p></div>""", unsafe_allow_html=True)
    with m3:
        st.markdown("""<div class='mod-item'><div class='mod-title'>Continual Calibration &amp; Realignment</div><p class='mod-desc'>Submit experimentally confirmed variants through a 4-stage biophysical quality gate and 99% LOPO regression guard, and compare escape vulnerability across clinical inhibitors side-by-side.</p></div>""", unsafe_allow_html=True)

    st.markdown('<div class="editorial-sec-title">Platform Summary &amp; Validated Benchmark Performance</div>', unsafe_allow_html=True)
    st.markdown(f"""<div class='stat-strip'>
      <div class='stat-cell'><div class='stat-label'>Platform release</div><div class='stat-val'>v2.3.0</div><div class='stat-note'>Open-access production server</div></div>
      <div class='stat-cell'><div class='stat-label'>LOPO cross-validation AUC</div><div class='stat-val'>0.9375</div><div class='stat-note'>+9.1% vs. 3D proximity baseline</div></div>
      <div class='stat-cell'><div class='stat-label'>Top-1% escape enrichment</div><div class='stat-val'>31.83&times;</div><div class='stat-note'>Over random mutational screening</div></div>
      <div class='stat-cell'><div class='stat-label'>Benchmark variants evaluated</div><div class='stat-val'>{len(bench_df):,}</div><div class='stat-note'>4 validated oncology complexes</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="principle-block">Dual-Constraint Scientific Principle: True clinical drug resistance requires simultaneously disrupting small-molecule binding (via direct steric occlusion, electrostatic shift, or Gaussian Elastic Network allosteric coupling) while preserving native protein fold viability (FreeSASA burial and ESM-2 evolutionary constraints) and single-nucleotide genetic accessibility.</div>', unsafe_allow_html=True)
