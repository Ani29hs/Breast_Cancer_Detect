import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import pickle

st.set_page_config(
    page_title="OnchoScan AI · Breast Cancer Detection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,400;0,700;1,400;1,700&family=IBM+Plex+Mono:wght@300;400;500&display=swap');

:root {
  --bg:      #04080f;
  --text:    #dde4f0;
  --muted:   #3d4f66;
  --accent:  #4f8ef7;
  --accent2: #7c6aff;
  --mono:    'IBM Plex Mono', monospace;
}

html, body,
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section[data-testid="stMain"],
.main, .block-container {
  background: var(--bg) !important;
  font-family: 'Sora', sans-serif !important;
  color: var(--text) !important;
}

[data-testid="stAppViewContainer"]::before {
  content: '';
  position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background-image:
    linear-gradient(rgba(79,142,247,0.028) 1px, transparent 1px),
    linear-gradient(90deg, rgba(79,142,247,0.028) 1px, transparent 1px);
  background-size: 60px 60px;
}
[data-testid="stAppViewContainer"]::after {
  content: '';
  position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background:
    radial-gradient(ellipse 60% 45% at 10% 5%, rgba(79,142,247,0.08) 0%, transparent 65%),
    radial-gradient(ellipse 50% 40% at 90% 90%, rgba(124,106,255,0.07) 0%, transparent 60%);
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 !important; max-width: 100% !important; position: relative; z-index: 1; }
.element-container { margin-bottom: 0 !important; }
div[data-testid="stVerticalBlock"] > div { gap: 0 !important; }

/* Buttons */
.stButton > button {
  all: unset !important;
  cursor: pointer !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  width: 100% !important;
  font-family: 'Sora', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.82rem !important;
  letter-spacing: 0.04em !important;
  border-radius: 10px !important;
  height: 44px !important;
  padding: 0 1.2rem !important;
  box-sizing: border-box !important;
  transition: all 0.22s ease !important;
  background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
  color: #fff !important;
  box-shadow: 0 0 24px rgba(79,142,247,0.25), 0 2px 12px rgba(0,0,0,0.4) !important;
}
.stButton > button:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 0 40px rgba(79,142,247,0.4), 0 6px 20px rgba(0,0,0,0.5) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* Number inputs */
.stNumberInput label {
  font-family: var(--mono) !important;
  font-size: 0.64rem !important;
  color: var(--muted) !important;
  font-weight: 400 !important;
  letter-spacing: 0.1em !important;
  text-transform: uppercase !important;
  margin-bottom: 4px !important;
}
.stNumberInput > div > div {
  background: rgba(255,255,255,0.03) !important;
  border: 1px solid rgba(255,255,255,0.07) !important;
  border-radius: 8px !important;
  transition: all 0.2s !important;
}
.stNumberInput > div > div:focus-within {
  border-color: rgba(79,142,247,0.45) !important;
  background: rgba(79,142,247,0.04) !important;
  box-shadow: 0 0 0 3px rgba(79,142,247,0.08) !important;
}
.stNumberInput input {
  background: transparent !important;
  border: none !important;
  color: var(--text) !important;
  font-family: var(--mono) !important;
  font-size: 0.84rem !important;
}
</style>
""", unsafe_allow_html=True)

if "page"    not in st.session_state: st.session_state.page    = "landing"
if "example" not in st.session_state: st.session_state.example = None

MALIGNANT_EXAMPLE = {
    "radius_mean": 20.57, "texture_mean": 17.77, "perimeter_mean": 132.9,
    "area_mean": 1326.0, "smoothness_mean": 0.08474, "concavity_mean": 0.1980,
    "concave_points_mean": 0.1045, "symmetry_mean": 0.1810,
    "radius_worst": 24.99, "area_worst": 1956.0,
}
BENIGN_EXAMPLE = {
    "radius_mean": 11.42, "texture_mean": 20.38, "perimeter_mean": 77.58,
    "area_mean": 386.1, "smoothness_mean": 0.13250, "concavity_mean": 0.02832,
    "concave_points_mean": 0.01461, "symmetry_mean": 0.2100,
    "radius_worst": 14.91, "area_worst": 567.7,
}

# ══════════════════════════════════════════════════════════════════════════════
# LANDING PAGE
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "landing":
    components.html("""<!DOCTYPE html><html><head>
<meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,400;0,700;1,400;1,700&family=IBM+Plex+Mono:wght@300;400;500&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box;}
body{font-family:'Sora',sans-serif;background:transparent;color:#dde4f0;min-height:92vh;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:3rem 2rem 2rem;text-align:center;overflow:hidden;}
.pts{position:fixed;inset:0;pointer-events:none;z-index:0;}
.p{position:absolute;border-radius:50%;animation:rise linear infinite;}
@keyframes rise{0%{opacity:0;transform:translateY(100vh) scale(0);}8%{opacity:0.7;}92%{opacity:0.15;}100%{opacity:0;transform:translateY(-5vh) scale(1);}}
.wrap{position:relative;z-index:1;display:flex;flex-direction:column;align-items:center;max-width:680px;}
.badge{display:inline-flex;align-items:center;gap:0.5rem;background:rgba(79,142,247,0.08);border:1px solid rgba(79,142,247,0.2);border-radius:999px;padding:0.32rem 1rem;font-size:0.62rem;font-weight:600;letter-spacing:0.16em;text-transform:uppercase;color:#7fb3fa;margin-bottom:2rem;animation:fadeUp 0.6s 0.05s ease both;}
.bdot{width:5px;height:5px;border-radius:50%;background:#38c9a0;box-shadow:0 0 6px #38c9a0;animation:blink 2s ease infinite;}
@keyframes blink{0%,100%{opacity:1;}50%{opacity:0.2;}}
.eyebrow{font-family:'IBM Plex Mono',monospace;font-size:0.62rem;font-weight:300;letter-spacing:0.26em;text-transform:uppercase;color:#1e3040;margin-bottom:0.9rem;animation:fadeUp 0.6s 0.1s ease both;}
h1{font-family:'Playfair Display',serif;font-size:clamp(3.2rem,7.5vw,5.8rem);font-weight:400;line-height:0.95;letter-spacing:-0.01em;color:#e8eef8;margin-bottom:1.1rem;animation:fadeUp 0.7s 0.15s ease both;}
h1 em{font-style:italic;font-weight:700;background:linear-gradient(130deg,#4f8ef7,#9b8cff,#38c9a0);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;}
h1 .dim{color:#2a3a52;font-weight:300;}
.sub{font-size:0.92rem;font-weight:300;color:#3d4f66;max-width:440px;line-height:1.85;margin:0 auto 2.4rem;animation:fadeUp 0.7s 0.2s ease both;}
.stats{display:flex;border:1px solid rgba(255,255,255,0.06);border-radius:14px;overflow:hidden;background:rgba(8,14,26,0.7);margin-bottom:2rem;animation:fadeUp 0.7s 0.28s ease both;box-shadow:0 0 50px rgba(0,0,0,0.5),inset 0 1px 0 rgba(255,255,255,0.04);backdrop-filter:blur(20px);}
.stat{padding:1.1rem 2.2rem;border-right:1px solid rgba(255,255,255,0.05);}.stat:last-child{border-right:none;}
.sv{font-family:'Playfair Display',serif;font-size:2rem;font-weight:700;color:#c8d8f0;line-height:1;}
.sl{font-family:'IBM Plex Mono',monospace;font-size:0.55rem;letter-spacing:0.14em;text-transform:uppercase;color:#1a2a3a;margin-top:0.3rem;}
.chips{display:flex;gap:0.6rem;flex-wrap:wrap;justify-content:center;margin-bottom:2.4rem;animation:fadeUp 0.7s 0.36s ease both;}
.chip{display:flex;align-items:center;gap:0.4rem;font-size:0.68rem;color:#2a3a52;background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.05);border-radius:999px;padding:0.26rem 0.8rem;}
.cdot{width:4px;height:4px;border-radius:50%;background:#38c9a0;}
.disc{font-family:'IBM Plex Mono',monospace;font-size:0.58rem;color:#1a2a3a;margin-top:1.6rem;max-width:360px;letter-spacing:0.04em;animation:fadeUp 0.7s 0.44s ease both;}
@keyframes fadeUp{from{opacity:0;transform:translateY(20px);}to{opacity:1;transform:translateY(0);}}
</style></head><body>
<div class="pts" id="pts"></div>
<div class="wrap">
  <div class="badge"><div class="bdot"></div>AI-Powered Oncology &nbsp;·&nbsp; v2.0</div>
  <p class="eyebrow">Breast Cancer Detection System</p>
  <h1>Precision<br><em>oncology</em><br><span class="dim">diagnostics.</span></h1>
  <p class="sub">A validated ML model trained on digitized fine-needle aspirate biopsies — delivering clinical-grade tumor classification in under a second.</p>
  <div class="stats">
    <div class="stat"><div class="sv">97.4%</div><div class="sl">Accuracy</div></div>
    <div class="stat"><div class="sv">&lt;1s</div><div class="sl">Analysis</div></div>
    <div class="stat"><div class="sv">569</div><div class="sl">Training Cases</div></div>
    <div class="stat"><div class="sv">10</div><div class="sl">Biomarkers</div></div>
  </div>
  <div class="chips">
    <div class="chip"><div class="cdot"></div>Wisconsin Breast Cancer Dataset</div>
    <div class="chip"><div class="cdot"></div>Scikit-learn Pipeline</div>
    <div class="chip"><div class="cdot"></div>Standard-scaled Features</div>
    <div class="chip"><div class="cdot"></div>No data stored</div>
  </div>
  <p class="disc">⚠ For research & educational use only. Not a substitute for professional medical diagnosis.</p>
</div>
<script>
const pts=document.getElementById('pts');
const cols=['rgba(79,142,247,0.6)','rgba(56,201,160,0.5)','rgba(124,106,255,0.5)'];
for(let i=0;i<20;i++){
  const p=document.createElement('div');p.className='p';
  const s=Math.random()*2.2+0.7;
  p.style.cssText=`width:${s}px;height:${s}px;left:${Math.random()*100}%;animation-duration:${Math.random()*12+8}s;animation-delay:-${Math.random()*14}s;background:${cols[Math.floor(Math.random()*cols.length)]};`;
  pts.appendChild(p);
}
</script>
</body></html>""", height=680, scrolling=False)

    _, c, _ = st.columns([1.8, 1, 1.8])
    with c:
        if st.button("Begin Analysis →"):
            st.session_state.page = "app"
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# MAIN APP PAGE
# ══════════════════════════════════════════════════════════════════════════════
else:
    @st.cache_resource
    def load_model():
        m = pickle.load(open("model/cancer_model.pkl", "rb"))
        s = pickle.load(open("model/scalar.pkl", "rb"))
        return m, s

    try:
        model, scaler = load_model()
        model_loaded = True
    except Exception:
        model_loaded = False

    st.markdown("""
    <style>
    [data-testid="stButton"]:has(button[aria-label="← Back"]) button {
        background: transparent !important; border: 1px solid rgba(255,255,255,0.09) !important;
        color: #3d4f66 !important; box-shadow: none !important;
        font-size: 0.75rem !important; height: 34px !important; letter-spacing: 0.05em !important;
    }
    [data-testid="stButton"]:has(button[aria-label="← Back"]) button:hover {
        background: rgba(255,255,255,0.04) !important; border-color: rgba(255,255,255,0.15) !important;
        color: #7090a8 !important; transform: none !important; box-shadow: none !important;
    }
    button[aria-label="● Malignant"] {
        background: rgba(224,82,82,0.09) !important; border: 1px solid rgba(224,82,82,0.28) !important;
        color: #f09090 !important; box-shadow: none !important;
    }
    button[aria-label="● Malignant"]:hover {
        background: rgba(224,82,82,0.18) !important; border-color: rgba(224,82,82,0.45) !important;
        box-shadow: 0 0 16px rgba(224,82,82,0.18) !important; transform: none !important;
    }
    button[aria-label="● Benign"] {
        background: rgba(56,201,160,0.08) !important; border: 1px solid rgba(56,201,160,0.26) !important;
        color: #5ee0bc !important; box-shadow: none !important;
    }
    button[aria-label="● Benign"]:hover {
        background: rgba(56,201,160,0.16) !important; border-color: rgba(56,201,160,0.42) !important;
        box-shadow: 0 0 16px rgba(56,201,160,0.16) !important; transform: none !important;
    }
    [data-testid="stButton"]:has(button[aria-label="Run Analysis"]) button {
        background: linear-gradient(135deg, #4f8ef7, #7c6aff) !important; border: none !important;
        color: #fff !important; box-shadow: 0 0 36px rgba(79,142,247,0.35), 0 4px 16px rgba(0,0,0,0.5) !important;
        font-size: 0.85rem !important; height: 50px !important; letter-spacing: 0.08em !important;
        text-transform: uppercase !important; border-radius: 12px !important;
    }
    [data-testid="stButton"]:has(button[aria-label="Run Analysis"]) button:hover {
        box-shadow: 0 0 55px rgba(79,142,247,0.5), 0 8px 26px rgba(0,0,0,0.6) !important;
        transform: translateY(-3px) !important;
    }
    </style>
    """, unsafe_allow_html=True)

    # Navbar
    st.markdown("""
    <div style="padding:1.4rem 3rem 0;display:flex;align-items:center;justify-content:space-between;position:relative;z-index:1;">
      <div style="display:flex;align-items:center;gap:0.85rem;">
        <div style="width:44px;height:44px;border-radius:12px;background:linear-gradient(135deg,#4f8ef7,#7c6aff);display:flex;align-items:center;justify-content:center;font-size:1.25rem;box-shadow:0 0 20px rgba(79,142,247,0.38);flex-shrink:0;">🔬</div>
        <div>
          <div style="font-family:'Playfair Display',serif;font-size:1.35rem;font-weight:700;color:#e8eef8;letter-spacing:-0.01em;">OnchoScan AI</div>
          <div style="font-family:'IBM Plex Mono',monospace;font-size:0.6rem;color:#1e3040;letter-spacing:0.1em;text-transform:uppercase;margin-top:2px;">Breast Cancer Tumor Classifier</div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:0.4rem;font-family:'IBM Plex Mono',monospace;font-size:0.58rem;color:#38c9a0;letter-spacing:0.1em;background:rgba(56,201,160,0.07);border:1px solid rgba(56,201,160,0.18);border-radius:999px;padding:0.25rem 0.75rem;">
        <span style="width:5px;height:5px;border-radius:50%;background:#38c9a0;display:inline-block;box-shadow:0 0 5px #38c9a0;"></span>MODEL ACTIVE
      </div>
    </div>
    <div style="margin:1rem 3rem 0;height:1px;background:linear-gradient(90deg,transparent,rgba(79,142,247,0.3),rgba(124,106,255,0.2),transparent);"></div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    _, back_col, _ = st.columns([0.14, 0.35, 5])
    with back_col:
        if st.button("← Back", key="back_home"):
            st.session_state.page = "landing"
            st.session_state.example = None
            st.rerun()

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # Cards
    mal_selected = st.session_state.example == "malignant"
    ben_selected  = st.session_state.example == "benign"
    mal_sel  = "border-color:rgba(224,82,82,0.55);box-shadow:0 0 36px rgba(224,82,82,0.2),0 0 0 1px rgba(224,82,82,0.28);" if mal_selected else ""
    ben_sel  = "border-color:rgba(56,201,160,0.55);box-shadow:0 0 36px rgba(56,201,160,0.2),0 0 0 1px rgba(56,201,160,0.28);" if ben_selected else ""
    mal_badge = '<span style="margin-left:auto;font-size:0.5rem;color:#f09090;letter-spacing:0.1em;font-family:IBM Plex Mono,monospace;">&#10003; LOADED</span>' if mal_selected else '<span style="margin-left:auto;font-size:0.5rem;color:#1e3040;letter-spacing:0.08em;font-family:IBM Plex Mono,monospace;">CLICK TO LOAD</span>'
    ben_badge = '<span style="margin-left:auto;font-size:0.5rem;color:#5ee0bc;letter-spacing:0.1em;font-family:IBM Plex Mono,monospace;">&#10003; LOADED</span>' if ben_selected else '<span style="margin-left:auto;font-size:0.5rem;color:#1e3040;letter-spacing:0.08em;font-family:IBM Plex Mono,monospace;">CLICK TO LOAD</span>'
    mal_dot  = "box-shadow:0 0 6px #f09090;" if mal_selected else ""
    ben_dot  = "box-shadow:0 0 6px #5ee0bc;" if ben_selected else ""

    components.html(f"""<!DOCTYPE html><html><head>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600&family=IBM+Plex+Mono:wght@300;400;500&display=swap" rel="stylesheet">
<style>
*{{margin:0;padding:0;box-sizing:border-box;}}
body{{background:transparent;font-family:'Sora',sans-serif;padding:0 3rem;}}
.label{{font-family:'IBM Plex Mono',monospace;font-size:0.58rem;font-weight:400;letter-spacing:0.2em;text-transform:uppercase;color:#1e3040;display:flex;align-items:center;gap:0.7rem;margin-bottom:0.9rem;}}
.label::after{{content:'';flex:1;height:1px;background:linear-gradient(90deg,rgba(255,255,255,0.05),transparent);}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:1rem;}}
.card{{border-radius:12px;padding:1.1rem 1.3rem 0.95rem;position:relative;overflow:hidden;cursor:pointer;transition:transform 0.18s ease,box-shadow 0.18s ease,border-color 0.18s ease;}}
.card:hover{{transform:translateY(-3px);}}
.card-mal{{background:linear-gradient(145deg,rgba(224,82,82,0.07),rgba(0,0,0,0.2));border:1px solid rgba(224,82,82,0.18);{mal_sel}}}
.card-mal:hover{{border-color:rgba(224,82,82,0.4);box-shadow:0 0 28px rgba(224,82,82,0.15),0 8px 22px rgba(0,0,0,0.4);}}
.card-ben{{background:linear-gradient(145deg,rgba(56,201,160,0.07),rgba(0,0,0,0.2));border:1px solid rgba(56,201,160,0.18);{ben_sel}}}
.card-ben:hover{{border-color:rgba(56,201,160,0.4);box-shadow:0 0 28px rgba(56,201,160,0.15),0 8px 22px rgba(0,0,0,0.4);}}
.tag{{font-family:'IBM Plex Mono',monospace;font-size:0.58rem;font-weight:500;letter-spacing:0.13em;text-transform:uppercase;margin-bottom:0.42rem;display:flex;align-items:center;gap:0.4rem;}}
.dot{{width:4px;height:4px;border-radius:50%;display:inline-block;flex-shrink:0;}}
.dot-m{{background:#f09090;{mal_dot}}} .dot-b{{background:#5ee0bc;{ben_dot}}}
.tag-m{{color:#f09090;}} .tag-b{{color:#5ee0bc;}}
.title{{font-size:0.9rem;font-weight:600;color:#e8eef8;margin-bottom:0.18rem;}}
.desc{{font-size:0.68rem;color:#2a3a52;line-height:1.5;}}
.chips{{display:flex;gap:0.4rem;margin-top:0.5rem;flex-wrap:wrap;}}
.chip{{font-family:'IBM Plex Mono',monospace;font-size:0.54rem;padding:0.14rem 0.42rem;border-radius:4px;color:#3d4f66;background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.06);}}
</style></head><body>
<div class="label">Quick-load example cases — click a card</div>
<div class="grid">
  <div class="card card-mal" onclick="window.parent.postMessage({{type:'streamlit:card',value:'malignant'}},'*')">
    <div class="tag tag-m"><div class="dot dot-m"></div>Malignant Pattern{mal_badge}</div>
    <div class="title">High-Risk Case</div>
    <div class="desc">Large radius &amp; high concavity — characteristic of malignant tissue</div>
    <div class="chips"><span class="chip">R=20.57</span><span class="chip">Area=1326</span><span class="chip">Concav=0.198</span></div>
  </div>
  <div class="card card-ben" onclick="window.parent.postMessage({{type:'streamlit:card',value:'benign'}},'*')">
    <div class="tag tag-b"><div class="dot dot-b"></div>Benign Pattern{ben_badge}</div>
    <div class="title">Low-Risk Case</div>
    <div class="desc">Small radius &amp; low concavity — characteristic of benign tissue</div>
    <div class="chips"><span class="chip">R=11.42</span><span class="chip">Area=386</span><span class="chip">Concav=0.028</span></div>
  </div>
</div>
</body></html>""", height=168, scrolling=False)

    st.markdown("""
    <script>
    window.addEventListener('message', function(e) {
        if (!e.data || e.data.type !== 'streamlit:card') return;
        var label = e.data.value === 'malignant' ? '● Malignant' : '● Benign';
        var btn = window.parent.document.querySelector('button[aria-label="' + label + '"]');
        if (btn) btn.click();
    });
    </script>
    """, unsafe_allow_html=True)

    _pad_l, _col_mal, _gap_col, _col_ben, _pad_r = st.columns([0.14, 1, 0.06, 1, 0.14])
    with _col_mal:
        _b1, _b2, _b3 = st.columns([1, 1.2, 1])
        with _b2:
            if st.button("● Malignant", key="load_mal", use_container_width=True):
                st.session_state.example = "malignant"
                st.rerun()
    with _col_ben:
        _b4, _b5, _b6 = st.columns([1, 1.2, 1])
        with _b5:
            if st.button("● Benign", key="load_ben", use_container_width=True):
                st.session_state.example = "benign"
                st.rerun()

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    # Section label
    st.markdown("""
    <div style="padding:0 3rem;">
      <div style="font-family:'IBM Plex Mono',monospace;font-size:0.58rem;font-weight:400;letter-spacing:0.2em;text-transform:uppercase;color:#1e3040;display:flex;align-items:center;gap:0.7rem;margin-bottom:0.65rem;">
        Tumor Biomarker Inputs
        <span style="flex:1;height:1px;background:linear-gradient(90deg,rgba(255,255,255,0.05),transparent);display:block;"></span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Input fields with explicit spacers between rows ───────────────────────
    def default(key):
        if st.session_state.example == "malignant": return MALIGNANT_EXAMPLE[key]
        if st.session_state.example == "benign":    return BENIGN_EXAMPLE[key]
        return 0.0

    def input_row(l_label, l_key, l_fmt, l_step, r_label, r_key, r_fmt, r_step):
        pad, col_l, gap, col_r, pad2 = st.columns([0.14, 1, 0.3, 1, 0.14])
        with col_l:
            vl = st.number_input(l_label, value=default(l_key), format=l_fmt, step=l_step)
        with col_r:
            vr = st.number_input(r_label, value=default(r_key), format=r_fmt, step=r_step)
        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        return vl, vr

    radius_mean,     concavity_mean      = input_row("Radius Mean",     "radius_mean",     "%.4f", 0.0001,   "Concavity Mean",      "concavity_mean",      "%.6f", 0.000001)
    texture_mean,    concave_points_mean = input_row("Texture Mean",    "texture_mean",    "%.4f", 0.0001,   "Concave Points Mean", "concave_points_mean", "%.6f", 0.000001)
    perimeter_mean,  symmetry_mean       = input_row("Perimeter Mean",  "perimeter_mean",  "%.4f", 0.0001,   "Symmetry Mean",       "symmetry_mean",       "%.6f", 0.000001)
    area_mean,       radius_worst        = input_row("Area Mean",       "area_mean",       "%.2f", 0.01,     "Radius Worst",        "radius_worst",        "%.4f", 0.0001)
    smoothness_mean, area_worst          = input_row("Smoothness Mean", "smoothness_mean", "%.6f", 0.000001, "Area Worst",          "area_worst",          "%.2f", 0.01)

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    pad3, run_col, pad4 = st.columns([0.14, 1, 2.86])
    with run_col:
        predict_btn = st.button("Run Analysis", key="run_btn", use_container_width=True)

    if predict_btn:
        if not model_loaded:
            st.error("Model files not found. Ensure model/cancer_model.pkl and model/scalar.pkl exist.")
        else:
            features = np.array([[
                radius_mean, texture_mean, perimeter_mean, area_mean,
                smoothness_mean, concavity_mean, concave_points_mean,
                symmetry_mean, radius_worst, area_worst
            ]])
            pred = model.predict(scaler.transform(features))
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

            if pred[0] == 0:
                st.markdown("""
                <div style="margin:0 3rem;border-radius:14px;padding:2rem 2.2rem;background:linear-gradient(145deg,rgba(224,82,82,0.09),rgba(0,0,0,0.25));border:1px solid rgba(224,82,82,0.22);text-align:center;animation:appear 0.45s ease both;">
                  <div style="width:56px;height:56px;border-radius:14px;margin:0 auto 1rem;background:rgba(224,82,82,0.13);border:1px solid rgba(224,82,82,0.25);display:flex;align-items:center;justify-content:center;font-size:1.5rem;box-shadow:0 0 24px rgba(224,82,82,0.15);">⚠️</div>
                  <div style="display:inline-flex;align-items:center;gap:0.4rem;font-family:'IBM Plex Mono',monospace;font-size:0.6rem;letter-spacing:0.14em;text-transform:uppercase;color:#f09090;background:rgba(224,82,82,0.08);border:1px solid rgba(224,82,82,0.2);border-radius:999px;padding:0.24rem 0.8rem;margin-bottom:0.85rem;">
                    <span style="width:4px;height:4px;border-radius:50%;background:#f09090;display:inline-block;"></span>HIGH RISK DETECTED
                  </div>
                  <div style="font-family:'Playfair Display',serif;font-size:1.9rem;font-weight:700;color:#f09090;margin-bottom:0.6rem;line-height:1.1;">Malignant Tumor<br><em style="font-weight:400;font-style:italic;">Detected</em></div>
                  <p style="font-size:0.84rem;color:#3d4f66;line-height:1.75;max-width:420px;margin:0 auto;">The classifier identified this sample as <strong style="color:#f8c8c8;">malignant</strong> based on the provided cytology features. Abnormal cell growth patterns indicate a high-risk profile consistent with cancerous tissue.</p>
                  <p style="font-family:'IBM Plex Mono',monospace;font-size:0.6rem;color:#1e3040;margin-top:1rem;padding-top:1rem;border-top:1px solid rgba(224,82,82,0.09);letter-spacing:0.04em;">🩺 MEDICAL ADVISORY — Please consult a licensed oncologist immediately. This tool is not a substitute for clinical diagnosis.</p>
                </div>
                <style>@keyframes appear{from{opacity:0;transform:translateY(18px);}to{opacity:1;transform:translateY(0);}}</style>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="margin:0 3rem;border-radius:14px;padding:2rem 2.2rem;background:linear-gradient(145deg,rgba(56,201,160,0.09),rgba(0,0,0,0.25));border:1px solid rgba(56,201,160,0.20);text-align:center;animation:appear 0.45s ease both;">
                  <div style="width:56px;height:56px;border-radius:14px;margin:0 auto 1rem;background:rgba(56,201,160,0.11);border:1px solid rgba(56,201,160,0.22);display:flex;align-items:center;justify-content:center;font-size:1.5rem;box-shadow:0 0 24px rgba(56,201,160,0.13);">✅</div>
                  <div style="display:inline-flex;align-items:center;gap:0.4rem;font-family:'IBM Plex Mono',monospace;font-size:0.6rem;letter-spacing:0.14em;text-transform:uppercase;color:#5ee0bc;background:rgba(56,201,160,0.08);border:1px solid rgba(56,201,160,0.18);border-radius:999px;padding:0.24rem 0.8rem;margin-bottom:0.85rem;">
                    <span style="width:4px;height:4px;border-radius:50%;background:#5ee0bc;display:inline-block;"></span>LOW RISK DETECTED
                  </div>
                  <div style="font-family:'Playfair Display',serif;font-size:1.9rem;font-weight:700;color:#5ee0bc;margin-bottom:0.6rem;line-height:1.1;">Benign Tumor<br><em style="font-weight:400;font-style:italic;">Detected</em></div>
                  <p style="font-size:0.84rem;color:#3d4f66;line-height:1.75;max-width:420px;margin:0 auto;">The classifier identified this sample as <strong style="color:#c8f5ea;">benign</strong> based on the provided cytology features. Measurements fall within non-cancerous ranges, suggesting a low-risk profile.</p>
                  <p style="font-family:'IBM Plex Mono',monospace;font-size:0.6rem;color:#1e3040;margin-top:1rem;padding-top:1rem;border-top:1px solid rgba(56,201,160,0.09);letter-spacing:0.04em;">🩺 MEDICAL ADVISORY — Continue with regular screenings. Always verify results with a licensed medical professional.</p>
                </div>
                <style>@keyframes appear{from{opacity:0;transform:translateY(18px);}to{opacity:1;transform:translateY(0);}}</style>
                """, unsafe_allow_html=True)

    st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)