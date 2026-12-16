"""Helper Streamlit: cache, gaya, komponen kecil."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

import utils as U

KELOMPOK = "Kelompok 4"
ANGGOTA = [("Ana Khoirunnisa", "241011401768"),
           ("Dandi Heskyansah Setiawan", "NIM-ANGGOTA-2")]  # <- isi NIM Dandi
KELAS = "05TPLE012"
DOSEN = "Farizi Ilham, S.Kom., M.Kom."

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
div[data-testid="stMetric"] {background:#F4F7FD; border:1px solid #DCE5F5;
  border-radius:14px; padding:14px 16px;}
.hero {background:linear-gradient(135deg,#3B6FD4 0%,#6C9BF0 100%); color:white;
  padding:28px 32px; border-radius:18px; margin-bottom:18px;}
.hero h1 {color:white; margin:0 0 6px 0; font-size:2rem;}
.hero p {margin:0; opacity:.92;}
.card {background:#F4F7FD; border:1px solid #DCE5F5; border-radius:14px; padding:14px 18px;}
.badge {display:inline-block; padding:3px 12px; border-radius:999px; font-weight:600;}
.hi {background:#FBE3E4; color:#B0343B;} .mid {background:#FFF0D9; color:#A5640F;}
.lo {background:#DFF3E7; color:#25774A;}
</style>
"""


def pasang_tema():
    st.markdown(CSS, unsafe_allow_html=True)


def judul(teks, sub=None):
    st.title(teks)
    if sub:
        st.caption(sub)


@st.cache_data(show_spinner=False)
def data_eda():
    return U.load_clean_view()


@st.cache_data(show_spinner=False)
def data_raw():
    return U.load_raw()


@st.cache_data(show_spinner=False)
def metrik():
    return U.load_metrics()


@st.cache_data(show_spinner=False)
def preds():
    z = np.load(U.ART / "preds.npz")
    return {k: z[k] for k in z.files}


@st.cache_resource(show_spinner="Memuat model...")
def model(nama):
    return U.load_model(nama)


def layout(fig, h=380, **kw):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10),
                      plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(color="#1F2A44"), **kw)
    fig.update_xaxes(gridcolor="#E6ECF7"); fig.update_yaxes(gridcolor="#E6ECF7")
    return fig


def gauge(p, thr):
    warna = U.KORAL if p >= max(thr, .7) else (U.ORANYE if p >= thr else U.HIJAU)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number={"suffix": "%", "valueformat": ".1f"},
        title={"text": "Probabilitas churn"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": warna},
               "steps": [{"range": [0, thr * 100], "color": "#E8F5EE"},
                         {"range": [thr * 100, 100], "color": "#FDEEEE"}],
               "threshold": {"line": {"color": "#1F2A44", "width": 3},
                             "thickness": .8, "value": thr * 100}}))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=0))
    return fig


def badge(p, thr):
    if p >= max(thr, .7):
        return '<span class="badge hi">Risiko TINGGI</span>'
    if p >= thr:
        return '<span class="badge mid">Risiko SEDANG</span>'
    return '<span class="badge lo">Risiko RENDAH</span>'
