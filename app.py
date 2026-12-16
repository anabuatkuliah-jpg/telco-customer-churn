
import streamlit as st
import ui

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Telco Churn Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Memanggil tema utama project
ui.pasang_tema()


# ==========================================
# 2. CUSTOM STYLE
# ==========================================

st.markdown("""
<style>

/* Background utama */
.stApp {
    background-color: #F5F7FC;
}

/* Area konten */
.block-container {
    padding-top: 1.8rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #101A35 0%,
        #192B50 100%
    );
}

/* Sidebar text */
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label {
    color: #E8EEFF;
}

/* Metric card */
[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #E5EAF3;
    box-shadow: 0 3px 12px rgba(20, 40, 80, 0.05);
}

/* Button */
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius: 12px;
}

/* Header */
.telco-header {
    background: linear-gradient(
        110deg,
        #101A35,
        #294F91,
        #6554B8
    );
    padding: 28px 32px;
    border-radius: 18px;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(30, 50, 100, 0.12);
}

.telco-label {
    color: #AFC8FF;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.telco-title {
    color: white;
    font-size: 30px;
    font-weight: 800;
    margin: 8px 0;
}

.telco-subtitle {
    color: #E2E9FF;
    font-size: 14px;
}

/* Footer */
.telco-footer {
    color: #8994A8;
    font-size: 11px;
    text-align: center;
    padding: 15px 0;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. HEADER APLIKASI
# ==========================================

st.markdown("""
<div class="telco-header">

    <div class="telco-label">
        MACHINE LEARNING · CUSTOMER ANALYTICS
    </div>

    <div class="telco-title">
        📡 TELCO CHURN ANALYTICS
    </div>

    <div class="telco-subtitle">
        Customer Behavior Analysis & Intelligent Churn Prediction
    </div>

</div>
""", unsafe_allow_html=True)


# ==========================================
# 4. NAVIGASI APLIKASI
# ==========================================

halaman = {

    "OVERVIEW": [

        st.Page(
            "halaman/beranda.py",
            title="Beranda",
            icon=":material/home:",
            default=True
        ),

        st.Page(
            "halaman/dataset.py",
            title="Tentang Dataset",
            icon=":material/database:"
        ),

        st.Page(
            "halaman/eda.py",
            title="Eksplorasi Data (EDA)",
            icon=":material/bar_chart:"
        ),

    ],

    "DATA PROCESSING & MODEL": [

        st.Page(
            "halaman/preprocessing.py",
            title="Preprocessing",
            icon=":material/tune:"
        ),

        st.Page(
            "halaman/pca.py",
            title="Reduksi Dimensi (PCA)",
            icon=":material/scatter_plot:"
        ),

        st.Page(
            "halaman/modelling.py",
            title="Modelling & Evaluasi",
            icon=":material/model_training:"
        ),

    ],

    "CHURN PREDICTION": [

        st.Page(
            "halaman/prediksi.py",
            title="Prediksi Satu Pelanggan",
            icon=":material/person_search:"
        ),

        st.Page(
            "halaman/massal.py",
            title="Prediksi Massal (CSV)",
            icon=":material/upload_file:"
        ),

        st.Page(
            "halaman/kesimpulan.py",
            title="Kesimpulan & Saran",
            icon=":material/task_alt:"
        ),

    ]

}


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:18px 5px;">

        <div style="font-size:42px;">📡</div>

        <div style="
            font-size:20px;
            font-weight:800;
            color:white;
            letter-spacing:1px;
        ">
            TELCO INSIGHT
        </div>

        <div style="
            font-size:10px;
            color:#AFC8FF;
            letter-spacing:2px;
        ">
            CUSTOMER ANALYTICS
        </div>

    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### 🎓 Informasi Akademik")

    st.caption("Mata Kuliah")
    st.write("Machine Learning")

    st.caption("Kelompok")
    st.write(ui.KELOMPOK)

    st.caption("Program Studi")
    st.write("Teknik Informatika")

    st.caption("Universitas")
    st.write("Universitas Pamulang")

    st.divider()

    st.markdown("""
    <div style="
        background:rgba(255,255,255,0.08);
        padding:13px;
        border-radius:10px;
        text-align:center;
    ">
        <div style="color:#AFC8FF;font-size:10px;">
            POWERED BY
        </div>
        <div style="color:white;font-weight:700;">
            PYTHON · STREAMLIT · MACHINE LEARNING
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    st.caption("© 2026 · TELCO CHURN ANALYTICS")


# ==========================================
# 6. MENJALANKAN APLIKASI
# ==========================================

nav = st.navigation(
    halaman,
    position="sidebar",
    expanded=True
)

nav.run()
