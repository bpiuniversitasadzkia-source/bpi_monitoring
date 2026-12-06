import base64
import hashlib
import hmac
import json
import math
import re
import threading
import time
from datetime import date, datetime, timedelta, timezone
from html import escape as esc
from pathlib import Path

import gspread
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from google.oauth2.service_account import Credentials
from gspread.utils import rowcol_to_a1
from PIL import Image

import asa

# Streamlit >= 1.50 memakai width="stretch"; versi lama masih memakai use_container_width
_VERSI = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
LEBAR = {"width": "stretch"} if _VERSI >= (1, 50) else {"use_container_width": True}
FRAGMENT = st.fragment if hasattr(st, "fragment") else (lambda fn: fn)

# ==============================================================================
# KONFIGURASI HALAMAN & TAMPILAN
# ==============================================================================
LOGO_PATH = Path(__file__).parent / "logo.png"


@st.cache_resource
def muat_logo():
    return Image.open(LOGO_PATH) if LOGO_PATH.exists() else None


LOGO = muat_logo()

BIRU = "#1F6FB5"
BIRU_TUA = "#14365D"
BIRU_MUDA = "#F1F6FB"
BIRU_GARIS = "#D6E4F2"
HIJAU = "#2A9D8F"
KUNING = "#E0A100"
MERAH = "#D62828"
PALET_TIER = [BIRU, HIJAU, KUNING, MERAH, "#7B4FA0"]

st.set_page_config(
    page_title="Absensi & Monitoring BPI",
    page_icon=LOGO,
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    #MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden;}
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {display: none;}
    .block-container {padding-top: 1.2rem; max-width: 760px;}

    .stApp {background: #F7FAFD; font-size: 1.02rem;}
    h1, h2, h3, h4 {color: #14365D; letter-spacing: -0.01em;}
    h3 {margin-bottom: 0;}
    .app-title {text-align: center; margin: 0.4rem 0 0.2rem 0; color: #14365D;}
    .app-sub {text-align: center; color: #5b6b80; margin-bottom: 1.4rem;}
    .login-rule {height: 3px; width: 56px; background: #1F6FB5; border-radius: 2px; margin: 0.6rem auto 0.9rem auto;}

    div[data-testid="stForm"] {
        border: 1px solid #D6E4F2; border-radius: 16px; background: #FFFFFF;
        padding: 1.2rem 1.2rem 0.8rem 1.2rem; box-shadow: 0 1px 4px rgba(20,54,93,0.05);
    }
    div[data-testid="stExpander"] {border-color: #D6E4F2; border-radius: 14px; background: #FFFFFF;}
    .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
        border-radius: 12px; font-weight: 600; min-height: 2.8rem;
    }
    .stButton > button[kind="secondary"], .stFormSubmitButton > button[kind="secondary"] {
        border: 1px solid #1F6FB5; color: #1F6FB5; background: #FFFFFF;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #D6E4F2; border-radius: 14px;
        padding: 0.8rem 1rem; box-shadow: 0 1px 4px rgba(20,54,93,0.05);
    }
    div[data-testid="stMetricLabel"] {color: #5b6b80;}
    div[data-testid="stMetricValue"] {color: #14365D;}
    button[data-baseweb="tab"] {font-weight: 600; padding: 0.6rem 0.9rem; font-size: 1rem;}
    hr {border-color: #D6E4F2 !important; margin: 0.8rem 0 !important;}
    div[data-testid="stElementContainer"]:has(iframe[height="0"]), div[data-testid="stElementContainer"]:has(iframe[height="1"]) {height: 0; margin: 0; overflow: hidden;}

    div[data-testid="stRadio"] label p {font-size: 1rem;}
    div[data-testid="stRadio"] > label {font-weight: 600; color: #14365D;}
    div[data-testid="stForm"] div[data-testid="stRadio"] {
        border-bottom: 1px solid #EAF1F8; padding-bottom: 0.45rem; margin-bottom: 0.35rem;
    }

    .tiles {display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.7rem; margin: 0.2rem 0 1rem 0;}
    .tile {background: #FFFFFF; border: 1px solid #D6E4F2; border-radius: 14px; padding: 0.8rem 1rem;
           box-shadow: 0 1px 4px rgba(20,54,93,0.05);}
    .tile-n {font-size: 2rem; font-weight: 700; color: #14365D; line-height: 1.1;}
    .tile-l {color: #5b6b80; font-size: 0.92rem;}

    .kartu {background: #FFFFFF; border: 1px solid #D6E4F2; border-radius: 14px; padding: 0.9rem 1.1rem;
            margin-bottom: 0.7rem; box-shadow: 0 1px 4px rgba(20,54,93,0.05);}
    .kartu-atas {display: flex; justify-content: space-between; align-items: flex-start; gap: 0.6rem;}
    .kartu-nama {font-weight: 700; color: #14365D; font-size: 1.05rem;}
    .kartu-sub {color: #5b6b80; font-size: 0.88rem;}
    .pil {display: inline-block; padding: 0.15rem 0.7rem; border-radius: 999px; font-size: 0.82rem;
          font-weight: 700; white-space: nowrap;}
    .kartu-info {margin: 0.55rem 0 0.4rem 0; color: #33475f; font-size: 0.95rem;}
    .bar {height: 8px; background: #EAF1F8; border-radius: 999px; overflow: hidden;}
    .bar > div {height: 100%; border-radius: 999px;}
    .kartu-bawah {display: flex; justify-content: space-between; margin-top: 0.4rem; font-size: 0.88rem; color: #5b6b80;}
    .kartu-bawah a {color: #1F6FB5; font-weight: 600; text-decoration: none;}

    @media (max-width: 520px) {
        .tile-n {font-size: 1.6rem;}
        .tile {padding: 0.6rem 0.7rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)

STATUS_OPSI = ["Hadir", "Izin", "Sakit", "Alpa"]
STATUS_TIDAK_HADIR = ["Izin", "Sakit", "Alpa"]
MAX_PERTEMUAN = 16

HARI_AKTIF = 10
HARI_TIDAK_AKTIF = 21
AMBANG_HADIR = 70
AMBANG_PERHATIAN = 75

COOKIE_SESI = "bpi_sesi"
MASA_SESI_DETIK = 12 * 3600
BATAS_GAGAL = 5
JEDA_KUNCI_DETIK = 300

BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

LABEL_STATUS = {0: "Tidak aktif", 1: "Perlu dicek", 2: "Aktif", 3: "Selesai"}
WARNA_STATUS = {0: MERAH, 1: KUNING, 2: HIJAU, 3: BIRU}


# ==============================================================================
# UTILITAS UMUM
# ==============================================================================
def aman_sama(a, b) -> bool:
    return hmac.compare_digest(str(a).encode(), str(b).encode())


def bersihkan_nim(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def kunci_nim(x) -> str:
    return re.sub(r"\.0$", "", str(x).strip()).lstrip("0")


def ke_int(x):
    try:
        return int(float(str(x).strip()))
    except (ValueError, TypeError):
        return None


def kunci_nama(nama) -> str:
    t = str(nama).strip().lower()
    return re.sub(r"^(?:(?:ustadzah|ustadz|ustzh|ustz|ust|kak|pak|bapak|bu|ibu|dra|drs|dr|ir|prof|hj|h)\.?\s+)+", "", t)


@st.cache_data(show_spinner=False)
def urutkan_kelompok(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    d = df.copy()
    d["_k"] = d["nama_pembina"].map(kunci_nama)
    if "nama_urut" in d.columns:
        manual = d["nama_urut"].astype(str).str.strip().str.lower()
        d["_k"] = np.where(manual != "", manual, d["_k"])
    return d.sort_values(["_k", "id_kelompok"]).drop(columns="_k")


def fmt_tgl(x) -> str:
    try:
        d = pd.to_datetime(x, errors="coerce")
    except Exception:
        return "-"
    if d is None or pd.isna(d):
        return "-"
    return f"{d.day} {BULAN[d.month - 1]} {d.year}"


def link_wa(hp):
    d = re.sub(r"\D", "", str(hp or ""))
    if not d:
        return None
    if d.startswith("0"):
        d = "62" + d[1:]
    elif d.startswith("8"):
        d = "62" + d
    return f"https://wa.me/{d}"


def _pilih_navigasi(opsi: list[str], key: str) -> str:
    """Gunakan segmented_control agar hanya halaman aktif yang dieksekusi (lazy render)."""
    if hasattr(st, "segmented_control"):
        pil = st.segmented_control("Menu", opsi, default=opsi[0], label_visibility="collapsed", key=key, **LEBAR)
        return pil if pil in opsi else opsi[0]
    return st.radio("Menu", opsi, horizontal=True, label_visibility="collapsed", key=key)


# ==============================================================================
# DATABASE (GOOGLE SHEETS - BATCH READ 1x ROUND-TRIP)
# ==============================================================================
@st.cache_resource
def init_gsheets():
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds_dict = dict(st.secrets["gcp_service_account"])
    creds_dict["private_key"] = creds_dict["private_key"].replace("\\n", "\n")
    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    client = gspread.authorize(creds)
    return client.open("bpi_monitoring")


@st.cache_resource
def kunci_tulis() -> threading.Lock:
    return threading.Lock()


def _range_ke_df(values: list) -> pd.DataFrame:
    if not values or len(values) < 2:
        return pd.DataFrame(columns=[str(c).strip() for c in values[0]]) if values else pd.DataFrame()
    header = [str(c).strip() for c in values[0]]
    n_kol = len(header)
    rows = [r + [""] * (n_kol - len(r)) if len(r) < n_kol else r[:n_kol] for r in values[1:]]
    return pd.DataFrame(rows, columns=header)


@st.cache_data(ttl=600, show_spinner="Mengambil data terbaru...")
def load_data():
    sh = init_gsheets()
    res = sh.values_batch_get(["master_kelompok!A:Z", "master_mahasiswa!A:Z", "log_absensi!A:Z"])
    ranges = res.get("valueRanges", [])

    df_kelompok = _range_ke_df(ranges[0].get("values", [])) if len(ranges) > 0 else pd.DataFrame()
    df_mhs = _range_ke_df(ranges[1].get("values", [])) if len(ranges) > 1 else pd.DataFrame()
    df_log = _range_ke_df(ranges[2].get("values", [])) if len(ranges) > 2 else pd.DataFrame()

    if not df_kelompok.empty:
        df_kelompok["id_kelompok"] = df_kelompok["id_kelompok"].astype(str).str.strip()
        df_kelompok["pin"] = df_kelompok["pin"].astype(str).str.strip()
        if "hp" in df_kelompok.columns:
            df_kelompok["hp"] = df_kelompok["hp"].astype(str).str.strip()
        if "nim_ketua" in df_kelompok.columns:
            df_kelompok["nim_ketua"] = bersihkan_nim(df_kelompok["nim_ketua"])
            df_kelompok["nim_ketua_key"] = df_kelompok["nim_ketua"].map(kunci_nim)
        else:
            df_kelompok["nim_ketua"] = ""
            df_kelompok["nim_ketua_key"] = ""
        if "pin_ketua" in df_kelompok.columns:
            df_kelompok["pin_ketua"] = df_kelompok["pin_ketua"].astype(str).str.strip()
        else:
            df_kelompok["pin_ketua"] = ""

    if not df_mhs.empty:
        df_mhs["nim"] = bersihkan_nim(df_mhs["nim"])
        df_mhs["nim_key"] = df_mhs["nim"].map(kunci_nim)
        df_mhs["id_kelompok"] = df_mhs["id_kelompok"].astype(str).str.strip()
    if not df_log.empty:
        df_log["id_kelompok"] = df_log["id_kelompok"].astype(str).str.strip()
        df_log["nim"] = bersihkan_nim(df_log["nim"])
        df_log["nim_key"] = df_log["nim"].map(kunci_nim)
    return df_kelompok, df_mhs, df_log


# ==============================================================================
# KEAMANAN: PEMBATASAN PERCOBAAN LOGIN & SESI TAHAN-REFRESH
# ==============================================================================
@st.cache_resource
def _catatan_gagal():
    return {"data": {}, "lock": threading.Lock()}


def sisa_kunci(kunci: str) -> int:
    c = _catatan_gagal()
    with c["lock"]:
        rec = c["data"].get(kunci)
        if not rec:
            return 0
        return max(0, int(rec["sampai"] - time.time()))


def catat_gagal(kunci: str) -> int:
    c = _catatan_gagal()
    with c["lock"]:
        rec = c["data"].setdefault(kunci, {"n": 0, "sampai": 0})
        if rec["sampai"] and rec["sampai"] < time.time():
            rec["n"], rec["sampai"] = 0, 0
        rec["n"] += 1
        if rec["n"] >= BATAS_GAGAL:
            rec["sampai"] = time.time() + JEDA_KUNCI_DETIK
            rec["n"] = 0
            return 0
        return BATAS_GAGAL - rec["n"]


def reset_gagal(kunci: str):
    c = _catatan_gagal()
    with c["lock"]:
        c["data"].pop(kunci, None)


def _kunci_sesi() -> bytes:
    rahasia = st.secrets.get("session_secret", None)
    if not rahasia:
        kid = ""
        try:
            kid = str(st.secrets["gcp_service_account"].get("private_key_id", ""))
        except Exception:
            pass
        rahasia = f"{st.secrets['admin_password']}|{kid}"
    return str(rahasia).encode()


def sidik(teks) -> str:
    return hashlib.sha256(str(teks).encode()).hexdigest()[:12]


def buat_token(data: dict) -> str:
    data = {**data, "e": int(time.time()) + MASA_SESI_DETIK}
    isi = base64.urlsafe_b64encode(json.dumps(data, separators=(",", ":")).encode()).decode().rstrip("=")
    ttd = hmac.new(_kunci_sesi(), isi.encode(), hashlib.sha256).hexdigest()
    return f"{isi}.{ttd}"


def baca_token(token: str):
    try:
        isi, ttd = token.rsplit(".", 1)
        harapan = hmac.new(_kunci_sesi(), isi.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(ttd, harapan):
            return None
        data = json.loads(base64.urlsafe_b64decode(isi + "=" * (-len(isi) % 4)))
        if data.get("e", 0) < time.time():
            return None
        return data
    except Exception:
        return None


def jalankan_perintah_cookie():
    cmd = st.session_state.pop("_cookie_cmd", None)
    if not cmd:
        return
    if cmd["aksi"] == "set":
        nilai, umur = cmd["token"], MASA_SESI_DETIK
    else:
        nilai, umur = "", 0
    html = f"""<script>
    try {{
      const p = window.parent;
      const aman = p.location.protocol === 'https:' ? '; Secure' : '';
      p.document.cookie = "{COOKIE_SESI}={nilai}; path=/; max-age={umur}; SameSite=Lax" + aman;
    }} catch (e) {{}}
    </script>"""
    if hasattr(st, "iframe"):
        st.iframe(html, height=1)
    else:
        components.html(html, height=0)


def _nama_ketua_dari_nim(nim_key: str) -> str:
    if not df_mhs.empty and nim_key:
        m = df_mhs[df_mhs["nim_key"] == nim_key]
        if not m.empty:
            return str(m.iloc[0]["nama_mahasiswa"]).strip()
    return "Ketua Kelompok"


def pulihkan_sesi(df_kelompok: pd.DataFrame):
    if st.session_state.get("_sesi_dicek"):
        return
    st.session_state["_sesi_dicek"] = True
    if st.session_state.auth is not None:
        return
    try:
        token = st.context.cookies.get(COOKIE_SESI)
    except Exception:
        return
    data = baca_token(token) if token else None
    if not data:
        return
    if data.get("r") == "koordinator" and data.get("f") == sidik(st.secrets["admin_password"]):
        st.session_state.auth = {"role": "koordinator", "nama": "Koordinator"}
    elif data.get("r") == "pembina" and not df_kelompok.empty:
        cocok = df_kelompok[df_kelompok["id_kelompok"] == data.get("i")]
        if not cocok.empty and data.get("f") == sidik(cocok.iloc[0]["pin"]):
            st.session_state.auth = {
                "role": "pembina",
                "id_kelompok": data["i"],
                "nama": cocok.iloc[0]["nama_pembina"],
            }
    elif data.get("r") == "ketua" and not df_kelompok.empty:
        cocok = df_kelompok[df_kelompok["id_kelompok"] == data.get("i")]
        if not cocok.empty and str(cocok.iloc[0]["pin_ketua"]).strip():
            if data.get("f") == sidik(cocok.iloc[0]["pin_ketua"]):
                st.session_state.auth = {
                    "role": "ketua",
                    "id_kelompok": data["i"],
                    "nama": _nama_ketua_dari_nim(cocok.iloc[0]["nim_ketua_key"]),
                }


def logout():
    st.session_state.auth = None
    st.session_state["_cookie_cmd"] = {"aksi": "hapus"}
    st.rerun()


# ==============================================================================
# DATA AWAL & KOMPONEN UMUM
# ==============================================================================
if "auth" not in st.session_state:
    st.session_state.auth = None

try:
    df_kelompok, df_mhs, df_log = load_data()
except Exception as e:
    st.error(
        "Aplikasi belum bisa terhubung ke database. Coba muat ulang halaman ini. "
        "Jika masih gagal, hubungi admin."
    )
    with st.expander("Detail teknis (untuk admin)"):
        st.code(str(e))
    st.stop()

pulihkan_sesi(df_kelompok)


def tampilkan_flash():
    flash = st.session_state.pop("_flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])


def header_user(judul: str, subjudul: str):
    c0, c1, c2, c3 = st.columns([1, 4.2, 1.8, 1.3], vertical_alignment="center")
    with c0:
        if LOGO is not None:
            st.image(LOGO, **LEBAR)
    with c1:
        st.markdown(f"### {judul}")
        st.caption(subjudul)
    with c2:
        if st.button("Muat ulang", **LEBAR):
            load_data.clear()
            st.rerun()
    with c3:
        if st.button("Keluar", **LEBAR):
            logout()
    st.divider()


# ==============================================================================
# HALAMAN LOGIN
# ==============================================================================
def halaman_login():
    if LOGO is not None:
        _, tengah, _ = st.columns([2, 1.3, 2])
        with tengah:
            st.image(LOGO, **LEBAR)
    st.markdown("<h1 class='app-title'>Absensi BPI</h1>", unsafe_allow_html=True)
    st.markdown("<div class='login-rule'></div>", unsafe_allow_html=True)
    st.markdown(
        "<p class='app-sub'>Catat kehadiran halaqah dan pantau perkembangan kelompok.</p>",
        unsafe_allow_html=True,
    )

    tab_ketua, tab_pembina, tab_koor = st.tabs(["Ketua Kelompok", "Pembina", "Koordinator"])

    with tab_ketua:
        with st.form("form_login_ketua"):
            st.markdown("Masukkan NIM ketua kelompok dan PIN untuk mencatat kehadiran.")
            nim_input = st.text_input("NIM Ketua", placeholder="Contoh: 2210001")
            pin_ketua = st.text_input("PIN", type="password", max_chars=8, placeholder="Masukkan PIN Ketua")
            masuk_ketua = st.form_submit_button("Masuk", type="primary", **LEBAR)

        if masuk_ketua:
            nim_k = kunci_nim(nim_input)
            pin_k = pin_ketua.strip()
            if not nim_k:
                st.warning("NIM belum diisi.")
            elif not pin_k:
                st.warning("PIN belum diisi.")
            else:
                kunci = f"ketua:{nim_k}"
                terkunci = sisa_kunci(kunci)
                cocok = (
                    df_kelompok[df_kelompok["nim_ketua_key"] == nim_k]
                    if not df_kelompok.empty
                    else pd.DataFrame()
                )
                if terkunci:
                    st.error(
                        f"Terlalu banyak percobaan salah. Coba lagi dalam {math.ceil(terkunci / 60)} menit, "
                        "atau hubungi pembina/koordinator."
                    )
                elif cocok.empty or not str(cocok.iloc[0]["pin_ketua"]).strip():
                    catat_gagal(kunci)
                    st.error("NIM tidak terdaftar sebagai ketua kelompok atau PIN ketua belum diatur.")
                elif aman_sama(pin_k, cocok.iloc[0]["pin_ketua"]):
                    reset_gagal(kunci)
                    row = cocok.iloc[0]
                    id_klp = str(row["id_kelompok"]).strip()
                    st.session_state.auth = {
                        "role": "ketua",
                        "id_kelompok": id_klp,
                        "nama": _nama_ketua_dari_nim(nim_k),
                    }
                    st.session_state["_cookie_cmd"] = {
                        "aksi": "set",
                        "token": buat_token({"r": "ketua", "i": id_klp, "f": sidik(row["pin_ketua"])}),
                    }
                    st.rerun()
                else:
                    sisa = catat_gagal(kunci)
                    st.error(f"PIN salah. Sisa percobaan: {sisa}." if sisa else "PIN salah 5 kali. Dikunci 5 menit.")

    with tab_pembina:
        if df_kelompok.empty:
            st.warning("Data kelompok belum diisi. Hubungi koordinator.")
        else:
            urut = urutkan_kelompok(df_kelompok)
            peta = {
                f"{r.nama_pembina} (Kelompok {r.id_kelompok})": r.id_kelompok for r in urut.itertuples()
            }
            with st.form("form_login_pembina"):
                st.markdown("Pilih nama Anda, lalu masukkan PIN.")
                label = st.selectbox(
                    "Nama Pembina",
                    list(peta.keys()),
                    index=None,
                    placeholder="Ketik atau pilih nama Anda",
                )
                pin = st.text_input("PIN", type="password", max_chars=8, placeholder="Masukkan PIN Anda")
                masuk = st.form_submit_button("Masuk", type="primary", **LEBAR)

            if masuk:
                if label is None:
                    st.warning("Pilih nama Anda dulu.")
                elif not pin.strip():
                    st.warning("PIN belum diisi.")
                else:
                    id_klp = peta[label]
                    kunci = f"pembina:{id_klp}"
                    terkunci = sisa_kunci(kunci)
                    row = df_kelompok[df_kelompok["id_kelompok"] == id_klp].iloc[0]
                    if terkunci:
                        st.error(
                            f"Terlalu banyak percobaan salah. Coba lagi dalam {math.ceil(terkunci / 60)} menit, "
                            "atau minta PIN ke koordinator."
                        )
                    elif aman_sama(pin.strip(), row["pin"]):
                        reset_gagal(kunci)
                        st.session_state.auth = {
                            "role": "pembina",
                            "id_kelompok": id_klp,
                            "nama": row["nama_pembina"],
                        }
                        st.session_state["_cookie_cmd"] = {
                            "aksi": "set",
                            "token": buat_token({"r": "pembina", "i": id_klp, "f": sidik(row["pin"])}),
                        }
                        st.rerun()
                    else:
                        sisa = catat_gagal(kunci)
                        if sisa:
                            st.error(f"PIN salah. Sisa percobaan: {sisa}.")
                        else:
                            st.error("PIN salah 5 kali. Akun dikunci 5 menit.")

    with tab_koor:
        with st.form("form_login_koor"):
            st.markdown("Khusus koordinator untuk melihat laporan keseluruhan.")
            pwd = st.text_input("Password", type="password", placeholder="Masukkan password")
            masuk_k = st.form_submit_button("Masuk", type="primary", **LEBAR)

        if masuk_k:
            kunci = "koordinator"
            terkunci = sisa_kunci(kunci)
            if not pwd:
                st.warning("Password belum diisi.")
            elif terkunci:
                st.error(f"Terlalu banyak percobaan salah. Coba lagi dalam {math.ceil(terkunci / 60)} menit.")
            elif aman_sama(pwd, st.secrets["admin_password"]):
                reset_gagal(kunci)
                st.session_state.auth = {"role": "koordinator", "nama": "Koordinator"}
                st.session_state["_cookie_cmd"] = {
                    "aksi": "set",
                    "token": buat_token({"r": "koordinator", "f": sidik(st.secrets["admin_password"])}),
                }
                st.rerun()
            else:
                sisa = catat_gagal(kunci)
                st.error(f"Password salah. Sisa percobaan: {sisa}." if sisa else "Password salah 5 kali. Dikunci 5 menit.")


# ==============================================================================
# [SECTION 1 - ANGGOTA 2] PENULISAN & KOREKSI DATA KE GOOGLE SHEETS
# ==============================================================================
KOLOM_LOG = ["timestamp", "tanggal", "pertemuan_ke", "id_kelompok", "nim", "nama_mahasiswa", "status", "materi"]


def _sekarang_wib() -> datetime:
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Asia/Jakarta"))
    except Exception:
        return datetime.now(timezone(timedelta(hours=7)))


def _peta_kolom(header):
    peta = {str(h).strip().lower(): i for i, h in enumerate(header)}
    hilang = [k for k in KOLOM_LOG if k not in peta]
    return peta, hilang


def _sel(baris, idx) -> str:
    return str(baris[idx]).strip() if idx < len(baris) else ""


def simpan_absensi(id_klp, tgl: date, pert: int, materi: str, anggota: pd.DataFrame, status: dict):
    try:
        pert = int(pert)
        if anggota is None or anggota.empty:
            return False, "Tidak ada anggota kelompok yang bisa disimpan."
        status_kunci = {kunci_nim(k): v for k, v in (status or {}).items()}

        ws = init_gsheets().worksheet("log_absensi")
        with kunci_tulis():
            nilai = ws.get_all_values()
            if not nilai:
                return False, "Header tab log_absensi kosong. Hubungi admin."
            header = nilai[0]
            peta, hilang = _peta_kolom(header)
            if hilang:
                return False, f"Kolom tidak ditemukan di log_absensi: {', '.join(hilang)}."

            klp = str(id_klp).strip()
            for baris in nilai[1:]:
                if _sel(baris, peta["id_kelompok"]) == klp and ke_int(_sel(baris, peta["pertemuan_ke"])) == pert:
                    return False, (
                        f"Absensi pertemuan {pert} untuk kelompok {klp} sudah tersimpan. "
                        "Gunakan tab Koreksi Absensi untuk mengubahnya."
                    )

            waktu = _sekarang_wib().strftime("%Y-%m-%d %H:%M:%S")
            tanggal = tgl.strftime("%Y-%m-%d") if hasattr(tgl, "strftime") else str(tgl)
            materi_bersih = (materi or "").strip()
            baru = []
            for a in anggota.itertuples(index=False):
                nim = str(a.nim).strip()
                st_mhs = status_kunci.get(kunci_nim(nim), "Hadir")
                if st_mhs not in STATUS_OPSI:
                    return False, f"Status '{st_mhs}' untuk NIM {nim} tidak valid."
                baris = [""] * len(header)
                baris[peta["timestamp"]] = waktu
                baris[peta["tanggal"]] = tanggal
                baris[peta["pertemuan_ke"]] = pert
                baris[peta["id_kelompok"]] = klp
                baris[peta["nim"]] = nim
                baris[peta["nama_mahasiswa"]] = str(getattr(a, "nama_mahasiswa", "")).strip()
                baris[peta["status"]] = st_mhs
                baris[peta["materi"]] = materi_bersih
                baru.append(baris)

            mulai = len(nilai) + 1
            akhir = mulai + len(baru) - 1
            if akhir > ws.row_count:
                ws.add_rows(akhir - ws.row_count)
            ws.update(values=baru, range_name=f"A{mulai}", value_input_option="RAW")

        load_data.clear()
        return True, ""
    except Exception as e:
        return False, f"Gagal menyimpan absensi: {e}"


def simpan_koreksi(id_klp, pert: int, perubahan: dict, materi_baru: str):
    try:
        pert = int(pert)
        perubahan = {kunci_nim(k): v for k, v in (perubahan or {}).items()}
        for nim_k, st_baru in perubahan.items():
            if st_baru not in STATUS_OPSI:
                return False, f"Status '{st_baru}' tidak valid."
        materi_baru = (materi_baru or "").strip()

        ws = init_gsheets().worksheet("log_absensi")
        with kunci_tulis():
            nilai = ws.get_all_values()
            if not nilai:
                return False, "Header tab log_absensi kosong. Hubungi admin."
            peta, hilang = _peta_kolom(nilai[0])
            if hilang:
                return False, f"Kolom tidak ditemukan di log_absensi: {', '.join(hilang)}."

            klp = str(id_klp).strip()
            baris_target = [
                (no, baris)
                for no, baris in enumerate(nilai[1:], start=2)
                if _sel(baris, peta["id_kelompok"]) == klp and ke_int(_sel(baris, peta["pertemuan_ke"])) == pert
            ]
            if not baris_target:
                return False, f"Absensi pertemuan {pert} untuk kelompok {klp} tidak ditemukan."

            ada = {kunci_nim(_sel(b, peta["nim"])) for _, b in baris_target}
            tak_ketemu = [k for k in perubahan if k not in ada]
            if tak_ketemu:
                return False, f"NIM tidak ada di pertemuan {pert}: {', '.join(tak_ketemu)}."

            data = []
            for no, baris in baris_target:
                nim_k = kunci_nim(_sel(baris, peta["nim"]))
                if nim_k in perubahan and perubahan[nim_k] != _sel(baris, peta["status"]):
                    data.append({"range": rowcol_to_a1(no, peta["status"] + 1), "values": [[perubahan[nim_k]]]})
                if materi_baru != _sel(baris, peta["materi"]):
                    data.append({"range": rowcol_to_a1(no, peta["materi"] + 1), "values": [[materi_baru]]})

            if not data:
                return False, "Tidak ada perubahan yang perlu disimpan."
            ws.batch_update(data, value_input_option="RAW")

        load_data.clear()
        return True, ""
    except Exception as e:
        return False, f"Gagal menyimpan koreksi: {e}"


def ganti_pin(id_klp, pin_baru: str, kolom_pin: str = "pin"):
    try:
        pin_baru = str(pin_baru).strip()
        kolom_pin = str(kolom_pin).strip().lower()
        ws = init_gsheets().worksheet("master_kelompok")
        with kunci_tulis():
            nilai = ws.get_all_values()
            if not nilai:
                return False, "Tab master_kelompok kosong. Hubungi admin."
            header = [str(h).strip().lower() for h in nilai[0]]
            if "id_kelompok" not in header or kolom_pin not in header:
                return False, f"Kolom id_kelompok / {kolom_pin} tidak ditemukan di master_kelompok."
            i_id, i_pin = header.index("id_kelompok"), header.index(kolom_pin)
            for no, baris in enumerate(nilai[1:], start=2):
                if _sel(baris, i_id) == str(id_klp).strip():
                    ws.update(
                        values=[[pin_baru]],
                        range_name=rowcol_to_a1(no, i_pin + 1),
                        value_input_option="RAW",
                    )
                    load_data.clear()
                    return True, ""
        return False, "Kelompok tidak ditemukan di master_kelompok."
    except Exception as e:
        return False, f"Gagal mengganti PIN: {e}"


# ==============================================================================
# OLAH DATA KEHADIRAN (TER-CACHE UNTUK KECEPATAN TINGGI)
# ==============================================================================
@st.cache_data(show_spinner=False)
def siapkan_log(df: pd.DataFrame) -> pd.DataFrame:
    kolom = ["timestamp", "tanggal", "pertemuan_ke", "id_kelompok", "nim", "nama_mahasiswa", "status", "materi"]
    log = df.copy() if df is not None and not df.empty else pd.DataFrame(columns=kolom)
    for k in kolom:
        if k not in log.columns:
            log[k] = ""
    log["id_kelompok"] = log["id_kelompok"].astype(str).str.strip()
    log["nim"] = bersihkan_nim(log["nim"])
    log["nim_key"] = log["nim"].map(kunci_nim)
    log["status"] = log["status"].astype(str).str.strip().str.title()
    log["materi"] = log["materi"].astype(str).str.strip().replace("nan", "")
    log["timestamp"] = log["timestamp"].astype(str).str.strip().replace("nan", "")
    log["_p"] = pd.to_numeric(log["pertemuan_ke"], errors="coerce")
    log = log.dropna(subset=["_p"]).copy()
    log["_p"] = log["_p"].astype(int)
    log["_tgl"] = pd.to_datetime(log["tanggal"], errors="coerce")
    return log.reset_index(drop=True)


def _pertama(s):
    return next((m for m in s if m), "")


@st.cache_data(show_spinner=False)
def ringkas_pertemuan(log_klp: pd.DataFrame) -> pd.DataFrame:
    if log_klp.empty:
        return pd.DataFrame(columns=["_p", "_tgl", "Dicatat", "Materi", "Hadir", "Total"])
    return (
        log_klp.groupby("_p", as_index=False)
        .agg(
            _tgl=("_tgl", "min"),
            Dicatat=("timestamp", _pertama),
            Materi=("materi", _pertama),
            Hadir=("status", lambda s: int((s == "Hadir").sum())),
            Total=("status", "size"),
        )
        .sort_values("_p")
        .reset_index(drop=True)
    )


@st.cache_data(show_spinner=False)
def rekap_mahasiswa(anggota: pd.DataFrame, log_klp: pd.DataFrame) -> pd.DataFrame:
    total = int(log_klp["_p"].nunique()) if not log_klp.empty else 0
    log_sorted = log_klp.sort_values("_p") if not log_klp.empty else log_klp
    grouped = {k: g for k, g in log_sorted.groupby("nim_key")} if not log_sorted.empty else {}

    baris = []
    for a in anggota.itertuples(index=False):
        l = grouped.get(a.nim_key)
        if l is None or l.empty:
            hit = {s: 0 for s in STATUS_OPSI}
            kapan = "-"
        else:
            hit = {s: int((l["status"] == s).sum()) for s in STATUS_OPSI}
            absen = l[l["status"].isin(STATUS_TIDAK_HADIR)]
            kapan = ", ".join(
                f"{fmt_tgl(tgl)} ({st_val})"
                for tgl, st_val in zip(absen["_tgl"], absen["status"])
            ) or "-"
        baris.append(
            {
                "NIM": a.nim,
                "Nama": a.nama_mahasiswa,
                **hit,
                "Pertemuan": total,
                "Persen": round(hit["Hadir"] / total * 100) if total else 0,
                "Kapan tidak hadir": kapan,
            }
        )
    return pd.DataFrame(baris).sort_values("Nama").reset_index(drop=True)


def tabel_pertemuan(pert: pd.DataFrame):
    t = pd.DataFrame(
        {
            "Pertemuan": pert["_p"].tolist(),
            "Tanggal": [fmt_tgl(x) for x in pert["_tgl"]],
            "Dicatat pada": pert["Dicatat"].tolist(),
            "Materi": [m or "-" for m in pert["Materi"]],
            "Hadir": [f"{h} dari {n}" for h, n in zip(pert["Hadir"], pert["Total"])],
        }
    )
    st.dataframe(t.sort_values("Pertemuan", ascending=False), hide_index=True, **LEBAR)


def tabel_rekap(rekap: pd.DataFrame):
    t = rekap[["Nama", "Hadir", "Izin", "Sakit", "Alpa", "Persen"]].rename(columns={"Persen": "Kehadiran"})
    st.dataframe(
        t,
        hide_index=True,
        **LEBAR,
        column_config={
            "Kehadiran": st.column_config.ProgressColumn("Kehadiran", format="%d%%", min_value=0, max_value=100)
        },
    )


def tampil_ketidakhadiran(rekap: pd.DataFrame, log_klp: pd.DataFrame, anggota: pd.DataFrame):
    st.caption("Daftar anggota yang pernah tidak hadir beserta tanggalnya.")
    absen = rekap[rekap[STATUS_TIDAK_HADIR].sum(axis=1) > 0]
    if absen.empty:
        st.success("Semua anggota hadir di setiap pertemuan.")
        return
    st.dataframe(
        absen[["Nama", "Izin", "Sakit", "Alpa", "Kapan tidak hadir"]],
        hide_index=True,
        **LEBAR,
        column_config={"Kapan tidak hadir": st.column_config.TextColumn("Kapan tidak hadir", width="large")},
    )
    with st.expander("Lihat rincian per tanggal"):
        d = log_klp[log_klp["status"].isin(STATUS_TIDAK_HADIR)].copy()
        nama_nim = dict(zip(anggota["nim_key"], anggota["nama_mahasiswa"]))
        d["Nama"] = [nama_nim.get(k, n) for k, n in zip(d["nim_key"], d["nama_mahasiswa"])]
        d["Tanggal"] = d["_tgl"].map(fmt_tgl)
        d = d.sort_values(["_tgl", "_p", "Nama"])
        d = d.rename(columns={"_p": "Pertemuan", "status": "Status", "materi": "Materi"})
        d["Materi"] = d["Materi"].replace("", "-")
        st.dataframe(d[["Tanggal", "Pertemuan", "Nama", "Status", "Materi"]], hide_index=True, **LEBAR)


# ==============================================================================
# [SECTION 2 - ANGGOTA 2] HALAMAN PEMBINA & KETUA KELOMPOK (LAZY RENDER + FRAGMENT)
# ==============================================================================
@FRAGMENT
def _frag_koreksi_pembina(id_klp: str, tersimpan: list, log: pd.DataFrame, nama_map: dict):
    if not tersimpan:
        st.info("Belum ada absensi yang tersimpan untuk dikoreksi.")
        return
    verk = st.session_state.setdefault("ver_koreksi", 0)
    pilih = st.selectbox(
        "Pertemuan yang dikoreksi",
        tersimpan,
        index=len(tersimpan) - 1,
        format_func=lambda p: f"Pertemuan {p}",
        key=f"kor_pert_{verk}",
    )
    baris = log[log["_p"] == pilih]
    status_kini = dict(zip(baris["nim_key"], baris["status"]))
    materi_kini = next((m for m in baris["materi"] if m), "")

    with st.form(f"form_koreksi_{verk}_{pilih}"):
        materi_baru = st.text_input("Materi", value=materi_kini, key=f"kor_materi_{verk}_{pilih}")
        st.caption("Status saat ini sudah terpilih. Ubah hanya yang salah.")
        pilihan = {}
        for no, n in enumerate([n for n in nama_map if kunci_nim(n) in status_kini], start=1):
            kini = status_kini.get(kunci_nim(n), "Hadir")
            idx = STATUS_OPSI.index(kini) if kini in STATUS_OPSI else 0
            pilihan[n] = st.radio(
                f"{no}. {nama_map[n]}",
                STATUS_OPSI,
                index=idx,
                horizontal=True,
                key=f"kor_st_{verk}_{pilih}_{n}",
            )
        kirim_k = st.form_submit_button("Simpan Koreksi", type="primary", **LEBAR)

    if kirim_k:
        perubahan = {n: s for n, s in pilihan.items() if s != status_kini.get(kunci_nim(n))}
        with st.spinner("Menyimpan..."):
            ok, pesan = simpan_koreksi(id_klp, int(pilih), perubahan, materi_baru.strip())
        if ok:
            st.session_state["_flash"] = ("success", f"Koreksi pertemuan {int(pilih)} berhasil disimpan.")
            st.session_state["ver_koreksi"] = verk + 1
            st.rerun()
        else:
            st.error(pesan)


def halaman_pembina():
    auth = st.session_state.auth
    id_klp = str(auth["id_kelompok"]).strip()
    is_ketua = auth.get("role") == "ketua"
    subjudul = f"Kelompok {id_klp} (Ketua Kelompok)" if is_ketua else f"Kelompok {id_klp}"
    header_user(f"Assalamu'alaikum, {auth['nama']}", subjudul)
    tampilkan_flash()

    mhs = df_mhs[df_mhs["id_kelompok"] == id_klp] if not df_mhs.empty else pd.DataFrame()
    if mhs.empty:
        st.warning("Belum ada mahasiswa di kelompok ini. Hubungi koordinator.")
        return
    mhs = mhs.sort_values("nama_mahasiswa").reset_index(drop=True)
    nama_map = dict(zip(mhs["nim"], mhs["nama_mahasiswa"]))

    semua_log = siapkan_log(df_log)
    log = semua_log[semua_log["id_kelompok"] == id_klp].copy()
    tersimpan = sorted(log["_p"].unique().tolist())
    pert_default = min((tersimpan[-1] if tersimpan else 0) + 1, MAX_PERTEMUAN)

    opsi_menu = ["Isi Absensi", "Akun"] if is_ketua else ["Ringkasan", "Isi Absensi", "Tidak Hadir", "Koreksi", "Akun"]
    menu = _pilih_navigasi(opsi_menu, key=f"nav_{auth['role']}")
    st.divider()

    if menu == "Ringkasan" and not is_ketua:
        pert = ringkas_pertemuan(log)
        if pert.empty:
            st.info("Belum ada pertemuan yang tercatat. Buka menu **Isi Absensi** untuk memulai.")
        else:
            rekap = rekap_mahasiswa(mhs, log)
            rata = round((log["status"] == "Hadir").mean() * 100)
            m1, m2, m3 = st.columns(3)
            m1.metric("Pertemuan", len(pert))
            m2.metric("Rata-rata hadir", f"{rata}%")
            m3.metric("Anggota", len(mhs))

            perhatian = rekap[rekap["Persen"] < AMBANG_PERHATIAN]
            if perhatian.empty:
                st.success("Kehadiran anggota kelompok Anda baik. Alhamdulillah.")
            else:
                st.warning(
                    "Perlu diperhatikan (sering tidak hadir): "
                    + ", ".join(f"{r.Nama} ({r.Persen}%)" for r in perhatian.itertuples(index=False))
                )

            gr = pd.DataFrame(
                {
                    "Pertemuan": [f"Ke-{p}" for p in pert["_p"]],
                    "Kehadiran (%)": (pert["Hadir"] / pert["Total"] * 100).round(0),
                }
            )
            fig = px.bar(gr, x="Pertemuan", y="Kehadiran (%)", title="Kehadiran tiap pertemuan")
            fig.update_traces(marker_color=BIRU)
            fig.update_layout(yaxis_range=[0, 100], margin=dict(l=10, r=10, t=55, b=10))
            st.plotly_chart(fig, **LEBAR)

            st.subheader("Kehadiran tiap anggota")
            tabel_rekap(rekap)
            st.subheader("Pertemuan yang sudah dilakukan")
            tabel_pertemuan(pert)

    elif menu == "Isi Absensi":
        ver = st.session_state.setdefault("ver_absen", 0)
        c1, c2 = st.columns(2)
        tgl = c1.date_input("Tanggal", value=_sekarang_wib().date(), key=f"abs_tgl_{ver}")
        pert_ke = c2.number_input(
            "Pertemuan ke", min_value=1, max_value=MAX_PERTEMUAN, value=pert_default, step=1, key=f"abs_pert_{ver}"
        )
        sudah_ada = int(pert_ke) in tersimpan
        if sudah_ada:
            pesan_kunci = (
                f"Pertemuan {int(pert_ke)} sudah tersimpan. Hubungi pembina jika ada kesalahan input."
                if is_ketua
                else f"Pertemuan {int(pert_ke)} sudah tersimpan. Gunakan menu **Koreksi** untuk mengubahnya."
            )
            st.warning(pesan_kunci)

        with st.form(f"form_absen_{ver}"):
            materi = st.text_input("Materi", placeholder="Materi yang dibahas", key=f"abs_materi_{ver}")
            st.markdown("**Kehadiran**")
            st.caption("Semua anggota otomatis **Hadir**. Ubah hanya bagi yang tidak hadir.")
            status = {}
            for no, (n, nama) in enumerate(nama_map.items(), start=1):
                status[n] = st.radio(
                    f"{no}. {nama}", STATUS_OPSI, index=0, horizontal=True, key=f"abs_st_{ver}_{n}"
                )
            kirim = st.form_submit_button("Simpan Absensi", type="primary", disabled=sudah_ada, **LEBAR)

        if kirim:
            with st.spinner("Menyimpan..."):
                ok, pesan = simpan_absensi(id_klp, tgl, int(pert_ke), materi.strip(), mhs, status)
            if ok:
                st.session_state["_flash"] = ("success", f"Absensi pertemuan {int(pert_ke)} berhasil disimpan.")
                st.session_state["ver_absen"] = ver + 1
                st.rerun()
            else:
                st.error(pesan)

    elif menu == "Tidak Hadir" and not is_ketua:
        if log.empty:
            st.info("Belum ada absensi yang tersimpan.")
        else:
            rekap = rekap_mahasiswa(mhs, log)
            tampil_ketidakhadiran(rekap, log, mhs)

    elif menu == "Koreksi" and not is_ketua:
        _frag_koreksi_pembina(id_klp, tersimpan, log, nama_map)

    elif menu == "Akun":
        st.subheader("Ganti PIN")
        st.caption("PIN dipakai untuk masuk ke aplikasi. Gunakan 4–8 karakter dan jangan dibagikan ke orang lain.")
        vp = st.session_state.setdefault("ver_pin", 0)
        with st.form(f"form_pin_{vp}"):
            lama = st.text_input("PIN lama", type="password", max_chars=8, key=f"pin_lama_{vp}")
            baru = st.text_input("PIN baru", type="password", max_chars=8, key=f"pin_baru_{vp}")
            ulang = st.text_input("Ulangi PIN baru", type="password", max_chars=8, key=f"pin_ulang_{vp}")
            kirim_p = st.form_submit_button("Simpan PIN Baru", type="primary", **LEBAR)

        if kirim_p:
            lama, baru, ulang = lama.strip(), baru.strip(), ulang.strip()
            kol_pin = "pin_ketua" if is_ketua else "pin"
            role_tok = "ketua" if is_ketua else "pembina"
            kunci = f"gantipin:{role_tok}:{id_klp}"
            row = df_kelompok[df_kelompok["id_kelompok"] == id_klp].iloc[0]
            pin_sekarang = str(row[kol_pin]).strip()
            terkunci = sisa_kunci(kunci)
            if not lama or not baru or not ulang:
                st.warning("Semua kolom harus diisi.")
            elif terkunci:
                st.error(f"Terlalu banyak percobaan salah. Coba lagi dalam {math.ceil(terkunci / 60)} menit.")
            elif not aman_sama(lama, pin_sekarang):
                sisa = catat_gagal(kunci)
                st.error(f"PIN lama salah. Sisa percobaan: {sisa}." if sisa else "PIN lama salah 5 kali. Dikunci 5 menit.")
            elif len(baru) < 4:
                st.warning("PIN baru minimal 4 karakter.")
            elif baru != ulang:
                st.warning("PIN baru dan pengulangannya tidak sama.")
            elif baru == lama:
                st.warning("PIN baru harus berbeda dari PIN lama.")
            else:
                with st.spinner("Menyimpan..."):
                    ok, pesan = ganti_pin(id_klp, baru, kolom_pin=kol_pin)
                if ok:
                    reset_gagal(kunci)
                    st.session_state["_cookie_cmd"] = {
                        "aksi": "set",
                        "token": buat_token({"r": role_tok, "i": id_klp, "f": sidik(baru)}),
                    }
                    st.session_state["_flash"] = ("success", "PIN berhasil diganti. Gunakan PIN baru saat masuk berikutnya.")
                    st.session_state["ver_pin"] = vp + 1
                    st.rerun()
                else:
                    st.error(pesan)


# ==============================================================================
# [SECTION 3 & 4 - ANGGOTA 3] MODUL ASA (PROFILING KLASTER + FRAGMENT + ST.FORM)
# ==============================================================================
@st.cache_data(show_spinner="Menganalisis pola profil dan membagi kelompok...")
def jalankan_pipeline(df_siap, k_pilihan, min_n, max_n, target, gabung_gender):
    return asa.jalankan_pembagian(df_siap, k_pilihan, min_n, max_n, target, gabung_gender)


@st.cache_data(show_spinner=False)
def _siapkan_csv_asa(df_h: pd.DataFrame, ringkas: pd.DataFrame):
    hasil_csv = df_h.drop(columns=["PC1", "PC2", "Klaster_No"], errors="ignore").to_csv(index=False).encode("utf-8-sig")
    ringkas_csv = ringkas.to_csv(index=False).encode("utf-8-sig")
    master_mhs_csv = asa.format_master_mahasiswa(df_h).to_csv(index=False).encode("utf-8-sig")
    master_klp_csv = asa.format_master_kelompok(ringkas).to_csv(index=False).encode("utf-8-sig")
    return hasil_csv, ringkas_csv, master_mhs_csv, master_klp_csv


PENJELASAN_ASA = """
**Tujuannya:** mengelompokkan mahasiswa berdasarkan kemiripan profil karakter dan kebutuhan pembinaan, bukan memeringkat tingkat kepintaran.

1. **Pemetaan Profil (K-Means).** Enam nilai ASA tiap mahasiswa distandarkan, lalu model mendeteksi pola kemiripan secara otomatis dan menamai tiap klaster sesuai aspek unggul serta area yang perlu dikuatkan.
2. **Validasi Klaster.** Sistem mengukur kejelasan pemisahan klaster (*Silhouette Score*) dan stabilitasnya pada sampel acak (*Adjusted Rand Index*).
3. **Pembagian Kelompok Homogen.** Mahasiswa dengan profil kebutuhan yang serupa dikelompokkan bersama (ukuran 10–13 orang, ikhwan dan akhwat terpisah) agar pembina bisa menerapkan strategi pendampingan yang fokus dan seragam.
4. **Penyeimbangan.** Kelompok dalam profil klaster yang sama diseimbangkan menggunakan *snake draft*.
5. **Fokus Pendampingan.** Setiap kelompok dilengkapi rekomendasi pendekatan utama untuk pembina tanpa membatasi jenjang pembina.
"""


def _render_analisis_dan_unduh_asa(hasil, df_h, ringkas):
    st.markdown("#### Kualitas pemetaan profil ASA")
    q1, q2, q3 = st.columns(3)
    q1.metric("Silhouette score", f"{hasil['silhouette']:.3f}")
    stabilitas = hasil.get("stabilitas")
    q2.metric("Stabilitas ARI", "Belum tersedia" if stabilitas is None else f"{stabilitas:.3f}")
    q3.metric("Jumlah klaster", hasil["k"], help=f"Rekomendasi otomatis: {hasil['k_rekomendasi']} klaster")

    if stabilitas is None:
        st.caption("Stabilitas ARI belum dihitung karena jumlah data kurang dari 15 mahasiswa.")
    st.caption(
        "Silhouette mendekati 1 menunjukkan pemisahan pola antar-klaster lebih tegas. "
        "ARI mendekati 1 menunjukkan pola klaster relatif stabil saat diuji pada subsampel acak."
    )

    sub = _pilih_navigasi(
        ["Visualisasi Klaster", "Evaluasi K-Means", "Profil & Ringkasan", "Unduh Data"],
        key="nav_sub_asa",
    )

    if sub == "Visualisasi Klaster":
        st.markdown("**Sebaran mahasiswa berdasarkan dua komponen PCA**")
        fig_pca = px.scatter(
            df_h,
            x="PC1",
            y="PC2",
            color="Profil_Klaster",
            symbol="Gender",
            hover_name="Nama",
            hover_data={
                "NIM": True,
                "Skor_Rata": ":.1f",
                "Kelompok_BPI_Baru": True,
                "PC1": False,
                "PC2": False,
            },
            title="Peta Sebaran Profil ASA (PCA)",
            labels={"PC1": "Komponen utama 1", "PC2": "Komponen utama 2", "Profil_Klaster": "Profil Klaster", "Gender": "Gender"},
            color_discrete_sequence=PALET_TIER,
        )
        fig_pca.update_layout(legend=dict(orientation="h", y=-0.25), margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig_pca, **LEBAR)
        var = hasil.get("pca_var", [0, 0])
        st.caption(
            f"Dua komponen PCA menjelaskan {sum(var) * 100:.1f}% variasi data "
            f"(PC1 {var[0] * 100:.1f}% dan PC2 {var[1] * 100:.1f}%)."
        )

        st.markdown("**Karakteristik rata-rata enam aspek pada setiap klaster**")
        centroid = hasil["centroid"].reset_index().melt(
            id_vars="Profil Klaster", var_name="Aspek ASA", value_name="Rata-rata"
        )
        fig_centroid = px.bar(
            centroid,
            x="Aspek ASA",
            y="Rata-rata",
            color="Profil Klaster",
            barmode="group",
            color_discrete_sequence=PALET_TIER,
            title="Perbandingan karakteristik nilai tiap klaster",
        )
        fig_centroid.update_layout(yaxis_range=[0, 100], legend=dict(orientation="h", y=-0.25), margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig_centroid, **LEBAR)

    elif sub == "Evaluasi K-Means":
        evaluasi = hasil["evaluasi_k"].copy()
        st.markdown("**Perbandingan kandidat jumlah klaster (k)**")
        st.dataframe(evaluasi, **LEBAR, hide_index=True)
        if not evaluasi.empty:
            e1, e2 = st.columns(2)
            with e1:
                fig_inertia = px.line(
                    evaluasi, x="k", y="Inertia", markers=True,
                    title="Metode Elbow (Inertia)", labels={"k": "Jumlah klaster (k)", "Inertia": "Inertia"},
                )
                fig_inertia.update_traces(line_color=BIRU)
                st.plotly_chart(fig_inertia, **LEBAR)
            with e2:
                fig_sil = px.line(
                    evaluasi, x="k", y="Silhouette", markers=True,
                    title="Silhouette tiap kandidat k", labels={"k": "Jumlah klaster (k)", "Silhouette": "Silhouette"},
                )
                fig_sil.update_traces(line_color=BIRU)
                st.plotly_chart(fig_sil, **LEBAR)
            st.info(
                f"Jumlah klaster yang digunakan: {hasil['k']}. "
                f"Rekomendasi otomatis berdasarkan silhouette tertinggi: {hasil['k_rekomendasi']}."
            )

    elif sub == "Profil & Ringkasan":
        st.markdown("**Rata-rata nilai enam aspek per klaster profil**")
        st.dataframe(hasil["centroid"], **LEBAR)
        st.markdown("**Ringkasan kelompok hasil optimasi**")
        st.dataframe(ringkas, **LEBAR, hide_index=True)
        ukuran = ringkas[["Kelompok", "Jumlah"]].copy()
        fig_ukuran = px.bar(
            ukuran, x="Kelompok", y="Jumlah", color="Kelompok",
            title="Jumlah anggota setiap kelompok",
            labels={"Kelompok": "Kelompok BPI", "Jumlah": "Jumlah mahasiswa"},
        )
        fig_ukuran.update_layout(showlegend=False, margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig_ukuran, **LEBAR)

        with st.expander("Lihat profil seluruh mahasiswa"):
            kolom_profil = [
                "Nama", "NIM", "Gender", "Skor_Rata", "Profil_Klaster", "Kelompok_BPI_Baru",
                "Aspek_Unggul", "Fokus_Penguatan", "Rekomendasi_Peran",
            ]
            st.dataframe(df_h[kolom_profil], **LEBAR, hide_index=True)

    elif sub == "Unduh Data":
        st.markdown("**Unduh hasil analisis**")
        st.caption("File CSV menggunakan encoding UTF-8 dengan BOM agar lebih mudah dibuka di Microsoft Excel.")
        hasil_csv, ringkas_csv, master_mhs_csv, master_klp_csv = _siapkan_csv_asa(df_h, ringkas)

        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Unduh hasil lengkap mahasiswa",
                data=hasil_csv,
                file_name="hasil_analisis_asa_mahasiswa.csv",
                mime="text/csv",
                **LEBAR,
                key="unduh_hasil_asa_mahasiswa",
            )
            st.download_button(
                "Unduh format master_mahasiswa",
                data=master_mhs_csv,
                file_name="master_mahasiswa_baru.csv",
                mime="text/csv",
                **LEBAR,
                key="unduh_master_mhs_asa",
            )
        with d2:
            st.download_button(
                "Unduh ringkasan kelompok",
                data=ringkas_csv,
                file_name="ringkasan_kelompok_bpi.csv",
                mime="text/csv",
                **LEBAR,
                key="unduh_ringkas_asa",
            )
            st.download_button(
                "Unduh format master_kelompok",
                data=master_klp_csv,
                file_name="master_kelompok_baru.csv",
                mime="text/csv",
                **LEBAR,
                key="unduh_master_klp_asa",
            )

        st.info(
            "Kolom nama pembina, PIN, dan HP pada master_kelompok memang dikosongkan "
            "agar koordinator bebas memasangkan pembina ke kelompok mana saja sesuai fokus pendampingannya."
        )


@FRAGMENT
def blok_asa():
    st.subheader("Pembagian Kelompok BPI (Pemetaan Profil ASA)")
    st.caption("Unggah data penilaian ASA untuk memetakan pola karakter mahasiswa dan membentuk kelompok BPI.")

    with st.expander("Panduan format data dan cara kerja", expanded=False):
        st.markdown(PENJELASAN_ASA)
        st.markdown(
            "**Kolom wajib:** `Nama`, `NIM`, serta enam aspek ASA: "
            + ", ".join(f"`{x}`" for x in asa.FITUR_ASA)
            + ". File juga harus memiliki kolom `Gender` atau `Kelompok`."
        )
        st.download_button(
            "Unduh Template CSV",
            data=asa.template_csv().encode("utf-8-sig"),
            file_name="template_data_asa.csv",
            mime="text/csv",
            key="unduh_template_asa",
        )

    unggahan = st.file_uploader(
        "Unggah data mahasiswa (CSV atau Excel)",
        type=["csv", "xlsx", "xls"],
        key="unggahan_data_asa",
        help="Gunakan template jika belum memiliki format data yang sesuai.",
    )

    if unggahan is None:
        st.info("Silakan unggah file data ASA untuk memulai.")
        if st.session_state.get("hasil_analisis_asa") is not None:
            if st.button("Hapus hasil analisis sebelumnya", key="hapus_hasil_asa"):
                st.session_state.pop("hasil_analisis_asa", None)
                st.rerun()
        return

    try:
        sidik_file_asa = hashlib.sha256(unggahan.getvalue()).hexdigest()
        if st.session_state.get("sidik_file_analisis_asa") == sidik_file_asa and "df_siap_asa" in st.session_state:
            df_siap = st.session_state["df_siap_asa"]
            catatan_validasi = st.session_state.get("catatan_validasi_asa", [])
        else:
            if unggahan.name.lower().endswith(".csv"):
                try:
                    df_raw = pd.read_csv(unggahan)
                except UnicodeDecodeError:
                    unggahan.seek(0)
                    df_raw = pd.read_csv(unggahan, encoding="latin-1")
            else:
                df_raw = pd.read_excel(unggahan)
            df_siap, catatan_validasi = asa.siapkan_data(df_raw)
            st.session_state.pop("hasil_analisis_asa", None)
            st.session_state["sidik_file_analisis_asa"] = sidik_file_asa
            st.session_state["df_siap_asa"] = df_siap
            st.session_state["catatan_validasi_asa"] = catatan_validasi
    except Exception as e:
        st.error(f"Data belum dapat diproses: {e}")
        return

    st.success("File berhasil dibaca dan lolos validasi dasar.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Mahasiswa valid", f"{len(df_siap):,}")
    m2.metric("Ikhwan", int((df_siap["Gender"] == "Ikhwan").sum()))
    m3.metric("Akhwat", int((df_siap["Gender"] == "Akhwat").sum()))

    for pesan in catatan_validasi:
        st.warning(pesan)
    if (df_siap["Gender"] == "Tidak diketahui").any():
        st.warning(
            f"{int((df_siap['Gender'] == 'Tidak diketahui').sum())} mahasiswa memiliki gender "
            "yang belum dikenali. Periksa kolom Gender/Kelompok sebelum membagi kelompok."
        )

    with st.expander("Pratinjau data setelah validasi", expanded=False):
        kolom_tampil = ["Nama", "NIM", "Gender"] + asa.FITUR_ASA
        if "Data_Dilengkapi" in df_siap.columns:
            kolom_tampil.append("Data_Dilengkapi")
        st.dataframe(df_siap[kolom_tampil], **LEBAR, hide_index=True)

    with st.form("form_pengaturan_asa"):
        st.markdown("#### Pengaturan pembagian")
        c1, c2, c3 = st.columns(3)
        with c1:
            pilihan_klaster = st.selectbox(
                "Jumlah klaster profil",
                options=["auto", "2", "3", "4", "5"],
                index=0,
                format_func=lambda x: "Otomatis (silhouette terbaik)" if x == "auto" else f"{x} klaster",
                key="asa_k_pilihan",
            )
        with c2:
            min_n = st.number_input("Minimal anggota/kelompok", min_value=1, max_value=30, value=10, step=1, key="asa_min_n")
        with c3:
            max_n = st.number_input("Maksimal anggota/kelompok", min_value=1, max_value=40, value=13, step=1, key="asa_max_n")

        c4, c5 = st.columns(2)
        with c4:
            target_n = st.number_input(
                "Target anggota/kelompok", min_value=1, max_value=40, value=12, step=1, key="asa_target_n"
            )
        with c5:
            gabung_gender = st.checkbox(
                "Gabungkan ikhwan dan akhwat dalam pembagian",
                value=False,
                key="asa_gabung_gender",
                help="Jika tidak dicentang, pembagian dilakukan terpisah berdasarkan gender.",
            )
        jalankan_btn = st.form_submit_button("Jalankan Pemetaan & Pembagian Kelompok", type="primary", **LEBAR)

    if jalankan_btn:
        if min_n > max_n:
            st.error("Jumlah minimal anggota tidak boleh lebih besar dari jumlah maksimal.")
            return
        if not min_n <= target_n <= max_n:
            st.warning("Target anggota berada di luar rentang minimal–maksimal. Sistem tetap menggunakan target tersebut sebagai preferensi optimasi.")
        try:
            with st.spinner("Mendeteksi pola profil K-Means dan mengoptimalkan kelompok..."):
                hasil = jalankan_pipeline(
                    df_siap, pilihan_klaster, int(min_n), int(max_n), int(target_n), gabung_gender
                )
            st.session_state["hasil_analisis_asa"] = hasil
            st.session_state["sumber_analisis_asa"] = unggahan.name
            st.success("Pemetaan profil dan pembagian kelompok berhasil dijalankan.")
        except Exception as e:
            st.error(f"Analisis gagal dijalankan: {e}")
            return

    hasil = st.session_state.get("hasil_analisis_asa")
    if hasil is not None:
        df_h = hasil["hasil"]
        ringkas = hasil["ringkas"]
        st.divider()
        st.markdown("#### Hasil pembagian kelompok")
        a, b, c, d = st.columns(4)
        a.metric("Jumlah kelompok", len(ringkas))
        b.metric("Mahasiswa terbagi", len(df_h))
        c.metric("Klaster profil", hasil["k"])
        d.metric("Silhouette", f"{hasil['silhouette']:.3f}")
        st.caption(f"Sumber analisis: {st.session_state.get('sumber_analisis_asa', unggahan.name)}")

        if hasil.get("peringatan"):
            with st.expander(f"Catatan analisis ({len(hasil['peringatan'])})", expanded=False):
                for pesan in hasil["peringatan"]:
                    st.warning(pesan)

        mode_asa = _pilih_navigasi(["Daftar Kelompok", "Analisis & Unduhan"], key="nav_hasil_asa")
        if mode_asa == "Daftar Kelompok":
            st.dataframe(
                ringkas,
                **LEBAR,
                hide_index=True,
                column_config={
                    "Rata_Skor": st.column_config.NumberColumn("Rata-rata skor", format="%.1f"),
                    "Std_Skor": st.column_config.NumberColumn("Sebaran skor", format="%.1f"),
                    "Kemurnian_Profil_%": st.column_config.NumberColumn("Kemurnian profil (%)", format="%.0f"),
                },
            )
            daftar_kelompok = ringkas["Kelompok"].tolist()
            if daftar_kelompok:
                pilih_kelompok = st.selectbox("Lihat anggota kelompok", daftar_kelompok, key="pilih_detail_kelompok_asa")
                anggota = df_h[df_h["Kelompok_BPI_Baru"] == pilih_kelompok]
                kolom_anggota = [
                    "Nama", "NIM", "Gender", "Profil_Klaster", "Skor_Rata",
                    "Aspek_Unggul", "Fokus_Penguatan", "Rekomendasi_Peran",
                ]
                st.dataframe(anggota[kolom_anggota], **LEBAR, hide_index=True)
        else:
            _render_analisis_dan_unduh_asa(hasil, df_h, ringkas)


# ==============================================================================
# [SECTION 5 - LEAD] HALAMAN KOORDINATOR (CACHE STATUS + FRAGMENT + LAZY RENDER)
# ==============================================================================
@st.cache_data(show_spinner=False)
def hitung_status_semua_kelompok(master_klp: pd.DataFrame, log: pd.DataFrame, hari_ini: date) -> pd.DataFrame:
    if master_klp.empty:
        return pd.DataFrame()
    grouped_log = {k: g for k, g in log.groupby("id_kelompok")} if not log.empty else {}
    daftar = []
    for r in master_klp.itertuples(index=False):
        id_k = str(r.id_kelompok)
        log_klp = grouped_log.get(id_k, pd.DataFrame(columns=log.columns))
        pert = ringkas_pertemuan(log_klp)
        n = len(pert)
        if n == 0:
            rank, terakhir, persen = 0, "Belum ada", 0
            alasan = "Belum pernah mencatat absensi."
        else:
            persen = round((log_klp["status"] == "Hadir").mean() * 100)
            tgl = pert["_tgl"].max()
            if pd.isna(tgl):
                hari, terakhir = None, "Tanggal tidak terbaca"
            else:
                hari = max(0, (hari_ini - tgl.date()).days)
                terakhir = f"{fmt_tgl(tgl)} ({'hari ini' if hari == 0 else f'{hari} hari lalu'})"

            if n >= MAX_PERTEMUAN:
                rank, alasan = 3, f"Seluruh {MAX_PERTEMUAN} pertemuan sudah dilaksanakan."
            elif hari is None:
                rank, alasan = 1, "Tanggal pertemuan terakhir tidak terbaca."
            elif hari > HARI_TIDAK_AKTIF:
                rank, alasan = 0, f"Sudah {hari} hari tanpa BPI."
            elif hari > HARI_AKTIF:
                rank, alasan = 1, f"Sudah {hari} hari sejak BPI terakhir."
            elif persen < AMBANG_HADIR:
                rank, alasan = 1, f"Kehadiran anggota hanya {persen}%."
            else:
                rank, alasan = 2, "BPI berjalan rutin."
        daftar.append(
            {
                "id": id_k,
                "pembina": r.nama_pembina,
                "hp": r.hp,
                "Status": LABEL_STATUS[rank],
                "rank": rank,
                "Terakhir": terakhir,
                "Pertemuan": n,
                "Kehadiran": persen,
                "Alasan": alasan,
            }
        )
    return pd.DataFrame(daftar)


def _html_ringkasan(n_ok: int, n_cek: int, n_mati: int) -> str:
    def tile(n, label, warna):
        return (
            f'<div class="tile" style="border-top:4px solid {warna}">'
            f'<div class="tile-n">{n}</div><div class="tile-l">{label}</div></div>'
        )

    return '<div class="tiles">' + tile(n_ok, "Aktif", HIJAU) + tile(n_cek, "Perlu dicek", KUNING) + tile(n_mati, "Tidak aktif", MERAH) + "</div>"


def _html_kartu_kelompok(r) -> str:
    warna = WARNA_STATUS[r.rank]
    wa = link_wa(r.hp)
    tautan = f'<a href="{esc(wa)}" target="_blank" rel="noopener">Hubungi via WhatsApp</a>' if wa else "<span></span>"
    return (
        '<div class="kartu">'
        '<div class="kartu-atas">'
        f'<div><div class="kartu-nama">{esc(str(r.pembina))}</div><div class="kartu-sub">Kelompok {esc(str(r.id))}</div></div>'
        f'<span class="pil" style="background:{warna}1F;color:{warna}">{esc(r.Status)}</span>'
        "</div>"
        f'<div class="kartu-info">{esc(r.Alasan)}</div>'
        f'<div class="bar"><div style="width:{int(r.Kehadiran)}%;background:{warna}"></div></div>'
        f'<div class="kartu-bawah"><span>Kehadiran {int(r.Kehadiran)}% &middot; {int(r.Pertemuan)} pertemuan &middot; BPI terakhir: {esc(r.Terakhir)}</span></div>'
        f'<div class="kartu-bawah">{tautan}</div>'
        "</div>"
    )


CSS_CETAK = """<style>
body{font-family:Arial,Helvetica,sans-serif;color:#14365D;margin:0;padding:14px;background:#fff}
.toolbar{margin-bottom:14px}
.toolbar button{background:#1F6FB5;color:#fff;border:0;border-radius:10px;padding:10px 18px;font-size:15px;font-weight:600;cursor:pointer}
.halaman{border:1px solid #D6E4F2;border-radius:12px;padding:20px;margin-bottom:18px}
h2{margin:0 0 2px 0;font-size:20px}
.sub{color:#5b6b80;margin-bottom:12px;font-size:13px}
table.id td{padding:2px 14px 2px 0;font-size:14px}
.ringkas{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}
.kotak{flex:1;min-width:80px;background:#F1F6FB;border:1px solid #D6E4F2;border-radius:10px;padding:8px;text-align:center;font-size:12px;color:#5b6b80}
.kotak b{display:block;font-size:20px;color:#14365D}
table.r{width:100%;border-collapse:collapse;font-size:13px}
table.r th,table.r td{border:1px solid #D6E4F2;padding:6px 8px;text-align:left}
table.r th{background:#F1F6FB}
.catatan{font-size:12px;color:#5b6b80;margin-top:10px}
@media print{.toolbar{display:none}.halaman{border:0;padding:0;page-break-after:always}}
</style>"""


def data_rapor(mhs_row, pembina: str, log_klp: pd.DataFrame, pert: pd.DataFrame) -> dict:
    l = log_klp[log_klp["nim_key"] == mhs_row.nim_key]
    per_status = dict(zip(l["_p"], l["status"]))
    rinci = [
        (int(p), fmt_tgl(tgl), materi or "-", per_status.get(int(p), "Tidak tercatat"))
        for p, tgl, materi in zip(pert["_p"], pert["_tgl"], pert["Materi"])
    ]
    hit = {s: sum(1 for x in rinci if x[3] == s) for s in STATUS_OPSI}
    total = len(rinci)
    return {
        "nama": mhs_row.nama_mahasiswa,
        "nim": mhs_row.nim,
        "kelompok": mhs_row.id_kelompok,
        "pembina": pembina,
        "total": total,
        "hit": hit,
        "persen": round(hit["Hadir"] / total * 100) if total else 0,
        "rinci": rinci,
    }


def html_rapor(d: dict, tgl_cetak: str) -> str:
    baris = "".join(
        f"<tr><td>{p}</td><td>{esc(t)}</td><td>{esc(m)}</td><td>{esc(s)}</td></tr>" for p, t, m, s in d["rinci"]
    ) or "<tr><td colspan='4'>Belum ada pertemuan tercatat.</td></tr>"
    h = d["hit"]
    return f"""<div class="halaman">
<h2>Informasi Kehadiran BPI</h2>
<div class="sub">Dicetak {esc(tgl_cetak)}</div>
<table class="id">
<tr><td>Nama</td><td>: <b>{esc(str(d['nama']))}</b></td></tr>
<tr><td>NIM</td><td>: {esc(str(d['nim']))}</td></tr>
<tr><td>Kelompok</td><td>: {esc(str(d['kelompok']))}</td></tr>
<tr><td>Pembina</td><td>: {esc(str(d['pembina']))}</td></tr>
</table>
<div class="ringkas">
<div class="kotak"><b>{d['total']}</b>Pertemuan</div>
<div class="kotak"><b>{h['Hadir']}</b>Hadir</div>
<div class="kotak"><b>{h['Izin']}</b>Izin</div>
<div class="kotak"><b>{h['Sakit']}</b>Sakit</div>
<div class="kotak"><b>{h['Alpa']}</b>Alpa</div>
<div class="kotak"><b>{d['persen']}%</b>Kehadiran</div>
</div>
<table class="r">
<tr><th>Pertemuan</th><th>Tanggal</th><th>Materi</th><th>Status</th></tr>
{baris}
</table>
<div class="catatan">Persentase kehadiran = jumlah hadir ÷ jumlah pertemuan yang sudah dilaksanakan kelompok.</div>
</div>"""


def dokumen_cetak(bagian: list, dengan_tombol: bool) -> str:
    tombol = '<div class="toolbar"><button onclick="window.print()">Cetak halaman ini</button></div>' if dengan_tombol else ""
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Informasi BPI</title>{CSS_CETAK}</head><body>{tombol}{''.join(bagian)}</body></html>"


@FRAGMENT
def tab_cetak_mahasiswa(master_klp: pd.DataFrame, log: pd.DataFrame):
    st.subheader("Cetak Informasi BPI Mahasiswa")
    if df_mhs.empty or master_klp.empty:
        st.info("Data mahasiswa atau kelompok belum tersedia.")
        return

    pembina_dari = dict(zip(master_klp["id_kelompok"], master_klp["nama_pembina"]))
    cara = st.radio("Cari mahasiswa dengan", ["Ketik nama / NIM", "Pilih dari kelompok"], horizontal=True, key="cetak_cara")
    terpilih = pd.DataFrame()
    nama_berkas = "rapor_bpi"

    if cara == "Ketik nama / NIM":
        q = st.text_input("Nama atau NIM", placeholder="Contoh: Ahmad", key="cetak_q").strip()
        if len(q) < 2:
            st.caption("Ketik minimal 2 huruf.")
        else:
            cocok = df_mhs[
                df_mhs["nama_mahasiswa"].astype(str).str.contains(q, case=False, regex=False)
                | df_mhs["nim"].astype(str).str.contains(q, regex=False)
            ]
            if cocok.empty:
                st.warning("Mahasiswa tidak ditemukan.")
            else:
                opsi = {
                    f"{r.nama_mahasiswa} ({r.nim}) — Kelompok {r.id_kelompok}": idx
                    for idx, r in zip(cocok.head(50).index, cocok.head(50).itertuples(index=False))
                }
                pil = st.selectbox("Pilih mahasiswa", list(opsi.keys()), key="cetak_pil_nama")
                terpilih = cocok.loc[[opsi[pil]]]
                nama_berkas = f"rapor_bpi_{terpilih.iloc[0]['nim']}"
    else:
        label_klp = {
            f"{r.nama_pembina} — Kelompok {r.id_kelompok}": r.id_kelompok for r in master_klp.itertuples(index=False)
        }
        pk = st.selectbox("Kelompok", list(label_klp.keys()), key="cetak_pil_klp")
        id_k = label_klp[pk]
        anggota_k = df_mhs[df_mhs["id_kelompok"] == id_k].sort_values("nama_mahasiswa")
        if anggota_k.empty:
            st.info("Kelompok ini belum punya anggota.")
        else:
            semua = "Semua anggota kelompok"
            opsi = {
                semua: None,
                **{f"{r.nama_mahasiswa} ({r.nim})": idx for idx, r in zip(anggota_k.index, anggota_k.itertuples(index=False))},
            }
            pm = st.selectbox("Mahasiswa", list(opsi.keys()), key=f"cetak_pil_mhs_{id_k}")
            if opsi[pm] is None:
                terpilih = anggota_k
                nama_berkas = f"rapor_bpi_kelompok_{id_k}"
            else:
                terpilih = anggota_k.loc[[opsi[pm]]]
                nama_berkas = f"rapor_bpi_{terpilih.iloc[0]['nim']}"

    if terpilih.empty:
        return

    tgl_cetak = fmt_tgl(_sekarang_wib().date())
    bagian, rows = [], []
    cache_klp = {}
    for m in terpilih.itertuples(index=False):
        id_k = m.id_kelompok
        if id_k not in cache_klp:
            lk = log[log["id_kelompok"] == id_k]
            cache_klp[id_k] = (lk, ringkas_pertemuan(lk))
        log_k, pert_k = cache_klp[id_k]
        d = data_rapor(m, pembina_dari.get(id_k, "-"), log_k, pert_k)
        bagian.append(html_rapor(d, tgl_cetak))
        rows.append({
            "NIM": d["nim"], "Nama": d["nama"], "Kelompok": d["kelompok"], "Pertemuan": d["total"],
            **d["hit"], "Kehadiran (%)": d["persen"],
        })

    if len(terpilih) == 1:
        d1 = rows[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Pertemuan", d1["Pertemuan"])
        k2.metric("Hadir", d1["Hadir"])
        k3.metric("Tidak hadir", d1["Izin"] + d1["Sakit"] + d1["Alpa"])
        k4.metric("Kehadiran", f"{d1['Kehadiran (%)']}%")
    else:
        st.caption(f"{len(terpilih)} lembar siap dicetak (satu halaman per mahasiswa).")

    st.caption("Persentase dihitung dari jumlah pertemuan yang sudah dilaksanakan kelompok mahasiswa tersebut.")
    html_final = dokumen_cetak(bagian, True)
    components.html(html_final, height=720, scrolling=True)

    b1, b2 = st.columns(2)
    with b1:
        st.download_button(
            "Unduh lembar cetak (HTML)",
            data=html_final.encode("utf-8"),
            file_name=f"{nama_berkas}.html",
            mime="text/html",
            key="unduh_rapor_html",
            **LEBAR,
        )
    with b2:
        st.download_button(
            "Unduh rekap (Excel/CSV)",
            data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{nama_berkas}.csv",
            mime="text/csv",
            key="unduh_rapor_csv",
            **LEBAR,
        )


@FRAGMENT
def _frag_detail_kelompok(master_klp: pd.DataFrame, status_df: pd.DataFrame, log: pd.DataFrame):
    if status_df.empty:
        st.info("Belum ada kelompok yang terdaftar.")
        return
    label_klp = {
        f"{r.nama_pembina} — Kelompok {r.id_kelompok}": str(r.id_kelompok) for r in master_klp.itertuples(index=False)
    }
    pilihan = st.selectbox("Pilih kelompok", list(label_klp.keys()), key="koor_pilih_kelompok")
    id_pilih = label_klp[pilihan]
    info = status_df[status_df["id"] == id_pilih].iloc[0]
    log_k = log[log["id_kelompok"] == id_pilih]
    anggota_k = df_mhs[df_mhs["id_kelompok"] == id_pilih] if not df_mhs.empty else pd.DataFrame()

    st.markdown(_html_kartu_kelompok(info_ke_tuple(info)), unsafe_allow_html=True)

    st.subheader("Pertemuan yang sudah dilakukan")
    pert_k = ringkas_pertemuan(log_k)
    if pert_k.empty:
        st.info("Belum ada pertemuan yang tercatat.")
    else:
        tabel_pertemuan(pert_k)

    if anggota_k.empty:
        st.info("Data anggota kelompok ini belum tersedia.")
    else:
        anggota_k = anggota_k.sort_values("nama_mahasiswa").reset_index(drop=True)
        rekap_k = rekap_mahasiswa(anggota_k, log_k)
        st.subheader("Kehadiran anggota")
        tabel_rekap(rekap_k)
        st.subheader("Kapan anggota tidak hadir")
        if log_k.empty:
            st.info("Belum ada absensi.")
        else:
            tampil_ketidakhadiran(rekap_k, log_k, anggota_k)


def info_ke_tuple(row: pd.Series):
    """Ubah satu baris status_df menjadi objek dengan atribut (untuk _html_kartu_kelompok)."""
    return pd.Series(row).to_frame().T.itertuples(index=False).__next__()


def halaman_koordinator():
    header_user("Dashboard Koordinator", "Pantau kegiatan BPI semua kelompok")
    tampilkan_flash()

    menu = _pilih_navigasi(
        ["Kelompok", "Detail Kelompok", "Cetak Info Mahasiswa", "Bagi Kelompok"],
        key="nav_koordinator",
    )
    st.divider()

    if menu == "Bagi Kelompok":
        blok_asa()
        return

    log = siapkan_log(df_log)
    master_klp = df_kelompok.copy()
    for kol in ["id_kelompok", "nama_pembina", "hp"]:
        if kol not in master_klp.columns:
            master_klp[kol] = ""
    master_klp = urutkan_kelompok(master_klp) if not master_klp.empty else master_klp

    if menu == "Cetak Info Mahasiswa":
        tab_cetak_mahasiswa(master_klp, log)
        return

    status_df = hitung_status_semua_kelompok(master_klp, log, _sekarang_wib().date())

    if menu == "Kelompok":
        if status_df.empty:
            st.info("Belum ada kelompok yang terdaftar.")
        else:
            n_ok = int(status_df["rank"].isin([2, 3]).sum())
            n_cek = int((status_df["rank"] == 1).sum())
            n_mati = int((status_df["rank"] == 0).sum())
            st.markdown(_html_ringkasan(n_ok, n_cek, n_mati), unsafe_allow_html=True)

            if n_mati:
                nama_mati = ", ".join(
                    f"{r.pembina} (Kel. {r.id})" for r in status_df[status_df["rank"] == 0].itertuples(index=False)
                )
                st.error(f"Kelompok tidak aktif: {nama_mati}")
            elif n_cek:
                st.warning("Ada kelompok yang perlu dicek. Lihat daftar di bawah.")
            else:
                st.success("Semua kelompok berjalan dengan baik. Alhamdulillah.")

            hanya = st.checkbox("Tampilkan hanya kelompok yang perlu perhatian", value=False)
            tampil = status_df.sort_values(["rank", "id"]).reset_index(drop=True)
            if hanya:
                tampil = tampil[tampil["rank"] <= 1]

            if tampil.empty:
                st.info("Tidak ada kelompok yang perlu perhatian.")
            else:
                tabel = pd.DataFrame(
                    {
                        "Kelompok": [f"{p} (Kel. {i})" for p, i in zip(tampil["pembina"], tampil["id"])],
                        "Status": tampil["Status"],
                        "Keterangan": tampil["Alasan"],
                        "BPI terakhir": tampil["Terakhir"],
                        "Pertemuan": tampil["Pertemuan"],
                        "Kehadiran": tampil["Kehadiran"],
                        "Hubungi": [link_wa(h) for h in tampil["hp"]],
                    }
                )
                st.caption("Klik judul kolom untuk mengurutkan.")
                st.dataframe(
                    tabel,
                    hide_index=True,
                    **LEBAR,
                    column_config={
                        "Kehadiran": st.column_config.ProgressColumn(
                            "Kehadiran", format="%d%%", min_value=0, max_value=100
                        ),
                        "Hubungi": st.column_config.LinkColumn("Hubungi", display_text="WhatsApp"),
                    },
                )

            with st.expander("Bagaimana status dihitung?"):
                st.markdown(
                    f"- **Aktif:** ada BPI dalam {HARI_AKTIF} hari terakhir dan kehadiran minimal {AMBANG_HADIR}%.\n"
                    f"- **Perlu dicek:** BPI terakhir lebih dari {HARI_AKTIF} hari lalu, atau kehadiran di bawah {AMBANG_HADIR}%.\n"
                    f"- **Tidak aktif:** belum pernah absen, atau lebih dari {HARI_TIDAK_AKTIF} hari tanpa BPI.\n"
                    f"- **Selesai:** seluruh {MAX_PERTEMUAN} pertemuan sudah dilaksanakan.\n\n"
                    "Untuk melihat isi kegiatan sebuah kelompok, buka menu **Detail Kelompok**."
                )

    elif menu == "Detail Kelompok":
        _frag_detail_kelompok(master_klp, status_df, log)


# ==============================================================================
# ROUTER UTAMA
# ==============================================================================
auth = st.session_state.auth
if auth is None:
    halaman_login()
elif auth["role"] in ("pembina", "ketua"):
    halaman_pembina()
elif auth["role"] == "koordinator":
    halaman_koordinator()
jalankan_perintah_cookie()