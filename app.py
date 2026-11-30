import base64
import hashlib
import hmac
import json
import math
import re
import threading
import time
from datetime import date, datetime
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
from sklearn.linear_model import LinearRegression

import asa

# Streamlit >= 1.50 memakai width="stretch"; versi lama masih memakai use_container_width
_VERSI = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
LEBAR = {"width": "stretch"} if _VERSI >= (1, 50) else {"use_container_width": True}

# ==============================================================================
# KONFIGURASI HALAMAN & TAMPILAN (DIKUNCI - JANGAN UBAH WARNA/CSS)
# ==============================================================================
LOGO_PATH = Path(__file__).parent / "logo.png"
LOGO = Image.open(LOGO_PATH) if LOGO_PATH.exists() else None

BIRU = "#1F6FB5"
BIRU_TUA = "#14365D"
BIRU_MUDA = "#F1F6FB"
BIRU_GARIS = "#D6E4F2"
PALET_TIER = [BIRU, "#2A9D8F", "#E0A100", "#D62828", "#7B4FA0"]

st.set_page_config(
    page_title="Absensi & Monitoring BPI",
    page_icon=LOGO if LOGO is not None else "📋",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    #MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden;}
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {display: none;}
    .block-container {padding-top: 1.6rem; max-width: 760px;}

    h1, h2, h3, h4 {color: #14365D;}
    .app-title {text-align: center; margin: 0.4rem 0 0.2rem 0; color: #14365D;}
    .app-sub {text-align: center; color: #5b6b80; margin-bottom: 1.4rem;}
    .login-rule {height: 3px; width: 56px; background: #1F6FB5; border-radius: 2px; margin: 0.6rem auto 0.9rem auto;}

    div[data-testid="stForm"] {
        border: 1px solid #D6E4F2; border-radius: 14px;
        padding: 1.2rem 1.2rem 0.8rem 1.2rem; background: #FFFFFF;
    }
    div[data-testid="stExpander"] {border-color: #D6E4F2; border-radius: 12px;}
    .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
        border-radius: 10px; font-weight: 600; min-height: 2.8rem;
    }
    .stButton > button[kind="secondary"], .stFormSubmitButton > button[kind="secondary"] {
        border: 1px solid #1F6FB5; color: #1F6FB5; background: #FFFFFF;
    }
    div[data-testid="stMetric"] {
        background: #F1F6FB; border: 1px solid #D6E4F2; border-radius: 12px; padding: 0.8rem 1rem;
    }
    div[data-testid="stMetricLabel"] {color: #5b6b80;}
    div[data-testid="stMetricValue"] {color: #14365D;}
    button[data-baseweb="tab"] {font-weight: 600;}
    hr {border-color: #D6E4F2 !important;}
    div[data-testid="stElementContainer"]:has(iframe[height="0"]), div[data-testid="stElementContainer"]:has(iframe[height="1"]) {height: 0; margin: 0; overflow: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

STATUS_OPSI = ["Hadir", "Izin", "Sakit", "Alpa"]
STATUS_TIDAK_HADIR = ["Izin", "Sakit", "Alpa"]
MAX_PERTEMUAN = 16

COOKIE_SESI = "bpi_sesi"
MASA_SESI_DETIK = 12 * 3600
BATAS_GAGAL = 5
JEDA_KUNCI_DETIK = 300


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


def urutkan_kelompok(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["_k"] = d["nama_pembina"].map(kunci_nama)
    if "nama_urut" in d.columns:
        manual = d["nama_urut"].astype(str).str.strip().str.lower()
        d["_k"] = np.where(manual != "", manual, d["_k"])
    return d.sort_values(["_k", "id_kelompok"]).drop(columns="_k")


# ==============================================================================
# DATABASE (GOOGLE SHEETS)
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


@st.cache_data(ttl=120, show_spinner="Mengambil data terbaru...")
def load_data():
    sh = init_gsheets()
    df_kelompok = pd.DataFrame(sh.worksheet("master_kelompok").get_all_records())
    df_mhs = pd.DataFrame(sh.worksheet("master_mahasiswa").get_all_records())
    df_log = pd.DataFrame(sh.worksheet("log_absensi").get_all_records())

    if not df_kelompok.empty:
        df_kelompok["id_kelompok"] = df_kelompok["id_kelompok"].astype(str).str.strip()
        df_kelompok["pin"] = df_kelompok["pin"].astype(str).str.strip()
        if "hp" in df_kelompok.columns:
            df_kelompok["hp"] = df_kelompok["hp"].astype(str).str.strip()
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
    c0, c1, c2, c3 = st.columns([1, 4.4, 1.6, 1.3], vertical_alignment="center")
    with c0:
        if LOGO is not None:
            st.image(LOGO, **LEBAR)
    with c1:
        st.markdown(f"### {judul}")
        st.caption(subjudul)
    with c2:
        if st.button("Segarkan", **LEBAR):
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

    tab_pembina, tab_koor = st.tabs(["Masuk sebagai Pembina", "Masuk sebagai Koordinator"])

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
# >>> MULAI SECTION 1 (Ganti isi blok ini dengan kode Section 1)
KOLOM_LOG = ["timestamp", "tanggal", "pertemuan_ke", "id_kelompok", "nim", "nama_mahasiswa", "status", "materi"]


def _sekarang_wib() -> datetime:
    from datetime import timedelta, timezone

    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo("Asia/Jakarta"))
    except Exception:
        return datetime.now(timezone(timedelta(hours=7)))


def _peta_kolom(header):
    """Posisi kolom (0-based) dari baris header, tahan terhadap pergeseran kolom."""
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
            baru = []
            for _, a in anggota.iterrows():
                nim = str(a["nim"]).strip()
                st_mhs = status_kunci.get(kunci_nim(nim), "Hadir")
                if st_mhs not in STATUS_OPSI:
                    return False, f"Status '{st_mhs}' untuk NIM {nim} tidak valid."
                baris = [""] * len(header)
                baris[peta["timestamp"]] = waktu
                baris[peta["tanggal"]] = tanggal
                baris[peta["pertemuan_ke"]] = pert
                baris[peta["id_kelompok"]] = klp
                baris[peta["nim"]] = nim
                baris[peta["nama_mahasiswa"]] = str(a.get("nama_mahasiswa", "")).strip()
                baris[peta["status"]] = st_mhs
                baris[peta["materi"]] = (materi or "").strip()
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
# <<< AKHIR SECTION 1


# ==============================================================================
# [SECTION 2 - ANGGOTA 2] HALAMAN & FORM INPUT PEMBINA
# ==============================================================================
# >>> MULAI SECTION 2 (Ganti isi blok ini dengan kode Section 2)
def halaman_pembina():
    auth = st.session_state.auth
    id_klp = str(auth["id_kelompok"]).strip()
    header_user(f"Assalamu'alaikum, {auth['nama']}", f"Kelompok {id_klp}")
    tampilkan_flash()

    mhs = df_mhs[df_mhs["id_kelompok"] == id_klp] if not df_mhs.empty else pd.DataFrame()
    if mhs.empty:
        st.warning("Belum ada mahasiswa di kelompok ini. Hubungi koordinator.")
        return
    mhs = mhs.sort_values("nama_mahasiswa").reset_index(drop=True)
    nama_map = dict(zip(mhs["nim"], mhs["nama_mahasiswa"]))

    log = df_log[df_log["id_kelompok"] == id_klp].copy() if not df_log.empty else pd.DataFrame()
    if not log.empty:
        log["_p"] = pd.to_numeric(log["pertemuan_ke"], errors="coerce")
        log = log.dropna(subset=["_p"])
        log["_p"] = log["_p"].astype(int)
    tersimpan = sorted(log["_p"].unique().tolist()) if not log.empty else []
    pert_default = min((tersimpan[-1] if tersimpan else 0) + 1, MAX_PERTEMUAN)

    tab_isi, tab_koreksi, tab_riwayat = st.tabs(["Isi Absensi", "Koreksi Absensi", "Riwayat"])

    # ---------------------------------------------------------------- Isi Absensi
    with tab_isi:
        ver = st.session_state.setdefault("ver_absen", 0)
        c1, c2 = st.columns(2)
        tgl = c1.date_input("Tanggal", value=_sekarang_wib().date(), key=f"abs_tgl_{ver}")
        pert = c2.number_input(
            "Pertemuan ke", min_value=1, max_value=MAX_PERTEMUAN, value=pert_default, step=1, key=f"abs_pert_{ver}"
        )
        materi = st.text_input("Materi", placeholder="Materi yang dibahas", key=f"abs_materi_{ver}")

        st.markdown("**Kehadiran**")
        st.caption("Semua anggota otomatis Hadir. Pilih hanya yang tidak hadir.")
        tidak_hadir = st.multiselect(
            "Anggota yang tidak hadir",
            options=list(nama_map.keys()),
            format_func=lambda n: nama_map[n],
            placeholder="Pilih anggota yang tidak hadir",
            key=f"abs_tdk_{ver}",
        )

        status = {n: "Hadir" for n in nama_map}
        for n in tidak_hadir:
            status[n] = st.radio(
                f"Alasan {nama_map[n]}",
                STATUS_TIDAK_HADIR,
                horizontal=True,
                key=f"abs_alasan_{ver}_{n}",
            )

        hitung = {s: sum(1 for v in status.values() if v == s) for s in STATUS_OPSI}
        st.info(
            f"Total {len(status)} anggota — "
            + " · ".join(f"{s}: {hitung[s]}" for s in STATUS_OPSI)
        )

        sudah_ada = int(pert) in tersimpan
        if sudah_ada:
            st.warning(f"Pertemuan {int(pert)} sudah tersimpan. Gunakan tab Koreksi Absensi untuk mengubahnya.")

        if st.button("Simpan Absensi", type="primary", disabled=sudah_ada, key=f"abs_simpan_{ver}", **LEBAR):
            with st.spinner("Menyimpan..."):
                ok, pesan = simpan_absensi(id_klp, tgl, int(pert), materi.strip(), mhs, status)
            if ok:
                st.session_state["_flash"] = ("success", f"Absensi pertemuan {int(pert)} berhasil disimpan.")
                st.session_state["ver_absen"] = ver + 1
                st.rerun()
            else:
                st.error(pesan)

    # ------------------------------------------------------------ Koreksi Absensi
    with tab_koreksi:
        if not tersimpan:
            st.info("Belum ada absensi yang tersimpan untuk dikoreksi.")
        else:
            verk = st.session_state.setdefault("ver_koreksi", 0)
            pilih = st.selectbox(
                "Pertemuan yang dikoreksi",
                tersimpan,
                index=len(tersimpan) - 1,
                format_func=lambda p: f"Pertemuan {p}",
                key=f"kor_pert_{verk}",
            )
            baris = log[log["_p"] == pilih]
            status_kini = dict(zip(baris["nim_key"], baris["status"].astype(str).str.strip()))
            materi_kini = next((m for m in baris["materi"].astype(str).str.strip() if m and m != "nan"), "")

            materi_baru = st.text_input("Materi", value=materi_kini, key=f"kor_materi_{verk}_{pilih}")

            opsi = [n for n in nama_map if kunci_nim(n) in status_kini]
            dipilih = st.multiselect(
                "Anggota yang statusnya diubah",
                options=opsi,
                format_func=lambda n: f"{nama_map[n]} (saat ini: {status_kini.get(kunci_nim(n), '-')})",
                placeholder="Pilih anggota",
                key=f"kor_pilih_{verk}_{pilih}",
            )
            status_baru = None
            if dipilih:
                status_baru = st.radio(
                    "Status baru", STATUS_OPSI, horizontal=True, key=f"kor_status_{verk}_{pilih}"
                )

            ada_perubahan = bool(dipilih) or materi_baru.strip() != materi_kini
            if st.button(
                "Simpan Koreksi",
                type="primary",
                disabled=not ada_perubahan,
                key=f"kor_simpan_{verk}_{pilih}",
                **LEBAR,
            ):
                perubahan = {n: status_baru for n in dipilih}
                with st.spinner("Menyimpan..."):
                    ok, pesan = simpan_koreksi(id_klp, int(pilih), perubahan, materi_baru.strip())
                if ok:
                    st.session_state["_flash"] = ("success", f"Koreksi pertemuan {int(pilih)} berhasil disimpan.")
                    st.session_state["ver_koreksi"] = verk + 1
                    st.rerun()
                else:
                    st.error(pesan)

    # --------------------------------------------------------------------- Riwayat
    with tab_riwayat:
        if log.empty:
            st.info("Belum ada riwayat pertemuan.")
        else:
            def _materi_pertama(s):
                return next((m for m in s.astype(str).str.strip() if m and m != "nan"), "")

            riwayat = (
                log.groupby("_p")
                .agg(
                    Tanggal=("tanggal", "first"),
                    Hadir=("status", lambda s: int((s.astype(str).str.strip().str.lower() == "hadir").sum())),
                    Total=("status", "size"),
                    Materi=("materi", _materi_pertama),
                )
                .reset_index()
                .rename(columns={"_p": "Pertemuan"})
                .sort_values("Pertemuan", ascending=False)
            )
            st.dataframe(riwayat, **LEBAR, hide_index=True)
# <<< AKHIR SECTION 2


# ==============================================================================
# [SECTION 3 - ANGGOTA 3] MODUL ASA: UPLOAD, VALIDASI & HASIL KELOMPOK
# ==============================================================================
@st.cache_data(show_spinner="Menganalisis dan membagi kelompok...")
def jalankan_pipeline(df_siap, k_pilihan, min_n, max_n, target, gabung_gender):
    return asa.jalankan_pembagian(df_siap, k_pilihan, min_n, max_n, target, gabung_gender)


PENJELASAN_ASA = """
**Tujuannya:** setiap kelompok dipegang pembina yang levelnya sesuai dengan kapabilitas anggotanya.

1. **Segmentasi (K-Means).** Enam nilai ASA tiap mahasiswa distandarkan, lalu dikelompokkan oleh K-Means menjadi
   beberapa *tier*. Tier 1 adalah kelompok dengan rata-rata skor tertinggi.
2. **Validasi.** Sistem mengukur seberapa jelas pemisahan tier (silhouette) dan seberapa stabil hasilnya
   (diulang pada sampel acak). Angkanya ada di tab *Kualitas Klaster*.
3. **Pembagian kelompok.** Mahasiswa diurutkan per tier, lalu dipotong menjadi kelompok berukuran 10–13 orang dengan
   algoritma optimasi yang menjaga agar satu kelompok sebisa mungkin hanya berisi satu tier. Ikhwan dan akhwat
   dibagi terpisah.
4. **Penyeimbangan.** Kelompok yang berada di tier yang sama dibuat setara dengan metode *snake draft*, jadi tidak ada
   kelompok yang sengaja lebih kuat dari kelompok lain di tier itu.
5. **Level pembina.** Tier 1 disarankan untuk dosen/pembina utama, tier terakhir untuk pembina pendamping.
"""

# >>> MULAI SECTION 3 (Ganti isi blok ini dengan kode Section 3)
def blok_asa():
    st.subheader("Pembagian Kelompok BPI (Penilaian ASA)")
    st.info("Modul Pembagian Kelompok ASA (Section 3 & 4) sedang dalam pengembangan.")
# <<< AKHIR SECTION 3


# ==============================================================================
# [SECTION 4 - ANGGOTA 3] MODUL ASA: VISUALISASI KLASTER & UNDUH CSV
# ==============================================================================
# >>> MULAI SECTION 4 (Ganti isi blok ini dengan kode Section 4)
def _render_analisis_dan_unduh_asa(hasil, df_h, ringkas):
    st.info("Tab Kualitas Klaster & Unduh CSV (Section 4) belum diisi.")
# <<< AKHIR SECTION 4


# ==============================================================================
# [SECTION 5 - LEAD] DASHBOARD ANALITIK & TREN KOORDINATOR
def halaman_koordinator():
    header_user("Dashboard Koordinator", "Pantau kehadiran dan pembagian kelompok BPI")
    izin_sakit_sah = st.toggle("Izin dan Sakit dianggap kehadiran sah", value=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Kondisi Kelompok", "Grafik", "Detail Kelompok", "Pembagian Kelompok (ASA)"
    ])

    # Siapkan data master dan log dengan kolom yang dipakai dashboard.
    kolom_kelompok = ["id_kelompok", "nama_pembina", "hp"]
    master_klp = df_kelompok.copy()
    for kol in kolom_kelompok:
        if kol not in master_klp.columns:
            master_klp[kol] = ""
    master_klp["id_kelompok"] = master_klp["id_kelompok"].astype(str).str.strip()
    master_klp = urutkan_kelompok(master_klp)

    log = df_log.copy()
    if log.empty:
        log = pd.DataFrame(columns=["id_kelompok", "nim", "status", "pertemuan", "tanggal", "materi"])
    for kol, default in {
        "id_kelompok": "", "nim": "", "status": "", "pertemuan": "",
        "tanggal": "", "materi": ""
    }.items():
        if kol not in log.columns:
            log[kol] = default
    log["id_kelompok"] = log["id_kelompok"].astype(str).str.strip()
    log["nim"] = bersihkan_nim(log["nim"])
    log["status"] = log["status"].astype(str).str.strip().str.title()

    # Gabungkan nama pembina dan HP ke setiap catatan absensi.
    log = log.merge(
        master_klp[kolom_kelompok].drop_duplicates("id_kelompok"),
        on="id_kelompok", how="left"
    )
    log["nama_pembina"] = log["nama_pembina"].fillna("-")
    log["hp"] = log["hp"].fillna("-")

    # Jumlah anggota per kelompok menjadi penyebut persentase per pertemuan.
    anggota = df_mhs.copy()
    if anggota.empty:
        jumlah_anggota = pd.Series(dtype=int)
    else:
        anggota["id_kelompok"] = anggota["id_kelompok"].astype(str).str.strip()
        jumlah_anggota = anggota.groupby("id_kelompok")["nim"].nunique()

    # Kolom pertemuan dipakai sebagai urutan waktu. Jika formatnya bukan angka,
    # urutan kategori tetap dibuat konsisten.
    kolom_pert = next((c for c in ["pertemuan", "pertemuan_ke", "ke"] if c in log.columns), "pertemuan")
    log["_pert_label"] = log[kolom_pert].astype(str).str.strip()
    log.loc[log["_pert_label"].isin(["", "nan", "None"]), "_pert_label"] = "Tidak diketahui"
    log["_pert_num"] = pd.to_numeric(
        log["_pert_label"].str.extract(r"(\\d+)", expand=False), errors="coerce"
    )
    label_unik = log["_pert_label"].drop_duplicates().tolist()
    label_urut = sorted(
        label_unik,
        key=lambda x: (
            0, float(log.loc[log["_pert_label"] == x, "_pert_num"].dropna().iloc[0])
        ) if log.loc[log["_pert_label"] == x, "_pert_num"].notna().any() else (1, str(x))
    )
    peta_urut = {label: i + 1 for i, label in enumerate(label_urut)}
    log["_x_pert"] = log["_pert_label"].map(peta_urut)

    status_sah = ["Hadir", "Izin", "Sakit"] if izin_sakit_sah else ["Hadir"]
    log["_sah"] = log["status"].isin(status_sah).astype(int)

    if not log.empty:
        agg_klp = (
            log.groupby(["id_kelompok", "_pert_label", "_x_pert"], dropna=False)
            .agg(jumlah_sah=("_sah", "sum"), jumlah_catatan=("nim", "nunique"))
            .reset_index()
        )
        agg_klp["jumlah_anggota"] = agg_klp["id_kelompok"].map(jumlah_anggota).fillna(
            agg_klp["jumlah_catatan"]
        )
        agg_klp["persen_kehadiran"] = np.where(
            agg_klp["jumlah_anggota"] > 0,
            agg_klp["jumlah_sah"] / agg_klp["jumlah_anggota"] * 100,
            0
        )
    else:
        agg_klp = pd.DataFrame(columns=[
            "id_kelompok", "_pert_label", "_x_pert", "jumlah_sah",
            "jumlah_catatan", "jumlah_anggota", "persen_kehadiran"
        ])

    # Ringkasan tren dan klasifikasi kondisi masing-masing kelompok.
    ringkas_tren = []
    for row in master_klp.itertuples(index=False):
        id_klp = str(getattr(row, "id_kelompok"))
        data_klp = agg_klp[agg_klp["id_kelompok"] == id_klp].sort_values("_x_pert")
        rata = float(data_klp["persen_kehadiran"].mean()) if not data_klp.empty else 0.0
        slope = None
        if len(data_klp) >= 3:
            model = LinearRegression()
            model.fit(data_klp[["_x_pert"]], data_klp["persen_kehadiran"])
            slope = float(model.coef_[0])

        if rata < 65 or (slope is not None and slope <= -5.0):
            kondisi = "🔴 Perlu evaluasi"
        elif rata < 80 or (slope is not None and slope <= -2.0):
            kondisi = "🟡 Perlu dipantau"
        else:
            kondisi = "🟢 Baik"

        ringkas_tren.append({
            "id_kelompok": id_klp,
            "nama_pembina": getattr(row, "nama_pembina", "-"),
            "hp": getattr(row, "hp", "-"),
            "Jumlah Anggota": int(jumlah_anggota.get(id_klp, 0)),
            "Rata-rata Kehadiran (%)": round(rata, 1),
            "Slope (%/pertemuan)": round(slope, 2) if slope is not None else None,
            "Status": kondisi
        })
    evaluasi = pd.DataFrame(ringkas_tren)
    if not evaluasi.empty:
        urutan_id = master_klp["id_kelompok"].tolist()
        evaluasi["_urut"] = evaluasi["id_kelompok"].map(
            {v: i for i, v in enumerate(urutan_id)}
        )
        evaluasi = evaluasi.sort_values("_urut").drop(columns="_urut").reset_index(drop=True)

    with tab1:
        total_klp = len(master_klp)
        rata_semua = round(float(agg_klp["persen_kehadiran"].mean()), 1) if not agg_klp.empty else 0.0
        n_evaluasi = int(evaluasi["Status"].str.contains("Perlu evaluasi").sum()) if not evaluasi.empty else 0
        n_pantau = int(evaluasi["Status"].str.contains("Perlu dipantau").sum()) if not evaluasi.empty else 0
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Kelompok", total_klp)
        m2.metric("Rata-rata Kehadiran", f"{rata_semua:.1f}%")
        m3.metric("Perlu Evaluasi", n_evaluasi)
        m4.metric("Perlu Dipantau", n_pantau)
        st.subheader("Evaluasi Keaktifan Kelompok")
        if evaluasi.empty:
            st.info("Belum ada data kelompok untuk ditampilkan.")
        else:
            st.dataframe(
                evaluasi.rename(columns={"id_kelompok": "Kelompok"}),
                hide_index=True, **LEBAR
            )
        st.caption(
            "Slope dihitung dengan regresi linear jika tersedia minimal 3 pertemuan. "
            "Nilai negatif menunjukkan tren kehadiran menurun."
        )

    with tab2:
        st.subheader("Tren Kehadiran per Kelompok")
        if agg_klp.empty:
            st.info("Belum ada catatan absensi untuk dibuat grafik.")
        else:
            grafik = agg_klp.merge(
                master_klp[["id_kelompok", "nama_pembina"]].drop_duplicates("id_kelompok"),
                on="id_kelompok", how="left"
            )
            grafik["Kelompok"] = grafik["id_kelompok"] + " - " + grafik["nama_pembina"].fillna("-")
            fig = px.line(
                grafik, x="_x_pert", y="persen_kehadiran", color="Kelompok",
                markers=True, hover_data=["_pert_label", "jumlah_sah", "jumlah_anggota"],
                labels={
                    "_x_pert": "Urutan Pertemuan",
                    "persen_kehadiran": "Kehadiran (%)",
                    "Kelompok": "Kelompok"
                },
                template="plotly_white"
            )
            fig.update_yaxes(range=[0, 100], ticksuffix="%")
            fig.update_layout(legend_title_text="Kelompok", hovermode="x unified")
            st.plotly_chart(fig, **LEBAR)

    with tab3:
        st.subheader("Detail Kehadiran Individu dan Materi")
        daftar_id = master_klp["id_kelompok"].tolist()
        if not daftar_id:
            st.info("Belum ada kelompok yang terdaftar.")
        else:
            label_kelompok = {
                f"{r.nama_pembina} — Kelompok {r.id_kelompok}": r.id_kelompok
                for r in master_klp.itertuples(index=False)
            }
            pilihan = st.selectbox("Pilih Kelompok", list(label_kelompok.keys()), key="koor_pilih_kelompok")
            id_pilih = label_kelompok[pilihan]
            anggota_klp = anggota[anggota["id_kelompok"] == id_pilih].copy() if not anggota.empty else pd.DataFrame()
            log_klp = log[log["id_kelompok"] == id_pilih].copy()

            if not anggota_klp.empty:
                anggota_klp["nim"] = bersihkan_nim(anggota_klp["nim"])
                rekap = anggota_klp[["nim"] + (["nama_mahasiswa"] if "nama_mahasiswa" in anggota_klp.columns else [])].copy()
                rekap = rekap.rename(columns={"nim": "NIM", "nama_mahasiswa": "Nama"})
                hitung = log_klp.pivot_table(
                    index="nim", columns="status", values="_pert_label",
                    aggfunc="count", fill_value=0
                )
                for status in STATUS_OPSI:
                    if status not in hitung.columns:
                        hitung[status] = 0
                hitung = hitung[STATUS_OPSI].rename(columns={
                    "Hadir": "Hadir", "Izin": "Izin", "Sakit": "Sakit", "Alpa": "Alpa"
                })
                hitung.index = hitung.index.astype(str)
                rekap = rekap.merge(
                    hitung.reset_index().rename(columns={"nim": "NIM"}),
                    on="NIM", how="left"
                )
                for status in STATUS_OPSI:
                    rekap[status] = rekap[status].fillna(0).astype(int)
                pembilang = rekap["Hadir"]
                if izin_sakit_sah:
                    pembilang = pembilang + rekap["Izin"] + rekap["Sakit"]
                total_pert = max(1, len(label_urut))
                rekap["Persen"] = (pembilang / total_pert * 100).round(1)
                st.markdown("**Rekap Kehadiran Individu**")
                st.dataframe(rekap, hide_index=True, **LEBAR)
            else:
                st.info("Data mahasiswa untuk kelompok ini belum tersedia.")

            st.markdown("**Riwayat Materi per Pertemuan**")
            if log_klp.empty:
                st.info("Belum ada riwayat materi untuk kelompok ini.")
            else:
                kolom_riwayat = [
                    c for c in ["_pert_label", "tanggal", "materi"]
                    if c in log_klp.columns
                ]
                riwayat = (
                    log_klp[kolom_riwayat].drop_duplicates()
                    .sort_values("_pert_label", key=lambda x: x.map(peta_urut).fillna(999))
                    .rename(columns={"_pert_label": "Pertemuan", "tanggal": "Tanggal", "materi": "Materi"})
                )
                st.dataframe(riwayat, hide_index=True, **LEBAR)

    with tab4:
        blok_asa()
# <<< AKHIR SECTION 5


# ==============================================================================
# ROUTER UTAMA (DIKUNCI - JANGAN DIUBAH)
# ==============================================================================
auth = st.session_state.auth
if auth is None:
    halaman_login()
elif auth["role"] == "pembina":
    halaman_pembina()
elif auth["role"] == "koordinator":
    halaman_koordinator()
jalankan_perintah_cookie()
