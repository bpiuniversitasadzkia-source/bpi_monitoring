"""
Mesin pembagian kelompok BPI berbasis nilai ASA.

Alur (pipeline):
  1. Pembersihan data      : header fleksibel, NIM sebagai teks, nilai kosong diisi median, duplikat dibuang.
  2. Segmentasi K-Means    : 6 aspek ASA di-standarisasi (Z-score), lalu dikelompokkan menjadi k tier.
                             Tier diurutkan dari rata-rata skor tertinggi (Tier 1) ke terendah.
  3. Validasi klaster      : elbow (inertia), silhouette, dan stabilitas (ARI antar-subsampel).
  4. Optimasi pembagian    : dynamic programming memotong urutan mahasiswa menjadi kelompok berukuran
                             10-13 orang dengan "kemurnian tier" setinggi mungkin, sehingga satu kelompok
                             sedapat mungkin hanya berisi satu tier (cocok dengan level pembina).
  5. Penyeimbangan         : di dalam satu tier, anggota dibagi dengan metode snake draft supaya
                             kelompok-kelompok dalam tier yang sama punya kualitas yang setara.
"""
import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FITUR_ASA = ["Sikap", "Keaktifan", "Roadmap", "Posttest", "Amalan", "Hadir"]
MIN_ANGGOTA = 10
MAX_ANGGOTA = 13
SEED = 42


class DataASAError(ValueError):
    """Error yang pesannya aman ditampilkan langsung ke koordinator."""


# ------------------------------------------------------------------------------
# 1. PEMBERSIHAN DATA
# ------------------------------------------------------------------------------
def _buat_alias():
    alias = {
        "nama": "Nama",
        "nama mahasiswa": "Nama",
        "nama_mahasiswa": "Nama",
        "nim": "NIM",
        "kelompok": "Kelompok",
        "kelompok lama": "Kelompok",
        "gender": "Gender",
        "jenis kelamin": "Gender",
        "jk": "Gender",
        "prodi": "Prodi",
        "program studi": "Prodi",
        "program_studi": "Prodi",
        "total": "Total",
    }
    for f in FITUR_ASA:
        alias[f.lower()] = f
    return alias


ALIAS_KOLOM = _buat_alias()


def deteksi_gender(teks):
    """Kembalikan 'Ikhwan', 'Akhwat', atau None bila tidak dikenali."""
    t = str(teks).strip().lower()
    if t in ("", "nan", "none"):
        return None
    if t in ("p", "pr", "f", "w") or any(k in t for k in ("akhwat", "perempuan", "wanita", "putri", "puteri")):
        return "Akhwat"
    if t in ("l", "lk", "m") or any(k in t for k in ("ikhwan", "laki", "pria", "putra")):
        return "Ikhwan"
    return None


def siapkan_data(df_raw):
    """Bersihkan data unggahan. Mengembalikan (df_bersih, daftar_catatan)."""
    df = df_raw.copy()
    df.columns = [ALIAS_KOLOM.get(re.sub(r"\s+", " ", str(c).strip().lower()), str(c).strip()) for c in df.columns]

    wajib = ["Nama", "NIM"] + FITUR_ASA
    kurang = [k for k in wajib if k not in df.columns]
    if kurang:
        raise DataASAError(
            "Kolom berikut belum ada di file: " + ", ".join(kurang) + ". "
            "Unduh template untuk melihat format yang benar."
        )
    if "Gender" not in df.columns and "Kelompok" not in df.columns:
        raise DataASAError(
            "File harus punya kolom Gender (Ikhwan/Akhwat atau L/P), "
            "atau kolom Kelompok yang menyebut ikhwan/akhwat."
        )

    catatan = []

    df["NIM"] = df["NIM"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    df["Nama"] = df["Nama"].astype(str).str.strip()
    df = df[~df["NIM"].str.lower().isin(["", "nan", "none"])].copy()

    dup = df.duplicated("NIM", keep="first")
    if dup.any():
        catatan.append(f"{int(dup.sum())} baris dengan NIM ganda dibuang (yang pertama dipertahankan).")
        df = df[~dup].copy()

    for f in FITUR_ASA:
        df[f] = pd.to_numeric(df[f].astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce")
        if df[f].isna().all():
            raise DataASAError(f"Kolom {f} tidak berisi angka yang valid.")

    kosong = df[FITUR_ASA].isna().any(axis=1)
    if kosong.any():
        df[FITUR_ASA] = df[FITUR_ASA].fillna(df[FITUR_ASA].median())
        catatan.append(
            f"{int(kosong.sum())} mahasiswa punya nilai ASA kosong. Nilai kosong diisi dengan median angkatan; "
            "mereka ditandai di kolom Data_Dilengkapi."
        )
    df["Data_Dilengkapi"] = kosong.values

    if (df[FITUR_ASA].min().min() < 0) or (df[FITUR_ASA].max().max() > 100):
        catatan.append("Ada nilai di luar rentang 0-100. Periksa kembali file Anda.")

    gender = pd.Series([None] * len(df), index=df.index, dtype=object)
    if "Gender" in df.columns:
        gender = df["Gender"].map(deteksi_gender)
    if "Kelompok" in df.columns:
        gender = gender.where(gender.notna(), df["Kelompok"].map(deteksi_gender))
    df["Gender"] = gender.fillna("Tidak diketahui")

    if len(df) < 6:
        raise DataASAError("Data terlalu sedikit. Minimal 6 mahasiswa untuk dianalisis.")
    return df.reset_index(drop=True), catatan


def template_csv():
    kolom = ["Nama", "NIM", "Gender", "Prodi"] + FITUR_ASA
    contoh = [
        ["Contoh Mahasiswa 1", "2210001", "Ikhwan", "Informatika", 88, 90, 85, 92, 87, 95],
        ["Contoh Mahasiswa 2", "2210002", "Akhwat", "Informatika", 80, 78, 82, 75, 85, 90],
    ]
    return pd.DataFrame(contoh, columns=kolom).to_csv(index=False)


# ------------------------------------------------------------------------------
# 2-3. K-MEANS & VALIDASI
# ------------------------------------------------------------------------------
def evaluasi_k(X_scaled, k_min=2, k_max=5):
    """Elbow (inertia) dan silhouette untuk beberapa nilai k."""
    baris = []
    for k in range(k_min, min(k_max, len(X_scaled) - 1) + 1):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(X_scaled)
        baris.append(
            {
                "k": k,
                "Inertia": float(km.inertia_),
                "Silhouette": float(silhouette_score(X_scaled, km.labels_)),
            }
        )
    return pd.DataFrame(baris)


def stabilitas_klaster(X_scaled, k, n_ulang=10):
    """Rata-rata ARI antara klaster penuh dan klaster dari subsampel 80% (1.0 = sangat stabil)."""
    n = len(X_scaled)
    if n < 15:
        return None
    acuan = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(X_scaled)
    rng = np.random.RandomState(SEED)
    skor = []
    for _ in range(n_ulang):
        idx = rng.choice(n, size=max(k + 1, int(0.8 * n)), replace=False)
        lab = KMeans(n_clusters=k, random_state=int(rng.randint(1_000_000)), n_init=5).fit_predict(X_scaled[idx])
        skor.append(adjusted_rand_score(acuan[idx], lab))
    return float(np.mean(skor))


def nama_tier(rank, k):
    if rank == 0:
        return "Tier 1 (Lanjut)"
    if rank == k - 1:
        return f"Tier {k} (Dasar)"
    return f"Tier {rank + 1} (Menengah)"


def level_pembina(rank, k):
    if rank == 0:
        return "Dosen / Pembina Utama"
    if rank == k - 1:
        return "Pembina Mahasiswa Pendamping"
    return "Pembina Mahasiswa Senior"


# ------------------------------------------------------------------------------
# PROFIL INDIVIDU
# ------------------------------------------------------------------------------
def profil_individu(df):
    skor = df[FITUR_ASA].astype(float)
    mean = skor.mean()
    std = skor.std(ddof=0).replace(0, 1)
    z = (skor - mean) / std
    q70 = skor.quantile(0.7)

    unggul, kurang, peran = [], [], []
    for i in skor.index:
        row = skor.loc[i]
        t1, t2 = row.sort_values(ascending=False).index[:2]
        unggul.append(f"{t1} ({row[t1]:.0f}) & {t2} ({row[t2]:.0f})")

        a_min = z.loc[i].idxmin()
        if row[a_min] < 75 or z.loc[i, a_min] <= -0.5:
            kurang.append(f"Penguatan {a_min} ({row[a_min]:.0f})")
        else:
            kurang.append("Relatif merata")

        # Ambang peran relatif terhadap angkatan (persentil 70), bukan angka mati
        if all(row[a] >= q70[a] for a in ["Sikap", "Keaktifan", "Hadir"]):
            peran.append("Kandidat Ketua / Penggerak Kelompok")
        elif all(row[a] >= q70[a] for a in ["Posttest", "Roadmap"]):
            peran.append("Tutor Sebaya / Penguat Materi")
        elif all(row[a] >= q70[a] for a in ["Amalan", "Sikap"]):
            peran.append("Teladan Kedisiplinan & Amalan")
        else:
            peran.append("Anggota Reguler (Pendampingan Bertahap)")

    out = df.copy()
    out["Aspek_Unggul"] = unggul
    out["Fokus_Penguatan"] = kurang
    out["Rekomendasi_Peran"] = peran
    return out


# ------------------------------------------------------------------------------
# 4. OPTIMASI UKURAN KELOMPOK (DYNAMIC PROGRAMMING)
# ------------------------------------------------------------------------------
def partisi_ukuran(tiers, min_n=MIN_ANGGOTA, max_n=MAX_ANGGOTA, target=12):
    """
    Potong urutan mahasiswa (sudah terurut per tier) menjadi kelompok-kelompok berurutan.
    Biaya = jumlah anggota 'asing' (beda tier dari mayoritas kelompok)
          + 1000 per orang di luar rentang [min_n, max_n]  (praktis jadi batas keras)
          + 0.01 * selisih ke ukuran target.
    """
    tiers = np.asarray(tiers, dtype=int)
    n = len(tiers)
    if n == 0:
        return []
    k = int(tiers.max()) + 1
    pref = np.zeros((k, n + 1), dtype=int)
    for t in range(k):
        pref[t, 1:] = np.cumsum(tiers == t)

    lo, hi = max(1, min_n - 6), max_n + 6
    INF = float("inf")
    dp = [INF] * (n + 1)
    bk = [0] * (n + 1)
    dp[0] = 0.0
    for i in range(1, n + 1):
        kandidat = set(range(lo, min(hi, i) + 1))
        if i < lo:
            kandidat = {i}
        for u in kandidat:
            j = i - u
            if dp[j] == INF:
                continue
            seg = pref[:, i] - pref[:, j]
            asing = u - int(seg.max())
            luar = max(0, min_n - u, u - max_n)
            c = dp[j] + asing + 1000 * luar + 0.01 * abs(u - target)
            if c < dp[i]:
                dp[i], bk[i] = c, u

    ukuran, i = [], n
    while i > 0:
        ukuran.append(bk[i])
        i -= bk[i]
    return ukuran[::-1]


def snake_deal(anggota_terurut, kapasitas):
    """Bagikan anggota (skor tinggi -> rendah) bolak-balik ke kelompok dengan kapasitas masing-masing."""
    G = len(kapasitas)
    out = [[] for _ in range(G)]
    it = iter(anggota_terurut)
    sisa = len(anggota_terurut)
    r = 0
    while sisa > 0:
        urut = range(G) if r % 2 == 0 else range(G - 1, -1, -1)
        maju = False
        for g in urut:
            if sisa == 0:
                break
            if len(out[g]) < kapasitas[g]:
                out[g].append(next(it))
                sisa -= 1
                maju = True
        if not maju:
            break
        r += 1
    return out


def _bagi_satu_gender(grp, k, min_n, max_n, target):
    """Kembalikan list kelompok: tiap item = (daftar index df, tier dominan)."""
    grp = grp.sort_values(["Tier_No", "Skor_Rata"], ascending=[True, False], kind="stable")
    idxs = grp.index.to_numpy()
    tiers = grp["Tier_No"].to_numpy()
    skor = grp["Skor_Rata"].to_numpy()

    ukuran = partisi_ukuran(tiers, min_n, max_n, target)
    potongan, pos = [], 0
    for u in ukuran:
        potongan.append(list(range(pos, pos + u)))
        pos += u
    dominan = [int(np.bincount(tiers[p], minlength=k).argmax()) for p in potongan]

    hasil = [None] * len(potongan)
    g = 0
    while g < len(potongan):
        h = g
        while h + 1 < len(potongan) and dominan[h + 1] == dominan[g]:
            h += 1
        blok = list(range(g, h + 1))
        # Anggota 'asing' di batas antar-tier tetap di kelompoknya agar kemurnian tier tidak rusak
        tetap = {b: [p for p in potongan[b] if tiers[p] != dominan[g]] for b in blok}
        inti = [p for b in blok for p in potongan[b] if tiers[p] == dominan[g]]
        inti.sort(key=lambda p: -skor[p])
        kapasitas = [len(potongan[b]) - len(tetap[b]) for b in blok]
        dibagi = snake_deal(inti, kapasitas)
        for bi, b in enumerate(blok):
            hasil[b] = tetap[b] + dibagi[bi]
        g = h + 1

    return [([idxs[p] for p in anggota], dominan[b]) for b, anggota in enumerate(hasil)]


# ------------------------------------------------------------------------------
# PIPELINE UTAMA
# ------------------------------------------------------------------------------
def jalankan_pembagian(df, k_pilihan="3", min_n=MIN_ANGGOTA, max_n=MAX_ANGGOTA, target=12, gabung_gender=False):
    df = df.copy().reset_index(drop=True)
    n = len(df)
    if n < 6:
        raise DataASAError("Data terlalu sedikit. Minimal 6 mahasiswa untuk dianalisis.")
    if gabung_gender:
        df["Gender"] = "Umum"

    # --- Segmentasi (seluruh angkatan sekaligus supaya tier sebanding antar-gender) ---
    X_scaled = StandardScaler().fit_transform(df[FITUR_ASA].astype(float).values)
    evaluasi = evaluasi_k(X_scaled)
    k_rekomendasi = int(evaluasi.loc[evaluasi["Silhouette"].idxmax(), "k"])
    k = k_rekomendasi if str(k_pilihan) == "auto" else int(k_pilihan)
    k = max(2, min(k, n - 1))

    km = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(X_scaled)
    df["Skor_Rata"] = df[FITUR_ASA].mean(axis=1)
    urutan = (
        df.assign(_c=km.labels_).groupby("_c")["Skor_Rata"].mean().sort_values(ascending=False).index.tolist()
    )
    rank = {c: r for r, c in enumerate(urutan)}
    df["Tier_No"] = [rank[c] for c in km.labels_]
    df["Tier_AI"] = df["Tier_No"].map(lambda r: nama_tier(r, k))

    sil = float(silhouette_score(X_scaled, km.labels_))
    stab = stabilitas_klaster(X_scaled, k)

    pca = PCA(n_components=2, random_state=SEED).fit(X_scaled)
    koordinat = pca.transform(X_scaled)
    df["PC1"], df["PC2"] = koordinat[:, 0], koordinat[:, 1]

    df = profil_individu(df)

    # --- Pembagian kelompok per gender ---
    df["Kelompok_BPI_Baru"] = ""
    df["Tier_Dominan_Kelompok"] = ""
    df["Level_Pembina_Disarankan"] = ""
    kode = {"Ikhwan": "IKH", "Akhwat": "AKH", "Umum": "UMM"}
    peringatan = []

    for gender in sorted(df["Gender"].unique()):
        grp = df[df["Gender"] == gender]
        daftar = _bagi_satu_gender(grp, k, min_n, max_n, target)
        for no, (anggota, dom) in enumerate(daftar, start=1):
            nama = f"BPI-{kode.get(gender, 'UMM')}-{no:02d}"
            df.loc[anggota, "Kelompok_BPI_Baru"] = nama
            df.loc[anggota, "Tier_Dominan_Kelompok"] = nama_tier(dom, k)
            df.loc[anggota, "Level_Pembina_Disarankan"] = level_pembina(dom, k)
            if not (min_n <= len(anggota) <= max_n):
                peringatan.append(
                    f"{nama} berisi {len(anggota)} orang (di luar {min_n}-{max_n}) karena jumlah mahasiswa "
                    f"{gender.lower()} ({len(grp)} orang) tidak bisa dibagi tepat ke rentang tersebut."
                )

    ringkas = ringkas_kelompok(df)
    campuran = int((ringkas["Kemurnian_Tier_%"] < 100).sum())
    if campuran:
        peringatan.append(
            f"{campuran} kelompok memuat anggota dari tier berbeda. Ini terjadi di batas antar-tier "
            f"agar ukuran kelompok tetap {min_n}-{max_n} orang."
        )
    if sil < 0.25:
        peringatan.append(
            f"Silhouette {sil:.2f} tergolong rendah: data ASA tidak punya kelompok alami yang tegas, "
            "jadi tier lebih tepat dibaca sebagai segmentasi (tingkat kapabilitas), bukan kelompok yang benar-benar terpisah."
        )

    centroid = df.groupby("Tier_AI")[FITUR_ASA].mean().round(1)
    centroid = centroid.loc[sorted(centroid.index, key=lambda s: int(re.search(r"\d+", s).group()))]

    return {
        "hasil": df,
        "ringkas": ringkas,
        "evaluasi_k": evaluasi,
        "k": k,
        "k_rekomendasi": k_rekomendasi,
        "silhouette": sil,
        "stabilitas": stab,
        "centroid": centroid,
        "pca_var": [float(v) for v in pca.explained_variance_ratio_],
        "peringatan": peringatan,
    }


def ringkas_kelompok(df):
    baris = []
    for nama, g in df.groupby("Kelompok_BPI_Baru"):
        tier_dom = g["Tier_Dominan_Kelompok"].iloc[0]
        baris.append(
            {
                "Kelompok": nama,
                "Gender": g["Gender"].iloc[0],
                "Tier_Dominan": tier_dom,
                "Level_Pembina": g["Level_Pembina_Disarankan"].iloc[0],
                "Jumlah": len(g),
                "Rata_Skor": round(g["Skor_Rata"].mean(), 1),
                "Std_Skor": round(g["Skor_Rata"].std(ddof=0), 1),
                "Kemurnian_Tier_%": round((g["Tier_AI"] == tier_dom).mean() * 100, 0),
                "Penggerak": int(g["Rekomendasi_Peran"].str.startswith("Kandidat Ketua").sum()),
                "Tutor": int(g["Rekomendasi_Peran"].str.startswith("Tutor Sebaya").sum()),
            }
        )
    out = pd.DataFrame(baris)
    out["_t"] = out["Tier_Dominan"].str.extract(r"(\d+)").astype(int)
    return out.sort_values(["_t", "Gender", "Kelompok"]).drop(columns="_t").reset_index(drop=True)


# ------------------------------------------------------------------------------
# FORMAT EKSPOR
# ------------------------------------------------------------------------------
def format_master_mahasiswa(df, prodi_lookup=None):
    """Format siap tempel ke tab master_mahasiswa."""
    prodi = df["Prodi"].fillna("") if "Prodi" in df.columns else pd.Series("", index=df.index)
    if prodi_lookup:
        isi = df["NIM"].astype(str).str.lstrip("0").map(prodi_lookup).fillna("")
        prodi = prodi.where(prodi.astype(str).str.strip() != "", isi)
    out = pd.DataFrame(
        {
            "nim": df["NIM"],
            "nama_mahasiswa": df["Nama"],
            "id_kelompok": df["Kelompok_BPI_Baru"],
            "program_studi": prodi,
        }
    )
    return out.sort_values(["id_kelompok", "nama_mahasiswa"]).reset_index(drop=True)


def format_master_kelompok(ringkas):
    """Kerangka master_kelompok: pembina, PIN, dan HP diisi manual oleh koordinator."""
    return pd.DataFrame(
        {
            "id_kelompok": ringkas["Kelompok"],
            "nama_pembina": "",
            "pin": "",
            "hp": "",
            "level_pembina_disarankan": ringkas["Level_Pembina"],
            "gender": ringkas["Gender"],
        }
    )