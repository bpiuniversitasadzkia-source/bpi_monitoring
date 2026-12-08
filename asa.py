"""
Mesin pembagian kelompok BPI berbasis profil penilaian ASA.

Alur (pipeline):
1. Pembersihan data      : header fleksibel, NIM sebagai teks, nilai kosong diisi median, duplikat dibuang.
2. Segmentasi K-Means    : 6 aspek ASA di-standarisasi (Z-score), lalu dikelompokkan menjadi k klaster
                             (Klaster-1 s.d. Klaster-k).
3. Validasi klaster      : elbow (inertia), silhouette, dan stabilitas (ARI antar-subsampel).
4. Optimasi pembagian    : dynamic programming memotong urutan mahasiswa menjadi kelompok berukuran
                             10-13 orang dengan "kemurnian klaster" setinggi mungkin.
5. Penyeimbangan         : di dalam satu klaster, anggota dibagi dengan metode snake draft supaya
                             kelompok-kelompok dalam klaster yang sama punya komposisi yang setara.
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
    t = str(teks).strip().lower()
    if t in ("", "nan", "none"):
        return None
    if t in ("p", "pr", "f", "w") or any(k in t for k in ("akhwat", "perempuan", "wanita", "putri", "puteri")):
        return "Akhwat"
    if t in ("l", "lk", "m") or any(k in t for k in ("ikhwan", "laki", "pria", "putra")):
        return "Ikhwan"
    return None


def siapkan_data(df_raw):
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


def evaluasi_k(X_scaled, k_min=2, k_max=5):
    baris = []
    for k in range(k_min, min(k_max, len(X_scaled) - 1) + 1):
        km = KMeans(n_clusters=k, random_state=SEED, n_init=5).fit(X_scaled)
        baris.append(
            {
                "k": k,
                "Inertia": float(km.inertia_),
                "Silhouette": float(silhouette_score(X_scaled, km.labels_)),
            }
        )
    return pd.DataFrame(baris)


def stabilitas_klaster(X_scaled, k, labels_acuan=None, n_ulang=5):
    n = len(X_scaled)
    if n < 15:
        return None
    acuan = (
        labels_acuan
        if labels_acuan is not None
        else KMeans(n_clusters=k, random_state=SEED, n_init=5).fit_predict(X_scaled)
    )
    rng = np.random.RandomState(SEED)
    skor = []
    ukuran_sub = max(k + 1, int(0.8 * n))
    for _ in range(n_ulang):
        idx = rng.choice(n, size=ukuran_sub, replace=False)
        lab = KMeans(n_clusters=k, random_state=int(rng.randint(1_000_000)), n_init=3).fit_predict(X_scaled[idx])
        skor.append(adjusted_rand_score(acuan[idx], lab))
    return float(np.mean(skor))


def profil_individu(df):
    skor = df[FITUR_ASA].astype(float)
    q70 = skor.quantile(0.7)

    peran = []
    for i in skor.index:
        row = skor.loc[i]
        if all(row[a] >= q70[a] for a in ["Sikap", "Keaktifan", "Hadir"]):
            peran.append("Kandidat Ketua / Penggerak Kelompok")
        elif all(row[a] >= q70[a] for a in ["Posttest", "Roadmap"]):
            peran.append("Tutor Sebaya / Penguat Materi")
        elif all(row[a] >= q70[a] for a in ["Amalan", "Sikap"]):
            peran.append("Teladan Kedisiplinan & Amalan")
        else:
            peran.append("Anggota Reguler")

    out = df.copy()
    out["Rekomendasi_Peran"] = peran
    return out


def partisi_ukuran(klasters, min_n=MIN_ANGGOTA, max_n=MAX_ANGGOTA, target=12):
    klasters = np.asarray(klasters, dtype=int)
    n = len(klasters)
    if n == 0:
        return []
    k = int(klasters.max()) + 1
    pref = np.zeros((k, n + 1), dtype=int)
    for t in range(k):
        pref[t, 1:] = np.cumsum(klasters == t)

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
    grp = grp.sort_values(["Klaster_No", "Skor_Rata"], ascending=[True, False], kind="stable")
    idxs = grp.index.to_numpy()
    klasters = grp["Klaster_No"].to_numpy()
    skor = grp["Skor_Rata"].to_numpy()

    ukuran = partisi_ukuran(klasters, min_n, max_n, target)
    potongan, pos = [], 0
    for u in ukuran:
        potongan.append(list(range(pos, pos + u)))
        pos += u
    dominan = [int(np.bincount(klasters[p], minlength=k).argmax()) for p in potongan]

    hasil = [None] * len(potongan)
    g = 0
    while g < len(potongan):
        h = g
        while h + 1 < len(potongan) and dominan[h + 1] == dominan[g]:
            h += 1
        blok = list(range(g, h + 1))
        tetap = {b: [p for p in potongan[b] if klasters[p] != dominan[g]] for b in blok}
        inti = [p for b in blok for p in potongan[b] if klasters[p] == dominan[g]]
        inti.sort(key=lambda p: -skor[p])
        kapasitas = [len(potongan[b]) - len(tetap[b]) for b in blok]
        dibagi = snake_deal(inti, kapasitas)
        for bi, b in enumerate(blok):
            hasil[b] = tetap[b] + dibagi[bi]
        g = h + 1

    return [([idxs[p] for p in anggota], dominan[b]) for b, anggota in enumerate(hasil)]


def jalankan_pembagian(df, k_pilihan="auto", min_n=MIN_ANGGOTA, max_n=MAX_ANGGOTA, target=12, gabung_gender=False):
    df = df.copy().reset_index(drop=True)
    n = len(df)
    if n < 6:
        raise DataASAError("Data terlalu sedikit. Minimal 6 mahasiswa untuk dianalisis.")
    if gabung_gender:
        df["Gender"] = "Umum"

    X_scaled = StandardScaler().fit_transform(df[FITUR_ASA].astype(float).values)
    evaluasi = evaluasi_k(X_scaled)
    k_rekomendasi = int(evaluasi.loc[evaluasi["Silhouette"].idxmax(), "k"])
    k = k_rekomendasi if str(k_pilihan) == "auto" else int(k_pilihan)
    k = max(2, min(k, n - 1))

    km = KMeans(n_clusters=k, random_state=SEED, n_init=8).fit(X_scaled)
    df["Skor_Rata"] = df[FITUR_ASA].mean(axis=1)

    # Urutkan nomor klaster berdasarkan rata-rata skor agar penomoran Klaster-1..Klaster-k konsisten
    urutan = (
        df.assign(_c=km.labels_).groupby("_c")["Skor_Rata"].mean().sort_values(ascending=False).index.tolist()
    )
    rank = {c: r for r, c in enumerate(urutan)}
    df["Klaster_No"] = [rank[c] for c in km.labels_]

    nama_map = {i: f"Klaster-{i + 1}" for i in range(k)}
    df["Klaster"] = df["Klaster_No"].map(nama_map)

    centroid = df.groupby("Klaster_No")[FITUR_ASA].mean().round(1).sort_index()
    centroid.index = [nama_map[i] for i in centroid.index]
    centroid.index.name = "Klaster"

    sil = float(silhouette_score(X_scaled, km.labels_))
    stab = stabilitas_klaster(X_scaled, k, labels_acuan=km.labels_)

    pca = PCA(n_components=2, random_state=SEED).fit(X_scaled)
    koordinat = pca.transform(X_scaled)
    df["PC1"], df["PC2"] = koordinat[:, 0], koordinat[:, 1]

    df = profil_individu(df)

    df["Kelompok_BPI_Baru"] = ""
    df["Klaster_Dominan_Kelompok"] = ""
    kode = {"Ikhwan": "IKH", "Akhwat": "AKH", "Umum": "UMM"}
    peringatan = []

    for gender in sorted(df["Gender"].unique()):
        grp = df[df["Gender"] == gender]
        daftar = _bagi_satu_gender(grp, k, min_n, max_n, target)
        for no, (anggota, dom) in enumerate(daftar, start=1):
            nama = f"BPI-{kode.get(gender, 'UMM')}-{no:02d}"
            df.loc[anggota, "Kelompok_BPI_Baru"] = nama
            df.loc[anggota, "Klaster_Dominan_Kelompok"] = nama_map[dom]
            if not (min_n <= len(anggota) <= max_n):
                peringatan.append(
                    f"{nama} berisi {len(anggota)} orang (di luar {min_n}-{max_n}) karena jumlah mahasiswa "
                    f"{gender.lower()} ({len(grp)} orang) tidak bisa dibagi tepat ke rentang tersebut."
                )

    ringkas = ringkas_kelompok(df)
    campuran = int((ringkas["Kemurnian_Klaster_%"] < 100).sum())
    if campuran:
        peringatan.append(
            f"{campuran} kelompok memuat anggota dari klaster berbeda. Ini terjadi di batas antar-klaster "
            f"agar ukuran kelompok tetap {min_n}-{max_n} orang."
        )
    if sil < 0.25:
        peringatan.append(
            f"Silhouette {sil:.2f} tergolong rendah: pemisahan alami antar-mahasiswa tidak terlalu tajam, "
            "sehingga klaster lebih tepat dibaca sebagai pemetaan kecenderungan."
        )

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
        klaster_dom = g["Klaster_Dominan_Kelompok"].iloc[0]
        baris.append(
            {
                "Kelompok": nama,
                "Gender": g["Gender"].iloc[0],
                "Klaster_Dominan": klaster_dom,
                "Jumlah": len(g),
                "Rata_Skor": round(g["Skor_Rata"].mean(), 1),
                "Std_Skor": round(g["Skor_Rata"].std(ddof=0), 1),
                "Kemurnian_Klaster_%": round((g["Klaster"] == klaster_dom).mean() * 100, 0),
                "Penggerak": int(g["Rekomendasi_Peran"].str.startswith("Kandidat Ketua").sum()),
                "Tutor": int(g["Rekomendasi_Peran"].str.startswith("Tutor Sebaya").sum()),
            }
        )
    out = pd.DataFrame(baris)
    out["_t"] = out["Klaster_Dominan"].str.extract(r"(\d+)").astype(int)
    return out.sort_values(["_t", "Gender", "Kelompok"]).drop(columns="_t").reset_index(drop=True)


def format_master_mahasiswa(df, prodi_lookup=None):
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
    return pd.DataFrame(
        {
            "id_kelompok": ringkas["Kelompok"],
            "nama_pembina": "",
            "pin": "",
            "hp": "",
            "nim_ketua": "",
            "pin_ketua": "",
            "klaster": ringkas["Klaster_Dominan"],
            "gender": ringkas["Gender"],
        }
    )