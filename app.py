"""SPK Prioritas Mitigasi Bencana Hidrometeorologi (AHP-TOPSIS) - kab/kota Indonesia 2025
Jalankan: streamlit run app.py
"""
import io, json, os
import numpy as np, pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import kendalltau

st.set_page_config(page_title="SPK Mitigasi Bencana Hidrometeorologi", page_icon="🌊", layout="wide")
BASE = os.path.dirname(os.path.abspath(__file__))
P = lambda f: os.path.join(BASE, f)
ss = st.session_state

# ------------------------------------------------------------------ gaya
st.markdown("""
<style>
.block-container{padding-top:1.2rem;padding-bottom:2rem;max-width:1500px}
h1{font-size:1.6rem!important;margin-bottom:0}
.kartu{background:#fff;border:1px solid #DDE5EC;border-left:5px solid #0B6E8A;border-radius:10px;padding:12px 16px;height:100%}
.kartu .l{font-size:.78rem;color:#5B6B7A;text-transform:uppercase;letter-spacing:.03em}
.kartu .v{font-size:1.7rem;font-weight:700;color:#12304A;line-height:1.2}
.kartu .s{font-size:.78rem;color:#5B6B7A}
.kartu.o{border-left-color:#E8743B}.kartu.g{border-left-color:#2E9E6B}.kartu.p{border-left-color:#6C5BA7}
.langkah{min-height:118px;background:#F4F8FB;border:1px solid #DDE5EC;border-radius:10px;padding:12px 16px;height:100%}
.langkah b{color:#0B6E8A}
div[data-testid="stTabs"] button{font-weight:600}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#F7FAFC 0%,#EAF3F8 100%)}
section[data-testid="stSidebar"] div[role="radiogroup"]{gap:.25rem}
section[data-testid="stSidebar"] div[role="radiogroup"] label{display:flex;align-items:center;width:100%;padding:.55rem .85rem;border-radius:12px;
  border:1px solid transparent;cursor:pointer;transition:all .22s ease;margin:0}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]>div>div:first-child{display:none}
section[data-testid="stSidebar"] div[role="radiogroup"] label p{font-size:.95rem;font-weight:500;color:#2B4257;margin:0;transition:color .22s ease}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:#DCEBF3;transform:translateX(3px)}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-selected="true"]{background:linear-gradient(90deg,#0B6E8A 0%,#1594B5 100%);
  box-shadow:0 4px 12px rgba(11,110,138,.28);transform:translateX(3px)}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-selected="true"] p{color:#fff;font-weight:700}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ konstanta
KRITERIA = ["C1 Banjir", "C2 Tanah Longsor", "C3 Cuaca Ekstrem",
            "C4 Menderita/Mengungsi", "C5 Rumah Rusak", "C6 Rumah Terendam"]
EXTRA = ["Meninggal", "Hilang", "Luka / Sakit"]
TH = {"C1 Banjir": (2, 6), "C2 Tanah Longsor": (1, 2), "C3 Cuaca Ekstrem": (1, 4),
      "C4 Menderita/Mengungsi": (1500, 12000), "C5 Rumah Rusak": (35, 160), "C6 Rumah Terendam": (300, 2300)}
UP = {(0,1):1,(0,2):1,(1,2):1,(3,0):5,(3,1):5,(3,2):5,(3,4):2,(3,5):4,
      (4,0):3,(4,1):3,(4,2):3,(4,5):2,(5,0):2,(5,1):2,(5,2):2}
RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
BULAN = ["Jan","Feb","Mar","Apr","Mei","Jun","Jul","Agu","Sep","Okt","Nov","Des"]
WARNA_KAT = {"Banjir": "#1F77B4", "Longsor": "#8C6D31", "Cuaca ekstrem": "#E8743B"}
MENU = ["🏠 Home", "🗃️ Dataset", "🎚️ Kriteria", "⚙️ Method", "📚 Learning Center",
        "🧮 Results", "📊 Visualisasi", "⬇️ Export Result", "❓ User Guide", "ℹ️ About"]
fmt = lambda v: f"{v:,.0f}".replace(",", ".")

# ------------------------------------------------------------------ fungsi metode
def skor(x, a, b):
    return np.where(x > b, 5, np.where(x > a, 3, 1))

def ahp_hitung(A):
    n = len(A)
    ev, vec = np.linalg.eig(A); k = np.argmax(ev.real)
    w = np.abs(vec[:, k].real); w = w / w.sum()
    lam = float(ev.real[k]); CI = (lam - n) / (n - 1) if n > 1 else 0.0
    CR = CI / RI[n] if RI.get(n, 0) > 0 else 0.0
    return w, lam, CI, CR

def topsis_full(X, w, benefit):
    X = np.asarray(X, float); w = np.asarray(w, float); benefit = np.asarray(benefit, bool)
    pem = np.sqrt((X ** 2).sum(0)); pem = np.where(pem == 0, 1, pem)
    R = X / pem; Y = R * w
    Ap = np.where(benefit, Y.max(0), Y.min(0)); An = np.where(benefit, Y.min(0), Y.max(0))
    Dp = np.sqrt(((Y - Ap) ** 2).sum(1)); Dn = np.sqrt(((Y - An) ** 2).sum(1))
    den = Dp + Dn; V = np.divide(Dn, den, out=np.zeros_like(Dn), where=den > 0)
    rank = pd.Series(np.round(V, 10)).rank(ascending=False, method="min").astype(int).values
    return dict(pem=pem, R=R, Y=Y, Ap=Ap, An=An, Dp=Dp, Dn=Dn, V=V, rank=rank)

# ------------------------------------------------------------------ data bawaan
@st.cache_data
def muat():
    df = pd.read_csv(P("Dataset_Indonesia_2025_gabungan.csv"), dtype={"Kode Kabupaten/Kota": str})
    df[KRITERIA + EXTRA] = df[KRITERIA + EXTRA].fillna(0)
    ev = pd.read_csv(P("Data_Kejadian_2025.csv"), dtype={"Kode Kabupaten/Kota": str})
    ko = pd.read_csv(P("koordinat.csv"), dtype={"Kode Kabupaten/Kota": str})
    with open(P("kabkota.geojson"), encoding="utf-8") as f: geo = json.load(f)
    return df, ev, ko, geo

DF0, EV, KO, GEO = muat()

def proses_unggah(file):
    """Baca CSV/XLSX unggahan -> (DataFrame, kolom numerik, daftar peringatan)."""
    nama = file.name.lower(); warn = []
    if nama.endswith((".xlsx", ".xls")): raw = pd.read_excel(file)
    else: raw = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
    raw.columns = [str(c).strip() for c in raw.columns]
    num, ident = [], []
    for c in raw.columns:
        conv = pd.to_numeric(raw[c], errors="coerce")
        if raw[c].notna().sum() and conv.notna().sum() >= 0.8 * raw[c].notna().sum():
            raw[c] = conv; num.append(c)
        else: ident.append(c)
    if not ident:
        raw.insert(0, "Alternatif", ["A%d" % (i + 1) for i in range(len(raw))]); ident = ["Alternatif"]
    nm = ident[0] if "Kabupaten/Kota" not in ident else "Kabupaten/Kota"
    raw = raw[raw[nm].notna()].copy()
    miss = int(raw[num].isna().sum().sum())
    if miss: warn.append(f"{miss} sel numerik kosong diisi 0.")
    raw[num] = raw[num].fillna(0)
    if raw[nm].duplicated().any(): warn.append("Ada nama alternatif ganda; pastikan tiap alternatif unik.")
    raw["Alternatif"] = raw[nm].astype(str) if nm != "Alternatif" else raw["Alternatif"].astype(str)
    return raw.reset_index(drop=True), num, warn

# ------------------------------------------------------------------ state awal
def kunci_dataset(): return ss.get("ds_key", "bawaan")

def set_dataset(df, cand, key, bawaan):
    ss.ds_df, ss.ds_cand, ss.ds_key, ss.ds_bawaan = df, cand, key, bawaan
    n = min(len(cand), 6 if bawaan else 10)
    pakai = KRITERIA if bawaan else cand[:n]
    ss.krit_df = pd.DataFrame({"Gunakan": [c in pakai for c in cand], "Kriteria": cand, "Atribut": "Benefit",
                               "Bobot": 1.0})
    th = []
    for c in cand:
        if bawaan and c in TH: th.append(TH[c])
        else:
            v = df[c][df[c] > 0]
            th.append((round(float(np.percentile(v, 33)), 2), round(float(np.percentile(v, 67)), 2)) if len(v) else (0.0, 0.0))
    ss.th_df = pd.DataFrame({"Kriteria": cand, "Batas bawah": [t[0] for t in th], "Batas atas": [t[1] for t in th]})
    ss.ahp_pairs = {(KRITERIA[i], KRITERIA[j]): float(v) for (i, j), v in
                    {(min(a, b), max(a, b)): (v if a < b else 1 / v) for (a, b), v in UP.items()}.items()} if bawaan else {}
    if bawaan:
        w0, *_ = ahp_hitung(_matriks(KRITERIA)); ss.krit_df.loc[ss.krit_df["Kriteria"].isin(KRITERIA), "Bobot"] = \
            [round(float(w0[KRITERIA.index(c)]), 4) for c in KRITERIA]
        ss.krit_df["Bobot"] = ss.krit_df["Bobot"].where(ss.krit_df["Gunakan"], 0.05)

def _matriks(sel):
    n = len(sel); A = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            v = float(ss.get("ahp_pairs", {}).get((sel[i], sel[j]), 1.0)) if ss.get("ahp_pairs") is not None else 1.0
            if not v > 0: v = 1.0
            A[i, j] = v; A[j, i] = 1 / v
    return A

if "ds_df" not in ss:
    ss.ahp_pairs = {}
    set_dataset(DF0.assign(Alternatif=DF0["Kabupaten/Kota"]), KRITERIA + EXTRA, "bawaan", True)
if "metode" not in ss: ss.metode = "AHP-TOPSIS (bobot dari AHP)"
if "menu" not in ss: ss.menu = MENU[0]

def goto(p): ss.menu = p

# ------------------------------------------------------------------ perhitungan utama
def kalkulasi():
    """Hitung semua tahapan dari konfigurasi saat ini. Mengembalikan dict atau None bila belum valid."""
    df = ss.ds_df; kr = ss.krit_df[ss.krit_df["Gunakan"]]
    sel = kr["Kriteria"].tolist()
    if len(sel) < 2: return None
    benefit = (kr["Atribut"] == "Benefit").values
    th = ss.th_df.set_index("Kriteria").loc[sel]
    S = np.column_stack([skor(df[c].values, th.loc[c, "Batas bawah"], th.loc[c, "Batas atas"]) for c in sel])
    A = _matriks(sel); pakai_ahp = ss.metode.startswith("AHP") and len(sel) <= 10
    if pakai_ahp: w, lam, CI, CR = ahp_hitung(A)
    else:
        w = kr["Bobot"].astype(float).values; w = w / w.sum() if w.sum() > 0 else np.ones(len(sel)) / len(sel)
        lam = CI = CR = None
    T = topsis_full(S, w, benefit)
    return dict(sel=sel, benefit=benefit, S=S, A=A, w=w, lam=lam, CI=CI, CR=CR, T=T, th=th, ahp=pakai_ahp)

@st.cache_data
def sensitivitas(S, X, w, benefit):
    base = topsis_full(S, w, benefit)["V"]
    rng = np.random.default_rng(1); tt = []
    for _ in range(200):
        w2 = w * rng.uniform(0.8, 1.2, len(w)); w2 = w2 / w2.sum()
        tt.append(kendalltau(base, topsis_full(S, w2, benefit)["V"])[0])
    f = lambda v: float(0 if np.isnan(v) else v)
    return {"Bobot sama rata": f(kendalltau(base, topsis_full(S, np.ones(len(w)) / len(w), benefit)["V"])[0]),
            "Bobot diubah ±20% (rata-rata 200 simulasi)": f(np.mean(tt)),
            "Nilai asli tanpa skor 5/3/1": f(kendalltau(base, topsis_full(X, w, benefit)["V"])[0])}

def hasil_frame(K):
    df = ss.ds_df; T = K["T"]
    H = df.copy()
    H.insert(0, "Kode", ["A%d" % (i + 1) for i in range(len(df))])
    for j, c in enumerate(K["sel"]): H["Skor C%d" % (j + 1)] = K["S"][:, j]
    H["D+"], H["D-"], H["V"], H["Peringkat"] = T["Dp"], T["Dn"], T["V"], T["rank"]
    ik = [c for c in KRITERIA[:3] if c in H.columns]
    if ik: H["Jumlah kejadian"] = H[ik].sum(axis=1)
    return H

def kartu(col, label, nilai, sub="", kelas=""):
    col.markdown(f'<div class="kartu {kelas}"><div class="l">{label}</div><div class="v">{nilai}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)

def tabel(df, key, height="auto"):
    """Tabel dengan pencarian dan halaman."""
    c1, c2, c3 = st.columns([3, 1, 1])
    q = c1.text_input("Cari alternatif", key=f"q_{key}", placeholder="ketik nama alternatif")
    ps = c2.selectbox("Baris/halaman", [10, 25, 50, 100], index=1, key=f"ps_{key}")
    d = df[df["Alternatif"].str.contains(q, case=False, na=False, regex=False)] if q else df
    npg = max(1, -(-len(d) // ps))
    if ss.get(f"pg_{key}", 1) > npg: ss[f"pg_{key}"] = npg
    pg = c3.number_input("Halaman", 1, npg, 1, key=f"pg_{key}")
    st.caption(f"{fmt(len(d))} baris · halaman {pg} dari {npg}")
    st.dataframe(d.iloc[(pg - 1) * ps: pg * ps], hide_index=True, width="stretch", height=height)

def butuh_hasil():
    K = kalkulasi()
    if K is None:
        st.error("Pilih minimal 2 kriteria di menu **Kriteria** terlebih dahulu.")
        st.stop()
    return K

# ------------------------------------------------------------------ sidebar
sb = st.sidebar
sb.markdown("## 🌊 SPK Mitigasi Bencana")
sb.caption("AHP-TOPSIS · DIBI BNPB 2025")
sb.radio("Menu", MENU, key="menu", label_visibility="collapsed")
sb.markdown("---")
sb.caption(f"Dataset aktif: **{'DIBI BNPB 2025 (bawaan)' if ss.ds_bawaan else ss.ds_key}**  \n"
           f"{fmt(len(ss.ds_df))} alternatif · metode: {ss.metode.split(' (')[0]}")
sb.caption("Batas wilayah: cahyadsn/wilayah_boundaries (MIT).")
menu = ss.menu

st.title("🌊 SPK Prioritas Mitigasi Bencana Hidrometeorologi")
st.caption("Sistem Pendukung Keputusan · kabupaten/kota di Indonesia · metode AHP-TOPSIS")

# ================================================================== HOME
if menu == MENU[0]:
    K = kalkulasi(); n = len(ss.ds_df)
    c = st.columns(4)
    kartu(c[0], "Alternatif", fmt(n), "kabupaten/kota pada dataset aktif")
    kartu(c[1], "Kriteria dipakai", str(len(K["sel"])) if K else "-", "atribut benefit/cost dapat diubah", "o")
    if K:
        top = hasil_frame(K).sort_values(["Peringkat", "Kode"]).iloc[0]
        kartu(c[2], "Prioritas 1", top["Alternatif"].replace("Kabupaten ", "Kab. "), f"V = {top['V']:.4f}", "g")
        kartu(c[3], "Consistency Ratio", f"{K['CR']:.4f}" if K["CR"] is not None else "-",
              "konsisten bila < 0,1" if K["CR"] is not None else "bobot manual (tanpa AHP)", "p")
    st.write("")
    st.markdown("### Tentang sistem")
    st.write("Sistem ini membantu menentukan **prioritas mitigasi bencana hidrometeorologi** (banjir, tanah longsor, cuaca "
             "ekstrem) di seluruh kabupaten/kota Indonesia. Bobot kriteria dihitung dengan **AHP** (Analytic Hierarchy "
             "Process), kemudian seluruh alternatif diurutkan dengan **TOPSIS** (Technique for Order Preference by "
             "Similarity to Ideal Solution). Dataset, kriteria, bobot, dan atribut dapat diubah, sehingga sistem juga "
             "bisa dipakai untuk kasus keputusan lain.")
    st.markdown("### Alur penggunaan")
    langkah = [("1. Dataset", "Pakai data DIBI 2025 atau unggah data sendiri.", MENU[1]),
               ("2. Kriteria", "Pilih kriteria, atribut benefit/cost, dan bobot (manual atau AHP).", MENU[2]),
               ("3. Method", "Pilih metode pembobotan dan atur batas skor 5/3/1.", MENU[3]),
               ("4. Results", "Lihat tahapan TOPSIS langkah 1–5 dan peringkat akhir.", MENU[5]),
               ("5. Visualisasi & Export", "Peta, grafik, lalu unduh hasil.", MENU[6])]
    cols = st.columns(5)
    for col, (jd, ds, tujuan) in zip(cols, langkah):
        col.markdown(f'<div class="langkah"><b>{jd}</b><br><span style="font-size:.85rem">{ds}</span></div>', unsafe_allow_html=True)
        col.button("Buka", key="go_" + jd, on_click=goto, args=(tujuan,), width="stretch")
    if K:
        st.markdown("### 5 prioritas teratas saat ini")
        H = hasil_frame(K).sort_values(["Peringkat", "Kode"])
        cols_show = ["Peringkat", "Alternatif"] + (["Provinsi"] if "Provinsi" in H.columns else []) + ["V"]
        st.dataframe(H[cols_show].head(5).round(4), hide_index=True, width="stretch")
        if (H["Peringkat"] == 1).sum() > 1:
            st.info("Beberapa alternatif memiliki nilai V sama karena skor hanya bernilai 5, 3, atau 1; alternatif dengan V sama diberi peringkat sama.", icon="ℹ️")

# ================================================================== DATASET
elif menu == MENU[1]:
    st.subheader("Dataset")
    st.write("Gunakan data bawaan (kejadian bencana hidrometeorologi 2025 dari DIBI BNPB, 514 kabupaten/kota) atau unggah data sendiri.")
    pilih = st.radio("Sumber data", ["Data bawaan (DIBI BNPB 2025)", "Unggah dataset sendiri"], horizontal=True,
                     index=0 if ss.ds_bawaan else 1)
    if pilih.startswith("Data bawaan"):
        if not ss.ds_bawaan:
            set_dataset(DF0.assign(Alternatif=DF0["Kabupaten/Kota"]), KRITERIA + EXTRA, "bawaan", True); st.rerun()
    else:
        st.markdown("**Format:** satu baris per alternatif. Kolom pertama bukan angka berisi nama alternatif, "
                    "kolom lain berisi nilai numerik tiap kriteria. Format CSV atau XLSX.")
        tmpl = pd.DataFrame({"Alternatif": ["A1", "A2", "A3"], "Biaya": [2000, 1500, 2050], "Kualitas": [0.75, 0.5, 0.9], "Jarak": [18, 20, 35]})
        st.download_button("Unduh template CSV", tmpl.to_csv(index=False).encode("utf-8-sig"), "Template_Dataset.csv", "text/csv")
        up = st.file_uploader("Unggah file", type=["csv", "xlsx", "xls"])
        if up is not None:
            try:
                d, num, warn = proses_unggah(up)
                if len(d) < 2 or len(num) < 2: st.error("Dataset minimal berisi 2 alternatif dan 2 kolom numerik.")
                else:
                    key = f"{up.name} ({up.size} B)"
                    if ss.ds_key != key: set_dataset(d, num, key, False); st.rerun()
                    for w_ in warn: st.warning(w_)
            except Exception as e:
                st.error(f"File tidak dapat dibaca: {e}")
        elif ss.ds_bawaan:
            st.info("Belum ada file diunggah. Sementara masih dipakai data bawaan.")
    st.markdown("---")
    d = ss.ds_df
    c = st.columns(3)
    kartu(c[0], "Jumlah alternatif", fmt(len(d))); kartu(c[1], "Kolom numerik", str(len(ss.ds_cand)), "kandidat kriteria", "o")
    kartu(c[2], "Nilai kosong", str(int(d[ss.ds_cand].isna().sum().sum())), "diisi 0 saat unggah", "g")
    st.write("")
    st.markdown("**Pratinjau data**")
    tabel(d, "dataset")
    st.markdown("**Ringkasan statistik kolom numerik**")
    st.dataframe(d[ss.ds_cand].describe().T.round(2), width="stretch")

# ================================================================== KRITERIA
elif menu == MENU[2]:
    st.subheader("Kriteria, atribut, dan bobot")
    st.write("Centang kolom yang dipakai sebagai kriteria, pilih atribut (**Benefit** = makin besar makin prioritas, "
             "**Cost** = makin kecil makin prioritas), dan isi bobot manual bila memakai bobot manual.")
    ed = st.data_editor(ss.krit_df, hide_index=True, width="stretch", key=f"ed_krit_{ss.ds_key}",
                        column_config={"Gunakan": st.column_config.CheckboxColumn("Gunakan"),
                                       "Kriteria": st.column_config.TextColumn("Kriteria", disabled=True),
                                       "Atribut": st.column_config.SelectboxColumn("Atribut", options=["Benefit", "Cost"], required=True),
                                       "Bobot": st.column_config.NumberColumn("Bobot manual", min_value=0.0, format="%.4f")})
    ss.krit_df = ed
    sel = ed.loc[ed["Gunakan"], "Kriteria"].tolist(); n = len(sel)
    if n < 2: st.warning("Pilih minimal 2 kriteria."); st.stop()
    st.markdown("---")
    st.markdown(f"#### Matriks perbandingan berpasangan AHP ({n} kriteria)")
    if n > 10:
        st.warning("AHP mendukung maksimal 10 kriteria. Kurangi kriteria atau gunakan bobot manual di menu Method.")
    else:
        st.caption("Isi **segitiga atas** dengan skala Saaty (1–9; pecahan seperti 0,5 berarti baris kurang penting). "
                   "Segitiga bawah dan diagonal terisi otomatis sebagai kebalikannya.")
        kode = [f"C{i+1}" for i in range(n)]
        base = pd.DataFrame(np.nan, index=kode, columns=kode)
        for i in range(n):
            for j in range(i + 1, n): base.iat[i, j] = ss.ahp_pairs.get((sel[i], sel[j]), 1.0)
        sig = abs(hash(tuple(sel)))
        eA = st.data_editor(base, width="stretch", key=f"ed_ahp_{ss.ds_key}_{sig}",
                            column_config={k: st.column_config.NumberColumn(k, min_value=0.111, max_value=9.0, format="%.3f") for k in kode})
        for i in range(n):
            for j in range(i + 1, n):
                v = eA.iat[i, j]
                if pd.notna(v) and v > 0: ss.ahp_pairs[(sel[i], sel[j])] = float(v)
        A = _matriks(sel); w, lam, CI, CR = ahp_hitung(A)
        c = st.columns(4)
        kartu(c[0], "λ maks", f"{lam:.4f}"); kartu(c[1], "CI", f"{CI:.5f}", "", "o")
        kartu(c[2], "RI (n=%d)" % n, f"{RI[n]:.2f}", "", "g"); kartu(c[3], "CR", f"{CR:.5f}", "konsisten" if CR < 0.1 else "TIDAK konsisten (≥ 0,1), revisi penilaian", "p")
        st.write("")
        a, b = st.columns([3, 2])
        with a:
            st.markdown("**Matriks lengkap**")
            st.dataframe(pd.DataFrame(A, index=kode, columns=kode).round(3), width="stretch")
        with b:
            st.markdown("**Bobot AHP**")
            man = ed.loc[ed["Gunakan"], "Bobot"].astype(float).values
            st.dataframe(pd.DataFrame({"Kode": kode, "Kriteria": sel, "Bobot AHP": w.round(4), "Bobot (%)": (w * 100).round(2),
                                       "Bobot manual (normal.)": (man / man.sum() if man.sum() > 0 else man).round(4)}),
                         hide_index=True, width="stretch")
        if CR >= 0.1: st.warning("CR ≥ 0,1: matriks perbandingan belum konsisten. Perbaiki nilai perbandingan.")
    st.caption("Pilihan bobot yang dipakai untuk perhitungan (AHP atau manual) diatur di menu **Method**.")

# ================================================================== METHOD
elif menu == MENU[3]:
    st.subheader("Method")
    ss.metode = st.radio("Metode", ["AHP-TOPSIS (bobot dari AHP)", "TOPSIS (bobot manual)"],
                         index=0 if ss.metode.startswith("AHP") else 1)
    if ss.metode.startswith("AHP"):
        st.write("Bobot kriteria dihitung dari matriks perbandingan berpasangan (menu Kriteria), diuji dengan Consistency Ratio, "
                 "lalu dipakai pada TOPSIS.")
    else:
        st.write("Bobot diambil dari kolom **Bobot manual** di menu Kriteria, dinormalkan sehingga jumlahnya 1.")
    st.markdown("---")
    st.markdown("#### Batas skor sub-kriteria (skor 5/3/1)")
    st.write("Nilai asli tiap kriteria diubah menjadi skor: **5** bila nilai > batas atas, **3** bila nilai > batas bawah, "
             "dan **1** bila selainnya. Matriks skor inilah yang dihitung dengan TOPSIS.")
    sel_all = ss.krit_df.loc[ss.krit_df["Gunakan"], "Kriteria"].tolist()
    t = ss.th_df
    ed = st.data_editor(t[t["Kriteria"].isin(sel_all)], hide_index=True, width="stretch", key=f"ed_th_{ss.ds_key}_{abs(hash(tuple(sel_all)))}",
                        column_config={"Kriteria": st.column_config.TextColumn(disabled=True),
                                       "Batas bawah": st.column_config.NumberColumn(format="%.2f"),
                                       "Batas atas": st.column_config.NumberColumn(format="%.2f")})
    ss.th_df = pd.concat([t[~t["Kriteria"].isin(sel_all)], ed]).set_index("Kriteria").loc[t["Kriteria"]].reset_index()
    bad = ed[ed["Batas bawah"] > ed["Batas atas"]]
    if len(bad): st.warning("Batas bawah sebaiknya ≤ batas atas pada: " + ", ".join(bad["Kriteria"]))
    if ss.ds_bawaan: st.caption("Batas bawaan sesuai laporan. Untuk dataset unggahan, batas awal diambil dari persentil 33 dan 67 nilai tidak nol.")
    K = kalkulasi()
    if K:
        st.markdown("**Sebaran skor saat ini**")
        dist = pd.DataFrame({"Kriteria": K["sel"],
                             **{f"Skor {s}": [(K["S"][:, j] == s).sum() for j in range(len(K["sel"]))] for s in (5, 3, 1)}})
        st.dataframe(dist, hide_index=True, width="stretch")
    st.markdown("---")
    st.markdown("**Ringkasan tahapan yang dijalankan**")
    st.markdown("1. Skor 5/3/1 → matriks keputusan  \n2. Normalisasi vektor (R)  \n3. Pembobotan (Y)  \n"
                "4. Solusi ideal positif (A⁺) dan negatif (A⁻)  \n5. Jarak D⁺ dan D⁻  \n6. Nilai preferensi V dan peringkat")

# ================================================================== LEARNING CENTER
elif menu == MENU[4]:
    st.subheader("Learning Center")
    l1, l2, l3, l4, l5 = st.tabs(["Pengantar SPK", "AHP", "TOPSIS", "Skor 5/3/1", "Contoh interaktif"])
    with l1:
        st.write("**Sistem Pendukung Keputusan (SPK)** membantu pengambil keputusan memilih alternatif terbaik berdasarkan "
                 "beberapa kriteria. Pada kasus ini, alternatifnya adalah 514 kabupaten/kota dan kriterianya adalah "
                 "jumlah kejadian banjir, tanah longsor, cuaca ekstrem, korban menderita/mengungsi, rumah rusak, dan rumah terendam.")
        st.write("Dua metode digabung: **AHP** menentukan *seberapa penting* tiap kriteria (bobot), **TOPSIS** menentukan "
                 "*alternatif mana yang paling dekat dengan kondisi ideal* (peringkat).")
        st.markdown("**Atribut kriteria**: *Benefit* — makin besar makin baik (prioritas); *Cost* — makin kecil makin baik.")
    with l2:
        st.markdown("**Analytic Hierarchy Process (AHP)** memecah keputusan menjadi kriteria lalu membandingkannya berpasangan.")
        st.markdown("1. Bandingkan kriteria berpasangan dengan skala Saaty.")
        st.table(pd.DataFrame({"Nilai": ["1", "3", "5", "7", "9", "2, 4, 6, 8"], "Arti": ["Sama penting", "Sedikit lebih penting", "Lebih penting",
                                                                         "Sangat lebih penting", "Mutlak lebih penting", "Nilai antara"]}))
        st.markdown("2. Normalisasi kolom lalu rata-rata baris untuk mendapat bobot:")
        st.latex(r"\bar a_{ij}=\frac{a_{ij}}{\sum_i a_{ij}},\qquad w_i=\frac{1}{n}\sum_j \bar a_{ij}")
        st.markdown("3. Uji konsistensi:")
        st.latex(r"CI=\frac{\lambda_{maks}-n}{n-1},\qquad CR=\frac{CI}{RI}\ (<0{,}1\ \text{konsisten})")
        st.caption("Nilai RI: " + ", ".join(f"n={k}: {v}" for k, v in RI.items() if k >= 3))
    with l3:
        st.markdown("**TOPSIS**: alternatif terbaik adalah yang paling dekat ke solusi ideal positif dan paling jauh dari solusi ideal negatif.")
        st.markdown("**Langkah 1 — Normalisasi matriks keputusan**"); st.latex(r"r_{ij}=\frac{x_{ij}}{\sqrt{\sum_{i=1}^{m}x_{ij}^{2}}}")
        st.markdown("**Langkah 2 — Matriks ternormalisasi terbobot**"); st.latex(r"y_{ij}=w_j\,r_{ij}")
        st.markdown("**Langkah 3 — Solusi ideal**")
        st.latex(r"A^{+}_j=\begin{cases}\max_i y_{ij}&\text{benefit}\\ \min_i y_{ij}&\text{cost}\end{cases}\qquad "
                 r"A^{-}_j=\begin{cases}\min_i y_{ij}&\text{benefit}\\ \max_i y_{ij}&\text{cost}\end{cases}")
        st.markdown("**Langkah 4 — Jarak ke solusi ideal**")
        st.latex(r"D_i^{+}=\sqrt{\sum_j (y_{ij}-A_j^{+})^2},\qquad D_i^{-}=\sqrt{\sum_j (y_{ij}-A_j^{-})^2}")
        st.markdown("**Langkah 5 — Nilai preferensi dan peringkat**"); st.latex(r"V_i=\frac{D_i^{-}}{D_i^{+}+D_i^{-}},\quad 0\le V_i\le 1")
        st.caption("Semakin besar V, semakin tinggi prioritas. Alternatif diurutkan dari V terbesar.")
    with l4:
        st.write("Nilai asli tiap kriteria dikelompokkan menjadi tiga skor agar tiap kejadian bernilai setara antarkriteria:")
        st.latex(r"s_{ij}=\begin{cases}5 & x_{ij}>\text{batas atas}\\ 3 & \text{batas bawah}<x_{ij}\le\text{batas atas}\\ 1 & x_{ij}\le \text{batas bawah}\end{cases}")
        st.write("Konsekuensi: karena hanya ada tiga tingkat skor, beberapa alternatif dapat memiliki nilai V sama dan diberi peringkat sama. "
                 "Batas dapat diubah di menu **Method**.")
    with l5:
        st.write("Ubah angka pada tabel untuk melihat tahapan TOPSIS pada contoh kecil (3 alternatif × 5 kriteria).")
        X0 = pd.DataFrame({"C1": [0.75, 0.5, 0.9], "C2": [2000, 1500, 2050], "C3": [18, 20, 35], "C4": [50, 40, 35], "C5": [500, 450, 800]},
                          index=["A1", "A2", "A3"])
        cfg0 = pd.DataFrame({"Atribut": ["Cost", "Benefit", "Cost", "Benefit", "Cost"], "Bobot": [5, 3, 4, 4, 2]}, index=X0.columns).T
        cfg0 = cfg0.astype(object)
        Xe = st.data_editor(X0, key="ex_x", width="stretch")
        cfg = st.data_editor(pd.DataFrame({"Atribut": ["Cost", "Benefit", "Cost", "Benefit", "Cost"], "Bobot": [5.0, 3, 4, 4, 2]}, index=X0.columns).T.astype(object),
                             key="ex_c", width="stretch")
        try:
            benef = np.array([str(v).strip().lower() == "benefit" for v in cfg.loc["Atribut"]])
            wv = cfg.loc["Bobot"].astype(float).values
            Tx = topsis_full(Xe.values.astype(float), wv, benef)
            idx = list(Xe.index); cols = list(Xe.columns)
            st.markdown("**1. Pembagi dan matriks ternormalisasi R**")
            st.dataframe(pd.DataFrame([Tx["pem"]], index=["Pembagi"], columns=cols).round(4), width="stretch")
            st.dataframe(pd.DataFrame(Tx["R"], index=idx, columns=cols).round(4), width="stretch")
            st.markdown("**2. Matriks terbobot Y**"); st.dataframe(pd.DataFrame(Tx["Y"], index=idx, columns=cols).round(4), width="stretch")
            st.markdown("**3. Solusi ideal A⁺ dan A⁻**")
            st.dataframe(pd.DataFrame([Tx["Ap"], Tx["An"]], index=["A⁺", "A⁻"], columns=cols).round(4), width="stretch")
            st.markdown("**4–5. Jarak, nilai preferensi, dan peringkat**")
            st.dataframe(pd.DataFrame({"D⁺": Tx["Dp"], "D⁻": Tx["Dn"], "V": Tx["V"], "Peringkat": Tx["rank"]}, index=idx).round(4), width="stretch")
        except Exception as e:
            st.warning(f"Isi atribut dengan Benefit/Cost dan bobot dengan angka. ({e})")

# ================================================================== RESULTS
elif menu == MENU[5]:
    K = butuh_hasil(); H = hasil_frame(K); T = K["T"]; sel = K["sel"]; k = len(sel)
    kd = [f"C{j+1}" for j in range(k)]
    st.subheader("Results · tahapan TOPSIS")
    c = st.columns(4)
    kartu(c[0], "Alternatif", fmt(len(H))); kartu(c[1], "Kriteria", str(k), "", "o")
    kartu(c[2], "Metode", "AHP-TOPSIS" if K["ahp"] else "TOPSIS", "bobot AHP" if K["ahp"] else "bobot manual", "g")
    kartu(c[3], "CR", f"{K['CR']:.4f}" if K["CR"] is not None else "-", "", "p")
    st.write("")
    st.markdown("**Keterangan kode kriteria**")
    st.dataframe(pd.DataFrame({"Kode": kd, "Kriteria": sel, "Atribut": np.where(K["benefit"], "Benefit", "Cost"),
                               "Bobot": K["w"].round(4), "Batas bawah": K["th"]["Batas bawah"].values, "Batas atas": K["th"]["Batas atas"].values}),
                 hide_index=True, width="stretch")
    base = H[["Kode", "Alternatif"]]
    mk = lambda M: pd.concat([base, pd.DataFrame(M, columns=kd).round(4)], axis=1)
    r0, r1, r2, r3, r4, r5, r6, r7, r8 = st.tabs(["0 · Matriks keputusan", "1 · Normalisasi R", "2 · Terbobot Y", "3 · Solusi ideal",
                                                    "4 · Jarak D⁺/D⁻", "5 · Preferensi & peringkat", "Contoh hitung", "Uji sensitivitas", "Kesimpulan"])
    with r0:
        st.write("Nilai asli diubah menjadi skor 5/3/1 menurut batas di menu Method. Matriks skor (X) menjadi masukan TOPSIS.")
        a, b = st.tabs(["Matriks skor (X)", "Nilai asli"])
        with a: tabel(mk(K["S"]).assign(**{}), "x")
        with b: tabel(pd.concat([base, ss.ds_df[sel].set_axis(kd, axis=1)], axis=1), "xo")
    with r1:
        st.write("Setiap nilai dibagi akar jumlah kuadrat kolomnya (pembagi).")
        st.latex(r"r_{ij}=\frac{x_{ij}}{\sqrt{\sum_{i}x_{ij}^{2}}}")
        st.dataframe(pd.DataFrame([T["pem"]], index=["Pembagi"], columns=kd).round(4), width="stretch")
        tabel(mk(T["R"]), "r")
    with r2:
        st.write("Matriks R dikalikan bobot kriteria.")
        st.latex(r"y_{ij}=w_j\,r_{ij}")
        st.dataframe(pd.DataFrame([K["w"]], index=["Bobot w"], columns=kd).round(4), width="stretch")
        tabel(mk(T["Y"]), "y")
    with r3:
        st.write("Benefit: A⁺ = nilai terbesar, A⁻ = nilai terkecil. Cost: kebalikannya.")
        st.latex(r"A^{+}_j=\max_i y_{ij}\ (\text{benefit}),\ \min_i y_{ij}\ (\text{cost});\qquad A^{-}_j=\min_i y_{ij}\ (\text{benefit}),\ \max_i y_{ij}\ (\text{cost})")
        st.dataframe(pd.DataFrame([T["Ap"], T["An"]], index=["A⁺ (ideal positif)", "A⁻ (ideal negatif)"], columns=kd).round(5), width="stretch")
    with r4:
        st.write("Jarak Euclidean setiap alternatif ke solusi ideal.")
        st.latex(r"D_i^{+}=\sqrt{\sum_j (y_{ij}-A_j^{+})^2},\qquad D_i^{-}=\sqrt{\sum_j (y_{ij}-A_j^{-})^2}")
        tabel(pd.concat([base, pd.DataFrame({"D+": T["Dp"], "D-": T["Dn"]}).round(5)], axis=1), "d")
    with r5:
        st.write("Nilai preferensi V = D⁻ / (D⁺ + D⁻). Peringkat 1 adalah V terbesar; V sama berarti peringkat sama.")
        st.latex(r"V_i=\frac{D_i^{-}}{D_i^{+}+D_i^{-}}")
        Hs = H.sort_values(["Peringkat", "Kode"])
        kol = ["Peringkat", "Kode", "Alternatif"] + (["Provinsi"] if "Provinsi" in H.columns else []) + ["D+", "D-", "V"]
        tabel(Hs[kol].round(4), "v")
        top = Hs.head(10).copy(); top["Nama"] = top["Alternatif"].str.replace("Kabupaten ", "Kab. ") + " (#" + top["Peringkat"].astype(str) + ")"
        st.markdown("**10 alternatif teratas**")
        f = px.bar(top.iloc[::-1], x="V", y="Nama", orientation="h", color="V", color_continuous_scale="YlOrRd", range_color=(0, 1))
        f.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False, yaxis_title="", xaxis_title="Nilai preferensi V")
        st.plotly_chart(f, width="stretch")
    with r6:
        st.write("Pilih satu alternatif untuk melihat perhitungan lengkapnya, mirip lembar kerja manual.")
        opsi = Hs["Alternatif"].tolist()
        pil = st.selectbox("Alternatif", opsi, index=0)
        i = int(H.index[H["Alternatif"] == pil][0])
        d = pd.DataFrame({"Kriteria": kd, "Atribut": np.where(K["benefit"], "Benefit", "Cost"), "x (skor)": K["S"][i],
                          "Pembagi": T["pem"], "r": T["R"][i], "w": K["w"], "y = w·r": T["Y"][i], "A⁺": T["Ap"], "A⁻": T["An"],
                          "(y−A⁺)²": (T["Y"][i] - T["Ap"]) ** 2, "(y−A⁻)²": (T["Y"][i] - T["An"]) ** 2})
        st.dataframe(d.round(5), hide_index=True, width="stretch")
        st.latex(rf"D^+=\sqrt{{{d['(y−A⁺)²'].sum():.6f}}}={T['Dp'][i]:.5f},\quad D^-=\sqrt{{{d['(y−A⁻)²'].sum():.6f}}}={T['Dn'][i]:.5f}")
        st.latex(rf"V=\frac{{{T['Dn'][i]:.5f}}}{{{T['Dp'][i]:.5f}+{T['Dn'][i]:.5f}}}={T['V'][i]:.4f}\ \Rightarrow\ \text{{peringkat }}{T['rank'][i]}")
    with r7:
        X = ss.ds_df[sel].values.astype(float)
        sn = sensitivitas(K["S"], X, K["w"], K["benefit"])
        st.dataframe(pd.DataFrame({"Skenario": list(sn), "Kendall's Tau": [round(v, 3) for v in sn.values()]}), hide_index=True, width="stretch")
        st.caption("Tau mendekati 1 berarti peringkat mirip dengan peringkat utama. Peringkat umumnya stabil terhadap perubahan bobot, "
                   "tetapi lebih peka terhadap cara penskoran.")
    with r8:
        n1 = int((H["Peringkat"] == 1).sum()); topn = Hs[Hs["Peringkat"] == 1]["Alternatif"].tolist()
        nol = int((H["V"] < 1e-9).sum()); nu = H["V"].round(8).nunique()
        st.markdown(f"**Kesimpulan otomatis.** Dari **{fmt(len(H))} alternatif** dan **{k} kriteria**, peringkat 1 ditempati "
                    f"**{', '.join(topn[:6])}{' dan lainnya' if n1 > 6 else ''}** dengan nilai V = {Hs['V'].iloc[0]:.4f}"
                    f"{f' ({n1} alternatif seri)' if n1 > 1 else ''}. Terdapat {nu} nilai V berbeda"
                    f"{f'; {nol} alternatif bernilai V = 0 karena seluruh skornya terendah' if nol else ''}.")
        st.markdown("TOPSIS bekerja dengan: (1) menormalkan matriks keputusan, (2) memberi bobot kriteria, (3) menentukan solusi ideal "
                    "positif dan negatif, (4) menghitung jarak setiap alternatif ke kedua solusi, dan (5) menghitung nilai preferensi "
                    "V; alternatif dengan V terbesar adalah yang paling dekat ke solusi ideal sehingga menjadi prioritas utama.")
        if n1 > 1: st.info("Seri terjadi karena skor hanya 5, 3, atau 1; alternatif dengan kombinasi skor sama memiliki V sama.", icon="ℹ️")

# ================================================================== VISUALISASI
elif menu == MENU[6]:
    K = butuh_hasil(); H = hasil_frame(K)
    if "Kode Kabupaten/Kota" in H.columns: H = H.merge(KO, on="Kode Kabupaten/Kota", how="left")
    if not ss.ds_bawaan:
        v1, v2 = st.tabs(["Peringkat", "Distribusi kriteria"])
        with v1:
            n = st.slider("Tampilkan N teratas", 5, 30, 10)
            tp = H.sort_values(["Peringkat", "Kode"]).head(n)
            st.plotly_chart(px.bar(tp.iloc[::-1], x="V", y="Alternatif", orientation="h", color="V", color_continuous_scale="YlOrRd",
                                   range_color=(0, 1)).update_layout(height=max(360, 26 * n), coloraxis_showscale=False, yaxis_title=""), width="stretch")
            st.plotly_chart(px.scatter(H, x="D+", y="D-", color="V", hover_name="Alternatif", color_continuous_scale="YlOrRd").update_layout(height=420),
                            width="stretch")
        with v2:
            cols = st.columns(2)
            for j, c in enumerate(K["sel"]):
                cols[j % 2].plotly_chart(px.histogram(H, x=c, nbins=30, title=c).update_layout(height=300, margin=dict(t=40, b=0)), width="stretch")
        st.caption("Peta dan grafik kejadian tersedia untuk data bawaan DIBI 2025 (butuh kode kabupaten/kota dan data kejadian).")
        st.stop()

    EVv = EV
    with st.expander("Filter (pengaruh ke peta, grafik, dan tabel)", expanded=False):
        f1, f2, f3, f4 = st.columns(4)
        fp = f1.multiselect("Provinsi", sorted(H["Provinsi"].unique()), placeholder="Semua provinsi")
        kab_opts = sorted(H[H["Provinsi"].isin(fp)]["Kabupaten/Kota"]) if fp else sorted(H["Kabupaten/Kota"])
        fk = f2.multiselect("Kabupaten/Kota", kab_opts, placeholder="Semua kabupaten/kota")
        fkat = f3.multiselect("Kategori bencana", list(WARNA_KAT), default=list(WARNA_KAT))
        fbln = f4.multiselect("Bulan (2025)", list(range(1, 13)), format_func=lambda m: BULAN[m - 1], placeholder="Semua bulan")
        st.caption("Filter provinsi dan kabupaten/kota memengaruhi semua tab. Kategori dan bulan memengaruhi grafik kejadian. "
                   "Peringkat SPK selalu dihitung dari seluruh alternatif.")
    Hf = H.copy()
    if fp: Hf = Hf[Hf["Provinsi"].isin(fp)]
    if fk: Hf = Hf[Hf["Kabupaten/Kota"].isin(fk)]
    Ef = EVv[EVv["Kode Kabupaten/Kota"].isin(Hf["Kode Kabupaten/Kota"]) & EVv["Kategori"].isin(fkat)]
    if fbln: Ef = Ef[Ef["Bulan"].isin(fbln)]
    t1, t2, t3, t4 = st.tabs(["🗺️ Peta & Ringkasan", "📈 Time Series", "📊 Agregat", "🗂️ Tabular"])

    with t1:
        top1 = H[H["Peringkat"] == 1]["Kabupaten/Kota"].str.replace("Kabupaten ", "Kab. ").tolist()
        c = st.columns(4)
        kartu(c[0], "Alternatif dinilai", fmt(len(Hf)), f"dari {len(H)} kab/kota · {Hf['Provinsi'].nunique()} provinsi")
        kartu(c[1], "Prioritas 1 (nasional)", f"{len(top1)} wilayah", ", ".join(top1[:4]) + (" dst." if len(top1) > 4 else ""), "o")
        kartu(c[2], "Total menderita/mengungsi", fmt(Hf["C4 Menderita/Mengungsi"].sum()), "jiwa, wilayah terpilih", "g")
        kartu(c[3], "Consistency Ratio AHP", f"{K['CR']:.4f}" if K["CR"] is not None else "-", "syarat < 0,1", "p")
        st.write("")
        kiri, kanan = st.columns([3, 2])
        pilih = {"Nilai preferensi V (hasil SPK)": ("V", "YlOrRd"), "Jumlah kejadian (C1+C2+C3)": ("Jumlah kejadian", "Blues"),
                 "Menderita/mengungsi (C4)": ("C4 Menderita/Mengungsi", "Purples"), "Rumah rusak (C5)": ("C5 Rumah Rusak", "Greens"),
                 "Rumah terendam (C6)": ("C6 Rumah Terendam", "Teal")}
        with kiri:
            mode = st.radio("Warna peta menunjukkan", list(pilih), horizontal=True, label_visibility="collapsed")
            kol, skala = pilih[mode]
            latar = st.selectbox("Latar peta", ["Polos", "Jalan (Carto terang)", "Jalan (OpenStreetMap)"], index=0,
                                 help="Latar jalan butuh internet dan memperjelas posisi saat peta diperbesar.")
            style = {"Polos": "white-bg", "Jalan (Carto terang)": "carto-positron", "Jalan (OpenStreetMap)": "open-street-map"}[latar]
            m = Hf.copy(); m["Wilayah"] = m["Kabupaten/Kota"]
            hd = {"Kode Kabupaten/Kota": False, "Provinsi": True, "Peringkat": True, "V": ":.4f", "Jumlah kejadian": ":.0f",
                  "C4 Menderita/Mengungsi": ":,.0f", "C5 Rumah Rusak": ":,.0f", "C6 Rumah Terendam": ":,.0f"}
            zoom = 3.0 if len(m) >= 514 else max(3.5, min(9, 8.2 - 1.1 * np.log2(max(1e-6, (m["lng"].max() - m["lng"].min() + 2 * (m["lat"].max() - m["lat"].min())) / 3 + 0.3))))
            fig = px.choropleth_map(m, geojson=GEO, locations="Kode Kabupaten/Kota", featureidkey="id", color=kol,
                                    color_continuous_scale=skala, hover_name="Wilayah", hover_data=hd, map_style=style, opacity=0.85,
                                    center={"lat": float(m["lat"].mean()), "lon": float(m["lng"].mean())} if len(m) < 514 else {"lat": -2.5, "lon": 118.5},
                                    zoom=zoom)
            fig.update_traces(marker_line_width=0.25, marker_line_color="#6b7b8a")
            fig.update_layout(height=600, margin=dict(l=0, r=0, t=0, b=0), uirevision="peta",
                              coloraxis_colorbar=dict(title="", thickness=12, len=0.5, x=0.99, y=0.5), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displaylogo": False})
            st.caption("Gunakan scroll mouse untuk zoom dan seret untuk menggeser. Batas wilayah menggunakan data resolusi lebih detail.")
        with kanan:
            n = st.slider("Tampilkan N teratas", 5, 20, 10)
            tp = Hf.sort_values(["Peringkat", "Kode Kabupaten/Kota"]).head(n).copy()
            tp["Nama"] = tp["Kabupaten/Kota"].str.replace("Kabupaten ", "Kab. ") + " (#" + tp["Peringkat"].astype(str) + ")"
            f2_ = px.bar(tp.iloc[::-1], x="V", y="Nama", orientation="h", color="V", color_continuous_scale="YlOrRd",
                         range_color=(0, 1), hover_data={"Provinsi": True, "V": ":.4f", "Nama": False})
            f2_.update_layout(height=600, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False,
                              xaxis_title="Nilai preferensi V", yaxis_title="", xaxis_range=[0, 1.02])
            st.markdown(f"**{n} wilayah prioritas teratas**" + (" (dalam filter)" if (fp or fk) else " (nasional)"))
            st.plotly_chart(f2_, width="stretch")
        st.info("Catatan: beberapa wilayah memiliki nilai V sama karena skor hanya 5, 3, atau 1; wilayah dengan V sama diberi peringkat sama.", icon="ℹ️")

    with t2:
        if Ef.empty: st.warning("Tidak ada data untuk filter ini.")
        else:
            Ef = Ef.assign(Bln=Ef["Bulan"].map(lambda m_: BULAN[m_ - 1])); ordr = {"Bln": BULAN}
            a, b = st.columns(2)
            d = Ef.groupby(["Bulan", "Bln", "Kategori"], as_index=False)["Jumlah Kejadian"].sum().sort_values("Bulan")
            a.markdown("**Jumlah kejadian bencana per bulan**")
            a.plotly_chart(px.bar(d, x="Bln", y="Jumlah Kejadian", color="Kategori", color_discrete_map=WARNA_KAT, category_orders=ordr)
                           .update_layout(height=340, margin=dict(t=10, b=0), xaxis_title="", yaxis_title="Kejadian"), width="stretch")
            d = Ef.groupby(["Bulan", "Bln"], as_index=False)[["Menderita/Mengungsi", "Luka / Sakit"]].sum().sort_values("Bulan")
            b.markdown("**Menderita/mengungsi dan luka per bulan**")
            b.plotly_chart(px.line(d.melt(["Bulan", "Bln"]), x="Bln", y="value", color="variable", markers=True, category_orders=ordr,
                                   color_discrete_sequence=["#6C5BA7", "#E8743B"]).update_layout(height=340, margin=dict(t=10, b=0),
                                   xaxis_title="", yaxis_title="Jiwa", legend_title=""), width="stretch")
            a, b = st.columns(2)
            d = Ef.groupby(["Bulan", "Bln"], as_index=False)[["Meninggal", "Hilang"]].sum().sort_values("Bulan")
            a.markdown("**Korban meninggal dan hilang per bulan**")
            a.plotly_chart(px.bar(d.melt(["Bulan", "Bln"]), x="Bln", y="value", color="variable", barmode="group", category_orders=ordr,
                                  color_discrete_sequence=["#B22222", "#7F7F7F"]).update_layout(height=340, margin=dict(t=10, b=0),
                                  xaxis_title="", yaxis_title="Jiwa", legend_title=""), width="stretch")
            d = Ef.groupby(["Bulan", "Bln"], as_index=False)[["Rumah Rusak Berat", "Rumah Rusak Sedang", "Rumah Rusak Ringan", "Rumah Terendam"]].sum().sort_values("Bulan")
            b.markdown("**Kerusakan rumah per bulan**")
            b.plotly_chart(px.bar(d.melt(["Bulan", "Bln"]), x="Bln", y="value", color="variable", category_orders=ordr,
                                  color_discrete_sequence=["#8B0000", "#E8743B", "#F2C14E", "#1F77B4"]).update_layout(height=340,
                                  margin=dict(t=10, b=0), xaxis_title="", yaxis_title="Rumah", legend_title=""), width="stretch")
            st.markdown("**Kalender kejadian harian (jumlah kejadian)**")
            Ef["Tgl"] = pd.to_datetime(Ef["Tanggal"]).dt.date
            dd = Ef.groupby("Tgl", as_index=False)["Jumlah Kejadian"].sum(); dd["Tgl"] = pd.to_datetime(dd["Tgl"])
            dd["Minggu"] = dd["Tgl"].dt.isocalendar().week.astype(int); dd["Hari"] = dd["Tgl"].dt.dayofweek
            dd.loc[(dd["Tgl"].dt.month == 12) & (dd["Minggu"] == 1), "Minggu"] = 53
            dd.loc[(dd["Tgl"].dt.month == 1) & (dd["Minggu"] >= 52), "Minggu"] = 0
            hm = dd.pivot_table(index="Hari", columns="Minggu", values="Jumlah Kejadian", aggfunc="sum").reindex(range(7))
            fh = px.imshow(hm.values, x=hm.columns, y=["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"], color_continuous_scale="YlGnBu",
                           aspect="auto", labels=dict(x="Minggu ke-", color="Kejadian"))
            fh.update_layout(height=260, margin=dict(t=10, b=0)); st.plotly_chart(fh, width="stretch")

    with t3:
        if Ef.empty: st.warning("Tidak ada data untuk filter ini.")
        else:
            sub = st.radio("Agregasi", ["Berdasarkan kategori", "Berdasarkan provinsi", "Berdasarkan kabupaten/kota"], horizontal=True)
            METRIK = {"Jumlah kejadian": "Jumlah Kejadian", "Menderita/mengungsi": "Menderita/Mengungsi", "Meninggal": "Meninggal",
                      "Hilang": "Hilang", "Luka/sakit": "Luka / Sakit", "Rumah rusak berat": "Rumah Rusak Berat",
                      "Rumah rusak sedang": "Rumah Rusak Sedang", "Rumah rusak ringan": "Rumah Rusak Ringan", "Rumah terendam": "Rumah Terendam"}
            if sub.startswith("Berdasarkan kategori"):
                cols = st.columns(3)
                for i, (lbl, k_) in enumerate(METRIK.items()):
                    d = Ef.groupby("Kategori", as_index=False)[k_].sum()
                    f = px.pie(d, names="Kategori", values=k_, hole=0.55, color="Kategori", color_discrete_map=WARNA_KAT, title=lbl,
                               category_orders={"Kategori": list(WARNA_KAT)})
                    f.update_layout(height=280, margin=dict(t=40, b=0, l=0, r=0), legend_title="")
                    f.update_traces(textinfo="percent"); cols[i % 3].plotly_chart(f, width="stretch")
            elif sub.startswith("Berdasarkan provinsi"):
                lbl = st.selectbox("Metrik", list(METRIK)); k_ = METRIK[lbl]
                d = Ef.groupby(["Provinsi", "Kategori"], as_index=False)[k_].sum(); d = d[d[k_] > 0]
                a, b = st.columns(2)
                a.plotly_chart(px.treemap(d, path=["Provinsi", "Kategori"], values=k_, color="Kategori", color_discrete_map=WARNA_KAT,
                                          title=f"{lbl} per provinsi").update_layout(height=520, margin=dict(t=40, b=0)), width="stretch")
                o = d.groupby("Provinsi")[k_].sum().sort_values().index
                b.plotly_chart(px.bar(d, y="Provinsi", x=k_, color="Kategori", orientation="h", color_discrete_map=WARNA_KAT,
                                      category_orders={"Provinsi": list(o)}, title=f"{lbl} per provinsi (urut)").update_layout(
                                      height=520, margin=dict(t=40, b=0), yaxis_title="", xaxis_title=lbl), width="stretch")
            else:
                lbl = st.selectbox("Metrik", list(METRIK)); k_ = METRIK[lbl]
                nn = st.slider("Tampilkan N kabupaten/kota teratas", 10, 50, 25)
                d = Ef.groupby(["Kabupaten/Kota", "Kategori"], as_index=False)[k_].sum(); d = d[d[k_] > 0]
                o = d.groupby("Kabupaten/Kota")[k_].sum().sort_values(ascending=False).head(nn).index
                d = d[d["Kabupaten/Kota"].isin(o)]
                st.plotly_chart(px.bar(d, y="Kabupaten/Kota", x=k_, color="Kategori", orientation="h", color_discrete_map=WARNA_KAT,
                                       category_orders={"Kabupaten/Kota": list(o)[::-1]}).update_layout(
                                       height=max(420, 20 * nn), margin=dict(t=10, b=0), yaxis_title="", xaxis_title=lbl), width="stretch")

    with t4:
        st.markdown(f"**Tabel kejadian bencana** · {fmt(len(Ef))} baris sesuai filter")
        st.dataframe(Ef.drop(columns=["Bln", "Tgl"], errors="ignore"), width="stretch", hide_index=True, height=520)
        st.download_button("Unduh data kejadian (CSV)", Ef.drop(columns=["Bln", "Tgl"], errors="ignore").to_csv(index=False).encode("utf-8-sig"),
                           "Kejadian_terfilter.csv", "text/csv")

# ================================================================== EXPORT
elif menu == MENU[7]:
    K = butuh_hasil(); H = hasil_frame(K); T = K["T"]; sel = K["sel"]; kd = [f"C{j+1}" for j in range(len(sel))]
    st.subheader("Export Result")
    st.write("Unduh hasil perhitungan: peringkat akhir dan seluruh tahapan TOPSIS.")
    Hs = H.sort_values(["Peringkat", "Kode"])
    kol = ["Peringkat", "Kode", "Alternatif"] + (["Provinsi"] if "Provinsi" in H.columns else []) + [c for c in H.columns if c.startswith("Skor ")] + ["D+", "D-", "V"]
    csv = Hs[kol].round(6).to_csv(index=False).encode("utf-8-sig")
    base = H[["Kode", "Alternatif"]]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        Hs[kol].round(6).to_excel(xw, sheet_name="Peringkat", index=False)
        pd.concat([base, pd.DataFrame(K["S"], columns=kd)], axis=1).to_excel(xw, sheet_name="Matriks_Skor", index=False)
        pd.concat([base, pd.DataFrame(T["R"], columns=kd)], axis=1).to_excel(xw, sheet_name="R_Normalisasi", index=False)
        pd.concat([base, pd.DataFrame(T["Y"], columns=kd)], axis=1).to_excel(xw, sheet_name="Y_Terbobot", index=False)
        pd.DataFrame([T["pem"], K["w"], T["Ap"], T["An"]], index=["Pembagi", "Bobot", "A+", "A-"], columns=kd).to_excel(xw, sheet_name="Pembagi_Bobot_Ideal")
        pd.DataFrame({"Kode": kd, "Kriteria": sel, "Atribut": np.where(K["benefit"], "Benefit", "Cost"), "Bobot": K["w"],
                      "Batas bawah": K["th"]["Batas bawah"].values, "Batas atas": K["th"]["Batas atas"].values}).to_excel(xw, sheet_name="Kriteria", index=False)
        pd.DataFrame(K["A"], index=kd, columns=kd).to_excel(xw, sheet_name="Matriks_AHP")
    c = st.columns(3)
    c[0].download_button("⬇️ Peringkat (CSV)", csv, "Hasil_Peringkat_SPK.csv", "text/csv", width="stretch")
    c[1].download_button("⬇️ Semua tahapan (Excel)", buf.getvalue(), "Hasil_SPK_Lengkap.xlsx",
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    c[2].download_button("⬇️ Data + skor + V (CSV)", H.round(6).to_csv(index=False).encode("utf-8-sig"), "Data_dan_Hasil.csv", "text/csv", width="stretch")
    st.markdown("**Pratinjau peringkat**")
    tabel(Hs[kol].round(4), "exp")

# ================================================================== USER GUIDE
elif menu == MENU[8]:
    st.subheader("User Guide")
    st.markdown("""
**Langkah cepat**
1. **Dataset** — pilih data bawaan DIBI 2025, atau unggah CSV/XLSX sendiri (unduh template bila perlu).
2. **Kriteria** — centang kolom yang dipakai, pilih atribut *Benefit*/*Cost*, isi bobot manual, dan isi matriks perbandingan berpasangan AHP. Pastikan **CR < 0,1**.
3. **Method** — pilih *AHP-TOPSIS* atau *TOPSIS bobot manual*, lalu atur batas skor 5/3/1.
4. **Results** — baca tahapan TOPSIS langkah 0–5, contoh hitung satu alternatif, uji sensitivitas, dan kesimpulan.
5. **Visualisasi** — peta sebaran, grafik teratas, time series, agregat, dan tabel (data bawaan).
6. **Export Result** — unduh peringkat (CSV) atau seluruh tahapan (Excel).

**Tips**
- Peta: scroll untuk zoom, seret untuk menggeser, dan pilih latar *Jalan* bila perlu patokan lokasi.
- Tabel besar memiliki kolom pencarian dan pilihan halaman.
- Perubahan di Kriteria atau Method langsung memengaruhi Results, Visualisasi, dan Export.
- Atribut *Cost* membalik solusi ideal: nilai terkecil dianggap terbaik.
- Bila banyak alternatif bernilai V sama, itu wajar karena skor hanya 5, 3, atau 1.
""")

# ================================================================== ABOUT
else:
    st.subheader("About")
    st.markdown("""
**SPK Prioritas Mitigasi Bencana Hidrometeorologi** — sistem pendukung keputusan berbasis web untuk menentukan prioritas mitigasi
di 514 kabupaten/kota Indonesia menggunakan **AHP** (pembobotan kriteria) dan **TOPSIS** (pemeringkatan alternatif).

- **Penyusun:** M. Nadil Ulum An Nafis · NIM 242520090 · Teknik Informatika, Universitas Muhammadiyah Purworejo
- **Mata kuliah:** Sistem Pendukung Keputusan
- **Data kejadian:** Data Informasi Bencana Indonesia (DIBI), BNPB, tahun 2025
- **Batas wilayah:** cahyadsn/wilayah_boundaries (lisensi MIT)
- **Teknologi:** Python, Streamlit, Pandas, NumPy, SciPy, Plotly

**Kriteria bawaan:** banjir, tanah longsor, cuaca ekstrem, korban menderita/mengungsi, rumah rusak, rumah terendam (semua benefit).
Bobot AHP bawaan memiliki CR di bawah 0,1. Hasil peringkat bergantung pada kualitas dan kelengkapan data DIBI serta penilaian bobot.
""")