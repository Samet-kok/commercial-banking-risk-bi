"""
Ticari Bankacılık Portföy, Kredi Riski ve Şube Kârlılık Analitiği
Sentetik Kurumsal Veri Simülasyonu ve SQLite Veri Kaynağı Oluşturucu

Gerçek bankacılık/ERP sistemlerinden dışa aktarılan ham tablolardaki tipik veri kalitesi
sorunlarını (sistem üst bilgileri, birleşik metin alanları, yazım tutarsızlıkları,
mükerrer kayıtlar ve matris formatlı hedef tabloları) simüle eder.
"""

from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "bank_core.db"


def main() -> None:
    rng = np.random.default_rng(42)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. ŞUBELER TABLOSU (subeler_raw.csv)
    # ---------------------------------------------------------
    branches_meta = [
        ("SB01", "İç Anadolu | Eskişehir Ticari Şube", "Eskişehir", "eskisehir.mudur@banka.com", 14),
        ("SB02", "İç Anadolu | Eskişehir Organize Sanayi Şube", "Eskişehir", "eskisehir.osb@banka.com", 18),
        ("SB03", "İç Anadolu | Ankara Kurumsal Şube", "Ankara", "ankara.kurumsal@banka.com", 26),
        ("SB04", "İç Anadolu | Ankara Ostim Ticari Şube", "Ankara", "ankara.ostim@banka.com", 22),
        ("SB05", "İç Anadolu | Konya Sanayi Şube", "Konya", "konya.sanayi@banka.com", 19),
        ("SB06", "İç Anadolu | Kayseri Ticari Şube", "Kayseri", "kayseri.ticari@banka.com", 16),
        ("SB07", "Marmara | İstanbul Levent Kurumsal Şube", "İstanbul", "levent.kurumsal@banka.com", 32),
        ("SB08", "Marmara | İstanbul Maslak Ticari Şube", "İstanbul", "maslak.ticari@banka.com", 28),
        ("SB09", "Marmara | İstanbul İkitelli OSB Şube", "İstanbul", "ikitelli.osb@banka.com", 24),
        ("SB10", "Marmara | İstanbul Tuzla Sanayi Şube", "İstanbul", "tuzla.sanayi@banka.com", 21),
        ("SB11", "Marmara | Kocaeli Gebze OSB Şube", "Kocaeli", "gebze.osb@banka.com", 25),
        ("SB12", "Marmara | Bursa Nilüfer Ticari Şube", "Bursa", "bursa.nilufer@banka.com", 23),
        ("SB13", "Ege | İzmir Alsancak Kurumsal Şube", "İzmir", "izmir.alsancak@banka.com", 24),
        ("SB14", "Ege | İzmir Kemalpaşa OSB Şube", "İzmir", "izmir.kemalpasa@banka.com", 18),
        ("SB15", "Ege | Manisa Organize Sanayi Şube", "Manisa", "manisa.osb@banka.com", 17),
        ("SB16", "Ege | Denizli İhracat Ticari Şube", "Denizli", "denizli.ihracat@banka.com", 16),
        ("SB17", "Akdeniz | Antalya Kurumsal Şube", "Antalya", "antalya.kurumsal@banka.com", 19),
        ("SB18", "Akdeniz | Adana Çukurova Ticari Şube", "Adana", "adana.ticari@banka.com", 17),
        ("SB19", "Akdeniz | Mersin Liman Ticari Şube", "Mersin", "mersin.liman@banka.com", 18),
        ("SB20", "Güneydoğu Anadolu | Gaziantep OSB Şube", "Gaziantep", "gaziantep.osb@banka.com", 21),
        ("SB21", "Karadeniz | Samsun Ticari Şube", "Samsun", "samsun.ticari@banka.com", 14),
        ("SB22", "Karadeniz | Trabzon Ticari Şube", "Trabzon", "trabzon.ticari@banka.com", 13),
        ("SB23", "Doğu Anadolu | Erzurum Ticari Şube", "Erzurum", "erzurum.ticari@banka.com", 11),
        ("SB24", "Doğu Anadolu | Malatya Sanayi Şube", "Malatya", "malatya.sanayi@banka.com", 12),
    ]

    df_branches_clean = pd.DataFrame(
        branches_meta,
        columns=["Sube_Kodu", "Bolge_ve_Sube", "Sehir", "Sube_Muduru_Email", "Portfoy_Yoneticisi_Sayisi"],
    )

    # ERP üst bilgi satırları ekleyerek kaydet
    subeler_csv_path = RAW_DIR / "subeler_raw.csv"
    with open(subeler_csv_path, "w", encoding="utf-8-sig", newline="") as f:
        f.write("SISTEM RAPORU: CORE BANKING SUBE TANIMLARI;;;;\n")
        f.write("VERI CEKIM TARIHI: 2026-12-29 | KAYNAK: DWH_PROD;;;;\n")
    df_branches_clean.to_csv(subeler_csv_path, mode="a", sep=";", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------
    # 2. TİCARİ MÜŞTERİLER TABLOSU (musteriler_raw.csv)
    # ---------------------------------------------------------
    n_customers = 1200
    sectors_clean = [
        "İmalat Sanayi",
        "Enerji Ve Yenilenebilir Kaynaklar",
        "Lojistik Ve Taşımacılık",
        "Perakende Ve Toptan Ticaret",
        "Teknoloji Ve Yazılım",
        "Tarım Ve Gıda İşleme",
        "İnşaat Ve Gayrimenkul",
        "Sağlık Ve Medikal",
    ]
    sector_probs = [0.24, 0.14, 0.12, 0.18, 0.09, 0.10, 0.08, 0.05]

    segments = ["Mikro KOBİ", "Orta Ölçekli KOBİ", "Ticari", "Kurumsal"]
    segment_probs = [0.30, 0.36, 0.22, 0.12]

    branch_weights = df_branches_clean["Portfoy_Yoneticisi_Sayisi"].to_numpy(dtype=float)
    branch_weights /= branch_weights.sum()

    cust_ids = [f"MST-{10001 + i}" for i in range(n_customers)]
    cust_sectors = rng.choice(sectors_clean, size=n_customers, p=sector_probs)
    cust_segments = rng.choice(segments, size=n_customers, p=segment_probs)
    cust_home_branch = rng.choice(df_branches_clean["Sube_Kodu"], size=n_customers, p=branch_weights)

    # Segmente göre gerçekçi yıllık ciro (TL) ve çalışan sayısı
    rev_map = {
        "Mikro KOBİ": (4_000_000, 18_000_000, 4, 18),
        "Orta Ölçekli KOBİ": (18_000_000, 95_000_000, 18, 85),
        "Ticari": (95_000_000, 420_000_000, 80, 320),
        "Kurumsal": (420_000_000, 1_800_000_000, 250, 1400),
    }

    revenues = []
    employees = []
    tenure_years = rng.integers(1, 19, size=n_customers)
    kredi_notu = np.clip(rng.normal(715, 95, size=n_customers).round(), 350, 950)
    dijital_aktiflik = np.clip(rng.normal(68, 20, size=n_customers).round(), 5, 100).astype(int)
    urun_sayisi = rng.choice([1, 2, 3, 4, 5, 6], size=n_customers, p=[0.14, 0.25, 0.26, 0.18, 0.11, 0.06])

    for seg in cust_segments:
        r_min, r_max, e_min, e_max = rev_map[seg]
        revenues.append(int(rng.uniform(r_min, r_max) // 10_000 * 10_000))
        employees.append(int(rng.integers(e_min, e_max + 1)))

    start_dates = pd.to_datetime("2026-12-01") - pd.to_timedelta(tenure_years * 365 + rng.integers(0, 180, n_customers), unit="D")

    df_customers_clean = pd.DataFrame({
        "Musteri_ID": cust_ids,
        "Ana_Sube_Kodu": cust_home_branch,
        "Sektor": cust_sectors,
        "Musteri_Segmenti": cust_segments,
        "Musteri_Olma_Tarihi": start_dates.strftime("%d.%m.%Y"),
        "Yillik_Ciro_TL": revenues,
        "Calisan_Sayisi": employees,
        "Findeks_Ticari_Notu": kredi_notu,
        "Aktif_Urun_Sayisi": urun_sayisi,
        "Dijital_Kullanim_Skoru": dijital_aktiflik,
    })

    def tr_lower(s: pd.Series) -> pd.Series:
        return s.str.replace("İ", "i", regex=False).str.replace("I", "ı", regex=False).str.lower()

    def tr_upper(s: pd.Series) -> pd.Series:
        return s.str.replace("i", "İ", regex=False).str.replace("ı", "I", regex=False).str.upper()

    # ERP kaynaklı ham veri anomalilerini (yazım farkı, eksik not, mükerrer kayıt) simüle et
    df_customers_raw = df_customers_clean.copy()
    dirty_idx_1 = rng.choice(n_customers, size=180, replace=False)
    dirty_idx_2 = rng.choice(n_customers, size=150, replace=False)
    df_customers_raw.loc[dirty_idx_1, "Sektor"] = "  " + tr_lower(df_customers_raw.loc[dirty_idx_1, "Sektor"]) + " "
    df_customers_raw.loc[dirty_idx_2, "Sektor"] = tr_upper(df_customers_raw.loc[dirty_idx_2, "Sektor"]) + "   "

    # %4 oranında boş (null) Findeks notu
    null_score_idx = rng.choice(n_customers, size=48, replace=False)
    df_customers_raw["Findeks_Ticari_Notu"] = df_customers_raw["Findeks_Ticari_Notu"].astype("Int64")
    df_customers_raw.loc[null_score_idx, "Findeks_Ticari_Notu"] = pd.NA

    # 22 adet mükerrer (duplicate) müşteri satırı ekle
    dup_rows = df_customers_raw.sample(22, random_state=7)
    df_customers_raw = pd.concat([df_customers_raw, dup_rows], ignore_index=True)

    df_customers_raw.to_csv(RAW_DIR / "musteriler_raw.csv", sep=";", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------
    # 3. KREDİ PORTFÖYÜ TABLOSU (kredi_portfoyu_raw.csv)
    # 2024-01-01 ile 2026-12-20 arası 4.800 ticari kredi sözleşmesi
    # ---------------------------------------------------------
    n_loans = 4800
    product_types = [
        "İşletme Sermayesi Kredisi",
        "Yatırım Ve Makine Kredisi",
        "İhracat Taahhütlü Kredi",
        "Spot Ticari Kredi",
        "Yeşil Enerji Dönüşüm Kredisi",
        "Tedarik Zinciri Finansmanı",
    ]
    product_probs = [0.34, 0.20, 0.16, 0.14, 0.08, 0.08]

    sampled_cust_idx = rng.integers(0, n_customers, size=n_loans)
    loan_cust_ids = [cust_ids[i] for i in sampled_cust_idx]
    loan_branches = [cust_home_branch[i] for i in sampled_cust_idx]
    loan_segments = [cust_segments[i] for i in sampled_cust_idx]
    loan_revs = np.array([revenues[i] for i in sampled_cust_idx], dtype=float)
    loan_scores = np.array([kredi_notu[i] for i in sampled_cust_idx], dtype=float)
    loan_sectors = [cust_sectors[i] for i in sampled_cust_idx]

    # Büyüyen portföy trendi (2024 -> 2025 -> 2026 YoY anlamlı çıksın)
    year_choices = rng.choice([2024, 2025, 2026], size=n_loans, p=[0.27, 0.34, 0.39])
    month_choices = rng.choice(
        np.arange(1, 13),
        size=n_loans,
        p=[0.07, 0.07, 0.085, 0.08, 0.085, 0.085, 0.075, 0.07, 0.09, 0.095, 0.095, 0.10],
    )
    day_choices = rng.integers(1, 28, size=n_loans)
    disb_dates = pd.to_datetime(
        {"year": year_choices, "month": month_choices, "day": day_choices}
    )

    products = rng.choice(product_types, size=n_loans, p=product_probs)
    vade_ay = rng.choice([6, 12, 18, 24, 36, 48, 60], size=n_loans, p=[0.10, 0.28, 0.16, 0.22, 0.14, 0.06, 0.04])

    # Kredi tutarı müşteri cirosunun %4 - %22'si bandında, anlamlı dağılım
    raw_amounts = loan_revs * rng.uniform(0.03, 0.16, size=n_loans)
    loan_amounts = np.clip((raw_amounts // 25_000) * 25_000, 250_000, 120_000_000).astype(np.int64)

    # Faiz oranı ve fonlama maliyeti (Yıllık % olarak; örn 42,50 -> tr-TR uyumlu)
    # Kredi notu düşük olana risk primi eklenir
    base_funding = np.where(year_choices == 2024, 36.0, np.where(year_choices == 2025, 38.5, 34.0))
    funding_rate = np.round(base_funding + rng.normal(0, 1.1, size=n_loans), 2)
    risk_spread = np.clip((850 - loan_scores) / 65.0 + rng.normal(2.2, 0.9, size=n_loans), 1.5, 11.5)
    # Yeşil enerji ve ihracat kredilerinde uygun spread
    discount = np.where(np.isin(products, ["İhracat Taahhütlü Kredi", "Yeşil Enerji Dönüşüm Kredisi"]), -1.8, 0.0)
    interest_rate = np.round(funding_rate + risk_spread + discount, 2)

    collateral_ratio = np.clip(np.round(rng.normal(1.15, 0.28, size=n_loans), 2), 0.40, 2.00)

    # Gecikme günü ve NPL (Takipteki Kredi) gerçekçi istatistiksel ilişkiyle üretilir
    sector_risk_bonus = np.array([
        0.55 if s == "İnşaat Ve Gayrimenkul"
        else 0.25 if s == "Perakende Ve Toptan Ticaret"
        else -0.35 if s in ["Teknoloji Ve Yazılım", "Sağlık Ve Medikal"]
        else 0.0
        for s in loan_sectors
    ])
    debt_to_rev = loan_amounts / loan_revs
    latent_risk = (
        -3.1
        + (720 - loan_scores) / 95.0
        + debt_to_rev * 6.5
        - (collateral_ratio - 1.0) * 1.1
        + sector_risk_bonus
        + rng.normal(0, 0.75, size=n_loans)
    )
    prob_trouble = 1 / (1 + np.exp(-latent_risk))

    u = rng.random(n_loans)
    gecikme_gunu = np.zeros(n_loans, dtype=int)
    npl_mask = u < (prob_trouble * 0.26)
    stage2_mask = (~npl_mask) & (u < (prob_trouble * 0.58))
    early_mask = (~npl_mask) & (~stage2_mask) & (u < (prob_trouble * 0.95))

    gecikme_gunu[early_mask] = rng.integers(1, 31, size=early_mask.sum())
    gecikme_gunu[stage2_mask] = rng.integers(31, 90, size=stage2_mask.sum())
    gecikme_gunu[npl_mask] = rng.integers(90, 240, size=npl_mask.sum())

    kredi_durumu = np.where(
        gecikme_gunu >= 90,
        "Takip (NPL)",
        np.where(gecikme_gunu >= 31, "Yakın İzleme", "Aktif"),
    )

    df_loans_clean = pd.DataFrame({
        "Kredi_ID": [f"KRD-{200001 + i}" for i in range(n_loans)],
        "Musteri_ID": loan_cust_ids,
        "Sube_Kodu": loan_branches,
        "Urun_Tipi": products,
        "Kullandirim_Tarihi": disb_dates.dt.strftime("%d.%m.%Y"),
        "Vade_Ay": vade_ay,
        "Kredi_Tutari_TL": loan_amounts,
        "Yillik_Faiz_Orani": interest_rate,
        "Fonlama_Maliyeti_Orani": funding_rate,
        "Teminat_Karsilama_Orani": collateral_ratio,
        "Gecikme_Gunu": gecikme_gunu,
        "Kredi_Durumu": kredi_durumu,
    })

    # Kaynak sistemde kalmış test kayıtlarını simüle et
    test_rows = pd.DataFrame({
        "Kredi_ID": [f"KRD-TEST-{i}" for i in range(1, 7)],
        "Musteri_ID": ["TEST-999"] * 6,
        "Sube_Kodu": ["SB01", "SB03", "SB07", "SB01", "SB12", "SB08"],
        "Urun_Tipi": ["Spot Ticari Kredi"] * 6,
        "Kullandirim_Tarihi": ["15.06.2026"] * 6,
        "Vade_Ay": [12] * 6,
        "Kredi_Tutari_TL": [999_999_999] * 6,  # Temizlenmezse toplam hacmi bozacak tuzak!
        "Yillik_Faiz_Orani": [0.01] * 6,
        "Fonlama_Maliyeti_Orani": [0.01] * 6,
        "Teminat_Karsilama_Orani": [1.0] * 6,
        "Gecikme_Gunu": [0] * 6,
        "Kredi_Durumu": ["TEST_KAYDI"] * 6,
    })

    df_loans_raw = pd.concat([df_loans_clean, test_rows], ignore_index=True)
    # Ondalık ayırıcı tr-TR ile doğrudan uyumlu olsun (virgül)
    df_loans_raw.to_csv(
        RAW_DIR / "kredi_portfoyu_raw.csv",
        sep=";",
        decimal=",",
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------------------------------------------------
    # 4. AYLIK ŞUBE HEDEFLERİ TABLOSU (sube_hedefleri_raw.csv)
    # ---------------------------------------------------------
    df_loans_tmp = df_loans_clean.copy()
    df_loans_tmp["dt"] = pd.to_datetime(df_loans_tmp["Kullandirim_Tarihi"], format="%d.%m.%Y")
    df_loans_tmp["ym"] = df_loans_tmp["dt"].dt.strftime("%Y-%m")

    months_25_26 = pd.date_range("2025-01-01", "2026-12-01", freq="MS").strftime("%Y-%m").tolist()
    actual_monthly = (
        df_loans_tmp[df_loans_tmp["ym"].isin(months_25_26)]
        .groupby(["Sube_Kodu", "ym"])["Kredi_Tutari_TL"]
        .sum()
        .unstack(fill_value=0)
    )

    target_records = []
    for _, b_row in df_branches_clean.iterrows():
        sb = b_row["Sube_Kodu"]
        rec = {"Sube_Kodu": sb}
        base_branch_monthly = int(b_row["Portfoy_Yoneticisi_Sayisi"] * 9_500_000)
        for m in months_25_26:
            act = actual_monthly.loc[sb, m] if (sb in actual_monthly.index and m in actual_monthly.columns) else base_branch_monthly
            base_val = max(act, base_branch_monthly * 0.65)
            # Bazı şubeler hedefi aşsın (%105-120), bazıları geride kalsın (%80-95)
            mult = rng.uniform(0.84, 1.18)
            rec[f"01.{m[5:7]}.{m[:4]}"] = int((base_val * mult) // 100_000 * 100_000)
        target_records.append(rec)

    df_targets_wide = pd.DataFrame(target_records)
    df_targets_wide.to_csv(RAW_DIR / "sube_hedefleri_raw.csv", sep=";", index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------
    # 5. KURUMSAL SQLITE VERİTABANI (data/bank_core.db)
    # Python ML scripti ve SQL doğrulama sorguları için temiz çekirdek tablolar
    # ---------------------------------------------------------
    if DB_PATH.exists():
        DB_PATH.unlink()
    with sqlite3.connect(DB_PATH) as conn:
        df_branches_clean.assign(
            Bolge=df_branches_clean["Bolge_ve_Sube"].str.split(" | ", regex=False).str[0],
            Sube_Adi=df_branches_clean["Bolge_ve_Sube"].str.split(" | ", regex=False).str[1],
        ).drop(columns=["Bolge_ve_Sube"]).to_sql("dim_subeler", conn, index=False)

        df_customers_clean.to_sql("dim_musteriler", conn, index=False)
        df_loans_clean.to_sql("fact_krediler", conn, index=False)

    print(f"[OK] subeler_raw.csv        -> {len(df_branches_clean)} sube (+2 ERP ust bilgi satiri)")
    print(f"[OK] musteriler_raw.csv     -> {len(df_customers_raw)} satir (1200 tekil + 22 mukerrer)")
    print(f"[OK] kredi_portfoyu_raw.csv -> {len(df_loans_raw)} satir (4800 gercek + 6 TEST-999 kaydi)")
    print(f"[OK] sube_hedefleri_raw.csv -> {df_targets_wide.shape[0]} sube x {df_targets_wide.shape[1]-1} ay (Wide Format)")
    print(f"[OK] SQLite Veritabani      -> {DB_PATH}")


if __name__ == "__main__":
    main()
