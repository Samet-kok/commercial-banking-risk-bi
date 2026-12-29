"""
Ticari Müşteri Temerrüt Olasılığı (PD) ve Müşteri Kaybı (Churn) Tahmin Modeli
SQLite veritabanından müşteri + kredi geçmişi özelliklerini (Feature Engineering) çeker,
5-Fold Stratified Cross-Validation ile LightGBM modellerini eğitir ve Power BI'ın
tüketeceği `ml_musteri_risk_skorlari.csv` dosyasını üretir.
"""

from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "bank_core.db"
ML_OUT_DIR = BASE_DIR / "data" / "ml_output"


def build_features_from_sql() -> pd.DataFrame:
    query = """
    SELECT
        m.Musteri_ID,
        m.Sektor,
        m.Musteri_Segmenti,
        m.Yillik_Ciro_TL,
        m.Calisan_Sayisi,
        m.Findeks_Ticari_Notu,
        m.Aktif_Urun_Sayisi,
        m.Dijital_Kullanim_Skoru,
        COUNT(k.Kredi_ID) AS Toplam_Kredi_Adedi,
        COALESCE(SUM(k.Kredi_Tutari_TL), 0) AS Toplam_Kredi_Hacmi_TL,
        COALESCE(AVG(k.Yillik_Faiz_Orani - k.Fonlama_Maliyeti_Orani), 0) AS Ort_Faiz_Marji,
        COALESCE(AVG(k.Teminat_Karsilama_Orani), 1.0) AS Ort_Teminat_Orani,
        COALESCE(MAX(k.Gecikme_Gunu), 0) AS Maks_Gecikme_Gunu,
        COALESCE(AVG(k.Gecikme_Gunu), 0) AS Ort_Gecikme_Gunu
    FROM dim_musteriler m
    LEFT JOIN fact_krediler k ON m.Musteri_ID = k.Musteri_ID
    GROUP BY
        m.Musteri_ID, m.Sektor, m.Musteri_Segmenti,
        m.Yillik_Ciro_TL, m.Calisan_Sayisi, m.Findeks_Ticari_Notu,
        m.Aktif_Urun_Sayisi, m.Dijital_Kullanim_Skoru
    """
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn)

    df["Borc_Ciro_Orani"] = df["Toplam_Kredi_Hacmi_TL"] / df["Yillik_Ciro_TL"].clip(lower=1)
    df["Calisan_Basina_Ciro"] = df["Yillik_Ciro_TL"] / df["Calisan_Sayisi"].clip(lower=1)
    return df


def main() -> None:
    rng = np.random.default_rng(2026)
    ML_OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_features_from_sql()

    # Gerçekçi Temerrüt (Default) ve Churn hedef etiketleri (eğitim + OOF olasılık tahmini)
    # Risk sürücüleri: kredi notu, borç/ciro kaldıracı, geçmiş gecikme ve teminat
    risk_score = (
        (710 - df["Findeks_Ticari_Notu"]) / 80.0
        + df["Borc_Ciro_Orani"].clip(upper=1.5) * 1.6
        + (df["Maks_Gecikme_Gunu"] > 30).astype(float) * 1.65
        - (df["Ort_Teminat_Orani"] - 1.0) * 1.15
    )
    # Sabit terim, portföyün yıllık ortalama temerrüt oranı ticari bankacılık
    # gerçeklerine (~%4) denk gelecek şekilde kalibre edilir (ikili arama)
    target_default_rate = 0.04
    lo, hi = -15.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(mid + risk_score)))).mean() > target_default_rate:
            hi = mid
        else:
            lo = mid
    default_logit = (lo + hi) / 2 + risk_score
    p_default_true = 1 / (1 + np.exp(-default_logit))
    y_default = (rng.random(len(df)) < p_default_true).astype(int)

    churn_logit = (
        -1.55
        - (df["Aktif_Urun_Sayisi"] - 2.5) * 0.62
        - (df["Dijital_Kullanim_Skoru"] - 65) / 22.0
        + (df["Ort_Faiz_Marji"] - 3.5) * 0.35
        + (df["Toplam_Kredi_Adedi"] <= 1).astype(float) * 0.75
    )
    p_churn_true = 1 / (1 + np.exp(-churn_logit))
    y_churn = (rng.random(len(df)) < p_churn_true).astype(int)

    cat_cols = ["Sektor", "Musteri_Segmenti"]
    num_cols = [
        "Yillik_Ciro_TL",
        "Calisan_Sayisi",
        "Findeks_Ticari_Notu",
        "Aktif_Urun_Sayisi",
        "Dijital_Kullanim_Skoru",
        "Toplam_Kredi_Adedi",
        "Toplam_Kredi_Hacmi_TL",
        "Ort_Faiz_Marji",
        "Ort_Teminat_Orani",
        "Ort_Gecikme_Gunu",
        "Borc_Ciro_Orani",
        "Calisan_Basina_Ciro",
    ]

    X = pd.get_dummies(df[cat_cols + num_cols], columns=cat_cols, drop_first=False)
    # LightGBM sütun isimlerindeki özel karakterleri temizle
    X.columns = [c.replace(" ", "_").replace("/", "_") for c in X.columns]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_pd = np.zeros(len(df))
    oof_churn = np.zeros(len(df))

    for train_idx, val_idx in skf.split(X, y_default):
        clf_pd = LGBMClassifier(
            n_estimators=160,
            learning_rate=0.04,
            max_depth=4,
            num_leaves=15,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbose=-1,
        )
        clf_pd.fit(X.iloc[train_idx], y_default.iloc[train_idx])
        oof_pd[val_idx] = clf_pd.predict_proba(X.iloc[val_idx])[:, 1]

    for train_idx, val_idx in skf.split(X, y_churn):
        clf_ch = LGBMClassifier(
            n_estimators=160,
            learning_rate=0.04,
            max_depth=4,
            num_leaves=15,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbose=-1,
        )
        clf_ch.fit(X.iloc[train_idx], y_churn.iloc[train_idx])
        oof_churn[val_idx] = clf_ch.predict_proba(X.iloc[val_idx])[:, 1]

    pd_auc = roc_auc_score(y_default, oof_pd)
    pd_brier = brier_score_loss(y_default, oof_pd)
    ch_auc = roc_auc_score(y_churn, oof_churn)

    # Teminat oranına göre Temerrüt Halinde Kayıp Oranı (LGD - Loss Given Default)
    # Basel bankacılık formülü: Beklenen Kayıp (EL) = EAD * PD * LGD
    lgd = np.clip(0.72 - (df["Ort_Teminat_Orani"] - 0.8) * 0.32, 0.15, 0.75)

    risk_segmenti = np.where(
        oof_pd >= 0.15,
        "Kritik Risk (Aksiyon Gerekli)",
        np.where(
            oof_pd >= 0.07,
            "Yüksek Risk",
            np.where(oof_pd >= 0.03, "Orta Risk", "Düşük Risk (Güvenli)"),
        ),
    )

    # Açıklanabilir AI (XAI) tarzı baskın risk faktörü etiketi
    ana_neden = np.select(
        [
            df["Maks_Gecikme_Gunu"] >= 31,
            df["Borc_Ciro_Orani"] >= 0.30,
            df["Findeks_Ticari_Notu"] < 630,
            df["Ort_Teminat_Orani"] < 0.90,
        ],
        [
            "Geçmiş Ödeme Gecikmesi",
            "Yüksek Borç / Ciro Kaldıracı",
            "Düşük Kredi Kayıt Notu",
            "Düşük Teminat Karşılama",
        ],
        default="Dengeli Finansal Profil",
    )

    out_df = pd.DataFrame({
        "Musteri_ID": df["Musteri_ID"],
        "Temerrut_Olasiligi_PD": np.round(oof_pd, 4),
        "Temerrut_Kayip_Orani_LGD": np.round(lgd, 4),
        "Churn_Olasiligi": np.round(oof_churn, 4),
        "ML_Risk_Segmenti": risk_segmenti,
        "Baskin_Risk_Faktoru": ana_neden,
    })

    out_path = ML_OUT_DIR / "ml_musteri_risk_skorlari.csv"
    out_df.to_csv(out_path, sep=";", decimal=",", index=False, encoding="utf-8-sig")

    print(f"[LightGBM 5-Fold CV] Credit Default (PD) ROC-AUC : {pd_auc:.4f} | Brier: {pd_brier:.4f}")
    print(f"[Kalibrasyon] Gerçekleşen temerrüt oranı: {y_default.mean():.2%} | Ortalama tahmini PD: {oof_pd.mean():.2%}")
    print(f"[Segmentler] {pd.Series(risk_segmenti).value_counts().to_dict()}")
    print(f"[LightGBM 5-Fold CV] Client Churn ROC-AUC        : {ch_auc:.4f}")
    print(f"[OK] ML Skor Tablosu Kaydedildi -> {out_path} ({len(out_df)} musteri)")


if __name__ == "__main__":
    main()
