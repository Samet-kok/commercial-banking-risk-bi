-- Ticari Bankacılık Portföy KPI Doğrulama Sorguları (SQLite / ANSI SQL)
-- Power BI DAX ölçülerini yazdıktan sonra sonuçların doğruluğunu kontrol etmek için kullanılır.

-- 1. Toplam Kredi Hacmi ve Takipteki Kredi (NPL - 90+ Gün) Oranı
SELECT
    COUNT(Kredi_ID) AS Toplam_Kredi_Adedi,
    SUM(Kredi_Tutari_TL) AS Toplam_Kredi_Hacmi_TL,
    SUM(CASE WHEN Gecikme_Gunu >= 90 THEN Kredi_Tutari_TL ELSE 0 END) AS NPL_Hacmi_TL,
    ROUND(
        100.0 * SUM(CASE WHEN Gecikme_Gunu >= 90 THEN Kredi_Tutari_TL ELSE 0 END)
        / SUM(Kredi_Tutari_TL),
        2
    ) AS NPL_Orani_Yuzde
FROM fact_krediler;

-- 2. Bölge Bazında Kredi Hacmi ve Ortalama Net Faiz Marjı (NIM Spread %)
SELECT
    s.Bolge,
    COUNT(k.Kredi_ID) AS Kredi_Sayisi,
    SUM(k.Kredi_Tutari_TL) AS Bolge_Hacmi_TL,
    ROUND(AVG(k.Yillik_Faiz_Orani - k.Fonlama_Maliyeti_Orani), 2) AS Ort_Spread_Puan
FROM fact_krediler k
JOIN dim_subeler s ON k.Sube_Kodu = s.Sube_Kodu
GROUP BY s.Bolge
ORDER BY Bolge_Hacmi_TL DESC;
