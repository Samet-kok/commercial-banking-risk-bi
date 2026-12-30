# Ticari Bankacılık Kredi Riski, Müşteri Kaybı (Churn) ve Şube Kârlılık Simülatörü
**End-to-End Predictive Business Intelligence (`SQL` + `Python LightGBM` + `Power BI .pbip`)**

![Yönetici Özeti](assets/screenshots/01_yonetici_ozeti.png)

## 1. İş Problemi (Business Problem)
Ticari bankacılıkta kredi portföyünü yalnızca toplam kullandırım hacmiyle ölçmek yanıltıcıdır: yüksek faiz marjıyla kullandırılan bir kredi, temerrüt olasılığı (**Probability of Default - PD**) yüksekse bankaya kâr yerine sermaye kaybı yazar.

Bu projede; **24 ticari şube**, **1.200 KOBİ/Kurumsal müşteri** ve **4.800 ticari kredi sözleşmesi (~86,27 Milyar TL hacim)** üzerinden:
1. Geçmiş portföy performansı, **BDDK gecikme sınıfları (NPL)** ve aylık şube hedef gerçekleşmeleri,
2. **Python (`LightGBM` - 5-Fold Stratified CV)** ile tahminlenen müşteri bazlı **Temerrüt Olasılığı (`PD`)** ve **Müşteri Terk (`Churn`)** skorları,
3. **Basel III Beklenen Kredi Kaybı (`Expected Loss = EAD × PD × LGD`)** ve **Makroekonomik Stres Testi (What-If Simülasyonu)**

tek bir interaktif **Power BI Karar Destek Platformunda** birleştirilmiştir.

---

## 2. Uçtan Uca Mimari (Architecture)

```text
[ Ham ERP CSV & SQLite (bank_core.db) ]
         │
         ├──▶ Python ML Pipeline (src/train_risk_model.py)
         │      └── 5-Fold Stratified CV LightGBM (PD ROC-AUC: 0.81 | Churn ROC-AUC: 0.76)
         │      └── Çıktı: data/ml_output/ml_musteri_risk_skorlari.csv
         │
         └──▶ Power Query (ETL)
                ├── ERP üst bilgi temizliği, metin standartlaştırma, medyan imputasyonu
                ├── Canlıda unutulan TEST kayıtlarının ayıklanması & BDDK risk gruplaması
                └── Aylık matris hedeflerin Unpivot dönüşümü
                       │
                       ▼
         [ Power BI Multi-Fact Star Schema (.pbip / TMDL) ]
                ├── Conformed Dimensions: Dim_Tarih, Dim_Subeler, Dim_Musteriler, Dim_ML_Risk
                ├── Fact Tables: Fact_Krediler (4.800 sözleşme), Fact_Hedefler (576 şube-ay)
                ├── İleri DAX: Time Intelligence (YoY, 3M Rolling), Basel III EL, RAROC, SVG Bar
                ├── Karar Destek: What-If Stres Testi Parametreleri & Field Parameters
                └── Güvenlik: Şube Müdürü Bazlı Row-Level Security (USERPRINCIPALNAME)
```

---

## 3. Veri Modeli (Multi-Fact Star Schema)
İki ayrı olgu tablosu (`Fact_Krediler` ve `Fact_Hedefler`) doğrudan birbirine bağlanmak yerine (`Many-to-Many` tuzağını önlemek için) ortak boyut tabloları olan **`Dim_Tarih`** ve **`Dim_Subeler`** üzerinden tek yönlü (`1:*`) filtrelenmiştir.

---

## 4. Öne Çıkan Finansal ve İstatistiksel DAX Ölçüleri

* **Ağırlıklı Yıllık Net Faiz Geliri (NII):**
  ```dax
  Yillik Net Faiz Geliri (NII) =
  SUMX (
      Fact_Krediler,
      Fact_Krediler[Kredi_Tutari_TL]
          * ( ( Fact_Krediler[Yillik_Faiz_Orani] - Fact_Krediler[Fonlama_Maliyeti_Orani] ) / 100 )
  )
  ```
* **Basel III Beklenen Kredi Kaybı (`Expected Credit Loss`):**
  ```dax
  Beklenen Kredi Kaybi (EL) =
  SUMX (
      Fact_Krediler,
      Fact_Krediler[Kredi_Tutari_TL]
          * RELATED ( Dim_ML_Risk[Temerrut_Olasiligi_PD] )
          * RELATED ( Dim_ML_Risk[Temerrut_Kayip_Orani_LGD] )
  )
  ```
* **Makroekonomik Stres Testi Simülasyonu (`What-If`):** Fonlama maliyeti şoku (puan) ve PD artış çarpanı (%) parametrelerine göre bankanın riske göre düzeltilmiş net kârını anlık yeniden hesaplar.

---

## 5. Rapor Sayfaları ve Analitik Bulgular

| Yönetici Özeti | Risk ve Stres Simülatörü |
| :---: | :---: |
| ![Yönetici Özeti](assets/screenshots/01_yonetici_ozeti.png) | ![Risk ve Stres Simülatörü](assets/screenshots/02_risk_stres_simulatoru.png) |

| Müşteri Risk ve Kredi Detay Karnesi (`Drill-through`) |
| :---: |
| ![Müşteri Risk Karnesi](assets/screenshots/03_musteri_risk_karnesi.png) |

* **Sayfa 1 — Yönetici Özeti (`Executive Summary`):**
  * Toplam **86,27 Milyar TL** kredi hacmi, **%2,96** yasal takipteki kredi oranı (`NPL - 90+ Gün`), yıllık büyüme (`YoY %`) ve aylık şube hedef gerçekleşme performansı izlenir.
  * `Field Parameters` ile bölge ve şube sıralamaları tek tıkla *Kredi Hacmi*, *Yıllık Net Faiz Geliri (NII)*, *Beklenen Kredi Kaybı (EL)* ve *Riske Göre Düzeltilmiş Net Kâr* metrikleri arasında dinamik olarak değiştirilebilir; şube çubuklarının üzerine gelindiğinde özel `Tooltip` sayfası üzerinden ürün kırılımı açılır.
* **Sayfa 2 — LightGBM Risk Modeli ve Stres Testi Simülatörü:**
  * `What-If` parametre kaydırıcıları ile ekonomik daralma senaryolarında temerrüt olasılığı şoku (`PD +%`) ve fonlama maliyeti artışı (`+Puan`) simüle edilerek bankanın net kâr duyarlılığı test edilir.
  * Sektörel *Risk (`PD %`) vs Getiri (`NIM %`)* dağılım grafiği ile yüksek risk taşıyıp düşük marjla fiyatlanan segmentler tespit edilir; müşteri aksiyon listesinde dinamik **SVG risk çubukları** yer alır.
* **Sayfa 3 — Müşteri Risk Karnesi (`Drill-through`) & Güvenlik (`RLS`):**
  * Aksiyon listesindeki herhangi bir ticari müşteriye sağ tıklanarak tekil firma cirosu, Findeks ticari kredi notu, `LightGBM` temerrüt olasılığı ve tüm kredi sözleşmelerinin detay karnesine inilir.
  * `Sube_Muduru_RLS` rolü (`USERPRINCIPALNAME()`) ile her şube müdürünün yalnızca kendi şubesine bağlı portföyü görüntülemesi sağlanır.

---

## 6. Kurulum ve Çalıştırma

```bash
# 1. Ham verileri ve SQLite veritabanını üret
python src/generate_raw_data.py

# 2. LightGBM 5-Fold CV risk modellerini eğit ve skorları dışa aktar
python src/train_risk_model.py

# 3. Power BI projesini aç
# powerbi/Ticari_Portfoy_Risk_Analitigi.pbip dosyasını Power BI Desktop ile açın.
```

---

**Geliştirici:** Samet KÖK — İstatistikçi | Veri Analisti  
[LinkedIn](https://linkedin.com/in/sametkok) | [GitHub](https://github.com/Samet-kok)
