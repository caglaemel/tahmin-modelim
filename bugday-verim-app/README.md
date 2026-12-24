# Buğday verim düzeyi sınıflandırma uygulaması

İl, yıl ve 108 aylık meteorolojik özellikle ilin buğday verim düzeyini (düşük / orta / yüksek ya da yüksek / diğer) sınıflandırır.

- Çalıştırma: `pip install -r requirements.txt` ardından `streamlit run app.py`
- Seçilen modeller: RobustScaler + LLE + KNN (üç sınıflı ve iki sınıflı); yılsız modeller yalnızca karşılaştırma olarak gösterilir.
- "Değerlendirme modeli" 2004–2021 ile eğitilmiştir; 2022–2025 bağımsız testtir. "Nihai model" tüm veriyle (2004–2025) eğitilmiştir, tarihsel yıllarda iyimser sonuç verir.
- Yalnızca eğitimdeki 79 il için geçerlidir. Retrospektif sınıflandırmadır, hasat öncesi tahmin değildir.
- Python 3.12, scikit-learn 1.9.1.
