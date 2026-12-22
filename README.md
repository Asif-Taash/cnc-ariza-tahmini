# CNC Makine Arıza Tahmini (AI4I 2020)

Makine Öğrenmesi dersi dönem projesi. Makinenin 6 değerine bakarak arıza olup
olmayacağını tahmin ediyoruz.

Ekip: Asif Taash (Lojistik Regresyon, SVM), Abdurrahman El Şavvaf
(HistGradientBoosting, MLP)

## Veri

AI4I 2020 (UCI). 10.000 kayıt, sadece %3,4'ü arıza. Veri `data/raw/ai4i2020.csv`
içinde.

## Sonuçlar (test verisi)

| Model | Seçilen koşul | F1 | Accuracy |
|---|---|---|---|
| Lojistik Regresyon | Fiziksel + SMOTE | 0,457 | 0,966 |
| SVM | Fiziksel + SMOTE | 0,725 | 0,981 |
| HistGradientBoosting | Fiziksel + SMOTE | 0,905 | 0,994 |
| MLP | Fiziksel + SMOTE | 0,745 | 0,982 |
| Hep "normal" diyen model | - | 0 | 0,966 |

Bütün adımlar, sonuçlar ve yorumlar `proje.ipynb` içinde. Notebook çıktılarıyla
kayıtlı, yani çalıştırmadan da okunabilir.

## Çalıştırma

Python 3.10 veya üstü gerekir.

```bash
git clone https://github.com/Asif-Taash/cnc-ariza-tahmini.git
cd cnc-ariza-tahmini
python -m venv .venv
```

Ortamı açın:

- Windows: `.venv\Scripts\activate`
- Linux / Mac: `source .venv/bin/activate`

Kütüphaneleri kurun:

```bash
pip install -r requirements.txt notebook
```

Sonra:

```bash
jupyter notebook proje.ipynb   # notebook (Run All yaklaşık 15 dakika)
python -m pytest               # testler
streamlit run src/app.py       # arayüz
```

Eğitilmiş modeller ve grafikler `artifacts/` klasöründe hazır. Modelleri yeniden
eğitmek için (yaklaşık 10 dakika):

```bash
python -m src.run_pipeline
```

Arayüz model dosyalarını açamazsa (farklı scikit-learn sürümü), bu komutu bir kez
çalıştırmak yeterli.

## Docker ile

```bash
docker compose build
docker compose run --rm ml-app python -m pytest
docker compose up ml-ui        # arayüz: http://localhost:8501
```
