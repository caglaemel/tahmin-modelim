import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import common  # noqa: F401  (Autoencoder dönüştürücüsünün joblib ile yüklenebilmesi için)

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
TEST_START = 2022
INFO = {'3class': {'f1': 0.5679012345679012, 'lo': 0.5079942098476314, 'hi': 0.6268770347259748, 'auc': 0.7588709411566711, 'rule': 0.5527273707239752, 'chance': 0.3160550393620005, 'met': 0.5011716678383346, 'yilsiz': 0.5524939057624799}, '2class': {'f1': 0.7710421446685183, 'lo': 0.7214165992613866, 'hi': 0.8148013313277305, 'auc': 0.8468132836598166, 'rule': 0.7297391985326698, 'chance': 0.4835435806222015, 'met': 0.6960929673412142, 'yilsiz': 0.7675323235682397}}
SEL = {'3class': {'rep': 'LLE', 'model': 'KNN', 'scaler': 'robust'}, '2class': {'rep': 'LLE', 'model': 'KNN', 'scaler': 'robust'}}
TR = {"3class": "Üç sınıflı (düşük / orta / yüksek)", "2class": "İki sınıflı (yüksek / diğer)"}
FILES = {"3class": "3_sinifli", "2class": "2_sinifli"}

st.set_page_config(page_title="İl Bazında Buğday Verim Düzeyi Sınıflandırması", page_icon="🌾", layout="wide")
st.title("🌾 İl Bazında Buğday Verim Düzeyi Sınıflandırması")
st.caption("Aylık meteorolojik değişkenler ve il bilgisiyle il-yıl düzeyinde verim sınıfı değerlendirmesi")
st.warning("12 ayın tamamına ait gerçekleşmiş meteoroloji kullanıldığı için bu uygulama hasat öncesi erken tahmin değil, tarihsel (retrospektif) sınıflandırma aracıdır. "
           "Model yalnızca eğitimde görülen 79 il için tasarlanmıştır.")


@st.cache_resource
def load(task, version):
    return joblib.load(BASE / f"{'final' if version == 'final' else 'eval'}_model_{FILES[task]}.joblib")


@st.cache_data
def history():
    return pd.read_csv(BASE / "uygulama_tarihsel_veri.csv")


hist = history()
st.sidebar.header("Model")
task = st.sidebar.radio("Hedef", list(TR.keys()), format_func=lambda k: TR[k])
ver_label = st.sidebar.radio("Model sürümü", ["Nihai model (2004–2025 verisiyle eğitildi)", "Değerlendirme modeli (2004–2021; 2022–2025 bağımsız test)"],
                             help="Nihai model, model seçimi bittikten sonra tüm veriyle yeniden eğitilmiştir (dağıtım sürümü). Değerlendirme modeli 2022–2025 yıllarını görmediği için "
                                  "bu yıllardaki sonuçlar bağımsız başarıyı yansıtır.")
version = "final" if ver_label.startswith("Nihai") else "eval"
model = load(task, version)
train_end = 2025 if version == "final" else 2021
i = INFO[task]
s = SEL[task]
SCN = {"standard": "StandardScaler", "robust": "RobustScaler", "minmax": "MinMaxScaler"}
st.sidebar.info(f"Seçilen model: {model['rep']} + {model['model']} ({SCN[s['scaler']]}; girdi: il + yıl + 108 meteorolojik özellik).\n\n"
                f"Bağımsız test Macro-F1 = {i['f1']:.3f} (%95 GA {i['lo']:.2f}–{i['hi']:.2f}), AUC = {i['auc']:.2f}.\n\n"
                f"Karşılaştırma: şans düzeyi {i['chance']:.2f}; yalnızca meteoroloji {i['met']:.2f}; yıl girdisiz en iyi model {i['yilsiz']:.2f}; il geçmişi kuralı {i['rule']:.2f}.")
st.sidebar.caption("Performans tahmini her iki sürüm için de değerlendirme modelinin 2022–2025 test sonucudur.")

th = model["thresholds"]
def true_class(y):
    if len(th) == 2:
        return "Düşük" if y <= th[0] else ("Orta" if y <= th[1] else "Yüksek")
    return "Yüksek" if y > th[0] else "Diğer"

def il_rule(il):
    d = hist[(hist["İl"] == il) & (hist["Yıl"] <= train_end)]
    return pd.Series([true_class(v) for v in d["Toplam_Verim"]]).value_counts().idxmax()

mode = st.radio("Girdi biçimi", ["Tarihsel veri setinden il-yıl seç", "CSV dosyası yükle"], horizontal=True)
actual = None
if mode.startswith("Tarihsel"):
    c1, c2 = st.columns(2)
    with c1:
        il = st.selectbox("İl", sorted(hist["İl"].unique()), index=sorted(hist["İl"].unique()).index("Konya"))
    with c2:
        year = st.selectbox("Yıl", sorted(hist["Yıl"].unique()), index=len(hist["Yıl"].unique()) - 1)
    row = hist[(hist["İl"] == il) & (hist["Yıl"] == year)].iloc[[0]]
    actual = float(row["Toplam_Verim"].iloc[0])
    if year <= train_end:
        st.error("Seçilen yıl bu model sürümünün EĞİTİM verisindedir; sonuç bağımsız bir başarı kanıtı değildir (bağımsız sonuç için “Değerlendirme modeli” ve 2022–2025 yıllarını seçin).")
    with st.expander("Kullanılan 108 aylık meteorolojik girdi"):
        st.dataframe(row[[c for c in hist.columns if "_Ay" in c]].T.rename(columns={row.index[0]: "Değer"}))
else:
    up = st.file_uploader("İl, Yıl sütunları ve 108 aylık özelliği içeren CSV", type=["csv"])
    st.caption("Şablon: uygulama_girdi_sablonu.csv. Her satır bir il-yıl kaydıdır; 'İl' ve 'Yıl' sütunları zorunludur.")
    if up is None:
        st.stop()
    row = pd.read_csv(up)
    il = None

missing = [c for c in model["features"] if c not in row.columns]
if missing:
    st.error(f"Eksik sütunlar: {missing[:10]} (toplam {len(missing)})")
    st.stop()
known = set(hist["İl"].unique())
if (~row["İl"].isin(known)).any():
    st.error("Eğitimde bulunmayan bir il adı var; bu satırlar için tahmin güvenilir değildir.")

if "Yıl" in row.columns and ((row["Yıl"] < 2004) | (row["Yıl"] > 2025)).any():
    st.warning("Yıl, modelin eğitim aralığının (2004–2025) dışında; KNN ve LLE tabanlı model eğitim aralığının ötesine ekstrapolasyon yapmaz, sonuç güvenilir değildir.")
st.subheader("Sınıflandırma sonucu")
if st.button("Sınıflandır", type="primary"):
    X = row[model["features"]]
    pred = model["pipeline"].predict(X)
    prob = model["pipeline"].predict_proba(X)
    classes = list(model["pipeline"].classes_)
    if len(row) == 1:
        a, b = st.columns(2)
        a.metric("Model tahmini", pred[0])
        b.metric("İl geçmişi kuralı (referans)", il_rule(row["İl"].iloc[0]))
        st.dataframe(pd.DataFrame({"Sınıf": classes, "Tahmin olasılığı": prob[0]}).sort_values("Tahmin olasılığı", ascending=False), width="stretch")
        if actual is not None:
            t = true_class(actual)
            st.write(f"Gerçekleşen verim: **{actual:.0f} kg/da** → gerçek sınıf: **{t}** "
                     f"(model: {'✅ doğru' if t == pred[0] else '❌ yanlış'}; il geçmişi kuralı: {'✅ doğru' if t == il_rule(row['İl'].iloc[0]) else '❌ yanlış'})")
    else:
        out = row.copy()
        out["Tahmin_Sınıf"] = pred
        for k, c in enumerate(classes):
            out[f"Olasılık_{c}"] = prob[:, k]
        st.dataframe(out[["İl"] + [c for c in ["Yıl"] if c in out.columns] + ["Tahmin_Sınıf"] + [f"Olasılık_{c}" for c in classes]], width="stretch")
        st.download_button("Sonuçları CSV olarak indir", out.to_csv(index=False).encode("utf-8-sig"), "tahminler.csv", "text/csv")
    st.caption("Sınıf eşikleri (2004–2017 eğitim yüzdelikleri): " + " ve ".join(f"{t:.1f} kg/da" for t in th) + ".")
st.divider()
st.markdown("**Yorum:** Verim sınıfı büyük ölçüde ilin kalıcı verim düzeyiyle belirlenir; il geçmişi kuralı bu nedenle güçlü bir referanstır. Model çıktıları nedensel etki veya resmî verim tahmini değildir.")
