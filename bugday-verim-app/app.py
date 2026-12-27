import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

import common  # noqa: F401  (Autoencoder dönüştürücüsünün joblib ile yüklenebilmesi için)

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
TEST_START = 2022
INFO = {'3class': {'f1': 0.5679012345679012, 'lo': 0.5079942098476314, 'hi': 0.6268770347259748, 'auc': 0.7588709411566711, 'rule': 0.5527273707239752, 'chance': 0.320, 'met': 0.5011716678383346, 'yilsiz': 0.5524939057624799}, '2class': {'f1': 0.7710421446685183, 'lo': 0.7214165992613866, 'hi': 0.8148013313277305, 'auc': 0.8468132836598166, 'rule': 0.7297391985326698, 'chance': 0.4835435806222015, 'met': 0.6960929673412142, 'yilsiz': 0.7675323235682397}}
SEL = {'3class': {'rep': 'LLE', 'model': 'KNN', 'scaler': 'robust'}, '2class': {'rep': 'LLE', 'model': 'KNN', 'scaler': 'robust'}}
TR = {"3class": "Üç sınıflı (düşük / orta / yüksek)", "2class": "İki sınıflı (yüksek / diğer)"}
FILES = {"3class": "3_sinifli", "2class": "2_sinifli"}

st.set_page_config(page_title="İl Bazında Buğday Verim Düzeyi Sınıflandırması", page_icon="🌾", layout="wide")
st.title("🌾 İl Bazında Buğday Verim Düzeyi Sınıflandırması")
st.caption("Aylık meteorolojik değişkenler ve il bilgisiyle il-yıl düzeyinde verim sınıfı değerlendirmesi")
st.caption("ℹ️ 12 ayın tamamına ait gerçekleşmiş meteoroloji kullanıldığı için bu bir hasat öncesi erken tahmin değil, "
           "tarihsel (retrospektif) sınıflandırma aracıdır. Model yalnızca eğitimde görülen 79 il için tasarlanmıştır.")


@st.cache_resource
def load(task, version):
    return joblib.load(BASE / f"{'final' if version == 'final' else 'eval'}_model_{FILES[task]}.joblib")


@st.cache_data
def history():
    return pd.read_csv(BASE / "uygulama_tarihsel_veri.csv")


hist = history()
st.sidebar.header("Model")
task = st.sidebar.radio("Hedef", list(TR.keys()), format_func=lambda k: TR[k])
ver_label = st.sidebar.radio("Model sürümü", ["Nihai model (2004–2025 verisiyle eğitildi)", "Değerlendirme modeli (2004–2021; 2022–2025 bağımsız test)"], index=1,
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
st.sidebar.caption("Gösterilen başarı değerleri değerlendirme modelinin 2022–2025 testinden gelir. Nihai model tüm veriyle eğitildiği için ayrıca test edilemez; beklenen başarısının bu değerlere yakın olduğu varsayılır.")
st.sidebar.caption("Macro-F1: her sınıf için F1 skorunun ortalaması (0–1, 1 en iyi); doğruluk oranı değildir.")
st.sidebar.caption("Not: il geçmişi kuralı güçlü bir referanstır. Çıktılar nedensel etki veya resmî verim tahmini değildir.")

th = model["thresholds"]
def true_class(y):
    if len(th) == 2:
        return "Düşük" if y <= th[0] else ("Orta" if y <= th[1] else "Yüksek")
    return "Yüksek" if y > th[0] else "Diğer"

def il_rule(il):
    d = hist[(hist["İl"] == il) & (hist["Yıl"] <= train_end)]
    return pd.Series([true_class(v) for v in d["Toplam_Verim"]]).value_counts().idxmax()

tab1, tab2, tab3, tab4 = st.tabs(["Sınıflandırma", "Denenen modeller", "Sonuçlar ve karşılaştırma", "Veri ve açıklama"])
VER = BASE / "veri"
IMG = BASE / "gorseller"
TASKNAME = {"3class": "Üç sınıflı", "2class": "İki sınıflı"}
REP = {"Original": "Orijinal (108 özellik)", "PCA": "PCA", "ICA": "ICA", "LDA": "LDA", "LLE": "LLE", "Autoencoder": "Autoencoder"}
MOD = {"KNN": "KNN", "GaussianNB": "Naive Bayes", "DecisionTree": "Karar ağacı", "LogisticRegression": "Lojistik regresyon", "MLP": "Yapay sinir ağı (MLP)", "SVM": "SVM"}
SCALE = {"standard": "StandardScaler", "robust": "RobustScaler", "minmax": "MinMaxScaler"}
INP = {"ilmet": "İl + meteoroloji", "ilmetyil": "İl + meteoroloji + yıl"}


@st.cache_data
def read(name):
    return pd.read_csv(VER / name)


with tab2:
    st.subheader("Hangi modeller denendi, seçilen model nasıl bulundu?")
    st.markdown(
        "Amaç, bir ilin yıllık buğday verim düzeyini aylık hava verisinden en iyi ayırt eden kombinasyonu bulmaktı. "
        "Her kombinasyon üç parçadan oluşur: **ölçekleyici** (sayıları aynı ölçeğe getirir), **boyut indirgeme** (108 özelliği az sayıda yeni özelliğe sıkıştırır) "
        "ve **sınıflandırıcı** (sınıfı tahmin eder). Seçim yalnızca **doğrulama** yıllarına (2018–2021) göre yapıldı; test yılları (2022–2025) seçimde hiç kullanılmadı.")
    c = st.columns(4)
    c[0].metric("Ölçekleyici", "3")
    c[0].caption("Standard, Robust, MinMax")
    c[1].metric("Boyut indirgeme", "6")
    c[1].caption("Orijinal, PCA, ICA, LDA, LLE, Autoencoder")
    c[2].metric("Sınıflandırıcı", "6")
    c[2].caption("KNN, NB, ağaç, LR, MLP, SVM")
    c[3].metric("Girdi kümesi", "2")
    c[3].caption("yıllı / yılsız")
    st.markdown("**1. aşama:** her hedef için 216 kombinasyonun hepsi varsayılan ayarlarla denendi. "
                "**2. aşama:** en iyi adaylar için indirgeme ve model parametreleri de tarandı "
                "(üç sınıflıda 1.232, iki sınıflıda 1.830 ek model eğitimi).")
    tk = st.radio("Hedef", list(TASKNAME), format_func=TASKNAME.get, horizontal=True, key="t2task")
    st.markdown("##### Temsil × algoritma tablosu (başlangıç protokolü: StandardScaler, varsayılan ayarlar)")
    which = st.radio("Gösterilen skor", ["Doğrulama", "Test"], horizontal=True, key="t2which")
    d = read("karsilastirma_36.csv")
    d = d[d["Hedef"] == tk].copy()
    d["Temsil"] = d["Temsil"].map(REP)
    d["Model"] = d["Model"].map(MOD)
    d["Skor"] = d[which]
    ch = alt.Chart(d).mark_rect().encode(
        x=alt.X("Model:N", title=None, sort=list(MOD.values()), axis=alt.Axis(labelAngle=-20)),
        y=alt.Y("Temsil:N", title=None, sort=list(REP.values())),
        color=alt.Color("Skor:Q", scale=alt.Scale(scheme="tealblues"), legend=alt.Legend(title="Macro-F1")),
        tooltip=["Temsil", "Model", alt.Tooltip("Skor:Q", format=".3f")])
    txt = alt.Chart(d).mark_text(fontSize=13).encode(
        x=alt.X("Model:N", sort=list(MOD.values())), y=alt.Y("Temsil:N", sort=list(REP.values())),
        text=alt.Text("Skor:Q", format=".2f"),
        color=alt.condition(alt.datum.Skor > d["Skor"].quantile(0.55), alt.value("white"), alt.value("#1D2A22")))
    st.altair_chart((ch + txt).properties(height=300), width="stretch")
    st.caption("Skor Macro-F1'dir (sınıfların F1 ortalaması). Değer yükseldikçe koyulaşır. Boyut indirgeme yöntemleri arasında tutarlı bir üstünlük çıkmadı; "
               "yalnızca LDA genelde zayıf.")
    st.markdown("##### Ölçekleyici ve girdi kümesine göre ulaşılan en iyi doğrulama skoru (1. aşama)")
    o = read("arama_ozet.csv")
    o = o[o["Hedef"] == tk].copy()
    o["Ölçekleyici"] = o["Olcekleyici"].map(SCALE)
    o["Girdi"] = o["Girdi"].map(INP)
    st.dataframe(o.pivot(index="Ölçekleyici", columns="Girdi", values="Val_Macro_F1").round(3), width="stretch")
    st.markdown("##### Parametre taramasından en iyi 15 yapılandırma (doğrulama Macro-F1)")
    t = read("arama_ilk15.csv")
    t = t[t["Task"] == tk].copy()
    t["Girdi"] = t["Girdi"].map(INP)
    t["Ölçekleyici"] = t["Olcekleyici"].map(SCALE)
    t["Temsil"] = t["Temsil"].map(REP)
    t["Model"] = t["Model"].map(MOD)
    t = t.rename(columns={"TemsilParam": "Temsil ayarı", "ModelParam": "Model ayarı", "Val_Macro_F1": "Doğrulama Macro-F1"})
    t["Doğrulama Macro-F1"] = t["Doğrulama Macro-F1"].round(3)
    st.dataframe(t[["Sıra", "Girdi", "Ölçekleyici", "Temsil", "Temsil ayarı", "Model", "Model ayarı", "Doğrulama Macro-F1"]], hide_index=True, width="stretch")
    st.info("Birinci sıradaki yapılandırma uygulamada kullanılan modeldir. İlk sıralar birbirine çok yakın: seçilen modelin bu kadar üstün olmadığı, "
            "benzer birçok kombinasyonun aynı düzeyde başarı verdiği görülüyor.")

with tab3:
    st.subheader("Seçilen model, basit referanslarla karşılaştırma")
    tk3 = st.radio("Hedef", list(TASKNAME), format_func=TASKNAME.get, horizontal=True, key="t3task")
    g = read("gruplar.csv")
    g = g[g["Hedef"] == tk3].copy()
    g = g.assign(Skor=g["Test_Macro_F1"])
    order = g["Grup"].tolist()
    bar = alt.Chart(g).mark_bar(color="#2F6F73").encode(
        x=alt.X("Skor:Q", title="Test Macro-F1 (2022–2025)", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("Grup:N", sort=order, title=None),
        color=alt.condition(alt.datum.Grup == "İl + meteoroloji + yıl (seçilen)", alt.value("#C48A0B"), alt.value("#2F6F73")),
        tooltip=["Grup", alt.Tooltip("Skor:Q", format=".3f")])
    lab = bar.mark_text(align="left", dx=4).encode(text=alt.Text("Skor:Q", format=".2f"), color=alt.value("#1D2A22"))
    st.altair_chart((bar + lab).properties(height=280), width="stretch")
    st.caption("Sarı çubuk uygulamadaki seçilen model. İl geçmişi kuralı: ilin eğitim yıllarındaki en sık sınıfını tahmin eder, öğrenme içermez. "
               "Model şansın belirgin üzerinde; ancak il geçmişi kuralından kesin biçimde ayrışmıyor. "
               "Temsil “Orijinal”: 108 hava özelliği sıkıştırılmadan olduğu gibi kullanılır. Temsil “Yok”: satırda hava özelliği yoktur (yalnızca il) ya da öğrenen bir model yoktur (şans, çoğunluk sınıfı, il geçmişi kuralı).")
    gg = g[["Grup", "Temsil", "Model", "Doğrulama_Macro_F1", "Test_Macro_F1"]].rename(
        columns={"Doğrulama_Macro_F1": "Doğrulama Macro-F1", "Test_Macro_F1": "Test Macro-F1"})
    gg["Temsil"] = gg["Temsil"].map(lambda v: REP.get(v, v) if isinstance(v, str) else "")
    gg.loc[gg["Grup"] == "Yalnızca il", "Temsil"] = "Yok (yalnızca il girdisi)"
    gg.loc[gg["Temsil"].isin(["", "-"]), "Temsil"] = "Yok (öğrenen model değil)"
    gg["Model"] = gg["Model"].map(lambda v: MOD.get(v, v))
    st.dataframe(gg.round(3), hide_index=True, width="stretch")
    st.markdown("##### Sınıf bazında başarı (test)")
    pc = read("sinif_basina.csv")
    pc = pc[pc["Hedef"] == tk3].drop(columns="Hedef").round(3)
    st.dataframe(pc, hide_index=True, width="stretch")
    st.markdown("##### Test yıllarında model nerede yanıldı? (2022–2025, değerlendirme modeli)")
    tp = read("test_tahminleri.csv")
    tp = tp[tp["Hedef"] == tk3].copy()
    tp["Model doğru"] = tp["Model"] == tp["Gerçek"]
    tp["Kural doğru"] = tp["Kural"] == tp["Gerçek"]
    ya = tp.groupby("Yıl")[["Model doğru", "Kural doğru"]].mean().reset_index().melt("Yıl", var_name="Yöntem", value_name="Doğruluk")
    ya["Yöntem"] = ya["Yöntem"].map({"Model doğru": "Model", "Kural doğru": "İl geçmişi kuralı"})
    cyr = alt.Chart(ya).mark_bar().encode(
        x=alt.X("Yıl:O", title="Yıl"), xOffset="Yöntem:N", y=alt.Y("Doğruluk:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Doğru sınıflanan il oranı"),
        color=alt.Color("Yöntem:N", scale=alt.Scale(range=["#C48A0B", "#8A8A7A"])), tooltip=["Yıl", "Yöntem", alt.Tooltip("Doğruluk:Q", format=".0%")])
    st.altair_chart(cyr.properties(height=260), width="stretch")
    st.caption(f"Model genel doğruluk: %{tp['Model doğru'].mean() * 100:.0f}; il geçmişi kuralı: %{tp['Kural doğru'].mean() * 100:.0f} (316 il-yıl).")
    ilx = st.selectbox("İl seçin", sorted(tp["İl"].unique()), index=sorted(tp["İl"].unique()).index("Konya"), key="t3il")
    z = tp[tp["İl"] == ilx][["Yıl", "Verim", "Gerçek", "Model", "Kural", "Model doğru"]].copy()
    z["Verim"] = z["Verim"].round(0).astype(int)
    z["Model doğru"] = z["Model doğru"].map({True: "✅ doğru", False: "❌ yanlış"})
    z = z.rename(columns={"Verim": "Verim (kg/da)", "Model": "Model tahmini", "Kural": "İl geçmişi kuralı", "Model doğru": "Sonuç"})
    st.dataframe(z, hide_index=True, width="stretch")
    err = tp.groupby("İl")["Model doğru"].agg(lambda x: int((~x).sum())).sort_values(ascending=False)
    err = err[err > 0].head(10).reset_index().rename(columns={"Model doğru": "Yanlış sayısı (en çok 4)"})
    st.markdown("**En çok yanılan 10 il** (4 test yılı içinde yanlış sınıflanan yıl sayısı)")
    st.dataframe(err, hide_index=True, width="stretch")
    a1, a2 = st.columns(2)
    a1.image(str(IMG / "roc.png"), caption="ROC eğrileri (test)", width="stretch")
    a2.image(str(IMG / "karisiklik.png"), caption="Karışıklık matrisleri (test)", width="stretch")

with tab4:
    st.subheader("Veri ve modelin ne öğrendiği")
    st.markdown("Veri: 79 il, 2004–2025, 1.738 il-yıl gözlemi. Girdiler AgERA5 aylık meteoroloji (9 değişken × 12 ay) ve il kimliği; hedef TÜİK buğday verimi.")
    b1, b2 = st.columns(2)
    b1.image(str(IMG / "verim_trend.png"), caption="Verimin yıllara göre değişimi", width="stretch")
    b2.image(str(IMG / "tsne.png"), caption="t-SNE: sınıfa ve ile göre dağılım (iller bölge ve iklim çeşitliliği için seçildi)", width="stretch")
    st.markdown("**SHAP:** Modelin kararında en büyük pay il kimliğinde (%67–75), sonra yılda (%18–21; tüm sınıfların ortalaması). Meteorolojik değişkenlerin toplam payı üç sınıflıda yaklaşık %15, iki sınıflıda yaklaşık %4. "
                "Yani sınıf büyük ölçüde ilin kalıcı verim düzeyiyle belirleniyor; hava durumu küçük bir ek bilgi sağlıyor.")
    st.image(str(IMG / "shap.png"), caption="SHAP: değişken gruplarının model çıktısına katkısı", width="stretch")
    st.image(str(IMG / "temsil_isi.png"), caption="Boyut indirgeme yöntemlerinin karşılaştırması", width="stretch")


with tab1:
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
            st.caption("ℹ️ Seçilen yıl bu model sürümünün eğitim verisinde yer alıyor; sonuç bağımsız bir başarı ölçüsü sayılmaz. "
                       "Bağımsız sonuç için “Değerlendirme modeli” ile 2022–2025 yıllarını seçin.")
        with st.expander("Kullanılan 108 aylık meteorolojik girdi"):
            st.dataframe(row[[c for c in hist.columns if "_Ay" in c]].T.rename(columns={row.index[0]: "Değer"}))
    else:
        up = st.file_uploader("İl, Yıl sütunları ve 108 aylık özelliği içeren CSV", type=["csv"])
        st.caption("Şablon: uygulama_girdi_sablonu.csv. Her satır bir il-yıl kaydıdır; 'İl' ve 'Yıl' sütunları zorunludur.")
        if up is None:
            row = None
        else:
            row = pd.read_csv(up)
        il = None

    if row is not None:
        missing = [c for c in model["features"] if c not in row.columns]
        if missing:
            st.error(f"Eksik sütunlar: {missing[:10]} (toplam {len(missing)})")
        else:
            known = set(hist["İl"].unique())
            if (~row["İl"].isin(known)).any():
                st.info("Eğitimde bulunmayan bir il adı var; bu satırlar için sonuç güvenilir değildir.")

            if "Yıl" in row.columns and ((row["Yıl"] < 2004) | (row["Yıl"] > 2025)).any():
                st.info("Yıl, modelin eğitim aralığının (2004–2025) dışında; sonuç güvenilir değildir.")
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
                    pdf = pd.DataFrame({"Sınıf": classes, "Olasılık": prob[0]})
                    st.altair_chart(alt.Chart(pdf).mark_bar(color="#2F6F73").encode(
                        x=alt.X("Olasılık:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                        y=alt.Y("Sınıf:N", sort="-x", title=None), tooltip=["Sınıf", alt.Tooltip("Olasılık:Q", format=".0%")]).properties(height=40 * len(classes) + 30),
                        width="stretch")
                    if actual is not None:
                        t = true_class(actual)
                        st.write(f"Gerçekleşen verim: **{actual:.0f} kg/da** → gerçek sınıf: **{t}** "
                                 f"(model: {'✅ doğru' if t == pred[0] else '❌ yanlış'}; il geçmişi kuralı: {'✅ doğru' if t == il_rule(row['İl'].iloc[0]) else '❌ yanlış'})")
                    if il is not None:
                        h = hist[hist["İl"] == il][["Yıl", "Toplam_Verim"]]
                        base = alt.Chart(h).encode(x=alt.X("Yıl:O", title="Yıl"))
                        line = base.mark_line(color="#2F6F73", point=True).encode(y=alt.Y("Toplam_Verim:Q", title="Verim (kg/da)", scale=alt.Scale(zero=False)),
                                                                               tooltip=["Yıl", "Toplam_Verim"])
                        rules = alt.Chart(pd.DataFrame({"y": list(th)})).mark_rule(strokeDash=[5, 4], color="#C48A0B").encode(y="y:Q")
                        sel = alt.Chart(h[h["Yıl"] == year]).mark_point(size=250, color="#C0392B", filled=True).encode(x="Yıl:O", y="Toplam_Verim:Q")
                        st.markdown(f"**{il} ilinin verim geçmişi** (kesikli çizgiler sınıf eşikleri, kırmızı nokta seçilen yıl)")
                        st.altair_chart(line + rules + sel, width="stretch")
                else:
                    out = row.copy()
                    out["Tahmin_Sınıf"] = pred
                    for k, c in enumerate(classes):
                        out[f"Olasılık_{c}"] = prob[:, k]
                    st.dataframe(out[["İl"] + [c for c in ["Yıl"] if c in out.columns] + ["Tahmin_Sınıf"] + [f"Olasılık_{c}" for c in classes]], width="stretch")
                    st.download_button("Sonuçları CSV olarak indir", out.to_csv(index=False).encode("utf-8-sig"), "tahminler.csv", "text/csv")
                st.caption("Sınıf eşikleri (2004–2017 eğitim yüzdelikleri): " + " ve ".join(f"{t:.1f} kg/da" for t in th) + ".")

