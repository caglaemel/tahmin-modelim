"""Ortak yardımcılar: veri hazırlama, kronolojik bölme, sınıflandırıcılar ve boyut indirgeyiciler.

Bu modül ek deneylerin (analysis_extra_*.py) ve notebook'un aynı ayarları kullanmasını sağlar.
Ayarlar run_research.py ile birebir aynıdır (aynı eşikler, aynı bölmeler, aynı rastgele tohum).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import FastICA, PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
OUT = BASE / "sonuclar"
try:
    OUT.mkdir(exist_ok=True)
except OSError:  # salt-okunur dağıtım ortamlarında gerekmez
    pass
RNG = 42

MET_VARS = ["Sicaklik_Ort_C", "Sicaklik_Min_C", "Sicaklik_Max_C", "Yagis_mm", "Nem_Max_Ort_pct",
            "Nem_Min_Ort_pct", "VPD_Ort_hPa", "Gunes_Radyasyonu_J_m2", "Ruzgar_Ort_ms"]


def load_data():
    """Aylık meteoroloji + yıllık verim dosyalarını il-yıl düzeyinde birleştirir (108 özellik)."""
    w = pd.read_excel(BASE / "AgERA5_Kumeli_Veri.xlsx")
    y = pd.read_excel(BASE / "rekolte_aday_veri_seti YILLIK.xlsx")
    w = w[w["IL"].isin(y["İl"].unique())].copy()
    wide = w.pivot(index=["IL", "YIL"], columns="AY", values=MET_VARS)
    wide.columns = [f"{v}_Ay{int(m):02d}" for v, m in wide.columns]
    wide = wide.reset_index().rename(columns={"IL": "İl", "YIL": "Yıl"})
    df = y.merge(wide, on=["İl", "Yıl"], how="inner", validate="one_to_one")
    feats = [c for c in df.columns if any(c.startswith(v + "_Ay") for v in MET_VARS)]
    df = df[df["Toplam_Verim"].notna()].sort_values(["Yıl", "İl"]).reset_index(drop=True)
    return df, feats


def split(df):
    tr = df[df.Yıl.between(2004, 2017)].copy()
    va = df[df.Yıl.between(2018, 2021)].copy()
    te = df[df.Yıl.between(2022, 2025)].copy()
    return tr, va, te


# ------------------------------------------------------------------ Autoencoder
class AutoEncoder(BaseEstimator, TransformerMixin):
    """Basit tam bağlantılı (undercomplete) autoencoder; scikit-learn MLPRegressor ile X -> X öğrenir.
    transform(): girdinin darboğaz (bottleneck) katmanındaki kodunu döndürür."""

    def __init__(self, n_components=16, hidden=64, max_iter=300, alpha=1e-3, random_state=RNG):
        self.n_components = n_components
        self.hidden = hidden
        self.max_iter = max_iter
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.net_ = MLPRegressor(hidden_layer_sizes=(self.hidden, self.n_components, self.hidden),
                                 activation="relu", alpha=self.alpha, max_iter=self.max_iter,
                                 random_state=self.random_state, early_stopping=False)
        self.net_.fit(X, X)
        return self

    def transform(self, X):
        a = np.asarray(X, dtype=float)
        for W, b in list(zip(self.net_.coefs_, self.net_.intercepts_))[:2]:  # giriş->gizli->darboğaz
            a = np.maximum(a @ W + b, 0.0)
        return a

    def reconstruction_r2(self, X):
        X = np.asarray(X, dtype=float)
        return 1 - ((self.net_.predict(X) - X) ** 2).sum() / ((X - X.mean(0)) ** 2).sum()


# ------------------------------------------------------------------ modeller
def classifiers():
    return {
        "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "GaussianNB": GaussianNB(),
        "DecisionTree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, class_weight="balanced", random_state=RNG),
        "LogisticRegression": LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0),
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.01, early_stopping=False, max_iter=500, random_state=RNG),
        "SVM": SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=RNG),
    }


def reducer_step(name, n_classes, rp=None):
    rp = rp or {}
    if name == "PCA":
        return PCA(n_components=rp.get("n_components", 0.95), svd_solver="full", random_state=RNG)
    if name == "ICA":
        return FastICA(n_components=rp.get("n_components", 20), random_state=RNG, max_iter=1500, tol=0.001, whiten="unit-variance")
    if name == "LDA":
        return LinearDiscriminantAnalysis(n_components=min(n_classes - 1, 2))
    if name == "LLE":
        return LocallyLinearEmbedding(n_neighbors=rp.get("n_neighbors", 15), n_components=rp.get("n_components", 10),
                                      method="standard", eigen_solver="dense", reg=1e-3, random_state=RNG)
    if name == "Autoencoder":
        return AutoEncoder(n_components=rp.get("n_components", 16), hidden=rp.get("hidden", 64))
    return None


SCALERS = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}


def make_pipeline2(met, yil, cats, model, reducer=None, n_classes=3, scaler="standard", rparams=None):
    """met: meteorolojik sütunlar (ölçeklenir, gerekirse indirgenir); yil: sadece ölçeklenen sayısal sütunlar;
    cats: one-hot kodlanan sütunlar."""
    tr = []
    if met:
        steps = [("imputer", SimpleImputer(strategy="median")), ("scaler", SCALERS[scaler]())]
        red = reducer_step(reducer, n_classes, rparams) if reducer and reducer != "Original" else None
        if red is not None:
            steps.append(("reduce", red))
        tr.append(("num", Pipeline(steps), met))
    if yil:
        tr.append(("yr", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", SCALERS[scaler]())]), yil))
    if cats:
        tr.append(("cat", OneHotEncoder(handle_unknown="ignore"), cats))
    return Pipeline([("pre", ColumnTransformer(tr, remainder="drop", sparse_threshold=0)), ("model", clone(model))])


def make_pipeline(features, model, reducer=None, n_classes=3):
    cats = ["İl"] if "İl" in features else []
    nums = [c for c in features if c not in cats]
    steps = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    red = reducer_step(reducer, n_classes) if reducer and reducer != "Original" else None
    if red is not None:
        steps.append(("reduce", red))
    tr = [("num", Pipeline(steps), nums)]
    if cats:
        tr.append(("cat", OneHotEncoder(handle_unknown="ignore"), cats))
    return Pipeline([("pre", ColumnTransformer(tr, remainder="drop", sparse_threshold=0)), ("model", clone(model))])


def metrics(yt, yp):
    return {"Accuracy": accuracy_score(yt, yp), "Balanced_Accuracy": balanced_accuracy_score(yt, yp),
            "Macro_F1": f1_score(yt, yp, average="macro"), "Weighted_F1": f1_score(yt, yp, average="weighted")}


def bootstrap_ci(yt, yp, n=1000, seed=RNG):
    """Test gözlemleri üzerinde yeniden örnekleme (bootstrap) ile Macro-F1 için %95 güven aralığı."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(yt)
    yp = np.asarray(yp)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(yt), len(yt))
        vals.append(f1_score(yt[i], yp[i], average="macro"))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
