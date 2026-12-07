"""Acro Planor - partea de machine learning.

1. Generează un set de date simulat cu modelul expert din site (aceleași formule),
   plus variabilitate individuală ascunsă (toleranță și oboseală diferite de la om la om).
2. Antrenează și compară modele de regresie (oboseala 0-100) și clasificare (verde/galben/roșu).
3. Optimizează hiperparametrii, evaluează pe setul de test, explică modelul cu SHAP.

Rulare: python acro_ml.py  (creează folderul out/ cu rezultate.json și graficele)
"""
import json, math, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold, KFold
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, accuracy_score,
                             precision_recall_fscore_support, confusion_matrix, f1_score)
from sklearn.inspection import permutation_importance
import shap

SEED = 42
rng = np.random.default_rng(SEED)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
FIG = json.load(open(os.path.join(HERE, "figs.json"), encoding="utf-8"))
BY = {f["id"]: f for f in FIG}
U_FIGS = [f["id"] for f in FIG if f["q"] == "U"]
ALL_FIGS = [f["id"] for f in FIG]
AC = {"A": (7.0, -5.0), "U": (5.3, -2.65)}


def auto_lim(h, w, tr):
    b = 5 - 0.02 * (h - 170)
    bmi = w / (h / 100) ** 2
    if bmi < 18.5: b -= 0.2
    if bmi > 30: b -= 0.3
    b += [0, 0.3, 0.6][tr]
    b = min(6.2, max(3.6, b))
    return round(b, 1), -round(2.3 + tr * 0.3, 1)


def expert_model(p, prog, tol_mult=1.0, fat_mult=1.0):
    """Portarea în Python a funcției model() din site (index.html).
    tol_mult / fat_mult = variabilitate individuală ascunsă (1.0 = pilotul 'mediu')."""
    ap, am = AC[p["ac"]]
    n = p["rp"]
    bp, bm = auto_lim(p["h"], p["w"], p["tr"])
    bp *= tol_mult; bm *= tol_mult
    deficit = max(0, 8 - p["sl"]); over = max(0, p["sl"] - 10); ag = p["ag"]
    ageF = 1 + max(0, ag - 30) * 0.008; ageT = max(0, ag - 40) * 0.01
    sf = max(0.5, 1 - 0.03 * deficit - ageT); rf = 1 - 0.025 * (n - 1) * ageF
    tp, tm = bp * sf, bm * sf
    lp_, lm_ = tp * rf, tm * rf
    L = dsum = alt = dur = maxR = 0.0
    red = yel = 0
    for i, (fid, t) in enumerate(prog):
        f = BY[fid]; t = t if f.get("tu") else 1
        prev = BY[prog[i - 1][0]] if i else None
        pp = min(1.5, 0.5 * abs(prev["gn"])) if (prev and prev["gn"] < -0.5 and f["gx"] > 2) else 0
        lp = lp_ - pp; limP = min(lp, ap); limM = max(lm_, am)
        rP = f["gx"] / limP; rM = f["gn"] / limM if f["gn"] < 0 else 0; r = max(rP, rM)
        d = f["d"] + f.get("dt", 0) * (t - 1); ds = f["ds"] + (0.4 * (t - 1) if f.get("tu") else 0)
        load = d * (0.6 * max(0, f["gx"] - 1) ** 1.6 + 0.9 * abs(min(0, f["gn"])) ** 1.6) / 10 + ds * 2.5 + f["cx"] * 1.5
        L += load * fat_mult; dsum += ds; alt += f["al"] + f.get("at", 0) * (t - 1); dur += d
        lv = 2 if r >= 1 else 1 if r >= 0.85 else 0
        if f["gx"] > ap or f["gn"] < am: lv = 2
        if p["ac"] == "U" and f["q"] == "A": lv = 2
        if f.get("dg") and lv < 1: lv = 1
        maxR = max(maxR, r)
        red += lv == 2; yel += lv == 1
    mm = (1 + 0.06 * deficit ** 1.3) * ageF; ret = 0.55 * math.exp(-p["pz"] / 120); c = 0; Fs = []
    for k in range(n):
        E = L * mm * (1 + 0.05 * k) + c
        Fs.append(round(100 * (1 - math.exp(-E / 120)))); c = E * ret
    F = Fs[-1]
    left = p["a0"] - alt
    risk = 0.5 * F + 35 * maxR + 2.5 * deficit + 1.5 * over
    H = round(100 * math.exp(-max(0, risk - 20) / 55))
    if p["sl"] < 5: red += 1
    elif p["sl"] < 7 or over: yel += 1
    if F >= 70: red += 1
    elif F >= 45: yel += 1
    if n > 2 and p["pz"] < 30: yel += 1
    if left < p["fl"]: red += 1
    elif left < p["fl"] + 150: yel += 1
    if red: H = min(H, 29)
    elif yel: H = min(max(H, 30), 59)
    else: H = max(H, 60)
    cls = 2 if H < 30 else 1 if H < 60 else 0
    return F, H, cls


def sample_pilot():
    h = float(np.clip(rng.normal(173, 8), 152, 198))
    bmi = float(np.clip(rng.normal(23.5, 3), 17, 34))
    return dict(h=round(h), w=round(bmi * (h / 100) ** 2), ag=int(np.clip(rng.gamma(4, 7) + 16, 16, 75)),
                sl=float(np.clip(round(rng.normal(7, 1.6) * 2) / 2, 3, 12)), tr=int(rng.choice(3, p=[.35, .4, .25])),
                ac=str(rng.choice(["A", "U"], p=[.65, .35])), rp=int(rng.choice([1, 2, 3, 4, 5], p=[.3, .3, .2, .12, .08])),
                pz=int(rng.choice([10, 20, 30, 45, 60, 90, 120])), a0=int(rng.choice([1000, 1100, 1200, 1300, 1500])),
                fl=int(rng.choice([300, 350, 400, 450])))


EASY = [f["id"] for f in FIG if f["gn"] >= 0 and f["gx"] <= 4.0]          # figuri de bază
MED = [f["id"] for f in FIG if f["gn"] >= -1.5 and not f.get("dg")]       # intermediare


def sample_program(p):
    """Program realist: pilotul alege figuri pe măsura antrenamentului și a categoriei planorului."""
    k = int(rng.integers(3, 9)); prog = []
    w = {0: [.8, .2, 0], 1: [.5, .42, .08], 2: [.28, .5, .22]}[p["tr"]]
    for _ in range(k):
        pool = [EASY, MED, ALL_FIGS][rng.choice(3, p=w)]
        if p["ac"] == "U": pool = [i for i in pool if BY[i]["q"] == "U"] or U_FIGS
        fid = str(rng.choice(pool)); prog.append((fid, int(rng.integers(1, 4)) if BY[fid].get("tu") else 1))
    return prog


def features(p, prog):
    fs = [BY[i] for i, _ in prog]
    pp = sum(1 for a, b in zip(fs, fs[1:]) if a["gn"] < -0.5 and b["gx"] > 2)
    turns = sum(t for i, t in prog if BY[i].get("tu"))
    dur = sum(f["d"] + f.get("dt", 0) * (t - 1) for f, (_, t) in zip(fs, prog))
    alt = sum(f["al"] + f.get("at", 0) * (t - 1) for f, (_, t) in zip(fs, prog))
    return dict(inaltime_cm=p["h"], greutate_kg=p["w"], imc=round(p["w"] / (p["h"] / 100) ** 2, 1), varsta=p["ag"],
                somn_h=p["sl"], antrenament=p["tr"], categorie_A=int(p["ac"] == "A"), zboruri_zi=p["rp"], pauza_min=p["pz"],
                nr_figuri=len(prog), durata_s=dur, g_max=max(f["gx"] for f in fs), g_min=min(f["gn"] for f in fs),
                g_mediu_pozitiv=round(float(np.mean([f["gx"] for f in fs])), 2), nr_figuri_g_negativ=sum(f["gn"] < 0 for f in fs),
                ture_vrie=turns, dezorientare=sum(f["ds"] for f in fs), complexitate=sum(f["cx"] for f in fs),
                tranzitii_push_pull=pp, figuri_doar_cat_A=sum(f["q"] == "A" for f in fs),
                rezerva_altitudine_m=p["a0"] - alt - p["fl"])


# ---------- 1. Date ----------
N = 6000
rows = []
for _ in range(N):
    p = sample_pilot(); prog = sample_program(p)
    tol = float(rng.normal(1, 0.07)); fat = float(rng.lognormal(0, 0.15))
    F, H, cls = expert_model(p, prog, tol, fat)
    r = features(p, prog); r.update(oboseala=F, indice=H, clasa=cls); rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "date_simulate.csv"), index=False)
X = df.drop(columns=["oboseala", "indice", "clasa"]); yF = df["oboseala"]; yC = df["clasa"]
FEATS = list(X.columns)

# 70 / 15 / 15, stratificat pe clasă
X_tr, X_tmp, yF_tr, yF_tmp, yC_tr, yC_tmp = train_test_split(X, yF, yC, test_size=.30, random_state=SEED, stratify=yC)
X_va, X_te, yF_va, yF_te, yC_va, yC_te = train_test_split(X_tmp, yF_tmp, yC_tmp, test_size=.50, random_state=SEED, stratify=yC_tmp)

res = {"n": N, "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te), "n_features": len(FEATS),
       "class_counts": {k: int(v) for k, v in yC.value_counts().sort_index().items()},
       "fatigue_mean": round(float(yF.mean()), 1), "fatigue_std": round(float(yF.std()), 1)}

# ---------- 2. Regresie: oboseala ----------
kf = KFold(5, shuffle=True, random_state=SEED)
rf_r = RandomizedSearchCV(RandomForestRegressor(random_state=SEED, n_jobs=-1),
                          {"n_estimators": [200, 300, 500], "max_depth": [None, 10, 16, 24], "min_samples_leaf": [1, 2, 4, 8],
                           "max_features": [.4, .6, .8, 1.0]}, n_iter=15, cv=kf, scoring="neg_root_mean_squared_error",
                          random_state=SEED, n_jobs=-1).fit(X_tr, yF_tr)
hgb_r = RandomizedSearchCV(HistGradientBoostingRegressor(random_state=SEED),
                           {"learning_rate": [.03, .05, .1, .2], "max_iter": [200, 400, 600], "max_leaf_nodes": [15, 31, 63],
                            "min_samples_leaf": [10, 20, 40], "l2_regularization": [0, .1, 1]}, n_iter=20, cv=kf,
                           scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1).fit(X_tr, yF_tr)
dt_r = RandomizedSearchCV(DecisionTreeRegressor(random_state=SEED), {"max_depth": [4, 6, 8, 10, 14], "min_samples_leaf": [1, 5, 10, 20]},
                          n_iter=12, cv=kf, scoring="neg_root_mean_squared_error", random_state=SEED).fit(X_tr, yF_tr)
regs = {"Regresie liniară": make_pipeline(StandardScaler(), LinearRegression()).fit(X_tr, yF_tr),
        "Arbore de decizie": dt_r.best_estimator_, "Random Forest": rf_r.best_estimator_,
        "Gradient Boosting": hgb_r.best_estimator_}
res["reg"] = {}
for name, m in regs.items():
    pv, pt = m.predict(X_va), m.predict(X_te)
    res["reg"][name] = dict(val_rmse=round(float(np.sqrt(mean_squared_error(yF_va, pv))), 2),
                            test_mae=round(float(mean_absolute_error(yF_te, pt)), 2),
                            test_rmse=round(float(np.sqrt(mean_squared_error(yF_te, pt))), 2),
                            test_r2=round(float(r2_score(yF_te, pt)), 3))
res["reg_best_params"] = {"Random Forest": rf_r.best_params_, "Gradient Boosting": hgb_r.best_params_, "Arbore de decizie": dt_r.best_params_}
best_reg = min(res["reg"], key=lambda k: res["reg"][k]["val_rmse"]); res["best_reg"] = best_reg

# ---------- 3. Clasificare: verde / galben / roșu ----------
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
rf_c = RandomizedSearchCV(RandomForestClassifier(random_state=SEED, n_jobs=-1, class_weight="balanced"),
                          {"n_estimators": [200, 300, 500], "max_depth": [None, 10, 16, 24], "min_samples_leaf": [1, 2, 4, 8],
                           "max_features": [.4, .6, .8]}, n_iter=15, cv=skf, scoring="f1_macro", random_state=SEED, n_jobs=-1).fit(X_tr, yC_tr)
hgb_c = RandomizedSearchCV(HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced"),
                           {"learning_rate": [.03, .05, .1, .2], "max_iter": [200, 400, 600], "max_leaf_nodes": [15, 31, 63],
                            "min_samples_leaf": [10, 20, 40], "l2_regularization": [0, .1, 1]}, n_iter=20, cv=skf,
                           scoring="f1_macro", random_state=SEED, n_jobs=-1).fit(X_tr, yC_tr)
dt_c = RandomizedSearchCV(DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
                          {"max_depth": [4, 6, 8, 10, 14], "min_samples_leaf": [1, 5, 10, 20]}, n_iter=12, cv=skf,
                          scoring="f1_macro", random_state=SEED).fit(X_tr, yC_tr)
clfs = {"Regresie logistică": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(X_tr, yC_tr),
        "Arbore de decizie": dt_c.best_estimator_, "Random Forest": rf_c.best_estimator_, "Gradient Boosting": hgb_c.best_estimator_}
res["clf"] = {}
for name, m in clfs.items():
    pv, pt = m.predict(X_va), m.predict(X_te)
    pr, rc, f1, _ = precision_recall_fscore_support(yC_te, pt, average="macro", zero_division=0)
    _, rc_cls, _, _ = precision_recall_fscore_support(yC_te, pt, labels=[0, 1, 2], zero_division=0)
    res["clf"][name] = dict(val_f1=round(float(f1_score(yC_va, pv, average="macro")), 3), test_acc=round(float(accuracy_score(yC_te, pt)), 3),
                            test_prec=round(float(pr), 3), test_rec=round(float(rc), 3), test_f1=round(float(f1), 3),
                            recall_rosu=round(float(rc_cls[2]), 3))
res["clf_best_params"] = {"Random Forest": rf_c.best_params_, "Gradient Boosting": hgb_c.best_params_, "Arbore de decizie": dt_c.best_params_}
best_clf = max(res["clf"], key=lambda k: res["clf"][k]["val_f1"]); res["best_clf"] = best_clf
bc = clfs[best_clf]; pt = bc.predict(X_te)
cm = confusion_matrix(yC_te, pt, labels=[0, 1, 2]); res["cm"] = cm.tolist()
res["critical_red_as_green"] = int(cm[2, 0]); res["green_as_red"] = int(cm[0, 2])
# erori: cât de aproape de praguri sunt cazurile greșite
H_te = df.loc[X_te.index, "indice"]; wrong = pt != yC_te.values
dist = np.minimum(abs(H_te - 30), abs(H_te - 60))
res["err_n"] = int(wrong.sum()); res["err_near_threshold_pct"] = round(float((dist[wrong] <= 5).mean() * 100), 1)

# ---------- 4. Explicabilitate ----------
breg = regs[best_reg]
Xs = X_te.sample(800, random_state=SEED)
expl = shap.TreeExplainer(breg)
sv = expl.shap_values(Xs)
imp = pd.Series(np.abs(sv).mean(0), index=FEATS).sort_values(ascending=False)
res["shap_top"] = [(k, round(float(v), 2)) for k, v in imp.head(8).items()]
pim = permutation_importance(bc, X_te, yC_te, scoring="f1_macro", n_repeats=8, random_state=SEED, n_jobs=-1)
pimp = pd.Series(pim.importances_mean, index=FEATS).sort_values(ascending=False)
res["perm_top_clf"] = [(k, round(float(v), 3)) for k, v in pimp.head(6).items()]

# ---------- 5. Grafice ----------
INK, MUT, SKY, HI = "#1b2533", "#5a6878", "#9db7d1", "#0b3a63"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#c9d1da", "axes.labelcolor": INK,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=200)
names = list(res["clf"]); vals = [res["clf"][k]["test_f1"] for k in names]
order = np.argsort(vals); names = [names[i] for i in order]; vals = [vals[i] for i in order]
ax.barh(names, vals, color=[HI if n == best_clf else SKY for n in names], height=.55)
for i, v in enumerate(vals): ax.text(v + .01, i, f"{v:.3f}".replace(".", ","), va="center", color=INK)
ax.set_xlim(0, 1.08); ax.set_xlabel("F1 macro pe setul de test"); ax.xaxis.grid(True, color="#e6ebf0"); ax.set_axisbelow(True)
ax.set_title("Clasificare verde / galben / roșu: comparație între algoritmi", loc="left", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_comparatie.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.6, 3.9), dpi=200)
ax.imshow(cm, cmap="Blues")
labs = ["verde", "galben", "roșu"]
ax.set_xticks(range(3), labs); ax.set_yticks(range(3), labs); ax.set_xlabel("Clasa prezisă"); ax.set_ylabel("Clasa reală")
for i in range(3):
    for j in range(3): ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else INK, fontsize=13)
ax.spines[:].set_visible(False); ax.set_title(f"Matricea de confuzie ({best_clf}, test)", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_confuzie.png")); plt.close(fig)

plt.figure(dpi=200)
shap.summary_plot(sv, Xs, max_display=10, show=False, plot_size=(7.2, 4.2))
plt.title(f"SHAP: ce influențează oboseala prezisă ({best_reg})", loc="left", fontsize=12)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_shap.png"), dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(4.6, 3.9), dpi=200)
pr = breg.predict(X_te)
ax.scatter(yF_te, pr, s=9, color=HI, alpha=.45, linewidths=0)
ax.plot([0, 100], [0, 100], color="#c8202a", lw=1.2)
ax.set_xlabel("Oboseala reală (simulată)"); ax.set_ylabel("Oboseala prezisă"); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
ax.set_title(f"{best_reg}: real vs. prezis (test)", color=INK, fontsize=11, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_regresie.png")); plt.close(fig)

json.dump(res, open(os.path.join(OUT, "rezultate.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
