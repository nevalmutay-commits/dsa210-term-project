"""Linear regression: what explains my daily step count?
Controls for season (hours of daylight in Istanbul, computed astronomically), weekends,
exam periods and a time trend, so the job effect is not confused with them."""
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from common import load, daily_steps, day_type, exam_window, JOB_START, STEPS_END
from style import plt, style, BLUE, ORANGE, INK, MUTED, BG

steps, s, work, travel = load()
y = daily_steps(steps, travel, pd.Timestamp(JOB_START) - pd.Timedelta(days=365), STEPS_END)
days = y.index

def daylight_hours(d, lat=41.0):   # Istanbul; standard sunrise equation
    decl = np.radians(23.44) * np.sin(2*np.pi*(284 + d.dayofyear)/365)
    return 24/np.pi * np.arccos(-np.tan(np.radians(lat)) * np.tan(decl))

t = day_type(days, work.date)
X = pd.DataFrame({
    "after_job_start":  (days >= JOB_START).astype(int),
    "office_day":       (t == "Office day").astype(int).values,
    "weekend":          (t == "Weekend").astype(int).values,
    "exam_window":      exam_window(days).astype(int).values,
    "daylight_hours":   daylight_hours(days).values,
    "trend_per_year":   ((days - days[0]).days / 365).values,
}, index=days)

# ---- OLS with standard errors (closed form) ---------------------------------------------
A = np.column_stack([np.ones(len(X)), X.values]); b, *_ = np.linalg.lstsq(A, y.values, rcond=None)
resid = y.values - A @ b; dof = len(y) - A.shape[1]
se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * (resid @ resid) / dof)
tval = b / se; p = 2 * stats.t.sf(np.abs(tval), dof)
coef = pd.DataFrame({"coef (steps/day)": b, "95% CI low": b - 1.96*se, "95% CI high": b + 1.96*se, "p": p},
                    index=["intercept"] + list(X.columns)).round(3)
print(coef.to_string()); coef.to_csv("data/processed/regression_coefficients.csv")
print(f"In-sample R² = {r2_score(y, A @ b):.3f}  (n = {len(y)})")

# ---- 5-fold cross-validated comparison of models ----------------------------------------
cv = KFold(5, shuffle=True, random_state=0)
models = {"Baseline (overall mean)": [], "Day type only": ["office_day", "weekend"],
          "Day type + job + exam": ["after_job_start", "office_day", "weekend", "exam_window"],
          "Full model (+ season, trend)": list(X.columns)}
rows = []
for name, cols in models.items():
    pred = np.full(len(y), y.mean()) if not cols else cross_val_predict(LinearRegression(), X[cols], y, cv=cv)
    rows.append({"model": name, "CV R²": r2_score(y, pred), "CV RMSE": mean_squared_error(y, pred) ** 0.5,
                 "CV MAE": mean_absolute_error(y, pred)})
cvres = pd.DataFrame(rows).round(3); print(cvres.to_string()); cvres.to_csv("data/processed/regression_cv.csv", index=False)

# ---- figure: coefficients with CIs + residuals ------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
fig.patch.set_facecolor(BG); style(a1); style(a2)
c = coef.drop(["intercept", "daylight_hours", "trend_per_year"]).iloc[::-1]
cols = [ORANGE if v < 0 else BLUE for v in c["coef (steps/day)"]]
a1.errorbar(c["coef (steps/day)"], range(len(c)), xerr=[c["coef (steps/day)"]-c["95% CI low"], c["95% CI high"]-c["coef (steps/day)"]],
            fmt="none", ecolor=MUTED, capsize=4, lw=1.5)
a1.scatter(c["coef (steps/day)"], range(len(c)), color=cols, s=60, zorder=3)
a1.axvline(0, color=MUTED, lw=0.8); a1.grid(axis="y", visible=False); a1.grid(axis="x", color="#e8e7e3")
a1.set_yticks(range(len(c)), [i.replace("_", " ") for i in c.index])
a1.set_xlabel("change in steps per day (95% CI)", color=MUTED)
a1.set_title("Regression: effect on daily steps\n(holding season & trend fixed)", loc="left", color=INK, fontsize=11)
fitted = A @ b
a2.scatter(fitted, resid, s=14, color=BLUE, alpha=0.6); a2.axhline(0, color=MUTED, lw=0.8)
a2.set_xlabel("fitted steps per day", color=MUTED); a2.set_ylabel("residual", color=MUTED)
a2.set_title(f"Residuals (in-sample R² = {r2_score(y, fitted):.2f}; most variation is day-to-day noise)", loc="left", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig("figures/07_regression_steps.png", dpi=160, facecolor=BG)
