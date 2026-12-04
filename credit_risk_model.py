# credit_risk_model.py
# A simple credit risk model:
#   PD  (probability of default) -> logistic regression on real borrower data
#   LGD (loss given default)     -> an assumption
#   EAD (exposure at default)    -> the loan amount
#   Expected Loss = PD x LGD x EAD, then Vasicek for unexpected loss

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

# ---------- STEP 1: load the data ----------
data = fetch_openml("credit-g", version=1, as_frame=True)
df = data.frame
df["default"] = (df["class"] == "bad").astype(int)   # 1 = defaulted, 0 = repaid
print("Borrowers and columns:", df.shape)
print("Default rate in the data:", round(df["default"].mean(), 3))

# ---------- STEP 2: choose the features ----------
numeric = ["duration", "credit_amount", "age", "installment_commitment"]
categorical = ["checking_status", "credit_history", "savings_status"]
X = pd.get_dummies(df[numeric + categorical], columns=categorical, drop_first=True, dtype=float)
y = df["default"]

# ---------- STEP 3: fit the PD model and test it ----------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_train, X_test = X_train.copy(), X_test.copy()
scaler = StandardScaler().fit(X_train[numeric])
X_train[numeric] = scaler.transform(X_train[numeric])
X_test[numeric] = scaler.transform(X_test[numeric])

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
pd_test = model.predict_proba(X_test)[:, 1]          # each test borrower's PD

print("\nAUC on unseen borrowers:", round(roc_auc_score(y_test, pd_test), 3))
print("Average predicted PD:", round(pd_test.mean(), 3), "| Actual default rate:", round(y_test.mean(), 3))
print("\nCoefficients (positive = raises the chance of default):")
print(pd.Series(model.coef_[0], index=X.columns).sort_values().round(2).to_string())

# ---------- STEP 4: expected loss on the test portfolio ----------
LGD = 0.45                                           # assumption: lose 45% of what is owed
port = pd.DataFrame({"EAD": df.loc[X_test.index, "credit_amount"].astype(float), "PD": pd_test})
port["LGD"] = LGD
port["EL"] = port["PD"] * port["LGD"] * port["EAD"]
total_ead, total_el = port["EAD"].sum(), port["EL"].sum()
print("\nLoans in portfolio:", len(port))
print("Total exposure (EAD):", round(total_ead))
print("Expected loss (EL):", round(total_el), "=", round(100 * total_el / total_ead, 2), "% of exposure")

def ead_revolver(drawn, undrawn, ccf):
    # a credit line: borrowers tend to draw more as they get into trouble
    return drawn + ccf * undrawn
print("Revolver example, £6m drawn, £4m undrawn, CCF 75%: EAD = £", ead_revolver(6, 4, 0.75), "m")

# ---------- STEP 5: unexpected loss with the Vasicek formula ----------
rho = 0.15                                           # asset correlation assumption
q = 0.999                                            # confidence level (Basel uses 99.9%)
pd_c = port["PD"].clip(1e-6, 1 - 1e-6)
port["WCDR"] = norm.cdf((norm.ppf(pd_c) + np.sqrt(rho) * norm.ppf(q)) / np.sqrt(1 - rho))
credit_var_vas = (port["EAD"] * port["LGD"] * port["WCDR"]).sum()
print("\nVasicek 99.9% loss:", round(credit_var_vas), "| Unexpected loss (minus EL):", round(credit_var_vas - total_el))

# ---------- STEP 6: check it with a Monte Carlo simulation ----------
rng = np.random.default_rng(42)
n_sims = 20000
thresholds = norm.ppf(pd_c.values)                   # default if asset value falls below this
Z = rng.standard_normal((n_sims, 1))                 # the economy (shared by every borrower)
eps = rng.standard_normal((n_sims, len(port)))       # each borrower's own luck
assets = np.sqrt(rho) * Z + np.sqrt(1 - rho) * eps
defaults = assets < thresholds
losses = (defaults * (port["EAD"] * port["LGD"]).values).sum(axis=1)
print("\nMonte Carlo average loss:", round(losses.mean()), "(should be close to EL)")
print("Monte Carlo 99.9% loss:", round(np.quantile(losses, q)), "(compare with Vasicek)")

# ---------- STEP 7: stress test ----------
for name, pd_mult, lgd_s in [("PDs x1.5", 1.5, LGD), ("LGD 60%", 1.0, 0.60), ("Both", 1.5, 0.60)]:
    el_s = ((port["PD"] * pd_mult).clip(upper=1) * lgd_s * port["EAD"]).sum()
    print(f"Stress {name}: EL = {round(el_s)} ({round(100 * el_s / total_ead, 2)}% of exposure)")