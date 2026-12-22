"""Le modèle maison doit donner les mêmes chiffres que statsmodels, et retrouver un effet connu."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import modele


def donnees(effet, n=400, graine=0):
    rng = np.random.default_rng(graine)
    minute, groupe = np.tile(np.arange(30), n), np.repeat(np.arange(n), 30)
    X = pd.DataFrame({"a": rng.gamma(1, 0.5, n * 30), "b": rng.normal(size=n * 30) + groupe % 2})
    y = rng.poisson(np.exp(-2 + 0.02 * minute + effet * X["a"] - 0.2 * X["b"]))
    return y, X, minute, groupe


def test_identique_a_statsmodels():
    y, X, minute, groupe = donnees(0.3)
    coef, cov = modele.poisson(y, X, minute, groupe)
    complet = pd.concat([X, pd.get_dummies(minute, prefix="m", dtype=float)], axis=1)
    ref = sm.GLM(y, complet, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": groupe, "use_correction": False})
    n = len(np.unique(groupe))
    assert np.allclose(coef, ref.params[["a", "b"]], atol=1e-6)
    assert np.allclose(np.sqrt(np.diag(cov)), ref.bse[["a", "b"]] * np.sqrt(n / (n - 1)), rtol=1e-4)


def test_retrouve_un_effet_connu():
    y, X, minute, groupe = donnees(np.log(1.25), n=6000, graine=1)
    coef, cov = modele.poisson(y, X, minute, groupe)
    r = modele.risque_relatif(coef, cov, "a")
    assert r["bas"] < 1.25 < r["haut"] and r["haut"] - r["bas"] < 0.1
