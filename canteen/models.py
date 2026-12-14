"""FR-02: baselines + candidate demand models (censoring-aware Poisson/NegBin GLM and boosted trees)."""
import numpy as np
import pandas as pd
from scipy import stats, optimize
from sklearn.linear_model import PoissonRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import build_X, build_tree_X
from .distribution import cond_mean_geq, ppf


# ----------------------------------------------------------------- baselines
def rolling_baseline(history, targets, n_same_dow=4, fallback_days=10):
    """Walk-forward baseline. For each target (date,item): mean of last `n_same_dow` same-weekday
    sales before that date; falls back to the last `fallback_days` sales, then the item mean.
    Uses OBSERVED sales (censored or not) -- this is the 'naive' view a manager would take."""
    out = []
    h = history[history.usable]
    for _, t in targets.iterrows():
        g = h[(h.item_id == t.item_id) & (h.service_date < t.service_date)].sort_values("service_date")
        same = g[g.service_date.dt.dayofweek == t.service_date.dayofweek].tail(n_same_dow)
        if len(same):
            out.append(same.units_sold.mean())
        elif len(g):
            out.append(g.tail(fallback_days).units_sold.mean())
        else:
            out.append(np.nan)
    s = pd.Series(out, index=targets.index)
    return s.fillna(history[history.usable].groupby("item_id").units_sold.mean().reindex(targets.item_id).set_axis(targets.index))


def seasonal_naive(history, targets):
    """Same weekday last week (falls back to rolling baseline when missing)."""
    h = history[history.usable].set_index(["service_date", "item_id"]).units_sold
    out = []
    for _, t in targets.iterrows():
        key = (t.service_date - pd.Timedelta(days=7), t.item_id)
        out.append(h.get(key, np.nan))
    s = pd.Series(out, index=targets.index, dtype=float)
    return s.fillna(rolling_baseline(history, targets))


# ----------------------------------------------------------------- GLM with censoring (EM)
def _phi_mle(y, mu, cens):
    def nll(phi):
        n, p = mu / (phi - 1.0), 1.0 / phi
        ll = np.where(cens, stats.nbinom.logsf(y - 1, n, p), stats.nbinom.logpmf(y, n, p))
        return -ll.sum()
    return float(optimize.minimize_scalar(nll, bounds=(1.001, 8.0), method="bounded").x)


class CensoredDemandModel:
    """Poisson-mean regression whose targets are corrected for stock-out censoring by EM.

    For a censored row we only know demand >= units_sold. Each EM round replaces the target by
    E[D | D >= sold] under the current fit (NegBin with item dispersion), then refits.
    censor_aware=False reproduces the naive 'sales = demand' approach (used as AT-01 evidence)."""

    def __init__(self, items, censor_aware=True, alpha=1e-3, n_iter=12):
        self.items = list(items)
        self.censor_aware = censor_aware
        self.alpha = alpha
        self.n_iter = n_iter if censor_aware else 0
        self.name = "glm_censored_em" if censor_aware else "glm_naive"

    def _fit_glm(self, X, y):
        return PoissonRegressor(alpha=self.alpha, max_iter=5000, fit_intercept=False).fit(X, y)

    def _fit_phi(self, df, y, mu, cens):
        pooled = _phi_mle(y, mu, cens)
        phi = {}
        for i in self.items:
            m = (df.item_id == i).to_numpy()
            phi[i] = 0.5 * _phi_mle(y[m], mu[m], cens[m]) + 0.5 * pooled if m.sum() >= 15 else pooled
        return phi

    def fit(self, df):
        X = build_X(df, self.items)
        y = df.units_sold.to_numpy(float)
        cens = df.censored.to_numpy(bool) if self.censor_aware else np.zeros(len(df), bool)
        item_arr = df.item_id.to_numpy()
        y_adj = y.copy()
        model = self._fit_glm(X, y_adj)
        phi = {i: 1.3 for i in self.items}
        for _ in range(self.n_iter):
            mu = np.clip(model.predict(X), 0.1, None)
            phi = self._fit_phi(df, y, mu, cens)
            new = y.copy()
            for k in np.where(cens)[0]:
                new[k] = max(y[k], cond_mean_geq(y[k], mu[k], phi[item_arr[k]]))
            y_adj = new
            model = self._fit_glm(X, y_adj)
        mu = np.clip(model.predict(X), 0.1, None)
        self.phi_ = self._fit_phi(df, y, mu, cens)
        self.glm_ = model
        self.y_adj_ = pd.Series(y_adj, index=df.index)
        self.columns_ = list(X.columns)
        return self

    def predict_mu(self, df):
        X = build_X(df, self.items)[self.columns_]
        return pd.Series(np.clip(self.glm_.predict(X), 0.1, None), index=df.index)

    def phi_for(self, item_id):
        return self.phi_[item_id]

    def quantile(self, df, tau):
        mu = self.predict_mu(df)
        return pd.Series([ppf(tau, m, self.phi_[i]) for m, i in zip(mu, df.item_id)], index=df.index)


class BoostedDemandModel:
    """Alternative candidate: gradient-boosted Poisson trees trained on the EM-corrected targets."""
    name = "hgb_poisson_on_em_targets"

    def __init__(self, items, seed=0):
        self.items = list(items)
        self.seed = seed

    def fit(self, df, y_adj, phi):
        self.phi_ = phi
        self.m_ = HistGradientBoostingRegressor(
            loss="poisson", max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=8,
            categorical_features=[0], random_state=self.seed)
        self.m_.fit(build_tree_X(df, self.items), y_adj.loc[df.index].to_numpy())
        return self

    def predict_mu(self, df):
        return pd.Series(np.clip(self.m_.predict(build_tree_X(df, self.items)), 0.1, None), index=df.index)

    def phi_for(self, item_id):
        return self.phi_[item_id]

    def quantile(self, df, tau):
        mu = self.predict_mu(df)
        return pd.Series([ppf(tau, m, self.phi_[i]) for m, i in zip(mu, df.item_id)], index=df.index)
