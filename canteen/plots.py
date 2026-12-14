import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .distribution import ppf
from .paths import FIG, ensure_dirs

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})


def _items(cfg):
    return [i["item_id"] for i in cfg["items"]]


def eda_plots(ledger, cfg):
    ensure_dirs()
    u = ledger[ledger.usable]
    items = _items(cfg)
    # Figure 1: daily sales, censored (sold-out) days highlighted
    fig, axs = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for ax, i in zip(axs.ravel(), items):
        g = u[u.item_id == i]
        ax.plot(g.service_date, g.units_sold, color="#4c78a8", lw=1, label="units sold")
        c = g[g.censored]
        ax.scatter(c.service_date, c.units_sold, color="#e45756", s=18, zorder=3, label="sold out (censored)")
        ax.set_title(i, fontsize=9)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("Figure 1 - Daily units sold per item; red = stock-out, true demand is higher")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / "fig1_daily_sales_censoring.png")
    plt.close(fig)

    # Figure 2: stock-out rate by item and event flag
    fig, ax = plt.subplots(figsize=(8, 4))
    piv = u.groupby(["item_id", "event_flag"]).censored.mean().unstack().reindex(items) * 100
    piv.columns = ["no event" if c == 0 else "event day" for c in piv.columns]
    piv.plot(kind="bar", ax=ax, color=["#72b7b2", "#f58518"][:len(piv.columns)])
    ax.set_ylabel("% of service days sold out")
    ax.set_title("Figure 2 - Stock-out frequency by item and event flag")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_stockout_rate.png")
    plt.close(fig)

    # Figure 3: weekday profile of observed sales
    fig, ax = plt.subplots(figsize=(8, 4))
    for i in items:
        g = u[u.item_id == i].groupby("day_of_week").units_sold.mean()
        ax.plot(["Mon", "Tue", "Wed", "Thu", "Fri"], g.reindex(range(5)).values, marker="o", label=i)
    ax.set_ylabel("mean units sold")
    ax.set_title("Figure 3 - Weekday seasonality of observed sales")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_weekday_profile.png")
    plt.close(fig)


def holdout_plot(hold, D, rec_mu, model, base, cfg):
    ensure_dirs()
    items = _items(cfg)
    lo_t = (1 - cfg["forecast_interval"]) / 2
    fig, axs = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for ax, i in zip(axs.ravel(), items):
        m = (hold.item_id == i).to_numpy()
        h = hold[m]
        x = h.service_date.to_numpy()
        mu = rec_mu[m].to_numpy()
        phi = model.phi_for(i)
        lo = [ppf(lo_t, v, phi) for v in mu]
        hi = [ppf(1 - lo_t, v, phi) for v in mu]
        ax.fill_between(x, lo, hi, color="#4c78a8", alpha=0.2, label=f"{int(cfg['forecast_interval'] * 100)}% interval")
        ax.plot(x, mu, color="#4c78a8", label="model mean")
        ax.plot(x, base[m].to_numpy(), color="#999999", ls="--", label="rolling baseline")
        ax.scatter(x, D[m].to_numpy(), color="black", s=14, label="demand (scoring)", zorder=3)
        c = h.censored.to_numpy()
        ax.scatter(x[c], h.units_sold.to_numpy()[c], color="#e45756", marker="x", s=24,
                   label="observed sales (sold out)", zorder=4)
        ax.set_title(i, fontsize=9)
    axs[0, 0].legend(fontsize=6)
    fig.suptitle("Holdout forecasts vs demand (red x = stock-out: observed sales understate demand)")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / "fig4_holdout_forecast.png")
    plt.close(fig)


def policy_plot(sim):
    ensure_dirs()
    fig, ax = plt.subplots(figsize=(8, 4))
    names = [p.split("_", 1)[0] + "\n" + p.split("_", 1)[1].replace("_", " ") for p in sim.policy]
    ax.bar(names, sim.waste_cost, label="waste cost", color="#f58518")
    ax.bar(names, sim.lost_sales_cost, bottom=sim.waste_cost, label="lost-sales cost", color="#4c78a8")
    ax.set_ylabel("cost over holdout horizon")
    ax.set_title("Figure 5 - Policy comparison: waste vs lost sales")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig5_policy_costs.png")
    plt.close(fig)
