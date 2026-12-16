"""
Shared helpers for the robustness figures (Figure 6 and Figure 7).

Daily social-interaction networks -> largest connected component (LCC) per day
-> logarithmic fit  LCC = a * log(day) + b  per seed -> seed-level confidence
intervals (Student t, n = number of seeds).
"""

import math
from functools import lru_cache

import networkx as nx
import numpy as np
from datasets import load_dataset
from scipy import stats
from scipy.optimize import curve_fit


REPOSITORY = "cmudrc/incose-paper-data"
POPULATION_INDEX = 3  # population = 40
HOUSEHOLD_INDEX = {1: 0, 5: 1, 10: 2}
SEED_INDICES = (0, 1, 2)
IMPACT_INDEX = {
    ("control", 0): 0,
    ("critical", 5): 1,
    ("critical", 15): 2,
    ("critical", 25): 3,
    ("random", 5): 4,
    ("random", 15): 5,
    ("random", 25): 6,
}

# Matplotlib style shared with Figure 4 (matplotlib defaults, bold titles and labels)
STYLE = {
    "font.size": 12,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
}

# Impact types: Figure 4's default matplotlib palette
IMPACT_COLORS = {"control": "tab:blue", "critical": "tab:orange", "random": "tab:green"}
IMPACT_LABELS = {"control": "Control", "critical": "Critical Impact", "random": "Random Impact"}

# Household sizes: ordinal, so one sequential hue (distinct from the impact colors)
HOUSEHOLD_COLORS = {1: "#b39ddb", 5: "#7e57c2", 10: "#4527a0"}
HOUSEHOLD_MARKERS = {1: "o", 5: "s", 10: "^"}


def scenario_name(household_size, seed_index, impact_type, impact_level):
    impact = IMPACT_INDEX[(impact_type, impact_level)]
    return f"{POPULATION_INDEX}_{HOUSEHOLD_INDEX[household_size]}_{seed_index}_{impact}"


def _load(name, file_name):
    return load_dataset(REPOSITORY, data_files=f"{name}/{file_name}")["train"].to_pandas()


@lru_cache(maxsize=None)
def daily_lcc(household_size, seed_index, impact_type, impact_level):
    """
    Return (days, lcc) for one run. Only days with at least one interaction are
    included, as in the original analysis. The market is node 0.
    """
    name = scenario_name(household_size, seed_index, impact_type, impact_level)
    agents = _load(name, "agents.csv")
    edges = _load(name, "transactions.csv")
    edges.columns = ["n1", "n2", "amount", "resource_type", "t_step"]

    nodes = agents["agent_id"].astype(int).tolist() + [0]
    edges["day"] = edges["t_step"].astype(int).apply(lambda t: math.ceil(t / 86400))

    days, lcc = [], []
    for day, group in edges.groupby("day", sort=True):
        G = nx.Graph()
        G.add_nodes_from(nodes)
        G.add_edges_from(zip(group["n1"].astype(int), group["n2"].astype(int)))
        days.append(day)
        lcc.append(len(max(nx.connected_components(G), key=len)))
    return np.array(days, dtype=float), np.array(lcc, dtype=float)


def log_model(x, a, b):
    return a * np.log(x) + b


def fit_log(x, y):
    """Return (a, b, r_squared) for y = a*log(x) + b."""
    (a, b), _ = curve_fit(log_model, x, y)
    residual = np.sum((y - log_model(x, a, b)) ** 2)
    total = np.sum((y - np.mean(y)) ** 2)
    return a, b, 1 - residual / total


def seed_ci(values, level):
    """Mean and half-width of the two-sided `level` CI across seeds (Student t)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = values.mean()
    half = stats.t.ppf(0.5 + level / 2, n - 1) * values.std(ddof=1) / math.sqrt(n)
    return mean, half


def scenario_fits(household_size, impact_type, impact_level):
    """Per-seed series and fits for one scenario."""
    runs = []
    for seed in SEED_INDICES:
        x, y = daily_lcc(household_size, seed, impact_type, impact_level)
        a, b, r2 = fit_log(x, y)
        runs.append({"seed": seed, "x": x, "y": y, "a": a, "b": b, "r2": r2})
    return runs
