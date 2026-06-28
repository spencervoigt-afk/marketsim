"""
Streamlit front-end for the Human Potential Market Simulation.

Self-contained on purpose: no SQLite file. Streamlit Cloud's filesystem is
ephemeral and a single shared DB file would get clobbered across sessions,
so each browser session gets its own simulation living in st.session_state.

Run locally with:  streamlit run app.py
"""

import random
import time
from collections import defaultdict

import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Human Potential Market Sim", layout="wide")

PEOPLE = [
    ("Alex Rivera", 78),
    ("Jordan Kim", 62),
    ("Morgan Lee", 91),
    ("Casey Nguyen", 45),
    ("Taylor Brooks", 55),
    ("Sam Okafor", 84),
    ("Riley Chen", 70),
    ("Avery Patel", 38),
    ("Quinn Sullivan", 67),
    ("Dakota Reyes", 95),
]

AGENT_DEFS = [
    ("Momentum Max", "momentum", {"lookback_steps": 5, "buy_threshold_pct": 0.03, "sell_threshold_pct": -0.03}),
    ("Value Vera", "value", {"undervalued_pct": -0.10, "overvalued_pct": 0.10}),
    ("Contrary Cole", "contrarian", {"lookback_steps": 5, "buy_threshold_pct": -0.03, "sell_threshold_pct": 0.03}),
    ("Sector Sam", "sector_specialist", {"sector_person_ids": [1, 5, 7, 8], "buy_threshold_pct": -0.02, "sell_threshold_pct": 0.02}),
    ("Noisy Nora", "noise", {"buy_prob": 0.34, "sell_prob": 0.33}),
]

NUM_STEPS = 300
BASE_TRADE_QTY = 5
LIQUIDITY_CONSTANT = 300.0
MEAN_REVERSION_STRENGTH = 0.15
PRICE_NOISE_STD = 0.01
RATING_DRIFT_STD = 0.4
MAX_STEP_PCT_CHANGE = 0.08
MIN_PRICE = 0.5
NEWS_SHOCK_PROB = 0.02
NEWS_SHOCK_RANGE = (12, 28)
MARKER_VOLUME_THRESHOLD = 4
BASE_TICK_SECONDS = 0.5  # time per simulation step at 1x speed


def fair_value(rating: float) -> float:
    return rating + 5


def decide(agent, person_id, price_history, ratings):
    ptype = agent["personality_type"]
    params = agent["params"]
    history = price_history[person_id]
    price = history[-1]

    if ptype == "momentum":
        lookback = params["lookback_steps"]
        if len(history) <= lookback:
            return "hold", 0
        pct_change = (price - history[-lookback - 1]) / history[-lookback - 1]
        if pct_change > params["buy_threshold_pct"]:
            return "buy", min(pct_change / params["buy_threshold_pct"], 2)
        if pct_change < params["sell_threshold_pct"]:
            return "sell", min(pct_change / params["sell_threshold_pct"], 2)
        return "hold", 0

    if ptype == "contrarian":
        lookback = params["lookback_steps"]
        if len(history) <= lookback:
            return "hold", 0
        pct_change = (price - history[-lookback - 1]) / history[-lookback - 1]
        if pct_change < params["buy_threshold_pct"]:
            return "buy", min(pct_change / params["buy_threshold_pct"], 2)
        if pct_change > params["sell_threshold_pct"]:
            return "sell", min(pct_change / params["sell_threshold_pct"], 2)
        return "hold", 0

    if ptype == "value":
        fv = fair_value(ratings[person_id])
        pct_gap = (price - fv) / fv
        if pct_gap < params["undervalued_pct"]:
            return "buy", min(pct_gap / params["undervalued_pct"], 2)
        if pct_gap > params["overvalued_pct"]:
            return "sell", min(pct_gap / params["overvalued_pct"], 2)
        return "hold", 0

    if ptype == "sector_specialist":
        if person_id not in params["sector_person_ids"]:
            return "hold", 0
        window = history[-3:]
        short_ma = sum(window) / len(window)
        pct_gap = (price - short_ma) / short_ma
        if pct_gap < params["buy_threshold_pct"]:
            return "buy", min(abs(pct_gap) / abs(params["buy_threshold_pct"]), 2)
        if pct_gap > params["sell_threshold_pct"]:
            return "sell", min(pct_gap / params["sell_threshold_pct"], 2)
        return "hold", 0

    if ptype == "noise":
        roll = random.random()
        if roll < params["buy_prob"]:
            return "buy", random.uniform(0.5, 1.5)
        if roll < params["buy_prob"] + params["sell_prob"]:
            return "sell", random.uniform(0.5, 1.5)
        return "hold", 0

    raise ValueError(f"Unknown personality_type: {ptype}")


def init_state():
    person_ids = list(range(1, len(PEOPLE) + 1))
    names = {i + 1: name for i, (name, _) in enumerate(PEOPLE)}
    ratings = {i + 1: float(rating) for i, (_, rating) in enumerate(PEOPLE)}
    prices = {pid: fair_value(rating) for pid, rating in ratings.items()}
    price_history = {pid: [p] for pid, p in prices.items()}

    agent_ids = list(range(1, len(AGENT_DEFS) + 1))
    agent_names = {i + 1: name for i, (name, _, _) in enumerate(AGENT_DEFS)}
    agent_state = {
        i + 1: {"personality_type": ptype, "cash": 10000.0, "params": dict(params)}
        for i, (name, ptype, params) in enumerate(AGENT_DEFS)
    }
    holdings = defaultdict(int)
    networth_history = {aid: [10000.0] for aid in agent_ids}

    return {
        "person_ids": person_ids,
        "names": names,
        "ratings": ratings,
        "prices": prices,
        "price_history": price_history,
        "agent_ids": agent_ids,
        "agent_names": agent_names,
        "agent_state": agent_state,
        "holdings": holdings,
        "networth_history": networth_history,
        "step": 0,
        "buy_xy": [],
        "sell_xy": [],
        "shock_xy": [],
        "price_ylim": (min(prices.values()) * 0.7, max(prices.values()) * 1.3),
        "pnl_ylim": (8000.0, 12000.0),
    }


def net_worth(sim, agent_id):
    agent = sim["agent_state"][agent_id]
    holdings = sim["holdings"]
    prices = sim["prices"]
    mark_to_market = sum(holdings[(agent_id, pid)] * prices[pid] for pid in sim["person_ids"])
    return agent["cash"] + mark_to_market


def step_once(sim):
    step = sim["step"] + 1
    ratings = sim["ratings"]
    prices = sim["prices"]
    price_history = sim["price_history"]
    agent_state = sim["agent_state"]
    holdings = sim["holdings"]
    person_ids = sim["person_ids"]
    agent_ids = sim["agent_ids"]

    for pid in person_ids:
        new_rating = ratings[pid] + random.gauss(0, RATING_DRIFT_STD)
        if random.random() < NEWS_SHOCK_PROB:
            magnitude = random.uniform(*NEWS_SHOCK_RANGE) * random.choice([-1, 1])
            new_rating += magnitude
            sim["shock_xy"].append((step, pid, magnitude))
        ratings[pid] = max(1, min(100, new_rating))

    net_volume = defaultdict(int)
    for agent_id in agent_ids:
        agent = agent_state[agent_id]
        for pid in person_ids:
            action, conviction = decide(agent, pid, price_history, ratings)
            if action == "hold":
                continue

            qty = max(1, round(BASE_TRADE_QTY * conviction))
            price = prices[pid]

            if action == "buy":
                cost = qty * price
                if agent["cash"] < cost:
                    qty = int(agent["cash"] // price)
                    if qty <= 0:
                        continue
                    cost = qty * price
                agent["cash"] -= cost
                holdings[(agent_id, pid)] += qty
                net_volume[pid] += qty
            else:
                held = holdings[(agent_id, pid)]
                qty = min(qty, held)
                if qty <= 0:
                    continue
                proceeds = qty * price
                agent["cash"] += proceeds
                holdings[(agent_id, pid)] -= qty
                net_volume[pid] -= qty

    for pid in person_ids:
        price = prices[pid]
        fv = fair_value(ratings[pid])
        flow_pct = net_volume[pid] / LIQUIDITY_CONSTANT
        reversion_pct = MEAN_REVERSION_STRENGTH * (fv - price) / price
        noise_pct = random.gauss(0, PRICE_NOISE_STD)
        pct_change = max(-MAX_STEP_PCT_CHANGE, min(MAX_STEP_PCT_CHANGE, flow_pct + reversion_pct + noise_pct))
        new_price = max(MIN_PRICE, price * (1 + pct_change))
        prices[pid] = new_price
        price_history[pid].append(new_price)

        vol = net_volume.get(pid, 0)
        if vol >= MARKER_VOLUME_THRESHOLD:
            sim["buy_xy"].append((step, new_price))
        elif vol <= -MARKER_VOLUME_THRESHOLD:
            sim["sell_xy"].append((step, new_price))

    new_networth = {}
    for aid in agent_ids:
        nw = net_worth(sim, aid)
        sim["networth_history"][aid].append(nw)
        new_networth[aid] = nw

    pmin, pmax = sim["price_ylim"]
    pmin = min(pmin, min(prices.values()) * 0.95)
    pmax = max(pmax, max(prices.values()) * 1.05)
    sim["price_ylim"] = (pmin, pmax)

    nmin, nmax = sim["pnl_ylim"]
    nmin = min(nmin, min(new_networth.values()) * 0.95)
    nmax = max(nmax, max(new_networth.values()) * 1.05)
    sim["pnl_ylim"] = (nmin, nmax)

    sim["step"] = step


def draw(sim):
    fig, (ax_price, ax_pnl) = plt.subplots(2, 1, figsize=(11, 8), height_ratios=[2, 1])
    fig.subplots_adjust(hspace=0.35)

    for pid in sim["person_ids"]:
        ax_price.plot(sim["price_history"][pid], label=sim["names"][pid])

    if sim["buy_xy"]:
        xs, ys = zip(*sim["buy_xy"])
        ax_price.scatter(xs, ys, color="green", marker="^", s=10, alpha=0.35, label="Buy")
    if sim["sell_xy"]:
        xs, ys = zip(*sim["sell_xy"])
        ax_price.scatter(xs, ys, color="red", marker="v", s=10, alpha=0.35, label="Sell")
    if sim["shock_xy"]:
        xs, ys, _ = zip(*[(s, sim["price_history"][pid][s - 1], m) for s, pid, m in sim["shock_xy"]])
        ax_price.scatter(xs, ys, color="gold", marker="*", s=120, edgecolor="black",
                          linewidth=0.5, alpha=0.9, label="News Shock", zorder=5)

    ax_price.set_title(f"Live Market — Step {sim['step']}")
    ax_price.set_xlabel("Simulation Step")
    ax_price.set_ylabel("Price ($)")
    ax_price.set_xlim(0, NUM_STEPS)
    ax_price.set_ylim(*sim["price_ylim"])
    ax_price.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=8)
    ax_price.grid(True, alpha=0.3)

    for aid in sim["agent_ids"]:
        ax_pnl.plot(sim["networth_history"][aid], label=sim["agent_names"][aid])
    ax_pnl.set_title("Agent Net Worth")
    ax_pnl.set_xlabel("Simulation Step")
    ax_pnl.set_ylabel("Net Worth ($)")
    ax_pnl.set_xlim(0, NUM_STEPS)
    ax_pnl.set_ylim(*sim["pnl_ylim"])
    ax_pnl.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0, fontsize=8)
    ax_pnl.grid(True, alpha=0.3)

    return fig


# ---- Session state setup ----
if "sim" not in st.session_state:
    st.session_state.sim = init_state()
if "running" not in st.session_state:
    st.session_state.running = True
if "speed" not in st.session_state:
    st.session_state.speed = 1.0

st.title("Human Potential Market Simulation")
st.caption("Ten people, five rule-based trading agents, one made-up market. Refreshes live.")

col1, col2, col3 = st.columns([1, 1, 3])
with col1:
    label = "Pause" if st.session_state.running else "Play"
    if st.button(label, use_container_width=True):
        st.session_state.running = not st.session_state.running
with col2:
    if st.button("Reset Sim", use_container_width=True):
        st.session_state.sim = init_state()
        st.session_state.running = True
with col3:
    st.session_state.speed = st.slider("Speed", 0.25, 10.0, st.session_state.speed)

chart_spot = st.empty()
sim = st.session_state.sim
chart_spot.pyplot(draw(sim))
plt.close("all")

if st.session_state.running and sim["step"] < NUM_STEPS:
    interval = max(0.05, BASE_TICK_SECONDS / st.session_state.speed)
    while st.session_state.running and sim["step"] < NUM_STEPS:
        step_once(sim)
        chart_spot.pyplot(draw(sim))
        plt.close("all")
        time.sleep(interval)
elif sim["step"] >= NUM_STEPS:
    st.success(f"Simulation complete at step {NUM_STEPS}. Click Reset Sim to run again.")
