"""Agent 3 — Reality Injector.

Turns the swarm's *idealized* trade signals into pessimistic, real-world fills.

Friction model (all vectorized Pandas/NumPy — no per-row Python loops):
-----------------------------------------------------------------------
1. **0.05% spread tax** — every fill is crossed against mid at
   ``SPREAD = 0.0005``: buys pay ``price * (1 + SPREAD)`` and sells receive
   ``price * (1 - SPREAD)``. Applied on entry *and* exit legs.
2. **Worst-case next-bar-open fills** — a signal fired on bar ``t`` executes on
   bar ``t+1`` at whichever open is *worse for us*:
   buy  -> ``max(open[t], open[t+1])``   (we chase)
   sell -> ``min(open[t], open[t+1])``   (we dump into weakness)
   This is deliberately adversarial; it upper-bounds slippage from delayed
   execution rather than pretending we got the signal bar's price.
3. **Synthetic $1 commission per trade** — flat fee charged on every executed
   trade leg (entry or exit), regardless of size.

Input contract (produced by strategy agents / Agent 1 demo)::

    DataFrame indexed by DatetimeIndex with columns:
        timestamp : bar time            (optional if the index is a DatetimeIndex)
        signal    : +1 long / -1 short / 0 flat
        open      : bar open price      (required — drives the fill rules)
        qty       : shares traded       (optional; defaults to 1 share)

Output::

    add_friction(...) -> trades DataFrame with realistic fill prices,
                         per-trade friction cost, and net PnL.

Usage::

    python Agent_3_Reality_Injector.py     # self-contained synthetic demo
    from Agent_3_Reality_Injector import add_friction, FrictionConfig
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:  # Shared contract from Agent 1; fall back to literals if unavailable.
    from Agent_1_Data_Fetcher import SIGNAL_COL, TIMESTAMP_COL
except ImportError:  # pragma: no cover
    SIGNAL_COL, TIMESTAMP_COL = "signal", "timestamp"

logger = logging.getLogger("Agent_3_Reality_Injector")

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class FrictionConfig:
    """All knobs for the reality injection, in one frozen dataclass."""

    spread_pct: float = 0.0005      # 0.05% of notional, charged on every leg
    commission_usd: float = 1.0     # synthetic flat commission per trade leg
    qty_col: str = "qty"
    price_col: str = "price"
    default_qty: float = 1.0


# --------------------------------------------------------------------------- #
# Core injection
# --------------------------------------------------------------------------- #

def add_friction(signals: pd.DataFrame, cfg: FrictionConfig = FrictionConfig()) -> pd.DataFrame:
    """Apply spread tax, worst-case next-bar-open fills, and $1 commissions.

    Parameters
    ----------
    signals
        Bar-level DataFrame carrying ``signal`` (+1/-1/0) plus OHLC columns
        (``open`` required for the next-bar fill rule). See module docstring.

    Returns
    -------
    pd.DataFrame
        One row per *executed* trade, with columns:
        ``timestamp, side, qty, gross_price, fill_price, notional,
        spread_cost, commission, total_friction, net_pnl``
        where ``net_pnl`` is the signed cash-flow of that leg
        (buys negative, sells positive), already reduced by all friction.
    """
    if SIGNAL_COL not in signals.columns:
        raise ValueError(f"signals frame must contain a '{SIGNAL_COL}' column.")
    if "open" not in signals.columns:
        raise ValueError("signals frame must contain an 'open' column "
                         "(worst-case next-bar-open fills need bar prices).")

    df = signals.sort_index()

    # --- Time axis: prefer explicit timestamp column, else the DatetimeIndex.
    if TIMESTAMP_COL in df.columns:
        ts = pd.to_datetime(df[TIMESTAMP_COL])
    elif isinstance(df.index, pd.DatetimeIndex):
        ts = pd.Series(df.index, index=df.index)
    else:
        ts = pd.Series(np.arange(len(df), dtype="float64"), index=df.index)

    sig = df[SIGNAL_COL].to_numpy(dtype=np.float64)
    op = df["open"].to_numpy(dtype=np.float64)
    n = len(df)

    # --- Next-bar arrays (vectorized shift; last bar has no next -> NaN).
    nxt_op = np.full(n, np.nan)
    nxt_op[:-1] = op[1:]
    nxt_sig = np.full(n, np.nan)
    nxt_sig[:-1] = sig[1:]

    # A trade executes on bar t when the *decision* was made on bar t-1, i.e.
    # signal changes between t-1 and t. Entry direction comes from sig[t-1]->sig[t].
    prev_sig = np.full(n, np.nan)
    prev_sig[1:] = sig[:-1]
    change = (sig != prev_sig) & np.isfinite(prev_sig)          # bool array
    direction = np.where(change, np.sign(sig - np.nan_to_num(prev_sig)), 0.0)

    idx = np.flatnonzero(change)
    if idx.size == 0:
        logger.warning("No signal transitions found — nothing to execute.")
        return _empty_trades()

    d = direction[idx]                                           # +1 buy, -1 sell
    o0 = op[idx]                                                 # signal-bar open
    o1 = nxt_op[idx]                                             # next-bar open
    valid = np.isfinite(o1)                                      # drop last-bar signals
    idx, d, o0, o1 = idx[valid], d[valid], o0[valid], o1[valid]
    if idx.size == 0:
        return _empty_trades()

    # --- Rule 2: worst-case next-bar open.
    gross_price = np.where(d > 0, np.maximum(o0, o1), np.minimum(o0, o1))

    # --- Rule 1: 0.05% spread tax on top of the worst-case open.
    tax = np.where(d > 0, 1.0 + cfg.spread_pct, 1.0 - cfg.spread_pct)
    fill_price = gross_price * tax
    spread_cost = np.abs(fill_price - gross_price)

    # --- Quantity per trade (default 1 share if the frame omits it).
    if cfg.qty_col in df.columns:
        qty = df[cfg.qty_col].to_numpy(dtype=np.float64)[idx]
    else:
        qty = np.full(idx.size, cfg.default_qty)

    notional = fill_price * qty

    # --- Rule 3: synthetic $1 commission per trade leg.
    commission = np.full(idx.size, cfg.commission_usd)

    total_friction = spread_cost * qty + commission

    # Signed cash flow of each leg: buying costs money, selling returns it.
    gross_cash = -d * gross_price * qty
    net_pnl = gross_cash - total_friction

    trades = pd.DataFrame(
        {
            "timestamp": (ts.to_numpy()[idx] if isinstance(ts, pd.Series)
                          else np.asarray(ts)[idx]),
            "side": np.where(d > 0, "BUY", "SELL"),
            "qty": qty,
            "gross_price": gross_price,
            "fill_price": fill_price,
            "notional": notional,
            "spread_cost": spread_cost * qty,   # dollar spread tax for the whole leg
            "commission": commission,
            "total_friction": total_friction,
            "net_pnl": net_pnl,
        }
    )
    logger.info("Injected reality into %d trades | total friction $%.4f",
                len(trades), trades["total_friction"].sum())
    return trades.reset_index(drop=True)


def summarize(trades: pd.DataFrame) -> dict:
    """Portfolio-level friction report for downstream scoring agents."""
    if trades.empty:
        return {"trades": 0, "gross_pnl": 0.0, "friction": 0.0, "net_pnl": 0.0,
                "avg_friction_bps": 0.0}
    gross = trades["net_pnl"] + trades["total_friction"]      # undo friction
    friction = trades["total_friction"].sum()
    notional = trades["notional"].sum()
    return {
        "trades": int(len(trades)),
        "gross_pnl": float(gross.sum()),
        "friction": float(friction),
        "net_pnl": float(trades["net_pnl"].sum()),
        "avg_friction_bps": float(friction / notional * 1e4) if notional else 0.0,
    }


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=["timestamp", "side", "qty", "gross_price",
                                 "fill_price", "notional", "spread_cost",
                                 "commission", "total_friction", "net_pnl"])


# --------------------------------------------------------------------------- #
# Demo entry point (synthetic bars so the agent is testable offline)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    rng = np.random.default_rng(7)
    dates = pd.date_range("2026-11-02 09:30", periods=48, freq="h")
    px = 470 + np.cumsum(rng.normal(0, 0.8, dates.size))
    bars = pd.DataFrame({"open": px, "high": px + 0.5, "low": px - 0.5,
                         "close": px + rng.normal(0, 0.2, dates.size),
                         "volume": rng.integers(1e5, 1e6, dates.size)}, index=dates)
    # Toy mean-reversion signals: long below 20-MA, flat above.
    ma = bars["close"].rolling(20).mean()
    bars[SIGNAL_COL] = (bars["close"] < ma).astype(int)
    bars["qty"] = 100

    trades = add_friction(bars)
    print(trades.head(8).to_string(index=False))
    print("\nSummary:", summarize(trades))
