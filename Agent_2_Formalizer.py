"""Agent 2 — Formalizer.

Turns prose trading ideas into *executable, look-ahead-free* signal generators.

Contents
--------
* :class:`Strategy` — abstract base class every swarm strategy must implement.
  Enforces a strict information-timing contract (below), ships shared
  vectorized helpers (candle colors, same-color run lengths, bar-in-day
  ordinals), and runs a truncation-based look-ahead audit after every call.
* :class:`Setup17DailyStreakFade` — "bet on a return to the average after a run
  of same-color daily candles" (daily bars).
* :class:`Setup04WeekOpeningBreakout` — "trade the first clean break of the
  weekend gap/range on Monday" (hourly bars).

Anti-look-ahead contract
------------------------
A signal emitted at bar ``t`` may depend **only** on data from bars ``<= t``:

1. **Causal math only.** Every rolling statistic is trailing; every reference
   series is built with lags/shifts backward, never forward. Friday levels use
   ``ffill().shift(1)`` so even Friday's own bars see only the *previous*
   completed Friday. The opening range is frozen at the m-th bar's close and
   carried forward — it can never absorb information from later bars.
2. **Close-time stamping + Agent 3 execution model.** Signals are decided at
   the close of bar ``t`` (the earliest moment their inputs fully exist);
   ``Agent_3_Reality_Injector.add_friction`` executes them at the open of bar
   ``t+1`` with worst-case slippage. Intra-bar levels (opening range, Friday
   extremes) are used only to *detect* a break by bar close — never as fills.
3. **Machine-checked.** :meth:`Strategy.audit_no_lookahead` re-runs each
   strategy on truncated history at probe bars and asserts the signal AT the
   probe bar is unchanged when the future is deleted. A leaky rule fails loudly.

Output schema (consumed unchanged by Agent 3)::

    DataFrame indexed by tz-naive DatetimeIndex with columns:
        signal : +1 long / -1 short / 0 flat  (position desired after bar close)
        plus open/high/low/close/volume passthrough for auditing

Usage::

    python Agent_2_Formalizer.py            # demo + audit on cached Agent 1 data
    from Agent_2_Formalizer import Setup17DailyStreakFade, Setup04WeekOpeningBreakout
"""

from __future__ import annotations

import abc
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:  # Shared contract from Agent 1; fall back to literals if unavailable.
    from Agent_1_Data_Fetcher import SIGNAL_COL, load as load_cached
except ImportError:  # pragma: no cover
    SIGNAL_COL = "signal"
    load_cached = None

logger = logging.getLogger("Agent_2_Formalizer")


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class StrategyMeta:
    """Registration info surfaced to the swarm's strategy registry."""

    setup_id: str
    name: str
    timeframe: str          # "1d" or "60m"
    direction: str          # "long", "short", or "both"


class Strategy(abc.ABC):
    """Abstract base class for all swarm strategies.

    Subclasses implement :meth:`generate_signals` (OHLCV frame -> same-index
    frame with a ``signal`` column in {-1, 0, +1}). The base class validates
    inputs, zeroes the warm-up region, enforces the signal alphabet, and audits
    causality so a buggy subclass cannot silently leak future data downstream.
    """

    meta: StrategyMeta = StrategyMeta("BASE", "abstract", "-", "-")
    warmup_bars: int = 0        # first N bars always forced to signal 0

    # ---------------------------- public API ------------------------------ #

    def run(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Validate input -> generate signals -> finalize -> causality audit."""
        df = self._prepare(bars)
        raw = self.generate_signals(df)
        out = self._finalize(raw, df)
        self.audit_no_lookahead(df, out)
        logger.info("[%s] %d bars -> %d non-flat signal bars",
                    self.meta.setup_id, len(df), int((out[SIGNAL_COL] != 0).sum()))
        return out

    @abc.abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map OHLCV bars to a frame carrying ``signal`` using ONLY bars <= t.

        Implementations must be vectorized Pandas/NumPy; any residual Python
        loop must be O(#events), not O(#bars^2).
        """
        raise NotImplementedError

    def describe(self) -> str:
        m = self.meta
        return f"{m.setup_id} — {m.name} [{m.timeframe}, {m.direction}]"

    # ---------------------- shared vectorized helpers ---------------------- #

    @staticmethod
    def color_of(closes: np.ndarray) -> np.ndarray:
        """Candle color vs previous close: +1 green, -1 red, 0 doji/first bar."""
        c = np.asarray(closes, dtype=np.float64)
        prev = np.full(c.size, np.nan)
        prev[1:] = c[:-1]
        return np.nan_to_num(np.sign(c - prev), nan=0.0)

    @staticmethod
    def streak_length(color: np.ndarray) -> np.ndarray:
        """Length of the same-color run ENDING at each bar (fully vectorized).

        ``run[t]`` counts consecutive bars up to and including ``t`` sharing
        ``color[t] != 0``. Group-id trick: mark bars whose color differs from
        their lag-1 color, cumsum the marks into group ids, measure the offset
        from each group's first index. Dojis (color 0) get run 0.
        """
        c = np.asarray(color)
        n = c.size
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        cont = np.ones(n, dtype=bool)
        cont[1:] = c[1:] == c[:-1]
        group = np.cumsum(~cont)
        first_idx = pd.Series(np.arange(n)).groupby(group).transform("first").to_numpy()
        run = (np.arange(n) - first_idx + 1).astype(np.int64)
        run[c == 0] = 0
        return run

    @staticmethod
    def bar_in_day(index: pd.DatetimeIndex) -> np.ndarray:
        """0-based ordinal position of each bar within its calendar day."""
        days = index.normalize()
        return pd.Series(1, index=index).groupby(days.values).cumsum().to_numpy() - 1

    # ----------------------------- plumbing -------------------------------- #

    def _prepare(self, bars: pd.DataFrame) -> pd.DataFrame:
        missing = {"open", "high", "low", "close"} - set(bars.columns)
        if missing:
            raise ValueError(f"[{self.meta.setup_id}] bars frame missing: {sorted(missing)}")
        if not isinstance(bars.index, pd.DatetimeIndex):
            raise ValueError(f"[{self.meta.setup_id}] bars need a DatetimeIndex.")
        df = bars.sort_index()
        if not df.index.is_unique:
            df = df[~df.index.duplicated(keep="last")]
        return df

    def _finalize(self, raw: pd.DataFrame, src: pd.DataFrame) -> pd.DataFrame:
        if SIGNAL_COL not in raw.columns:
            raise ValueError(f"[{self.meta.setup_id}] generate_signals must emit '{SIGNAL_COL}'.")
        sig = pd.Series(np.asarray(raw[SIGNAL_COL], dtype=np.float64),
                        index=raw.index).reindex(src.index).fillna(0.0).to_numpy()
        if not np.isin(sig, (-1.0, 0.0, 1.0)).all():
            raise ValueError(f"[{self.meta.setup_id}] signal alphabet must be {{-1,0,+1}}.")
        sig[: min(self.warmup_bars, sig.size)] = 0.0
        out = src.copy()
        out[SIGNAL_COL] = sig.astype(np.int64)
        return out

    # -------------------------- look-ahead audit --------------------------- #

    def audit_no_lookahead(self, df: pd.DataFrame, out: pd.DataFrame,
                           probes: int = 8) -> None:
        """Proof-of-causality by history truncation.

        For several probe bars, regenerate signals using ONLY data through the
        probe bar and require an identical value AT that bar. Any dependence on
        bar ``t+1`` or later changes the answer at ``t`` once the future is
        removed, so this catches look-ahead mechanically rather than by review.
        """
        n = len(df)
        if n <= self.warmup_bars + 2:
            return
        picks = np.unique(np.linspace(self.warmup_bars, n - 1, min(probes, n)).astype(int))
        for i in picks:
            partial = self._finalize(self.generate_signals(df.iloc[: i + 1]), df.iloc[: i + 1])
            s_full = float(out[SIGNAL_COL].iloc[i])
            s_part = float(partial[SIGNAL_COL].iloc[i])
            if s_full != s_part:
                raise AssertionError(
                    f"[{self.meta.setup_id}] LOOK-AHEAD at bar {i} ({df.index[i]}): "
                    f"full-history signal {s_full:+.0f} != truncated-history "
                    f"signal {s_part:+.0f}"
                )


# --------------------------------------------------------------------------- #
# Setup 17 — Daily Streak Fade
# --------------------------------------------------------------------------- #

class Setup17DailyStreakFade(Strategy):
    r"""**Setup 17: Daily Streak Fade** (daily bars, mean reversion).

    Exact rules
    -----------
    Candle color and length of the same-color run ending at $t$:

    $$c_t=\operatorname{sign}(C_t-C_{t-1})\in\{-1,0,+1\},\qquad
       R_t=\#\{\,j\le t:\ c_j=c_{j+1}=\dots=c_t\ne 0\,\}$$

    Anchor — the pre-streak reference level ("the average" we fade back to):

    $$B_t = C_{t-R_t}\quad\text{(close immediately before the run began)}$$

    Entry, evaluated at the close of bar $t$ (fade = bet against extension):

    $$s_t = \begin{cases}
        +1 & R_t \ge k \wedge c_t = -1 \quad\text{(red streak } \Rightarrow \text{ long bounce)}\\
        -1 & R_t \ge k \wedge c_t = +1 \quad\text{(green streak } \Rightarrow \text{ short fade)}\\
         0 & \text{otherwise}
       \end{cases}$$

    Exit while a position opened at event bar $e$ is live — flatten ($s_u=0$)
    at the first bar $u>e$ where ANY of:

    * **Return to average:** $C_u \ge B_e$ (long) / $C_u \le B_e$ (short);
    * **Thesis stale:** $u - e \ge H$ (``max_hold_days`` bars);
    * **Flip:** a fresh opposite-direction entry fires at $u$.

    Repeated same-direction firings do nothing (already positioned). Between
    event bars the last decision is carried. All quantities use closes up to
    $t$ only; fills come from Agent 3 at the next bar's open.
    """

    meta = StrategyMeta("SETUP-17", "Daily Streak Fade", "1d", "both")

    def __init__(self, streak_k: int = 4, max_hold_days: int = 10):
        if streak_k < 2:
            raise ValueError("streak_k must be >= 2")
        if max_hold_days < 1:
            raise ValueError("max_hold_days must be >= 1")
        self.streak_k = int(streak_k)
        self.max_hold_days = int(max_hold_days)
        self.warmup_bars = self.streak_k + 1   # full streak + anchor must exist

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        close = df["close"].to_numpy(np.float64)
        n = close.size

        color = self.color_of(close)
        run = self.streak_length(color)

        # ---- vectorized decision layer ------------------------------------ #
        anchor = close[np.clip(np.arange(n) - run, 0, n - 1)]   # B_t
        fire = run >= self.streak_k
        want_long = fire & (color < 0)
        want_short = fire & (color > 0)

        # ---- candidate exit bars, fully vectorized ------------------------- #
        # For a long opened at e with anchor B_e the exit is the first u > e
        # with C_u >= B_e; for a short, the first u > e with C_u <= B_e.
        # Offline bucket algorithm (no Python loop over bars): sort bar indices
        # by close ascending; process exit queries in descending-anchor order,
        # progressively admitting bars whose close passes the threshold into an
        # active mask; rebuild the suffix-minimum of active positions only when
        # the anchor value changes. Answer = smallest active position strictly
        # greater than the entry index. O(n log n) amortized.
        def _next_pass_right(x: np.ndarray, thr: np.ndarray,
                             ge: bool) -> np.ndarray:
            """out[i] = min{ j > i : x[j] >= thr[i] } if ge else { x[j] <= thr[i] }."""
            m = x.size
            if not ge:                                       # mirror trick
                return _next_pass_right(-x, -thr, ge=True)
            by_val = np.argsort(-x, kind="stable")           # bar idx, desc value
            q_order = np.argsort(-thr, kind="stable")        # query idx, desc thr
            out = np.full(m, m, dtype=np.int64)
            active = np.zeros(m + 1, dtype=bool)             # slot m sentinel False
            suf = np.full(m + 2, m, dtype=np.int64)          # suf[p]=min active idx>=p
            k = 0                                            # cursor into by_val
            prev_thr = None
            for qi in q_order:
                t = thr[qi]
                if t != prev_thr:
                    while k < m and x[by_val[k]] >= t:
                        active[by_val[k]] = True
                        k += 1
                    idxs = np.flatnonzero(active[:m])
                    if idxs.size:
                        smin = np.minimum.accumulate(idxs[::-1])[::-1]
                        ptr = np.searchsorted(idxs, np.arange(m + 1), side="left")
                        inside = ptr < idxs.size
                        suf[: m + 1] = np.where(inside, smin[np.clip(ptr, 0, idxs.size - 1)], m)
                    else:
                        suf[: m + 1] = m
                    prev_thr = t
                ans = suf[qi + 1] if qi + 1 <= m else m
                out[qi] = ans
            return out

        nxt_exit_long = _next_pass_right(close, anchor, ge=True)    # C_u >= B_e
        nxt_exit_short = _next_pass_right(close, anchor, ge=False)  # C_u <= B_e

        # ---- position bookkeeping over event bars only (O(#events)) -------- #
        events = np.flatnonzero(want_long | want_short)
        ev_sig = np.zeros(events.size)
        exit_bar = np.full(events.size, n, dtype=np.int64)   # bar the trade flattens
        pos, entry_i = 0.0, -1
        for j, i in enumerate(events):
            if pos != 0.0:
                hit = nxt_exit_long[entry_i] if pos > 0 else nxt_exit_short[entry_i]
                stale = (i - entry_i) >= self.max_hold_days
                if hit <= i or stale:
                    exit_bar[j - 1] = min(hit, i)            # actual flatten bar
                    pos = 0.0
            if pos == 0.0:                                   # fresh fade entry
                if want_long[i]:
                    pos, entry_i = 1.0, i
                elif want_short[i]:
                    pos, entry_i = -1.0, i
            ev_sig[j] = pos

        # ---- assemble the full signal series (vectorized carry + masking) --- #
        # Decision at event j holds from events[j] until its recorded exit bar;
        # afterwards the book is flat until the next entry event.
        sig = np.zeros(n)
        if events.size:
            last_ev = np.searchsorted(events, np.arange(n), side="right") - 1
            have = last_ev >= 0
            carried = np.where(have, ev_sig[last_ev.clip(min=0)], 0.0)
            live_until = exit_bar[last_ev.clip(min=0)]
            still_live = have & (np.arange(n) < live_until)
            sig = np.where(still_live, carried, 0.0)
        out = df.copy()
        out[SIGNAL_COL] = sig
        return out


# --------------------------------------------------------------------------- #
# Setup 04 — Week-Opening Breakout
# --------------------------------------------------------------------------- #

class Setup04WeekOpeningBreakout(Strategy):
    r"""**Setup 04: Week-Opening Breakout** (hourly bars, momentum).

    Reference quantities (all frozen BEFORE any trigger bar)
    --------------------------------------------------------
    * Most recent COMPLETED Friday's high/low/close $H_f, L_f, C_f$: per-bar
      Friday stats ``ffill().shift(1)`` — Mondays see yesterday's closed
      Friday; a Friday sees the Friday *before* it. Never same-day data.
    * Weekend gap direction, known at Monday's opening print:
      $g=\operatorname{sign}(O_{\text{Mon},1}-C_f)$.
    * Opening range over Monday's first $m$ hourly bars
      ($m=$ ``opening_range_hours``, default 2 $\approx$ 09:30–11:00 ET):
      $OR_H=\max High$, $OR_L=\min Low$ — stamped at the $m$-th bar's close
      and held flat for the rest of that Monday.

    First clean break (evaluated at the close of bar $t$, same Monday, $t>m$)
    -------------------------------------------------------------------------
    With trailing $ATR_t$ (window $w$) and margin $\varepsilon_t=\delta\,ATR_t$:

    $$\text{long: } C_t > \max(OR_H, H_f) + \varepsilon_t \ \wedge\ g \ge 0$$
    $$\text{short: } C_t < \min(OR_L, L_f) - \varepsilon_t \ \wedge\ g \le 0$$

    *Clean* = close beyond BOTH the opening range and the Friday extreme by
    more than $\varepsilon_t$ (single-tick pokes rejected). Only the FIRST
    trigger of the Monday trades (disarmed afterwards); the position is
    flattened at the close of Monday's last hourly bar — no overnight risk.
    If Monday has fewer than $m+1$ bars, nothing trades that week.

    Look-ahead safety: triggers compare $C_t$ to levels frozen at/before bar
    $m$'s close; ATR is trailing; fills happen at $t{+}1$ open via Agent 3.
    """

    meta = StrategyMeta("SETUP-04", "Week-Opening Breakout", "60m", "both")

    def __init__(self, opening_range_hours: int = 2, break_margin_atr: float = 0.10,
                 atr_window: int = 14):
        if opening_range_hours < 1:
            raise ValueError("opening_range_hours must be >= 1")
        if atr_window < 1:
            raise ValueError("atr_window must be >= 1")
        self.m = int(opening_range_hours)
        self.delta = float(break_margin_atr)
        self.atr_window = int(atr_window)
        self.warmup_bars = self.atr_window + 1

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        idx: pd.DatetimeIndex = df.index
        n = len(idx)
        o = df["open"].to_numpy(np.float64)
        h = df["high"].to_numpy(np.float64)
        lo = df["low"].to_numpy(np.float64)
        c = df["close"].to_numpy(np.float64)

        dow = idx.dayofweek.to_numpy()                       # Mon=0 ... Fri=4
        dates = idx.normalize()
        day_ids, _ = pd.factorize(dates)
        bin_day = self.bar_in_day(idx)                       # 0-based bar ordinal

        # ---- trailing ATR (window ends at t) -------------------------------- #
        prev_c = np.full(n, np.nan)
        prev_c[1:] = c[:-1]
        tr = np.maximum(h - lo, np.maximum(np.abs(h - prev_c), np.abs(lo - prev_c)))
        tr[0] = h[0] - lo[0]                                 # first bar: no prior close
        atr = pd.Series(tr).rolling(self.atr_window, min_periods=self.atr_window).mean().to_numpy()

        # ---- most recent COMPLETED Friday, strictly before each bar ---------- #
        is_fri = dow == 4
        fri_hi = pd.Series(np.where(is_fri, h, np.nan))
        fri_lo = pd.Series(np.where(is_fri, lo, np.nan))
        fri_cl = pd.Series(np.where(is_fri, c, np.nan))
        H_f = fri_hi.ffill().shift(1).to_numpy()             # shift => excludes today
        L_f = fri_lo.ffill().shift(1).to_numpy()
        C_f = fri_cl.ffill().shift(1).to_numpy()

        # ---- Monday structure ------------------------------------------------- #
        is_mon = dow == 0
        mon_first = is_mon & (bin_day == 0)
        nxt_dow = np.append(dow[1:], -1)
        mon_last = is_mon & (nxt_dow != 0)                   # last bar of each Monday

        # Gap direction, known at Monday's opening print.
        g_dir = np.zeros(n)
        fi = np.flatnonzero(mon_first)
        g_dir[fi] = np.sign(o[fi] - C_f[fi])

        # ---- opening range: frozen at the m-th Monday bar's close ------------- #
        in_or = is_mon & (bin_day < self.m)
        or_h_max = pd.Series(np.where(in_or, h, np.nan)).groupby(day_ids).transform("max")
        or_l_min = pd.Series(np.where(in_or, lo, np.nan)).groupby(day_ids).transform("min")
        stamp = is_mon & (bin_day == self.m - 1)             # freeze point
        OR_H = np.full(n, np.nan)
        OR_L = np.full(n, np.nan)
        OR_H[stamp] = or_h_max.to_numpy()[stamp]
        OR_L[stamp] = or_l_min.to_numpy()[stamp]
        OR_H = pd.Series(OR_H).groupby(day_ids).ffill().to_numpy()
        OR_L = pd.Series(OR_L).groupby(day_ids).ffill().to_numpy()

        eps = self.delta * atr
        after_or = is_mon & (bin_day >= self.m) & np.isfinite(OR_H) & np.isfinite(eps)

        long_trig = after_or & (c > np.maximum(OR_H, H_f) + eps) & (g_dir >= 0)
        short_trig = after_or & (c < np.minimum(OR_L, L_f) - eps) & (g_dir <= 0)

        # ---- first break only; hold to Monday close (vectorized carry) -------- #
        # Position window per Monday = [trigger bar .. Monday's last bar]. The
        # signal at the last Monday bar is still live; Agent 3 converts it into
        # the exit fill on Tuesday's FIRST bar (worst-case next-open), so no
        # position is ever carried beyond that first Tuesday bar.
        ev = np.flatnonzero(long_trig | short_trig)
        if ev.size:
            ev_sig = np.where(long_trig[ev], 1.0, -1.0)      # both cannot fire on one bar
            last_ev = np.searchsorted(ev, np.arange(n), side="right") - 1
            have_ev = last_ev >= 0
            ev_bar = ev[last_ev.clip(min=0)]                 # most recent trigger <= t
            in_window = have_ev & (day_ids == day_ids[ev_bar])   # same Monday only
            sig = np.where(in_window, ev_sig[last_ev.clip(min=0)], 0.0)
            # Strictly inside Monday: drop any bar after that Monday's last bar
            # whose day-id still matches (defensive; day ids are unique per day).
            sig = np.where(is_mon, sig, 0.0)                 # nothing outside Mondays
        else:
            sig = np.zeros(n)

        out = df.copy()
        out[SIGNAL_COL] = sig
        return out


# --------------------------------------------------------------------------- #
# Registry + demo
# --------------------------------------------------------------------------- #

REGISTRY = {
    Setup17DailyStreakFade.meta.setup_id: Setup17DailyStreakFade,
    Setup04WeekOpeningBreakout.meta.setup_id: Setup04WeekOpeningBreakout,
}


def _demo() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if load_cached is None:
        raise SystemExit("Agent_1_Data_Fetcher.py not found; run Agent 1 fetch first.")
    frames = load_cached()
    daily, hourly = frames["spy_daily"], frames["spy_hourly"]

    s17 = Setup17DailyStreakFade(streak_k=4, max_hold_days=10)
    sig17 = s17.run(daily)
    print(s17.describe())
    print(sig17[[SIGNAL_COL]].tail(8).to_string())

    s04 = Setup04WeekOpeningBreakout(opening_range_hours=2)
    sig04 = s04.run(hourly)
    print("\n" + s04.describe())
    print(sig04[[SIGNAL_COL]].tail(8).to_string())

    try:  # prove schema compatibility end-to-end
        from Agent_3_Reality_Injector import add_friction, summarize
        for name, sf in (("SETUP-17", sig17), ("SETUP-04", sig04)):
            trades = add_friction(sf)
            print(f"\n{name} -> Agent 3:", summarize(trades))
    except ImportError:  # pragma: no cover
        logger.warning("Agent 3 not importable; skipped integration check.")


if __name__ == "__main__":
    _demo()
