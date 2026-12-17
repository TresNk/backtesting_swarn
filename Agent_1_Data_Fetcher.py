"""Agent 1 — Data Fetcher.

Autonomous backtesting swarm for SPY (free ``yfinance`` data source).

Responsibilities
----------------
* Fetch **daily** and **hourly** OHLCV bars for a configurable ticker (default: SPY).
* Normalize columns, coerce dtypes, drop bad rows, and **handle missing bars**
  (calendar gaps are reindexed; price holes are forward-filled within tolerance,
  high/low bounds are repaired vectorially).
* **Fail safely**: raise :class:`DataQualityError` when the returned series is
  too short to backtest on, or when the fetch itself fails / returns empty data.
* Persist clean frames to CSV so downstream agents (and CI) never depend on a
  live network call.

The module doubles as the swarm's shared contract: it exposes the canonical
signal column names (:data:`SIGNAL_COL`, :data:`TIMESTAMP_COL`) that
``Agent_3_Reality_Injector.py`` consumes.

Usage
-----
    python Agent_1_Data_Fetcher.py                 # fetch -> ./data/*.csv
    from Agent_1_Data_Fetcher import fetch_spy     # programmatic use
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

try:  # yfinance is only needed for live fetches; cleaning/tests run without it.
    import yfinance as yf
except ImportError:  # pragma: no cover
    yf = None

# --------------------------------------------------------------------------- #
# Constants / shared contract
# --------------------------------------------------------------------------- #

TICKER_DEFAULT = "SPY"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

SIGNAL_COL = "signal"      # canonical position-signal column (+1 long / 0 flat / -1 short)
TIMESTAMP_COL = "timestamp"  # canonical trade-time column expected by Agent 3

OHLCV_COLS = ["open", "high", "low", "close", "volume"]

logger = logging.getLogger("Agent_1_Data_Fetcher")


class DataQualityError(RuntimeError):
    """Raised when fetched data is missing, empty, or too short to backtest."""


@dataclass(frozen=True)
class QualityConfig:
    """Minimum acceptable bar counts — anything shorter triggers a safe failure."""

    min_daily_bars: int = 252          # ~1 trading year
    min_hourly_bars: int = 6 * 21      # ~3 trading weeks of 6.5h sessions (65/half-day tolerant)
    max_gap_fill_hours: int = 96       # forward-fill price holes up to this many hours (weekends OK)
    max_zero_volume_ratio: float = 0.05  # abort if >5% of bars have zero/negative volume


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #

def _yf_download(ticker: str, *, period: str, interval: str, retries: int,
                 prepost: bool = False) -> pd.DataFrame:
    """Thin retry wrapper around ``yfinance.download`` with legacy column flattening."""
    if yf is None:
        raise DataQualityError("yfinance is not installed; cannot fetch live data.")

    last_err: Optional[BaseException] = None
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                tickers=ticker,
                period=period,
                interval=interval,
                auto_adjust=True,       # split/dividend-adjusted OHLC (standard for backtests)
                prepost=prepost,
                actions=False,
                progress=False,
                threads=False,
            )
            if df is not None and not df.empty:
                return df
            last_err = DataQualityError(
                f"yfinance returned an empty frame for {ticker} "
                f"(period={period}, interval={interval})."
            )
        except Exception as exc:  # noqa: BLE001 — network layer raises everything
            last_err = exc
            logger.warning("Fetch attempt %d/%d failed: %s", attempt, retries, exc)
        if attempt < retries:
            time.sleep(2.0 * attempt)   # linear backoff
    raise DataQualityError(f"Failed to fetch {ticker} ({interval}) after {retries} attempts: {last_err}")


def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance multi-index columns, lowercase them, and enforce dtypes."""
    df = raw.copy()

    # yfinance >= 0.2 returns MultiIndex columns like ('Close', 'SPY') — take level 0.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise DataQualityError(f"Fetched frame is missing OHLC columns: {sorted(missing)}")
    if "volume" not in df.columns:
        df["volume"] = np.nan

    df = df[OHLCV_COLS].astype("float64")

    # Guarantee a sorted, tz-naive DatetimeIndex (swarm works in exchange-local time).
    idx = pd.to_datetime(df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    df.index = idx
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # Drop rows with no usable close (bad prints); keep NaN volume for the filler.
    df = df[np.isfinite(df["close"].to_numpy())]
    return df


# --------------------------------------------------------------------------- #
# Missing-bar handling (vectorized)
# --------------------------------------------------------------------------- #

def handle_missing_bars(df: pd.DataFrame, freq: str,
                        max_gap_fill: Optional[pd.Timedelta] = None) -> pd.DataFrame:
    """Repair gaps on the *observed* bar sequence — fully vectorized.

    yfinance emits bars only for sessions that traded (and hourly bars only
    inside market hours), so we deliberately do **not** reindex onto a naive
    wall-clock calendar — that would fabricate thousands of dead bars around
    nights/weekends/holidays and corrupt volume checks. Instead:

    * Duplicate timestamps are collapsed (keep last print).
    * Price holes *within* the observed sequence are forward-filled, but stale
      prices beyond ``max_gap_fill`` stay NaN (a genuine outage must not
      masquerade as data); those rows are dropped afterwards.
    * High/Low are repaired against Open/Close so every bar satisfies
      ``high >= max(open, close)`` and ``low <= min(open, close)``.
    * Missing volume becomes 0 (no trades recorded).
    """
    out = df.copy()

    # Bar-count fill limit derived from the median observed spacing (e.g. 1 day
    # for daily bars, 1 hour for hourly bars) so the tolerance is time-based.
    tol = max_gap_fill if max_gap_fill is not None else pd.Timedelta(days=7)
    steps = np.diff(out.index.asi8)
    median_step = pd.Timedelta(int(np.median(steps))) if steps.size else pd.Timedelta(freq)
    limit = max(1, int(tol / median_step))

    price_cols = ["open", "high", "low", "close"]
    out[price_cols] = out[price_cols].ffill(limit=limit)

    # Vectorized OHLC consistency repair.
    body_hi = out[["open", "close"]].max(axis=1)
    body_lo = out[["open", "close"]].min(axis=1)
    out["high"] = np.maximum(out["high"].to_numpy(), body_hi.to_numpy())
    out["low"] = np.minimum(out["low"].to_numpy(), body_lo.to_numpy())

    out["volume"] = out["volume"].fillna(0.0)

    # Rows still NaN after the fill limit are true outages — drop them so
    # downstream agents never divide by NaN.
    out = out.dropna(subset=price_cols)
    out.index.name = "datetime"
    return out


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

def validate(df: pd.DataFrame, label: str, min_bars: int,
             cfg: QualityConfig = QualityConfig()) -> pd.DataFrame:
    """Fail safely on short/dirty data; return the frame untouched when healthy."""
    n = len(df)
    if n == 0:
        raise DataQualityError(f"[{label}] No bars remaining after cleaning — aborting.")
    if n < min_bars:
        raise DataQualityError(
            f"[{label}] Only {n} bars available; minimum is {min_bars}. "
            f"Refusing to backtest on too little history."
        )

    zero_vol = float((df["volume"] <= 0).mean())
    if zero_vol > cfg.max_zero_volume_ratio:
        raise DataQualityError(
            f"[{label}] {zero_vol:.1%} of bars have zero/negative volume "
            f"(limit {cfg.max_zero_volume_ratio:.0%}) — data looks broken."
        )

    nonpos = int((df["close"] <= 0).sum())
    if nonpos:
        raise DataQualityError(f"[{label}] {nonpos} bars have non-positive close prices.")

    logger.info("[%s] %d bars, %s -> %s | OK", label, n,
                df.index[0].date(), df.index[-1].date())
    return df


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def fetch_spy(period_daily: str = "10y", period_hourly: str = "60d",
              retries: int = 3, cfg: QualityConfig = QualityConfig(),
              ticker: str = TICKER_DEFAULT) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch, clean, gap-fill, and validate daily + hourly bars for ``ticker``.

    Returns ``(daily, hourly)`` — both indexed by tz-naive session datetimes.
    Raises :class:`DataQualityError` on any fetch/quality failure.
    """
    daily_raw = _yf_download(ticker, period=period_daily, interval="1d", retries=retries)
    hourly_raw = _yf_download(ticker, period=period_hourly, interval="60m",
                              retries=retries, prepost=False)

    daily = validate(handle_missing_bars(_normalize(daily_raw), freq="B"),
                     f"{ticker}-1d", cfg.min_daily_bars, cfg)
    hourly = validate(handle_missing_bars(_normalize(hourly_raw), freq="h"),
                      f"{ticker}-60m", cfg.min_hourly_bars, cfg)
    return daily, hourly


def save(frames: dict, out_dir: str = DATA_DIR) -> dict:
    """Write each named frame to ``<out_dir>/<name>.csv``; returns the paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for name, df in frames.items():
        path = os.path.join(out_dir, f"{name}.csv")
        df.to_csv(path)
        paths[name] = path
        logger.info("Saved %d rows -> %s", len(df), path)
    return paths


def load(out_dir: str = DATA_DIR) -> dict:
    """Load previously saved frames (offline mode for Agent 3 / unit tests)."""
    frames = {}
    for name in ("spy_daily", "spy_hourly"):
        path = os.path.join(out_dir, f"{name}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            frames[name] = df
    if not frames:
        raise DataQualityError(f"No cached data in {out_dir}; run fetch first.")
    return frames


# --------------------------------------------------------------------------- #
# Demo entry point
# --------------------------------------------------------------------------- #

def _demo_signals(df: pd.DataFrame, fast: int = 20, slow: int = 100) -> pd.DataFrame:
    """Tiny SMA-crossover just to show the signal schema Agent 3 expects."""
    sig = (df["close"].rolling(fast).mean() > df["close"].rolling(slow).mean())
    out = df.copy()
    trades = sig.astype(int).diff().abs()          # 1 on entries/exits, NaN before warmup
    out[SIGNAL_COL] = trades.fillna(0).astype(int)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        daily, hourly = fetch_spy()
        paths = save({"spy_daily": daily, "spy_hourly": hourly})
        preview = _demo_signals(daily)
        print(preview.tail(3).to_string())
        print(f"\nAgent 1 complete. Artifacts: {paths}")
    except DataQualityError as exc:
        logger.error("Safe failure: %s", exc)
        raise SystemExit(1)
