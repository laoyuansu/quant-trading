"""Build a 2015-2026 full-market feature panel for the round-6 IC diagnosis.

Round 5 could only compare five calendar years, and 2026 was the only year with
the "everything got dull at once" shape. Five points with one odd one out cannot
separate a one-off market state from the first step of a structural decline.

The way out is more history. The bar partitions go back to 2015-01-05 -- eleven
years before the evaluation window -- and the frozen feature code is
backward-looking, so the same fifteen columns can be recomputed over all of it
without touching a fingerprint module. That turns a 5-point question into an
11-point one, which is what makes a falsifiable A/B test possible.

Built in symbol chunks. ``build_features`` reindexes each symbol onto the full
calendar and holds every symbol's frame at once; on 5,482 securities that peaked
above the 12 GiB available here and died with an ArrayMemoryError. Each chunk is
written out as float32 and only the fifteen features plus the label are kept, so
the merged panel is ~0.9 GiB instead of the ~5 GiB a float64 full-feature frame
needs.

This script only builds and caches the panel. It trains nothing and writes no
experiment ledger entry.

Output (under ``_tmp`` because it is regenerable working material):
    _tmp/ic_regime/panel_<first>_<last>.parquet
    _tmp/ic_regime/panel_meta.json
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_stock.features import FEATURES, build_features, build_labels  # noqa: E402

OUT = ROOT / "_tmp" / "ic_regime"
HORIZON = 5
CHUNK = 400          # securities per pass; tuned to stay far below the memory cap


def load_bars(paths: list[Path], first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    pieces = []
    for path in paths:
        frame = pd.read_parquet(path, filters=[("date", ">=", first), ("date", "<=", last)])
        if not frame.empty:
            pieces.append(frame)
    if not pieces:
        return pd.DataFrame()
    bars = pd.concat(pieces, ignore_index=True)
    bars["date"] = pd.to_datetime(bars["date"])
    bars["symbol"] = bars["symbol"].astype(str).str.zfill(6)
    return bars.drop_duplicates(["date", "symbol"], keep="last")


def attach_context(panel: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    """Add the descriptors the right-tail analysis needs.

    ``board`` and ``ipo_date`` are as-of-today metadata from the securities
    master, not point-in-time facts. They are used only to *describe* the sample
    (new listing share, board mix), never as a trading signal, so the look-ahead
    is harmless -- but it is recorded here so a later reader does not mistake it
    for a tradable field.
    """
    panel = panel.merge(master, left_on="symbol", right_index=True, how="left")
    panel["ipo_date"] = pd.to_datetime(panel["ipo_date"], errors="coerce")
    panel["listing_age_days"] = (panel["date"] - panel["ipo_date"]).dt.days.astype("float32")
    return panel


def build(first: str, last: str, bar_dir: Path, securities_csv: Path) -> Path:
    first_ts, last_ts = pd.Timestamp(first), pd.Timestamp(last)
    # Warm-up: 120 calendar days before the requested start so ma_gap_60 is
    # defined from the first row of the panel proper.
    warm = first_ts - pd.Timedelta(days=120)
    paths = sorted(bar_dir.glob("*.parquet"))
    if not paths:
        raise RuntimeError(f"没有行情分区：{bar_dir}")

    master = pd.read_csv(securities_csv, dtype=str).fillna("")
    master["symbol"] = master["symbol"].astype(str).str.zfill(6)
    master = master.drop_duplicates("symbol", keep="last").set_index("symbol")[["board", "ipo_date"]]

    OUT.mkdir(parents=True, exist_ok=True)
    chunk_dir = OUT / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for stale in chunk_dir.glob("*.parquet"):
        stale.unlink()

    written = []
    t_all = time.time()
    for start in range(0, len(paths), CHUNK):
        batch = paths[start:start + CHUNK]
        bars = load_bars(batch, warm, last_ts)
        if bars.empty:
            continue
        features = build_features(bars)
        labels = build_labels(bars, HORIZON)[["date", "symbol", "next_return", "target"]]
        part = features[["date", "symbol", *FEATURES]].merge(
            labels, on=["date", "symbol"], how="left", validate="one_to_one")
        part = part.loc[part["date"] >= first_ts].copy()
        if part.empty:
            continue
        for column in FEATURES:
            part[column] = part[column].astype("float32")
        part["next_return"] = part["next_return"].astype("float32")
        part["target"] = part["target"].astype("float32")
        part = attach_context(part, master)
        part["symbol"] = part["symbol"].astype("string")
        path = chunk_dir / f"chunk_{start:05d}.parquet"
        part.to_parquet(path, index=False)
        written.append(path)
        del bars, features, labels, part
        print(f"[chunk {start // CHUNK + 1:>2}] {len(batch)} securities "
              f"({time.time() - t_all:.0f}s elapsed)", flush=True)

    if not written:
        raise RuntimeError("没有任何可用分块")
    panel = pd.concat([pd.read_parquet(p) for p in written], ignore_index=True)
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)

    path = OUT / f"panel_{first_ts.date()}_{last_ts.date()}.parquet"
    panel.to_parquet(path, index=False)

    meta = {
        "first": str(first_ts.date()), "last": str(last_ts.date()), "horizon": HORIZON,
        "rows": int(len(panel)), "securities": int(panel["symbol"].nunique()),
        "sessions": int(panel["date"].nunique()),
        "labelled_rows": int(panel["target"].notna().sum()),
        "years": {str(y): int(n) for y, n in panel.groupby(panel["date"].dt.year).size().items()},
        "features": list(FEATURES),
        "built_at": pd.Timestamp.now().isoformat(),
    }
    (OUT / "panel_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    for stale in written:
        stale.unlink()
    print(f"[panel] {len(panel):,} rows -> {path}  ({time.time() - t_all:.0f}s)", flush=True)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first", default="2015-01-05")
    parser.add_argument("--last", default="2026-10-29")
    parser.add_argument("--bar-dir", default=str(ROOT / "data/market/bars"))
    parser.add_argument("--securities", default=str(ROOT / "data/market/securities.csv"))
    args = parser.parse_args()
    build(args.first, args.last, Path(args.bar_dir), Path(args.securities))


if __name__ == "__main__":
    main()
