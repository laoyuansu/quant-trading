"""Download the dragon-tiger (龙虎榜) disclosure history from Eastmoney.

Why this dataset
----------------
The previous round closed with a blunt statement: further feature work needs a
different *input*, not another combination of OHLCV. The obvious candidate is
the "main force" (主力) flow decomposition -- super-large / large / medium /
small order buckets -- that Eastmoney sells in the app.

That data is not obtainable for this project's purpose. Checked directly:

* ``push2his.eastmoney.com/api/qt/stock/fflow/daykline/get`` returns at most
  **121 rows** per security regardless of ``lmt``. Every security tested came
  back 121 rows starting 2026-05-06. It is a rolling half-year window.
* ``RPT_DMSK_TS_STOCKNEW`` (the cross-section behind the app's 主力 page) holds
  **only the current session**. Filtering ``TRADE_DATE='2026-06-10'`` returns 0
  rows; only the latest day exists.

So the full history of main-force flow is precisely what the paid tier sells.
The evaluation window here is 2025-10-09 to 2026-10-21 (251 sessions); the free
flow feed would cover 114 of those sessions and cannot be backfilled. Half a
year of history is not a dataset, it is a demo.

The dragon-tiger list is the same *kind* of evidence -- named seats, disclosed
because the move was large, with buy/sell totals and an institutional flag --
and it is free back to 2004-06-25 with 270,249 rows. It is not the same thing
as order-size flow: it only observes securities that tripped a disclosure
threshold, roughly 3-6% of the market on a given day. That selectivity is a
real limitation and it is why the screen that follows judges it in portfolio
terms rather than by correlation.

Forward-looking columns must never reach a feature
--------------------------------------------------
The API returns ``D1_/D2_/D3_/D5_/D10_/D20_/D30_CLOSE_ADJCHRATE`` -- the
security's realised return *after* the disclosure date, precomputed for the
website's own display. They are the future. ``FORWARD_COLUMNS`` is subtracted
explicitly rather than merely left unselected, so that a later change to
``columns=ALL`` cannot quietly reintroduce them.

Storage
-------
Raw rows go to ``data/market/lhb/`` which is git-ignored alongside the rest of
the third-party market data; the manifest records count, range and digest. The
repository keeps the fetcher and the findings, not the vendor's rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quant_stock.data import PROJECT_ROOT

ROOT = PROJECT_ROOT
OUT = ROOT / "data" / "market" / "lhb"
BASE = "https://datacenter-web.eastmoney.com/api/data/v1/get"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
    "Referer": "https://data.eastmoney.com/",
}

#: Realised returns and hit-rate statistics measured *after* the disclosure
#: date. Data to be dropped, not features to be used -- see the module docstring.
FORWARD_COLUMNS = [f"D{n}_CLOSE_ADJCHRATE" for n in (1, 2, 3, 5, 10, 20, 30)] + [
    "RISE_PROBABILITY_3DAY",          # 席位过去 3 日上涨概率：由未来数据统计得出
    "TOTAL_BUYER_SALESTIMES_3DAY",    # 同类席位 3 日买卖次数：同样是事后口径
]

#: Everything the daily disclosure table offers that is knowable on the session
#: itself. ``EXPLAIN`` is a human sentence ("3家机构买入，成功率41.69%") whose
#: second half is forward-looking, so it is fetched for auditing but never
#: parsed into a feature.
DETAIL_COLUMNS = [
    "TRADE_DATE", "SECURITY_CODE", "SECUCODE", "SECURITY_NAME_ABBR", "MARKET",
    "TRADE_MARKET", "CLOSE_PRICE", "CHANGE_RATE", "TURNOVERRATE",
    "ACCUM_AMOUNT", "DEAL_AMOUNT_RATIO", "DEAL_NET_RATIO",
    "BILLBOARD_BUY_AMT", "BILLBOARD_SELL_AMT", "BILLBOARD_NET_AMT",
    "BILLBOARD_DEAL_AMT", "FREE_MARKET_CAP",
    "EXPLANATION", "EXPLAIN", "CHANGE_TYPE", "TRADE_ID",
]

#: The seat-level tables. ``OPERATEDEPT_NAME == "机构专用"`` is the institutional
#: seat; its net is the closest free analogue to "main force net buying".
#:
#: There is no ``SECURITY_NAME_ABBR`` on these reports -- naming one column the
#: table lacks makes the whole request return zero rows rather than erroring, so
#: the list has to be exactly what the endpoint serves.
SEAT_COLUMNS = [
    "TRADE_DATE", "SECURITY_CODE", "SECUCODE",
    "OPERATEDEPT_CODE", "OPERATEDEPT_NAME", "EXPLANATION",
    "CLOSE_PRICE", "CHANGE_RATE", "ACCUM_AMOUNT",
    "BUY", "SELL", "NET", "CHANGE_TYPE", "TRADE_ID",
]

PAGE_SIZE = 500          # the server caps pageSize at 500
REQUEST_PAUSE = 0.12     # seconds between pages; the endpoint is not rate-limited but be polite
MAX_RETRIES = 4
WORKERS = 8              # seat tables run 2,654 pages each; serial would be ~26 min per table


def _get(url: str, retries: int = MAX_RETRIES) -> dict:
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_all(report: str, columns: list[str], start: str | None, end: str | None,
              progress_every: int = 50) -> pd.DataFrame:
    """Page through one datacenter report and return every row.

    Pagination is stable because the underlying table is settled history, so a
    page index means the same rows from one request to the next. The final count
    is verified against what arrived -- a silently truncated download would
    poison every downstream number and is worth the assertion.
    """
    filters = []
    if start:
        filters.append(f"(TRADE_DATE>='{start}')")
    if end:
        filters.append(f"(TRADE_DATE<='{end}')")
    filter_text = "".join(filters)

    def page_url(page: int) -> str:
        query = {
            "reportName": report,
            "columns": ",".join(columns),
            "pageNumber": str(page),
            "pageSize": str(PAGE_SIZE),
            "sortColumns": "TRADE_DATE",
            "sortTypes": "1",
        }
        if filter_text:
            query["filter"] = filter_text
        return f"{BASE}?{urllib.parse.urlencode(query)}"

    def fetch_page(page: int) -> list[dict]:
        payload = _get(page_url(page))
        result = payload.get("result") or {}
        return result.get("data") or []

    # The row count and page count come from the first page; every later request
    # can then be issued in parallel because the underlying table is settled
    # history and a page index means the same rows from one call to the next.
    first = _get(page_url(1))
    result = first.get("result") or {}
    total = int(result.get("count") or 0)
    pages = int(result.get("pages") or 0)
    print(f"  [{report}] {total:,} rows over {pages:,} pages, {WORKERS} workers", flush=True)
    if not total or not pages:
        raise RuntimeError(
            f"{report} 返回 0 行。多半是所列字段与表不符；请求的字段为 {columns}")

    batches: dict[int, list[dict]] = {1: result.get("data") or []}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(fetch_page, page): page for page in range(2, pages + 1)}
        done = 1
        for future in as_completed(futures):
            page = futures[future]
            try:
                batches[page] = future.result()
            except Exception as error:
                raise RuntimeError(f"{report} 第 {page} 页下载失败：{error}") from error
            done += 1
            if done % progress_every == 0 or done == pages:
                print(f"  [{report}] page {done}/{pages}", flush=True)

    frames = [pd.DataFrame(batches[page]) for page in sorted(batches) if batches[page]]
    if not frames:
        # An unknown column does not raise -- the endpoint just answers with an
        # empty result. Saying so beats returning an empty frame that downstream
        # code would quietly aggregate into zeros.
        raise RuntimeError(
            f"{report} 返回 0 行。多半是所列字段与表不符；"
            f"请求的字段为 {columns}")
    frame = pd.concat(frames, ignore_index=True)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise RuntimeError(f"{report} 缺少请求的字段：{missing}")
    if total is not None and len(frame) != total:
        raise RuntimeError(
            f"{report} 下载不完整：接口报 {total:,} 行，实际拿到 {len(frame):,} 行")
    return frame


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise types and drop every column that encodes the future."""
    leaked = [column for column in frame.columns if column in FORWARD_COLUMNS]
    if leaked:
        # Kept as an explicit failure rather than a silent drop: the only way a
        # forward column appears here is that someone changed the column list.
        raise ValueError(f"下载结果里出现未来收益列，必须移除：{leaked}")

    frame = frame.copy()
    frame["TRADE_DATE"] = pd.to_datetime(frame["TRADE_DATE"])
    frame["symbol"] = frame["SECURITY_CODE"].astype(str).str.zfill(6)
    for column in ("CLOSE_PRICE", "CHANGE_RATE", "TURNOVERRATE", "ACCUM_AMOUNT",
                   "DEAL_AMOUNT_RATIO", "DEAL_NET_RATIO", "BILLBOARD_BUY_AMT",
                   "BILLBOARD_SELL_AMT", "BILLBOARD_NET_AMT", "BILLBOARD_DEAL_AMT",
                   "FREE_MARKET_CAP", "BUY", "SELL", "NET"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def digest(frame: pd.DataFrame) -> str:
    """Content hash over the stable identity columns, independent of row order."""
    key = frame[["TRADE_DATE", "symbol"]].copy()
    for extra in ("CHANGE_TYPE", "TRADE_ID", "OPERATEDEPT_CODE"):
        if extra in frame.columns:
            key[extra] = frame[extra].astype(str)
    key = key.sort_values(list(key.columns)).reset_index(drop=True)
    return hashlib.sha256(key.to_csv(index=False).encode("utf-8")).hexdigest()


def write_manifest(path: Path, frame: pd.DataFrame, source: dict) -> None:
    record = {
        "files": {path.name: {
            "sha256": digest(frame),
            "rows": int(len(frame)),
            "columns": list(map(str, frame.columns)),
            "earliest": str(frame["TRADE_DATE"].min().date()),
            "latest": str(frame["TRADE_DATE"].max().date()),
            "securities": int(frame["symbol"].nunique()),
        }},
        "source": source,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "forward_columns_removed": FORWARD_COLUMNS,
    }
    (path.parent / "manifest.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--what", choices=("detail", "seats", "both"), default="detail")
    parser.add_argument("--start", default=None, help="YYYY-MM-DD，默认取全部历史")
    parser.add_argument("--end", default=None)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    source = {"provider": "eastmoney-datacenter", "endpoint": BASE,
              "note": "龙虎榜披露数据；主力资金流历史为滚动 121 交易日，不可回溯，故改用本表。"}

    if args.what in ("detail", "both"):
        print("[detail] RPT_DAILYBILLBOARD_DETAILSNEW", flush=True)
        raw = fetch_all("RPT_DAILYBILLBOARD_DETAILSNEW", DETAIL_COLUMNS, args.start, args.end)
        frame = clean(raw)
        before = len(frame)
        # One security can be disclosed several times on one session (different
        # trigger reasons). The per-date aggregate below is what carries the
        # disclosure totals, so identical repeats are dropped but distinct
        # triggers are kept for auditing.
        frame = frame.drop_duplicates(
            subset=["TRADE_DATE", "symbol", "CHANGE_TYPE", "BILLBOARD_NET_AMT"]).reset_index(drop=True)
        print(f"  rows {before:,} -> {len(frame):,} after de-dup, "
              f"{frame['symbol'].nunique():,} securities, "
              f"{frame['TRADE_DATE'].min().date()} – {frame['TRADE_DATE'].max().date()}", flush=True)
        path = OUT / "detail.parquet"
        frame.to_parquet(path, index=False)
        write_manifest(path, frame, source)
        print(f"[detail] {path}", flush=True)

    if args.what in ("seats", "both"):
        for report, name in (("RPT_BILLBOARD_DAILYDETAILSBUY", "seats_buy"),
                             ("RPT_BILLBOARD_DAILYDETAILSSELL", "seats_sell")):
            print(f"[seats] {report}", flush=True)
            raw = fetch_all(report, SEAT_COLUMNS, args.start, args.end)
            frame = clean(raw)
            frame = frame.drop_duplicates(
                subset=["TRADE_DATE", "symbol", "OPERATEDEPT_CODE", "BUY", "SELL"]).reset_index(drop=True)
            print(f"  {len(frame):,} rows, {frame['symbol'].nunique():,} securities", flush=True)
            path = OUT / f"{name}.parquet"
            frame.to_parquet(path, index=False)
            write_manifest(path, frame, source)
            print(f"[seats] {path}", flush=True)


if __name__ == "__main__":
    main()
