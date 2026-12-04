"""Quality check on pragmatiq tokenizer output (stand-in for the assignment's
foundation_model_data_pipeline_validation notebook, which is not on this machine).

    python validate_tokenized.py $W/tokenized_cut [--latest 2028-12-31] [--earliest 2000-01-01]

Checks: files read and share one schema; no null or duplicate users; token ids are
whole numbers inside the vocabulary with no [PAD]/[MASK] and <1% [UNK]; key/value/
position lists line up with their offsets; timestamps plausible and in time order;
hour / day-of-week / day-of-month in range. Ends with one overall PASS/WARNING/FAIL.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

PAD, MASK, UNK = 0, 1, 2
results: list[tuple[str, str, str]] = []


def check(name: str, ok: bool, detail: str = "", warn: bool = False) -> None:
    results.append((name, "PASS" if ok else ("WARNING" if warn else "FAIL"), detail))


def flat(col) -> np.ndarray:
    return pc.list_flatten(col).to_numpy(zero_copy_only=False)


def us(d: str) -> int:
    return int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.UTC).timestamp() * 1_000_000)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tok_dir")
    ap.add_argument("--latest", default=None, help="latest plausible timestamp; default today + 1 year")
    ap.add_argument("--earliest", default="2000-01-01")
    a = ap.parse_args()
    root = Path(a.tok_dir)
    latest = us(a.latest) if a.latest else int((dt.datetime.now(dt.UTC) + dt.timedelta(days=365)).timestamp() * 1e6)
    earliest = us(a.earliest)

    vocab = json.loads((root / "tokenizer" / "tokenizer.json").read_text())["vocab_size"]
    files = sorted((root / "shards").glob("*.parquet"))
    check("shards: files present", bool(files), f"{len(files)} files")
    schemas, readable = set(), 0
    for f in files:
        try:
            schemas.add(str(pq.read_schema(f)))
            readable += 1
        except Exception as e:  # noqa: BLE001
            check(f"read {f.name}", False, repr(e))
    check("shards: all readable", readable == len(files))
    check("shards: one schema", len(schemas) == 1, f"{len(schemas)} distinct")

    users, n_unk, n_tok, n_ev = [], 0, 0, 0
    bad = {k: 0 for k in ("ids_range", "pad_mask", "align", "offsets", "ts_order", "ts_window",
                          "hour", "dow", "dom", "nulls")}
    ts_min, ts_max = None, None
    for f in files:
      for t in (pq.ParquetFile(f).read_row_group(i) for i in range(pq.ParquetFile(f).num_row_groups)):
        users += t.column("user_id").to_pylist()
        bad["nulls"] += sum(t.column(c).null_count for c in t.column_names)
        for pre in ("", "prof_"):
            k = flat(t.column(f"{pre}key_ids")); v = flat(t.column(f"{pre}value_ids"))
            p = flat(t.column(f"{pre}positions"))
            ids = np.concatenate([k, v])
            bad["ids_range"] += int(((ids < 0) | (ids >= vocab)).sum())
            bad["pad_mask"] += int(np.isin(v, [PAD, MASK]).sum())
            n_unk += int((v == UNK).sum()); n_tok += len(v)
            bad["align"] += int(not (len(k) == len(v) == len(p)))
        for r in range(t.num_rows):
            row = {c: t.column(c)[r].as_py() for c in ("key_ids", "event_offsets", "event_ts",
                                                         "prof_key_ids", "prof_offsets")}
            for keys, offs in ((row["key_ids"], row["event_offsets"]), (row["prof_key_ids"], row["prof_offsets"])):
                o = np.asarray(offs)
                if len(o) and (o[0] != 0 or np.any(np.diff(o) < 0) or o[-1] != len(keys)):
                    bad["offsets"] += 1
            ets = np.asarray(row["event_ts"])
            n_ev += len(ets)
            if len(row["event_offsets"]) != len(ets) + 1:
                bad["align"] += 1
            if len(ets):
                bad["ts_order"] += int(np.any(np.diff(ets) < 0))
                bad["ts_window"] += int(((ets < earliest) | (ets > latest)).sum())
                ts_min = ets.min() if ts_min is None else min(ts_min, ets.min())
                ts_max = ets.max() if ts_max is None else max(ts_max, ets.max())
        for c, lo, hi in (("hour", 0, 23), ("dow", 0, 6), ("dom", 1, 31)):
            x = flat(t.column(c)); bad[c] += int(((x < lo) | (x > hi)).sum())

    check("users: no nulls in any column", bad["nulls"] == 0, f"{bad['nulls']} nulls")
    check("users: no duplicate user_id", len(users) == len(set(users)), f"{len(users):,} users")
    check("tokens: ids are ints inside vocab", bad["ids_range"] == 0, f"vocab {vocab}, {bad['ids_range']} out of range")
    check("tokens: no [PAD]/[MASK] values", bad["pad_mask"] == 0, f"{bad['pad_mask']} found")
    unk = n_unk / max(n_tok, 1)
    check("tokens: [UNK] < 1%", unk < 0.01, f"{unk:.4%} of {n_tok:,} value tokens")
    check("structure: key/value/position lists aligned", bad["align"] == 0, f"{bad['align']} mismatches")
    check("structure: offsets valid", bad["offsets"] == 0, f"{bad['offsets']} bad")
    fmt = lambda x: dt.datetime.fromtimestamp(x / 1e6, dt.UTC).strftime("%Y-%m-%d") if x is not None else "-"
    check("event_ts: in time order per user", bad["ts_order"] == 0, f"{bad['ts_order']} users out of order")
    check("event_ts: dates in plausible window", bad["ts_window"] == 0,
          f"range {fmt(ts_min)} .. {fmt(ts_max)}; window {fmt(earliest)} .. {fmt(latest)}")
    for c in ("hour", "dow", "dom"):
        check(f"calendar: {c} in range", bad[c] == 0, f"{bad[c]} out of range")

    w = max(len(r[0]) for r in results)
    for n, s, d in results:
        print(f"{s:<8} {n:<{w}}  {d}")
    statuses = {s for _, s, _ in results}
    overall = "FAIL" if "FAIL" in statuses else ("WARNING" if "WARNING" in statuses else "PASS")
    print(f"\n{sum(s == 'PASS' for _, s, _ in results)} PASS, {sum(s == 'FAIL' for _, s, _ in results)} FAIL; "
          f"{n_ev:,} events. OVERALL: {overall}")
    return 0 if overall != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
