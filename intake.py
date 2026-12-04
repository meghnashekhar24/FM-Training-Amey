"""Intake: raw client tables -> pragmatiq contract (events.parquet, profiles.parquet).

Generic converter; all client decisions live in the mapping YAML.

    python intake.py check RAW --mapping mapping.yaml --now 2027-10-01 --out report.json
    python intake.py run   RAW --mapping mapping.yaml --now 2027-10-01 --out OUT_DIR

The clock (--now) is fixed for reproducibility: every row dated at or after it is
dropped, so a cut-date run sees no data from the prediction window.

Raw tables are partitioned by customer range (same file names in every table), so we
process one partition at a time: memory stays bounded and, with partitions visited in
customer order, the output is grouped by user and sorted by (user_id, ts) as pragmatiq
requires.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

EVENTS_SCHEMA = pa.schema([
    pa.field("user_id", pa.string(), nullable=False),
    pa.field("ts", pa.timestamp("us"), nullable=False),
    pa.field("source", pa.string(), nullable=False),
    pa.field("fields", pa.map_(pa.string(), pa.string()), nullable=False),
])
PROFILES_SCHEMA = pa.schema([
    pa.field("user_id", pa.string(), nullable=False),
    pa.field("as_of", pa.timestamp("us"), nullable=False),
    pa.field("attributes", pa.map_(pa.string(), pa.string()), nullable=False),
    pa.field("lifelong", pa.list_(pa.struct([pa.field("key", pa.string()),
                                             pa.field("ts", pa.timestamp("us"))])), nullable=False),
])
SOURCES = {"transaction", "app", "trading", "communication"}
KV = pl.Struct({"key": pl.String, "value": pl.String})


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- value handling
def as_str(col: str) -> pl.Expr:
    """Render any column as a contract string value (null stays null)."""
    return pl.col(col).cast(pl.String)


def to_ts(col: str, dtype: pl.DataType) -> pl.Expr:
    e = pl.col(col)
    if dtype == pl.Date:
        e = e.cast(pl.Datetime("us"))
    return e.cast(pl.Datetime("us")).alias("ts")


def kv(key: str, value: pl.Expr) -> pl.Expr:
    return pl.when(value.is_not_null()).then(pl.struct(key=pl.lit(key), value=value)).otherwise(None)


def pack_fields(items: list[pl.Expr]) -> pl.Expr:
    """List of {key,value} with null entries removed."""
    return pl.concat_list(items).list.drop_nulls().alias("fields")


def numeric_cols(schema: pl.Schema, cols: list[str]) -> list[str]:
    return [c for c in cols if schema[c].is_numeric()]


def fmt_value(col: str, dtype: pl.DataType) -> pl.Expr:
    if isinstance(dtype, pl.Decimal) or dtype.is_float():
        # plain decimal string; drop trailing zeros so 12.50 and 12.5 match
        return pl.col(col).cast(pl.Float64).round(4).cast(pl.String)
    if dtype == pl.Boolean:
        return pl.col(col).cast(pl.String).str.to_lowercase()
    return as_str(col)


# ---------------------------------------------------------------- shapes
def event_stream(name: str, spec: dict, df: pl.DataFrame, key: str, dims: dict) -> pl.DataFrame:
    tscol = spec["ts"]
    if "enrich" in spec:
        en = spec["enrich"]
        d = dims[en["table"]].select([en["join_on"], *[pl.col(s).alias(t) for s, t in en["fields"].items()]])
        df = df.join(d, on=en["join_on"], how="left")
    items = [kv("kind", pl.lit(name))]
    for c in spec["fields"]:
        items.append(kv(c, fmt_value(c, df.schema[c])))
    for c in spec.get("enrich", {}).get("fields", {}).values():
        items.append(kv(c, as_str(c)))
    for out, (a, b) in spec.get("derived", {}).items():
        items.append(kv(out, ((pl.col(b) - pl.col(a)).dt.total_seconds()).cast(pl.String)))
    return df.select(
        pl.col(key).alias("user_id"),
        to_ts(tscol, df.schema[tscol]),
        pl.lit(spec["source"]).alias("source"),
        pack_fields(items),
    )


def periodic_snapshot(name: str, spec: dict, df: pl.DataFrame, key: str) -> pl.DataFrame:
    """One event per snapshot, carrying only fields that changed vs the previous
    snapshot of the same entity (snapshot_of); the first snapshot carries everything."""
    ent, tscol = spec["snapshot_of"], spec["ts"]
    owner = spec.get("resolve_entity_via", key)
    df = df.sort([ent, tscol])
    first = pl.col(tscol).cum_count().over(ent) == 1
    items = [kv("kind", pl.lit(name))]
    for c in spec.get("always", []):
        items.append(kv(c, fmt_value(c, df.schema[c])))
    changed_any = []
    for c in spec["fields"]:
        ch = first | pl.col(c).ne_missing(pl.col(c).shift(1).over(ent))
        changed_any.append(ch)
        items.append(pl.when(ch).then(kv(c, fmt_value(c, df.schema[c]))).otherwise(None))
    out = df.with_columns(pl.any_horizontal(changed_any).alias("_changed")).filter("_changed")
    return out.select(
        pl.col(owner).alias("user_id"),
        to_ts(tscol, df.schema[tscol]),
        pl.lit(spec["source"]).alias("source"),
        pack_fields(items),
    )


def profiles(spec: dict, df: pl.DataFrame, key: str, now: dt.datetime) -> pa.Table:
    items = [kv(c, fmt_value(c, df.schema[c])) for c in spec["attributes"]]
    life = []
    for k, c in spec.get("lifelong", {}).items():
        ts = pl.col(c).cast(pl.Datetime("us"))
        life.append(pl.when(ts.is_not_null() & (ts < pl.lit(now))).then(pl.struct(key=pl.lit(k), ts=ts)).otherwise(None))
    out = df.sort(key).select(
        pl.col(key).alias("user_id"),
        pl.lit(now).cast(pl.Datetime("us")).alias("as_of"),
        pack_fields(items).alias("attributes"),
        pl.concat_list(life).list.drop_nulls().alias("lifelong"),
    )
    return to_arrow(out, PROFILES_SCHEMA, map_col="attributes")


def to_arrow(df: pl.DataFrame, schema: pa.Schema, map_col: str) -> pa.Table:
    t = df.to_arrow()
    lst = t.column(map_col).combine_chunks()
    if isinstance(lst, pa.LargeListArray):
        lst = lst.cast(pa.list_(lst.type.value_type))
    st = lst.values
    m = pa.MapArray.from_arrays(lst.offsets, st.field("key").cast(pa.string()),
                                st.field("value").cast(pa.string()))
    t = t.set_column(t.schema.get_field_index(map_col), map_col, m)
    cols = []
    for f in schema:
        c = t.column(f.name)
        cols.append(c.cast(f.type) if c.type != f.type else c)
    return pa.Table.from_arrays(cols, schema=schema)


# ---------------------------------------------------------------- driver
def load_mapping(path: str) -> dict:
    m = yaml.safe_load(Path(path).read_text())
    for name, spec in m["tables"].items():
        sh = spec.get("shape")
        if sh in ("event_stream", "periodic_snapshot") and spec.get("source") not in SOURCES:
            raise SystemExit(f"{name}: source must be one of {sorted(SOURCES)}")
        if sh == "periodic_snapshot" and not spec.get("resolve_entity_via"):
            raise SystemExit(f"{name}: periodic_snapshot needs resolve_entity_via")
    return m


def partitions(raw: Path, table: str) -> list[str]:
    return sorted(p.name for p in (raw / table).glob("*.parquet"))


def read(raw: Path, table: str, part: str | None = None) -> pl.DataFrame:
    return pl.read_parquet(raw / table / part) if part else pl.read_parquet(raw / table / "*.parquet")


def cmd_check(args) -> dict:
    m = load_mapping(args.mapping)
    raw, now, key = Path(args.raw), parse_now(args.now), m["customer_key"]
    present = sorted(p.name for p in raw.iterdir() if p.is_dir())
    rep = {"now": str(now), "tables": {}, "issues": []}
    mapped = set(m["tables"]) | {m["profile"]["table"]}
    for t in present:
        if t not in mapped:
            rep["issues"].append(f"table {t} present but not in mapping")
    cust = read(raw, m["profile"]["table"]).get_column(key)
    rep["customers"] = cust.n_unique()
    for name, spec in m["tables"].items():
        sh = spec.get("shape")
        lf = pl.scan_parquet(raw / name / "*.parquet")
        r = {"shape": sh, "rows": lf.select(pl.len()).collect().item()}
        if sh in ("event_stream", "periodic_snapshot"):
            cols = lf.collect_schema().names()
            missing = [c for c in [spec["ts"], *spec["fields"], *spec.get("always", [])] if c not in cols]
            if missing:
                rep["issues"].append(f"{name}: missing columns {missing}")
            ts = pl.col(spec["ts"]).cast(pl.Datetime("us"))
            s = lf.select(ts.min().alias("min"), ts.max().alias("max"),
                          (ts >= pl.lit(now)).sum().alias("future"), ts.is_null().sum().alias("null_ts")).collect().row(0, named=True)
            r.update({k: str(v) for k, v in s.items()})
            r["kept_rows"] = r["rows"] - int(s["future"]) - int(s["null_ts"])
        rep["tables"][name] = r
    rep["temporal_sanity"] = 1.0 if all(
        r.get("min", "0") < str(now) for r in rep["tables"].values() if "min" in r) else 0.0
    rep["ready"] = not rep["issues"]
    return rep


def parse_now(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s)


def cmd_run(args) -> dict:
    m = load_mapping(args.mapping)
    raw, out, now, key = Path(args.raw), Path(args.out), parse_now(args.now), m["customer_key"]
    out.mkdir(parents=True, exist_ok=True)
    dims = {n: read(raw, n) for n, s in m["tables"].items() if s.get("shape") == "dimension"}
    streams = [(n, s) for n, s in m["tables"].items() if s.get("shape") in ("event_stream", "periodic_snapshot")]
    parts = partitions(raw, m["profile"]["table"])
    rep = {"now": str(now), "mapping": str(Path(args.mapping).resolve()), "per_table_events": {},
           "skipped_tables": [n for n, s in m["tables"].items() if s.get("shape") == "skip"]}
    writer = pq.ParquetWriter(out / "events.parquet", EVENTS_SCHEMA, compression="zstd")
    n_events, users_with_events, max_ts = 0, set(), None
    for part in parts:
        log(f"partition {part}")
        frames = []
        for name, spec in streams:
            df = read(raw, name, part)
            ts = pl.col(spec["ts"]).cast(pl.Datetime("us"))
            df = df.filter(ts.is_not_null() & (ts < pl.lit(now)))
            if spec["shape"] == "event_stream":
                ev = event_stream(name, spec, df, key, dims)
            else:
                ev = periodic_snapshot(name, spec, df, key)
            rep["per_table_events"][name] = rep["per_table_events"].get(name, 0) + ev.height
            frames.append(ev)
        ev = pl.concat(frames).sort(["user_id", "ts"], maintain_order=True)
        users_with_events.update(ev.get_column("user_id").unique().to_list())
        n_events += ev.height
        mt = ev.get_column("ts").max()
        max_ts = mt if max_ts is None or (mt and mt > max_ts) else max_ts
        for i in range(0, ev.height, 500_000):
            writer.write_table(to_arrow(ev.slice(i, 500_000), EVENTS_SCHEMA, "fields"), row_group_size=500_000)
        log(f"  {ev.height:,} events")
        del frames, ev
    writer.close()
    prof = profiles(m["profile"], read(raw, m["profile"]["table"]), key, now)
    pq.write_table(prof, out / "profiles.parquet", compression="zstd")
    rep.update({"events": n_events, "profiles": prof.num_rows, "users_with_events": len(users_with_events),
                "profiles_without_events": prof.num_rows - len(users_with_events & set(prof.column("user_id").to_pylist())),
                "max_event_ts": str(max_ts)})
    (out / "output_report.json").write_text(json.dumps(rep, indent=2))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "run"])
    ap.add_argument("raw")
    ap.add_argument("--mapping", required=True)
    ap.add_argument("--now", required=True, help="fixed clock, e.g. 2027-10-01; rows on/after it are dropped")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.command == "check":
        rep = cmd_check(args)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2))
    else:
        rep = cmd_run(args)
    print(json.dumps({k: v for k, v in rep.items() if k != "tables"}, indent=2))
    return 0 if rep.get("ready", True) else 1


if __name__ == "__main__":
    sys.exit(main())
