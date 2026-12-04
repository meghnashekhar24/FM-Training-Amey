"""Print a pretraining run's metrics (every 100 steps + the last) from runs/<name>/metrics.jsonl."""
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.startswith("{")]
rows = [r for r in rows if "step" in r]
print(f"{'step':>5} {'loss':>7} {'mlm_acc':>8} {'tokens/s':>10} {'gpu_gb':>7}")
for r in rows[::10] + ([rows[-1]] if (len(rows) - 1) % 10 else []):
    print(f"{r['step']:>5} {r['loss']:>7.3f} {r['mlm_acc']:>8.3f} {int(r['tokens_per_sec_window']):>10,} {r['gpu_mem_gb']:>7.2f}")
