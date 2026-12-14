"""Parse `basalt-bench` Markdown tables for Q8_0, MIX8-32, and NVFP4 into JSON."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse_bench_file(path: Path) -> dict[str, object]:
    """Extract pp* and tg* metrics from one `basalt-bench` text output."""
    text = path.read_text(encoding="utf-8")
    metrics: dict[str, object] = {}
    for line in text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4 or cells[0] in ("test", ""):
            continue
        if set(cells[0]) <= set("- "):
            continue
        name, tps_s, acc_s, dlen_s = cells[:4]
        try:
            tps = float(tps_s)
        except ValueError:
            continue
        key = re.sub(r"\s+", "_", name)
        entry: dict[str, object] = {"tps": tps}
        if acc_s != "-":
            entry["accept_pct"] = float(acc_s)
        if dlen_s != "-":
            entry["draft_len"] = float(dlen_s)
        metrics[key] = entry

    tg_vals = [
        float(metrics[k]["tps"])
        for k in ("tg_conv", "tg_struct", "tg_prose")
        if k in metrics
    ]
    # Geometric / arithmetic mean across the 3 canonical decode fixtures
    if tg_vals:
        metrics["decode_mean_tps"] = sum(tg_vals) / len(tg_vals)
        harm = len(tg_vals) / sum(1.0 / v for v in tg_vals)
        metrics["decode_harmonic_tps"] = harm
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse 3-pack basalt-bench outputs into JSON.")
    parser.add_argument("--arm", action="append", nargs=2, metavar=("NAME", "TXT_PATH"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    out = {"arms": {name: parse_bench_file(Path(txt)) for name, txt in args.arm}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
