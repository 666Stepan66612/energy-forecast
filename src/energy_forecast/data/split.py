"""Разбиение исходного набора на исходную часть и порции «новых» данных по времени.

Запуск:  uv run python -m energy_forecast.data.split   (или этап split в dvc.yaml)

Файл data/raw не изменяется. Строки копируются в выходные файлы без разбора чисел,
поэтому объединение исходной части и всех порций побайтно совпадает с исходным набором
(с точностью до порядка строк). Описание всех файлов сохраняется в data/manifest.json.
"""

import csv
import hashlib
import json
from datetime import date
from pathlib import Path

from energy_forecast import ROOT, load_params


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def batch_ranges(first: int, last: int, step: int) -> list[tuple[int, int]]:
    """Интервалы лет для порций: [first, first+step-1], ... последний обрезается по last."""
    return [(y, min(y + step - 1, last)) for y in range(first, last + 1, step)]


def split(params: dict) -> dict:
    p, d = params["split"], params["data"]
    raw = ROOT / d["raw"]
    with open(raw, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)
    year_idx = header.index("year")
    years = [int(r[year_idx]) for r in rows]

    until = p["initial_until"]
    ranges = batch_ranges(until + 1, max(years), p["batch_years"])
    parts = {Path(p["initial_path"]): (min(years), until)}
    for k, (a, b) in enumerate(ranges, 1):
        parts[Path(p["incoming_dir"]) / f"batch_{k:02d}.csv"] = (a, b)

    files = []
    for rel, (a, b) in parts.items():
        out = ROOT / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        chunk = [r for r, y in zip(rows, years) if a <= y <= b]
        with open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(chunk)
        target = header.index(d["target"])
        files.append({
            "file": rel.as_posix(),
            "years": [a, b],
            "rows": len(chunk),
            "rows_with_target": sum(1 for r in chunk if r[target] != ""),
            "sha256": sha256(out),
        })
    assert sum(f["rows"] for f in files) == len(rows), "строки потеряны при разбиении"

    manifest = {
        "source": {"url": d["source_url"], "file": d["raw"], "rows": len(rows), "columns": len(header),
                   "sha256": sha256(raw)},
        "split": {"by": "year", "initial_until": until, "batch_years": p["batch_years"]},
        "created": date.today().isoformat(),
        "files": files,
    }
    with open(ROOT / p["manifest"], "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


if __name__ == "__main__":
    m = split(load_params())
    for f in m["files"]:
        print(f"{f['file']:32} {f['years'][0]}–{f['years'][1]}  строк: {f['rows']:6}  "
              f"с целевой: {f['rows_with_target']:5}")
