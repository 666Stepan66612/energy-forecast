"""Последовательно обработать все порции и сохранить состояния панели."""

import json

from energy_forecast import ROOT
from energy_forecast.ops import service
from energy_forecast.ops.dashboard import render_snapshot


def main() -> None:
    service.initialize()
    manifest, _ = service._manifest()
    results = []
    for descriptor in manifest["files"][1:]:
        result = service.process_batch(ROOT / descriptor["file"])
        results.append(result)
        if result["status"] == "ok":
            image = render_snapshot(result["batch"])
            result["dashboard_snapshot"] = str(image)
        else:
            break
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
