"""Командный интерфейс обработки одной новой порции."""

import argparse
import json

from energy_forecast.ops.service import process_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Проверить и обработать порцию энергопотребления")
    parser.add_argument("--input", required=True, help="Путь к CSV-файлу порции")
    args = parser.parse_args()
    result = process_batch(args.input)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if result["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
