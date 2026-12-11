"""Переобучение претендента, его сопоставление и откат версии."""

import argparse
import json

from energy_forecast.ops.service import retrain, rollback


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнить новую модель с действующей")
    parser.add_argument("--rollback", help="Вернуть действующий указатель на указанную версию")
    args = parser.parse_args()
    result = rollback(args.rollback) if args.rollback else retrain()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
