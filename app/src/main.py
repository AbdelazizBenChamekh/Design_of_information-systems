import argparse
import json
import os
from dataclasses import asdict
from .validation import load_and_validate_input
from .optimization import run_full_experiment
from .visualization import generate_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Оптимизация размещения и загрузки серверов в ВЦ")
    parser.add_argument("--input", required=True, help="Путь к входному JSON-файлу")
    parser.add_argument("--output", default="output", help="Каталог для сохранения результатов")
    args = parser.parse_args()

    problem = load_and_validate_input(args.input)
    results = run_full_experiment(problem)
    generate_plots(results, args.output)

    os.makedirs(args.output, exist_ok=True)
    serializable = {
        "expected_criterion": {
            "selected": asdict(results["expected"]["best"]),
            "exact_exhaustive": asdict(results["expected"]["exact_best"]),
            "runtime_sec": results["expected"]["runtime_sec"],
            "generations": len(results["expected"]["history"]) - 1,
        },
        "guaranteed_criterion": {
            "selected": asdict(results["guaranteed"]["best"]),
            "exact_exhaustive": asdict(results["guaranteed"]["exact_best"]),
            "runtime_sec": results["guaranteed"]["runtime_sec"],
            "generations": len(results["guaranteed"]["history"]) - 1,
        },
        "all_feasible_count": len(results["all_feasible"]),
    }

    out_json_path = os.path.join(args.output, "results.json")
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)

    for label, key in [("МАТЕМАТИЧЕСКОЕ ОЖИДАНИЕ", "expected"), ("ГАРАНТИРОВАННЫЙ РЕЗУЛЬТАТ", "guaranteed")]:
        best = results[key]["best"]
        exact = results[key]["exact_best"]
        print(f"=== {label} ===")
        print(f"Конфигурация ГА: n1={best.n1}, n2={best.n2} | Закупка={best.purchase_cost:.2f} | Ограничения OK={best.constraints_ok}")
        print(f"FE(n)={best.expected_cost:.2f} | FG(n)={best.worst_case_cost:.2f} | Эталон перебора: ({exact.n1}, {exact.n2})")
        for sc in best.scenario_results:
            print(
                f"  - {sc.scenario_name} (D={sc.demand}): x1={sc.x1:.3f}, x2={sc.x2:.3f}, u={sc.unserved_fraction:.3f} | "
                f"Энергия={sc.electricity_cost:.2f}, Штраф={sc.penalty_cost:.2f}, Итого={sc.total_cost:.2f}"
            )


if __name__ == "__main__":
    main()
