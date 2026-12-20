import os
from typing import Dict, Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_plots(results: Dict[str, Any], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    # 1. График сходимости ГА
    plt.figure(figsize=(8, 4.5))
    plt.plot(results["expected"]["history"], label="Математическое ожидание (FE)", linewidth=2)
    plt.plot(results["guaranteed"]["history"], label="Гарантированный результат (FG)", linewidth=2, linestyle="--")
    plt.xlabel("Поколение ГА")
    plt.ylabel("Значение целевой функции (у.е.)")
    plt.title("Сходимость генетического алгоритма")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ga_convergence.png"), dpi=150)
    plt.close()

    # 2. Сравнение затрат по сценариям для двух оптимальных конфигураций
    exp_best = results["expected"]["best"]
    guar_best = results["guaranteed"]["best"]
    scenarios = [s.scenario_name for s in exp_best.scenario_results]
    exp_costs = [s.total_cost for s in exp_best.scenario_results]
    guar_costs = [s.total_cost for s in guar_best.scenario_results]

    x = range(len(scenarios))
    width = 0.35
    plt.figure(figsize=(8, 4.5))
    plt.bar([i - width / 2 for i in x], exp_costs, width, label=f"Мат. ожидание: ({exp_best.n1}, {exp_best.n2})")
    plt.bar([i + width / 2 for i in x], guar_costs, width, label=f"Гарант. результат: ({guar_best.n1}, {guar_best.n2})")
    plt.xticks(list(x), scenarios)
    plt.ylabel("Полные затраты в сценарии (у.е.)")
    plt.title("Сравнение затрат выбранных конфигураций по сценариям спроса")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "scenario_comparison.png"), dpi=150)
    plt.close()
