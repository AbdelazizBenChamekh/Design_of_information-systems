import time
from typing import Dict, Any, List
from .models import ProblemInput, ConfigurationEvaluation, SimplexScenarioResult
from .simplex import solve_workload_simplex
from .genetic_algorithm import run_genetic_algorithm


def evaluate_configuration(n1: int, n2: int, problem: ProblemInput) -> ConfigurationEvaluation:
    purchase_cost = problem.server_a.cost * n1 + problem.server_b.cost * n2
    feasible_budget = purchase_cost <= problem.budget + 1e-9

    cap_a = problem.server_a.capacity * n1
    cap_b = problem.server_b.capacity * n2

    scenario_results: List[SimplexScenarioResult] = []
    expected_op_cost = 0.0
    worst_total_cost = 0.0
    constraints_ok = feasible_budget

    for sc in problem.scenarios:
        x1, x2, u, op_cost, iters = solve_workload_simplex(
            demand=sc.demand,
            cap_a=cap_a,
            cap_b=cap_b,
            elec_a=problem.server_a.electricity_cost,
            elec_b=problem.server_b.electricity_cost,
            penalty=problem.downtime_penalty,
        )

        # Проверка ограничений баланса и мощностей
        if abs((x1 + x2 + u) - 1.0) > 1e-6:
            constraints_ok = False
        if sc.demand * x1 > cap_a + 1e-6 or sc.demand * x2 > cap_b + 1e-6:
            constraints_ok = False
        if x1 < -1e-9 or x2 < -1e-9 or u < -1e-9:
            constraints_ok = False

        elec_cost = sc.demand * (
            problem.server_a.electricity_cost * x1 + problem.server_b.electricity_cost * x2
        )
        pen_cost = sc.demand * problem.downtime_penalty * u
        total_sc_cost = purchase_cost + op_cost

        expected_op_cost += sc.probability * op_cost
        if total_sc_cost > worst_total_cost:
            worst_total_cost = total_sc_cost

        scenario_results.append(
            SimplexScenarioResult(
                scenario_name=sc.name,
                demand=sc.demand,
                probability=sc.probability,
                x1=x1,
                x2=x2,
                unserved_fraction=u,
                unserved_demand=sc.demand * u,
                electricity_cost=elec_cost,
                penalty_cost=pen_cost,
                operational_cost=op_cost,
                total_cost=total_sc_cost,
                iterations=iters,
            )
        )

    expected_total = purchase_cost + expected_op_cost
    return ConfigurationEvaluation(
        n1=n1,
        n2=n2,
        purchase_cost=purchase_cost,
        expected_cost=expected_total,
        worst_case_cost=worst_total_cost,
        scenario_results=scenario_results,
        feasible_budget=feasible_budget,
        constraints_ok=constraints_ok,
    )


def exhaustive_enumeration(problem: ProblemInput) -> List[ConfigurationEvaluation]:
    max_n1 = int(problem.budget // problem.server_a.cost)
    max_n2 = int(problem.budget // problem.server_b.cost)
    evaluations: List[ConfigurationEvaluation] = []
    for n1 in range(max_n1 + 1):
        for n2 in range(max_n2 + 1):
            if problem.server_a.cost * n1 + problem.server_b.cost * n2 <= problem.budget + 1e-9:
                evaluations.append(evaluate_configuration(n1, n2, problem))
    return evaluations


def run_full_experiment(problem: ProblemInput) -> Dict[str, Any]:
    t0 = time.perf_counter()
    best_exp, hist_exp = run_genetic_algorithm(problem, evaluate_configuration, criterion="expected")
    t1 = time.perf_counter()
    best_guar, hist_guar = run_genetic_algorithm(problem, evaluate_configuration, criterion="guaranteed")
    t2 = time.perf_counter()

    all_feasible = exhaustive_enumeration(problem)
    exact_exp = min(all_feasible, key=lambda e: e.expected_cost)
    exact_guar = min(all_feasible, key=lambda e: e.worst_case_cost)

    return {
        "expected": {
            "best": best_exp,
            "history": hist_exp,
            "runtime_sec": t1 - t0,
            "exact_best": exact_exp,
        },
        "guaranteed": {
            "best": best_guar,
            "history": hist_guar,
            "runtime_sec": t2 - t1,
            "exact_best": exact_guar,
        },
        "all_feasible": all_feasible,
    }
