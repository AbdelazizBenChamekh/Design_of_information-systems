import pytest
from src.validation import load_and_validate_input
from src.optimization import evaluate_configuration, run_full_experiment


def test_budget_and_constraints():
    problem = load_and_validate_input("data/example.json")
    ev_ok = evaluate_configuration(1, 3, problem)  # 1000 + 5100 = 6100 <= 7000
    assert ev_ok.feasible_budget is True
    assert ev_ok.constraints_ok is True

    ev_over = evaluate_configuration(4, 2, problem)  # 4000 + 3400 = 7400 > 7000
    assert ev_over.feasible_budget is False


def test_expected_vs_guaranteed_cost_calculation():
    problem = load_and_validate_input("data/example.json")
    ev = evaluate_configuration(0, 2, problem)  # purchase = 3400, cap_b = 400
    # s=1 (D=200): 3400 + 160 = 3560
    # s=2 (D=400): 3400 + 320 = 3720
    # s=3 (D=600): 3400 + 320 + 200*20 = 7720
    expected = 0.25 * 3560 + 0.50 * 3720 + 0.25 * 7720
    assert ev.expected_cost == pytest.approx(expected)
    assert ev.worst_case_cost == pytest.approx(7720.0)


def test_ga_reproducibility_and_optimality():
    problem = load_and_validate_input("data/example.json")
    res1 = run_full_experiment(problem)
    res2 = run_full_experiment(problem)
    assert (res1["expected"]["best"].n1, res1["expected"]["best"].n2) == (
        res2["expected"]["best"].n1,
        res2["expected"]["best"].n2,
    )
    assert res1["expected"]["best"].expected_cost == pytest.approx(
        res1["expected"]["exact_best"].expected_cost
    )
    assert res1["guaranteed"]["best"].worst_case_cost == pytest.approx(
        res1["guaranteed"]["exact_best"].worst_case_cost
    )
