from src.validation import load_and_validate_input
from src.optimization import evaluate_configuration
from src.genetic_algorithm import run_genetic_algorithm, repair_chromosome


def test_repair_enforces_budget():
    problem = load_and_validate_input("data/example.json")
    n1, n2 = repair_chromosome(10, 10, problem, __import__("random").Random(42))
    assert problem.server_a.cost * n1 + problem.server_b.cost * n2 <= problem.budget + 1e-9


def test_ga_minimizes_expected_cost():
    problem = load_and_validate_input("data/example.json")
    best, hist = run_genetic_algorithm(problem, evaluate_configuration, criterion="expected")
    assert best.feasible_budget is True
    assert len(hist) >= 2
    assert hist[-1] <= hist[0]
