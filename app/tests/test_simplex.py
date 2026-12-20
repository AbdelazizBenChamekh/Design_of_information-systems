import pytest
from src.simplex import solve_workload_simplex


def test_simplex_manual_example():
    # n=(1, 1), cap_a=100, cap_b=200, D=400, a1=1.0, a2=0.8, P=20 -> Q=2260
    x1, x2, u, obj, iters = solve_workload_simplex(400.0, 100.0, 200.0, 1.0, 0.8, 20.0)
    assert x1 == pytest.approx(0.25)
    assert x2 == pytest.approx(0.50)
    assert u == pytest.approx(0.25)
    assert obj == pytest.approx(2260.0)
    assert iters >= 1


def test_simplex_full_service_prefers_cheaper_electricity():
    # cap_a=300, cap_b=400, D=300 -> весь спрос на сервер B (a2=0.8 < a1=1.0)
    x1, x2, u, obj, _ = solve_workload_simplex(300.0, 300.0, 400.0, 1.0, 0.8, 20.0)
    assert x1 == pytest.approx(0.0)
    assert x2 == pytest.approx(1.0)
    assert u == pytest.approx(0.0)
    assert obj == pytest.approx(240.0)
