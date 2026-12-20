from typing import Tuple
import numpy as np


def solve_workload_simplex(
    demand: float,
    cap_a: float,
    cap_b: float,
    elec_a: float,
    elec_b: float,
    penalty: float,
    eps: float = 1e-9,
    max_iterations: int = 100,
) -> Tuple[float, float, float, float, int]:
    """
    Табличный симплекс-метод для внутренней задачи распределения нагрузки:
        min  D * (a1 * x1 + a2 * x2 + P * u)
        s.t. x1 + x2 + u = 1
             D * x1 + s1 = cap_a
             D * x2 + s2 = cap_b
             x1, x2, u, s1, s2 >= 0

    Начальный допустимый базис: [u, s1, s2] = [1, cap_a, cap_b].
    Возвращает: (x1, x2, u, optimal_operational_cost, iterations)
    """
    # Переменные: 0: x1, 1: x2, 2: u, 3: s1, 4: s2
    costs = np.array(
        [demand * elec_a, demand * elec_b, demand * penalty, 0.0, 0.0],
        dtype=float,
    )

    # Расширенная матрица ограничений [A | b]
    tableau = np.array(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            [demand, 0.0, 0.0, 1.0, 0.0, cap_a],
            [0.0, demand, 0.0, 0.0, 1.0, cap_b],
        ],
        dtype=float,
    )

    basis = [2, 3, 4]  # u, s1, s2
    iterations = 0

    for _ in range(max_iterations):
        # Вычисляем относительные оценки (reduced costs) r_j = c_j - c_B^T * A_j
        c_b = costs[basis]
        reduced_costs = costs - c_b @ tableau[:, :5]

        # Проверяем условие оптимальности для задачи минимизации: r_j >= -eps
        entering = -1
        min_rc = -eps
        for j in range(5):
            if reduced_costs[j] < min_rc:
                min_rc = reduced_costs[j]
                entering = j

        if entering == -1:
            break

        # Выбор ведущей строки по минимальному симплекс-отношению (правило Блэнда при равенстве)
        leaving_row = -1
        min_ratio = float("inf")
        for i in range(3):
            col_val = tableau[i, entering]
            if col_val > eps:
                ratio = tableau[i, 5] / col_val
                if ratio < min_ratio - eps:
                    min_ratio = ratio
                    leaving_row = i

        if leaving_row == -1:
            raise RuntimeError("Неограниченная задача в симплекс-методе.")

        # Пересчёт симплекс-таблицы (метод Жордана-Гаусса)
        pivot = tableau[leaving_row, entering]
        tableau[leaving_row, :] /= pivot
        for i in range(3):
            if i != leaving_row:
                factor = tableau[i, entering]
                tableau[i, :] -= factor * tableau[leaving_row, :]

        basis[leaving_row] = entering
        iterations += 1

    solution = np.zeros(5, dtype=float)
    for i, var_idx in enumerate(basis):
        solution[var_idx] = max(0.0, float(tableau[i, 5]))

    x1, x2, u = float(solution[0]), float(solution[1]), float(solution[2])
    obj_val = float(np.dot(costs[:3], solution[:3]))
    return x1, x2, u, obj_val, iterations
