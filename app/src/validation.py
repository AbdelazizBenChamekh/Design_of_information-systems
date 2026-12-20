import json
from typing import Any, Dict
from .models import ProblemInput, ServerSpec, Scenario, GAParams


class ValidationError(ValueError):
    pass


def load_and_validate_input(filepath: str) -> ProblemInput:
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as exc:
        raise ValidationError(f"Ошибка чтения JSON файла: {exc}") from exc
    return validate_dict(raw)


def validate_dict(raw: Dict[str, Any]) -> ProblemInput:
    if not isinstance(raw, dict):
        raise ValidationError("Корень JSON должен быть объектом.")

    for key in ("servers", "budget", "downtime_penalty", "scenarios"):
        if key not in raw:
            raise ValidationError(f"Отсутствует обязательное поле: '{key}'.")

    servers = raw["servers"]
    if not isinstance(servers, dict) or "A" not in servers or "B" not in servers:
        raise ValidationError("Поле 'servers' должно содержать описания типов 'A' и 'B'.")

    def parse_server(label: str) -> ServerSpec:
        s = servers[label]
        for field in ("cost", "capacity", "electricity_cost"):
            if field not in s:
                raise ValidationError(f"Для сервера {label} не указано поле '{field}'.")
        cost = float(s["cost"])
        cap = float(s["capacity"])
        elec = float(s["electricity_cost"])
        if cost <= 0 or cap <= 0 or elec < 0:
            raise ValidationError(
                f"Некорректные параметры сервера {label}: cost>0, capacity>0, electricity_cost>=0."
            )
        return ServerSpec(cost=cost, capacity=cap, electricity_cost=elec)

    server_a = parse_server("A")
    server_b = parse_server("B")

    budget = float(raw["budget"])
    if budget <= 0:
        raise ValidationError("Бюджет 'budget' должен быть строго положительным.")

    penalty = float(raw["downtime_penalty"])
    if penalty <= 0:
        raise ValidationError("Штраф 'downtime_penalty' должен быть строго положительным.")

    raw_scenarios = raw["scenarios"]
    if not isinstance(raw_scenarios, list) or len(raw_scenarios) == 0:
        raise ValidationError("Список сценариев 'scenarios' не должен быть пустым.")

    scenarios = []
    prob_sum = 0.0
    for idx, sc in enumerate(raw_scenarios):
        demand = float(sc.get("demand", -1))
        prob = float(sc.get("probability", -1))
        name = str(sc.get("name", f"Сценарий {idx + 1}"))
        if demand <= 0:
            raise ValidationError(f"Спрос в сценарии '{name}' должен быть > 0.")
        if prob <= 0 or prob > 1:
            raise ValidationError(f"Вероятность в сценарии '{name}' должна быть в (0, 1].")
        prob_sum += prob
        scenarios.append(Scenario(name=name, demand=demand, probability=prob))

    if abs(prob_sum - 1.0) > 1e-6:
        raise ValidationError(f"Сумма вероятностей сценариев равна {prob_sum:.6f}, а должна быть 1.0.")

    ga_raw = raw.get("ga_params", {})
    pop_size = int(ga_raw.get("population_size", 20))
    generations = int(ga_raw.get("generations", 50))
    cx_rate = float(ga_raw.get("crossover_rate", 0.8))
    mut_rate = float(ga_raw.get("mutation_rate", 0.1))
    elitism = int(ga_raw.get("elitism", 1))
    seed = int(ga_raw.get("seed", 42))

    if pop_size < 2 or generations < 1:
        raise ValidationError("population_size >= 2 и generations >= 1 обязательны.")
    if not (0.0 <= cx_rate <= 1.0 and 0.0 <= mut_rate <= 1.0):
        raise ValidationError("Вероятности скрещивания и мутации должны быть в [0, 1].")
    if elitism < 0 or elitism >= pop_size:
        raise ValidationError("elitism должен быть в диапазоне [0, population_size - 1].")

    return ProblemInput(
        server_a=server_a,
        server_b=server_b,
        budget=budget,
        downtime_penalty=penalty,
        scenarios=scenarios,
        ga_params=GAParams(
            population_size=pop_size,
            generations=generations,
            crossover_rate=cx_rate,
            mutation_rate=mut_rate,
            elitism=elitism,
            seed=seed,
        ),
    )
