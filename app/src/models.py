from dataclasses import dataclass
from typing import List, Dict


@dataclass
class ServerSpec:
    cost: float
    capacity: float
    electricity_cost: float


@dataclass
class Scenario:
    name: str
    demand: float
    probability: float


@dataclass
class GAParams:
    population_size: int = 20
    generations: int = 50
    crossover_rate: float = 0.8
    mutation_rate: float = 0.1
    elitism: int = 1
    seed: int = 42


@dataclass
class ProblemInput:
    server_a: ServerSpec
    server_b: ServerSpec
    budget: float
    downtime_penalty: float
    scenarios: List[Scenario]
    ga_params: GAParams


@dataclass
class SimplexScenarioResult:
    scenario_name: str
    demand: float
    probability: float
    x1: float
    x2: float
    unserved_fraction: float
    unserved_demand: float
    electricity_cost: float
    penalty_cost: float
    operational_cost: float
    total_cost: float
    iterations: int


@dataclass
class ConfigurationEvaluation:
    n1: int
    n2: int
    purchase_cost: float
    expected_cost: float
    worst_case_cost: float
    scenario_results: List[SimplexScenarioResult]
    feasible_budget: bool
    constraints_ok: bool
