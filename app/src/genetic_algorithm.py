import random
from typing import Callable, List, Tuple
from .models import ProblemInput, ConfigurationEvaluation


def repair_chromosome(n1: int, n2: int, problem: ProblemInput, rng: random.Random) -> Tuple[int, int]:
    n1 = max(0, int(n1))
    n2 = max(0, int(n2))
    c1 = problem.server_a.cost
    c2 = problem.server_b.cost
    while c1 * n1 + c2 * n2 > problem.budget + 1e-9:
        if n1 > 0 and n2 > 0:
            if rng.random() < 0.5:
                n1 -= 1
            else:
                n2 -= 1
        elif n1 > 0:
            n1 -= 1
        elif n2 > 0:
            n2 -= 1
        else:
            break
    return n1, n2


def run_genetic_algorithm(
    problem: ProblemInput,
    evaluate_fn: Callable[[int, int, ProblemInput], ConfigurationEvaluation],
    criterion: str = "expected",
) -> Tuple[ConfigurationEvaluation, List[float]]:
    """
    Генетический алгоритм для поиска оптимальной конфигурации серверов [n1, n2].
    criterion: 'expected' (математическое ожидание) или 'guaranteed' (гарантированный результат).
    """
    params = problem.ga_params
    rng = random.Random(params.seed)

    max_n1 = int(problem.budget // problem.server_a.cost)
    max_n2 = int(problem.budget // problem.server_b.cost)

    cache = {}

    def get_fitness(chrom: Tuple[int, int]) -> Tuple[float, ConfigurationEvaluation]:
        if chrom not in cache:
            cache[chrom] = evaluate_fn(chrom[0], chrom[1], problem)
        ev = cache[chrom]
        fit = ev.expected_cost if criterion == "expected" else ev.worst_case_cost
        return fit, ev

    # Начальная популяция
    population: List[Tuple[int, int]] = []
    for _ in range(params.population_size):
        cand_n1 = rng.randint(0, max_n1)
        cand_n2 = rng.randint(0, max_n2)
        population.append(repair_chromosome(cand_n1, cand_n2, problem, rng))

    best_history: List[float] = []
    best_eval: ConfigurationEvaluation = get_fitness(population[0])[1]
    best_fit: float = get_fitness(population[0])[0]

    def tournament_select(pop: List[Tuple[int, int]], k: int = 3) -> Tuple[int, int]:
        competitors = [rng.choice(pop) for _ in range(min(k, len(pop)))]
        return min(competitors, key=lambda c: get_fitness(c)[0])

    for _ in range(params.generations):
        scored = sorted(population, key=lambda c: get_fitness(c)[0])
        curr_fit, curr_eval = get_fitness(scored[0])
        if curr_fit < best_fit:
            best_fit = curr_fit
            best_eval = curr_eval
        best_history.append(best_fit)

        next_population: List[Tuple[int, int]] = scored[: params.elitism]

        while len(next_population) < params.population_size:
            p1 = tournament_select(scored)
            p2 = tournament_select(scored)

            if rng.random() < params.crossover_rate:
                c1_genes = [p1[0], p2[1]]
                c2_genes = [p2[0], p1[1]]
            else:
                c1_genes = [p1[0], p1[1]]
                c2_genes = [p2[0], p2[1]]

            for genes in (c1_genes, c2_genes):
                if len(next_population) >= params.population_size:
                    break
                if rng.random() < params.mutation_rate:
                    gene_idx = rng.choice([0, 1])
                    delta = rng.choice([-1, 1])
                    genes[gene_idx] = max(0, genes[gene_idx] + delta)
                repaired = repair_chromosome(genes[0], genes[1], problem, rng)
                next_population.append(repaired)

        population = next_population

    # Финальная проверка лучшего решения в последнем поколении
    scored = sorted(population, key=lambda c: get_fitness(c)[0])
    curr_fit, curr_eval = get_fitness(scored[0])
    if curr_fit < best_fit:
        best_fit = curr_fit
        best_eval = curr_eval
    best_history.append(best_fit)

    return best_eval, best_history
