from collections import defaultdict
import math
import random
import time

from .Evaluation import evaluate_until


def size_primary_time_constrained_ga(
        edges, population, evaluate, time_baseline, *, generations=0,
        mutation_rate=0.5, selection_rate=0.1, max_path_length=117,
        ordered_flags=None, time_budget=5000, trace_callback=None,
        evaluation_workers=1):
    started = time.monotonic()
    deadline = started + max(0.0, float(time_budget))
    graph = defaultdict(list)
    for start, end in edges:
        graph[start].append(end)

    def key(flag):
        return str(flag).lstrip('-')

    ordered_by_key = {}
    for flag in ordered_flags or []:
        ordered_by_key.setdefault(key(flag), flag)

    def unique_path(path):
        result, seen = [], set()
        for flag in path:
            normalized = key(flag)
            if normalized in seen:
                continue
            seen.add(normalized)
            result.append(flag)
            if max_path_length and len(result) >= max_path_length:
                break
        return result

    def evaluation_path(path):
        selected = {key(flag) for flag in path}
        if ordered_flags is not None:
            return [flag for normalized, flag in ordered_by_key.items()
                    if normalized in selected]
        return unique_path(path)

    def crossover(parent1, parent2):
        common = list(set(parent1) & set(parent2))
        if not common:
            return list(parent1), list(parent2)
        node = random.choice(common)
        return (unique_path(parent1[:parent1.index(node)] + parent2[parent2.index(node):]),
                unique_path(parent2[:parent2.index(node)] + parent1[parent1.index(node):]))

    def mutate(path):
        path = unique_path(path)
        if random.random() >= mutation_rate:
            return path
        points = [i for i, node in enumerate(path) if graph.get(node)]
        if not points:
            return path
        point = random.choice(points)
        mutated = unique_path(path[:point + 1])
        current = path[point]
        while graph.get(current) and len(mutated) < max_path_length:
            visited = {key(x) for x in mutated}
            choices = [x for x in graph[current] if key(x) not in visited]
            if not choices:
                break
            current = random.choice(choices)
            mutated.append(current)
        return unique_path(mutated)

    population = [unique_path(path) for path in population]
    population_size = len(population)
    evaluations = 0
    best = None
    history = []

    def record(genotype, result, generation, elapsed):
        nonlocal evaluations, best
        path = evaluation_path(genotype)
        size = float(result.get('size', float('inf')))
        runtime = float(result.get('time', float('inf')))
        feasible = (math.isfinite(size) and size > 0 and
                    math.isfinite(runtime) and runtime > 0 and
                    runtime < time_baseline)
        evaluations += 1
        if feasible and (best is None or size < best['size']):
            best = {'path': list(path), 'size': size, 'time': runtime,
                    'elapsed_seconds': elapsed,
                    'evaluation': evaluations, 'generation': generation}
        item = {
            'elapsed_seconds': elapsed,
            'best_elapsed_seconds': best['elapsed_seconds'] if best else None,
            'generation': generation, 'evaluation': evaluations,
            'candidate_path': list(path), 'candidate_length': len(path),
            'candidate_size': size, 'candidate_time': runtime,
            'feasible': feasible,
            'best_path': list(best['path']) if best else [],
            'best_size': best['size'] if best else float('inf'),
            'best_time': best['time'] if best else float('inf'),
            'best_length': len(best['path']) if best else 0,
        }
        history.append(item)
        if trace_callback:
            trace_callback(item)
        return (size, unique_path(genotype)) if feasible else None

    def evaluate_generation(paths, generation):
        def measure(genotype):
            try:
                return evaluate(evaluation_path(genotype))
            except Exception:
                return {'size': float('inf'), 'time': float('inf')}

        feasible = []
        for finished, genotype, result in evaluate_until(paths, measure, evaluation_workers, deadline):
            scored = record(genotype, result, generation, finished - started)
            if scored is not None:
                feasible.append(scored)
        feasible.sort(key=lambda item: item[0])
        return feasible

    generation = 0
    stop_reason = 'time_budget'
    while time.monotonic() < deadline and (generations <= 0 or generation < generations):
        feasible = evaluate_generation(population, generation)
        if time.monotonic() >= deadline:
            break
        if not feasible:
            stop_reason = 'no_feasible_candidate'
            break
        keep = max(1, int(len(feasible) * selection_rate))
        selected = [path for _, path in feasible[:keep]]
        next_population = [list(path) for path in selected]
        while len(next_population) < population_size and time.monotonic() < deadline:
            if len(selected) == 1:
                parent1 = parent2 = selected[0]
            else:
                parent1, parent2 = random.sample(selected, 2)
            child1, child2 = crossover(parent1, parent2)
            next_population.append(mutate(child1))
            if len(next_population) < population_size:
                next_population.append(mutate(child2))
        population = next_population
        generation += 1

    return {
        'best': best, 'history': history, 'evaluations': evaluations,
        'feasible_evaluations': sum(x['feasible'] for x in history),
        'rejected_evaluations': sum(not x['feasible'] for x in history),
        'search_seconds': time.monotonic() - started,
        'generations_completed': generation, 'stop_reason': stop_reason,
    }
