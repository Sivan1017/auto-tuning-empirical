import math
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from LLVMEnv.common import get_time_perf, get_codesize
from .Evaluation import evaluate_until


def LeverageSyner_GA(edges, ll_code, population, llvm_tools_path):
    import random

    Ori = get_time_perf(ll_code, [], llvm_tools_path=llvm_tools_path, filename=f"_perf_{uuid.uuid4().hex[:12]}")

    graph = defaultdict(list)
    nodes = set()
    for start, end in edges:
        graph[start].append(end)
        nodes.add(start)
        nodes.add(end)

    GENERATIONS = 10
    MUTATION_RATE = 0.5
    SELECTION_RATE = 0.1
    POPULATION = population

    def fitness_function(path):
        score = Ori - get_time_perf(ll_code, path, llvm_tools_path=llvm_tools_path, filename=f"_perf_{uuid.uuid4().hex[:12]}")
        return score, path

    def calculate_fitness(population):
        fitness_scores = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(fitness_function, path) for path in population]
            for future in futures:
                max_score, best_sub_path = future.result()
                fitness_scores.append((max_score, best_sub_path))
        return sorted(fitness_scores, key=lambda x: x[0], reverse=True)

    def selection(fitness_scores, rate):
        selected = fitness_scores[:int(len(fitness_scores) * rate)]
        return [path for _, path in selected]

    def crossover(parent1, parent2):
        common_nodes = set(parent1) & set(parent2)
        if not common_nodes:
            return parent1, parent2

        crossover_node = random.choice(list(common_nodes))
        idx1 = parent1.index(crossover_node)
        idx2 = parent2.index(crossover_node)

        child1 = parent1[:idx1] + parent2[idx2:]
        child2 = parent2[:idx2] + parent1[idx1:]

        return child1, child2

    def find_parents_with_common_nodes(selected):
        attempts = 0
        while attempts < 10:
            parent1, parent2 = random.sample(selected, 2)
            if set(parent1) & set(parent2):
                return parent1, parent2
            attempts += 1
        return selected[0], selected[1]

    def mutate(path, mutation_rate):
        if random.random() < mutation_rate:
            mutation_points = [i for i, node in enumerate(path) if len(graph[node]) > 1]
            if mutation_points:
                mutation_point = random.choice(mutation_points)
                current = path[mutation_point]
                next_node = random.choice(graph[current])
                mutated_path = path[:mutation_point + 1]
                mutated_path.append(next_node)
                current = next_node
                
                while current in graph and graph[current]:
                    next_nodes = graph[current]
                    next_node = random.choice(next_nodes)
                    if next_node not in mutated_path:
                        mutated_path.append(next_node)
                        current = next_node
                    else:
                        break
                
                path = mutated_path
        return path

    def genetic_algorithm(generations, mutation_rate, selection_rate, population):
        population_size = len(population)
        for i in range(generations):
            fitness_scores = calculate_fitness(population)
            selected = selection(fitness_scores, selection_rate)
            next_population = []
            while len(next_population) < population_size:
                parent1, parent2 = find_parents_with_common_nodes(selected)
                child1, child2 = crossover(parent1, parent2)
                next_population.append(mutate(child1, mutation_rate))
                next_population.append(mutate(child2, mutation_rate))
            population = next_population
        final_fitness_scores = calculate_fitness(population)
        best_path = final_fitness_scores[0][1]
        best_cost = final_fitness_scores[0][0]
        return best_path, best_cost
    
    best_path, best_cost = genetic_algorithm(GENERATIONS, MUTATION_RATE, SELECTION_RATE, POPULATION)

    Ox = Ori - best_cost

    return Ox


def LeverageSyner_GA_generic(edges, population, time_of, generations=10,
                             mutation_rate=0.5, selection_rate=0.1, ori=None,
                             max_path_length=None, ordered_flags=None,
                             time_budget=None, trace_callback=None,
                             evaluation_workers=1):
    import random

    Ori = time_of([]) if ori is None else ori
    started_at = time.monotonic()
    deadline = None if time_budget is None else started_at + max(0.0, time_budget)

    graph = defaultdict(list)
    nodes = set()
    for start, end in edges:
        graph[start].append(end)
        nodes.add(start)
        nodes.add(end)

    def flag_key(flag):
        return str(flag).lstrip('-')

    ordered_by_key = {}
    if ordered_flags is not None:
        for flag in ordered_flags:
            ordered_by_key.setdefault(flag_key(flag), flag)

    def unique_path(path):
        result = []
        seen = set()
        for flag in path:
            key = flag_key(flag)
            if key in seen:
                continue
            seen.add(key)
            result.append(flag)
            if max_path_length is not None and len(result) >= max_path_length:
                break
        return result

    def evaluation_path(path):
        selected = {flag_key(flag) for flag in path}
        if ordered_flags is not None:
            return [flag for key, flag in ordered_by_key.items() if key in selected]
        return unique_path(path)

    population = [unique_path(path) for path in population]
    best_path = None
    best_time = float('inf')
    best_elapsed = None
    evaluations = 0
    history = []

    def budget_expired():
        return deadline is not None and time.monotonic() >= deadline

    def record_fitness(path, current_time, generation, elapsed):
        nonlocal best_path, best_time, best_elapsed, evaluations
        evaluated_path = evaluation_path(path)
        if not math.isfinite(current_time) or current_time <= 0:
            current_time = float('inf')
        evaluations += 1
        if current_time < best_time:
            best_time = current_time
            best_path = list(evaluated_path)
            best_elapsed = elapsed
        record = {
            'elapsed_seconds': elapsed,
            'best_elapsed_seconds': best_elapsed,
            'generation': generation,
            'evaluation': evaluations,
            'candidate_time': current_time,
            'candidate_length': len(evaluated_path),
            'candidate_path': list(evaluated_path),
            'best_time': best_time,
            'best_length': len(best_path or []),
            'best_path': list(best_path or []),
        }
        history.append(record)
        if trace_callback is not None:
            trace_callback(record)
        return Ori - current_time, unique_path(path)

    def calculate_fitness(pop, generation):
        def measure(path):
            return time_of(evaluation_path(path))

        fitness_scores = []
        for finished, path, value in evaluate_until(pop, measure, evaluation_workers, deadline):
            fitness_scores.append(record_fitness(path, value, generation, finished - started_at))
        return sorted(fitness_scores, key=lambda x: x[0], reverse=True)

    def selection(fitness_scores, rate):
        selected = fitness_scores[:max(2, int(len(fitness_scores) * rate))]
        return [path for _, path in selected]

    def crossover(parent1, parent2):
        common_nodes = set(parent1) & set(parent2)
        if not common_nodes:
            return parent1, parent2
        crossover_node = random.choice(list(common_nodes))
        idx1 = parent1.index(crossover_node)
        idx2 = parent2.index(crossover_node)
        child1 = parent1[:idx1] + parent2[idx2:]
        child2 = parent2[:idx2] + parent1[idx1:]
        return unique_path(child1), unique_path(child2)

    def find_parents_with_common_nodes(selected):
        attempts = 0
        while attempts < 10:
            parent1, parent2 = random.sample(selected, 2)
            if set(parent1) & set(parent2):
                return parent1, parent2
            attempts += 1
        return selected[0], selected[1]

    def mutate(path, mutation_rate):
        if random.random() < mutation_rate:
            mutation_points = [i for i, node in enumerate(path) if len(graph[node]) > 1]
            if mutation_points:
                mutation_point = random.choice(mutation_points)
                current = path[mutation_point]
                next_node = random.choice(graph[current])
                mutated_path = unique_path(path[:mutation_point + 1])
                if flag_key(next_node) not in {flag_key(x) for x in mutated_path}:
                    mutated_path.append(next_node)
                current = next_node
                while current in graph and graph[current]:
                    if max_path_length is not None and len(mutated_path) >= max_path_length:
                        break
                    visited = {flag_key(x) for x in mutated_path}
                    next_nodes = [node for node in graph[current]
                                  if flag_key(node) not in visited]
                    if not next_nodes:
                        break
                    next_node = random.choice(next_nodes)
                    mutated_path.append(next_node)
                    current = next_node
                path = mutated_path
        return unique_path(path)

    def genetic_algorithm(generations, mutation_rate, selection_rate, population):
        population_size = len(population)
        generation = 0
        while not budget_expired() and (generations <= 0 or generation < generations):
            fitness_scores = calculate_fitness(population, generation)
            if len(fitness_scores) < 2 or budget_expired():
                break
            selected = selection(fitness_scores, selection_rate)
            next_population = []
            while len(next_population) < population_size and not budget_expired():
                parent1, parent2 = find_parents_with_common_nodes(selected)
                child1, child2 = crossover(parent1, parent2)
                next_population.append(mutate(child1, mutation_rate))
                next_population.append(mutate(child2, mutation_rate))
            population = next_population[:population_size]
            generation += 1

    genetic_algorithm(generations, mutation_rate, selection_rate, population)
    return best_path or [], best_time, Ori, history


def LeverageSyner_GA_codesize(edges, ll_code, llvm_tools_path):
        import random
        Oz = get_codesize(ll_code,["-Oz"],llvm_tools_path=llvm_tools_path)

        graph = defaultdict(list)
        nodes = set()
        for start, end in edges:
            graph[start].append(end)
            nodes.add(start)
            nodes.add(end)


        POPULATION_SIZE = 100
        GENERATIONS = 10
        MUTATION_RATE = 0.5
        SELECTION_RATE = 0.1
        MAX_PATH_LENGTH = 2

        def generate_population(graph, nodes, size, max_length):
            random.seed(1234)
            population = []
            for index in range(size):
                path = []
                available_nodes = sorted(set(nodes))
                current = random.choice(list(available_nodes))
                path.append(current)
                available_nodes.remove(current)
                
                while len(path) < max_length:
                    next_nodes = graph[current]
                    if len(next_nodes) != 0:
                        next_node = random.choice(next_nodes)
                        if next_node not in path:
                            path.append(next_node)
                            current = next_node
                            if current not in available_nodes:
                                break
                            available_nodes.remove(current)
                        else:
                            break
                    else:
                        break
                
                population.append(path)
            return population

        def fitness_function(path):
            score = (Oz - get_codesize(ll_code, path, llvm_tools_path=llvm_tools_path)) / Oz
            return score, path

        def calculate_fitness(population):
            fitness_scores = []
            with ThreadPoolExecutor() as executor:
                futures = [executor.submit(fitness_function, path) for path in population]
                for future in futures:
                    max_score, best_sub_path = future.result()
                    fitness_scores.append((max_score, best_sub_path))
            return sorted(fitness_scores, key=lambda x: x[0], reverse=True)

        def selection(fitness_scores, rate):
            selected = fitness_scores[:int(len(fitness_scores) * rate)]
            return [path for _, path in selected]

        def crossover(parent1, parent2):
            common_nodes = set(parent1) & set(parent2)
            if not common_nodes:
                return parent1, parent2

            common_nodes = sorted(common_nodes)
            crossover_node = random.choice(list(common_nodes))
            idx1 = parent1.index(crossover_node)
            idx2 = parent2.index(crossover_node)

            child1 = parent1[:idx1] + parent2[idx2:]
            child2 = parent2[:idx2] + parent1[idx1:]

            return child1, child2

        def find_parents_with_common_nodes(selected):
            attempts = 0
            while attempts < 10:
                parent1, parent2 = random.sample(selected, 2)
                if set(parent1) & set(parent2):
                    return parent1, parent2
                attempts += 1
            return selected[0], selected[1]

        def mutate(path, mutation_rate):
            if random.random() < mutation_rate:
                mutation_points = [i for i, node in enumerate(path) if len(graph[node]) > 1]
                if mutation_points:
                    mutation_point = random.choice(mutation_points)
                    current = path[mutation_point]
                    next_node = random.choice(graph[current])
                    mutated_path = path[:mutation_point + 1]
                    mutated_path.append(next_node)
                    current = next_node
                    
                    while current in graph and graph[current]:
                        next_nodes = graph[current]
                        next_node = random.choice(next_nodes)
                        if next_node not in mutated_path:
                            mutated_path.append(next_node)
                            current = next_node
                        else:
                            break
                    
                    path = mutated_path
            return path


        def genetic_algorithm(nodes, graph, population_size, generations, mutation_rate, selection_rate, max_length):
            population = generate_population(graph, nodes, population_size, max_length)
            fitness_scores = calculate_fitness(population)
            for i in range(generations):
                fitness_scores = calculate_fitness(population)
                selected = selection(fitness_scores, selection_rate)
                next_population = []
                while len(next_population) < population_size:
                    parent1, parent2 = find_parents_with_common_nodes(selected)
                    child1, child2 = crossover(parent1, parent2)
                    next_population.append(mutate(child1, mutation_rate))
                    next_population.append(mutate(child2, mutation_rate))
                population = next_population
            final_fitness_scores = calculate_fitness(population)
            best_path = final_fitness_scores[0][1]
            best_cost = final_fitness_scores[0][0]
            return best_path, best_cost
        
        best_path, best_cost = genetic_algorithm(nodes, graph, POPULATION_SIZE, GENERATIONS, MUTATION_RATE, SELECTION_RATE, MAX_PATH_LENGTH)
        return best_cost
