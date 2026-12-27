#!/usr/bin/env python3


import os
import sys
import json
import time
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Set
from concurrent.futures import ThreadPoolExecutor

try:
    from agent_r1.tool.tools.comiler_autotuning.raw_tool.get_goodpasssequence import build_graph, generate_population, synerpairs
    from agent_r1.tool.tools.comiler_autotuning.raw_tool.get_instrcount import get_instrcount
    from agent_r1.tool.tools.comiler_autotuning.raw_tool.metric import get_metric, get_baseline_pass
except ImportError as e:
    print(f"Error importing required modules: {e}")
    print("Please ensure the script is run from a location where 'agent_r1' package is accessible,")
    print("or adjust the import paths accordingly.")
    sys.exit(1)


def read_llvm_ir_file(file_path: str) -> str:
    try:
        with open(file_path, 'r') as f:
            return f.read()
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        sys.exit(1)


def LeverageSyner_GA(
    edges,
    ll_code,
    population,
    llvm_tools_path,
    metric_type="size",
    generations: int = 10,
    max_workers: int = 4,
):
    import random

    Ori = get_metric(ll_code, [], metric_type, llvm_tools_path)

    graph = defaultdict(list)
    nodes = set()
    for start, end in edges:
        graph[start].append(end)
        nodes.add(start)
        nodes.add(end)

    GENERATIONS    = generations
    MUTATION_RATE  = 0.5
    SELECTION_RATE = 0.1
    POPULATION     = population
    MAX_WORKERS    = max(1, int(max_workers))

    def fitness_function(path):
        current = get_metric(ll_code, path, metric_type, llvm_tools_path)
        if current is None:
            return float("-inf"), path
        if Ori is None:
            score = -current
        else:
            score = Ori - current
        return score, path

    def calculate_fitness(population):
        fitness_scores = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(fitness_function, path) for path in population]
            for future in futures:
                max_score, best_sub_path = future.result()
                fitness_scores.append((max_score, best_sub_path))
        return sorted(fitness_scores, key=lambda x: x[0], reverse=True)

    def selection(fitness_scores, rate):
        keep = max(2, int(len(fitness_scores) * rate))
        selected = fitness_scores[:min(len(fitness_scores), keep)]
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
        if len(selected) == 1:
            return selected[0], selected[0]
        if not selected:
            return [], []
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

    if best_cost == float("-inf"):
        Ox = float("inf")
    elif Ori is None:
        Ox = -best_cost
    else:
        Ox = Ori - best_cost

    return Ox, best_path


def find_best_pass_sequence(file_path: str, llvm_tools_path: str,
                            population_size: int = 100,
                            max_length: int = 30,
                            min_length: int = 10,
                            metric_type: str = "size",
                            generations: int = 10,
                            max_workers: int = 4) -> Dict:

    ll_code = read_llvm_ir_file(file_path)

    pass_sequences = generate_population(synerpairs, size=population_size,
                                         max_length=max_length, min_length=min_length)

    best_metric_value, best_sequence = LeverageSyner_GA(
        synerpairs,
        ll_code,
        pass_sequences,
        llvm_tools_path,
        metric_type=metric_type,
        generations=generations,
        max_workers=max_workers,
    )

    baseline_pass = get_baseline_pass(metric_type)
    baseline_metric = get_metric(ll_code, baseline_pass, metric_type, llvm_tools_path)
    fallback_sequence = baseline_pass

    if baseline_metric is None:
        improvement = 0
        if best_sequence is None:
            best_sequence = fallback_sequence
    elif best_metric_value == float('inf'):
        improvement = 0
        best_sequence = fallback_sequence
    elif baseline_metric == 0:
        improvement = 0
        if best_sequence is None:
            best_sequence = fallback_sequence
    else:
        improvement = ((baseline_metric - best_metric_value) / baseline_metric) * 100
        if best_sequence is None:
            best_sequence = fallback_sequence
            improvement = 0

    result = {
        "best_pass_sequence": best_sequence,
        "improvement_percentage": round(improvement, 2),
    }

    return result
