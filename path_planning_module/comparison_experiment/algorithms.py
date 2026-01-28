import numpy as np
import heapq
import random
from typing import List, Tuple, Optional
from scipy.spatial.distance import cdist
class AStarPlanner:
    def __init__(self, obstacle_mask: np.ndarray, dilation_radius: int = 5):
        self.original_mask = obstacle_mask
        self.dilation_radius = dilation_radius
        self.obstacle_mask = self._dilate_mask(obstacle_mask, dilation_radius)
        self.height, self.width = obstacle_mask.shape
        self.directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        self.direction_costs = [1.0, 1.0, 1.0, 1.0, 1.414, 1.414, 1.414, 1.414]
    def _dilate_mask(self, mask: np.ndarray, radius: int) -> np.ndarray:
        import cv2
        if radius <= 0:
            return mask.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
        return dilated.astype(bool)
    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)
    def _is_valid(self, x: int, y: int) -> bool:
        if 0 <= x < self.height and 0 <= y < self.width:
            return not self.obstacle_mask[x, y]
        return False
    def plan(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        if not self._is_valid(start[0], start[1]) or not self._is_valid(goal[0], goal[1]):
            return [start, goal]
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self._heuristic(start, goal)}
        while open_set:
            current = heapq.heappop(open_set)[1]
            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1]
            for i, (dx, dy) in enumerate(self.directions):
                neighbor = (current[0] + dx, current[1] + dy)
                if not self._is_valid(neighbor[0], neighbor[1]):
                    continue
                tentative_g = g_score[current] + self.direction_costs[i]
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self._heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        return [start, goal]
    def plan_sequence(self, points: List[Tuple[int, int]], sequence: List[int]) -> List[Tuple[int, int]]:
        if len(sequence) < 2:
            return [points[sequence[0]]] if sequence else []
        full_path = []
        for i in range(len(sequence)):
            start_idx = sequence[i]
            end_idx = sequence[(i + 1) % len(sequence)]
            segment = self.plan(points[start_idx], points[end_idx])
            if segment:
                if full_path and segment[0] == full_path[-1]:
                    full_path.extend(segment[1:])
                else:
                    full_path.extend(segment)
        return full_path
class NearestNeighborTSP:
    def __init__(self, points: List[Tuple[int, int]]):
        self.points = np.array(points)
        self.n = len(points)
        self.distance_matrix = cdist(self.points, self.points, 'euclidean')
    def solve(self, start_idx: int = 0) -> Tuple[List[int], float]:
        if self.n == 0:
            return [], 0.0
        if self.n == 1:
            return [0], 0.0
        visited = [False] * self.n
        sequence = [start_idx]
        visited[start_idx] = True
        total_distance = 0.0
        current = start_idx
        for _ in range(self.n - 1):
            nearest = -1
            nearest_dist = float('inf')
            for j in range(self.n):
                if not visited[j] and self.distance_matrix[current, j] < nearest_dist:
                    nearest = j
                    nearest_dist = self.distance_matrix[current, j]
            if nearest != -1:
                sequence.append(nearest)
                visited[nearest] = True
                total_distance += nearest_dist
                current = nearest
        total_distance += self.distance_matrix[current, start_idx]
        return sequence, total_distance
class TabuSearchTSP:
    def __init__(self, points: List[Tuple[int, int]], tabu_tenure: int = 10, max_iterations: int = 100):
        self.points = np.array(points)
        self.n = len(points)
        self.distance_matrix = cdist(self.points, self.points, 'euclidean')
        self.tabu_tenure = tabu_tenure
        self.max_iterations = max_iterations
    def _calculate_tour_length(self, tour: List[int]) -> float:
        total = 0.0
        for i in range(len(tour)):
            total += self.distance_matrix[tour[i], tour[(i + 1) % len(tour)]]
        return total
    def _two_opt_swap(self, tour: List[int], i: int, j: int) -> List[int]:
        return tour[:i] + tour[i:j+1][::-1] + tour[j+1:]
    def solve(self, start_idx: int = 0) -> Tuple[List[int], float]:
        if self.n <= 3:
            nn = NearestNeighborTSP(self.points.tolist())
            return nn.solve(start_idx)
        nn = NearestNeighborTSP(self.points.tolist())
        current_tour, _ = nn.solve(start_idx)
        best_tour = current_tour.copy()
        best_length = self._calculate_tour_length(best_tour)
        tabu_list = {}
        for iteration in range(self.max_iterations):
            best_neighbor = None
            best_neighbor_length = float('inf')
            best_move = None
            for i in range(1, self.n - 1):
                for j in range(i + 1, self.n):
                    move = (min(current_tour[i], current_tour[j]), max(current_tour[i], current_tour[j]))
                    if move in tabu_list and tabu_list[move] > iteration:
                        continue
                    neighbor = self._two_opt_swap(current_tour, i, j)
                    neighbor_length = self._calculate_tour_length(neighbor)
                    if neighbor_length < best_neighbor_length:
                        best_neighbor = neighbor
                        best_neighbor_length = neighbor_length
                        best_move = move
            if best_neighbor is None:
                break
            current_tour = best_neighbor
            if best_move:
                tabu_list[best_move] = iteration + self.tabu_tenure
            if best_neighbor_length < best_length:
                best_tour = best_neighbor.copy()
                best_length = best_neighbor_length
        start_pos = best_tour.index(start_idx)
        best_tour = best_tour[start_pos:] + best_tour[:start_pos]
        return best_tour, best_length
class GeneticAlgorithmTSP:
    def __init__(self, points: List[Tuple[int, int]], population_size: int = 50,
                 generations: int = 100, mutation_rate: float = 0.1, elite_size: int = 5):
        self.points = np.array(points)
        self.n = len(points)
        self.distance_matrix = cdist(self.points, self.points, 'euclidean')
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elite_size = elite_size
    def _calculate_fitness(self, tour: List[int]) -> float:
        total = 0.0
        for i in range(len(tour)):
            total += self.distance_matrix[tour[i], tour[(i + 1) % len(tour)]]
        return 1.0 / (total + 1e-10)
    def _create_initial_population(self) -> List[List[int]]:
        population = []
        base = list(range(self.n))
        nn = NearestNeighborTSP(self.points.tolist())
        nn_tour, _ = nn.solve(0)
        population.append(nn_tour)
        for _ in range(self.population_size - 1):
            tour = base.copy()
            random.shuffle(tour)
            population.append(tour)
        return population
    def _tournament_selection(self, population: List[List[int]], fitnesses: List[float], tournament_size: int = 3) -> List[int]:
        indices = random.sample(range(len(population)), tournament_size)
        best_idx = max(indices, key=lambda i: fitnesses[i])
        return population[best_idx].copy()
    def _order_crossover(self, parent1: List[int], parent2: List[int]) -> List[int]:
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))
        child = [-1] * size
        child[start:end+1] = parent1[start:end+1]
        remaining = [gene for gene in parent2 if gene not in child]
        idx = 0
        for i in range(size):
            if child[i] == -1:
                child[i] = remaining[idx]
                idx += 1
        return child
    def _inversion_mutation(self, tour: List[int]) -> List[int]:
        if random.random() < self.mutation_rate:
            i, j = sorted(random.sample(range(len(tour)), 2))
            tour[i:j+1] = tour[i:j+1][::-1]
        return tour
    def solve(self, start_idx: int = 0) -> Tuple[List[int], float]:
        if self.n <= 3:
            nn = NearestNeighborTSP(self.points.tolist())
            return nn.solve(start_idx)
        population = self._create_initial_population()
        best_tour = None
        best_length = float('inf')
        for generation in range(self.generations):
            fitnesses = [self._calculate_fitness(tour) for tour in population]
            for i, tour in enumerate(population):
                length = 1.0 / fitnesses[i] - 1e-10
                if length < best_length:
                    best_length = length
                    best_tour = tour.copy()
            sorted_indices = np.argsort(fitnesses)[::-1]
            new_population = [population[i].copy() for i in sorted_indices[:self.elite_size]]
            while len(new_population) < self.population_size:
                parent1 = self._tournament_selection(population, fitnesses)
                parent2 = self._tournament_selection(population, fitnesses)
                child = self._order_crossover(parent1, parent2)
                child = self._inversion_mutation(child)
                new_population.append(child)
            population = new_population
        if best_tour is None:
            nn = NearestNeighborTSP(self.points.tolist())
            return nn.solve(start_idx)
        start_pos = best_tour.index(start_idx)
        best_tour = best_tour[start_pos:] + best_tour[:start_pos]
        return best_tour, best_length
class TheoreticalTSP:
    def __init__(self, points: List[Tuple[int, int]]):
        self.points = np.array(points)
        self.n = len(points)
        self.distance_matrix = cdist(self.points, self.points, 'euclidean')
    def solve_exact(self, start_idx: int = 0) -> Tuple[List[int], float]:
        if self.n <= 1:
            return list(range(self.n)), 0.0
        if self.n > 12:
            nn = NearestNeighborTSP(self.points.tolist())
            return nn.solve(start_idx)
        n = self.n
        dist = self.distance_matrix
        dp = {}
        parent = {}
        for i in range(n):
            if i != start_idx:
                dp[(1 << i, i)] = dist[start_idx, i]
                parent[(1 << i, i)] = start_idx
        for size in range(2, n):
            for subset in range(1, 1 << n):
                if bin(subset).count('1') != size or subset & (1 << start_idx):
                    continue
                for last in range(n):
                    if last == start_idx or not (subset & (1 << last)):
                        continue
                    prev_subset = subset ^ (1 << last)
                    if prev_subset == 0:
                        continue
                    best_dist = float('inf')
                    best_prev = -1
                    for prev in range(n):
                        if prev == start_idx or prev == last or not (prev_subset & (1 << prev)):
                            continue
                        if (prev_subset, prev) in dp:
                            cand = dp[(prev_subset, prev)] + dist[prev, last]
                            if cand < best_dist:
                                best_dist = cand
                                best_prev = prev
                    if best_dist < float('inf'):
                        dp[(subset, last)] = best_dist
                        parent[(subset, last)] = best_prev
        full_mask = ((1 << n) - 1) ^ (1 << start_idx)
        best_length = float('inf')
        best_last = -1
        for last in range(n):
            if last != start_idx and (full_mask, last) in dp:
                cand = dp[(full_mask, last)] + dist[last, start_idx]
                if cand < best_length:
                    best_length = cand
                    best_last = last
        if best_last == -1:
            nn = NearestNeighborTSP(self.points.tolist())
            return nn.solve(start_idx)
        tour = [start_idx]
        current = best_last
        current_mask = full_mask
        while current != start_idx and (current_mask, current) in parent:
            tour.append(current)
            prev = parent[(current_mask, current)]
            current_mask = current_mask ^ (1 << current)
            current = prev
        tour = tour[::-1]
        return tour, best_length
