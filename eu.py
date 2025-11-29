import math
import time
import random
from typing import List, Tuple, Dict

class TSPSolver:
    def __init__(self, node_count=1000):
        self.node_count = node_count
        self.distance_matrix = None
        self.population_size = 50  # Reduced for faster computation
        self.generations = 500
        self.mutation_rate = 0.1
        self.elite_size = 5
        
    def build_distance_matrix(self, edges: List[Tuple[int, int, float]]):
        """Build distance matrix from edge list without numpy"""
        self.distance_matrix = [[0.0] * self.node_count for _ in range(self.node_count)]
        for node1, node2, dist in edges:
            self.distance_matrix[node1-1][node2-1] = dist
            self.distance_matrix[node2-1][node1-1] = dist
    
    def tour_distance(self, tour: List[int]) -> float:
        """Calculate total distance of a tour"""
        total = 0.0
        n = len(tour)
        for i in range(n):
            total += self.distance_matrix[tour[i]][tour[(i+1) % n]]
        return total
    
    def initialize_population(self) -> List[List[int]]:
        """Generate initial random population"""
        population = []
        base_tour = list(range(self.node_count))
        
        for _ in range(self.population_size):
            tour = base_tour.copy()
            random.shuffle(tour)
            population.append(tour)
        
        return population
    
    def ordered_crossover(self, parent1: List[int], parent2: List[int]) -> List[int]:
        """Ordered Crossover for TSP"""
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))
        
        child = [None] * size
        child[start:end] = parent1[start:end]
        
        ptr = end
        for gene in parent2:
            if gene not in child:
                if ptr >= size:
                    ptr = 0
                child[ptr] = gene
                ptr += 1
        
        return child
    
    def swap_mutation(self, tour: List[int]) -> List[int]:
        """Swap mutation operator"""
        if random.random() < self.mutation_rate:
            i, j = random.sample(range(len(tour)), 2)
            tour[i], tour[j] = tour[j], tour[i]
        return tour
    
    def two_opt_swap(self, tour: List[int]) -> List[int]:
        """2-opt local search improvement - limited iterations for speed"""
        n = len(tour)
        improved = True
        max_iterations = 1000  # Limit iterations for speed
        iterations = 0
        
        while improved and iterations < max_iterations:
            improved = False
            iterations += 1
            
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    if j - i == 1:
                        continue
                    
                    # Calculate distance change
                    old_dist = (self.distance_matrix[tour[i-1]][tour[i]] + 
                               self.distance_matrix[tour[j]][tour[(j+1) % n]])
                    new_dist = (self.distance_matrix[tour[i-1]][tour[j]] + 
                               self.distance_matrix[tour[i]][tour[(j+1) % n]])
                    
                    if new_dist < old_dist:
                        tour[i:j+1] = reversed(tour[i:j+1])
                        improved = True
                        break
                if improved:
                    break
        return tour
    
    def selection(self, population: List[List[int]]) -> List[List[int]]:
        """Tournament selection"""
        selected = []
        for _ in range(len(population)):
            contestants = random.sample(population, 3)
            winner = min(contestants, key=lambda x: self.tour_distance(x))
            selected.append(winner)
        return selected
    
    def solve(self, edges: List[Tuple[int, int, float]], time_limit=30) -> Tuple[List[int], float, int]:
        """Main solving function"""
        start_time = time.time()
        print("Building distance matrix...")
        self.build_distance_matrix(edges)
        
        print("Initializing population...")
        population = self.initialize_population()
        population.sort(key=lambda x: self.tour_distance(x))
        
        best_tour = population[0].copy()
        best_distance = self.tour_distance(best_tour)
        cycles_evaluated = len(population)
        
        print("Starting genetic algorithm...")
        generation = 0
        
        while time.time() - start_time < time_limit and generation < self.generations:
            # Evaluate fitness and sort
            population.sort(key=lambda x: self.tour_distance(x))
            cycles_evaluated += len(population)
            
            # Update best solution
            current_best = population[0]
            current_distance = self.tour_distance(current_best)
            
            if current_distance < best_distance:
                best_tour = current_best.copy()
                best_distance = current_distance
                print(f"Generation {generation}: New best distance = {best_distance:.2f}")
            
            # Elitism - keep best solutions
            elite = population[:self.elite_size]
            
            # Selection
            selected = self.selection(population)
            
            # Crossover and mutation
            new_population = elite.copy()
            while len(new_population) < self.population_size:
                parent1, parent2 = random.sample(selected, 2)
                child = self.ordered_crossover(parent1, parent2)
                child = self.swap_mutation(child)
                
                # Apply 2-opt to some individuals (less frequently for speed)
                if random.random() < 0.1:  # Reduced probability
                    child = self.two_opt_swap(child)
                
                new_population.append(child)
            
            population = new_population
            generation += 1
        
        # Final 2-opt on best tour
        print("Applying final optimization...")
        best_tour = self.two_opt_swap(best_tour)
        best_distance = self.tour_distance(best_tour)
        
        return best_tour, best_distance, cycles_evaluated

def read_graph_data(filename: str) -> List[Tuple[int, int, float]]:
    """Read graph data from file"""
    edges = []
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
            
        # Find the start of data (skip header lines)
        start_index = 0
        for i, line in enumerate(lines):
            if line.strip().startswith("1") and len(line.strip().split()) >= 3:
                start_index = i
                break
        
        # Read edges
        for line in lines[start_index:]:
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    node1 = int(parts[0])
                    node2 = int(parts[1])
                    distance = float(parts[2])
                    edges.append((node1, node2, distance))
                except ValueError:
                    continue
                    
    except FileNotFoundError:
        print(f"Error: File {filename} not found")
    except Exception as e:
        print(f"Error reading file: {e}")
    
    return edges

def main():
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python tsp_solver.py <input_file> <output_file>")
        print("Example: python tsp_solver.py TSP_1000_euclidianDistance.txt solution.txt")
        return
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    print(f"Reading graph data from {input_file}...")
    edges = read_graph_data(input_file)
    
    if not edges:
        print("No edges found in file. Please check the file format.")
        return
    
    print(f"Loaded {len(edges)} edges")
    print("Starting TSP solver...")
    
    solver = TSPSolver(1000)
    best_tour, best_distance, cycles_evaluated = solver.solve(edges, 55)  # 55 seconds
    
    # Convert to 1-indexed and add starting node at end to complete cycle
    tour_1_indexed = [node + 1 for node in best_tour]
    tour_1_indexed.append(tour_1_indexed[0])  # Complete the cycle
    
    # Save solution
    with open(output_file, 'w') as f:
        f.write(", ".join(map(str, tour_1_indexed)))
    
    print(f"\n--- RESULTS ---")
    print(f"Best tour cost: {best_distance:.2f}")
    print(f"Cycles evaluated: {cycles_evaluated:.1e}")
    print(f"Solution saved to: {output_file}")

if __name__ == "__main__":
    main()