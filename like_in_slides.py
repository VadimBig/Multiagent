import random
from typing import List, Tuple
from matrix_generator import random_connected_adj_matrix

ALPHA = 0.1
MAX_DELAY = 2
NOISE_STD = 0.5
LINK_FAIL_PROB = 0.2
NEIGHBOR_MESSAGE_COST = 10
SUPERVISOR_MESSAGE_COST = 1000


class LocalVotingAgent:
    def __init__(self, idx: int, x0: float, noisy_channel: bool) -> None:
        self.idx = idx
        self.x = float(x0)
        self.noisy_channel = noisy_channel
        self.neighbors: List["LocalVotingAgent"] = []
        self.history: List[float] = [float(x0)]
        self.spent = 0

    def set_neighbors(self, neighbors: List["LocalVotingAgent"]) -> None:
        self.neighbors = neighbors

    def _measure(self, value: float) -> float:
        if not self.noisy_channel:
            return value
        return value + random.gauss(0.0, NOISE_STD)

    def _sample_neighbor_state(self, neighbor: "LocalVotingAgent") -> float:
        if not self.noisy_channel:
            return neighbor.x
        delay = random.randint(0, MAX_DELAY)
        hist = neighbor.history
        position = max(0, len(hist) - 1 - delay)
        return hist[position]

    def _link_alive(self) -> bool:
        if not self.noisy_channel:
            return True
        return random.random() >= LINK_FAIL_PROB

    def step(self) -> None:
        y_self = self._measure(self.x)
        control = 0.0
        for neighbor in self.neighbors:
            if not self._link_alive():
                continue
            delayed = self._sample_neighbor_state(neighbor)
            y_neighbor = self._measure(delayed)
            control += (y_neighbor - y_self)
            self.spent += NEIGHBOR_MESSAGE_COST
        self.x = self.x + ALPHA * control
        self.history.append(self.x)


def simulate_local_voting(
    adjacency_matrix: List[List[int]],
    noisy_channel: bool,
    num_iterations: int = 100,
) -> Tuple[float, List[List[float]], int]:
    n = len(adjacency_matrix)
    initial = [float(i) for i in range(n)]
    agents = [LocalVotingAgent(i, initial[i], noisy_channel) for i in range(n)]

    for i, agent in enumerate(agents):
        neighbors = [agents[j] for j, linked in enumerate(adjacency_matrix[i]) if linked]
        agent.set_neighbors(neighbors)

    true_average = sum(initial) / n
    trajectories: List[List[float]] = [[agent.x] for agent in agents]

    for t in range(num_iterations):
        print(f"Итерация {t + 1}")
        for agent in agents:
            agent.step()
        for i, agent in enumerate(agents):
            trajectories[i].append(agent.x)
            print(f"Агент {i} думает, что среднее {agent.x}")

    total_spent = sum(agent.spent for agent in agents) + SUPERVISOR_MESSAGE_COST
    return true_average, trajectories, total_spent


def main() -> None:
    n = 5
    adjacency_matrix = random_connected_adj_matrix(n)
    print("Матрица смежности:")
    for row in adjacency_matrix:
        print(row)

    true_average, trajectories, total_spent = simulate_local_voting(
        adjacency_matrix, noisy_channel=True, num_iterations=100
    )

    print("Истинное среднее:", true_average)
    print("Финальные значения агентов:")
    for i, history in enumerate(trajectories):
        print(f"агент {i}: x_T = {history[-1]}")
    print(f"Итоговая сумма {total_spent}")


if __name__ == "__main__":
    main()
