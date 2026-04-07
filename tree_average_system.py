from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from matrix_generator import generate_adjacency_matrix, random_connected_adj_matrix

NEIGHBOR_MESSAGE_COST = 10
SUPERVISOR_MESSAGE_COST = 1000


@dataclass
class Message:
    kind: str
    sender: int
    payload: Optional[Tuple[float, int]] = None


class TreeAgent:
    def __init__(self, idx: int, x: float) -> None:
        self.idx = idx
        self.x = float(x)
        self.neighbors: List["TreeAgent"] = []

        self.parent: Optional[int] = None
        self.children: set = set()
        self.pending_children_replies: set = set()
        self.is_root = False
        self.tree_done = False

        self.received_aggs: Dict[int, Tuple[float, int]] = {}
        self.reported = False

        self.inbox: List[Message] = []

    def set_neighbors(self, neighbors: List["TreeAgent"]) -> None:
        self.neighbors = neighbors

    def _send(self, to: "TreeAgent", msg: Message) -> int:
        to.inbox.append(msg)
        return NEIGHBOR_MESSAGE_COST

    def _neighbor_by_idx(self, idx: int) -> "TreeAgent":
        for n in self.neighbors:
            if n.idx == idx:
                return n
        raise KeyError(idx)

    def start_as_root(self) -> int:
        self.is_root = True
        self.parent = -1
        cost = 0
        for n in self.neighbors:
            cost += self._send(n, Message(kind='PARENT?', sender=self.idx))
            self.pending_children_replies.add(n.idx)
        return cost

    def process_inbox(self) -> int:
        cost = 0
        inbox, self.inbox = self.inbox, []

        for msg in inbox:
            if msg.kind == 'PARENT?':
                if self.parent is None:
                    self.parent = msg.sender
                    parent_agent = self._neighbor_by_idx(msg.sender)
                    cost += self._send(parent_agent, Message(kind='CHILD', sender=self.idx))
                    for n in self.neighbors:
                        if n.idx != msg.sender:
                            cost += self._send(n, Message(kind='PARENT?', sender=self.idx))
                            self.pending_children_replies.add(n.idx)
                else:
                    sender_agent = self._neighbor_by_idx(msg.sender)
                    cost += self._send(sender_agent, Message(kind='NOT_CHILD', sender=self.idx))

            elif msg.kind == 'CHILD':
                self.children.add(msg.sender)
                self.pending_children_replies.discard(msg.sender)

            elif msg.kind == 'NOT_CHILD':
                self.pending_children_replies.discard(msg.sender)

            elif msg.kind == 'AGG':
                self.received_aggs[msg.sender] = msg.payload

        if (self.parent is not None
                and not self.pending_children_replies
                and not self.tree_done):
            self.tree_done = True

        if self.tree_done and not self.reported:
            if self.children.issubset(set(self.received_aggs.keys())):
                total = self.x
                cnt = 1
                for ch in self.children:
                    s, c = self.received_aggs[ch]
                    total += s
                    cnt += c

                if self.is_root:
                    avg = total / cnt
                    print(f"[root {self.idx}] собрал sum={total}, count={cnt}, avg={avg}")
                    print(f"[root {self.idx}] отправляет в центр {avg}")
                    cost += SUPERVISOR_MESSAGE_COST
                    self.reported = True
                    self._final_avg = avg
                else:
                    parent_agent = self._neighbor_by_idx(self.parent)
                    cost += self._send(parent_agent,
                                       Message(kind='AGG', sender=self.idx,
                                               payload=(total, cnt)))
                    self.reported = True

        return cost


def simulate_tree_average(adjacency_matrix: List[List[int]],
                          values: List[float]) -> Tuple[float, float, int, int]:
    n = len(adjacency_matrix)
    agents = [TreeAgent(i, values[i]) for i in range(n)]
    for i, a in enumerate(agents):
        a.set_neighbors([agents[j] for j, c in enumerate(adjacency_matrix[i]) if c])

    total_cost = agents[0].start_as_root()

    iteration = 0
    max_iters = 4 * n
    while iteration < max_iters:
        iteration += 1
        if not any(a.inbox for a in agents):
            break
        round_cost = 0
        for a in agents:
            round_cost += a.process_inbox()
        total_cost += round_cost
        print(f"Итерация {iteration}: стоимость раунда ${round_cost}, суммарно ${total_cost}")
        if agents[0].reported:
            break

    true_avg = sum(values) / n
    final_avg = getattr(agents[0], '_final_avg', float('nan'))
    return true_avg, final_avg, total_cost, iteration


def run_case(name: str, adj: List[List[int]]) -> None:
    n = len(adj)
    values = [float(i) for i in range(n)]
    print(f"\n=== {name} (N={n}) ===")
    print("Матрица смежности:")
    for row in adj:
        print(" ", row)
    true_avg, final_avg, cost, iters = simulate_tree_average(adj, values)
    print(f"Истинное среднее:    {true_avg}")
    print(f"Посчитано корнем:    {final_avg}")
    print(f"Совпадение:          {true_avg == final_avg}")
    print(f"Итераций:            {iters}")
    print(f"Суммарная стоимость: ${cost}")


def main() -> None:
    import random
    run_case("Цепочка 3", generate_adjacency_matrix(3))
    run_case("Цепочка 5", generate_adjacency_matrix(5))
    random.seed(42)
    run_case("Случайный связный 6 + 3 ребра", random_connected_adj_matrix(6, extra_edges=3))


if __name__ == "__main__":
    main()
