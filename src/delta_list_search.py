from dataclasses import dataclass
from typing import Literal, Protocol

Move = tuple[str, int, int]
MoveStatus = Literal["invalid", "deferred", "applicable"]
MoveKey = tuple[str | int, ...]


class _MoveProvider(Protocol):
    distances: list[list[int]]
    costs: list[int]

    def _get_moves(self, cycle: list[int]) -> list[Move]: ...

    def _move_delta(self, cycle: list[int], move: Move) -> int: ...

    def _apply_move(self, cycle: list[int], move: Move) -> None: ...


@dataclass(frozen=True)
class _DeltaMove:
    move_type: str
    first: int
    second: int
    signature: tuple[int, ...]
    delta: int

    @property
    def key(self) -> MoveKey:
        return (self.move_type, self.first, self.second, *self.signature)


class DeltaListSearch:
    """Cache, validate, and apply improving moves across local-search iterations."""

    def __init__(self, move_provider: _MoveProvider):
        self.move_provider = move_provider

    def run(self, cycle: list[int]) -> list[int]:
        improving_moves: dict[MoveKey, _DeltaMove] = {}

        while True:
            if not improving_moves and not self._add_improving_moves(
                cycle, improving_moves
            ):
                return cycle

            selected_move = None
            for candidate in sorted(
                improving_moves.values(), key=lambda move: (move.delta, move.key)
            ):
                status, move = self._resolve_move(cycle, candidate)
                if status == "invalid":
                    del improving_moves[candidate.key]
                elif status == "applicable":
                    if move is None:
                        raise RuntimeError(
                            "Applicable delta-list move has no move data"
                        )
                    selected_move = candidate
                    self.move_provider._apply_move(cycle, move)
                    del improving_moves[candidate.key]
                    break

            if selected_move is None:
                if not self._add_improving_moves(cycle, improving_moves):
                    return cycle

    def _add_improving_moves(
        self, cycle: list[int], improving_moves: dict[MoveKey, _DeltaMove]
    ) -> bool:
        added_move = False
        for move in self.move_provider._get_moves(cycle):
            candidate = self._describe_move(cycle, move)
            candidates = [candidate]
            if candidate.move_type == "two-opt":
                first_a, first_b, second_a, second_b = candidate.signature
                inverted_signature = self._canonical_two_opt_signature(
                    (first_a, first_b, second_b, second_a)
                )
                inverted_delta = (
                    self.move_provider.distances[first_a][second_b]
                    + self.move_provider.distances[first_b][second_a]
                    - self.move_provider.distances[first_a][first_b]
                    - self.move_provider.distances[second_a][second_b]
                )
                candidates.append(
                    _DeltaMove("two-opt", 0, 0, inverted_signature, inverted_delta)
                )

            for candidate in candidates:
                if candidate.delta < 0 and candidate.key not in improving_moves:
                    improving_moves[candidate.key] = candidate
                    added_move = True
        return added_move

    def _describe_move(self, cycle: list[int], move: Move) -> _DeltaMove:
        move_type, first, second = move
        if move_type == "two-opt":
            next_first = (first + 1) % len(cycle)
            next_second = (second + 1) % len(cycle)
            edges = (
                cycle[first],
                cycle[next_first],
                cycle[second],
                cycle[next_second],
            )
            signature = self._canonical_two_opt_signature(edges)
            return _DeltaMove(
                move_type,
                0,
                0,
                signature,
                self.move_provider._move_delta(cycle, move),
            )

        if move_type == "node-exchange":
            old_node = cycle[first]
            neighbors = sorted(
                (cycle[(first - 1) % len(cycle)], cycle[(first + 1) % len(cycle)])
            )
            return _DeltaMove(
                move_type,
                old_node,
                second,
                tuple(neighbors),
                self.move_provider._move_delta(cycle, move),
            )

        first_node, second_node = sorted((cycle[first], cycle[second]))
        positions = {node: index for index, node in enumerate(cycle)}
        first_neighbors = sorted(
            (
                cycle[(positions[first_node] - 1) % len(cycle)],
                cycle[(positions[first_node] + 1) % len(cycle)],
            )
        )
        second_neighbors = sorted(
            (
                cycle[(positions[second_node] - 1) % len(cycle)],
                cycle[(positions[second_node] + 1) % len(cycle)],
            )
        )
        return _DeltaMove(
            move_type,
            first_node,
            second_node,
            tuple(first_neighbors + second_neighbors),
            self.move_provider._move_delta(cycle, move),
        )

    @staticmethod
    def _canonical_two_opt_signature(
        edges: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        first_a, first_b, second_a, second_b = edges
        equivalent_signatures = (
            edges,
            (second_a, second_b, first_a, first_b),
            (first_b, first_a, second_b, second_a),
            (second_b, second_a, first_b, first_a),
        )
        return min(equivalent_signatures)

    def _resolve_move(
        self, cycle: list[int], candidate: _DeltaMove
    ) -> tuple[MoveStatus, Move | None]:
        size = len(cycle)
        if candidate.move_type == "two-opt":
            first_a, first_b, second_a, second_b = candidate.signature
            edge_indices = []
            directions = []
            for first, second in ((first_a, first_b), (second_a, second_b)):
                found = None
                for index in range(size):
                    start, end = cycle[index], cycle[(index + 1) % size]
                    if (start, end) == (first, second):
                        found = (index, 1)
                        break
                    if (start, end) == (second, first):
                        found = (index, -1)
                        break
                if found is None:
                    return "invalid", None
                edge_indices.append(found[0])
                directions.append(found[1])

            first_index, second_index = sorted(edge_indices)
            if (first_index + 1) % size == second_index or (
                second_index + 1
            ) % size == first_index:
                return "invalid", None
            if directions[0] != directions[1]:
                return "deferred", None
            return "applicable", ("two-opt", first_index, second_index)

        if candidate.move_type == "node-exchange":
            if candidate.first not in cycle or candidate.second in cycle:
                return "invalid", None
            position = cycle.index(candidate.first)
            neighbors = sorted(
                (cycle[(position - 1) % size], cycle[(position + 1) % size])
            )
            if tuple(neighbors) != candidate.signature:
                return "invalid", None
            return "applicable", ("node-exchange", position, candidate.second)

        if candidate.first not in cycle or candidate.second not in cycle:
            return "invalid", None
        positions = {node: index for index, node in enumerate(cycle)}
        first_position, second_position = (
            positions[candidate.first],
            positions[candidate.second],
        )
        first_neighbors = sorted(
            (
                cycle[(first_position - 1) % size],
                cycle[(first_position + 1) % size],
            )
        )
        second_neighbors = sorted(
            (
                cycle[(second_position - 1) % size],
                cycle[(second_position + 1) % size],
            )
        )
        if tuple(first_neighbors + second_neighbors) != candidate.signature:
            return "invalid", None
        return "applicable", (
            "node-swap",
            min(first_position, second_position),
            max(first_position, second_position),
        )
