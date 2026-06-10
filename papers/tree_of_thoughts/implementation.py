"""Tree of Thoughts — Deliberate Problem Solving with LLMs (Yao et al., 2023)

Core idea: Instead of a linear chain of reasoning, explore multiple
reasoning paths as a tree. Generate branches, evaluate each, prune
bad ones, and expand the best.

Algorithm:
1. Generate N "thoughts" (branches) from current state
2. Evaluate each thought for promise/validity
3. Keep top-K thoughts (beam search) or all above threshold
4. Expand selected thoughts further
5. Repeat until solution found or depth limit reached

Reference: https://arxiv.org/abs/2305.10601
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ThoughtNode:
    """A node in the tree of thoughts."""
    id: str
    content: str
    score: float = 0.0
    children: list["ThoughtNode"] = field(default_factory=list)
    parent: "ThoughtNode | None" = None
    depth: int = 0
    is_solution: bool = False


@dataclass
class ToTResult:
    """Result of Tree-of-Thought search."""
    problem: str
    root: ThoughtNode | None = None
    solution_path: list[ThoughtNode] = field(default_factory=list)
    nodes_explored: int = 0
    nodes_pruned: int = 0
    success: bool = False


class TreeOfThoughtSolver:
    """Tree-of-Thought problem solver.

    Demonstrates the ToT algorithm for solving problems that require
    exploration of multiple reasoning paths.

    Usage:
        solver = TreeOfThoughtSolver(num_branches=3, max_depth=3)
        result = solver.solve("How to optimize a slow web application?")
    """

    def __init__(
        self,
        num_branches: int = 3,
        max_depth: int = 3,
        beam_width: int = 2,
    ) -> None:
        self.num_branches = num_branches
        self.max_depth = max_depth
        self.beam_width = beam_width
        self._node_counter = 0

    def solve(self, problem: str) -> ToTResult:
        """Solve a problem using Tree-of-Thought search.

        Args:
            problem: The problem description.

        Returns:
            ToTResult with solution path and stats.
        """
        self._node_counter = 0

        # Create root node
        root = self._create_node(f"Problem: {problem}", depth=0)
        result = ToTResult(problem=problem, root=root)
        current_level = [root]

        for depth in range(1, self.max_depth + 1):
            next_level: list[ThoughtNode] = []

            for node in current_level:
                # Generate branches
                branches = self._generate_thoughts(node, problem, depth)

                # Evaluate and score each branch
                scored = [(b, self._evaluate_thought(b, problem)) for b in branches]
                result.nodes_explored += len(branches)

                # Add best branches as children
                scored.sort(key=lambda x: x[1], reverse=True)

                for branch, score in scored[:self.num_branches]:
                    if score > 0.2:  # Threshold for keeping
                        branch.score = score
                        branch.parent = node
                        node.children.append(branch)
                        next_level.append(branch)

                        if branch.is_solution:
                            result.success = True
                            result.solution_path = self._extract_path(branch)
                            result.nodes_pruned = result.nodes_explored - len(result.solution_path)
                            return result
                    else:
                        result.nodes_pruned += 1

            # Beam search: keep only top beam_width nodes
            next_level.sort(key=lambda n: n.score, reverse=True)
            current_level = next_level[:self.beam_width]

        # No solution found — return best path
        if current_level:
            best = max(current_level, key=lambda n: n.score)
            result.solution_path = self._extract_path(best)

        return result

    def _generate_thoughts(
        self, node: ThoughtNode, problem: str, depth: int
    ) -> list[ThoughtNode]:
        """Generate branching thoughts from a node.

        In production, this would call an LLM to generate diverse thoughts.
        Here we use simulated thoughts based on the problem domain.
        """
        problem_lower = problem.lower()

        if "optimize" in problem_lower or "slow" in problem_lower:
            thoughts = {
                1: [
                    "Profile the application to identify bottlenecks",
                    "Check database query performance",
                    "Review frontend rendering performance",
                ],
                2: [
                    "Caching: Add Redis cache for frequent queries",
                    "Database: Add indexes to slow queries",
                    "Frontend: Implement lazy loading and code splitting",
                ],
                3: [
                    "Implement all optimizations and measure improvement",
                    "Deploy caching layer, then remeasure",
                ],
            }
        elif "design" in problem_lower or "build" in problem_lower:
            thoughts = {
                1: [
                    "Requirements-first approach: gather all specs",
                    "MVP-first approach: build minimal version quickly",
                    "User-first approach: start with user research",
                ],
                2: [
                    "Architecture: microservices for scalability",
                    "Architecture: monolith for simplicity and speed",
                ],
                3: [
                    "Prototype the chosen architecture and validate",
                ],
            }
        else:
            thoughts = {
                1: [
                    f"Approach A: Research {problem[:30]} thoroughly",
                    f"Approach B: Break {problem[:30]} into sub-problems",
                    f"Approach C: Find existing solutions to {problem[:30]}",
                ],
                2: [
                    "Evaluate approaches and select the most promising",
                    "Combine the best elements from each approach",
                ],
                3: [
                    "Finalize solution and verify correctness",
                ],
            }

        depth_thoughts = thoughts.get(depth, [f"Explore further: {problem[:40]}"])
        return [
            self._create_node(t, depth=depth)
            for t in depth_thoughts
        ]

    def _evaluate_thought(
        self, node: ThoughtNode, problem: str
    ) -> float:
        """Evaluate a thought's quality/promise.

        In production, this would use an LLM judge to score thoughts.
        Here we use simple heuristics.
        """
        score = 0.5  # Base score

        content_lower = node.content.lower()

        # Prefer specific, actionable thoughts
        action_words = ["implement", "build", "create", "deploy", "measure", "profile", "add"]
        score += 0.1 * sum(1 for w in action_words if w in content_lower)

        # Prefer thoughts that relate to the problem
        problem_words = set(problem.lower().split()[:5])
        thought_words = set(content_lower.split())
        overlap = len(problem_words & thought_words)
        score += 0.1 * overlap

        # Mark as solution if it contains outcome indicators
        if any(w in content_lower for w in ["finalize", "complete", "solution", "result"]):
            node.is_solution = True
            score += 0.2

        return min(score, 1.0)

    def _create_node(self, content: str, depth: int = 0) -> ThoughtNode:
        self._node_counter += 1
        return ThoughtNode(
            id=f"node_{self._node_counter}",
            content=content,
            depth=depth,
        )

    @staticmethod
    def _extract_path(node: ThoughtNode) -> list[ThoughtNode]:
        """Extract the path from root to this node."""
        path = []
        current: ThoughtNode | None = node
        while current is not None:
            path.append(current)
            current = current.parent
        path.reverse()
        return path


# ── Demo ──────────────────────────────────────────────────────

def demo():
    print("=" * 60)
    print("🌳 Tree of Thoughts — Problem Solving Demo")
    print("=" * 60)

    solver = TreeOfThoughtSolver(num_branches=3, max_depth=3, beam_width=2)

    problems = [
        "How to optimize a slow web application?",
        "Design a notification system for a mobile app",
    ]

    for problem in problems:
        print(f"\n📝 Problem: {problem}")
        result = solver.solve(problem)

        print(f"\n  🌳 Solution Path (depth={len(result.solution_path)}):")
        for node in result.solution_path:
            indent = "  " * node.depth
            marker = "✅" if node.is_solution else "💡"
            print(f"  {indent}{marker} [{node.score:.2f}] {node.content}")

        print(f"\n  📊 Stats:")
        print(f"     Nodes explored: {result.nodes_explored}")
        print(f"     Nodes pruned: {result.nodes_pruned}")
        print(f"     Success: {result.success}")


if __name__ == "__main__":
    demo()
