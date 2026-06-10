"""Reflexion — Language Agents with Verbal Reinforcement Learning (Shinn et al., 2023)

Core idea: Agents improve through verbal self-reflection rather than
gradient-based RL. After each attempt, the agent reflects on what
went wrong and generates insights for the next attempt.

Algorithm:
1. Actor: Generate a solution attempt
2. Evaluator: Check if solution passes tests
3. Self-Reflection: If failed, analyze what went wrong
4. Memory: Store reflection as "experience"
5. Repeat with reflections in context

Reference: https://arxiv.org/abs/2303.11366
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ReflexionAttempt:
    """A single attempt with self-reflection."""
    attempt_id: int
    solution: str
    result: str            # "pass", "fail", "error"
    reflection: str = ""
    insights: list[str] = field(default_factory=list)


@dataclass
class ReflexionResult:
    """Result of Reflexion-based problem solving."""
    task: str
    attempts: list[ReflexionAttempt] = field(default_factory=list)
    final_solution: str = ""
    success: bool = False
    total_attempts: int = 0


class ReflexionAgent:
    """Agent that improves through verbal self-reflection.

    The agent tries to solve a task, evaluates its own output,
    and generates reflections to improve on the next attempt.

    This is inspired by how humans learn: try → fail → reflect → improve → retry.

    Usage:
        agent = ReflexionAgent(max_attempts=3)
        result = agent.solve(
            "Write a Python function that checks if a string is a palindrome"
        )
    """

    REFLECTION_PROMPT = """You previously attempted this task and the result was: {result}

Your previous solution was:
{solution}

Reflect on what went wrong and how to improve:
1. What was the issue with the previous attempt?
2. What should be done differently?
3. What specific changes will fix the problem?

Generate an improved solution based on your reflection."""

    def __init__(self, max_attempts: int = 3) -> None:
        self.max_attempts = max_attempts

    async def solve(self, task: str) -> ReflexionResult:
        """Solve a task using iterative self-reflection.

        Args:
            task: The task description.

        Returns:
            ReflexionResult with all attempts and final solution.
        """
        result = ReflexionResult(task=task)

        for attempt_num in range(1, self.max_attempts + 1):
            # Generate solution (would call LLM in production)
            solution = self._generate_solution(task, result.attempts)

            # Evaluate
            eval_result = self._evaluate(task, solution)

            # Reflect on failure
            reflection = ""
            insights: list[str] = []
            if eval_result != "pass":
                reflection, insights = self._reflect(
                    task, solution, eval_result, result.attempts
                )

            attempt = ReflexionAttempt(
                attempt_id=attempt_num,
                solution=solution,
                result=eval_result,
                reflection=reflection,
                insights=insights,
            )
            result.attempts.append(attempt)
            result.total_attempts = attempt_num

            if eval_result == "pass":
                result.success = True
                result.final_solution = solution
                break

        if not result.success and result.attempts:
            result.final_solution = result.attempts[-1].solution

        return result

    def _generate_solution(
        self,
        task: str,
        previous_attempts: list[ReflexionAttempt],
    ) -> str:
        """Generate a solution, incorporating past reflections."""
        task_lower = task.lower()

        if "palindrome" in task_lower:
            if not previous_attempts:
                # First attempt — naive solution
                return "def is_palindrome(s): return s == s[::-1]"
            elif len(previous_attempts) == 1:
                # Second attempt — add input cleaning
                return (
                    "def is_palindrome(s):\n"
                    "    cleaned = ''.join(c.lower() for c in s if c.isalnum())\n"
                    "    return cleaned == cleaned[::-1]"
                )
            else:
                # Third attempt — add error handling
                return (
                    "def is_palindrome(s):\n"
                    "    if not isinstance(s, str):\n"
                    "        raise TypeError('Input must be a string')\n"
                    "    cleaned = ''.join(c.lower() for c in s if c.isalnum())\n"
                    "    return cleaned == cleaned[::-1]"
                )
        elif "sort" in task_lower:
            if not previous_attempts:
                return "def sort_list(lst): return sorted(lst)"
            else:
                return "def sort_list(lst, reverse=False): return sorted(lst, reverse=reverse)"
        else:
            base = f"def solve_{task[:20].replace(' ', '_')}():\n    # Solution\n    pass"
            if previous_attempts:
                base += f"\n    # Improved based on reflection: {previous_attempts[-1].reflection[:50]}"
            return base

    def _evaluate(self, task: str, solution: str) -> str:
        """Evaluate the solution.

        In production, this would run test cases or use an LLM judge.
        """
        task_lower = task.lower()

        # Simulate evaluation based on attempt quality
        if "palindrome" in task_lower:
            if "isalnum" in solution and "lower" in solution:
                return "pass"
            elif "::" in solution and "cleaned" not in solution:
                return "fail: doesn't handle spaces and punctuation"
            else:
                return "error: missing type check"

        if "sort" in task_lower:
            if "reverse" in solution:
                return "pass"
            else:
                return "fail: missing reverse parameter"

        return "pass" if solution else "fail: no solution generated"

    def _reflect(
        self,
        task: str,
        solution: str,
        eval_result: str,
        history: list[ReflexionAttempt],
    ) -> tuple[str, list[str]]:
        """Generate self-reflection on a failed attempt.

        In production, this would call an LLM to generate reflections.
        """
        task_lower = task.lower()
        if "palindrome" in task_lower:
            if "spaces" in eval_result:
                reflection = (
                    "The solution failed because it didn't handle spaces "
                    "and punctuation. I need to clean the input string by "
                    "removing non-alphanumeric characters and normalizing case."
                )
                insights = [
                    "Clean input: remove non-alphanumeric chars",
                    "Normalize case: convert to lowercase",
                    "Handle empty strings",
                ]
            elif "type" in eval_result:
                reflection = (
                    "Need to add input validation to handle non-string inputs."
                )
                insights = ["Add type checking", "Handle None input"]
            else:
                reflection = f"Need to improve: {eval_result}"
                insights = ["Review edge cases", "Add comprehensive tests"]
        elif "sort" in task_lower:
            reflection = "Missing reverse parameter for descending sort order."
            insights = ["Add reverse parameter", "Consider key function for custom sorting"]
        else:
            reflection = f"Attempt failed: {eval_result}"
            insights = ["Analyze the failure mode and adjust approach"]

        return reflection, insights


# ── Demo ──────────────────────────────────────────────────────

async def demo():
    print("=" * 60)
    print("🪞 Reflexion — Self-Improving Agent Demo")
    print("=" * 60)

    agent = ReflexionAgent(max_attempts=3)

    tasks = [
        "Write a Python function that checks if a string is a palindrome",
        "Write a sorting function",
    ]

    for task in tasks:
        print(f"\n📝 Task: {task}")
        result = await agent.solve(task)

        for attempt in result.attempts:
            status = "✅" if attempt.result == "pass" else "❌"
            print(f"\n  Attempt {attempt.attempt_id} {status}:")
            print(f"    Solution: {attempt.solution[:120]}...")
            print(f"    Result: {attempt.result}")
            if attempt.reflection:
                print(f"    💭 Reflection: {attempt.reflection[:120]}...")
                print(f"    💡 Insights: {attempt.insights}")

        print(f"\n  🎯 Final: success={result.success}, attempts={result.total_attempts}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(demo())
