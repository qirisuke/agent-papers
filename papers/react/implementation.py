"""ReAct Agent — Reasoning + Acting (Yao et al., 2022)

Core algorithm:
1. Receive task and context
2. Generate Thought: what to do next
3. Generate Action: tool call or answer
4. Observe result
5. Loop until done

Reference: https://arxiv.org/abs/2210.03629
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ReActStep:
    """A single ReAct step: Thought → Action → Observation."""
    thought: str
    action: str
    action_input: dict[str, Any] = field(default_factory=dict)
    observation: str = ""


@dataclass
class ReActResult:
    """Complete ReAct execution result."""
    task: str
    steps: list[ReActStep] = field(default_factory=list)
    final_answer: str = ""
    success: bool = False
    total_steps: int = 0


class ReActAgent:
    """Minimal ReAct agent — demonstrates the core algorithm.

    This is a self-contained implementation showing the ReAct loop
    without external dependencies. It uses a simulated environment
    where tool calls return predefined responses.

    Usage:
        agent = ReActAgent(tools=["search", "calculator", "weather"])
        result = await agent.run("What's the weather in Tokyo?")
    """

    REACT_PROMPT_TEMPLATE = """You are an agent that solves tasks step by step.

Available tools: {tools}

Use this format:
Thought: [your reasoning about what to do next]
Action: [tool name or "Finish"]
Action Input: [tool input or final answer]

{history}

Task: {task}
"""

    def __init__(self, tools: list[str] | None = None, max_steps: int = 10) -> None:
        self.tools = tools or ["search", "calculator"]
        self.max_steps = max_steps
        self._tool_registry = self._build_tools()

    def _build_tools(self) -> dict[str, callable]:
        """Build a simulated tool registry."""
        return {
            "search": lambda q: f'Search results for "{q}": Found 3 relevant articles about {q}.',
            "calculator": lambda expr: f"Calculator result: {eval(expr) if expr.replace('.','').replace('+','').replace('-','').replace('*','').replace('/','').isdigit() else 'Error'}",
            "weather": lambda city: f"Weather in {city}: 22°C, partly cloudy, humidity 65%.",
            "time": lambda tz: f"Current time in {tz}: 14:30 UTC.",
        }

    def _parse_react_output(self, text: str) -> tuple[str, str, str]:
        """Parse Thought, Action, Action Input from model output."""
        thought = ""
        action = ""
        action_input = ""

        for line in text.split("\n"):
            line = line.strip()
            if line.lower().startswith("thought:"):
                thought = line.split(":", 1)[1].strip()
            elif line.lower().startswith("action:"):
                action = line.split(":", 1)[1].strip()
            elif line.lower().startswith("action input:"):
                action_input = line.split(":", 1)[1].strip()

        return thought, action, action_input

    async def run(self, task: str) -> ReActResult:
        """Execute the ReAct loop for a given task.

        In a production implementation, this would call an LLM
        to generate each Thought/Action pair. Here we demonstrate
        the algorithm structure with simulated reasoning.

        Args:
            task: The task to solve.

        Returns:
            ReActResult with all steps and final answer.
        """
        result = ReActResult(task=task)
        history = ""

        # Simulated ReAct steps for demonstration
        demo_steps = self._generate_demo_steps(task)

        for step in demo_steps:
            if result.total_steps >= self.max_steps:
                break

            # Execute the action if it's a tool call
            if step.action.lower() != "finish" and step.action in self._tool_registry:
                tool_fn = self._tool_registry[step.action]
                try:
                    # Extract query from action input
                    query = step.action_input.strip("\"' ")
                    step.observation = tool_fn(query)
                except Exception as e:
                    step.observation = f"Error: {e}"

            result.steps.append(step)
            history += f"\nThought: {step.thought}\nAction: {step.action}\nObservation: {step.observation}\n"
            result.total_steps += 1

            if step.action.lower() == "finish":
                result.final_answer = step.action_input
                result.success = True
                break

        return result

    def _generate_demo_steps(self, task: str) -> list[ReActStep]:
        """Generate demo ReAct steps showing the algorithm in action."""
        task_lower = task.lower()

        if "weather" in task_lower:
            return [
                ReActStep(
                    thought="I need to find the weather. Let me search for weather information.",
                    action="weather",
                    action_input="Tokyo",
                ),
                ReActStep(
                    thought="I have the weather data. Let me provide the answer.",
                    action="Finish",
                    action_input="The weather in Tokyo is 22°C, partly cloudy, with 65% humidity.",
                ),
            ]
        elif "search" in task_lower or "find" in task_lower or "what" in task_lower:
            return [
                ReActStep(
                    thought="I need to search for information about this topic.",
                    action="search",
                    action_input=task[:50],
                ),
                ReActStep(
                    thought="I have search results. Let me synthesize an answer.",
                    action="Finish",
                    action_input=f"Based on my search, here is what I found about {task[:40]}...",
                ),
            ]
        else:
            return [
                ReActStep(
                    thought=f"I need to analyze the task: {task[:60]}",
                    action="search",
                    action_input=task[:50],
                ),
                ReActStep(
                    thought="I have gathered information. Providing the answer.",
                    action="Finish",
                    action_input=f"Here is my analysis of: {task[:60]}...",
                ),
            ]


# ── Demo ──────────────────────────────────────────────────────

async def demo():
    """Demonstrate the ReAct agent on sample tasks."""
    print("=" * 60)
    print("🧪 ReAct Agent — Paper Reproduction Demo")
    print("=" * 60)

    agent = ReActAgent(tools=["search", "calculator", "weather", "time"])

    tasks = [
        "What's the weather in Tokyo?",
        "Search for information about AI Agent memory systems",
        "Calculate 15 * 23 + 47",
    ]

    for task in tasks:
        print(f"\n📝 Task: {task}")
        result = await agent.run(task)

        for i, step in enumerate(result.steps):
            print(f"\n  Step {i + 1}:")
            print(f"    💭 Thought: {step.thought}")
            print(f"    🔧 Action: {step.action}")
            if step.observation:
                print(f"    👁️  Observation: {step.observation}")

        print(f"\n  ✅ Final Answer: {result.final_answer[:100]}")
        print(f"     Steps: {result.total_steps} | Success: {result.success}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(demo())
