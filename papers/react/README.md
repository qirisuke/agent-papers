# ReAct: Synergizing Reasoning and Acting in Language Models

**Paper:** Yao et al. (2022) — ICLR 2023
**Implementation:** `implementation.py`

## Core Idea

ReAct interleaves **Reasoning** (thinking about what to do) with **Acting** (executing tools and observing results). This creates a synergy where reasoning helps the model decide what actions to take, and action results inform subsequent reasoning.

## Key Innovation

Before ReAct, models either:
- Chain-of-Thought: reason without acting (can hallucinate)
- Act-only: act without reasoning (can't plan)

ReAct combines both: `Thought → Action → Observation → Thought → ...`

## Implementation Notes

The implementation follows the original paper's approach:
1. Generate a thought about the current state
2. Decide on an action (tool call or final answer)
3. Execute the action and observe the result
4. Feed observation back into the next reasoning step
5. Loop until task completion or max steps
