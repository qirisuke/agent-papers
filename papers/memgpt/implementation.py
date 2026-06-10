"""MemGPT — OS-Inspired Hierarchical Memory for LLMs (Packer et al., 2023)

Core idea: Treat LLM context like virtual memory in an OS.
- Main context = "physical memory" (limited, fast)
- External storage = "virtual memory" (unlimited, slower)
- Paging = moving data between main and external memory

Reference: https://arxiv.org/abs/2310.08560
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MemoryBlock:
    """A block of memory that can be paged in/out of context."""
    id: str
    content: str
    importance: float = 0.5
    last_accessed: float = 0.0
    access_count: int = 0


@dataclass
class MemGPTState:
    """The agent's memory state."""
    system_prompt: str = ""
    working_context: list[dict[str, Any]] = field(default_factory=list)
    episodic_blocks: list[MemoryBlock] = field(default_factory=list)
    archival_blocks: list[MemoryBlock] = field(default_factory=list)
    recall_threshold: float = 0.3


class MemGPTAgent:
    """MemGPT-style agent with hierarchical memory management.

    Memory Hierarchy:
    1. Core Memory (always in context): system prompt, persona
    2. Working Context (main context): current conversation, recent events
    3. Episodic Memory (paged): conversation summaries, events
    4. Archival Memory (persistent): facts, knowledge, long-term storage

    The agent manages context window like an OS manages RAM:
    - When context is full, "page out" to episodic memory
    - When needed, "page in" from episodic/archival memory
    - Importance-based retention (important memories persist)

    Usage:
        agent = MemGPTAgent(context_limit=4000)
        agent.add_message({"role": "user", "content": "Tell me about Python"})
        response = agent.generate_response()
    """

    def __init__(self, context_limit: int = 4000) -> None:
        self.context_limit = context_limit
        self.state = MemGPTState(
            system_prompt="You are a helpful AI assistant with memory management.",
        )
        self._block_counter = 0

    def add_message(self, message: dict[str, Any]) -> None:
        """Add a message to working context. Auto-pages if over limit."""
        self.state.working_context.append(message)

        # Check if we need to page out
        if self._estimate_tokens(self.state.working_context) > self.context_limit:
            self._page_out()

    def generate_response(self) -> str:
        """Generate a response (simulated — would call LLM in production)."""
        # Retrieve relevant memories from episodic/archival
        relevant = self._retrieve_relevant()

        # Build context
        context = self._build_context(relevant)

        # Simulated response
        return (
            f"[MemGPT Response] Context size: {self._estimate_tokens(context)} tokens, "
            f"Episodic blocks: {len(self.state.episodic_blocks)}, "
            f"Archival blocks: {len(self.state.archival_blocks)}"
        )

    def store_memory(self, content: str, importance: float = 0.5) -> str:
        """Store a new memory in archival storage.

        Args:
            content: Memory content.
            importance: Importance score (0.0-1.0).

        Returns:
            Memory block ID.
        """
        self._block_counter += 1
        block = MemoryBlock(
            id=f"mem_{self._block_counter}",
            content=content,
            importance=importance,
        )
        self.state.archival_blocks.append(block)
        return block.id

    def recall(self, query: str, top_k: int = 5) -> list[MemoryBlock]:
        """Recall memories similar to the query (simulated vector search)."""
        query_lower = query.lower()

        # Score all blocks by simple word overlap
        scored: list[tuple[MemoryBlock, float]] = []
        for block in self.state.archival_blocks + self.state.episodic_blocks:
            content_lower = block.content.lower()
            overlap = sum(
                1 for w in query_lower.split()
                if w in content_lower
            )
            score = overlap / max(len(query_lower.split()), 1)
            if score > self.state.recall_threshold:
                scored.append((block, score))

        scored.sort(key=lambda x: (x[1] * x[0].importance), reverse=True)
        return [b for b, _ in scored[:top_k]]

    # ── Internal memory management ──────────────────────────

    def _page_out(self) -> None:
        """Page out older working context to episodic memory.

        Strategy: summarize the oldest messages, move to episodic,
        keep recent messages in working context.
        """
        if len(self.state.working_context) <= 2:
            return

        # Take oldest messages (skip system prompt)
        to_page = self.state.working_context[1:3] if len(self.state.working_context) > 3 else []
        self.state.working_context = [self.state.working_context[0]] + self.state.working_context[3:]

        # Summarize and store in episodic
        if to_page:
            summary = self._summarize_messages(to_page)
            self._block_counter += 1
            block = MemoryBlock(
                id=f"ep_{self._block_counter}",
                content=summary,
                importance=0.6,
            )
            self.state.episodic_blocks.append(block)

    def _page_in(self, block: MemoryBlock) -> None:
        """Page in a memory block to working context."""
        self.state.working_context.append({
            "role": "system",
            "content": f"[Memory Recall] {block.content}",
        })
        block.access_count += 1

    def _retrieve_relevant(self) -> list[MemoryBlock]:
        """Retrieve relevant memories for current context."""
        if not self.state.working_context:
            return []

        last_message = self.state.working_context[-1].get("content", "")
        return self.recall(last_message, top_k=3)

    def _build_context(self, relevant: list[MemoryBlock]) -> list[dict[str, Any]]:
        """Build the full context window including relevant memories."""
        context = [{"role": "system", "content": self.state.system_prompt}]

        # Add relevant recalled memories
        for block in relevant[:2]:
            context.append({
                "role": "system",
                "content": f"[Relevant Memory: {block.id}] {block.content}",
            })

        # Add working context
        context.extend(self.state.working_context)
        return context

    @staticmethod
    def _summarize_messages(messages: list[dict[str, Any]]) -> str:
        """Simple heuristic summarization."""
        roles = [m.get("role", "?") for m in messages]
        previews = [
            str(m.get("content", ""))[:80] for m in messages
        ]
        return f"Conversation: {' → '.join(roles)}. Topics: {'; '.join(previews)}"

    @staticmethod
    def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
        return sum(len(str(m.get("content", ""))) // 4 + 4 for m in messages)


# ── Demo ──────────────────────────────────────────────────────

def demo():
    print("=" * 60)
    print("🧠 MemGPT — Hierarchical Memory Demo")
    print("=" * 60)

    agent = MemGPTAgent(context_limit=500)

    # Simulate a conversation
    print("\n📝 Simulating conversation with memory management...\n")

    conversations = [
        ("user", "What is Python's GIL?"),
        ("assistant", "GIL (Global Interpreter Lock) limits CPython to one thread..."),
        ("user", "How does asyncio relate to the GIL?"),
        ("assistant", "asyncio uses cooperative multitasking within a single thread..."),
        ("user", "Can you summarize what we discussed?"),
    ]

    for role, content in conversations:
        agent.add_message({"role": role, "content": content})
        tokens = agent._estimate_tokens(agent.state.working_context)
        print(f"  [{role:>9}] {content[:60]}...  (context: {tokens} tokens)")

    # Store some archival memories
    agent.store_memory("Python GIL prevents true multi-threading in CPython", importance=0.9)
    agent.store_memory("asyncio uses event loop for async I/O operations", importance=0.7)
    agent.store_memory("Multi-processing bypasses GIL using separate processes", importance=0.8)

    print(f"\n📊 Memory Stats:")
    print(f"  Working context: {len(agent.state.working_context)} messages")
    print(f"  Episodic blocks: {len(agent.state.episodic_blocks)}")
    print(f"  Archival blocks: {len(agent.state.archival_blocks)}")

    # Recall
    results = agent.recall("GIL and threading")
    print(f"\n🔍 Recall 'GIL and threading':")
    for r in results:
        print(f"  [{r.id}] (importance={r.importance}) {r.content[:80]}...")

    response = agent.generate_response()
    print(f"\n🤖 Response: {response}")


if __name__ == "__main__":
    demo()
