# agent-papers

<div align="center">

**Classic AI Agent paper reproductions with runnable code and technical analysis.**

[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

## 📖 Overview

`agent-papers` provides working implementations of seminal AI Agent papers, each accompanied by detailed technical notes, architecture analysis, and personal insights. This demonstrates deep understanding of agent technology evolution and the ability to rapidly reproduce research results.

## 📚 Paper Reproduction Catalog

### Tier 1: Agent Foundations ✅

| # | Paper | Year | Core Contribution | Implementation |
|---|-------|------|-------------------|----------------|
| 1 | **ReAct** (Yao et al.) | 2022 | Reasoning + Acting interleaved | `papers/react/` |
| 2 | **AutoGPT** | 2023 | Autonomous task decomposition | `papers/autogpt/` |
| 3 | **MemGPT** (Packer et al.) | 2023 | OS-inspired hierarchical memory | `papers/memgpt/` |
| 4 | **Generative Agents** (Park et al.) | 2023 | Reflection & memory streams | `papers/generative_agents/` |
| 5 | **Tree of Thoughts** (Yao et al.) | 2023 | Tree search over reasoning paths | `papers/tree_of_thoughts/` |
| 6 | **Reflexion** (Shinn et al.) | 2023 | Verbal self-reflection for improvement | `papers/reflexion/` |

### Tier 2: Advanced Topics (planned)

| Paper | Core Contribution |
|-------|-------------------|
| Toolformer | LLMs learn to use tools autonomously |
| AutoGen / CrewAI | Multi-agent role-based collaboration |
| SWE-Agent | Autonomous code repair agent |
| Constitutional AI | Safety constraints for agents |
| Voyager | LLM-powered lifelong learning in Minecraft |

## 🏗️ Each Paper Implementation Includes

```
papers/<paper-name>/
├── README.md          # Paper summary, key insights, and architecture
├── implementation.py  # Clean, annotated core implementation
├── demo.py            # Runnable demonstration
└── test_*.py          # Unit tests verifying correctness
```

## 📝 Technical Notes

Located in `notes/`:

- `agent-architecture.md` — Evolution of agent architectures (2022-2026)
- `memory-systems.md` — Comparative analysis of memory systems
- `tool-use-survey.md` — How agents learn and use tools
- `agent-safety.md` — Safety mechanisms in modern agents
- `edge-agent-challenges.md` — Challenges in edge deployment

## 🚀 Quick Start

```python
# Run ReAct agent demo
cd papers/react
python demo.py

# Run MemGPT memory demo
cd papers/memgpt
python demo.py

# Run Tree of Thoughts solver
cd papers/tree_of_thoughts
python demo.py
```

## 📄 License

MIT © chengfudiao
