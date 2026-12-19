# Agent Loop Guard

A zero-dependency Python circuit breaker that detects and breaks infinite loops in LLM agents.

## Features
- Exact repeat detection (`A -> A -> A`)
- Oscillation / ping-pong detection (`A -> B -> A -> B`)
- Fuzzy near-duplicate detection (catches minor argument tweaks)
- Two-tier intervention: nudges the model first to recover, and hard-halts if the loop persists.

## Quick Test

    python3 agent_loop_guard.py
