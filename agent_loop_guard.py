"""
agent_loop_guard.py
A zero-dependency circuit breaker to detect and break LLM agent loops.
"""

from __future__ import annotations

import difflib
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal, Optional


@dataclass
class LoopDecision:
    action: Literal["continue", "nudge", "halt"]
    reason: str = ""
    nudge_message: Optional[str] = None


class AgentLoopError(RuntimeError):
    """Raised when an agent cannot recover from a detected loop."""


class AgentLoopGuard:
    def __init__(
        self,
        max_steps: int = 25,
        max_exact_repeats: int = 3,
        max_cycle_len: int = 4,
        similarity_threshold: float = 0.88,
        fuzzy_window: int = 4,
        max_nudges: int = 3,
    ) -> None:
        self.max_steps = max_steps
        self.max_exact_repeats = max_exact_repeats
        self.max_cycle_len = max_cycle_len
        self.similarity_threshold = similarity_threshold
        self.fuzzy_window = fuzzy_window
        self.max_nudges = max_nudges

        self._hashes: list[str] = []
        self._signatures: list[str] = []
        self._nudges_issued: int = 0

    def reset(self) -> None:
        self._hashes.clear()
        self._signatures.clear()
        self._nudges_issued = 0

    @staticmethod
    def _serialize(tool_name: str, tool_args: Any) -> tuple[str, str]:
        canonical = json.dumps(
            {"tool": tool_name, "args": tool_args},
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return canonical, digest

    def _issue_nudge(self, reason: str, advice: str) -> LoopDecision:
        self._nudges_issued += 1
        if self._nudges_issued > self.max_nudges:
            return LoopDecision(
                action="halt",
                reason=f"Exceeded max nudges ({self.max_nudges}). Last trigger: {reason}",
            )
        return LoopDecision(
            action="nudge",
            reason=reason,
            nudge_message=(
                f"[SYSTEM LOOP INTERVENTION]: {reason}. "
                f"Do NOT repeat this action. {advice}"
            ),
        )

    def check_action(self, tool_name: str, tool_args: Any = None) -> LoopDecision:
        canonical, digest = self._serialize(tool_name, tool_args)
        self._signatures.append(canonical)
        self._hashes.append(digest)

        # 1. Hard step budget
        if len(self._hashes) > self.max_steps:
            return LoopDecision(
                action="halt",
                reason=f"Max step budget exceeded ({self.max_steps} steps).",
            )

        # 2. Exact consecutive repeats (A -> A -> A)
        consecutive = 1
        for prev in reversed(self._hashes[:-1]):
            if prev == digest:
                consecutive += 1
            else:
                break

        if consecutive >= self.max_exact_repeats:
            return LoopDecision(
                action="halt",
                reason=f"Tool '{tool_name}' called identically {consecutive} times in a row.",
            )
        if consecutive == self.max_exact_repeats - 1:
            return self._issue_nudge(
                reason=f"You just called '{tool_name}' with identical arguments {consecutive} times",
                advice="Reflect on why the previous attempt did not solve the issue and try a different tool or strategy.",
            )

        # 3. Oscillating cycle detection (A -> B -> A -> B)
        n = len(self._hashes)
        for k in range(2, self.max_cycle_len + 1):
            if n >= 3 * k and (
                self._hashes[-k:] == self._hashes[-2 * k : -k] == self._hashes[-3 * k : -2 * k]
            ):
                return LoopDecision(
                    action="halt",
                    reason=f"Stuck in a {k}-step repeating cycle (3 full repetitions).",
                )
            if n >= 2 * k and self._hashes[-k:] == self._hashes[-2 * k : -k]:
                return self._issue_nudge(
                    reason=f"Detected a repeating {k}-step action cycle",
                    advice="Step back, summarize what you know so far, and take a genuinely new step or ask the user for clarification.",
                )

        # 4. Fuzzy near-duplicate detection
        recent = self._signatures[-(self.fuzzy_window + 1) : -1]
        similar_count = sum(
            1
            for prev in recent
            if difflib.SequenceMatcher(None, canonical, prev).ratio()
            >= self.similarity_threshold
        )
        if similar_count >= 2:
            return self._issue_nudge(
                reason=f"Your last several calls to '{tool_name}' are nearly identical",
                advice="Stop making minor variations of the same attempt. Change your approach or report the blocker.",
            )

        return LoopDecision(action="continue")


if __name__ == "__main__":
    guard = AgentLoopGuard(max_steps=15, max_exact_repeats=3)
    simulated_calls = [
        ("search_docs", {"query": "fix auth error"}),
        ("read_file", {"path": "auth.py"}),
        ("search_docs", {"query": "fix auth error"}),
        ("read_file", {"path": "auth.py"}),
        ("edit_file", {"path": "auth.py", "line": 10}),
        ("edit_file", {"path": "auth.py", "line": 10}),
        ("edit_file", {"path": "auth.py", "line": 10}),
    ]
    for step, (tool, args) in enumerate(simulated_calls, start=1):
        decision = guard.check_action(tool, args)
        print(f"Step {step} [{tool}] -> {decision.action.upper()}")
        if decision.action == "nudge":
            print(f"   Feed to LLM: {decision.nudge_message}")
        elif decision.action == "halt":
            print(f"   Aborting: {decision.reason}")
            break
