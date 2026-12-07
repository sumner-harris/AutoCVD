"""FastMCP prompt templates for AutoCVD."""

from __future__ import annotations


def register_prompts(mcp):
    @mcp.prompt(description="Create a careful experiment plan before touching hardware.")
    def plan_safe_experiment(goal: str, constraints: str = "") -> str:
        constraints_text = constraints.strip()
        extra = f"\nConstraints: {constraints_text}" if constraints_text else ""
        return (
            "Plan an AutoCVD experiment for the following goal. "
            "Identify the intended temperature, flow, microscope, and stage actions, "
            "call out safety assumptions, and note which actions should wait for operator approval.\n"
            f"Goal: {goal}{extra}"
        )

    @mcp.prompt(description="Summarize the current instrument state before taking further action.")
    def summarize_current_state() -> str:
        return (
            "Summarize the current AutoCVD instrument state from the available resources, "
            "then recommend the next safe action."
        )

    @mcp.prompt(description="Prepare a shutdown-to-safe-state instruction for the instrument.")
    def shutdown_to_safe_state(reason: str = "") -> str:
        reason_text = reason.strip()
        extra = f" Reason: {reason_text}." if reason_text else ""
        return (
            "Prepare a concise, operator-facing safe shutdown plan for the AutoCVD system."
            f"{extra} Include temperature, flow, and motion considerations."
        )
