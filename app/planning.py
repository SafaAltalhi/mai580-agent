
"""Stage 9: Plan, Execute, and Replan."""

from pydantic import BaseModel, Field
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
)

from app.llm import model
from app.state import State
from langchain_core.messages import ToolMessage

# Structured output for the initial plan.
class Plan(BaseModel):
    steps: list[str] = Field(
        description=(
            "Ordered, concrete steps. "
            "Each step is one research subtask. "
            "Use no more than six steps."
        )
    )


# Structured output for the replanner.
class Decision(BaseModel):
    done: bool
    final_answer: str | None = None
    remaining_steps: list[str] = Field(default_factory=list)


# Two structured-output model configurations.
planner_llm = model.with_structured_output(Plan)
replanner_llm = model.with_structured_output(Decision)


def planner(state: State) -> dict:
    """Convert a complex research request into a plan."""

    result = planner_llm.invoke(
        [
            SystemMessage(
                content=(
                    "Break the research request into at most "
                    "six ordered, concrete steps. "
                    "Each step should be independently "
                    "executable using the research agent "
                    "and its available tools. "
                    "Do not execute the steps yet."
                )
            ),
            *state["messages"],
        ]
    )

    return {"plan": result.steps}

# Stage 9: Improved execution and replanning

MAX_PLAN_EXECUTIONS = 8



def make_executor(react_graph):
    """Create an executor that reuses earlier results and tracks tools."""

    def executor(state: State) -> dict:
        """Execute the next planned research step."""

        if not state.get("plan"):
            raise ValueError("No remaining step to execute.")

        step = state["plan"][0]
        previous_steps = state.get("past_steps", [])

        previous_context = "\n\n".join(
            f"Step: {previous_step}\nResult: {previous_result}"
            for previous_step, previous_result in previous_steps[-6:]
        ) or "No previous steps."

        task_prompt = (
            "Complete ONE step of a multi-step research task.\n"
            "Use previous results as context, but verify facts "
            "using available research tools when needed.\n"
            "Reuse exact paper titles or arXiv identifiers "
            "from earlier steps when available.\n"
            "Do not invent unsupported research findings.\n\n"
            f"Previous step results:\n{previous_context}\n\n"
            f"Current step:\n{step}"
        )

        result = react_graph.invoke(
            {
                "messages": [
                    HumanMessage(content=task_prompt)
                ]
            },
            config={"recursion_limit": 12},
        )

        answer = str(result["messages"][-1].content)

        # Record tools that were actually executed.
        tool_names = [
            message.name or "unknown_tool"
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        ]

        return {
            "past_steps": [(step, answer)],
            "executed_tools": tool_names,
        }

    # Return the executor function, not None.
    return executor

def replanner(state: State) -> dict:
    """Revise the plan without repeating a stalled step forever."""

    completed = state.get("past_steps", [])
    remaining = state.get("plan", [])

    original_request = next(
        (
            message.content
            for message in state["messages"]
            if isinstance(message, HumanMessage)
        ),
        "",
    )

    # Stop safely instead of allowing unlimited retries.
    if len(completed) >= MAX_PLAN_EXECUTIONS:
        results = "\n".join(
            f"- {step}: {answer}"
            for step, answer in completed
        )

        return {
            "plan": [],
            "messages": [
                AIMessage(
                    content=(
                        "The planning workflow stopped at its "
                        "execution limit. The request may be "
                        "incomplete. Available results:\n"
                        + results
                    )
                )
            ],
        }

    decision = replanner_llm.invoke(
        [
            SystemMessage(
                content=(
                    f"Original research request:\n"
                    f"{original_request}\n\n"
                    f"Remaining plan:\n{remaining}\n\n"
                    f"Executed steps and results:\n{completed}\n\n"
                    "Check whether every requested part has "
                    "been completed using available evidence. "
                    "If complete, set done=true and provide "
                    "a supported final answer. "
                    "Otherwise, return only actionable "
                    "remaining steps. Never repeat the exact "
                    "step that was just executed. "
                    "If a source is unavailable, do not repeat "
                    "the same failed search indefinitely. "
                    "State evidence limitations honestly. "
                    "Do not invent missing findings."
                )
            )
        ]
    )

    if decision.done and decision.final_answer:
        return {
            "plan": [],
            "messages": [
                AIMessage(content=decision.final_answer)
            ],
        }

    next_steps = decision.remaining_steps

    # Prevent immediate repetition of the attempted step.
    if completed:
        last_step = completed[-1][0].strip()

        next_steps = [
            step
            for step in next_steps
            if step.strip() != last_step
        ]

    # Finish with an explicit limitation if no steps remain.
    if not next_steps:
        results = "\n".join(
            f"- {step}: {answer}"
            for step, answer in completed
        )

        return {
            "plan": [],
            "messages": [
                AIMessage(
                    content=(
                        "I could not fully verify every part "
                        "of the research request. "
                        "Available results:\n" + results
                    )
                )
            ],
        }

    return {"plan": next_steps}

def should_continue(state: State) -> str:
    """Continue executing while planned steps remain."""
    return "executor" if state.get("plan") else "__end__"
