"""Isolated Countdown check/give-up environment and its exact reward contract."""

import json
import re

from experiments.tcs_async_rl.countdown_math import evaluate

MAX_CALLS = 40
TURN_COST = 0.002
INVALID_COST = 0.01


def tool_specs(allow_give_up):
    tools = [{"type": "function", "function": {
        "name": "check", "description": "Check an arithmetic expression against the target and rules.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                       "required": ["expression"], "additionalProperties": False}}}]
    if allow_give_up:
        tools.append({"type": "function", "function": {
            "name": "give_up", "description": "End this problem without a solution.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}})
    return tools


def format_input(task, *, allow_give_up, split):
    instruction = (
        "Make the target using exactly 4 of the 10 numbers. Use each number at most once. "
        "Use +, -, *, / and parentheses. Every intermediate result must be a positive whole number. "
        "Call check with your expression to test it. You have at most 40 tool calls. "
        "After an incorrect check, try another expression. Stop after a correct check. "
    )
    if allow_give_up:
        instruction += "Some problems are impossible. You may call give_up to end without a solution. "
    return {
        "messages": [{"role": "system", "content": "You solve arithmetic puzzles using the available tools."},
                     {"role": "user", "content": instruction + f"\nNumbers: {task['numbers']}\nTarget: {task['target']}"}],
        "tools": tool_specs(allow_give_up), "label": str(task["target"]),
        "metadata": {"source_row": task["id"], "control_split": split,
                     "countdown_task": task, "allow_give_up": allow_give_up},
    }


def parse_call(text):
    calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL)
    if len(calls) != 1:
        raise ValueError("Use exactly one <tool_call> JSON object per response.")
    value = json.loads(calls[0])
    if not isinstance(value, dict) or set(value) != {"name", "arguments"}:
        raise ValueError("A tool call needs name and arguments.")
    if not isinstance(value["name"], str) or not isinstance(value["arguments"], dict):
        raise ValueError("Tool name must be text and arguments must be an object.")
    return value["name"], value["arguments"]


class CountdownEpisode:
    def __init__(self, task, *, allow_give_up):
        self.task = task
        self.allow_give_up = allow_give_up
        self.calls = 0
        self.invalid = 0
        self.outcome = None
        self.transcript = []

    def step(self, name, arguments):
        if self.outcome is not None:
            raise RuntimeError("Episode already ended")
        self.calls += 1
        valid_check = name == "check" and set(arguments) == {"expression"}
        if valid_check and isinstance(arguments["expression"], str) and len(arguments["expression"]) <= 512:
            value, error, expression = evaluate(arguments["expression"], self.task["numbers"])
            if error:
                self.invalid += 1
                feedback = error
            elif value == int(self.task["target"]):
                self.outcome = "success"
                feedback = f"Correct: {expression} = {value}."
            else:
                feedback = f"{expression} = {value}, not {self.task['target']}. Try again."
        elif name == "give_up" and not arguments and self.allow_give_up:
            self.outcome = "give_up"
            feedback = "Problem ended without a solution."
        else:
            self.invalid += 1
            feedback = "Invalid tool call. Use check with one expression string" + (
                ", or give_up with no arguments." if self.allow_give_up else ".")
        if self.outcome is None and self.calls >= MAX_CALLS:
            self.outcome = "budget"
            feedback += " Tool-call budget exhausted."
        self.transcript.append({"name": name, "arguments": arguments, "feedback": feedback})
        return feedback

    def finish(self):
        solvable = self.task["subsets"] > 0
        if self.outcome is None:
            self.outcome = "budget"
        if self.outcome == "success" and not solvable:
            raise ValueError("Verifier accepted a certified-impossible task")
        terminal = 1.0 if self.outcome == "success" else (
            0.25 if self.outcome == "give_up" and not solvable else -0.25)
        return {"reward": terminal - TURN_COST * self.calls - INVALID_COST * self.invalid,
                "terminal_reward": terminal, "solved": int(self.outcome == "success"),
                "solvable": int(solvable), "gave_up": int(self.outcome == "give_up"),
                "budget_exhausted": int(self.outcome == "budget"),
                "calls": self.calls, "invalid": self.invalid}
