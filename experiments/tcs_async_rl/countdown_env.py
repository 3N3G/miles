"""Isolated Countdown check/give-up environment and its exact reward contract."""

import json
import html
import re
from pathlib import Path

from experiments.tcs_async_rl.countdown_math import evaluate

MAX_CALLS = 40
_REWARD_COMMON = {"success": 1.0, "impossible_give_up": 0.25, "false_give_up": -1.0,
                  "budget": -0.25, "call_cost": 0.002, "invalid_cost": 0.01}
_CAP_COST_BY_PROTOCOL = {"countdown_v3_cap_cost": 0.1, "countdown_v4_cap_cost": 0.5}


def reward_settings(protocol):
    if protocol not in _CAP_COST_BY_PROTOCOL:
        raise ValueError(f"Unknown Countdown reward protocol: {protocol}")
    return {"protocol": protocol, **_REWARD_COMMON, "cap_cost": _CAP_COST_BY_PROTOCOL[protocol]}


REWARD_SETTINGS = reward_settings("countdown_v4_cap_cost")
PROMPT_PROTOCOL = "countdown_positive_reasoning_v1"
DEMONSTRATION_PATH = Path(__file__).with_name("countdown_positive_demos_20261129.json")
DEMONSTRATIONS = json.loads(DEMONSTRATION_PATH.read_text())["demonstrations"]


def demonstration_messages(*, plan_before_call=True):
    messages = []
    for index, demo in enumerate(DEMONSTRATIONS):
        identity = f"call_example_{index}"
        messages.extend([
            {"role": "user", "content": (
                "Worked example. Choose exactly FOUR of these TEN numbers. "
                "Every intermediate value must be a positive integer."
                f"\nNumbers: {demo['task']['numbers']}\nTarget: {demo['task']['target']}")},
            {"role": "assistant", "content": demo["reasoning"] if plan_before_call else "", "tool_calls": [{"id": identity,
             "type": "function", "function": {"name": "check", "arguments": {"expression": demo["expression"]}}}]},
            {"role": "tool", "name": "check", "tool_call_id": identity, "content": demo["feedback"]},
        ])
    return messages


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


def format_input(task, *, allow_give_up, split, plan_before_call=True):
    instruction = (
        "New independent puzzle. Select exactly FOUR numbers from the list of TEN. Ignore the other SIX. "
        "Your expression must contain exactly four number literals. A solution may or may not exist. "
        "Use each number at most once. "
        "Use +, -, *, / and parentheses. Every intermediate result must be a positive whole number. "
        "Call check with your expression to test it. You have at most 40 tool calls. "
        "After an incorrect check, change your expression and call check again. Stop after a correct check. "
    )
    if plan_before_call:
        instruction += ("Plan briefly in at most 100 words, then end with exactly one tool call per turn. "
                        "Name your four chosen cards and calculate the candidate before calling check. "
                        "Use the checker's reported value to plan a different expression after a failed check. ")
    else:
        instruction += "Respond with exactly one tool call per turn. Do not narrate or repeat the checker's feedback. "
    if allow_give_up:
        instruction += "You may call give_up to end without a solution. "
    system = ("You solve arithmetic puzzles using the available tools. Checker feedback describes YOUR previous "
              "expression. " + ("Choose four cards, plan briefly, then call a tool." if plan_before_call else
                                "Correct it instead of explaining the error. Use tool calls only."))
    return {
        "messages": [{"role": "system", "content": system},
                     *demonstration_messages(plan_before_call=plan_before_call),
                     {"role": "user", "content": instruction + f"\nNumbers: {task['numbers']}\nTarget: {task['target']}"}],
        "tools": tool_specs(allow_give_up), "label": str(task["target"]),
        "metadata": {"source_row": task["id"], "control_split": split,
                     "countdown_task": task, "allow_give_up": allow_give_up,
                     "reward_protocol": REWARD_SETTINGS["protocol"],
                     "prompt_protocol": PROMPT_PROTOCOL if plan_before_call else "countdown_positive_tools_v1"},
    }


def parse_call(text, *, thinking=False):
    if thinking:
        if "</think>" not in text:
            raise ValueError("A reasoning turn must finish before its tool call")
        text = text.rsplit("</think>", 1)[1]
    calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL)
    if len(calls) != 1:
        raise ValueError("Use exactly one complete <tool_call> per response.")
    if calls[0].lstrip().startswith("<function="):
        return parse_xml_call(calls[0])
    value = json.loads(calls[0])
    if not isinstance(value, dict) or set(value) != {"name", "arguments"}:
        raise ValueError("A tool call needs name and arguments.")
    if not isinstance(value["name"], str) or not isinstance(value["arguments"], dict):
        raise ValueError("Tool name must be text and arguments must be an object.")
    return value["name"], value["arguments"]


def parse_xml_call(body):
    """Read the pinned Qwen3.5 template's function/parameter syntax, without executing XML."""
    function = re.fullmatch(r"\s*<function=([A-Za-z_]\w*)>\s*(.*?)\s*</function>\s*", body, re.DOTALL)
    if function is None:
        raise ValueError("Malformed Qwen function block")
    arguments, position = {}, 0
    content = function[2]
    for parameter in re.finditer(r"<parameter=([A-Za-z_]\w*)>\s*(.*?)\s*</parameter>", content, re.DOTALL):
        if content[position:parameter.start()].strip() or parameter[1] in arguments:
            raise ValueError("Unexpected text or duplicate function parameter")
        arguments[parameter[1]] = html.unescape(parameter[2].strip())
        position = parameter.end()
    if content[position:].strip():
        raise ValueError("Unparsed function parameters")
    return function[1], arguments


class CountdownEpisode:
    def __init__(self, task, *, allow_give_up, reward_protocol=None):
        self.task = task
        self.allow_give_up = allow_give_up
        self.reward_settings = reward_settings(reward_protocol or REWARD_SETTINGS["protocol"])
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

    def finish(self, *, capped=False):
        solvable = self.task["subsets"] > 0
        if self.outcome is None:
            self.outcome = "budget"
        if self.outcome == "success" and not solvable:
            raise ValueError("Verifier accepted a certified-impossible task")
        settings = self.reward_settings
        terminal = settings["success"] if self.outcome == "success" else (
            settings["impossible_give_up"] if self.outcome == "give_up" and not solvable
            else settings["false_give_up"] if self.outcome == "give_up" else settings["budget"])
        return {"reward": terminal - settings["call_cost"] * self.calls - settings["invalid_cost"] * self.invalid
                          - settings["cap_cost"] * capped,
                "terminal_reward": terminal, "solved": int(self.outcome == "success"),
                "solvable": int(solvable), "gave_up": int(self.outcome == "give_up"),
                "budget_exhausted": int(self.outcome == "budget"),
                "calls": self.calls, "invalid": self.invalid, "capped": int(capped)}
