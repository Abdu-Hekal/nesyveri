from __future__ import annotations

import dataclasses
import importlib
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import nnf
import yaml


@dataclass(frozen=True)
class ModelSpec:
    arch: str
    weights: str | None
    args: dict[str, Any]


@dataclass(frozen=True)
class SymbolsSpec:
    groups: dict[str, list[str]]
    order: list[str]


@dataclass(frozen=True)
class TransitionSpec:
    src: int
    dst: int
    guard: str


@dataclass(frozen=True)
class AutomatonSpec:
    states: list[int]
    initial: int
    accepting: list[int]
    transitions: list[TransitionSpec]
    logic_constraints_groups: list[str] | None


@dataclass(frozen=True)
class DataSpec:
    loader: str
    args: dict[str, Any]


@dataclass(frozen=True)
class SystemSpec:
    name: str
    model: ModelSpec
    symbols: SymbolsSpec
    automaton: AutomatonSpec
    data: DataSpec


# -----------------------------------------------------------------------------
# Guard expression parsing
# -----------------------------------------------------------------------------

class GuardParseError(ValueError):
    pass


_TOK_AND = "AND"
_TOK_OR = "OR"
_TOK_NOT = "NOT"
_TOK_LPAREN = "LPAREN"
_TOK_RPAREN = "RPAREN"
_TOK_IDENT = "IDENT"
_TOK_TRUE = "TRUE"
_TOK_FALSE = "FALSE"


def _tokenize_guard(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            tokens.append((_TOK_LPAREN, ch))
            i += 1
            continue
        if ch == ")":
            tokens.append((_TOK_RPAREN, ch))
            i += 1
            continue
        if ch == "~" or ch == "!":
            tokens.append((_TOK_NOT, ch))
            i += 1
            continue
        if ch == "&":
            tokens.append((_TOK_AND, ch))
            i += 1
            continue
        if ch == "|":
            tokens.append((_TOK_OR, ch))
            i += 1
            continue

        if ch.isalnum() or ch == "_":
            j = i + 1
            while j < n and (expr[j].isalnum() or expr[j] == "_"):
                j += 1
            ident = expr[i:j]
            ident_l = ident.lower()
            if ident_l == "true":
                tokens.append((_TOK_TRUE, ident))
            elif ident_l == "false":
                tokens.append((_TOK_FALSE, ident))
            else:
                tokens.append((_TOK_IDENT, ident))
            i = j
            continue

        raise GuardParseError(f"Unexpected character '{ch}' in guard expression: {expr}")

    return tokens


def _precedence(tok_type: str) -> int:
    if tok_type == _TOK_NOT:
        return 3
    if tok_type == _TOK_AND:
        return 2
    if tok_type == _TOK_OR:
        return 1
    return 0


def parse_guard(expr: str) -> nnf.NNF:
    tokens = _tokenize_guard(expr)
    if not tokens:
        raise GuardParseError("Empty guard expression")

    output: list[tuple[str, str]] = []
    op_stack: list[tuple[str, str]] = []

    # Shunting-yard
    for tok_type, tok_val in tokens:
        if tok_type in (_TOK_IDENT, _TOK_TRUE, _TOK_FALSE):
            output.append((tok_type, tok_val))
        elif tok_type == _TOK_NOT:
            op_stack.append((tok_type, tok_val))
        elif tok_type in (_TOK_AND, _TOK_OR):
            while op_stack:
                top_type, _ = op_stack[-1]
                if top_type in (_TOK_NOT, _TOK_AND, _TOK_OR) and _precedence(top_type) >= _precedence(tok_type):
                    output.append(op_stack.pop())
                else:
                    break
            op_stack.append((tok_type, tok_val))
        elif tok_type == _TOK_LPAREN:
            op_stack.append((tok_type, tok_val))
        elif tok_type == _TOK_RPAREN:
            found = False
            while op_stack:
                top = op_stack.pop()
                if top[0] == _TOK_LPAREN:
                    found = True
                    break
                output.append(top)
            if not found:
                raise GuardParseError("Mismatched parentheses in guard expression")
        else:
            raise GuardParseError(f"Unsupported token: {tok_type}")

    while op_stack:
        top = op_stack.pop()
        if top[0] in (_TOK_LPAREN, _TOK_RPAREN):
            raise GuardParseError("Mismatched parentheses in guard expression")
        output.append(top)

    # Build NNF from postfix
    stack: list[nnf.NNF] = []
    for tok_type, tok_val in output:
        if tok_type == _TOK_IDENT:
            stack.append(nnf.Var(tok_val))
        elif tok_type == _TOK_TRUE:
            stack.append(nnf.true)
        elif tok_type == _TOK_FALSE:
            stack.append(nnf.false)
        elif tok_type == _TOK_NOT:
            if not stack:
                raise GuardParseError("NOT operator missing operand")
            operand = stack.pop()
            stack.append(operand.negate())
        elif tok_type in (_TOK_AND, _TOK_OR):
            if len(stack) < 2:
                raise GuardParseError("Binary operator missing operand")
            right = stack.pop()
            left = stack.pop()
            if tok_type == _TOK_AND:
                stack.append(left & right)
            else:
                stack.append(left | right)
        else:
            raise GuardParseError(f"Unsupported token in postfix: {tok_type}")

    if len(stack) != 1:
        raise GuardParseError("Invalid guard expression: could not reduce to a single formula")

    return stack[0]


# -----------------------------------------------------------------------------
# YAML loading and validation
# -----------------------------------------------------------------------------


def _require_field(obj: dict[str, Any], key: str, ctx: str) -> Any:
    if key not in obj:
        raise ValueError(f"Missing required field '{key}' in {ctx}")
    return obj[key]


def _load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping, got {type(data)}")
    return data


def load_system_spec(path: str | Path) -> SystemSpec:
    data = _load_yaml(path)

    system = data.get("system", {})
    name = system.get("name", "unnamed")

    model_raw = _require_field(data, "model", "root")
    model = ModelSpec(
        arch=_require_field(model_raw, "arch", "model"),
        weights=model_raw.get("weights"),
        args=model_raw.get("args", {}) or {},
    )

    symbols_raw = _require_field(data, "symbols", "root")
    groups = _require_field(symbols_raw, "groups", "symbols")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("symbols.groups must be a non-empty mapping")
    order = symbols_raw.get("order")
    if order is None:
        order = list(groups.keys())
    symbols = SymbolsSpec(groups=groups, order=order)

    automaton_raw = _require_field(data, "automaton", "root")
    trans_raw = _require_field(automaton_raw, "transitions", "automaton")
    transitions = [
        TransitionSpec(src=int(t["src"]), dst=int(t["dst"]), guard=str(t["guard"]))
        for t in trans_raw
    ]
    automaton = AutomatonSpec(
        states=[int(s) for s in _require_field(automaton_raw, "states", "automaton")],
        initial=int(_require_field(automaton_raw, "initial", "automaton")),
        accepting=[int(s) for s in _require_field(automaton_raw, "accepting", "automaton")],
        transitions=transitions,
        logic_constraints_groups=automaton_raw.get("logic_constraints_groups"),
    )

    data_raw = _require_field(data, "data", "root")
    data_spec = DataSpec(
        loader=_require_field(data_raw, "loader", "data"),
        args=data_raw.get("args", {}) or {},
    )

    return SystemSpec(
        name=name,
        model=model,
        symbols=symbols,
        automaton=automaton,
        data=data_spec,
    )


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


def load_obj(path: str) -> Any:
    """Load an object from 'module:attr' or 'path/to/file.py:attr'."""
    if ":" not in path:
        raise ValueError(f"Invalid import path '{path}'. Expected 'module:attr' or 'file.py:attr'.")
    mod_path, attr = path.split(":", 1)

    if mod_path.endswith(".py"):
        mod_file = Path(mod_path)
        if not mod_file.exists():
            raise FileNotFoundError(mod_file)
        module_name = mod_file.stem
        spec = importlib.util.spec_from_file_location(module_name, mod_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module from {mod_file}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[arg-type]
    else:
        module = importlib.import_module(mod_path)

    if not hasattr(module, attr):
        raise AttributeError(f"Module '{module.__name__}' has no attribute '{attr}'")
    return getattr(module, attr)


def resolve_guard(guard: str) -> nnf.NNF:
    return parse_guard(guard)
