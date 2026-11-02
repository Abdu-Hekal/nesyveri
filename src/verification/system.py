from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import nnf
import torch
import torch.nn as nn
from deepfa.automaton import DeepFA

from src.model_wrapper import TimeDistributedGeneralSymbolicWrapper, TimeDistributedLogitsWrapper
from src.utils import get_constraint_from_group

from .config import SystemSpec, load_obj, resolve_guard


@dataclass
class DataBundle:
    sequences: torch.Tensor  # (N, T, C, H, W)
    mask: torch.Tensor       # (N, T)
    labels: torch.Tensor     # (N,)
    original_indices: list[int]
    # Auxiliary inputs: model kwarg name -> (N, T) or (N, T, ...) tensor
    aux_inputs: dict[str, torch.Tensor] | None = None
    # Per-sequence target accepting-state index.  When set, verification
    # overrides log_system._accepting_mask per sequence with
    # one_hot(accepting_states_per_sequence[i]) and rebuilds the engine
    # for batch_size=1.  None ⇒ use the global accepting set from
    # system.yaml.
    accepting_states_per_sequence: torch.Tensor | None = None


@dataclass
class SystemComponents:
    spec: SystemSpec
    symbol_map: dict[str, tuple[str, int]]
    symbol_config: dict[str, tuple[int, int]]
    categorical_groups: list[list[str]]
    automaton: DeepFA
    data: DataBundle
    model_factory: "ModelFactory"


class ModelFactory:
    def __init__(self, spec: SystemSpec):
        self.spec = spec
        self._state_dict: dict[str, Any] | None = None

    def _load_state_dict(self) -> dict[str, Any] | None:
        if self._state_dict is not None:
            return self._state_dict
        if not self.spec.model.weights:
            return None
        path = Path(self.spec.model.weights)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._state_dict = torch.load(path, map_location=device)
        return self._state_dict

    def build_base(self) -> nn.Module:
        ctor = load_obj(self.spec.model.arch)
        if not callable(ctor):
            raise TypeError(f"Model arch '{self.spec.model.arch}' is not callable")
        model = ctor(**self.spec.model.args)
        state_dict = self._load_state_dict()
        if state_dict is not None:
            model.load_state_dict(state_dict)
        return model

    def build_symbolic(self) -> TimeDistributedGeneralSymbolicWrapper:
        base = self.build_base()
        return TimeDistributedGeneralSymbolicWrapper(
            model=base,
            symbol_config=self._symbol_config,
        )

    def build_logits(self) -> TimeDistributedLogitsWrapper:
        base = self.build_base()
        return TimeDistributedLogitsWrapper(model=base)

    @property
    def _symbol_config(self) -> dict[str, tuple[int, int]]:
        # Filled by build_system
        raise RuntimeError("Symbol config not initialized")


class _ModelFactoryWithSymbols(ModelFactory):
    def __init__(self, spec: SystemSpec, symbol_config: dict[str, tuple[int, int]]):
        super().__init__(spec)
        self.__symbol_config = symbol_config

    @property
    def _symbol_config(self) -> dict[str, tuple[int, int]]:
        return self.__symbol_config


# -----------------------------------------------------------------------------
# Builders
# -----------------------------------------------------------------------------


def _build_symbol_spec(spec: SystemSpec) -> tuple[dict[str, tuple[str, int]], dict[str, tuple[int, int]], list[list[str]]]:
    groups = spec.symbols.groups
    order = spec.symbols.order
    symbol_map: dict[str, tuple[str, int]] = {}
    symbol_config: dict[str, tuple[int, int]] = {}
    categorical_groups: list[list[str]] = []

    idx = 0
    for group_name in order:
        if group_name not in groups:
            raise ValueError(f"Group '{group_name}' not found in symbols.groups")
        symbols = list(groups[group_name])
        start = idx
        end = idx + len(symbols)
        symbol_config[group_name] = (start, end)
        for i, sym in enumerate(symbols):
            symbol_map[sym] = (group_name, i)
        categorical_groups.append(symbols)
        idx = end

    return symbol_map, symbol_config, categorical_groups


def _build_automaton(spec: SystemSpec, apply_logic_constraints: bool, categorical_groups: list[list[str]]) -> DeepFA:
    transitions: dict[int, dict[int, nnf.NNF]] = {}
    for t in spec.automaton.transitions:
        guard = resolve_guard(t.guard)
        transitions.setdefault(t.src, {})[t.dst] = guard

    if apply_logic_constraints:
        groups_to_constrain = spec.automaton.logic_constraints_groups
        if groups_to_constrain is None:
            groups_to_constrain = [g for g in spec.symbols.groups.keys()]

        constraints = []
        for group_name in groups_to_constrain:
            if group_name not in spec.symbols.groups:
                raise ValueError(f"logic_constraints_groups refers to unknown group '{group_name}'")
            group_syms = spec.symbols.groups[group_name]
            constraint = get_constraint_from_group({nnf.Var(s) for s in group_syms})
            constraints.append(constraint)

        if constraints:
            full_constraint = constraints[0]
            for c in constraints[1:]:
                full_constraint = full_constraint & c

            constrained: dict[int, dict[int, nnf.NNF]] = {}
            for src, dests in transitions.items():
                for dst, guard in dests.items():
                    constrained.setdefault(src, {})[dst] = guard & full_constraint
            transitions = constrained

    return DeepFA(transitions, spec.automaton.initial, set(spec.automaton.accepting))


def _load_data(spec: SystemSpec, args: Any) -> DataBundle:
    loader = load_obj(spec.data.loader)
    if not callable(loader):
        raise TypeError(f"Data loader '{spec.data.loader}' is not callable")
    data = loader(spec.data.args, args)
    if not isinstance(data, DataBundle):
        raise TypeError("Data loader must return a DataBundle")
    return data


def build_system(spec: SystemSpec, *, apply_logic_constraints: bool, args: Any) -> SystemComponents:
    symbol_map, symbol_config, categorical_groups = _build_symbol_spec(spec)
    automaton = _build_automaton(spec, apply_logic_constraints, categorical_groups)
    data = _load_data(spec, args)
    model_factory = _ModelFactoryWithSymbols(spec, symbol_config)

    return SystemComponents(
        spec=spec,
        symbol_map=symbol_map,
        symbol_config=symbol_config,
        categorical_groups=categorical_groups,
        automaton=automaton,
        data=data,
        model_factory=model_factory,
    )
