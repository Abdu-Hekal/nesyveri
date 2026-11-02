import itertools

import nnf
import torch
import torch.nn as nn
from deepfa.automaton import DeepFA


class TemporalNeSySystem(nn.Module):
    """
    An end-to-end differentiable module for temporal neuro-symbolic verification.

    This module encapsulates a neural network (for perception) and a finite
    automaton (for temporal reasoning) into a single computational graph. It
    unrolls the automaton over a time sequence, creating a deep, differentiable
    graph that can be used with verifiers like auto_LiRPA.

    Args:
        cnn_model (nn.Module): The neural network module. It is expected to take a
            batch of images and return a dictionary mapping group names to their
            probability tensors (e.g., {'magnitude': tensor, 'parity': tensor}).
        automaton (DeepFA): A Deep Finite Automaton object containing the states,
            transitions (as nnf formulas), initial state, and accepting states.
        symbol_map (dict[str, tuple[str, int]]): A map from symbol names to a
            tuple containing their group name and index within the group's tensor.
        aux_keys (list[str] | None): When provided, forward accepts positional aux
            args (for BoundedModule trace). Keys must match DataBundle.aux_inputs.
    """

    def __init__(
        self,
        cnn_model: nn.Module,
        automaton: DeepFA,
        symbol_map: dict[str, tuple[str, int]],
        categorical_groups: list[list[str]],
        aux_keys: list[str] | None = None,
    ):
        super().__init__()
        self.cnn = cnn_model
        self.aux_keys = aux_keys or []
        self.automaton = automaton
        self.num_states = len(automaton.states)
        self.symbol_map = symbol_map
        self.categorical_vars = {var for group in categorical_groups for var in group}

        # Group -> symbols, ordered by index in the group's probability tensor.
        self.group_to_vars: dict[str, list[str]] = {}
        for var_name, (group_name, _) in self.symbol_map.items():
            self.group_to_vars.setdefault(group_name, []).append(var_name)
        for group_name, vars_in_group in self.group_to_vars.items():
            vars_in_group.sort(key=lambda v: self.symbol_map[v][1])

        # Preserve a stable group order (for deterministic guard compilation).
        group_order: list[str] = []
        seen_groups: set[str] = set()
        for group_vars in categorical_groups:
            if not group_vars:
                continue
            first_var = group_vars[0]
            if first_var in self.symbol_map:
                group_name, _ = self.symbol_map[first_var]
                if group_name not in seen_groups:
                    seen_groups.add(group_name)
                    group_order.append(group_name)
        for group_name in self.group_to_vars:
            if group_name not in seen_groups:
                group_order.append(group_name)
        self.group_rank = {group: idx for idx, group in enumerate(group_order)}

        # Infer dtype from the CNN model's parameters
        model_dtype = next(self.cnn.parameters()).dtype

        # --- Pre-compute structures for traceable operations ---

        # No one-hot tensors; use gather for symbol selection to avoid broadcasting/expand

        # Create a one-hot vector for the initial state
        initial_state_vector = torch.zeros(1, self.num_states, dtype=model_dtype)
        initial_state_vector[0, self.automaton.initial_state] = 1.0
        self.register_buffer("initial_state_vector", initial_state_vector)

        # Create a mask for selecting accepting states' probabilities
        accepting_mask = torch.zeros(self.num_states, dtype=model_dtype)
        for state in self.automaton.accepting_states:
            accepting_mask[state] = 1.0
        self.register_buffer("accepting_states_mask", accepting_mask)

        # Create basis tensors for each transition to avoid ScatterND
        self.guard_formulas = []
        transition_bases = []
        for src_state, transitions in self.automaton.transitions.items():
            for dest_state, guard_formula in transitions.items():
                self.guard_formulas.append(guard_formula)
                basis = torch.zeros(self.num_states, self.num_states, dtype=model_dtype)
                basis[src_state, dest_state] = 1.0
                transition_bases.append(basis)

        if not transition_bases:
            # Handle case with no transitions
            self.register_buffer("transition_basis_tensors", torch.zeros(0, self.num_states, self.num_states))
        else:
            self.register_buffer("transition_basis_tensors", torch.stack(transition_bases))
        
        self.num_transitions = len(self.guard_formulas)
        self._compiled_formula_cache: dict[nnf.NNF, dict[str, object]] = {}
        self.compiled_guard_formulas = []
        for formula in self.guard_formulas:
            compiled = self._compile_formula(formula)
            self._compiled_formula_cache[formula] = compiled
            self.compiled_guard_formulas.append(compiled)

    def _collect_formula_vars(self, node: nnf.NNF) -> set[str]:
        vars_out: set[str] = set()
        if isinstance(node, nnf.Var):
            vars_out.add(node.name)
        elif isinstance(node, (nnf.And, nnf.Or)):
            for child in node.children:
                vars_out.update(self._collect_formula_vars(child))
        return vars_out

    def _evaluate_nnf_boolean(self, node: nnf.NNF, assignment: dict[str, bool]) -> bool:
        if isinstance(node, nnf.Var):
            value = assignment.get(node.name, False)
            return value if node.true else not value
        if isinstance(node, nnf.And):
            return all(self._evaluate_nnf_boolean(child, assignment) for child in node.children)
        if isinstance(node, nnf.Or):
            return any(self._evaluate_nnf_boolean(child, assignment) for child in node.children)
        if isinstance(node, nnf.true):
            return True
        if isinstance(node, nnf.false):
            return False
        raise TypeError(f"Unsupported nnf node type: {type(node)}")

    def _compile_formula(self, node: nnf.NNF) -> dict[str, object]:
        """
        Compile a guard into satisfying categorical assignments.

        Runtime semantics become exact weighted model counting under the factorized
        distribution assumption across symbol groups:
            P(phi) = sum_a 1[phi(a)] * prod_g P_g(a_g).
        """
        vars_in_formula = self._collect_formula_vars(node)
        if not vars_in_formula:
            return {"const": self._evaluate_nnf_boolean(node, {}), "terms": []}

        unknown_vars = sorted(v for v in vars_in_formula if v not in self.symbol_map)
        if unknown_vars:
            raise ValueError(
                "Guard formula references symbols missing from symbol_map: "
                + ", ".join(unknown_vars)
            )

        involved_groups = sorted(
            {self.symbol_map[v][0] for v in vars_in_formula},
            key=lambda g: self.group_rank.get(g, 10**9),
        )
        per_group_vars = [self.group_to_vars[g] for g in involved_groups]

        num_assignments = 1
        for group_vars in per_group_vars:
            num_assignments *= len(group_vars)

        satisfying_terms: list[tuple[tuple[str, int], ...]] = []
        for chosen_vars in itertools.product(*per_group_vars):
            assignment: dict[str, bool] = {}
            for group_vars, chosen_var in zip(per_group_vars, chosen_vars):
                for var_name in group_vars:
                    assignment[var_name] = (var_name == chosen_var)

            if self._evaluate_nnf_boolean(node, assignment):
                term = tuple(
                    (group_name, self.symbol_map[chosen_var][1])
                    for group_name, chosen_var in zip(involved_groups, chosen_vars)
                )
                satisfying_terms.append(term)

        if not satisfying_terms:
            return {"const": False, "terms": []}
        if len(satisfying_terms) == num_assignments:
            return {"const": True, "terms": []}
        return {"const": None, "terms": satisfying_terms}

    def _evaluate_compiled_formula(
        self, compiled: dict[str, object], symbol_tensors: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        any_prob_tensor = next(iter(symbol_tensors.values()))
        ones = torch.ones_like(any_prob_tensor[:, 0].unsqueeze(1))
        zeros = torch.zeros_like(any_prob_tensor[:, 0].unsqueeze(1))

        const_value = compiled["const"]
        if const_value is True:
            return ones
        if const_value is False:
            return zeros

        terms = compiled["terms"]
        if not terms:
            return zeros

        out = zeros
        for term in terms:
            term_prob = ones
            for group_name, idx in term:
                term_prob = term_prob * symbol_tensors[group_name][:, idx : idx + 1]
            out = out + term_prob
        return out

    def _nnf_to_torch(
        self, node: nnf.NNF, symbol_tensors: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Evaluate formula probability exactly (under factorized group distributions).
        """
        compiled = self._compiled_formula_cache.get(node)
        if compiled is None:
            compiled = self._compile_formula(node)
            self._compiled_formula_cache[node] = compiled
        return self._evaluate_compiled_formula(compiled, symbol_tensors)

    def _compute_transition_matrix(
        self, symbol_tensors: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Computes the transition probability matrix for the current time step
        using traceable tensor operations.
        """
        # Calculate all guard probabilities in one go (each is (B, 1))
        guard_probs = [
            self._evaluate_compiled_formula(compiled, symbol_tensors)
            for compiled in self.compiled_guard_formulas
        ]

        if not guard_probs:
            batch_size = next(iter(symbol_tensors.values())).size(0)
            return torch.zeros(
                (batch_size, self.num_states, self.num_states),
                device=self.transition_basis_tensors.device,
            )

        # Shape: (batch_size, num_transitions, 1, 1)
        guard_probs_tensor = torch.cat(guard_probs, dim=1).unsqueeze(-1).unsqueeze(-1)

        # Weight the basis tensors with the guard probabilities
        # Shape: (batch_size, num_transitions, num_states, num_states)
        weighted_bases = guard_probs_tensor * self.transition_basis_tensors.unsqueeze(0)

        # Sum over the transitions dimension to get the final matrix
        # Shape: (batch_size, num_states, num_states)
        transition_matrix = torch.sum(weighted_bases, dim=1)

        return transition_matrix

    def forward(
        self,
        x_sequence: torch.Tensor,
        mask: torch.Tensor,
        *aux_values,
        **aux_inputs,
    ) -> torch.Tensor:
        """
        Performs the forward pass by unrolling the automaton over the input sequence.

        Args:
            x_sequence (torch.Tensor): A tensor of shape
                (batch_size, sequence_length, C, H, W) containing the padded input images.
            mask (torch.Tensor): A tensor of shape (batch_size, sequence_length)
                with 1s for valid time steps and 0s for padded steps.
            *aux_values: Aux inputs as positional (for BoundedModule trace).
            **aux_inputs: Aux inputs as kwargs (for direct calls).

        Returns:
            torch.Tensor: A tensor of shape (batch_size,) containing the final
                acceptance probability for each sequence in the batch.
        """
        if aux_values and self.aux_keys:
            aux_inputs = dict(zip(self.aux_keys, aux_values[: len(self.aux_keys)]))
        batch_size = x_sequence.size(0)
        sequence_length = x_sequence.size(1)

        # Directly pass (B, T, C, H, W) to the time-distributed CNN wrapper
        symbol_tensors_by_time = self.cnn(x_sequence, **aux_inputs)

        # Initialize state probabilities using the pre-computed one-hot vector
        # and expanding it to the batch size. This is a traceable operation.
        state_probs = self.initial_state_vector.expand(batch_size, -1)

        # Unroll the automaton over the full sequence length; masking handles padding
        for t in range(sequence_length):
            # Select symbol probabilities for the current time step `t`
            symbol_tensors_t = {group: tensor[:, t, :] for group, tensor in symbol_tensors_by_time.items()}

            # 2. Compute the transition matrix for this time step based on CNN output
            transition_matrix_t = self._compute_transition_matrix(symbol_tensors_t)

            # 3. Update state probabilities using matrix multiplication
            next_state_probs = torch.bmm(
                state_probs.unsqueeze(1), transition_matrix_t
            ).squeeze(1)

            # --- FIX: Replace unsupported clamp with a verifiable ReLU-based equivalent ---
            # Enforce min=0.0
            next_state_probs = torch.relu(next_state_probs)
            # Enforce max=1.0 using the identity: clamp(x, max=1) = 1 - ReLU(1-x)
            next_state_probs = 1.0 - torch.relu(1.0 - next_state_probs)
            # --- END FIX ---

            # 4. Use the mask to conditionally update the state without broadcasting expands.
            # Build a (B, num_states) mask vector via matmul with ones.
            ones_states = torch.ones(
                1, self.num_states,
                device=self.initial_state_vector.device,
                dtype=self.initial_state_vector.dtype,
            )

            m_vec = mask[:, t].unsqueeze(1) @ ones_states  # (B, num_states)
            state_probs = m_vec * next_state_probs + (1 - m_vec) * state_probs

        # 5. Compute final acceptance probability using the pre-computed mask
        acceptance_prob = torch.sum(state_probs * self.accepting_states_mask, dim=1, keepdim=True)

        return acceptance_prob

    @torch.no_grad()
    def forward_state_probs(
        self,
        x_sequence: torch.Tensor,
        mask: torch.Tensor,
        **aux_inputs,
    ) -> torch.Tensor:
        """Run the full forward and return per-state probabilities at T.

        Returns ``(batch_size, num_states)``. Used for per-sequence
        prediction filtering when each sequence has its own accepting state:
        the caller checks ``state_probs[i, target[i]] > 0.5`` instead of
        the global ``acceptance_prob > 0.5`` threshold."""
        batch_size = x_sequence.size(0)
        sequence_length = x_sequence.size(1)
        symbol_tensors_by_time = self.cnn(x_sequence, **aux_inputs)
        state_probs = self.initial_state_vector.expand(batch_size, -1)
        ones_states = torch.ones(
            1, self.num_states,
            device=self.initial_state_vector.device,
            dtype=self.initial_state_vector.dtype,
        )
        for t in range(sequence_length):
            symbol_tensors_t = {g: tensor[:, t, :] for g, tensor in symbol_tensors_by_time.items()}
            transition_matrix_t = self._compute_transition_matrix(symbol_tensors_t)
            next_state_probs = torch.bmm(state_probs.unsqueeze(1), transition_matrix_t).squeeze(1)
            next_state_probs = torch.relu(next_state_probs)
            next_state_probs = 1.0 - torch.relu(1.0 - next_state_probs)
            m_vec = mask[:, t].unsqueeze(1) @ ones_states
            state_probs = m_vec * next_state_probs + (1 - m_vec) * state_probs
        return state_probs
