import itertools

import nnf
import torch
import torch.nn as nn
import numpy as np
from torch.onnx import symbolic_helper as sym_help
from auto_LiRPA import register_custom_op, BoundedModule, BoundedTensor, PerturbationLpNorm
from auto_LiRPA.operators.base import Bound
from auto_LiRPA.operators.activation_base import BoundOptimizableActivation
from deepfa.automaton import DeepFA


# -- Custom auto_LiRPA operator for LogSumExp --------------------------

class BoundReduceLogSumExp(Bound):
    """CROWN-compatible bound for torch.logsumexp (onnx::ReduceLogSumExp)."""

    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.axes = attr.get('axes', [-1])
        self.keepdim = bool(attr.get('keepdims', 0))
        self.use_default_ibp = False
        self.requires_input_bounds = [0]

    def forward(self, *x):
        if len(x) > 1 and not self.is_input_perturbed(1):
            self.axes = tuple(item.item() for item in tuple(x[1]))
        self.axes = self.make_axis_non_negative(self.axes)
        assert len(self.axes) == 1, "Only single-axis reduction supported"
        self._axis = self.axes[0]
        return torch.logsumexp(x[0], dim=self._axis, keepdim=self.keepdim)

    def interval_propagate(self, *v):
        lb, ub = v[0]
        ax = self.axes[0] if hasattr(self, '_axis') else self.make_axis_non_negative(self.axes)[0]
        return (
            torch.logsumexp(lb, dim=ax, keepdim=self.keepdim),
            torch.logsumexp(ub, dim=ax, keepdim=self.keepdim),
        )

    def bound_backward(self, last_lA, last_uA, x, *args, **kwargs):
        ax = self._axis
        x_lb, x_ub = x.lower, x.upper
        shift = x_ub.max(dim=ax, keepdim=True).values
        x_lb_s, x_ub_s = x_lb - shift, x_ub - shift
        mid_s = (x_lb_s + x_ub_s) * 0.5

        # Lower bound (tangent at mid)
        alpha = torch.softmax(mid_s, dim=ax)
        lse_mid_s = torch.logsumexp(mid_s, dim=ax, keepdim=True)
        # Correctly unfolded bias for lower bound: LSE(x) >= alpha*x + beta_lower
        # Since softmax(mid_s).sum() == 1, shift - (alpha * shift).sum() is 0, but we include it for explicit correctness.
        beta_lower = lse_mid_s - (alpha * mid_s).sum(dim=ax, keepdim=True) + shift - (alpha * shift).sum(dim=ax, keepdim=True)

        # Upper bound (secant exp + tangent log)
        eps = 1e-8
        exp_lb, exp_ub, exp_mid = torch.exp(x_lb_s), torch.exp(x_ub_s), torch.exp(mid_s)
        width = x_ub_s - x_lb_s
        is_tiny = width.abs() < eps
        a = torch.where(is_tiny, exp_mid, (exp_ub - exp_lb) / (width + eps))
        b = torch.where(is_tiny, exp_mid * (1.0 - mid_s), exp_lb - a * x_lb_s)
        L_mid_s = (a * mid_s + b).sum(dim=ax, keepdim=True).clamp(min=eps)
        gamma = a / L_mid_s
        beta_upper_s = torch.log(L_mid_s) - (gamma * mid_s).sum(dim=ax, keepdim=True)
        gamma_shift_sum = (gamma * shift).sum(dim=ax, keepdim=True)
        beta_upper = beta_upper_s + shift - gamma_shift_sum

        def _bound_oneside(last_A, sign):
            if last_A is None: return None, 0
            bl = (beta_lower if self.keepdim else beta_lower.squeeze(ax)).unsqueeze(0)
            bu = (beta_upper if self.keepdim else beta_upper.squeeze(ax)).unsqueeze(0)
            pos_A, neg_A = last_A.clamp(min=0), last_A.clamp(max=0)
            bias = (pos_A * bl + neg_A * bu) if sign == -1 else (pos_A * bu + neg_A * bl)
            if bias.ndim > 2: bias = bias.sum(dim=tuple(range(2, bias.ndim)))
            A = last_A if self.keepdim else last_A.unsqueeze(ax + 1)
            pos_A, neg_A = A.clamp(min=0), A.clamp(max=0)
            al, ga = alpha.unsqueeze(0), gamma.unsqueeze(0)
            new_A = (pos_A * al + neg_A * ga) if sign == -1 else (pos_A * ga + neg_A * al)
            return new_A, bias

        lA, lbias = _bound_oneside(last_lA, sign=-1)
        uA, ubias = _bound_oneside(last_uA, sign=+1)
        return [(lA, uA)] + [(None, None)] * (len(self.inputs) - 1), lbias, ubias


def register_logsumexp_op():
    register_custom_op("onnx::ReduceLogSumExp", BoundReduceLogSumExp)


# -- Custom DC operator for contrastive gap: LSE(non_sat) - LSE(sat) --

class DCGapOp(torch.autograd.Function):
    """
    Contrastive gap: g(z, mask) = LSE(z_non_sat) - LSE(z_sat)
    where sat indices have mask == 1.
    """

    @staticmethod
    def forward(ctx, z, mask):
        sat_z = z + (1.0 - mask) * (-1e30)
        non_sat_z = z + mask * (-1e30)
        lse_sat = torch.logsumexp(sat_z, dim=-1)
        lse_non_sat = torch.logsumexp(non_sat_z, dim=-1)
        ctx.save_for_backward(z, mask)
        return lse_non_sat - lse_sat

    @staticmethod
    def backward(ctx, grad_output):
        z, mask = ctx.saved_tensors
        sat_z = z + (1.0 - mask) * (-1e30)
        non_sat_z = z + mask * (-1e30)
        p_sat = torch.softmax(sat_z, dim=-1)
        p_non_sat = torch.softmax(non_sat_z, dim=-1)
        grad_z = (p_non_sat - p_sat) * grad_output.unsqueeze(-1)
        return grad_z, None

    @staticmethod
    def symbolic(g, z, mask):
        out = g.op("custom::DCGap", z, mask)
        # Shape inference: DCGap reduces over last dim (logsumexp), so output = z.shape[:-1]
        try:
            z_sizes = sym_help._get_tensor_sizes(z)
            if z_sizes is not None and len(z_sizes) > 1 and hasattr(z.type(), "with_sizes"):
                out.setType(z.type().with_sizes(z_sizes[:-1]))
            else:
                out.setType(z.type())
        except (IndexError, AttributeError):
            out.setType(z.type())
        return out


dc_gap = DCGapOp.apply


class BoundDCGap(Bound):
    """
    CROWN-compatible bound for the contrastive gap:
        g(z, mask) = LSE(z_non_sat) - LSE(z_sat)
    """

    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.use_default_ibp = False
        self.requires_input_bounds = [0]  # only z needs bounds; mask is constant

    def forward(self, z, mask):
        self._mask = mask
        sat_z = z + (1.0 - mask) * (-1e30)
        non_sat_z = z + mask * (-1e30)
        return torch.logsumexp(non_sat_z, dim=-1) - torch.logsumexp(sat_z, dim=-1)

    def interval_propagate(self, *v):
        z_lb, z_ub = v[0]
        mask = self._mask
        non_sat_mask = 1.0 - mask
        sat_lb = z_lb + non_sat_mask * (-1e30)
        sat_ub = z_ub + non_sat_mask * (-1e30)
        nsat_lb = z_lb + mask * (-1e30)
        nsat_ub = z_ub + mask * (-1e30)
        lse_sat_lb = torch.logsumexp(sat_lb, dim=-1)
        lse_sat_ub = torch.logsumexp(sat_ub, dim=-1)
        lse_nsat_lb = torch.logsumexp(nsat_lb, dim=-1)
        lse_nsat_ub = torch.logsumexp(nsat_ub, dim=-1)
        return (lse_nsat_lb - lse_sat_ub, lse_nsat_ub - lse_sat_lb)

    def _lse_tangent_and_secant(self, z_lb_s, z_ub_s, mid_s, shift, mask_weight):
        eps = 1e-8
        K_ax = -1

        # Tangent (lower): LSE(z) >= alpha·z + beta_lower
        masked_mid_s = mid_s + (1.0 - mask_weight) * (-1e30)
        alpha = torch.softmax(masked_mid_s, dim=K_ax) * mask_weight
        lse_mid_s = torch.logsumexp(masked_mid_s, dim=K_ax, keepdim=True)
        beta_lower = (
            lse_mid_s
            - (alpha * mid_s).sum(dim=K_ax, keepdim=True)
            + shift
            - (alpha * shift).sum(dim=K_ax, keepdim=True)
        )

        # Secant (upper): LSE(z) <= gamma·z + beta_upper
        exp_lb_s = torch.exp(z_lb_s)
        exp_ub_s = torch.exp(z_ub_s)
        exp_mid_s = torch.exp(mid_s)
        width_s = z_ub_s - z_lb_s
        is_tiny = width_s.abs() < eps

        a = torch.where(is_tiny, exp_mid_s, (exp_ub_s - exp_lb_s) / (width_s + eps))
        b = torch.where(is_tiny, exp_mid_s * (1.0 - mid_s), exp_lb_s - a * z_lb_s)
        a = a * mask_weight
        b = b * mask_weight

        L_mid_s = (a * mid_s + b).sum(dim=K_ax, keepdim=True).clamp(min=eps)
        gamma = a / L_mid_s
        beta_upper_s = torch.log(L_mid_s) - (gamma * mid_s).sum(dim=K_ax, keepdim=True)
        beta_upper = (
            beta_upper_s
            + shift
            - (gamma * shift).sum(dim=K_ax, keepdim=True)
        )

        return alpha, beta_lower, gamma, beta_upper

    def bound_backward(self, last_lA, last_uA, z, mask, **kwargs):
        z_lb, z_ub = z.lower, z.upper
        mask_val = mask.forward_value if hasattr(mask, 'forward_value') else self._mask
        non_sat_mask = 1.0 - mask_val

        shift = z_ub.max(dim=-1, keepdim=True).values
        z_lb_s = z_lb - shift
        z_ub_s = z_ub - shift
        mid_s = (z_lb_s + z_ub_s) * 0.5

        alpha_ns, beta_ns_lo, gamma_ns, beta_ns_up = \
            self._lse_tangent_and_secant(z_lb_s, z_ub_s, mid_s, shift, non_sat_mask)
        alpha_sat, beta_sat_lo, gamma_sat, beta_sat_up = \
            self._lse_tangent_and_secant(z_lb_s, z_ub_s, mid_s, shift, mask_val)

        # g = LSE_nsat - LSE_sat
        slope_lo = alpha_ns - gamma_sat
        bias_lo = beta_ns_lo - beta_sat_up
        slope_up = gamma_ns - alpha_sat
        bias_up = beta_ns_up - beta_sat_lo

        def _bound_oneside(last_A, sign):
            if last_A is None:
                return None, 0
            bl = bias_lo.squeeze(-1).unsqueeze(0)
            bu = bias_up.squeeze(-1).unsqueeze(0)
            pos_A = last_A.clamp(min=0)
            neg_A = last_A.clamp(max=0)
            bias = (pos_A * bl + neg_A * bu) if sign == -1 else (pos_A * bu + neg_A * bl)
            if bias.ndim > 2:
                bias = bias.sum(dim=tuple(range(2, bias.ndim)))

            A = last_A.unsqueeze(-1)
            pA = A.clamp(min=0)
            nA = A.clamp(max=0)
            sl = slope_lo.unsqueeze(0)
            su = slope_up.unsqueeze(0)
            new_A = (pA * sl + nA * su) if sign == -1 else (pA * su + nA * sl)
            return new_A, bias

        lA, lbias = _bound_oneside(last_lA, sign=-1)
        uA, ubias = _bound_oneside(last_uA, sign=+1)
        return [(lA, uA), (None, None)], lbias, ubias


def register_dc_gap_op():
    register_custom_op("custom::DCGap", BoundDCGap)


# -- Custom fused temporal-DP operator (Insight B) ---------------------

def _temporal_dp_accept_forward(
    trans_scores,
    mask,
    src_idx,
    dst_idx,
    initial_log_state,
    accepting_mask,
    log_zero=1000.0,
):
    """
    Fused forward DP:
      state_{t+1}(dst) = logsumexp_{src->dst}(state_t(src) + trans_t(src->dst))
      output = logsumexp(state_T[accepting])
    """
    B, T, _ = trans_scores.shape
    N = initial_log_state.shape[0]
    device, dtype = trans_scores.device, trans_scores.dtype
    neg_inf = -float(log_zero)

    log_state = initial_log_state.unsqueeze(0).expand(B, -1).clone()
    for t in range(T):
        trans_t = trans_scores[:, t, :]  # (B, M)
        terms = log_state[:, src_idx] + trans_t  # (B, M)
        new_state = torch.full((B, N), neg_inf, device=device, dtype=dtype)
        for dst in range(N):
            dst_terms = terms[:, dst_idx == dst]
            new_state[:, dst] = torch.logsumexp(dst_terms, dim=1)
        m_t = mask[:, t:t+1]
        log_state = m_t * new_state + (1.0 - m_t) * log_state

    acc_idx = accepting_mask.bool()
    acc_states = log_state[:, acc_idx]
    return torch.logsumexp(acc_states, dim=1, keepdim=True)


def _temporal_dp_value_and_grad(
    trans_scores,
    mask,
    src_idx,
    dst_idx,
    initial_log_state,
    accepting_mask,
    log_zero=1000.0,
):
    """
    Compute fused DP value and d(value)/d(trans_scores) via forward-backward.
    """
    B, T, M = trans_scores.shape
    N = initial_log_state.shape[0]
    device, dtype = trans_scores.device, trans_scores.dtype
    neg_inf = -float(log_zero)

    # Forward alpha
    alpha = torch.full((T + 1, B, N), neg_inf, device=device, dtype=dtype)
    alpha[0] = initial_log_state.unsqueeze(0).expand(B, -1)
    for t in range(T):
        trans_t = trans_scores[:, t, :]
        terms = alpha[t][:, src_idx] + trans_t  # (B, M)
        new_state = torch.full((B, N), neg_inf, device=device, dtype=dtype)
        for dst in range(N):
            vals = terms[:, dst_idx == dst]
            new_state[:, dst] = torch.logsumexp(vals, dim=1)
        m_t = mask[:, t:t+1]
        alpha[t + 1] = m_t * new_state + (1.0 - m_t) * alpha[t]

    acc_idx = accepting_mask.bool()
    y = torch.logsumexp(alpha[T][:, acc_idx], dim=1, keepdim=True)

    # Backward beta
    beta = torch.full((T + 1, B, N), neg_inf, device=device, dtype=dtype)
    beta[T, :, acc_idx] = 0.0
    for t in range(T - 1, -1, -1):
        terms = trans_scores[:, t, :] + beta[t + 1][:, dst_idx]  # (B, M)
        new_beta = torch.full((B, N), neg_inf, device=device, dtype=dtype)
        for src in range(N):
            vals = terms[:, src_idx == src]
            new_beta[:, src] = torch.logsumexp(vals, dim=1)
        m_t = mask[:, t:t+1]
        beta[t] = m_t * new_beta + (1.0 - m_t) * beta[t + 1]

    # Edge marginals -> gradient wrt each transition score
    grad = torch.zeros((B, T, M), device=device, dtype=dtype)
    y_flat = y.squeeze(-1)
    for t in range(T):
        edge_log_post = alpha[t][:, src_idx] + trans_scores[:, t, :] + beta[t + 1][:, dst_idx] - y_flat.unsqueeze(-1)
        grad[:, t, :] = torch.exp(edge_log_post) * mask[:, t:t+1]

    return y, grad


class TemporalDPOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, trans_scores, mask, src_idx, dst_idx, initial_log_state, accepting_mask):
        out, grad = _temporal_dp_value_and_grad(
            trans_scores, mask, src_idx, dst_idx, initial_log_state, accepting_mask
        )
        ctx.save_for_backward(grad)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (edge_grad,) = ctx.saved_tensors  # (B, T, M)
        go = grad_output.reshape(grad_output.shape[0], 1, 1)
        grad_trans = edge_grad * go
        return grad_trans, None, None, None, None, None

    @staticmethod
    def symbolic(g, trans_scores, mask, src_idx, dst_idx, initial_log_state, accepting_mask):
        out = g.op(
            "custom::TemporalDP",
            trans_scores,
            mask,
            src_idx,
            dst_idx,
            initial_log_state,
            accepting_mask,
        )
        try:
            x_sizes = sym_help._get_tensor_sizes(trans_scores)
            if x_sizes is not None and len(x_sizes) >= 1 and hasattr(trans_scores.type(), "with_sizes"):
                out.setType(trans_scores.type().with_sizes([x_sizes[0], 1]))
            else:
                out.setType(trans_scores.type())
        except (IndexError, AttributeError):
            out.setType(trans_scores.type())
        return out


temporal_dp = TemporalDPOp.apply


class BoundTemporalDP(BoundOptimizableActivation):
    """
    Fused bound op for temporal DP accept log-probability.

    Lower affine bound (gradient-at-minimizer):
      The DP output f(trans) is convex and increasing in each trans_scores[b,t,m].
      Over the box [lb, ub], the minimum is at the all-lb corner: trans* = lb.
      The gradient g = ∇f(trans*) at this minimizer gives a supporting hyperplane:
        f(trans) >= g·trans + b,  with b = f(trans*) - g·trans*
      This linear bound is tight: min_{trans in box}(g·trans + b) = lb_accept.
      Default anchor: lower corner x_lb. With transition simplex, bounds are refined
      first; the anchor and trans_scores.lower/upper are updated together so CROWN
      and the tangent use the same refined box. Alpha-CROWN can refine when enabled.
    Upper affine bound:
      Safe constant at interval upper endpoint f(ub).
    """

    # Class-level config: set by engine before verification
    trans_simplex = False
    trans_simplex_iter = 1
    trans_simplex_bidir = False
    state_simplex = False
    state_is_exhaustive = None  # (num_states,) bool tensor; used when trans_simplex_bidir

    def __init__(self, attr=None, inputs=None, output_index=0, options=None):
        super().__init__(attr, inputs, output_index, options)
        self.use_default_ibp = False
        self.requires_input_bounds = [0]  # trans_scores only

    @staticmethod
    def _assign_trans_score_box(node, x_lb, x_ub):
        """
        Write refined interval bounds on the trans_scores Bound node.

        auto_LiRPA's forward_general short-circuits using node.linear.lower/upper
        when set; updating only node.lower/upper would leave a stale linear box.
        """
        node.lower = x_lb
        node.upper = x_ub
        lin = getattr(node, "linear", None)
        if (
            lin is not None
            and getattr(lin, "lower", None) is not None
            and getattr(lin, "upper", None) is not None
        ):
            lin.lower = x_lb
            lin.upper = x_ub

    def _init_opt_parameters_impl(self, size_spec, **kwargs):
        # Alpha parameterization: anchor points x_alpha in [lb, ub].
        # Shape follows auto_LiRPA convention:
        #   (2, spec, B, T, M)
        l, u = self.inputs[0].lower, self.inputs[0].upper
        alpha = torch.empty(2, size_spec, *l.shape, device=l.device)
        alpha.data[:] = ((l + u) / 2).unsqueeze(0).unsqueeze(0)
        return alpha

    def clip_alpha(self):
        if not self.alpha:
            return
        l, u = self.inputs[0].lower, self.inputs[0].upper
        if l is None or u is None:
            return
        l = l.unsqueeze(0).unsqueeze(0)
        u = u.unsqueeze(0).unsqueeze(0)
        for _, a in self.alpha.items():
            a.data = torch.maximum(torch.minimum(a.data, u), l)

    def forward(self, trans_scores, mask, src_idx, dst_idx, initial_log_state, accepting_mask):
        self._mask = mask
        self._src_idx = src_idx.long()
        self._dst_idx = dst_idx.long()
        self._initial_log_state = initial_log_state
        self._accepting_mask = accepting_mask
        return temporal_dp(
            trans_scores, mask, self._src_idx, self._dst_idx, self._initial_log_state, self._accepting_mask
        )

    def interval_propagate(self, *v):
        x_lb, x_ub = v[0]
        mask_val = v[1][0]
        src_idx_val = v[2][0].long()
        dst_idx_val = v[3][0].long()
        init_val = v[4][0]
        acc_val = v[5][0]
        M = x_lb.shape[-1]
        if self.trans_simplex:
            out_by_src = {}
            for m in range(M):
                s = int(src_idx_val[m].item())
                out_by_src.setdefault(s, []).append(m)
            sum_eq_one = (
                self.state_is_exhaustive
                if self.trans_simplex_bidir and self.state_is_exhaustive is not None
                else False
            )
            x_lb_t, x_ub_t = tighten_simplex_bounds(
                x_lb, x_ub, groups=out_by_src,
                max_iter=self.trans_simplex_iter,
                sum_equals_one=sum_eq_one,
            )
            if torch.isfinite(x_lb_t).all() and torch.isfinite(x_ub_t).all():
                x_lb, x_ub = x_lb_t, x_ub_t
                if self.inputs:
                    BoundTemporalDP._assign_trans_score_box(self.inputs[0], x_lb, x_ub)
        dest_to_srcs = {}
        for m in range(M):
            dst = int(dst_idx_val[m].item())
            src = int(src_idx_val[m].item())
            dest_to_srcs.setdefault(dst, []).append((src, m))
        transitions_list = [(int(src_idx_val[m].item()), int(dst_idx_val[m].item()), None, 1) for m in range(M)]
        accepting_states = [i for i in range(init_val.shape[0]) if acc_val[i] > 0.5]
        lb, ub = dp_interval_forward(
            x_lb, x_ub, mask_val, init_val,
            transitions_list, dest_to_srcs,
            num_states=init_val.shape[0],
            accepting_states=accepting_states,
            state_ub_normalize=self.state_simplex,
        )
        return lb, ub

    def _compute_tangent_stats(self, x_anchor, mask_val, src_idx_val, dst_idx_val, init_val, acc_val):
        """
        Compute tangent value/gradient at anchor(s).
        Supports:
          - x_anchor: (B, T, M)
          - x_anchor: (S, B, T, M) spec-dependent anchors
        """
        if x_anchor.ndim == 3:
            return _temporal_dp_value_and_grad(
                x_anchor, mask_val, src_idx_val, dst_idx_val, init_val, acc_val
            )
        if x_anchor.ndim != 4:
            raise ValueError(f"Unsupported anchor shape {tuple(x_anchor.shape)}")
        S, B, T, M = x_anchor.shape
        flat_anchor = x_anchor.reshape(S * B, T, M)
        flat_mask = mask_val.unsqueeze(0).expand(S, -1, -1).reshape(S * B, T)
        y_flat, g_flat = _temporal_dp_value_and_grad(
            flat_anchor, flat_mask, src_idx_val, dst_idx_val, init_val, acc_val
        )
        y = y_flat.reshape(S, B, 1)
        g = g_flat.reshape(S, B, T, M)
        return y, g

    def bound_backward(self, last_lA, last_uA, trans_scores, mask, src_idx, dst_idx, initial_log_state, accepting_mask, start_node=None, start_shape=None, **kwargs):
        x_lb, x_ub = trans_scores.lower, trans_scores.upper
        mask_val = mask.forward_value if hasattr(mask, "forward_value") else self._mask
        src_idx_val = src_idx.forward_value.long() if hasattr(src_idx, "forward_value") else self._src_idx
        dst_idx_val = dst_idx.forward_value.long() if hasattr(dst_idx, "forward_value") else self._dst_idx
        init_val = initial_log_state.forward_value if hasattr(initial_log_state, "forward_value") else self._initial_log_state
        acc_val = accepting_mask.forward_value if hasattr(accepting_mask, "forward_value") else self._accepting_mask
        self._start = start_node.name if start_node is not None and hasattr(start_node, "name") else None

        M = x_lb.shape[-1]
        if self.trans_simplex:
            out_by_src = {}
            M = x_lb.shape[-1]
            for m in range(M):
                s = int(src_idx_val[m].item())
                out_by_src.setdefault(s, []).append(m)
            sum_eq_one = (
                self.state_is_exhaustive
                if self.trans_simplex_bidir and self.state_is_exhaustive is not None
                else False
            )
            x_lb_tight, x_ub_tight = tighten_simplex_bounds(
                x_lb, x_ub,
                groups=out_by_src,
                max_iter=self.trans_simplex_iter,
                sum_equals_one=sum_eq_one,
            )
            # Fallback to original bounds if tightening produces nan (numerical edge case)
            if torch.isfinite(x_lb_tight).all() and torch.isfinite(x_ub_tight).all():
                x_lb, x_ub = x_lb_tight, x_ub_tight
                # Same refined box for LiRPA backward and for the tangent minimizer.
                BoundTemporalDP._assign_trans_score_box(trans_scores, x_lb, x_ub)
                if self.inputs and self.inputs[0] is not trans_scores:
                    BoundTemporalDP._assign_trans_score_box(self.inputs[0], x_lb, x_ub)

        # All-lb corner of the box LiRPA uses for trans_scores (simplex-refined when on).
        x_anchor = x_lb
        use_alpha = (
            self.opt_stage in ["opt", "reuse"]
            and self._start is not None
            and self._start in self.alpha
        )
        if use_alpha:
            self.clip_alpha()
            alpha_anchor = self.alpha[self._start][0]  # (spec, B, T, M)
            x_anchor = alpha_anchor[0] if alpha_anchor.shape[0] == 1 else alpha_anchor

        y_tan, g_tan = self._compute_tangent_stats(
            x_anchor, mask_val, src_idx_val, dst_idx_val, init_val, acc_val
        )
        dest_to_srcs = {}
        for m in range(M):
            dst = int(dst_idx_val[m].item())
            src = int(src_idx_val[m].item())
            dest_to_srcs.setdefault(dst, []).append((src, m))
        transitions_list = [(int(src_idx_val[m].item()), int(dst_idx_val[m].item()), None, 1) for m in range(M)]
        accepting_states = [i for i in range(init_val.shape[0]) if acc_val[i] > 0.5]
        _, y_ub = dp_interval_forward(
            x_lb, x_ub, mask_val, init_val,
            transitions_list, dest_to_srcs,
            num_states=init_val.shape[0],
            accepting_states=accepting_states,
            state_ub_normalize=self.state_simplex,
        )

        # Convex tangent lower bound: f(x) >= g*x + b
        if x_anchor.ndim == 3:
            b_lo = y_tan - torch.sum(g_tan * x_anchor, dim=(1, 2)).unsqueeze(-1)
        else:
            b_lo = y_tan - torch.sum(g_tan * x_anchor, dim=(2, 3)).unsqueeze(-1)
        # Safe upper bound: constant f(ub)
        b_up = y_ub
        s_lo = g_tan
        s_up = torch.zeros_like(s_lo)

        def _bound_oneside(last_A, sign):
            if last_A is None:
                return None, 0

            if b_lo.ndim == 2:
                bl = b_lo.squeeze(-1).unsqueeze(0)  # (1, B)
                bu = b_up.squeeze(-1).unsqueeze(0)  # (1, B)
            else:
                bl = b_lo.squeeze(-1)  # (S, B)
                bu = b_up.squeeze(-1).unsqueeze(0).expand(bl.shape[0], -1)  # (S, B)

            # TemporalDP output is scalar per sample, so collapse output dims.
            A_red = last_A
            if A_red.ndim > 2:
                A_red = A_red.reshape(A_red.shape[0], A_red.shape[1], -1).sum(dim=-1)  # (spec, B)
            pA = A_red.clamp(min=0)
            nA = A_red.clamp(max=0)
            bias = (pA * bl + nA * bu) if sign == -1 else (pA * bu + nA * bl)  # (spec, B)

            if s_lo.ndim == 3:
                sl = s_lo.unsqueeze(0)  # (1, B, T, M)
                su = s_up.unsqueeze(0)
            else:
                sl = s_lo  # (S, B, T, M)
                su = s_up
            pA_e = pA.unsqueeze(-1).unsqueeze(-1)  # (spec, B, 1, 1)
            nA_e = nA.unsqueeze(-1).unsqueeze(-1)
            new_A = (pA_e * sl + nA_e * su) if sign == -1 else (pA_e * su + nA_e * sl)
            return new_A, bias

        lA, lbias = _bound_oneside(last_lA, sign=-1)
        uA, ubias = _bound_oneside(last_uA, sign=+1)
        return [(lA, uA)] + [(None, None)] * (len(self.inputs) - 1), lbias, ubias


def register_temporal_dp_op():
    register_custom_op("custom::TemporalDP", BoundTemporalDP)


# -- Guard helpers -----------------------------------------------------

def _evaluate_guard_boolean(node: nnf.NNF, assignment: dict[str, bool]) -> bool:
    if isinstance(node, nnf.Var): return assignment.get(node.name, False) if node.true else not assignment.get(node.name, False)
    if isinstance(node, nnf.And): return all(_evaluate_guard_boolean(c, assignment) for c in node.children)
    if isinstance(node, nnf.Or): return any(_evaluate_guard_boolean(c, assignment) for c in node.children)
    return isinstance(node, nnf.true)


def resolve_guard_to_index_combos(guard, symbol_map, symbol_config):
    groups = {}
    for sym, (grp, idx) in symbol_map.items(): groups.setdefault(grp, {})[sym] = idx
    sorted_groups = sorted(symbol_config.keys(), key=lambda g: symbol_config[g][0])
    group_info = [(g, groups.get(g, {}), symbol_config[g][0], symbol_config[g][1]-symbol_config[g][0]) for g in sorted_groups]
    per_group_indices = [list(range(gi[3])) for gi in group_info]
    satisfying = []
    for class_combo in itertools.product(*per_group_indices):
        assignment = {}
        for (grp_name, sym_to_idx, _, _), chosen in zip(group_info, class_combo):
            for sym, idx in sym_to_idx.items(): assignment[sym] = (idx == chosen)
        if _evaluate_guard_boolean(guard, assignment):
            satisfying.append([gi[2] + chosen for gi, chosen in zip(group_info, class_combo)])
    return satisfying


# -- TransitionBoundsModule for CLG-DP ---------------------------------

class TransitionBoundsModule(nn.Module):
    """
    Computes log P(transition τ | image x) for ALL transitions simultaneously.

    CROWN wraps this module per-image (not per-sequence), so the bounded graph
    is just the CNN + a linear/logsumexp head, with no temporal recursion.
    """

    def __init__(self, base_cnn, group_slices, W_groups, trans_combo_masks):
        super().__init__()
        self.base_cnn = base_cnn
        self.group_slices = group_slices
        for i, W in enumerate(W_groups):
            self.register_buffer(f"W_group_{i}", W)
        self.register_buffer("trans_combo_masks", trans_combo_masks)

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) single images
        Returns:
            (B, num_trans) log-probability of each transition
        """
        logits = self.base_cnn(x)                                   # (B, num_classes)

        # Joint combo logits: sum of per-group matmuls
        combo_logits = None
        for i, (_, s, e) in enumerate(self.group_slices):
            W = getattr(self, f"W_group_{i}")
            term = torch.matmul(logits[:, s:e], W)                 # (B, K)
            combo_logits = term if combo_logits is None else combo_logits + term

        # Contrastive gap formulation (CLG-style):
        # log P(trans) = -logsumexp(0, LSE(non_sat) - LSE(sat))
        masks = self.trans_combo_masks.unsqueeze(0)                 # (1, num_trans, K)
        combo_exp = combo_logits.unsqueeze(1)                       # (B, 1, K)
        # Use joint DC gap operator to preserve correlation
        z_joint = combo_exp + masks * 0.0                           # (B, num_trans, K)
        gap = dc_gap(z_joint, masks)                                # (B, num_trans)
        neg_log_prob = torch.logsumexp(
            torch.stack([torch.zeros_like(gap), gap], dim=-1),
            dim=-1,
        )                                                          # (B, num_trans)

        return -neg_log_prob                                        # (B, num_trans)


def dp_interval_forward(
    lb_trans,
    ub_trans,
    mask,
    initial_log_state,
    transitions_list,
    dest_to_srcs,
    num_states,
    accepting_states,
    LOG_ZERO=1000.0,
    state_ub_normalize=False,
):
    """
    Exact DP over the automaton using interval-valued per-transition bounds.

    Args:
        lb_trans: (B, T, num_trans) lower bounds on log P(transition | image)
        ub_trans: (B, T, num_trans) upper bounds on log P(transition | image)
        mask: (B, T) sequence mask
        initial_log_state: (num_states,) initial log-state vector
        transitions_list: [(src, dst, trans_idx, nc), ...], where trans_idx = position in dim-2
        dest_to_srcs: {dst: [(src, trans_idx), ...]}
        num_states: int
        accepting_states: list of int
        LOG_ZERO: large constant for -infinity
        state_ub_normalize: if True, apply one state exclusivity UB cap per timestep

    Returns:
        lb_accept: (B, 1) lower bound on log P(accept)
        ub_accept: (B, 1) upper bound on log P(accept)
    """
    B, T, _ = lb_trans.shape
    device, dtype = lb_trans.device, lb_trans.dtype

    lb_state = initial_log_state.unsqueeze(0).expand(B, -1).clone()
    ub_state = initial_log_state.unsqueeze(0).expand(B, -1).clone()

    ones_states = torch.ones(1, num_states, device=device, dtype=dtype)

    for t in range(T):
        new_lb_parts = []
        new_ub_parts = []
        for dst in range(num_states):
            if dst not in dest_to_srcs:
                new_lb_parts.append(torch.full((B, 1), -LOG_ZERO, device=device, dtype=dtype))
                new_ub_parts.append(torch.full((B, 1), -LOG_ZERO, device=device, dtype=dtype))
            else:
                lb_terms = []
                ub_terms = []
                for src, trans_idx in dest_to_srcs[dst]:
                    lb_terms.append(lb_state[:, src:src+1] + lb_trans[:, t, trans_idx:trans_idx+1])
                    ub_terms.append(ub_state[:, src:src+1] + ub_trans[:, t, trans_idx:trans_idx+1])
                lb_cat = torch.cat(lb_terms, dim=1)
                ub_cat = torch.cat(ub_terms, dim=1)
                if lb_cat.shape[1] == 1:
                    new_lb_parts.append(lb_cat)
                    new_ub_parts.append(ub_cat)
                else:
                    new_lb_parts.append(torch.logsumexp(lb_cat, dim=1, keepdim=True))
                    new_ub_parts.append(torch.logsumexp(ub_cat, dim=1, keepdim=True))

        new_lb = torch.cat(new_lb_parts, dim=1)
        new_ub = torch.cat(new_ub_parts, dim=1)

        if state_ub_normalize:
            # State-level UB normalization (exclusivity): sum_s p(s) <= 1
            exp_lb = torch.exp(new_lb)
            sum_exp = torch.sum(exp_lb, dim=1, keepdim=True)
            other_sum = sum_exp - exp_lb
            avail = 1.0 - other_sum
            ub_cap = torch.where(
                avail > 0,
                torch.log(avail),
                torch.full_like(avail, -LOG_ZERO),
            )
            # As in tighten_simplex_bounds: apply the cap only when it is feasible
            # (ub_cap >= lb). If the other states' LBs already use up the budget
            # (in float32, a state LB within ~1e-8 of 0 rounds to probability 1.0),
            # keep the DP UB instead of dropping it to -LOG_ZERO, below the LB.
            new_ub = torch.where(ub_cap >= new_lb, torch.minimum(new_ub, ub_cap), new_ub)

        m_t = mask[:, t:t+1] @ ones_states
        lb_state = m_t * new_lb + (1.0 - m_t) * lb_state
        ub_state = m_t * new_ub + (1.0 - m_t) * ub_state

    if len(accepting_states) == 1:
        s = accepting_states[0]
        lb_accept = lb_state[:, s:s+1]
        ub_accept = ub_state[:, s:s+1]
    else:
        acc_lb = torch.cat([lb_state[:, s:s+1] for s in accepting_states], dim=1)
        acc_ub = torch.cat([ub_state[:, s:s+1] for s in accepting_states], dim=1)
        lb_accept = torch.logsumexp(acc_lb, dim=1, keepdim=True)
        ub_accept = torch.logsumexp(acc_ub, dim=1, keepdim=True)

    return lb_accept, ub_accept


def tighten_simplex_bounds(
    lb,
    ub,
    groups=None,
    log_zero=1000.0,
    max_iter=1,
    sum_equals_one=False,
):
    """
    Tighten bounds for a set of log-probabilities known to sum to <= 1 (or == 1).

    Applies the constraint: sum(exp(x_i)) <= 1  (or == 1)
    
    1. Upper Bound Tightening (Valid for sum <= 1):
       x_i <= log(1 - sum_{j!=i} exp(lb_j))
       
    2. Lower Bound Tightening (Valid ONLY for sum == 1):
       x_i >= log(1 - sum_{j!=i} exp(ub_j))
       
    Args:
        lb: (..., N) Lower bounds
        ub: (..., N) Upper bounds
        groups: Optional dict {group_id: [indices]} to apply constraints per-group.
                If None, treats the last dimension N as a single group.
        sum_equals_one: If True, enables LB tightening for all groups.
                       If a set/list, enables LB tightening only for those group IDs.
    """
    if groups is None:
        groups = {0: list(range(lb.shape[-1]))}

    curr_lb = lb.clone()
    curr_ub = ub.clone()

    for _ in range(max_iter):
        changed = False
        for g_id, idxs in groups.items():
            if not idxs:
                continue
            
            group_lb = curr_lb[..., idxs]
            group_ub = curr_ub[..., idxs]

            # --- 1. Tighten UB using LB (Always safe for sum <= 1) ---
            exp_lb = torch.exp(group_lb)
            sum_lb = torch.sum(exp_lb, dim=-1, keepdim=True)
            other_sum_lb = sum_lb - exp_lb
            
            avail_prob = 1.0 - other_sum_lb
            ub_cap = torch.where(
                avail_prob > 1e-9,
                torch.log(avail_prob.clamp(min=1e-12)),
                torch.full_like(avail_prob, -log_zero)
            )
            # Only apply the simplex cap when it is feasible (ub_cap >= lb).
            # When ub_cap < lb the constraint conflicts with CROWN's lb (other LBs exhaust
            # the budget); the correct action is to leave ub unchanged, not clamp to lb.
            new_ub = torch.where(ub_cap >= group_lb, torch.minimum(group_ub, ub_cap), group_ub)
            
            # --- 2. Tighten LB using UB (Only if sum == 1) ---
            # Check if this specific group is exhaustive
            is_exh = sum_equals_one
            if isinstance(sum_equals_one, (set, list, torch.Tensor)):
                if isinstance(sum_equals_one, torch.Tensor):
                    is_exh = bool(sum_equals_one[g_id].item()) if g_id < sum_equals_one.numel() else False
                else:
                    is_exh = g_id in sum_equals_one

            if is_exh:
                # Use new_ub (already tightened) so one iteration gives the tightest possible LB.
                exp_ub = torch.exp(new_ub)
                sum_ub = torch.sum(exp_ub, dim=-1, keepdim=True)
                other_sum_ub = sum_ub - exp_ub

                avail_prob_lb = 1.0 - other_sum_ub
                lb_floor = torch.where(
                    avail_prob_lb > 1e-9,
                    torch.log(avail_prob_lb.clamp(min=1e-12)),
                    torch.full_like(avail_prob_lb, -log_zero)
                )
                # Only apply LB tightening when lb_floor <= new_ub (use tightened ub for gate too)
                new_lb = torch.where(
                    lb_floor <= new_ub,
                    torch.maximum(group_lb, lb_floor),
                    group_lb,
                )
            else:
                new_lb = group_lb

            if not changed:
                if (new_ub - group_ub).abs().max() > 1e-6 or (new_lb - group_lb).abs().max() > 1e-6:
                    changed = True

            curr_ub[..., idxs] = new_ub
            curr_lb[..., idxs] = new_lb
        
        if not changed:
            break

    return curr_lb, curr_ub


# -- Main module -------------------------------------------------------

class LogSemiringTemporalSystem(nn.Module):
    """
    End-to-end temporal NeSy system in the log-semiring.
    Supports recursive forward, path unrolling, and transition-level CLG.
    Optional aux_inputs (from DataBundle.aux_inputs) flow through when provided.
    """
    _LOG_ZERO = 1000.0

    def __init__(self, cnn_model, automaton, symbol_map, symbol_config,
                 use_path_unroll=False,
                 max_path_unroll_length=50,
                 input_shape=(1, 28, 28), use_contrastive_gap=True,
                 use_temporal_op=False, aux_dummy_for_trace=None):
        super().__init__()
        self.cnn = cnn_model
        self.num_states = len(automaton.states)
        self.symbol_map = symbol_map
        self.symbol_config = symbol_config
        self.use_path_unroll = use_path_unroll
        self.use_contrastive_gap = use_contrastive_gap
        self.use_temporal_op = use_temporal_op
        self.max_path_unroll_length = max_path_unroll_length
        self._has_aux_inputs = aux_dummy_for_trace is not None
        self._initial_state = automaton.initial_state
        self._accepting_states = sorted(automaton.accepting_states)

        model_dtype = next(self.cnn.parameters()).dtype
        if aux_dummy_for_trace is not None:
            self._aux_keys = sorted(aux_dummy_for_trace.keys())
        else:
            self._aux_keys = []

        init_log = torch.full((self.num_states,), -self._LOG_ZERO, dtype=model_dtype)
        init_log[self._initial_state] = 0.0
        self.register_buffer("initial_log_state", init_log)
        self.register_buffer("_ones_states", torch.ones(1, self.num_states, dtype=model_dtype))

        # Vectorization Setup
        self.group_slices = sorted([(name, s, e) for name, (s, e) in symbol_config.items()], key=lambda x: x[1])
        group_info = [(n, s, e, e-s) for n, s, e in self.group_slices]
        all_combos = list(itertools.product(*[list(range(gi[3])) for gi in group_info]))
        self.num_all_combos = len(all_combos)
        for i, (_, _, _, n_cls) in enumerate(group_info):
            W = torch.zeros((n_cls, self.num_all_combos), dtype=model_dtype)
            for c_idx, combo in enumerate(all_combos): W[combo[i], c_idx] = 1.0
            self.register_buffer(f"W_group_{i}", W)

        self._transitions_list, self._dest_to_srcs = [], {}
        groups_dict = {}
        for sym, (grp, idx) in symbol_map.items(): groups_dict.setdefault(grp, {})[sym] = idx
        sorted_grp_names = [gi[0] for gi in group_info]

        for src, dests in automaton.transitions.items():
            for dst, guard in dests.items():
                satisfying = []
                for c_idx, combo in enumerate(all_combos):
                    assign = {}
                    for g_idx, chosen in enumerate(combo):
                        for sym, idx in groups_dict.get(sorted_grp_names[g_idx], {}).items(): assign[sym] = (idx == chosen)
                    if _evaluate_guard_boolean(guard, assign): satisfying.append(c_idx)
                if satisfying:
                    S = torch.zeros((self.num_all_combos, len(satisfying)), dtype=model_dtype)
                    for i, c_idx in enumerate(satisfying): S[c_idx, i] = 1.0
                    buf_name = f"S_trans_{src}_{dst}"
                    self.register_buffer(buf_name, S)
                    self._transitions_list.append((src, dst, buf_name, len(satisfying)))
                    self._dest_to_srcs.setdefault(dst, []).append((src, buf_name, len(satisfying)))

        self._dst_total_terms = {dst: sum(nc for _, _, nc in srcs) for dst, srcs in self._dest_to_srcs.items()}
        self._valid_transitions = {}
        for src, dst, buf, nc in self._transitions_list: self._valid_transitions.setdefault(src, []).append((dst, buf, nc))
        self._path_cache = {}
        
        # Identity mask for robust path unrolling
        is_identity = torch.tensor([src == dst for src, dst, _, _ in self._transitions_list], dtype=model_dtype)
        self.register_buffer("_is_identity", is_identity)

        # Consolidated transition→combo mask: (num_transitions, K)
        trans_masks = []
        for src, dst, buf_name, nc in self._transitions_list:
            S = getattr(self, buf_name)  # (K, num_satisfying)
            mask_vec = S.sum(dim=1).clamp(max=1.0)  # (K,) binary
            trans_masks.append(mask_vec)
        self.register_buffer("trans_combo_masks", torch.stack(trans_masks))  # (num_trans, K)

        # Lookup: (src, dst) → transition index
        self._trans_to_idx = {(s, d): i for i, (s, d, _, _) in enumerate(self._transitions_list)}
        src_idx = torch.tensor([s for s, _, _, _ in self._transitions_list], dtype=torch.long)
        dst_idx = torch.tensor([d for _, d, _, _ in self._transitions_list], dtype=torch.long)
        acc_mask = torch.zeros(self.num_states, dtype=model_dtype)
        acc_mask[self._accepting_states] = 1.0
        self.register_buffer("_trans_src_idx", src_idx)
        self.register_buffer("_trans_dst_idx", dst_idx)
        self.register_buffer("_accepting_mask", acc_mask)

        # Check for Automaton Completeness (Exhaustivity per state)
        # This determines if we can safely assume sum(p_trans) == 1.0 for bidirectional tightening.
        is_exhaustive = torch.ones(self.num_states, dtype=torch.bool)
        for s in range(self.num_states):
            # Check if all possible symbol combinations are covered by some transition from state s
            covered_combos = torch.zeros(self.num_all_combos, dtype=torch.bool)
            for dst, buf_name, nc in self._valid_transitions.get(s, []):
                S = getattr(self, buf_name) # (K, nc)
                covered_combos |= S.sum(dim=1).bool()
            if not covered_combos.all():
                is_exhaustive[s] = False
        self.register_buffer("state_is_exhaustive", is_exhaustive)

    def build_transition_bounds_module(self):
        """Build a TransitionBoundsModule for CLG-DP verification."""
        base_cnn = self.cnn.td_cnn.base
        group_slices = self.group_slices
        W_groups = [getattr(self, f"W_group_{i}") for i in range(len(group_slices))]
        return TransitionBoundsModule(
            base_cnn, group_slices, W_groups, self.trans_combo_masks,
        )

    def get_dp_metadata(self):
        """Return metadata needed by dp_interval_forward."""
        dest_to_srcs = {}
        out_by_src = {}
        for trans_idx, (src, dst, _, _) in enumerate(self._transitions_list):
            dest_to_srcs.setdefault(dst, []).append((src, trans_idx))
            out_by_src.setdefault(src, []).append(trans_idx)
        return {
            "initial_log_state": self.initial_log_state,
            "transitions_list": self._transitions_list,
            "dest_to_srcs": dest_to_srcs,
            "num_states": self.num_states,
            "accepting_states": self._accepting_states,
            "out_by_src": out_by_src,
        }

    def _compute_all_trans_scores(self, log_probs_by_group, B, T, device, dtype):
        all_combo_lps = torch.zeros((B, T, self.num_all_combos), device=device, dtype=dtype)
        for i, lp_g in enumerate(log_probs_by_group):
            all_combo_lps = all_combo_lps + torch.matmul(lp_g, getattr(self, f"W_group_{i}"))
        all_trans = []
        for src, dst, s_buf, nc in self._transitions_list:
            trans_lp = torch.matmul(all_combo_lps, getattr(self, s_buf))
            all_trans.append(trans_lp.squeeze(-1).unsqueeze(-1) if nc == 1 else torch.logsumexp(trans_lp, dim=-1, keepdim=True))
        return torch.cat(all_trans, dim=-1)

    def _compute_all_trans_scores_clg(self, joint_logits):
        """
        Compute transition log-probabilities using the contrastive gap formulation.

        log P(trans) = -logsumexp(0, LSE(non_sat) - LSE(sat))

        This formulation yields tighter CROWN bounds than the standard LSE(sat) approach
        by avoiding the correlated difference of two LSE terms.

        Args:
            joint_logits: (B, T, K) joint combo logits
        Returns:
            (B, T, num_trans) transition log-probabilities
        """
        B, T, K = joint_logits.shape
        num_trans = len(self._transitions_list)
        device, dtype = joint_logits.device, joint_logits.dtype

        # z_joint: (B, T, num_trans, K) - combo logits for each transition
        # trans_combo_masks: (num_trans, K), mask=1 for satisfying combos
        masks = self.trans_combo_masks.unsqueeze(0).unsqueeze(0)  # (1, 1, num_trans, K)
        z_joint = joint_logits.unsqueeze(2) + masks * 0.0  # (B, T, num_trans, K)

        # gap = LSE(non_sat) - LSE(sat) per transition
        gap = dc_gap(z_joint, masks)  # (B, T, num_trans)

        # log P(trans) = -logsumexp(0, gap) = -softplus(gap)
        zeros = torch.zeros_like(gap)
        stacked = torch.stack([zeros, gap], dim=-1)  # (B, T, num_trans, 2)
        neg_log_prob = torch.logsumexp(stacked, dim=-1)  # (B, T, num_trans)
        return -neg_log_prob

    def forward(self, x_sequence, mask, *aux_tensors):
        """(x, mask) or (x, mask, *aux_tensors) when the CNN takes auxiliary inputs."""
        if self._has_aux_inputs:
            aux_inputs = dict(zip(self._aux_keys, aux_tensors))
        else:
            aux_inputs = {}
        logits = self.cnn(x_sequence, **aux_inputs)
        return self.forward_from_logits(logits, mask)

    def forward_from_logits(self, logits, mask):
        """Run the post-CNN portion of the forward pass on pre-computed logits.

        logits: (B, T, K_logits), output of the per-frame symbol grounder.
        """
        B, T = logits.shape[:2]
        device, dtype = logits.device, logits.dtype

        if self.use_contrastive_gap:
            # Contrastive gap: use joint logits directly (tighter CROWN bounds)
            joint_logits = torch.zeros((B, T, self.num_all_combos), device=device, dtype=dtype)
            for i, (_, s, e) in enumerate(self.group_slices):
                W = getattr(self, f"W_group_{i}")
                joint_logits = joint_logits + torch.matmul(logits[:, :, s:e], W)
            if self.use_path_unroll:
                return self._forward_path_unroll(log_probs_by_group=None, mask=mask, joint_logits=joint_logits)
            return self._forward_recursive(log_probs_by_group=None, mask=mask, joint_logits=joint_logits)

        # No contrastive gap: prob-aligned LSE decomposition for tighter CROWN bounds
        # (shift + exp→sum→log matches TimeDistributedGeneralSymbolicWrapper)
        log_probs_by_group = []
        for _, s, e in self.group_slices:
            g = logits[:, :, s:e]  # (B, T, K)
            K = g.shape[-1]
            shift = torch.sum(g, dim=-1, keepdim=True) / K
            g_shifted = g - shift
            exp_shifted = torch.exp(g_shifted)
            sum_exp = torch.sum(exp_shifted, dim=-1, keepdim=True)
            log_sum_exp_shifted = torch.log(sum_exp)
            log_probs = g_shifted - log_sum_exp_shifted
            log_probs = log_probs - torch.relu(log_probs)
            log_probs_by_group.append(log_probs)
        if self.use_path_unroll:
            return self._forward_path_unroll(log_probs_by_group, mask)
        return self._forward_recursive(log_probs_by_group, mask)

    def _forward_recursive(self, log_probs_by_group, mask, joint_logits=None):
        B, T = mask.shape[:2]
        device, dtype = mask.device, mask.dtype

        if joint_logits is not None:
            # Contrastive gap formulation: pre-compute transition log-probs
            trans_scores = self._compute_all_trans_scores_clg(joint_logits)  # (B, T, num_trans)
        else:
            trans_scores = self._compute_all_trans_scores(log_probs_by_group, B, T, device, dtype)

        if self.use_temporal_op:
            return temporal_dp(
                trans_scores,
                mask,
                self._trans_src_idx,
                self._trans_dst_idx,
                self.initial_log_state,
                self._accepting_mask,
            )

        log_state = torch.ones(B, 1, device=device, dtype=dtype) @ self.initial_log_state.unsqueeze(0)
        for t in range(T):
            trans_t = trans_scores[:, t, :]  # (B, num_trans)
            new_parts = []
            for dst in range(self.num_states):
                if dst not in self._dest_to_srcs:
                    new_parts.append(torch.full((B, 1), -self._LOG_ZERO, device=device, dtype=dtype))
                else:
                    terms = []
                    for src, s_buf, nc in self._dest_to_srcs[dst]:
                        trans_idx = self._trans_to_idx[(src, dst)]
                        terms.append(log_state[:, src:src+1] + trans_t[:, trans_idx:trans_idx+1])
                    combined = torch.cat(terms, dim=1)
                    new_parts.append(combined if self._dst_total_terms[dst] == 1 else torch.logsumexp(combined, dim=1, keepdim=True))
            new_log_state = torch.cat(new_parts, dim=1)

            m_t = mask[:, t:t+1] @ self._ones_states
            log_state = m_t * new_log_state + (1.0 - m_t) * log_state
        return torch.logsumexp(torch.cat([log_state[:, s:s+1] for s in self._accepting_states], dim=1), dim=1, keepdim=True) if len(self._accepting_states) > 1 else log_state[:, self._accepting_states[0]:self._accepting_states[0]+1]

    def _forward_path_unroll(self, log_probs_by_group, mask, joint_logits=None):
        B, T_curr = mask.shape[:2]
        T = self._prepared_T # Use prepared T for consistency in tracing
        device, dtype = mask.device, mask.dtype
        if not hasattr(self, "_path_select"): raise RuntimeError("Path unrolling buffers not prepared. Call prepare_path_unroll(T) first.")

        # Use prepared T for score computation to match buffer shapes
        if joint_logits is not None:
            trans_scores = self._compute_all_trans_scores_clg(joint_logits)  # (B, T, num_trans)
        else:
            trans_scores = self._compute_all_trans_scores(log_probs_by_group, B, T, device, dtype)
        
        # Identity-masking for variable length robustness
        m = mask.unsqueeze(-1)
        identity_scores = (self._is_identity - 1.0) * self._LOG_ZERO
        trans_scores = m * trans_scores + (1.0 - m) * identity_scores
        
        # Reshape to (B, T * num_transitions)
        flat_scores = trans_scores.reshape(B, -1)
        # self._path_select shape: (num_paths, T, num_transitions)
        num_paths = self._prepared_num_paths
        flat_select = self._path_select.reshape(num_paths, -1)
        
        path_scores = torch.matmul(flat_scores, flat_select.t())
        return torch.logsumexp(path_scores, dim=1, keepdim=True)

    def _enumerate_paths(self, T):
        if T in self._path_cache: return self._path_cache[T]
        if T > self.max_path_unroll_length: raise ValueError(f"Sequence length {T} exceeds limit.")
        valid_paths = []
        def dfs(curr, path, rem):
            if rem == 0:
                if curr in self._accepting_states: valid_paths.append(path.copy())
                return
            if curr not in self._valid_transitions: return
            for nxt, _, _ in self._valid_transitions[curr]:
                path.append(nxt); dfs(nxt, path, rem - 1); path.pop()
        dfs(self._initial_state, [], T)
        self._path_cache[T] = valid_paths
        return valid_paths

    def prepare_path_unroll(self, T):
        if not self.use_path_unroll: return
        self._prepared_T = T
        paths = self._enumerate_paths(T)
        if not paths: 
            self._prepared_num_paths = 0
            self._path_select = torch.zeros(0, T, len(self._transitions_list))
            return
        self._prepared_num_paths = len(paths)
        trans_to_idx = { (s, d): i for i, (s, d, _, _) in enumerate(self._transitions_list) }
        path_select = torch.zeros((len(paths), T, len(self._transitions_list)), dtype=next(self.cnn.parameters()).dtype)
        for p_idx, path in enumerate(paths):
            for t in range(T):
                src = self._initial_state if t == 0 else path[t-1]
                path_select[p_idx, t, trans_to_idx[(src, path[t])]] = 1.0
        self.register_buffer("_path_select", path_select)
