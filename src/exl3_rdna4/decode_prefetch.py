#!/usr/bin/env python3
"""Pure Python + NumPy helpers for decode speculative MoE prefetch and online re-pinning.

Designed to have zero hard dependency on `torch` so transition table construction,
re-pinning hysteresis planning, and simulations can run anywhere.
"""
from __future__ import annotations

from collections import defaultdict
import gzip
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_TRANS_K = 4
DEFAULT_MIN_PROB = 0.05
DEFAULT_MIN_PROMOTION_RATIO = 1.5
DEFAULT_MIN_HOT_HITS = 2.0
DEFAULT_COOLDOWN_STEPS = 4
DEFAULT_MAX_SWAPS_PER_EPOCH = 8
DEFAULT_MAX_SWAPS_PER_LAYER = 2

RepinSwap = tuple[int, int, int]  # (layer_idx, evict_pinned_e, promote_hot_e)


class TransitionTableBuilder:
    """Build compact `[L, E, K]` int16 Layer L -> L+1 transition tables for GPU prefetch."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        trans_k: int = DEFAULT_TRANS_K,
        min_prob: float = DEFAULT_MIN_PROB,
    ) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {num_layers}")
        if num_experts <= 0:
            raise ValueError(f"num_experts must be > 0, got {num_experts}")
        if not (1 <= trans_k <= 16):
            raise ValueError(f"trans_k must be in 1..16, got {trans_k}")
        if not (0.0 <= min_prob <= 1.0):
            raise ValueError(f"min_prob must be in [0.0, 1.0], got {min_prob}")

        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.trans_k = int(trans_k)
        self.min_prob = float(min_prob)

    def empty_table(self) -> np.ndarray:
        """Return an initialized all-empty (`-1`) int16 transition table."""
        return np.full(
            (self.num_layers, self.num_experts, self.trans_k),
            -1,
            dtype=np.int16,
        )

    def _fill_row(self, table: np.ndarray, l_idx: int, src_e: int, weights: dict[int, float]) -> None:
        if not weights:
            return
        total = 0.0
        clean: list[tuple[int, float]] = []
        for dst_e, w in weights.items():
            di = int(dst_e)
            wf = float(w)
            if 0 <= di < self.num_experts and wf > 0.0:
                clean.append((di, wf))
                total += wf
        if total <= 0.0 or not clean:
            return
        inv_total = 1.0 / total
        filtered = [
            (dst_e, wf * inv_total)
            for dst_e, wf in clean
            if wf * inv_total >= self.min_prob
        ]
        if not filtered:
            return
        filtered.sort(key=lambda item: (-item[1], item[0]))
        for k, (dst_e, _prob) in enumerate(filtered[: self.trans_k]):
            table[l_idx, src_e, k] = np.int16(dst_e)

    def from_shadow_state(
        self,
        state: str | Path | dict[str, Any],
        layer_names: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Build `[L, E, K]` int16 table from `MoEShadowPredictor` state JSON/GZ or dict."""
        if isinstance(state, dict):
            data = state
        else:
            path = Path(state).expanduser()
            raw = path.read_bytes()
            if path.name.endswith(".gz") or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            data = json.loads(raw.decode("utf-8"))

        table = self.empty_table()
        if not isinstance(data, dict):
            return table

        layers_data = data.get("layers", [])
        if not isinstance(layers_data, list):
            return table

        name_to_idx = (
            {str(name): i for i, name in enumerate(layer_names)}
            if layer_names is not None
            else None
        )

        for fallback_idx, layer_obj in enumerate(layers_data):
            if not isinstance(layer_obj, dict):
                continue
            if name_to_idx is not None:
                lname = str(layer_obj.get("name", ""))
                if lname not in name_to_idx:
                    continue
                l_idx = name_to_idx[lname]
            else:
                l_idx = fallback_idx
            if not (0 <= l_idx < self.num_layers):
                continue

            raw_trans = layer_obj.get("trans", {})
            if not isinstance(raw_trans, dict):
                continue
            for src_str, dst_tbl in raw_trans.items():
                try:
                    src_e = int(src_str)
                except (TypeError, ValueError):
                    continue
                if not (0 <= src_e < self.num_experts) or not isinstance(dst_tbl, dict):
                    continue
                weights: dict[int, float] = {}
                for dst_str, w_val in dst_tbl.items():
                    try:
                        dst_e = int(dst_str)
                        wf = float(w_val)
                    except (TypeError, ValueError):
                        continue
                    if wf > 0.0:
                        weights[dst_e] = wf
                self._fill_row(table, l_idx, src_e, weights)

        return table

    def from_trace(
        self,
        events: Sequence[dict[str, Any]],
        layer_names: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Build `[L, E, K]` int16 table from sequential routing trace events."""
        table = self.empty_table()
        if not events:
            return table

        name_to_idx: dict[Any, int] = {}
        if layer_names is not None:
            for i, name in enumerate(layer_names):
                name_to_idx[name] = i
        else:
            for ev in events:
                l_name = ev.get("layer")
                if l_name not in name_to_idx:
                    name_to_idx[l_name] = len(name_to_idx)

        counts: list[dict[int, dict[int, float]]] = [
            defaultdict(lambda: defaultdict(float)) for _ in range(self.num_layers)
        ]

        for idx in range(len(events) - 1):
            cur = events[idx]
            nxt = events[idx + 1]
            cur_l = name_to_idx.get(cur.get("layer"), -1)
            nxt_l = name_to_idx.get(nxt.get("layer"), -1)
            if cur_l < 0 or cur_l >= self.num_layers or nxt_l != cur_l + 1:
                continue

            cur_req = cur.get("request")
            nxt_req = nxt.get("request")
            if cur_req is not None and nxt_req is not None and cur_req != nxt_req:
                continue
            cur_pos = cur.get("position")
            nxt_pos = nxt.get("position")
            if cur_pos is not None and nxt_pos is not None and cur_pos != nxt_pos:
                continue

            cur_set = {
                int(e)
                for row in cur.get("experts", ())
                for e in row
                if 0 <= int(e) < self.num_experts
            }
            nxt_set = {
                int(e)
                for row in nxt.get("experts", ())
                for e in row
                if 0 <= int(e) < self.num_experts
            }
            if not cur_set or not nxt_set:
                continue

            layer_tbl = counts[cur_l]
            for src_e in cur_set:
                row_tbl = layer_tbl[src_e]
                for dst_e in nxt_set:
                    row_tbl[dst_e] += 1.0

        for l_idx in range(self.num_layers):
            for src_e, row_tbl in counts[l_idx].items():
                self._fill_row(table, l_idx, src_e, row_tbl)

        return table

    def from_matrix(self, counts: np.ndarray) -> np.ndarray:
        """Build `[L, E, K]` int16 table from dense `[L, E, E]` transition count array."""
        arr = np.asarray(counts, dtype=np.float64)
        if arr.shape != (self.num_layers, self.num_experts, self.num_experts):
            raise ValueError(
                f"Expected shape {(self.num_layers, self.num_experts, self.num_experts)}, "
                f"got {arr.shape}"
            )
        table = self.empty_table()
        for l_idx in range(self.num_layers):
            for src_e in range(self.num_experts):
                row = arr[l_idx, src_e]
                nz = np.flatnonzero(row > 0.0)
                if nz.size == 0:
                    continue
                self._fill_row(table, l_idx, src_e, {int(e): float(row[e]) for e in nz})
        return table

    @staticmethod
    def stats(table: np.ndarray) -> dict[str, Any]:
        """Summarize density and target coverage of a built transition table."""
        arr = np.asarray(table, dtype=np.int16)
        valid = arr >= 0
        filled = int(valid.sum())
        total = int(arr.size)
        unique_targets = int(np.unique(arr[valid]).size) if filled > 0 else 0
        return {
            "shape": list(arr.shape),
            "filled_entries": filled,
            "total_entries": total,
            "fill_ratio": round(filled / total, 6) if total > 0 else 0.0,
            "unique_targets": unique_targets,
        }


class OnlineRepinPlanner:
    """Hysteresis-guarded planner for online dynamic MoE expert re-pinning.

    Consumes live decaying GPU hit counters `[L, E]` and current pinned masks `[L, E]`,
    emitting safe, oscillation-free `(layer, evict_pinned_e, promote_hot_e)` swaps.
    """

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        *,
        min_promotion_ratio: float = DEFAULT_MIN_PROMOTION_RATIO,
        min_hot_hits: float = DEFAULT_MIN_HOT_HITS,
        cooldown_steps: int = DEFAULT_COOLDOWN_STEPS,
        max_swaps_per_epoch: int = DEFAULT_MAX_SWAPS_PER_EPOCH,
        max_swaps_per_layer: int = DEFAULT_MAX_SWAPS_PER_LAYER,
    ) -> None:
        if num_layers <= 0 or num_experts <= 0:
            raise ValueError("num_layers and num_experts must be > 0")
        if min_promotion_ratio < 1.0:
            raise ValueError(f"min_promotion_ratio must be >= 1.0, got {min_promotion_ratio}")
        if min_hot_hits < 0.0:
            raise ValueError(f"min_hot_hits must be >= 0.0, got {min_hot_hits}")
        if cooldown_steps < 0:
            raise ValueError(f"cooldown_steps must be >= 0, got {cooldown_steps}")
        if max_swaps_per_epoch < 0 or max_swaps_per_layer < 0:
            raise ValueError("swap caps must be >= 0")

        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.min_promotion_ratio = float(min_promotion_ratio)
        self.min_hot_hits = float(min_hot_hits)
        self.cooldown_steps = int(cooldown_steps)
        self.max_swaps_per_epoch = int(max_swaps_per_epoch)
        self.max_swaps_per_layer = int(max_swaps_per_layer)

        self._epoch = 0
        self._last_swap_epoch: dict[tuple[int, int], int] = {}

    @property
    def epoch(self) -> int:
        return self._epoch

    def reset_cooldowns(self) -> None:
        self._last_swap_epoch.clear()
        self._epoch = 0

    def _in_cooldown(self, layer_idx: int, expert_idx: int, cur_epoch: int) -> bool:
        if self.cooldown_steps <= 0:
            return False
        prev = self._last_swap_epoch.get((layer_idx, expert_idx))
        if prev is None:
            return False
        return (cur_epoch - prev) < self.cooldown_steps

    def plan(
        self,
        hit_counters: np.ndarray | Sequence[Sequence[float]],
        pinned_mask: np.ndarray | Sequence[Sequence[bool]],
        *,
        epoch: int | None = None,
    ) -> list[RepinSwap]:
        """Compute safe `(layer, evict_pinned_e, promote_hot_e)` swaps for this epoch."""
        hits = np.asarray(hit_counters, dtype=np.float64)
        pinned = np.asarray(pinned_mask, dtype=bool)
        expected = (self.num_layers, self.num_experts)
        if hits.shape != expected:
            raise ValueError(f"hit_counters shape {hits.shape} != expected {expected}")
        if pinned.shape != expected:
            raise ValueError(f"pinned_mask shape {pinned.shape} != expected {expected}")

        cur_epoch = (self._epoch + 1) if epoch is None else int(epoch)
        self._epoch = cur_epoch

        if self.max_swaps_per_epoch == 0 or self.max_swaps_per_layer == 0:
            return []

        candidates: list[tuple[float, float, int, int, int]] = []
        for l_idx in range(self.num_layers):
            row_hits = hits[l_idx]
            row_pin = pinned[l_idx]

            pinned_cands = [
                (float(row_hits[e]), int(e))
                for e in np.flatnonzero(row_pin)
                if not self._in_cooldown(l_idx, int(e), cur_epoch)
            ]
            cold_cands = [
                (float(row_hits[e]), int(e))
                for e in np.flatnonzero(~row_pin)
                if float(row_hits[e]) >= self.min_hot_hits
                and not self._in_cooldown(l_idx, int(e), cur_epoch)
            ]
            if not pinned_cands or not cold_cands:
                continue

            pinned_cands.sort(key=lambda x: (x[0], x[1]))
            cold_cands.sort(key=lambda x: (-x[0], x[1]))

            layer_pairs = min(len(pinned_cands), len(cold_cands), self.max_swaps_per_layer)
            for i in range(layer_pairs):
                pin_val, evict_e = pinned_cands[i]
                hot_val, promote_e = cold_cands[i]
                denom = max(pin_val, 1e-6)
                threshold = self.min_promotion_ratio * pin_val
                if hot_val < self.min_hot_hits:
                    continue
                if pin_val > 0.0 and hot_val < threshold:
                    continue
                delta = hot_val - pin_val
                if delta <= 0.0:
                    continue
                ratio = hot_val / denom
                candidates.append((delta, ratio, l_idx, evict_e, promote_e))

        if not candidates:
            return []

        candidates.sort(key=lambda x: (-x[0], -x[1], x[2], x[3], x[4]))
        swaps: list[RepinSwap] = []
        per_layer_used: dict[int, int] = defaultdict(int)
        for _delta, _ratio, l_idx, evict_e, promote_e in candidates:
            if len(swaps) >= self.max_swaps_per_epoch:
                break
            if per_layer_used[l_idx] >= self.max_swaps_per_layer:
                continue
            swaps.append((l_idx, evict_e, promote_e))
            per_layer_used[l_idx] += 1
            self._last_swap_epoch[(l_idx, evict_e)] = cur_epoch
            self._last_swap_epoch[(l_idx, promote_e)] = cur_epoch

        return swaps

    @staticmethod
    def apply_swaps_to_mask(
        swaps: Sequence[RepinSwap],
        pinned_mask: np.ndarray | Sequence[Sequence[bool]],
    ) -> np.ndarray:
        """Return a copy of `pinned_mask` with all swaps applied."""
        out = np.asarray(pinned_mask, dtype=bool).copy()
        for l_idx, evict_e, promote_e in swaps:
            out[l_idx, evict_e] = False
            out[l_idx, promote_e] = True
        return out
