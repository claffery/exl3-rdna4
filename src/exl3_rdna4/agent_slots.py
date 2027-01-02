"""Agent slot tracking for connection reuse and cache affinity.

This module provides thread-safe tracking of agent slots, including:
- Explicit agent leases via headers or body fields
- Implicit prefix-based matching for automatic cache affinity
- Idle TTL-based expiration
- Cache tier management (vram/ram/ssd/cold)
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

# Constants
DEFAULT_AGENT_SLOTS = 12
DEFAULT_AGENT_IDLE_TTL_S = 180.0

_OPENWEBUI_TASK_MARKERS = (
    "<chat_history>",
    "<context>",
    "### guidelines:",
    "### output:",
    "### prompt:",
    "json format",
)

_OPENWEBUI_TASK_VERB_RE = re.compile(
    r"(?:generate\s+(?:a\s+concise|1[-–]3\s+broad\s+tags|search\s+queries|an\s+emoji|a\s+brief\s+title)"
    r"|suggest\s+\d+[-–]\d+\s+relevant\s+follow-?up"
    r"|autocompletion\s+system"
    r"|predict\s+the\s+next)",
    re.IGNORECASE,
)

_UI_HELPER_SYSTEM_RE = re.compile(
    r"\b(?:generate|create|write|suggest)\b.{0,48}\b"
    r"(?:concise\s+title|short\s+title|chat\s+title|conversation\s+title"
    r"|broad\s+tags|follow-?up\s+questions|search\s+queries)\b",
    re.IGNORECASE | re.DOTALL,
)


class AgentSlotsFullError(RuntimeError):
    """Raised when agent slot limit is reached and enforcement is enabled."""

    def __init__(
        self,
        summary: dict[str, Any],
        retry_after_s: float = 5.0,
        message: str | None = None,
    ) -> None:
        super().__init__(message or f"All {summary.get('total', 0)} agent slots are occupied")
        self.summary = summary
        self.retry_after_s = retry_after_s


@dataclass
class AgentSlotRecord:
    """Internal record tracking a single agent slot."""

    agent_id: str
    identity_source: str
    explicit_lease: bool
    created_at: float
    last_active_at: float
    ttl_s: float
    in_flight: int = 0
    active_slot_ids: list[int] = field(default_factory=list)
    turns: int = 0
    context_tokens: int = 0
    cached_tokens: int = 0
    cache_tier: str = "unknown"
    ram_restores: int = 0
    ssd_restores: int = 0
    release_on_finish: bool = False
    prefix_hashes: list[str] = field(default_factory=list)
    min_prefix_len: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)


def _header_get(headers: Mapping[str, Any] | None, name: str) -> Any:
    """Case-insensitive header lookup supporting both HTTPMessage and plain dicts."""
    if not headers:
        return None
    val = headers.get(name)
    if val is not None:
        return val
    target = name.lower()
    for k, v in headers.items():
        if isinstance(k, str) and k.lower() == target:
            return v
    return None


def extract_explicit_agent_id(
    headers: Mapping[str, Any] | None,
    body: Mapping[str, Any] | None,
) -> tuple[str | None, str | None]:
    """Extract explicit agent ID from headers or body.

    Checks in order:
    1. headers["X-Agent-Id"]
    2. headers["X-Session-Id"]
    3. body["agent_id"]
    4. body["session_id"]
    5. body["user"]

    Returns (agent_id, source) or (None, None) if not found.
    """
    if headers:
        for header_name in ("X-Agent-Id", "X-Session-Id"):
            val = _header_get(headers, header_name)
            if isinstance(val, str):
                val = val.strip()
                if val:
                    return (val[:128], "header")

    if body:
        for key in ("agent_id", "session_id", "user"):
            val = body.get(key)
            if isinstance(val, str):
                val = val.strip()
                if val:
                    return (val[:128], "body")

    return (None, None)


def extract_release_flag(
    headers: Mapping[str, Any] | None,
    body: Mapping[str, Any] | None,
) -> bool:
    """Check if agent should be released after completion.

    True if X-Agent-Release / X-Agent-Ephemeral header is truthy or
    body["release_agent"] / body["ephemeral"] is True.
    """
    if headers:
        for header_name in ("X-Agent-Release", "X-Agent-Ephemeral"):
            val = _header_get(headers, header_name)
            if isinstance(val, str):
                val = val.strip().lower()
                if val in ("1", "true", "yes"):
                    return True

    if body and (body.get("release_agent") is True or body.get("ephemeral") is True):
        return True

    return False


def _message_text(content: Any) -> str:
    """Extract plain text from a chat message content string or multimodal parts list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def detect_ephemeral_task(body: Mapping[str, Any] | None) -> str | None:
    """Detect stateless one-shot UI helper requests (e.g. Open WebUI title/tags/follow-up).

    Returns a short reason string if the request should be auto-released immediately
    upon completion instead of holding an idle warm agent slot, or None for normal
    conversations and tool-calling agents.
    """
    if not isinstance(body, Mapping):
        return None
    if body.get("tools"):
        return None

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return None

    system_texts: list[str] = []
    non_system: list[Mapping[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").lower()
        if role == "system":
            system_texts.append(_message_text(msg.get("content")))
        else:
            non_system.append(msg)

    # Multi-turn conversations (or assistant/tool messages) are never ephemeral helpers.
    if len(non_system) != 1 or str(non_system[0].get("role") or "").lower() != "user":
        return None

    user_text = _message_text(non_system[0].get("content")).strip()
    if not user_text:
        return None

    user_lower = user_text.lower()
    if user_lower.startswith("### task:"):
        if any(marker in user_lower for marker in _OPENWEBUI_TASK_MARKERS):
            return "openwebui_task"
        if _OPENWEBUI_TASK_VERB_RE.search(user_text[:400]):
            return "openwebui_task"

    if system_texts:
        sys_joined = "\n".join(system_texts)
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
        is_short_or_nonstream = (
            body.get("stream") is False
            or (isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens <= 128)
        )
        if is_short_or_nonstream and _UI_HELPER_SYSTEM_RE.search(sys_joined):
            return "ui_helper_task"

    return None


def chat_prefix_hashes(messages: list[dict[str, Any]]) -> tuple[list[str], int]:
    """Compute cumulative SHA-256 hashes for chat message prefix matching.
    
    Returns (list_of_hashes, min_match_len).
    Each hash is first 24 chars of cumulative SHA-256 digest.
    min_match_len is the index of first non-system message + 1.
    """
    if not messages:
        return ([], 1)
    
    h = hashlib.sha256()
    hashes: list[str] = []
    min_match_len = len(messages)  # Default: all system messages
    
    for idx, msg in enumerate(messages):
        canonical = json.dumps(msg, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        h.update(canonical.encode("utf-8"))
        hashes.append(h.hexdigest()[:24])
        
        # Track first non-system message
        if msg.get("role") != "system" and min_match_len == len(messages):
            min_match_len = idx + 1
    
    return (hashes, min_match_len)


def text_prefix_hashes(prompt: str | list[int] | list[str]) -> tuple[list[str], int]:
    """Compute cumulative SHA-256 hashes for text prompt prefix matching.
    
    Returns (list_of_hashes, min_match_len).
    
    For str: split into 128-char chunks, emit cumulative hashes.
    For list[int]: split into 64-token chunks, emit cumulative hashes.
    For list[str]: join and treat as str.
    """
    if not prompt:
        return ([], 1)
    
    if isinstance(prompt, str):
        # String prompt: split into 128-char chunks
        chunks = [prompt[i:i + 128] for i in range(0, len(prompt), 128)]
        h = hashlib.sha256()
        hashes: list[str] = []
        
        for chunk in chunks:
            h.update(chunk.encode("utf-8"))
            hashes.append(h.hexdigest()[:24])
        
        # Add full prompt hash if not already covered
        if chunks and len(chunks[-1]) < 128:
            full_h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:24]
            if full_h not in hashes:
                hashes.append(full_h)
        
        return (hashes, 1)
    
    if isinstance(prompt, list):
        if len(prompt) == 0:
            return ([], 1)
        
        # Check if list of ints or strings
        if isinstance(prompt[0], int) and not isinstance(prompt[0], bool):
            # Token list: split into 64-token chunks (handles arbitrary vocab token IDs)
            chunks = [prompt[i:i + 64] for i in range(0, len(prompt), 64)]
            h = hashlib.sha256()
            hashes: list[str] = []

            for chunk in chunks:
                chunk_bytes = ",".join(str(int(tok)) for tok in chunk).encode("ascii")
                h.update(chunk_bytes)
                h.update(b";")
                hashes.append(h.hexdigest()[:24])

            return (hashes, 1)
        
        if isinstance(prompt[0], str):
            # Join strings and process as single string
            joined = "".join(prompt)
            return text_prefix_hashes(joined)
    
    return ([], 1)


class AgentSlotTracker:
    """Thread-safe tracker for agent slots with idle TTL and cache affinity."""

    def __init__(
        self,
        max_slots: int = DEFAULT_AGENT_SLOTS,
        idle_ttl_s: float = DEFAULT_AGENT_IDLE_TTL_S,
        enforce: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_slots = max(1, int(max_slots))
        self._idle_ttl_s = max(1.0, float(idle_ttl_s))
        self._enforce = bool(enforce)
        self._clock = clock
        self._lock = threading.RLock()
        self._records: dict[str, AgentSlotRecord] = {}
        self._ephemeral_auto_released_total = 0

    @property
    def max_slots(self) -> int:
        with self._lock:
            return self._max_slots

    def set_max_slots(self, max_slots: int) -> None:
        """Dynamically update max agent slots (clamped >= 1) without altering existing records."""
        with self._lock:
            self._max_slots = max(1, int(max_slots))

    def _find_implicit_match_locked(
        self,
        prefix_hashes: list[str] | None,
        min_prefix_len: int,
    ) -> AgentSlotRecord | None:
        """Return the best matching warm implicit record without mutating state."""
        best_match: AgentSlotRecord | None = None
        best_k = 0
        if prefix_hashes and len(prefix_hashes) > 0:
            for r in self._records.values():
                if r.explicit_lease or r.in_flight > 0:
                    continue  # Skip explicit or busy slots

                # Find longest matching prefix in O(n) with early exit on mismatch
                min_k = max(min_prefix_len, r.min_prefix_len)
                max_len = min(len(prefix_hashes), len(r.prefix_hashes))
                matched = 0
                while matched < max_len and prefix_hashes[matched] == r.prefix_hashes[matched]:
                    matched += 1
                best_k_for_record = matched if matched >= min_k else 0

                if best_k_for_record > 0 and (
                    best_k_for_record > best_k
                    or (
                        best_k_for_record == best_k
                        and best_match is not None
                        and r.last_active_at > best_match.last_active_at
                    )
                ):
                    best_match = r
                    best_k = best_k_for_record
        return best_match

    def is_known_agent(
        self,
        *,
        explicit_id: str | None = None,
        prefix_hashes: list[str] | None = None,
        min_prefix_len: int = 1,
    ) -> bool:
        """Check read-only whether an explicit ID or implicit prefix matches an active/warm agent."""
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            if explicit_id:
                return explicit_id in self._records
            return self._find_implicit_match_locked(prefix_hashes, min_prefix_len) is not None

    def get_agent_turns(self, agent_id: str | None) -> int:
        """Return the recorded turn count for an agent (0 if unknown)."""
        if not agent_id:
            return 0
        with self._lock:
            r = self._records.get(agent_id)
            return int(r.turns) if r is not None else 0

    @property
    def idle_ttl_s(self) -> float:
        return self._idle_ttl_s

    @property
    def enforce(self) -> bool:
        return self._enforce

    def _prune_expired_locked(self, now: float) -> None:
        """Remove expired records that are not in-flight."""
        to_remove = []
        for agent_id, r in self._records.items():
            if r.in_flight == 0 and (now - r.last_active_at) >= r.ttl_s:
                to_remove.append(agent_id)
        
        for agent_id in to_remove:
            del self._records[agent_id]

    def _retry_after_locked(self, now: float) -> float:
        """Compute minimum TTL among warm agents, clamped to [1.0, 30.0]."""
        warm_agents = [r for r in self._records.values() if r.in_flight == 0]
        
        if not warm_agents:
            return 5.0
        
        min_remaining = min(
            max(0.0, r.ttl_s - (now - r.last_active_at))
            for r in warm_agents
        )
        
        return max(1.0, min(30.0, min_remaining))

    def _summary_locked(self, now: float) -> dict[str, Any]:
        """Generate summary statistics for current agent slot occupancy."""
        total = self._max_slots
        occupied = len(self._records)
        processing = sum(1 for r in self._records.values() if r.in_flight > 0)
        warm = occupied - processing
        available = max(0, total - occupied)
        oversubscribed = max(0, occupied - total)
        is_full = occupied >= total

        warm_context_tokens = sum(
            r.context_tokens for r in self._records.values() if r.in_flight == 0
        )
        occupied_context_tokens = sum(r.context_tokens for r in self._records.values())

        return {
            "total": total,
            "occupied": occupied,
            "processing": processing,
            "warm": warm,
            "available": available,
            "oversubscribed": oversubscribed,
            "is_full": is_full,
            "idle_ttl_s": self._idle_ttl_s,
            "enforce": self._enforce,
            "warm_context_tokens_total": warm_context_tokens,
            "occupied_context_tokens_total": occupied_context_tokens,
            "ephemeral_auto_released_total": self._ephemeral_auto_released_total,
        }

    def _serialize_locked(self, r: AgentSlotRecord, now: float) -> dict[str, Any]:
        """Serialize a record to a dictionary for external consumption."""
        result = {
            "agent_id": r.agent_id,
            "state": "processing" if r.in_flight > 0 else "warm",
            "identity_source": r.identity_source,
            "explicit_lease": r.explicit_lease,
            "in_flight": r.in_flight,
            "active_slot_ids": list(r.active_slot_ids),
            "turns": r.turns,
            "context_tokens": r.context_tokens,
            "cached_tokens": r.cached_tokens,
            "cache_tier": r.cache_tier,
            "ram_restores": r.ram_restores,
            "ssd_restores": r.ssd_restores,
            "idle_seconds": max(0.0, now - r.last_active_at),
            "ttl_s": r.ttl_s,
            "ttl_remaining_s": max(0.0, r.ttl_s - (now - r.last_active_at)),
        }
        
        if r.metadata:
            result["metadata"] = dict(r.metadata)
        
        return result

    def acquire(
        self,
        agent_id: str | None = None,
        *,
        ttl_s: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Acquire or refresh an agent slot.
        
        Returns (serialized_record, created_new).
        Raises AgentSlotsFullError if enforcement is enabled and slots are full.
        """
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            
            if agent_id is not None and agent_id in self._records:
                # Refresh existing record
                r = self._records[agent_id]
                r.last_active_at = now
                
                if ttl_s is not None:
                    r.ttl_s = max(1.0, ttl_s)
                
                if metadata is not None:
                    r.metadata = dict(metadata)
                
                r.explicit_lease = True
                r.release_on_finish = False
                
                return (self._serialize_locked(r, now), False)
            
            # Create new record
            if self._enforce and len(self._records) >= self._max_slots:
                raise AgentSlotsFullError(
                    self._summary_locked(now),
                    self._retry_after_locked(now),
                )
            
            if agent_id is None or agent_id == "":
                agent_id = f"agent-{uuid.uuid4().hex[:12]}"
            
            record = AgentSlotRecord(
                agent_id=agent_id,
                identity_source="lease",
                explicit_lease=True,
                created_at=now,
                last_active_at=now,
                ttl_s=max(1.0, float(ttl_s)) if ttl_s is not None else self._idle_ttl_s,
                in_flight=0,
                active_slot_ids=[],
                turns=0,
                context_tokens=0,
                cached_tokens=0,
                cache_tier="unknown",
                ram_restores=0,
                ssd_restores=0,
                release_on_finish=False,
                prefix_hashes=[],
                min_prefix_len=1,
                metadata=dict(metadata) if metadata else {},
            )
            
            self._records[agent_id] = record
            return (self._serialize_locked(record, now), True)

    def begin_request(
        self,
        *,
        explicit_id: str | None = None,
        identity_source: str | None = None,
        prefix_hashes: list[str] | None = None,
        min_prefix_len: int = 1,
        release_on_finish: bool = False,
        ephemeral_reason: str | None = None,
        slot_id: int | None = None,
        prompt_tokens: int = 0,
    ) -> str:
        """Begin a request and associate it with an agent slot.
        
        Returns the agent_id for this request.
        
        Strategy:
        1. If explicit_id provided, reuse or create that slot
        2. Otherwise, search warm implicit records for prefix match
        3. If no match and enforcement enabled, raise AgentSlotsFullError
        4. Create new implicit record if needed
        """
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            
            if explicit_id:
                # Explicit ID provided
                if explicit_id in self._records:
                    r = self._records[explicit_id]
                else:
                    # Check slot limit before creating
                    if self._enforce and len(self._records) >= self._max_slots:
                        raise AgentSlotsFullError(
                            self._summary_locked(now),
                            self._retry_after_locked(now),
                        )
                    
                    r = AgentSlotRecord(
                        agent_id=explicit_id,
                        identity_source=identity_source or "header",
                        explicit_lease=True,
                        created_at=now,
                        last_active_at=now,
                        ttl_s=self._idle_ttl_s,
                        in_flight=0,
                        active_slot_ids=[],
                        turns=0,
                        context_tokens=0,
                        cached_tokens=0,
                        cache_tier="unknown",
                        ram_restores=0,
                        ssd_restores=0,
                        release_on_finish=False,
                        prefix_hashes=[],
                        min_prefix_len=1,
                        metadata={},
                    )
                    self._records[explicit_id] = r
            
            elif ephemeral_reason:
                # Stateless one-shot helper task: never hijack a warm chat slot, and
                # always release immediately once in-flight generation completes.
                if self._enforce and len(self._records) >= self._max_slots:
                    raise AgentSlotsFullError(
                        self._summary_locked(now),
                        self._retry_after_locked(now),
                    )
                agent_id = f"ephemeral-{uuid.uuid4().hex[:12]}"
                r = AgentSlotRecord(
                    agent_id=agent_id,
                    identity_source="ephemeral",
                    explicit_lease=False,
                    created_at=now,
                    last_active_at=now,
                    ttl_s=self._idle_ttl_s,
                    in_flight=0,
                    active_slot_ids=[],
                    turns=0,
                    context_tokens=0,
                    cached_tokens=0,
                    cache_tier="unknown",
                    ram_restores=0,
                    ssd_restores=0,
                    release_on_finish=True,
                    prefix_hashes=[],
                    min_prefix_len=1,
                    metadata={"ephemeral_reason": ephemeral_reason},
                )
                self._records[agent_id] = r

            else:
                # Implicit matching via prefix hashes
                best_match = self._find_implicit_match_locked(prefix_hashes, min_prefix_len)

                if best_match:
                    r = best_match
                    
                    # Update prefix hashes if new ones are longer
                    if prefix_hashes and len(prefix_hashes) > len(r.prefix_hashes):
                        r.prefix_hashes = list(prefix_hashes)
                        r.min_prefix_len = min_prefix_len
                else:
                    # No match found - create new implicit slot
                    if self._enforce and len(self._records) >= self._max_slots:
                        raise AgentSlotsFullError(
                            self._summary_locked(now),
                            self._retry_after_locked(now),
                        )
                    
                    agent_id = f"auto-{uuid.uuid4().hex[:12]}"
                    r = AgentSlotRecord(
                        agent_id=agent_id,
                        identity_source="auto_prefix",
                        explicit_lease=False,
                        created_at=now,
                        last_active_at=now,
                        ttl_s=self._idle_ttl_s,
                        in_flight=0,
                        active_slot_ids=[],
                        turns=0,
                        context_tokens=0,
                        cached_tokens=0,
                        cache_tier="unknown",
                        ram_restores=0,
                        ssd_restores=0,
                        release_on_finish=False,
                        prefix_hashes=list(prefix_hashes) if prefix_hashes else [],
                        min_prefix_len=min_prefix_len,
                        metadata={},
                    )
                    self._records[agent_id] = r
            
            # Update the matched/created record
            r.in_flight += 1
            r.turns += 1
            r.last_active_at = now
            
            if prompt_tokens > 0:
                r.context_tokens = int(prompt_tokens)
            
            if release_on_finish:
                r.release_on_finish = True
            
            if slot_id is not None and slot_id not in r.active_slot_ids:
                r.active_slot_ids.append(slot_id)
            
            return r.agent_id

    def attach_slot(self, agent_id: str, slot_id: int | None) -> None:
        """Attach a slot ID to an agent record."""
        with self._lock:
            if agent_id in self._records and slot_id is not None:
                r = self._records[agent_id]
                if slot_id not in r.active_slot_ids:
                    r.active_slot_ids.append(slot_id)

    def get_agent_context_tokens(self, agent_id: str | None) -> int:
        """Return the last recorded context token count for an agent (0 if unknown/cold)."""
        if not agent_id:
            return 0
        with self._lock:
            r = self._records.get(agent_id)
            return int(r.context_tokens) if r is not None else 0

    def finish_request(
        self,
        agent_id: str,
        *,
        slot_id: int | None = None,
        prompt_tokens: int | None = None,
        decoded_tokens: int = 0,
        cached_tokens: int | None = None,
        ram_restored: bool = False,
        ssd_restored: bool = False,
        release: bool = False,
    ) -> None:
        """Finish a request and update agent state.
        
        Optionally delete the record if release is requested and no requests are in flight.
        """
        with self._lock:
            now = self._clock()
            
            if agent_id not in self._records:
                return
            
            r = self._records[agent_id]
            
            # Decrement in-flight count
            r.in_flight = max(0, r.in_flight - 1)
            
            if slot_id is not None and slot_id in r.active_slot_ids:
                r.active_slot_ids.remove(slot_id)
            
            r.last_active_at = now
            
            if prompt_tokens is not None:
                r.context_tokens = max(0, int(prompt_tokens) + max(0, int(decoded_tokens)))
            
            if cached_tokens is not None:
                r.cached_tokens = max(0, int(cached_tokens))
            
            # Update cache tier based on restore status
            if ssd_restored:
                r.cache_tier = "ssd"
                r.ssd_restores += 1
            elif ram_restored:
                r.cache_tier = "ram"
                r.ram_restores += 1
            elif cached_tokens is not None and cached_tokens > 0:
                r.cache_tier = "vram"
            elif cached_tokens == 0:
                r.cache_tier = "cold"
            
            # Release if requested and no requests in flight
            if r.in_flight == 0 and (release or r.release_on_finish):
                if r.identity_source == "ephemeral":
                    self._ephemeral_auto_released_total += 1
                del self._records[agent_id]

    def release_warm(
        self,
        *,
        include_explicit: bool = True,
        include_processing: bool = False,
    ) -> dict[str, Any]:
        """Bulk-release warm (idle) agent slots.

        When include_processing is True, in-flight agents are marked for deferred
        release upon completion instead of deleted immediately.
        """
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            released_ids: list[str] = []
            deferred_ids: list[str] = []
            for agent_id, r in list(self._records.items()):
                if not include_explicit and r.explicit_lease:
                    continue
                if r.in_flight == 0:
                    del self._records[agent_id]
                    released_ids.append(agent_id)
                elif include_processing:
                    r.release_on_finish = True
                    deferred_ids.append(agent_id)
            return {
                "released_count": len(released_ids),
                "deferred_count": len(deferred_ids),
                "released_agent_ids": released_ids,
                "deferred_agent_ids": deferred_ids,
            }

    def release(self, agent_id: str) -> tuple[bool, bool]:
        """Release an agent slot.

        Returns (found, deferred):
        - (False, False) if agent not found
        - (True, True) if agent was in-flight (marked for deferred release on finish)
        - (True, False) if agent was warm and immediately deleted
        """
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            
            if agent_id not in self._records:
                return (False, False)
            
            r = self._records[agent_id]
            
            if r.in_flight > 0:
                r.release_on_finish = True
                return (True, True)
            else:
                del self._records[agent_id]
                return (True, False)

    def summary(self) -> dict[str, Any]:
        """Get summary statistics for all agent slots."""
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            return self._summary_locked(now)

    def records_snapshot(self) -> list[dict[str, Any]]:
        """Return serialized records for all active and warm agents."""
        return self.snapshot()["agents"]

    def snapshot(self) -> dict[str, Any]:
        """Get complete snapshot of all agent slots and their state."""
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now)
            
            # Sort records: processing first, then by last_active_at descending
            sorted_records = sorted(
                self._records.values(),
                key=lambda r: (r.in_flight > 0, r.last_active_at),
                reverse=True,
            )
            
            return {
                "agent_slots": self._summary_locked(now),
                "agents": [self._serialize_locked(r, now) for r in sorted_records],
            }