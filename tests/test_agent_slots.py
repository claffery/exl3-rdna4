"""Comprehensive tests for exl3_rdna4.agent_slots module."""

import unittest
from unittest.mock import patch
from exl3_rdna4.agent_slots import (
    AgentSlotTracker,
    AgentSlotsFullError,
    chat_prefix_hashes,
    detect_ephemeral_task,
    extract_explicit_agent_id,
    extract_release_flag,
    text_prefix_hashes,
)


class FakeClock:
    """Fake monotonic clock for testing."""
    
    def __init__(self, start_time: float = 0.0):
        self._time = start_time
    
    def now(self) -> float:
        return self._time
    
    def advance(self, seconds: float) -> None:
        self._time += seconds
    
    def __call__(self) -> float:
        return self._time


class TestExplicitExtraction(unittest.TestCase):
    """Test explicit header/body extraction priority."""
    
    def test_header_x_agent_id_priority(self):
        """X-Agent-Id header has highest priority."""
        headers = {"X-Agent-Id": "agent-123", "X-Session-Id": "session-456"}
        body = {"agent_id": "body-agent", "session_id": "body-session"}
        
        agent_id, source = extract_explicit_agent_id(headers, body)
        self.assertEqual(agent_id, "agent-123")
        self.assertEqual(source, "header")
    
    def test_header_x_session_id_priority(self):
        """X-Session-Id header is second priority."""
        headers = {"X-Session-Id": "session-789"}
        body = {"agent_id": "body-agent"}
        
        agent_id, source = extract_explicit_agent_id(headers, body)
        self.assertEqual(agent_id, "session-789")
        self.assertEqual(source, "header")
    
    def test_body_agent_id_priority(self):
        """body['agent_id'] is third priority."""
        headers = {}
        body = {"agent_id": "agent-abc", "session_id": "session-xyz"}
        
        agent_id, source = extract_explicit_agent_id(headers, body)
        self.assertEqual(agent_id, "agent-abc")
        self.assertEqual(source, "body")
    
    def test_body_session_id_priority(self):
        """body['session_id'] is fourth priority."""
        headers = {}
        body = {"session_id": "session-def"}
        
        agent_id, source = extract_explicit_agent_id(headers, body)
        self.assertEqual(agent_id, "session-def")
        self.assertEqual(source, "body")
    
    def test_body_user_priority(self):
        """body['user'] is fifth priority."""
        headers = {}
        body = {"user": "user-123"}
        
        agent_id, source = extract_explicit_agent_id(headers, body)
        self.assertEqual(agent_id, "user-123")
        self.assertEqual(source, "body")
    
    def test_whitespace_stripping(self):
        """Whitespace should be stripped from values."""
        headers = {"X-Agent-Id": "  agent-123  "}
        agent_id, source = extract_explicit_agent_id(headers, None)
        self.assertEqual(agent_id, "agent-123")
        self.assertEqual(source, "header")
    
    def test_empty_string_fallback(self):
        """Empty strings should fall back to next source."""
        headers = {"X-Agent-Id": "", "X-Session-Id": "session-fallback"}
        agent_id, source = extract_explicit_agent_id(headers, None)
        self.assertEqual(agent_id, "session-fallback")
        self.assertEqual(source, "header")
    
    def test_none_headers_body(self):
        """None headers and body should return (None, None)."""
        agent_id, source = extract_explicit_agent_id(None, None)
        self.assertIsNone(agent_id)
        self.assertIsNone(source)
    
    def test_128_char_cap(self):
        """Agent IDs should be capped at 128 characters."""
        long_id = "a" * 200
        headers = {"X-Agent-Id": long_id}
        agent_id, source = extract_explicit_agent_id(headers, None)
        self.assertEqual(len(agent_id), 128)
        self.assertEqual(agent_id, "a" * 128)
    
    def test_extract_release_flag_header(self):
        """Test extract_release_flag with X-Agent-Release header."""
        headers = {"X-Agent-Release": "true"}
        self.assertTrue(extract_release_flag(headers, None))
        
        headers = {"X-Agent-Release": "1"}
        self.assertTrue(extract_release_flag(headers, None))
        
        headers = {"X-Agent-Release": "yes"}
        self.assertTrue(extract_release_flag(headers, None))
        
        headers = {"X-Agent-Release": "false"}
        self.assertFalse(extract_release_flag(headers, None))
    
    def test_extract_release_flag_body(self):
        """Test extract_release_flag with body release_agent."""
        body = {"release_agent": True}
        self.assertTrue(extract_release_flag(None, body))
        
        body = {"release_agent": False}
        self.assertFalse(extract_release_flag(None, body))
    
    def test_extract_release_flag_case_insensitive(self):
        """Test case-insensitive header values."""
        headers = {"X-Agent-Release": "TRUE"}
        self.assertTrue(extract_release_flag(headers, None))
        
        headers = {"X-Agent-Release": "Yes"}
        self.assertTrue(extract_release_flag(headers, None))


class TestMultiTurnLifecycle(unittest.TestCase):
    """Test multi-turn lifecycle and TTL behavior."""
    
    def test_basic_lifecycle(self):
        """Test basic begin -> finish -> reuse lifecycle."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        # First turn
        agent_id = tracker.begin_request(explicit_id="agent-1")
        self.assertEqual(tracker._records[agent_id].in_flight, 1)
        self.assertEqual(tracker._records[agent_id].turns, 1)
        
        # Finish first turn
        tracker.finish_request(agent_id, prompt_tokens=100)
        self.assertEqual(tracker._records[agent_id].in_flight, 0)
        
        # Second turn - should reuse same slot
        agent_id2 = tracker.begin_request(explicit_id="agent-1")
        self.assertEqual(agent_id2, agent_id)
        self.assertEqual(tracker._records[agent_id].turns, 2)
    
    def test_never_expires_while_in_flight(self):
        """Agent should never expire while in_flight > 0."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=5.0, clock=clock)
        
        agent_id = tracker.begin_request(explicit_id="agent-1")
        
        # Advance time beyond TTL
        clock.advance(10.0)
        
        # Should still exist because in_flight > 0
        self.assertIn(agent_id, tracker._records)
        self.assertEqual(tracker._records[agent_id].in_flight, 1)
    
    def test_expires_after_idle_ttl(self):
        """Agent should expire after idle TTL elapses."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=5.0, clock=clock)
        
        agent_id = tracker.begin_request(explicit_id="agent-1")
        tracker.finish_request(agent_id)
        
        # Advance time beyond TTL
        clock.advance(6.0)
        
        # Trigger a summary call to force expiration check
        tracker.summary()
        
        # Should be expired
        self.assertNotIn(agent_id, tracker._records)
    
    def test_multiple_turns_accumulate(self):
        """Multiple turns should accumulate on same slot."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        agent_id = tracker.begin_request(explicit_id="agent-1")
        tracker.finish_request(agent_id, prompt_tokens=100)
        
        agent_id = tracker.begin_request(explicit_id="agent-1")
        tracker.finish_request(agent_id, prompt_tokens=150)
        
        agent_id = tracker.begin_request(explicit_id="agent-1")
        tracker.finish_request(agent_id, prompt_tokens=200)
        
        self.assertEqual(tracker._records[agent_id].turns, 3)
        self.assertEqual(tracker._records[agent_id].context_tokens, 200)


class TestImplicitPrefixMatching(unittest.TestCase):
    """Test implicit prefix matching for auto-created slots."""
    
    def test_twelve_subagents_distinct_slots(self):
        """12 subagents with shared system prompt should occupy 12 distinct slots."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=12, idle_ttl_s=100.0, clock=clock)
        
        # Same system prompt prefix for all
        system_hashes = ["sys-hash-1", "sys-hash-2"]
        
        agent_ids = set()
        for i in range(12):
            # Each has different first user message
            prefix_hashes = system_hashes + [f"user-msg-{i}"]
            agent_id = tracker.begin_request(
                prefix_hashes=prefix_hashes,
                min_prefix_len=3
            )
            agent_ids.add(agent_id)
        
        # Should have 12 distinct slots
        self.assertEqual(len(agent_ids), 12)
        self.assertEqual(len(tracker._records), 12)
    
    def test_multi_turn_continuations_reuse_slot(self):
        """Multi-turn continuations should reuse each agent's own slot."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=100.0, clock=clock)
        
        # First turn with system + user message (3 messages total)
        prefix_hashes = ["sys-1", "sys-2", "user-1"]
        agent_id = tracker.begin_request(prefix_hashes=prefix_hashes, min_prefix_len=3)
        tracker.finish_request(agent_id)
        
        # Second turn - append assistant + tool messages (5 messages total)
        prefix_hashes_extended = prefix_hashes + ["assistant-1", "tool-1"]
        agent_id2 = tracker.begin_request(
            prefix_hashes=prefix_hashes_extended,
            min_prefix_len=3  # Use same min_prefix_len
        )
        
        # Should reuse same slot
        self.assertEqual(agent_id, agent_id2)
        self.assertEqual(tracker._records[agent_id].turns, 2)
    
    def test_simultaneous_identaneous_requests_dont_collide(self):
        """Two simultaneous identical anonymous requests should not collide."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=100.0, clock=clock)
        
        prefix_hashes = ["sys-1", "sys-2"]
        
        # First request
        agent_id1 = tracker.begin_request(prefix_hashes=prefix_hashes, min_prefix_len=2)
        
        # Second request while first is in-flight
        agent_id2 = tracker.begin_request(prefix_hashes=prefix_hashes, min_prefix_len=2)
        
        # Should be different slots (implicit matching skips busy slots)
        self.assertNotEqual(agent_id1, agent_id2)
        self.assertEqual(len(tracker._records), 2)


class TestExplicitLeaseAPI(unittest.TestCase):
    """Test explicit lease API: acquire, release, refresh."""
    
    def test_acquire_creates_new_slot(self):
        """Acquire should create new slot."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        record, created_new = tracker.acquire("agent-1")
        self.assertTrue(created_new)
        self.assertEqual(record["agent_id"], "agent-1")
        self.assertEqual(record["state"], "warm")
    
    def test_acquire_refreshes_existing(self):
        """Acquire on existing agent should refresh it."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        tracker.acquire("agent-1")
        clock.advance(5.0)
        
        record, created_new = tracker.acquire("agent-1")
        self.assertFalse(created_new)
        self.assertEqual(record["agent_id"], "agent-1")
        self.assertEqual(record["idle_seconds"], 0.0)
    
    def test_release_immediate_when_warm(self):
        """Release should immediately delete warm agent."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        tracker.acquire("agent-1")
        existed, immediate = tracker.release("agent-1")
        
        self.assertTrue(existed)
        self.assertFalse(immediate)  # warm agent is immediately deleted
        self.assertNotIn("agent-1", tracker._records)
    
    def test_release_deferred_when_processing(self):
        """Release should defer when agent is in-flight."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        agent_id = tracker.begin_request(explicit_id="agent-1")
        
        existed, immediate = tracker.release("agent-1")
        
        self.assertTrue(existed)
        self.assertTrue(immediate)  # in-flight, marked for release on finish
        self.assertIn("agent-1", tracker._records)
        self.assertTrue(tracker._records["agent-1"].release_on_finish)


class TestReleaseOnFinish(unittest.TestCase):
    """Test X-Agent-Release / release_on_finish behavior."""
    
    def test_release_on_finish_immediate(self):
        """Agent with release_on_finish should be freed immediately on finish."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        agent_id = tracker.begin_request(
            explicit_id="agent-1",
            release_on_finish=True
        )
        
        tracker.finish_request(agent_id)
        
        # Should be deleted immediately
        self.assertNotIn(agent_id, tracker._records)
    
    def test_release_on_finish_with_header(self):
        """Test release_on_finish via header extraction."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        headers = {"X-Agent-Release": "1"}
        headers_dict = dict(headers)
        
        agent_id = tracker.begin_request(
            explicit_id="agent-1",
            release_on_finish=extract_release_flag(headers_dict, None)
        )
        
        tracker.finish_request(agent_id)
        
        # Should be deleted
        self.assertNotIn(agent_id, tracker._records)


class TestCacheTierTracking(unittest.TestCase):
    """Test cache tier tracking: cold, vram, ram, ssd."""
    
    def test_cold_cache_tier(self):
        """Test cold cache tier (cached_tokens == 0)."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        agent_id = tracker.begin_request(explicit_id="agent-1")
        tracker.finish_request(agent_id, cached_tokens=0)
        
        self.assertEqual(tracker._records[agent_id].cache_tier, "cold")
    
    def test_vram_cache_tier(self):
        """Test vram cache tier (cached_tokens > 0)."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        agent_id = tracker.begin_request(explicit_id="agent-1")
        tracker.finish_request(agent_id, cached_tokens=100)
        
        self.assertEqual(tracker._records[agent_id].cache_tier, "vram")
    
    def test_ram_cache_tier(self):
        """Test ram cache tier with ram_restored."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        agent_id = tracker.begin_request(explicit_id="agent-1")
        tracker.finish_request(agent_id, ram_restored=True)
        
        self.assertEqual(tracker._records[agent_id].cache_tier, "ram")
        self.assertEqual(tracker._records[agent_id].ram_restores, 1)
    
    def test_ssd_cache_tier(self):
        """Test ssd cache tier with ssd_restored."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        agent_id = tracker.begin_request(explicit_id="agent-1")
        tracker.finish_request(agent_id, ssd_restored=True)
        
        self.assertEqual(tracker._records[agent_id].cache_tier, "ssd")
        self.assertEqual(tracker._records[agent_id].ssd_restores, 1)
    
    def test_cache_tier_priority(self):
        """SSD should take priority over RAM, RAM over VRAM."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=5, idle_ttl_s=10.0, clock=clock)
        
        agent_id = tracker.begin_request(explicit_id="agent-1")
        tracker.finish_request(agent_id, cached_tokens=100, ram_restored=True, ssd_restored=True)
        
        # SSD takes priority
        self.assertEqual(tracker._records[agent_id].cache_tier, "ssd")


class TestReportOnlyMode(unittest.TestCase):
    """Test report-only mode (enforce=False)."""
    
    def test_oversubscription_allowed(self):
        """Report-only mode should allow oversubscription and report total=max_slots."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=3, idle_ttl_s=10.0, enforce=False, clock=clock)

        # Create more agents than max_slots; finish 3 so 2 are processing and 3 are warm
        for i in range(5):
            aid = tracker.begin_request(explicit_id=f"agent-{i}", prompt_tokens=1000)
            if i < 3:
                tracker.finish_request(aid, prompt_tokens=1000, decoded_tokens=200)

        summary = tracker.summary()

        self.assertEqual(summary["total"], 3)
        self.assertEqual(summary["occupied"], 5)
        self.assertEqual(summary["processing"], 2)
        self.assertEqual(summary["warm"], 3)
        self.assertEqual(summary["available"], 0)
        self.assertEqual(summary["oversubscribed"], 2)
        self.assertTrue(summary["is_full"])
        self.assertEqual(summary["warm_context_tokens_total"], 3600)
        self.assertEqual(summary["occupied_context_tokens_total"], 5600)

    def test_warm_agents_still_count_as_occupied_when_processing_is_zero(self):
        """Warm agents paused between turns must still occupy agent slots."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=12, idle_ttl_s=180.0, enforce=False, clock=clock)

        for i in range(12):
            aid = tracker.begin_request(explicit_id=f"subagent-{i}", prompt_tokens=4000)
            tracker.finish_request(aid, prompt_tokens=4000, decoded_tokens=100, ram_restored=(i >= 6))

        summary = tracker.summary()
        self.assertEqual(summary["total"], 12)
        self.assertEqual(summary["occupied"], 12)
        self.assertEqual(summary["processing"], 0)
        self.assertEqual(summary["warm"], 12)
        self.assertEqual(summary["available"], 0)
        self.assertTrue(summary["is_full"])
    
    def test_no_exception_in_report_only(self):
        """Report-only mode should not raise AgentSlotsFullError."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=2, idle_ttl_s=10.0, enforce=False, clock=clock)
        
        # Should not raise even when exceeding max_slots
        try:
            for i in range(10):
                tracker.begin_request(explicit_id=f"agent-{i}")
        except AgentSlotsFullError:
            self.fail("Report-only mode should not raise AgentSlotsFullError")


class TestEnforcedMode(unittest.TestCase):
    """Test enforced mode (enforce=True)."""
    
    def test_raises_when_full(self):
        """Enforced mode should raise AgentSlotsFullError when full."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=2, idle_ttl_s=10.0, enforce=True, clock=clock)
        
        tracker.begin_request(explicit_id="agent-1")
        tracker.begin_request(explicit_id="agent-2")
        
        with self.assertRaises(AgentSlotsFullError) as context:
            tracker.begin_request(explicit_id="agent-3")
        
        self.assertIn("All 2 agent slots are occupied", str(context.exception))
    
    def test_allows_occupied_agents_to_continue(self):
        """Enforced mode should allow already-occupied agents to continue."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=2, idle_ttl_s=10.0, enforce=True, clock=clock)
        
        agent_id1 = tracker.begin_request(explicit_id="agent-1")
        agent_id2 = tracker.begin_request(explicit_id="agent-2")
        
        # Should be able to continue existing agents
        agent_id1 = tracker.begin_request(explicit_id="agent-1")
        agent_id2 = tracker.begin_request(explicit_id="agent-2")
        
        self.assertEqual(tracker._records["agent-1"].turns, 2)
        self.assertEqual(tracker._records["agent-2"].turns, 2)
    
    def test_retry_after_clamping(self):
        """Test retry_after_s clamping to [1.0, 30.0]."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=2, idle_ttl_s=10.0, enforce=True, clock=clock)
        
        tracker.begin_request(explicit_id="agent-1")
        
        # Advance time close to TTL
        clock.advance(9.0)
        
        try:
            tracker.begin_request(explicit_id="agent-2")
            tracker.begin_request(explicit_id="agent-3")
        except AgentSlotsFullError as e:
            # retry_after should be clamped between 1.0 and 30.0
            self.assertGreaterEqual(e.retry_after_s, 1.0)
            self.assertLessEqual(e.retry_after_s, 30.0)
    
    def test_allows_warm_implicit_continuation_when_full(self):
        """Enforced mode should allow warm implicit agents to continue while rejecting new ones."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=2, idle_ttl_s=60.0, enforce=True, clock=clock)

        sys_msg = {"role": "system", "content": "Shared coding agent prompt"}
        m1 = [sys_msg, {"role": "user", "content": "Task 1"}]
        m2 = [sys_msg, {"role": "user", "content": "Task 2"}]
        m3 = [sys_msg, {"role": "user", "content": "Task 3"}]

        h1, min1 = chat_prefix_hashes(m1)
        h2, min2 = chat_prefix_hashes(m2)
        h3, min3 = chat_prefix_hashes(m3)

        aid1 = tracker.begin_request(prefix_hashes=h1, min_prefix_len=min1)
        tracker.finish_request(aid1)
        aid2 = tracker.begin_request(prefix_hashes=h2, min_prefix_len=min2)
        tracker.finish_request(aid2)

        # Both are warm (0 processing), yet 2/2 agent slots are full
        self.assertTrue(tracker.summary()["is_full"])
        self.assertEqual(tracker.summary()["processing"], 0)
        self.assertEqual(tracker.summary()["warm"], 2)

        # New agent 3 is rejected
        with self.assertRaises(AgentSlotsFullError):
            tracker.begin_request(prefix_hashes=h3, min_prefix_len=min3)

        # Agent 1 turn 2 continues seamlessly
        m1_t2 = m1 + [{"role": "assistant", "content": "calling tool"}, {"role": "tool", "content": "ok"}]
        h1_t2, min1_t2 = chat_prefix_hashes(m1_t2)
        aid1_t2 = tracker.begin_request(prefix_hashes=h1_t2, min_prefix_len=min1_t2)
        self.assertEqual(aid1_t2, aid1)
        self.assertEqual(tracker.summary()["occupied"], 2)

    def test_retry_after_when_all_processing(self):
        """retry_after should be 5.0 when all agents are processing."""
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=2, idle_ttl_s=10.0, enforce=True, clock=clock)
        
        tracker.begin_request(explicit_id="agent-1")
        tracker.begin_request(explicit_id="agent-2")
        
        try:
            tracker.begin_request(explicit_id="agent-3")
        except AgentSlotsFullError as e:
            # When all agents are processing, retry_after should be 5.0
            self.assertEqual(e.retry_after_s, 5.0)


class TestTextPrefixHashes(unittest.TestCase):
    """Test text_prefix_hashes function."""
    
    def test_empty_string(self):
        """Empty string should return empty hashes."""
        hashes, min_len = text_prefix_hashes("")
        self.assertEqual(hashes, [])
        self.assertEqual(min_len, 1)
    
    def test_string_input(self):
        """Test string input with 128-char chunks."""
        text = "a" * 200
        hashes, min_len = text_prefix_hashes(text)
        
        self.assertGreater(len(hashes), 0)
        self.assertEqual(min_len, 1)
        self.assertEqual(len(hashes[0]), 24)  # 24-char hash
    
    def test_list_of_ints(self):
        """Test list[int] input with 64-token chunks including vocab IDs > 255."""
        tokens = [100000 + i for i in range(130)]
        hashes, min_len = text_prefix_hashes(tokens)

        self.assertEqual(len(hashes), 3)
        self.assertEqual(min_len, 1)
        self.assertEqual(len(hashes[0]), 24)

    def test_case_insensitive_header_dict(self):
        """Lowercase header dict keys should work just like HTTPMessage."""
        aid, src = extract_explicit_agent_id({"x-agent-id": "lower-1"}, None)
        self.assertEqual((aid, src), ("lower-1", "header"))
        self.assertTrue(extract_release_flag({"x-agent-release": "yes"}, None))
    
    def test_list_of_strings(self):
        """Test list[str] input (should join and process as string)."""
        strings = ["hello", "world", "test"]
        hashes, min_len = text_prefix_hashes(strings)
        
        self.assertGreater(len(hashes), 0)
        self.assertEqual(min_len, 1)
        self.assertEqual(len(hashes[0]), 24)
    
    def test_string_chunking(self):
        """Test that strings are chunked into 128-char pieces."""
        text = "a" * 300  # Should create 3 chunks: 128, 128, 44
        hashes, min_len = text_prefix_hashes(text)
        
        # Should have 3 chunk hashes (128, 128, 44)
        self.assertEqual(len(hashes), 3)


class TestEphemeralTasksAndBulkRelease(unittest.TestCase):
    """Test stateless UI helper detection (Open WebUI) and bulk warm slot release."""

    def test_detects_openwebui_title_tags_followup_tasks(self):
        title_body = {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "### Task:\nGenerate a concise, 3-5 word title with an emoji "
                        "summarizing the chat history.\n### Output:\nJSON format: "
                        '{"title": "..."}\n<chat_history>\nUSER: hi\n</chat_history>'
                    ),
                }
            ],
            "stream": False,
        }
        tags_body = {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "### Task:\nGenerate 1-3 broad tags categorizing the main themes "
                        "of the chat history.\n<chat_history>\nUSER: hi\n</chat_history>"
                    ),
                }
            ],
            "stream": False,
        }
        followup_body = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "### Task:\nSuggest 3-5 relevant follow-up questions "
                                "based on the conversation.\n### Guidelines:\n..."
                            ),
                        }
                    ],
                }
            ],
            "stream": False,
        }
        self.assertEqual(detect_ephemeral_task(title_body), "openwebui_task")
        self.assertEqual(detect_ephemeral_task(tags_body), "openwebui_task")
        self.assertEqual(detect_ephemeral_task(followup_body), "openwebui_task")

    def test_detects_system_prompted_ui_helper(self):
        body = {
            "messages": [
                {"role": "system", "content": "Generate a concise title for this conversation."},
                {"role": "user", "content": "Explain ROCm SDMA queues."},
            ],
            "stream": False,
        }
        self.assertEqual(detect_ephemeral_task(body), "ui_helper_task")

    def test_does_not_flag_normal_chats_multiturn_or_tool_agents(self):
        normal_chat = {
            "messages": [{"role": "user", "content": "Explain how EXL3 quantization works."}],
            "stream": True,
        }
        multiturn = {
            "messages": [
                {"role": "user", "content": "### Task:\nGenerate a title\n<chat_history>...</chat_history>"},
                {"role": "assistant", "content": "Sure!"},
                {"role": "user", "content": "Make it shorter."},
            ],
            "stream": False,
        }
        tool_agent = {
            "messages": [
                {
                    "role": "user",
                    "content": "### Task:\nInspect repo\n### Guidelines:\nUse tools.\n<context>repo</context>",
                }
            ],
            "tools": [{"type": "function", "function": {"name": "read_file"}}],
            "stream": False,
        }
        self.assertIsNone(detect_ephemeral_task(normal_chat))
        self.assertIsNone(detect_ephemeral_task(multiturn))
        self.assertIsNone(detect_ephemeral_task(tool_agent))

    def test_extract_ephemeral_header_and_body_flags(self):
        self.assertTrue(extract_release_flag({"X-Agent-Ephemeral": "true"}, None))
        self.assertTrue(extract_release_flag(None, {"ephemeral": True}))
        self.assertFalse(extract_release_flag({"X-Agent-Ephemeral": "false"}, {"ephemeral": False}))

    def test_ephemeral_slot_auto_releases_and_never_hijacks_warm_chat(self):
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=4, idle_ttl_s=180.0, enforce=False, clock=clock)

        # Warm chat occupies 1 slot
        chat_h, min_len = chat_prefix_hashes([{"role": "user", "content": "hello"}])
        chat_id = tracker.begin_request(prefix_hashes=chat_h, min_prefix_len=min_len)
        tracker.finish_request(chat_id, prompt_tokens=12, decoded_tokens=20)
        self.assertEqual(tracker.summary()["occupied"], 1)

        # 3 ephemeral UI helper calls run and immediately auto-release
        for _ in range(3):
            eid = tracker.begin_request(
                prefix_hashes=chat_h,
                min_prefix_len=min_len,
                ephemeral_reason="openwebui_task",
            )
            self.assertNotEqual(eid, chat_id)
            self.assertTrue(eid.startswith("ephemeral-"))
            self.assertEqual(tracker.summary()["occupied"], 2)
            tracker.finish_request(eid, prompt_tokens=80, decoded_tokens=12)
            self.assertEqual(tracker.summary()["occupied"], 1)

        summary = tracker.summary()
        self.assertEqual(summary["occupied"], 1)
        self.assertEqual(summary["warm"], 1)
        self.assertEqual(summary["ephemeral_auto_released_total"], 3)
        self.assertIn(chat_id, tracker._records)

    def test_release_warm_bulk_cleanup(self):
        clock = FakeClock()
        tracker = AgentSlotTracker(max_slots=6, idle_ttl_s=180.0, clock=clock)

        exp_warm = tracker.begin_request(explicit_id="exp-warm")
        tracker.finish_request(exp_warm)
        exp_busy = tracker.begin_request(explicit_id="exp-busy")

        h1, m1 = chat_prefix_hashes([{"role": "user", "content": "chat 1"}])
        imp_warm = tracker.begin_request(prefix_hashes=h1, min_prefix_len=m1)
        tracker.finish_request(imp_warm)

        # Implicit-only warm cleanup leaves explicit warm + busy intact
        res1 = tracker.release_warm(include_explicit=False, include_processing=False)
        self.assertEqual(res1["released_count"], 1)
        self.assertEqual(res1["released_agent_ids"], [imp_warm])
        self.assertIn(exp_warm, tracker._records)
        self.assertIn(exp_busy, tracker._records)

        # Full warm + deferred processing cleanup
        res2 = tracker.release_warm(include_explicit=True, include_processing=True)
        self.assertEqual(res2["released_count"], 1)
        self.assertEqual(res2["deferred_count"], 1)
        self.assertNotIn(exp_warm, tracker._records)
        self.assertTrue(tracker._records[exp_busy].release_on_finish)
        tracker.finish_request(exp_busy)
        self.assertEqual(tracker.summary()["occupied"], 0)


if __name__ == "__main__":
    unittest.main()