"""Tests for memory_tree.trees.hotness — HotnessTracker."""

import math
import sqlite3
from unittest.mock import patch

import pytest

from memory_tree.db import init_db
from memory_tree.config import (
    HOTNESS_THRESHOLD,
    HOTNESS_PRUNE_THRESHOLD,
    HOTNESS_MAX_ENTITIES,
    HOTNESS_AGING_MONTH_FACTOR,
)
from memory_tree.trees.hotness import HotnessTracker


@pytest.fixture
def db_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    init_db(conn)
    yield conn
    conn.close()


def _insert_chunk(conn, chunk_id, source_id="source::test"):
    conn.execute(
        """INSERT OR IGNORE INTO sources
           (source_id, source_type, title, ingested_at)
           VALUES (?, 'test', 'Test Source', datetime('now'))""",
        (source_id,),
    )
    conn.execute(
        """INSERT OR IGNORE INTO chunks
           (chunk_id, source_id, seq_index, content, canonicalized,
            token_count, score_fast, language, created_at)
           VALUES (?, ?, 0, ?, ?, 10, 0.5, 'en', datetime('now'))""",
        (chunk_id, source_id, f"Content for {chunk_id}", f"Content for {chunk_id}"),
    )
    conn.commit()


class TestHotnessTracker:
    def test_record_mention_new(self, db_conn):
        """record_mention creates a new entity, returns EntityResult with correct fields."""
        _insert_chunk(db_conn, "chunk::001")
        tracker = HotnessTracker(db_conn)
        result = tracker.record_mention("Alice", "person", 0.8, "chunk::001")

        assert result.entity_id > 0
        assert result.entity_name == "Alice"
        # person weight = 1.5, hotness = 0.8 * 1.5 = 1.2
        assert result.hotness == pytest.approx(1.2)
        # 1.2 >= 0.5 → level 1
        assert result.level == 1
        # 1.2 < 2.0 → not hot
        assert result.is_hot is False

    def test_record_mention_existing(self, db_conn):
        """Subsequent mentions increment count and hotness."""
        _insert_chunk(db_conn, "chunk::001")
        _insert_chunk(db_conn, "chunk::002")
        tracker = HotnessTracker(db_conn)

        result1 = tracker.record_mention("Bob", "person", 1.0, "chunk::001")
        result2 = tracker.record_mention("Bob", "person", 1.0, "chunk::002")

        assert result2.entity_id == result1.entity_id
        # 1.5 + 1.5 = 3.0
        assert result2.hotness == pytest.approx(3.0)
        # 3.0 >= 2.0 → level 2
        assert result2.level == 2

    def test_record_mention_type_weight(self, db_conn):
        """Person gets higher hotness than place for same confidence."""
        _insert_chunk(db_conn, "chunk::001")
        _insert_chunk(db_conn, "chunk::002")
        tracker = HotnessTracker(db_conn)

        r_person = tracker.record_mention("Charlie", "person", 1.0, "chunk::001")
        r_place = tracker.record_mention("London", "place", 1.0, "chunk::002")

        # person: 1.0 * 1.5 = 1.5; place: 1.0 * 0.6 = 0.6
        assert r_person.hotness > r_place.hotness
        assert r_person.hotness == pytest.approx(1.5)
        assert r_place.hotness == pytest.approx(0.6)

    def test_level_computation(self, db_conn):
        """hotness >= 2.0 → level 2, >= 0.5 → level 1, else level 0."""
        _insert_chunk(db_conn, "chunk::l2_1")
        _insert_chunk(db_conn, "chunk::l2_2")
        _insert_chunk(db_conn, "chunk::l1")
        _insert_chunk(db_conn, "chunk::l0")
        tracker = HotnessTracker(db_conn)

        # Level 2: two mentions → 1.0 + 1.0 = 2.0
        tracker.record_mention("Alpha", "topic", 1.0, "chunk::l2_1")
        tracker.record_mention("Alpha", "topic", 1.0, "chunk::l2_2")
        # Level 1: 0.6 * 1.0 = 0.6
        tracker.record_mention("Beta", "topic", 0.6, "chunk::l1")
        # Level 0: 0.3 * 1.0 = 0.3
        tracker.record_mention("Gamma", "topic", 0.3, "chunk::l0")

        assert tracker.get_entity("Alpha").level == 2
        assert tracker.get_entity("Beta").level == 1
        assert tracker.get_entity("Gamma").level == 0

    def test_decay_all(self, db_conn):
        """Decay reduces hotness scores."""
        _insert_chunk(db_conn, "chunk::001")
        tracker = HotnessTracker(db_conn)
        tracker.record_mention("DecayTest", "topic", 1.0, "chunk::001")

        # Before decay
        entity = tracker.get_entity("DecayTest")
        assert entity.hotness_score == pytest.approx(1.0)

        # After single decay
        pruned = tracker.decay_all()
        entity_after = tracker.get_entity("DecayTest")

        # Decay factor = 0.5^(1/24) ≈ 0.9715, hotness ≈ 0.9715
        assert entity_after.hotness_score < 1.0
        assert entity_after.hotness_score > 0.0
        assert pruned == 0  # Not below prune threshold (0.01)

    def test_prune_below_threshold(self, db_conn):
        """Entities below HOTNESS_PRUNE_THRESHOLD (0.01) are removed after decay."""
        _insert_chunk(db_conn, "chunk::001")
        _insert_chunk(db_conn, "chunk::002")
        tracker = HotnessTracker(db_conn)

        # Record entity with modest hotness (0.2)
        tracker.record_mention("PruneMe", "topic", 0.2, "chunk::001")
        assert tracker.get_entity("PruneMe") is not None

        # Apply decay many times to push below prune threshold
        for _ in range(200):
            tracker.decay_all()

        # Entity should be pruned
        assert tracker.get_entity("PruneMe") is None

    def test_get_hot_entities(self, db_conn):
        """Only entities at or above min_level returned."""
        _insert_chunk(db_conn, "chunk::001")
        _insert_chunk(db_conn, "chunk::002")
        _insert_chunk(db_conn, "chunk::003")
        tracker = HotnessTracker(db_conn)

        tracker.record_mention("HotOne", "person", 2.0, "chunk::001")  # level 2 (3.0)
        tracker.record_mention("WarmOne", "topic", 0.6, "chunk::002")  # level 1 (0.6)
        tracker.record_mention("ColdOne", "topic", 0.2, "chunk::003")  # level 0 (0.2)

        hot_only = tracker.get_hot_entities(min_level=2)
        assert len(hot_only) == 1
        assert hot_only[0].entity_name == "HotOne"

        warm_and_up = tracker.get_hot_entities(min_level=1)
        assert len(warm_and_up) == 2
        names = {e.entity_name for e in warm_and_up}
        assert names == {"HotOne", "WarmOne"}

    def test_get_entity(self, db_conn):
        """Lookup by name returns correct EntityInfo."""
        _insert_chunk(db_conn, "chunk::001")
        tracker = HotnessTracker(db_conn)
        tracker.record_mention("LookupTest", "project", 0.75, "chunk::001")

        entity = tracker.get_entity("LookupTest")
        assert entity is not None
        assert entity.entity_name == "LookupTest"
        assert entity.entity_type == "project"
        assert entity.mention_count == 1
        # project weight = 1.3, hotness = 0.75 * 1.3 = 0.975
        assert entity.hotness_score == pytest.approx(0.975)
        assert entity.level == 1  # >= 0.5
        assert entity.is_topic_built is False
        assert entity.entity_id > 0
        assert entity.first_seen is not None
        assert entity.last_mentioned is not None

        # Nonexistent
        assert tracker.get_entity("Nonexistent") is None

    def test_get_chunks_for_entity(self, db_conn):
        """Join across chunks, chunk_entities, and entities tables works."""
        _insert_chunk(db_conn, "chunk::101")
        # Use different seq_index to avoid UNIQUE(source_id, seq_index) collision
        db_conn.execute(
            """INSERT OR IGNORE INTO chunks
               (chunk_id, source_id, seq_index, content, canonicalized,
                token_count, score_fast, language, created_at)
               VALUES (?, 'source::test', 1, ?, ?, 10, 0.5, 'en', datetime('now'))""",
            ("chunk::102", "Content for chunk::102", "Content for chunk::102"),
        )
        db_conn.commit()
        tracker = HotnessTracker(db_conn)

        tracker.record_mention("JoinTest", "topic", 1.0, "chunk::101")
        tracker.record_mention("JoinTest", "topic", 0.5, "chunk::102")

        chunks = tracker.get_chunks_for_entity("JoinTest")
        assert len(chunks) == 2
        chunk_ids = {c["chunk_id"] for c in chunks}
        assert chunk_ids == {"chunk::101", "chunk::102"}
        for c in chunks:
            assert "content" in c
            assert "score_fast" in c
            assert "confidence" in c

    def test_max_hot_entities_eviction(self, db_conn):
        """When count of warm/hot entities exceeds MAX_HOT_ENTITIES (20),
        the lowest-hotness level-0 entities are evicted."""
        tracker = HotnessTracker(db_conn)

        # Create 20 entities at level 1 (hotness >= 0.5 via confidence=0.5, type=topic)
        for i in range(20):
            chunk_id = f"chunk::evict_{i:03d}"
            _insert_chunk(db_conn, chunk_id)
            tracker.record_mention(f"Stable{i}", "topic", 0.5, chunk_id)

        # Create 1 entity at level 0 (low confidence → low hotness)
        _insert_chunk(db_conn, "chunk::evict_low")
        tracker.record_mention("EvictionTarget", "topic", 0.1, "chunk::evict_low")
        assert tracker.get_entity("EvictionTarget") is not None

        # Create 1 more entity at level 1 → now 21 > MAX_HOT_ENTITIES (20)
        _insert_chunk(db_conn, "chunk::evict_trigger")
        tracker.record_mention("Trigger", "topic", 0.5, "chunk::evict_trigger")

        # The level-0 entity should have been evicted
        assert tracker.get_entity("EvictionTarget") is None
        # All level-1 entities remain
        assert tracker.get_entity("Trigger") is not None
        assert tracker.get_entity("Stable0") is not None

    def test_get_all_entities(self, db_conn):
        """Returns all entities sorted by hotness descending."""
        _insert_chunk(db_conn, "chunk::001")
        _insert_chunk(db_conn, "chunk::002")
        _insert_chunk(db_conn, "chunk::003")
        tracker = HotnessTracker(db_conn)

        # ZLow: topic, 0.3 → 0.3
        tracker.record_mention("ZLow", "topic", 0.3, "chunk::001")
        # AHigh: person, 1.5 → 1.5 * 1.5 = 2.25
        tracker.record_mention("AHigh", "person", 1.5, "chunk::002")
        # MMid: topic, 1.0 → 1.0
        tracker.record_mention("MMid", "topic", 1.0, "chunk::003")

        all_entities = tracker.get_all_entities()
        assert len(all_entities) == 3
        # Sorted by hotness descending
        assert all_entities[0].entity_name == "AHigh"
        assert all_entities[1].entity_name == "MMid"
        assert all_entities[2].entity_name == "ZLow"

    # ── New tests: Fibonacci decay ──────────────────────────────────────────────

    def test_fibonacci_decay_same_session(self, db_conn):
        """Same entity mentioned 5 times gets decreasing hotness increments.

        Fibonacci sequence [1, 1, 2, 3, 5, 8, …] as decay denominators:
          count=0 (1st): 1/1 = 1.0
          count=1 (2nd): 1/1 = 1.0
          count=2 (3rd): 1/2 = 0.5
          count=3 (4th): 1/3 ≈ 0.333
          count=4 (5th): 1/5 = 0.2
        """
        for i in range(5):
            _insert_chunk(db_conn, f"chunk::fib_{i}")
        tracker = HotnessTracker(db_conn)

        # Record entity (topic, confidence=1.0 → weight=1.0 per mention)
        hotnesses = []
        for i in range(5):
            result = tracker.record_mention(
                "FibonacciEntity", "topic", 1.0, f"chunk::fib_{i}"
            )
            hotnesses.append(result.hotness)

        # Expected cumulative hotness after each mention:
        # 1st: 1.0
        # 2nd: 1.0 + 1.0 = 2.0
        # 3rd: 2.0 + 0.5 = 2.5
        # 4th: 2.5 + 0.333 = 2.833
        # 5th: 2.833 + 0.2 = 3.033
        expected = [1.0, 2.0, 2.5, 2.833333333333333, 3.033333333333333]
        for actual, exp in zip(hotnesses, expected):
            assert actual == pytest.approx(exp, rel=1e-5)

        # Verify diminishing increments
        increments = [
            hotnesses[0],
            hotnesses[1] - hotnesses[0],
            hotnesses[2] - hotnesses[1],
            hotnesses[3] - hotnesses[2],
            hotnesses[4] - hotnesses[3],
        ]
        assert increments[0] == pytest.approx(1.0)
        assert increments[1] == pytest.approx(1.0)
        assert increments[2] == pytest.approx(0.5)
        assert increments[3] == pytest.approx(1.0 / 3.0)
        assert increments[4] == pytest.approx(0.2)

    def test_session_reset_next_day(self, db_conn):
        """Session counter resets next day — first mention of new day gets full weight."""
        for i in range(5):
            _insert_chunk(db_conn, f"chunk::sr_{i}")
        tracker = HotnessTracker(db_conn)

        # Day 1: record 3 mentions → Fibonacci decay for 3rd mention
        with patch(
            "memory_tree.trees.hotness.now_utc",
            return_value="2026-01-15 10:00:00",
        ):
            r1 = tracker.record_mention("SessionReset", "topic", 1.0, "chunk::sr_0")
            r2 = tracker.record_mention("SessionReset", "topic", 1.0, "chunk::sr_1")
            r3 = tracker.record_mention("SessionReset", "topic", 1.0, "chunk::sr_2")

        # Day 1: 3rd mention gets 0.5 multiplier
        inc3 = r3.hotness - r2.hotness
        assert inc3 == pytest.approx(0.5)

        # Day 2: first mention should get full weight (1.0)
        with patch(
            "memory_tree.trees.hotness.now_utc",
            return_value="2026-01-16 10:00:00",
        ):
            r4 = tracker.record_mention(
                "SessionReset", "topic", 1.0, "chunk::sr_3"
            )

        inc4 = r4.hotness - r3.hotness
        assert inc4 == pytest.approx(1.0)  # Full weight — new session

        # Day 2: second mention also gets full weight (still within session)
        with patch(
            "memory_tree.trees.hotness.now_utc",
            return_value="2026-01-16 10:00:00",
        ):
            r5 = tracker.record_mention(
                "SessionReset", "topic", 1.0, "chunk::sr_4"
            )

        inc5 = r5.hotness - r4.hotness
        # Day 2, 2nd mention → FIB[1]=1 → 1/1 = 1.0
        assert inc5 == pytest.approx(1.0)

    # ── New tests: logarithmic aging ────────────────────────────────────────────

    def test_logarithmic_aging(self, db_conn):
        """Entity mentioned 10 days ago gets lower aging factor."""
        _insert_chunk(db_conn, "chunk::aging_1")
        tracker = HotnessTracker(db_conn)
        tracker.record_mention("OldEntity", "topic", 1.0, "chunk::aging_1")

        # Manually set last_mentioned to 10 days ago
        db_conn.execute(
            """UPDATE entities SET last_mentioned =
               datetime('now', '-10 days') WHERE entity_name = 'OldEntity'"""
        )
        db_conn.commit()

        # Compute expected aging factor for ~10 days
        # 7d+ branch: factor = 1.0 / (1.0 + 0.5 * log(1 + days))
        days = 10.0
        expected_factor = 1.0 / (1.0 + HOTNESS_AGING_MONTH_FACTOR * math.log(1.0 + days))

        factor = tracker._get_aging_factor("OldEntity")
        assert factor == pytest.approx(expected_factor, rel=1e-5)
        assert factor < 1.0

    def test_combined_fibonacci_and_aging(self, db_conn):
        """Both Fibonacci decay AND logarithmic aging applied to record_mention."""
        _insert_chunk(db_conn, "chunk::comb_0")
        _insert_chunk(db_conn, "chunk::comb_1")
        _insert_chunk(db_conn, "chunk::comb_2")
        _insert_chunk(db_conn, "chunk::comb_3")
        tracker = HotnessTracker(db_conn)

        # Record 3 mentions in one session (day 1)
        with patch(
            "memory_tree.trees.hotness.now_utc",
            return_value="2026-01-15 10:00:00",
        ):
            r1 = tracker.record_mention("Combined", "topic", 1.0, "chunk::comb_0")
            r2 = tracker.record_mention("Combined", "topic", 1.0, "chunk::comb_1")
            r3 = tracker.record_mention("Combined", "topic", 1.0, "chunk::comb_2")

        # Hotness after day 1: 1.0 + 1.0 + 0.5 = 2.5
        assert r3.hotness == pytest.approx(2.5)

        # Manually set last_mentioned to 10 days ago (simulating a gap)
        db_conn.execute(
            """UPDATE entities SET last_mentioned =
               '2026-01-05 10:00:00' WHERE entity_name = 'Combined'"""
        )
        db_conn.commit()

        # Record 4th mention on day 2 — both Fibonacci AND aging apply
        with patch(
            "memory_tree.trees.hotness.now_utc",
            return_value="2026-01-16 10:00:00",
        ):
            r4 = tracker.record_mention("Combined", "topic", 1.0, "chunk::comb_3")

        # After 3 mentions on day 1, chunk_entities has 3 entries for 2026-01-15
        # Day 2 is a new session → 0 mentions today → multiplier = 1/FIB[0] = 1.0
        # Aging factor for ~11 days since 2026-01-05: 1/(1 + 0.5*log(12))
        days = 11.0
        expected_aging = 1.0 / (1.0 + HOTNESS_AGING_MONTH_FACTOR * math.log(1.0 + days))

        inc4 = r4.hotness - r3.hotness
        # Session multiplier = 1.0 (new day, first mention)
        # Increment = 1.0 * 1.0 * expected_aging
        assert inc4 == pytest.approx(1.0 * 1.0 * expected_aging, rel=1e-5)
