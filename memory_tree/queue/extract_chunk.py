"""Entity extraction job handler — extracts entities from chunk content.

Handles 'extract_chunk' jobs in the memory tree worker pool.
Extracts named entities from each chunk via LLM (primary) or regex fallback,
records mentions in the HotnessTracker, and triggers TopicTree building
for entities that become hot.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from typing import NamedTuple

from memory_tree.config import ENTITY_EXTRACTION_MODEL, ENTITY_BATCH_SIZE
from memory_tree.queue.job import Job
from memory_tree.trees.hotness import HotnessTracker
from memory_tree.trees.topic import TopicTree
from memory_tree.utils.llm import call_llm

logger = logging.getLogger(__name__)


class EntityCandidate(NamedTuple):
    """A candidate entity extracted from text.

    Attributes:
        name: Entity name (canonical form).
        type: Entity type ('person','project','topic','concept','place').
        confidence: Extraction confidence (0.0-1.0).
    """
    name: str
    type: str
    confidence: float


def handle_extract_chunk(
    job: Job,
    conn: sqlite3.Connection,
    tracker: HotnessTracker | None = None,
) -> bool:
    """Handle an extract_chunk job.

    Workflow:
    1. Load the chunk from the job payload.
    2. Extract entities via LLM (with regex fallback).
    3. For each entity:
       - tracker.record_mention(entity)
       - If entity becomes hot (level>=2) and topic not built
         → TopicTree.build(entity, conn)
         → enqueue topic_route job
    4. Update the leaf state.

    Args:
        job: The extract_chunk job instance.
        conn: Database connection.
        tracker: Optional HotnessTracker instance (created if None).

    Returns:
        True if processing succeeded.
    """
    payload = job.payload_dict
    chunk_id = payload.get("chunk_id")
    source_id = payload.get("source_id")

    if not chunk_id:
        logger.error("Extract chunk job %d has no chunk_id", job.job_id)
        return False

    # Load chunk content
    chunk_row = conn.execute(
        "SELECT content FROM chunks WHERE chunk_id = ?", (chunk_id,)
    ).fetchone()
    if chunk_row is None:
        logger.error(
            "Extract chunk job %d: chunk %s not found",
            job.job_id, chunk_id,
        )
        return False

    content = chunk_row["content"]
    if not content or not content.strip():
        logger.warning(
            "Extract chunk job %d: chunk %s has empty content",
            job.job_id, chunk_id,
        )
        return True  # Not an error — just nothing to extract

    # Create tracker if needed
    if tracker is None:
        tracker = HotnessTracker(conn)

    # Extract entities
    entities = extract_entities_from_text(content)

    if not entities:
        logger.debug(
            "Extract chunk job %d: no entities found in chunk %s",
            job.job_id, chunk_id,
        )
        return True

    logger.info(
        "Extract chunk job %d: found %d entities in chunk %s",
        job.job_id, len(entities), chunk_id,
    )

    # Record each entity
    for entity in entities:
        result = tracker.record_mention(
            entity_name=entity.name,
            entity_type=entity.type,
            confidence=entity.confidence,
            chunk_id=chunk_id,
        )

        # If entity became hot and topic not built, build topic tree
        if result.is_hot:
            # Check if topic tree already exists
            entity_row = conn.execute(
                "SELECT is_topic_built FROM entities WHERE entity_name = ?",
                (entity.name,),
            ).fetchone()
            if entity_row and not entity_row["is_topic_built"]:
                logger.info(
                    "Entity %s became hot (hotness=%.2f) — building topic tree",
                    entity.name, result.hotness,
                )
                TopicTree.build(entity.name, conn)

                # Enqueue topic_route job
                _enqueue_topic_route(conn, entity.name, chunk_id)

    # Update leaf state (mark extraction as done)
    leaf_id = f"leaf::{chunk_id}"
    conn.execute(
        "UPDATE leaves SET state = 'admitted', updated_at = datetime('now') "
        "WHERE leaf_id = ? AND state = 'pending_extraction'",
        (leaf_id,),
    )
    conn.commit()

    return True


def _enqueue_topic_route(conn: sqlite3.Connection, entity_name: str, chunk_id: str) -> None:
    """Enqueue a topic_route job for a hot entity.

    Args:
        conn: Database connection.
        entity_name: The hot entity name.
        chunk_id: The chunk that triggered the build.
    """
    from memory_tree.utils.time_utils import now_utc

    dedupe_key = f"topic_route::{entity_name}"
    payload = json.dumps({"entity_name": entity_name, "trigger_chunk": chunk_id})

    conn.execute(
        """INSERT OR IGNORE INTO mem_tree_jobs
           (kind, dedupe_key, payload, status, priority, max_retries, created_at)
           VALUES ('topic_route', ?, ?, 'pending', 2, 3, ?)""",
        (dedupe_key, payload, now_utc()),
    )
    conn.commit()


def extract_entities_from_text(text: str) -> list[EntityCandidate]:
    """Extract named entities from text.

    Primary method: LLM-based extraction via OpenRouter.
    Fallback: regex-based extraction (capitalised terms, quoted terms,
    terms after markers like 'project', 'module', 'system').

    LLM prompt asks for a JSON array of {name, type, confidence}.
    If LLM is unavailable or returns invalid JSON, falls back to regex.

    Args:
        text: Text content to analyse.

    Returns:
        List of EntityCandidate instances.
    """
    entities = _extract_via_llm(text)
    if entities:
        return entities

    # Fallback to regex extraction
    entities = _extract_via_regex(text)
    return entities


def _extract_via_llm(text: str) -> list[EntityCandidate]:
    """Attempt LLM-based entity extraction.

    Returns:
        List of entities, or empty list if LLM unavailable or fails.
    """
    if len(text) > 8000:
        text = text[:8000] + "..."

    system_prompt = (
        "You are a named entity extraction assistant. "
        "Extract named entities from the following text. "
        "Return ONLY a valid JSON array of objects. "
        "Each object must have: \"name\" (string), \"type\" "
        "(one of: person, project, topic, concept, place), "
        "and \"confidence\" (float 0.0-1.0). "
        "If no entities are found, return an empty array []."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Text: {text}"},
    ]

    try:
        result = call_llm(messages, model=ENTITY_EXTRACTION_MODEL, max_tokens=1000)
        if result is None:
            return []

        # Parse JSON from the response
        result = result.strip()
        # Try to find JSON array in the response
        json_match = re.search(r"\[.*?\]", result, re.DOTALL)
        if not json_match:
            json_match = re.search(r"\{.*\}", result, re.DOTALL)

        if json_match:
            json_str = json_match.group(0)
        else:
            json_str = result

        data = json.loads(json_str)
        if isinstance(data, dict):
            data = [data]

        entities: list[EntityCandidate] = []
        for item in data:
            name = item.get("name", "").strip()
            if not name:
                continue
            etype = item.get("type", "unknown")
            confidence = float(item.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))

            if etype not in ("person", "project", "topic", "concept", "place"):
                etype = "unknown"

            entities.append(EntityCandidate(name=name, type=etype, confidence=confidence))

        return entities
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning("LLM entity extraction JSON parse failed: %s", exc)
        return []


def _extract_via_regex(text: str) -> list[EntityCandidate]:
    """Fallback regex-based entity extraction.

    Strategy:
    1. Find words/phrases with Title Case (not at sentence start).
    2. Find **bold** or *emphasised* terms.
    3. Find terms after markers: project/module/system/github/feature/skill.

    Returns:
        List of EntityCandidate with lower confidence.
    """
    entities: list[EntityCandidate] = []
    seen = set()

    # 1. Title case words (not at start of sentence)
    # Match words starting with capital letter, possibly multi-word
    title_candidates = re.findall(
        r"(?<![.!?]\s)(?<!\A)([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)",
        text,
    )
    for name in title_candidates:
        name = name.strip()
        if len(name) < 2 or name.lower() in seen:
            continue
        seen.add(name.lower())
        entities.append(EntityCandidate(
            name=name,
            type="topic",
            confidence=0.4,
        ))

    # 2. **Bold** or *italic* terms
    emphasised = re.findall(r"\*\*(.+?)\*\*|\*(.+?)\*", text)
    for match in emphasised:
        name = (match[0] or match[1]).strip()
        if name.lower() in seen or len(name) < 2:
            continue
        seen.add(name.lower())
        entities.append(EntityCandidate(
            name=name,
            type="concept",
            confidence=0.6,
        ))

    # 3. Terms after project/module markers
    marker_pattern = re.compile(
        r"(?:project|module|system|github|feature|skill|agent|bot|plugin|API|tool)"
        r"(?:\s+(?:called|named|is|:)\s+)?\s*['\"]?([A-Za-z][A-Za-z0-9_-]+)['\"]?",
        re.IGNORECASE,
    )
    for match in marker_pattern.finditer(text):
        name = match.group(1).strip()
        if name.lower() in seen or len(name) < 2:
            continue
        seen.add(name.lower())
        entities.append(EntityCandidate(
            name=name,
            type="project",
            confidence=0.5,
        ))

    # 4. ALL CAPS words (acronyms)
    acronyms = re.findall(r"\b([A-Z]{2,})\b", text)
    for name in acronyms:
        if name in seen or len(name) < 2:
            continue
        seen.add(name)
        entities.append(EntityCandidate(
            name=name,
            type="project",
            confidence=0.5,
        ))

    # Limit to avoid noise
    return entities[:10]


def extract_entities_batch(chunks: list[tuple[str, str]], batch_size: int = ENTITY_BATCH_SIZE) -> list[list[EntityCandidate]]:
    """Extract entities from multiple chunks in batch (LLM only, no fallback).

    Sends multiple summaries to LLM in a single call for efficiency.
    Falls back to individual extraction per chunk.

    Args:
        chunks: List of (chunk_id, content) tuples.
        batch_size: Max chunks per batch.

    Returns:
        List of entity lists, one per chunk.
    """
    results: list[list[EntityCandidate]] = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        batch_results = _extract_batch_via_llm(batch)
        results.extend(batch_results)
    return results


def _extract_batch_via_llm(chunks: list[tuple[str, str]]) -> list[list[EntityCandidate]]:
    """Send multiple chunk summaries in a single LLM call.

    Args:
        chunks: List of (chunk_id, content) tuples.

    Returns:
        List of entity lists, one per chunk.
    """
    if not chunks:
        return []

    # Build a batch prompt with numbered chunks
    chunk_texts = []
    for idx, (cid, content) in enumerate(chunks):
        truncated = content[:500] if len(content) > 500 else content
        chunk_texts.append(f"[Chunk {idx}]: {truncated}")

    batch_prompt = "\n\n".join(chunk_texts)

    system_prompt = (
        "You are a batch entity extraction assistant. "
        "For each chunk, extract named entities and return a JSON object "
        "mapping chunk indices to entity arrays. "
        "Format: {\"0\": [{\"name\": str, \"type\": \"person\"|\"project\"|\"topic\"|\"concept\"|\"place\", \"confidence\": 0.0-1.0}, ...], ...} "
        "Return ONLY valid JSON. If no entities for a chunk, use []."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": batch_prompt},
    ]

    try:
        result = call_llm(messages, model=ENTITY_EXTRACTION_MODEL, max_tokens=1500)
        if result is None:
            return [_extract_via_regex(c[1]) for c in chunks]

        json_match = re.search(r"\{.*\}", result, re.DOTALL)
        if not json_match:
            logger.warning("Batch LLM response had no JSON object")
            return [_extract_via_regex(c[1]) for c in chunks]

        data = json.loads(json_match.group(0))
        batch_results: list[list[EntityCandidate]] = []
        for idx in range(len(chunks)):
            chunk_entities = data.get(str(idx), [])
            candidates: list[EntityCandidate] = []
            for item in chunk_entities:
                name = item.get("name", "").strip()
                if not name:
                    continue
                etype = item.get("type", "unknown")
                if etype not in ("person", "project", "topic", "concept", "place"):
                    etype = "unknown"
                confidence = max(0.0, min(1.0, float(item.get("confidence", 0.5))))
                candidates.append(EntityCandidate(name=name, type=etype, confidence=confidence))
            batch_results.append(candidates)
        return batch_results
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        logger.warning("Batch entity extraction JSON parse failed: %s", exc)
        return [_extract_via_regex(c[1]) for c in chunks]
