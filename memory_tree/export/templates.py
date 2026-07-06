"""Markdown templates for Obsidian vault export."""

# Daily digest template with wikilinks
DAILY_TEMPLATE = """# {date}

## Summary
{summary}

## Entities
{entities}

## Chunks
{chunks}
"""

# Topic tree template
TOPIC_TEMPLATE = """# {entity_name}

**Type:** {entity_type}
**Hotness:** {hotness:.2f}
**Mentions:** {mention_count}
**Topic Tree:** {tree_exists}

## Summary
{summary}

## Chunks
{chunks}
"""

# Source tree template
SOURCE_TEMPLATE = """# Source: {source_id}

**Type:** {source_type}
**Chunks:** {chunk_count}
**Tokens:** {token_count}

## Tree Structure
{tree_structure}

## Leaves
{leaves}
"""

# Index template with navigation links
INDEX_TEMPLATE = """# Hermes Memory Tree Index

_Generated: {generated_at}_

## Daily
{daily_index}

## Topics
{topic_index}

## Sources
{source_index}
"""
