# Hermes Memory Tree

Иерархическая долговременная память для Hermes Agent, вдохновлённая OpenHuman Memory Tree.

## Возможности

- **Семантический поиск** — эмбеддинги через text-embedding-3-small (routerai.ru), cosine similarity
- **Bucket seal cascade** — L0→L1→L2 авто-суммаризация старых диалогов
- **Entity hotness tracking** — type-weighted (person=1.5, project=1.3), lazy topic trees
- **Ежедневные дайджесты** — 3AM cron с тональностью и entity stats
- **Provenance tracking** — полная цепочка от digest до исходного сообщения
- **Obsidian экспорт** — Markdown с [[wikilinks]]
- **Авто-сохранение** — буфер на диске, crash-safe, flush каждые 10 сообщений
- **Кеширование запросов** — повторный поиск за 0ms
- **Любой язык** — единое семантическое пространство (русский, английский, смесь)

## Установка

```bash
# Установить в глобальные скиллы Hermes
cp -r hermes-memory-tree ~/AppData/Local/hermes/skills/research/

# Инициализировать БД
cd ~/AppData/Local/hermes/skills/research/hermes-memory-tree
python bootstrap.py

# Установить зависимости (для русского стемминга)
pip install pymorphy3 pymorphy3-dicts-ru
```

## Использование

В Hermes:

```python
from scripts.hermes_integration import (
    save_message_pair,  # Сохранить диалог (вызов после каждого ответа)
    enrich_context,     # Найти релевантный контекст (вызов перед каждым ответом)  
    search,             # Поиск по запросу
    status,             # Статистика хранилища
)
```

Или через SOUL.md — файл персоны автоматически загружает инструкции.

## Архитектура

```
memory-tree/
├── memory_tree/
│   ├── pipeline/       # Ingest: canonicalize → chunk → score → store
│   ├── lifecycle/      # Leaf state machine, Buffer, Bucket, Sealer
│   ├── trees/          # Source Tree, Topic Tree, Global Tree, Hotness, Provenance
│   ├── queue/          # Job queue, Worker Pool, Seal handlers, Scheduler
│   ├── retrieval/      # Semantic search, RAG Context Builder, Drill-down
│   ├── export/         # Obsidian vault export
│   └── utils/          # Embeddings, Token counter, ID gen, Time utils
├── scripts/            # Integration layer, Bootstrap, Scheduler, Export
├── tests/              # 306+ тестов
└── SKILL.md            # Hermes skill manifest
```

## Тесты

```bash
cd ~/AppData/Local/hermes/skills/research/hermes-memory-tree
python -m pytest tests/ -v
```

## Лицензия

MIT
