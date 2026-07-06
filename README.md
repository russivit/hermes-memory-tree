# Hermes Memory Tree

Иерархическая долговременная семантическая память для Hermes Agent, вдохновлённая OpenHuman Memory Tree.

**Работает на:** Windows, Linux, macOS
**Требует:** Python 3.11+, Hermes Agent (любая версия)

## Возможности

- **Семантический поиск** — эмбеддинги через text-embedding-3-small (любой OpenAI-совместимый провайдер), cosine similarity. Понимает любой язык.
- **Bucket seal cascade** — L0→L1→L2 авто-суммаризация старых диалогов через LLM (worker pool в фоне)
- **Entity hotness tracking** — type-weighted (person=1.5, project=1.3), lazy topic trees для горячих сущностей
- **Ежедневные дайджесты** — 3AM cron с тональностью и entity stats
- **Provenance tracking** — полная цепочка от digest до исходного сообщения
- **Obsidian экспорт** — Markdown с [[wikilinks]]
- **Авто-сохранение** — буфер на диске, crash-safe, flush каждые 10 сообщений. Не теряется при закрытии терминала.
- **Кеширование запросов** — повторный поиск за 0ms
- **FTS5 fallback** — если API эмбеддингов недоступен, работает через keyword search

## Установка

### 1. Клонировать

```bash
git clone https://github.com/russivit/hermes-memory-tree.git
cd hermes-memory-tree
```

### 2. Установить скилл в Hermes

**Windows:**
```bash
cp -r hermes-memory-tree ~/AppData/Local/hermes/skills/research/
```

**Linux / macOS:**
```bash
cp -r hermes-memory-tree ~/.local/share/hermes/skills/research/
# или
cp -r hermes-memory-tree ~/.hermes/skills/research/
```

### 3. Установить зависимости

```bash
pip install pymorphy3 pymorphy3-dicts-ru
```

### 4. Инициализировать БД

```bash
cd hermes-memory-tree
python scripts/bootstrap.py
```

### 5. Настроить провайдер эмбеддингов

Memory Tree использует OpenAI-совместимый API для эмбеддингов (text-embedding-3-small).
По умолчанию читает `api_key` из конфига Hermes (`model.api_key` в config.yaml).
Если ключ не найден — автоматически падает на keyword search (FTS5/LIKE).

Поддерживаемые провайдеры: OpenRouter, routerai.ru, OpenAI, любой OpenAI-compatible.

Без ключа все функции работают, но поиск будет по ключевым словам, а не семантический.

### 6. Настроить авто-память (опционально)

Чтобы Memory Tree автоматически сохраняла диалоги и искала контекст, добавьте
инструкции в SOUL.md вашего профиля (`profiles/<profile>/SOUL.md`):

```markdown
## Memory Tree — Automatic Long-Term Memory

### RULE: BEFORE EVERY RESPONSE
```python
from scripts.hermes_integration import save_message_pair, enrich_context
ctx = enrich_context("<user_query>")
save_message_pair("<last_user_msg>", "<last_response>")
```

### AFTER RESPONDING
```python
save_message_pair("<user_query>", "<response>")
```
```

Или загружайте скилл вручную через `/skill memory-tree`.

## Использование

```python
from scripts.hermes_integration import (
    save_message_pair,  # Сохранить диалог (вызов после каждого ответа)
    enrich_context,     # Найти релевантный контекст (вызов перед каждым ответом)  
    search,             # Поиск по запросу
    status,             # Статистика хранилища
)

# Сохранить пару сообщений (буфер на диске, flush каждые 10 пар)
save_message_pair("вопрос пользователя", "ответ ассистента")

# Найти контекст по запросу (семантический поиск)
ctx = enrich_context("о чём мы говорили вчера?")

# Поиск
results = search("Memory Tree")
```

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
