# Scaling EdgeQuake GraphRAG for 2000+ Lok Sabha Markdown Documents

## Executive Summary

This plan details how to scale the EdgeQuake GraphRAG system to ingest **2000+ Lok Sabha parliamentary debate markdown files** and build a high-quality RAG pipeline with excellent **Context Precision, Context Recall, Response Relevancy, and Faithfulness** scores (targeting RAGAS benchmarks).

The analysis is based on a deep review of all 11 Rust crates in the EdgeQuake workspace, covering the ingestion pipeline, storage backends, query engine, and task scheduling infrastructure.

---

## Current Architecture Analysis

### System Overview

```mermaid
graph TD
    A[2000+ Markdown Files] -->|Batch Ingestion| B[Pipeline Crate]
    B -->|Chunk: 1200 tokens, 100 overlap| C[Chunker]
    C -->|Parallel Extraction| D[SOTA Entity Extractor + Gleaning]
    D -->|Entity/Relationship Merging| E[Knowledge Graph Merger]
    E -->|Nodes/Edges| F[PostgreSQL AGE Graph]
    E -->|Embeddings| G[pgvector Vector Store]
    H[Query] -->|Keyword Extraction| I[SOTA Query Engine]
    I -->|6 Modes: Naive/Local/Global/Hybrid/Mix/Bypass| J[Context Builder]
    J -->|Reranking + Truncation| K[LLM Generation]
    F --> J
    G --> J
```

### Key Architecture Components

| Component | File | Size | Role |
|-----------|------|------|------|
| Pipeline Orchestrator | [pipeline.rs](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/pipeline.rs) | 2194 lines | Chunking → Extraction → Embedding |
| Entity Extractor (SOTA) | [extractor.rs](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/extractor.rs) | 1514 lines | LLM-based entity/relationship extraction with tuple parsing |
| Chunker | [chunker.rs](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/chunker.rs) | 1328 lines | Token-based, sentence, paragraph, character strategies |
| Merger | [merger.rs](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/merger.rs) | 889 lines | Entity dedup + description aggregation + LLM summarization |
| SOTA Query Engine | [sota_engine.rs](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-query/src/sota_engine.rs) | 3483 lines | 5-stage query pipeline with keyword validation and reranking |
| Worker Pool | [worker.rs](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-tasks/src/worker.rs) | 392 lines | Bounded concurrency with exponential backoff |
| Orchestrator | [orchestrator.rs](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-core/src/orchestrator.rs) | 1655 lines | Central coordination with adaptive chunking |
| Community Detection | [community.rs](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-storage/src/community.rs) | 618 lines | Louvain, Label Propagation, Connected Components |

### Current Default Parameters

| Parameter | Default Value | Location |
|-----------|---------------|----------|
| [chunk_size](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-core/src/orchestrator.rs#331-379) | 1200 tokens | `ChunkerConfig::default()` |
| `chunk_overlap` | 100 tokens (~8%) | `ChunkerConfig::default()` |
| `max_concurrent_extractions` | 16 | `PipelineConfig::default()` |
| `extraction_batch_size` | 10 | `PipelineConfig::default()` |
| `embedding_batch_size` | 100 | `PipelineConfig::default()` |
| `chunk_extraction_timeout` | 180s | [default_chunk_timeout()](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/pipeline.rs#99-104) |
| [max_retries](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/pipeline.rs#105-108) | 3 | [default_max_retries()](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/pipeline.rs#105-108) |
| `max_entities` (query) | 60 | `SOTAQueryConfig::default()` |
| `max_relationships` (query) | 60 | `SOTAQueryConfig::default()` |
| `max_chunks` (query) | 20 | `SOTAQueryConfig::default()` |
| `max_context_tokens` | 30,000 | `SOTAQueryConfig::default()` |
| `enable_gleaning` | true | `EdgeQuakeConfig::default()` |
| [max_gleaning](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/extractor.rs#1197-1202) | 1 iteration | `EdgeQuakeConfig::default()` |
| `enable_rerank` | true (BM25) | `SOTAQueryConfig::default()` |
| `worker_threads` | `num_cpus` | `WorkerPoolConfig::default()` |

---

## Document Corpus Analysis: Lok Sabha Debates

Based on the sample document [lsd_10_15_21-12-1995.md](file:///c:/VA/GraphRAG/lsd_10_15_21-12-1995.md):

| Characteristic | Value | Impact on RAG |
|---------------|-------|---------------|
| Content type | Parliamentary debates (speeches, interruptions, procedural) | High entity density: PERSON, ORGANIZATION, LOCATION, EVENT |
| Structure | Page-delimited sections with headers | Good chunking boundaries at `--- Page X ---` |
| Language | Bilingual (English + Hindi translations) | Entity extraction handles only English; Hindi sections may produce noise |
| Entity density | Very high (multiple MPs, constituencies, topics per page) | Many entities per chunk → larger extraction output tokens |
| Temporal metadata | Dates, session numbers, volumes | Critical for time-based queries |
| Relationships | MP↔Constituency, MP↔Party, MP↔Topic, Topic↔Policy | Rich relationship graph expected |
| Estimated avg size | ~2KB per file | ~500 tokens → most files fit in a single chunk |
| Total corpus | 2000+ files × ~2KB = ~4MB+ | Manageable for PostgreSQL; ~500K+ tokens total for embedding |

> [!IMPORTANT]
> Many of these markdown files may be very small (1-5 pages of debate transcript). The adaptive chunker will use the standard 1200-token chunks since most files are <50KB. For very small files (<400 tokens), the entire content becomes a single chunk — which is ideal for context preservation.

---

## Scaling Strategy: 8-Phase Implementation

### Phase 1: Infrastructure & Database Setup

**Goal**: Prepare PostgreSQL with AGE + pgvector for production-scale graph and vector storage.

#### Actions

1. **Deploy PostgreSQL 15+ with extensions**:
   - Install Apache AGE for property graph storage
   - Install pgvector for HNSW vector indexing
   - Configure connection pooling (`max_connections >= 100`)

2. **Database schema optimization**:
   - Create HNSW index on vector column: `CREATE INDEX ON vectors USING hnsw (embedding vector_cosine_ops)` with `m=16, ef_construction=200`
   - Add composite indexes on [(tenant_id, workspace_id)](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/chunker.rs#751-758) for RLS
   - Add GIN index on entity `properties->>'entity_type'` for filtered queries

3. **Configure [.env](file:///c:/VA/GraphRAG/edgequake_clean/.env)**:
   ```env
   DATABASE_URL=postgresql://postgres:password@localhost:5432/edgequake
   EDGEQUAKE_DEFAULT_LLM_PROVIDER=openai
   EDGEQUAKE_DEFAULT_LLM_MODEL=gpt-4.1-nano
   EDGEQUAKE_DEFAULT_EMBEDDING_PROVIDER=openai
   EDGEQUAKE_DEFAULT_EMBEDDING_MODEL=text-embedding-3-small
   EDGEQUAKE_DEFAULT_EMBEDDING_DIMENSION=1536
   WORKER_THREADS=8
   ```

#### Estimated Scale
- **Entities**: ~20,000-50,000 graph nodes (10-25 entities per document × 2000 docs)
- **Relationships**: ~30,000-80,000 edges (15-40 per document)
- **Chunks**: ~4,000-10,000 text chunks
- **Vector embeddings**: ~50,000-70,000 vectors (chunks + entities + relationships)

---

### Phase 2: Domain-Specific Entity Type Configuration

**Goal**: Customize entity types for parliamentary debate content to maximize extraction precision.

#### Current Entity Types (Generic)
```
PERSON, ORGANIZATION, LOCATION, CONCEPT, EVENT, TECHNOLOGY, PRODUCT
```

#### Recommended Entity Types for Lok Sabha Corpus
```
PERSON          → MPs, Ministers, Speakers (Shri X, Dr. Y)
POLITICAL_PARTY → BJP, INC, CPI(M), etc.
CONSTITUENCY    → Bankura, Parbhani, Ajmer, etc.
COMMITTEE       → JPC, Standing Committee, Select Committee
LEGISLATION     → Bills, Acts, Amendments
POLICY_TOPIC    → Defense, Agriculture, Education, etc.
EVENT           → Sessions, debates, adjournments
INSTITUTION     → Lok Sabha, Rajya Sabha, Supreme Court
STATE           → West Bengal, Maharashtra, etc.
```

#### Why This Matters for Quality Metrics
- **Context Precision**: More specific types → more relevant entities retrieved during query
- **Faithfulness**: Proper entity typing ensures the LLM doesn't hallucinate entity categories
- **Context Recall**: Domain-specific types catch entities a generic system would miss (e.g., "JPC" as `COMMITTEE` vs. missed entirely)

---

### Phase 3: Chunking Strategy Optimization for Parliamentary Text

**Goal**: Optimize chunk boundaries for the specific structure of Lok Sabha debate transcripts.

#### Current Issue
The markdown files use `--- Page X ---` separators. Default token-based chunking may split mid-speech or mid-topic.

#### Recommended Strategy

1. **Primary**: Use [ParagraphBoundaryChunking](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/chunker.rs#470-471) strategy (already available in [chunker.rs](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/chunker.rs))
   - Parliamentary debates naturally break into paragraph-sized speech segments
   - Each MP's speech is typically its own paragraph block

2. **Chunk size**: Keep at 1200 tokens (most files are small enough for 1-3 chunks)

3. **Document-level metadata injection**: Before chunking, prepend document metadata:
   ```
   [Session: 15th, Lok Sabha: 10th, Date: December 21, 1995]
   ```
   This ensures every chunk carries temporal context for the LLM.

4. **Overlap**: Increase from 100 to 150 tokens (12.5% of chunk size) to better capture cross-speech references:
   - MPs often refer to previous speakers: "The Hon. Member who spoke before me..."
   - More overlap = better entity co-reference resolution

#### Impact on Metrics
- **Context Recall** ↑: Better chunk boundaries = fewer missed entity mentions
- **Response Relevancy** ↑: Metadata injection ensures temporal context is always available

---

### Phase 4: Batch Ingestion Pipeline

**Goal**: Efficiently ingest 2000+ markdown files without hitting LLM rate limits or timeouts.

#### Ingestion Architecture

```mermaid
graph TD
    A[2000 MD Files] -->|Read from Disk| B[Batch Scheduler]
    B -->|10 docs/batch| C[Pipeline Worker 1]
    B -->|10 docs/batch| D[Pipeline Worker 2]
    B -->|10 docs/batch| E[Pipeline Worker N]
    C --> F[Rate Limiter]
    D --> F
    E --> F
    F -->|Semaphore: max 16 concurrent| G[LLM API]
    G -->|Entities/Relations| H[Merger Queue]
    H -->|Batch Write| I[(PostgreSQL)]
```

#### Configuration for Batch Ingestion

| Parameter | Recommended Value | Why |
|-----------|-------------------|-----|
| `max_concurrent_extractions` | 8 (down from 16) | Prevent OpenAI rate limit (3500 RPM for gpt-4.1-nano) |
| `extraction_batch_size` | 5 | Smaller batches = faster failure recovery |
| `embedding_batch_size` | 50 | OpenAI embedding API handles batches efficiently |
| `chunk_extraction_timeout_secs` | 120 | Sufficient for cloud API; not local LLM |
| `worker_threads` | 4-6 | Balance CPU and API throughput |
| `chunk_max_retries` | 3 | Handle transient 429/5xx errors |
| `initial_retry_delay_ms` | 2000 | Start backoff at 2s to respect rate limits |

#### Estimated Ingestion Time

| Stage | Per Document | Total (2000 docs) |
|-------|-------------|-------------------|
| Chunking | ~50ms | ~100s |
| Entity Extraction (with gleaning) | ~5-15s | ~2.8-8.3 hours |
| Embedding Generation | ~200ms | ~400s |
| Graph Merge + Vector Storage | ~100ms | ~200s |
| **Total** | ~10-25s/doc | **~3-9 hours** |

> [!WARNING]
> **LLM API Cost Estimate**: At ~3 chunks/doc × 2 LLM calls/chunk (extraction + gleaning) × 2000 docs = ~12,000 LLM calls. With gpt-4.1-nano ($0.15/1M input, $0.60/1M output) → estimated **$2-5** total. If using gpt-4o-mini ($0.15/$0.60), similar cost.

#### Batch Ingestion Script (Conceptual)

Using the existing REST API endpoint:
```bash
# For each markdown file
for file in *.md; do
  curl -X POST http://localhost:8080/api/v1/documents/upload \
    -F "file=@$file" \
    --retry 3 --retry-delay 5
  sleep 0.5  # Rate limit spacing
done
```

Or via the Python SDK (`sdks/python/`):
```python
import asyncio
from edgequake_sdk import EdgeQuakeClient

async def ingest_batch(files, batch_size=10):
    client = EdgeQuakeClient("http://localhost:8080")
    for i in range(0, len(files), batch_size):
        batch = files[i:i+batch_size]
        tasks = [client.upload_document(f) for f in batch]
        await asyncio.gather(*tasks)
        await asyncio.sleep(1)  # Rate limit cushion
```

---

### Phase 5: Knowledge Graph Quality Enhancement

**Goal**: Maximize entity precision and recall through gleaning, normalization, and description merging.

#### 5.1 Gleaning Configuration

Current: `max_gleaning = 1` (one additional pass per chunk)

**Recommendation**: Keep at 1 for this corpus. Parliamentary text has relatively clear entity mentions. The gain from gleaning_pass_2 is marginal (~5% more entities) vs. double the LLM cost.

#### 5.2 Entity Normalization

The [normalize_entity_name()](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/merger.rs#714-723) function in [merger.rs](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/merger.rs) converts to `UPPERCASE_UNDERSCORED`:
- "Shri Basudeb Acharia" → `SHRI_BASUDEB_ACHARIA`
- "Mr. Speaker" → `MR_SPEAKER`

> [!CAUTION]
> **Known Risk**: Indian names with honorifics (Shri, Dr., Prof.) may create duplicate entities. E.g., "Shri Acharia" and "Basudeb Acharia" could become separate nodes. Consider adding a post-processing entity resolution step.

#### 5.3 Description Merging

The `LLMSummarizer` in [merger.rs](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/merger.rs) intelligently merges descriptions when the same entity appears across multiple documents. This is critical for parliamentary data where the same MP speaks across many sessions.

**Recommendation**: Enable `use_llm_summarization = true` (already default). This ensures entity descriptions like:

> "Shri Basudeb Acharia (Bankura) raised a question about parliamentary committees"

...get merged with:

> "Shri Basudeb Acharia spoke about defense policy in the 15th session"

Into a comprehensive entity profile.

#### 5.4 Community Detection

Run Louvain community detection after ingestion to create entity clusters:
- **Political party communities**: MPs clustered by party affiliation
- **Topic communities**: Bills and policies clustered by subject
- **Regional communities**: Constituencies clustered by state

This directly powers the **Global query mode** which finds thematic patterns across the corpus.

---

### Phase 6: Query Engine Tuning for RAG Quality Metrics

**Goal**: Optimize query configuration for maximum Context Precision, Context Recall, Response Relevancy, and Faithfulness.

#### 6.1 Metric-Specific Tuning

```
┌──────────────────────────────────────────────────────────────────────────┐
│                      RAG QUALITY METRICS MAPPING                         │
├──────────────────┬───────────────────────────────────────────────────────┤
│ METRIC           │ WHAT IMPROVES IT                                      │
├──────────────────┼───────────────────────────────────────────────────────┤
│ Context Precision│ • Better entity types (Phase 2)                       │
│ (retrieved       │ • Keyword validation removes noise (already enabled) │
│  chunks relevant │ • BM25 reranking filters irrelevant chunks            │
│  to query)       │ • min_score=0.1 threshold (already configured)        │
│                  │ • Rerank top_k=10 (reduce from 20) for precision     │
├──────────────────┼───────────────────────────────────────────────────────┤
│ Context Recall   │ • max_entities=60 (already high, LightRAG default)   │
│ (all relevant    │ • max_chunks=20 (ensures broad coverage)              │
│  chunks are      │ • Graph traversal depth=2 (captures 2-hop relations) │
│  retrieved)      │ • Gleaning (catches missed entities)                   │
│                  │ • Chunk overlap 150 tokens (cross-boundary capture)   │
├──────────────────┼───────────────────────────────────────────────────────┤
│ Response         │ • Hybrid query mode (local + global context)          │
│ Relevancy        │ • LLM keyword extraction (query intent detection)    │
│ (answer matches  │ • Adaptive mode selection based on QueryIntent        │
│  the question)   │ • max_context_tokens=30000 (rich context for LLM)    │
├──────────────────┼───────────────────────────────────────────────────────┤
│ Faithfulness     │ • Source chunk tracking (source_chunk_ids in entities)│
│ (answer grounded │ • Token budgeting (prioritize high-score context)     │
│  in retrieved    │ • Graph context shows entity relationships            │
│  context)        │ • Truncation prioritizes graph > naive chunks         │
└──────────────────┴───────────────────────────────────────────────────────┘
```

#### 6.2 Recommended Query Configuration Overrides

```toml
# Overrides for Lok Sabha corpus (set via API or config)
[query]
default_mode = "hybrid"           # Best balance of precision + recall
max_entities = 60                 # LightRAG recommended (keep)
max_relationships = 60            # Keep for rich graph context
max_chunks = 15                   # Reduce slightly for precision
max_context_tokens = 30000        # Sufficient for gpt-4o-mini (128K context)
graph_depth = 2                   # 2-hop gives party/constituency connections
min_score = 0.15                  # Slightly increase from 0.1 to filter noise
enable_rerank = true              # Critical for precision
rerank_top_k = 10                 # Tighter top-K after reranking
min_rerank_score = 0.15           # Filter low-relevance chunks
keyword_cache_ttl_secs = 86400    # 24h cache (queries repeat in this domain)

[truncation]
max_entity_tokens = 10000
max_relation_tokens = 10000
max_total_tokens = 30000
```

#### 6.3 Query Mode Selection Guide for Lok Sabha

| Question Type | Best Mode | Example |
|--------------|-----------|---------|
| "What did MP X say about topic Y?" | **Local** | Entity-centric, finds MP → Topic connections |
| "What were the major themes of session X?" | **Global** | Community-level, finds topic clusters |
| "How does MP X relate to MP Y?" | **Hybrid** | Combines entity + community context |
| "Find all mentions of bill Z" | **Naive** | Direct chunk vector search |
| "What was the political landscape in 1995?" | **Global** | Broad thematic discovery |

---

### Phase 7: Monitoring, Evaluation & RAG Metrics

**Goal**: Measure and continuously improve Context Precision, Context Recall, Response Relevancy, and Faithfulness.

#### 7.1 RAGAS Evaluation Framework

Use the [RAGAS](https://docs.ragas.io/) framework to evaluate RAG quality:

```python
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    answer_relevancy,
    faithfulness
)

# Create evaluation dataset with:
# - question: "What did Shri Basudeb Acharia say about JPC?"
# - ground_truth: Known answer from the debate transcript
# - answer: EdgeQuake's generated answer
# - contexts: Retrieved chunks from EdgeQuake

result = evaluate(
    dataset,
    metrics=[context_precision, context_recall, answer_relevancy, faithfulness]
)
```

#### 7.2 Evaluation Dataset Construction

Create a gold-standard evaluation set of 50-100 question-answer pairs:

| Category | Examples | Ground Truth Source |
|----------|----------|-------------------|
| Entity questions | "Who is the MP from Bankura?" | Direct from transcript |
| Temporal questions | "What happened on Dec 21, 1995?" | Session metadata |
| Relationship questions | "Which MPs demanded JPC?" | Cross-referenced from debates |
| Topic questions | "What was the main issue discussed?" | Summary from multiple transcripts |
| Multi-hop questions | "Which party's MPs supported the JPC demand?" | Requires graph traversal |

#### 7.3 Monitoring (Production)

EdgeQuake already provides comprehensive stats via [ProcessingStats](file:///c:/VA/GraphRAG/edgequake_clean/crates/edgequake-pipeline/src/pipeline.rs#176-266) and `QueryStats`:

- **Ingestion**: `chunk_count`, `entity_count`, `relationship_count`, `processing_time_ms`, `cost_usd`
- **Query**: `embedding_time_ms`, `retrieval_time_ms`, `generation_time_ms`, `context_tokens`
- **Health**: `/health`, `/ready`, `/live` endpoints

Add monitoring dashboards for:
- Entity extraction rate (entities/doc)
- Query latency percentiles (p50, p95, p99)
- Chunk retrieval hit rate
- LLM cost per query
- Graph density (edges/nodes ratio)

---

### Phase 8: Advanced Optimizations (Future)

#### 8.1 Hierarchical Chunking for Long Sessions
For debate transcripts spanning 50+ pages, use a two-level hierarchy:
- **Coarse chunks**: Per-topic sections (identified by headers or speaker changes)
- **Fine chunks**: Within-topic paragraphs

#### 8.2 Cross-Document Entity Resolution
Build a post-processing step to merge entity variants:
- "Shri Acharia" ↔ "Shri Basudeb Acharia" ↔ "Basudeb Acharia (Bankura)"
- Use embedding similarity between entity descriptions to detect duplicates

#### 8.3 Temporal Knowledge Graph
Add temporal edges to capture:
- "MP X was from constituency Y during session Z"
- "Bill A was discussed in session B"
- This enables temporal queries: "What was discussed in the 1995 winter session?"

#### 8.4 Embedding Model Upgrade
Consider upgrading from `text-embedding-3-small` (1536 dims) to:
- `text-embedding-3-large` (3072 dims) for better semantic resolution
- Trade-off: 2× storage and ~0.5× HNSW query speed

#### 8.5 Model Upgrade for Entity Extraction
For higher extraction quality, consider:
- `gpt-4o-mini` → `gpt-4.1-mini` or `gpt-4o` for problematic chunks
- Set `response_model_name` separately from extraction model to use a cheap model for final answers

---

## Risk Assessment

| Risk | Severity | Mitigation |
|------|----------|------------|
| LLM rate limits during bulk ingestion | Medium | Reduce `max_concurrent_extractions` to 8; add inter-batch delay |
| Entity duplication from honorific variations | Medium | Post-ingestion entity resolution step |
| Hindi text generating noise entities | Low | Filter non-English content before chunking |
| Very small files (<100 tokens) producing sparse chunks | Low | `min_chunk_size=100` already handles this |
| PostgreSQL performance at 50K+ nodes | Low | HNSW indexes + connection pooling sufficient |
| LLM cost overrun | Low | ~$2-5 for full corpus; monitor via `cost_usd` stats |

---

## Summary: Prioritized Action Items

| Priority | Action | Impact on RAG Quality | Effort |
|----------|--------|----------------------|--------|
| 🔴 P0 | Set up PostgreSQL with AGE + pgvector | Foundation for everything | 1 day |
| 🔴 P0 | Configure domain-specific entity types (Phase 2) | Context Precision ↑↑ | 1 hour |
| 🔴 P0 | Batch ingest 2000+ files via API (Phase 4) | Populates knowledge base | 3-9 hours |
| 🟡 P1 | Tune query config: `rerank_top_k=10`, `min_score=0.15` (Phase 6) | Context Precision ↑ | 30 min |
| 🟡 P1 | Run community detection after ingestion (Phase 5.4) | Global query quality ↑ | 1 hour |
| 🟡 P1 | Build RAGAS evaluation dataset (Phase 7) | Enables quality measurement | 2-4 hours |
| 🟢 P2 | Increase chunk overlap to 150 tokens (Phase 3) | Context Recall ↑ | 15 min |
| 🟢 P2 | Add document metadata injection (Phase 3) | Response Relevancy ↑ | 1-2 hours |
| 🟢 P2 | Post-ingestion entity resolution (Phase 8.2) | Context Precision ↑ | 1 day |
| 🔵 P3 | Temporal knowledge graph edges (Phase 8.3) | Temporal query capability | 2-3 days |
| 🔵 P3 | Embedding model upgrade (Phase 8.4) | All metrics ↑ slightly | 1 day |
