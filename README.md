# Intelligent Email RAG Cleaner

Containerized pipeline for cleaning and triaging large email dumps on a Raspberry Pi. It ingests `.eml` / `.mbox`, removes HTML/URLs/tracking codes, embeds with Ollama (`nomic-embed-text`), clusters, labels with multilingual TF-IDF, assesses cluster homogeneity using LLM + cosine similarity, and exports clean emails.

## Layout
- `docker-compose.yaml` — single service `email-hygiene`.
- `cleaner/` — Python app (`main.py`, `Dockerfile`, `requirements.txt`).
- Data mounts (host):
  - Raw emails (input): `/mnt/sda1/digital_vault/raw_email_archive`
  - Clean exports: `/mnt/sda1/digital_vault/03_archive/emails/archive`
  - LanceDB (hidden): `/mnt/sda1/digital_vault/.email-hygiene-lancedb`

## Prerequisites
- Docker + Docker Compose.
- Ollama running on the host with models pulled:
  ```bash
  ollama pull nomic-embed-text  # for embeddings (768 dims)
  ollama pull gemma3:1b         # for LLM validation
  ```
- Host must expose Ollama to containers via `host.docker.internal`.

## Run
```bash
cd /home/tgrytnes/projects/email-hygiene-pipeline
docker compose up -d --build
docker compose logs -f --tail 50
```

## What it does
1) **Ingest**: reads `.eml` and `.mbox` under `/data/input`, removes HTML/URLs/emails/tracking codes, deduplicates by SHA256 hash (subject+body), logs skipped duplicates.
2) **Embed**: calls Ollama embeddings (nomic-embed-text, 768 dims) with retries and prompt down-sizing.
3) **Store**: vectors + metadata in LanceDB on disk.
4) **Cluster**: MiniBatchKMeans with PCA (~1 cluster per 50 emails → ~500-600 clusters for 25k emails).
5) **Label**: TF-IDF with comprehensive multilingual stop words (German, English, Norwegian/Danish), bigrams (1-2), extracts top 5 keywords per cluster.
6) **Assess Homogeneity**: samples 3-7 emails per cluster based on size, calculates cosine similarity within cluster (threshold 0.7), uses LLM (gemma3:1b) to validate if samples match keywords and are same topic. Returns `HOMOGENEOUS`, `HETEROGENEOUS`, or `UNKNOWN`.
7) **Classify** (TODO): only homogeneous clusters can be auto-classified as `KEEP` or `DELETE` based on keyword patterns. Heterogeneous clusters remain `REVIEW`.
8) **Report**: writes `/data/review_report.csv` for manual tweaks.
9) **Export**: only `KEEP` rows become `.txt` files in `/data/output` with safe filenames.

## Env overrides (docker-compose)
- `OLLAMA_URL` (default `http://host.docker.internal:11434`)
- `EMBED_MODEL` (default `nomic-embed-text`)
- `LLAMA_MODEL` (default `gemma3:1b` - fast inference model, NOT qwen3:1.7b which is a thinking model)
- `INPUT_DIR`, `OUTPUT_DIR`, `LANCEDB_DIR`
- `EMBED_MAX_CHARS` (default 8000), `EMBED_RETRIES` (default 3)
- `LLM_TIMEOUT` (default 300 seconds)

## Manual commands (inside container)
```bash
docker compose run --rm email-hygiene python main.py ingest             # ingest emails from /data/input
docker compose run --rm email-hygiene python main.py cluster            # cluster emails using embeddings
docker compose run --rm email-hygiene python main.py label              # label clusters with TF-IDF keywords
docker compose run --rm email-hygiene python main.py assess-homogeneity # assess cluster quality (LLM + similarity)
docker compose run --rm email-hygiene python main.py judge              # validate keywords match samples (legacy)
docker compose run --rm email-hygiene python main.py llm-label          # generate labels with LLM (slow, experimental)
docker compose run --rm email-hygiene python main.py report --path /data/review_report.csv
docker compose run --rm email-hygiene python main.py export --path /data/review_report.csv
docker compose run --rm email-hygiene python main.py all                # run full pipeline
```

## Pipeline Details

### Cleaning Process
- **HTML Removal**: BeautifulSoup parses and extracts text
- **URL Removal**: Strips http://, https://, www. links
- **Email Removal**: Removes email addresses
- **Tracking Codes**: Removes UTM parameters and query strings
- **HTML Entities**: Removes &nbsp;, &#160;, etc.
- **Whitespace**: Normalizes all whitespace to single spaces

### TF-IDF Stop Words
Comprehensive multilingual stop words list (200+ terms):
- **German**: ist, im, haben, ihre, ihrer, zur, zum, werden, sind, dass, alle, etc.
- **English**: is, are, was, been, has, had, were, please, ok, more, less, etc.
- **Norwegian/Danish**: det, jeg, vi, har, til, hei, og, med, denne, etc.
- **Email junk**: http, https, www, com, org, net, html, click, recipient, etc.
- **Company terms**: inc, gmbh, sarl, ltd, ag, etc.

### Clustering Strategy
- **Algorithm**: MiniBatchKMeans with PCA dimensionality reduction
- **Target**: ~1 cluster per 50 emails (519 clusters for 25,994 emails)
- **Similarity**: Mean intra-cluster cosine similarity ~0.6171
- **Quality**: Homogeneity threshold = 0.7 similarity

### Homogeneity Assessment
Combines two signals:
1. **Cosine Similarity**: Mean pairwise similarity of embeddings within cluster
2. **LLM Validation**: Samples 3-7 emails, asks if they're about same topic
3. **Result**: If either says HETEROGENEOUS → HETEROGENEOUS, else HOMOGENEOUS

### Performance
- **Embedding**: ~1-2 sec per email (nomic-embed-text on RPi5)
- **Clustering**: Minutes for 25k emails
- **TF-IDF Labeling**: Seconds
- **Homogeneity Assessment**: ~10 sec per cluster (LLM call + similarity calc)
  - 517 clusters × 10 sec = ~1.5 hours total

## Future Improvements
- **Consider qwen3-embeddings**: Currently using nomic-embed-text (768 dims). qwen3-embeddings is state-of-the-art and may provide better semantic clustering, but is slightly larger and will take longer to process all emails (~24+ hours for full re-embedding).

## Notes
- Warnings about `MarkupResemblesLocator` are benign (filenames look like URLs).
- If embeddings fail, the log will show the HTTP error body and prompt length tried.
- To tail logs: `docker compose logs -f --tail 50` from the project root.
- Use gemma3:1b for LLM validation - qwen3:1.7b is a thinking model that consumes all tokens on reasoning.
