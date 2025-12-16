# Intelligent Email RAG Cleaner

Containerized pipeline for cleaning and triaging large email dumps on a Raspberry Pi. It ingests `.eml` / `.mbox`, strips HTML, embeds with Ollama (`nomic-embed-text`), clusters, labels with TF-IDF, runs an LLM judge, writes a review CSV, and exports `KEEP` emails as clean `.txt` files.

## Layout
- `docker-compose.yaml` — single service `email-hygiene`.
- `cleaner/` — Python app (`main.py`, `Dockerfile`, `requirements.txt`).
- Data mounts (host):
  - Raw emails (input): `/mnt/sda1/digital_vault/raw_email_archive`
  - Clean exports: `/mnt/sda1/digital_vault/03_archive/emails/archive`
  - LanceDB (hidden): `/mnt/sda1/digital_vault/.email-hygiene-lancedb`

## Prerequisites
- Docker + Docker Compose.
- Ollama running on the host with `nomic-embed-text` pulled (and `llama3.2` for judge):
  ```bash
  ollama pull nomic-embed-text
  ollama pull llama3.2
  ```
- Host must expose Ollama to containers via `host.docker.internal`.

## Run
```bash
cd /home/tgrytnes/projects/email-hygiene-pipeline
docker compose up -d --build
docker compose logs -f --tail 50
```

## What it does
1) **Ingest**: reads `.eml` and `.mbox` under `/data/input`, removes HTML, drops bodies <50 chars, deduplicates by stable hash.  
2) **Embed**: calls Ollama embeddings with retries and prompt down-sizing.  
3) **Store**: vectors + metadata in LanceDB on disk.  
4) **Cluster**: K-Means (~1 cluster per 200 emails).  
5) **Label**: TF-IDF top 5 keywords per cluster; kill-words → `DELETE`.  
6) **Judge**: samples 3 per cluster; LLM checks if samples + keywords look valuable vs spam. Returns `KEEP`, `DELETE`, or `REVIEW` (uncertain).  
7) **Report**: writes `/data/review_report.csv` for manual tweaks.  
8) **Export**: only `KEEP` rows become `.txt` files in `/data/output` with safe filenames.

## Env overrides (docker-compose)
- `OLLAMA_URL` (default `http://host.docker.internal:11434`)
- `EMBED_MODEL` (default `nomic-embed-text`)
- `LLAMA_MODEL` (default `qwen3:1.7b` or whichever you have pulled)
- `INPUT_DIR`, `OUTPUT_DIR`, `LANCEDB_DIR`
- `EMBED_MAX_CHARS` (default 8000), `EMBED_RETRIES` (default 3)

## Manual commands (inside container)
```bash
docker compose run --rm email-hygiene python main.py ingest
docker compose run --rm email-hygiene python main.py cluster
docker compose run --rm email-hygiene python main.py label
docker compose run --rm email-hygiene python main.py judge
docker compose run --rm email-hygiene python main.py report --path /data/review_report.csv
docker compose run --rm email-hygiene python main.py export --path /data/review_report.csv
```

## Notes
- Warnings about `MarkupResemblesLocator` are benign (filenames look like URLs).
- If embeddings fail, the log will show the HTTP error body and prompt length tried.
- To tail logs: `docker compose logs -f --tail 50` from the project root.
