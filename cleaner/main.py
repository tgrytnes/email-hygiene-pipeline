import argparse
import csv
import hashlib
import mailbox
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import requests
from requests import HTTPError
import pyarrow as pa
from bs4 import BeautifulSoup
from lancedb import connect
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from tqdm import tqdm


OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
LLAMA_MODEL = os.environ.get("LLAMA_MODEL", "llama3.2")
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "300"))
INPUT_DIR = Path(os.environ.get("INPUT_DIR", "/data/input"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/data/output"))
LANCEDB_DIR = Path(os.environ.get("LANCEDB_DIR", "/data/lancedb"))
MIN_BODY_LEN = 0
EMBED_MAX_CHARS = int(os.environ.get("EMBED_MAX_CHARS", "8000"))
EMBED_RETRIES = int(os.environ.get("EMBED_RETRIES", "3"))


@dataclass
class EmailDoc:
    id: str
    subject: str
    body: str
    source_path: str
    cluster_id: Optional[int] = None
    keywords: Optional[List[str]] = None
    status: Optional[str] = None


def ensure_dirs() -> None:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LANCEDB_DIR.mkdir(parents=True, exist_ok=True)


def clean_body(raw: str) -> str:
    """Clean email body by removing HTML, URLs, emails, and normalizing whitespace."""
    # Parse HTML and extract text
    soup = BeautifulSoup(raw or "", "html.parser")
    text = soup.get_text(separator="\n")

    # Remove URLs (http, https, www)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'www\.\S+', '', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)

    # Remove query parameters and tracking codes
    text = re.sub(r'\?\S+', '', text)
    text = re.sub(r'utm_\S+', '', text)

    # Remove common HTML entities that might remain
    text = re.sub(r'&[a-z]+;', ' ', text)
    text = re.sub(r'&#\d+;', ' ', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def parse_eml(path: Path) -> EmailDoc:
    with path.open("rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)
    subject = str(msg.get("subject", "")) if msg.get("subject") else ""
    body_parts: List[str] = []
    html_parts: List[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype == "text/plain":
                body_parts.append(part.get_content().strip())
            elif ctype == "text/html":
                html_parts.append(part.get_content())
    else:
        ctype = msg.get_content_type()
        if ctype == "text/plain":
            body_parts.append(msg.get_content().strip())
        elif ctype == "text/html":
            html_parts.append(msg.get_content())
    raw_body = "\n".join(body_parts) if body_parts else "\n".join(html_parts)
    body = clean_body(raw_body)
    stable = hashlib.sha256(f"{subject}{body}".encode("utf-8")).hexdigest()
    return EmailDoc(id=stable, subject=subject, body=body, source_path=str(path))


def parse_mbox(path: Path) -> List[EmailDoc]:
    docs: List[EmailDoc] = []
    mbox_obj = mailbox.mbox(path)
    total_msgs = len(mbox_obj)
    for msg in tqdm(mbox_obj, total=total_msgs, desc=f"MBox {path.name}", unit="msg", leave=False):
        subject = str(msg.get("subject", "")) if msg.get("subject") else ""
        body = ""
        html_alt = ""
        if msg.is_multipart():
            for part in msg.walk():
                ctype = part.get_content_type()
                if ctype == "text/plain":
                    try:
                        body += part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", errors="ignore")
                    except Exception:
                        continue
                elif ctype == "text/html":
                    try:
                        html_alt += part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", errors="ignore")
                    except Exception:
                        continue
        else:
            try:
                payload = msg.get_payload(decode=True).decode(msg.get_content_charset() or "utf-8", errors="ignore")
            except Exception:
                payload = ""
            if msg.get_content_type() == "text/html":
                html_alt = payload
            else:
                body = payload
        raw_body = body or html_alt
        cleaned = clean_body(raw_body)
        stable = hashlib.sha256(f"{subject}{cleaned}".encode("utf-8")).hexdigest()
        docs.append(EmailDoc(id=stable, subject=subject, body=cleaned, source_path=str(path)))
    return docs


def embed_text(text: str) -> List[float]:
    prompt_full = text or ""
    sizes = sorted({min(len(prompt_full), EMBED_MAX_CHARS), 4000, 2000, 500}, reverse=True)
    last_err: Optional[str] = None
    for sz in sizes:
        prompt = prompt_full[:sz]
        for attempt in range(1, EMBED_RETRIES + 1):
            try:
                payload = {"model": EMBED_MODEL, "prompt": prompt}
                resp = requests.post(f"{OLLAMA_URL}/api/embeddings", json=payload, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                vec = data.get("embedding")
                if not isinstance(vec, list):
                    raise RuntimeError(f"Invalid embedding response: {data}")
                return vec
            except HTTPError as exc:
                body = getattr(exc.response, "text", "")[:200]
                last_err = f"{exc} body={body} (len={len(prompt)})"
                print(f"  Embedding HTTPError (size={sz}, attempt={attempt}/{EMBED_RETRIES}): {last_err}", flush=True)
            except Exception as exc:  # noqa: BLE001
                last_err = f"{exc} (len={len(prompt)})"
                print(f"  Embedding error (size={sz}, attempt={attempt}/{EMBED_RETRIES}): {last_err}", flush=True)
            if attempt < EMBED_RETRIES:
                time.sleep(2 * attempt)
        # try a smaller snippet next
        print(f"  All attempts failed for size {sz}, trying next size...", flush=True)
    raise RuntimeError(f"Embedding failed after trying snippet sizes {sizes}: {last_err}")


def connect_table():
    db = connect(str(LANCEDB_DIR))
    table_name = "emails"
    if table_name in db.table_names():
        return db.open_table(table_name)

    seed_vec = embed_text("seed")
    vec_len = len(seed_vec)
    if vec_len <= 0:
        raise RuntimeError("Embedding returned zero-length vector; cannot initialize LanceDB schema.")

    schema = pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("subject", pa.string()),
            pa.field("body", pa.string()),
            pa.field("source_path", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), vec_len)),
            pa.field("cluster_id", pa.int64()),
            pa.field("keywords", pa.list_(pa.string())),
            pa.field("status", pa.string()),
        ]
    )
    empty = pa.Table.from_pylist([], schema=schema)
    db.create_table(table_name, data=empty)
    return db.open_table(table_name)


def ingest() -> None:
    ensure_dirs()
    table = connect_table()
    existing_df = table.to_pandas()
    existing_ids = set(existing_df["id"].tolist()) if not existing_df.empty else set()
    vector_size = table.schema.field("vector").type.list_size
    new_records = []
    total_added = 0
    total_skipped = 0
    total_failed = 0
    BATCH_SIZE = 100  # Write to DB in batches to avoid memory issues

    def maybe_add(doc: EmailDoc):
        nonlocal total_added, total_failed, total_skipped, new_records
        body_for_embedding = (doc.body or "").strip()
        # Provide a non-empty fallback to avoid zero-length embeddings from the model
        if not body_for_embedding:
            body_for_embedding = (doc.subject or "").strip() or "empty email"
        # Allow very short bodies; only skip if body is missing entirely
        if doc.body is None or len(body_for_embedding) < MIN_BODY_LEN:
            return False
        if doc.id in existing_ids:
            total_skipped += 1
            if total_skipped % 100 == 0:
                print(f"[INGEST] Skipped {total_skipped} duplicates so far...", flush=True)
            return False
        try:
            print(f"[EMBED] Processing: {doc.subject[:50]}... (body_len={len(doc.body)})", flush=True)
            vec = embed_text(body_for_embedding)
            if not vec or len(vec) != vector_size:
                raise RuntimeError(f"Unexpected embedding length {len(vec)} (expected {vector_size})")
            print(f"[EMBED] Success: {doc.subject[:50]}...", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[EMBED] FAILED for '{doc.subject[:80]}': {exc}", flush=True)
            print(f"  Source: {doc.source_path}", flush=True)
            print(f"  Body preview: {doc.body[:200]}...", flush=True)
            total_failed += 1
            return False
        new_records.append(
            {
                "id": doc.id,
                "subject": doc.subject,
                "body": doc.body,
                "source_path": doc.source_path,
                "vector": vec,
                "cluster_id": -1,
                "keywords": [],
                "status": "",
            }
        )
        total_added += 1
        # Write in batches
        if len(new_records) >= BATCH_SIZE:
            print(f"[INGEST] Writing batch of {len(new_records)} records to DB...", flush=True)
            table.add(new_records)
            new_records.clear()
            print(f"[INGEST] Batch written. Total added so far: {total_added}", flush=True)
        return True

    files = [p for p in INPUT_DIR.rglob("*") if p.is_file() and not p.name.startswith(".")]
    print(f"[INGEST] Starting ingest over {len(files)} files", flush=True)
    for path in tqdm(files, desc="Files", unit="file"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".eml":
            doc = parse_eml(path)
            if not maybe_add(doc):
                total_skipped += 1
        elif suffix == ".mbox" or path.name == "mbox" or path.parent.suffix.lower() == ".mbox":
            print(f"[INGEST] Processing mbox: {path}", flush=True)
            docs = parse_mbox(path)
            print(f"[INGEST] Parsed {len(docs)} emails from {path.name}, now embedding...", flush=True)
            for doc in docs:
                if not maybe_add(doc):
                    total_skipped += 1
    # Write remaining records
    if new_records:
        print(f"[INGEST] Writing final batch of {len(new_records)} records to DB...", flush=True)
        table.add(new_records)
    print(f"[INGEST] Done. Added: {total_added}, Skipped: {total_skipped}, Failed: {total_failed}", flush=True)


def cluster() -> None:
    table = connect_table()
    df = table.to_pandas()
    if df.empty:
        print("No data to cluster.", flush=True)
        return
    print(f"[CLUSTER] Starting clustering of {len(df)} emails...", flush=True)
    vectors = np.vstack(df["vector"].to_list())
    vectors = normalize(vectors)
    # Dimensionality reduction for speed on lower-power devices
    target_dims = 100
    if vectors.shape[1] > target_dims:
        print(f"[CLUSTER] Applying PCA to {target_dims} dims...", flush=True)
        pca = PCA(n_components=target_dims, random_state=42, svd_solver="randomized")
        vectors = pca.fit_transform(vectors)
        print("[CLUSTER] PCA complete.", flush=True)
    n_clusters = max(1, len(df) // 50) or 1  # Increased from 200 to 50 for better granularity
    batch_size = min(2048, len(df))
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=batch_size,
        random_state=42,
        n_init=5,
        max_iter=50,
        init="k-means++",
        verbose=1,
    )
    labels = km.fit_predict(vectors)
    df["cluster_id"] = labels
    # Bulk rewrite table to avoid very slow per-row updates
    table.delete(where="true")
    table.add(df.to_dict("records"))
    print(f"[CLUSTER] Clustered {len(df)} emails into {n_clusters} clusters.", flush=True)


def label_keywords(kill_words: Sequence[str] = ("unsubscribe", "alert", "notification", "newsletter", "promo", "abmelden", "benachrichtigung", "werbung", "angebot")) -> None:
    table = connect_table()
    df = table.to_pandas()
    if df.empty or "cluster_id" not in df:
        print("Nothing to label.", flush=True)
        return
    df = df[df["cluster_id"] >= 0]
    if df.empty:
        return

    print(f"[LABEL] Starting keyword labeling...", flush=True)
    texts = df["body"].fillna("").tolist()

    # Clean texts for better TF-IDF keywords (temporary, doesn't modify database)
    def clean_for_tfidf(text: str) -> str:
        # Remove URLs
        text = re.sub(r'https?://[^\s]+', '', text)
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        # Remove query parameters and tracking codes
        text = re.sub(r'\?[^\s]+', '', text)
        text = re.sub(r'utm_[^\s]+', '', text)
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    cleaned_texts = [clean_for_tfidf(text) for text in texts]

    # Custom stop words for email noise (English + German common words + web junk)
    email_stop_words = {
        # Web/email junk
        'http', 'https', 'www', 'com', 'org', 'net', 'de', 'eu', 'click', 'here',
        'view', 'link', 'email', 'mail', 'message', 'sent', 'from', 'subject',
        'dear', 'hello', 'hi', 'regards', 'sincerely', 'unsubscribe', 'privacy',
        'html', 'recipient', 'intended', 'confidential', 'inc', 'gmbh', 'sarl',
        # Common German words
        'und', 'der', 'die', 'das', 'den', 'dem', 'des', 'ein', 'eine', 'einer',
        'eines', 'einem', 'einen', 'für', 'mit', 'von', 'zu', 'auf', 'an', 'bei',
        'nach', 'vor', 'über', 'unter', 'durch', 'als', 'auch', 'wenn', 'so',
        'aber', 'oder', 'doch', 'noch', 'nicht', 'nur', 'schon', 'mehr', 'sehr',
        'sie', 'er', 'es', 'ihr', 'wir', 'ich', 'du', 'mir', 'mich', 'dir', 'dich',
        'ist', 'im', 'haben', 'uns', 'diese', 'habe', 'sich', 'ihre', 'ihrer',
        'ihnen', 'deine', 'deiner', 'zur', 'zum', 'werden', 'sind', 'dass', 'alle',
        'dieser', 'diese', 'hat', 'hatte', 'wurden', 'wurde', 'um', 'uhr', 'am',
        'vielen', 'viele', 'dank', 'danke', 'bitte', 'hallo', 'herr', 'geehrter',
        'geehrte', 'freundlichen', 'jetzt', 'morgen', 'heute', 'finden', 'lesen',
        # Norwegian/Danish
        'det', 'jeg', 'vi', 'har', 'til', 'hei', 'og', 'med', 'denne', 'dere',
        # Common English words
        'the', 'be', 'to', 'of', 'and', 'in', 'that', 'have', 'it', 'for', 'not',
        'on', 'with', 'he', 'as', 'you', 'do', 'at', 'this', 'but', 'his', 'by',
        'from', 'they', 'we', 'say', 'her', 'she', 'or', 'an', 'will', 'my', 'one',
        'all', 'would', 'there', 'their', 'what', 'so', 'up', 'out', 'if', 'about',
        'who', 'get', 'which', 'go', 'me', 'when', 'make', 'can', 'like', 'time',
        'no', 'just', 'him', 'know', 'take', 'people', 'into', 'year', 'your',
        'good', 'some', 'could', 'them', 'see', 'other', 'than', 'then', 'now',
        'look', 'only', 'come', 'its', 'over', 'think', 'also', 'back', 'after',
        'use', 'two', 'how', 'our', 'work', 'first', 'well', 'way', 'even', 'new',
        'want', 'because', 'any', 'these', 'give', 'day', 'most', 'us', 'is', 'are',
        'was', 'been', 'has', 'had', 'were', 'said', 'did', 'having', 'may', 'being',
        'please', 'ok', 'okay', 'yes', 'more', 'less', 'much', 'many', 'total',
        'open', 'test', 'request', 'uber', 'zzgl', 'mails', 'juli', 'euro', 'eur',
    }

    # Use bigrams and custom stop words
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),  # Include bigrams for better context
        min_df=2,  # Ignore terms that appear in less than 2 documents
        max_df=0.8,  # Ignore terms that appear in more than 80% of documents
        token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b',  # Only alphabetic tokens, min 2 chars
        stop_words=list(email_stop_words)
    )
    tfidf = vectorizer.fit_transform(cleaned_texts)
    feature_names = np.array(vectorizer.get_feature_names_out())

    grouped = df.groupby("cluster_id").indices
    for cid, idxs in grouped.items():
        cluster_mat = tfidf[idxs]
        if cluster_mat.shape[0] == 0:
            continue
        sums = np.asarray(cluster_mat.mean(axis=0)).ravel()
        top_idxs = sums.argsort()[::-1][:5]
        keywords = feature_names[top_idxs].tolist()
        # Simple heuristic labeling - will be overridden by LLM judge
        status = "DELETE" if any(kill_word in kw.lower() for kw in keywords for kill_word in kill_words) else "REVIEW"
        table.update(where=f"cluster_id = {int(cid)}", values={"keywords": keywords, "status": status})
    print(f"[LABEL] Keyword labeling complete for {len(grouped)} clusters.", flush=True)


def llm_label_clusters() -> None:
    """Use LLM to generate meaningful labels for each cluster"""
    table = connect_table()
    df = table.to_pandas()
    if df.empty or "cluster_id" not in df:
        print("No clusters to label.", flush=True)
        return
    print(f"[LLM_LABEL] Starting LLM-based labeling for {df['cluster_id'].nunique()} clusters...", flush=True)
    for cid, group in df.groupby("cluster_id"):
        # Sample size based on cluster size
        cluster_size = len(group)
        if cluster_size < 10:
            sample_size = cluster_size
        elif cluster_size < 30:
            sample_size = 10
        elif cluster_size < 100:
            sample_size = 15
        else:
            sample_size = 20

        sample = group.sample(min(sample_size, len(group)), random_state=42)
        prompt_lines = []
        for _, row in sample.iterrows():
            subject = row.get("subject") or ""
            body = (row.get("body") or "")
            prompt_lines.append(f"Subject: {subject}\nBody: {body[:200]}")

        prompt = (
            f"Analyze {len(sample)} email samples from a cluster of {cluster_size} emails.\n\n"
            + "\n---\n".join(prompt_lines) + "\n\n"
            "IMPORTANT: Respond ONLY in this exact format (no explanations):\n"
            "Keywords: word1, word2, word3\n"
            "Quality: HOMOGENEOUS\n\n"
            "Generate 3-5 keywords that describe the main theme. "
            "Quality is HOMOGENEOUS if similar topics, MIXED if different topics."
        )

        try:
            resp = requests.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": LLAMA_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {
                        "num_predict": 100,
                        "temperature": 0.2,
                    },
                },
                timeout=LLM_TIMEOUT,
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "").strip()

            # Parse response
            keywords = []
            quality = "UNKNOWN"
            for line in content.split('\n'):
                if line.lower().startswith('keywords:'):
                    kw_text = line.split(':', 1)[1].strip()
                    keywords = [k.strip() for k in kw_text.split(',')][:5]
                elif line.lower().startswith('quality:'):
                    qual_text = line.split(':', 1)[1].strip().upper()
                    if 'HOMOGENEOUS' in qual_text:
                        quality = "OK"
                    elif 'MIXED' in qual_text:
                        quality = "NOT_OK"

            # Fallback if parsing fails
            if not keywords:
                keywords = ["llm-label-failed"]

            table.update(where=f"cluster_id = {int(cid)}", values={"keywords": keywords, "status": quality})
            print(f"[LLM_LABEL] Cluster {cid} ({cluster_size} emails): {keywords[:3]}... [{quality}]", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[LLM_LABEL] Cluster {cid} failed: {exc}", flush=True)
    print("[LLM_LABEL] LLM labeling complete.", flush=True)


def llm_judge() -> None:
    table = connect_table()
    df = table.to_pandas()
    if df.empty or "cluster_id" not in df:
        print("No clusters to judge.", flush=True)
        return
    print(f"[JUDGE] Starting LLM validation for {df['cluster_id'].nunique()} clusters...", flush=True)
    for cid, group in df.groupby("cluster_id"):
        # Sample 3-5 emails from the cluster
        sample_size = min(5, max(3, len(group)))
        sample = group.sample(min(sample_size, len(group)), random_state=42)
        prompt_lines = []
        for _, row in sample.iterrows():
            subject = row.get("subject") or ""
            body = (row.get("body") or "")
            prompt_lines.append(f"Subject: {subject}\nBody: {body[:250]}")
        # Handle keywords - can be list or numpy array
        keywords_raw = group["keywords"].iloc[0] if len(group) > 0 else []
        keywords = keywords_raw.tolist() if hasattr(keywords_raw, 'tolist') else (list(keywords_raw) if keywords_raw else [])
        prompt = (
            "Validate if these keywords accurately represent the email samples.\n\n"
            f"Keywords: {', '.join(keywords) if keywords else '(none)'}\n\n"
            "Email samples:\n" + "\n---\n".join(prompt_lines) + "\n\n"
            "Do these keywords accurately describe these emails?\n"
            "Answer with ONLY: OK or NOT_OK"
        )
        try:
            resp = requests.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": LLAMA_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {
                        "num_predict": 20,
                        "temperature": 0.1,
                    },
                },
                timeout=LLM_TIMEOUT,
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "").strip().upper()
            # Parse validation result
            status = "NOT_OK"  # default to NOT_OK if unclear
            if "OK" in content and "NOT" not in content:
                status = "OK"
            elif "NOT" in content or "NOT_OK" in content:
                status = "NOT_OK"
            table.update(where=f"cluster_id = {int(cid)}", values={"status": status})
            print(f"[JUDGE] Cluster {cid}: {status}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[JUDGE] Cluster {cid} failed: {exc}", flush=True)
    print("[JUDGE] LLM validation complete.", flush=True)


def assess_homogeneity() -> None:
    """Assess cluster homogeneity using LLM + cosine similarity."""
    from sklearn.metrics.pairwise import cosine_similarity

    table = connect_table()
    df = table.to_pandas()
    if df.empty or "cluster_id" not in df:
        print("No clusters to assess.", flush=True)
        return

    total_clusters = df['cluster_id'].nunique()
    print(f"[HOMOGENEITY] Assessing {total_clusters} clusters...", flush=True)

    for idx, (cid, group) in enumerate(df.groupby("cluster_id"), 1):
        cluster_size = len(group)

        # Calculate cosine similarity within cluster
        if cluster_size < 2:
            mean_similarity = 1.0
            similarity_quality = "HOMOGENEOUS"
        else:
            embeddings = np.array([np.array(v) for v in group['vector']])
            similarities = cosine_similarity(embeddings)
            mask = np.ones(similarities.shape, dtype=bool)
            np.fill_diagonal(mask, False)
            mean_similarity = similarities[mask].mean()
            similarity_quality = "HOMOGENEOUS" if mean_similarity >= 0.7 else "HETEROGENEOUS"

        # Sample emails for LLM check
        if cluster_size < 10:
            sample_size = min(3, cluster_size)
        elif cluster_size < 50:
            sample_size = 5
        else:
            sample_size = 7

        sample = group.sample(min(sample_size, cluster_size), random_state=42)

        # Build prompt
        prompt_lines = []
        for _, row in sample.iterrows():
            subject = row.get("subject") or "[No subject]"
            body = (row.get("body") or "")[:200]
            prompt_lines.append(f"- Subject: {subject}\n  Body: {body}...")

        keywords_raw = group["keywords"].iloc[0] if len(group) > 0 else []
        keywords = keywords_raw.tolist() if hasattr(keywords_raw, 'tolist') else (list(keywords_raw) if keywords_raw else [])

        prompt = (
            f"Cluster has {cluster_size} emails with keywords: {', '.join(keywords[:5]) if keywords else '(none)'}\n\n"
            f"Here are {len(sample)} random samples:\n\n" + "\n\n".join(prompt_lines) + "\n\n"
            "Are these emails about the same topic/category? Answer ONLY:\n"
            "HOMOGENEOUS (if all samples are similar/same topic)\n"
            "HETEROGENEOUS (if samples are mixed/different topics)"
        )

        # Call LLM
        llm_quality = "UNKNOWN"
        try:
            resp = requests.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": LLAMA_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "options": {
                        "num_predict": 30,
                        "temperature": 0.1,
                    },
                },
                timeout=LLM_TIMEOUT,
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "").strip().upper()

            if "HOMOGENEOUS" in content and "HETEROGENEOUS" not in content:
                llm_quality = "HOMOGENEOUS"
            elif "HETEROGENEOUS" in content:
                llm_quality = "HETEROGENEOUS"
            else:
                llm_quality = "UNKNOWN"
        except Exception as exc:  # noqa: BLE001
            print(f"[HOMOGENEITY] Cluster {cid} LLM failed: {exc}", flush=True)
            llm_quality = "UNKNOWN"

        # Combine both signals - if either says HETEROGENEOUS, mark as HETEROGENEOUS
        if llm_quality == "HETEROGENEOUS" or similarity_quality == "HETEROGENEOUS":
            final_quality = "HETEROGENEOUS"
        elif llm_quality == "HOMOGENEOUS" and similarity_quality == "HOMOGENEOUS":
            final_quality = "HOMOGENEOUS"
        else:
            final_quality = "UNKNOWN"

        # Update database with quality assessment
        table.update(
            where=f"cluster_id = {int(cid)}",
            values={"status": final_quality}
        )

        print(
            f"[HOMOGENEITY] {idx}/{total_clusters} - Cluster {cid} ({cluster_size} emails): "
            f"sim={mean_similarity:.3f} ({similarity_quality}), "
            f"llm={llm_quality} → {final_quality}",
            flush=True
        )

    print("[HOMOGENEITY] Assessment complete.", flush=True)


def write_report(report_path: Path) -> None:
    table = connect_table()
    df = table.to_pandas()
    if df.empty:
        print("No data to report.", flush=True)
        return
    print(f"[REPORT] Generating report...", flush=True)
    rows = []
    for cid, group in df.groupby("cluster_id"):
        keywords = group["keywords"].iloc[0] if len(group) else []
        status = group["status"].mode()[0] if not group["status"].isna().all() else "REVIEW"
        rows.append(
            {
                "cluster_id": cid,
                "keywords": ", ".join(keywords) if isinstance(keywords, list) else "",
                "status": status or "REVIEW",
                "count": len(group),
            }
        )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["cluster_id", "keywords", "status", "count"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[REPORT] Wrote review report to {report_path} with {len(rows)} clusters.", flush=True)


def safe_filename(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-")
    return slug[:80] or "email"


def export_from_report(report_path: Path) -> None:
    table = connect_table()
    df = table.to_pandas()
    if df.empty:
        print("No data to export.", flush=True)
        return
    if not report_path.exists():
        print(f"Report not found: {report_path}", flush=True)
        return
    print(f"[EXPORT] Starting export...", flush=True)
    actions = {}
    with report_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            actions[int(row["cluster_id"])] = row.get("status", "REVIEW").upper()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    exported = 0
    for _, row in df.iterrows():
        cid = int(row.get("cluster_id", -1))
        action = actions.get(cid, row.get("status", "REVIEW")).upper()
        if action != "KEEP":
            continue
        fname = safe_filename(row.get("subject") or row.get("id")) + ".txt"
        out_path = OUTPUT_DIR / fname
        with out_path.open("w", encoding="utf-8") as f:
            f.write(row.get("body", ""))
        exported += 1
    print(f"[EXPORT] Exported {exported} emails to {OUTPUT_DIR}", flush=True)


def run_all() -> None:
    print("[RUN] Starting full pipeline: ingest -> cluster -> label -> judge -> report -> export", flush=True)
    ingest()
    cluster()
    label_keywords()
    llm_judge()
    report_path = Path("/data/review_report.csv")
    write_report(report_path)
    export_from_report(report_path)
    print("[RUN] Pipeline complete.", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Intelligent Email RAG Cleaner")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("ingest")
    sub.add_parser("cluster")
    sub.add_parser("label")
    sub.add_parser("llm-label")
    sub.add_parser("judge")
    sub.add_parser("assess-homogeneity")
    sub_report = sub.add_parser("report")
    sub_report.add_argument("--path", default="/data/review_report.csv")
    sub_export = sub.add_parser("export")
    sub_export.add_argument("--path", default="/data/review_report.csv")
    sub.add_parser("all")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cmd = args.cmd or "all"
    if cmd == "ingest":
        ingest()
    elif cmd == "cluster":
        cluster()
    elif cmd == "label":
        label_keywords()
    elif cmd == "llm-label":
        llm_label_clusters()
    elif cmd == "judge":
        llm_judge()
    elif cmd == "assess-homogeneity":
        assess_homogeneity()
    elif cmd == "report":
        write_report(Path(args.path))
    elif cmd == "export":
        export_from_report(Path(args.path))
    else:
        run_all()
