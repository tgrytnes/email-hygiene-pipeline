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
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm


OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
LLAMA_MODEL = os.environ.get("LLAMA_MODEL", "llama3.2")
INPUT_DIR = Path(os.environ.get("INPUT_DIR", "/data/input"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/data/output"))
LANCEDB_DIR = Path(os.environ.get("LANCEDB_DIR", "/data/lancedb"))
MIN_BODY_LEN = 50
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
    soup = BeautifulSoup(raw or "", "html.parser")
    text = soup.get_text(separator="\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_eml(path: Path) -> EmailDoc:
    with path.open("rb") as f:
        msg = BytesParser(policy=policy.default).parse(f)
    subject = msg.get("subject", "") or ""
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
    for msg in mailbox.mbox(path):
        subject = msg.get("subject", "") or ""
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
            except Exception as exc:  # noqa: BLE001
                last_err = f"{exc} (len={len(prompt)})"
            if attempt < EMBED_RETRIES:
                time.sleep(2 * attempt)
        # try a smaller snippet next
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
    new_records = []

    def maybe_add(doc: EmailDoc):
        if not doc.body or len(doc.body) < MIN_BODY_LEN:
            return
        if doc.id in existing_ids:
            return
        try:
            vec = embed_text(doc.body)
        except Exception as exc:  # noqa: BLE001
            print(f"Embedding failed for {doc.source_path}: {exc}")
            return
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

    files = list(INPUT_DIR.rglob("*"))
    for path in tqdm(files, desc="Ingesting", unit="file"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".eml":
            doc = parse_eml(path)
            maybe_add(doc)
        elif suffix == ".mbox" or path.name == "mbox" or path.parent.suffix.lower() == ".mbox":
            for doc in parse_mbox(path):
                maybe_add(doc)
    if new_records:
        table.add(new_records)
    print(f"Ingestion complete. New records: {len(new_records)}")


def cluster() -> None:
    table = connect_table()
    df = table.to_pandas()
    if df.empty:
        print("No data to cluster.")
        return
    vectors = np.vstack(df["vector"].to_list())
    n_clusters = max(1, len(df) // 200) or 1
    km = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42)
    labels = km.fit_predict(vectors)
    df["cluster_id"] = labels
    for _, row in df[["id", "cluster_id"]].iterrows():
        table.update(where=f"id = '{row['id']}'", values={"cluster_id": int(row["cluster_id"])})
    print(f"Clustered {len(df)} emails into {n_clusters} clusters.")


def label_keywords(kill_words: Sequence[str] = ("unsubscribe", "alert", "notification", "newsletter", "promo")) -> None:
    table = connect_table()
    df = table.to_pandas()
    if df.empty or "cluster_id" not in df:
        print("Nothing to label.")
        return
    df = df[df["cluster_id"] >= 0]
    if df.empty:
        return

    texts = df["body"].tolist()
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf = vectorizer.fit_transform(texts)
    feature_names = np.array(vectorizer.get_feature_names_out())

    grouped = df.groupby("cluster_id").indices
    for cid, idxs in grouped.items():
        cluster_mat = tfidf[idxs]
        if cluster_mat.shape[0] == 0:
            continue
        sums = np.asarray(cluster_mat.mean(axis=0)).ravel()
        top_idxs = sums.argsort()[::-1][:5]
        keywords = feature_names[top_idxs].tolist()
        status = "DELETE" if any(kw.lower() in kill_words for kw in keywords) else "REVIEW"
        table.update(where=f"cluster_id = {int(cid)}", values={"keywords": keywords, "status": status})
    print("Keyword labeling complete.")


def llm_judge() -> None:
    table = connect_table()
    df = table.to_pandas()
    if df.empty or "cluster_id" not in df:
        print("No clusters to judge.")
        return
    for cid, group in df.groupby("cluster_id"):
        sample = group.sample(min(3, len(group)), random_state=42)
        prompt_lines = []
        for _, row in sample.iterrows():
            prompt_lines.append(f"Subject: {row['subject']}\nBody: {row['body'][:600]}")
        prompt = (
            "You are checking if any emails describe receipts or invoices. "
            "If any sample looks like a receipt or invoice, answer KEEP. Otherwise answer DELETE.\n\n"
            + "\n---\n".join(prompt_lines)
        )
        try:
            resp = requests.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": LLAMA_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                },
                timeout=120,
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "").lower()
            if "keep" in content:
                table.update(where=f"cluster_id = {int(cid)}", values={"status": "KEEP"})
        except Exception as exc:  # noqa: BLE001
            print(f"LLM judge failed for cluster {cid}: {exc}")
    print("LLM judging complete.")


def write_report(report_path: Path) -> None:
    table = connect_table()
    df = table.to_pandas()
    if df.empty:
        print("No data to report.")
        return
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
    print(f"Wrote review report to {report_path}")


def safe_filename(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-")
    return slug[:80] or "email"


def export_from_report(report_path: Path) -> None:
    table = connect_table()
    df = table.to_pandas()
    if df.empty:
        print("No data to export.")
        return
    if not report_path.exists():
        print(f"Report not found: {report_path}")
        return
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
    print(f"Exported {exported} emails to {OUTPUT_DIR}")


def run_all() -> None:
    ingest()
    cluster()
    label_keywords()
    llm_judge()
    report_path = Path("/data/review_report.csv")
    write_report(report_path)
    export_from_report(report_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Intelligent Email RAG Cleaner")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("ingest")
    sub.add_parser("cluster")
    sub.add_parser("label")
    sub.add_parser("judge")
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
    elif cmd == "judge":
        llm_judge()
    elif cmd == "report":
        write_report(Path(args.path))
    elif cmd == "export":
        export_from_report(Path(args.path))
    else:
        run_all()
