"""Part D Tasks 2, 3, and 4: Ticket Classification, Structured Extraction, and Policy RAG."""
import csv
import glob
import json
import os
import re
from typing import Literal, Optional

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import call_llm

RAW_DIR = os.path.join("data", "raw")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"
VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}


def lc_messages_to_dicts(prompt_value) -> list[dict]:
    """Convert a LangChain PromptValue into OpenAI-style message dictionaries."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    out = []
    for m in prompt_value.to_messages():
        out.append({"role": role_map.get(m.type, "user"), "content": m.content})
    return out


# ---------------------------------------------------------------------------
# Task 2: Prompt Design and Few-Shot Classification
# ---------------------------------------------------------------------------
def run_classification() -> None:
    print("=== PART D: TASK 2 - TICKET CLASSIFICATION ===")
    tickets_df = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable_df = tickets_df[tickets_df["text"].str.strip() != "..."].copy()
    examples_df = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage agent. "
        "Classify the customer support ticket into one of these exact four categories: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and do not create or invent any new labels."
    )
    few_shot_blocks = "\n\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in examples_df.iterrows()
    )
    few_sys = f"{zero_sys}\n\nExamples:\n{few_shot_blocks}"

    results = {}
    for mode, sys_prompt in [("weak", weak_sys), ("zero_shot", zero_sys), ("few_shot", few_sys)]:
        mock_llm.reset()
        stats = {"total_calls": 0, "rate_limit_retries": 0}

        prompt = ChatPromptTemplate.from_messages([
            ("system", "{sys_msg}"),
            ("human", "{ticket_text}"),
        ])

        def invoke_model(pv):
            return call_llm(lc_messages_to_dicts(pv), stats=stats)

        chain = prompt | invoke_model | StrOutputParser()
        preds = []
        for _, row in readable_df.iterrows():
            out = chain.invoke({"sys_msg": sys_prompt, "ticket_text": row["text"]}).strip()
            preds.append(out)

        valid_cnt = sum(p in VALID_LABELS for p in preds)
        correct_cnt = sum(p == t for p, t in zip(preds, readable_df["true_category"]))
        acc = (correct_cnt / len(readable_df)) * 100
        results[mode] = preds
        print(
            f"  {mode:10s} -> Valid: {valid_cnt}/{len(readable_df)} | "
            f"Correct: {correct_cnt}/{len(readable_df)} ({acc:.2f}%) | "
            f"Recovered 429s: {stats['rate_limit_retries']}"
        )

    out_df = pd.DataFrame({
        "ticket_id": readable_df["ticket_id"].values,
        "true_category": readable_df["true_category"].values,
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    })
    out_df.to_csv(os.path.join(OUT_DIR, "ticket_classification.csv"), index=False)

    wrong = readable_df[readable_df["true_category"] != pd.Series(results["few_shot"], index=readable_df.index)]
    print("\n  Four tickets misclassified by few-shot:")
    for idx, row in wrong.iterrows():
        pred_lbl = results["few_shot"][readable_df.index.get_loc(idx)]
        print(f"    {row['ticket_id']} | true={row['true_category']:12s} | pred={pred_lbl:12s} | text={row['text']}")


# ---------------------------------------------------------------------------
# Task 3: Validated Structured Extraction with Retry
# ---------------------------------------------------------------------------
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demo_pydantic_validation() -> None:
    print("\n=== PART D: TASK 3 - PYDANTIC VALIDATION DEMO ===")
    r1 = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print(f"  1. Coerced urgency='3' -> value={r1.urgency!r}, type={type(r1.urgency).__name__}")

    for label, kwargs in [
        ("2. urgency=9", {"category": "billing", "urgency": 9, "wants_refund": False}),
        ("3. category='refund'", {"category": "refund", "urgency": 2, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**kwargs)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"  {label} -> ValidationError on field={err['loc']}, type={err['type']!r}")


def run_extraction() -> None:
    demo_pydantic_validation()
    tickets_df = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract structured fields from the support ticket.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    mock_llm.reset()
    stats = {"total_calls": 0, "rate_limit_retries": 0}

    first_pass_ok = 0
    retry_ok = 0
    manual_review_cnt = 0
    fail_non_json = 0
    fail_schema = 0

    records_out = []
    for _, row in tickets_df.iterrows():
        tid = row["ticket_id"]
        txt = str(row["text"])
        pv = prompt.invoke({"ticket_text": txt})
        msgs = lc_messages_to_dicts(pv)

        status = "manual_review"
        parsed_obj = None
        attempts_used = 0

        for attempt in range(1, 4):  # initial attempt + up to 2 retries
            attempts_used = attempt
            raw_reply = call_llm(msgs, stats=stats)
            try:
                parsed_obj = parser.parse(raw_reply)
                status = "valid"
                if attempt == 1:
                    first_pass_ok += 1
                else:
                    retry_ok += 1
                break
            except OutputParserException as exc:
                if attempt == 1:
                    # Classify first-attempt failure
                    try:
                        json.loads(raw_reply)
                        fail_schema += 1
                    except Exception:
                        fail_non_json += 1

                msgs.append({"role": "assistant", "content": raw_reply})
                msgs.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

        if status == "manual_review":
            manual_review_cnt += 1

        records_out.append({
            "ticket_id": tid,
            "status": status,
            "attempts": attempts_used,
            "record": json.loads(parsed_obj.model_dump_json()) if parsed_obj else None,
        })

    out_path = os.path.join(OUT_DIR, "ticket_extractions.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records_out:
            f.write(json.dumps(rec) + "\n")

    valid_recs = [r["record"] for r in records_out if r["status"] == "valid"]
    refund_true = sum(1 for r in valid_recs if r["wants_refund"] is True)
    null_sid = sum(1 for r in valid_recs if r["subscriber_id"] is None)

    print("\n  Extraction Run Summary:")
    print(f"    Valid on 1st attempt: {first_pass_ok} | Valid after retry: {retry_ok} | Manual review: {manual_review_cnt}")
    print(f"    1st-attempt failures: {fail_non_json + fail_schema} (non-JSON={fail_non_json}, schema={fail_schema})")
    print(f"    Recovered 429s: {stats['rate_limit_retries']}")
    print(f"    Among {len(valid_recs)} valid records: wants_refund=True -> {refund_true}, null subscriber_id -> {null_sid}")


# ---------------------------------------------------------------------------
# Task 4: Retrieval-Augmented Policy Assistant
# ---------------------------------------------------------------------------
def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping character chunks."""
    step = size - overlap
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def get_embedding_fn():
    """Return SentenceTransformerEmbeddingFunction with ONNXMiniLM_L6_V2 fallback."""
    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    except Exception:
        return embedding_functions.ONNXMiniLM_L6_V2()


def build_policy_collection(collection_name: str, size: int = 400, overlap: int = 60):
    """Build an in-memory ChromaDB collection with cosine distance over policy files."""
    client = chromadb.Client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    ef = get_embedding_fn()
    col = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=ef,
    )

    ids, docs, metas = [], [], []
    counts_per_file = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        chunks = chunk_text(txt, size=size, overlap=overlap)
        counts_per_file[fname] = len(chunks)
        for idx, ch in enumerate(chunks):
            ids.append(f"{fname}::chunk_{idx}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": idx})

    col.add(ids=ids, documents=docs, metadatas=metas)
    return col, counts_per_file


def retrieve(collection, query: str, k: int = 3) -> list[dict]:
    """Retrieve top-k chunks with cosine similarity (1 - distance)."""
    res = collection.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "source": meta["source"],
            "similarity": float(1.0 - dist),
            "text": doc,
        })
    return hits


def keyword_baseline_top1(question: str, policy_texts: dict[str, str]) -> str:
    """Word-overlap baseline using mock_llm.STOP and alphabetical tie-breaking."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file, best_overlap = "", -1
    for fname in sorted(policy_texts.keys()):
        p_words = set(re.findall(r"[a-z]+", policy_texts[fname].lower())) - mock_llm.STOP
        overlap = len(q_words & p_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_file = fname
    return best_file


def run_rag() -> None:
    print("\n=== PART D: TASK 4 - POLICY RAG EVALUATION ===")
    col_400, file_counts = build_policy_collection("policies_400", size=400, overlap=60)
    print(f"  Chunk counts (400/60): total={sum(file_counts.values())} -> {file_counts}")

    policy_texts = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        with open(path, "r", encoding="utf-8") as f:
            policy_texts[os.path.basename(path)] = f.read()

    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")
    ans_df = eval_df[eval_df["expected_file"] != ""]
    unans_df = eval_df[eval_df["expected_file"] == ""]

    top3_hits, top1_hits, kw_top1_hits = 0, 0, 0
    ans_sims, unans_sims = [], []

    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_f = row["expected_file"]
        hits = retrieve(col_400, q, k=3)
        top1_f = hits[0]["source"]
        top1_s = hits[0]["similarity"]

        if exp_f:
            ans_sims.append(top1_s)
            if exp_f in [h["source"] for h in hits]:
                top3_hits += 1
            if exp_f == top1_f:
                top1_hits += 1
            if exp_f == keyword_baseline_top1(q, policy_texts):
                kw_top1_hits += 1
        else:
            unans_sims.append(top1_s)

    print(f"  Answerable Top-3 hits: {top3_hits}/12 | Top-1 hits: {top1_hits}/12 | Keyword Top-1: {kw_top1_hits}/12")
    print(f"  Answerable Top-1 sim range: {min(ans_sims):.3f} to {max(ans_sims):.3f} (mean={sum(ans_sims)/len(ans_sims):.3f})")
    print(f"  Unanswerable Top-1 sims: {[round(s, 3) for s in unans_sims]}")

    # Rejection threshold midpoint between min answerable and max unanswerable
    threshold = round((min(ans_sims) + max(unans_sims)) / 2.0, 3)
    print(f"  Selected rejection threshold: {threshold:.3f} (margin={min(ans_sims) - max(unans_sims):.3f})")

    def answer_question(collection, question: str, use_grounding: bool = True) -> tuple[str, list[str]]:
        hits = retrieve(collection, question, k=3)
        if use_grounding and hits[0]["similarity"] < threshold:
            return "I don't have enough information to answer that.", []

        ctx_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        user_msg = f"CONTEXT:\n{ctx_blocks}\n\nQUESTION:\n{question}"
        if use_grounding:
            sys_msg = (
                "POLICY ASSISTANT. Answer the question using only the context below. "
                "If the context does not contain the answer, say you do not have enough information."
            )
        else:
            sys_msg = "POLICY ASSISTANT. Answer the question."

        ans = call_llm([
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ])
        return ans, [h["source"] for h in hits]

    mock_llm.reset()
    rag_rows = []
    grounded_fact_hits = 0
    unans_fallback_hits = 0

    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_f = row["expected_file"]
        exp_fact = row["expected_fact"]
        hits = retrieve(col_400, q, k=3)

        g_ans, _ = answer_question(col_400, q, use_grounding=True)
        u_ans, _ = answer_question(col_400, q, use_grounding=False)

        if exp_f:
            if exp_fact.lower() in g_ans.lower():
                grounded_fact_hits += 1
        else:
            if g_ans == "I don't have enough information to answer that.":
                unans_fallback_hits += 1

        rag_rows.append({
            "question": q,
            "expected_file": exp_f,
            "top1_source": hits[0]["source"],
            "top1_similarity": round(hits[0]["similarity"], 4),
            "hit_at_3": bool(exp_f in [h["source"] for h in hits]) if exp_f else False,
            "grounded_answer": g_ans,
            "ungrounded_answer": u_ans,
        })

    pd.DataFrame(rag_rows).to_csv(os.path.join(OUT_DIR, "rag_eval.csv"), index=False)
    print(f"  Grounded answers with expected fact: {grounded_fact_hits}/12 | Unanswerable fallbacks: {unans_fallback_hits}/4")

    # Task 4(e): Smaller chunk size comparison (size=200, overlap=30)
    col_200, counts_200 = build_policy_collection("policies_200", size=200, overlap=30)
    mock_llm.reset()
    fact_in_top3_200 = 0
    ans_fact_200 = 0
    for _, row in ans_df.iterrows():
        q = row["question"]
        exp_fact = row["expected_fact"]
        hits_200 = retrieve(col_200, q, k=3)
        joined_top3 = " ".join(h["text"] for h in hits_200)
        if exp_fact.lower() in joined_top3.lower():
            fact_in_top3_200 += 1
        g_ans_200, _ = answer_question(col_200, q, use_grounding=True)
        if exp_fact.lower() in g_ans_200.lower():
            ans_fact_200 += 1

    print(
        f"  Chunk size 200/30 -> Total chunks: {sum(counts_200.values())} | "
        f"Fact in top-3: {fact_in_top3_200}/12 | Grounded answer fact hits: {ans_fact_200}/12"
    )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    run_classification()
    run_extraction()
    run_rag()


if __name__ == "__main__":
    main()
