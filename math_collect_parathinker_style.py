#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ParaThinker-style parallel reasoning data collector for math questions.
"""

import argparse
import json
import os
import random
import re
import sys
import time
from typing import Dict, Iterable, List, Optional, Tuple

from transformers import AutoTokenizer

# vLLM only
from vllm import LLM, SamplingParams  # type: ignore


# ----------------------------
# Utilities
# ----------------------------

def log(msg: str):
    sys.stderr.write(f"[collector] {msg}\n")
    sys.stderr.flush()


def read_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                # Fallback: treat as plain text question
                yield {"id": None, "question": line}


def sanitize_block_tags(s: str, tag: str) -> str:
    # Remove stray ASCII <tag> or </tag> and common CJK bracketed variants
    s = re.sub(fr"(?is)<\s*/\s*{tag}\s*>", "", s)
    s = re.sub(fr"(?is)<\s*{tag}\s*>", "", s)
    s = re.sub(fr"《\s*/\s*{tag}\s*》", "", s, flags=re.IGNORECASE)
    s = re.sub(fr"《\s*{tag}\s*》", "", s, flags=re.IGNORECASE)
    # Normalize line endings
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    return s.strip()


def extract_tagged(text: str, tag: str) -> Optional[str]:
    # Prefer first well-formed ASCII block
    m = re.search(fr"(?is)<\s*{tag}\s*>(.*?)</\s*{tag}\s*>", text)
    if m:
        return sanitize_block_tags(m.group(1), tag)
    # Fallback to CJK《tag》…《/tag》
    m2 = re.search(fr"(?is)《\s*{tag}\s*》(.*?)《\s*/\s*{tag}\s*》", text)
    if m2:
        return sanitize_block_tags(m2.group(1), tag)
    return None


def clean_think(text: str) -> str:
    body = extract_tagged(text, "think")
    if body is None:
        candidate = sanitize_block_tags(text, "think")
    else:
        candidate = body
    # Remove embedded final blocks or trailing finals
    candidate = re.sub(r"(?is)<\s*final\s*>.*?</\s*final\s*>", "", candidate)
    candidate = re.sub(r"(?is)《\s*final\s*》.*?《\s*/\s*final\s*》", "", candidate)
    candidate = re.sub(r"(?is)<\s*final\s*>.*$", "", candidate)
    candidate = re.sub(r"(?is)《\s*final\s*》.*$", "", candidate)
    # Remove tool/function call artifacts and code fences
    for t in ["tool_call", "tool_response", "tool_result", "function_call", "assistant_tools_call", "function"]:
        candidate = re.sub(fr"(?is)<\s*{t}.*?>.*?</\s*{t}\s*>", "", candidate)
        candidate = re.sub(fr"(?is)<\s*{t}.*?>", "", candidate)
        candidate = re.sub(fr"(?is)</\s*{t}\s*>", "", candidate)
        candidate = re.sub(fr"(?is)《\s*{t}\s*》.*?《\s*/\s*{t}\s*》", "", candidate)
        candidate = re.sub(fr"(?is)《\s*{t}\s*》", "", candidate)
        candidate = re.sub(fr"(?is)《\s*/\s*{t}\s*》", "", candidate)
    candidate = re.sub(r"(?m)^```.*$", "", candidate)
    return candidate.strip()


def majority_vote(values: List[str]) -> Optional[str]:
    counts: Dict[str, int] = {}
    for v in values:
        key = v.strip()
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        return None
    # Pick the most frequent; ties resolved by first occurrence order
    best = sorted(counts.items(), key=lambda kv: (-kv[1], values.index(kv[0])))
    return best[0][0]


# ----------------------------
# Prompt templates
# ----------------------------

THINK_SYSTEM_PROMPT = (
    "You are a careful math teacher. For each question, you must first show a SHORT, CLEAR, concise reasoning trace inside <think>...</think>. Strict rules: no tools or tool calls, no function calls, no JSON, no code fences, and never output <tool_call> or similar. No extra text."
)

THINK_USER_TEMPLATE = (
    "Question:\n{q}\n\n"
    "Solve step-by-step in <think>...</think>."
)


def build_chat_messages(question: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": THINK_SYSTEM_PROMPT},
        {"role": "user", "content": THINK_USER_TEMPLATE.format(q=question)},
    ]


# ----------------------------
# Main pipeline (vLLM batching)
# ----------------------------

def pack_parathinker_style(thinks: List[str], standard_answer: str) -> str:
    # Use ASCII <think i> tokens and a fixed-format <summary>…</summary> sentence with boxed answer.
    parts: List[str] = []
    for i, r in enumerate(thinks, start=1):
        parts.append(f"<think {i}>\n{r}\n</think {i}>")
    summary_text = f"By analyzing multiple reasoning processes above, I concluded that: The final answer is \\boxed{{{standard_answer}}}."
    parts.append(f"<summary>\n{summary_text}\n</summary>")
    return "\n".join(parts)


def _load_done_keys(path: str, id_field: str, question_field: str):
    done_ids = set()
    done_qs = set()
    if not os.path.exists(path):
        return done_ids, done_qs
    try:
        for obj in read_jsonl(path):
            if obj.get(id_field) is not None:
                try:
                    done_ids.add(str(obj.get(id_field)))
                except Exception:
                    pass
            q = obj.get(question_field) or obj.get("question")
            if isinstance(q, str) and q.strip():
                done_qs.add(q.strip())
    except Exception:
        pass
    return done_ids, done_qs


def run(args):
    # vLLM backend + batching
    log(f"Loading tokenizer (for chat template): {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    tp_size = args.tp if args.tp is not None else int(os.environ.get("VLLM_TP_SIZE", "1"))
    log(f"Initializing vLLM with tensor_parallel_size={tp_size}")
    llm = LLM(
        model=args.model,
        trust_remote_code=args.trust_remote_code,
        tensor_parallel_size=tp_size,
        dtype="bfloat16",
        enforce_eager=False,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    # Resume support: if --resume and output exists, append; also load done keys to skip.
    mode = "a" if (getattr(args, "resume", False) and os.path.exists(args.output)) else "w"
    out_f = open(args.output, mode, encoding="utf-8")

    # Preload items to enable batching across questions
    items: List[Dict] = [rec for rec in read_jsonl(args.input)]
    indexed_items: List[Tuple[int, Dict]] = list(enumerate(items))

    # Build skip sets from existing output if resuming
    done_ids, done_qs = _load_done_keys(args.output, args.id_field, args.question_field)
    if done_ids or done_qs:
        log(f"Resume: found {len(done_ids)} existing ids and {len(done_qs)} questions to skip.")

    # Filter to work list preserving original index for stable seeds/ids
    work_items: List[Tuple[int, Dict]] = []
    for orig_idx, rec in indexed_items:
        qid_val = rec.get(args.id_field, orig_idx)
        qtext = (rec.get(args.question_field) or rec.get("question") or "").strip()
        if qid_val is not None and str(qid_val) in done_ids:
            continue
        if qtext and qtext in done_qs:
            continue
        work_items.append((orig_idx, rec))

    random.seed(args.seed)
    base_seed = args.seed
    wrote = 0
    t0 = time.time()

    for batch_start in range(0, len(work_items), args.batch_size):
        batch_items = work_items[batch_start: batch_start + args.batch_size]
        if not batch_items:
            break

        prompts: List[str] = []
        params_list: List[SamplingParams] = []
        meta: List[Tuple[int, int]] = []  # (local_q_idx, sample_j)

        # Build prompts for this batch
        for local_idx, (orig_idx, rec) in enumerate(batch_items):
            question = (rec.get(args.question_field) or rec.get("question") or "").strip()
            if not question:
                continue
            messages = build_chat_messages(question)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            global_q_idx = orig_idx
            for j in range(args.n_samples):
                if args.temp_jitter > 0:
                    tmin = max(0.05, args.temperature - args.temp_jitter)
                    tmax = args.temperature + args.temp_jitter
                    t_use = random.uniform(tmin, tmax)
                else:
                    t_use = args.temperature
                seed_j = base_seed + global_q_idx * 10007 + j * 9973
                sp = SamplingParams(
                    temperature=t_use,
                    top_p=args.top_p,
                    max_tokens=args.max_new_tokens,
                    stop=["</final>"],
                    seed=seed_j,
                )
                prompts.append(prompt)
                params_list.append(sp)
                meta.append((local_idx, j))

        if not prompts:
            continue

        outputs = llm.generate(prompts, params_list)

        # Collate outputs per question
        collated_thinks: List[List[str]] = [[] for _ in batch_items]

        for out, (local_idx, j) in zip(outputs, meta):
            text = out.outputs[0].text
            print(text)
            think_body = clean_think(text)

            # Token caps
            ids_th = tokenizer(think_body, add_special_tokens=False)["input_ids"]
            if len(ids_th) > args.max_think_tokens:
                ids_th = ids_th[:args.max_think_tokens]
                think_body = tokenizer.decode(ids_th, skip_special_tokens=True).strip()

            collated_thinks[local_idx].append(think_body)

        # Emit records
        for local_idx, (orig_idx, rec) in enumerate(batch_items):
            qid = rec.get(args.id_field, orig_idx)
            question = (rec.get(args.question_field) or rec.get("question") or "").strip()
            std_answer = rec.get(args.answer_field) if args.answer_field else None

            thinks = collated_thinks[local_idx]

            if std_answer is None or (isinstance(std_answer, str) and not std_answer.strip()):
                raise ValueError(
                    f"Missing or empty answer for question id={qid}. "
                    f"Ensure field '{args.answer_field}' is present in the input data."
                )
            if isinstance(std_answer, str):
                summary_answer = std_answer.strip()
            else:
                summary_answer = str(std_answer)

            packed_text = pack_parathinker_style(thinks, summary_answer)

            out_obj = {
                "id": qid,
                "question": question,
                "n_runs": len(thinks),
                "teacher_runs": [
                    {"run_id": i, "think": thinks[i]} for i in range(len(thinks))
                ],
                "packed": packed_text,
                "summary": summary_answer,
            }
            out_f.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
            wrote += 1

        dt = time.time() - t0
        log(f"Processed {wrote} questions; batch_size={args.batch_size}, prompts={len(prompts)}; {dt:.1f}s")

    out_f.close()
    log(f"Done. {wrote} lines written to {args.output}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect 3 teacher runs per math question (vLLM) and pack ParaThinker-style.")
    p.add_argument("--input", required=True, help="Input JSONL with {id, question[, answer]}.")
    p.add_argument("--output", required=True, help="Output JSONL path.")

    # Fields
    p.add_argument("--id_field", default="id")
    p.add_argument("--question_field", default="question")
    p.add_argument(
        "--answer_field",
        default="answer",
        help="Field name for the standard answer (default: 'answer').",
    )

    # Model (vLLM only)
    p.add_argument("--model", default="Qwen/Qwen3-VL-32B-Thinking")
    p.add_argument("--trust_remote_code", action="store_true")

    # Sampling
    p.add_argument("--n_samples", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.8)
    p.add_argument("--temp_jitter", type=float, default=0.15)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--max_think_tokens", type=int, default=768)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=8, help="Number of questions per vLLM batch (each emits n_samples prompts).")
    p.add_argument("--tp", type=int, default=None, help="vLLM tensor parallel size (number of GPUs). Defaults to env VLLM_TP_SIZE or 1.")
    p.add_argument("--resume", action="store_true", help="If set, skip questions already present in --output and append new results.")

    return p.parse_args()


def main():
    args = parse_args()
    log(f"vLLM | Model: {args.model} | n_samples: {args.n_samples} | batch_size: {args.batch_size}")
    run(args)


if __name__ == "__main__":
    main()
