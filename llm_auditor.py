"""Phase 3: agentic RAG data auditor (fully local, no paid APIs).

Pipeline
    1. Ingest the COCO annotation file and the training metrics log.
    2. Turn them into semantic text chunks and embed them (MiniLM) into a
       persistent Chroma vector store.
    3. For each question: retrieve the most relevant chunks, hand them to
       a local LLM (Ollama) and let it call custom Python tools that parse
       the JSON and compute areas / class balance / training health.

Usage
    python llm_auditor.py --demo                  # logged end-to-end demo
    python llm_auditor.py --ask "Is it balanced?" # single question
    python llm_auditor.py                         # interactive chat
Requires the Ollama app running with the model pulled
(``ollama pull qwen2.5:3b``).
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import statistics
import sys
from pathlib import Path

import chromadb
import ollama
from sentence_transformers import SentenceTransformer

LOGGER = logging.getLogger("llm_auditor")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "dataset_audit"
IMAGES_PER_CHUNK = 4
EPOCHS_PER_CHUNK = 5
MAX_CHUNK_CHARS = 900
MAX_TOOL_CHARS = 3000
MAX_TOOL_ROUNDS = 4

SYSTEM_PROMPT = (
    "You are a data auditor for an object-detection dataset (circuit "
    "boards) and its training run. Rules:\n"
    "1. Facts must come from the retrieved context or from tool results. "
    "Never invent numbers.\n"
    "2. Whenever the question needs computing, counting, listing or "
    "checking (small boxes, areas, class imbalance, training health), "
    "call the matching tool instead of guessing.\n"
    "3. Answer concisely in plain language, quote the key numbers, and "
    "mention which chunk ids [id] or tools you relied on. If a tool "
    "result has a 'summary' field, build your answer from it and copy "
    "its numbers exactly.\n"
    "4. If the data does not contain the answer, say so."
)

TOOLS = [
    {"type": "function", "function": {
        "name": "find_small_boxes",
        "description": (
            "Find suspiciously small bounding boxes in the COCO "
            "annotations (area relative to the image area). Returns the "
            "count, share, per-class counts and the smallest examples."),
        "parameters": {"type": "object", "properties": {
            "max_area_ratio": {
                "type": "number",
                "description": "Boxes with area/image_area below this are "
                               "flagged. Default 0.002 (0.2 percent)."},
            "category": {
                "type": "string",
                "description": "Optional class name to restrict to."},
            "limit": {
                "type": "integer",
                "description": "Maximum examples to return. Default 8."},
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "class_balance",
        "description": (
            "Compute annotation counts, shares and images per class and "
            "the imbalance ratio between the largest and smallest class."),
        "parameters": {"type": "object", "properties": {},
                       "required": []}}},
    {"type": "function", "function": {
        "name": "box_area_stats",
        "description": (
            "Compute bounding-box area statistics (pixels and fraction of "
            "image) overall or for one class."),
        "parameters": {"type": "object", "properties": {
            "category": {
                "type": "string",
                "description": "Optional class name to restrict to."},
        }, "required": []}}},
    {"type": "function", "function": {
        "name": "training_summary",
        "description": (
            "Summarise the training metrics log: best epoch, final "
            "epoch, loss gap and signs of overfitting."),
        "parameters": {"type": "object", "properties": {},
                       "required": []}}},
    {"type": "function", "function": {
        "name": "class_report",
        "description": (
            "Compare classes: final per-class AP50 detection quality next "
            "to annotation counts and box sizes. Reports which class is "
            "the weakest/strongest and whether the weakest class also has "
            "the fewest annotations. Use it to explain why a class "
            "detects poorly."),
        "parameters": {"type": "object", "properties": {},
                       "required": []}}},
]


# --------------------------------------------------------------------------
# Data access + tools
# --------------------------------------------------------------------------
class DatasetAudit:
    """Loads COCO + metrics and exposes the auditing tools."""

    def __init__(self, ann_path: Path, metrics_path: Path,
                 final_path: Path) -> None:
        self.coco = json.loads(ann_path.read_text(encoding="utf-8"))
        self.cat_names = {c["id"]: c["name"] for c in self.coco["categories"]}
        self.images = {i["id"]: i for i in self.coco["images"]}
        self.rows = []
        if metrics_path.exists():
            for line in metrics_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.rows.append(json.loads(line))
        self.final = {}
        if final_path.exists():
            self.final = json.loads(final_path.read_text(encoding="utf-8"))

        self.table = []
        for ann in self.coco["annotations"]:
            img = self.images[ann["image_id"]]
            x, y, w, h = ann["bbox"]
            self.table.append({
                "image": img["file_name"],
                "category": self.cat_names[ann["category_id"]],
                "bbox": [round(x), round(y), round(w), round(h)],
                "area_px": float(ann["area"]),
                "area_ratio": float(ann["area"])
                / float(img["width"] * img["height"]),
            })
        self.tools = {
            "find_small_boxes": self.find_small_boxes,
            "class_balance": self.class_balance,
            "box_area_stats": self.box_area_stats,
            "training_summary": self.training_summary,
            "class_report": self.class_report,
        }

    @staticmethod
    def _norm(name: str) -> str:
        return name.strip().lower().replace(" ", "_").replace("-", "_")

    def _select(self, category: str | None) -> list[dict]:
        if not category:
            return self.table
        wanted = self._norm(category)
        return [r for r in self.table if self._norm(r["category"]) == wanted]

    def find_small_boxes(self, max_area_ratio: float = 0.002,
                         category: str | None = None,
                         limit: int = 8) -> dict:
        """Flag boxes whose area is a tiny fraction of the image."""
        rows = self._select(category)
        small = sorted((r for r in rows if r["area_ratio"] < max_area_ratio),
                       key=lambda r: r["area_ratio"])
        by_class: dict[str, int] = {}
        for row in small:
            by_class[row["category"]] = by_class.get(row["category"], 0) + 1
        return {
            "threshold_area_ratio": max_area_ratio,
            "threshold_percent_of_image": round(max_area_ratio * 100, 3),
            "category_filter": category,
            "annotations_checked": len(rows),
            "small_count": len(small),
            "small_percent": round(100 * len(small) / max(len(rows), 1), 2),
            "small_by_class": by_class,
            "smallest_examples": [
                {"image": r["image"], "category": r["category"],
                 "bbox_xywh": r["bbox"], "area_px": round(r["area_px"], 1),
                 "area_ratio": round(r["area_ratio"], 5)}
                for r in small[:limit]],
        }

    def class_balance(self) -> dict:
        """Counts, shares and imbalance ratio per class."""
        total = len(self.table)
        counts = {name: 0 for name in self.cat_names.values()}
        images: dict[str, set] = {name: set() for name in counts}
        for row in self.table:
            counts[row["category"]] += 1
            images[row["category"]].add(row["image"])
        nonzero = [c for c in counts.values() if c > 0]
        ratio = max(nonzero) / min(nonzero) if nonzero else 0.0
        if ratio >= 5:
            verdict = "severely imbalanced"
        elif ratio >= 2:
            verdict = "moderately imbalanced"
        else:
            verdict = "reasonably balanced"
        return {
            "total_annotations": total,
            "per_class": {
                name: {"annotations": counts[name],
                       "percent": round(100 * counts[name] / max(total, 1), 2),
                       "images_containing": len(images[name])}
                for name in counts},
            "imbalance_ratio_max_to_min": round(ratio, 2),
            "verdict": verdict,
        }

    def box_area_stats(self, category: str | None = None) -> dict:
        """Area statistics overall or for one class."""
        rows = self._select(category)
        if not rows:
            return {"error": f"no annotations for category {category!r}"}
        areas = [r["area_px"] for r in rows]
        ratios = [r["area_ratio"] for r in rows]
        return {
            "category_filter": category,
            "count": len(rows),
            "area_px": {"min": round(min(areas), 1),
                        "median": round(statistics.median(areas), 1),
                        "mean": round(statistics.fmean(areas), 1),
                        "max": round(max(areas), 1)},
            "area_ratio": {"min": round(min(ratios), 5),
                           "median": round(statistics.median(ratios), 5),
                           "mean": round(statistics.fmean(ratios), 5),
                           "max": round(max(ratios), 5)},
        }

    def training_summary(self) -> dict:
        """Best/final epochs, loss gap and an overfitting indication."""
        if not self.rows:
            return {"error": "training metrics log is empty"}
        best_map = max(self.rows, key=lambda r: r["val_map50"])
        best_loss = min(self.rows, key=lambda r: r["val_loss"])
        last = self.rows[-1]
        first_pos = next((r["epoch"] for r in self.rows
                          if r["val_map50"] > 0), None)
        gap = last["val_loss"] - last["train_loss"]
        rising = last["val_loss"] > best_loss["val_loss"] * 1.05
        return {
            "epochs_run": len(self.rows),
            "best_val_map50": round(best_map["val_map50"], 4),
            "best_val_map50_epoch": best_map["epoch"],
            "lowest_val_loss": round(best_loss["val_loss"], 4),
            "lowest_val_loss_epoch": best_loss["epoch"],
            "first_epoch_with_nonzero_map": first_pos,
            "final_train_loss": round(last["train_loss"], 4),
            "final_val_loss": round(last["val_loss"], 4),
            "final_val_minus_train_loss": round(gap, 4),
            "val_loss_rising_after_minimum": rising,
            "overfitting_assessment": (
                "validation loss rose more than 5 percent above its "
                "minimum: possible overfitting" if rising else
                "no strong overfitting signal in validation loss"),
        }

    def class_report(self) -> dict:
        """Per-class AP50 next to annotation counts and box sizes."""
        ap50 = self.final.get("ap50_per_class") or {}
        total = len(self.table)
        report = {}
        for name in self.cat_names.values():
            rows = self._select(name)
            ratios = [r["area_ratio"] for r in rows]
            report[name] = {
                "ap50": ap50.get(name),
                "annotations": len(rows),
                "percent_of_annotations": round(
                    100 * len(rows) / max(total, 1), 2),
                "median_area_ratio": (
                    round(statistics.median(ratios), 5) if ratios else None),
            }
        result: dict = {"total_annotations": total, "per_class": report}
        scored = {n: v["ap50"] for n, v in report.items()
                  if v["ap50"] is not None}
        if scored:
            weakest = min(scored, key=scored.get)
            strongest = max(scored, key=scored.get)
            fewest = min(report, key=lambda n: report[n]["annotations"])
            weak = report[weakest]
            parts = [f"{weakest} has the lowest AP50 ({scored[weakest]}) "
                     f"of {len(scored)} classes."]
            if weakest == fewest:
                parts.append(
                    f"It also has the fewest annotations "
                    f"({weak['annotations']} of {total}, "
                    f"{weak['percent_of_annotations']}%), so scarce "
                    f"training data is a likely cause.")
            else:
                parts.append(
                    f"It does not have the fewest annotations "
                    f"({weak['annotations']} of {total}); the fewest is "
                    f"{fewest}.")
            sizes = ", ".join(f"{n} {v['median_area_ratio']}"
                              for n, v in report.items())
            parts.append("Median box area as a fraction of the image: "
                         f"{sizes}.")
            result.update({
                "weakest_class_by_ap50": weakest,
                "strongest_class_by_ap50": strongest,
                "class_with_fewest_annotations": fewest,
                "weakest_class_has_fewest_annotations": weakest == fewest,
                "summary": " ".join(parts),
            })
        return result


def run_tool(audit: DatasetAudit, name: str, arguments: dict) -> dict:
    """Execute a tool call safely, dropping arguments it does not accept."""
    func = audit.tools.get(name)
    if func is None:
        return {"error": f"unknown tool {name!r}"}
    accepted = inspect.signature(func).parameters
    clean = {k: v for k, v in (arguments or {}).items() if k in accepted}
    try:
        if "max_area_ratio" in clean:
            clean["max_area_ratio"] = float(clean["max_area_ratio"])
        if "limit" in clean:
            clean["limit"] = int(clean["limit"])
        return func(**clean)
    except Exception as exc:  # report to the LLM instead of crashing
        return {"error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------
# Chunking, embedding, retrieval
# --------------------------------------------------------------------------
def build_chunks(audit: DatasetAudit) -> list[dict]:
    """Semantic chunks: overview, per-class stats, images, training."""
    chunks: list[dict] = []
    coco = audit.coco
    widths = [i["width"] for i in coco["images"]]
    heights = [i["height"] for i in coco["images"]]
    per_image = {i["id"]: 0 for i in coco["images"]}
    for ann in coco["annotations"]:
        per_image[ann["image_id"]] += 1
    chunks.append({
        "id": "dataset-overview", "meta": {"type": "overview"},
        "text": (
            f"Dataset overview: {len(coco['images'])} images and "
            f"{len(coco['annotations'])} bounding-box annotations in COCO "
            f"format with {len(coco['categories'])} classes: "
            f"{', '.join(audit.cat_names.values())}. Image width "
            f"{min(widths)}-{max(widths)} px, height "
            f"{min(heights)}-{max(heights)} px. Annotations per image: "
            f"mean {statistics.fmean(per_image.values()):.2f}, max "
            f"{max(per_image.values())}. Labels were generated "
            f"automatically with zero-shot Grounding DINO.")})

    for name in audit.cat_names.values():
        stats = audit.box_area_stats(name)
        if "error" in stats:
            text = f"Class '{name}' has no annotations."
        else:
            share = 100 * stats["count"] / max(len(audit.table), 1)
            text = (
                f"Class '{name}': {stats['count']} annotations "
                f"({share:.1f}% of all). Box area in pixels: min "
                f"{stats['area_px']['min']}, median "
                f"{stats['area_px']['median']}, mean "
                f"{stats['area_px']['mean']}, max {stats['area_px']['max']}."
                f" Area as fraction of image: median "
                f"{stats['area_ratio']['median']}, min "
                f"{stats['area_ratio']['min']}.")
        chunks.append({"id": f"class-{name}",
                       "meta": {"type": "class_stats"}, "text": text})

    by_image: dict[str, list[dict]] = {}
    for row in audit.table:
        by_image.setdefault(row["image"], []).append(row)
    names = sorted(img["file_name"] for img in coco["images"])
    sizes = {i["file_name"]: (i["width"], i["height"])
             for i in coco["images"]}
    for start in range(0, len(names), IMAGES_PER_CHUNK):
        group = names[start:start + IMAGES_PER_CHUNK]
        lines = []
        for fname in group:
            width, height = sizes[fname]
            boxes = "; ".join(
                f"{r['category']} bbox{r['bbox']} area_ratio="
                f"{r['area_ratio']:.4f}" for r in by_image.get(fname, []))
            lines.append(f"{fname} ({width}x{height}): {boxes or 'no boxes'}")
        chunks.append({
            "id": f"images-{start // IMAGES_PER_CHUNK:03d}",
            "meta": {"type": "image_annotations"},
            "text": "Annotations for images. " + " | ".join(lines)})

    rows = audit.rows
    if rows:
        summary = audit.training_summary()
        chunks.append({
            "id": "training-overview", "meta": {"type": "training"},
            "text": (
                f"Training overview: {summary['epochs_run']} epochs. Best "
                f"validation mAP@0.5 {summary['best_val_map50']} at epoch "
                f"{summary['best_val_map50_epoch']}. Lowest validation "
                f"loss {summary['lowest_val_loss']} at epoch "
                f"{summary['lowest_val_loss_epoch']}. Final train loss "
                f"{summary['final_train_loss']}, final validation loss "
                f"{summary['final_val_loss']}. "
                f"{summary['overfitting_assessment']}.")})
        for start in range(0, len(rows), EPOCHS_PER_CHUNK):
            window = rows[start:start + EPOCHS_PER_CHUNK]
            lines = [
                f"epoch {r['epoch']}: train_loss {r['train_loss']:.3f} "
                f"val_loss {r['val_loss']:.3f} val_map50 "
                f"{r['val_map50']:.3f} lr {r['lr']:.1e}" for r in window]
            chunks.append({
                "id": f"epochs-{window[0]['epoch']:03d}-"
                      f"{window[-1]['epoch']:03d}",
                "meta": {"type": "training_epochs"},
                "text": "Training metrics. " + "; ".join(lines)})
    if audit.final:
        chunks.append({
            "id": "final-metrics", "meta": {"type": "training"},
            "text": ("Final evaluation of the best checkpoint: "
                     + json.dumps(audit.final))})
    return chunks


def build_index(chunks: list[dict], embedder: SentenceTransformer,
                store_dir: Path):
    """(Re)create the Chroma collection and embed every chunk."""
    client = chromadb.PersistentClient(path=str(store_dir))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:  # collection did not exist yet
        pass
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    vectors = embedder.encode([c["text"] for c in chunks],
                              normalize_embeddings=True,
                              show_progress_bar=False)
    collection.add(ids=[c["id"] for c in chunks],
                   documents=[c["text"] for c in chunks],
                   embeddings=vectors.tolist(),
                   metadatas=[c["meta"] for c in chunks])
    LOGGER.info("Indexed %d chunks into %s", len(chunks), store_dir)
    return collection


def retrieve(collection, embedder: SentenceTransformer, question: str,
             top_k: int) -> list[dict]:
    """Return the top_k chunks most similar to the question."""
    vector = embedder.encode([question], normalize_embeddings=True)
    result = collection.query(query_embeddings=vector.tolist(),
                              n_results=top_k)
    return [{"id": cid, "text": doc, "distance": dist}
            for cid, doc, dist in zip(result["ids"][0],
                                      result["documents"][0],
                                      result["distances"][0])]


# --------------------------------------------------------------------------
# LLM interaction
# --------------------------------------------------------------------------
def chat(model: str, messages: list, use_tools: bool = True):
    """One call to the local Ollama model."""
    try:
        response = ollama.chat(
            model=model, messages=messages,
            tools=TOOLS if use_tools else None,
            options={"temperature": 0, "num_ctx": 6144})
    except Exception as exc:
        raise RuntimeError(
            f"Could not reach Ollama model '{model}': {exc}. Make sure the "
            f"Ollama app is running and you ran 'ollama pull {model}'."
        ) from exc
    return response.message


def answer_question(question: str, collection, embedder, audit: DatasetAudit,
                    model: str, top_k: int = 4,
                    require_tool: bool = False) -> dict:
    """Retrieve context, let the LLM call tools, return the full trace."""
    hits = retrieve(collection, embedder, question, top_k)
    context = "\n\n".join(f"[{h['id']}] {h['text'][:MAX_CHUNK_CHARS]}"
                          for h in hits)
    messages: list = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",
         "content": f"Retrieved context:\n{context}\n\nQuestion: {question}"},
    ]
    tool_log: list[dict] = []
    nudged = False
    final_text = ""
    for _ in range(MAX_TOOL_ROUNDS):
        message = chat(model, messages)
        calls = message.tool_calls or []
        if not calls:
            if require_tool and not tool_log and not nudged:
                nudged = True
                messages.append(message)
                messages.append({
                    "role": "user",
                    "content": "Call the most relevant tool now to answer "
                               "with computed numbers."})
                continue
            final_text = message.content or ""
            break
        messages.append(message)
        for call in calls:
            name = call.function.name
            arguments = dict(call.function.arguments or {})
            result = run_tool(audit, name, arguments)
            tool_log.append({"tool": name, "arguments": arguments,
                             "result": result})
            messages.append({
                "role": "tool", "tool_name": name,
                "content": json.dumps(result)[:MAX_TOOL_CHARS]})
    else:
        final_text = chat(model, messages, use_tools=False).content or ""
    return {"question": question, "answer": final_text.strip(),
            "sources": [h["id"] for h in hits], "tool_calls": tool_log}


def format_result(result: dict) -> str:
    """Readable markdown for console output and the demo log."""
    lines = [f"### Q: {result['question']}", "",
             f"Retrieved chunks: {', '.join(result['sources'])}", ""]
    if result["tool_calls"]:
        for call in result["tool_calls"]:
            lines.append(f"Tool call: `{call['tool']}` with arguments "
                         f"`{json.dumps(call['arguments'])}`")
            lines.append("Tool result: "
                         f"`{json.dumps(call['result'])[:700]}`")
        lines.append("")
    else:
        lines += ["Tool call: none", ""]
    lines += ["Answer:", result["answer"] or "(empty answer)", ""]
    return "\n".join(lines)


DEMO_QUESTIONS = [
    # (question, require_tool)
    ("Are there suspiciously small bounding boxes in the dataset? "
     "Which classes do they belong to?", True),
    ("Is the dataset balanced across the classes? How large is the "
     "imbalance?", True),
    ("How did the training go, and is there any sign of overfitting?",
     False),
    ("Using the final per-class AP50 results, which class has the "
     "weakest detection quality, and could the class counts and box "
     "sizes explain that?", True),
]


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ann", type=Path,
                        default=Path("data/annotations/instances.json"))
    parser.add_argument("--metrics", type=Path,
                        default=Path("logs/training_metrics.jsonl"))
    parser.add_argument("--final", type=Path,
                        default=Path("logs/final_metrics.json"))
    parser.add_argument("--store", type=Path, default=Path("vector_store"))
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--ask", help="ask one question and exit")
    parser.add_argument("--demo", action="store_true",
                        help="run the scripted demo and log it")
    parser.add_argument("--demo-log", type=Path,
                        default=Path("logs/auditor_demo.md"))
    return parser.parse_args()


def main() -> int:
    """Build the index, then run demo / single question / chat."""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")
    args = parse_args()
    audit = DatasetAudit(args.ann, args.metrics, args.final)
    embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
    collection = build_index(build_chunks(audit), embedder, args.store)

    try:
        ollama.list()
    except Exception as exc:
        LOGGER.error("Ollama is not reachable (%s). Open the Ollama app "
                     "and run this again.", exc)
        return 1

    if args.ask:
        result = answer_question(args.ask, collection, embedder, audit,
                                 args.model, args.top_k)
        print(format_result(result))
        return 0

    if args.demo:
        parts = ["# Data auditor demo run", "",
                 f"Model: {args.model} | embeddings: {EMBED_MODEL}", ""]
        for question, require_tool in DEMO_QUESTIONS:
            LOGGER.info("Demo question: %s", question)
            result = answer_question(question, collection, embedder, audit,
                                     args.model, args.top_k, require_tool)
            text = format_result(result)
            print(text)
            parts.append(text)
        args.demo_log.parent.mkdir(parents=True, exist_ok=True)
        args.demo_log.write_text("\n".join(parts), encoding="utf-8")
        LOGGER.info("Demo transcript saved to %s", args.demo_log)
        return 0

    print("Data auditor ready. Ask about the dataset or training run "
          "(type 'exit' to quit).")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit", ""}:
            break
        result = answer_question(question, collection, embedder, audit,
                                 args.model, args.top_k)
        print("\n" + format_result(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())