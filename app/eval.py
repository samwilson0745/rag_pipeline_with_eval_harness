import json
import time
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from app.core.rewriter import rewrite_query
from app.core.retriever import hybrid_retrieve
from app.core.generator import generate_answer

llm = OllamaLLM(model="phi")
embedder = OllamaEmbeddings(model="nomic-embed-text")

# ── Metric 1: Faithfulness ────────────────────────────────────────────────────
# Does the answer only contain claims supported by the retrieved context?

def score_faithfulness(answer: str, contexts: list[str]) -> float:
    context_blob = "\n\n".join(contexts[:3])
    prompt = f"""You are an evaluator. Given a context and an answer, count how many 
sentences in the answer are supported by the context.

Context:
{context_blob[:2000]}

Answer:
{answer[:1000]}

Reply with ONLY a number between 0.0 and 1.0 representing the fraction of answer 
sentences supported by the context. For example: 0.8
Do not explain. Just the number."""

    result = llm.invoke(prompt).strip()
    try:
        score = float(''.join(c for c in result if c.isdigit() or c == '.'))
        return min(max(score, 0.0), 1.0)
    except:
        return 0.5

# ── Metric 2: Context Recall ──────────────────────────────────────────────────
# Did retrieval fetch chunks that contain the ground truth answer?

def score_context_recall(ground_truth: str, contexts: list[str]) -> float:
    context_blob = "\n\n".join(contexts[:3])
    prompt = f"""You are an evaluator. Check if the following context contains 
enough information to produce the ground truth answer.

Context:
{context_blob[:2000]}

Ground Truth Answer:
{ground_truth}

Reply with ONLY a number between 0.0 and 1.0 representing how much of the ground 
truth is covered by the context. For example: 0.7
Do not explain. Just the number."""

    result = llm.invoke(prompt).strip()
    try:
        score = float(''.join(c for c in result if c.isdigit() or c == '.'))
        return min(max(score, 0.0), 1.0)
    except:
        return 0.5

# ── Metric 3: Answer Relevancy ────────────────────────────────────────────────
# Does the answer actually address the question asked?

def score_answer_relevancy(question: str, answer: str) -> float:
    q_vec = embedder.embed_query(question)
    a_vec = embedder.embed_query(answer)

    # cosine similarity
    dot = sum(a * b for a, b in zip(q_vec, a_vec))
    norm_q = sum(x ** 2 for x in q_vec) ** 0.5
    norm_a = sum(x ** 2 for x in a_vec) ** 0.5

    if norm_q == 0 or norm_a == 0:
        return 0.0
    return round(dot / (norm_q * norm_a), 3)

# ── Pipeline runner ───────────────────────────────────────────────────────────

def run_pipeline(question: str) -> dict:
    search_query = rewrite_query(question)
    chunks = hybrid_retrieve(search_query, top_n=5)
    result = generate_answer(question, chunks)
    return {
        "answer": result["answer"],
        "contexts": [c["text"] for c in chunks]
    }

# ── Main eval loop ────────────────────────────────────────────────────────────

def run_eval(dataset_path: str = "eval_dataset.json"):
    with open(dataset_path) as f:
        dataset = json.load(f)

    scores = {
        "faithfulness": [],
        "context_recall": [],
        "answer_relevancy": []
    }

    print(f"Running eval on {len(dataset)} questions...\n")

    for i, item in enumerate(dataset):
        print(f"[{i+1}/{len(dataset)}] {item['question'][:60]}...")

        result = run_pipeline(item["question"])
        answer = result["answer"]
        contexts = result["contexts"]

        f_score = score_faithfulness(answer, contexts)
        r_score = score_context_recall(item["ground_truth"], contexts)
        a_score = score_answer_relevancy(item["question"], answer)

        scores["faithfulness"].append(f_score)
        scores["context_recall"].append(r_score)
        scores["answer_relevancy"].append(a_score)

        print(f"  faithfulness={f_score:.2f}  recall={r_score:.2f}  relevancy={a_score:.2f}")
        time.sleep(0.5)

    avg = {k: round(sum(v) / len(v), 3) for k, v in scores.items()}

    print("\n========== EVAL RESULTS ==========")
    print(f"Faithfulness:     {avg['faithfulness']:.3f}")
    print(f"Context Recall:   {avg['context_recall']:.3f}")
    print(f"Answer Relevancy: {avg['answer_relevancy']:.3f}")
    print("==================================")

    with open("eval_results.json", "w") as f:
        json.dump({**avg, "num_questions": len(dataset)}, f, indent=2)

    print("\nSaved to eval_results.json")
    return avg

if __name__ == "__main__":
    run_eval()