"""Our own recall@k, to measure retrieval quality while we work."""
from src.models import (AnsweredQuestion, MinimalSource, RagDataset,
                        StudentSearchResults)

MIN_IOU = 0.05


def iou(a: MinimalSource, b: MinimalSource) -> float:
    """Intersection over union of two character ranges."""
    if a.file_path != b.file_path:
        return 0.0
    inter = (min(a.last_character_index, b.last_character_index)
             - max(a.first_character_index, b.first_character_index))
    if inter <= 0:
        return 0.0
    union = (max(a.last_character_index, b.last_character_index)
             - min(a.first_character_index, b.first_character_index))
    return inter / union


def question_recall(gold: list[MinimalSource],
                    found: list[MinimalSource]) -> float:
    """Share of the correct sources matched by one of the found sources."""
    if not gold:
        return 1.0
    hits = sum(1 for g in gold if any(iou(g, f) >= MIN_IOU for f in found))
    return hits / len(gold)


def recall_at_k(results: StudentSearchResults, dataset: RagDataset,
                ks: list[int]) -> dict[int, float]:
    """Average recall of the whole dataset, for each k of ks."""
    gold = {q.question_id: q.sources for q in dataset.rag_questions
            if isinstance(q, AnsweredQuestion)}
    if not gold:
        raise ValueError("the dataset has no answered question "
                         "(use a file from AnsweredQuestions/)")
    totals = {k: 0.0 for k in ks}
    count = 0
    for result in results.search_results:
        if result.question_id not in gold:
            continue
        count += 1
        for k in ks:
            totals[k] += question_recall(gold[result.question_id],
                                         result.retrieved_sources[:k])
    if count == 0:
        raise ValueError("no question in common between the results "
                         "and the dataset")
    return {k: totals[k] / count for k in ks}
