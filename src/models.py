"""Pydantic data models exchanged between the stages of the pipeline."""

import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A piece of a file: its path and a character range inside it."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question without any answer yet."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its ground-truth sources and answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of questions (answered or not)."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The sources retrieved for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """The sources retrieved for one question plus the generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Output of the search_dataset command."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of the answer_dataset command."""

    search_results: list[MinimalAnswer]
    k: int
