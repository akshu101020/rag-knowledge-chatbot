"""Query pipeline: (condense follow-up) -> retrieve -> build grounded prompt -> generate.

Built with LangChain Expression Language (LCEL). In ``extractive`` mode (no LLM
configured) the generator is replaced by a sentence-ranking extractive answerer so the
whole system still works offline.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from rag_chatbot.config import Settings
from rag_chatbot.embeddings import tokenize
from rag_chatbot.vectorstore import ScoredChunk, VectorIndex

SYSTEM_PROMPT = """You are a knowledge-base assistant. Answer the user's question using ONLY the context below.

Rules:
- Cite the sources you use inline with their bracketed numbers, e.g. [1] or [2][3].
- If the context does not contain the answer, say "I couldn't find that in the uploaded documents." Do not guess.
- Be concise and precise. Use bullet points for lists of facts or steps.

Context:
{context}"""

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Rewrite the user's latest message as a standalone question that can be understood without the "
                   "conversation. Keep names and specifics. Return ONLY the rewritten question."),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), MessagesPlaceholder("history"), ("human", "{question}")]
)

NO_DOCS_ANSWER = "I couldn't find that in the uploaded documents."


@dataclass
class Source:
    index: int
    source: str
    score: float
    snippet: str
    page: int | None = None
    section: str | None = None
    chunk_id: str | None = None


@dataclass
class RAGResponse:
    answer: str
    sources: list[Source] = field(default_factory=list)
    standalone_question: str | None = None


def format_context(chunks: list[ScoredChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        meta = c.document.metadata
        location = meta.get("source", "unknown")
        if meta.get("page"):
            location += f", page {meta['page']}"
        if meta.get("section"):
            location += f", section '{meta['section']}'"
        blocks.append(f"[{i}] ({location})\n{c.document.page_content}")
    return "\n\n".join(blocks)


def to_sources(chunks: list[ScoredChunk]) -> list[Source]:
    out = []
    for i, c in enumerate(chunks, start=1):
        m = c.document.metadata
        text = c.document.page_content
        out.append(
            Source(
                index=i,
                source=m.get("source", "unknown"),
                score=round(c.score, 4),
                snippet=text[:300] + ("…" if len(text) > 300 else ""),
                page=m.get("page"),
                section=m.get("section"),
                chunk_id=m.get("chunk_id"),
            )
        )
    return out


_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def extractive_answer(question: str, chunks: list[ScoredChunk], max_sentences: int = 3) -> str:
    """Pick the sentences that overlap most with the question, citing their chunk."""
    q_terms = set(tokenize(question))
    if not q_terms:
        return NO_DOCS_ANSWER
    candidates: list[tuple[float, int, int, str]] = []
    for ci, chunk in enumerate(chunks, start=1):
        for si, sentence in enumerate(_SENTENCE.split(chunk.document.page_content)):
            if sentence.lstrip().startswith("#"):  # markdown heading, not an answer
                continue
            sentence = sentence.strip(" -*\t")
            if len(sentence) < 20:
                continue
            terms = set(tokenize(sentence))
            overlap = len(q_terms & terms)
            if overlap == 0:
                continue
            score = overlap / len(q_terms) + 0.25 * chunk.score - 0.001 * si
            candidates.append((score, ci, si, sentence))
    if not candidates:
        return NO_DOCS_ANSWER
    best = sorted(candidates, reverse=True)[:max_sentences]
    best.sort(key=lambda c: (c[1], c[2]))  # keep document order for readability
    lines = [f"{s.rstrip('.')}. [{ci}]" for _, ci, _, s in best]
    return "Based on the documents:\n\n" + "\n".join(f"- {line}" for line in lines)


class RAGChain:
    def __init__(self, settings: Settings, index: VectorIndex, llm: BaseChatModel | None):
        self.settings = settings
        self.index = index
        self.llm = llm
        if llm is not None:
            self._condense = CONDENSE_PROMPT | llm | StrOutputParser()
            self._answer = ANSWER_PROMPT | llm | StrOutputParser()

    @property
    def mode(self) -> str:
        return "llm" if self.llm is not None else "extractive"

    def _history(self, history: list[tuple[str, str]] | None) -> list[BaseMessage]:
        msgs: list[BaseMessage] = []
        for user, assistant in (history or [])[-self.settings.max_history_turns:]:
            msgs.extend([HumanMessage(user), AIMessage(assistant)])
        return msgs

    def condense(self, question: str, history: list[tuple[str, str]] | None) -> str:
        if not history:
            return question
        if self.llm is None:
            # Offline fallback: carry the previous question's keywords forward.
            return f"{history[-1][0]} {question}"
        return self._condense.invoke({"question": question, "history": self._history(history)}).strip() or question

    def retrieve(self, question: str) -> list[ScoredChunk]:
        s = self.settings
        return self.index.search(question, k=s.top_k, fetch_k=s.fetch_k, use_mmr=s.use_mmr,
                                 mmr_lambda=s.mmr_lambda, score_threshold=s.score_threshold)

    def ask(self, question: str, history: list[tuple[str, str]] | None = None) -> RAGResponse:
        standalone = self.condense(question, history)
        chunks = self.retrieve(standalone)
        if not chunks:
            return RAGResponse(NO_DOCS_ANSWER, [], standalone)
        if self.llm is None:
            answer = extractive_answer(standalone, chunks)
        else:
            answer = self._answer.invoke(
                {"context": format_context(chunks), "question": question, "history": self._history(history)}
            )
        return RAGResponse(answer.strip(), to_sources(chunks), standalone)

    def stream(self, question: str, history: list[tuple[str, str]] | None = None) -> Iterator[dict]:
        """Yields ``{"type": "sources"}``, then ``{"type": "token"}`` events, then ``{"type": "done"}``."""
        standalone = self.condense(question, history)
        chunks = self.retrieve(standalone)
        yield {"type": "sources", "sources": [s.__dict__ for s in to_sources(chunks)], "standalone_question": standalone}
        if not chunks:
            yield {"type": "token", "content": NO_DOCS_ANSWER}
        elif self.llm is None:
            for word in re.split(r"(\s+)", extractive_answer(standalone, chunks)):
                yield {"type": "token", "content": word}
        else:
            for token in self._answer.stream(
                {"context": format_context(chunks), "question": question, "history": self._history(history)}
            ):
                yield {"type": "token", "content": token}
        yield {"type": "done"}
