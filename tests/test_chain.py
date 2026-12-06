from rag_chatbot.chain import NO_DOCS_ANSWER, RAGChain, extractive_answer, format_context
from rag_chatbot.service import KnowledgeBase, SessionStore


def test_retrieval_finds_relevant_chunk(loaded_kb):
    chunks = loaded_kb.chain.retrieve("How many vacation days do new employees receive?")
    assert chunks[0].document.metadata["source"] == "employee_handbook.md"
    assert "20 days" in chunks[0].document.page_content
    assert 0 < chunks[0].score <= 1
    assert [c.score for c in chunks] == sorted([c.score for c in chunks], reverse=True)


def test_retrieval_respects_top_k(loaded_kb):
    loaded_kb.settings.top_k = 2
    assert len(loaded_kb.chain.retrieve("security policy passwords")) <= 2


def test_score_threshold_filters_weak_matches(loaded_kb):
    loaded_kb.settings.score_threshold = 0.99
    resp = loaded_kb.chain.ask("How many vacation days?")
    assert resp.answer == NO_DOCS_ANSWER
    assert resp.sources == []


def test_extractive_answer_cites_sources(loaded_kb):
    resp = loaded_kb.chain.ask("How long must account passwords be?")
    assert "14 characters" in resp.answer
    assert "[1]" in resp.answer or "[2]" in resp.answer
    assert "it_security_policy.txt" in {s.source for s in resp.sources}


def test_empty_index_returns_not_found(kb):
    resp = kb.chain.ask("anything?")
    assert resp.answer == NO_DOCS_ANSWER


def test_format_context_numbers_sources(loaded_kb):
    chunks = loaded_kb.chain.retrieve("free trial")
    ctx = format_context(chunks)
    assert ctx.startswith("[1] (product_faq.md")
    assert "[2]" in ctx


def test_extractive_answer_with_no_overlap(loaded_kb):
    chunks = loaded_kb.chain.retrieve("vacation")
    assert extractive_answer("zzz qqq", chunks) == NO_DOCS_ANSWER


def test_llm_mode_uses_prompt_and_returns_llm_answer(settings, fake_llm):
    kb = KnowledgeBase(settings, llm=fake_llm)
    from .conftest import SAMPLE_DOCS

    kb.ingestion.ingest_directory(SAMPLE_DOCS)
    assert kb.chain.mode == "llm"
    resp = kb.chain.ask("How many vacation days?")
    assert resp.answer == "New employees get 20 vacation days [1]."
    assert resp.sources


def test_follow_up_question_is_condensed_by_llm(loaded_kb, fake_llm, settings):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    llm = FakeListChatModel(responses=["How many sick days do employees get?", "10 sick days [1]."])
    chain = RAGChain(settings, loaded_kb.index, llm)
    resp = chain.ask("and sick days?", history=[("How many vacation days?", "20 days [1].")])
    assert resp.standalone_question == "How many sick days do employees get?"
    assert resp.answer == "10 sick days [1]."
    assert any("Sick Leave" in (s.section or "") for s in resp.sources)


def test_stream_emits_sources_tokens_done(loaded_kb):
    events = list(loaded_kb.chain.stream("How long is the free trial?"))
    assert events[0]["type"] == "sources"
    assert events[-1]["type"] == "done"
    text = "".join(e["content"] for e in events if e["type"] == "token")
    assert "14-day" in text


def test_session_store_is_bounded():
    store = SessionStore(max_sessions=2)
    store.append("a", "q", "a")
    store.append("b", "q", "a")
    store.append("c", "q", "a")
    assert store.get("a") == []
    assert store.get("c") == [("q", "a")]


def test_kb_ask_tracks_history(loaded_kb):
    sid, _ = loaded_kb.ask("How many vacation days?")
    loaded_kb.ask("And after three years?", sid)
    assert len(loaded_kb.sessions.get(sid)) == 2
