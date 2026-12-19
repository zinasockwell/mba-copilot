"""Tests for the pop quiz: when it starts, what it searches, and what the model is told."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest import mock

import pytest

from serverless.backend import index as backend


def _chunk(i: int) -> dict[str, Any]:
    """A retrieved passage, shaped like query_similar's results."""
    return {
        "id": f"doc_chunk_{i}",
        "score": 0.9,
        "text": f"passage {i}",
        "filename": f"Course/file{i}.pdf",
        "document_id": "doc",
        "metadata": {},
    }


@pytest.mark.parametrize(
    "message",
    ["quiz me", "Quiz me on week 2", "Give me a pop quiz", "test me on the cases"],
)
def test_asking_to_be_quizzed_is_recognised(message: str):
    """Quiz wording in any case starts a quiz."""
    assert backend.is_quiz_request(message) is True


@pytest.mark.parametrize("message", ["What is a BCG matrix?", "Summarise quizzes in my notes"])
def test_ordinary_questions_are_not_quizzes(message: str):
    """Other questions, including words that only contain 'quiz', don't start one."""
    assert backend.is_quiz_request(message) is False


def test_a_quiz_searches_for_key_ideas_and_tells_the_model_to_quiz():
    """The quiz searches the course's key ideas, and the model is told to write three questions."""
    answer = mock.MagicMock(return_value="1. ...")
    embed = mock.MagicMock(return_value=[0.0])
    with (
        mock.patch.object(backend, "generate_embedding", embed),
        mock.patch.object(backend, "query_similar", return_value=[_chunk(1)]),
        mock.patch.object(backend, "generate_answer", answer),
    ):
        request = backend.ChatRequest(message="quiz me")
        asyncio.run(backend.chat(request))

    embed.assert_called_once_with(backend.QUIZ_SEARCH)
    assert answer.call_args.kwargs["quiz"] is True


def test_an_ordinary_question_is_searched_as_asked():
    """Only quiz requests change the search; other questions search their own words."""
    answer = mock.MagicMock(return_value="ok")
    embed = mock.MagicMock(return_value=[0.0])
    with (
        mock.patch.object(backend, "generate_embedding", embed),
        mock.patch.object(backend, "query_similar", return_value=[_chunk(1)]),
        mock.patch.object(backend, "generate_answer", answer),
    ):
        asyncio.run(backend.chat(backend.ChatRequest(message="What is a BCG matrix?")))

    embed.assert_called_once_with("What is a BCG matrix?")
    assert answer.call_args.kwargs["quiz"] is False


def test_the_quiz_instructions_come_before_the_excerpts():
    """With passages, the model gets the three-question instructions with the excerpts."""
    messages = backend.build_messages("quiz me", [_chunk(1)], quiz=True)

    user_turn = messages[-1]["content"]
    assert user_turn.startswith(backend.QUIZ_INSTRUCTIONS)
    assert "<excerpts>" in user_turn


def test_a_quiz_with_no_passages_says_so_instead_of_inventing_questions():
    """No passages: the model is told to say there is nothing to quiz on."""
    messages = backend.build_messages("quiz me", [], quiz=True)

    user_turn = messages[-1]["content"]
    assert user_turn.startswith(backend.QUIZ_NO_EXCERPTS)
    assert backend.QUIZ_INSTRUCTIONS not in user_turn


def test_an_ordinary_question_gets_no_quiz_instructions():
    """Without the quiz flag, the model's instructions are unchanged."""
    messages = backend.build_messages("What is a BCG matrix?", [_chunk(1)])

    assert backend.QUIZ_INSTRUCTIONS not in messages[-1]["content"]


def test_a_quiz_asks_one_question_at_a_time():
    """The instructions have the model write only question 1, then wait for the answer."""
    assert "write only question 1" in backend.QUIZ_INSTRUCTIONS
    assert "Quiz question 1 of 3" in backend.QUIZ_INSTRUCTIONS


def test_a_quiz_in_progress_is_found_from_the_last_answer():
    """A quiz question in the latest answer, with no score yet, means the student is answering."""
    asked = [
        {"role": "user", "content": "quiz me"},
        {"role": "assistant", "content": "Quiz question 1 of 3: What is a moat?"},
    ]
    assert backend.quiz_in_progress(asked) is True


def test_a_finished_quiz_is_not_in_progress():
    """Once the score is given, the next message is an ordinary question."""
    finished = [
        {"role": "assistant", "content": "Quiz question 3 of 3: ..."},
        {"role": "user", "content": "my answer"},
        {"role": "assistant", "content": "You scored 2 of 3. Quiz complete."},
    ]
    assert backend.quiz_in_progress(finished) is False
    assert backend.quiz_in_progress(None) is False


def test_an_answer_to_a_question_is_marked_and_the_next_one_asked():
    """A reply during a quiz goes to the model with the marking instructions, not a new quiz."""
    answer = mock.MagicMock(return_value="Correct. Quiz question 2 of 3: ...")
    history = [
        {"role": "user", "content": "quiz me"},
        {"role": "assistant", "content": "Quiz question 1 of 3: What is a moat?"},
    ]
    with (
        mock.patch.object(backend, "generate_embedding", return_value=[0.0]),
        mock.patch.object(backend, "query_similar", return_value=[_chunk(1)]),
        mock.patch.object(backend, "generate_answer", answer),
    ):
        asyncio.run(
            backend.chat(backend.ChatRequest(message="a lasting advantage", history=history))
        )

    assert answer.call_args.kwargs["quiz"] is False
    assert answer.call_args.kwargs["quiz_answer"] is True
