"""Jina's decision contract, on `/v1/decisions` (alias `/v1/systemone`).

A decision request is one `state` and one or more closed `questions`, keyed by
id. Each question is a `choice` over 2 to 255 options, a `noul` (yes/no), or a
`score` over an ordered scale of 2 to 10 levels. The response answers every
question with a probability distribution and nothing generated, matching the
hosted API's shape:

    {"model": ..., "usage": {...}, "answers": {"<id>": {...}}}

The schema mirrors `https://api.jina.ai/openapi.json` for this route, except
`model` is optional as on every other route here: one image serves one model,
and an omitted field has nothing to disagree with.
"""

from typing import Annotated, Any, Literal, Optional, Union

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

import engine
from config import settings
from errors import JinaError, jina_error_body, jina_validation_body

from .jina import reject_foreign_model

router = APIRouter(tags=["Decision"])

Content = Union[str, dict, list]


class NoulCriteria(BaseModel):
    model_config = ConfigDict(extra="ignore")

    true: Optional[Content] = None
    false: Optional[Content] = None


class ChoiceQuestion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["choice"]
    instructions: Optional[Content] = None
    criteria: dict[str, Optional[Content]] = Field(min_length=2, max_length=255)


class NoulQuestion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["noul"]
    instructions: Optional[Content] = None
    criteria: Optional[NoulCriteria] = None


class ScoreQuestion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["score"]
    instructions: Optional[Content] = None
    criteria: list[Content] = Field(min_length=2, max_length=10)


Question = Annotated[
    Union[ChoiceQuestion, NoulQuestion, ScoreQuestion], Field(discriminator="type")
]


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    state: Union[str, dict, list]
    model: Optional[str] = None
    questions: dict[str, Question] = Field(min_length=1, max_length=128)


def _decide(request: DecisionRequest) -> dict:
    reject_foreign_model(request.model)
    payload = {
        "state": request.state,
        "questions": {
            name: question.model_dump() for name, question in request.questions.items()
        },
    }
    answers, input_tokens, output_tokens = engine.decide(payload)
    return {
        "model": settings.short_model_id,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        "answers": answers,
    }


@router.post("/v1/decisions")
def decisions(request: DecisionRequest):
    """Answer closed questions about one state, with a probability per option."""
    return _decide(request)


@router.post("/v1/systemone")
def systemone(request: DecisionRequest):
    """Alias kept for TypeSafe System One clients."""
    return _decide(request)


def error(exc: JinaError) -> dict:
    return jina_error_body(exc)


def validation(errors: list) -> dict:
    return jina_validation_body(errors)
