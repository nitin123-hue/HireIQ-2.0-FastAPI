from typing import Annotated
from pydantic import BaseModel, Field, StringConstraints, model_validator, ConfigDict
from src.matching.ats_scorer import DEFAULT_WEIGHTS

Clean = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=150_000)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]

class Credentials(BaseModel):
    username: Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")]
    password: str = Field(min_length=10, max_length=128)

class TextInput(BaseModel):
    text: Clean

class Candidate(BaseModel):
    candidate_id: Label
    category: Label = "Applicant"
    filename: str = Field(default="", max_length=255)
    resume_text: Clean

class RankInput(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    job_description: Clean
    candidates: list[Candidate] = Field(default_factory=list, max_length=500)
    sample: bool = False
    weights: dict[str, float] | None = None
    calibrated: bool = True
    must_have_skills: list[Label] = Field(default_factory=list, max_length=100)
    @model_validator(mode="after")
    def check(self):
        if self.sample == bool(self.candidates):
            raise ValueError("Choose exactly one of sample corpus or non-empty candidates")
        if len({c.candidate_id for c in self.candidates}) != len(self.candidates):
            raise ValueError("Candidate IDs must be unique")
        if sum(len(c.resume_text) for c in self.candidates)>8_000_000:
            raise ValueError("Candidate text exceeds 8 million characters")
        if self.weights is not None:
            if set(self.weights)-set(DEFAULT_WEIGHTS) or any(not 0 <= v <= 1 for v in self.weights.values()) or sum(self.weights.values())<=0:
                raise ValueError("Use valid scoring signals with weights in [0,1] and a positive total")
        return self

class AnalyzeInput(BaseModel):
    resume: Clean
    job_description: Clean
    must_have_skills: list[Label] = Field(default_factory=list, max_length=100)

class HistoryInput(BaseModel):
    label: Label

class SaveHistory(HistoryInput):
    candidate_count: int = Field(ge=1, le=500)
    top_score: float = Field(ge=0, le=100, allow_inf_nan=False)
    matched_skills: list[Label] = Field(default_factory=list, max_length=500)
    missing_skills: list[Label] = Field(default_factory=list, max_length=500)

class FeedbackInput(BaseModel):
    matched_skills: list[Label] = Field(max_length=100)
    missing_skills: list[Label] = Field(max_length=100)
