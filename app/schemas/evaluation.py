
from typing import Literal

from pydantic import BaseModel, Field


EvidenceStatus = Literal[
    "confirmed",
    "partial",
    "not_found",
    "unclear",
]


class SkillEvidence(BaseModel):
    skill: str = Field(description="Name of the skill or competency")
    evidence: str = Field(
        description="Supporting evidence from the retrieved resume"
    )
    status: EvidenceStatus


class RequirementComparison(BaseModel):
    requirement: str
    evidence: str
    status: EvidenceStatus


class ResumeEvaluation(BaseModel):
    match_score: int = Field(ge=0, le=100)

    assessment: Literal[
        "Strong Match",
        "Moderate Match",
        "Limited Match",
        "Insufficient Evidence",
    ]

    summary: str

    relevant_skills: list[SkillEvidence]
    strengths: list[SkillEvidence]
    skill_gaps: list[SkillEvidence]

    requirements_comparison: list[RequirementComparison]

    recommendation: Literal[
        "Shortlist",
        "Manual Review",
        "Insufficient Evidence",
    ]

    recommendation_reasons: list[str]
    suggested_follow_up: str
