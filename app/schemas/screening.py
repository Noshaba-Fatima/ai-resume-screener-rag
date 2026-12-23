from pydantic import BaseModel
from app.schemas.evaluation import ResumeEvaluation


class ScreeningResponse(BaseModel):
    evaluation: ResumeEvaluation