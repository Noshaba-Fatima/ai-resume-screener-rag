
from typing import List

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser

from app.rag.prompts import PromptBuilder
from app.schemas.evaluation import ResumeEvaluation


class Evaluator:
    """
    Evaluates a resume against a job description.

    Returns a validated ResumeEvaluation object rather than
    unstructured Markdown or an arbitrary string.
    """

    def __init__(self, llm: BaseChatModel) -> None:
        self.llm = llm

        self.parser = PydanticOutputParser(
            pydantic_object=ResumeEvaluation
        )

    def evaluate(
        self,
        job_description: str,
        documents: List[Document],
    ) -> ResumeEvaluation:

        if not job_description or not job_description.strip():
            raise ValueError("Job description cannot be empty.")

        if not documents:
            raise ValueError("No documents provided for evaluation.")

        prompt = PromptBuilder.build_prompt(
            job_description=job_description,
            documents=documents,
            format_instructions=self.parser.get_format_instructions(),
        )

        try:
            response = self.llm.invoke(
                [HumanMessage(content=prompt)]
            )

            if not isinstance(response.content, str):
                raise ValueError(
                    "The LLM returned a non-text response."
                )

            # Convert the LLM output into a validated Pydantic object.
            evaluation = self.parser.parse(response.content)

            return evaluation

        except Exception as e:
            raise RuntimeError(
                f"Failed to evaluate resume: {e}"
            ) from e
