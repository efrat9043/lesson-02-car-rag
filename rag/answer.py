"""Answers a question from the retrieved chunks, as a Pydantic object with citations."""
from pydantic import BaseModel, Field

from rag.chunking import Chunk
import re

MODEL = "gpt-6-astra"

SYSTEM = """אתה עונה על שאלות של לקוחות חברת הרכב "אופק רכב".
ענה רק על סמך הקטעים שבתוך <chunk>. אל תשתמש בידע כללי.
לכל טענה בתשובה, הוסף ציטוט: מזהה הקטע וציטוט מדויק מתוכו, מילה במילה.
אם הקטעים לא מספיקים כדי לענות, החזר insufficient_context=true, בלי ציטוטים.
ענה בעברית, במשפטים קצרים."""


class Citation(BaseModel):
    chunk_id: str = Field(description="The chunk id, exactly as it appears in <chunk id=...>")
    quote: str = Field(description="An exact quote from that chunk, word for word")


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_context: bool


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f'<chunk id="{c.id}">\n{c.text}\n</chunk>' for c in chunks)


def ask(question: str, chunks: list[Chunk], client=None) -> tuple[Answer, object]:
    """Returns the parsed Answer and the token usage. Needs OPENAI_API_KEY in the environment."""
    if client is None:
        import openai
        client = openai.OpenAI()
    response = client.responses.parse(
        model="gpt-6-luna",
        max_output_tokens=4000,
        instructions=SYSTEM,
        input=[{"role": "user", "content": f"{build_context(chunks)}\n\nשאלה: {question}"}],
        text_format=Answer,
    )
    return response.output_parsed, response.usage




def _normalize(text: str) -> str:
    """Collapse every run of spaces, tabs and newlines into one space."""
    return re.sub(r"\s+", " ", text).strip()


def verify_citations(answer: Answer, chunks: list[Chunk]) -> list[Citation]:
    """Return the citations that are NOT backed by the chunks.

    A citation is bad if its chunk_id is not one of the chunks we sent,
    or if its quote does not appear in that chunk's text.
    An empty list means every citation checks out.
    """
    sent = {chunk.id: _normalize(chunk.text) for chunk in chunks}

    bad = []
    for citation in answer.citations:
        text = sent.get(citation.chunk_id)
        if text is None or _normalize(citation.quote) not in text:
            bad.append(citation)
    return bad