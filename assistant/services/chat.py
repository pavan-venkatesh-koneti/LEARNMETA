import re
from dataclasses import dataclass

from assistant.models import ChatMessage

from .gemini import GeminiService
from .pdf_processing import RetrievedChunk
from .retrieval import format_context, retrieve_relevant_chunks


MAX_HISTORY_MESSAGES = 12
FOLLOW_UP_CUES = (
    'that', 'this', 'it', 'they', 'them', 'those', 'these', 'above', 'same',
    'more', 'example', 'elaborate', 'continue', 'what about',
)


@dataclass(frozen=True)
class ChatAnswer:
    content: str
    chunks: list[RetrievedChunk]


class ChatService:
    def answer_question(
        self,
        conversation,
        user,
        question: str,
        exclude_message_id: int | None = None,
    ) -> ChatAnswer:
        recent_messages = self._recent_messages(conversation, exclude_message_id)
        retrieval_question = self._retrieval_question(question, recent_messages)
        chunks = retrieve_relevant_chunks(retrieval_question, user)
        history = [
            {'role': message.role, 'content': message.content}
            for message in recent_messages
        ]
        answer = GeminiService().answer_question(
            question,
            format_context(chunks),
            history=history,
        )
        return ChatAnswer(content=answer, chunks=chunks)

    @staticmethod
    def _recent_messages(conversation, exclude_message_id=None):
        messages = conversation.messages.all().order_by('-created_at', '-pk')
        if exclude_message_id is not None:
            messages = messages.exclude(pk=exclude_message_id)
        recent_messages = list(messages[:MAX_HISTORY_MESSAGES])
        recent_messages.reverse()
        return recent_messages

    @staticmethod
    def _retrieval_question(question, recent_messages):
        latest_student_question = next(
            (
                message.content
                for message in reversed(recent_messages)
                if message.role == ChatMessage.Role.STUDENT
            ),
            None,
        )
        normalized_question = question.casefold()
        needs_follow_up_context = (
            len(question.split()) <= 3
            or any(
                re.search(rf'\b{re.escape(cue)}\b', normalized_question)
                for cue in FOLLOW_UP_CUES
            )
        )
        if needs_follow_up_context and latest_student_question:
            return f'{latest_student_question}\n{question}'
        return question
