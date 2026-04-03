from rag_pipeline import BankingRAGService, RagResponse, get_rag_service


def get_assistant() -> BankingRAGService:
    return get_rag_service()


def reset_assistant() -> None:
    return None


def generate_answer(question: str) -> str:
    return get_rag_service().ask(question).answer


__all__ = ["RagResponse", "BankingRAGService", "generate_answer", "get_assistant", "reset_assistant"]
