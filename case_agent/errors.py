"""Public, safe errors for document and generation operations."""


class CaseAgentError(Exception):
    """An expected error that can be returned to the user."""

    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status

    def payload(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}
