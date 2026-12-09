"""
Custom typed exceptions and error handling utilities.
Ensures standardized error codes, HTTP status mappings, and structured responses.
"""
from typing import Any, Dict, Optional


class AppException(Exception):
    """Base exception for all application errors."""
    def __init__(
        self,
        message: str,
        error_code: str = "INTERNAL_ERROR",
        status_code: int = 500,
        details: Optional[Dict[str, Any]] = None
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": False,
            "error": {
                "code": self.error_code,
                "message": self.message,
                "status_code": self.status_code,
                "details": self.details
            }
        }


class ImageNotFoundError(AppException):
    """Raised when a requested image ID does not exist in the repository."""
    def __init__(self, image_id: str):
        super().__init__(
            message=f"Image with ID '{image_id}' was not found.",
            error_code="IMAGE_NOT_FOUND",
            status_code=404,
            details={"image_id": image_id}
        )


class VersionNotFoundError(AppException):
    """Raised when a specific image version does not exist."""
    def __init__(self, image_id: str, version_id: str):
        super().__init__(
            message=f"Version '{version_id}' for image '{image_id}' was not found.",
            error_code="VERSION_NOT_FOUND",
            status_code=404,
            details={"image_id": image_id, "version_id": version_id}
        )


class InvalidImageFormatError(AppException):
    """Raised when an uploaded file is not a supported image format."""
    def __init__(self, filename: str, mime_type: Optional[str] = None):
        super().__init__(
            message=f"File '{filename}' is not a valid or supported image format (supported: JPEG, PNG, WEBP).",
            error_code="INVALID_IMAGE_FORMAT",
            status_code=400,
            details={"filename": filename, "mime_type": mime_type}
        )


class APIKeyMissingError(AppException):
    """Raised when an operation requires an API key that is not configured."""
    def __init__(self, provider: str):
        super().__init__(
            message=f"{provider} API key is not configured. Please supply an API key in settings or use local fallback mode.",
            error_code="API_KEY_MISSING",
            status_code=400,
            details={"provider": provider}
        )


class EmbeddingGenerationError(AppException):
    """Raised when embedding generation fails."""
    def __init__(self, reason: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=f"Failed to generate search embedding: {reason}",
            error_code="EMBEDDING_FAILED",
            status_code=500,
            details=details
        )


class VectorStoreError(AppException):
    """Raised when vector database read/write/query fails."""
    def __init__(self, operation: str, reason: str):
        super().__init__(
            message=f"Vector store error during '{operation}': {reason}",
            error_code="VECTOR_STORE_ERROR",
            status_code=500,
            details={"operation": operation, "reason": reason}
        )


class PromptExecutionError(AppException):
    """Raised when an AI edit generation or vision instruction fails."""
    def __init__(self, engine: str, prompt: str, reason: str):
        super().__init__(
            message=f"Failed to execute prompt on engine '{engine}': {reason}",
            error_code="PROMPT_EXECUTION_FAILED",
            status_code=500,
            details={"engine": engine, "prompt": prompt, "reason": reason}
        )


class StorageError(AppException):
    """Raised when file storage or metadata serialization fails."""
    def __init__(self, action: str, path: str, reason: str):
        super().__init__(
            message=f"Storage failure while attempting to {action} at '{path}': {reason}",
            error_code="STORAGE_ERROR",
            status_code=500,
            details={"action": action, "path": path, "reason": reason}
        )
