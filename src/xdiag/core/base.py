"""
Base classes and mixins for xdiag.
"""

import json
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Type, TypeVar

T = TypeVar("T", bound="SerializableMixin")


class SerializableMixin:
    """Mixin for clean dictionary and JSON serialization."""
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize object state to dictionary."""
        if is_dataclass(self):
            return asdict(self)
        if hasattr(self, "__dict__"):
            return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        raise NotImplementedError("Object must be a dataclass or implement custom to_dict.")

    def to_json(self, indent: int = 2) -> str:
        """Serialize object state to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> T:
        """Construct instance from dictionary."""
        return cls(**data)

    @classmethod
    def from_json(cls: Type[T], json_str: str) -> T:
        """Construct instance from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)
