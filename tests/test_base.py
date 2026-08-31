import json
from dataclasses import dataclass
import pytest
from xdiag.core.base import SerializableMixin

@dataclass
class DummyConfig(SerializableMixin):
    name: str
    value: float
    tags: list[str]

def test_serialization():
    cfg = DummyConfig(name="test", value=12.5, tags=["xray", "filter"])
    d = cfg.to_dict()
    assert d == {"name": "test", "value": 12.5, "tags": ["xray", "filter"]}
    
    json_str = cfg.to_json()
    loaded = DummyConfig.from_json(json_str)
    assert loaded == cfg
