"""Public Python SDK for teacher-guided text inference experiments."""

from importlib import import_module
from typing import TYPE_CHECKING

from .backend import Generation, MLXStudent, Student, TextStudent
from .benchmark import Task, compare, evaluate, load_tasks, summarize
from .harness import Harness, answer, check_citations
from .optimize import Gate, optimize

if TYPE_CHECKING:
    from .checkpoint import Checkpoints
    from .teacher import FileTeacher, LocalTeacher, Proposal, Teacher
    from .weights import Limits

# Keep the public optimize function bound even after importing its namesake module.
_LAZY = {
    "Checkpoints": "checkpoint",
    "Limits": "weights",
    "FileTeacher": "teacher",
    "LocalTeacher": "teacher",
    "Teacher": "teacher",
    "Proposal": "teacher",
}


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(name)
    value = getattr(import_module(f".{_LAZY[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "Checkpoints",
    "FileTeacher",
    "Gate",
    "Generation",
    "Harness",
    "Limits",
    "LocalTeacher",
    "MLXStudent",
    "Proposal",
    "Student",
    "Task",
    "Teacher",
    "TextStudent",
    "answer",
    "check_citations",
    "compare",
    "evaluate",
    "load_tasks",
    "optimize",
    "summarize",
]
