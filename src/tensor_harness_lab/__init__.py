"""Public Python SDK for teacher-guided text inference experiments."""

from .backend import Generation, MLXStudent, Student
from .benchmark import Task, compare, evaluate, load_tasks, summarize
from .checkpoint import Checkpoints
from .harness import Harness, answer
from .optimize import Gate, optimize
from .teacher import FileTeacher, LocalTeacher, Proposal, Teacher
from .weights import Limits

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
    "answer",
    "compare",
    "evaluate",
    "load_tasks",
    "optimize",
    "summarize",
]
