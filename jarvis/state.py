from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ConversationState:
    last_intent: Optional[str] = None
    active_task: Optional[str] = None
    task_context: dict = field(default_factory=dict)
    session_facts: dict = field(default_factory=dict)
    message_count: int = 0

    def update(self, intent: str) -> None:
        self.last_intent = intent
        self.message_count += 1

    def set_task(self, task: str, context: dict = None) -> None:
        self.active_task = task
        self.task_context = context or {}

    def clear_task(self) -> None:
        self.active_task = None
        self.task_context = {}

    def store_fact(self, key: str, value) -> None:
        self.session_facts[key] = value

    def get_fact(self, key: str, default=None):
        return self.session_facts.get(key, default)

    def build_context_snippet(self) -> str:
        parts = []
        if self.last_intent:
            parts.append(f"Previous turn intent: {self.last_intent}.")
        if self.active_task:
            parts.append(f"Active task: {self.active_task}. Context: {self.task_context}.")
        if self.session_facts:
            facts_str = "; ".join(f"{k}: {v}" for k, v in self.session_facts.items())
            parts.append(f"Known session facts: {facts_str}.")
        return " ".join(parts)
