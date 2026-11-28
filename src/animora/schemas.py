"""Strongly typed production contracts."""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field, model_validator

Mode = Literal["autonomous", "supervised", "manual"]

class CharacterSpec(BaseModel):
    name: str = Field(min_length=1)
    description: str
    voice_notes: str = ""

class EnvironmentSpec(BaseModel):
    name: str = Field(min_length=1)
    description: str

class ProductionRequirements(BaseModel):
    title: str
    logline: str
    language: Literal["ar", "ar-EG", "en"] = "en"
    style: str
    audience: str
    emotional_goal: str
    duration_seconds: int = Field(gt=0, le=3600)
    characters: list[CharacterSpec] = Field(min_length=1)
    environments: list[EnvironmentSpec] = Field(min_length=1)

class Shot(BaseModel):
    id: str
    description: str
    duration_seconds: float = Field(gt=0)
    characters: list[str] = []
    environment: str
    camera: str = "medium"
    dialogue: str = ""

class Scene(BaseModel):
    id: str
    title: str
    shots: list[Shot] = Field(min_length=1)

class Sequence(BaseModel):
    id: str
    title: str
    scenes: list[Scene] = Field(min_length=1)

class Episode(BaseModel):
    id: str
    title: str
    sequences: list[Sequence] = Field(min_length=1)

class ProductionPlan(BaseModel):
    requirements: ProductionRequirements
    episodes: list[Episode] = Field(min_length=1)

    def shots(self) -> list[Shot]:
        return [sh for e in self.episodes for sq in e.sequences for sc in sq.scenes for sh in sc.shots]

    def total_duration(self) -> float:
        return sum(s.duration_seconds for s in self.shots())

    @model_validator(mode="after")
    def _check(self):
        ids = [s.id for s in self.shots()]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate shot ids")
        chars = {c.name for c in self.requirements.characters}
        envs = {e.name for e in self.requirements.environments}
        for s in self.shots():
            bad = [c for c in s.characters if c not in chars]
            if bad: raise ValueError(f"shot {s.id} references unknown characters {bad}")
            if s.environment not in envs: raise ValueError(f"shot {s.id} references unknown environment {s.environment}")
        target = self.requirements.duration_seconds
        if abs(self.total_duration() - target) > max(2.0, 0.1 * target):
            raise ValueError(f"plan duration {self.total_duration():.1f}s deviates >10% from target {target}s")
        return self
