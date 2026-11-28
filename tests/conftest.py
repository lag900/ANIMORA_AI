import pytest
from animora import db
from animora.schemas import *

@pytest.fixture
def con(): return db.connect()
@pytest.fixture
def pid(con): return db.create_project(con, "p")
@pytest.fixture
def req():
    return ProductionRequirements(title="Lantern", logline="Two friends find a lantern", language="ar-EG", style="cartoon", audience="kids 5-8",
        emotional_goal="wonder", duration_seconds=30,
        characters=[CharacterSpec(name="Hoda", description="girl"), CharacterSpec(name="Fifi", description="cat")],
        environments=[EnvironmentSpec(name="Yard", description="courtyard")])
