"""Map NHTSA's component descriptions onto a short list of vehicle systems.

NHTSA renamed components over time (notably in 2021), so old and new names for the same
system must land in the same bucket.
"""

# First match wins, so specific names sit above general ones.
_RULES = [
    ("AIR BAG", "airbags"),
    ("SEAT BELT", "seat belts"),
    ("SEATS", "seats"),
    ("CHILD SEAT", "child seats"),
    ("BACK OVER", "rear camera"),
    ("COLLISION", "driver assistance"),
    ("LANE", "driver assistance"),
    ("BRAKE", "brakes"),
    ("STABILITY", "brakes"),
    ("TRACTION", "brakes"),
    ("SPEED CONTROL", "speed control"),
    ("STEERING", "steering"),
    ("SUSPENSION", "suspension"),
    ("POWER TRAIN", "power train"),
    ("FUEL", "fuel system"),
    ("HYBRID", "hybrid system"),
    ("ENGINE", "engine"),
    ("ELECTR", "electrical"),
    ("LIGHT", "lighting"),
    ("VISIBILITY", "visibility"),
    ("LATCH", "latches"),
    ("WHEEL", "wheels"),
    ("TIRE", "tires"),
    ("STRUCTURE", "structure"),
    ("EQUIPMENT", "equipment"),
]


def system_of(component: str) -> str:
    # NHTSA joins some names with commas ("FUEL SYSTEM, GASOLINE") and nests with colons.
    top = component.upper().split(":")[0]
    return next((system for key, system in _RULES if key in top), "other")
