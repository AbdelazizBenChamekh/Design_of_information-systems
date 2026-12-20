import pytest
from src.validation import validate_dict, ValidationError


def test_invalid_probability_sum():
    bad = {
        "servers": {
            "A": {"cost": 1000, "capacity": 100, "electricity_cost": 1.0},
            "B": {"cost": 1700, "capacity": 200, "electricity_cost": 0.8},
        },
        "budget": 7000,
        "downtime_penalty": 20,
        "scenarios": [{"name": "S1", "demand": 200, "probability": 0.6}],
    }
    with pytest.raises(ValidationError):
        validate_dict(bad)
