from __future__ import annotations

from typing import Any


def estimate_potential_savings(announcement_count: int, assumptions: dict[str, Any]) -> dict[str, Any]:
    """Estimate a scenario, not measured emissions or verified driver behaviour."""
    idle_lph = max(0.0, float(assumptions.get("idle_fuel_litres_per_hour", 0.8)))
    co2_kg_per_litre = max(0.0, float(assumptions.get("co2_kg_per_litre", 2.31)))
    seconds_per_vacancy = max(0.0, float(assumptions.get("avoided_search_seconds_per_vacancy", 180)))
    opportunities = max(0, int(announcement_count))
    potential_idle_hours = opportunities * seconds_per_vacancy / 3600.0
    potential_fuel_litres = potential_idle_hours * idle_lph
    potential_co2_kg = potential_fuel_litres * co2_kg_per_litre
    return {
        "vacancy_announcements": opportunities,
        "assumptions": {
            "idle_fuel_litres_per_hour": idle_lph,
            "co2_kg_per_litre": co2_kg_per_litre,
            "avoided_search_seconds_per_vacancy": seconds_per_vacancy,
        },
        "potential_idle_time_minutes": round(potential_idle_hours * 60.0, 2),
        "potential_fuel_litres": round(potential_fuel_litres, 4),
        "potential_co2_kg": round(potential_co2_kg, 4),
        "methodology": (
            "Scenario estimate: each confirmed OCCUPIED-to-FREE transition is treated as one "
            "vacancy announcement. It assumes the configured search/idling time is avoided. "
            "It is not a measurement of actual driver behaviour or emissions."
        ),
    }
