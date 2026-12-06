from app.emissions.calculator import estimate_potential_savings


def test_emissions_estimate_uses_configured_assumptions():
    result = estimate_potential_savings(10, {
        "idle_fuel_litres_per_hour": 0.8,
        "co2_kg_per_litre": 2.31,
        "avoided_search_seconds_per_vacancy": 180,
    })
    assert result["vacancy_announcements"] == 10
    assert result["potential_idle_time_minutes"] == 30.0
    assert result["potential_fuel_litres"] == 0.4
    assert result["potential_co2_kg"] == 0.924
    assert "not a measurement" in result["methodology"]


def test_negative_values_are_clamped_to_zero():
    result = estimate_potential_savings(-2, {
        "idle_fuel_litres_per_hour": -1,
        "co2_kg_per_litre": -1,
        "avoided_search_seconds_per_vacancy": -1,
    })
    assert result["potential_fuel_litres"] == 0
    assert result["potential_co2_kg"] == 0
