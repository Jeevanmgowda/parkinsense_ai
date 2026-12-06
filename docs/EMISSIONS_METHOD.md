# Emissions estimation method

ParkSense reports a modelled potential benefit, not a direct measurement of tailpipe emissions.

The original project's configurable assumptions are preserved:

- Idle fuel consumption `r` in litres/hour (default 0.8 L/h).
- CO₂ factor `c` in kg/litre (default 2.31 kg CO₂/L).
- Estimated unnecessary search/idling time avoided `t` in seconds per vacancy event (default 180 s).
- Count of vacancy events `N` within the reporting interval.

Formula:

`fuel_saved_litres = N × (t / 3600) × r`

`co2_avoided_kg = fuel_saved_litres × c`

Assumptions are stored/configurable. Report the parameter values and period alongside any estimate. This formula is a simplified scenario estimate; it does not establish that a particular driver would otherwise have idled for exactly `t` seconds, does not measure fuel use, and does not account for traffic, vehicle type, trip decisions, cold-start emissions or fleet mix. Do not describe the estimate as measured emissions or guaranteed reductions.
