from __future__ import annotations

def estimate_emissions(vacancy_events:int,params:dict):
    n=max(0,int(vacancy_events));seconds=max(0,float(params.get('avoided_search_seconds_per_vacancy',180)))
    idle=max(0,float(params.get('idle_fuel_litres_per_hour',.8)));factor=max(0,float(params.get('co2_kg_per_litre',2.31)))
    hours=n*seconds/3600;fuel=hours*idle;co2=fuel*factor
    return {'vacancy_events':n,'potential_wait_saved_hours':round(hours,4),'potential_wait_saved_minutes':round(hours*60,2),'potential_fuel_litres':round(fuel,4),'potential_co2_kg':round(co2,4),'assumptions':{'avoided_search_seconds_per_vacancy':seconds,'idle_fuel_litres_per_hour':idle,'co2_kg_per_litre':factor},'methodology':'Modelled estimate, not a measurement. Assumes each confirmed occupancy-to-free transition helps avoid the configured search/idling interval.'}
