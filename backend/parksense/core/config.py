from __future__ import annotations
import json
from typing import Any

from .paths import PACKAGE_ROOT, data_root, ensure_data_dirs, project_root

def defaults() -> dict[str, Any]:
    return {
      'device':'auto', 'detector': {'backend':'torchvision','model_id':None,'weights_path':None,'confidence':0.35,'iou':0.60,'max_side':1280},
      'tracking': {'high_conf':0.5,'low_conf':0.2,'match_iou':0.3,'track_buffer_s':3.0,'stationary_px_per_s':12.0},
      'occupancy': {'footprint_height_ratio':0.40,'score_threshold':0.45,'tie_margin':0.05,'occupy_seconds':3.0,'free_seconds':5.0},
      'occupancy_classifier': {'model_id':None,'weights_path':None,'probability_threshold':0.65,'occupy_seconds':3.0,'free_seconds':5.0},
      'video': {'sample_fps':5.0,'max_upload_mb':2048,'max_image_mb':25},
      'audio': {'engine':'auto','voice':'','rate':160,'volume':1.0,'enabled':True,'min_interval_s':30},
      'forecasting': {'min_days':7,'normal_days':28,'coverage_min':0.8},
      'emissions': {'idle_fuel_litres_per_hour':0.8,'co2_kg_per_litre':2.31,'avoided_search_seconds_per_vacancy':180},
      'network': {'bind_host':'127.0.0.1','allow_lan':False},
    }

def load_config() -> dict[str, Any]:
    p = project_root()/ 'config'/'settings.json'
    try:
        raw=json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        raw={}
    d=defaults()
    # Map prototype configuration into the current settings document.
    if 'vision' in raw:
        d['occupancy'].update({'score_threshold': raw['vision'].get('occupancy_ratio_threshold',0.45)})
    if 'emissions' in raw:
        d['emissions'].update(raw['emissions'])
    if 'camera' in raw:
        d['camera']=raw['camera']
    return d
