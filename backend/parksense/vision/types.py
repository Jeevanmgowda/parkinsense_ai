from dataclasses import dataclass, asdict
from typing import Literal
@dataclass
class Detection:
    frame_index:int; timestamp_s:float; bbox_xyxy:tuple[float,float,float,float]
    class_name:str; confidence:float; track_id:str|None=None; model_id:str|None=None; model_version:str|None=None
    def to_dict(self):
        d=asdict(self); d['bbox_xyxy']=list(self.bbox_xyxy); return d
@dataclass
class SlotObservation:
    slot_id:str; state:Literal['FREE','OCCUPIED','UNKNOWN']; confidence:float|None
    track_id:str|None; reason_code:str; timestamp_s:float
