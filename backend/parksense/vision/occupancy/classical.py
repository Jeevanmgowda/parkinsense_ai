from __future__ import annotations
import cv2, numpy as np
class ClassicalOccupancyEngine:
    """Low-trust fallback: compares calibrated slot crops with a captured empty reference."""
    def __init__(self,slots,threshold=28,ratio=.1): self.slots=slots;self.threshold=threshold;self.ratio=ratio;self.reference=None
    def set_reference(self,frame):self.reference=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    def process(self,frame):
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY);out=[]
        if self.reference is None:return [{'slot_id':s['id'],'state':'UNKNOWN','confidence':None,'reason_code':'NO_REFERENCE'} for s in self.slots]
        for s in self.slots:
            mask=np.zeros(gray.shape,dtype=np.uint8);cv2.fillPoly(mask,[np.array(s['polygon'],dtype=np.int32)],255)
            delta=cv2.absdiff(gray,self.reference);changed=(delta>self.threshold)&(mask>0);den=max(1,int((mask>0).sum()));r=float(changed.sum()/den)
            out.append({'slot_id':s['id'],'state':'OCCUPIED' if r>self.ratio else 'FREE','confidence':r,'reason_code':'LOW_TRUST_CLASSICAL','changed_ratio':r})
        return out
