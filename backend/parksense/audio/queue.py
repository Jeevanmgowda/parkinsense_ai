from __future__ import annotations
import time
class AnnouncementQueue:
    PRIORITY={'CRITICAL':0,'HIGH':1,'NORMAL':2,'LOW':3}
    def __init__(self,min_interval_s=30,max_size=100):self.min_interval=min_interval_s;self.max_size=max_size;self.items=[];self.last={};self.dropped=0
    def enqueue(self,text,key,priority='NORMAL',payload=None):
        now=time.time()
        if key in self.last and now-self.last[key]<self.min_interval:self.dropped+=1;return {'status':'dropped_duplicate'}
        self.last[key]=now
        if len(self.items)>=self.max_size:self.items.pop()
        if key=='PARKING_AVAILABILITY_CHANGED':self.items=[x for x in self.items if x['key']!=key]
        self.items.append({'text':text,'key':key,'priority':priority,'rank':self.PRIORITY.get(priority,2),'payload':payload or {},'created':now})
        self.items.sort(key=lambda x:(x['rank'],-x['created']))
        return {'status':'queued'}
    def pop(self):return self.items.pop(0) if self.items else None
