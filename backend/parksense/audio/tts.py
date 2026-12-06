from __future__ import annotations
import shutil, subprocess, wave
from pathlib import Path
class TTSAdapter:
    name='base'
    def healthcheck(self):return False
    def list_voices(self):return []
    def synthesize(self,text:str,output:Path,voice='',rate=160,volume=1.0,lang='en'):
        raise NotImplementedError
class EspeakAdapter(TTSAdapter):
    name='espeak'
    def __init__(self): self.binary=shutil.which('espeak-ng') or shutil.which('espeak')
    def healthcheck(self):return bool(self.binary)
    def list_voices(self):
        if not self.binary:return []
        try:
            p=subprocess.run([self.binary,'--voices'],capture_output=True,text=True,timeout=5)
            return [ln.split()[3] for ln in p.stdout.splitlines()[1:] if len(ln.split())>3][:80]
        except Exception:return []
    def synthesize(self,text,output,voice='',rate=160,volume=1.0,lang='en'):
        if not self.binary:raise RuntimeError('No offline TTS engine. Install espeak-ng or espeak.')
        output.parent.mkdir(parents=True,exist_ok=True);cmd=[self.binary,'-w',str(output),'-s',str(max(80,min(300,int(rate)))),'-a',str(max(0,min(200,int(volume*100))))]
        if voice:cmd+=['-v',voice]
        else:cmd+=['-v',lang]
        cmd += [text[:1500]]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
        if p.returncode!=0 or not output.exists():raise RuntimeError(p.stderr.strip() or 'TTS synthesis failed')
        with wave.open(str(output),'rb') as f:
            if f.getnframes()<=0:raise RuntimeError('TTS produced an empty audio file')
        return output

def discover_tts():
    a=EspeakAdapter()
    return a if a.healthcheck() else None
