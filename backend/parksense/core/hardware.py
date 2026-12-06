from __future__ import annotations
import importlib.util, os, platform, shutil, subprocess, sys
from pathlib import Path

def _run(cmd: list[str]) -> str | None:
    try:
        p=subprocess.run(cmd, capture_output=True, text=True, timeout=4, check=False)
        return (p.stdout or p.stderr).strip()[:3000] if p.returncode == 0 else None
    except Exception: return None

def probe_hardware() -> dict:
    cpu=_run(['bash','-lc','lscpu | grep -E "Model name|CPU\\(s\\)" | head -4'])
    mem=_run(['bash','-lc','free -b | awk "/Mem:/ {print $2}"'])
    df=_run(['bash','-lc',f'df -B1 "{Path.cwd()}" | tail -1 | awk "{{print $4}}"'])
    nvsmi=_run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader']) if shutil.which('nvidia-smi') else None
    torch_info={'installed':False,'version':None,'cuda_available':False,'cuda_version':None}
    if importlib.util.find_spec('torch'):
        try:
            import torch
            torch_info={'installed':True,'version':torch.__version__,'cuda_available':bool(torch.cuda.is_available()),'cuda_version':torch.version.cuda}
        except Exception as e: torch_info['error']=str(e)
    return {
      'os':platform.platform(),'kernel':platform.release(),'python':sys.version.split()[0],
      'cpu_model':cpu,'ram_gb':round(int(mem)/1024**3,2) if mem and mem.isdigit() else None,
      'disk_free_gb':round(int(df)/1024**3,2) if df and df.isdigit() else None,
      'gpus':nvsmi.splitlines() if nvsmi else [],'nvidia_smi':bool(shutil.which('nvidia-smi')),
      'torch':torch_info,'opencv':_module_version('cv2'),'ffmpeg':shutil.which('ffmpeg'),
      'audio':{'espeak':shutil.which('espeak'),'espeak_ng':shutil.which('espeak-ng'),'piper':shutil.which('piper'),'paplay':shutil.which('paplay'),'aplay':shutil.which('aplay')},
      'node':shutil.which('node'),'npm':shutil.which('npm')
    }

def _module_version(name):
    try:
        mod=__import__(name); return getattr(mod,'__version__','installed')
    except Exception: return None

def resolve_device(preference: str='auto') -> str:
    if preference == 'cpu': return 'cpu'
    try:
        import torch
        if torch.cuda.is_available():
            try:
                torch.ones(1, device='cuda')
                return 'cuda:0'
            except Exception: pass
    except Exception: pass
    if preference.startswith('cuda'):
        raise RuntimeError('CUDA was explicitly requested but a real CUDA tensor operation failed')
    return 'cpu'
