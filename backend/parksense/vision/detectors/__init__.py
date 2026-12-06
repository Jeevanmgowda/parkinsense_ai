from .base import DetectorAdapter
from .torchvision_detector import TorchvisionSSDDetector
from .ultralytics_detector import UltralyticsDetector

def build_detector(backend='torchvision',weights_path=None,device='cpu'):
    det=UltralyticsDetector() if backend=='ultralytics' else TorchvisionSSDDetector()
    det.load(weights_path,device); return det
