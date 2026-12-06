import json, logging, logging.handlers, time
from pathlib import Path

def configure_logging(log_dir: Path):
    log_dir.mkdir(parents=True,exist_ok=True)
    logger=logging.getLogger('parksense'); logger.setLevel(logging.INFO); logger.handlers.clear()
    class JsonFormatter(logging.Formatter):
        def format(self, record):
            return json.dumps({'ts':time.time(),'level':record.levelname,'module':record.name,'msg':record.getMessage()},ensure_ascii=False)
    fh=logging.handlers.RotatingFileHandler(log_dir/'parksense.log',maxBytes=10*1024*1024,backupCount=5)
    fh.setFormatter(JsonFormatter()); logger.addHandler(fh)
    sh=logging.StreamHandler(); sh.setFormatter(logging.Formatter('%(levelname)s %(name)s: %(message)s')); logger.addHandler(sh)
    return logger
