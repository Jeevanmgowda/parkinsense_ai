import os
import uvicorn
host=os.environ.get('PARKSENSE_HOST','127.0.0.1');port=int(os.environ.get('PARKSENSE_PORT','8000'))
uvicorn.run('backend.parksense.main:app',host=host,port=port,reload=False,proxy_headers=True)
