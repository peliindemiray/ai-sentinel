"""AI Sentinel sunucusunu başlatır:  python run.py   (backend klasöründe, sanal ortam etkinken)"""
import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("AIS_HOST", "127.0.0.1"),
        port=int(os.environ.get("AIS_PORT", "8000")),
        reload=os.environ.get("AIS_RELOAD", "0") == "1",
    )
