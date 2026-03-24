import uvicorn
from jarvis.server import app
from jarvis.intro import run_startup_intro

if __name__ == "__main__":
    run_startup_intro()
    uvicorn.run(app, host="0.0.0.0", port=8000)
