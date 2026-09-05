from fastapi import FastAPI

app = FastAPI(title="Dharani-Mn API", version="1.0")

@app.get("/")
def read_root():
    return {"status": "Dharani-Mn Backend is Live", "mine": "Dongri Buzurg"}