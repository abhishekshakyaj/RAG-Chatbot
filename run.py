"""Server launcher — runs the FastAPI app with uvicorn."""
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=["app", "static"],
        log_level="info",
    )
