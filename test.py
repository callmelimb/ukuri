import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

print("TAVILY_API_KEY loaded:", bool(os.environ.get("TAVILY_API_KEY")))