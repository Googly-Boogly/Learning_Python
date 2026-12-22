import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4.1-mini")
EMBED_MODEL = "text-embedding-3-small"
DATABASE = os.getenv("DATABASE_PATH", "documents.sqlite3")
MAX_CONTENT = 50_000
