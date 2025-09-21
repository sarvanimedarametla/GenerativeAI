import os
from dotenv import load_dotenv

load_dotenv()  # load from .env if present

# API keys
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()

# App behavior
STRICT_SOURCES = os.getenv("STRICT_SOURCES", "true").lower() in {"1", "true", "yes", "on"}
RECENCY_DAYS = int(os.getenv("RECENCY_DAYS", "7"))

# Trust list (tune as you like)
WHITELIST = {
    "AP News", "Reuters", "BBC News", "Bloomberg", "Financial Times", "WSJ",
    "The Verge", "Ars Technica", "TechCrunch", "ESPN", "The Guardian", "MIT Technology Review"
}
