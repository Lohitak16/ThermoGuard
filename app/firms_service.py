import os
from dotenv import load_dotenv

load_dotenv()


def get_firms_api_key():
    key = os.getenv("FIRMS_MAP_KEY")

    if not key:
        raise ValueError("FIRMS_MAP_KEY not found in .env")

    return key


if __name__ == "__main__":
    key = get_firms_api_key()

    print("FIRMS API key loaded successfully")
    print("Key length:", len(key))