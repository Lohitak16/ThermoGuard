import os
import requests
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()

MAP_KEY = os.getenv("FIRMS_MAP_KEY")

if not MAP_KEY:
    raise ValueError("FIRMS_MAP_KEY was not found!")

# Small test area:
# west, south, east, north
BBOX = "68,6,97,37"

# Get the most recent 1 day of VIIRS 375m data
url = (
    f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
    f"{MAP_KEY}/VIIRS_NOAA20_NRT/{BBOX}/5"
)

print("Requesting data from NASA FIRMS...")

response = requests.get(url)

print("HTTP status:", response.status_code)

if response.status_code != 200:
    print("Something went wrong:")
    print(response.text)
    exit()

# Save the data
output_file = "data/firms_test.csv"

with open(output_file, "w", encoding="utf-8") as file:
    file.write(response.text)

print("FIRMS data downloaded successfully!")
print("Saved to:", output_file)