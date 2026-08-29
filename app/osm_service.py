import requests


def fetch_osm_industrial_facilities():
    url = "https://overpass-api.de/api/interpreter"

    query = """
    [out:json];
    (
      node["industrial"](17.30,78.40,17.50,78.60);
      way["industrial"](17.30,78.40,17.50,78.60);
    );
    out center;
    """

    response = requests.post(
        url,
        data={"data": query},
        headers={
            "User-Agent": "ThermoGuard-AI/1.0"
        },
        timeout=60
    )

    response.raise_for_status()

    return response.json()