import pystac_client
import planetary_computer

catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace
)

latitude = 19.99819
longitude = 74.01125

delta = 0.05

bbox = [
    longitude - delta,
    latitude - delta,
    longitude + delta,
    latitude + delta
]

print("Searching...")
print("Latitude:", latitude)
print("Longitude:", longitude)
print("BBox:", bbox)

search = catalog.search(
    collections=["sentinel-2-l2a"],
    bbox=bbox,
    datetime="2026-07-01/2026-08-31"
)

items = search.item_collection()

print()
print("Sentinel-2 images found:", len(items))

for item in items[:10]:

    print("\nID:", item.id)

    print(
        "Date:",
        item.datetime
    )

    print(
        "Cloud:",
        item.properties.get("eo:cloud_cover")
    )

    print("Assets:")

    for asset_name in item.assets:
        print(" ", asset_name)