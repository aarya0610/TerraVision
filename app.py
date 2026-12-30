import streamlit as st
import numpy as np
import rasterio
import folium
import planetary_computer
import requests
import pandas as pd
import textwrap

from pystac_client import Client
from datetime import datetime, timedelta, timezone
from streamlit_folium import st_folium
from rasterio.enums import Resampling


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="TerraVision",
    page_icon="🌍",
    layout="wide"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

DEFAULTS = {
    "selected_location": None,
    "scene_data": None,
    "change_data": None,
    "global_search_done": False
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# SATELLITE DATA FUNCTIONS
# --------------------------------------------------


def search_sentinel_items(
    lat,
    lon,
    cloud_limit=40,
    start_date=None,
    end_date=None
):

    catalog = Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace
    )

    today = datetime.now(timezone.utc).date()

    if start_date is None:
        start_date = today - timedelta(days=730)

    if end_date is None:
        end_date = today

    radius = 0.03

    min_lon = max(-180, lon - radius)
    max_lon = min(180, lon + radius)
    min_lat = max(-90, lat - radius)
    max_lat = min(90, lat + radius)

    datetime_range = (
        f"{start_date.isoformat()}T00:00:00Z/"
        f"{(end_date + timedelta(days=1)).isoformat()}T00:00:00Z"
    )

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=[
            min_lon,
            min_lat,
            max_lon,
            max_lat
        ],
        datetime=datetime_range,
        max_items=200
    )

    items = list(search.items())

    items.sort(
        key=lambda item: item.datetime.timestamp(),
        reverse=True
    )

    return items


def read_satellite_band(item, band_name, size=768):

    asset = item.assets.get(band_name)

    if asset is None:
        raise ValueError(
            f"Satellite band {band_name} is unavailable."
        )

    with rasterio.open(asset.href) as src:

        band = src.read(
            1,
            out_shape=(size, size),
            resampling=Resampling.bilinear
        ).astype(np.float32)

    return band


def stretch_band(band):

    band = band.astype(np.float32)

    lower = np.nanpercentile(band, 2)
    upper = np.nanpercentile(band, 98)

    stretched = (
        (band - lower) /
        (upper - lower + 1e-6)
    )

    stretched = np.clip(stretched, 0, 1)

    return (stretched * 255).astype(np.uint8)


def make_rgb(red, green, blue):

    rgb = np.dstack([
        stretch_band(red),
        stretch_band(green),
        stretch_band(blue)
    ])

    return rgb


def calculate_ndvi(nir, red):

    denominator = nir + red

    ndvi = np.divide(
        nir - red,
        denominator,
        out=np.zeros_like(nir, dtype=np.float32),
        where=denominator != 0
    )

    return np.clip(ndvi, -1, 1)



def load_scene(item):

    blue = read_satellite_band(item, "B02")
    green = read_satellite_band(item, "B03")
    red = read_satellite_band(item, "B04")
    nir = read_satellite_band(item, "B08")

    rgb = make_rgb(red, green, blue)

    ndvi = calculate_ndvi(nir, red)

    # Vegetation Analysis

    valid_pixels = (
        np.isfinite(nir)
        & np.isfinite(red)
        & ((nir + red) != 0)
    )

    if np.any(valid_pixels):

        vegetation_percentage = (
            np.sum(
                (ndvi > 0.2) & valid_pixels
            )
            / np.sum(valid_pixels)
        ) * 100

    else:
        vegetation_percentage = None

    # Water Surface Analysis (NDWI)

    water_denominator = green + nir

    valid_water_pixels = (
        np.isfinite(green)
        & np.isfinite(nir)
        & (water_denominator != 0)
    )

    ndwi = np.full(
        green.shape,
        np.nan,
        dtype=float
    )

    np.divide(
        green - nir,
        water_denominator,
        out=ndwi,
        where=valid_water_pixels
    )

    if np.any(valid_water_pixels):

        water_percentage = (
            np.sum(
                (ndwi > 0.1) & valid_water_pixels
            )
            / np.sum(valid_water_pixels)
        ) * 100

    else:
        water_percentage = None

    return {
        "blue": blue,
        "green": green,
        "red": red,
        "nir": nir,
        "rgb": rgb,
        "ndvi": ndvi,
        "ndwi": ndwi,
        "vegetation_percentage": vegetation_percentage,
        "water_percentage": water_percentage,
        "date": item.datetime.strftime("%d %B %Y"),
        "cloud": item.properties.get("eo:cloud_cover", 0),
        "id": item.id
    }


def get_latest_scene(lat, lon, cloud_limit=40):

    items = search_sentinel_items(
        lat,
        lon,
        cloud_limit
    )

    if not items:
        raise ValueError(
            "No Sentinel-2 images found for this location. "
            "Try increasing the cloud cover limit."
        )

    last_error = None

    for item in items:

        try:
            return load_scene(item)

        except Exception as error:
            last_error = error

    raise ValueError(
        f"Could not load satellite bands: {last_error}"
    )

def get_two_date_scenes(lat, lon, cloud_limit=40):

    items = search_sentinel_items(
        lat,
        lon,
        cloud_limit
    )

    unique_items = []
    used_dates = set()

    for item in items:

        scene_date = item.datetime.date()

        if scene_date not in used_dates:
            unique_items.append(item)
            used_dates.add(scene_date)

        if len(unique_items) >= 2:
            break

    if len(unique_items) < 2:
        raise ValueError(
            "Two different satellite dates were not found "
            "for this location. Try increasing cloud cover."
        )

    # Earlier date first, latest date second
    latest_scene = load_scene(unique_items[0])
    earlier_scene = load_scene(unique_items[1])

    return earlier_scene, latest_scene

# --------------------------------------------------
# HISTORICAL ENVIRONMENTAL DATA
# --------------------------------------------------

def get_historical_scenes(lat, lon, cloud_limit=40, max_dates=5):

    items = search_sentinel_items(
        lat,
        lon,
        cloud_limit
    )

    unique_items = []
    used_dates = set()

    for item in items:

        scene_date = item.datetime.date()

        if scene_date not in used_dates:
            unique_items.append(item)
            used_dates.add(scene_date)

        if len(unique_items) >= max_dates:
            break

    if len(unique_items) < 2:
        raise ValueError(
            "Not enough different satellite observation dates found."
        )

    # Arrange observations from oldest to newest
    unique_items.sort(
        key=lambda item: item.datetime
    )

    historical_scenes = []

    for item in unique_items:

        scene = load_scene(item)

        historical_scenes.append(scene)

    return historical_scenes


# --------------------------------------------------
# SEASONAL ENVIRONMENTAL ANALYSIS
# --------------------------------------------------
def get_seasonal_scenes(lat, lon, cloud_limit=40):
    items = search_sentinel_items(
        lat, lon, cloud_limit
    )

    season_months = {
        "Winter": [12, 1, 2],
        "Summer": [3, 4, 5],
        "Monsoon": [6, 7, 8, 9],
        "Post-Monsoon": [10, 11]
    }

    selected_items = {}

    # Search results are newest first.
    # Keep the latest available observation for each season.
    for item in items:
        month = item.datetime.month

        for season, months in season_months.items():
            if month in months and season not in selected_items:
                selected_items[season] = item

    seasonal_scenes = []

    for season in season_months:
        item = selected_items.get(season)

        if item is not None:
            scene = load_scene(item)

            seasonal_scenes.append({
                "season": season,
                "date": scene["date"],
                "ndvi": float(np.nanmean(scene["ndvi"])),
                "vegetation": scene.get(
                    "vegetation_percentage"
                ),
                "water": scene.get("water_percentage"),
                "cloud": scene.get("cloud"),
                "rgb": scene["rgb"]
            })

    if not seasonal_scenes:
        raise ValueError(
            "No suitable seasonal satellite observations found."
        )

    return seasonal_scenes


# --------------------------------------------------
# DEFORESTATION & GREEN COVER MONITORING
# --------------------------------------------------
def calculate_green_cover_change(lat, lon):
    earlier_scene, latest_scene = get_two_date_scenes(
        lat, lon
    )

    earlier_cover = earlier_scene.get(
        "vegetation_percentage"
    )
    latest_cover = latest_scene.get(
        "vegetation_percentage"
    )

    if earlier_cover is None or latest_cover is None:
        raise ValueError(
            "Vegetation data is unavailable for comparison."
        )

    change = latest_cover - earlier_cover

    return {
        "earlier_scene": earlier_scene,
        "latest_scene": latest_scene,
        "earlier_cover": earlier_cover,
        "latest_cover": latest_cover,
        "change": change
    }


# --------------------------------------------------
# LAND SURFACE TEMPERATURE - LANDSAT 8/9
# --------------------------------------------------
def get_land_surface_temperature(lat, lon, cloud_limit=30):

    from rasterio.windows import from_bounds, Window
    from rasterio.warp import transform_bounds

    # Search area around selected location
    radius = 0.03

    bbox = [
        max(-180, lon - radius),
        max(-90, lat - radius),
        min(180, lon + radius),
        min(90, lat + radius)
    ]

    end_date = datetime.now(timezone.utc)
    start_date = end_date - timedelta(days=730)

    catalog = Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace
    )

    search = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=(
            f"{start_date.isoformat()}/"
            f"{end_date.isoformat()}"
        ),
        query={
            "eo:cloud_cover": {"lt": cloud_limit},
            "platform": {
                "in": ["landsat-8", "landsat-9"]
            }
        },
        max_items=30
    )

    items = list(search.items())

    if not items:
        raise ValueError(
            "No suitable Landsat 8/9 thermal observations found "
            "for this location."
        )

    # Select the latest observation
    items.sort(
        key=lambda item: item.datetime,
        reverse=True
    )

    item = items[0]

    if "lwir11" not in item.assets:
        raise ValueError(
            "Thermal temperature band is unavailable."
        )

    # Read the selected location's thermal pixels
    with rasterio.open(item.assets["lwir11"].href) as src:

        projected_bounds = transform_bounds(
            "EPSG:4326",
            src.crs,
            *bbox
        )

        window = from_bounds(
            *projected_bounds,
            transform=src.transform
        )

        window = window.intersection(
            Window(0, 0, src.width, src.height)
        )

        raw = src.read(
            1,
            window=window,
            out_shape=(256, 256),
            resampling=Resampling.average,
            masked=True
        )

    raw_values = np.ma.filled(
        raw.astype("float32"),
        np.nan
    )

    raw_values[raw_values == 0] = np.nan

    # Landsat Collection 2 surface temperature scaling
    temperature_kelvin = (
        raw_values * 0.00341802 + 149.0
    )

    temperature_celsius = (
        temperature_kelvin - 273.15
    )

    valid = (
        np.isfinite(temperature_celsius)
        & (temperature_celsius > -50)
        & (temperature_celsius < 80)
    )

    if not np.any(valid):
        raise ValueError(
            "No valid temperature pixels found."
        )

    temperature_map = np.where(
        valid,
        temperature_celsius,
        np.nan
    )

    return {
        "temperature_map": temperature_map,
        "mean_temperature": float(
            np.nanmean(temperature_map)
        ),
        "min_temperature": float(
            np.nanmin(temperature_map)
        ),
        "max_temperature": float(
            np.nanmax(temperature_map)
        ),
        "date": item.datetime.strftime("%d %B %Y"),
        "cloud": item.properties.get(
            "eo:cloud_cover", 0
        ),
        "scene_id": item.id
    }


# --------------------------------------------------
# WATER BODY & FLOOD MONITORING
# --------------------------------------------------
def calculate_water_body_change(lat, lon):

    earlier_scene, latest_scene = get_two_date_scenes(
        lat, lon
    )

    earlier_ndwi = earlier_scene["ndwi"]
    latest_ndwi = latest_scene["ndwi"]

    if earlier_ndwi.shape != latest_ndwi.shape:
        raise ValueError(
            "Satellite image dimensions do not match."
        )

    earlier_valid = np.isfinite(earlier_ndwi)
    latest_valid = np.isfinite(latest_ndwi)

    common_valid = earlier_valid & latest_valid

    if not np.any(common_valid):
        raise ValueError(
            "No valid water observation pixels found."
        )

    # NDWI threshold-based water identification
    earlier_water = (
    (earlier_ndwi > 0.0) & common_valid
)

    latest_water = (
    (latest_ndwi > 0.0) & common_valid
)

    total_pixels = np.sum(common_valid)

    earlier_percentage = (
        np.sum(earlier_water) / total_pixels
    ) * 100

    latest_percentage = (
        np.sum(latest_water) / total_pixels
    ) * 100

    change = latest_percentage - earlier_percentage

    # Water extent change map
    
    # Water extent change map with satellite background
    change_map = latest_scene["rgb"].copy()
        # Identify missing satellite image pixels
    valid_rgb = np.any(change_map > 0, axis=2)

    # Display missing pixels with a neutral background
    change_map[~valid_rgb] = [35, 45, 55]

    if change_map.dtype != np.uint8:
        change_map = np.clip(
            change_map, 0, 255
        ).astype(np.uint8)

    # Blue: Persistent Water
    persistent_water = (
        earlier_water & latest_water
    )

    # Yellow: Newly Detected Water
    newly_detected_water = (
        latest_water & ~earlier_water
    )

    # Orange: Reduced Water
    reduced_water = (
        earlier_water & ~latest_water
    )

    # Apply coloured overlays
    change_map[persistent_water] = (
        40, 130, 255
    )

    change_map[newly_detected_water] = (
        255, 220, 0
    )

    change_map[reduced_water] = (
        255, 120, 0
    )


    return {
        "earlier_scene": earlier_scene,
        "latest_scene": latest_scene,
        "earlier_water": float(earlier_percentage),
        "latest_water": float(latest_percentage),
        "change": float(change),
        "change_map": change_map
    }


# --------------------------------------------------
# URBAN EXPANSION MONITORING
# --------------------------------------------------
def calculate_urban_expansion(lat, lon, cloud_limit=40):

    items = search_sentinel_items(
        lat, lon, cloud_limit
    )

    # Keep one observation per date
    unique_items = {}
    for item in items:
        scene_date = item.datetime.date()
        if scene_date not in unique_items:
            unique_items[scene_date] = item

    if len(unique_items) < 2:
        raise ValueError(
            "Not enough different satellite observation dates."
        )

    # Compare oldest and newest available observations
    ordered_items = sorted(
        unique_items.values(),
        key=lambda item: item.datetime
    )

    earlier_item = ordered_items[0]
    latest_item = ordered_items[-1]

    def calculate_ndbi(item):
        nir = read_satellite_band(item, "B08")
        swir = read_satellite_band(item, "B11")

        if nir.shape != swir.shape:
            raise ValueError(
                "NIR and SWIR image dimensions do not match."
            )

        denominator = swir + nir

        valid = (
            np.isfinite(swir)
            & np.isfinite(nir)
            & (denominator != 0)
        )

        ndbi = np.full(
            nir.shape, np.nan, dtype=float
        )

        np.divide(
            swir - nir,
            denominator,
            out=ndbi,
            where=valid
        )

        return ndbi

    earlier_ndbi = calculate_ndbi(earlier_item)
    latest_ndbi = calculate_ndbi(latest_item)

    common_valid = (
        np.isfinite(earlier_ndbi)
        & np.isfinite(latest_ndbi)
    )

    if not np.any(common_valid):
        raise ValueError(
            "No valid NDBI pixels available."
        )

    # Experimental built-up proxy threshold
    earlier_built = (
        (earlier_ndbi > 0.1) & common_valid
    )

    latest_built = (
        (latest_ndbi > 0.1) & common_valid
    )

    total_pixels = np.sum(common_valid)

    earlier_percentage = (
        np.sum(earlier_built) / total_pixels
    ) * 100

    latest_percentage = (
        np.sum(latest_built) / total_pixels
    ) * 100

    change_map = np.zeros(
        (*earlier_ndbi.shape, 3),
        dtype=np.uint8
    )

    # Grey: background
    # Blue: built-up in both observations
    # Yellow: newly detected built-up proxy
    # Orange: built-up proxy no longer detected

    change_map[earlier_built & latest_built] = (
        70, 130, 220
    )

    change_map[latest_built & ~earlier_built] = (
        255, 220, 0
    )

    change_map[earlier_built & ~latest_built] = (
        255, 140, 0
    )

    return {
        "earlier_date": earlier_item.datetime.strftime(
            "%d %B %Y"
        ),
        "latest_date": latest_item.datetime.strftime(
            "%d %B %Y"
        ),
        "earlier_percentage": float(earlier_percentage),
        "latest_percentage": float(latest_percentage),
        "change": float(
            latest_percentage - earlier_percentage
        ),
        "earlier_ndbi": earlier_ndbi,
        "latest_ndbi": latest_ndbi,
        "change_map": change_map
    }

@st.cache_data(ttl=600)
def get_air_quality(lat, lon):

    url = "https://air-quality-api.open-meteo.com/v1/air-quality"

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "us_aqi,european_aqi,pm10,pm2_5,"
            "carbon_monoxide,nitrogen_dioxide,"
            "sulphur_dioxide,ozone,aerosol_optical_depth"
        ),
        "timezone": "auto"
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        if "current" not in data:
            return None

        return data["current"]

    except Exception as e:
        return {"error": str(e)}

@st.cache_data(ttl=1800)
def get_air_quality_history(lat, lon):
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "us_aqi,pm2_5",
        "past_days": 7,
        "forecast_days": 0,
        "timezone": "auto"
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()
        hourly = data.get("hourly", {})

        if not hourly.get("time"):
            return None

        history = pd.DataFrame({
            "Time": pd.to_datetime(hourly["time"]),
            "US AQI": hourly["us_aqi"],
            "PM2.5": hourly["pm2_5"]
        })

        return history.dropna(
            subset=["US AQI", "PM2.5"],
            how="all"
        )

    except Exception as e:
        print("Air Quality History Error:", e)
        return None

def ensure_scene_loaded(selected_date=None):

    selected = st.session_state.selected_location

    if not selected:
        return None

    if selected_date is None:
        return get_latest_scene(
            selected["lat"],
            selected["lon"]
        )

    cache_key = (
        f"{selected['lat']}_{selected['lon']}_{selected_date}"
    )

    if "date_scene_cache" not in st.session_state:
        st.session_state.date_scene_cache = {}

    if cache_key in st.session_state.date_scene_cache:
        return st.session_state.date_scene_cache[cache_key]

    with st.spinner(
        "Fetching satellite imagery for selected date..."
    ):

        items = search_sentinel_items(
            selected["lat"],
            selected["lon"],
            cloud_limit=40,
            start_date=selected_date - timedelta(days=5),
            end_date=selected_date + timedelta(days=5)
        )

        if not items:
            return None

        scene = load_scene(items[0])

        st.session_state.date_scene_cache[cache_key] = scene

    return scene
        
# --------------------------------------------------
# LIVE WEATHER DATA
# --------------------------------------------------

@st.cache_data(ttl=600)
def get_current_weather(lat, lon):

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "apparent_temperature,"
            "precipitation,"
            "weather_code,"
            "cloud_cover,"
            "wind_speed_10m"
        ),
        "timezone": "auto"
    }

    response = requests.get(
        url,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    data = response.json()

    return data["current"]
@st.cache_data(ttl=3600)
def get_city_name(lat, lon):
    try:
        url = "https://nominatim.openstreetmap.org/reverse"

        params = {
            "lat": lat,
            "lon": lon,
            "format": "json",
            "zoom": 10
        }

        response = requests.get(
            url,
            params=params,
            headers={"User-Agent": "TerraVision-App"},
            timeout=15
        )

        response.raise_for_status()
        address = response.json().get("address", {})

        city = (
            address.get("city")
            or address.get("town")
            or address.get("village")
            or address.get("municipality")
            or address.get("county")
        )

        state = address.get("state")
        country = address.get("country")

        return ", ".join(
            part for part in [city, state, country] if part
        ) or "Selected Location"

    except Exception:
        return "Selected Location"

@st.cache_data(ttl=3600)
def get_coordinates_from_city(city_name):

    try:
        url = "https://nominatim.openstreetmap.org/search"

        params = {
            "q": city_name,
            "format": "json",
            "limit": 1
        }

        response = requests.get(
            url,
            params=params,
            headers={"User-Agent": "TerraVision-App"},
            timeout=15
        )

        response.raise_for_status()

        results = response.json()

        if not results:
            return None

        return {
            "lat": float(results[0]["lat"]),
            "lon": float(results[0]["lon"]),
            "name": results[0]["display_name"]
        }

    except Exception:
        return None

@st.cache_data(ttl=3600)
def get_7_day_forecast(lat, lon):

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": (
            "temperature_2m_max,"
            "temperature_2m_min,"
            "precipitation_probability_max,"
            "cloud_cover_mean,"
            "weather_code"
        ),
        "forecast_days": 7,
        "timezone": "auto"
    }

    response = requests.get(
        url,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    data = response.json()

    return data["daily"]


def get_weather_description(code):

    descriptions = {
        0: "Clear Sky",
        1: "Mainly Clear",
        2: "Partly Cloudy",
        3: "Overcast",
        45: "Foggy",
        48: "Rime Fog",
        51: "Light Drizzle",
        53: "Moderate Drizzle",
        55: "Dense Drizzle",
        61: "Light Rain",
        63: "Moderate Rain",
        65: "Heavy Rain",
        71: "Light Snow",
        73: "Moderate Snow",
        75: "Heavy Snow",
        80: "Rain Showers",
        81: "Moderate Showers",
        82: "Heavy Showers",
        95: "Thunderstorm",
        96: "Thunderstorm with Hail",
        99: "Heavy Thunderstorm"
    }

    return descriptions.get(code, "Weather information unavailable")

# --------------------------------------------------
# SPACE-THEMED INTERFACE
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --tv-cyan: #67e8f9;
    --tv-blue: #5aa8ff;
    --tv-muted: #9aaec7;
}

html, body, [class*="css"] {
    font-family: Inter, sans-serif;
}

.stApp {
    background: radial-gradient(
        ellipse at 50% 15%,
        #142c43 0%,
        #081321 42%,
        #030811 100%
    );
    color: #edf7ff;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.15rem;
    padding-bottom: 2rem;
}

section[data-testid="stSidebar"] {
    display: block;
    background: #071321;
    border-right: 1px solid rgba(128,190,220,.2);
}

section[data-testid="stSidebar"] > div {
    background: #071321;
}

div[role="radiogroup"] {
    gap: .55rem;
    justify-content: center;
}

div[role="radiogroup"] label {
    background: rgba(17,34,54,.72);
    border: 1px solid rgba(120,190,220,.18);
    border-radius: 999px;
    padding: .38rem 1.05rem;
    color: #b9c9da;
}

div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(110deg,#123b43,#1b3546);
    border-color: #80e6dc;
    color: #fff;
    box-shadow: 0 0 18px rgba(70,220,220,.16);
}

div[role="radiogroup"] label p {
    font-size: .82rem;
}

h1,h2,h3 {
    color: #f4faff !important;
    letter-spacing: -.025em;
}

.tv-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 0 0 10px;
}

.tv-mark {
    width: 38px;
    height: 38px;
    border-radius: 50%;
    display: grid;
    place-items: center;
    color: #8ff5f0;
    border: 1px solid #4ccdd4;
    background: #0c2637;
    box-shadow: 0 0 22px #1c8190;
}

.tv-brand-name {
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: .08em;
    color: #f3fbff;
}

.tv-kicker {
    color: #72dce7;
    font-size: .72rem;
    letter-spacing: .22em;
    text-transform: uppercase;
    font-weight: 700;
}

.tv-panel {
    background: linear-gradient(
        145deg,
        rgba(20,39,62,.92),
        rgba(7,17,31,.94)
    );
    border: 1px solid rgba(128,190,220,.22);
    border-radius: 20px;
    padding: 17px;
    box-shadow: 0 12px 35px rgba(0,0,0,.25),
                inset 0 1px rgba(255,255,255,.04);
}

.tv-panel h3 {
    font-size: 1rem;
    margin: 0 0 12px;
}

.tv-small {
    color: #9eb2c8;
    font-size: .76rem;
}

.tv-item {
    background: rgba(80,120,160,.13);
    border: 1px solid rgba(150,200,230,.12);
    border-radius: 13px;
    padding: 11px;
    margin: 9px 0;
}

.tv-item strong {
    color: #f1f8ff;
    font-size: .84rem;
    display: block;
    margin: 3px 0;
}

.tv-pill {
    display: inline-block;
    border: 1px solid rgba(105,226,224,.4);
    color: #8cece6;
    border-radius: 20px;
    padding: 3px 9px;
    font-size: .68rem;
    margin-top: 5px;
}

.tv-globe-wrap {
    min-height: 430px;
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    border-radius: 22px;
    background: radial-gradient(
        ellipse at center,
        rgba(28,92,128,.2),
        rgba(4,13,25,.05) 66%
    );
}

.tv-stars {
    position: absolute;
    inset: 0;
    background-image:
        radial-gradient(#b9eaff 1px,transparent 1.5px),
        radial-gradient(#7ddcff 1px,transparent 1.5px);
    background-size: 73px 73px,113px 113px;
    background-position: 8px 15px,39px 48px;
    opacity: .35;
}

.tv-globe {
    width: min(34vw,360px);
    height: min(34vw,360px);
    min-width: 245px;
    min-height: 245px;
    border-radius: 50%;
    position: relative;
    background: radial-gradient(
        circle at 34% 28%,
        rgba(160,235,255,.9) 0%,
        rgba(57,144,190,.7) 8%,
        rgba(11,54,87,.95) 42%,
        #06172c 72%
    );
    box-shadow:
        inset -28px -12px 45px rgba(0,0,0,.85),
        inset 10px 8px 25px rgba(155,235,255,.42),
        0 0 28px rgba(65,190,245,.55),
        0 0 90px rgba(41,157,220,.28);
    border: 1px solid rgba(133,225,255,.55);
    overflow: hidden;
}

.tv-globe:before {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: 50%;
    background:
        radial-gradient(
            ellipse at 32% 32%,
            transparent 0 17%,
            rgba(132,222,255,.22) 17.4% 17.8%,
            transparent 18.2% 32%,
            rgba(132,222,255,.18) 32.4% 32.8%,
            transparent 33.2%
        ),
        repeating-linear-gradient(
            0deg,
            transparent 0 34px,
            rgba(127,216,255,.17) 35px,
            transparent 36px
        ),
        repeating-linear-gradient(
            90deg,
            transparent 0 34px,
            rgba(127,216,255,.14) 35px,
            transparent 36px
        );
}

.tv-globe:after {
    content: "";
    position: absolute;
    inset: 7% 18%;
    border-radius: 50%;
    border: 1px solid rgba(146,229,255,.22);
    box-shadow: 0 0 18px rgba(110,218,255,.25);
}

.tv-orbit {
    position: absolute;
    width: 118%;
    height: 34%;
    border: 1px solid rgba(130,225,255,.48);
    border-radius: 50%;
    transform: rotate(-22deg);
    box-shadow: 0 0 12px rgba(83,197,255,.3);
}

.tv-orbit.two {
    width: 130%;
    height: 48%;
    transform: rotate(62deg);
    border-color: rgba(119,210,240,.23);
}

.tv-center {
    position: absolute;
    z-index: 2;
    bottom: 7%;
    left: 50%;
    transform: translateX(-50%);
}

.tv-center a {
    text-decoration: none;
    color: #eaffff;
    background: linear-gradient(110deg,#123b46,#173d35);
    border: 1px solid #7de5ce;
    border-radius: 22px;
    padding: 9px 22px;
    font-size: .82rem;
}

.tv-stat {
    color: #f5fbff;
    font-size: 1.25rem;
    font-weight: 700;
    margin-top: 5px;
}

.tv-stat-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 12px;
}

.tv-stat-box {
    background: rgba(96,142,180,.12);
    padding: 10px;
    border-radius: 12px;
}

.tv-bar {
    height: 5px;
    background: #263c50;
    border-radius: 8px;
    margin-top: 7px;
    overflow: hidden;
}

.tv-bar span {
    display: block;
    height: 100%;
    background: linear-gradient(90deg,#4d9ebd,#8ce8dc);
    border-radius: 8px;
}

div[data-testid="stMetric"] {
    background: rgba(24,47,69,.7);
    border: 1px solid rgba(120,190,220,.2);
    padding: 12px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #9fb5ca;
}

.stButton>button {
    border-radius: 22px;
    border: 1px solid #71ded8;
    background: linear-gradient(110deg,#123d48,#183c37);
    color: #efffff;
}

hr {
    border-color: rgba(130,190,220,.18);
}

@media(max-width:900px) {
    .tv-globe-wrap {
        min-height: 330px;
    }

    .tv-globe {
        width: 260px;
        height: 260px;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER AND SIDEBAR NAVIGATION
# --------------------------------------------------

st.markdown("""
<div class="tv-brand">
    <div class="tv-mark">✦</div>
    <div>
        <div class="tv-brand-name">TERRAVISION</div>
        <div class="tv-kicker">Earth observation command center</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("""
<div class="tv-brand">
    <div class="tv-mark">✦</div>
    <div>
        <div class="tv-brand-name">TERRAVISION</div>
        <div class="tv-kicker">Mission Control</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()


# --------------------------------------------------
# TERRAVISION SIDEBAR NAVIGATION
# --------------------------------------------------

if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"


# Preserve existing dashboard shortcuts
if st.session_state.get("dashboard_jump"):
    st.session_state.active_page = st.session_state.pop(
        "dashboard_jump"
    )


def set_active_page(target):
    st.session_state.active_page = target


def nav_button(label, target):
    st.sidebar.button(
        label,
        key="nav_" + target.lower().replace(" ", "_"),
        use_container_width=True,
        type=(
            "primary"
            if st.session_state.active_page == target
            else "secondary"
        ),
        on_click=set_active_page,
        args=(target,)
    )


# MAIN
st.sidebar.markdown("### 🏠 MAIN")

nav_button("📊 Dashboard", "Dashboard")
nav_button("🗺️ Global Map", "Global Map")
nav_button("🌐 Global Satellite", "Global Satellite")


# SATELLITE DATA
st.sidebar.divider()
st.sidebar.markdown("### 🛰️ SATELLITE DATA")

nav_button("🖼️ Satellite Imagery", "Satellite Imagery")
nav_button("🌍 Land Analysis", "Land Analysis")


# ANALYTICS
st.sidebar.divider()
st.sidebar.markdown("### 📈 ANALYTICS")

nav_button("🔍 Change Detection", "Change Detection")
nav_button("🌳 Green Cover Monitoring", "Green Cover Monitoring")
nav_button("🌡️ Temperature Monitoring", "Temperature Monitoring")
nav_button("💧 Water & Flood Monitoring", "Water & Flood Monitoring")
nav_button("🏙️ Urban Expansion", "Urban Expansion")
nav_button("🌫️ Air Quality Monitoring", "Air Quality Monitoring")
nav_button("🌎 Multi-Location Comparison", "Multi-Location Comparison")
nav_button("🛰️ Data Quality Report", "Satellite Data Quality Report")
nav_button("📌 Saved Locations", "Saved Locations")
nav_button("⚠️ Environmental Risk Assessment", "Environmental Risk Assessment")
nav_button("📅 Historical Comparison", "Historical Environmental Comparison")
nav_button("🌦️ Seasonal Analysis", "Seasonal Environmental Analysis")


# INFORMATION
st.sidebar.divider()
st.sidebar.markdown("### ℹ️ INFORMATION")

nav_button("📖 About TerraVision", "About")


# SELECTED PAGE
page = st.session_state.active_page


# SYSTEM STATUS
st.sidebar.divider()
st.sidebar.markdown("**🟢 SYSTEM STATUS**")
st.sidebar.success("Satellite data system online")

if st.session_state.selected_location:

    st.sidebar.caption("SELECTED LOCATION")

    st.sidebar.write(
        f"Latitude: {st.session_state.selected_location['lat']:.4f}"
    )

    st.sidebar.write(
        f"Longitude: {st.session_state.selected_location['lon']:.4f}"
    )

else:
    st.sidebar.info("No location selected")


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------


if page == "Dashboard":

    loc = st.session_state.selected_location
    scene = st.session_state.scene_data

    # Dashboard styling
    st.markdown("""
    <style>
    .block-container {
        max-width: 1500px;
        padding-top: 1rem;
    }

    .dash-panel {
        background: linear-gradient(145deg,
            rgba(24,48,73,.96),
            rgba(7,18,33,.98));
        border: 1px solid rgba(126,194,226,.23);
        border-radius: 17px;
        padding: 15px;
        box-shadow: 0 12px 28px rgba(0,0,0,.24);
        margin-bottom: 12px;
    }

    .dash-heading {
        font-size: 15px;
        font-weight: 700;
        color: #effaff;
        margin-bottom: 9px;
    }

    .dash-sub {
        font-size: 10px;
        letter-spacing: 1.4px;
        color: #76dce9;
        text-transform: uppercase;
    }

    .sat-card {
        background: linear-gradient(140deg,
            #263f5b, #101f35);
        border: 1px solid rgba(150,205,240,.18);
        border-radius: 13px;
        padding: 12px;
        margin: 10px 0;
    }

    .sat-icon {
        font-size: 35px;
        padding: 5px 0;
    }

    .sat-title {
        color: #f1faff;
        font-size: 13px;
        font-weight: 700;
    }

    .sat-description {
        color: #a9c0d5;
        font-size: 11px;
        line-height: 1.5;
    }

    .earth-stage {
        min-height: 395px;
        position: relative;
        border-radius: 20px;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        background:
          radial-gradient(ellipse at center,
          rgba(37,112,157,.30),
          rgba(3,12,25,.1) 68%);
    }

    
.earth-globe {
    width: min(29vw, 340px);
    height: min(29vw, 340px);
    min-width: 230px;
    min-height: 230px;
    position: relative;
    border-radius: 50%;
    overflow: hidden;

    background-image:
        linear-gradient(
            90deg,
            rgba(2,12,28,.18),
            rgba(2,12,28,.02),
            rgba(2,12,28,.55)
        ),
        url("https://assets.science.nasa.gov/content/dam/science/cds/svs/a000000/a002900/a002915/bluemarble-2048.png");

    background-size: 100% 100%, 200% 100%;
    background-position: center, 0% center;
    background-repeat: no-repeat;

    border: 1px solid rgba(155,229,255,.8);

    box-shadow:
        inset -25px -15px 45px #020814,
        inset 10px 8px 25px rgba(180,235,255,.35),
        0 0 35px rgba(75,194,255,.6),
        0 0 100px rgba(40,140,210,.35);

    animation: earthRotate 35s linear infinite;
}

.earth-globe:before {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: 50%;

    background:
        radial-gradient(
            circle at 35% 30%,
            rgba(255,255,255,.2),
            transparent 45%
        ),
        linear-gradient(
            90deg,
            transparent 45%,
            rgba(0,10,25,.4)
        );

    box-shadow: inset -25px -10px 35px #020814;
}

.earth-globe:after {
    content: "";
    position: absolute;
    inset: -5%;
    border-radius: 50%;
    border: 2px solid rgba(91,205,255,.25);
    box-shadow:
        0 0 18px rgba(91,205,255,.5),
        inset 0 0 20px rgba(91,205,255,.15);
}

@keyframes earthRotate {
    from {
        background-position: center, 0% center;
    }
    to {
        background-position: center, 100% center;
    }
}

    
.orbit-ring {
    position: absolute;
    width: 125%;
    height: 43%;
    border: 1px solid rgba(126,218,255,.55);
    border-radius: 50%;
    transform: rotate(55deg);
    animation: orbitSpin 12s linear infinite;
    pointer-events: none;
}

.orbit-ring.second {
    width: 145%;
    height: 52%;
    transform: rotate(-35deg);
    border-color: rgba(126,218,255,.3);
    animation: orbitSpinReverse 18s linear infinite;
}

@keyframes orbitSpin {
    from { rotate: 0deg; }
    to { rotate: 360deg; }
}

@keyframes orbitSpinReverse {
    from { rotate: 0deg; }
    to { rotate: -360deg; }
}

.orbit-satellite {
    position: absolute;
    z-index: 4;
    font-size: 23px;
    filter: drop-shadow(0 0 8px #65dfff);
    animation: satelliteFloat 7s ease-in-out infinite;
}

@keyframes satelliteFloat {
    0%, 100% { transform: translate(105px,-115px) rotate(0deg); }
    50% { transform: translate(-105px,110px) rotate(25deg); }
}


    .earth-stars {
        position: absolute;
        inset: 0;
        opacity: .42;
        background-image:
          radial-gradient(#d5f5ff 1px, transparent 1.5px),
          radial-gradient(#8ddcff 1px, transparent 1.5px);
        background-size: 67px 67px, 109px 109px;
        background-position: 10px 12px, 35px 45px;
    }

    .orbit-visual {
        height: 145px;
        border-radius: 13px;
        background:
          radial-gradient(circle at center,
          #1c6685, #07192d 55%, #06101d);
        border: 1px solid rgba(117,211,240,.25);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 55px;
        box-shadow: inset 0 0 25px rgba(69,184,225,.16);
    }

    .data-line {
        display: flex;
        justify-content: space-between;
        gap: 5px;
        padding: 7px 0;
        border-bottom: 1px solid rgba(150,195,220,.13);
        font-size: 11px;
        color: #b4c9dc;
    }

    .data-line strong {
        color: #eaf8ff;
    }

    .data-bar {
        height: 4px;
        background: #263c50;
        border-radius: 10px;
        margin-top: 5px;
    }

    .data-bar span {
        display: block;
        height: 4px;
        border-radius: 10px;
        background: linear-gradient(90deg,#4b9fbd,#91edda);
    }

    .bottom-card {
        min-height: 145px;
    }

    @media(max-width:800px) {
        .earth-stage {min-height:300px;}
        .earth-globe {
            width:240px;
            height:240px;
        }
    }
    </style>
    """, unsafe_allow_html=True)
    # --------------------------------------------------
    # MISSION CONTROL HEADER
    # --------------------------------------------------

    st.components.v1.html("""
    <html>
    <head>
    <style>
    body {
        margin: 0;
        background: transparent;
        font-family: Arial, sans-serif;
    }

    .mission-hero {
        padding: 30px;
        border-radius: 20px;
        background: linear-gradient(
            120deg, #071827, #102f43, #123c4a
        );
        border: 1px solid rgba(90,200,190,.25);
        margin-bottom: 15px;
    }

    .mission-tag {
        color: #55d6c2;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 3px;
    }

    .mission-title {
        color: white;
        font-size: 36px;
        font-weight: 850;
        margin-top: 12px;
    }

    .mission-description {
        color: #b6cbd6;
        font-size: 14px;
        margin-top: 10px;
        line-height: 1.7;
    }

    .mission-status {
        display: inline-block;
        margin-top: 18px;
        padding: 8px 14px;
        border-radius: 20px;
        background: rgba(0,210,150,.12);
        color: #5ce6b0;
        font-size: 11px;
        font-weight: 700;
        border: 1px solid rgba(92,230,176,.3);
    }
    </style>
    </head>

    <body>
    <div class="mission-hero">

        <div class="mission-tag">
            EARTH OBSERVATION • MISSION CONTROL
        </div>

        <div class="mission-title">
            TerraVision
        </div>

        <div class="mission-description">
            Environmental Intelligence Platform<br>
            Monitor our planet through satellite imagery,
            environmental analytics and change detection.
        </div>

        <div class="mission-status">
            ● SATELLITE DATA SYSTEM ONLINE
        </div>

    </div>
    </body>
    </html>
    """, height=230, scrolling=False)

    # LOCATION STATUS
    if loc:
        st.success(
            f"📍 Active Study Location: "
            f"{loc['lat']:.4f}, {loc['lon']:.4f}"
        )
    else:
        st.info(
            "📍 No study location selected. "
            "Open Global Map to select a location."
        )

    

    # Main three-column layout
    left, center, right = st.columns(
        [1.0, 2.05, 1.0],
        gap="medium"
    )

    # LEFT: Satellite insight cards
    with left:

        st.markdown("""
        <div class="dash-panel">
          <div class="dash-heading">AI Insights</div>
          <div class="dash-sub">Satellite intelligence</div>
          <hr style="border-color:#30465d;">
          <div style="text-align:center;font-size:11px;
          color:#b5c9db;">PREDICTION & MONITORING</div>

          <div class="sat-card">
            <div class="sat-icon">🛰️</div>
            <div class="dash-sub">Satellite mission</div>
            <div class="sat-title">Sentinel-2</div>
            <div class="sat-description">
              Multispectral Earth observation and surface monitoring.
            </div>
          </div>

          <div class="sat-card">
            <div class="sat-icon">🌱</div>
            <div class="dash-sub">Vegetation intelligence</div>
            <div class="sat-title">NDVI Scanner</div>
            <div class="sat-description">
              Monitor vegetation patterns through spectral bands.
            </div>
          </div>

          <div class="sat-card">
            <div class="sat-icon">🌊</div>
            <div class="dash-sub">Environmental watch</div>
            <div class="sat-title">Land & Water</div>
            <div class="sat-description">
              Explore surface patterns and environmental indicators.
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "🛰️ Explore Satellite Data",
            use_container_width=True
        ):
            st.session_state["dashboard_jump"] = "Satellite Imagery"
            st.rerun()

    # CENTER: Earth globe
    with center:

        st.markdown("""
        <div class="earth-stage">
          <div class="earth-stars"></div>
          <div class="orbit-ring second"></div>
          <div class="earth-globe"></div>
          <div class="orbit-ring"></div>
          <div class="orbit-satellite">🛰️</div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "🌍  EXPLORE SELECTED LOCATION",
            type="primary",
            use_container_width=True
        ):
            st.session_state["dashboard_jump"] = "Global Map"
            st.rerun()

        if loc:

            st.markdown(
                f"""
                <div style="text-align:center;color:#9fc5da;
                font-size:11px;margin-top:7px;">
                Active study area:
                {get_city_name(loc["lat"], loc["lon"])}
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown("""
            <div style="text-align:center;color:#9fc5da;
            font-size:11px;margin-top:7px;">
            Select a location on the Global Map to begin.
            </div>
            """, unsafe_allow_html=True)

    # RIGHT: Selected satellite and observation information
    with right:

        st.markdown("""
        <div class="dash-panel">
          <div class="dash-heading">Satellite Information</div>
          <div class="dash-sub">Current observation</div>
        """, unsafe_allow_html=True)

        if loc:

            st.markdown(
                f"""
                <div class="data-line">
                  <span>Latitude</span>
                  <strong>{loc['lat']:.4f}</strong>
                </div>
                <div class="data-line">
                  <span>Longitude</span>
                  <strong>{loc['lon']:.4f}</strong>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown("""
            <div class="data-line">
              <span>Selected location</span>
              <strong>Not selected</strong>
            </div>
            """, unsafe_allow_html=True)

        if scene:

            st.markdown(
                f"""
                <div class="data-line">
                  <span>Image date</span>
                  <strong>{scene['date']}</strong>
                </div>
                <div class="data-line">
                  <span>Cloud cover</span>
                  <strong>{scene['cloud']:.1f}%</strong>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown("""
            <div class="data-line">
              <span>Image date</span>
              <strong>Awaiting scan</strong>
            </div>
            <div class="data-line">
              <span>Cloud cover</span>
              <strong>--</strong>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
          <div class="dash-sub" style="margin-top:15px;">
            Orbit visual
          </div>
          <div class="orbit-visual">🪐</div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "View Global Satellite",
            use_container_width=True
        ):
            st.session_state["dashboard_jump"] = "Global Satellite"
            st.rerun()

   
    # LIVE WEATHER AND CLOUD INTELLIGENCE

    st.markdown("""
    <div class="dash-panel">
        <div class="dash-heading">
            🌦️ Live Weather & Cloud Intelligence
        </div>
        <div class="dash-sub">
            Real-time atmospheric conditions
        </div>
    </div>
    """, unsafe_allow_html=True)

    if loc:

        try:

            with st.spinner("Fetching live weather data..."):

                weather = get_current_weather(
                    loc["lat"],
                    loc["lon"]
                )

            temperature = weather.get("temperature_2m")
            feels_like = weather.get("apparent_temperature")
            humidity = weather.get("relative_humidity_2m")
            cloud_cover = weather.get("cloud_cover")
            wind_speed = weather.get("wind_speed_10m")
            precipitation = weather.get("precipitation")
            weather_code = weather.get("weather_code")

            description = get_weather_description(
                weather_code
            )

            city_name = get_city_name(
                loc["lat"],
                loc["lon"]
            )

            # Selected City Information

            st.markdown(
                f"""<div style="
background:linear-gradient(145deg, #183049, #071221);
border:1px solid rgba(126,194,226,.23);
border-radius:17px;
padding:17px;
margin-bottom:12px;
">
<div style="color:#76dce9;font-size:11px;letter-spacing:1.5px;">
📍 SELECTED LOCATION
</div>
<div style="color:#effaff;font-size:16px;font-weight:700;margin-top:5px;">
{city_name}
</div>
<div style="color:#9eb2c8;font-size:12px;margin-top:5px;">
{description}
</div>
</div>""",
                unsafe_allow_html=True
            )

            # Weather Metrics

            w1, w2, w3, w4 = st.columns(4)

            w1.metric(
                "🌡️ Temperature",
                f"{temperature} °C"
            )

            w2.metric(
                "💧 Humidity",
                f"{humidity}%"
            )

            w3.metric(
                "☁️ Weather Cloud",
                f"{cloud_cover}%"
            )

            w4.metric(
                "🌬️ Wind Speed",
                f"{wind_speed} km/h"
            )

            w5, w6 = st.columns(2)

            w5.metric(
                "Feels Like",
                f"{feels_like} °C"
            )

            w6.metric(
                "Precipitation",
                f"{precipitation} mm"
            )

            # Sentinel-2 Cloud Information

            st.markdown("""
            <div class="dash-panel">
                <div class="dash-heading">
                    🛰️ Sentinel-2 Satellite Cloud Coverage
                </div>
                <div class="dash-sub">
                    Cloud information from the latest satellite image
                </div>
            </div>
            """, unsafe_allow_html=True)

            if scene:

                st.metric(
                    "Latest Satellite Image Cloud Cover",
                    f"{scene['cloud']:.2f}%"
                )

                st.caption(
                    f"Satellite Image Date: {scene['date']}"
                )

            else:

                st.info(
                    "Satellite cloud-cover data will appear "
                    "after a Sentinel-2 image is loaded."
                )

            st.caption(
                "Weather data: Open-Meteo. "
                "Weather cloud cover and Sentinel-2 image cloud "
                "cover are different measurements. "
                "Weather data refreshes every 10 minutes."
            )

        except Exception as error:

            st.warning(
                "Live weather data is temporarily unavailable. "
                "Please try again later."
            )

    else:

        st.info(
            "Please select a location from Global Map "
            "to view its live weather and cloud conditions."
        )

    
    # 7 DAY WEATHER FORECAST

    st.markdown("""
    <div class="dash-panel">
        <div class="dash-heading">
            📅 7-Day Weather Forecast
        </div>
        <div class="dash-sub">
            Upcoming atmospheric conditions for selected location
        </div>
    </div>
    """, unsafe_allow_html=True)

    if loc:

        try:

            forecast = get_7_day_forecast(
                loc["lat"],
                loc["lon"]
            )

            days = forecast["time"]
            max_temps = forecast["temperature_2m_max"]
            min_temps = forecast["temperature_2m_min"]
            rain = forecast["precipitation_probability_max"]
            clouds = forecast["cloud_cover_mean"]
            codes = forecast["weather_code"]

            weather_icons = {
                0: "☀️",
                1: "🌤️",
                2: "⛅",
                3: "☁️",
                45: "🌫️",
                48: "🌫️",
                51: "🌦️",
                53: "🌦️",
                55: "🌧️",
                61: "🌧️",
                63: "🌧️",
                65: "🌧️",
                71: "🌨️",
                73: "🌨️",
                75: "❄️",
                80: "🌦️",
                81: "🌧️",
                82: "⛈️",
                95: "⛈️",
                96: "⛈️",
                99: "⛈️"
            }

            forecast_cols = st.columns(7)

            for i in range(7):

                with forecast_cols[i]:

                    day_name = (
                        "Today" if i == 0
                        else datetime.strptime(
                            days[i], "%Y-%m-%d"
                        ).strftime("%a")
                    )

                    icon = weather_icons.get(
                        codes[i], "🌤️"
                    )

                   
                    html_card = f"""<div style="
background:linear-gradient(160deg,#19334d,#091827);
border:1px solid rgba(126,194,226,.22);
border-radius:14px;
padding:12px 5px;
text-align:center;
min-height:185px;
">
<div style="color:#76dce9;font-size:12px;font-weight:700;">
{day_name}
</div>
<div style="font-size:27px;margin:12px 0;">
{icon}
</div>
<div style="color:#ffffff;font-size:15px;font-weight:700;">
{max_temps[i]:.1f}°
</div>
<div style="color:#9eb2c8;font-size:12px;margin-top:4px;">
{min_temps[i]:.1f}° min
</div>
<div style="color:#76dce9;font-size:11px;margin-top:12px;">
☔ {rain[i]}%
</div>
<div style="color:#b4c6d8;font-size:11px;margin-top:5px;">
☁️ {clouds[i]}%
</div>
</div>"""

                    st.markdown(
                        html_card,
                        unsafe_allow_html=True
                    )

            st.caption(
                "Forecast data: Open-Meteo | "
                "Rain probability and average cloud coverage are daily estimates."
            )

        except Exception:

            st.warning(
                "7-day forecast is temporarily unavailable."
            )

    else:

        st.info(
            "Select a location from Global Map to view the forecast."
        )

    
    # ENVIRONMENTAL INTELLIGENCE

    st.markdown("""
    <div class="dash-panel">
        <div class="dash-heading">
            🌍 Environmental Intelligence & Smart Alerts
        </div>
        <div class="dash-sub">
            Satellite-based environmental indicators
        </div>
    </div>
    """, unsafe_allow_html=True)

    if scene:

        vegetation = scene.get("vegetation_percentage")
        water = scene.get("water_percentage")
        cloud = scene.get("cloud", 0)

        e1, e2, e3 = st.columns(3)

        with e1:
            st.metric(
                "🌿 Vegetation Coverage",
                f"{vegetation:.2f}%"
                if vegetation is not None else "N/A"
            )

        with e2:
            st.metric(
                "💧 Possible Water Coverage",
                f"{water:.2f}%"
                if water is not None else "N/A"
            )

        with e3:
            st.metric(
                "☁️ Image Cloud Cover",
                f"{cloud:.2f}%"
            )

        st.markdown("### 🚨 Environmental Status")

        if cloud > 40:
            st.warning(
                "High cloud cover: satellite analysis may be less reliable."
            )
        else:
            st.success(
                "Satellite image cloud cover is within the selected limit."
            )

        if vegetation is not None:
            if vegetation < 15:
                st.warning(
                    "Low vegetation coverage detected in the selected area."
                )
            else:
                st.success(
                    "Vegetation coverage indicator is available."
                )

        if water is not None:
            st.info(
                f"Possible water-like surface coverage: {water:.2f}%"
            )

        st.caption(
            "These are image-based indicators, not confirmed environmental "
            "alerts. Actual vegetation loss or land change requires "
            "comparison with historical satellite imagery."
        )

                # ENVIRONMENTAL INSIGHTS

        st.markdown("""
        <div class="dash-panel" style="margin-top:20px;">
            <div class="dash-heading">
                🌱 Environmental Insights & Observations
            </div>
            <div class="dash-sub">
                Automated observations from satellite-derived indicators
            </div>
        </div>
        """, unsafe_allow_html=True)

        insight_col1, insight_col2 = st.columns(2)

        with insight_col1:

            st.markdown("#### 🌿 Vegetation Insights")

            if vegetation is not None:

                if vegetation < 15:
                    st.warning(
                        "Vegetation indicator is relatively low "
                        "in the analysed satellite image."
                    )

                elif vegetation < 40:
                    st.info(
                        "The analysed area shows a moderate "
                        "vegetation coverage indicator."
                    )

                else:
                    st.success(
                        "The analysed image shows a relatively "
                        "high vegetation coverage indicator."
                    )

            else:
                st.info("Vegetation data is unavailable.")

        with insight_col2:

            st.markdown("#### 💧 Water Insights")

            if water is not None:

                if water < 1:
                    st.info(
                        "Very limited water-like surface coverage "
                        "was identified in this image."
                    )

                elif water < 10:
                    st.info(
                        "Some water-like surface coverage is "
                        "visible in the analysed image."
                    )

                else:
                    st.success(
                        "The image contains a noticeable "
                        "water-like surface coverage indicator."
                    )

            else:
                st.info("Water data is unavailable.")

        st.markdown("#### 🛰️ Satellite Image Quality")

        if cloud <= 10:
            st.success(
                "Low cloud cover: relatively clear satellite imagery."
            )

        elif cloud <= 40:
            st.info(
                "Moderate cloud cover: some areas may be obscured."
            )

        else:
            st.warning(
                "High cloud cover: image interpretation may be limited."
            )

        st.caption(
            "Observations are generated using simple threshold-based "
            "rules. They are not verified environmental conclusions."
        )

         # ENVIRONMENTAL RISK SCORE

        st.markdown("### 🌎 Environmental Indicator Score")

        if vegetation is not None and water is not None:

            vegetation_score = max(0, 100 - vegetation)
            water_score = max(0, 100 - water)

            risk_score = (
                vegetation_score * 0.5
                + water_score * 0.3
                + cloud * 0.2
            )

            risk_score = min(100, max(0, risk_score))

            if cloud > 60:
                status = "Insufficient Image Quality"
                st.warning(
                    "Cloud cover is high. The score may be unreliable."
                )
            elif risk_score < 35:
                status = "Low Indicator Score"
            elif risk_score < 65:
                status = "Moderate Indicator Score"
            else:
                status = "High Indicator Score"

            r1, r2 = st.columns(2)

            with r1:
                st.metric(
                    "Environmental Indicator Score",
                    f"{risk_score:.1f}/100"
                )

            with r2:
                st.metric(
                    "Indicator Status",
                    status
                )

            st.progress(int(risk_score))

            st.caption(
                "This is an experimental score based on vegetation, "
                "possible water coverage and cloud cover. It is not a "
                "scientifically validated environmental risk assessment."
            )

        else:
            st.info(
                "Not enough satellite data to calculate the indicator score."
            )

    else:
        st.info(
            "Load a Sentinel-2 satellite image to view environmental indicators."
        )

        # SATELLITE LAND CHANGE TIMELINE

    st.markdown("""
    <div class="dash-panel">
        <div class="dash-heading">
            🛰️ Satellite-Based Land Change Timeline
        </div>
        <div class="dash-sub">
            Compare vegetation indicators across two satellite dates
        </div>
    </div>
    """, unsafe_allow_html=True)

    selected = st.session_state.get("selected_location")

    if selected:

        if st.button("🔍 Analyse Land Changes", key="land_change_timeline"):

            try:

                with st.spinner("Comparing satellite images..."):

                    old_scene, new_scene = get_two_date_scenes(
                        selected["lat"],
                        selected["lon"]
                    )

                    old_ndvi = old_scene["ndvi"]
                    new_ndvi = new_scene["ndvi"]

                    valid = (
                        np.isfinite(old_ndvi)
                        & np.isfinite(new_ndvi)
                    )

                    if np.any(valid):

                        old_mean = float(np.nanmean(old_ndvi[valid]))
                        new_mean = float(np.nanmean(new_ndvi[valid]))

                        difference = new_mean - old_mean

                        st.session_state["land_change_result"] = {
                            "old_scene": old_scene,
                            "new_scene": new_scene,
                            "old_mean": old_mean,
                            "new_mean": new_mean,
                            "difference": difference
                        }

                    else:
                        st.warning("Valid NDVI data was not found.")

            except Exception as e:
                st.error(f"Land change analysis failed: {e}")

        result = st.session_state.get("land_change_result")

        if result:

            st.markdown("### 📊 Satellite Comparison")

            c1, c2 = st.columns(2)

            with c1:
                st.image(
                    result["old_scene"]["rgb"],
                    caption=f"Earlier Image: {result['old_scene']['date']}",
                    use_container_width=True
                )

            with c2:
                st.image(
                    result["new_scene"]["rgb"],
                    caption=f"Recent Image: {result['new_scene']['date']}",
                    use_container_width=True
                )

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Earlier NDVI",
                f"{result['old_mean']:.3f}"
            )

            m2.metric(
                "Recent NDVI",
                f"{result['new_mean']:.3f}"
            )

            m3.metric(
                "NDVI Difference",
                f"{result['difference']:+.3f}"
            )

            st.markdown("### 📈 Vegetation Indicator Timeline")

            chart_data = pd.DataFrame({
                "Satellite Date": [
                    result["old_scene"]["date"],
                    result["new_scene"]["date"]
                ],
                "Mean NDVI": [
                    result["old_mean"],
                    result["new_mean"]
                ]
            })

            st.line_chart(
                chart_data.set_index("Satellite Date")
            )

            # INTERACTIVE CHANGE DETECTION MAP

            st.markdown("### 🗺️ NDVI Change Detection Map")

            old_ndvi = result["old_scene"]["ndvi"]
            new_ndvi = result["new_scene"]["ndvi"]

            change = new_ndvi - old_ndvi

            valid = (
                np.isfinite(old_ndvi)
                & np.isfinite(new_ndvi)
            )

            change_map = np.zeros(
                (*change.shape, 3),
                dtype=np.uint8
            )

            # Green = NDVI increase
            increase = valid & (change > 0.05)
            change_map[increase] = [0, 220, 100]

            # Red = NDVI decrease
            decrease = valid & (change < -0.05)
            change_map[decrease] = [255, 65, 65]

            # Yellow = Little or no change
            stable = valid & (change >= -0.05) & (change <= 0.05)
            change_map[stable] = [255, 210, 0]

            st.image(
                change_map,
                caption="Pixel-wise NDVI Change Map",
                use_container_width=True
            )

            legend1, legend2, legend3 = st.columns(3)

            legend1.markdown("🟢 **NDVI Increase**")
            legend2.markdown("🔴 **NDVI Decrease**")
            legend3.markdown("🟡 **Little / No Change**")

            st.caption(
                "Threshold: ±0.05 NDVI. Cloud and seasonal differences "
                "may influence the results. These are spectral indicators, "
                "not confirmed land degradation."
            )


            # LOCATION INTELLIGENCE REPORT

            st.markdown("""
            <div class="dash-panel">
                <div class="dash-heading">
                    📍 Location Intelligence Report
                </div>
                <div class="dash-sub">
                    Environmental and satellite observation summary
                </div>
            </div>
            """, unsafe_allow_html=True)

            location_name = get_city_name(
                selected["lat"],
                selected["lon"]
            )

            latest_scene = result["new_scene"]

            report_text = f"""
TERRAVISION - LOCATION INTELLIGENCE REPORT

LOCATION
Name: {location_name}
Latitude: {selected['lat']:.5f}
Longitude: {selected['lon']:.5f}

SATELLITE OBSERVATIONS
Earlier Observation: {result['old_scene']['date']}
Latest Observation: {latest_scene['date']}
Earlier Mean NDVI: {result['old_mean']:.3f}
Latest Mean NDVI: {result['new_mean']:.3f}
NDVI Difference: {result['difference']:+.3f}

ENVIRONMENTAL INDICATORS
Vegetation Coverage: {latest_scene['vegetation_percentage']:.2f}%
Water Coverage: {latest_scene['water_percentage']:.2f}%
Cloud Cover: {latest_scene['cloud']:.2f}%

NOTE
These values are satellite-derived indicators.
They are not confirmed environmental risk assessments.
Cloud cover and seasonal conditions can affect comparisons.

Generated by TerraVision
            """

            st.text_area(
                "Report Preview",
                report_text,
                height=320
            )

            st.download_button(
                label="📥 Download Location Report",
                data=report_text,
                file_name="TerraVision_Location_Report.txt",
                mime="text/plain",
                use_container_width=True
            )

            if result["difference"] > 0.02:
                st.success(
                    "NDVI increased between the two satellite observations."
                )
            elif result["difference"] < -0.02:
                st.warning(
                    "NDVI decreased between the two satellite observations."
                )
            else:
                st.info(
                    "NDVI remained relatively similar between the two observations."
                )

            st.caption(
                "NDVI difference is a spectral vegetation indicator, "
                "not proof of vegetation gain or loss. Cloud, season and "
                "image conditions can affect the comparison."
            )
    
            # PROFESSIONAL PDF REPORT GENERATOR

            import io
            from PIL import Image as PILImage
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import inch
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer,
                Table, TableStyle, Image, PageBreak
            )

            pdf_buffer = io.BytesIO()

            pdf = SimpleDocTemplate(
                pdf_buffer,
                pagesize=A4,
                rightMargin=35,
                leftMargin=35,
                topMargin=35,
                bottomMargin=35
            )

            styles = getSampleStyleSheet()

            title_style = ParagraphStyle(
                "TerraTitle",
                parent=styles["Title"],
                textColor=colors.HexColor("#087E8B"),
                fontSize=23,
                spaceAfter=8
            )

            subtitle_style = ParagraphStyle(
                "TerraSubtitle",
                parent=styles["Normal"],
                textColor=colors.HexColor("#526579"),
                fontSize=10,
                spaceAfter=18
            )

            story = []

            story.append(Spacer(1, 100))

            story.append(Paragraph(
                "🌍 TERRAVISION",
                ParagraphStyle(
                    "CoverTitle",
                    parent=styles["Title"],
                    fontSize=34,
                    textColor=colors.HexColor("#087E8B"),
                    alignment=1,
                    spaceAfter=20
                )
            ))

            story.append(Paragraph(
                "EARTH OBSERVATION & ENVIRONMENTAL INTELLIGENCE",
                ParagraphStyle(
                    "CoverSubtitle",
                    parent=styles["Normal"],
                    fontSize=12,
                    textColor=colors.HexColor("#526777"),
                    alignment=1,
                    spaceAfter=35
                )
            ))

            story.append(Paragraph(
                "SATELLITE ANALYSIS REPORT",
                ParagraphStyle(
                    "CoverLabel",
                    parent=styles["Heading2"],
                    textColor=colors.HexColor("#087E8B"),
                    alignment=1,
                    spaceAfter=25
                )
            ))

            story.append(Paragraph(
                f"Study Location: {location_name}",
                ParagraphStyle(
                    "CoverLocation",
                    parent=styles["Normal"],
                    fontSize=15,
                    alignment=1,
                    spaceAfter=12
                )
            ))

            story.append(Paragraph(
                f"Latitude: {selected['lat']:.5f} | Longitude: {selected['lon']:.5f}",
                ParagraphStyle(
                    "CoverCoordinates",
                    parent=styles["Normal"],
                    fontSize=10,
                    alignment=1,
                    textColor=colors.grey
                )
            ))

            story.append(Spacer(1, 100))

            story.append(Paragraph(
                "Generated by TerraVision Earth Observation Platform",
                ParagraphStyle(
                    "CoverFooter",
                    parent=styles["Normal"],
                    fontSize=9,
                    alignment=1,
                    textColor=colors.grey
                )
            ))

            story.append(PageBreak())
                        # EXECUTIVE SUMMARY PAGE

            story.append(Paragraph(
                "EXECUTIVE SUMMARY",
                ParagraphStyle(
                    "ExecutiveTitle",
                    parent=styles["Heading1"],
                    fontSize=22,
                    textColor=colors.HexColor("#087E8B"),
                    spaceAfter=20
                )
            ))

            story.append(Paragraph(
                f"This report presents satellite-based environmental "
                f"observations for <b>{location_name}</b> using "
                f"Sentinel-2 imagery.",
                styles["Normal"]
            ))

            story.append(Spacer(1, 20))

            summary_data = [
                ["ANALYSIS INDICATOR", "OBSERVED VALUE"],
                ["Earlier Observation", result["old_scene"]["date"]],
                ["Latest Observation", result["new_scene"]["date"]],
                ["Earlier NDVI", f"{result['old_mean']:.3f}"],
                ["Latest NDVI", f"{result['new_mean']:.3f}"],
                ["NDVI Difference", f"{result['difference']:+.3f}"],
                ["Vegetation Coverage",
                 f"{latest_scene['vegetation_percentage']:.2f}%"
                 if latest_scene.get("vegetation_percentage") is not None
                 else "Unavailable"],
                ["Water Coverage",
                 f"{latest_scene['water_percentage']:.2f}%"
                 if latest_scene.get("water_percentage") is not None
                 else "Unavailable"]
            ]

            summary_table = Table(
                summary_data,
                colWidths=[220, 250]
            )

            summary_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#087E8B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
            ]))

            story.append(summary_table)
            story.append(Spacer(1, 25))

            if result["difference"] > 0:
                summary_text = (
                    "The latest observation shows a higher mean NDVI "
                    "than the earlier observation."
                )
            elif result["difference"] < 0:
                summary_text = (
                    "The latest observation shows a lower mean NDVI "
                    "than the earlier observation."
                )
            else:
                summary_text = (
                    "The mean NDVI remained approximately unchanged "
                    "between the two observations."
                )

            story.append(Paragraph(
                "<b>Observation Summary</b>",
                styles["Heading2"]
            ))

            story.append(Paragraph(
                summary_text,
                styles["Normal"]
            ))

            story.append(Spacer(1, 20))

            story.append(Paragraph(
                "Note: NDVI differences indicate changes in satellite-derived "
                "vegetation index values. They do not independently establish "
                "the cause or environmental impact of those changes.",
                styles["Normal"]
            ))

            story.append(PageBreak())

            story.append(Paragraph(
                "TERRAVISION",
                title_style
            ))

            story.append(Paragraph(
                "Environmental Intelligence & Satellite Analysis Report",
                subtitle_style
            ))

            story.append(Paragraph(
                "1. LOCATION DETAILS",
                styles["Heading2"]
            ))

            location_data = [
                ["Location", str(location_name)],
                ["Latitude", f"{selected['lat']:.5f}"],
                ["Longitude", f"{selected['lon']:.5f}"]
            ]

            location_table = Table(
                location_data,
                colWidths=[150, 350]
            )

            location_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (0, -1),
                 colors.HexColor("#DCEFF2")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
            ]))

            story.append(location_table)
            story.append(Spacer(1, 18))

            story.append(Paragraph(
                "2. SATELLITE OBSERVATIONS",
                styles["Heading2"]
            ))

            observation_data = [
                ["Indicator", "Earlier", "Latest"],
                [
                    "Observation Date",
                    result["old_scene"]["date"],
                    latest_scene["date"]
                ],
                [
                    "Mean NDVI",
                    f"{result['old_mean']:.3f}",
                    f"{result['new_mean']:.3f}"
                ],
                [
                    "NDVI Difference",
                    "-",
                    f"{result['difference']:+.3f}"
                ]
            ]

            observation_table = Table(
                observation_data,
                colWidths=[170, 165, 165]
            )

            observation_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#087E8B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 8),
                ("ALIGN", (1, 0), (-1, -1), "CENTER")
            ]))

            story.append(observation_table)
            story.append(Spacer(1, 18))

            story.append(Paragraph(
                "3. SATELLITE IMAGE COMPARISON",
                styles["Heading2"]
            ))

            def make_pdf_image(array):

                arr = np.asarray(array)

                if arr.dtype != np.uint8:
                    if np.nanmax(arr) <= 1:
                        arr = arr * 255

                    arr = np.nan_to_num(
                        arr, nan=0, posinf=255, neginf=0
                    )

                    arr = np.clip(arr, 0, 255).astype(np.uint8)

                image_buffer = io.BytesIO()

                PILImage.fromarray(arr).save(
                    image_buffer,
                    format="PNG"
                )

                image_buffer.seek(0)

                return Image(
                    image_buffer,
                    width=240,
                    height=155
                )

            image_table = Table(
                [[
                    make_pdf_image(result["old_scene"]["rgb"]),
                    make_pdf_image(result["new_scene"]["rgb"])
                ]],
                colWidths=[255, 255]
            )

            image_table.setStyle(TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5)
            ]))

            story.append(image_table)
            story.append(Spacer(1, 18))

            story.append(Paragraph(
                "4. ENVIRONMENTAL INDICATORS",
                styles["Heading2"]
            ))

            indicator_data = [
                ["Indicator", "Latest Value"],
                [
                    "Vegetation Coverage",
                    f"{latest_scene['vegetation_percentage']:.2f}%"
                    if latest_scene["vegetation_percentage"] is not None
                    else "N/A"
                ],
                [
                    "Possible Water Coverage",
                    f"{latest_scene['water_percentage']:.2f}%"
                    if latest_scene["water_percentage"] is not None
                    else "N/A"
                ],
                [
                    "Image Cloud Cover",
                    f"{latest_scene['cloud']:.2f}%"
                ]
            ]

            indicator_table = Table(
                indicator_data,
                colWidths=[250, 250]
            )

            indicator_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 colors.HexColor("#087E8B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 8)
            ]))

            story.append(indicator_table)
            story.append(Spacer(1, 18))

            story.append(Paragraph(
                "5. ANALYSIS SUMMARY",
                styles["Heading2"]
            ))

            story.append(Paragraph(
                f"Mean NDVI changed by {result['difference']:+.3f} "
                "between the two satellite observations.",
                styles["Normal"]
            ))

            story.append(Spacer(1, 10))

            story.append(Paragraph(
                "Disclaimer: These values are satellite-derived indicators, "
                "not confirmed environmental risk assessments. Cloud cover, "
                "seasonal conditions and image quality may affect comparisons.",
                styles["Italic"]
            ))

            story.append(Spacer(1, 15))

            story.append(Paragraph(
                "Generated by TerraVision | Environmental Monitoring System",
                styles["Normal"]
            ))
            # PROFESSIONAL ENVIRONMENTAL ANALYTICS CHARTS

            from reportlab.graphics.shapes import Drawing
            from reportlab.graphics.charts.barcharts import VerticalBarChart
            from reportlab.graphics.charts.piecharts import Pie

            story.append(PageBreak())

            story.append(Paragraph(
                "3. ENVIRONMENTAL ANALYTICS",
                styles["Heading1"]
            ))

            story.append(Spacer(1, 15))

            # NDVI COMPARISON CHART
            story.append(Paragraph(
                "NDVI Comparison: Earlier vs Latest",
                styles["Heading2"]
            ))

            ndvi_chart = Drawing(450, 230)

            bar_chart = VerticalBarChart()
            bar_chart.x = 65
            bar_chart.y = 40
            bar_chart.height = 150
            bar_chart.width = 330

            bar_chart.data = [[
                result["old_mean"],
                result["new_mean"]
  ]]

            bar_chart.categoryAxis.categoryNames = [
                "Earlier",
                "Latest"
            ]

            bar_chart.valueAxis.valueMin = -1
            bar_chart.valueAxis.valueMax = 1
            bar_chart.valueAxis.valueStep = 0.2

            bar_chart.bars[0].fillColor = colors.HexColor("#087E8B")

            ndvi_chart.add(bar_chart)
            story.append(ndvi_chart)

            story.append(Spacer(1, 20))

            # ENVIRONMENTAL COVERAGE
            story.append(Paragraph(
                "Environmental Coverage",
                styles["Heading2"]
            ))

            vegetation = latest_scene.get(
                "vegetation_percentage"
            )

            water = latest_scene.get("water_percentage")

            if vegetation is not None and water is not None:

                coverage_chart = Drawing(400, 230)

                pie_chart = Pie()
                pie_chart.x = 110
                pie_chart.y = 35
                pie_chart.width = 170
                pie_chart.height = 170

                pie_chart.data = [
                    max(0, vegetation),
                    max(0, water),
                    max(0, 100 - vegetation - water)
                ]

                pie_chart.labels = [
                    "Vegetation",
                    "Water",
                    "Other"
                ]

                pie_chart.slices[0].fillColor = colors.HexColor("#299D65")
                pie_chart.slices[1].fillColor = colors.HexColor("#278BCB")
                pie_chart.slices[2].fillColor = colors.HexColor("#D9DEE5")

                coverage_chart.add(pie_chart)
                story.append(coverage_chart)

            story.append(Spacer(1, 20))

            story.append(Paragraph(
                "NDVI Change Indicator",
                styles["Heading2"]
            ))

            story.append(Paragraph(
                f"NDVI Difference: {result['difference']:+.3f}",
                styles["Normal"]
            ))

            story.append(Spacer(1, 10))

            story.append(Paragraph(
                "Note: These charts summarize satellite-derived indicators. "
                "They should not be interpreted as independently verified "
                "environmental measurements.",
                styles["Normal"]
            ))
            # PROFESSIONAL PAGE HEADER AND FOOTER

            def add_page_design(canvas, doc):

                canvas.saveState()

                page_width, page_height = A4

                # Header
                canvas.setFont("Helvetica-Bold", 9)
                canvas.setFillColor(colors.HexColor("#087E8B"))

                canvas.drawString(
                    40,
                    page_height - 30,
                    "TERRAVISION | EARTH OBSERVATION"
                )

                # Header line
                canvas.setStrokeColor(
                    colors.HexColor("#087E8B")
                )

                canvas.line(
                    40,
                    page_height - 38,
                    page_width - 40,
                    page_height - 38
                )

                # Footer line
                canvas.setStrokeColor(colors.HexColor("#D0DCE2"))

                canvas.line(
                    40,
                    35,
                    page_width - 40,
                    35
                )

                # Footer text
                canvas.setFont("Helvetica", 8)
                canvas.setFillColor(colors.grey)

                report_date = datetime.now().strftime("%d %B %Y")

                canvas.drawString(
                    40,
                    22,
                    f"Generated: {report_date}"
                )

                canvas.drawRightString(
                    page_width - 40,
                    22,
                    f"Page {doc.page}"
                )

                canvas.restoreState()

            pdf.build(
                story,
                onFirstPage=add_page_design,
                onLaterPages=add_page_design
            )
                
            st.download_button(
                label="📄 Download Professional PDF Report",
                data=pdf_buffer.getvalue(),
                file_name="TerraVision_Intelligence_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="download_terravision_pdf"
            )

    else:
        st.info("Select a location from Global Map first.")

    # BOTTOM: Data and categories
    st.markdown("<div style='height:5px'></div>",
                unsafe_allow_html=True)

    bottom_left, bottom_right = st.columns(
        [1, 1.35],
        gap="medium"
    )

    with bottom_left:

        st.markdown("""
        <div class="dash-panel bottom-card">
          <div class="dash-heading">Earth Observation Centre</div>
          <div class="dash-sub">Available data modules</div>

          <div class="data-line">
            <span>True Colour Imagery</span>
            <strong>B02 · B03 · B04</strong>
          </div>
          <div class="data-line">
            <span>Vegetation Index</span>
            <strong>NDVI</strong>
          </div>
          <div class="data-line">
            <span>Near Infrared</span>
            <strong>B08</strong>
          </div>
          <div class="data-line">
            <span>Change Analysis</span>
            <strong>Multi-date</strong>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with bottom_right:

        st.markdown("""
        <div class="dash-panel bottom-card">
          <div class="dash-heading">Satellite Data Categories</div>
          <div class="dash-sub">Earth monitoring capabilities</div>

          <div class="data-line">
            <span>Remote Sensing</span>
            <strong>●</strong>
          </div>
          <div class="data-bar"><span style="width:90%"></span></div>

          <div class="data-line">
            <span>Vegetation Monitoring</span>
            <strong>●</strong>
          </div>
          <div class="data-bar"><span style="width:78%"></span></div>

          <div class="data-line">
            <span>Water Observation</span>
            <strong>●</strong>
          </div>
          <div class="data-bar"><span style="width:65%"></span></div>

          <div class="data-line">
            <span>Land Change Analysis</span>
            <strong>●</strong>
          </div>
          <div class="data-bar"><span style="width:72%"></span></div>
        </div>
        """, unsafe_allow_html=True)

# --------------------------------------------------
# GREEN COVER MONITORING
# --------------------------------------------------
elif page == "Green Cover Monitoring":

    st.markdown("""
    <div class="dash-panel">
        <div class="dash-heading">
            🌳 Deforestation & Green Cover Monitoring
        </div>
        <div class="dash-sub">
            Monitor changes in satellite-derived vegetation coverage
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "🌲 Analyse Green Cover Changes",
        use_container_width=True,
        key="green_cover_monitor_btn"
    ):
        selected = st.session_state.selected_location

        if selected:
            try:
                with st.spinner(
                    "Comparing satellite vegetation observations..."
                ):
                    st.session_state.green_cover_result = (
                        calculate_green_cover_change(
                            selected["lat"],
                            selected["lon"]
                        )
                    )
            except Exception as e:
                st.error(f"Green cover analysis failed: {e}")
        else:
            st.warning("Please select a location first.")

    green_result = st.session_state.get("green_cover_result")

    if green_result:
        earlier_cover = green_result["earlier_cover"]
        latest_cover = green_result["latest_cover"]
        cover_change = green_result["change"]

        st.markdown("### 🌿 Green Cover Comparison")

        col1, col2, col3 = st.columns(3)

        col1.metric("Earlier Coverage", f"{earlier_cover:.2f}%")
        col2.metric("Latest Coverage", f"{latest_cover:.2f}%")
        col3.metric(
            "Coverage Change",
            f"{cover_change:+.2f}%",
            delta=f"{cover_change:+.2f}%"
        )

        st.markdown("### 🛰️ Satellite Observation Images")

        image_col1, image_col2 = st.columns(2)

        with image_col1:
            st.image(
                green_result["earlier_scene"]["rgb"],
                caption=(
                    "Earlier Observation — "
                    + green_result["earlier_scene"]["date"]
                ),
                use_container_width=True
            )

        with image_col2:
            st.image(
                green_result["latest_scene"]["rgb"],
                caption=(
                    "Latest Observation — "
                    + green_result["latest_scene"]["date"]
                ),
                use_container_width=True
            )

        if cover_change < -2:
            st.warning(
                "Vegetation coverage has decreased between "
                "the two observations. Further investigation "
                "is needed before identifying the cause."
            )
        elif cover_change > 2:
            st.success(
                "Vegetation coverage has increased between "
                "the two observations."
            )
        else:
            st.info(
                "No major vegetation coverage change detected "
                "between the two observations."
            )

        
        st.caption(
            "This is a satellite-derived vegetation coverage "
            "comparison, not a confirmed deforestation assessment. "
            "Season, cloud cover and observation conditions can "
            "affect the result."
        )


elif page == "Temperature Monitoring":

    st.markdown("""
    <div class="dash-panel">
        <div class="dash-heading">
            🌡️ Land Surface Temperature Monitoring
        </div>
        <div class="dash-sub">
            Landsat 8/9 satellite-derived surface temperature
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "🔥 Analyse Land Surface Temperature",
        use_container_width=True,
        key="lst_analysis_btn"
    ):
        selected = st.session_state.selected_location

        if selected:
            try:
                with st.spinner(
                    "Fetching Landsat thermal satellite data..."
                ):
                    st.session_state.lst_result = (
                        get_land_surface_temperature(
                            selected["lat"],
                            selected["lon"]
                        )
                    )
            except Exception as e:
                st.error(f"Temperature analysis failed: {e}")
        else:
            st.warning("Please select a location first.")

    lst_result = st.session_state.get("lst_result")

    if lst_result:
        st.markdown("### 🌡️ Surface Temperature Indicators")

        temp_col1, temp_col2, temp_col3 = st.columns(3)

        temp_col1.metric(
            "Average Temperature",
            f'{lst_result["mean_temperature"]:.2f} °C'
        )

        temp_col2.metric(
            "Minimum Temperature",
            f'{lst_result["min_temperature"]:.2f} °C'
        )

        temp_col3.metric(
            "Maximum Temperature",
            f'{lst_result["max_temperature"]:.2f} °C'
        )

        st.markdown("### 🛰️ Thermal Satellite Map")

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 5))

        thermal_image = ax.imshow(
            lst_result["temperature_map"],
            cmap="inferno"
        )

        colorbar = fig.colorbar(
            thermal_image,
            ax=ax,
            fraction=0.035,
            pad=0.04
        )

        colorbar.set_label("Land Surface Temperature (°C)")

        ax.set_title("Landsat 8/9 Surface Temperature")
        ax.axis("off")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown("### 📡 Satellite Observation Details")

        detail_col1, detail_col2 = st.columns(2)

        detail_col1.write(
            f'**Observation Date:** {lst_result["date"]}'
        )

        detail_col2.write(
            f'**Scene Cloud Cover:** {lst_result["cloud"]:.2f}%'
        )

        st.caption(
            "Land Surface Temperature (LST) is the temperature "
            "of the Earth's surface, not the air temperature. "
            "Clouds, mixed pixels and observation conditions "
            "can affect the measurements."
        )


elif page == "Water & Flood Monitoring":

    st.markdown("""
    <div class="dash-panel">
        <div class="dash-heading">
            🌊 Water Body & Flood Monitoring
        </div>
        <div class="dash-sub">
            Satellite-based water extent detection and comparison
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "💧 Analyse Water Body Changes",
        use_container_width=True,
        key="water_monitor_btn"
    ):
        selected = st.session_state.selected_location

        if selected:
            try:
                with st.spinner(
                    "Analysing satellite water observations..."
                ):
                    st.session_state.water_monitor_result = (
                        calculate_water_body_change(
                            selected["lat"],
                            selected["lon"]
                        )
                    )
            except Exception as e:
                st.error(f"Water analysis failed: {e}")
        else:
            st.warning("Please select a location first.")

    water_result = st.session_state.get("water_monitor_result")

    if water_result:
        st.markdown("### 💧 Water Coverage Comparison")

        water_col1, water_col2, water_col3 = st.columns(3)

        water_col1.metric(
            "Earlier Water Coverage",
            f'{water_result["earlier_water"]:.2f}%'
        )

        water_col2.metric(
            "Latest Water Coverage",
            f'{water_result["latest_water"]:.2f}%'
        )

        water_col3.metric(
            "Coverage Change",
            f'{water_result["change"]:+.2f}%'
        )

        st.markdown("### 🛰️ Water Extent Change Map")

        st.image(
            water_result["change_map"],
            caption=(
                "Blue: Persistent Water | "
                "Yellow: Newly Detected Water | "
                "Orange: Reduced Water"
            ),
            use_container_width=True
        )

        st.markdown("### 📡 Observation Details")

        date_col1, date_col2 = st.columns(2)

        date_col1.write(
            "**Earlier Observation:** "
            + water_result["earlier_scene"]["date"]
        )

        date_col2.write(
            "**Latest Observation:** "
            + water_result["latest_scene"]["date"]
        )

        if water_result["change"] > 2:
            st.warning(
                "Water coverage increased between observations. "
                "This may reflect seasonal or environmental changes."
            )
        elif water_result["change"] < -2:
            st.info(
                "Water coverage decreased between observations."
            )
        else:
            st.success(
                "No major water coverage change detected."
            )

        st.caption(
            "NDWI-based water detection is an indicator, not "
            "a confirmed flood assessment. Rainfall, seasonal "
            "variation, clouds and image conditions may affect results."
        )


elif page == "Urban Expansion":

    # --------------------------------------------------
    # URBAN EXPANSION MONITORING
    # --------------------------------------------------

    st.markdown("""
    <div class="dash-panel">
        <div class="dash-heading">
            🏙️ Urban Expansion Monitoring
        </div>
        <div class="dash-sub">
            Satellite-based built-up surface change analysis
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "🏙️ Analyse Urban Expansion",
        use_container_width=True,
        key="urban_expansion_btn"
    ):
        selected = st.session_state.selected_location

        if selected:
            try:
                with st.spinner(
                    "Analysing Sentinel-2 urban surface observations..."
                ):
                    st.session_state.urban_expansion_result = (
                        calculate_urban_expansion(
                            selected["lat"],
                            selected["lon"]
                        )
                    )
            except Exception as e:
                st.error(f"Urban analysis failed: {e}")
        else:
            st.warning("Please select a location first.")

    urban_result = st.session_state.get(
        "urban_expansion_result"
    )

    if urban_result:
        st.markdown("### 🏙️ Built-up Surface Indicators")

        urban_col1, urban_col2, urban_col3 = st.columns(3)

        urban_col1.metric(
            "Earlier Built-up Proxy",
            f'{urban_result["earlier_percentage"]:.2f}%'
        )

        urban_col2.metric(
            "Latest Built-up Proxy",
            f'{urban_result["latest_percentage"]:.2f}%'
        )

        urban_col3.metric(
            "Coverage Change",
            f'{urban_result["change"]:+.2f}%'
        )

        st.markdown("### 🛰️ Urban Change Detection Map")

        st.image(
            urban_result["change_map"],
            caption=(
                "Blue: Detected in both observations | "
                "Yellow: Newly detected | "
                "Orange: No longer detected"
            ),
            use_container_width=True
        )

        st.markdown("### 📊 NDBI Comparison")

        ndbi_col1, ndbi_col2 = st.columns(2)

        with ndbi_col1:
            st.image(
                urban_result["earlier_ndbi"],
                caption="Earlier NDBI",
                clamp=True,
                use_container_width=True
            )

        with ndbi_col2:
            st.image(
                urban_result["latest_ndbi"],
                caption="Latest NDBI",
                clamp=True,
                use_container_width=True
            )

        st.markdown("### 📡 Observation Details")

        date_col1, date_col2 = st.columns(2)

        date_col1.write(
            "**Earlier Observation:** "
            + urban_result["earlier_date"]
        )

        date_col2.write(
            "**Latest Observation:** "
            + urban_result["latest_date"]
        )

        if urban_result["change"] > 2:
            st.warning(
                "Built-up proxy coverage increased between "
                "the two observations. Further verification is needed."
            )
        elif urban_result["change"] < -2:
            st.info(
                "Built-up proxy coverage decreased between "
                "the two observations."
            )
        else:
            st.success(
                "No major built-up proxy coverage change detected."
            )

        st.caption(
            "NDBI is an experimental built-up surface indicator. "
            "Bare soil, dry land and other surfaces may also produce "
            "positive NDBI values. Results do not confirm actual "
            "urban construction or demolition."
        )


elif page == "Air Quality Monitoring":

    # --------------------------------------------------
    # AIR QUALITY & POLLUTION MONITORING
    # --------------------------------------------------

    loc = st.session_state.get("selected_location")

    st.markdown("""
    <div class="dash-panel">
        <div class="dash-heading">
            🌫️ Air Quality & Atmospheric Pollution
        </div>
        <div class="dash-sub">
            Current atmospheric pollution indicators
        </div>
    </div>
    """, unsafe_allow_html=True)

    if loc:

        with st.spinner("Fetching air quality data..."):
            air = get_air_quality(loc["lat"], loc["lon"])

        if air and "error" not in air:

            st.markdown("### 🌍 Current Air Quality")

            aqi = air.get("us_aqi")

            if aqi is None:
                aqi_status = "Data Unavailable"
                aqi_color = "#78909C"

            elif aqi <= 50:
                aqi_status = "Good"
                aqi_color = "#00C853"

            elif aqi <= 100:
                aqi_status = "Moderate"
                aqi_color = "#FFD600"

            elif aqi <= 150:
                aqi_status = "Unhealthy for Sensitive Groups"
                aqi_color = "#FF9100"

            elif aqi <= 200:
                aqi_status = "Unhealthy"
                aqi_color = "#FF1744"

            elif aqi <= 300:
                aqi_status = "Very Unhealthy"
                aqi_color = "#AA00FF"

            else:
                aqi_status = "Hazardous"
                aqi_color = "#880E4F"

            st.markdown(f"""
            <div style="
                background:linear-gradient(120deg,#142b42,#0b1728);
                border:1px solid {aqi_color};
                border-left:6px solid {aqi_color};
                border-radius:12px;
                padding:16px;
                margin:12px 0 18px 0;
            ">
                <div style="color:#a9c0d5;font-size:12px;">
                    CURRENT AIR QUALITY STATUS
                </div>
                <div style="color:{aqi_color};
                            font-size:25px;font-weight:800;
                            margin-top:5px;">
                    {aqi_status}
                </div>
                <div style="color:#d6e4f0;font-size:12px;">
                    US AQI: {round(aqi) if aqi is not None else "N/A"}
                </div>
            </div>
            """, unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)

            aqi = air.get("us_aqi")
            european_aqi = air.get("european_aqi")
            pm25 = air.get("pm2_5")

            col1.metric(
                "US AQI",
                round(aqi) if aqi is not None else "N/A"
            )

            col2.metric(
                "European AQI",
                round(european_aqi)
                if european_aqi is not None else "N/A"
            )

            col3.metric(
                "PM2.5",
                f"{pm25:.2f} µg/m³"
                if pm25 is not None else "N/A"
            )

            st.markdown("### 🧪 Atmospheric Pollutants")

            pollutants = [
                ("PM10", "pm10", "µg/m³"),
                ("Nitrogen Dioxide", "nitrogen_dioxide", "µg/m³"),
                ("Sulphur Dioxide", "sulphur_dioxide", "µg/m³"),
                ("Carbon Monoxide", "carbon_monoxide", "µg/m³"),
                ("Ozone", "ozone", "µg/m³"),
                ("Aerosol Optical Depth", "aerosol_optical_depth", "")
            ]

            cols = st.columns(3)

            for i, (name, key, unit) in enumerate(pollutants):

                value = air.get(key)

                with cols[i % 3]:
                    st.metric(
                        name,
                        f"{value:.2f} {unit}"
                        if value is not None else "N/A"
                    )

            st.caption(
                "Source: Open-Meteo Air Quality API. "
                "Values are model-based estimates, not direct "
                "satellite measurements."
            )

            st.markdown("### 📈 7-Day Air Quality Trends")

            with st.spinner("Loading historical air quality trends..."):

                history = get_air_quality_history(
                    loc["lat"],
                    loc["lon"]
                )

            if history is not None and not history.empty:

                daily_history = (
                    history.set_index("Time")
                    .resample("D")
                    .mean(numeric_only=True)
                    .reset_index()
                )

                st.markdown("#### 🌫️ Daily Average AQI")

                st.line_chart(
                    daily_history.set_index("Time")[["US AQI"]]
                )

                st.markdown("#### 🧪 Daily Average PM2.5")

                st.line_chart(
                    daily_history.set_index("Time")[["PM2.5"]]
                )

                st.caption(
                    "Historical hourly readings grouped into daily averages. "
                    "Missing observations are not estimated."
                )

            else:
                st.info(
                    "Historical air quality data is currently unavailable."
                )

        elif air and "error" in air:
            st.warning("Air quality data could not be fetched.")

        else:
            st.info("Air quality data is currently unavailable.")

    else:
        st.info("Please select a location to view air quality.")

elif page == "Historical Environmental Comparison":

    st.title("📊 Historical Environmental Comparison")

    st.caption(
        "Multi-date satellite observation analysis"
    )

    selected = st.session_state.selected_location

    if not selected:

        st.warning(
            "Please select a location from Global Map first."
        )

    else:

        st.info(
            f"Selected Location: {selected.get('name', 'Selected Location')}"
        )

        if st.button(
            "🔍 Generate Historical Analysis",
            use_container_width=True,
            key="historical_page_analysis_btn"
        ):

            try:

                with st.spinner(
                    "Collecting historical satellite observations..."
                ):

                    historical_scenes = get_historical_scenes(
                        selected["lat"],
                        selected["lon"],
                        max_dates=5
                    )

                    st.session_state.historical_scenes = (
                        historical_scenes
                    )

            except Exception as e:

                st.error(
                    f"Historical analysis failed: {e}"
                )

        historical_scenes = st.session_state.get(
            "historical_scenes"
        )

        if historical_scenes:

            import pandas as pd

            historical_data = []

            for historical_scene in historical_scenes:

                historical_data.append({
                    "Observation Date": historical_scene["date"],
                    "NDVI": float(np.nanmean(
                        historical_scene["ndvi"]
                    )),
                    "Vegetation (%)": historical_scene.get(
                        "vegetation_percentage"
                    ),
                    "Water (%)": historical_scene.get(
                        "water_percentage"
                    )
                })

            historical_df = pd.DataFrame(historical_data)

            st.markdown("### 🛰️ Observation History")

            st.dataframe(
                historical_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### 🌿 Historical NDVI Trend")

            chart_df = historical_df.set_index(
                "Observation Date"
            )[["NDVI"]]

            st.line_chart(chart_df)

            st.markdown("### 💧 Vegetation & Water Coverage")

            coverage_df = historical_df.set_index(
                "Observation Date"
            )[["Vegetation (%)", "Water (%)"]]

            st.line_chart(coverage_df)

            st.caption(
                "Historical indicators are calculated from available "
                "satellite scenes. Different image conditions, seasons "
                "and cloud cover can affect comparisons."
            )

elif page == "Seasonal Environmental Analysis":

    st.title("🌦️ Seasonal Environmental Analysis")

    st.caption(
        "Compare satellite observations across Indian seasons"
    )

    selected = st.session_state.selected_location

    if not selected:

        st.warning(
            "Please select a location from Global Map first."
        )

    else:

        st.info(
            f"Selected Location: {selected.get('name', 'Selected Location')}"
        )

        if st.button(
            "🌍 Generate Seasonal Analysis",
            use_container_width=True,
            key="seasonal_page_analysis_btn"
        ):

            try:

                with st.spinner(
                    "Comparing seasonal satellite observations..."
                ):

                    st.session_state.seasonal_scenes = (
                        get_seasonal_scenes(
                            selected["lat"],
                            selected["lon"]
                        )
                    )

            except Exception as e:

                st.error(
                    f"Seasonal analysis failed: {e}"
                )

        seasonal_scenes = st.session_state.get(
            "seasonal_scenes"
        )

        if seasonal_scenes:

            import pandas as pd

            seasonal_df = pd.DataFrame([
                {
                    "Season": scene["season"],
                    "Observation Date": scene["date"],
                    "NDVI": scene["ndvi"],
                    "Vegetation (%)": scene["vegetation"],
                    "Water (%)": scene["water"],
                    "Cloud Cover (%)": scene["cloud"]
                }
                for scene in seasonal_scenes
            ])

            st.markdown("### 📊 Seasonal Observation Summary")

            st.dataframe(
                seasonal_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### 🌿 Seasonal NDVI Comparison")

            ndvi_chart = seasonal_df.set_index(
                "Season"
            )[["NDVI"]]

            st.bar_chart(ndvi_chart)

            st.markdown("### 🌱 Vegetation Coverage by Season")

            vegetation_chart = seasonal_df.set_index(
                "Season"
            )[["Vegetation (%)"]]

            st.line_chart(vegetation_chart)

            st.markdown("### 💧 Water Coverage by Season")

            water_chart = seasonal_df.set_index(
                "Season"
            )[["Water (%)"]]

            st.line_chart(water_chart)

            st.caption(
                "Only available satellite observations are shown. "
                "Seasonal comparisons may be affected by observation dates, "
                "cloud cover and changing image conditions. "
                "Missing seasons are not estimated."
            )
# --------------------------------------------------
# MULTI-LOCATION COMPARISON
# --------------------------------------------------

elif page == "Multi-Location Comparison":

    st.title("🌎 Multi-Location Environmental Comparison")

    st.caption(
        "Compare satellite-based environmental indicators "
        "between two geographical locations."
    )

    selected = st.session_state.selected_location

    st.markdown("### 📍 Location A")

    if selected:
        st.success(
            f"Current selected location: "
            f"{selected['lat']:.5f}, {selected['lon']:.5f}"
        )

        lat_a = selected["lat"]
        lon_a = selected["lon"]

    else:
        st.warning(
            "Please select Location A from Global Map first."
        )

        lat_a = None
        lon_a = None

    st.divider()

    st.markdown("### 📍 Location B")

    location_b_name = st.text_input(
        "Enter City / Country",
        placeholder="Example: Delhi, India",
        key="comparison_location_b"
    )

    st.caption(
        "Enter the coordinates of the second location."
    )

    st.divider()

    if st.button(
        "🔍 Compare Locations",
        use_container_width=True,
        key="compare_locations_btn"
    ):

        if lat_a is None or lon_a is None:
            st.error("Please select Location A from Global Map.")

        elif not location_b_name.strip():
            st.warning("Please enter Location B.")

        else:
            location_b = get_coordinates_from_city(
                location_b_name.strip()
            )

            if not location_b:
                st.error(
                    "Location not found. Please try another name."
                )

            else:
                lat_b = location_b["lat"]
                lon_b = location_b["lon"]

                if (
                    abs(lat_a - lat_b) < 0.00001
                    and abs(lon_a - lon_b) < 0.00001
                ):
                    st.warning(
                        "Please enter a different second location."
                    )

                else:
                    try:
                        with st.spinner(
                            "Fetching satellite observations for both locations..."
                        ):

                            comparison_results = []

                            locations = [
                                (
                                    get_city_name(lat_a, lon_a),
                                    lat_a,
                                    lon_a
                                ),
                                (
                                    location_b["name"],
                                    lat_b,
                                    lon_b
                                )
                            ]

                            for name, lat, lon in locations:

                                items = search_sentinel_items(
                                    lat,
                                    lon,
                                    cloud_limit=40
                                )

                                if not items:
                                    raise ValueError(
                                        f"No satellite observations found for {name}."
                                    )

                                scene = load_scene(items[0])

                                comparison_results.append({
                                    "Location": name,
                                    "Latitude": lat,
                                    "Longitude": lon,
                                    "Observation Date": scene["date"],
                                    "NDVI": float(
                                        np.nanmean(scene["ndvi"])
                                    ),
                                    "Vegetation (%)": scene.get(
                                        "vegetation_percentage"
                                    ),
                                    "Water (%)": scene.get(
                                        "water_percentage"
                                    )
                                })

                            st.session_state.location_comparison_results = (
                                comparison_results
                            )

                    except Exception as e:
                        st.error(
                            f"Comparison failed: {e}"
                        )

    results = st.session_state.get(
        "location_comparison_results"
    )

    if results:

        import pandas as pd

        comparison_df = pd.DataFrame(results)

        st.markdown("### 📊 Environmental Comparison")

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### 🌿 NDVI Comparison")

        ndvi_df = comparison_df.set_index(
            "Location"
        )[["NDVI"]]

        st.bar_chart(ndvi_df)

        st.markdown("### 🌱 Vegetation Coverage")

        vegetation_df = comparison_df.set_index(
            "Location"
        )[["Vegetation (%)"]]

        st.bar_chart(vegetation_df)

        st.markdown("### 💧 Water Coverage")

        water_df = comparison_df.set_index(
            "Location"
        )[["Water (%)"]]

        st.bar_chart(water_df)

        st.caption(
            "Comparison uses the latest available satellite "
            "observation returned for each location. Observation "
            "dates and cloud conditions may differ."
        )

# --------------------------------------------------
# SATELLITE DATA QUALITY REPORT
# --------------------------------------------------

elif page == "Satellite Data Quality Report":

    st.title("🛰️ Satellite Data Quality Report")

    st.caption(
        "Evaluate the availability and quality of satellite observations."
    )

    loc = st.session_state.selected_location

    if not loc:

        st.warning(
            "Please select a location from Global Map first."
        )

    else:

        st.info(
            f"Selected Location: "
            f"{get_city_name(loc['lat'], loc['lon'])}"
        )

        if st.button(
            "🔍 Generate Quality Report",
            use_container_width=True,
            key="generate_quality_report"
        ):

            try:

                with st.spinner(
                    "Checking satellite data quality..."
                ):

                    items = search_sentinel_items(
                        loc["lat"],
                        loc["lon"],
                        cloud_limit=100
                    )

                    if not items:
                        raise ValueError(
                            "No satellite observations found."
                        )

                    quality_results = []

                    for item in items[:10]:

                        scene = load_scene(item)

                        cloud = scene.get("cloud")

                        quality_results.append({
                            "Observation Date": scene["date"],
                            "Cloud Coverage (%)": cloud,
                            "NDVI Available": (
                                scene.get("ndvi") is not None
                            ),
                            "Vegetation Data": (
                                scene.get("vegetation_percentage")
                                is not None
                            ),
                            "Water Data": (
                                scene.get("water_percentage")
                                is not None
                            )
                        })

                    st.session_state.quality_report_results = (
                        quality_results
                    )

            except Exception as e:

                st.error(
                    f"Quality report failed: {e}"
                )

        results = st.session_state.get(
            "quality_report_results"
        )

        if results:

            import pandas as pd

            quality_df = pd.DataFrame(results)

            st.markdown("### 📊 Observation Quality Summary")

            st.metric(
                "Total Observations",
                len(quality_df)
            )

            st.metric(
                "Average Cloud Coverage",
                (
                    f"{quality_df['Cloud Coverage (%)'].dropna().mean():.2f}%"
                    if quality_df["Cloud Coverage (%)"].notna().any()
                    else "N/A"
                )
            )

            st.markdown("### 🛰️ Satellite Data Records")

            st.dataframe(
                quality_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### ☁️ Cloud Coverage Analysis")

            cloud_df = quality_df[
                ["Observation Date", "Cloud Coverage (%)"]
            ].dropna()

            if not cloud_df.empty:

                cloud_df = cloud_df.set_index(
                    "Observation Date"
                )

                st.line_chart(cloud_df)

            else:

                st.info(
                    "Cloud coverage information is unavailable."
                )

  # --------------------------------------------------
# SAVED LOCATIONS
# --------------------------------------------------

elif page == "Saved Locations":

    st.title("📌 Saved Locations")

    st.caption(
        "Save your favourite geographical locations "
        "and access them whenever you need."
    )

    # Initialize saved locations
    if "saved_locations" not in st.session_state:
        st.session_state.saved_locations = []

    st.markdown("### ➕ Add New Location")

    city_name = st.text_input(
        "Enter City / Country",
        placeholder="Example: Delhi, India",
        key="saved_location_input"
    )

    if st.button(
        "📌 Save Location",
        use_container_width=True,
        key="save_location_btn"
    ):

        if not city_name.strip():

            st.warning("Please enter a location name.")

        else:

            location = get_coordinates_from_city(
                city_name.strip()
            )

            if not location:

                st.error("Location not found. Try another name.")

            else:

                existing = any(
                    abs(item["lat"] - location["lat"]) < 0.00001
                    and abs(item["lon"] - location["lon"]) < 0.00001
                    for item in st.session_state.saved_locations
                )

                if existing:

                    st.warning("This location is already saved.")

                else:

                    st.session_state.saved_locations.append({
                        "name": city_name.strip(),
                        "lat": location["lat"],
                        "lon": location["lon"]
                    })

                    st.success(
                        f"{city_name.strip()} saved successfully!"
                    )

    st.divider()

    st.markdown("### 📍 Your Saved Locations")

    saved = st.session_state.saved_locations

    if not saved:

        st.info(
            "No saved locations yet. Add your first location above."
        )

    else:

        for index, location in enumerate(saved):

            with st.container(border=True):

                st.markdown(
                    f"**📍 {location['name']}**"
                )

                st.caption(
                    f"Latitude: {location['lat']:.5f} | "
                    f"Longitude: {location['lon']:.5f}"
                )

                col1, col2 = st.columns(2)

                with col1:

                    if st.button(
                        "🌍 Select",
                        key=f"select_saved_{index}",
                        use_container_width=True
                    ):

                        st.session_state.selected_location = {
                            "lat": location["lat"],
                            "lon": location["lon"]
                        }

                        st.session_state.active_page = "Dashboard"

                        st.rerun()

                with col2:

                    if st.button(
                        "🗑️ Remove",
                        key=f"remove_saved_{index}",
                        use_container_width=True
                    ):

                        st.session_state.saved_locations.pop(index)

                        st.rerun()
# --------------------------------------------------
# ENVIRONMENTAL RISK ASSESSMENT
# --------------------------------------------------

elif page == "Environmental Risk Assessment":

    st.title("⚠️ Environmental Risk Assessment")

    st.caption(
        "Evaluate environmental indicators using available "
        "satellite observations."
    )

    loc = st.session_state.selected_location

    if not loc:

        st.warning(
            "Please select a location from Global Map first."
        )

    else:

        st.info(
            f"Selected Location: "
            f"{get_city_name(loc['lat'], loc['lon'])}"
        )

        if st.button(
            "🔍 Run Environmental Assessment",
            use_container_width=True,
            key="run_environmental_assessment"
        ):

            try:

                with st.spinner(
                    "Analyzing environmental indicators..."
                ):

                    items = search_sentinel_items(
                        loc["lat"],
                        loc["lon"],
                        cloud_limit=40
                    )

                    if not items:
                        raise ValueError(
                            "No suitable satellite observations found."
                        )

                    scene = load_scene(items[0])

                    ndvi = float(
                        np.nanmean(scene["ndvi"])
                    )

                    vegetation = scene.get(
                        "vegetation_percentage"
                    )

                    water = scene.get(
                        "water_percentage"
                    )

                    cloud = scene.get("cloud")

                    assessment = {
                        "date": scene["date"],
                        "ndvi": ndvi,
                        "vegetation": vegetation,
                        "water": water,
                        "cloud": cloud
                    }

                    st.session_state.environmental_assessment = (
                        assessment
                    )

            except Exception as e:

                st.error(
                    f"Environmental assessment failed: {e}"
                )

        assessment = st.session_state.get(
            "environmental_assessment"
        )

        if assessment:

            st.markdown("### 📊 Environmental Indicators")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "NDVI",
                    f"{assessment['ndvi']:.3f}"
                )

            with col2:
                vegetation = assessment["vegetation"]

                st.metric(
                    "Vegetation Coverage",
                    (
                        f"{vegetation:.2f}%"
                        if vegetation is not None
                        else "N/A"
                    )
                )

            with col3:
                water = assessment["water"]

                st.metric(
                    "Water Coverage",
                    (
                        f"{water:.2f}%"
                        if water is not None
                        else "N/A"
                    )
                )

            st.divider()

            st.markdown("### 🌿 Vegetation Condition")

            ndvi = assessment["ndvi"]

            if ndvi < 0.2:
                st.warning(
                    "Low vegetation signal detected in the observed area."
                )

            elif ndvi < 0.5:
                st.info(
                    "Moderate vegetation signal detected."
                )

            else:
                st.success(
                    "High vegetation signal detected."
                )

            st.markdown("### 💧 Water Coverage Indicator")

            if water is None:
                st.info("Water coverage data is unavailable.")

            elif water >= 40:
                st.warning(
                    "High water coverage detected. "
                    "This alone does not confirm flood risk."
                )

            else:
                st.info(
                    "Water coverage is below the high-coverage threshold."
                )

            st.markdown("### ☁️ Satellite Observation Quality")

            cloud = assessment["cloud"]

            if cloud is None:
                st.info("Cloud coverage information is unavailable.")

            elif cloud > 40:
                st.warning(
                    "Cloud coverage is relatively high. "
                    "Interpret the observation carefully."
                )

            else:
                st.success(
                    "Cloud coverage is within the selected observation limit."
                )

            st.caption(
                f"Observation Date: {assessment['date']}"
            )

            st.warning(
                "These are satellite-derived indicators, not a verified "
                "disaster forecast or official environmental risk rating."
            )

elif page == "Global Map":

    st.header("🗺️ Interactive Global Map")

    st.write(
        "Click anywhere on the map to select a geographical location."
    )

    st.info(
        "You can select cities, countries and other locations "
        "across the world."
    )

    selected = st.session_state.selected_location

    if selected:
        map_center = [selected["lat"], selected["lon"]]
        zoom_level = 7
    else:
        map_center = [20, 0]
        zoom_level = 2

    world_map = folium.Map(
        location=map_center,
        zoom_start=zoom_level,
        tiles="OpenStreetMap"
    )

    if selected:

        folium.Marker(
            location=[
                selected["lat"],
                selected["lon"]
            ],
            tooltip="Selected Location",
            popup="Your selected location",
            icon=folium.Icon(
                color="red",
                icon="map-marker"
            )
        ).add_to(world_map)

    map_result = st_folium(
        world_map,
        height=550,
        use_container_width=True,
        returned_objects=["last_clicked"],
        key="global_map"
    )

    if map_result and map_result.get("last_clicked"):

        clicked = map_result["last_clicked"]

        latitude = float(clicked["lat"])
        longitude = float(clicked["lng"])

        longitude = (
            (longitude + 180) % 360
        ) - 180

        new_location = {
            "lat": latitude,
            "lon": longitude
        }

        if new_location != st.session_state.selected_location:

            st.session_state.selected_location = new_location

            st.session_state.scene_data = None
            st.session_state.change_data = None
            st.session_state.global_search_done = False

            st.rerun()

    if st.session_state.selected_location:

        loc = st.session_state.selected_location

        st.divider()

        st.subheader("📍 Selected Location")

        col1, col2 = st.columns(2)

        col1.metric(
            "Latitude",
            f"{loc['lat']:.5f}"
        )

        col2.metric(
            "Longitude",
            f"{loc['lon']:.5f}"
        )

        st.success("Location selected successfully!")

        st.info(
            "Satellite imagery and analysis pages will use "
            "this selected location."
        )

        if st.button("Clear Selected Location"):

            st.session_state.selected_location = None
            st.session_state.scene_data = None
            st.session_state.change_data = None
            st.session_state.global_search_done = False

            st.rerun()

    else:

        st.info(
            "Click anywhere on the map to select a location."
        )
        # --------------------------------------------------
# GLOBAL SATELLITE
# --------------------------------------------------

elif page == "Global Satellite":

    st.header("🛰️ Global Sentinel-2 Satellite Imagery")

    selected = st.session_state.selected_location

    if not selected:

        st.warning(
            "Please select a location from Global Map first."
        )

    else:

        lat = selected["lat"]
        lon = selected["lon"]

        st.success(
            f"Selected coordinates: {lat:.5f}, {lon:.5f}"
        )

        cloud_limit = st.slider(
            "Maximum cloud cover (%)",
            min_value=5,
            max_value=100,
            value=40
        )

        if st.button(
            "🔍 Search Satellite Images",
            type="primary"
        ):

            st.session_state.scene_data = None
            st.session_state.change_data = None

            try:

                with st.spinner(
                    "Searching Sentinel-2 satellite data..."
                ):

                    scene = get_latest_scene(
                        lat,
                        lon,
                        cloud_limit
                    )

                    st.session_state.scene_data = scene
                    st.session_state.global_search_done = True

            except Exception as error:

                st.error("Satellite image search failed.")
                st.exception(error)

        scene = st.session_state.scene_data

        if scene is not None:

            st.divider()

            st.subheader("🛰️ Satellite RGB Image")

            st.image(
                scene["rgb"],
                caption="Sentinel-2 True Colour Image",
                use_container_width=True
            )

            col1, col2 = st.columns(2)

            col1.metric("Image Date", scene["date"])

            col2.metric(
                "Cloud Cover",
                f"{scene['cloud']:.2f}%"
            )

            st.caption(
                f"Satellite Scene ID: {scene['id']}"
            )

            st.divider()

            st.subheader("🌱 NDVI Vegetation Analysis")

            ndvi = scene["ndvi"]

            ndvi_colored = np.zeros(
                (ndvi.shape[0], ndvi.shape[1], 3),
                dtype=np.uint8
            )

            low = ndvi < 0.2

            moderate = (
                (ndvi >= 0.2)
                & (ndvi < 0.5)
            )

            high = ndvi >= 0.5

            ndvi_colored[low] = [180, 60, 60]
            ndvi_colored[moderate] = [230, 200, 50]
            ndvi_colored[high] = [40, 160, 70]

            st.image(
                ndvi_colored,
                caption="NDVI Vegetation Map",
                use_container_width=True
            )

            percentage = scene["vegetation_percentage"]

            if percentage is not None:

                st.metric(
                    "Approximate Vegetation Coverage",
                    f"{percentage:.2f}%"
                )

            st.markdown("""
            **NDVI Colour Legend**

            - 🔴 Red: Low vegetation
            - 🟡 Yellow: Moderate vegetation
            - 🟢 Green: Dense vegetation
            """)

            st.caption(
                "NDVI is an approximate vegetation indicator. "
                "Clouds, shadows and image quality can affect results."
            )


# --------------------------------------------------
# SATELLITE IMAGERY
# --------------------------------------------------

elif page == "Satellite Imagery":

    st.header("🛰️ Satellite Imagery")

    selected = st.session_state.selected_location

    if not selected:

        st.warning(
            "Please select a location from Global Map first."
        )

    else:

        st.success(
            f"Showing imagery for "
            f"{selected['lat']:.5f}, {selected['lon']:.5f}"
        )

        st.markdown("### 📅 Select Satellite Observation Date")

        selected_date = st.date_input(
            "Choose observation date",
            value=datetime.now(timezone.utc).date(),
            max_value=datetime.now(timezone.utc).date(),
            key="satellite_observation_date"
        )

        try:

            scene = ensure_scene_loaded(selected_date)

            if scene is not None:

                st.subheader("True Colour Satellite Image")

                st.image(
                    scene["rgb"],
                    caption=(
                        f"Sentinel-2 Image - {scene['date']}"
                    ),
                    use_container_width=True
                )

                col1, col2, col3 = st.columns(3)

                col1.metric("B02 - Blue", "10 m")
                col2.metric("B03 - Green", "10 m")
                col3.metric("B04 - Red", "10 m")

                st.metric(
                    "Cloud Cover",
                    f"{scene['cloud']:.2f}%"
                )

                st.caption(
                    f"Satellite Scene ID: {scene['id']}"
                )

        except Exception as error:

            st.error(
                "Satellite imagery could not be loaded."
            )

            st.exception(error)


# --------------------------------------------------
# LAND ANALYSIS
# --------------------------------------------------

elif page == "Land Analysis":

    st.header("🌱 Land Cover Analysis")

    selected = st.session_state.selected_location

    if not selected:

        st.warning(
            "Please select a location from Global Map first."
        )

    else:

        st.success(
            f"Analyzing location: "
            f"{selected['lat']:.5f}, {selected['lon']:.5f}"
        )

        try:

            scene = ensure_scene_loaded()

            if scene is not None:

                red = scene["red"]
                green = scene["green"]
                blue = scene["blue"]

                # Approximate RGB-based classification

                vegetation = (
                    (green > red * 1.15)
                    & (green > blue * 0.95)
                )

                water = (
                    (blue > red * 1.15)
                    & (blue > green * 1.05)
                )

                urban = (
                    (red > green * 1.05)
                    & (red > blue * 1.05)
                )

                land_map = np.zeros(
                    (
                        red.shape[0],
                        red.shape[1],
                        3
                    ),
                    dtype=np.uint8
                )

                land_map[:] = [150, 100, 50]

                land_map[vegetation] = [0, 180, 0]
                land_map[water] = [0, 100, 255]
                land_map[urban] = [255, 100, 0]

                st.subheader(
                    "Approximate Land Cover Classification"
                )

                st.image(
                    land_map,
                    caption=(
                        "Land Cover Map - Selected Location"
                    ),
                    use_container_width=True
                )

                total_pixels = red.size

                vegetation_percentage = (
                    np.sum(vegetation) / total_pixels
                ) * 100

                water_percentage = (
                    np.sum(water) / total_pixels
                ) * 100

                urban_percentage = (
                    np.sum(urban) / total_pixels
                ) * 100

                other_percentage = max(
                    0,
                    100 - vegetation_percentage
                    - water_percentage - urban_percentage
                )

                st.divider()

                st.subheader("📊 Land Cover Results")

                col1, col2 = st.columns(2)
                col3, col4 = st.columns(2)

                col1.metric(
                    "Vegetation",
                    f"{vegetation_percentage:.2f}%"
                )

                col2.metric(
                    "Water",
                    f"{water_percentage:.2f}%"
                )

                col3.metric(
                    "Urban / Built-up",
                    f"{urban_percentage:.2f}%"
                )

                col4.metric(
                    "Other / Bare Land",
                    f"{other_percentage:.2f}%"
                )

                st.markdown("""
                **Map Legend**

                - 🟠 Orange: Urban / Built-up
                - 🟢 Green: Vegetation
                - 🔵 Blue: Water
                - 🟤 Brown: Other / Bare Land
                """)

                st.warning(
                    "This is an approximate RGB threshold-based "
                    "classification, not a validated land-cover model."
                )

        except Exception as error:

            st.error(
                "Land analysis could not be completed."
            )

            st.exception(error)


# --------------------------------------------------
# CHANGE DETECTION
# --------------------------------------------------

elif page == "Change Detection":

    st.header("🌍 Environmental Change Detection")

    selected = st.session_state.selected_location

    if not selected:

        st.warning(
            "Please select a location from Global Map first."
        )

    else:

        lat = selected["lat"]
        lon = selected["lon"]

        st.success(
            f"Comparing satellite images for "
            f"{lat:.5f}, {lon:.5f}"
        )

        st.markdown("### 📅 Select Comparison Dates")

        col1, col2 = st.columns(2)

        with col1:

            before_date = st.date_input(
                "Before Date",
                value=datetime.now(timezone.utc).date()
                - timedelta(days=365),
                max_value=datetime.now(timezone.utc).date(),
                key="change_before_date"
            )

        with col2:

            after_date = st.date_input(
                "After Date",
                value=datetime.now(timezone.utc).date(),
                max_value=datetime.now(timezone.utc).date(),
                key="change_after_date"
            )

        # INITIALIZE DATE STORAGE

        if "change_available_before_dates" not in st.session_state:
            st.session_state.change_available_before_dates = []

        if "change_available_after_dates" not in st.session_state:
            st.session_state.change_available_after_dates = []

        if "change_selected_dates" not in st.session_state:
            st.session_state.change_selected_dates = None

        # FIND AVAILABLE SATELLITE DATES

        if st.button(
            "🔎 Find Available Satellite Dates",
            type="primary",
            key="find_change_dates"
        ):

            st.session_state.change_data = None
            st.session_state.change_selected_dates = None

            st.session_state.change_available_before_dates = []
            st.session_state.change_available_after_dates = []

            if before_date >= after_date:

                st.warning(
                    "Before Date must be earlier than After Date."
                )

            else:

                try:

                    with st.spinner(
                        "Searching available satellite dates..."
                    ):

                        before_items = search_sentinel_items(
                            lat,
                            lon,
                            cloud_limit=100,
                            start_date=before_date - timedelta(days=15),
                            end_date=before_date + timedelta(days=15)
                        )

                        after_items = search_sentinel_items(
                            lat,
                            lon,
                            cloud_limit=100,
                            start_date=after_date - timedelta(days=15),
                            end_date=after_date + timedelta(days=15)
                        )

                        before_dates = sorted(set(
                            item.datetime.date().isoformat()
                            for item in before_items
                        ))

                        after_dates = sorted(set(
                            item.datetime.date().isoformat()
                            for item in after_items
                        ))

                        st.session_state.change_available_before_dates = (
                            before_dates
                        )

                        st.session_state.change_available_after_dates = (
                            after_dates
                        )

                        if not before_dates:

                            st.warning(
                                "No satellite images found near Before Date."
                            )

                        if not after_dates:

                            st.warning(
                                "No satellite images found near After Date."
                            )

                        if before_dates and after_dates:

                            st.success(
                                "Satellite dates found! "
                                "Choose your preferred image dates below."
                            )

                except Exception as error:

                    st.error(
                        "Satellite date search failed."
                    )

                    st.exception(error)

        # DISPLAY AVAILABLE DATE DROPDOWNS

        available_before_dates = (
            st.session_state.change_available_before_dates
        )

        available_after_dates = (
            st.session_state.change_available_after_dates
        )

        if available_before_dates and available_after_dates:

            st.divider()

            st.subheader("🛰️ Choose Satellite Image Dates")

            col1, col2 = st.columns(2)

            with col1:

                selected_before_image_date = st.selectbox(
                    "Choose Before Satellite Image",
                    available_before_dates,
                    index=min(
                        range(len(available_before_dates)),
                        key=lambda i: abs(
                            (
                                datetime.strptime(
                                    available_before_dates[i],
                                    "%Y-%m-%d"
                                ).date() - before_date
                            ).days
                        )
                    ),
                    format_func=lambda d: datetime.strptime(
                        d,
                        "%Y-%m-%d"
                    ).strftime("%d %B %Y"),
                    key="before_image_date"
                )

            with col2:

                selected_after_image_date = st.selectbox(
                    "Choose After Satellite Image",
                    available_after_dates,
                    index=min(
                        range(len(available_after_dates)),
                        key=lambda i: abs(
                            (
                                datetime.strptime(
                                    available_after_dates[i],
                                    "%Y-%m-%d"
                                ).date() - after_date
                            ).days
                        )
                    ),
                    format_func=lambda d: datetime.strptime(
                        d,
                        "%Y-%m-%d"
                    ).strftime("%d %B %Y"),
                    key="after_image_date"
                )

            # COMPARE SELECTED IMAGES

            if st.button(
                "🔍 Compare Selected Satellite Images",
                type="primary",
                key="compare_selected_dates"
            ):

                st.session_state.change_data = None
                st.session_state.change_selected_dates = None

                try:

                    selected_before_date = datetime.strptime(
                        selected_before_image_date,
                        "%Y-%m-%d"
                    ).date()

                    selected_after_date = datetime.strptime(
                        selected_after_image_date,
                        "%Y-%m-%d"
                    ).date()

                    if selected_before_date >= selected_after_date:

                        st.error(
                            "Before image date must be earlier "
                            "than After image date."
                        )

                    else:

                        with st.spinner(
                            "Loading selected satellite images..."
                        ):

                            before_items = search_sentinel_items(
                                lat,
                                lon,
                                cloud_limit=100,
                                start_date=selected_before_date,
                                end_date=selected_before_date
                            )

                            after_items = search_sentinel_items(
                                lat,
                                lon,
                                cloud_limit=100,
                                start_date=selected_after_date,
                                end_date=selected_after_date
                            )

                            if not before_items:

                                raise ValueError(
                                    "Selected Before satellite image "
                                    "is unavailable."
                                )

                            if not after_items:

                                raise ValueError(
                                    "Selected After satellite image "
                                    "is unavailable."
                                )

                            before_item = min(
                                before_items,
                                key=lambda item: item.properties.get(
                                    "eo:cloud_cover", 100
                                )
                            )

                            after_item = min(
                                after_items,
                                key=lambda item: item.properties.get(
                                    "eo:cloud_cover", 100
                                )
                            )

                            first_scene = load_scene(before_item)
                            second_scene = load_scene(after_item)

                            st.session_state.change_data = (
                                first_scene,
                                second_scene
                            )

                            st.session_state.change_selected_dates = (
                                selected_before_date,
                                selected_after_date
                            )

                except Exception as error:

                    st.error(
                        "Change detection could not be completed."
                    )

                    st.exception(error)

        # DISPLAY COMPARISON RESULTS

        change_data = st.session_state.change_data

        if (
            change_data is not None
            and st.session_state.change_selected_dates is not None
        ):

            first_scene, second_scene = change_data

            selected_before, selected_after = (
                st.session_state.change_selected_dates
            )

            st.divider()

            st.subheader("📅 Satellite Observation Dates")

            st.info(
                f"Selected Before Date: {selected_before} | "
                f"Actual Image Date: {first_scene['date']}"
            )

            st.info(
                f"Selected After Date: {selected_after} | "
                f"Actual Image Date: {second_scene['date']}"
            )

            first_rgb = first_scene["rgb"]
            second_rgb = second_scene["rgb"]

            difference = np.mean(
                np.abs(
                    second_rgb.astype(np.float32) / 255
                    - first_rgb.astype(np.float32) / 255
                ),
                axis=2
            )

            st.divider()

            st.subheader("🛰️ Satellite Image Comparison")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    first_rgb,
                    caption=f"Before Image: {first_scene['date']}",
                    use_container_width=True
                )

            with col2:

                st.image(
                    second_rgb,
                    caption=f"After Image: {second_scene['date']}",
                    use_container_width=True
                )

            st.divider()

            st.subheader("🎨 Colour-coded Difference Map")

            threshold = st.slider(
                "Change sensitivity",
                min_value=0.05,
                max_value=0.50,
                value=0.15,
                step=0.01,
                key="change_sensitivity"
            )

            color_map = np.zeros(
                (
                    difference.shape[0],
                    difference.shape[1],
                    3
                ),
                dtype=np.uint8
            )

            low_change = difference <= threshold

            medium_change = (
                (difference > threshold)
                & (difference <= threshold * 2)
            )

            high_change = difference > threshold * 2

            color_map[low_change] = [40, 40, 40]
            color_map[medium_change] = [255, 200, 0]
            color_map[high_change] = [255, 30, 30]

            st.image(
                color_map,
                caption="Satellite Image Difference Map",
                use_container_width=True
            )

            changed = difference > threshold

            change_percentage = np.mean(changed) * 100

            st.divider()

            st.subheader("📊 Change Analysis Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Pixels with noticeable difference",
                f"{change_percentage:.2f}%"
            )

            col2.metric(
                "Study Location",
                f"{lat:.3f}, {lon:.3f}"
            )

            st.divider()

            st.subheader("🌿 Date-wise NDVI Comparison")

            before_ndvi = float(
                np.nanmean(first_scene["ndvi"])
            )

            after_ndvi = float(
                np.nanmean(second_scene["ndvi"])
            )

            ndvi_change = after_ndvi - before_ndvi

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Before NDVI",
                f"{before_ndvi:.3f}"
            )

            col2.metric(
                "After NDVI",
                f"{after_ndvi:.3f}"
            )

            col3.metric(
                "NDVI Change",
                f"{ndvi_change:+.3f}"
            )

            st.markdown("### 📊 Vegetation Indicator Comparison")

            ndvi_chart = pd.DataFrame({
                "NDVI": [
                    before_ndvi,
                    after_ndvi
                ]
            }, index=[
                f"Before ({first_scene['date']})",
                f"After ({second_scene['date']})"
            ])

            st.bar_chart(ndvi_chart)

            if ndvi_change > 0.02:

                st.success(
                    "NDVI increased between the two observations."
                )

            elif ndvi_change < -0.02:

                st.warning(
                    "NDVI decreased between the two observations."
                )

            else:

                st.info(
                    "NDVI remained relatively stable between observations."
                )

            st.info("""
            This is exploratory satellite image-difference analysis,
            not verified land-use change detection.

            Clouds, shadows, seasons, atmospheric conditions,
            and image alignment can affect the results.
            """)

# --------------------------------------------------
# ABOUT
# --------------------------------------------------

elif page == "About":

    st.header("About TerraVision")

    st.write("""
    TerraVision is an Earth observation platform focused on
    satellite imagery and environmental change analysis.

    **Technologies**

    - Python
    - Streamlit
    - Folium
    - Rasterio
    - NumPy
    - Planetary Computer
    - Sentinel-2 Satellite Data

    **Map Capability:** Global geographical location selection

    **Satellite Imagery:** Dynamic Sentinel-2 imagery search

    **Analysis:** NDVI, approximate land-cover classification
    and multi-date image comparison
    """)

    st.divider()

    st.caption(
        "TerraVision - Exploring Environmental Changes "
        "Through Satellite Imagery"
    )