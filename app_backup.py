
import streamlit as st
import numpy as np
import rasterio
import folium
import planetary_computer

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

def search_sentinel_items(lat, lon, cloud_limit=40):

    catalog = Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace
    )

    today = datetime.now(timezone.utc)
    start_date = today - timedelta(days=730)

    # Small area around selected point
    radius = 0.03

    min_lon = max(-180, lon - radius)
    max_lon = min(180, lon + radius)
    min_lat = max(-90, lat - radius)
    max_lat = min(90, lat + radius)

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=[
            min_lon,
            min_lat,
            max_lon,
            max_lat
        ],
        datetime=f"{start_date.date()}/{today.date()}",
        query={
            "eo:cloud_cover": {
                "lt": cloud_limit
            }
        },
        max_items=60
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

    return {
        "blue": blue,
        "green": green,
        "red": red,
        "nir": nir,
        "rgb": rgb,
        "ndvi": ndvi,
        "vegetation_percentage": vegetation_percentage,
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

    # Keep only one scene per date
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

    first_scene = load_scene(unique_items[0])
    second_scene = load_scene(unique_items[1])

    return first_scene, second_scene


def ensure_scene_loaded():

    selected = st.session_state.selected_location

    if not selected:
        return None

    scene = st.session_state.scene_data

    if scene is not None:
        return scene

    with st.spinner(
        "Fetching satellite imagery for selected location..."
    ):

        scene = get_latest_scene(
            selected["lat"],
            selected["lon"]
        )

        st.session_state.scene_data = scene
        st.session_state.global_search_done = True

    return scene


# --------------------------------------------------
# HEADER AND NAVIGATION
# --------------------------------------------------

st.title("🌍 TerraVision")

st.caption(
    "Global Earth Observation & Environmental Monitoring Platform"
)

st.sidebar.title("🌎 TerraVision")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Global Map",
        "Global Satellite",
        "Satellite Imagery",
        "Land Analysis",
        "Change Detection",
        "About"
    ]
)


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.header("🌍 Environmental Monitoring Dashboard")

    st.write(
        "Explore satellite imagery and environmental changes "
        "across different geographical locations."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Platform Coverage", "Global")
    col2.metric("Satellite Source", "Sentinel-2")
    
    if st.session_state.selected_location:

        loc = st.session_state.selected_location

        col3.metric(
            "Selected Latitude",
            f"{loc['lat']:.4f}"
        )

    else:
        col3.metric("Selected Location", "Not selected")

    st.divider()

    st.subheader("Project Overview")

    st.markdown("""
    TerraVision is an Earth observation platform designed
    to explore satellite imagery and environmental changes.

    **Core Features**

    - Interactive global location selection
    - Global Sentinel-2 satellite imagery
    - True-colour satellite visualization
    - NDVI vegetation analysis
    - Approximate land-cover classification
    - Multi-date satellite image comparison
    """)

    if st.session_state.selected_location:

        loc = st.session_state.selected_location

        st.success(
            f"Selected Location: "
            f"{loc['lat']:.5f}, {loc['lon']:.5f}"
        )

    else:

        st.info(
            "Open Global Map and click a location to begin."
        )


# --------------------------------------------------
# GLOBAL MAP
# --------------------------------------------------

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

            # Reset all old location results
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

        try:

            scene = ensure_scene_loaded()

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

        cloud_limit = st.slider(
            "Maximum cloud cover for comparison (%)",
            min_value=5,
            max_value=100,
            value=40,
            key="change_cloud_limit"
        )

        if st.button(
            "🔍 Compare Satellite Dates",
            type="primary"
        ):

            st.session_state.change_data = None

            try:

                with st.spinner(
                    "Finding two satellite dates..."
                ):

                    first_scene, second_scene = get_two_date_scenes(
                        lat,
                        lon,
                        cloud_limit
                    )

                    st.session_state.change_data = (
                        first_scene,
                        second_scene
                    )

            except Exception as error:

                st.error(
                    "Change detection could not be completed."
                )

                st.exception(error)

        change_data = st.session_state.change_data

        if change_data is not None:

            first_scene, second_scene = change_data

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

            st.subheader("Satellite Image Comparison")

            col1, col2 = st.columns(2)

            with col1:

                st.image(
                    first_rgb,
                    caption=f"Newer Image: {first_scene['date']}",
                    use_container_width=True
                )

            with col2:

                st.image(
                    second_rgb,
                    caption=f"Older Image: {second_scene['date']}",
                    use_container_width=True
                )

            st.divider()

            st.subheader("🎨 Colour-coded Difference Map")

            threshold = st.slider(
                "Change sensitivity",
                min_value=0.05,
                max_value=0.50,
                value=0.15,
                step=0.01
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

            change_percentage = (
                np.mean(changed) * 100
            )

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

            st.info("""
            This is exploratory RGB image-difference analysis,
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
