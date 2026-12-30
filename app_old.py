import streamlit as st
import numpy as np
import rasterio
import folium
import planetary_computer

from pystac_client import Client
from datetime import datetime, timedelta, timezone
from streamlit_folium import st_folium
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from rasterio.warp import calculate_default_transform, reproject, Resampling as WarpResampling
from rasterio.enums import ColorInterp
from pathlib import Path


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="TerraVision",
    page_icon="🌍",
    layout="wide"
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "Agra"

AGRA_BOUNDS = (
    203434.6456,
    3004729.7720,
    212766.1652,
    3014343.8276
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "selected_location" not in st.session_state:
    st.session_state.selected_location = None

if "global_satellite_image" not in st.session_state:
    st.session_state.global_satellite_image = None

if "global_ndvi" not in st.session_state:
    st.session_state.global_ndvi = None

if "global_search_done" not in st.session_state:
    st.session_state.global_search_done = False

if "global_ndvi" not in st.session_state:
    st.session_state.global_ndvi = None

if "global_vegetation_percentage" not in st.session_state:
    st.session_state.global_vegetation_percentage = None

if "global_satellite_date" not in st.session_state:
    st.session_state.global_satellite_date = None

if "global_satellite_cloud" not in st.session_state:
    st.session_state.global_satellite_cloud = None

if "global_satellite_id" not in st.session_state:
    st.session_state.global_satellite_id = None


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
# SATELLITE BAND LOADING
# --------------------------------------------------

def load_band(filename):

    path = DATA_DIR / filename

    with rasterio.open(path) as src:

        window = from_bounds(
            *AGRA_BOUNDS,
            src.transform
        )

        band = src.read(
            1,
            window=window,
            out_shape=(1000, 1000),
            resampling=Resampling.bilinear
        ).astype(np.float32)

    return band


def make_rgb(red, green, blue):

    rgb = np.dstack([red, green, blue])

    lower = np.percentile(rgb, 2)
    upper = np.percentile(rgb, 98)

    rgb = np.clip(
        (rgb - lower) / (upper - lower + 1e-6),
        0,
        1
    )

    return rgb

def calculate_ndvi(nir, red):
    nir = nir.astype("float32")
    red = red.astype("float32")

    denominator = nir + red

    ndvi = np.divide(
        nir - red,
        denominator,
        out=np.zeros_like(nir),
        where=denominator != 0
    )

    return np.clip(ndvi, -1, 1)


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

    col1.metric("Platform Coverage", "Global Map")
    col2.metric("Satellite Source", "Sentinel-2")
    col3.metric("Study Area Data", "Agra")

    st.divider()

    st.subheader("Project Overview")

    st.write("""
    TerraVision is an Earth observation platform designed
    to explore environmental and land-use changes.

    **Core Features**

    - Interactive global location selection
    - Global satellite imagery search
    - Satellite imagery visualization
    - Land cover exploration
    - Environmental change detection
    - Multi-date image comparison
    """)

    if st.session_state.selected_location:

        loc = st.session_state.selected_location

        st.success(
            f"Selected Location: {loc['lat']:.5f}, {loc['lon']:.5f}"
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
            location=[selected["lat"], selected["lon"]],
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

        new_location = {
            "lat": clicked["lat"],
            "lon": clicked["lng"]
        }

        if new_location != st.session_state.selected_location:

            st.session_state.selected_location = new_location

            # Clear previous satellite result
            st.session_state.global_satellite_image = None
            st.session_state.global_search_done = False

            st.rerun()

    if st.session_state.selected_location:

        loc = st.session_state.selected_location

        st.divider()

        st.subheader("📍 Selected Location")

        col1, col2 = st.columns(2)

        col1.metric("Latitude", f"{loc['lat']:.5f}")
        col2.metric("Longitude", f"{loc['lon']:.5f}")

        st.success("Location selected successfully!")

        st.caption(
            "Coordinates identify the clicked point, not an entire city."
        )

        st.info(
            "Open Global Satellite to search for satellite imagery "
            "covering this location."
        )

        if st.button("Clear Selected Location"):

            st.session_state.selected_location = None
            st.session_state.global_satellite_image = None
            st.session_state.global_search_done = False

            st.rerun()

    else:

        st.info("Click anywhere on the map to select a location.")



# --------------------------------------------------
# GLOBAL SATELLITE
# --------------------------------------------------

elif page == "Global Satellite":

    st.header("🛰️ Global Sentinel-2 Satellite Imagery")

    selected = st.session_state.selected_location

    if not selected:
        st.warning("Please select a location from Global Map first.")

    else:
        lat = float(selected["lat"])
        lon = float(selected["lon"])

        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            st.error("Invalid coordinates. Please select again.")
            st.stop()

        min_lon = max(-180, lon - 0.03)
        min_lat = max(-90, lat - 0.03)
        max_lon = min(180, lon + 0.03)
        max_lat = min(90, lat + 0.03)

        st.success(
            f"Selected location: {lat:.5f}, {lon:.5f}"
        )

        cloud_limit = st.slider(
            "Maximum cloud cover (%)",
            5, 100, 30
        )

        if st.button("🔍 Search Satellite Images", type="primary"):

            st.session_state.global_satellite_image = None
            st.session_state.global_ndvi = None
            st.session_state.global_vegetation_percentage = None
            st.session_state.global_search_done = False

            try:
                with st.spinner("Searching Sentinel-2 data..."):

                    catalog = Client.open(
                        "https://planetarycomputer.microsoft.com/api/stac/v1",
                        modifier=planetary_computer.sign_inplace
                    )

                    today = datetime.now(timezone.utc)
                    start_date = today - timedelta(days=90)

                    search = catalog.search(
                        collections=["sentinel-2-l2a"],
                        bbox=[
                            min_lon, min_lat,
                            max_lon, max_lat
                        ],
                        datetime=f"{start_date.date()}/{today.date()}",
                        query={
                            "eo:cloud_cover": {"lt": cloud_limit}
                        },
                        max_items=20
                    )

                    items = list(search.items())

                    if not items:
                        st.warning(
                            "No satellite images found. "
                            "Try increasing cloud cover."
                        )
                    else:
                        items.sort(
                            key=lambda item: (
                                item.properties.get("eo:cloud_cover", 100),
                                -item.datetime.timestamp()
                            )
                        )

                        best_item = items[0]

                        # RGB IMAGE
                        visual_asset = best_item.assets.get("visual")

                        if visual_asset is None:
                            raise ValueError("RGB image unavailable.")

                        with rasterio.open(visual_asset.href) as src:
                            image_data = src.read(
                                [1, 2, 3],
                                out_shape=(3, 768, 768),
                                resampling=Resampling.bilinear
                            )

                        rgb = np.transpose(image_data, (1, 2, 0))

                        if rgb.dtype != np.uint8:
                            lower = np.nanpercentile(rgb, 2)
                            upper = np.nanpercentile(rgb, 98)

                            rgb = np.clip(
                                (rgb - lower) / (upper - lower + 1e-6),
                                0, 1
                            )

                        # RED AND NIR BANDS
                        red_asset = best_item.assets.get("B04")
                        nir_asset = best_item.assets.get("B08")

                        if red_asset is None or nir_asset is None:
                            raise ValueError(
                                "B04 or B08 band unavailable."
                            )

                        with rasterio.open(red_asset.href) as src:
                            red_band = src.read(
                                1,
                                out_shape=(768, 768),
                                resampling=Resampling.bilinear
                            ).astype("float32")

                        with rasterio.open(nir_asset.href) as src:
                            nir_band = src.read(
                                1,
                                out_shape=(768, 768),
                                resampling=Resampling.bilinear
                            ).astype("float32")

                        # NDVI
                        ndvi = calculate_ndvi(nir_band, red_band)

                        valid_pixels = (
                            np.isfinite(nir_band)
                            & np.isfinite(red_band)
                            & ((nir_band + red_band) != 0)
                        )

                        if np.any(valid_pixels):
                            vegetation_percentage = (
                                np.sum(
                                    (ndvi > 0.2) & valid_pixels
                                ) / np.sum(valid_pixels)
                            ) * 100
                        else:
                            vegetation_percentage = None

                        # SAVE RESULTS
                        st.session_state.global_satellite_image = rgb
                        st.session_state.global_ndvi = ndvi
                        st.session_state.global_vegetation_percentage = (
                            vegetation_percentage
                        )

                        st.session_state.global_satellite_date = (
                            best_item.datetime.strftime("%d %B %Y")
                        )

                        st.session_state.global_satellite_cloud = (
                            best_item.properties.get("eo:cloud_cover", 0)
                        )

                        st.session_state.global_satellite_id = best_item.id
                        st.session_state.global_search_done = True

            except Exception as e:
                st.error("Satellite image search failed.")
                st.exception(e)

        # DISPLAY RESULTS
        if st.session_state.global_search_done:

            if st.session_state.global_satellite_image is not None:

                st.subheader("🛰️ Satellite RGB Image")

                st.image(
                    st.session_state.global_satellite_image,
                    caption="Sentinel-2 Satellite Image",
                    use_container_width=True
                )

                st.write(
                    "Satellite Date:",
                    st.session_state.global_satellite_date
                )

                st.write(
                    "Cloud Cover:",
                    f"{st.session_state.global_satellite_cloud:.2f}%"
                )

            

                st.divider()
                st.subheader("🌱 NDVI Vegetation Analysis")

                ndvi = st.session_state.global_ndvi

            if st.session_state.global_ndvi is not None:

                st.divider()
                st.subheader("🌱 NDVI Vegetation Analysis")

                ndvi = st.session_state.global_ndvi

                # Create colourful NDVI map
                ndvi_colored = np.zeros(
                    (ndvi.shape[0], ndvi.shape[1], 3),
                    dtype=np.uint8
                )

                # Low vegetation - Red
                low = ndvi < 0.2
                ndvi_colored[low] = [180, 60, 60]

                # Moderate vegetation - Yellow
                moderate = (ndvi >= 0.2) & (ndvi < 0.5)
                ndvi_colored[moderate] = [230, 200, 50]

                # Dense vegetation - Green
                high = ndvi >= 0.5
                ndvi_colored[high] = [40, 160, 70]

                st.image(
                    ndvi_colored,
                    caption="Colourful NDVI Vegetation Map",
                    use_container_width=True
                )

                # Vegetation percentage
                percentage = (
                    st.session_state.global_vegetation_percentage
                )

                if percentage is not None:

                    st.metric(
                        "Vegetation Coverage",
                        f"{percentage:.2f}%"
                    )

                # Colour legend
                st.markdown("""
                **NDVI Colour Legend:**

                - 🔴 Red: Low vegetation
                - 🟡 Yellow: Moderate vegetation
                - 🟢 Green: Dense vegetation
                """)

             percentage = (
                    st.session_state.global_vegetation_percentage
                )

                if percentage is not None:
                    st.metric(
                        "Vegetation Coverage",
                        f"{percentage:.2f}%"
                    )
                else:
                    st.warning("No valid pixels found.")

                st.caption(
                    "NDVI > 0.2 is used here as an approximate "
                    "vegetation indicator. Clouds, shadows and "
                    "image quality may affect the result."
                )


        # Display search result

        if st.session_state.global_search_done:

            if st.session_state.global_satellite_image is not None:

                st.divider()

                st.subheader("🌍 Satellite Image")

                st.image(
                    st.session_state.global_satellite_image,
                    caption="Sentinel-2 True Colour Satellite Image",
                    use_container_width=True
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Image Date",
                    st.session_state.global_satellite_date
                )

                col2.metric(
                    "Cloud Cover",
                    f"{st.session_state.global_satellite_cloud:.2f}%"
                )

                st.caption(
                    f"Satellite Scene ID: "
                    f"{st.session_state.global_satellite_id}"
                )

                st.info(
                    "The displayed image is the satellite scene "
                    "covering the selected coordinates. It may include "
                    "a wider area around the selected point."
                )


# --------------------------------------------------
# SATELLITE IMAGERY
# --------------------------------------------------

elif page == "Satellite Imagery":

    st.header("🛰️ Agra Satellite Imagery")

    try:

        with st.spinner("Loading Sentinel-2 imagery..."):

            blue = load_band(
                "T44RKR_20261221T052239_B02_10m.jp2"
            )

            green = load_band(
                "T44RKR_20261221T052239_B03_10m.jp2"
            )

            red = load_band(
                "T44RKR_20261221T052239_B04_10m.jp2"
            )

            rgb = make_rgb(red, green, blue)

        st.success("Satellite imagery loaded successfully!")

        st.subheader("True Color Satellite Image")

        st.image(
            rgb,
            caption="Agra - Sentinel-2 True Color Composite",
            use_container_width=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("B02 - Blue", "10 m")
        col2.metric("B03 - Green", "10 m")
        col3.metric("B04 - Red", "10 m")

        st.write(
            "Image dimensions:",
            f"{red.shape[1]} × {red.shape[0]} pixels"
        )

    except Exception as e:

        st.error("Satellite imagery could not be loaded.")

        st.write(str(e))


# --------------------------------------------------
# LAND ANALYSIS
# --------------------------------------------------

elif page == "Land Analysis":

    st.header("🌱 Land Cover Analysis")

    st.write("Explore different land features around Agra.")

    try:

        with st.spinner("Analyzing satellite imagery..."):

            blue = load_band(
                "T44RKR_20261221T052239_B02_10m.jp2"
            )

            green = load_band(
                "T44RKR_20261221T052239_B03_10m.jp2"
            )

            red = load_band(
                "T44RKR_20261221T052239_B04_10m.jp2"
            )

            vegetation = green > red * 1.15

            water = blue > red * 1.15

            urban = (
                (red > green * 1.05) &
                (red > blue * 1.05)
            )

            land_map = np.zeros(
                (red.shape[0], red.shape[1], 3)
            )

            land_map[vegetation] = [0, 0.7, 0]

            land_map[water] = [0, 0.3, 1]

            land_map[urban] = [1, 0.4, 0]

            other = ~(vegetation | water | urban)

            land_map[other] = [0.6, 0.4, 0.2]

        st.subheader("Land Cover Classification Map")

        st.image(
            land_map,
            caption="Approximate Land Cover Map - Agra",
            use_container_width=True
        )

        st.markdown("""
        **Map Legend**

        🟠 Orange - Urban / Built-up

        🟢 Green - Vegetation

        🔵 Blue - Water

        🟤 Brown - Other / Bare Land
        """)

        st.caption(
            "This is an approximate RGB threshold-based classification."
        )

    except Exception as e:

        st.error("Land analysis could not be completed.")

        st.write(str(e))


# --------------------------------------------------
# CHANGE DETECTION
# --------------------------------------------------

elif page == "Change Detection":

    st.header("🌍 Environmental Change Detection")

    st.write(
        "Compare Sentinel-2 imagery of Agra across two dates."
    )

    try:

        with st.spinner("Comparing satellite images..."):

            # November 2025

            nov_blue = load_band(
                "T44RKR_20251129T053059_B02_10m.jp2"
            )

            nov_green = load_band(
                "T44RKR_20251129T053059_B03_10m.jp2"
            )

            nov_red = load_band(
                "T44RKR_20251129T053059_B04_10m.jp2"
            )

            # December 2026

            dec_blue = load_band(
                "T44RKR_20261221T052239_B02_10m.jp2"
            )

            dec_green = load_band(
                "T44RKR_20261221T052239_B03_10m.jp2"
            )

            dec_red = load_band(
                "T44RKR_20261221T052239_B04_10m.jp2"
            )

            nov_rgb = make_rgb(
                nov_red,
                nov_green,
                nov_blue
            )

            dec_rgb = make_rgb(
                dec_red,
                dec_green,
                dec_blue
            )

            difference = np.mean(
                np.abs(dec_rgb - nov_rgb),
                axis=2
            )

        st.success("Both satellite images loaded successfully!")

        st.subheader("Satellite Image Comparison")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                nov_rgb,
                caption="29 November 2025",
                use_container_width=True
            )

        with col2:

            st.image(
                dec_rgb,
                caption="21 December 2026",
                use_container_width=True
            )

        st.divider()

        st.subheader("🎨 Color-coded Difference Map")

        threshold = st.slider(
            "Change sensitivity",
            min_value=0.05,
            max_value=0.50,
            value=0.15,
            step=0.01
        )

        color_map = np.zeros(
            (difference.shape[0], difference.shape[1], 3)
        )

        low_change = difference <= threshold

        medium_change = (
            (difference > threshold) &
            (difference <= threshold * 2)
        )

        high_change = difference > threshold * 2

        color_map[low_change] = [0.15, 0.15, 0.15]

        color_map[medium_change] = [1.0, 0.8, 0.0]

        color_map[high_change] = [1.0, 0.1, 0.1]

        st.image(
            color_map,
            caption="Agra RGB Image Difference Map",
            use_container_width=True
        )

        st.markdown("""
        **Map Legend**

        ⬛ Dark - Low image difference

        🟡 Yellow - Moderate image difference

        🔴 Red - High image difference
        """)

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
            "Study Area",
            "Agra"
        )

        st.info("""
        This is exploratory RGB image-difference analysis,
        not verified land-use change detection.

        Clouds, shadows, seasonal variation, atmospheric
        conditions and image alignment can affect results.
        """)

    except Exception as e:

        st.error("Change detection could not be completed.")

        st.write(str(e))

        st.info(
            "Check whether all six JP2 files exist in data/Agra."
        )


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

    **Current Study Area:** Agra, Uttar Pradesh, India

    **Map Capability:** Global geographical location selection

    **Global Satellite:** Sentinel-2 imagery search
    """)

    st.divider()

    st.caption(
        "TerraVision - Exploring Environmental Changes "
        "Through Satellite Imagery"
    )