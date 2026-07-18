"""
Plant Biodiversity Patterns in Nigeria Using GBIF Occurrence Records

Author : Alhassan Habibu
Description:
    This script cleans, analyses and visualizes GBIF plant
    occurrence records across Nigeria.

Workflow

1. Load data
2. Clean records
3. Spatially assign records to states
4. Analyse biodiversity patterns
5. Produce figures
6. Export cleaned dataset

"""

# IMPORTING REQUIRED LIBRARIES

from pathlib import Path
import re

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

from matplotlib.ticker import ScalarFormatter

# SETTING PROJECT DIRECTORIES

PROJECT_DIR = Path.cwd()

DATA_DIR = PROJECT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

GEOSPATIAL_DIR = PROJECT_DIR / "Geospatial"

FIGURES_DIR = PROJECT_DIR / "figures"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# LOADING DATASETS

gbif_records = pd.read_csv(RAW_DATA_DIR / "plantae_ngn.csv",sep='\t',low_memory=False)

nigeria_states = gpd.read_file(GEOSPATIAL_DIR / "grid3_nga_boundary_vaccstates.shp")

# SELECTING RELEVANT COLUMNS FROM GBIF RECORDS DATA

plant_records = gbif_records[
    [
        "gbifID",
        "stateProvince",
        "decimalLatitude",
        "decimalLongitude",
        "eventDate",
        "year",
        "scientificName",
        "species",
        "genus",
        "family",
        "order",
    ]
].copy()

# REMOVING RECORDS WITH INVALID AND IMPOSSIBLE COORDINATES

# Nigeria approximately spans:
# Latitude  : 4°N – 14°N
# Longitude : 2°E – 15°E

valid_coordinate_mask = (plant_records["decimalLatitude"].between(4, 14)& plant_records["decimalLongitude"].between(2, 15))

plant_records = plant_records.loc[valid_coordinate_mask].copy()

# STANDARDIZING STATE NAMES

NIGERIAN_STATES = [
    "abia","adamawa","akwa ibom","anambra","bauchi",
    "bayelsa","benue","borno","cross river","delta",
    "ebonyi","edo","ekiti","enugu","gombe","imo",
    "jigawa","kaduna","kano","katsina","kebbi",
    "kogi","kwara","lagos","nasarawa","niger",
    "ogun","ondo","osun","oyo","plateau",
    "rivers","sokoto","taraba","yobe","zamfara",
    "fct"
]

def standardize_state_name(state_name):
    """
    Extract recognizable Nigerian state names from the
    GBIF 'stateProvince' field.
    """

    if pd.isna(state_name):
        return np.nan

    state_name = state_name.lower()
    for state in NIGERIAN_STATES:
        if state in state_name:
            return state.title()

    return np.nan


plant_records["state"] = (plant_records["stateProvince"].str.replace(pat={'.':'',',':'','/':' '}).apply(standardize_state_name))

# CREATING A GEODATAFRAME OF PLANT OCCURENCES

plant_occurrences_gdf = gpd.GeoDataFrame(plant_records,geometry=gpd.points_from_xy(
        plant_records["decimalLongitude"],
        plant_records["decimalLatitude"]
    ),crs="EPSG:4326"
)

# SPATIALLY ASSIGNING EACH RECORD TO A NIGERIAN STATE

state_occurrences = gpd.sjoin(plant_occurrences_gdf,nigeria_states[
        [
            "statename",
            "geozone",
            "geometry"
        ]
    ],how="left",predicate="within"
)

# FILLING MISSING SPECIES NAMES

def extract_species_name(scientific_name):
    """
    Extract genus and species from scientific names.
    Example: Mangifera indica L. -> Mangifera indica
    """

    if pd.isna(scientific_name):
        return np.nan
    match = re.match(r"^[A-Z][a-z-]+\s[a-z-]+", scientific_name)
    if match:
        return match.group()
    return np.nan

missing_species = state_occurrences["species"].isna()

state_occurrences.loc[missing_species,"species"] = (state_occurrences.loc[missing_species,"scientificName"].apply(extract_species_name))

# EXPORTING CLEANED DATASET

state_occurrences.to_csv(PROCESSED_DATA_DIR / "cleaned_occurrence_records.csv",index=False)

print("Data cleaning completed successfully.")
print(f"Records retained : {len(state_occurrences):,}")
print(f"Output saved to  : {PROCESSED_DATA_DIR}")

# DATASET OVERVIEW

print("DATASET OVERVIEW")

print(f"Total occurrence records : {len(state_occurrences):,}")
print(f"Unique species           : {state_occurrences['species'].nunique():,}")
print(f"Unique genera            : {state_occurrences['genus'].nunique():,}")
print(f"Unique families          : {state_occurrences['family'].nunique():,}")
print(f"Unique orders            : {state_occurrences['order'].nunique():,}")

# TEMPORAL DISTRIBUTION OF OCCURRENCE RECORDS

yearly_occurrences = (state_occurrences["year"].value_counts().sort_index())

plt.figure(figsize=(10, 5))

plt.plot(yearly_occurrences.index,yearly_occurrences.values,linewidth=2)
plt.title("Annual Plant Occurrence Records in Nigeria")
plt.xlabel("Year")
plt.ylabel("Number of Records")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "Figure_01_annual_occurrence_records.png",dpi=300,bbox_inches="tight")

plt.show()

# TEMPORAL DISTRIBUTION USING (LOG SCALE)

plt.figure(figsize=(10, 5))

plt.plot(yearly_occurrences.index,yearly_occurrences.values,linewidth=2)

plt.yscale("log")
plt.gca().yaxis.set_major_formatter(ScalarFormatter())
plt.title("Annual Plant Occurrence Records in Nigeria (Log Scale)")
plt.xlabel("Year")
plt.ylabel("Number of Records (Log Scale)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "Figure_02_annual_occurrence_records_log_scale.png",dpi=300,bbox_inches="tight")

plt.show()

# TAXONOMIC COMPOSITION

family_occurrences = (state_occurrences["family"].value_counts().head(5))

genus_occurrences = (state_occurrences["genus"].value_counts().head(5))

order_occurrences = (state_occurrences["order"].value_counts().head(5))

species_occurrences = (state_occurrences["species"].value_counts().head(5))

# Top 5 Families

plt.figure(figsize=(8, 5))

family_occurrences.sort_values().plot(kind="barh")

plt.title("Top 5 Plant Families")
plt.xlabel("Occurrence Records")
plt.ylabel("Family")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "Figure_03_top_families.png",dpi=300,bbox_inches="tight")

plt.show()

# Top 5 Genera
plt.figure(figsize=(8, 5))

genus_occurrences.sort_values().plot(kind="barh")

plt.title("Top 5 Plant Genera")
plt.xlabel("Occurrence Records")
plt.ylabel("Genus")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "Figure_04_top_genera.png",dpi=300,bbox_inches="tight")

plt.show()

# Top 5 Orders

plt.figure(figsize=(8, 5))

order_occurrences.sort_values().plot(kind="barh")

plt.title("Top 5 Plant Orders")
plt.xlabel("Occurrence Records")
plt.ylabel("Order")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "Figure_05_top_orders.png",dpi=300,bbox_inches="tight")

plt.show()

# Top 5 Species

plt.figure(figsize=(8, 5))

species_occurrences.sort_values().plot(kind="barh")

plt.title("Top 5 Plant Species")
plt.xlabel("Occurrence Records")
plt.ylabel("Species")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "Figure_06_top_species.png",dpi=300,bbox_inches="tight")

plt.show()

# OCCURRENCE RECORDS BY STATE

state_occurrence_count = (state_occurrences.groupby("statename").size().sort_values(ascending=False))

top_state_occurrences = state_occurrence_count.head(10)

plt.figure(figsize=(10, 6))

top_state_occurrences.sort_values().plot(kind="barh")

plt.title("Top 10 States by Plant Occurrence Records")
plt.xlabel("Occurrence Records")
plt.ylabel("State")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "Figure_07_occurrence_records_by_state.png",dpi=300,bbox_inches="tight")

plt.show()

# SPECIES RICHNESS BY STATE

state_species_richness = (state_occurrences.groupby("statename")["species"].nunique().sort_values(ascending=False))

top_state_richness = state_species_richness.head(10)

plt.figure(figsize=(10, 6))

top_state_richness.sort_values().plot(kind="barh")

plt.title("Top 10 States by Plant Species Richness")
plt.xlabel("Number of Species")
plt.ylabel("State")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "Figure_08_species_richness_by_state.png",dpi=300,bbox_inches="tight")

plt.show()

# OCCURRENCE RECORDS VS SPECIES RICHNESS

state_summary = pd.concat(
    [
        state_occurrence_count.rename("Occurrences"),
        state_species_richness.rename("Species_Richness"),
    ],
    axis=1
)

plt.figure(figsize=(8, 6))

plt.scatter(state_summary["Occurrences"],state_summary["Species_Richness"],s=60)

for state, row in state_summary.iterrows():
    plt.text(
        row["Occurrences"],
        row["Species_Richness"],
        state,
        fontsize=8
    )

plt.title("Occurrence Records vs Species Richness")
plt.xlabel("Occurrence Records")
plt.ylabel("Species Richness")

plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "Figure_09_occurrences_vs_species_richness.png",dpi=300,bbox_inches="tight")

plt.show()

# CHOROPLETH MAP OF SPECIES RICHNESS

species_richness_map = nigeria_states.merge(
    state_species_richness.rename("Species_Richness"),
    left_on="statename",
    right_index=True,
    how="left"
)

fig, ax = plt.subplots(figsize=(9, 9))

species_richness_map.plot(
    column="Species_Richness",
    cmap="YlGn",
    legend=True,
    scheme="Quantiles",
    edgecolor="black",
    linewidth=0.4,
    missing_kwds={
        "color": "lightgrey",
        "label": "No records"
    },
    ax=ax
)

ax.set_title("Plant Species Richness Across Nigerian States",fontsize=14)

ax.set_axis_off()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "Figure_10_species_richness_map.png",dpi=300,bbox_inches="tight")

plt.show()

# SPECIES RICHNESS BY GEOPOLITICAL ZONE

zone_species_richness = (
    state_occurrences.groupby("geozone")["species"].nunique().sort_values(ascending=False))

plt.figure(figsize=(8, 5))

zone_species_richness.plot(kind="bar")

plt.title("Plant Species Richness by Geopolitical Zone")
plt.xlabel("Geopolitical Zone")
plt.ylabel("Number of Species")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "Figure_11_species_richness_by_geopolitical_zone.png",dpi=300,bbox_inches="tight")

plt.show()

# ANALYSIS COMPLETE

print("Analysis completed successfully.")
print(f"Figures saved to : {FIGURES_DIR}")
print(f"Processed data   : {PROCESSED_DATA_DIR}")
