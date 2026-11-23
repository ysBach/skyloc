"""Physical and SPICE constants for asteroids and planets used by kete.

Attributes
----------
KETE_ASTEROIDS_PHYSICS : dict
    Physical and SPICE data for the major asteroids: the 5 asteroids whose
    masses kete uses as perturbers (Ceres, Pallas, Vesta, Hygiea,
    Interamnia).  Keys are
    SBDB number strings; values contain ``name``, ``spkid``, ``H``,
    ``G``, ``diameter`` (km), and ``p_V`` (geometric albedo).
KETE_PLANETS : dict
    Default SPICE target ID (``spice_target``) of each of the nine classical
    planets.
"""

# SBDB, as of 2025 Jun
KETE_ASTEROIDS_PHYSICS = {
    "1": {
        "name": "ceres",
        "spkid": 20_000_001,
        "H": 3.34,
        "G": 0.12,
        "diameter": 939.4,
        "p_V": 0.090,
    },
    "2": {
        "name": "pallas",
        "spkid": 20_000_002,
        "H": 4.11,
        "G": 0.11,
        "diameter": 513.0,
        "p_V": 0.155,
    },
    "4": {
        "name": "vesta",
        "spkid": 20_000_004,
        "H": 3.25,
        "G": 0.32,
        "diameter": 522.77,
        "p_V": 0.4228,
    },
    "10": {
        "name": "hygiea",
        "spkid": 20_000_010,
        "H": 5.65,
        "G": 0.15,
        "diameter": 407.12,
        "p_V": 0.0717,
    },
    "704": {
        "name": "interamnia",
        "spkid": 20_000_704,
        "H": 6.34,
        "G": -0.02,
        "diameter": 306.313,
        "p_V": 0.078,
    },
}

# Default SPICE targets of the planets. The loaded planet kernels have Mercury,
# Venus, and Earth (199, 299, 399), but only the barycenters (4-9) of Mars to
# Pluto.
KETE_PLANETS = {
    "mercury": {"spice_target": "199"},
    "venus": {"spice_target": "299"},
    "earth": {"spice_target": "399"},
    "mars": {"spice_target": "4"},
    "jupiter": {"spice_target": "5"},
    "saturn": {"spice_target": "6"},
    "uranus": {"spice_target": "7"},
    "neptune": {"spice_target": "8"},
    "pluto": {"spice_target": "9"},
}
