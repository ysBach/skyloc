"""Physical and unit-conversion constants used by Skyloc.

The names record the standard or ephemeris model that defines each value.
Values are stored in SI units where applicable; kilometre astronomical-unit
values are derived from their metre counterparts.
"""

__all__ = [
    "AU_M_IAU2012",
    "AU_KM_IAU2012",
    "AU_M_SPICE",
    "AU_KM_SPICE",
    "S_PER_DAY",
    "C_MPS",
    "L_SUN_NOMINAL_W_IAU2015",
    "GM_SUN_DE440",
]

# IAU 2012 Resolution B2: exact astronomical unit.
AU_M_IAU2012 = 149_597_870_700.0
AU_KM_IAU2012 = AU_M_IAU2012 / 1_000.0

# Historical SPICE/NAIF astronomical unit used by DE405-era kernels.
AU_M_SPICE = 149_597_870_691.0
AU_KM_SPICE = AU_M_SPICE / 1_000.0

# Exact SI definitions.
S_PER_DAY = 86_400.0
C_MPS = 299_792_458.0

# IAU 2015 Resolution B3 nominal solar luminosity.
L_SUN_NOMINAL_W_IAU2015 = 3.828e26

# Solar gravitational parameter used by the DE440 ephemeris.
GM_SUN_DE440 = 1.32712440041e20
