class Ecliptic:
    def __init__(self, lon, lat):
        self.lon=lon; self.lat=lat
class Equatorial:
    def __init__(self, ecliptic, epoch='2000'):
        # Stub adequate for scalar bookkeeping in sandbox tests; not for astrometry.
        self.ra = getattr(ecliptic, 'lon', 0.0)
        self.dec = getattr(ecliptic, 'lat', 0.0)
