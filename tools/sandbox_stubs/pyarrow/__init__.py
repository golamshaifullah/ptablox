class Table:
    @staticmethod
    def from_pydict(*args, **kwargs):
        return Table()
class _Feather:
    def write_feather(self, *args, **kwargs):
        raise RuntimeError('pyarrow stub: feather writing unavailable')
    def read_feather(self, *args, **kwargs):
        raise RuntimeError('pyarrow stub: feather reading unavailable')
feather = _Feather()
