from pathlib import Path
class Requirement:
    @staticmethod
    def parse(s):
        return s

def resource_filename(requirement, resource):
    roots = [Path.cwd(), Path('/mnt/data/build_libstempo313'), Path('/mnt/data/conda_extract/libstempo/lib/python3.12/site-packages')]
    for root in roots:
        candidate = root / resource
        if candidate.exists():
            return str(candidate)
    return str(roots[0] / resource)
