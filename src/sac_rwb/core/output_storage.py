"""Compress an enabled legacy SUMO dump without changing simulation options."""
from pathlib import Path
import xml.etree.ElementTree as ET


def compressed_dump_options(config):
    config = Path(config)
    # Synthetic environments and generated P5 scenes need no output override.
    if not config.is_file():
        return {}
    node = ET.parse(str(config)).find('./output/netstate-dump')
    if node is None:
        return {}
    value = node.get('value', '')
    if not value or value in ('-', 'stdout', 'stderr', 'NUL', '/dev/null') or value.endswith('.gz'):
        return {}
    target = Path(value)
    if not target.is_absolute():
        target = config.resolve().parent / target
    return {'netstate-dump': str(target) + '.gz'}
