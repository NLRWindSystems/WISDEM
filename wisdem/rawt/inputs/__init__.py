"""Readers of turbine files."""

from .common import load, merge
from .raft import from_raft
from .windio import from_windio


def read(source, options=None, **settings):
    """Read a turbine from a windIO or RAFT file.

    Parameters
    ----------
    source : str, Path or dict
        the file, or its content
    options : str, Path or dict, optional
        values that the format of the file lacks, or that replace those of the file: site, cases, frequencies, rna, tower,
        monopile, platform.  See the README.
    settings
        n_sections: number of blade sections.  By default 30, or the number in a RAFT file.

    Returns
    -------
    turbine : rawt.Turbine
    """
    data, name = load(source)
    options = load(options)[0] if options is not None else {}
    if "components" in data:
        kind, reader = "windIO", from_windio
    elif "platform" in data or ("turbine" in data and "tower" in data["turbine"]):
        kind, reader = "RAFT", from_raft
    else:
        raise ValueError("{} is neither a windIO nor a RAFT file: it has no 'components', 'platform' or 'turbine'".format(name))
    turbine = reader(data, options, **settings)
    turbine.source = "{} file {}".format(kind, name)
    return merge(turbine, options)
