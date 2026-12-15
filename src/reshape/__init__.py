"""ReShape: mesh-to-CAD and CAD-morphing on OpenCascade.

The library never prints and never attaches log handlers; it only adds a ``NullHandler`` to
the ``reshape`` logger. Public entry points: ``reshape.api`` and the ``reshape`` command line.
"""

import logging

__version__ = "0.1.0.dev0"

logging.getLogger("reshape").addHandler(logging.NullHandler())
