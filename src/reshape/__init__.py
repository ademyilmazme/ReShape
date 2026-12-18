"""ReShape: mesh-to-CAD and CAD-morphing on OpenCascade.

The library never prints and never attaches log handlers; it only adds a ``NullHandler`` to
the ``reshape`` logger. Public entry points: ``reshape.api`` and the ``reshape`` command line.
"""

import logging

__version__ = "1.4.0"

logging.getLogger("reshape").addHandler(logging.NullHandler())
