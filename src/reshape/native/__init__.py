"""Editing the feature history of a native CAD part towards a validated cold shape (report 43).

Mode 3 gives the cold geometry; this package looks for the smallest edit of the original part that
regenerates it: values of its numbers (L1), definitions of its features (L2), single faces (L3). It
knows no CAD system. A ``session`` gives it an open part (``reshape_adapters.nx_session`` for NX): a
history as records, trials of edits, the feet of points on faces."""
