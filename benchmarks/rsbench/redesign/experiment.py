"""Segmentation methods under test (benchmark side): ``partition`` (Phase 2b)."""

from __future__ import annotations


def proposal(table, tol: float):
    """Proposal regions and edge evidence from the topology stage (``recon.topology``)."""
    from reshape.recon.topology import extract

    topo = extract(table, tol_mm=tol)
    return topo.regions, topo.strength


def segment_case(method: str, c, tc):
    from reshape.recon.meshgraph import build_edge_table
    from rsbench.redesign.partition import partition

    tol, cap = tc.surface_budget_mm, 2.0 * c.sagitta_mm + 1e-4
    table = build_edge_table(c.V, c.T)
    regions, strength = proposal(table, tol)
    part, info = partition(table, tol, cap, regions, strength, deadline_s=400.0,
                           quantisation_mm=c.quantisation_mm)
    labels, kinds, _fits = part.labels_and_fits()
    info = {k: v for k, v in info.items() if k != "energy"}
    return labels, kinds, info
