"""Plotting utilities for PTABlox run monitoring and publication figures."""

from .plots import (
    PlotData,
    load_plot_data,
    make_all_plots,
    plot_logpost_trace,
    plot_parameter_traces,
    plot_posterior_marginals,
    plot_corner_matrix,
    plot_acceptance_by_move,
    plot_ess_by_parameter,
    simple_ess,
)

__all__ = [
    "PlotData",
    "load_plot_data",
    "make_all_plots",
    "plot_logpost_trace",
    "plot_parameter_traces",
    "plot_posterior_marginals",
    "plot_corner_matrix",
    "plot_acceptance_by_move",
    "plot_ess_by_parameter",
    "simple_ess",
]
# v0.8.0 public helpers
from .plots import display_names, plot_trace_pages
__all__.extend(["display_names", "plot_trace_pages"])
