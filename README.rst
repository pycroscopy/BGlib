BGlib
=====

.. image:: https://github.com/pycroscopy/BGlib/actions/workflows/build.yml/badge.svg?branch=main
    :target: https://github.com/pycroscopy/BGlib/actions/workflows/build.yml?query=branch%3Amain
    :alt: GitHub Actions

.. image:: https://img.shields.io/pypi/v/BGlib.svg
    :target: https://pypi.org/project/bglib/
    :alt: PyPI

.. image:: https://img.shields.io/pypi/l/BGlib.svg
    :target: https://pypi.org/project/bglib/
    :alt: License

.. image:: https://pepy.tech/badge/BGlib
    :target: https://pepy.tech/project/BGlib
    :alt: Downloads

.. image:: https://zenodo.org/badge/DOI/10.5281/zenodo.4542239.svg
   :target: https://doi.org/10.5281/zenodo.4542239
   :alt: DOI

Band Excitation (BE) and General Mode (G-Mode) Scanning Probe Microscopy (SPM) data format translation, analysis and visualization codes.

MCP Server
----------

BGlib now includes a small MCP server for exposing a focused set of BE tools over stdio.

Install with the optional MCP dependency:

.. code-block:: bash

    pip install -e .[mcp]

Start the server:

.. code-block:: bash

    bglib-mcp

Exposed tools:

* ``LabViewPatcher(h5_path, force_patch=False)``
* ``projectLoop(vdc, amp_vec, phase_vec)``
* ``calc_switching_coef_vec(loop_coef_vec, nuc_threshold)``
* ``calculate_loop_centroid(vdc, loop_vals)``
* ``get_rotation_matrix(theta)``

SHO and loop fitting with the sidpy fitter
------------------------------------------

``BGlib.be.analysis.sidpy_fitting`` fits band excitation data with the generic, parallel
least-squares fitter of sidpy (``sidpy.proc.fitter_refactor.SidpyFitterRefactor``). sidpy provides
the fitter. Everything that is specific to band excitation lives here: the SHO model, the
9-parameter loop model, their initial guesses, the default bounds, and the order of the loop that
the loop model needs.

.. code-block:: python

    from BGlib.be.analysis.sidpy_fitting import (
        fit_sho_response, project_piezoresponse_loop, align_loop_trace, fit_beps_loops,
    )

    sho = fit_sho_response(spectra, frequency)               # complex, last axis = frequency
    loop = project_piezoresponse_loop(dc, amplitude, phase)   # one pixel, one cycle
    dc_fit, loops_fit, roll = align_loop_trace(dc, loops)     # start at the maximum DC voltage
    fit = fit_beps_loops(loops_fit, dc_fit)

``align_loop_trace`` matters. The loop model fits ``coercive_left`` on the first half of the cycle
and ``coercive_right`` on the second half, so the cycle has to start at the maximum DC voltage.

BEPS MCP server
~~~~~~~~~~~~~~~

``BGlib.be.mcp_server_beps`` wraps the fits above in MCP tools and adds a workflow that runs the SHO
fit, the loop projection and the loop fit on a dataset in one call. Datasets are exchanged through
the dataset tools of the generic sidpy MCP server (``sidpy.proc.mcp_server``), which this server
exposes as well. It therefore needs a sidpy version that ships that module.

.. code-block:: bash

    pip install -e .[mcp]
    bglib-beps-mcp

A worked example is in ``examples/mcp/fit_beps_dataset_workflow.md``.
