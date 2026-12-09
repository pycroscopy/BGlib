"""
MCP server for SHO and hysteresis-loop fitting of band excitation (BEPS) data.

The fitting itself is in ``BGlib.be.analysis.sidpy_fitting``.  This module wraps
it in MCP tools so that an LLM client can fit BEPS data without re-implementing
the fitting logic, and adds workflows that run the SHO fit, the loop projection
and the loop fit on a dataset in one call.

Datasets are exchanged through the in-memory dataset registry of the generic
sidpy MCP server (``sidpy.proc.mcp_server``).  The server created here exposes
the sidpy dataset tools next to the BEPS tools, so one server is enough for a
complete analysis.  This needs a sidpy version that ships
``sidpy.proc.mcp_server``.

The MCP runtime is optional.  Importing this module does not require ``mcp``,
but running the server does.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

try:
    from sidpy.proc.mcp_server import (
        DATASET_REGISTRY,
        FastMCP,
        _get_dataset,
        add_metadata,
        create_dataset,
        get_dataset,
        list_datasets,
        register_dataset_tools,
        register_external_dataset,
        register_external_dataset_from_file,
        remove_dataset,
        rename_dimension,
        update_dimension,
    )
except ImportError as exc:  # pragma: no cover - depends on the installed sidpy
    raise ImportError(
        "BGlib.be.mcp_server_beps needs the generic dataset tools in "
        "sidpy.proc.mcp_server, which this sidpy installation does not have. "
        "Upgrade sidpy. The fitting functions in BGlib.be.analysis.sidpy_fitting "
        "work without it."
    ) from exc

from .analysis.sidpy_fitting import (
    LOOP_PARAMETER_LABELS,
    SHO_PARAMETER_LABELS,
    SHO_fit_flattened,
    _branch_r2_scores,
    _parameter_stats_summary,
    _r2_score,
    align_loop_trace,
    fit_beps_loops,
    fit_sho_response,
    generate_guess,
    loop_fit_function,
    project_piezoresponse_loop,
    sho_guess_fn,
)

SERVER_NAME = "bglib-beps-fitting"

WORKFLOW_EXAMPLES: Dict[str, list[Dict[str, Any]]] = {
    "analysis": [
        {
            "name": "fit_beps_dataset",
            "goal": (
                "Read a BEPS HDF5/NSID file with the SciFiReaders MCP server, "
                "then run one BGlib workflow tool that fits SHO over the full DC "
                "sweep for one selected cycle only, derives the loop input by "
                "projecting the fitted SHO amplitude and phase with BGlib "
                "projectLoop, and saves both fit-parameter maps as sidpy.Datasets."
            ),
            "inputs": {
                "file_path": "/path/to/PTO_5x5.h5",
                "channel_name": "Channel_000",
                "sho_cycle_index": 1,
                "use_kmeans": False,
                "n_clusters": 4,
                "scifireaders_return_mode": "data",
                "beps_dataset_name": "beps_fit_parameters",
                "sho_dataset_name": "sho_fit_parameters",
            },
            "setup": [
                {
                    "kind": "mcp",
                    "server": "scifireaders",
                    "tool": "read_scifireaders_file",
                    "arguments": {
                        "file_path": "{{file_path}}",
                        "return_mode": "{{scifireaders_return_mode}}",
                    },
                    "notes": (
                        "Read the file with the SciFiReaders MCP server so the file "
                        "never needs to be handled directly in Python."
                    ),
                },
            ],
            "steps": [
                {
                    "tool": "fit_beps_dataset_workflow_tool",
                    "arguments": {
                        "source_file_path": "{{file_path}}",
                        "channel_name": "{{channel_name}}",
                        "dataset_name": "{{file_path}}",
                        "cycle_index": "{{sho_cycle_index}}",
                        "use_kmeans": "{{use_kmeans}}",
                        "n_clusters": "{{n_clusters}}",
                        "return_cov": False,
                        "loss": "linear",
                        "sho_dataset_name": "{{sho_dataset_name}}",
                        "beps_dataset_name": "{{beps_dataset_name}}",
                    },
                    "assign": "workflow_result",
                    "notes": (
                        "Run the full fit workflow in one BGlib MCP call after "
                        "the SciFiReaders read step."
                    ),
                },
            ],
        }
    ]
}


def _build_workflow_registry(include_internal: bool = False) -> Dict[str, Dict[str, Any]]:
    """Build a registry of named workflow examples."""
    del include_internal

    registry: Dict[str, Dict[str, Any]] = {}
    for group, workflows in WORKFLOW_EXAMPLES.items():
        for item in workflows:
            base_name = str(item.get("name", "")).strip()
            if not base_name:
                continue

            full_name = f"{group}.{base_name}"
            suffix = 2
            while full_name in registry:
                full_name = f"{group}.{base_name}_{suffix}"
                suffix += 1

            registry[full_name] = {
                "name": full_name,
                "group": group,
                "base_name": base_name,
                "goal": item.get("goal", ""),
                "inputs": item.get("inputs", {}),
                "setup": item.get("setup", []),
                "steps": item.get("steps", []),
            }
    return registry


def get_workflow_examples(include_internal: bool = False) -> Dict[str, Any]:
    """Return grouped workflow examples for MCP clients and LLM planners."""
    registry = _build_workflow_registry(include_internal=include_internal)
    grouped: Dict[str, list[Dict[str, Any]]] = {}
    for workflow in registry.values():
        grouped.setdefault(workflow["group"], []).append(workflow)
    return {"server": SERVER_NAME, "workflows": grouped}


def list_named_workflows(include_internal: bool = False) -> list[Dict[str, Any]]:
    """Return a compact list of named workflow examples."""
    registry = _build_workflow_registry(include_internal=include_internal)
    return [
        {
            "name": wf["name"],
            "group": wf["group"],
            "goal": wf["goal"],
            "input_names": sorted(wf.get("inputs", {}).keys()),
            "step_count": len(wf["steps"]),
        }
        for wf in registry.values()
    ]


def get_named_workflow(name: str, include_internal: bool = False) -> Dict[str, Any]:
    """Return one workflow by unique name or by unique base name."""
    registry = _build_workflow_registry(include_internal=include_internal)
    if name in registry:
        return registry[name]

    matches = [wf for wf in registry.values() if wf["base_name"] == name]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = sorted(wf["name"] for wf in matches)
        raise ValueError(f"Workflow name {name!r} is ambiguous. Use one of: {names}")
    raise ValueError(f"Workflow {name!r} was not found.")


def derive_loop_input_from_sho_result(sho_dataset_id: str) -> Dict[str, Any]:
    """Derive the BEPS loop input from a saved SHO fit dataset."""
    sho_dataset = _get_dataset(sho_dataset_id)
    metadata = dict(sho_dataset.metadata)
    source_dataset_id = metadata.get("source_dataset_id")
    source_slice = metadata.get("source_slice", {})
    if not source_dataset_id:
        raise ValueError("The SHO result dataset is missing source_dataset_id metadata.")

    source_dataset = _get_dataset(str(source_dataset_id))
    cycle_index = int(source_slice.get("cycle_index"))
    if sho_dataset.ndim < 4:
        raise ValueError("The SHO result dataset must include a DC axis and fit-parameter axis.")
    if source_dataset.ndim < 5:
        raise ValueError(
            "The source dataset must have at least five dimensions to derive a BEPS loop slice."
        )

    if sho_dataset.shape[-1] < 1:
        raise ValueError("The SHO result dataset must contain at least one fit parameter.")

    if sho_dataset.shape[-1] < 4:
        raise ValueError("The SHO result dataset must include amplitude and phase fit parameters.")

    dc_voltage = np.asarray(source_dataset._axes[3].values)
    sho_array = np.asarray(sho_dataset)
    sho_amplitude = np.asarray(sho_array[..., 0], dtype=float)
    sho_phase = np.asarray(sho_array[..., 3], dtype=float)

    projected = np.zeros(sho_amplitude.shape[:2] + (dc_voltage.size,), dtype=float)
    rotation = np.zeros(sho_amplitude.shape[:2] + (2,), dtype=float)
    centroid = np.zeros(sho_amplitude.shape[:2] + (2,), dtype=float)
    geometric_area = np.zeros(sho_amplitude.shape[:2], dtype=float)
    for row in range(sho_amplitude.shape[0]):
        for col in range(sho_amplitude.shape[1]):
            projection = project_piezoresponse_loop(
                dc_voltage,
                sho_amplitude[row, col],
                sho_phase[row, col],
            )
            projected[row, col] = np.asarray(projection["Projected Loop"], dtype=float)
            rotation[row, col] = np.asarray(projection["Rotation Matrix"], dtype=float)
            centroid[row, col] = np.asarray(projection["Centroid"], dtype=float)
            geometric_area[row, col] = float(projection["Geometric Area"])

    # Rotate the loop into the order the loop model expects: it starts at the
    # maximum DC voltage, so the first half is the decreasing branch and the
    # second half the increasing branch.
    dc_voltage, projected, roll_steps = align_loop_trace(dc_voltage, projected)
    projected = projected * 1e3

    return {
        "source_dataset_id": source_dataset_id,
        "source_slice": {
            "cycle_index": cycle_index,
            "loop_roll_steps": roll_steps,
            "signal": "projected_piezoresponse",
            "projection_tool": "BGlib.projectLoop",
        },
        "beps_data": projected.tolist(),
        "dc_voltage": dc_voltage.tolist(),
        "projected_loop": projected.tolist(),
        "projection": {
            "rotation_matrix": rotation.tolist(),
            "centroid": centroid.tolist(),
            "geometric_area": geometric_area.tolist(),
        },
    }


def fit_sho_response_from_dataset(
    dataset_id: str,
    *,
    dc_index: int,
    cycle_index: int,
    use_kmeans: bool = False,
    n_clusters: int = 10,
    return_cov: bool = False,
    loss: str = "linear",
    f_scale: float = 1.0,
    lower_bounds: Optional[Sequence[float]] = None,
    upper_bounds: Optional[Sequence[float]] = None,
    chunks: Any = "auto",
    dataset_name: str = "sho_response_data",
) -> Dict[str, Any]:
    """Fit SHO response directly from a registered dataset using axis indices."""
    dataset = _get_dataset(dataset_id)
    if dataset.ndim < 5:
        raise ValueError("The source dataset must have at least five dimensions for SHO fitting.")
    return fit_sho_response(
        np.real(np.asarray(dataset[:, :, :, dc_index, cycle_index])),
        np.asarray(dataset._axes[2].values),
        imag_data=np.imag(np.asarray(dataset[:, :, :, dc_index, cycle_index])),
        use_kmeans=use_kmeans,
        n_clusters=n_clusters,
        return_cov=return_cov,
        loss=loss,
        f_scale=f_scale,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        chunks=chunks,
        dataset_name=dataset_name,
    )


def fit_sho_response_over_dc_from_dataset(
    dataset_id: str,
    *,
    cycle_index: int,
    use_kmeans: bool = False,
    n_clusters: int = 10,
    return_cov: bool = False,
    loss: str = "linear",
    f_scale: float = 1.0,
    lower_bounds: Optional[Sequence[float]] = None,
    upper_bounds: Optional[Sequence[float]] = None,
    chunks: Any = "auto",
    dataset_name: str = "sho_response_dc_data",
) -> Dict[str, Any]:
    """Fit SHO response over the full DC sweep for one cycle."""
    dataset = _get_dataset(dataset_id)
    if dataset.ndim < 5:
        raise ValueError("The source dataset must have at least five dimensions for SHO fitting.")

    complex_array = np.asarray(dataset[:, :, :, :, cycle_index])
    complex_array = np.transpose(complex_array, (0, 1, 3, 2))
    return fit_sho_response(
        np.real(complex_array),
        np.asarray(dataset._axes[2].values),
        imag_data=np.imag(complex_array),
        use_kmeans=use_kmeans,
        n_clusters=n_clusters,
        return_cov=return_cov,
        loss=loss,
        f_scale=f_scale,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        chunks=chunks,
        dataset_name=dataset_name,
    )


def fit_beps_loops_from_dataset(
    dataset_id: str,
    *,
    frequency_index: int,
    cycle_index: int,
    use_kmeans: bool = False,
    n_clusters: int = 6,
    return_cov: bool = False,
    loss: str = "linear",
    f_scale: float = 1.0,
    lower_bounds: Optional[Sequence[float]] = None,
    upper_bounds: Optional[Sequence[float]] = None,
    chunks: Any = "auto",
    dataset_name: str = "beps_loop_data",
) -> Dict[str, Any]:
    """Fit BEPS loops directly from a registered dataset using axis indices."""
    dataset = _get_dataset(dataset_id)
    if dataset.ndim < 5:
        raise ValueError("The source dataset must have at least five dimensions for BEPS fitting.")
    return fit_beps_loops(
        np.real(np.asarray(dataset[:, :, frequency_index, :, cycle_index])),
        np.asarray(dataset._axes[3].values),
        use_kmeans=use_kmeans,
        n_clusters=n_clusters,
        return_cov=return_cov,
        loss=loss,
        f_scale=f_scale,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        chunks=chunks,
        dataset_name=dataset_name,
    )


def _fit_parameter_dataset(
    parameters: Sequence[Any],
    *,
    dataset_name: str,
    x_values: Sequence[Any],
    y_values: Sequence[Any],
    dc_values: Optional[Sequence[Any]] = None,
    parameter_labels: Sequence[str],
    fit_kind: str,
    source_dataset: str,
    source_dataset_id: str,
    source_slice: Dict[str, Any],
    fit_quality: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Store a fit-parameter map with preserved X/Y axes and workflow metadata."""
    params = np.asarray(parameters)
    x_axis = np.asarray(x_values).tolist()
    y_axis = np.asarray(y_values).tolist()
    dims = [
        {
            "axis": 0,
            "name": "X",
            "quantity": "X",
            "units": "m",
            "dimension_type": "spatial",
            "values": x_axis,
        },
        {
            "axis": 1,
            "name": "Y",
            "quantity": "Y",
            "units": "m",
            "dimension_type": "spatial",
            "values": y_axis,
        },
    ]
    if params.ndim == 4:
        if dc_values is None:
            raise ValueError("dc_values are required when storing a 4D fit-parameter dataset.")
        dims.append(
            {
                "axis": 2,
                "name": "DC Offset",
                "quantity": "DC Offset",
                "units": "Volts",
                "dimension_type": "spectral",
                "values": np.asarray(dc_values).tolist(),
            }
        )
        dims.append(
            {
                "axis": 3,
                "name": "fit_parameter",
                "quantity": "fit_parameter",
                "units": "index",
                "dimension_type": "spectral",
                "values": list(range(params.shape[-1])),
            }
        )
    else:
        dims.append(
            {
                "axis": 2,
                "name": "fit_parameter",
                "quantity": "fit_parameter",
                "units": "index",
                "dimension_type": "spectral",
                "values": list(range(params.shape[-1])),
            }
        )
    metadata: Dict[str, Any] = {
        "fit_kind": fit_kind,
        "parameter_labels": list(parameter_labels),
        "source_dataset": source_dataset,
        "source_dataset_id": source_dataset_id,
        "source_slice": dict(source_slice),
    }
    if fit_quality is not None:
        metadata["fit_quality"] = dict(fit_quality)
    return create_dataset(
        params,
        dataset_name=dataset_name,
        quantity="fit_parameter",
        units="a.u.",
        dimensions=dims,
        metadata=metadata,
    )


def fit_beps_dataset_from_reader_payload(
    reader_payload: Dict[str, Any],
    *,
    channel_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    sho_dc_index: int,
    sho_cycle_index: int,
    beps_frequency_index: int,
    beps_cycle_index: int,
    use_kmeans: bool = False,
    n_clusters: int = 6,
    return_cov: bool = False,
    loss: str = "linear",
    f_scale: float = 1.0,
    sho_lower_bounds: Optional[Sequence[float]] = None,
    sho_upper_bounds: Optional[Sequence[float]] = None,
    loop_lower_bounds: Optional[Sequence[float]] = None,
    loop_upper_bounds: Optional[Sequence[float]] = None,
    source_dataset_id: Optional[str] = None,
    sho_dataset_name: str = "sho_fit_parameters",
    beps_dataset_name: str = "beps_fit_parameters",
) -> Dict[str, Any]:
    """Run the BEPS workflow from a SciFiReaders payload in one tool chain."""
    registered = register_external_dataset(
        reader_payload,
        channel_name=channel_name,
        dataset_name=dataset_name,
        dataset_id=source_dataset_id,
    )
    source_dataset_id = registered["dataset_id"]
    source_dataset_title = registered.get("title", dataset_name or "sidpy_dataset")

    sho_result = fit_sho_response_over_dc_from_dataset(
        source_dataset_id,
        cycle_index=sho_cycle_index,
        use_kmeans=use_kmeans,
        n_clusters=n_clusters,
        return_cov=return_cov,
        loss=loss,
        f_scale=f_scale,
        lower_bounds=sho_lower_bounds,
        upper_bounds=sho_upper_bounds,
        dataset_name=sho_dataset_name,
    )
    sho_params = np.asarray(sho_result["parameters"])
    source_dataset = _get_dataset(source_dataset_id)
    sho_data = np.asarray(source_dataset[:, :, :, :, sho_cycle_index])
    sho_data = np.transpose(sho_data, (0, 1, 3, 2))
    sho_axis = np.asarray(source_dataset._axes[2].values)
    sho_pred_flat = []
    sho_true_flat = []
    sho_amp_true = []
    sho_amp_pred = []
    for row in range(sho_data.shape[0]):
        for col in range(sho_data.shape[1]):
            for dc_index in range(sho_data.shape[2]):
                pred_flat = SHO_fit_flattened(sho_axis, *sho_params[row, col, dc_index])
                true_flat = np.hstack(
                    [sho_data[row, col, dc_index].real, sho_data[row, col, dc_index].imag]
                )
                sho_pred_flat.append(pred_flat)
                sho_true_flat.append(true_flat)
                pred_complex = pred_flat[: len(sho_axis)] + 1j * pred_flat[len(sho_axis) :]
                sho_amp_true.append(np.abs(sho_data[row, col, dc_index]))
                sho_amp_pred.append(np.abs(pred_complex))
    sho_pred_flat = np.asarray(sho_pred_flat)
    sho_true_flat = np.asarray(sho_true_flat)
    sho_amp_true = np.asarray(sho_amp_true)
    sho_amp_pred = np.asarray(sho_amp_pred)
    sho_quality = {
        "overall_r2": _r2_score(sho_true_flat, sho_pred_flat),
        "amplitude_overall_r2": _r2_score(sho_amp_true, sho_amp_pred),
    }
    sho_dataset = _fit_parameter_dataset(
        sho_params,
        dataset_name=sho_dataset_name,
        x_values=source_dataset._axes[0].values,
        y_values=source_dataset._axes[1].values,
        dc_values=source_dataset._axes[3].values,
        parameter_labels=SHO_PARAMETER_LABELS,
        fit_kind="sho",
        source_dataset=source_dataset_title,
        source_dataset_id=source_dataset_id,
        source_slice={
            "cycle_index": int(sho_cycle_index),
        },
        fit_quality=sho_quality,
    )

    loop_input = derive_loop_input_from_sho_result(sho_dataset["dataset_id"])
    beps_data = np.asarray(loop_input["beps_data"])
    dc_voltage = np.asarray(loop_input["dc_voltage"])
    beps_result = fit_beps_loops(
        beps_data,
        dc_voltage,
        use_kmeans=use_kmeans,
        n_clusters=n_clusters,
        return_cov=return_cov,
        loss=loss,
        f_scale=f_scale,
        lower_bounds=loop_lower_bounds,
        upper_bounds=loop_upper_bounds,
        dataset_name=beps_dataset_name,
    )
    beps_params = np.asarray(beps_result["parameters"])

    source_slice = loop_input["source_slice"]
    beps_pred = np.asarray(
        [
            loop_fit_function(dc_voltage, *beps_params[row, col])
            for row in range(beps_data.shape[0])
            for col in range(beps_data.shape[1])
        ]
    ).reshape(beps_data.shape)
    beps_quality = {
        "overall_r2": _r2_score(beps_data, beps_pred),
        **_branch_r2_scores(dc_voltage, beps_data, beps_pred),
    }
    beps_dataset = _fit_parameter_dataset(
        beps_params,
        dataset_name=beps_dataset_name,
        x_values=source_dataset._axes[0].values,
        y_values=source_dataset._axes[1].values,
        parameter_labels=LOOP_PARAMETER_LABELS,
        fit_kind="beps_loop",
        source_dataset=source_dataset_title,
        source_dataset_id=source_dataset_id,
        source_slice=source_slice,
        fit_quality=beps_quality,
    )

    workflow_summary = {
        "source_dataset_id": source_dataset_id,
        "sho_dataset_id": sho_dataset["dataset_id"],
        "beps_dataset_id": beps_dataset["dataset_id"],
        "cycle_index": int(sho_cycle_index),
        "loop_roll_steps": int(loop_input["source_slice"].get("loop_roll_steps", 0)),
        "workflow_fit_quality": beps_quality,
        "beps_parameter_summary": _parameter_stats_summary(beps_params, LOOP_PARAMETER_LABELS),
    }

    return {
        "source_dataset_id": source_dataset_id,
        "sho_result": sho_result,
        "sho_dataset": sho_dataset,
        "sho_dataset_id": sho_dataset["dataset_id"],
        "loop_input": {
            "source_dataset_id": loop_input["source_dataset_id"],
            "source_slice": loop_input["source_slice"],
        },
        "beps_result": beps_result,
        "beps_dataset": beps_dataset,
        "beps_dataset_id": beps_dataset["dataset_id"],
        "workflow_summary": workflow_summary,
    }


def fit_beps_dataset_from_scifireaders_file(
    output_file_path: str,
    *,
    channel_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    sho_cycle_index: int,
    use_kmeans: bool = False,
    n_clusters: int = 6,
    return_cov: bool = False,
    loss: str = "linear",
    f_scale: float = 1.0,
    sho_lower_bounds: Optional[Sequence[float]] = None,
    sho_upper_bounds: Optional[Sequence[float]] = None,
    loop_lower_bounds: Optional[Sequence[float]] = None,
    loop_upper_bounds: Optional[Sequence[float]] = None,
    source_dataset_id: Optional[str] = None,
    sho_dataset_name: str = "sho_fit_parameters",
    beps_dataset_name: str = "beps_fit_parameters",
) -> Dict[str, Any]:
    """Run the full BEPS workflow from a SciFiReaders-exported file path."""
    registered = register_external_dataset_from_file(
        output_file_path,
        channel_name=channel_name,
        dataset_name=dataset_name,
        dataset_id=source_dataset_id,
    )
    source_dataset_id = registered["dataset_id"]
    source_dataset_title = registered.get("title", dataset_name or "sidpy_dataset")
    source_dataset = _get_dataset(source_dataset_id)

    sho_result = fit_sho_response_over_dc_from_dataset(
        source_dataset_id,
        cycle_index=sho_cycle_index,
        use_kmeans=use_kmeans,
        n_clusters=n_clusters,
        return_cov=return_cov,
        loss=loss,
        f_scale=f_scale,
        lower_bounds=sho_lower_bounds,
        upper_bounds=sho_upper_bounds,
        dataset_name=sho_dataset_name,
    )
    sho_params = np.asarray(sho_result["parameters"])
    sho_data = np.asarray(source_dataset[:, :, :, :, sho_cycle_index])
    sho_data = np.transpose(sho_data, (0, 1, 3, 2))
    sho_axis = np.asarray(source_dataset._axes[2].values)
    sho_pred_flat = []
    sho_true_flat = []
    sho_amp_true = []
    sho_amp_pred = []
    for row in range(sho_data.shape[0]):
        for col in range(sho_data.shape[1]):
            for dc_index in range(sho_data.shape[2]):
                pred_flat = SHO_fit_flattened(sho_axis, *sho_params[row, col, dc_index])
                true_flat = np.hstack(
                    [sho_data[row, col, dc_index].real, sho_data[row, col, dc_index].imag]
                )
                sho_pred_flat.append(pred_flat)
                sho_true_flat.append(true_flat)
                pred_complex = pred_flat[: len(sho_axis)] + 1j * pred_flat[len(sho_axis) :]
                sho_amp_true.append(np.abs(sho_data[row, col, dc_index]))
                sho_amp_pred.append(np.abs(pred_complex))
    sho_quality = {
        "overall_r2": _r2_score(sho_true_flat, sho_pred_flat),
        "amplitude_overall_r2": _r2_score(sho_amp_true, sho_amp_pred),
    }
    sho_dataset = create_dataset(
        sho_params,
        dataset_name=sho_dataset_name,
        quantity="fit_parameter",
        units="a.u.",
        dimensions=[
            {
                "axis": 0,
                "name": "X",
                "quantity": "X",
                "units": "m",
                "dimension_type": "spatial",
                "values": np.asarray(source_dataset._axes[0].values).tolist(),
            },
            {
                "axis": 1,
                "name": "Y",
                "quantity": "Y",
                "units": "m",
                "dimension_type": "spatial",
                "values": np.asarray(source_dataset._axes[1].values).tolist(),
            },
            {
                "axis": 2,
                "name": "DC Offset",
                "quantity": "DC Offset",
                "units": "Volts",
                "dimension_type": "spectral",
                "values": np.asarray(source_dataset._axes[3].values).tolist(),
            },
            {
                "axis": 3,
                "name": "fit_parameter",
                "quantity": "fit_parameter",
                "units": "index",
                "dimension_type": "spectral",
                "values": list(range(sho_params.shape[-1])),
            },
        ],
        metadata={
            "fit_kind": "sho_dc_sweep",
            "parameter_labels": SHO_PARAMETER_LABELS,
            "source_dataset": source_dataset_title,
            "source_dataset_id": source_dataset_id,
            "source_slice": {
                "cycle_index": int(sho_cycle_index),
            },
            "fit_quality": sho_quality,
        },
    )

    loop_input = derive_loop_input_from_sho_result(sho_dataset["dataset_id"])
    beps_data = np.asarray(loop_input["beps_data"])
    dc_voltage = np.asarray(loop_input["dc_voltage"])
    beps_result = fit_beps_loops(
        beps_data,
        dc_voltage,
        use_kmeans=use_kmeans,
        n_clusters=n_clusters,
        return_cov=return_cov,
        loss=loss,
        f_scale=f_scale,
        lower_bounds=loop_lower_bounds,
        upper_bounds=loop_upper_bounds,
        dataset_name=beps_dataset_name,
    )
    beps_params = np.asarray(beps_result["parameters"])
    beps_pred = np.asarray(
        [
            loop_fit_function(dc_voltage, *beps_params[row, col])
            for row in range(beps_data.shape[0])
            for col in range(beps_data.shape[1])
        ]
    ).reshape(beps_data.shape)
    beps_quality = {
        "overall_r2": _r2_score(beps_data, beps_pred),
        **_branch_r2_scores(dc_voltage, beps_data, beps_pred),
    }
    beps_dataset = _fit_parameter_dataset(
        beps_params,
        dataset_name=beps_dataset_name,
        x_values=source_dataset._axes[0].values,
        y_values=source_dataset._axes[1].values,
        parameter_labels=LOOP_PARAMETER_LABELS,
        fit_kind="beps_loop",
        source_dataset=source_dataset_title,
        source_dataset_id=source_dataset_id,
        source_slice=loop_input["source_slice"],
        fit_quality=beps_quality,
    )

    workflow_summary = {
        "source_dataset_id": source_dataset_id,
        "sho_dataset_id": sho_dataset["dataset_id"],
        "beps_dataset_id": beps_dataset["dataset_id"],
        "cycle_index": int(sho_cycle_index),
        "loop_roll_steps": int(loop_input["source_slice"].get("loop_roll_steps", 0)),
        "workflow_fit_quality": beps_quality,
        "beps_parameter_summary": _parameter_stats_summary(beps_params, LOOP_PARAMETER_LABELS),
    }

    return {
        "source_dataset_id": source_dataset_id,
        "sho_result": sho_result,
        "sho_dataset": sho_dataset,
        "sho_dataset_id": sho_dataset["dataset_id"],
        "loop_input": {
            "source_dataset_id": loop_input["source_dataset_id"],
            "source_slice": loop_input["source_slice"],
        },
        "beps_result": beps_result,
        "beps_dataset": beps_dataset,
        "beps_dataset_id": beps_dataset["dataset_id"],
        "workflow_summary": workflow_summary,
    }


def create_mcp_server(server_name: str = SERVER_NAME):
    """Create an MCP server exposing the sidpy dataset tools and the BEPS fitting tools."""
    if FastMCP is None:  # pragma: no cover - optional runtime dependency
        raise ImportError("The 'mcp' package is required to create the BEPS MCP server.")

    server = register_dataset_tools(FastMCP(server_name))

    @server.tool()
    def derive_loop_input_from_sho_result_tool(sho_dataset_id: str) -> Dict[str, Any]:
        """Derive BEPS loop input from a saved SHO fit dataset."""
        return derive_loop_input_from_sho_result(sho_dataset_id)

    @server.tool()
    def get_workflow_examples_tool(include_internal: bool = False) -> Dict[str, Any]:
        """Return workflow examples that chain SciFiReaders with BEPS and SHO fitting tools."""
        return get_workflow_examples(include_internal=include_internal)

    @server.tool()
    def workflow_list_named_workflows_tool(include_internal: bool = False) -> list[Dict[str, Any]]:
        """Return compact summaries of the named workflow examples."""
        return list_named_workflows(include_internal=include_internal)

    @server.tool()
    def workflow_get_named_workflow_tool(
        name: str, include_internal: bool = False
    ) -> Dict[str, Any]:
        """Return one named workflow example."""
        return get_named_workflow(name, include_internal=include_internal)

    @server.tool()
    def fit_beps_loops_tool(
        data: Sequence[Any],
        dc_voltage: Sequence[float],
        use_kmeans: bool = False,
        n_clusters: int = 6,
        return_cov: bool = False,
        loss: str = "linear",
        f_scale: float = 1.0,
        lower_bounds: Optional[Sequence[float]] = None,
        upper_bounds: Optional[Sequence[float]] = None,
        dataset_name: str = "beps_loop_data",
    ) -> Dict[str, Any]:
        """Fit BEPS loops from nested arrays with the spectral axis in the last dimension."""
        return fit_beps_loops(
            data,
            dc_voltage,
            use_kmeans=use_kmeans,
            n_clusters=n_clusters,
            return_cov=return_cov,
            loss=loss,
            f_scale=f_scale,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            dataset_name=dataset_name,
        )

    @server.tool()
    def fit_sho_response_from_dataset_tool(
        dataset_id: str,
        dc_index: int,
        cycle_index: int,
        use_kmeans: bool = False,
        n_clusters: int = 10,
        return_cov: bool = False,
        loss: str = "linear",
        f_scale: float = 1.0,
        lower_bounds: Optional[Sequence[float]] = None,
        upper_bounds: Optional[Sequence[float]] = None,
        dataset_name: str = "sho_response_data",
    ) -> Dict[str, Any]:
        """Fit SHO response directly from a registered dataset."""
        return fit_sho_response_from_dataset(
            dataset_id,
            dc_index=dc_index,
            cycle_index=cycle_index,
            use_kmeans=use_kmeans,
            n_clusters=n_clusters,
            return_cov=return_cov,
            loss=loss,
            f_scale=f_scale,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            dataset_name=dataset_name,
        )

    @server.tool()
    def fit_sho_response_over_dc_from_dataset_tool(
        dataset_id: str,
        cycle_index: int,
        use_kmeans: bool = False,
        n_clusters: int = 10,
        return_cov: bool = False,
        loss: str = "linear",
        f_scale: float = 1.0,
        lower_bounds: Optional[Sequence[float]] = None,
        upper_bounds: Optional[Sequence[float]] = None,
        dataset_name: str = "sho_response_dc_data",
    ) -> Dict[str, Any]:
        """Fit SHO response over the full DC sweep for one cycle."""
        return fit_sho_response_over_dc_from_dataset(
            dataset_id,
            cycle_index=cycle_index,
            use_kmeans=use_kmeans,
            n_clusters=n_clusters,
            return_cov=return_cov,
            loss=loss,
            f_scale=f_scale,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            dataset_name=dataset_name,
        )

    @server.tool()
    def fit_beps_loops_from_dataset_tool(
        dataset_id: str,
        frequency_index: int,
        cycle_index: int,
        use_kmeans: bool = False,
        n_clusters: int = 6,
        return_cov: bool = False,
        loss: str = "linear",
        f_scale: float = 1.0,
        lower_bounds: Optional[Sequence[float]] = None,
        upper_bounds: Optional[Sequence[float]] = None,
        dataset_name: str = "beps_loop_data",
    ) -> Dict[str, Any]:
        """Fit BEPS loops directly from a registered dataset."""
        return fit_beps_loops_from_dataset(
            dataset_id,
            frequency_index=frequency_index,
            cycle_index=cycle_index,
            use_kmeans=use_kmeans,
            n_clusters=n_clusters,
            return_cov=return_cov,
            loss=loss,
            f_scale=f_scale,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            dataset_name=dataset_name,
        )

    @server.tool()
    def fit_beps_dataset_workflow_tool(
        reader_payload: Optional[Dict[str, Any]] = None,
        scifireaders_result: Optional[Dict[str, Any]] = None,
        scifireaders_output_file_path: Optional[str] = None,
        source_file_path: Optional[str] = None,
        channel_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        dc_index: int = 0,
        cycle_index: int = 0,
        frequency_index: int = 0,
        beps_cycle_index: int = 0,
        use_kmeans: bool = False,
        n_clusters: int = 6,
        return_cov: bool = False,
        loss: str = "linear",
        f_scale: float = 1.0,
        sho_lower_bounds: Optional[Sequence[float]] = None,
        sho_upper_bounds: Optional[Sequence[float]] = None,
        loop_lower_bounds: Optional[Sequence[float]] = None,
        loop_upper_bounds: Optional[Sequence[float]] = None,
        source_dataset_id: Optional[str] = None,
        sho_dataset_name: str = "sho_fit_parameters",
        beps_dataset_name: str = "beps_fit_parameters",
    ) -> Dict[str, Any]:
        """Run the full BEPS dataset workflow from one SciFiReaders payload."""
        if source_file_path is not None:
            return fit_beps_dataset_from_scifireaders_file(
                source_file_path,
                channel_name=channel_name,
                dataset_name=dataset_name,
                sho_cycle_index=cycle_index,
                use_kmeans=use_kmeans,
                n_clusters=n_clusters,
                return_cov=return_cov,
                loss=loss,
                f_scale=f_scale,
                sho_lower_bounds=sho_lower_bounds,
                sho_upper_bounds=sho_upper_bounds,
                loop_lower_bounds=loop_lower_bounds,
                loop_upper_bounds=loop_upper_bounds,
                source_dataset_id=source_dataset_id,
                sho_dataset_name=sho_dataset_name,
                beps_dataset_name=beps_dataset_name,
            )
        if scifireaders_output_file_path is not None:
            return fit_beps_dataset_from_scifireaders_file(
                scifireaders_output_file_path,
                channel_name=channel_name,
                dataset_name=dataset_name,
                sho_cycle_index=cycle_index,
                use_kmeans=use_kmeans,
                n_clusters=n_clusters,
                return_cov=return_cov,
                loss=loss,
                f_scale=f_scale,
                sho_lower_bounds=sho_lower_bounds,
                sho_upper_bounds=sho_upper_bounds,
                loop_lower_bounds=loop_lower_bounds,
                loop_upper_bounds=loop_upper_bounds,
                source_dataset_id=source_dataset_id,
                sho_dataset_name=sho_dataset_name,
                beps_dataset_name=beps_dataset_name,
            )

        payload = reader_payload if reader_payload is not None else scifireaders_result
        if payload is None:
            raise ValueError(
                "Provide the full SciFiReaders response as 'scifireaders_result' "
                "'reader_payload', a 'scifireaders_output_file_path', or a 'source_file_path'."
            )
        return fit_beps_dataset_from_reader_payload(
            payload,
            channel_name=channel_name,
            dataset_name=dataset_name,
            sho_dc_index=dc_index,
            sho_cycle_index=cycle_index,
            beps_frequency_index=frequency_index,
            beps_cycle_index=beps_cycle_index,
            use_kmeans=use_kmeans,
            n_clusters=n_clusters,
            return_cov=return_cov,
            loss=loss,
            f_scale=f_scale,
            sho_lower_bounds=sho_lower_bounds,
            sho_upper_bounds=sho_upper_bounds,
            loop_lower_bounds=loop_lower_bounds,
            loop_upper_bounds=loop_upper_bounds,
            source_dataset_id=source_dataset_id,
            sho_dataset_name=sho_dataset_name,
            beps_dataset_name=beps_dataset_name,
        )

    @server.tool()
    def fit_sho_response_tool(
        real_data: Sequence[Any],
        frequency: Sequence[float],
        imag_data: Optional[Sequence[Any]] = None,
        use_kmeans: bool = False,
        n_clusters: int = 10,
        return_cov: bool = False,
        loss: str = "linear",
        f_scale: float = 1.0,
        lower_bounds: Optional[Sequence[float]] = None,
        upper_bounds: Optional[Sequence[float]] = None,
        dataset_name: str = "sho_response_data",
    ) -> Dict[str, Any]:
        """Fit SHO data from nested real and imaginary arrays or a complex nested array."""
        return fit_sho_response(
            real_data,
            frequency,
            imag_data=imag_data,
            use_kmeans=use_kmeans,
            n_clusters=n_clusters,
            return_cov=return_cov,
            loss=loss,
            f_scale=f_scale,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            dataset_name=dataset_name,
        )

    return server


if FastMCP is not None:
    mcp = create_mcp_server()
else:  # pragma: no cover - optional runtime dependency
    mcp = None


def main():
    """Run the MCP server over the default transport."""
    if mcp is None:  # pragma: no cover - optional runtime dependency
        raise ImportError("The 'mcp' package is required to run the BEPS MCP server.")
    try:
        mcp.run(transport="stdio")
    except TypeError:  # pragma: no cover - compatibility with older MCP releases
        mcp.run()


__all__ = [
    "DATASET_REGISTRY",
    "LOOP_PARAMETER_LABELS",
    "SHO_PARAMETER_LABELS",
    "SHO_fit_flattened",
    "add_metadata",
    "create_dataset",
    "create_mcp_server",
    "derive_loop_input_from_sho_result",
    "get_named_workflow",
    "get_workflow_examples",
    "fit_beps_loops",
    "fit_beps_loops_from_dataset",
    "fit_beps_dataset_from_scifireaders_file",
    "fit_beps_dataset_from_reader_payload",
    "fit_sho_response",
    "fit_sho_response_from_dataset",
    "fit_sho_response_over_dc_from_dataset",
    "generate_guess",
    "get_dataset",
    "list_datasets",
    "list_named_workflows",
    "loop_fit_function",
    "main",
    "remove_dataset",
    "register_external_dataset",
    "register_external_dataset_from_file",
    "rename_dimension",
    "sho_guess_fn",
    "update_dimension",
]
