# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Fisher Result Comparison
#
# Load two serialized `FisherResult` objects and compare their normalized Fisher matrices, covariance matrices, eigenvalues, covariance diagonals, and overlapping corner constraints.

# %%
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.axes import Axes
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from corrtracers.fisher import FisherResult
from corrtracers.params import Parameter

# %config InlineBackend.figure_format = "retina"

# %% [markdown]
# ## Settings


# %%
def get_current_dir() -> Path:
    try:
        return Path(__file__).parent
    except NameError:
        return Path.cwd()


def get_project_root() -> Path:
    current_dir = get_current_dir()
    if current_dir.name == "legacy":
        current_dir = current_dir.parent
    if current_dir.name == "notebooks":
        return current_dir.parent
    return current_dir


ROOT_DIR = get_project_root()


class AnalysisInput(BaseModel):
    label: str
    path: Path


class NotebookSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FISHER_COMPARE_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    output_dir: Path = Field(
        default_factory=lambda: ROOT_DIR / "outputs/euclid_bbh_10yr"
    )
    analysis_a: AnalysisInput = Field(
        default_factory=lambda: AnalysisInput(
            label="Galaxy-Galaxy (Lensing)",
            path=ROOT_DIR / "outputs/euclid_bbh_10yr/analysis_gg.hdf5",
        )
    )
    analysis_b: AnalysisInput = Field(
        default_factory=lambda: AnalysisInput(
            label="Galaxy-Galaxy",
            path=ROOT_DIR / "outputs/euclid_bbh_10yr/analysis_full.hdf5",
        )
    )
    num_corner_samples: int = Field(default=32_768, gt=0)
    use_cosmology_jacobian: bool = False

    @model_validator(mode="after")
    def validate_distinct_inputs(self) -> "NotebookSettings":
        if self.analysis_a.path == self.analysis_b.path:
            raise ValueError("analysis_a.path and analysis_b.path must be different.")
        return self


settings = NotebookSettings(
    output_dir=ROOT_DIR / "comparison/euclid_bbh_rsd_vs_no_rsd",
    analysis_b=AnalysisInput(
        label="Full (RSD x 0.1)",
        path=ROOT_DIR / "outputs/euclid_bbh_rsd_factor=0.1/analysis_full.hdf5",
    ),
    use_cosmology_jacobian=True,
    analysis_a=AnalysisInput(
        label="Full",
        path=ROOT_DIR / "outputs/euclid_bbh_rsd/analysis_full.hdf5",
    ),
)
settings.output_dir.mkdir(parents=True, exist_ok=True)
settings.model_dump()


# %% [markdown]
# ## Load Fisher Results


# %%
def cosmology_jacobian_transform(result: FisherResult) -> FisherResult:
    indices = {parameter.name: i for i, parameter in enumerate(result.parameters)}
    required = ("h", "Omega_b", "Omega_c")
    missing = [name for name in required if name not in indices]
    if missing:
        raise ValueError(
            "Cannot apply cosmology Jacobian; missing parameters: " + ", ".join(missing)
        )

    h_idx = indices["h"]
    omega_b_idx = indices["Omega_b"]
    omega_c_idx = indices["Omega_c"]
    h_param = result.parameters[h_idx]
    omega_b_param = result.parameters[omega_b_idx]
    omega_c_param = result.parameters[omega_c_idx]

    h = h_param.value
    if h == 0:
        raise ValueError("Cannot apply cosmology Jacobian with h=0.")
    H0 = 100.0 * h
    omega_b_h2 = omega_b_param.value * h**2
    omega_m = omega_b_param.value + omega_c_param.value

    jacobian = np.eye(result.n_params, dtype=float)
    cosmology_block = np.ix_(
        [h_idx, omega_b_idx, omega_c_idx], [h_idx, omega_b_idx, omega_c_idx]
    )
    jacobian[cosmology_block] = 0.0
    jacobian[h_idx, h_idx] = 1.0 / 100.0
    jacobian[omega_b_idx, h_idx] = -2.0 * omega_b_param.value / H0
    jacobian[omega_b_idx, omega_b_idx] = 1.0 / h**2
    jacobian[omega_c_idx, h_idx] = 2.0 * omega_b_param.value / H0
    jacobian[omega_c_idx, omega_b_idx] = -1.0 / h**2
    jacobian[omega_c_idx, omega_c_idx] = 1.0

    matrix = jacobian.T @ result.matrix @ jacobian
    matrix = 0.5 * (matrix + matrix.T)
    parameters = list(result.parameters)
    parameters[h_idx] = Parameter(
        name="H0",
        value=H0,
        parameter_type="cosmology",
        latex_label="H_0",
        bounds=(100.0 * h_param.bounds[0], 100.0 * h_param.bounds[1]),
        is_active=h_param.is_active,
        finite_differencing_step=h_param.finite_differencing_step,
        finite_differencing_is_relative=h_param.finite_differencing_is_relative,
    )
    parameters[omega_b_idx] = Parameter(
        name="Omega_b_h2",
        value=omega_b_h2,
        parameter_type="cosmology",
        latex_label=r"\Omega_b h^2",
        bounds=(0.0, np.inf),
        is_active=omega_b_param.is_active,
        finite_differencing_step=omega_b_param.finite_differencing_step,
        finite_differencing_is_relative=omega_b_param.finite_differencing_is_relative,
    )
    parameters[omega_c_idx] = Parameter(
        name="Omega_m",
        value=omega_m,
        parameter_type="cosmology",
        latex_label=r"\Omega_m",
        bounds=(0.0, np.inf),
        is_active=omega_b_param.is_active or omega_c_param.is_active,
        finite_differencing_step=omega_c_param.finite_differencing_step,
        finite_differencing_is_relative=omega_c_param.finite_differencing_is_relative,
    )
    return FisherResult(matrix=matrix, parameters=tuple(parameters), ells=result.ells)


def load_analysis(analysis_input: AnalysisInput) -> tuple[str, FisherResult]:
    path = analysis_input.path.expanduser()
    if not path.exists():
        raise FileNotFoundError(f"FisherResult file does not exist: {path}")
    result = FisherResult.from_file(path)
    if settings.use_cosmology_jacobian:
        result = cosmology_jacobian_transform(result)
    return analysis_input.label, result


analyses = [
    load_analysis(settings.analysis_a),
    load_analysis(settings.analysis_b),
]

pd.DataFrame(
    [
        {
            "analysis": label,
            "n_parameters": result.n_params,
            "n_ells": len(result.ells),
            "ell_min": result.ells[0],
            "ell_max": result.ells[-1],
        }
        for label, result in analyses
    ]
)


# %% [markdown]
# ## Normalized Matrix Heatmaps


# %%
def normalized_matrix(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    diagonals = np.diag(matrix)
    denominator = np.sqrt(np.outer(diagonals, diagonals))
    return np.divide(
        matrix,
        denominator,
        out=np.zeros_like(matrix, dtype=float),
        where=denominator != 0,
    )


def parameter_labels(parameters: tuple[Parameter, ...]) -> list[str]:
    return [param.escaped_latex_label() for param in parameters]


def draw_normalized_heatmap(
    ax: Axes,
    matrix: npt.NDArray[np.float64],
    parameters: tuple[Parameter, ...],
    *,
    title: str,
):
    labels = parameter_labels(parameters)
    im = ax.imshow(
        normalized_matrix(matrix), cmap="seismic", origin="lower", vmin=-1, vmax=1
    )
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    return im


def plot_normalized_analysis_matrices(
    analysis: tuple[str, FisherResult],
    *,
    analysis_number: int,
) -> None:
    label, result = analysis
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(0.7 * result.n_params, 1.25 * result.n_params),
        constrained_layout=True,
    )
    matrices = [
        ("Normalized Fisher matrix", result.matrix),
        ("Normalized covariance matrix", result.covariance()),
    ]
    for ax, (matrix_title, matrix) in zip(axes, matrices, strict=True):
        image = draw_normalized_heatmap(
            ax,
            matrix,
            result.parameters,
            title=matrix_title,
        )
        fig.colorbar(image, ax=ax, shrink=0.82, pad=0.02)
    fig.suptitle(f"Analysis {analysis_number}: {label}")


plot_normalized_analysis_matrices(analyses[0], analysis_number=1)

# %%
plot_normalized_analysis_matrices(analyses[1], analysis_number=2)


# %% [markdown]
# ## Eigenvalues


# %%
def eigenvalue_table(analyses: list[tuple[str, FisherResult]]) -> pd.DataFrame:
    fisher_columns = {}
    covariance_columns = {}
    for label, result in analyses:
        fisher_matrix = 0.5 * (result.matrix + result.matrix.T)
        covariance_matrix = result.covariance()
        covariance_matrix = 0.5 * (covariance_matrix + covariance_matrix.T)
        fisher_columns[f"{label} Fisher eigenvalues"] = np.sort(
            np.linalg.eigvalsh(fisher_matrix)
        )
        covariance_columns[f"{label} covariance eigenvalues"] = np.sort(
            np.linalg.eigvalsh(covariance_matrix)
        )
    columns = fisher_columns | covariance_columns
    return pd.DataFrame({key: pd.Series(value) for key, value in columns.items()})


eigenvalue_df = eigenvalue_table(analyses)
eigenvalue_df.style.format({column: "{:.1e}" for column in eigenvalue_df.columns})


# %% [markdown]
# ## Uncertainties from the Fisher matrix analysis
#
# ### Absolute uncertainties


# %%
def uncertainty_table(analyses: list[tuple[str, FisherResult]]) -> pd.DataFrame:
    if len(analyses) != 2:
        raise ValueError(
            "The uncertainty comparison table expects exactly two analyses."
        )

    rows_by_parameter: dict[str, dict[str, float | str]] = {}
    parameter_order: list[str] = []
    for label, result in analyses:
        fixed_sigma = np.sqrt(1 / np.diag(result.matrix))
        marginalized_sigma = np.sqrt(np.diag(result.covariance()))
        for param, fixed, marginalized in zip(
            result.parameters, fixed_sigma, marginalized_sigma, strict=True
        ):
            if param.name not in rows_by_parameter:
                rows_by_parameter[param.name] = {
                    "Parameter": param.name,
                    "Value": param.value,
                }
                parameter_order.append(param.name)
            rows_by_parameter[param.name][f"{label} fixed"] = fixed
            rows_by_parameter[param.name][f"{label} marginalized"] = marginalized

    label_1, _ = analyses[0]
    label_2, _ = analyses[1]
    columns = [
        "Parameter",
        "Value",
        f"{label_1} fixed",
        f"{label_2} fixed",
        f"{label_1} marginalized",
        f"{label_2} marginalized",
    ]
    return pd.DataFrame(
        [rows_by_parameter[name] for name in parameter_order], columns=columns
    )


uncertainty_df = uncertainty_table(analyses)
uncertainty_formatters = {
    column: "{:.3e}"
    for column in uncertainty_df.columns
    if column not in {"Parameter", "Value"}
}
uncertainty_formatters["Value"] = "{:.6g}"
uncertainty_df.style.format(uncertainty_formatters)


# %% [markdown]
# ### Relative uncertainties


# %%
def relative_uncertainty_table(uncertainty_df: pd.DataFrame) -> pd.DataFrame:
    relative_df = uncertainty_df.copy()
    uncertainty_columns = [
        column for column in relative_df.columns if column not in {"Parameter", "Value"}
    ]
    fiducial = relative_df["Value"].replace(0, np.nan)
    for column in uncertainty_columns:
        relative_df[column] = relative_df[column] / fiducial
    return relative_df


relative_uncertainty_df = relative_uncertainty_table(uncertainty_df)
relative_uncertainty_formatters = {
    column: "{:.2%}"
    for column in relative_uncertainty_df.columns
    if column not in {"Parameter", "Value"}
}
relative_uncertainty_formatters["Value"] = "{:.6g}"
relative_uncertainty_df.style.format(formatter=relative_uncertainty_formatters)


# %% [markdown]
# ## Corner plots


# %%
def common_parameter_names(analyses: list[tuple[str, FisherResult]]) -> list[str]:
    if not analyses:
        return []
    common = set(param.name for param in analyses[0][1].parameters)
    for _, result in analyses[1:]:
        common &= {param.name for param in result.parameters}
    return [param.name for param in analyses[0][1].parameters if param.name in common]


def result_parameter_indices(result: FisherResult, names: list[str]) -> list[int]:
    indices_by_name = {param.name: i for i, param in enumerate(result.parameters)}
    return [indices_by_name[name] for name in names]


def marginalize_nuisance_parameters(
    analysis: tuple[str, FisherResult],
) -> tuple[str, FisherResult]:
    label, result = analysis
    nuisance_parameters = [
        parameter
        for parameter in result.parameters
        if not parameter.is_cosmological_parameter and not parameter.is_fnl
    ]
    return label, result.marginalize_parameters(nuisance_parameters)


def plot_corner_comparison(
    analyses: list[tuple[str, FisherResult]],
    *,
    output_file: Path | None = None,
    num_samples: int = 32_768,
) -> None:
    from getdist import plots
    from getdist.mcsamples import MCSamples

    names = common_parameter_names(analyses)
    if not names:
        raise ValueError("No common parameters found across FisherResult objects.")

    first_result = analyses[0][1]
    first_indices = result_parameter_indices(first_result, names)
    plotting_parameters = [first_result.parameters[i] for i in first_indices]
    rng = np.random.default_rng()
    samples_to_plot = []

    for label, result in analyses:
        indices = result_parameter_indices(result, names)
        covariance = result.covariance()[np.ix_(indices, indices)]
        covariance = 0.5 * (covariance + covariance.T)
        mean = np.asarray([result.parameters[i].value for i in indices], dtype=float)
        samples = rng.multivariate_normal(
            mean, covariance, size=(num_samples,), method="svd"
        )
        samples_to_plot.append(
            MCSamples(
                samples=samples,
                names=[param.name for param in plotting_parameters],
                labels=[param.latex_label for param in plotting_parameters],
                label=label,
            )
        )

    plotter = plots.get_subplot_plotter()
    plotter.triangle_plot(
        samples_to_plot,
        filled=True,
        legend_labels=[label for label, _ in analyses],
        legend_loc="upper right",
        title_limit=1,
    )
    if output_file is not None:
        plotter.export(fname=str(output_file), dpi=300)


plot_corner_comparison(
    analyses,
    output_file=settings.output_dir / "corner_comparison.png",
    num_samples=settings.num_corner_samples,
)

cosmology_analyses = [
    marginalize_nuisance_parameters(analysis) for analysis in analyses
]
plot_corner_comparison(
    cosmology_analyses,
    output_file=settings.output_dir / "corner_comparison_cosmology.png",
    num_samples=settings.num_corner_samples,
)
