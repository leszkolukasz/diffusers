import typer
from loguru import logger

from src.config import DatasetType, EquationType, EtaType, ScheduleType
from src.config.presets import (
    DATASET_CONFIGS,
    ETA_CONFIGS,
    SCHEDULE_CONFIGS,
    get_solver_T,
)
from src.dataset import get_dataloader
from src.model import (
    VAE,
    Predictor,
    PredictorHuggingface,
    PredictorMetadata,
    dataset_from_metadata,
    schedule_from_metadata,
)
from src.schedule import ScheduleGroup
from src.schedule.sampling.ets import ETSConfig, ETSSamplingSchedule

app = typer.Typer(help="Entropic Time Schedule")


@app.command(name="tune", help="Estimate rescaled entropy and build the schedule")
def tune(
    model_path: str | None = typer.Option(
        None, "--model-path", help="Path to the local pre-trained weights"
    ),
    model_id: str | None = typer.Option(
        None,
        "--model-id",
        help="HuggingFace repository ID (required if model=huggingface)",
    ),
    dataset: DatasetType | None = typer.Option(
        None, "--dataset", help="Dataset for x0 samples (default: model metadata)"
    ),
    schedule: ScheduleType | None = typer.Option(
        None, "--schedule", help="Signal/Noise schedule (default: model metadata)"
    ),
    eta: EtaType = typer.Option(EtaType.ddpm, "--eta", help="Stochasticity"),
    equation_name: EquationType = typer.Option(
        EquationType.probability_flow, "--equation", help="Reverse diffusion equation"
    ),
    batch_size: int = typer.Option(128, "--batch-size", help="Batch size"),
    n_steps: int = typer.Option(20, "--n-steps", help="Number of solver steps"),
    max_t: float = typer.Option(
        80.0, "--max-t", help="Largest time; sigma_max for EDM, e.g. 0.95 for T=1"
    ),
    t_min: float = typer.Option(0.002, "--t-min", help="Smallest time on the grid"),
    n_grid_steps: int = typer.Option(
        128, "--n-grid-steps", help="Grid points for the entropy estimate"
    ),
    n_monte_carlo_iter: int = typer.Option(
        1024, "--n-mc-iter", help="Monte Carlo samples per grid point"
    ),
    suffix: str | None = typer.Option(
        None, "--suffix", help="Suffix for the output file"
    ),
    vae_low_memory: bool = typer.Option(
        False, "--vae-low-memory", help="Enable low memory mode for VAE"
    ),
    n_workers: int = typer.Option(
        1, "--n-workers", help="Number of dataloader workers"
    ),
):
    logger.info("Starting the ETS estimation")
    logger.info(f"Equation: {equation_name.value}")

    if model_id:
        logger.info(f"Loading HuggingFace model: {model_id}")
        model = PredictorHuggingface(model_id=model_id).cuda()
    else:
        if not model_path:
            logger.error("You must provide either '--model-path' or '--model-id'.")
            raise typer.Exit(code=1)
        logger.info(f"Loading local model from: {model_path}")
        model = Predictor.load_from_file(model_path).cuda()
        model.load()

    metadata_schedule = schedule_from_metadata(model.metadata)
    if schedule is None:
        schedule = metadata_schedule or ScheduleType.edm
        if metadata_schedule is not None:
            logger.info(f"Using schedule from model metadata: {schedule.value}")
    logger.info(f"Signal/Noise Schedule: {schedule.value}")

    metadata_dataset = dataset_from_metadata(model.metadata)
    if dataset is None:
        if metadata_dataset is None:
            logger.warning("Model metadata has no dataset; falling back to flowers.")
        dataset = metadata_dataset or DatasetType.flowers
        if metadata_dataset is not None:
            logger.info(f"Using dataset from model metadata: {dataset.value}")

    dataset_config = DATASET_CONFIGS[dataset]

    model.eval()
    logger.info(
        f"Model loaded. Total parameters: {sum(p.numel() for p in model.parameters()):,}"
    )

    schedule_kwargs = {}
    if model_id:
        schedule_kwargs["model_id"] = model_id

    alpha_schedule = SCHEDULE_CONFIGS[schedule].alpha_schedule_factory(
        **schedule_kwargs
    )
    sigma_schedule = SCHEDULE_CONFIGS[schedule].sigma_schedule_factory(
        **schedule_kwargs
    )
    eta_schedule = ETA_CONFIGS[eta](alpha_schedule, sigma_schedule)

    schedules = ScheduleGroup(
        alpha_schedule=alpha_schedule,
        sigma_schedule=sigma_schedule,
        eta_schedule=eta_schedule,
    )

    predictor_T = model.timestep_config.T
    solver_T = get_solver_T(equation_name, schedule, predictor_T)

    vae_model_id = model.metadata.get(PredictorMetadata.VAE, None)
    vae = None
    if vae_model_id:
        logger.info(f"Using VAE: {vae_model_id}")
        vae = VAE(model_id=vae_model_id, low_memory=vae_low_memory).cuda()

    save_file = (
        f"generated/ets_timesteps_{suffix}.pth"
        if suffix
        else "generated/ets_timesteps.pth"
    )
    ets_config = ETSConfig(
        n_grid_steps=n_grid_steps,
        n_monte_carlo_iter=n_monte_carlo_iter,
        t_min=t_min,
        save_file=save_file,
    )

    ets_schedule = ETSSamplingSchedule(
        max_t=max_t,
        model=model,
        schedules=schedules,
        solver_T=solver_T,
        vae=vae,
        dataloader=get_dataloader(
            batch_size=batch_size,
            dataset_config=dataset_config,
            num_workers=n_workers,
        ),
        config=ets_config,
    )

    timesteps = ets_schedule.get_timesteps(n_steps=n_steps)

    logger.info(f"Final ETS schedule: {timesteps.steps}")
    logger.info(f"Saved to: {save_file}")


if __name__ == "__main__":
    app()
