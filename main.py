import numpy as np
import torch
import torch.distributed
import typer
from loguru import logger

from src import distributed
from src.cli import ays, ets, fid, generate, train
from src.cli.pattern import pattern

app = typer.Typer(no_args_is_help=True)

app.add_typer(train.app, name="train")
app.add_typer(generate.app, name="generate")
app.add_typer(ays.app, name="ays")
app.add_typer(ets.app, name="ets")
app.add_typer(fid.app, name="fid")
app.command(name="pattern")(pattern)


def setup_env():
    SEED = 42
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if distributed.is_distributed():
        distributed.setup()


def cleanup_env():
    if distributed.is_distributed():
        torch.distributed.barrier()
        distributed.cleanup()


if __name__ == "__main__":
    setup_env()
    try:
        app()
    except Exception as e:
        logger.exception(f"An error occurred: {e}")
    finally:
        cleanup_env()
