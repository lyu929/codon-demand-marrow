"""Command line interface.

    codon-demand fetch                    download the eight input files
    codon-demand run                      run everything, reusing cached stages
    codon-demand run --to demand          stop after the permutation tests
    codon-demand run --force-from cells   recompute from a stage onwards
    codon-demand figures                  redraw figures from cached results
    codon-demand tables                   rewrite the result tables
    codon-demand info                     what is cached, and what config is in force
    codon-demand clean                    drop cached artifacts

``--force-from`` exists because the cache key is a hash of the config, which
cannot see a change to the code. After editing an analysis module, name the
stage it belongs to.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from . import __version__
from .config import Config, load_config
from .io import sources
from .io.cache import Cache, config_fingerprint
from .pipeline import STAGE_ORDER, run

logger = logging.getLogger("codon_demand")

DEFAULT_CONFIG = Path("config/default.yaml")


def setup_logging(verbosity: int) -> None:
    level = (
        logging.DEBUG
        if verbosity > 1
        else logging.INFO
        if verbosity
        else logging.WARNING
    )
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-7s %(name)-34s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    # These are chatty at INFO and say nothing useful here.
    for noisy in ("matplotlib", "numba", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _config(args: argparse.Namespace) -> Config:
    path = Path(args.config)
    if not path.exists():
        raise SystemExit(f"config file {path} not found")
    config = load_config(path)
    if args.data_dir:
        object.__setattr__(config.paths, "data", Path(args.data_dir))
    return config


def cmd_fetch(args: argparse.Namespace) -> int:
    config = _config(args)
    sources.fetch_all(config.paths.data, force=args.force)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    config = _config(args)
    results = run(
        config,
        target=args.to,
        force_from=args.force_from,
        use_cache=not args.no_cache,
    )
    if args.to in ("cost", "figures"):
        from .report import write_tables

        write_tables(config, results)
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    config = _config(args)
    results = run(config, target="cost")
    from .figures import draw_all

    for path in draw_all(config, results, only=args.only):
        print(path)
    return 0


def cmd_tables(args: argparse.Namespace) -> int:
    config = _config(args)
    results = run(config, target="cost")
    from .report import write_tables

    for path in write_tables(config, results):
        print(path)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    config = _config(args)
    cache = Cache(config.paths.artifacts, __version__)

    print(f"codon-demand {__version__}")
    print(f"config        {args.config}")
    print(f"data          {config.paths.data}")
    print(f"artifacts     {config.paths.artifacts}")
    print(f"seed          {config.statistics.seed}")
    print(f"shuffles      {config.statistics.n_shuffles}")
    print(f"dwell         {config.dwell.experiment} (site {config.dwell.site})")

    print("\ninput files")
    for key, source in sources.SOURCES.items():
        path = source.path(config.paths.data)
        state = (
            f"{path.stat().st_size / 1e6:8.1f} MB" if path.exists() else "   missing"
        )
        print(f"  {key:12s} {state}  {source.relative_path}")

    print("\ncached stages")
    for stage in STAGE_ORDER:
        path = cache.directory / f"{stage}.pkl"
        if not path.exists():
            print(f"  {stage:12s}    absent")
            continue
        from .pipeline import _FINGERPRINT_KEYS

        fresh = cache.exists(
            stage, config_fingerprint(config, _FINGERPRINT_KEYS[stage])
        )
        print(
            f"  {stage:12s} {'current' if fresh else '  stale'}  "
            f"{path.stat().st_size / 1e6:.1f} MB"
        )
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    config = _config(args)
    Cache(config.paths.artifacts, __version__).clear(args.stage)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codon-demand",
        description="Codon demand and translation cost across mouse bone marrow cell types.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "-c", "--config", default=str(DEFAULT_CONFIG), help="YAML config file"
    )
    parser.add_argument("--data-dir", default=None, help="override the data directory")
    parser.add_argument(
        "-v", "--verbose", action="count", default=1, help="-v for info, -vv for debug"
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_const",
        const=0,
        dest="verbose",
        help="warnings only",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download the input files")
    fetch.add_argument(
        "--force", action="store_true", help="re-download files already present"
    )
    fetch.set_defaults(func=cmd_fetch)

    run_cmd = sub.add_parser("run", help="run the pipeline")
    run_cmd.add_argument(
        "--to", default="figures", choices=STAGE_ORDER, help="last stage to run"
    )
    run_cmd.add_argument(
        "--force-from",
        default=None,
        choices=STAGE_ORDER,
        help="recompute from this stage on",
    )
    run_cmd.add_argument(
        "--no-cache", action="store_true", help="ignore and do not write cache"
    )
    run_cmd.set_defaults(func=cmd_run)

    figures = sub.add_parser("figures", help="redraw figures from cached results")
    figures.add_argument("--only", nargs="*", default=None, help="figure names to draw")
    figures.set_defaults(func=cmd_figures)

    tables = sub.add_parser("tables", help="rewrite the result tables")
    tables.set_defaults(func=cmd_tables)

    info = sub.add_parser("info", help="show config, inputs and cache state")
    info.set_defaults(func=cmd_info)

    clean = sub.add_parser("clean", help="remove cached artifacts")
    clean.add_argument(
        "--stage", default=None, choices=STAGE_ORDER, help="only this stage"
    )
    clean.set_defaults(func=cmd_clean)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    try:
        return int(args.func(args))
    except FileNotFoundError as error:
        logger.error("%s", error)
        return 2
    except ValueError as error:
        logger.error("%s", error)
        return 3
    except BrokenPipeError:
        # `codon-demand info | head` closes the pipe early. Python would
        # otherwise print a traceback at interpreter shutdown, so redirect the
        # remaining buffered output to /dev/null and exit the way a shell
        # expects a piped-to command to.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 141  # 128 + SIGPIPE
    except KeyboardInterrupt:
        logger.warning("interrupted")
        return 130  # 128 + SIGINT


if __name__ == "__main__":
    raise SystemExit(main())
