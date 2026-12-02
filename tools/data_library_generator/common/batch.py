"""Share command-line conversion failure handling across projectile generators."""

import os
from pathlib import Path
import sys

# ======================================================================================
# Command-line option
# ======================================================================================


def ace_input_directory(parser, variable):
    """Resolve an ACE input directory, giving the common override precedence.

    Projectile-specific settings can coexist in shell configuration.
    MCDC_ACE_LIB explicitly overrides the selected generator's setting for
    an invocation. Missing or invalid directories are argument errors.
    """
    value = os.getenv("MCDC_ACE_LIB") or os.getenv(variable)
    if not value:
        parser.error(f"Set {variable} or the MCDC_ACE_LIB override")
    path = Path(value)
    if not path.is_dir():
        parser.error(f"ACE directory does not exist: {path}")
    return path


def add_keep_going_option(parser):
    """Add the common opt-in continuation flag to an argument parser."""
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue after conversion errors and summarize failures at the end",
    )


def mpi_configuration(parser):
    """Parse arguments and return them with the communicator, rank, and size.

    Serial execution does not import MPI. Under MPI, each generator assigns
    files with paths[rank::size], so every rank performs conversion.
    """
    parser.add_argument("--mpi", action="store_true", help="Convert files with MPI")
    args = parser.parse_args()
    if not args.mpi:
        return args, None, 0, 1
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    return args, comm, comm.Get_rank(), comm.Get_size()


# ======================================================================================
# Conversion failure reporting
# ======================================================================================


class ConversionErrors:
    """Report the first failed input or collect failures for a final summary.

    Each generator catches its expected source-format and I/O exceptions and
    passes them to handle. Successful conversions remain the generator's
    responsibility. Both reporting modes terminate with exit status 1 when
    failures occur; finish returns normally when no failures were collected.
    With an MPI communicator, fail-fast aborts the job so other ranks do not
    wait for a failed process. --keep-going gathers rank-local failures for
    one final summary on rank 0 and exits unsuccessfully on every rank.
    """

    def __init__(self, parser, *, keep_going=False, comm=None):
        self.parser = parser
        self.keep_going = keep_going
        self.failures = []
        self.comm = comm

    def handle(self, name, error, *, progress=None):
        """Attach an input identifier and either stop or retain the failure.

        Close an active progress bar before reporting a fail-fast error.
        Callers invoke finish after all conversion phases so an optional
        secondary source, such as PSTAR, participates in the same summary.
        """
        message = f"{name}: {error}"
        if not self.keep_going:
            if progress is not None:
                progress.close()
            if self.comm is not None and self.comm.Get_size() > 1:
                print(message, file=sys.stderr, flush=True)
                self.comm.Abort(1)
            self.parser.exit(1, f"{message}\n")
        self.failures.append(message)

    def finish(self):
        """Report every collected failure and exit unsuccessfully if any exist."""
        if self.comm is not None:
            failures = self.comm.gather(self.failures, root=0)
            if self.comm.Get_rank() == 0:
                self.failures = [
                    error for rank_errors in failures for error in rank_errors
                ]
            failed = self.comm.bcast(bool(self.failures), root=0)
            if self.comm.Get_rank() != 0:
                if failed:
                    raise SystemExit(1)
                return
        if self.failures:
            self.parser.exit(
                1,
                f"Conversion failed for {len(self.failures)} file(s):\n"
                + "\n".join(self.failures)
                + "\n",
            )
