"""Coordinate serial and MPI conversion, input locations, and failure reporting."""

from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import warnings

from tqdm import tqdm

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


# ======================================================================================
# MPI execution and output ownership
# ======================================================================================


def add_mpi_option(parser):
    """Enable MPI conversion explicitly; ordinary invocations remain serial."""
    parser.add_argument(
        "--mpi",
        action="store_true",
        help="Distribute ACE files across MPI ranks; rank 0 coordinates the workers",
    )


@contextmanager
def mpi_executor(parser, enabled):
    """Yield an executor and worker count, or ``(None, 0)`` on worker ranks.

    Serial execution imports no MPI runtime. With --mpi, all ranks enter
    MPICommExecutor collectively; only rank 0 runs the surrounding generator
    code. One-rank execution uses the serial path without creating a worker
    thread. Context exit shuts workers down even if root-side validation or
    conversion raises an exception. MPI ranks are supplied by the launcher;
    this helper does not spawn additional processes.
    """
    if not enabled:
        yield None, 1
        return
    try:
        from mpi4py import MPI
        from mpi4py.futures import MPICommExecutor
    except (ImportError, RuntimeError) as error:
        parser.error(f"--mpi requires a working mpi4py installation: {error}")
    comm = MPI.COMM_WORLD
    if comm.Get_size() == 1:
        yield None, 1
        return
    with MPICommExecutor(comm, root=0) as executor:
        yield executor, comm.Get_size() - 1 if comm.Get_rank() == 0 else 0


def claim_output(path, source, reservation_dir=None):
    """Reserve one output for this MPI batch before opening or replacing it.

    Workers share a temporary reservation directory created by rank 0 on the
    output filesystem. Exclusive creation detects duplicate target filenames
    even after the earlier conversion finishes. Reservations are retained for
    the whole batch and removed only after every submitted task completes.
    Serial conversion has no reservation directory and keeps its existing
    behavior. Source records and HDF5 handles never pass through MPI.
    """
    if reservation_dir is None:
        return
    reservation = Path(reservation_dir) / Path(path).name
    try:
        with reservation.open("x") as file:
            file.write(str(source))
    except FileExistsError as error:
        raise ValueError(
            f"Multiple ACE inputs target {Path(path).name}; "
            "select one evaluation per output file"
        ) from error


# ======================================================================================
# File conversion and coordinated progress
# ======================================================================================


def _convert_input(converter, path, output_dir, args, kwargs, errors):
    """Run one worker task and return text output plus an expected error string.

    Redirect verbose output and warnings into per-file buffers so rank 0 can
    report them without interleaving workers' messages. Only the generator's
    declared conversion exceptions are collected; unexpected exceptions
    propagate through the future. Converters open and close all source and
    output files locally before this task returns.
    """
    stdout, stderr = StringIO(), StringIO()
    failure = None
    with (
        redirect_stdout(stdout),
        redirect_stderr(stderr),
        warnings.catch_warnings(record=True) as caught,
    ):
        try:
            converter(path, output_dir, *args, **kwargs)
        except errors as error:
            failure = str(error)
    for item in caught:
        stderr.write(
            warnings.formatwarning(
                item.message, item.category, item.filename, item.lineno, line=item.line
            )
        )
    return stdout.getvalue(), stderr.getvalue(), failure


def _report_conversion(result, progress):
    """Print a completed worker's buffered output on its original streams."""
    stdout, stderr, _ = result
    for message, stream in ((stdout, sys.stdout), (stderr, sys.stderr)):
        if message:
            progress.write(message, file=stream, end="")


def convert_inputs(
    paths,
    converter,
    output_dir,
    *,
    failures,
    args=(),
    kwargs=None,
    errors=(ValueError, OSError),
    verbose=False,
    executor=None,
    workers=1,
):
    """Convert files serially or schedule a bounded set of independent MPI tasks.

    Rank 0 owns this call, the progress bar, and ConversionErrors. At most
    one task per worker is submitted at a time; a completed task frees a slot
    for the next input regardless of input order. Fail-fast stops scheduling
    new tasks after the first reported error, drains already submitted work,
    and then reports failure. --keep-going attempts every input. All submitted
    tasks finish before temporary output reservations are removed.

    The serial path calls the converter directly, preserving exception and
    warning behavior. MPI adds reservation_dir to converter keyword arguments;
    each converter claims its actual target after interpreting the source.
    No conversion results or open data objects are transferred to rank 0.
    """
    paths, kwargs = list(paths), dict(kwargs or {})
    with tqdm(total=len(paths), disable=verbose, unit="file") as progress:
        if executor is None:
            for path in paths:
                progress.set_postfix_str(path.name)
                try:
                    converter(path, output_dir, *args, **kwargs)
                except errors as error:
                    failures.handle(path.name, error, progress=progress)
                progress.update()
            return
        with TemporaryDirectory(
            prefix=".mcdc-conversion-", dir=output_dir
        ) as directory:
            kwargs["reservation_dir"] = directory
            pending, next_input, first_failure = {}, 0, None

            def submit():
                """Assign the next input and retain its index for reporting."""
                nonlocal next_input
                path = paths[next_input]
                future = executor.submit(
                    _convert_input, converter, path, output_dir, args, kwargs, errors
                )
                pending[future] = (next_input, path)
                next_input += 1

            try:
                while next_input < min(workers, len(paths)):
                    submit()
                while pending:
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in sorted(completed, key=lambda item: pending[item][0]):
                        _, path = pending.pop(future)
                        result = future.result()
                        progress.set_postfix_str(path.name)
                        _report_conversion(result, progress)
                        progress.update()
                        if result[2] is not None:
                            if failures.keep_going:
                                failures.handle(path.name, result[2], progress=progress)
                            elif first_failure is None:
                                first_failure = path.name, result[2]
                    if first_failure is None:
                        while next_input < len(paths) and len(pending) < workers:
                            submit()
                if first_failure is not None:
                    failures.handle(*first_failure, progress=progress)
            finally:
                for future in pending:
                    future.cancel()
                running = [future for future in pending if not future.cancelled()]
                if running:
                    wait(running)


# ======================================================================================
# Conversion failure reporting
# ======================================================================================


class ConversionErrors:
    """Report the first failed input or collect failures for a final summary.

    Each generator catches its expected source-format and I/O exceptions and
    passes them to handle. Successful conversions remain the generator's
    responsibility. Both reporting modes terminate with exit status 1 when
    failures occur; finish returns normally when no failures were collected.
    """

    def __init__(self, parser, *, keep_going=False):
        self.parser = parser
        self.keep_going = keep_going
        self.failures = []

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
            self.parser.exit(1, f"{message}\n")
        self.failures.append(message)

    def finish(self):
        """Report every collected failure and exit unsuccessfully if any exist."""
        if self.failures:
            self.parser.exit(
                1,
                f"Conversion failed for {len(self.failures)} file(s):\n"
                + "\n".join(self.failures)
                + "\n",
            )
