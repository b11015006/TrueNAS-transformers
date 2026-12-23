"""The process that holds the loaded model. The app starts one to load a model and ends it to
unload: when a process exits, all its GPU memory and RAM are freed, whatever still references
the model. (In one process, unloading a FLUX 3 pipeline left 2.8 GiB of VRAM and 9.4 GiB of RAM
in use.)

Jobs and results are pickled through a pipe. Results hold no tensors: a CUDA tensor would tie
the app's own process to the model's memory.
"""

import atexit
import gc
import multiprocessing
import traceback

import torch

from . import backends, media

STOP_TIMEOUT = 15  # seconds to exit by itself before it is killed


class WorkerError(Exception):
    """A load or run failed; the message is for the user. ended: the process is gone, and the
    model with it."""

    def __init__(self, message, ended=False):
        super().__init__(message)
        self.ended = ended


class Worker:
    """A process with one model, loaded when this returns. One job at a time."""

    def __init__(self, library, *load_args):
        # Never fork: CUDA doesn't work in a forked child once the app has used it (the VRAM bar).
        ctx = multiprocessing.get_context("spawn")
        self._conn, theirs = ctx.Pipe()
        # Not a daemon: those can't have the child processes a pipeline's num_workers starts.
        self._process = ctx.Process(target=_serve, args=(theirs, library, *load_args),
                                    name="model")
        self._process.start()
        theirs.close()  # so that recv() fails, not waits, when the process dies
        atexit.register(self.stop)

        try:
            self._answer()
        except BaseException:
            self.stop()
            raise

    def alive(self):
        return self._process is not None and self._process.is_alive()

    def run(self, task, inputs, opts):
        """The backend's result (see backends/), with "raw" JSON-safe."""
        try:
            self._conn.send((task, inputs, opts))
        except OSError:
            pass  # it died; _answer() says how

        return self._answer()

    def stop(self):
        """End the process, and return once its memory is free."""
        if self._process is None:
            return

        atexit.unregister(self.stop)
        self._conn.close()  # an idle process exits on this
        self._process.join(STOP_TIMEOUT)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()

        self._process.close()
        self._process = None

    def _answer(self):
        try:
            result, error, out_of_memory = self._conn.recv()
        except (EOFError, OSError):
            assert self._process is not None  # only stop() clears it
            self._process.join(STOP_TIMEOUT)
            code = self._process.exitcode
            self.stop()
            why = " It was killed, probably for using too much RAM." if code == -9 else ""
            raise WorkerError(f"the model's process ended unexpectedly (exit code {code}).{why}",
                              ended=True) from None

        if out_of_memory:  # start clean: an error can leave parts of the model on the GPU
            self.stop()

        if error:
            raise WorkerError(error, ended=out_of_memory)

        return result


# In the model's process:

def _serve(conn, library, *load_args):
    backend = backends.get(library)
    pipe = _reply(conn, lambda: backend.load(*load_args), send_result=False)
    if pipe is None:
        return

    while True:
        try:
            job = conn.recv()
        except (EOFError, OSError):  # stop(), or the app is gone
            return

        _reply(conn, lambda: _run(backend, pipe, *job))
        del job

        # Outside _reply(), whose exception would keep a failed run's tensors alive.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _reply(conn, work, send_result=True):
    """Do the work and send (result, error, out of memory?). Returns the result, None if it
    failed."""
    try:
        result = work()
        conn.send((result if send_result else None, None, False))
        return result
    except Exception as e:
        traceback.print_exc()
        conn.send((None, _explain(e), isinstance(e, torch.OutOfMemoryError)))


def _run(backend, pipe, task, inputs, opts):
    out = backend.run(pipe, task, inputs, opts)
    images = list(out.get("images") or [])
    raw = media.to_jsonable(out["raw"], images if not images else [])
    return {**out, "raw": raw, "images": images}


def _explain(e):
    if isinstance(e, torch.OutOfMemoryError):
        return ("not enough GPU memory. Under Load settings, set Offloading to model and turn on "
                "VAE tiling, or try a smaller image.")

    return f"{type(e).__name__}: {e}"
