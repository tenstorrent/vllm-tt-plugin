# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""The HTTP side of a serving process in a thread of its own (the standalone server on the device, the admin port
under vLLM): the thread that built the model keeps the device."""

from __future__ import annotations

import asyncio
import logging
import threading
import time

from aiohttp import web

log = logging.getLogger("hy4.serve.decode_server")


class HttpThread:
    """The HTTP side in a thread of its own, so that the process's MAIN thread is the one that owns the model."""

    def __init__(self, app: web.Application, host: str, port: int):
        self.app, self.host, self.port = app, host, port
        self._up, self._err, self._aio, self._stop = threading.Event(), None, None, None
        self._thread = threading.Thread(target=self._run, name="http", daemon=True)

    def _run(self) -> None:
        aio = self._aio = asyncio.new_event_loop()
        asyncio.set_event_loop(aio)
        self._stop = asyncio.Event()

        async def main():
            runner = web.AppRunner(self.app, handle_signals=False, handler_cancellation=True)
            try:
                await runner.setup()
                await web.TCPSite(runner, self.host, self.port).start()
            except BaseException as e:  # the port is taken, ...: start() raises it in the main thread
                self._err = e
                self._up.set()
                await runner.cleanup()
                return
            self._up.set()
            await self._stop.wait()
            await runner.cleanup()

        try:
            aio.run_until_complete(main())
        finally:
            self._up.set()
            aio.close()

    def start(self) -> None:
        self._thread.start()
        self._up.wait()
        if self._err is not None:
            raise self._err

    def stop(self) -> None:
        """End the HTTP side (its handlers have returned: the loop ended their requests) and wait for the thread."""
        t0 = time.time()
        while self._thread.is_alive():
            try:
                self._aio.call_soon_threadsafe(self._stop.set)
            except RuntimeError:  # the event loop is closed already
                pass
            self._thread.join(30.0)
            if self._thread.is_alive():
                log.warning("waiting for the HTTP thread to end (%.0f s)", time.time() - t0)
