"""Thin JSON-RPC client for BalatroBot."""

import http.client
import json
import time


class ApiError(Exception):
    """The game understood the request and refused it."""

    def __init__(self, name: str, message: str):
        super().__init__(f"{name}: {message}")
        self.name = name
        self.message = message


class NoReply(Exception):
    """The game accepted the request but never answered (the mod can miss its cue)."""


class GameGone(Exception):
    """Nothing is listening: the game has crashed or been closed."""


class Client:
    def __init__(self, host: str = "127.0.0.1", port: int = 12346):
        self.host, self.port = host, port

    def call(self, method: str, timeout: float = 20.0, **params) -> dict:
        body = json.dumps({"jsonrpc": "2.0", "method": method, "params": params, "id": 1})
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request("POST", "/", body, {"Content-Type": "application/json"})
            reply = json.loads(conn.getresponse().read())
        except TimeoutError as e:
            raise NoReply(f"{method} got no reply in {timeout}s") from e
        except (OSError, http.client.HTTPException) as e:
            raise GameGone(f"{method}: {e!r}") from e
        except ValueError as e:
            raise NoReply(f"{method} returned malformed JSON") from e
        finally:
            conn.close()
        if "error" in reply:
            err = reply["error"]
            raise ApiError((err.get("data") or {}).get("name", "UNKNOWN"), err.get("message", ""))
        return reply["result"]

    def wait_until_up(self, poll: float = 5.0) -> None:
        """Block until the game answers, so a restart of Balatro resumes training."""
        announced = False
        while True:
            try:
                self.call("health", timeout=5)
                return
            except (GameGone, NoReply):
                if not announced:
                    print(f"Waiting for Balatro on {self.host}:{self.port} ...", flush=True)
                    announced = True
                time.sleep(poll)
