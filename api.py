import httpx
import asyncio
import logging
import os
import shutil
from typing import List, Optional, Any

# =============================================================================
# Custom Exceptions
# =============================================================================

class RivenAPIError(Exception):
    """Raised for structured errors from the Riven backend, TMDB, MDBList, etc."""
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_text: str | None = None,
        endpoint: str | None = None,
        original_exception: Exception | None = None,
    ):
        self.status_code = status_code
        self.response_text = response_text
        self.endpoint = endpoint
        self.original_exception = original_exception
        super().__init__(message)

    def __str__(self) -> str:
        parts = [super().__str__()]
        if self.status_code:
            parts.append(f"status={self.status_code}")
        if self.endpoint:
            parts.append(f"endpoint={self.endpoint}")
        return " | ".join(parts)


class RivenAPI:
    """Centralized async client for Riven backend, TMDB, and related services."""

    DEFAULT_USER_AGENT = (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36"
    )

    def __init__(self, be_base_url: str, fe_base_url: str, timeout: float = 10.0):
        headers = {
            "User-Agent": self.DEFAULT_USER_AGENT,
            "Accept": "*/*",
            "Referer": f"{be_base_url}/scalar",
        }

        # PERFORMANCE FIX: Increased connection limits to prevent API flooding
        limits = httpx.Limits(max_keepalive_connections=50, max_connections=200)

        self.client = httpx.AsyncClient(
            follow_redirects=True,
            timeout=timeout,
            headers=headers,
            limits=limits,
        )

        self.be_base_url = be_base_url.rstrip("/")
        self.fe_base_url = fe_base_url.rstrip("/")
        self.api_base_path = "/api/v1"
        self.tmdb_base_url = "https://api.themoviedb.org/3"
        self.mdblist_base_url = "https://api.mdblist.com"
        self.logger = logging.getLogger("Riven.API")
        self.logger.propagate = True
        self.chafa_semaphore = asyncio.Semaphore(3)
        self._default_timeout = timeout

    # -------------------------------------------------------------------------
    # Internal Request Helpers (the heart of the refactor)
    # -------------------------------------------------------------------------

    async def _request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        data: Any = None,
        timeout: float | None = None,
        stream: bool = False,
        max_retries: int = 2,
        **kwargs,
    ) -> httpx.Response:
        """
        Centralized async request helper with basic retry for transient errors.
        Raises RivenAPIError on persistent failures.
        """
        request_headers = {**self.client.headers, **(headers or {})}
        req_timeout = timeout if timeout is not None else self._default_timeout

        log_context = f"{method.upper()} {url}"
        if params:
            log_context += f" | params={list(params.keys()) if isinstance(params, dict) else params}"

        last_exception = None

        for attempt in range(max_retries + 1):
            try:
                if stream:
                    # Streaming is handled by caller; no retry inside stream for simplicity
                    return await self.client.stream(
                        method,
                        url,
                        headers=request_headers,
                        params=params,
                        json=json,
                        data=data,
                        timeout=req_timeout,
                        **kwargs,
                    )

                resp = await self.client.request(
                    method,
                    url,
                    headers=request_headers,
                    params=params,
                    json=json,
                    data=data,
                    timeout=req_timeout,
                    **kwargs,
                )

                if resp.status_code >= 500 and attempt < max_retries:
                    # Retry on server errors
                    self.logger.warning(
                        f"Transient server error on {log_context} (attempt {attempt+1}/{max_retries+1})"
                    )
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue

                if resp.status_code >= 400:
                    self.logger.warning(
                        f"API error: {log_context} -> HTTP {resp.status_code} "
                        f"{resp.text[:150] if resp.text else ''}"
                    )
                    raise RivenAPIError(
                        f"HTTP {resp.status_code}",
                        status_code=resp.status_code,
                        response_text=resp.text,
                        endpoint=url,
                    )

                if attempt > 0:
                    self.logger.info(f"Request succeeded after {attempt} retries: {log_context}")

                return resp

            except (httpx.ConnectError, httpx.TimeoutException) as e:
                last_exception = e
                if attempt < max_retries:
                    self.logger.warning(
                        f"Transient network error on {log_context} (attempt {attempt+1}) - retrying..."
                    )
                    await asyncio.sleep(0.4 * (attempt + 1))
                    continue
                self.logger.error(f"Persistent network error on {log_context}: {e}")
                raise RivenAPIError(
                    f"Request failed after retries: {e}",
                    endpoint=url,
                    original_exception=e,
                ) from e

            except Exception as e:
                # Non-retryable
                self.logger.error(f"Unexpected error on {log_context}: {e}")
                raise RivenAPIError(
                    f"Request failed: {e}",
                    endpoint=url,
                    original_exception=e,
                ) from e

        # Should not reach here normally
        raise RivenAPIError(
            "Request failed after all retries",
            endpoint=url,
            original_exception=last_exception,
        )

    async def _be_request(
        self,
        method: str,
        path: str,
        *,
        riven_key: str | None = None,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        """Helper for Riven Backend (/api/v1) requests."""
        url = f"{self.be_base_url}{path}"
        req_headers = headers or {}
        if riven_key:
            req_headers["x-api-key"] = str(riven_key)

        return await self._request(
            method, url, headers=req_headers, params=params, json=json, timeout=timeout
        )

    async def _tmdb_request(
        self,
        path: str,
        *,
        token: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        """Helper for TMDB requests."""
        url = f"{self.tmdb_base_url}{path}"
        headers = {"Authorization": f"Bearer {token}"}
        return await self._request("GET", url, headers=headers, params=params, timeout=timeout)

    # -------------------------------------------------------------------------
    # Public API Methods (being migrated to use the helpers above)
    # -------------------------------------------------------------------------

    async def get_mdblist_items(self, list_url_or_id: str, api_key: Optional[str] = None):
        """
        Fetch items from an MDBList list.
        Requires a personal MDBList API key (passed in). No more hardcoded key.
        """
        if not api_key:
            return None, (
                "MDBList API key not provided. "
                "Pass your personal key (free at https://mdblist.com) or disable the feature."
            )

        # Handle full URL or just the "user/listname" string
        path = (
            list_url_or_id.replace("https://mdblist.com/lists/", "")
            .replace("https://api.mdblist.com/lists/", "")
            .strip("/")
        )

        url = f"{self.mdblist_base_url}/lists/{path}/items/"
        all_mdb_items = {"movies": [], "shows": []}
        limit = 1000
        offset = 0

        while True:
            params = {"apikey": api_key, "limit": limit, "offset": offset}

            self.logger.debug(f"get_mdblist_items: URL={url}, Offset={offset}")

            try:
                resp = await self._request("GET", url, params=params)
                data = resp.json()
                movies = data.get("movies", [])
                shows = data.get("shows", [])

                if not movies and not shows:
                    break

                all_mdb_items["movies"].extend(movies)
                all_mdb_items["shows"].extend(shows)

                if len(movies) + len(shows) < limit:
                    break

                offset += limit

                if offset > 50000:
                    break

            except RivenAPIError as e:
                self.logger.error(f"get_mdblist_items error: {e}")
                return None, str(e)

        return all_mdb_items, None

    async def resolve_tmdb_id(self, item: dict, token: str) -> Optional[int]:
        tmdb_id = item.get("tmdb_id") or (item.get("parent_ids") or {}).get("tmdb_id")
        if tmdb_id: return int(tmdb_id)
        
        media_type = item.get("type", "movie")
        external_id = item.get("tvdb_id") or (item.get("parent_ids") or {}).get("tvdb_id")
        if not external_id:
            external_id = item.get("imdb_id") or (item.get("parent_ids") or {}).get("imdb_id")
            source_type = "imdb_id"
        else:
            source_type = "tvdb_id"

        if not external_id:
            if media_type == "show": external_id = item.get("id"); source_type = "tvdb_id"
            elif media_type == "movie": return int(item.get("id"))

        if external_id:
            resolved_id, _ = await self.find_tmdb_id(str(external_id), source_type, token)
            if resolved_id: return int(resolved_id)
        return None

    async def bulk_action(self, action: str, item_ids: List[str], riven_key: str):
        """Perform bulk actions (remove, reset, retry) on items."""
        path = f"{self.api_base_path}/items/{action}"
        method = "DELETE" if action == "remove" else "POST"
        payload = {"ids": item_ids}

        try:
            resp = await self._be_request(
                method, path, riven_key=riven_key, json=payload
            )
            return True, resp.json()
        except RivenAPIError as e:
            return False, str(e)

    async def get_item_by_id(self, media_type: str, media_id: str, riven_key: str, extended: bool = False):
        """Fetch a single item by its Riven ID."""
        path = f"{self.api_base_path}/items/{media_id}"
        params = {"media_type": media_type}
        if extended:
            params["extended"] = "true"

        try:
            resp = await self._be_request("GET", path, riven_key=riven_key, params=params)
            return resp.json()
        except RivenAPIError:
            return None

    async def add_item(self, media_type: str, id_type: str, item_id: str, riven_key: str):
        """Add a single item to the library."""
        path = f"{self.api_base_path}/items/add"
        payload = {"media_type": media_type, id_type: [str(item_id)]}

        try:
            resp = await self._be_request("POST", path, riven_key=riven_key, json=payload)
            return True, resp.json()
        except RivenAPIError as e:
            return False, str(e)

    async def bulk_add_items(self, media_type: str, id_type: str, item_ids: List[str], riven_key: str):
        """Bulk add many items at once."""
        path = f"{self.api_base_path}/items/add"
        payload = {
            "media_type": media_type,
            "tmdb_ids": item_ids if id_type == "tmdb_ids" else [],
            "tvdb_ids": item_ids if id_type == "tvdb_ids" else [],
        }

        try:
            resp = await self._be_request("POST", path, riven_key=riven_key, json=payload)
            return True, resp.json()
        except RivenAPIError as e:
            return False, str(e)

    async def delete_item(self, item_id: int, riven_key: str):
        return await self.bulk_action("remove", [str(item_id)], riven_key)

    async def reset_item(self, item_id: int, riven_key: str):
        return await self.bulk_action("reset", [str(item_id)], riven_key)

    async def retry_item(self, item_id: int, riven_key: str):
        return await self.bulk_action("retry", [str(item_id)], riven_key)

    async def get_items(
        self,
        riven_key: str,
        limit: int = 50,
        page: int = 1,
        sort: Optional[str] = None,
        search: Optional[str] = None,
        extended: bool = False,
        count_only: bool = False,
        item_type: Optional[str] = None,
        states: Optional[List[str]] = None,
        timeout: Optional[float] = None,
    ):
        """Main library listing endpoint with filtering/pagination."""
        path = f"{self.api_base_path}/items"
        params: dict[str, Any] = {
            "limit": limit,
            "page": page,
            "extended": extended,
            "count_only": count_only,
        }
        if sort:
            params["sort"] = sort
        if search:
            params["search"] = search
        if item_type:
            params["type"] = item_type
        if states:
            params["states"] = states

        try:
            resp = await self._be_request(
                "GET", path, riven_key=riven_key, params=params, timeout=timeout
            )
            return resp.json(), None
        except RivenAPIError as e:
            return None, str(e)

    async def get_direct_logs(self, riven_key: str):
        """Fetch recent logs directly from the backend."""
        try:
            resp = await self._be_request("GET", f"{self.api_base_path}/logs", riven_key=riven_key)
            return resp.json().get("logs", []), None
        except RivenAPIError as e:
            return None, str(e)

    async def upload_logs(self, riven_key: str):
        """Trigger log upload and return the resulting URL."""
        try:
            resp = await self._be_request("POST", f"{self.api_base_path}/upload_logs", riven_key=riven_key)
            return resp.json().get("url"), None
        except RivenAPIError as e:
            return None, str(e)

    async def get_logs_from_url(self, url: str):
        """Fetch raw logs from a previously uploaded URL."""
        try:
            resp = await self._request("GET", url)
            return resp.text, None
        except RivenAPIError as e:
            return None, str(e)

    async def login(self, username, password):
        """Emulates SvelteKit login with mandatory Origin headers to bypass CSRF protection."""
        base = self.fe_base_url
        url = f"{base}/auth/login?/login"

        headers = {
            "accept": "application/json",
            "content-type": "application/x-www-form-urlencoded",
            "x-sveltekit-action": "true",
            "Origin": base,  # CRITICAL: Must match ORIGIN env var in Docker
            "Referer": f"{base}/auth/login",
            "User-Agent": self.DEFAULT_USER_AGENT,
        }

        data = {
            "username": username,
            "password": password,
            "__superform_id": "loginForm",
        }

        try:
            self.logger.info(f"Attempting FE Login: {url} with Origin: {base}")
            resp = await self._request("POST", url, headers=headers, data=data)

            # SvelteKit returns cookies in the 'set-cookie' header (shared client)
            token = self.client.cookies.get("riven.session_token")
            if token:
                self.logger.info("FE Login Successful: Session token acquired.")
                return True, token

            return False, f"Status {resp.status_code}. Body: {resp.text[:200]}"
        except RivenAPIError as e:
            return False, str(e)
        except Exception as e:
            return False, str(e)

    async def scrape_stream(self, media_type: str, tmdb_id: int, riven_key: str, item_id: str = None, tvdb_id: Optional[int] = None, overrides: dict = None):
        """Consume SSE stream from the frontend. Yields raw lines for debugging."""
        import json

        base = self.fe_base_url
        url = f"{base}/api/scrape_stream"
        params = {"media_type": media_type, "tmdb_id": str(tmdb_id)}
        if item_id:
            params["item_id"] = str(item_id)
        if tvdb_id:
            params["tvdb_id"] = str(tvdb_id)
        if overrides:
            params["ranking_overrides"] = json.dumps(overrides, separators=(",", ":"))

        headers = {
            "Accept": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }

        try:
            # Use our centralized _request with stream=True
            async with self._request(
                "GET", url, headers=headers, params=params, timeout=120.0, stream=True
            ) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    yield f"error: HTTP {response.status_code}. Body: {body}"
                    return
                async for line in response.aiter_lines():
                    yield line
        except RivenAPIError as e:
            yield f"error: {str(e)}"
        except Exception as e:
            yield f"error: {str(e)}"

    async def start_scrape_session(self, media_type: str, magnet: str, tmdb_id: int, riven_key: str, riven_item_id: str = None, tvdb_id: Optional[int] = None):
        """Initializes a scrape session. Endpoint: /api/v1/scrape/start_session."""
        path = f"{self.api_base_path}/scrape/start_session"
        params = {
            "media_type": media_type,
            "magnet": magnet,
            "tmdb_id": str(tmdb_id),
        }
        if riven_item_id:
            params["item_id"] = str(riven_item_id)
        if tvdb_id:
            params["tvdb_id"] = str(tvdb_id)

        self.logger.info(f"SESSION START: {self.be_base_url}{path} | Params: {params}")

        try:
            resp = await self._be_request(
                "POST", path, riven_key=riven_key, params=params
            )
            return resp.json(), None
        except RivenAPIError as e:
            return None, str(e)

    async def parse_torrent_titles(self, titles: list, riven_key: str):
        """Parse torrent titles using the backend's parser."""
        try:
            resp = await self._be_request(
                "POST", f"{self.api_base_path}/scrape/parse", riven_key=riven_key, json=titles
            )
            return resp.json(), None
        except RivenAPIError as e:
            return None, str(e)

    async def get_poster_chafa(self, poster_url: str, width: int = 80, height: Optional[int] = None):
        """Download a poster and convert it to terminal art using chafa (rate-limited).

        Gracefully handles environments where chafa is not installed.
        """
        # Early check for chafa availability (cross-platform friendly; use resolved path for exec reliability)
        chafa_cmd = shutil.which("chafa")
        if not chafa_cmd:
            return None, "chafa not found in PATH"

        async with self.chafa_semaphore:
            try:
                async with self._request("GET", poster_url, stream=True) as response:
                    if response.status_code != 200:
                        return None, "Error"

                    size = f"{width}x{height}" if height else f"{width}x"
                    env = os.environ.copy()
                    env["TERM"] = "xterm-256color"

                    process = await asyncio.create_subprocess_exec(
                        chafa_cmd,
                        "--format",
                        "symbols",
                        "--size",
                        size,
                        "-",
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        env=env,
                    )

                    async for chunk in response.aiter_bytes():
                        process.stdin.write(chunk)
                    await process.stdin.drain()
                    process.stdin.close()

                    stdout, _ = await process.communicate()
                    return stdout.decode(), None

            except RivenAPIError as e:
                return None, str(e)
            except Exception as e:
                return None, str(e)

    async def search_tmdb(self, query: str, token: str):
        """Search TMDB for movies and shows."""
        try:
            resp = await self._tmdb_request(
                "/search/multi", token=token,
                params={"query": query, "include_adult": "false"}
            )
            results = [i for i in resp.json().get("results", []) if i.get("media_type") != "person"]
            return results, None
        except RivenAPIError as e:
            return None, str(e)

    async def get_tmdb_details(self, media_type: str, tmdb_id: int, token: str):
        """Get detailed TMDB metadata for a specific item."""
        try:
            resp = await self._tmdb_request(
                f"/{media_type}/{tmdb_id}", token=token,
                params={"append_to_response": "external_ids"}
            )
            return resp.json(), None
        except RivenAPIError as e:
            return None, str(e)

    async def find_tmdb_id(self, external_id: str, source: str, token: str):
        """Resolve an external ID (tvdb/imdb) to a TMDB ID."""
        try:
            resp = await self._tmdb_request(
                f"/find/{external_id}", token=token,
                params={"external_source": source}
            )
            data = resp.json()
            for key in ["movie_results", "tv_results"]:
                if data.get(key):
                    return data[key][0].get("id"), None
            return None, "Not found"
        except RivenAPIError as e:
            return None, str(e)

    async def get_tmdb_trending(self, token: str):
        """Get today's trending content from TMDB."""
        try:
            resp = await self._tmdb_request("/trending/all/day", token=token)
            return resp.json().get("results", []), None
        except RivenAPIError as e:
            return None, str(e)

    async def get_stats(self, riven_key: str):
        """Get Riven backend statistics."""
        try:
            resp = await self._be_request("GET", f"{self.api_base_path}/stats", riven_key=riven_key)
            return resp.json(), None
        except RivenAPIError as e:
            return None, str(e)

    async def get_tmdb_genres(self, token: str):
        """Fetch and merge movie + TV genres from TMDB."""
        genres = {}
        try:
            for t in ["movie", "tv"]:
                resp = await self._tmdb_request(f"/genre/{t}/list", token=token)
                for g in resp.json().get("genres", []):
                    genres[g["id"]] = g["name"]
            return genres, None
        except RivenAPIError as e:
            return {}, str(e)

    async def get_services(self, riven_key: str):
        """Get configured services from the backend."""
        try:
            resp = await self._be_request("GET", f"{self.api_base_path}/services", riven_key=riven_key)
            return resp.json(), None
        except RivenAPIError as e:
            return None, str(e)

    async def get_health(self, riven_key: str):
        """Get backend health status."""
        try:
            resp = await self._be_request("GET", f"{self.api_base_path}/health", riven_key=riven_key)
            return resp.json(), None
        except RivenAPIError as e:
            return None, str(e)

    async def shutdown(self):
        await self.client.aclose()

    async def get_calendar(self, riven_key: str):
        """Fetch calendar data from the backend."""
        try:
            resp = await self._be_request("GET", f"{self.api_base_path}/calendar", riven_key=riven_key)
            return resp.json(), None
        except RivenAPIError as e:
            return None, str(e)

    async def get_settings(self, riven_key: str, use_fe: bool = False):
        """
        Fetch all settings. When use_fe=True, hits the frontend port
        (useful for priming a scrape session).
        """
        base = self.fe_base_url if use_fe else self.be_base_url
        path = f"{self.api_base_path}/settings/get/all"

        try:
            resp = await self._be_request(
                "GET", path, riven_key=riven_key, timeout=self._default_timeout
            )
            return resp.json(), None
        except RivenAPIError as e:
            # Preserve the more detailed error format this method used to return
            if e.status_code:
                return None, f"HTTP {e.status_code} from {base}{path}"
            return None, str(e)

    async def update_settings(self, settings_data: dict, riven_key: str):
        """Update backend settings."""
        try:
            resp = await self._be_request(
                "POST", f"{self.api_base_path}/settings/set/all", riven_key=riven_key, json=settings_data
            )
            return resp.json(), None
        except RivenAPIError as e:
            return None, str(e)

    async def get_schema(self, riven_key: str):
        """Fetch the settings schema from the backend."""
        try:
            resp = await self._be_request("GET", f"{self.api_base_path}/settings/schema", riven_key=riven_key)
            return resp.json(), None
        except RivenAPIError as e:
            return None, str(e)
    
    async def scrape_session_action(self, session_id: str, action: str, riven_key: str, data: dict = None):
        """Unified replacement for all scrape session actions (abort, select_files, etc.)."""
        path = f"{self.api_base_path}/scrape/session/{session_id}"
        payload = {"action": action}
        if data:
            payload.update(data)

        try:
            resp = await self._be_request(
                "POST", path, riven_key=riven_key, json=payload
            )
            return True, resp.json()
        except RivenAPIError as e:
            return False, str(e)

    # --- Compatibility wrappers for the manual TV scrape finalization path ---
    # These delegate to the unified scrape_session_action. The TV manual scrape
    # flow in riven_tui.py still calls these directly (should eventually be
    # consolidated, but these prevent immediate AttributeError crashes).

    async def select_scrape_file(self, session_id: str, payload: dict, riven_key: str):
        """Compatibility wrapper."""
        return await self.scrape_session_action(session_id, "select_files", riven_key, {"files": payload})

    async def update_scrape_attributes(self, session_id: str, file_mapping: dict, riven_key: str):
        """Compatibility wrapper."""
        return await self.scrape_session_action(session_id, "update_attributes", riven_key, {"mapping": file_mapping})

    async def complete_scrape_session(self, session_id: str, riven_key: str):
        """Compatibility wrapper."""
        return await self.scrape_session_action(session_id, "complete", riven_key)
    
    
