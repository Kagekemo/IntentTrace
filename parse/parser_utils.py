from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit


@dataclass
class ClientConfig:
    api_key: str
    model: str
    base_url: str
    temperature: float | None = None
    max_tokens: int | None = None


def build_base_url(
    base_url: str | None,
    host: str | None,
    port: int | None,
    api_path: str,
) -> str:
    if base_url:
        if port is None:
            return base_url
        parsed = urlsplit(base_url)
        if not parsed.scheme:
            parsed = urlsplit(f"http://{base_url}")
        hostname = parsed.hostname or "127.0.0.1"
        credentials = ""
        if parsed.username and parsed.password:
            credentials = f"{parsed.username}:{parsed.password}@"
        elif parsed.username:
            credentials = f"{parsed.username}@"
        netloc = f"{credentials}{hostname}:{port}"
        return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))

    normalized_host = host or "http://127.0.0.1"
    if not normalized_host.startswith("http://") and not normalized_host.startswith("https://"):
        normalized_host = f"http://{normalized_host}"

    if port is not None:
        parsed_host = urlsplit(normalized_host)
        hostname = parsed_host.hostname or "127.0.0.1"
        credentials = ""
        if parsed_host.username and parsed_host.password:
            credentials = f"{parsed_host.username}:{parsed_host.password}@"
        elif parsed_host.username:
            credentials = f"{parsed_host.username}@"
        netloc = f"{credentials}{hostname}:{port}"
        normalized_host = urlunsplit(
            (parsed_host.scheme, netloc, parsed_host.path, parsed_host.query, parsed_host.fragment)
        )

    normalized_api_path = api_path if api_path.startswith("/") else f"/{api_path}"
    return f"{normalized_host.rstrip('/')}{normalized_api_path}"