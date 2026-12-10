"""Access to (gated) Hugging Face datasets.

The token comes from the standard Hugging Face places, never from arctica-bench itself: the
`HF_TOKEN` environment variable or the token `hf auth login` stores.
"""

from huggingface_hub import auth_check, get_token
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError


def check_access(repo_id: str) -> None:
    """Raise a `PermissionError` saying how to get access if the dataset can't be read."""
    url = f"https://huggingface.co/datasets/{repo_id}"
    try:
        auth_check(repo_id, repo_type="dataset")
    except (GatedRepoError, RepositoryNotFoundError) as e:
        how = (
            "request access on that page, and log in with `hf auth login` or set HF_TOKEN"
            if get_token() is None
            else "request access on that page with the account your Hugging Face token is of"
        )
        raise PermissionError(f"no access to the gated dataset {url}: {how}") from e
    except HfHubHTTPError as e:
        if e.response.status_code in (401, 403):
            raise PermissionError(
                f"no access to {url}: check the Hugging Face token (`hf auth login` or HF_TOKEN)"
            ) from e
        raise


def gdal_env() -> dict[str, str]:
    """GDAL config options for reading files of the datasets the token has access to.

    GDAL reads Cloud-Optimized GeoTIFFs over HTTP with range requests, fetching only the tiles
    it needs; the token goes in a header.
    """
    env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "GDAL_HTTP_MAX_RETRY": "5",
        "GDAL_HTTP_RETRY_DELAY": "2",
    }
    token = get_token()
    if token is not None:
        env["GDAL_HTTP_HEADERS"] = f"Authorization: Bearer {token}"
    return env
