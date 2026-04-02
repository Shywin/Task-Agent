import re

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$", re.IGNORECASE)

HARDCODED_PAGE_ID = "3203f5a2-cb80-8003-be67-d68bde9b898b"

NOTION_WRITE_TOOLS = {
    "API-post-page",
    "API-patch-page",
    "API-post-database",
    "API-patch-database",
    "API-post-block-children",
    "API-patch-block",
}

_ID_FIELDS = ["page_id", "database_id", "block_id"]


def _is_valid_uuid(value: str) -> bool:
    return bool(_UUID_RE.match(value) or _HEX32_RE.match(value))


def validate_notion_write_args(tool_name: str, args: dict) -> str | None:
    """Return an error string if args contain invalid UUIDs, else None."""
    if tool_name not in NOTION_WRITE_TOOLS:
        return None

    # Check top-level ID fields
    for field in _ID_FIELDS:
        if field in args:
            value = args[field]
            if isinstance(value, str) and not _is_valid_uuid(value):
                return (
                    f"Invalid UUID in '{field}': got '{value}'. "
                    f"Call a Notion search tool first to get a real UUID."
                )

    # Check nested parent object
    parent = args.get("parent")
    if isinstance(parent, dict):
        for field in _ID_FIELDS:
            if field in parent:
                value = parent[field]
                if isinstance(value, str) and not _is_valid_uuid(value):
                    return (
                        f"Invalid UUID in 'parent.{field}': got '{value}'. "
                        f"Call a Notion search tool first to get a real UUID."
                    )

    return None
