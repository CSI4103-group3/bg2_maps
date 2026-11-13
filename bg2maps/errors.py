"""Exceptions raised by bg2maps parsers and the resource store."""


class Bg2MapsError(Exception):
    """Base class for all bg2maps errors."""


class FormatError(Bg2MapsError):
    """A file does not match its expected format signature or layout."""


class UnsupportedFormatError(Bg2MapsError):
    """A resource uses a format variant this tool does not implement.

    The message names the unsupported variant so callers can report it
    explicitly instead of silently inventing geometry.
    """


class ResourceNotFoundError(Bg2MapsError):
    """A required resource is absent from chitin.key or its BIFF container."""
