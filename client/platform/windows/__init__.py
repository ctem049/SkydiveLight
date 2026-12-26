"""Windows device implementations. Importing this package never opens a desktop."""

from client.defaults import KEY_MAPPING as DEFAULT_MAPPING, PASTE_READ_MS

KEY_MAPPINGS = ("paired", "scan", "vk", "navigation")


def bind_api(dll, name, result, *arguments):
    """Declare a signature on the caller's DLL instance. No shared handles or lazy loads."""
    function = getattr(dll, name)
    function.argtypes, function.restype = arguments, result
    return function
