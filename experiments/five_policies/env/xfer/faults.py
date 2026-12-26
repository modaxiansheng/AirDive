class EnvFault(RuntimeError):
    """Simulator, renderer or model process failure. Everything else raised by a controller counts as its loss."""
