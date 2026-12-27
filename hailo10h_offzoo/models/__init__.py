def reference(family, model_dir):
    """The plain-torch reference of a model family (PC side: needs torch and safetensors)."""
    if family == "lfm2":
        from .lfm2_ref import LfmRef
        return LfmRef(model_dir)
    if family == "llama":
        from .llama import LlamaRef
        return LlamaRef(model_dir)
    raise ValueError(f"no reference for family {family!r}")
