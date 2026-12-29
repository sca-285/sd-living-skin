"""The same panel in the Extras tab: one finished picture, a batch or a folder.

The WebUI runs Extras through its own small script class, without the
processing object `p` the txt2img hook gets. Job stands in for it, so the one
hook in scripts/ does the work in both places.
"""

from __future__ import annotations

from types import SimpleNamespace


def controls(components, names):
    """The dict the host wants from ui(): name -> component, in hook order."""
    return dict(zip(names, components, strict=True))


def warn_if_applied(image, key, label):
    """Tell the user when the picture's own PNG info says this filter already
    ran on it, since a second pass doubles the look."""
    info = getattr(image, "info", None) or {}
    texts = [t for t in (info.get("parameters"), info.get("postprocessing")) if isinstance(t, str)]
    if not any(f"{key}: " in t for t in texts):
        return False
    message = f"{label} was already applied to this picture; Extras applies it a second time."
    print(f"[{label}] {message}")
    try:
        import gradio as gr
        from modules import shared
        if shared.state.job_count <= 1:  # a batch says it in the console only
            gr.Warning(message)
    except Exception:  # no page to show it on (API)
        pass
    return True


def run(script, pp, values):
    """Run the txt2img hook on an Extras picture."""
    job = SimpleNamespace(extra_generation_params={}, extra_result_images=[])
    script.postprocess_image_after_composite(job, pp, *values)
    pp.info.update(job.extra_generation_params)
    for image in job.extra_result_images:
        # Diagnostics ride along; the filters after this one must not touch them.
        pp.extra_images.append(pp.create_copy(image, nametags=["preview"], disable_processing=True))
    # Extras has no end-of-job hook, so models are parked after each picture.
    script.postprocess(job, None)
