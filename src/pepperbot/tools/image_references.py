import re


def resolve_references(args, limit, message_images, load_image):
    """Resolve ordered references; message_images returns None for an unknown message."""
    if set(args) - {"description", "references"}:
        raise ValueError('image_edit accepts only description and references, e.g. references=[{"msg_id":"m12"}].')
    if not isinstance(args.get("description"), str) or not args["description"].strip():
        raise ValueError("description must be non-empty text.")
    refs = args.get("references")
    if not isinstance(refs, list) or not refs:
        raise ValueError('references must be a non-empty array, e.g. [{"msg_id":"m12"}].')
    if len(refs) > limit:
        raise ValueError(f"This image_edit configuration allows at most {limit} reference image(s); received {len(refs)}. Ask which references to use.")
    result = []
    for pos, ref in enumerate(refs, 1):
        who = f"Reference {pos}"
        if not isinstance(ref, dict) or set(ref) - {"msg_id", "image_index"}:
            raise ValueError(f"{who}: expected an object with msg_id and optional image_index.")
        mid = ref.get("msg_id")
        if not isinstance(mid, str) or not re.fullmatch(r"m[0-9]+", mid):
            raise ValueError(f'{who}: msg_id must be an internal message ID such as "m12".')
        images = message_images(mid)
        if images is None:
            raise ValueError(f"{who}: message {mid} not found in this thread.")
        if not images:
            raise ValueError(f"{who}: message {mid} contains no images.")
        if len(images) > 1 and "image_index" not in ref:
            raise ValueError(f"{who}: {mid} contains {len(images)} images; specify image_index (1–{len(images)}).")
        index = ref.get("image_index", 1)
        if type(index) is not int or not 1 <= index <= len(images):
            raise ValueError(f"{who}: image_index for {mid} must be an integer from 1 to {len(images)}.")
        image = load_image(images[index - 1])
        if not image:
            raise ValueError(f"{who}: image {index} in {mid} is unavailable; ask for it to be resent.")
        result.append(image)
    return result
