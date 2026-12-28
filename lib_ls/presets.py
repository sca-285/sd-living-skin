"""Retouch presets. Each is the full set of controls (the defaults, then its
changes), so one never inherits leftovers from another. How the skin is
found (delicate skin, skin match, the mask preview) is your own pick and
stays put. They are deliberately light: a retouch should not be noticed."""

from .controls import DEFAULTS

CUSTOM = "Custom"
NOT_IN_PRESETS = {"delicate", "tolerance", "any_colour", "show_mask"}

_P = {
    "Natural": dict(),
    "Clean Even Tone": dict(
        even_tone=0.45, even_colour=0.40, wrinkles=0.10, eye_detail=0.10),
    "Soft Beauty": dict(
        even_tone=0.55, even_colour=0.40, wrinkles=0.30, pores=0.90, glow=0.25, eye_detail=0.25),
    "Editorial Detail": dict(
        even_tone=0.20, even_colour=0.20, wrinkles=0.05, pores=1.25, add_texture=0.10, eye_detail=0.40),
    "Matte Studio": dict(
        even_tone=0.35, even_colour=0.25, wrinkles=0.10, shine=0.70, eye_detail=0.15),
    "Flash Fix": dict(
        even_tone=0.30, even_colour=0.45, wrinkles=0.10, warmth=0.10, shine=0.85, eye_detail=0.10),
    "Real Skin Restore": dict(
        even_tone=0.05, even_colour=0.10, wrinkles=0.0, pores=1.15, add_texture=0.45, pigmentation=0.25,
        eye_detail=0.15),
    "Mature Skin": dict(
        even_tone=0.25, even_colour=0.25, wrinkles=0.20, pores=1.05, eye_detail=0.15),
    "Body Skin": dict(
        even_tone=0.35, even_colour=0.30, wrinkles=0.10, add_texture=0.20, pigmentation=0.10,
        eye_detail=0.05),
    "Sun-Kissed": dict(
        even_tone=0.25, even_colour=0.10, pores=1.05, add_texture=0.15, pigmentation=0.45, glow=0.30,
        eye_detail=0.15),
    "Freckled": dict(
        even_tone=0.15, even_colour=0.05, pores=1.10, add_texture=0.20, texture_scale=0.90, pigmentation=0.75,
        eye_detail=0.15),
    "Rugged Texture": dict(
        even_tone=0.10, even_colour=0.15, wrinkles=0.0, pores=1.35, add_texture=0.30, texture_scale=1.30,
        shine=0.30, eye_detail=0.30),
    "Glass Skin": dict(
        even_tone=0.55, even_colour=0.45, wrinkles=0.20, pores=0.85, glow=0.45, eye_detail=0.20),
    "Dewy Glow": dict(
        even_tone=0.30, even_colour=0.20, add_texture=0.10, warmth=0.15, glow=0.50, eye_detail=0.15),
    "Warm Healthy": dict(
        even_tone=0.30, even_colour=0.30, warmth=0.40, glow=0.15, eye_detail=0.15),
    "Cool Porcelain": dict(
        even_tone=0.50, even_colour=0.40, wrinkles=0.15, pores=0.90, warmth=-0.35, eye_detail=0.20),
}

PRESETS = {name: {**DEFAULTS, **p} for name, p in _P.items()}
CHOICES = [CUSTOM, *PRESETS]

CATEGORIES = {
    "Natural": "Retouch", "Clean Even Tone": "Retouch", "Soft Beauty": "Retouch", "Editorial Detail": "Retouch",
    "Matte Studio": "Retouch", "Flash Fix": "Retouch",
    "Real Skin Restore": "Realism", "Mature Skin": "Realism", "Body Skin": "Realism", "Sun-Kissed": "Realism",
    "Freckled": "Realism", "Rugged Texture": "Realism",
    "Glass Skin": "Look", "Dewy Glow": "Look", "Warm Healthy": "Look", "Cool Porcelain": "Look",
}

DESCRIPTIONS = {
    "Natural": "Blemishes and blotches evened, pores and character kept.",
    "Clean Even Tone": "A cleaner, more even complexion: spots and redness out, texture in.",
    "Soft Beauty": "Beauty retouch: smooth even skin, softened lines, a soft glow; pores eased, not erased.",
    "Editorial Detail": "Crisp real texture and sharp brows and lashes, for close-ups.",
    "Matte Studio": "Studio-clean skin with the oily shine taken down to a soft highlight.",
    "Flash Fix": "On-camera flash: hot spots, redness and pale cast eased, skin warmed a touch.",
    "Real Skin Restore": "For plastic-smooth generated skin: pores, fine relief and natural pigmentation back.",
    "Mature Skin": "Evens tone and softens lines lightly, keeping the face's age and character.",
    "Body Skin": "Whole-body retouch: even tone, a little added texture and pigmentation, delicate skin kept.",
    "Sun-Kissed": "Freckles and warm uneven pigmentation, with a sheen on the lit skin.",
    "Freckled": "A natural scatter of freckles and fine texture, the tone left mostly as it is.",
    "Rugged Texture": "Weathered, crisp texture for character faces: pores up, lines kept, shine down.",
    "Glass Skin": "K-beauty glass skin: very even, luminous, pores eased but still there.",
    "Dewy Glow": "Fresh, slightly warm skin with a dewy sheen on the lit planes.",
    "Warm Healthy": "Grey or sallow skin warmed to a healthy colour, lightly evened.",
    "Cool Porcelain": "Pale, cool and very even, lines softened, for fair high-key portraits.",
}
