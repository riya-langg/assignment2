"""
Prompt Engineering Templates & Instruction Synthesizers.
Transforms user natural language requests and presets into optimal vision/generative prompts.
"""
from typing import Dict, Optional
from backend.config import PRESET_EDITS


SYSTEM_EDIT_INSTRUCTION = """
You are an expert AI visual creative director and prompt engineer.
Your task is to convert raw user instructions into precise, high-fidelity visual transformation prompts for generative vision models.
Ensure you specify:
1. Subject preservation: Keep the core identity and structure of the main subject.
2. Lighting & Atmosphere: Key illumination, shadow behavior, color temperature.
3. Background & Context: Desired environmental alterations.
4. Style & Texture: Photographic realism, artistic medium, film grain, or digital finish.
Avoid negative phrasing. Use affirmative, vivid descriptors.
"""


def build_edit_prompt(
    raw_prompt: Optional[str] = None,
    preset_id: Optional[str] = None,
    existing_caption: Optional[str] = None
) -> str:
    """
    Synthesize an actionable transformation prompt from preset or custom user query.
    """
    if preset_id and preset_id in PRESET_EDITS:
        preset_info = PRESET_EDITS[preset_id]
        base_instruction = preset_info["prompt_template"]
        if raw_prompt and raw_prompt.strip():
            return f"{base_instruction} Specifically apply the following user adjustment: {raw_prompt.strip()}."
        return base_instruction

    if raw_prompt and raw_prompt.strip():
        user_p = raw_prompt.strip()
        context = f" Based on the original scene: '{existing_caption}'." if existing_caption else ""
        return (
            f"Modify the image according to this instruction: '{user_p}'.{context} "
            f"Maintain photo-realistic fidelity, coherent lighting, and seamless blend."
        )

    return "Enhance image clarity, dynamic range, and aesthetic visual balance."


def get_preset_details(preset_id: str) -> Optional[Dict]:
    """Retrieve preset configuration dictionary."""
    return PRESET_EDITS.get(preset_id)
