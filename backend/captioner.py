"""
Vision Captioning & Semantic Tagging Engine.
Extracts detailed natural language descriptions, aesthetic tags, dominant colors, and mood.
Supports OpenAI GPT-4o-mini, Gemini Vision REST API, and local heuristic color/image analysis.
"""
import base64
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from PIL import Image, ImageStat
import requests

from backend.config import (
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    GEMINI_API_KEY,
    OPENAI_VISION_MODEL,
    GEMINI_VISION_MODEL,
)


class VisionCaptioner:
    """Multimodal vision captioner and tag extractor."""

    def __init__(self):
        pass

    def _extract_colors_and_heuristics(self, pil_img: Image.Image) -> Dict[str, Any]:
        """Analyze physical image pixels to derive dominant hex colors, mood, and brightness."""
        small = pil_img.convert("RGB").resize((100, 100))
        stat = ImageStat.Stat(small)
        r_avg, g_avg, b_avg = stat.mean[:3]
        
        # Determine dominant tone
        is_warm = r_avg > b_avg + 15
        is_cool = b_avg > r_avg + 15
        brightness = (r_avg * 299 + g_avg * 587 + b_avg * 114) / 1000

        mood = "neutral"
        if is_warm and brightness > 140:
            mood = "warm & radiant"
        elif is_warm:
            mood = "golden & atmospheric"
        elif is_cool and brightness < 100:
            mood = "moody & dramatic"
        elif is_cool:
            mood = "crisp & serene"
        elif brightness > 180:
            mood = "bright & airy"
        elif brightness < 80:
            mood = "dark & noir"

        # Quantize to 5 palette colors
        quantized = small.quantize(colors=5, method=Image.Quantize.MEDIANCUT).convert("RGB")
        palette_colors = []
        for x in [10, 30, 50, 70, 90]:
            pixel = quantized.getpixel((x, x))
            hex_code = f"#{pixel[0]:02x}{pixel[1]:02x}{pixel[2]:02x}"
            if hex_code not in palette_colors:
                palette_colors.append(hex_code)

        return {
            "dominant_colors": palette_colors[:4],
            "mood": mood,
            "brightness": round(brightness, 1)
        }

    def _encode_image_b64(self, pil_img: Image.Image, max_dim: int = 512) -> str:
        """Resize and base64-encode image for vision API transport."""
        img = pil_img.copy()
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def generate_caption(
        self,
        image_path: Path,
        preferred_engine: str = "auto"
    ) -> Dict[str, Any]:
        """
        Produce comprehensive caption, tags, title, colors, and mood for an image.
        """
        with Image.open(image_path) as pil_img:
            heuristics = self._extract_colors_and_heuristics(pil_img)
            b64_data = self._encode_image_b64(pil_img)

        filename_clean = image_path.stem.replace("_", " ").title()

        # Engine determination
        engine = preferred_engine.lower()
        if engine == "auto":
            if OPENAI_API_KEY:
                engine = "openai"
            elif GEMINI_API_KEY:
                engine = "gemini"
            else:
                engine = "local"

        # 1. Try OpenAI Vision
        if engine == "openai" and OPENAI_API_KEY:
            try:
                from openai import OpenAI
                client_kwargs = {"api_key": OPENAI_API_KEY}
                if OPENAI_BASE_URL:
                    client_kwargs["base_url"] = OPENAI_BASE_URL
                client = OpenAI(**client_kwargs)
                prompt_text = (
                    "Analyze this image and return ONLY a valid JSON object with the following keys:\n"
                    "{\n"
                    '  "short_title": "concise 3-5 word descriptive title",\n'
                    '  "caption": "detailed 2-3 sentence description of subject, lighting, colors, background",\n'
                    '  "tags": ["list", "of", "8-12", "specific", "search", "keywords", "objects", "setting"],\n'
                    '  "dominant_mood": "e.g. serene, dramatic, cozy, vibrant, etc."\n'
                    "}"
                )
                response = client.chat.completions.create(
                    model=OPENAI_VISION_MODEL,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt_text},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{b64_data}"}
                                }
                            ]
                        }
                    ],
                    max_tokens=300,
                    response_format={"type": "json_object"}
                )
                content = response.choices[0].message.content
                parsed = json.loads(content)
                return {
                    "short_title": parsed.get("short_title", filename_clean),
                    "caption": parsed.get("caption", ""),
                    "tags": parsed.get("tags", []),
                    "dominant_mood": parsed.get("dominant_mood", heuristics["mood"]),
                    "primary_colors": heuristics["dominant_colors"],
                    "engine_used": f"openai_{OPENAI_VISION_MODEL}"
                }
            except Exception:
                pass  # Fall through to Gemini or local

        # 2. Try Gemini Vision REST API
        if (engine in ["gemini", "auto"]) and GEMINI_API_KEY:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_VISION_MODEL}:generateContent?key={GEMINI_API_KEY}"
                prompt_text = (
                    "Analyze this image and respond with ONLY a JSON object: "
                    '{"short_title": "...", "caption": "...", "tags": ["tag1", "tag2"], "dominant_mood": "..."}'
                )
                payload = {
                    "contents": [{
                        "parts": [
                            {"text": prompt_text},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64_data}}
                        ]
                    }],
                    "generationConfig": {"temperature": 0.2, "response_mime_type": "application/json"}
                }
                res = requests.post(url, json=payload, timeout=12)
                if res.status_code == 200:
                    data = res.json()
                    text_resp = data["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = json.loads(text_resp)
                    return {
                        "short_title": parsed.get("short_title", filename_clean),
                        "caption": parsed.get("caption", ""),
                        "tags": parsed.get("tags", []),
                        "dominant_mood": parsed.get("dominant_mood", heuristics["mood"]),
                        "primary_colors": heuristics["dominant_colors"],
                        "engine_used": f"gemini_{GEMINI_VISION_MODEL}"
                    }
            except Exception:
                pass

        # 3. Local Intelligent Heuristic Fallback
        stem = image_path.stem.lower()
        derived_tags = [stem.replace("_", " ")]
        for kw in ["sunset", "mountain", "beach", "lake", "dog", "puppy", "portrait", "coffee", "ocean", "nature", "desk"]:
            if kw in stem:
                derived_tags.append(kw)

        if "mountain" in stem:
            derived_tags.extend(["alpine", "peak", "snow", "outdoor", "landscape", "clouds"])
            caption = f"Scenic high-resolution landscape photo of a majestic mountain terrain with natural ambient lighting."
        elif "beach" in stem:
            derived_tags.extend(["tropical", "sea", "sand", "waves", "vacation", "water"])
            caption = f"Serene coastal beach scene with crystal ocean waters and tropical natural atmosphere."
        elif "coffee" in stem:
            derived_tags.extend(["drink", "cup", "table", "cafe", "workspace", "latte", "aesthetic"])
            caption = f"Artistic lifestyle still life featuring a freshly crafted cup of coffee in a relaxed environment."
        elif "dog" in stem:
            derived_tags.extend(["pet", "animal", "canine", "cute", "furry", "companion", "happy"])
            caption = f"Charming close-up photograph of a friendly dog displaying cheerful expression."
        elif "portrait" in stem:
            derived_tags.extend(["person", "face", "smile", "profile", "human", "photography"])
            caption = f"Professional studio-grade portrait photography focusing on expressiveness and soft lighting."
        else:
            caption = f"High-quality photograph of {filename_clean.lower()} captured in natural lighting."
            derived_tags.extend(["photo", "visual", "art", heuristics["mood"].split()[0]])

        return {
            "short_title": filename_clean,
            "caption": caption,
            "tags": list(set(derived_tags)),
            "dominant_mood": heuristics["mood"],
            "primary_colors": heuristics["dominant_colors"],
            "engine_used": "local_heuristic"
        }


# Global captioner instance
vision_captioner = VisionCaptioner()
