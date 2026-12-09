"""
Lumina AI Image Studio & Natural Language Search Engine.
Production-ready Streamlit Application with Dark Studio Aesthetic,
Multimodal Ingestion, Vector Search (Chroma/FAISS/JSON), and Non-Destructive Versioning.
"""
import io
import os
import sys
import shutil
from pathlib import Path

# Ensure UTF-8 output encoding across Windows terminals and cloud logs
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from PIL import Image
import streamlit as st

from backend.config import (
    BASE_DIR,
    DATA_DIR,
    IMAGES_DIR,
    ORIGINALS_DIR,
    VERSIONS_DIR,
    THUMBNAILS_DIR,
    SAMPLES_DIR,
    PRESET_EDITS,
    OPENAI_API_KEY,
    GEMINI_API_KEY,
)
from backend.editor import edit_engine
from backend.search import search_engine
from backend.storage import storage_manager
from backend.vector_store import vector_store

# --- 1. Page Configuration ---
st.set_page_config(
    page_title="Lumina AI Studio | Search & Editor",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. Custom CSS for Dark Studio Aesthetic ---
st.markdown("""
<style>
    /* Global Styles */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0f172a 0%, #07090e 100%);
        color: #f8fafc;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Metrics Card */
    .metric-card {
        background: rgba(19, 27, 46, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 14px 10px;
        text-align: center;
        backdrop-filter: blur(12px);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        margin-bottom: 8px;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, #a78bfa 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-top: 4px;
    }

    /* Tag Chips */
    .search-tag {
        display: inline-block;
        background: rgba(139, 92, 246, 0.12);
        color: #a78bfa;
        border: 1px solid rgba(139, 92, 246, 0.25);
        border-radius: 16px;
        padding: 2px 8px;
        font-size: 0.72rem;
        margin-right: 4px;
        margin-bottom: 4px;
        font-weight: 500;
    }

    /* Color Swatch */
    .color-swatch {
        display: inline-block;
        width: 18px;
        height: 18px;
        border-radius: 50%;
        margin-right: 6px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        vertical-align: middle;
    }

    /* Version History Card */
    .version-item {
        background: rgba(17, 24, 39, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 10px;
        padding: 12px;
        margin-bottom: 10px;
        transition: all 0.2s ease-in-out;
    }
    .version-item:hover {
        border-color: rgba(139, 92, 246, 0.4);
        background: rgba(17, 24, 39, 0.9);
    }
    .active-badge {
        display: inline-block;
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 12px;
        padding: 2px 8px;
        font-size: 0.7rem;
        font-weight: 600;
        margin-bottom: 4px;
    }

    /* Preset Button Card Styling */
    div.stButton > button:first-child {
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.2s;
    }

    /* Custom Scrollbars */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(15, 23, 42, 0.6);
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(139, 92, 246, 0.3);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(139, 92, 246, 0.6);
    }
</style>
""", unsafe_allow_html=True)


# --- 3. Initial Seeding & Startup (Cached so it runs once) ---
@st.cache_resource(show_spinner="Initializing visual database and indexing sample vectors...")
def initialize_system():
    """Ensure sample images are ingested and vector index is initialized on first boot."""
    storage_manager.seed_samples_if_empty()
    search_engine.index_all()
    return True

initialize_system()


# --- 4. Session State Management ---
if "target_image_id" not in st.session_state:
    all_imgs = storage_manager.list_images()
    st.session_state.target_image_id = all_imgs[0].id if all_imgs else None

if "search_query_text" not in st.session_state:
    st.session_state.search_query_text = ""


# --- 5. Sidebar Controls & Real-Time Stats ---
with st.sidebar:
    st.markdown("## ✨ Lumina AI Studio")
    st.caption("Multimodal Visual Search & AI Generative Editor")
    st.divider()

    # Dynamic Vector Database Backend Switcher
    current_backend = vector_store.backend_type
    backend_choice = st.selectbox(
        "⚡ Vector Engine Backend",
        options=["chroma", "faiss", "json"],
        index=["chroma", "faiss", "json"].index(current_backend) if current_backend in ["chroma", "faiss", "json"] else 0,
        format_func=lambda x: {
            "chroma": "ChromaDB (Local Persistent)",
            "faiss": "FAISS (Flat IP Cosine)",
            "json": "JSON Vector Index (NumPy)"
        }.get(x, x),
        help="Dynamically toggles vector retrieval engine in real-time."
    )

    if backend_choice != current_backend:
        msg = vector_store.switch_backend(backend_choice)
        st.success(msg)

    st.divider()

    # Library Statistics
    stats = storage_manager.get_stats(vector_backend=vector_store.backend_type)
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{stats.total_images}</div><div class="metric-label">Images</div></div>',
            unsafe_allow_html=True
        )
    with col_s2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{stats.total_versions}</div><div class="metric-label">Versions</div></div>',
            unsafe_allow_html=True
        )

    col_s3, col_s4 = st.columns(2)
    with col_s3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{vector_store.count()}</div><div class="metric-label">Vectors</div></div>',
            unsafe_allow_html=True
        )
    with col_s4:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{stats.total_size_mb} MB</div><div class="metric-label">Disk Storage</div></div>',
            unsafe_allow_html=True
        )

    st.write("")
    
    # API & Fallback Status
    st.markdown("##### 🔌 Provider Status")
    openai_ok = bool(OPENAI_API_KEY)
    gemini_ok = bool(GEMINI_API_KEY)
    
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        if openai_ok:
            st.success("OpenAI: Connected", icon="✅")
        else:
            st.warning("OpenAI: Local Mode", icon="⚠️")
    with col_p2:
        if gemini_ok:
            st.success("Gemini: Connected", icon="✅")
        else:
            st.warning("Gemini: Local Mode", icon="⚠️")

    st.caption("ℹ️ When API keys are omitted, the local zero-dependency semantic vectorizer and photographic filter engines run automatically with 100% uptime.")

    st.divider()
    if st.button("🔄 Force Re-Index All", use_container_width=True, help="Recomputes visual embeddings for all library images."):
        with st.spinner("Re-indexing all visual assets..."):
            cnt = search_engine.index_all(force=True)
            st.success(f"Indexed {cnt} images into {vector_store.backend_type.upper()}!")
            st.rerun()


# --- 6. Main Application Tabs ---
tab_search, tab_studio, tab_upload, tab_diagnostics, tab_architecture = st.tabs([
    "🔍 Natural Language Search & Library",
    "🎨 AI Image Studio & Version Tracker",
    "📤 Ingest New Image",
    "⚙️ Engine Diagnostics",
    "📐 Architecture & Deployment"
])


# ==============================================================================
# TAB 1: NATURAL LANGUAGE SEARCH & LIBRARY
# ==============================================================================
with tab_search:
    st.subheader("🔍 Natural Language Visual Search")
    st.write("Search images using high-level concepts, colors, atmospheric descriptions, or exact objects.")

    # Search Bar
    col_bar, col_btn, col_clear = st.columns([5, 1, 1])
    with col_bar:
        query_val = st.text_input(
            "Visual Search Prompt",
            value=st.session_state.search_query_text,
            placeholder="e.g. 'golden hour portrait', 'warm coffee on desk', 'misty mountain', 'happy dog in grass'",
            label_visibility="collapsed"
        )
    with col_btn:
        search_pressed = st.button("Search", type="primary", use_container_width=True)
    with col_clear:
        if st.button("Clear", use_container_width=True):
            st.session_state.search_query_text = ""
            query_val = ""
            st.rerun()

    if query_val != st.session_state.search_query_text:
        st.session_state.search_query_text = query_val

    # Query Suggestion Chips
    st.markdown("**Suggested Quick Searches:**")
    sc1, sc2, sc3, sc4, sc5, sc6 = st.columns(6)
    with sc1:
        if st.button("🌅 Sunset", key="chip_sunset", use_container_width=True):
            st.session_state.search_query_text = "sunset"
            st.rerun()
    with sc2:
        if st.button("🏔️ Mountain", key="chip_mountain", use_container_width=True):
            st.session_state.search_query_text = "mountain"
            st.rerun()
    with sc3:
        if st.button("🏖️ Beach", key="chip_beach", use_container_width=True):
            st.session_state.search_query_text = "tropical beach"
            st.rerun()
    with sc4:
        if st.button("☕ Coffee Desk", key="chip_coffee", use_container_width=True):
            st.session_state.search_query_text = "coffee desk"
            st.rerun()
    with sc5:
        if st.button("🐶 Golden Dog", key="chip_dog", use_container_width=True):
            st.session_state.search_query_text = "golden retriever puppy"
            st.rerun()
    with sc6:
        if st.button("👩 Portrait", key="chip_portrait", use_container_width=True):
            st.session_state.search_query_text = "outdoor portrait"
            st.rerun()

    st.write("")

    # Tuning Filters (Expander)
    with st.expander("🛠️ Advanced Search Tuning", expanded=False):
        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            min_score = st.slider("Minimum Similarity Score", 0.0, 1.0, 0.30, 0.05, help="Filter out matches below this cosine similarity threshold.")
        with f_col2:
            limit_count = st.slider("Max Results Limit", 3, 30, 9, 3)
        with f_col3:
            backend_override = st.selectbox(
                "Query Vector Backend",
                options=["active", "chroma", "faiss", "json"],
                index=0,
                format_func=lambda x: "Current Active Backend" if x == "active" else x.upper()
            )
            backend_target = None if backend_override == "active" else backend_override

    st.write("---")

    # Execution: Search Results or Full Library
    active_query = st.session_state.search_query_text.strip()
    
    if active_query:
        with st.spinner(f"Computing query embeddings & querying {vector_store.backend_type.upper()} index..."):
            results = search_engine.search(
                query=active_query,
                limit=limit_count,
                min_score=min_score,
                backend_override=backend_target
            )

        st.subheader(f"Results for '{active_query}' ({len(results)} matches)")
        
        if not results:
            st.info(f"No images matched '{active_query}' with similarity score >= {min_score:.2f}. Try lowering the similarity threshold or testing a broader concept.")
        else:
            cols = st.columns(3)
            for idx, r in enumerate(results):
                col = cols[idx % 3]
                img = r.image
                active_ver = img.get_active_version()
                score_pct = int(r.score * 100)
                
                # Match Badge Styling
                if score_pct >= 80:
                    badge_color = "#34d399"  # Green
                elif score_pct >= 60:
                    badge_color = "#fbbf24"  # Amber
                else:
                    badge_color = "#818cf8"  # Indigo

                with col:
                    if Path(active_ver.file_path).exists():
                        st.image(active_ver.file_path, use_container_width=True)
                    
                    st.markdown(
                        f"**{img.title}** &nbsp; "
                        f"<span style='color:{badge_color}; font-weight:700; background:rgba(255,255,255,0.05); padding:2px 8px; border-radius:10px; border:1px solid {badge_color}44; font-size:0.8rem;'>🎯 {score_pct}% Match</span>",
                        unsafe_allow_html=True
                    )
                    st.caption(img.caption[:130] + "..." if len(img.caption) > 130 else img.caption)
                    
                    # Tag chips
                    tags_html = "".join([f'<span class="search-tag">#{t}</span>' for t in img.tags[:4]])
                    st.markdown(tags_html, unsafe_allow_html=True)
                    
                    st.caption(f"Active Version: `{active_ver.version_id}` ({len(img.versions)} snapshots)")
                    
                    # Quick action to load in Studio
                    if st.button("🎨 Open in Studio", key=f"open_studio_{img.id}", use_container_width=True):
                        st.session_state.target_image_id = img.id
                        st.toast(f"Selected '{img.title}' for Studio editing! Switch to the Studio tab.", icon="🎨")
                    st.write("")
    else:
        # Full Library View
        all_images = storage_manager.list_images()
        st.subheader(f"📚 Image Library ({len(all_images)} Total Images)")

        # Sorting & Filtering
        col_sort, col_filter = st.columns([1, 2])
        with col_sort:
            sort_by = st.selectbox("Sort By", ["Newest First", "Oldest First", "Title A-Z", "Most Versions"])
        with col_filter:
            # Collect unique tags
            all_tags = sorted(list({t for im in all_images for t in im.tags}))
            tag_filter = st.multiselect("Filter by Tag(s)", options=all_tags)

        # Apply sort & filter
        displayed_images = all_images.copy()
        if tag_filter:
            displayed_images = [im for im in displayed_images if any(t in im.tags for t in tag_filter)]
        
        if sort_by == "Newest First":
            displayed_images.sort(key=lambda x: x.created_at, reverse=True)
        elif sort_by == "Oldest First":
            displayed_images.sort(key=lambda x: x.created_at)
        elif sort_by == "Title A-Z":
            displayed_images.sort(key=lambda x: x.title.lower())
        elif sort_by == "Most Versions":
            displayed_images.sort(key=lambda x: len(x.versions), reverse=True)

        if not displayed_images:
            st.info("No images match the selected filter.")
        else:
            cols = st.columns(3)
            for idx, img in enumerate(displayed_images):
                col = cols[idx % 3]
                active_ver = img.get_active_version()
                with col:
                    if Path(active_ver.file_path).exists():
                        st.image(active_ver.file_path, use_container_width=True)
                    st.markdown(f"**{img.title}**")
                    st.caption(img.caption[:110] + "..." if len(img.caption) > 110 else img.caption)
                    
                    tags_html = "".join([f'<span class="search-tag">#{t}</span>' for t in img.tags[:4]])
                    st.markdown(tags_html, unsafe_allow_html=True)
                    st.caption(f"Active: `{active_ver.version_id}` • Lineage: {len(img.versions)} versions")
                    
                    if st.button("🎨 Open in Studio", key=f"lib_open_{img.id}", use_container_width=True):
                        st.session_state.target_image_id = img.id
                        st.toast(f"Selected '{img.title}' for Studio editing! Switch to the Studio tab.", icon="🎨")
                    st.write("")


# ==============================================================================
# TAB 2: AI IMAGE STUDIO & VERSION TRACKER
# ==============================================================================
with tab_studio:
    st.subheader("🎨 AI Generative Image Studio & Version Tracker")
    images_list = storage_manager.list_images()

    if not images_list:
        st.info("Your library is currently empty. Head over to the 'Ingest New Image' tab to upload or seed sample images.")
    else:
        # Image Selector
        image_options = {img.id: f"{img.title} ({len(img.versions)} versions)" for img in images_list}
        selected_index = 0
        if st.session_state.target_image_id in image_options:
            selected_index = list(image_options.keys()).index(st.session_state.target_image_id)

        selected_id = st.selectbox(
            "Select Target Image to Edit & Inspect",
            options=list(image_options.keys()),
            index=selected_index,
            format_func=lambda x: image_options[x]
        )
        st.session_state.target_image_id = selected_id

        target_img = storage_manager.get_image(selected_id)
        active_ver = target_img.get_active_version()
        original_ver = target_img.versions[0]

        st.write("")

        # Studio Canvas Layout
        col_canvas, col_ctrl = st.columns([1.3, 1.0])

        with col_canvas:
            st.markdown("##### 🖼️ Visual Comparison Canvas")
            view_mode = st.radio(
                "Display Mode",
                ["Side-by-Side (Original vs Active)", "Active Version Only", "Compare with Selected History Version"],
                horizontal=True
            )

            if view_mode == "Side-by-Side (Original vs Active)":
                c_orig, c_act = st.columns(2)
                with c_orig:
                    st.caption("Original File (`v0`)")
                    if Path(original_ver.file_path).exists():
                        st.image(original_ver.file_path, use_container_width=True)
                with c_act:
                    st.caption(f"Active Snapshot (`{active_ver.version_id}`)")
                    if Path(active_ver.file_path).exists():
                        st.image(active_ver.file_path, use_container_width=True)

            elif view_mode == "Active Version Only":
                st.caption(f"Active Version: `{active_ver.version_id}` ({active_ver.engine})")
                if Path(active_ver.file_path).exists():
                    st.image(active_ver.file_path, use_container_width=True)

            else: # Compare with Specific Version
                history_versions = {v.version_id: f"{v.version_id} ({v.engine})" for v in target_img.versions}
                hist_choice = st.selectbox("Select Historical Version to Compare", options=list(history_versions.keys()))
                compare_ver = target_img.get_version_by_id(hist_choice)
                
                c_h1, c_h2 = st.columns(2)
                with c_h1:
                    st.caption(f"Historical (`{compare_ver.version_id}`)")
                    if Path(compare_ver.file_path).exists():
                        st.image(compare_ver.file_path, use_container_width=True)
                with c_h2:
                    st.caption(f"Active Snapshot (`{active_ver.version_id}`)")
                    if Path(active_ver.file_path).exists():
                        st.image(active_ver.file_path, use_container_width=True)

            # Direct Download Active Image
            if Path(active_ver.file_path).exists():
                with open(active_ver.file_path, "rb") as af:
                    act_bytes = af.read()
                st.download_button(
                    label=f"💾 Download Active Image ({active_ver.version_id})",
                    data=act_bytes,
                    file_name=f"{target_img.title.replace(' ', '_').lower()}_{active_ver.version_id}.jpg",
                    mime="image/jpeg",
                    use_container_width=True
                )

            st.write("---")

            # Version History Lineage Tree
            st.markdown("##### 📜 Immutable Version History Lineage")
            st.caption("Every transformation is recorded as a non-destructive snapshot with a parent pointer.")

            for ver in reversed(target_img.versions):
                is_active = (ver.version_id == target_img.active_version_id)
                with st.container():
                    v_c1, v_c2, v_c3 = st.columns([1, 2.5, 1.2])
                    with v_c1:
                        if Path(ver.thumbnail_path).exists():
                            st.image(ver.thumbnail_path, width=75)
                        elif Path(ver.file_path).exists():
                            st.image(ver.file_path, width=75)
                    with v_c2:
                        if is_active:
                            st.markdown(f'<span class="active-badge">● CURRENT ACTIVE</span>', unsafe_allow_html=True)
                        st.markdown(f"**Version {ver.version_id}** &nbsp; `{ver.engine}`")
                        st.caption(f"**Prompt/Reason:** {ver.prompt or 'Original Upload'}")
                        if ver.parent_version_id:
                            st.caption(f"Parent: `{ver.parent_version_id}` • Date: {ver.created_at[:19].replace('T', ' ')}")
                    with v_c3:
                        if not is_active:
                            if st.button("Set Active", key=f"set_act_{ver.version_id}", use_container_width=True):
                                storage_manager.set_active_version(target_img.id, ver.version_id)
                                st.success(f"Restored {ver.version_id} as active version!")
                                st.rerun()
                        
                        # Download historical version
                        if Path(ver.file_path).exists():
                            with open(ver.file_path, "rb") as vf:
                                v_bytes = vf.read()
                            st.download_button(
                                label="⬇️ Download",
                                data=v_bytes,
                                file_name=f"{target_img.title.replace(' ', '_')}_{ver.version_id}.jpg",
                                mime="image/jpeg",
                                key=f"dl_ver_{ver.version_id}",
                                use_container_width=True
                            )
                st.write("")

        with col_ctrl:
            # Metadata Inspector
            with st.expander("ℹ️ Metadata & Color Swatches", expanded=True):
                st.markdown(f"**Title:** {target_img.title}")
                st.caption(f"**Full Caption:** {target_img.caption}")
                st.markdown(f"**Mood / Vibe:** `{target_img.dominant_mood or 'aesthetic'}`")
                
                # Render color swatches
                if target_img.primary_colors:
                    swatches_html = "<div>"
                    for hex_c in target_img.primary_colors:
                        swatches_html += f'<span class="color-swatch" style="background-color:{hex_c};" title="{hex_c}"></span> <code>{hex_c}</code> &nbsp;'
                    swatches_html += "</div>"
                    st.markdown("**Dominant Colors:**", unsafe_allow_html=True)
                    st.markdown(swatches_html, unsafe_allow_html=True)

                if target_img.tags:
                    tags_html = "".join([f'<span class="search-tag">#{t}</span>' for t in target_img.tags])
                    st.markdown(f"**Tags:**<br>{tags_html}", unsafe_allow_html=True)

            st.write("---")

            # 1-Click AI Presets
            st.markdown("##### ⚡ 1-Click Photographic Presets")
            st.caption("Apply instant cinematic styles or studio effects to the active snapshot.")

            preset_keys = list(PRESET_EDITS.keys())
            p_cols = st.columns(2)
            chosen_preset = None
            for p_idx, p_key in enumerate(preset_keys):
                p_info = PRESET_EDITS[p_key]
                p_c = p_cols[p_idx % 2]
                with p_c:
                    if st.button(f"{p_info['icon']} {p_info['label']}", key=f"preset_btn_{p_key}", use_container_width=True):
                        chosen_preset = p_key

            st.write("---")

            # Custom Natural Language Prompt Editor
            st.markdown("##### 💬 Natural Language Prompt Transformation")
            user_prompt = st.text_area(
                "Custom Editing Prompt",
                placeholder="e.g. 'Add glowing sunset reflections', 'Convert into moody black & white with high contrast', 'Add futuristic neon lighting'",
                height=90
            )

            engine_select = st.selectbox(
                "Execution Engine",
                options=["auto", "openai", "local"],
                format_func=lambda x: {
                    "auto": "Auto (Cloud API if available, else Local Fallback)",
                    "openai": "OpenAI DALL-E 3 (Cloud API)",
                    "local": "Local Photographic Filter Engine (Zero-Downtime)"
                }.get(x, x),
                help="Local Photographic Engine works 100% offline without any API keys."
            )

            trigger_edit = st.button("✨ Apply AI Transformation", type="primary", use_container_width=True)

            if trigger_edit or chosen_preset:
                preset_to_use = chosen_preset or None
                with st.spinner("Synthesizing visual transformation & creating immutable version snapshot..."):
                    base_path = Path(active_ver.file_path)
                    
                    edited_pil, final_p, engine_used = edit_engine.execute_edit(
                        base_image_path=base_path,
                        prompt=user_prompt if user_prompt.strip() else None,
                        preset_id=preset_to_use,
                        preferred_engine=engine_select,
                        existing_caption=target_img.caption
                    )

                    new_v = storage_manager.add_image_version(
                        image_id=target_img.id,
                        pil_image=edited_pil,
                        prompt=final_p,
                        preset_id=preset_to_use,
                        parent_version_id=active_ver.version_id,
                        engine=engine_used
                    )
                    st.success(f"Snapshot `{new_v.version_id}` created successfully via {engine_used.upper()} engine!")
                    st.rerun()

            st.write("---")

            # Danger Zone: Delete Image
            with st.expander("🗑️ Delete Image from Library", expanded=False):
                st.warning(f"This will delete '{target_img.title}', all its {len(target_img.versions)} versions, and remove its vector embeddings.")
                confirm_del = st.checkbox("I confirm I want to permanently delete this image.", key="confirm_del_box")
                if st.button("Delete Image Permanently", type="secondary", disabled=not confirm_del):
                    vector_store.remove(target_img.id)
                    storage_manager.delete_image(target_img.id)
                    st.session_state.target_image_id = None
                    st.success("Image deleted from storage and vector database.")
                    st.rerun()


# ==============================================================================
# TAB 3: INGEST & BATCH UPLOAD
# ==============================================================================
with tab_upload:
    st.subheader("📤 Ingest New Visual Asset")
    st.write("Upload an image to automatically extract visual captions, semantic tags, and compute high-dimensional dense vector embeddings.")

    col_up_form, col_up_preview = st.columns([1.2, 1.0])

    with col_up_form:
        uploaded_file = st.file_uploader("Upload Image File", type=["jpg", "jpeg", "png", "webp"])
        custom_title = st.text_input("Custom Title (Optional)", placeholder="e.g. Sunset Over Tokyo Skyline")
        custom_tags_str = st.text_input("Custom Tags (Optional, comma-separated)", placeholder="e.g. travel, japan, city, night, skyline")

        if uploaded_file is not None:
            if st.button("🚀 Ingest, Caption & Embed", type="primary", use_container_width=True):
                with st.spinner("Analyzing image features, extracting caption and generating vector embeddings..."):
                    file_bytes = uploaded_file.read()
                    
                    new_meta = storage_manager.save_uploaded_image(
                        file_bytes=file_bytes,
                        original_filename=uploaded_file.name,
                        title=custom_title.strip() if custom_title.strip() else None
                    )

                    # Append custom tags if provided
                    if custom_tags_str.strip():
                        extra_tags = [t.strip().lower() for t in custom_tags_str.split(",") if t.strip()]
                        combined_tags = list(set(new_meta.tags + extra_tags))
                        storage_manager.update_metadata(new_meta.id, tags=combined_tags)

                    # Generate embeddings and index
                    search_engine.index_image(new_meta.id, force=True)
                    st.session_state.target_image_id = new_meta.id
                    st.success(f"Successfully ingested and indexed '{new_meta.title}'!")
                    st.rerun()

    with col_up_preview:
        st.markdown("##### 👁️ Live Upload Preview")
        if uploaded_file is not None:
            st.image(uploaded_file, caption=f"Selected: {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)", use_container_width=True)
        else:
            st.info("Select or drag an image into the upload box on the left to see preview.")

    st.write("---")
    st.subheader("🌱 Sample Library Seeding")
    st.write("If you are running on a fresh deployment or wish to reload high-resolution sample photography:")
    if st.button("🔄 Reload 5 Standard Sample Photos", use_container_width=False):
        with st.spinner("Seeding sample photographs..."):
            seeded = storage_manager.seed_samples_if_empty()
            search_engine.index_all(force=True)
            st.success(f"Sample library ready with {len(storage_manager.list_images())} images!")
            st.rerun()


# ==============================================================================
# TAB 4: ENGINE DIAGNOSTICS & VECTOR BACKEND
# ==============================================================================
with tab_diagnostics:
    st.subheader("⚙️ System Health & Vector Database Diagnostics")
    st.write("Inspect active vector indices, dimension geometries, file storage metrics, and provider connectivity.")

    d_col1, d_col2 = st.columns(2)

    with d_col1:
        st.markdown("##### 🧠 Active Vector Store Details")
        st.markdown(f"- **Engine**: `{vector_store.backend_type.upper()}`")
        st.markdown(f"- **Indexed Vectors**: `{vector_store.count()}`")
        st.markdown(f"- **Embedding Dimensions**: `{3072 if GEMINI_API_KEY else (1536 if OPENAI_API_KEY else 384)} dimensions`")
        st.markdown(f"- **Metric Type**: `Cosine Similarity (Inner Product / Normalized)`")
        st.markdown(f"- **Storage Location**: `{DATA_DIR}`")

        st.write("")
        st.markdown("##### 📁 Storage Footprint")
        st.markdown(f"- **Total Stored Images**: `{stats.total_images}`")
        st.markdown(f"- **Total Historical Versions**: `{stats.total_versions}`")
        st.markdown(f"- **Originals Directory**: `{ORIGINALS_DIR}`")
        st.markdown(f"- **Versions Directory**: `{VERSIONS_DIR}`")
        st.markdown(f"- **Thumbnails Directory**: `{THUMBNAILS_DIR}`")

    with d_col2:
        st.markdown("##### 🔌 API Connectivity & Fallback Readiness")
        
        # OpenAI
        if OPENAI_API_KEY:
            st.success("Azure OpenAI / OpenAI: Configured and Active\n- Model: `gpt-4.1-mini` (Vision) / `dall-e-3` (Image Gen)")
        else:
            st.warning("OpenAI: Key Not Provided\n- Automatic fallback to local deterministic visual heuristics.")

        # Gemini
        if GEMINI_API_KEY:
            st.success("Google Gemini: Configured and Active\n- Model: `gemini-embedding-001` (3072d)")
        else:
            st.warning("Gemini: Key Not Provided\n- Automatic fallback to local 384-dimensional dense semantic vectorizer.")

        # Local Engine
        st.info("Local Photographic Engine: Always Online & Zero-Downtime\n- High-fidelity PIL convolutional filters, HSV color adjustments, tone curves, and contrast balance.")


# ==============================================================================
# TAB 5: ARCHITECTURE & DEPLOYMENT GUIDE
# ==============================================================================
with tab_architecture:
    st.subheader("📐 System Architecture & Deployment Guide")
    st.write("Complete documentation of data flow, vector embedding architecture, and deployment procedures.")

    st.markdown("""
```mermaid
graph TD
    User([User Client]) -->|1. Upload Image| Ingest[Storage Manager]
    Ingest -->|Validate & Save| Orig[originals/ & thumbnails/]
    Ingest -->|Create v0| Meta[(metadata.json)]
    
    Ingest -->|2. Multimodal Extraction| Captioner[Vision Captioner]
    Captioner -->|Extract| Details[Captions + Tags + Colors + Mood]
    
    Details -->|3. Embeddings Generation| EmbedEngine[Embedding Engine]
    EmbedEngine -->|OpenAI / Gemini / Local| Vectors[Dense Vectors 384d-3072d]
    
    Vectors -->|4. Vector Indexing| VecStore{Vector Store}
    VecStore -->|Primary| Chroma[(ChromaDB)]
    VecStore -->|Fast IP| FAISS[(FAISS CPU)]
    VecStore -->|Portable| JSONDB[(JSON Vector Index)]
    
    User -->|5. Natural Language Query| SearchEngine[Search & Retrieval Engine]
    SearchEngine -->|Query Vector + Lexical Boost| VecStore
    VecStore -->|Ranked Nearest Neighbors| SearchEngine
    SearchEngine -->|Ranked Results & Scores| User
    
    User -->|6. Generative AI Prompt / Preset| EditEngine[AI Editor Engine]
    EditEngine -->|OpenAI DALL-E 3 / Local Filter| Transformed[Transformed Image]
    Transformed -->|7. Record New Version| Ingest
    Ingest -->|Save Snapshot v1, v2...| Versions[versions/ & thumbnails/]
    Versions -->|Update Lineage Tree| Meta
```
""")

    st.write("---")
    st.markdown("### 🚀 Deployment Options")

    dep_col1, dep_col2 = st.columns(2)

    with dep_col1:
        st.markdown("#### Option 1: Streamlit Community Cloud (Recommended & Free)")
        st.markdown("""
        1. Push this repository to **GitHub**.
        2. Visit **[share.streamlit.io](https://share.streamlit.io)** and log in with GitHub.
        3. Click **"New App"** and select:
           - **Repository**: Your GitHub repo
           - **Branch**: `main`
           - **Main file path**: `app.py`
        4. In **Advanced Settings > Secrets**, paste your API credentials (optional):
           ```toml
           OPENAI_API_KEY = "your-openai-key"
           GEMINI_API_KEY = "your-gemini-key"
           VECTOR_DB_BACKEND = "chroma"
           ```
        5. Click **Deploy!** Your app will be live with an automatic HTTPS URL.
        """)

    with dep_col2:
        st.markdown("#### Option 2: Docker Container (Render, Railway, Hugging Face)")
        st.markdown("""
        This repository includes a production `Dockerfile` and `Procfile`.

        **Build & Run Locally with Docker:**
        ```bash
        docker build -t lumina-ai-studio .
        docker run -p 8501:8501 lumina-ai-studio
        ```

        **Deploy on Render / Railway:**
        1. Connect GitHub repository to Render / Railway.
        2. Choose **Web Service**.
        3. Build Command: `pip install -r requirements.txt`
        4. Start Command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
        """)

    st.divider()
    st.caption("✨ Lumina AI Studio — Built with Streamlit, ChromaDB, FAISS, and Multimodal Generative AI.")
