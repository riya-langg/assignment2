/**
 * Lumina AI Studio & Search Engine - Reactive Client Application
 * Natural language semantic retrieval, version history management, and generative editing.
 */

const API_BASE = window.location.origin;

const state = {
  images: [],
  selectedImage: null,
  presets: [],
  stats: null,
  activeBackend: 'chroma',
  searchQuery: '',
  isSearching: false,
  comparePosition: 50
};

// --- Initialization ---
document.addEventListener('DOMContentLoaded', () => {
  initApp();
  setupEventListeners();
});

async function initApp() {
  await Promise.all([
    loadStats(),
    loadPresets(),
    loadImages()
  ]);
}

// --- API Calls ---

async function loadStats() {
  try {
    const res = await fetch(`${API_BASE}/api/stats`);
    if (res.ok) {
      state.stats = await res.json();
      state.activeBackend = state.stats.vector_backend;
      updateStatsUI();
    }
  } catch (err) {
    console.error('Failed to load stats:', err);
  }
}

async function loadPresets() {
  try {
    const res = await fetch(`${API_BASE}/api/presets`);
    if (res.ok) {
      const data = await res.json();
      state.presets = data.presets || [];
      renderPresets();
    }
  } catch (err) {
    console.error('Failed to load presets:', err);
  }
}

async function loadImages() {
  try {
    showGalleryLoading(true);
    const res = await fetch(`${API_BASE}/api/images`);
    if (res.ok) {
      state.images = await res.json();
      renderGallery(state.images);
    }
  } catch (err) {
    showToast('Failed to load image library', 'error');
  } finally {
    showGalleryLoading(false);
  }
}

async function executeSearch(query) {
  if (!query || !query.trim()) {
    state.searchQuery = '';
    renderGallery(state.images);
    document.getElementById('search-status').textContent = `Showing all ${state.images.length} images`;
    return;
  }

  state.searchQuery = query.trim();
  showGalleryLoading(true);

  try {
    const res = await fetch(`${API_BASE}/api/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query: state.searchQuery,
        limit: 24,
        backend: state.activeBackend
      })
    });

    if (res.ok) {
      const results = await res.json();
      renderSearchResults(results);
      document.getElementById('search-status').textContent = 
        `Found ${results.length} matches for "${state.searchQuery}" via ${state.activeBackend.toUpperCase()}`;
    }
  } catch (err) {
    showToast('Search execution failed', 'error');
  } finally {
    showGalleryLoading(false);
  }
}

async function switchBackend(newBackend) {
  try {
    const formData = new FormData();
    formData.append('backend', newBackend);
    const res = await fetch(`${API_BASE}/api/vector-backend`, {
      method: 'POST',
      body: formData
    });
    if (res.ok) {
      const data = await res.json();
      state.activeBackend = data.active_backend;
      showToast(data.message, 'success');
      loadStats();
      if (state.searchQuery) {
        executeSearch(state.searchQuery);
      }
    }
  } catch (err) {
    showToast('Failed to switch vector backend', 'error');
  }
}

async function uploadImageFile(file, title) {
  try {
    const formData = new FormData();
    formData.append('file', file);
    if (title) formData.append('title', title);

    showToast('Uploading & computing embeddings...', 'info');
    const res = await fetch(`${API_BASE}/api/images/upload`, {
      method: 'POST',
      body: formData
    });

    if (res.ok) {
      const newImg = await res.json();
      showToast(`Indexed: ${newImg.title}`, 'success');
      closeModal('upload-modal');
      await loadStats();
      await loadImages();
    } else {
      const err = await res.json();
      showToast(err.error?.message || 'Upload failed', 'error');
    }
  } catch (err) {
    showToast('Upload network error', 'error');
  }
}

async function performEdit(imageId, prompt, presetId, engine) {
  const processBtn = document.getElementById('apply-edit-btn');
  const originalText = processBtn.innerHTML;
  processBtn.innerHTML = '<span class="status-dot"></span> Generating Edit...';
  processBtn.disabled = true;

  try {
    const res = await fetch(`${API_BASE}/api/images/${imageId}/edit`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        image_id: imageId,
        prompt: prompt || null,
        preset_id: presetId || null,
        engine: engine || 'auto'
      })
    });

    if (res.ok) {
      const data = await res.json();
      state.selectedImage = data.image;
      showToast(`Version ${data.new_version.version_id} created!`, 'success');
      updateStudioUI();
      await loadStats();
      await loadImages();
    } else {
      const err = await res.json();
      showToast(err.error?.message || 'Edit failed', 'error');
    }
  } catch (err) {
    showToast('Error executing AI edit', 'error');
  } finally {
    processBtn.innerHTML = originalText;
    processBtn.disabled = false;
  }
}

async function rollbackToVersion(imageId, versionId) {
  try {
    const res = await fetch(`${API_BASE}/api/images/${imageId}/revert`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image_id: imageId, version_id: versionId })
    });
    if (res.ok) {
      state.selectedImage = await res.json();
      showToast(`Switched active version to ${versionId}`, 'success');
      updateStudioUI();
      await loadImages();
    }
  } catch (err) {
    showToast('Failed to switch version', 'error');
  }
}

async function deleteImage(imageId) {
  if (!confirm('Are you sure you want to delete this image and all its version history?')) return;
  try {
    const res = await fetch(`${API_BASE}/api/images/${imageId}`, { method: 'DELETE' });
    if (res.ok) {
      showToast('Image deleted from library', 'info');
      closeModal('studio-modal');
      await loadStats();
      await loadImages();
    }
  } catch (err) {
    showToast('Deletion failed', 'error');
  }
}

// --- UI Rendering ---

function updateStatsUI() {
  if (!state.stats) return;
  document.getElementById('stat-total-images').textContent = state.stats.total_images;
  document.getElementById('stat-total-versions').textContent = state.stats.total_versions;
  document.getElementById('vector-backend-select').value = state.stats.vector_backend;
}

function renderGallery(images) {
  const grid = document.getElementById('gallery-grid');
  grid.innerHTML = '';

  if (!images || images.length === 0) {
    grid.innerHTML = `
      <div style="grid-column: 1/-1; text-align: center; padding: 4rem 1rem; color: var(--text-muted);">
        <p style="font-size: 1.5rem; margin-bottom: 0.5rem;">📂 No images in library</p>
        <p>Upload your first photo or sample to begin AI search and editing.</p>
      </div>
    `;
    return;
  }

  images.forEach(img => {
    const activeVer = getActiveVersion(img);
    const thumbSrc = getMediaUrl(activeVer.thumbnail_path);
    const versionLabel = activeVer.version_number === 0 ? 'Original' : `v${activeVer.version_number}`;

    const card = document.createElement('div');
    card.className = 'image-card';
    card.innerHTML = `
      <div class="card-media" onclick="openStudio('${img.id}')">
        <img src="${thumbSrc}" alt="${img.title}" class="card-img" loading="lazy" />
        <div class="version-pill">
          <span>${versionLabel}</span>
        </div>
      </div>
      <div class="card-body">
        <h3 class="card-title" title="${img.title}">${img.title}</h3>
        <p class="card-caption">${img.caption || 'No description available'}</p>
        <div class="card-tags">
          ${(img.tags || []).slice(0, 4).map(t => `<span class="card-tag">#${t}</span>`).join('')}
        </div>
        <div class="card-footer">
          <span class="version-count">🔄 ${img.versions.length} version${img.versions.length === 1 ? '' : 's'}</span>
          <button class="btn btn-primary" style="padding: 0.4rem 0.85rem; font-size: 0.75rem;" onclick="openStudio('${img.id}')">
            ✨ Studio
          </button>
        </div>
      </div>
    `;
    grid.appendChild(card);
  });
}

function renderSearchResults(results) {
  const grid = document.getElementById('gallery-grid');
  grid.innerHTML = '';

  if (!results || results.length === 0) {
    grid.innerHTML = `
      <div style="grid-column: 1/-1; text-align: center; padding: 4rem 1rem; color: var(--text-muted);">
        <p style="font-size: 1.5rem; margin-bottom: 0.5rem;">🔍 No matching images found</p>
        <p>Try broad queries like "sunset", "mountain", "beach", "portrait", or "dog".</p>
      </div>
    `;
    return;
  }

  results.forEach(res => {
    const img = res.image;
    const activeVer = getActiveVersion(img);
    const thumbSrc = getMediaUrl(activeVer.thumbnail_path);
    const scorePct = Math.round(res.score * 100);
    const versionLabel = activeVer.version_number === 0 ? 'Original' : `v${activeVer.version_number}`;

    const card = document.createElement('div');
    card.className = 'image-card';
    card.innerHTML = `
      <div class="card-media" onclick="openStudio('${img.id}')">
        <img src="${thumbSrc}" alt="${img.title}" class="card-img" loading="lazy" />
        <div class="version-pill">
          <span>${versionLabel}</span>
        </div>
        <div class="similarity-badge">
          🎯 ${scorePct}% Match
        </div>
      </div>
      <div class="card-body">
        <h3 class="card-title" title="${img.title}">${img.title}</h3>
        <p class="card-caption">${img.caption || ''}</p>
        <div class="card-tags">
          ${(img.tags || []).slice(0, 5).map(t => {
            const isMatch = res.matched_terms.includes(t.toLowerCase());
            return `<span class="card-tag ${isMatch ? 'highlight' : ''}">#${t}</span>`;
          }).join('')}
        </div>
        <div class="card-footer">
          <span class="version-count">${res.match_type.replace('_', ' ')}</span>
          <button class="btn btn-primary" style="padding: 0.4rem 0.85rem; font-size: 0.75rem;" onclick="openStudio('${img.id}')">
            ✨ Studio
          </button>
        </div>
      </div>
    `;
    grid.appendChild(card);
  });
}

function renderPresets() {
  const container = document.getElementById('presets-list');
  if (!container) return;
  container.innerHTML = '';

  state.presets.forEach(p => {
    const btn = document.createElement('button');
    btn.className = 'preset-btn';
    btn.onclick = () => selectPreset(p.id);
    btn.innerHTML = `
      <div class="preset-btn-icon">${p.icon || '🎨'}</div>
      <div class="preset-btn-name">${p.label}</div>
      <div class="preset-btn-desc">${p.description}</div>
    `;
    container.appendChild(btn);
  });
}

function openStudio(imageId) {
  const img = state.images.find(i => i.id === imageId);
  if (!img) return;
  state.selectedImage = img;
  updateStudioUI();
  openModal('studio-modal');
}

function updateStudioUI() {
  const img = state.selectedImage;
  if (!img) return;

  document.getElementById('studio-title').textContent = `${img.title} — AI Studio`;

  const activeVer = getActiveVersion(img);
  const origVer = img.versions[0];

  const activeSrc = getMediaUrl(activeVer.file_path);
  const origSrc = getMediaUrl(origVer.file_path);

  // Set images for comparison slider
  document.getElementById('compare-before').src = origSrc;
  document.getElementById('compare-after').src = activeSrc;

  // Render Version Timeline
  const timeline = document.getElementById('version-timeline');
  timeline.innerHTML = '';

  img.versions.forEach(v => {
    const isCurrent = v.version_id === img.active_version_id;
    const item = document.createElement('div');
    item.className = `version-item ${isCurrent ? 'active' : ''}`;
    
    const vName = v.version_number === 0 ? 'v0 (Original)' : `v${v.version_number} (${v.preset_id || 'Custom'})`;
    const vTime = new Date(v.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    item.innerHTML = `
      <div class="version-info">
        <img src="${getMediaUrl(v.thumbnail_path)}" class="version-thumb" alt="${vName}" />
        <div>
          <div class="version-name">${vName}</div>
          <div class="version-meta">${v.engine} • ${vTime}</div>
        </div>
      </div>
      <div style="display: flex; gap: 0.4rem;">
        ${!isCurrent ? `<button class="btn btn-secondary" style="padding: 0.3rem 0.6rem; font-size: 0.72rem;" onclick="rollbackToVersion('${img.id}', '${v.version_id}')">Revert</button>` : '<span style="font-size: 0.72rem; color: var(--accent-cyan); font-weight: 700;">Active</span>'}
        <a href="${getMediaUrl(v.file_path)}" download="${img.title}_${v.version_id}.jpg" class="btn btn-secondary" style="padding: 0.3rem 0.6rem; font-size: 0.72rem;" title="Download Version">⬇️</a>
      </div>
    `;
    timeline.appendChild(item);
  });
}

function selectPreset(presetId) {
  if (!state.selectedImage) return;
  const preset = state.presets.find(p => p.id === presetId);
  const promptInput = document.getElementById('custom-prompt-input');
  promptInput.placeholder = `Applying preset: ${preset.label}... Add optional fine-tuning prompt here.`;
  performEdit(state.selectedImage.id, promptInput.value, presetId, 'auto');
}

// --- Event Listeners & Interactive Slider ---

function setupEventListeners() {
  // Search Bar
  const searchInput = document.getElementById('search-input');
  let debounceTimeout = null;

  searchInput.addEventListener('input', (e) => {
    clearTimeout(debounceTimeout);
    debounceTimeout = setTimeout(() => {
      executeSearch(e.target.value);
    }, 280);
  });

  searchInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      clearTimeout(debounceTimeout);
      executeSearch(searchInput.value);
    }
  });

  // Tag Chips
  document.querySelectorAll('.tag-chip').forEach(chip => {
    chip.addEventListener('click', () => {
      const tag = chip.getAttribute('data-tag');
      searchInput.value = tag;
      executeSearch(tag);
    });
  });

  // Vector Backend Switcher
  const backendSelect = document.getElementById('vector-backend-select');
  backendSelect.addEventListener('change', (e) => {
    switchBackend(e.target.value);
  });

  // Upload Form
  const uploadForm = document.getElementById('upload-form');
  uploadForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const fileInput = document.getElementById('upload-file-input');
    const titleInput = document.getElementById('upload-title-input');
    if (fileInput.files.length > 0) {
      uploadImageFile(fileInput.files[0], titleInput.value);
    }
  });

  // Custom Prompt Submit
  const applyBtn = document.getElementById('apply-edit-btn');
  applyBtn.addEventListener('click', () => {
    if (!state.selectedImage) return;
    const prompt = document.getElementById('custom-prompt-input').value;
    const engine = document.getElementById('engine-select').value;
    performEdit(state.selectedImage.id, prompt, null, engine);
  });

  // Before / After Slider Interaction
  setupCompareSlider();
}

function setupCompareSlider() {
  const container = document.getElementById('compare-container');
  const beforeWrap = document.getElementById('compare-before-wrap');
  const handle = document.getElementById('compare-handle');

  let isDragging = false;

  const onMove = (clientX) => {
    if (!isDragging) return;
    const rect = container.getBoundingClientRect();
    const x = Math.max(0, Math.min(clientX - rect.left, rect.width));
    const pct = (x / rect.width) * 100;
    beforeWrap.style.width = `${pct}%`;
    handle.style.left = `${pct}%`;
  };

  container.addEventListener('mousedown', () => isDragging = true);
  window.addEventListener('mouseup', () => isDragging = false);
  window.addEventListener('mousemove', (e) => onMove(e.clientX));

  container.addEventListener('touchstart', () => isDragging = true);
  window.addEventListener('touchend', () => isDragging = false);
  window.addEventListener('touchmove', (e) => {
    if (e.touches.length > 0) onMove(e.touches[0].clientX);
  });
}

// --- Utilities ---

function getActiveVersion(img) {
  return img.versions.find(v => v.version_id === img.active_version_id) || img.versions[0];
}

function getMediaUrl(filePath) {
  if (!filePath) return '';
  // Normalize Windows/Unix path to API endpoint
  const clean = filePath.replace(/\\/g, '/');
  if (clean.includes('data/images/')) {
    const idx = clean.indexOf('data/images/');
    return `${API_BASE}/${clean.substring(idx)}`;
  }
  return filePath;
}

function openModal(id) {
  document.getElementById(id).style.display = 'flex';
}

function closeModal(id) {
  document.getElementById(id).style.display = 'none';
}

function showGalleryLoading(isLoading) {
  const loader = document.getElementById('gallery-loader');
  if (loader) loader.style.display = isLoading ? 'block' : 'none';
}

function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.innerHTML = `
    <span>${type === 'error' ? '⚠️' : type === 'success' ? '✅' : 'ℹ️'}</span>
    <span>${message}</span>
  `;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    setTimeout(() => toast.remove(), 250);
  }, 3500);
}
