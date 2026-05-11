/* ═══════════════════════════════════════════════
   ArticleMatcher — app.js  v3 Trimodal
   Image · Désignation · Marque · Fusion visuelle
═══════════════════════════════════════════════ */

const API = '';

// ── DOM ──
const dropZone        = document.getElementById('dropZone');
const fileInput       = document.getElementById('fileInput');
const dropIcon        = document.getElementById('dropIcon');
const dropText        = document.getElementById('dropText');
const previewWrap     = document.getElementById('previewWrap');
const previewImg      = document.getElementById('previewImg');
const btnClear        = document.getElementById('btnClear');
const btnSearch       = document.getElementById('btnSearch');
const topKSlider      = document.getElementById('topK');
const topKVal         = document.getElementById('topKVal');
const fileInfo        = document.getElementById('fileInfo');
const fiName          = document.getElementById('fiName');
const fiSize          = document.getElementById('fiSize');

const inputDesig      = document.getElementById('inputDesignation');
const inputMarque     = document.getElementById('inputMarque');
const btnClearDesig   = document.getElementById('btnClearDesig');
const btnClearMarque  = document.getElementById('btnClearMarque');
const innerDesig      = inputDesig.closest('.text-input-inner');
const innerMarque     = inputMarque.closest('.text-input-inner');

const fsImg           = document.getElementById('fsImg');
const fsDesig         = document.getElementById('fsDesig');
const fsMarque        = document.getElementById('fsMarque');
const fusionLegend    = document.getElementById('fusionLegend');

const blockImage      = document.getElementById('blockImage');
const blockText       = document.getElementById('blockText');
const modeTabs        = document.querySelectorAll('.mode-tab');
const badgeImageOpt   = document.getElementById('badgeImageOpt');
const badgeTextOpt    = document.getElementById('badgeTextOpt');

const emptyState      = document.getElementById('emptyState');
const loaderWrap      = document.getElementById('loaderWrap');
const loaderText      = document.getElementById('loaderText');
const resultsGrid     = document.getElementById('resultsGrid');
const resultsMeta     = document.getElementById('resultsMeta');
const errorState      = document.getElementById('errorState');
const errorMsg        = document.getElementById('errorMsg');
const panelResults    = document.getElementById('panelResults');

const modalOverlay    = document.getElementById('modalOverlay');
const modalClose      = document.getElementById('modalClose');
const modalImg        = document.getElementById('modalImg');
const modalNoImg      = document.getElementById('modalNoImg');
const modalRank       = document.getElementById('modalRank');
const modalCode       = document.getElementById('modalCode');
const modalRows       = document.getElementById('modalRows');

const statusDot       = document.getElementById('statusDot');
const statusLabel     = document.getElementById('statusLabel');
const statCount       = document.getElementById('statCount');

// ── Poids nominaux (miroir exact du backend search.py) ──
// Désignation domine car les photos fournisseurs ont des fonds variables
const W_IMAGE  = 0.30;   // image : fond variable → poids réduit
const W_DESIG  = 0.55;   // désignation : signal textuel le plus fiable
const W_MARQUE = 0.15;   // marque : court mais très discriminant

// ── État ──
let selectedFile = null;
let currentMode  = 'trimodal';  // 'trimodal' | 'image' | 'text'

// ══════════════════════════════════════════
// HEALTH CHECK
// ══════════════════════════════════════════
async function checkHealth() {
  try {
    const res  = await fetch(`${API}/api/health`);
    const data = await res.json();
    if (data.demo_mode) {
      statusDot.className     = 'status-dot err';
      statusLabel.textContent = 'Mode démo';
      statCount.textContent   = 'Index non chargé';
      injectDemoBanner();
    } else {
      statusDot.className     = 'status-dot ok';
      statusLabel.textContent = 'Connecté';
      statCount.textContent   = `${data.articles_count.toLocaleString()} articles`;
    }
  } catch {
    statusDot.className     = 'status-dot err';
    statusLabel.textContent = 'API hors ligne';
    statCount.textContent   = '—';
  }
}

function injectDemoBanner() {
  const banner = document.createElement('div');
  banner.className = 'demo-banner';
  banner.innerHTML = '⚠ Mode démo — lancez build_index.py pour charger l\'index réel';
  panelResults.insertBefore(banner, panelResults.children[1]);
}

// ══════════════════════════════════════════
// MODE TABS  (Image+Texte / Image seule / Texte seul)
// ══════════════════════════════════════════
modeTabs.forEach(tab => {
  tab.addEventListener('click', () => {
    modeTabs.forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    currentMode = tab.dataset.mode;
    applyMode(currentMode);
    updateFusionIndicator();
    updateSearchButton();
  });
});

function applyMode(mode) {
  if (mode === 'trimodal') {
    blockImage.style.display = '';
    blockText.style.display  = '';
    badgeImageOpt.style.display = '';
    badgeTextOpt.style.display  = '';
  } else if (mode === 'image') {
    blockImage.style.display = '';
    blockText.style.display  = 'none';
    badgeImageOpt.style.display = 'none';
  } else if (mode === 'text') {
    blockImage.style.display = 'none';
    blockText.style.display  = '';
    badgeTextOpt.style.display  = 'none';
  }
}

// ══════════════════════════════════════════
// DRAG & DROP
// ══════════════════════════════════════════
dropZone.addEventListener('click', (e) => {
  if (e.target === btnClear) return;
  fileInput.click();
});
dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', () => {
  if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
});
btnClear.addEventListener('click', (e) => { e.stopPropagation(); clearFile(); });

function handleFile(file) {
  if (!file.type.startsWith('image/')) {
    showError('Fichier non supporté. Sélectionnez une image (JPG, PNG, WEBP…)');
    return;
  }
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewWrap.style.display = 'flex';
    dropIcon.style.display    = 'none';
    dropText.style.display    = 'none';
  };
  reader.readAsDataURL(file);
  fiName.textContent         = file.name;
  fiSize.textContent         = formatSize(file.size);
  fileInfo.style.display     = 'block';
  updateFusionIndicator();
  updateSearchButton();
  showEmpty();
}

function clearFile() {
  selectedFile             = null;
  fileInput.value          = '';
  previewWrap.style.display = 'none';
  previewImg.src            = '';
  dropIcon.style.display    = '';
  dropText.style.display    = '';
  fileInfo.style.display    = 'none';
  updateFusionIndicator();
  updateSearchButton();
  showEmpty();
}

// ══════════════════════════════════════════
// CHAMPS TEXTE  désignation + marque
// ══════════════════════════════════════════
inputDesig.addEventListener('input', () => {
  const hasVal = inputDesig.value.trim().length > 0;
  btnClearDesig.style.display  = hasVal ? 'block' : 'none';
  innerDesig.classList.toggle('has-value', hasVal);
  updateFusionIndicator();
  updateSearchButton();
});

inputMarque.addEventListener('input', () => {
  const hasVal = inputMarque.value.trim().length > 0;
  btnClearMarque.style.display  = hasVal ? 'block' : 'none';
  innerMarque.classList.toggle('has-value', hasVal);
  updateFusionIndicator();
  updateSearchButton();
});

btnClearDesig.addEventListener('click', () => {
  inputDesig.value             = '';
  btnClearDesig.style.display  = 'none';
  innerDesig.classList.remove('has-value');
  updateFusionIndicator();
  updateSearchButton();
});

btnClearMarque.addEventListener('click', () => {
  inputMarque.value             = '';
  btnClearMarque.style.display  = 'none';
  innerMarque.classList.remove('has-value');
  updateFusionIndicator();
  updateSearchButton();
});

// ══════════════════════════════════════════
// FUSION INDICATOR  — barre de pondération
// ══════════════════════════════════════════
function computeWeights() {
  const hasImg   = selectedFile !== null && currentMode !== 'text';
  const hasDesig = inputDesig.value.trim().length > 0 && currentMode !== 'image';
  const hasMarq  = inputMarque.value.trim().length > 0 && currentMode !== 'image';

  let wImg = hasImg   ? W_IMAGE  : 0;
  let wDes = hasDesig ? W_DESIG  : 0;
  let wMar = hasMarq  ? W_MARQUE : 0;
  const total = wImg + wDes + wMar;

  if (total === 0) return { wImg: 0, wDes: 0, wMar: 0, hasImg, hasDesig, hasMarq };

  return {
    wImg:     wImg / total,
    wDes:     wDes / total,
    wMar:     wMar / total,
    hasImg, hasDesig, hasMarq,
  };
}

function updateFusionIndicator() {
  const { wImg, wDes, wMar, hasImg, hasDesig, hasMarq } = computeWeights();

  const total = wImg + wDes + wMar;

  // Barre de fusion
  fsImg.style.width   = total > 0 ? `${Math.round(wImg * 100)}%` : '0%';
  fsDesig.style.width = total > 0 ? `${Math.round(wDes * 100)}%` : '0%';
  fsMarque.style.width= total > 0 ? `${Math.round(wMar * 100)}%` : '0%';

  // Afficher les labels dans les segments si assez larges
  fsImg.querySelector('span').style.opacity   = wImg > 0.15 ? '1' : '0';
  fsDesig.querySelector('span').style.opacity = wDes > 0.15 ? '1' : '0';
  fsMarque.querySelector('span').style.opacity= wMar > 0.15 ? '1' : '0';

  // Légende
  if (total === 0) {
    fusionLegend.textContent = 'Aucune entrée — renseignez au moins un champ';
    return;
  }

  const chips = [];
  if (hasImg)   chips.push(`<span class="fusion-chip"><span class="fusion-chip-dot img"></span>Image ${Math.round(wImg*100)}%</span>`);
  if (hasDesig) chips.push(`<span class="fusion-chip"><span class="fusion-chip-dot desig"></span>Désig. ${Math.round(wDes*100)}%</span>`);
  if (hasMarq)  chips.push(`<span class="fusion-chip"><span class="fusion-chip-dot marq"></span>Marque ${Math.round(wMar*100)}%</span>`);

  fusionLegend.innerHTML = chips.join('');
}

// ══════════════════════════════════════════
// ACTIVATION BOUTON
// ══════════════════════════════════════════
function updateSearchButton() {
  const { wImg, wDes, wMar } = computeWeights();
  const hasAny = (wImg + wDes + wMar) > 0;
  btnSearch.disabled = !hasAny;
}

// ══════════════════════════════════════════
// SLIDER top_k
// ══════════════════════════════════════════
topKSlider.addEventListener('input', () => {
  topKVal.textContent = topKSlider.value;
});

// ══════════════════════════════════════════
// LANCER LA RECHERCHE
// ══════════════════════════════════════════
btnSearch.addEventListener('click', runSearch);

async function runSearch() {
  const { hasImg, hasDesig, hasMarq } = computeWeights();
  if (!hasImg && !hasDesig && !hasMarq) return;

  const loaderSteps = [
    'Encodage de l\'image…',
    'Génération des embeddings CLIP…',
    'Fusion des vecteurs…',
    'Recherche dans l\'index FAISS…',
    'Récupération des résultats…',
  ];
  let step = 0;
  showLoader(loaderSteps[0]);
  btnSearch.classList.add('loading');
  btnSearch.innerHTML = '<span class="btn-icon">◈</span> Recherche en cours…';

  const loaderInterval = setInterval(() => {
    step = (step + 1) % loaderSteps.length;
    loaderText.textContent = loaderSteps[step];
  }, 500);

  // Construction du FormData
  const formData = new FormData();

  if (hasImg && selectedFile) {
    formData.append('file', selectedFile);
  }
  if (hasDesig && currentMode !== 'image') {
    formData.append('designation', inputDesig.value.trim());
  }
  if (hasMarq && currentMode !== 'image') {
    formData.append('marque', inputMarque.value.trim());
  }

  const topK = topKSlider.value;

  try {
    const res = await fetch(`${API}/api/match?top_k=${topK}`, {
      method: 'POST',
      body: formData,
    });
    clearInterval(loaderInterval);

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: 'Erreur serveur' }));
      throw new Error(err.detail || `Erreur ${res.status}`);
    }

    const data = await res.json();
    renderResults(data);

  } catch (err) {
    clearInterval(loaderInterval);
    showError(err.message || 'Impossible de contacter le serveur.');
  } finally {
    btnSearch.classList.remove('loading');
    btnSearch.innerHTML = '<span class="btn-icon">◈</span> Lancer la recherche';
  }
}

// ══════════════════════════════════════════
// AFFICHAGE DES RÉSULTATS
// ══════════════════════════════════════════
function renderResults(data) {
  hideAll();
  resultsGrid.style.display = 'grid';
  resultsMeta.style.display = 'inline-flex';
  resultsMeta.style.alignItems = 'center';
  resultsMeta.style.gap = '4px';

  // Badge mode
  const mode      = data.query_mode || 'image';
  const modeLabel = { trimodal: 'trimodal', bimodal: 'bimodal', image: 'image', designation: 'texte', marque: 'texte' }[mode] || mode;
  const modeClass = ['trimodal','bimodal'].includes(mode) ? mode : (mode === 'image' ? 'image' : 'text');
  resultsMeta.innerHTML =
    `${data.total_results} résultat${data.total_results > 1 ? 's' : ''} · ${data.processing_time_ms} ms` +
    `<span class="mode-badge ${modeClass}">${modeLabel}</span>`;

  resultsGrid.innerHTML = '';

  data.results.forEach((r, i) => {
    const card       = document.createElement('div');
    card.className   = 'result-card';
    card.style.animationDelay = `${i * 55}ms`;

    const confClass  = confToClass(r.confidence);
    const scoreW     = Math.min(Math.round(r.score * 100), 100);
    const scoreColor = scoreW >= 80 ? '#3ecf8e' : scoreW >= 65 ? '#f5a742' : '#e05555';

    const imgHtml = r.image_b64
      ? `<img src="data:image/jpeg;base64,${r.image_b64}" alt="${r.code}" loading="lazy"/>`
      : `<div class="card-no-img">◻</div>`;

    // Breakdown mini chips
    const bd = r.score_breakdown || {};
    let bdHtml = '';
    if (Object.keys(bd).length > 0) {
      bdHtml = '<div class="card-breakdown">';
      if (bd.image   != null) bdHtml += `<span class="bd-chip img"><span class="bd-dot"></span>${bd.image.toFixed(2)}</span>`;
      if (bd.designation != null) bdHtml += `<span class="bd-chip desig"><span class="bd-dot"></span>${bd.designation.toFixed(2)}</span>`;
      if (bd.marque  != null) bdHtml += `<span class="bd-chip marq"><span class="bd-dot"></span>${bd.marque.toFixed(2)}</span>`;
      bdHtml += '</div>';
    }

    const designationHtml = r.designation
      ? `<div class="card-designation" title="${r.designation}">${r.designation}</div>` : '';
    const marqueHtml = r.marque
      ? `<div class="card-marque">${r.marque}</div>` : '';

    card.innerHTML = `
      <div class="card-img-wrap">
        ${imgHtml}
        <div class="card-rank">#${r.rank}</div>
      </div>
      <div class="card-body">
        <div class="card-code">${r.code}</div>
        ${designationHtml}
        ${marqueHtml}
        <div class="card-footer">
          <span class="card-score">${r.score.toFixed(3)}</span>
          <span class="card-conf ${confClass}">${confLabel(r.confidence)}</span>
        </div>
        <div class="score-bar-track">
          <div class="score-bar-fill" style="width:${scoreW}%; background:${scoreColor}"></div>
        </div>
        ${bdHtml}
      </div>
    `;

    card.addEventListener('click', () => openModal(r));
    resultsGrid.appendChild(card);
  });
}

function confToClass(conf) {
  if (!conf) return 'conf-low';
  if (conf.includes('Très élevée') || conf.includes('Élevée')) return 'conf-high';
  if (conf.includes('Moyenne')) return 'conf-med';
  return 'conf-low';
}

function confLabel(conf) {
  if (!conf) return '—';
  if (conf.includes('Très élevée')) return 'Très élevée';
  if (conf.includes('Élevée'))      return 'Élevée';
  if (conf.includes('Moyenne'))     return 'Moyenne';
  return 'Faible';
}

// ══════════════════════════════════════════
// MODAL DÉTAIL
// ══════════════════════════════════════════
function openModal(r) {
  if (r.image_b64) {
    modalImg.src = `data:image/jpeg;base64,${r.image_b64}`;
    modalImg.style.display   = '';
    modalNoImg.style.display = 'none';
  } else {
    modalImg.src = '';
    modalImg.style.display   = 'none';
    modalNoImg.style.display = '';
  }

  modalRank.textContent = `Rang #${r.rank}`;
  modalCode.textContent = r.code;

  // Rows informations
  const rows = [
    ['Score fusionné',  r.score.toFixed(4)],
    ['Confiance',       confLabel(r.confidence)],
    ['Mode requête',    r.query_mode || '—'],
  ];
  if (r.designation) rows.push(['Désignation', r.designation]);
  if (r.marque)      rows.push(['Marque',      r.marque]);
  if (r.famille)     rows.push(['Famille',     r.famille]);
  if (r.categorie)   rows.push(['Catégorie',   r.categorie]);
  if (r.image_path)  rows.push(['Chemin image', r.image_path.split(/[\\/]/).slice(-2).join('/')]);

  modalRows.innerHTML = rows.map(([label, val]) => `
    <div class="modal-row">
      <span class="modal-row-label">${label}</span>
      <span class="modal-row-val">${val}</span>
    </div>
  `).join('');

  // Breakdown visuel
  const bd = r.score_breakdown || {};
  if (Object.keys(bd).length > 0) {
    const bdSection = document.createElement('div');
    bdSection.className = 'modal-breakdown';
    bdSection.innerHTML = `<div class="modal-breakdown-title">Détail par modalité</div>`;

    const entries = [
      ['image', 'img',   'Image',       bd.image],
      ['desig', 'desig', 'Désignation', bd.designation],
      ['marq',  'marq',  'Marque',      bd.marque],
    ];
    entries.forEach(([cls, barCls, label, val]) => {
      if (val == null) return;
      const pct = Math.round(val * 100);
      bdSection.innerHTML += `
        <div class="breakdown-row">
          <span class="breakdown-label ${cls}">${label}</span>
          <div class="breakdown-bar-track">
            <div class="breakdown-bar-fill ${barCls}" style="width:${pct}%"></div>
          </div>
          <span class="breakdown-val">${val.toFixed(3)}</span>
        </div>
      `;
    });

    modalRows.after(bdSection);
  }

  modalOverlay.style.display = 'flex';
  document.body.style.overflow = 'hidden';
}

modalClose.addEventListener('click', closeModal);
modalOverlay.addEventListener('click', (e) => { if (e.target === modalOverlay) closeModal(); });
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeModal();
  if (e.key === 'Enter' && !btnSearch.disabled && modalOverlay.style.display === 'none') runSearch();
});

function closeModal() {
  // Nettoyer le breakdown dynamique
  const oldBd = document.querySelector('.modal-breakdown');
  if (oldBd) oldBd.remove();
  modalOverlay.style.display = 'none';
  document.body.style.overflow = '';
}

// ══════════════════════════════════════════
// ÉTATS UI
// ══════════════════════════════════════════
function hideAll() {
  emptyState.style.display  = 'none';
  loaderWrap.style.display  = 'none';
  resultsGrid.style.display = 'none';
  errorState.style.display  = 'none';
  resultsMeta.style.display = 'none';
}
function showEmpty()  { hideAll(); emptyState.style.display = 'flex'; }
function showLoader(text = 'Analyse en cours…') { hideAll(); loaderWrap.style.display = 'flex'; loaderText.textContent = text; }
function showError(msg) { hideAll(); errorState.style.display = 'flex'; errorMsg.textContent = msg; }

function formatSize(bytes) {
  if (bytes < 1024)      return `${bytes} o`;
  if (bytes < 1048576)   return `${(bytes/1024).toFixed(1)} Ko`;
  return `${(bytes/1048576).toFixed(1)} Mo`;
}

// ══════════════════════════════════════════
// INIT
// ══════════════════════════════════════════
applyMode(currentMode);
updateFusionIndicator();
checkHealth();