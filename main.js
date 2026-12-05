// --- NeuroScan AI Frontend Application Logic (PyTorch + Real Grad-CAM) ---

document.addEventListener('DOMContentLoaded', () => {
    let currentSampleId = 'S-TEST-04';
    let loadedImageBase64 = null;
    let modelResults = null;
    let backendConnected = false;
    let apiBase = '';
    let staticShowcase = {};
    let activeViewerMode = 'xai';
    let threeScene, threeCamera, threeRenderer, threeBrainMesh, threeTumorMesh;
    const threeSlicePlanes = [];

    const SAMPLE_KEYS = ['glioma', 'meningioma', 'pituitary', 'healthy'];
    const SAMPLE_IDS = {
        glioma: 'S-TEST-01',
        meningioma: 'S-TEST-02',
        healthy: 'S-TEST-03',
        pituitary: 'S-TEST-04',
    };

    let sampleRegistry = [];

    // Longitudinal Demo Timeline (illustrative progression view)
    const progressionHistory = {
        'S-TEST-04': [
            { date: 'Mar 12, 2026', volume: 15.3, desc: 'Baseline research sequence (demo placeholder).' },
            { date: 'May 02, 2026', volume: 14.2, desc: 'Follow-up research sequence (demo placeholder).' },
            { date: 'Jun 05, 2026', volume: 12.5, desc: 'Latest sequence showing 18.3% simulated reduction.' }
        ],
        'S-TEST-01': [
            { date: 'Jan 10, 2026', volume: 21.0, desc: 'Initial observation (demo placeholder).' },
            { date: 'Mar 15, 2026', volume: 22.8, desc: 'Interval volume increase (demo placeholder).' },
            { date: 'May 24, 2026', volume: 24.6, desc: 'Latest sequence (demo placeholder).' }
        ],
        'S-TEST-02': [
            { date: 'Nov 02, 2025', volume: 8.0, desc: 'Initial finding (demo placeholder).' },
            { date: 'Feb 18, 2026', volume: 8.1, desc: 'Stable dimensions (demo placeholder).' },
            { date: 'Apr 12, 2026', volume: 8.2, desc: 'Stable interval follow-up (demo placeholder).' }
        ]
    };

    function showToast(message, isError = false) {
        const toast = document.createElement('div');
        toast.style.cssText = `
            position: fixed; bottom: 20px; right: 20px;
            background: ${isError ? '#3b0d14' : '#1e293b'};
            color: ${isError ? '#fecaca' : '#38bdf8'};
            border: 1px solid ${isError ? '#ef4444' : '#0284c7'};
            padding: 12px 20px; border-radius: 8px;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.35);
            z-index: 9999; font-family: Inter, sans-serif;
            font-size: 13px; max-width: 360px; line-height: 1.45;
        `;
        toast.innerText = message;
        document.body.appendChild(toast);
        setTimeout(() => {
            toast.style.opacity = '0';
            toast.style.transition = 'opacity 0.4s ease';
            setTimeout(() => toast.remove(), 400);
        }, 5000);
    }

    // --- Tab Navigation ---
    const navItems = document.querySelectorAll('.nav-item');
    const contentViews = document.querySelectorAll('.content-view');

    function switchTab(tabId) {
        navItems.forEach(item => {
            item.classList.toggle('active', item.getAttribute('data-tab') === tabId);
        });
        contentViews.forEach(view => {
            const isTarget = view.id === `view-${tabId}`;
            view.classList.toggle('active', isTarget);
            if (isTarget) {
                if (tabId === 'viewer3d') initThreeJs();
                if (tabId === 'growth') initProgressionTracker();
            }
        });
    }

    navItems.forEach(item => {
        item.addEventListener('click', () => switchTab(item.getAttribute('data-tab')));
    });

    const btnGoToUpload = document.getElementById('btnGoToUpload');
    if (btnGoToUpload) {
        btnGoToUpload.addEventListener('click', () => switchTab('analyze'));
    }

    // --- Theme Toggle ---
    const themeToggle = document.getElementById('themeToggle');
    themeToggle.addEventListener('click', () => {
        document.body.classList.toggle('light-theme');
        document.body.classList.toggle('dark-theme');
        const isDark = document.body.classList.contains('dark-theme');
        themeToggle.innerHTML = isDark ? '<i class="fa-solid fa-moon"></i>' : '<i class="fa-solid fa-sun"></i>';
    });

    async function probeBackendBase() {
        const isLocalHost = ['localhost', '127.0.0.1', ''].includes(window.location.hostname);
        if (!isLocalHost && window.location.protocol !== 'file:') {
            return null;
        }
        const candidates = window.location.protocol === 'file:'
            ? ['http://127.0.0.1:5000', 'http://localhost:5000']
            : ['', 'http://127.0.0.1:5000'];

        for (const base of candidates) {
            try {
                const resp = await fetch(`${base}/api/health`);
                if (resp.ok) {
                    const health = await resp.json();
                    if (health.model_loaded) {
                        apiBase = base;
                        return health;
                    }
                }
            } catch (_err) {
                // Try next candidate
            }
        }
        return null;
    }

    // --- Backend Health & Evaluation Metrics Initialization ---
    async function initDashboardData() {
        const statusEl = document.getElementById('backendStatusIndicator');
        const statusText = document.getElementById('backendStatusText');

        const health = await probeBackendBase();
        if (health) {
            backendConnected = true;
            statusEl.classList.remove('offline');
            statusEl.classList.add('online');
            statusText.innerText = `PyTorch Backend Connected (${String(health.device || 'cpu').toUpperCase()})`;
        } else {
            backendConnected = false;
            const browserReady = window.NeuroScanBrowserCNN && window.NeuroScanBrowserCNN.isReady();
            statusEl.classList.toggle('offline', !browserReady);
            statusEl.classList.toggle('online', Boolean(browserReady));
            statusText.innerText = browserReady
                ? 'In-Browser CNN Ready (Static Mode + Grad-CAM)'
                : 'Static Demo Mode (Precomputed PyTorch Outputs)';
        }

        // Load evaluation metrics (live API -> static JSON -> embedded JS fallback for file://)
        let metricsLoaded = false;
        try {
            let metricsResp = backendConnected ? await fetch(`${apiBase}/api/metrics`) : null;
            if (!metricsResp || !metricsResp.ok) {
                metricsResp = await fetch('evaluation_metrics.json');
            }
            if (metricsResp && metricsResp.ok) {
                renderEvaluationMetrics(await metricsResp.json());
                metricsLoaded = true;
            }
        } catch (err) {
            console.warn('Could not fetch evaluation_metrics.json:', err);
        }
        if (!metricsLoaded && window.NEUROSCAN_METRICS) {
            renderEvaluationMetrics(window.NEUROSCAN_METRICS);
        }

        // Load held-out test showcase outputs (static JSON -> embedded JS fallback for file://)
        let showcaseData = null;
        try {
            const showcaseResp = await fetch('static_model_showcase.json');
            if (showcaseResp.ok) {
                showcaseData = await showcaseResp.json();
            }
        } catch (err) {
            console.warn('Could not fetch static_model_showcase.json:', err);
        }
        if (!showcaseData && window.NEUROSCAN_SHOWCASE) {
            showcaseData = window.NEUROSCAN_SHOWCASE;
        }
        if (showcaseData) {
            staticShowcase = showcaseData;
            sampleRegistry = SAMPLE_KEYS.filter(k => staticShowcase[k]).map(k => {
                const entry = staticShowcase[k];
                return {
                    sampleKey: k,
                    id: SAMPLE_IDS[k] || k.toUpperCase(),
                    groundTruth: entry.ground_truth || entry.type,
                    source: entry.filename,
                    diagnosis: entry.type,
                    confidence: `${Number(entry.confidence).toFixed(1)}%`,
                    size: entry.volume,
                    status: entry.class_key === 'notumor' ? 'stable' : 'action',
                };
            });
            renderPatientTable();
        }
    }

    function renderEvaluationMetrics(metrics) {
        const te = metrics.test_evaluation || {};
        const ds = metrics.dataset || {};
        const splits = ds.splits || {};

        document.getElementById('metricTestAcc').innerText = `${(Number(te.test_accuracy || 0) * 100).toFixed(2)}%`;
        document.getElementById('metricMacroF1').innerText = `${(Number(te.macro_f1 || 0) * 100).toFixed(2)}%`;

        const trN = splits.train ? splits.train.total : '--';
        const vaN = splits.validation ? splits.validation.total : '--';
        const teN = splits.test ? splits.test.total : '--';
        document.getElementById('metricSplitCounts').innerText = `${trN} / ${vaN} / ${teN}`;

        const kindLabel = ds.kind === 'synthetic_t1_contrast_benchmark'
            ? 'Synthetic T1 Benchmark'
            : 'External MRI Dataset';
        document.getElementById('metricDatasetScope').innerText = `${ds.total_images || '--'} Scans`;
        document.getElementById('metricDatasetCaption').innerText = `4 Classes • ${kindLabel}`;

        // Render Confusion Matrix table
        const cm = te.confusion_matrix || {};
        const labels = cm.labels || [];
        const matrix = cm.matrix || [];
        const cmContainer = document.getElementById('confusionMatrixContainer');
        if (labels.length && matrix.length) {
            let html = '<table class="cm-table"><thead><tr><th>True \\ Pred</th>';
            labels.forEach(lbl => { html += `<th>${lbl}</th>`; });
            html += '</tr></thead><tbody>';
            matrix.forEach((row, rIdx) => {
                html += `<tr><th>${labels[rIdx]}</th>`;
                row.forEach((val, cIdx) => {
                    const cls = rIdx === cIdx ? 'cm-cell-diag' : (val > 0 ? 'cm-cell-off' : 'cm-cell-zero');
                    html += `<td class="${cls}">${val}</td>`;
                });
                html += '</tr>';
            });
            html += '</tbody></table>';
            cmContainer.innerHTML = html;
        }

        // Render Per-Class Precision, Recall, F1 Table
        const perClass = te.per_class || {};
        const tbody = document.getElementById('perClassMetricsBody');
        tbody.innerHTML = '';
        Object.keys(perClass).forEach(key => {
            const row = perClass[key];
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><strong>${row.display_name}</strong></td>
                <td>${(Number(row.precision) * 100).toFixed(1)}%</td>
                <td>${(Number(row.recall) * 100).toFixed(1)}%</td>
                <td>${(Number(row.f1_score) * 100).toFixed(1)}%</td>
                <td>${row.support}</td>
            `;
            tbody.appendChild(tr);
        });

        // Append Macro Average summary row
        const macroTr = document.createElement('tr');
        macroTr.style.borderTop = '1px solid var(--border-color)';
        macroTr.innerHTML = `
            <td><strong>Macro Avg</strong></td>
            <td><strong>${(Number(te.macro_precision || 0) * 100).toFixed(1)}%</strong></td>
            <td><strong>${(Number(te.macro_recall || 0) * 100).toFixed(1)}%</strong></td>
            <td><strong>${(Number(te.macro_f1 || 0) * 100).toFixed(1)}%</strong></td>
            <td><strong>${teN}</strong></td>
        `;
        tbody.appendChild(macroTr);
    }

    function renderPatientTable(filterText = '') {
        const tbody = document.getElementById('patientTableBody');
        tbody.innerHTML = '';
        const query = filterText.trim().toLowerCase();

        sampleRegistry
            .filter(item => !query || item.groundTruth.toLowerCase().includes(query) || item.diagnosis.toLowerCase().includes(query) || item.id.toLowerCase().includes(query))
            .forEach(p => {
                const tr = document.createElement('tr');
                const classLabel = p.diagnosis.toLowerCase().replace(/\s+/g, '');
                tr.innerHTML = `
                    <td><strong>${p.id}</strong></td>
                    <td>${p.groundTruth}</td>
                    <td><code>${p.source}</code></td>
                    <td><span class="tumor-label ${classLabel}">${p.diagnosis}</span></td>
                    <td>${p.confidence}</td>
                    <td>${p.size}</td>
                    <td><span class="badge-status ${p.status}">${p.status.toUpperCase()}</span></td>
                    <td>
                        <button class="btn btn-sm btn-outline btn-analyze-patient" data-id="${p.id}" data-sample="${p.sampleKey}">
                            <i class="fa-solid fa-microscope"></i> Inspect
                        </button>
                    </td>
                `;
                tbody.appendChild(tr);
            });

        document.querySelectorAll('.btn-analyze-patient').forEach(btn => {
            btn.addEventListener('click', () => {
                const sampleKey = btn.getAttribute('data-sample');
                currentSampleId = btn.getAttribute('data-id');
                switchTab('analyze');
                if (sampleKey) triggerSampleInference(sampleKey);
            });
        });
    }

    const searchInput = document.querySelector('.header-search input');
    if (searchInput) {
        searchInput.addEventListener('input', e => renderPatientTable(e.target.value));
    }

    // --- Upload & Sample Selection ---
    const dropZone = document.getElementById('dropZone');
    const mriFileInput = document.getElementById('mriFileInput');

    dropZone.addEventListener('click', () => mriFileInput.click());
    dropZone.addEventListener('dragover', e => {
        e.preventDefault();
        dropZone.classList.add('drag-over');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
    dropZone.addEventListener('drop', e => {
        e.preventDefault();
        dropZone.classList.remove('drag-over');
        if (e.dataTransfer.files.length > 0) handleFileUpload(e.dataTransfer.files[0]);
    });
    mriFileInput.addEventListener('change', e => {
        if (e.target.files.length > 0) handleFileUpload(e.target.files[0]);
    });

    function handleFileUpload(file) {
        const reader = new FileReader();
        reader.onload = event => {
            loadedImageBase64 = event.target.result;
            analyzeUploadedBlob(file, file.name, loadedImageBase64);
        };
        reader.readAsDataURL(file);
        mriFileInput.value = '';
    }

    document.querySelectorAll('.sample-item').forEach(item => {
        item.addEventListener('click', () => {
            triggerSampleInference(item.getAttribute('data-sample'));
        });
    });

    async function triggerSampleInference(sampleKey) {
        const imgPath = `samples/${sampleKey}.png`;
        loadedImageBase64 = imgPath;

        if (backendConnected) {
            try {
                const imgResp = await fetch(imgPath);
                const blob = await imgResp.blob();
                await analyzeUploadedBlob(blob, `${sampleKey}.png`, imgPath);
                return;
            } catch (err) {
                console.warn('Live backend call failed for sample, using precomputed snapshot:', err);
            }
        }

        const precomputed = staticShowcase[sampleKey];
        if (!precomputed) {
            showToast('Sample data not loaded. Run `python train.py` or start `python app.py`.', true);
            return;
        }
        presentInferenceResult(imgPath, precomputed);
    }

    async function analyzeUploadedBlob(fileOrBlob, filename, displaySrc) {
        const scanningOverlay = document.getElementById('scanningOverlay');
        const imageWrapper = document.getElementById('imageWrapper');
        const emptyViewerMessage = document.getElementById('emptyViewerMessage');

        emptyViewerMessage.classList.add('hidden');
        imageWrapper.classList.add('hidden');
        scanningOverlay.classList.remove('hidden');

        const formData = new FormData();
        formData.append('file', fileOrBlob, filename);

        if (!backendConnected) {
            const health = await probeBackendBase();
            if (health) {
                backendConnected = true;
                const statusEl = document.getElementById('backendStatusIndicator');
                const statusText = document.getElementById('backendStatusText');
                statusEl.classList.remove('offline');
                statusEl.classList.add('online');
                statusText.innerText = `PyTorch Backend Connected (${String(health.device || 'cpu').toUpperCase()})`;
            }
        }

        if (backendConnected) {
            try {
                const resp = await fetch(`${apiBase}/api/analyze`, { method: 'POST', body: formData });
                const payload = await resp.json();
                if (!resp.ok) {
                    throw new Error(payload.error || 'Inference request failed.');
                }
                presentInferenceResult(displaySrc, payload);
                return;
            } catch (err) {
                console.warn('Flask backend failed, falling back to browser CNN:', err);
            }
        }

        if (window.NeuroScanBrowserCNN && window.NeuroScanBrowserCNN.isReady()) {
            try {
                const payload = await window.NeuroScanBrowserCNN.analyzeDataUrl(displaySrc, filename);
                presentInferenceResult(displaySrc, payload);
                return;
            } catch (err) {
                scanningOverlay.classList.add('hidden');
                emptyViewerMessage.classList.remove('hidden');
                showToast(err.message || 'Could not analyze uploaded image.', true);
                return;
            }
        }

        scanningOverlay.classList.add('hidden');
        imageWrapper.classList.remove('hidden');
        const sourceImg = document.getElementById('sourceMriImage');
        sourceImg.src = displaySrc;
        showToast(
            'PyTorch Flask backend is not running and browser CNN weights are unavailable. Start "python app.py" or select one of the 4 precomputed samples.',
            true
        );
    }

    function presentInferenceResult(imgSrc, payload) {
        const scanningOverlay = document.getElementById('scanningOverlay');
        const imageWrapper = document.getElementById('imageWrapper');
        const emptyViewerMessage = document.getElementById('emptyViewerMessage');
        const sourceImg = document.getElementById('sourceMriImage');

        emptyViewerMessage.classList.add('hidden');
        scanningOverlay.classList.add('hidden');
        imageWrapper.classList.remove('hidden');

        const onReady = () => {
            modelResults = payload;
            displayInferenceResults();
            // Switch viewer tab to Grad-CAM by default when tumor is predicted
            setViewerMode(modelResults.class_key === 'notumor' ? 'mri' : 'xai');
            drawVisualLayers();
        };

        sourceImg.onload = () => {
            sourceImg.onload = null;
            onReady();
        };
        sourceImg.src = imgSrc;
        if (sourceImg.complete && sourceImg.naturalWidth > 0) {
            sourceImg.onload = null;
            onReady();
        }
    }

    function displayInferenceResults() {
        const resultsCard = document.getElementById('resultsCard');
        const adjustmentsPanel = document.getElementById('adjustmentsPanel');

        resultsCard.classList.remove('hidden');
        adjustmentsPanel.classList.remove('disabled');

        const badge = document.getElementById('resultsBadge');
        badge.innerText = modelResults.type;
        badge.className = `findings-badge tumor-label ${modelResults.type.toLowerCase().replace(/\s+/g, '')}`;
        document.getElementById('resultsConfidence').innerText = `${Number(modelResults.confidence).toFixed(1)}% Softmax`;
        document.getElementById('resultsBarFill').style.width = `${Math.min(100, Number(modelResults.confidence))}%`;

        // Render full 4-class probability distribution
        const probContainer = document.getElementById('classProbabilities');
        probContainer.innerHTML = '';
        const probs = modelResults.probabilities || {};
        Object.entries(probs)
            .sort((a, b) => b[1] - a[1])
            .forEach(([label, pct]) => {
                const row = document.createElement('div');
                row.className = 'prob-row';
                row.innerHTML = `
                    <div class="prob-row-head"><span>${label}</span><span>${Number(pct).toFixed(1)}%</span></div>
                    <div class="prob-bar-track"><div class="prob-bar-fill" style="width:${Math.min(100, Number(pct))}%"></div></div>
                `;
                probContainer.appendChild(row);
            });

        document.getElementById('tumorWidth').innerText = modelResults.width;
        document.getElementById('tumorHeight').innerText = modelResults.height;
        document.getElementById('tumorArea').innerText = modelResults.area;
        document.getElementById('tumorVolume').innerText = modelResults.volume;
        document.getElementById('tumorLocation').innerText = modelResults.location;
        document.getElementById('reportTextArea').value = modelResults.report;

        const coords = modelResults.coordinates || { x: 0, y: 0, z: 0 };
        document.getElementById('coordX').innerText = Number(coords.x).toFixed(2);
        document.getElementById('coordY').innerText = Number(coords.y).toFixed(2);
        document.getElementById('coordZ').innerText = Number(coords.z).toFixed(2);
    }

    // --- Real Grad-CAM & Saliency Overlay Rendering ---
    const gradCamCanvas = document.getElementById('gradCamCanvas');
    const segmentationCanvas = document.getElementById('segmentationCanvas');
    const bboxOverlay = document.getElementById('boundingBoxOverlay');
    const sourceImg = document.getElementById('sourceMriImage');

    function drawOverlayImage(canvas, dataUrl, w, h) {
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, w, h);
        if (!dataUrl) return;
        const overlay = new Image();
        overlay.onload = () => {
            ctx.clearRect(0, 0, w, h);
            ctx.drawImage(overlay, 0, 0, w, h);
        };
        overlay.src = dataUrl;
    }

    function drawVisualLayers() {
        const w = sourceImg.clientWidth || 256;
        const h = sourceImg.clientHeight || 256;
        gradCamCanvas.width = w;
        gradCamCanvas.height = h;
        segmentationCanvas.width = w;
        segmentationCanvas.height = h;

        const ctxGrad = gradCamCanvas.getContext('2d');
        const ctxSeg = segmentationCanvas.getContext('2d');
        ctxGrad.clearRect(0, 0, w, h);
        ctxSeg.clearRect(0, 0, w, h);
        bboxOverlay.style.display = 'none';

        if (!modelResults || modelResults.class_key === 'notumor') return;

        drawOverlayImage(gradCamCanvas, modelResults.gradcam_overlay_png, w, h);
        drawOverlayImage(segmentationCanvas, modelResults.saliency_mask_png, w, h);

        if (modelResults.bbox && document.getElementById('showBbox').checked && activeViewerMode !== 'mri') {
            const scaleX = w / 256;
            const scaleY = h / 256;
            const bb = modelResults.bbox;
            bboxOverlay.style.left = `${bb.x * scaleX}px`;
            bboxOverlay.style.top = `${bb.y * scaleY}px`;
            bboxOverlay.style.width = `${bb.w * scaleX}px`;
            bboxOverlay.style.height = `${bb.h * scaleY}px`;
            bboxOverlay.style.display = 'block';
        }

        updateOpacityStyles();
    }

    const gradCamOpacitySlider = document.getElementById('gradCamOpacity');
    const maskOpacitySlider = document.getElementById('maskOpacity');
    const showBboxCheckbox = document.getElementById('showBbox');

    function updateOpacityStyles() {
        gradCamCanvas.style.opacity = gradCamOpacitySlider.value / 100;
        document.getElementById('opacityVal').innerText = `${gradCamOpacitySlider.value}%`;

        segmentationCanvas.style.opacity = maskOpacitySlider.value / 100;
        document.getElementById('maskOpacityVal').innerText = `${maskOpacitySlider.value}%`;

        if (modelResults && modelResults.bbox && modelResults.class_key !== 'notumor' && activeViewerMode !== 'mri') {
            bboxOverlay.style.display = showBboxCheckbox.checked ? 'block' : 'none';
        } else {
            bboxOverlay.style.display = 'none';
        }
    }

    gradCamOpacitySlider.addEventListener('input', updateOpacityStyles);
    maskOpacitySlider.addEventListener('input', updateOpacityStyles);
    showBboxCheckbox.addEventListener('change', updateOpacityStyles);

    window.addEventListener('resize', () => {
        if (modelResults && sourceImg.src) drawVisualLayers();
    });

    function setViewerMode(mode) {
        activeViewerMode = mode;
        document.querySelectorAll('.viewer-tab').forEach(tab => {
            tab.classList.toggle('active', tab.getAttribute('data-viewer-mode') === mode);
        });

        if (mode === 'mri') {
            gradCamCanvas.classList.add('hidden');
            segmentationCanvas.classList.add('hidden');
            bboxOverlay.style.display = 'none';
        } else if (mode === 'xai') {
            gradCamCanvas.classList.remove('hidden');
            segmentationCanvas.classList.add('hidden');
            if (modelResults && modelResults.bbox) {
                bboxOverlay.style.borderColor = 'var(--accent-red)';
                bboxOverlay.style.boxShadow = '0 0 8px rgba(239, 68, 68, 0.4)';
            }
            updateOpacityStyles();
        } else if (mode === 'segment') {
            gradCamCanvas.classList.add('hidden');
            segmentationCanvas.classList.remove('hidden');
            if (modelResults && modelResults.bbox) {
                bboxOverlay.style.borderColor = 'var(--accent-teal)';
                bboxOverlay.style.boxShadow = '0 0 8px rgba(0, 242, 254, 0.4)';
            }
            updateOpacityStyles();
        }
    }

    document.querySelectorAll('.viewer-tab').forEach(tab => {
        tab.addEventListener('click', () => setViewerMode(tab.getAttribute('data-viewer-mode')));
    });

    // --- Edit, Export & Demo Log Actions ---
    document.getElementById('btnEditReport').addEventListener('click', () => {
        const txtArea = document.getElementById('reportTextArea');
        const btn = document.getElementById('btnEditReport');
        if (txtArea.readOnly) {
            txtArea.readOnly = false;
            txtArea.focus();
            btn.innerHTML = '<i class="fa-solid fa-check"></i> Save';
            btn.classList.replace('btn-secondary', 'btn-primary');
        } else {
            txtArea.readOnly = true;
            btn.innerHTML = '<i class="fa-solid fa-edit"></i> Edit';
            btn.classList.replace('btn-primary', 'btn-secondary');
            if (modelResults) modelResults.report = txtArea.value;
        }
    });

    document.getElementById('btnDownloadReportPDF').addEventListener('click', () => {
        if (!modelResults) return;
        const content = [
            'NEUROSCAN AI — RESEARCH PROTOTYPE FINDINGS REPORT',
            '==================================================',
            `Scan Filename: ${modelResults.filename}`,
            `Inference Mode: ${modelResults.inference_mode}`,
            '',
            modelResults.report,
            ''
        ].join('\n');
        const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = `NeuroScan_${modelResults.type.replace(/\s+/g, '_')}_Findings.txt`;
        link.click();
        URL.revokeObjectURL(url);
    });

    document.getElementById('btnSaveToRegistry').addEventListener('click', () => {
        if (!modelResults) return;
        sampleRegistry.unshift({
            sampleKey: modelResults.class_key === 'notumor' ? 'healthy' : modelResults.class_key,
            id: `S-RUN-${Math.floor(100 + Math.random() * 900)}`,
            groundTruth: 'Custom Upload',
            source: modelResults.filename,
            diagnosis: modelResults.type,
            confidence: `${Number(modelResults.confidence).toFixed(1)}%`,
            size: modelResults.volume,
            status: modelResults.class_key === 'notumor' ? 'stable' : 'action',
        });
        renderPatientTable();
        showToast('Added inference result to session Demo Log.');
        switchTab('dashboard');
    });

    // --- 3D Brain Viewer (Three.js) ---
    function initThreeJs() {
        const container = document.getElementById('threeJsContainer');
        if (threeScene) {
            updateThreeTumorPosition();
            return;
        }
        const width = container.clientWidth || 600;
        const height = container.clientHeight || 420;

        threeScene = new THREE.Scene();
        threeScene.background = new THREE.Color(0x0a0d16);

        threeCamera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
        threeCamera.position.set(0, 0, 4);

        threeRenderer = new THREE.WebGLRenderer({ antialias: true });
        threeRenderer.setSize(width, height);
        threeRenderer.setPixelRatio(window.devicePixelRatio);
        container.appendChild(threeRenderer.domElement);

        const controls = new THREE.OrbitControls(threeCamera, threeRenderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.05;

        threeScene.add(new THREE.AmbientLight(0xffffff, 0.45));
        const dirLight = new THREE.DirectionalLight(0xffffff, 0.8);
        dirLight.position.set(5, 5, 5);
        threeScene.add(dirLight);

        const brainGeometry = new THREE.SphereGeometry(1.2, 32, 16);
        brainGeometry.scale(1, 1.25, 0.85);
        const brainMaterial = new THREE.MeshPhongMaterial({
            color: 0x2563eb,
            wireframe: true,
            transparent: true,
            opacity: 0.15,
            shininess: 100
        });
        threeBrainMesh = new THREE.Mesh(brainGeometry, brainMaterial);
        threeScene.add(threeBrainMesh);

        const tumorGeometry = new THREE.SphereGeometry(0.18, 16, 16);
        const tumorMaterial = new THREE.MeshPhongMaterial({
            color: 0xef4444,
            emissive: 0x7c3aed,
            shininess: 120,
            transparent: true,
            opacity: 0.85
        });
        threeTumorMesh = new THREE.Mesh(tumorGeometry, tumorMaterial);
        threeScene.add(threeTumorMesh);

        const gridHelperX = new THREE.GridHelper(2.5, 10, 0x00f2fe, 0x1e293b);
        gridHelperX.rotation.x = Math.PI / 2;
        gridHelperX.position.z = -1;
        threeScene.add(gridHelperX);
        threeSlicePlanes.push(gridHelperX);

        updateThreeTumorPosition();

        const opacitySlider = document.getElementById('threeBrainOpacity');
        opacitySlider.addEventListener('input', () => {
            brainMaterial.opacity = opacitySlider.value / 300;
        });

        window.addEventListener('resize', () => {
            const w = container.clientWidth;
            const h = container.clientHeight;
            if (!w || !h) return;
            threeCamera.aspect = w / h;
            threeCamera.updateProjectionMatrix();
            threeRenderer.setSize(w, h);
        });

        const clock = new THREE.Clock();
        function animate() {
            requestAnimationFrame(animate);
            controls.update();
            threeBrainMesh.rotation.y += 0.003;
            threeTumorMesh.rotation.y += 0.005;
            const pulsateSpeed = parseInt(document.getElementById('threeTumorPulsate').value, 10) || 5;
            const scale = 1 + Math.sin(clock.getElapsedTime() * pulsateSpeed) * 0.15;
            threeTumorMesh.scale.set(scale, scale, scale);
            const showSlices = document.getElementById('threeShowSlices').checked;
            threeSlicePlanes.forEach(p => { p.visible = showSlices; });
            threeRenderer.render(threeScene, threeCamera);
        }
        animate();
    }

    function updateThreeTumorPosition() {
        if (!threeTumorMesh) return;
        if (modelResults && modelResults.class_key !== 'notumor') {
            const coords = modelResults.coordinates || { x: 0, y: 0, z: 0 };
            threeTumorMesh.position.set(coords.x * 1.4, coords.y * 1.4, coords.z * 1.4);
            threeTumorMesh.visible = true;
        } else {
            threeTumorMesh.visible = false;
        }
    }

    // --- Progression Tracker (Demo Illustration) ---
    let progressionChart = null;

    function initProgressionTracker() {
        const patientSelect = document.getElementById('growthPatientSelect');
        if (patientSelect.options.length === 0) {
            const entries = [
                { id: 'S-TEST-04', label: 'Demo Sequence A (Pituitary)' },
                { id: 'S-TEST-01', label: 'Demo Sequence B (Glioma)' },
                { id: 'S-TEST-02', label: 'Demo Sequence C (Meningioma)' }
            ];
            entries.forEach(item => {
                const opt = document.createElement('option');
                opt.value = item.id;
                opt.innerText = item.label;
                patientSelect.appendChild(opt);
            });
            patientSelect.addEventListener('change', () => updateProgressionData(patientSelect.value));
        }
        updateProgressionData(patientSelect.value || 'S-TEST-04');
    }

    function updateProgressionData(seqId) {
        const history = progressionHistory[seqId] || progressionHistory['S-TEST-04'];
        const timelineContainer = document.getElementById('growthTimeline');
        timelineContainer.innerHTML = '';

        const chartLabels = [];
        const chartData = [];
        history.forEach((h, idx) => {
            chartLabels.push(h.date);
            chartData.push(h.volume);
            const item = document.createElement('div');
            item.className = `timeline-item ${idx === history.length - 1 ? 'active' : ''}`;
            item.innerHTML = `
                <div class="timeline-date">${h.date}</div>
                <div class="timeline-title">Volume: ${h.volume} cm³</div>
                <div class="timeline-desc">${h.desc}</div>
            `;
            timelineContainer.appendChild(item);
        });

        const assessmentContainer = document.getElementById('growthAssessmentContainer');
        const assessmentIcon = document.getElementById('growthAssessmentIcon');
        const assessmentTitle = document.getElementById('growthAssessmentTitle');
        const assessmentText = document.getElementById('growthAssessmentText');

        const firstVol = history[0].volume;
        const lastVol = history[history.length - 1].volume;
        const diff = lastVol - firstVol;
        const percent = ((diff / firstVol) * 100).toFixed(1);

        if (diff < 0) {
            assessmentContainer.className = 'assessment-container success';
            assessmentIcon.className = 'fa-solid fa-circle-down assessment-icon';
            assessmentTitle.innerText = `Simulated volume decreased by ${Math.abs(percent)}%`;
            assessmentText.innerText = `Illustrative demo comparison (${history[0].date} → ${history[history.length - 1].date}): ${firstVol} cm³ to ${lastVol} cm³. Not a clinical evaluation.`;
        } else {
            assessmentContainer.className = 'assessment-container danger';
            assessmentIcon.className = 'fa-solid fa-circle-up assessment-icon';
            assessmentTitle.innerText = `Simulated volume increased by ${percent}%`;
            assessmentText.innerText = `Illustrative demo comparison (${history[0].date} → ${history[history.length - 1].date}): ${firstVol} cm³ to ${lastVol} cm³. Not a clinical evaluation.`;
        }

        if (progressionChart) progressionChart.destroy();
        const ctx = document.getElementById('progressionChart').getContext('2d');
        progressionChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: chartLabels,
                datasets: [{
                    label: 'Demo Volume (cm³)',
                    data: chartData,
                    borderColor: '#7c3aed',
                    backgroundColor: 'rgba(124, 58, 237, 0.1)',
                    borderWidth: 3,
                    pointBackgroundColor: '#00f2fe',
                    pointBorderColor: '#fff',
                    pointRadius: 6,
                    tension: 0.35,
                    fill: true
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, ticks: { color: '#9ca3af' } },
                    y: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, ticks: { color: '#9ca3af' }, suggestedMin: 0 }
                }
            }
        });
    }

    initDashboardData();
});
