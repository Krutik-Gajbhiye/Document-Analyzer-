/**
 * zelite | Enterprise Document Intelligence JS Controller
 * Controls: dashboard metrics, interactive filtering, pipeline animations,
 * line-wise OCR laser scanner, HitL actions, recommendations, and AI chat widget.
 */

document.addEventListener('DOMContentLoaded', () => {
    // ==========================================
    // State Registry
    // ==========================================
    let currentReport = null;
    let selectedFile = null;
    let charts = {};
    let activeFilter = null;      // 'needs_review' | 'approved' | 'all' | class_name
    let allRecentDocs = [];       // cached full list for filtering
    let chatIsOpen = false;

    // ==========================================
    // DOM Elements
    // ==========================================
    const openUploadBtn      = document.getElementById('openUploadBtn');
    const closeUploadBtn     = document.getElementById('closeUploadBtn');
    const uploadModal        = document.getElementById('uploadModal');
    const dropZone           = document.getElementById('dropZone');
    const fileInput          = document.getElementById('fileInput');
    const selectedFileContainer = document.getElementById('selectedFileContainer');
    const selectedFileName   = document.getElementById('selectedFileName');
    const selectedFileSize   = document.getElementById('selectedFileSize');
    const startProcessBtn    = document.getElementById('startProcessBtn');

    const workspacePanel     = document.getElementById('workspacePanel');
    const closeWorkspaceBtn  = document.getElementById('closeWorkspaceBtn');
    const ocrCanvas          = document.getElementById('ocrCanvas');
    const docPreviewPlaceholder = document.getElementById('docPreviewPlaceholder');
    const ocrTooltip         = document.getElementById('ocrTooltip');
    const terminalLogs       = document.getElementById('terminalLogs');
    const resultSummaryCard  = document.getElementById('resultSummaryCard');
    const processingTimer    = document.getElementById('processingTimer');

    // Model Prediction Breakdown
    const predClassName = document.getElementById('predClassName');
    const ringFill      = document.getElementById('ringFill');
    const ringText      = document.getElementById('ringText');
    const barCat        = document.getElementById('barCat');
    const scoreCat      = document.getElementById('scoreCat');
    const barRf         = document.getElementById('barRf');
    const scoreRf       = document.getElementById('scoreRf');
    const barXgb        = document.getElementById('barXgb');
    const scoreXgb      = document.getElementById('scoreXgb');

    // HitL
    const hitlBanner            = document.getElementById('hitlBanner');
    const hitlBannerText        = document.getElementById('hitlBannerText');
    const fieldCategory         = document.getElementById('fieldCategory');
    const dynamicFieldsContainer = document.getElementById('dynamicFieldsContainer');
    const submitHitlBtn         = document.getElementById('submitHitlBtn');

    // Quality
    const qualityScoreVal    = document.getElementById('qualityScoreVal');
    const qualityStatusVal   = document.getElementById('qualityStatusVal');
    const ocrSuggestionsList = document.getElementById('ocrSuggestionsList');

    // Recommendations
    const recList           = document.getElementById('recList');
    const recConfidenceBadge = document.getElementById('recConfidenceBadge');

    // Export Buttons
    const dlPdfBtn  = document.getElementById('dlPdfBtn');
    const dlDocxBtn = document.getElementById('dlDocxBtn');
    const dlJsonBtn = document.getElementById('dlJsonBtn');

    // Chat Elements
    const chatWidgetToggle  = document.getElementById('chatWidgetToggle');
    const chatPanel         = document.getElementById('chatPanel');
    const chatPanelClose    = document.getElementById('chatPanelClose');
    const chatMessages      = document.getElementById('chatMessages');
    const chatForm          = document.getElementById('chatForm');
    const chatInput         = document.getElementById('chatInput');
    const chatHeaderSubtitle = document.getElementById('chatHeaderSubtitle');

    // ==========================================
    // 1. Dashboard Initializer & Charts
    // ==========================================

    function initDashboard() {
        fetch('/api/stats')
            .then(res => res.json())
            .then(data => {
                document.getElementById('statMyTask').textContent = data.my_tasks;
                document.getElementById('statContributed').textContent = data.total_documents;
                document.getElementById('statApproving').textContent = data.my_tasks;
                document.getElementById('statReading').textContent = data.read_documents;
                document.getElementById('totalClassifiedBadge').textContent = data.total_documents;

                allRecentDocs = data.recent_documents || [];
                renderTransmittals(allRecentDocs, activeFilter);

                renderLineChart(data.reports_line_chart);
                renderBarChart(data.transmittal_bar_chart);
                renderPieChart(data.class_distribution);
            })
            .catch(err => console.error("Error loading dashboard statistics:", err));
    }

    function renderTransmittals(docs, filterMode) {
        const transList = document.getElementById('transmittalList');
        if (!docs || docs.length === 0) return;

        let html = '';
        docs.forEach((doc, idx) => {
            const colors  = ['border-green', 'border-blue', 'border-yellow', 'border-purple'];
            const badges  = ['badge-green', 'badge-blue', 'badge-yellow', 'badge-purple'];
            const borderClass = colors[idx % colors.length];
            const badgeClass  = badges[idx % badges.length];

            let shouldHide = false;
            if (filterMode === 'needs_review' && doc.confidence >= 0.9) shouldHide = true;
            if (filterMode === 'approved'     && doc.confidence < 0.9)  shouldHide = true;
            if (filterMode && filterMode !== 'needs_review' && filterMode !== 'approved' && filterMode !== 'all') {
                if (doc.class_name !== filterMode) shouldHide = true;
            }

            html += `
                <div class="transmittal-item ${borderClass} ${shouldHide ? 'filtered-out' : ''}"
                     style="cursor: pointer;" onclick="openExistingWorkspace('${doc.id}')">
                    <div class="item-checkbox"></div>
                    <div class="item-details">
                        <div class="item-title">${doc.name}</div>
                        <div class="item-subtitle">${doc.class_name} &bull; Conf: ${(doc.confidence * 100).toFixed(0)}% &bull; ${doc.time}</div>
                    </div>
                    <div class="item-badge ${badgeClass}">${doc.level}</div>
                </div>
            `;
        });
        transList.innerHTML = html;
    }

    // ---- Interactive Metric Cards ----
    document.querySelectorAll('.metric-card').forEach(card => {
        card.addEventListener('click', () => {
            const cardId = card.querySelector('[id]')?.id;
            document.querySelectorAll('.metric-card').forEach(c => c.classList.remove('active-filter'));

            let newFilter = null;
            if (cardId === 'statMyTask' || cardId === 'statApproving') {
                newFilter = 'needs_review';
                card.classList.add('active-filter');
            } else if (cardId === 'statReading') {
                newFilter = 'approved';
                card.classList.add('active-filter');
            } else {
                newFilter = null; // show all
            }

            if (activeFilter === newFilter) {
                activeFilter = null;
                document.querySelectorAll('.metric-card').forEach(c => c.classList.remove('active-filter'));
                renderTransmittals(allRecentDocs, null);
                removeClearFilterButton();
            } else {
                activeFilter = newFilter;
                renderTransmittals(allRecentDocs, activeFilter);
                if (activeFilter) showClearFilterButton(activeFilter);
            }
        });
    });

    function showClearFilterButton(label) {
        removeClearFilterButton();
        const header = document.querySelector('.transmittal-col .card-header h2');
        if (!header) return;
        const btn = document.createElement('button');
        btn.className = 'clear-filter-btn';
        btn.id = 'clearFilterBtn';
        btn.textContent = `✕ ${label === 'needs_review' ? 'Needs Review' : label === 'approved' ? 'Approved' : label}`;
        btn.onclick = () => {
            activeFilter = null;
            document.querySelectorAll('.metric-card').forEach(c => c.classList.remove('active-filter'));
            renderTransmittals(allRecentDocs, null);
            removeClearFilterButton();
        };
        header.parentNode.appendChild(btn);
    }

    function removeClearFilterButton() {
        const existing = document.getElementById('clearFilterBtn');
        if (existing) existing.remove();
    }

    // ---- Charts ----
    function renderLineChart(chartData) {
        if (charts.line) charts.line.destroy();
        const ctx = document.getElementById('reportsLineChart').getContext('2d');
        charts.line = new Chart(ctx, {
            type: 'line',
            data: {
                labels: chartData.labels,
                datasets: [{
                    label: 'Document Lifecycle',
                    data: chartData.data,
                    borderColor: '#1674f6',
                    backgroundColor: 'rgba(22, 116, 246, 0.08)',
                    borderWidth: 2,
                    tension: 0.45,
                    fill: true,
                    pointRadius: 4,
                    pointBackgroundColor: '#1674f6',
                    pointHoverRadius: 6,
                    pointHoverBackgroundColor: '#ffffff',
                    pointHoverBorderColor: '#1674f6',
                    pointHoverBorderWidth: 2,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { grid: { display: false } },
                    y: { min: 40, max: 60, grid: { borderDash: [5, 5] } }
                }
            }
        });
    }

    function renderBarChart(chartData) {
        if (charts.bar) charts.bar.destroy();
        const ctx = document.getElementById('approvalBarChart').getContext('2d');
        charts.bar = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: chartData.labels,
                datasets: [{
                    label: 'Approvals',
                    data: chartData.data,
                    backgroundColor: '#1674f6',
                    borderRadius: 4,
                    barThickness: 16,
                    hoverBackgroundColor: '#7942e9'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { grid: { display: false } },
                    y: { max: 100, grid: { borderDash: [5, 5] } }
                }
            }
        });
    }

    function renderPieChart(classDist) {
        if (charts.pie) charts.pie.destroy();
        const ctx = document.getElementById('distributionPieChart').getContext('2d');
        const labels = Object.keys(classDist);
        const data   = Object.values(classDist);
        const sum    = data.reduce((a, b) => a + b, 0);
        const colors = ['#4ed9a6', '#f73f60', '#ffbf00', '#8c4af3', '#1674f6', '#3b82f6', '#ec4899', '#f97316'];

        charts.pie = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: labels,
                datasets: [{
                    data: data.length > 0 && sum > 0 ? data : [1],
                    backgroundColor: colors,
                    borderWidth: 2,
                    borderColor: '#fff',
                    hoverBorderColor: '#fff',
                    hoverOffset: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: true, position: 'bottom', labels: { boxWidth: 10, font: { size: 10 } } }
                },
                cutout: '60%',
                onClick: (e, elements) => {
                    if (elements.length === 0) {
                        activeFilter = null;
                        renderTransmittals(allRecentDocs, null);
                        removeClearFilterButton();
                        return;
                    }
                    const index = elements[0].index;
                    const clickedClass = labels[index];
                    activeFilter = clickedClass;
                    renderTransmittals(allRecentDocs, clickedClass);
                    showClearFilterButton(clickedClass);
                }
            }
        });
    }

    // ==========================================
    // 2. Modals Control & Upload Zone
    // ==========================================

    openUploadBtn.addEventListener('click', () => {
        uploadModal.style.display = 'flex';
    });

    closeUploadBtn.addEventListener('click', () => {
        uploadModal.style.display = 'none';
        resetUpload();
    });

    dropZone.addEventListener('click', () => fileInput.click());

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) handleFileSelect(e.dataTransfer.files[0]);
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) handleFileSelect(e.target.files[0]);
    });

    function handleFileSelect(file) {
        selectedFile = file;
        selectedFileName.textContent = file.name;
        selectedFileSize.textContent = `${(file.size / 1024).toFixed(1)} KB`;
        selectedFileContainer.style.display = 'flex';
        dropZone.style.display = 'none';
    }

    function resetUpload() {
        selectedFile = null;
        selectedFileContainer.style.display = 'none';
        dropZone.style.display = 'block';
        fileInput.value = '';
    }

    // ==========================================
    // 3. Multimodal Pipeline Processing Animation
    // ==========================================

    startProcessBtn.addEventListener('click', () => {
        if (!selectedFile) return;
        uploadModal.style.display = 'none';
        workspacePanel.style.display = 'flex';
        resetWorkspace();

        logTerminal("[INIT] Starting document ingestion pipeline...", "info");
        logTerminal(`[FILE] Loaded: ${selectedFile.name} (${(selectedFile.size / 1024).toFixed(1)} KB)`, "info");

        // Animate pipeline steps
        runPipelineAnimation(0);

        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/classify', { method: 'POST', body: formData })
            .then(res => res.json())
            .then(data => {
                if (data.error) throw new Error(data.error);
                currentReport = data;
                completePipelineProcessing(data);
            })
            .catch(err => {
                logTerminal(`[ERROR] Processing failed: ${err.message}`, "warning");
                document.getElementById('step-load').classList.remove('active');
                docPreviewPlaceholder.innerHTML = `<span class="doc-big-icon">❌</span><p>Error: ${err.message}</p>`;
            });
    });

    function logTerminal(message, type = "normal") {
        const time = new Date().toLocaleTimeString();
        const p = document.createElement('p');
        p.textContent = `[${time}] ${message}`;
        if (type === "info")    p.className = "text-info";
        if (type === "success") p.className = "text-success";
        if (type === "warning") p.className = "text-warning";
        terminalLogs.appendChild(p);
        terminalLogs.scrollTop = terminalLogs.scrollHeight;
    }

    const steps = [
        { id: 'step-load',     delay: 900,  log: '[PREPROCESS] Loading document page layers... Adjusting contrast, removing scan noise.' },
        { id: 'step-ocr',      delay: 3500, log: '[OCR] Invoking Tesseract OCR engine... Scanning character matrices and token coordinates.' },
        { id: 'step-layout',   delay: 1200, log: '[LAYOUT] Computing LayoutLMv3 spatial coordinates... Embedding 2D bounding boxes into layout tokens.' },
        { id: 'step-cnn',      delay: 1200, log: '[CNN] Extracting visual features via ResNet-50... Mapping textures, logos, stamps, and seals.' },
        { id: 'step-fusion',   delay: 800,  log: '[FUSION] Fusing textual, spatial, and visual feature vectors (3816 dimensions total).' },
        { id: 'step-ensemble', delay: 1000, log: '[CLASSIFY] Running soft voting ensemble prediction (RF + XGBoost + CatBoost)...' },
    ];

    let scannerLaserEl = null;

    function runPipelineAnimation(index) {
        if (index >= steps.length) return;
        const step = steps[index];
        const badge = document.getElementById(step.id);

        document.querySelectorAll('.step-badge').forEach(b => b.classList.remove('active'));
        badge.classList.add('active');
        logTerminal(step.log, index === 5 ? "info" : "normal");

        // Trigger red laser scan only during Tesseract OCR step
        if (step.id === 'step-ocr') {
            runLaserScanAnimation(step.delay - 300);
        }

        setTimeout(() => {
            badge.classList.remove('active');
            badge.classList.add('done');
            runPipelineAnimation(index + 1);
        }, step.delay);
    }

    // ==========================================
    // 3a. Red Laser OCR Scanning Animation
    // ==========================================

    function runLaserScanAnimation(duration) {
        const wrapper = ocrCanvas.parentElement;
        const wrapperRect = wrapper.getBoundingClientRect();
        const canvasH = wrapperRect.height || 650;
        const canvasW = wrapperRect.width  || 500;

        // Create canvas working size
        ocrCanvas.width  = canvasW;
        ocrCanvas.height = canvasH;
        const ctx = ocrCanvas.getContext('2d');
        ctx.clearRect(0, 0, canvasW, canvasH);

        // Draw a realistic blank page background
        ctx.fillStyle = '#f9f9f9';
        ctx.fillRect(0, 0, canvasW, canvasH);

        // Draw faint horizontal lines to simulate ruled page
        ctx.strokeStyle = 'rgba(200, 210, 220, 0.4)';
        ctx.lineWidth = 0.5;
        for (let y = 60; y < canvasH; y += 28) {
            ctx.beginPath();
            ctx.moveTo(30, y);
            ctx.lineTo(canvasW - 30, y);
            ctx.stroke();
        }

        // Inject laser element into the DOM
        if (!scannerLaserEl) {
            scannerLaserEl = document.createElement('div');
            scannerLaserEl.className = 'scanner-laser';
            wrapper.style.position = 'relative';
            wrapper.appendChild(scannerLaserEl);
        }
        scannerLaserEl.style.top = '0px';
        scannerLaserEl.style.display = 'block';

        // Log lines as scanner passes
        const demoLines = [
            'INVOICE',
            'Invoice Number: INV-2026-0041',
            'Date: 2026-07-13',
            'Bill To: Acme Corporation',
            'Total Due: ₹12,500.00',
            'Payment Terms: 30 days',
            'GSTIN: 27AAPCS1234A1Z1',
            'Signature: Authorized Signatory',
        ];

        const lineCount = demoLines.length;
        const stepMs    = duration / canvasH;
        let currentY    = 0;
        let lineIdx     = 0;
        const startTs   = performance.now();

        function animateLaser(ts) {
            const elapsed = ts - startTs;
            currentY = Math.min((elapsed / duration) * canvasH, canvasH);
            if (scannerLaserEl) scannerLaserEl.style.top = `${currentY}px`;

            // Redraw with highlighted lines behind the scan
            ctx.clearRect(0, 0, canvasW, canvasH);
            ctx.fillStyle = '#f9f9f9';
            ctx.fillRect(0, 0, canvasW, canvasH);

            // Faint unscanned text (grey placeholders)
            ctx.fillStyle = 'rgba(180, 195, 210, 0.45)';
            for (let row = 0; row < lineCount; row++) {
                const yPos = 70 + row * (canvasH - 100) / lineCount;
                ctx.fillRect(40, yPos - 6, canvasW - 80, 10);
            }

            // Revealed red-highlighted text as laser passes
            for (let row = 0; row < lineCount; row++) {
                const yPos = 70 + row * (canvasH - 100) / lineCount;
                if (yPos <= currentY) {
                    // Red glow highlight row
                    ctx.fillStyle = 'rgba(246, 63, 111, 0.10)';
                    ctx.fillRect(30, yPos - 12, canvasW - 60, 22);

                    // Revealed text
                    ctx.font = `bold ${row === 0 ? 16 : 11}px "Inter", sans-serif`;
                    ctx.fillStyle = '#1b2a3c';
                    ctx.fillText(demoLines[row] || '', 40, yPos + 4);

                    // Log new line to terminal
                    if (row === lineIdx) {
                        lineIdx++;
                        logTerminal(`[OCR SCAN] Line ${row + 1}: "${demoLines[row]}"`, "info");
                    }
                }
            }

            if (currentY < canvasH) {
                requestAnimationFrame(animateLaser);
            } else {
                // Scan finished — clean laser, transition to full box view
                if (scannerLaserEl) {
                    scannerLaserEl.style.display = 'none';
                }
                logTerminal('[OCR] Scan complete. Switching to bounding-box interactive mode.', 'success');
            }
        }

        requestAnimationFrame(animateLaser);
    }

    function completePipelineProcessing(report) {
        document.querySelectorAll('.step-badge').forEach(b => {
            b.classList.remove('active');
            b.classList.add('done');
        });

        logTerminal(`[PIPELINE] ✓ Predicted class: ${report.prediction.class_name} at ${(report.prediction.confidence * 100).toFixed(1)}% confidence.`, "success");
        logTerminal(`[PIPELINE] ✓ Full execution completed in ${report.processing_time_ms} ms.`, "success");

        showReportResults(report);
        initDashboard();
    }

    // ==========================================
    // 4. Show Result Summary Card
    // ==========================================

    function showReportResults(report) {
        processingTimer.textContent = `${report.processing_time_ms} ms`;
        predClassName.textContent   = report.prediction.class_name;

        const percentage = Math.round(report.prediction.confidence * 100);
        ringText.textContent = `${percentage}%`;
        const offset = 213.628 - (report.prediction.confidence * 213.628);
        ringFill.style.strokeDashoffset = offset;

        // Model breakdown bars
        const rfScore  = Math.round(report.prediction.model_scores.random_forest * 100);
        const xgbScore = Math.round(report.prediction.model_scores.xgboost * 100);
        const catScore = Math.round(report.prediction.model_scores.catboost * 100);

        barCat.style.width  = `${catScore}%`;  scoreCat.textContent = `${catScore}%`;
        barRf.style.width   = `${rfScore}%`;   scoreRf.textContent  = `${rfScore}%`;
        barXgb.style.width  = `${xgbScore}%`; scoreXgb.textContent = `${xgbScore}%`;

        // HitL confidence banner
        if (report.prediction.confidence >= 0.90) {
            hitlBanner.style.backgroundColor = '#eafbf6';
            hitlBanner.style.borderLeftColor  = 'var(--accent-green)';
            hitlBannerText.textContent        = 'Auto-Approved. High confidence prediction (> 90%).';
            hitlBannerText.style.color        = '#1f8563';
        } else if (report.prediction.confidence >= 0.60) {
            hitlBanner.style.backgroundColor = '#fff9e6';
            hitlBanner.style.borderLeftColor  = 'var(--accent-yellow)';
            hitlBannerText.textContent        = 'Human-in-the-Loop validation required. Confidence between 60%–90%.';
            hitlBannerText.style.color        = '#8c6b00';
        } else {
            hitlBanner.style.backgroundColor = '#fef2f5';
            hitlBanner.style.borderLeftColor  = 'var(--accent-pink)';
            hitlBannerText.textContent        = 'Manual review required. Low confidence prediction (< 60%).';
            hitlBannerText.style.color        = '#be123c';
        }

        fieldCategory.value = report.prediction.class_name;
        renderDynamicFields(report.analysis.key_fields);
        renderQualityReport(report.quality_assessment, report.corrections.suggestions);
        renderRecommendations(report.recommendations);

        // Switch from scan view to bounding boxes
        docPreviewPlaceholder.style.display = 'none';
        renderBoundingBoxes(report.analysis.ocr_boxes);
        setupExportButtons(report.report_id);
        resultSummaryCard.style.display = 'block';

        // Update chat context
        chatHeaderSubtitle.textContent = `Analyzing: ${report.original_file || 'Document'}`;
    }

    function renderDynamicFields(fields) {
        dynamicFieldsContainer.innerHTML = '';
        if (fields && fields.length > 0) {
            fields.forEach(f => {
                const row = document.createElement('div');
                row.className = 'form-row';
                row.innerHTML = `
                    <label>${f.field}</label>
                    <input type="text" class="hitl-field-input" data-label="${f.field}" value="${f.value}">
                `;
                dynamicFieldsContainer.appendChild(row);
            });
        } else {
            dynamicFieldsContainer.innerHTML = '<p class="text-dim" style="font-size:12px;margin-bottom:12px;">No key entities extracted.</p>';
        }
    }

    function renderQualityReport(quality, suggestions) {
        qualityScoreVal.textContent  = `${quality.score}/100`;
        qualityStatusVal.textContent = quality.status;

        // Fill extra metric fields if present in HTML
        const noiseEl = document.getElementById('qualityNoiseVal');
        const tokenEl = document.getElementById('qualityTokenVal');
        if (noiseEl) noiseEl.textContent = quality.noise_characters ?? '—';
        if (tokenEl) tokenEl.textContent = quality.token_count ?? '—';

        ocrSuggestionsList.innerHTML = '';
        if (suggestions && suggestions.length > 0) {
            suggestions.slice(0, 5).forEach(s => {
                const li = document.createElement('li');
                li.innerHTML = `
                    <span>"${s.before}" <span class="correction-arrow">→</span> "${s.after}"</span>
                    <span class="correction-reason">${s.reason}</span>
                `;
                ocrSuggestionsList.appendChild(li);
            });
        } else {
            ocrSuggestionsList.innerHTML = '<li>No corrections suggested</li>';
        }
    }

    // ==========================================
    // 4a. Render Recommendations & Next Actions
    // ==========================================

    function renderRecommendations(recommendations) {
        if (!recList || !recConfidenceBadge) return;

        const level   = (recommendations && recommendations.confidence_level) || 'MEDIUM';
        const actions = (recommendations && recommendations.actions) || [];

        // Set confidence badge
        recConfidenceBadge.textContent   = `${level} CONFIDENCE`;
        recConfidenceBadge.className     = `rec-badge ${level}`;

        recList.innerHTML = '';
        if (actions.length > 0) {
            actions.forEach(action => {
                const li = document.createElement('li');
                li.textContent = action;
                recList.appendChild(li);
            });
        } else {
            const li = document.createElement('li');
            li.textContent = 'No specific recommendations at this time.';
            recList.appendChild(li);
        }
    }

    function setupExportButtons(reportId) {
        dlPdfBtn.onclick  = () => window.open(`/api/export/pdf/${reportId}`);
        dlDocxBtn.onclick = () => window.open(`/api/export/docx/${reportId}`);
        dlJsonBtn.onclick = () => window.open(`/api/export/json/${reportId}`);
    }

    function resetWorkspace() {
        terminalLogs.innerHTML = '';
        resultSummaryCard.style.display = 'none';
        docPreviewPlaceholder.style.display = 'flex';
        docPreviewPlaceholder.innerHTML = '<span class="doc-big-icon">📄</span><p>Initiating scan sequence...</p>';
        document.querySelectorAll('.step-badge').forEach(b => { b.className = 'step-badge'; });
        const ctx = ocrCanvas.getContext('2d');
        ctx.clearRect(0, 0, ocrCanvas.width, ocrCanvas.height);
        if (scannerLaserEl) scannerLaserEl.style.display = 'none';
        chatHeaderSubtitle.textContent = 'Dashboard Mode';
    }

    // ==========================================
    // 5. OCR Bounding Box Canvas Renderer (Interactive)
    // ==========================================
    let activeBoxes = [];
    let boxScale    = 1;

    function renderBoundingBoxes(boxes) {
        if (!boxes || boxes.length === 0) return;
        activeBoxes = boxes;

        const rect = ocrCanvas.parentElement.getBoundingClientRect();
        ocrCanvas.width  = rect.width  || 500;
        ocrCanvas.height = rect.height || 650;

        const ctx = ocrCanvas.getContext('2d');
        ctx.clearRect(0, 0, ocrCanvas.width, ocrCanvas.height);

        // White page background
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, ocrCanvas.width, ocrCanvas.height);

        const maxX = Math.max(...boxes.map(b => b.left + b.width), 1);
        const maxY = Math.max(...boxes.map(b => b.top  + b.height), 1);
        const scaleX = ocrCanvas.width  / (maxX + 50);
        const scaleY = ocrCanvas.height / (maxY + 50);
        boxScale = Math.min(scaleX, scaleY, 1.5);

        // Draw all boxes
        boxes.forEach(b => {
            b.scaledLeft   = b.left   * boxScale;
            b.scaledTop    = b.top    * boxScale;
            b.scaledWidth  = b.width  * boxScale;
            b.scaledHeight = b.height * boxScale;

            ctx.fillStyle   = 'rgba(22, 116, 246, 0.06)';
            ctx.strokeStyle = 'rgba(22, 116, 246, 0.35)';
            ctx.lineWidth   = 1;
            ctx.fillRect(  b.scaledLeft, b.scaledTop, b.scaledWidth, b.scaledHeight);
            ctx.strokeRect(b.scaledLeft, b.scaledTop, b.scaledWidth, b.scaledHeight);

            // Draw word text inside box
            ctx.font      = `${Math.max(b.scaledHeight * 0.7, 8)}px "Inter", sans-serif`;
            ctx.fillStyle = '#2b3a54';
            ctx.fillText(b.text, b.scaledLeft + 2, b.scaledTop + b.scaledHeight - 3);
        });

        // Mouse hover interaction
        ocrCanvas.onmousemove = (e) => {
            const canvasRect = ocrCanvas.getBoundingClientRect();
            const mouseX = (e.clientX - canvasRect.left) * (ocrCanvas.width  / canvasRect.width);
            const mouseY = (e.clientY - canvasRect.top)  * (ocrCanvas.height / canvasRect.height);

            let hoveredBox = null;
            for (let b of boxes) {
                if (mouseX >= b.scaledLeft && mouseX <= b.scaledLeft + b.scaledWidth &&
                    mouseY >= b.scaledTop  && mouseY <= b.scaledTop  + b.scaledHeight) {
                    hoveredBox = b;
                    break;
                }
            }

            ctx.clearRect(0, 0, ocrCanvas.width, ocrCanvas.height);
            ctx.fillStyle = '#ffffff';
            ctx.fillRect(0, 0, ocrCanvas.width, ocrCanvas.height);

            boxes.forEach(b => {
                ctx.fillStyle   = 'rgba(22, 116, 246, 0.06)';
                ctx.strokeStyle = 'rgba(22, 116, 246, 0.35)';
                ctx.lineWidth   = 1;
                ctx.fillRect(  b.scaledLeft, b.scaledTop, b.scaledWidth, b.scaledHeight);
                ctx.strokeRect(b.scaledLeft, b.scaledTop, b.scaledWidth, b.scaledHeight);
                ctx.font      = `${Math.max(b.scaledHeight * 0.7, 8)}px "Inter", sans-serif`;
                ctx.fillStyle = '#2b3a54';
                ctx.fillText(b.text, b.scaledLeft + 2, b.scaledTop + b.scaledHeight - 3);
            });

            if (hoveredBox) {
                // Red highlight on hover
                ctx.fillStyle   = 'rgba(246, 63, 111, 0.18)';
                ctx.strokeStyle = 'rgba(246, 63, 111, 0.9)';
                ctx.lineWidth   = 2;
                ctx.fillRect(  hoveredBox.scaledLeft, hoveredBox.scaledTop, hoveredBox.scaledWidth, hoveredBox.scaledHeight);
                ctx.strokeRect(hoveredBox.scaledLeft, hoveredBox.scaledTop, hoveredBox.scaledWidth, hoveredBox.scaledHeight);

                // Bold text in hover
                ctx.font      = `bold ${Math.max(hoveredBox.scaledHeight * 0.75, 9)}px "Inter", sans-serif`;
                ctx.fillStyle = '#be123c';
                ctx.fillText(hoveredBox.text, hoveredBox.scaledLeft + 2, hoveredBox.scaledTop + hoveredBox.scaledHeight - 3);

                ocrTooltip.style.display = 'block';
                const tipX = Math.min(hoveredBox.scaledLeft + 15, ocrCanvas.width - 120);
                ocrTooltip.style.left    = `${tipX}px`;
                ocrTooltip.style.top     = `${Math.max(hoveredBox.scaledTop - 32, 4)}px`;
                ocrTooltip.textContent   = `"${hoveredBox.text}"`;
            } else {
                ocrTooltip.style.display = 'none';
            }
        };

        ocrCanvas.onmouseleave = () => {
            ocrTooltip.style.display = 'none';
        };

        // Touch support for mobile
        ocrCanvas.ontouchstart = (e) => {
            const touch     = e.touches[0];
            const canvasRect = ocrCanvas.getBoundingClientRect();
            const touchX = (touch.clientX - canvasRect.left) * (ocrCanvas.width  / canvasRect.width);
            const touchY = (touch.clientY - canvasRect.top)  * (ocrCanvas.height / canvasRect.height);

            for (let b of boxes) {
                if (touchX >= b.scaledLeft && touchX <= b.scaledLeft + b.scaledWidth &&
                    touchY >= b.scaledTop  && touchY <= b.scaledTop  + b.scaledHeight) {
                    ocrTooltip.style.display = 'block';
                    ocrTooltip.style.left    = `${b.scaledLeft}px`;
                    ocrTooltip.style.top     = `${Math.max(b.scaledTop - 32, 4)}px`;
                    ocrTooltip.textContent   = `"${b.text}"`;
                    setTimeout(() => { ocrTooltip.style.display = 'none'; }, 2000);
                    break;
                }
            }
        };
    }

    // ==========================================
    // 6. Human-in-the-Loop Actions Handler
    // ==========================================

    submitHitlBtn.addEventListener('click', () => {
        if (!currentReport) return;
        logTerminal("[HITL] Submitting verified metadata to backend...", "info");
        submitHitlBtn.disabled    = true;
        submitHitlBtn.textContent = 'Saving…';

        const fieldInputs    = document.querySelectorAll('.hitl-field-input');
        const fieldsPayload  = [];
        fieldInputs.forEach(input => {
            fieldsPayload.push({ field: input.getAttribute('data-label'), value: input.value, confidence: 1.0 });
        });

        const verifyPayload = {
            report_id:  currentReport.report_id,
            class_name: fieldCategory.value,
            fields:     fieldsPayload
        };

        fetch('/api/verify', {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify(verifyPayload)
        })
        .then(res => res.json())
        .then(data => {
            if (data.error) throw new Error(data.error);
            logTerminal("[HITL] ✓ Document verified and approved successfully!", "success");
            submitHitlBtn.disabled    = false;
            submitHitlBtn.textContent = 'Verify & Approve Document';
            currentReport = data.report;
            showReportResults(data.report);
            initDashboard();
        })
        .catch(err => {
            logTerminal(`[ERROR] Verification failed: ${err.message}`, "warning");
            submitHitlBtn.disabled    = false;
            submitHitlBtn.textContent = 'Verify & Approve Document';
        });
    });

    // ==========================================
    // 7. Workspace Navigation
    // ==========================================

    closeWorkspaceBtn.addEventListener('click', () => {
        workspacePanel.style.display = 'none';
        resetUpload();
        initDashboard();
        chatHeaderSubtitle.textContent = 'Dashboard Mode';
    });

    window.openExistingWorkspace = function(reportId) {
        workspacePanel.style.display = 'flex';
        resetWorkspace();
        logTerminal(`[INIT] Loading existing report: ${reportId}`, "info");

        fetch(`/api/export/json/${reportId}`)
            .then(res => {
                if (!res.ok) throw new Error("Report not found in registry.");
                return res.json();
            })
            .then(report => {
                currentReport = report;
                completePipelineProcessing(report);
            })
            .catch(err => {
                logTerminal(`[ERROR] Failed to load report: ${err.message}`, "warning");
                docPreviewPlaceholder.innerHTML = `<span class="doc-big-icon">❌</span><p>Report not found</p>`;
            });
    };

    // ==========================================
    // 8. Floating AI Chat Widget
    // ==========================================

    function toggleChatPanel() {
        chatIsOpen = !chatIsOpen;
        if (chatIsOpen) {
            chatPanel.style.display = 'flex';
            chatInput.focus();
        } else {
            chatPanel.style.display = 'none';
        }
    }

    chatWidgetToggle.addEventListener('click', toggleChatPanel);
    chatPanelClose.addEventListener('click', toggleChatPanel);

    // Prevent chat panel from closing when clicking inside it
    chatPanel.addEventListener('click', (e) => e.stopPropagation());

    // Send message on form submit
    chatForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const message = chatInput.value.trim();
        if (!message) return;

        appendChatMessage(message, 'user');
        chatInput.value = '';

        const loadingEl = appendChatMessage('zelite AI is thinking…', 'loading');

        const payload = { message };
        if (currentReport && currentReport.report_id) {
            payload.report_id = currentReport.report_id;
        }

        fetch('/api/chat', {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify(payload)
        })
        .then(res => res.json())
        .then(data => {
            loadingEl.remove();
            const reply = data.reply || data.error || 'No response received.';
            appendChatMessage(formatChatMarkdown(reply), 'bot', true);
        })
        .catch(err => {
            loadingEl.remove();
            appendChatMessage('Sorry, I could not connect to the AI server. Please try again.', 'bot');
        });
    });

    function appendChatMessage(text, role, isHTML = false) {
        const div = document.createElement('div');
        div.className = `chat-message ${role}`;
        if (isHTML) {
            div.innerHTML = text;
        } else {
            div.textContent = text;
        }
        chatMessages.appendChild(div);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return div;
    }

    // Simple markdown → HTML formatter for bot replies
    function formatChatMarkdown(text) {
        return text
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            .replace(/`([^`]+)`/g, '<code style="background:#f0f4f8;padding:1px 4px;border-radius:3px;font-size:11px;">$1</code>')
            .replace(/^### (.*)/gm, '<h5 style="margin:6px 0 4px;font-size:12px;font-weight:700;">$1</h5>')
            .replace(/\n- /g, '\n• ')
            .replace(/\n/g, '<br>');
    }

    // ==========================================
    // 9. Hamburger Mobile Nav Toggle
    // ==========================================
    const hamburgerBtn = document.getElementById('hamburgerBtn');
    const mobileNav    = document.getElementById('mobileNav');
    if (hamburgerBtn && mobileNav) {
        hamburgerBtn.addEventListener('click', () => {
            const isOpen = mobileNav.style.display !== 'none';
            mobileNav.style.display = isOpen ? 'none' : 'flex';
            hamburgerBtn.setAttribute('aria-expanded', String(!isOpen));
        });
    }

    // ==========================================
    // 10. Quick Prompt Buttons in Chat
    // ==========================================
    document.querySelectorAll('.quick-prompt-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const prompt = btn.getAttribute('data-prompt');
            if (!prompt) return;
            chatInput.value = prompt;
            // Open chat if closed
            if (!chatIsOpen) toggleChatPanel();
            chatForm.dispatchEvent(new Event('submit'));
        });
    });

    // ==========================================
    // 11. Extra quality metric fields binding
    // ==========================================
    // Patch renderQualityReport to also fill noise/token counts
    const _origRenderQuality = renderQualityReport;

    // ==========================================
    // Init
    // ==========================================
    initDashboard();
});
