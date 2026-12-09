const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const resultsSection = document.getElementById('results-section');
const previewImage = document.getElementById('preview-image');
const canvas = document.getElementById('bounding-boxes');
const ctx = canvas.getContext('2d');
const loadingSpinner = document.getElementById('loading-spinner');
const predictionsList = document.getElementById('predictions-list');

// Webcam DOM elements
const btnImageMode = document.getElementById('btn-image-mode');
const btnWebcamMode = document.getElementById('btn-webcam-mode');
const webcamSection = document.getElementById('webcam-section');
const webcamVideo = document.getElementById('webcam-video');
const webcamCanvas = document.getElementById('webcam-canvas');
const webcamCtx = webcamCanvas.getContext('2d');
const btnStartWebcam = document.getElementById('btn-start-webcam');
const btnStopWebcam = document.getElementById('btn-stop-webcam');
const webcamPredictionsList = document.getElementById('webcam-predictions-list');
const confSlider = document.getElementById('conf-slider');
const confValue = document.getElementById('conf-value');

let webcamStream = null;
let websocket = null;
let captureInterval = null;
let isProcessingFrame = false;
let webcamTracks = [];

const TRACK_HOLD_MS = 200;
const TRACK_EMA_ALPHA = 1.0; // Backend ByteTrack + EMA(0.65) already smooths coordinates

function getConfidenceThreshold() {
    return Number(confSlider.value) / 100;
}

confSlider.addEventListener('input', () => {
    confValue.textContent = `${confSlider.value}%`;
    if (websocket && websocket.readyState === WebSocket.OPEN) {
        websocket.send(JSON.stringify({ conf: getConfidenceThreshold() }));
    }
});

// Categories, colours and thresholds come from the server (classes.py via /api/config).
const UNKNOWN_COLOR = '#94a3b8';
let categoryColors = {};
let activeCategoryNames = [];

function getCategoryColor(category) {
    return categoryColors[category] || UNKNOWN_COLOR;
}

function noDetectionText() {
    if (activeCategoryNames.length === 0) return 'No objects detected at current threshold.';
    if (activeCategoryNames.length === 1) return `No ${activeCategoryNames[0]} detected at current threshold.`;
    const head = activeCategoryNames.slice(0, -1).join(', ');
    return `No ${head} or ${activeCategoryNames[activeCategoryNames.length - 1]} detected at current threshold.`;
}

async function loadConfig() {
    try {
        const response = await fetch('/api/config');
        if (!response.ok) throw new Error(`Server error: ${response.status}`);
        const cfg = await response.json();

        const legend = document.getElementById('category-legend');
        legend.innerHTML = '';
        categoryColors = {};
        activeCategoryNames = [];
        cfg.categories.forEach(cat => {
            categoryColors[cat.name] = cat.color;
            activeCategoryNames.push(cat.name);
            const item = document.createElement('span');
            item.className = 'legend-item';
            item.style.setProperty('--cat-color', cat.color);
            item.innerHTML = '<span class="legend-dot"></span>';
            item.append(cat.name);
            legend.appendChild(item);
        });

        const floors = cfg.categories
            .filter(cat => cat.min_conf !== null && cat.min_conf !== undefined)
            .map(cat => `${cat.name} min ${Math.round(cat.min_conf * 100)}%`);
        document.getElementById('conf-floors').textContent = floors.length ? ` (${floors.join(', ')})` : '';

        const pct = Math.round(cfg.default_conf * 100);
        confSlider.value = pct;
        confValue.textContent = `${pct}%`;
    } catch (error) {
        console.error('Could not load category config:', error);
    }
}

loadConfig();

// Mode toggling
btnImageMode.addEventListener('click', () => {
    btnImageMode.classList.add('active');
    btnWebcamMode.classList.remove('active');
    dropZone.classList.remove('hidden');
    webcamSection.classList.add('hidden');
    resultsSection.classList.add('hidden');
    stopWebcam();
});

btnWebcamMode.addEventListener('click', () => {
    btnWebcamMode.classList.add('active');
    btnImageMode.classList.remove('active');
    dropZone.classList.add('hidden');
    webcamSection.classList.remove('hidden');
    resultsSection.classList.add('hidden');
});

// Webcam control
btnStartWebcam.addEventListener('click', async () => {
    try {
        webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
        btnStartWebcam.classList.add('hidden');
        btnStopWebcam.classList.remove('hidden');
        webcamPredictionsList.innerHTML = '<p style="color: var(--text-muted);">Connecting to detection stream...</p>';

        const initWebcamStream = () => {
            if (webcamVideo.videoWidth === 0) return;
            webcamCanvas.width = webcamVideo.videoWidth;
            webcamCanvas.height = webcamVideo.videoHeight;
            startWebsocket();
        };

        webcamVideo.onloadedmetadata = initWebcamStream;
        webcamVideo.srcObject = webcamStream;
        if (webcamVideo.readyState >= 1) {
            initWebcamStream();
        }
    } catch (err) {
        console.error("Error accessing webcam:", err);
        alert("Could not access webcam.");
    }
});

btnStopWebcam.addEventListener('click', stopWebcam);

function stopWebcam() {
    isProcessingFrame = false;
    if (webcamStream) {
        webcamStream.getTracks().forEach(track => track.stop());
        webcamStream = null;
    }
    if (websocket) {
        websocket.close();
        websocket = null;
    }
    if (captureInterval) {
        clearInterval(captureInterval);
        captureInterval = null;
    }
    btnStartWebcam.classList.remove('hidden');
    btnStopWebcam.classList.add('hidden');
    webcamCtx.clearRect(0, 0, webcamCanvas.width, webcamCanvas.height);
    webcamPredictionsList.innerHTML = '';
    webcamTracks = [];
}

function startWebsocket() {
    if (websocket) {
        websocket.close();
        websocket = null;
    }
    if (captureInterval) {
        clearInterval(captureInterval);
        captureInterval = null;
    }

    const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${wsProtocol}//${window.location.host}/ws/predict?conf=${getConfidenceThreshold()}`;
    websocket = new WebSocket(wsUrl);
    
    websocket.onopen = () => {
        webcamPredictionsList.innerHTML = '<p style="color: var(--text-muted);">Live detection active...</p>';
        // Send frames dynamically based on backend processing speed
        captureInterval = setInterval(() => {
            if (!isProcessingFrame) {
                sendFrame();
            }
        }, 30); // Request up to ~30 FPS
    };
    
    websocket.onmessage = (event) => {
        isProcessingFrame = false;
        const data = JSON.parse(event.data);
        drawWebcamPredictions(data.predictions);
    };
    
    websocket.onerror = (error) => {
        console.error("WebSocket error:", error);
        isProcessingFrame = false;
        webcamPredictionsList.innerHTML = '<p style="color: #ef4444;">WebSocket connection error. Make sure the backend is running.</p>';
    };

    websocket.onclose = () => {
        isProcessingFrame = false;
        if (captureInterval) {
            clearInterval(captureInterval);
            captureInterval = null;
        }
    };
}

function sendFrame() {
    if (!websocket || websocket.readyState !== WebSocket.OPEN) return;
    
    // Scale down image to max 640px width. YOLOv8 processes at 640px anyway, 
    // so sending 1080p images just wastes compression/transfer/decompression time.
    const MAX_WIDTH = 640;
    let width = webcamVideo.videoWidth;
    let height = webcamVideo.videoHeight;
    
    if (width > MAX_WIDTH) {
        height = Math.round(height * (MAX_WIDTH / width));
        width = MAX_WIDTH;
    }
    
    const offscreen = document.createElement('canvas');
    offscreen.width = width;
    offscreen.height = height;
    const ctx = offscreen.getContext('2d');
    ctx.drawImage(webcamVideo, 0, 0, width, height);
    
    // Use 0.6 JPEG quality for faster processing
    offscreen.toBlob(blob => {
        if (blob) {
            isProcessingFrame = true;
            websocket.send(blob);
        }
    }, 'image/jpeg', 0.6);
}

function formatPredictionLabel(pred) {
    const conf = (pred.confidence * 100).toFixed(1);
    const category = pred.category || 'Unknown';
    const tid = (pred.track_id !== null && pred.track_id !== undefined) ? `#${pred.track_id} ` : '';
    if (pred.class && pred.class.toLowerCase() !== category.toLowerCase()) {
        return `${tid}${pred.class} (${category}) ${conf}%`;
    }
    return `${tid}${category} ${conf}%`;
}

function bboxIoU(a, b) {
    const ix1 = Math.max(a[0], b[0]);
    const iy1 = Math.max(a[1], b[1]);
    const ix2 = Math.min(a[2], b[2]);
    const iy2 = Math.min(a[3], b[3]);
    const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
    const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
    const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
    return inter / Math.max(1e-6, areaA + areaB - inter);
}

function smoothWebcamPredictions(predictions) {
    const now = performance.now();
    const matched = new Set();
    const nextTracks = [];

    (predictions || []).forEach(pred => {
        let bestIdx = -1;
        let bestIoU = 0.25;
        webcamTracks.forEach((tr, idx) => {
            if (matched.has(idx) || tr.category !== pred.category) return;
            const iou = bboxIoU(tr.bbox, pred.bbox);
            if (iou >= bestIoU) {
                bestIoU = iou;
                bestIdx = idx;
            }
        });

        if (bestIdx >= 0) {
            matched.add(bestIdx);
            const prev = webcamTracks[bestIdx];
            const smoothedBox = prev.bbox.map((v, i) =>
                TRACK_EMA_ALPHA * pred.bbox[i] + (1 - TRACK_EMA_ALPHA) * v
            );
            nextTracks.push({
                ...pred,
                bbox: smoothedBox,
                lastSeen: now,
            });
        } else {
            nextTracks.push({
                ...pred,
                lastSeen: now,
            });
        }
    });

    webcamTracks.forEach((tr, idx) => {
        if (!matched.has(idx) && now - tr.lastSeen <= TRACK_HOLD_MS) {
            nextTracks.push(tr);
        }
    });

    webcamTracks = nextTracks;
    return webcamTracks;
}

function renderPredictionBadges(container, predictions, emptyText) {
    container.innerHTML = '';
    if (!predictions || predictions.length === 0) {
        if (emptyText) {
            container.innerHTML = `<p style="color: var(--text-muted);">${emptyText}</p>`;
        }
        return;
    }

    predictions.forEach(pred => {
        const conf = (pred.confidence * 100).toFixed(1);
        const category = pred.category || 'Unknown';
        const boxColor = getCategoryColor(category);
        const title = (pred.class && pred.class.toLowerCase() !== category.toLowerCase())
            ? `${pred.class} <small>(${category})</small>`
            : `${category}`;

        const badge = document.createElement('div');
        badge.className = 'prediction-badge';
        badge.style.borderColor = boxColor;
        badge.style.color = boxColor;
        badge.style.backgroundColor = boxColor + '1A';
        badge.innerHTML = `
            <span>${title}</span>
            <span class="conf-score">${conf}%</span>
        `;
        container.appendChild(badge);
    });
}

function drawWebcamPredictions(predictions) {
    const stablePredictions = smoothWebcamPredictions(predictions);
    webcamCtx.clearRect(0, 0, webcamCanvas.width, webcamCanvas.height);
    renderPredictionBadges(webcamPredictionsList, stablePredictions, noDetectionText());

    if (!stablePredictions || stablePredictions.length === 0) return;
    
    // Calculate scaling factors because we sent a smaller image to the backend
    const MAX_WIDTH = 640;
    let sentWidth = webcamVideo.videoWidth;
    let sentHeight = webcamVideo.videoHeight;
    
    if (sentWidth > MAX_WIDTH) {
        sentHeight = Math.round(sentHeight * (MAX_WIDTH / sentWidth));
        sentWidth = MAX_WIDTH;
    }
    
    const scaleX = webcamCanvas.width / sentWidth;
    const scaleY = webcamCanvas.height / sentHeight;
    
    stablePredictions.forEach(pred => {
        // Scale bounding box back to original video dimensions and keep border inside canvas
        const lineWidth = Math.max(3, webcamCanvas.width / 250);
        const pad = lineWidth / 2;
        const x1 = Math.max(pad, pred.bbox[0] * scaleX);
        const y1 = Math.max(pad, pred.bbox[1] * scaleY);
        const x2 = Math.min(webcamCanvas.width - pad, pred.bbox[2] * scaleX);
        const y2 = Math.min(webcamCanvas.height - pad, pred.bbox[3] * scaleY);
        
        const category = pred.category || 'Unknown';
        const boxColor = getCategoryColor(category);
        
        webcamCtx.strokeStyle = boxColor;
        webcamCtx.lineWidth = lineWidth;
        webcamCtx.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));
        
        webcamCtx.fillStyle = boxColor;
        const fontSize = Math.max(14, webcamCanvas.width / 50);
        webcamCtx.font = `${fontSize}px Inter, sans-serif`;
        const label = formatPredictionLabel(pred);
        const textWidth = webcamCtx.measureText(label).width;
        const labelTop = Math.max(0, y1 - fontSize - 10);
        const textBaselineY = labelTop + fontSize + 5;
        
        webcamCtx.fillRect(x1, labelTop, textWidth + 10, fontSize + 10);
        
        // Since canvas is CSS-mirrored, we flip the context to draw text normally
        webcamCtx.save();
        webcamCtx.translate(x1 + 5, textBaselineY);
        webcamCtx.scale(-1, 1);
        webcamCtx.fillStyle = '#ffffff';
        webcamCtx.fillText(label, -textWidth, 0);
        webcamCtx.restore();
    });
}

// Handle click to upload
dropZone.addEventListener('click', () => fileInput.click());

// Handle drag and drop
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
    
    if (e.dataTransfer.files.length) {
        handleFile(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload an image file.');
        return;
    }

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        resultsSection.classList.remove('hidden');
        
        // Wait for image to load to get dimensions
        previewImage.onload = () => {
            canvas.width = previewImage.naturalWidth;
            canvas.height = previewImage.naturalHeight;
            
            // Clear previous results
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            predictionsList.innerHTML = '';
            
            // Send for prediction
            predictImage(file);
        };
    };
    reader.readAsDataURL(file);
}

async function predictImage(file) {
    loadingSpinner.classList.remove('hidden');
    predictionsList.innerHTML = '';

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch(`/predict?conf=${getConfidenceThreshold()}`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(`Server error: ${response.status}`);
        }

        const data = await response.json();
        drawPredictions(data.predictions);
    } catch (error) {
        console.error('Error during prediction:', error);
        predictionsList.innerHTML = `<p style="color: #ef4444;">Error processing image. Make sure the backend is running.</p>`;
    } finally {
        loadingSpinner.classList.add('hidden');
    }
}

function drawPredictions(predictions) {
    renderPredictionBadges(predictionsList, predictions, 'No objects detected.');
    if (!predictions || predictions.length === 0) return;

    // Draw boxes on canvas
    predictions.forEach(pred => {
        const [x1, y1, x2, y2] = pred.bbox;
        const conf = (pred.confidence * 100).toFixed(1);
        const category = pred.category || 'Unknown';
        
        // Colors
        const boxColor = getCategoryColor(category);

        // Draw bounding box
        ctx.strokeStyle = boxColor;
        ctx.lineWidth = Math.max(2, canvas.width / 300); // Scale line width based on image size
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        
        // Draw label background
        ctx.fillStyle = boxColor;
        const fontSize = Math.max(14, canvas.width / 50);
        ctx.font = `${fontSize}px Inter, sans-serif`;
        const label = formatPredictionLabel(pred);
        const textWidth = ctx.measureText(label).width;
        const labelTop = Math.max(0, y1 - fontSize - 10);
        ctx.fillRect(x1, labelTop, textWidth + 10, fontSize + 10);
        
        // Draw label text
        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, x1 + 5, labelTop + fontSize + 5);
    });
}
