/**
 * PneumoScan AI - Clean Single-Page Predictor Logic
 */

document.addEventListener('DOMContentLoaded', () => {
    // API Endpoints
    const API_BASE_URL = window.location.origin;
    const API_PREDICT = `${API_BASE_URL}/api/predict`;

    // DOM Elements
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const browseBtn = document.getElementById('browseBtn');
    const previewContainer = document.getElementById('previewContainer');
    const previewGrid = document.getElementById('previewGrid');
    const selectedCount = document.getElementById('selectedCount');
    const clearBtn = document.getElementById('clearBtn');
    const predictBtn = document.getElementById('predictBtn');
    const predictBtnText = document.getElementById('predictBtnText');
    const spinner = document.getElementById('spinner');
    const resultsWrapper = document.getElementById('resultsWrapper');
    const resultsGrid = document.getElementById('resultsGrid');

    let selectedFiles = [];

    // ----------------------------------------------------
    // 1. Drag & Drop / File Input Handling
    // ----------------------------------------------------
    browseBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    dropzone.addEventListener('click', () => {
        fileInput.click();
    });

    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove('dragover');
        });
    });

    dropzone.addEventListener('drop', (e) => {
        const files = Array.from(e.dataTransfer.files).filter(file => file.type.startsWith('image/'));
        if (files.length > 0) {
            handleFilesSelected(files);
        }
    });

    fileInput.addEventListener('change', (e) => {
        const files = Array.from(e.target.files);
        if (files.length > 0) {
            handleFilesSelected(files);
        }
    });

    function handleFilesSelected(files) {
        selectedFiles = [...selectedFiles, ...files];
        updatePreviewGrid();
    }

    clearBtn.addEventListener('click', () => {
        selectedFiles = [];
        fileInput.value = '';
        updatePreviewGrid();
        resultsWrapper.style.display = 'none';
        resultsGrid.innerHTML = '';
    });

    function updatePreviewGrid() {
        previewGrid.innerHTML = '';
        selectedCount.textContent = selectedFiles.length;

        if (selectedFiles.length === 0) {
            previewContainer.style.display = 'none';
            return;
        }

        previewContainer.style.display = 'block';

        selectedFiles.forEach((file, index) => {
            const card = document.createElement('div');
            card.className = 'preview-card';

            const reader = new FileReader();
            reader.onload = (e) => {
                card.innerHTML = `
                    <img src="${e.target.result}" class="preview-img" alt="${file.name}">
                    <div class="preview-info">${file.name}</div>
                    <button class="remove-btn" data-index="${index}">&times;</button>
                `;

                card.querySelector('.remove-btn').addEventListener('click', (e) => {
                    e.stopPropagation();
                    selectedFiles.splice(index, 1);
                    updatePreviewGrid();
                });
            };
            reader.readAsDataURL(file);
            previewGrid.appendChild(card);
        });
    }

    // ----------------------------------------------------
    // 2. Run Prediction Request
    // ----------------------------------------------------
    predictBtn.addEventListener('click', async () => {
        if (selectedFiles.length === 0) return;

        // UI Loading State
        predictBtn.disabled = true;
        predictBtnText.textContent = 'Predicting...';
        spinner.style.display = 'inline-block';
        resultsGrid.innerHTML = '';

        const formData = new FormData();
        selectedFiles.forEach(file => {
            formData.append('file', file);
        });

        try {
            const response = await fetch(API_PREDICT, {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (response.ok) {
                renderResults(data);
            } else {
                alert(`Prediction Failed: ${data.error || 'Server error'}`);
            }
        } catch (error) {
            console.error('Prediction Error:', error);
            alert('Failed to connect to backend server. Make sure `python app.py` is running.');
        } finally {
            predictBtn.disabled = false;
            predictBtnText.textContent = 'Predict';
            spinner.style.display = 'none';
        }
    });

    // ----------------------------------------------------
    // 3. Render Diagnostic Results
    // ----------------------------------------------------
    function renderResults(data) {
        resultsWrapper.style.display = 'block';
        resultsWrapper.scrollIntoView({ behavior: 'smooth' });

        let resultsList = [];
        if (data.predictions) {
            resultsList = data.predictions;
        } else if (data.predicted_class) {
            resultsList = [data];
        }

        resultsList.forEach((result, idx) => {
            const fileObj = selectedFiles[idx] || selectedFiles[0];
            const resultCard = document.createElement('div');
            resultCard.className = 'glass-card result-card';

            const predClass = result.predicted_class || 'Unknown';
            const confPercent = result.confidence_percentage || `${((result.confidence || 0) * 100).toFixed(2)}%`;
            const probMap = result.all_probabilities || {};

            // Risk Badge Logic
            let riskClass = 'risk-low';
            let riskLabel = 'Healthy / Normal';
            if (predClass === 'Covid-19' || predClass === 'Tuberculosis') {
                riskClass = 'risk-high';
                riskLabel = 'High Concern';
            } else if (predClass.includes('Pneumonia')) {
                riskClass = 'risk-medium';
                riskLabel = 'Moderate Concern';
            }

            // Probability bars HTML
            let probBarsHtml = '';
            for (const [clsName, probVal] of Object.entries(probMap)) {
                const pct = (probVal * 100).toFixed(1);
                probBarsHtml += `
                    <div class="prob-row">
                        <div class="prob-labels">
                            <span>${clsName}</span>
                            <span>${pct}%</span>
                        </div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width: ${pct}%;"></div>
                        </div>
                    </div>
                `;
            }

            // Read preview image source
            const reader = new FileReader();
            reader.onload = (e) => {
                resultCard.innerHTML = `
                    <div class="result-card-top">
                        <div class="result-img-box">
                            <img src="${e.target.result}" class="result-img" alt="X-Ray Scan">
                        </div>
                        <div class="result-main-info">
                            <span class="result-filename">${result.filename || fileObj.name}</span>
                            <h3 class="result-diagnosis">${predClass}</h3>
                            <span class="risk-badge ${riskClass}">${riskLabel} (${confPercent})</span>
                        </div>
                    </div>

                    <div>
                        <div class="prob-section-title">Class Probabilities</div>
                        <div class="prob-bars">${probBarsHtml}</div>
                    </div>

                    <div class="result-interpretation">
                        <strong>Clinical Assessment:</strong> ${result.interpretation || 'No detail available.'}
                    </div>
                `;
            };
            reader.readAsDataURL(fileObj);

            resultsGrid.appendChild(resultCard);
        });
    }
});
