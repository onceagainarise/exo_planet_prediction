// Global variables
let featureImportanceChart = null;
let batchResults = null;

// Example data for testing
const exampleData = {
    koi_period: 3.52474859,
    koi_impact: 0.146,
    koi_duration: 2.95750,
    koi_depth: 615.8,
    koi_prad: 2.26,
    koi_teq: 1769,
    koi_insol: 318.021,
    koi_model_snr: 35.8,
    koi_steff: 5455,
    koi_slogg: 4.467,
    koi_srad: 0.927,
    koi_kepmag: 15.347,
    koi_fpflag_nt: 0,
    koi_fpflag_ss: 0,
    koi_fpflag_co: 0,
    koi_fpflag_ec: 0
};

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    initializeEventListeners();
    loadFeatureImportance();
});

// Initialize event listeners
function initializeEventListeners() {
    // Form submission
    document.getElementById('predictionForm').addEventListener('submit', handlePrediction);
    
    // Reset button
    document.getElementById('resetBtn').addEventListener('click', resetForm);
    
    // Fill example button
    document.getElementById('fillExampleBtn').addEventListener('click', fillExampleData);
    
    // CSV upload
    document.getElementById('uploadCsvBtn').addEventListener('click', function() {
        document.getElementById('csvFileInput').click();
    });
    
    document.getElementById('csvFileInput').addEventListener('change', handleCsvUpload);
    
    // Download results button
    document.getElementById('downloadResultsBtn').addEventListener('click', downloadResults);
}

// Handle prediction form submission
async function handlePrediction(e) {
    e.preventDefault();
    
    // Show loading state
    showLoading();
    
    // Collect form data
    const formData = new FormData(e.target);
    const data = {};
    
    for (let [key, value] of formData.entries()) {
        if (value !== '') {
            data[key] = parseFloat(value);
        }
    }
    
    try {
        // Make API request
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });
        
        const result = await response.json();
        
        if (response.ok) {
            displayResult(result);
        } else {
            showError(result.error || 'An error occurred during prediction');
        }
    } catch (error) {
        showError('Network error: ' + error.message);
    }
}

// Show loading state
function showLoading() {
    const resultCard = document.getElementById('resultCard');
    const loadingSpinner = document.getElementById('loadingSpinner');
    const resultDisplay = document.getElementById('resultDisplay');
    
    resultCard.style.display = 'block';
    loadingSpinner.style.display = 'block';
    resultDisplay.style.display = 'none';
    
    // Scroll to result
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Display prediction result
function displayResult(result) {
    const loadingSpinner = document.getElementById('loadingSpinner');
    const resultDisplay = document.getElementById('resultDisplay');
    const predictionBadge = document.getElementById('predictionBadge');
    const predictionText = document.getElementById('predictionText');
    const confidenceFill = document.getElementById('confidenceFill');
    const confidenceValue = document.getElementById('confidenceValue');
    
    // Hide loading, show result
    setTimeout(() => {
        loadingSpinner.style.display = 'none';
        resultDisplay.style.display = 'block';
        
        // Update prediction text and styling
        predictionText.textContent = result.prediction;
        
        if (result.prediction === 'CANDIDATE') {
            predictionBadge.className = 'prediction-badge candidate';
            predictionBadge.innerHTML = '<i class="fas fa-check-circle"></i><span>CANDIDATE</span>';
        } else {
            predictionBadge.className = 'prediction-badge false-positive';
            predictionBadge.innerHTML = '<i class="fas fa-times-circle"></i><span>FALSE POSITIVE</span>';
        }
        
        // Update confidence meter
        const confidence = result.confidence.toFixed(2);
        confidenceFill.style.width = confidence + '%';
        confidenceValue.textContent = confidence + '%';
        
        // Add animation
        predictionBadge.style.animation = 'fadeIn 0.5s ease';
    }, 500);
}

// Show error message
function showError(message) {
    const loadingSpinner = document.getElementById('loadingSpinner');
    const resultDisplay = document.getElementById('resultDisplay');
    
    loadingSpinner.style.display = 'none';
    resultDisplay.style.display = 'block';
    resultDisplay.innerHTML = `
        <div class="prediction-badge false-positive">
            <i class="fas fa-exclamation-triangle"></i>
            <span>Error</span>
        </div>
        <p style="color: var(--danger-color); margin-top: 1rem;">${message}</p>
    `;
}

// Reset form
function resetForm() {
    document.getElementById('predictionForm').reset();
    document.getElementById('resultCard').style.display = 'none';
}

// Fill example data
function fillExampleData() {
    for (let [key, value] of Object.entries(exampleData)) {
        const input = document.getElementById(key);
        if (input) {
            input.value = value;
        }
    }
    
    // Show notification
    showNotification('Example data filled successfully!');
}

// Load and display feature importance
async function loadFeatureImportance() {
    try {
        const response = await fetch('/api/feature-importance');
        const data = await response.json();
        
        if (response.ok) {
            createFeatureImportanceChart(data.features, data.importance);
        }
    } catch (error) {
        console.error('Error loading feature importance:', error);
    }
}

// Create feature importance chart
function createFeatureImportanceChart(features, importance) {
    const ctx = document.getElementById('featureImportanceChart').getContext('2d');
    
    if (featureImportanceChart) {
        featureImportanceChart.destroy();
    }
    
    featureImportanceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: features,
            datasets: [{
                label: 'Feature Importance',
                data: importance,
                backgroundColor: 'rgba(99, 102, 241, 0.6)',
                borderColor: 'rgba(99, 102, 241, 1)',
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            indexAxis: 'y',
            plugins: {
                legend: {
                    display: false
                },
                title: {
                    display: false
                }
            },
            scales: {
                x: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(148, 163, 184, 0.1)'
                    },
                    ticks: {
                        color: '#94a3b8'
                    }
                },
                y: {
                    grid: {
                        color: 'rgba(148, 163, 184, 0.1)'
                    },
                    ticks: {
                        color: '#94a3b8',
                        font: {
                            size: 11
                        }
                    }
                }
            }
        }
    });
}

// Handle CSV file upload
async function handleCsvUpload(e) {
    const file = e.target.files[0];
    if (!file) return;
    
    try {
        const text = await file.text();
        const rows = parseCSV(text);
        
        if (rows.length === 0) {
            showNotification('No valid data found in CSV file', 'error');
            return;
        }
        
        showNotification('Processing ' + rows.length + ' rows...');
        
        // Make batch prediction request
        const response = await fetch('/api/batch-predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ rows: rows })
        });
        
        const result = await response.json();
        
        if (response.ok) {
            batchResults = result.results;
            showNotification('Batch prediction completed!');
            document.getElementById('downloadResultsBtn').style.display = 'inline-flex';
        } else {
            showNotification(result.error || 'Batch prediction failed', 'error');
        }
    } catch (error) {
        showNotification('Error processing CSV: ' + error.message, 'error');
    }
    
    // Reset file input
    e.target.value = '';
}

// Parse CSV file
function parseCSV(text) {
    const lines = text.split('\n');
    const headers = lines[0].split(',').map(h => h.trim());
    const rows = [];
    
    for (let i = 1; i < lines.length; i++) {
        if (!lines[i].trim()) continue;
        
        const values = lines[i].split(',');
        const row = {};
        
        for (let j = 0; j < headers.length; j++) {
            const value = values[j]?.trim();
            if (value !== '' && value !== undefined) {
                row[headers[j]] = parseFloat(value);
            }
        }
        
        if (Object.keys(row).length > 0) {
            rows.push(row);
        }
    }
    
    return rows;
}

// Download results as CSV
function downloadResults() {
    if (!batchResults) return;
    
    // Create CSV content
    let csv = 'Prediction,Confidence,';
    
    // Add input feature headers
    const firstResult = batchResults[0];
    if (firstResult.input) {
        csv += Object.keys(firstResult.input).join(',') + '\n';
    }
    
    // Add data rows
    for (let result of batchResults) {
        if (result.error) {
            csv += 'ERROR,' + result.error + '\n';
        } else {
            csv += result.prediction + ',' + result.confidence.toFixed(2) + ',';
            if (result.input) {
                csv += Object.values(result.input).join(',') + '\n';
            }
        }
    }
    
    // Create download link
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'exoplanet_predictions_' + Date.now() + '.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.URL.revokeObjectURL(url);
    
    showNotification('Results downloaded successfully!');
}

// Show notification
function showNotification(message, type = 'success') {
    // Create notification element
    const notification = document.createElement('div');
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 1rem 1.5rem;
        background: ${type === 'error' ? 'var(--danger-color)' : 'var(--success-color)'};
        color: white;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        z-index: 1000;
        animation: slideIn 0.3s ease;
    `;
    notification.textContent = message;
    
    document.body.appendChild(notification);
    
    // Remove after 3 seconds
    setTimeout(() => {
        notification.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => {
            document.body.removeChild(notification);
        }, 300);
    }, 3000);
}

// Add slide animations
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from {
            transform: translateX(100%);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }
    
    @keyframes slideOut {
        from {
            transform: translateX(0);
            opacity: 1;
        }
        to {
            transform: translateX(100%);
            opacity: 0;
        }
    }
`;
document.head.appendChild(style);
