// Navbar scroll effect
const navbar = document.getElementById('navbar');
window.addEventListener('scroll', () => {
    if (window.scrollY > 50) {
        navbar.classList.add('scrolled');
    } else {
        navbar.classList.remove('scrolled');
    }
});

// Mobile menu toggle
const mobileMenuBtn = document.getElementById('mobileMenuBtn');
const navMenu = document.getElementById('navMenu');

mobileMenuBtn.addEventListener('click', () => {
    navMenu.classList.toggle('active');
    mobileMenuBtn.classList.toggle('active');
});

// Close mobile menu when clicking on a link
document.querySelectorAll('.nav-link').forEach(link => {
    link.addEventListener('click', () => {
        navMenu.classList.remove('active');
        mobileMenuBtn.classList.remove('active');
    });
});

// Scroll animations
const observerOptions = {
    threshold: 0.1,
    rootMargin: '0px 0px -100px 0px'
};

const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.classList.add('visible');
        }
    });
}, observerOptions);

document.querySelectorAll('.fade-in').forEach(el => observer.observe(el));

// Drag and drop functionality
const dropZone = document.getElementById('dropZone');
const imageInput = document.getElementById('imageInput');
const fileName = document.getElementById('fileName');
const imagePreview = document.getElementById('imagePreview');
const analyzeButton = document.getElementById('analyzeButton');
const uploadForm = document.getElementById('uploadForm');
const loading = document.getElementById('loading');
const results = document.getElementById('results');
const errorMessage = document.getElementById('errorMessage');

// Prevent default drag behaviors
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, preventDefaults, false);
    document.body.addEventListener(eventName, preventDefaults, false);
});

function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
}

// Highlight drop zone when item is dragged over it
['dragenter', 'dragover'].forEach(eventName => {
    dropZone.addEventListener(eventName, () => {
        dropZone.classList.add('drag-over');
    }, false);
});

['dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, () => {
        dropZone.classList.remove('drag-over');
    }, false);
});

// Handle dropped files
dropZone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files.length > 0) {
        imageInput.files = files;
        handleFileSelect(files[0]);
    }
});

// File input change handler
imageInput.addEventListener('change', function(e) {
    const file = e.target.files[0];
    if (file) {
        handleFileSelect(file);
    }
});

function handleFileSelect(file) {
    fileName.textContent = `Selected: ${file.name}`;
    analyzeButton.disabled = false;
    
    // Show image preview
    const reader = new FileReader();
    reader.onload = function(e) {
        imagePreview.innerHTML = `<img src="${e.target.result}" alt="Preview" class="preview-img">`;
    };
    reader.readAsDataURL(file);
    
    // Hide previous results and errors
    results.style.display = 'none';
    errorMessage.style.display = 'none';
}

// Form submit handler
uploadForm.addEventListener('submit', function(e) {
    e.preventDefault();
    
    const formData = new FormData();
    const file = imageInput.files[0];
    
    if (!file) {
        showError('Please select an image file');
        return;
    }
    
    formData.append('image', file);
    
    // Show loading
    loading.style.display = 'block';
    analyzeButton.disabled = true;
    results.style.display = 'none';
    errorMessage.style.display = 'none';
    
    // Send request to Flask backend
    fetch('/predict', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        loading.style.display = 'none';
        analyzeButton.disabled = false;
        
        if (data.error) {
            showError(data.error);
        } else {
            showResults(data);
        }
    })
    .catch(error => {
        loading.style.display = 'none';
        analyzeButton.disabled = false;
        showError('Network error: ' + error.message);
    });
});

function showResults(data) {
    const predictionText = document.getElementById('predictionText');
    const confidenceText = document.getElementById('confidenceText');
    const confidenceFill = document.getElementById('confidenceFill');
    const resultHeader = document.getElementById('resultHeader');
    const asdProb = document.getElementById('asdProb');
    const tdProb = document.getElementById('tdProb');
    const interpretation = document.getElementById('interpretation');

    // Update prediction
    predictionText.textContent = data.prediction;
    predictionText.className = `prediction-text ${data.prediction.toLowerCase()}`;
    
    // Update confidence
    const confidencePercent = (data.confidence * 100).toFixed(1);
    confidenceText.textContent = `Confidence: ${confidencePercent}%`;
    confidenceFill.style.width = confidencePercent + '%';
    
    // Update header background
    resultHeader.className = `result-header ${data.prediction.toLowerCase()}`;
    
    // Update probabilities
    asdProb.textContent = (data.asd_probability * 100).toFixed(1) + '%';
    tdProb.textContent = (data.td_probability * 100).toFixed(1) + '%';
    
    // Update interpretation
    let interpretationText = '';
    if (data.prediction === 'ASD') {
        if (data.confidence >= 0.8) {
            interpretationText = '🔍 <strong>Interpretation:</strong> The AI model has detected strong indicators of ASD characteristics in the facial image with high confidence.';
        } else {
            interpretationText = '🔍 <strong>Interpretation:</strong> The AI model has detected possible ASD characteristics, but with lower confidence. Further evaluation is recommended.';
        }
    } else {
        if (data.confidence >= 0.8) {
            interpretationText = '✅ <strong>Interpretation:</strong> The AI model indicates typical development (TD) characteristics in the facial image with high confidence.';
        } else {
            interpretationText = '✅ <strong>Interpretation:</strong> The AI model suggests typical development characteristics, but with lower confidence. Further evaluation may be beneficial.';
        }
    }
    interpretation.innerHTML = interpretationText;
    
    // Show results with animation
    results.style.display = 'block';
}

function showError(message) {
    errorMessage.textContent = '❌ ' + message;
    errorMessage.style.display = 'block';
}
