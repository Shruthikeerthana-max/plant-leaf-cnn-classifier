const input = document.querySelector('#fileInput');
const dropzone = document.querySelector('#dropzone');
const prompt = document.querySelector('#uploadPrompt');
const previewWrap = document.querySelector('#previewWrap');
const preview = document.querySelector('#preview');
const analyze = document.querySelector('#analyze');
const result = document.querySelector('#result');
let imageUrl = null;
let selectedFile = null;

function loadImage(file) {
  if (!file || !file.type.startsWith('image/')) return;
  if (file.size > 10 * 1024 * 1024) {
    alert('Please choose an image smaller than 10 MB.');
    return;
  }
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = URL.createObjectURL(file);
  selectedFile = file;
  preview.src = imageUrl;
  prompt.hidden = true;
  previewWrap.hidden = false;
  analyze.disabled = false;
  result.hidden = true;
}

document.querySelector('#browse').addEventListener('click', event => {
  event.stopPropagation();
  input.click();
});
dropzone.addEventListener('click', event => {
  if (event.target.closest('button')) return;
  input.click();
});
dropzone.addEventListener('keydown', event => {
  if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); input.click(); }
});
input.addEventListener('change', () => loadImage(input.files[0]));
for (const name of ['dragenter', 'dragover']) {
  dropzone.addEventListener(name, event => { event.preventDefault(); dropzone.classList.add('dragging'); });
}
for (const name of ['dragleave', 'drop']) {
  dropzone.addEventListener(name, event => { event.preventDefault(); dropzone.classList.remove('dragging'); });
}
dropzone.addEventListener('drop', event => loadImage(event.dataTransfer.files[0]));
function reset() {
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = null;
  selectedFile = null;
  input.value = '';
  preview.removeAttribute('src');
  previewWrap.hidden = true;
  prompt.hidden = false;
  analyze.disabled = true;
  result.hidden = true;
}
document.querySelector('#removeImage').addEventListener('click', event => { event.stopPropagation(); reset(); });
document.querySelector('#startOver').addEventListener('click', reset);
analyze.addEventListener('click', async () => {
  if (!imageUrl) return;
  result.hidden = false;
  const title = document.querySelector('#resultTitle');
  const text = document.querySelector('#resultText');
  const list = document.querySelector('#predictionList');
  const kicker = document.querySelector('#resultKicker');
  title.textContent = 'Checking image…';
  text.textContent = 'Sending this image to the local CNN service.';
  list.replaceChildren();
  result.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  try {
    const form = new FormData();
    form.append('image', selectedFile);
    const response = await fetch('/api/predict', { method: 'POST', body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'The prediction service is unavailable.');
    kicker.textContent = data.recognized ? 'CNN SCREENING' : 'LOW CONFIDENCE';
    title.textContent = data.recognized ? data.label.replaceAll('_', ' ') : 'No reliable match';
    text.textContent = data.recognized
      ? `${Math.round(data.confidence * 100)}% top-class score. ${data.message}`
      : data.message;
    if (data.top_predictions) {
      for (const item of data.top_predictions) {
        const row = document.createElement('div');
        row.className = 'prediction-row';
        const name = document.createElement('span');
        name.textContent = item.label.replaceAll('_', ' ');
        const score = document.createElement('b');
        score.textContent = `${Math.round(item.confidence * 100)}%`;
        row.append(name, score);
        list.append(row);
      }
    }
  } catch (error) {
    kicker.textContent = 'LOCAL MODEL NEEDED';
    title.textContent = 'Could not run the CNN';
    text.textContent = error.message.includes('Failed to fetch')
      ? 'Start the local website server with the README instructions, then open http://127.0.0.1:5000.'
      : error.message;
  }
});
