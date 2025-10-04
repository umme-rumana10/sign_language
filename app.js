let ortSession; // ONNX Runtime Web session
let labels = [];
let lastSpoken = '';

const videoEl = document.getElementById('video');
const canvasEl = document.getElementById('overlay');
const ctx = canvasEl.getContext('2d');
const outputEl = document.getElementById('output');
const speakBtn = document.getElementById('speakBtn');
const langSelect = document.getElementById('langSelect');

async function loadModel() {
  try {
    // Initialize ONNX session (WASM backend for compatibility)
    ortSession = await ort.InferenceSession.create('model/model.onnx', {
      executionProviders: ['wasm'],
    });
  } catch (e) {
    console.error('Failed to load ONNX model:', e);
    outputEl.textContent = 'Model not found. Place model.onnx in model/ folder.';
  }
  try {
    const res = await fetch('model/labels.json');
    if (res.ok) {
      const data = await res.json();
      labels = data.classes || [];
    }
  } catch (e) {
    console.warn('labels.json not found');
  }
}

function speak(text) {
  if (!text) return;
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = langSelect.value || 'en-US';
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utter);
}

speakBtn.addEventListener('click', () => speak(lastSpoken));

function drawLandmarks(landmarks, width, height) {
  ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#00aaff';
  ctx.fillStyle = '#00aaff';

  // Draw points
  for (const lm of landmarks) {
    const x = lm.x * width;
    const y = lm.y * height;
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function flattenLandmarks(landmarks) {
  const arr = [];
  for (const lm of landmarks) {
    arr.push(lm.x, lm.y, lm.z);
  }
  return arr;
}

async function predict(landmarks) {
  if (!ortSession || !landmarks || landmarks.length !== 21) return;
  const features = flattenLandmarks(landmarks);
  const inputTensor = new ort.Tensor('float32', new Float32Array(features), [1, 63]);
  const feeds = { input: inputTensor };
  let data;
  try {
    const results = await ortSession.run(feeds);
    const out = results.output; // name matches export
    // ONNX model outputs logits; convert to probabilities with softmax
    const logits = Array.from(out.data);
    const maxLogit = Math.max(...logits);
    const exps = logits.map(v => Math.exp(v - maxLogit));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    data = exps.map(v => v / sumExp);
  } catch (e) {
    console.error('ONNX inference failed:', e);
    return;
  }

  // argmax
  let maxIdx = -1;
  let maxVal = -Infinity;
  for (let i = 0; i < data.length; i++) {
    if (data[i] > maxVal) {
      maxVal = data[i];
      maxIdx = i;
    }
  }

  const label = labels[maxIdx] || `Class ${maxIdx}`;
  const conf = (maxVal * 100).toFixed(1);
  const text = `${label} (${conf}%)`;
  outputEl.textContent = text;

  if (maxVal > 0.7 && lastSpoken !== label) {
    lastSpoken = label;
    speak(label);
  }
}

async function initCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
  videoEl.srcObject = stream;
  await videoEl.play();
  // Ensure metadata (dimensions) are available
  if (videoEl.readyState < 2) {
    await new Promise((resolve) => {
      videoEl.addEventListener('loadedmetadata', resolve, { once: true });
    });
  }
  // Match canvas to video size and keep it in sync
  const syncCanvasSize = () => {
    const w = videoEl.videoWidth || 640;
    const h = videoEl.videoHeight || 480;
    if (canvasEl.width !== w) canvasEl.width = w;
    if (canvasEl.height !== h) canvasEl.height = h;
  };
  syncCanvasSize();
  // Update size when the video resizes (some cameras change resolution)
  const resizeObserver = new ResizeObserver(syncCanvasSize);
  resizeObserver.observe(videoEl);
}

async function initHands() {
  const hands = new Hands({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4/${file}`,
  });
  hands.setOptions({
    maxNumHands: 1,
    modelComplexity: 0,
    selfieMode: true,
    minDetectionConfidence: 0.3,
    minTrackingConfidence: 0.3,
  });

  hands.onResults((results) => {
    // Diagnostics to confirm callback firing
    // console.log('Hands onResults', results);
    const width = videoEl.videoWidth;
    const height = videoEl.videoHeight;
    ctx.clearRect(0, 0, canvasEl.width, canvasEl.height);

    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
      const lm = results.multiHandLandmarks[0];
      drawLandmarks(lm, width, height);
      predict(lm);
    } else {
      outputEl.textContent = 'No hand detected';
    }
  });

  const camera = new Camera(videoEl, {
    onFrame: async () => {
      await hands.send({ image: videoEl });
    },
    width: 640,
    height: 480,
  });
  camera.start();
}

(async function () {
  await loadModel();
  await initCamera();
  await initHands();
})();
