const statusNode = document.getElementById("status");
const resultNode = document.getElementById("result");
const recordButton = document.getElementById("recordButton");
const fileInput = document.getElementById("fileInput");
const textInput = document.getElementById("textInput");
const textSubmitButton = document.getElementById("textSubmitButton");

let recorder;
let recordedChunks = [];
let mediaStream;

async function sendAudio(blob, filename = "recording.webm") {
  statusNode.textContent = "Processing...";
  const formData = new FormData();
  formData.append("audio", blob, filename);

  const response = await fetch("/api/translate-audio", {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const errorPayload = await response.json().catch(() => ({}));
    throw new Error(errorPayload.error || "Request failed");
  }

  const payload = await response.json();
  renderPayload(payload);
  statusNode.textContent = "Ready.";
}

function renderPayload(payload) {
  resultNode.textContent = JSON.stringify(payload, null, 2);
  window.dispatchEvent(new CustomEvent("sign-data", { detail: payload }));
}

async function sendText(text) {
  statusNode.textContent = "Processing text...";
  const response = await fetch("/api/translate-text", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ text }),
  });

  if (!response.ok) {
    const errorPayload = await response.json().catch(() => ({}));
    throw new Error(errorPayload.error || "Request failed");
  }

  const payload = await response.json();
  renderPayload(payload);
  statusNode.textContent = "Ready.";
}

async function startRecording() {
  mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  recordedChunks = [];
  recorder = new MediaRecorder(mediaStream);
  recorder.ondataavailable = (event) => {
    if (event.data.size > 0) {
      recordedChunks.push(event.data);
    }
  };
  recorder.onstop = async () => {
    const blob = new Blob(recordedChunks, { type: recorder.mimeType });
    try {
      await sendAudio(blob);
    } catch (error) {
      statusNode.textContent = error.message;
    } finally {
      mediaStream.getTracks().forEach((track) => track.stop());
    }
  };
  recorder.start();
  recordButton.textContent = "Stop";
  statusNode.textContent = "Recording...";
}

function stopRecording() {
  recorder.stop();
  recordButton.textContent = "Record";
}

recordButton.addEventListener("click", async () => {
  try {
    if (!recorder || recorder.state === "inactive") {
      await startRecording();
    } else {
      stopRecording();
    }
  } catch (error) {
    statusNode.textContent = error.message;
  }
});

fileInput.addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) {
    return;
  }
  try {
    await sendAudio(file, file.name);
  } catch (error) {
    statusNode.textContent = error.message;
  }
});

textSubmitButton.addEventListener("click", async () => {
  const text = textInput.value.trim();
  if (!text) {
    statusNode.textContent = "Enter text first.";
    return;
  }
  try {
    await sendText(text);
  } catch (error) {
    statusNode.textContent = error.message;
  }
});

textInput.addEventListener("keydown", async (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
    event.preventDefault();
    textSubmitButton.click();
  }
});
