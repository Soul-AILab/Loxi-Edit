'use strict';
const $ = id => document.getElementById(id);
const MAX_RECORDING_SECONDS = 5 * 60;
let imageId = null, stream = null, recorder = null, parts = [], busy = false, recording = false;
let recordedBlob = null, cameraOpening = false, cameraRequestId = 0;
let startTime = 0, timer = null, maxTimer = null, animation = null, modelReady = false;
const canvas = $('captureCanvas'), ctx = canvas.getContext('2d');
function status(title, message) { $('taskTitle').textContent = title; $('taskStatus').textContent = message; }
function controls() {
  $('recordButton').disabled = !stream || cameraOpening || busy || recording;
  $('generateButton').disabled = busy || (!recording && (!recordedBlob || !imageId || !modelReady));
  $('imageFile').disabled = busy || recording;
  $('enableCamera').disabled = cameraOpening || !!stream || busy || recording;
  $('disableCamera').disabled = !stream && !cameraOpening;
}
async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) { let message = `请求失败 (${response.status})`; try { message = (await response.json()).detail || message; } catch {} throw Error(message); }
  return response.json();
}
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
async function poll(id, onUpdate) {
  for (;;) { const job = await request(`/api/jobs/${id}`); onUpdate(job);
    if (job.state === 'error') throw Error(job.message);
    if (job.state === 'done') return job;
    await delay(1200);
  }
}
$('imageFile').onchange = async event => {
  const file = event.target.files[0]; if (!file) return;
  if (file.size > 25 * 1024 * 1024) { $('imageStatus').textContent = '图片不能超过 25 MB'; return; }
  imageId = null; busy = true; controls();
  const local = URL.createObjectURL(file); $('original').src = local; $('original').hidden = false;
  $('original').onload = () => URL.revokeObjectURL(local); $('originalEmpty').hidden = true;
  $('imageStatus').textContent = '正在上传图片…';
  try {
    const form = new FormData(); form.append('image', file);
    const { id } = await request('/api/images', { method: 'POST', body: form });
    const job = await poll(id, job => { $('imageStatus').textContent = job.message; });
    imageId = id; $('original').src = job.image_url;
    $('step2').classList.add('active'); status('角色已就绪', '开启摄像头，录制一段你的动作。');
  } catch (error) { $('imageStatus').textContent = error.message; }
  finally { busy = false; controls(); }
};
function drawCamera() {
  const video = $('camera');
  if (video.videoWidth && video.videoHeight) {
    const w = video.videoWidth, h = video.videoHeight, scale = Math.max(768 / w, 576 / h);
    const sw = 768 / scale, sh = 576 / scale;
    ctx.drawImage(video, (w - sw) / 2, (h - sh) / 2, sw, sh, 0, 0, 768, 576);
  }
  animation = requestAnimationFrame(drawCamera);
}
function releaseCamera() {
  cameraRequestId += 1;
  cameraOpening = false;
  cancelAnimationFrame(animation); animation = null;
  stream?.getTracks().forEach(track => track.stop()); stream = null;
  $('camera').pause(); $('camera').srcObject = null; $('camera').hidden = true;
  $('cameraEmpty').hidden = !$('recorded').hidden;
  $('enableCamera').textContent = '开启摄像头';
  controls();
}
$('disableCamera').onclick = () => {
  if (recording) stopRecording(false);
  releaseCamera();
};
$('enableCamera').onclick = async () => {
  const requestId = ++cameraRequestId;
  cameraOpening = true; controls();
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw Error('摄像头需要 HTTPS 或 localhost，请使用此服务的 HTTPS 地址访问。');
    if (!window.MediaRecorder || !canvas.captureStream) throw Error('当前浏览器不支持录制，请使用新版 Chrome 或 Edge。');
    const next = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 768 }, height: { ideal: 576 }, aspectRatio: { ideal: 4 / 3 }, frameRate: { ideal: 24 } }, audio: false });
    // A pending permission request may finish after the user clicks close.
    if (requestId !== cameraRequestId) { next.getTracks().forEach(track => track.stop()); return; }
    stream = next;
    $('camera').srcObject = stream; await $('camera').play();
    if (requestId !== cameraRequestId) return;
    $('camera').hidden = false; $('recorded').hidden = true; $('cameraEmpty').hidden = true;
    cancelAnimationFrame(animation); drawCamera();
  } catch (error) {
    if (requestId === cameraRequestId) { releaseCamera(); status('无法开启摄像头', error.message); }
  } finally {
    if (requestId === cameraRequestId) { cameraOpening = false; controls(); }
  }
};
$('recordButton').onclick = () => {
  if (!stream || busy || recording) return;
  let capture = null;
  try {
    const mimeType = ['video/webm;codecs=vp9','video/webm;codecs=vp8','video/mp4','video/webm'].find(type => MediaRecorder.isTypeSupported(type));
    if (!mimeType) throw Error('浏览器没有可用的视频录制编码器');
    parts = []; capture = canvas.captureStream(24);
    recordedBlob = null;
    recorder = new MediaRecorder(capture, { mimeType, videoBitsPerSecond: 5000000 });
    recorder.ondataavailable = event => { if (event.data.size) parts.push(event.data); };
    recorder.onerror = event => { status('录制出错', event.error?.message || '请重新开启摄像头'); stopRecording(false); };
    recorder.captureStream = capture;
    recorder.onstop = async () => {
      capture.getTracks().forEach(track => track.stop());
      const blob = new Blob(parts, { type: mimeType });
      if (recorder.duration < 1) { status('录制时间过短', '请至少录制 1 秒后再点击生成。'); busy = false; controls(); return; }
      recordedBlob = blob;
      const previous = $('recorded').dataset.objectUrl; if (previous) URL.revokeObjectURL(previous);
      const url = URL.createObjectURL(blob); $('recorded').src = url; $('recorded').dataset.objectUrl = url;
      $('recorded').hidden = false; $('camera').hidden = true; $('cameraEmpty').hidden = true;
      if (recorder.submit && imageId && modelReady) {
        await submitVideo(blob);
      } else {
        busy = false; controls();
        status('录制已保存', imageId && modelReady ? '点击「生成」生成视频。' : '上传参考角色图片并等待模型就绪后，点击「生成」。');
      }
    };
    recorder.start(250); recording = true; startTime = Date.now(); controls();
    $('timer').hidden = false; $('liveTag').textContent = 'RECORDING';
    $('camera').hidden = false; $('recorded').hidden = true;
    timer = setInterval(() => {
      const elapsed = Math.min(MAX_RECORDING_SECONDS, Math.floor((Date.now() - startTime) / 1000));
      const minutes = String(Math.floor(elapsed / 60)).padStart(2, '0');
      const seconds = String(elapsed % 60).padStart(2, '0');
      $('timer').textContent = `● ${minutes}:${seconds}`;
    }, 200);
    maxTimer = setTimeout(() => stopRecording(true), MAX_RECORDING_SECONDS * 1000);
    status('正在录制', '保持人物在画面内，点击「生成」结束录制并开始生成。');
  } catch (error) {
    capture?.getTracks().forEach(track => track.stop());
    status('录制失败', error.message); controls();
  }
};
function stopRecording(submit) {
  if (!recording) return;
  recorder.submit = submit; recorder.duration = (Date.now() - startTime) / 1000;
  recording = false; busy = true; clearInterval(timer); clearTimeout(maxTimer);
  $('timer').hidden = true; $('timer').textContent = '● 00:00'; $('liveTag').textContent = 'CAMERA';
  controls();
  if (recorder.state !== 'inactive') recorder.stop();
}
$('generateButton').onclick = () => {
  if (recording) { stopRecording(true); return; }
  if (!recordedBlob || !imageId || !modelReady || busy) return;
  busy = true; controls(); submitVideo(recordedBlob);
};
async function submitVideo(blob) {
  status('正在生成', '上传录制视频…'); $('progress').hidden = false; $('progress').value = 0;
  $('result').pause(); $('result').hidden = true; $('resultEmpty').hidden = false;
  $('resultEmpty').querySelector('strong').textContent = '正在将动作赋予角色'; $('download').hidden = true;
  $('step3').classList.add('active');
  try {
    const form = new FormData(); form.append('image_id', imageId); form.append('video', blob, 'recording');
    const { id } = await request('/api/generate', { method: 'POST', body: form });
    const job = await poll(id, job => { status('正在生成', job.message); $('progress').value = job.progress || 0; });
    $('result').src = job.result_url; $('result').hidden = false; $('resultEmpty').hidden = true;
    $('download').href = job.result_url; $('download').hidden = false;
    status('生成完成', job.message); $('progress').value = 100;
    $('result').play().catch(() => {});
  } catch (error) { status('生成失败', error.message); $('resultEmpty').querySelector('strong').textContent = '生成未完成，请重新录制'; }
  finally { busy = false; controls(); }
}
async function health() {
  try { const state = await request('/api/health'); modelReady = state.state === 'ready';
    $('modelStatus').textContent = state.message; $('modelDot').style.background = modelReady ? '#8ad8b0' : '#d6aa69';
  } catch { modelReady = false; $('modelStatus').textContent = '服务连接断开'; }
  controls();
}
health(); setInterval(health, 5000);
window.addEventListener('beforeunload', () => {
  releaseCamera();
  recorder?.captureStream?.getTracks().forEach(track => track.stop());
});
