const $ = selector => document.querySelector(selector);
const input = $('#image-file'), form = $('#upload-form'), go = $('#recognize');
let selected = null, imageUrl = null, modelReady = false, busy = false, controller = null, generation = 0;
function buttonState() { go.disabled = !selected || !modelReady || busy; go.textContent = busy ? '正在识别…' : '识别数字'; }
function clearResult() { $('#digit').textContent = '—'; $('#probability').textContent = '等待识别'; $('#details').hidden = true; $('#model-input').removeAttribute('src'); $('#top3').replaceChildren(); $('#status').classList.remove('error'); }
function message(text, error = false) { $('#status').textContent = text; $('#status').classList.toggle('error', error); }
function abortPrevious() { generation += 1; if (controller) controller.abort(); controller = null; busy = false; }
function clearImage() { if (imageUrl) URL.revokeObjectURL(imageUrl); imageUrl = null; $('#source-image').removeAttribute('src'); $('#source-image').hidden = true; $('#empty-preview').hidden = false; }
async function loadModel() {
  $('#retry').hidden = true; $('#model-status').textContent = '正在加载模型…'; $('#model-dot').className = 'dot'; modelReady = false; buttonState();
  try {
    const response = await fetch('/health', { cache: 'no-store', signal: AbortSignal.timeout(30000) });
    const data = await response.json(); if (!response.ok) throw new Error(data.error || '模型暂不可用');
    modelReady = true; $('#model-status').textContent = data.model.name + ' · 第 ' + data.model.epoch + ' 轮 · 已就绪'; $('#model-dot').className = 'dot ready';
  } catch (error) { $('#model-status').textContent = '模型连接失败，请稍后重试或联系项目维护者'; $('#model-dot').className = 'dot error'; $('#retry').hidden = false; }
  buttonState();
}
input.addEventListener('change', () => {
  abortPrevious(); clearResult(); clearImage(); selected = null;
  const file = input.files[0];
  if (!file) { $('#file-info').textContent = '尚未选择图片'; message('选择图片后，点击“识别数字”。'); buttonState(); return; }
  if (!/\.(png|jpe?g)$/i.test(file.name)) { $('#file-info').textContent = file.name; message('请选择 PNG 或 JPG 图片。', true); buttonState(); return; }
  if (file.size > 5 * 1024 * 1024) { $('#file-info').textContent = file.name; message('图片超过 5 MB，请压缩后重新上传。', true); buttonState(); return; }
  selected = file; imageUrl = URL.createObjectURL(file); const token = generation;
  const preview = $('#source-image'); preview.onload = () => { if (token !== generation) return; $('#file-info').textContent = file.name + ' · ' + preview.naturalWidth + '×' + preview.naturalHeight + ' · ' + (file.size/1024).toFixed(1) + ' KB'; };
  preview.onerror = () => { if (token !== generation) return; selected = null; clearImage(); message('无法预览图片，请换一张完整有效的 PNG 或 JPG。', true); buttonState(); };
  preview.src = imageUrl; preview.hidden = false; $('#empty-preview').hidden = true;
  $('#file-info').textContent = file.name; message('图片已选择，点击“识别数字”。'); buttonState();
});
form.addEventListener('submit', async event => {
  event.preventDefault(); if (!selected || busy || !modelReady) return;
  abortPrevious(); const token = generation; controller = new AbortController(); const active = controller;
  const timer = setTimeout(() => active.abort('timeout'), 30000);
  clearResult(); busy = true; buttonState(); message('正在读取图片并识别…');
  const payload = new FormData(); payload.append('image', selected);
  try {
    const response = await fetch('/predict', { method: 'POST', body: payload, signal: active.signal });
    const data = await response.json(); if (token !== generation) return;
    if (!response.ok) throw new Error(data.error || '识别失败，请重试。');
    $('#digit').textContent = data.digit; $('#probability').textContent = (data.top3[0].probability*100).toFixed(1) + '%';
    $('#model-input').src = data.preview; $('#preprocessing').textContent = data.preprocessing.description;
    for (const candidate of data.top3) {
      const row = document.createElement('div'); row.className = 'candidate-row';
      const digit = document.createElement('span'); digit.textContent = candidate.digit;
      const bar = document.createElement('div'); bar.className = 'bar'; const fill = document.createElement('span'); fill.style.width = (candidate.probability*100) + '%'; bar.append(fill);
      const value = document.createElement('small'); value.textContent = (candidate.probability*100).toFixed(1) + '%'; row.append(digit, bar, value); $('#top3').append(row);
    }
    $('#details').hidden = false; message('识别完成 · ' + data.model.name + ' · 原图底色已保留');
  } catch (error) { if (token !== generation) return; message(active.signal.aborted ? '识别请求超时，请确认服务状态后重试。' : (error.message || '连接失败，请重试。'), true); }
  finally { clearTimeout(timer); if (token === generation) { busy = false; controller = null; buttonState(); } }
});
$('#clear').addEventListener('click', () => { abortPrevious(); selected = null; input.value = ''; clearImage(); clearResult(); $('#file-info').textContent = '尚未选择图片'; message('选择图片后，点击“识别数字”。'); buttonState(); });
$('#retry').addEventListener('click', loadModel);
loadModel();
