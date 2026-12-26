"""Local upload demonstration using the frozen VGG10 best checkpoint."""
import base64
import hashlib
import io
import logging
from pathlib import Path
from threading import Lock
import numpy as np
import torch
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
try:
    from .data import prepare
    from .models import VGG11MNIST
    from .demo_preprocess import preprocess_upload, ImageInputError
except ImportError:
    from data import prepare
    from models import VGG11MNIST
    from demo_preprocess import preprocess_upload, ImageInputError

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT/'vgg_outputs/vgg_10/best.pt'
EXPECTED_SHA256 = '9a59b3e4da003040fad0d7663d419f639caa1d4997b17202ef49328b0bac45c4'
MAX_IMAGE_BYTES = 5*1024*1024
app = Flask(__name__, static_folder=str(ROOT/'web'), static_url_path='/static')
app.config['MAX_CONTENT_LENGTH'] = MAX_IMAGE_BYTES + 64*1024
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
torch.set_num_threads(2)
MODEL = None
MODEL_LOCK = Lock()


class ModelUnavailable(RuntimeError):
    pass


def get_model():
    global MODEL
    with MODEL_LOCK:
        if MODEL is None:
            try:
                digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
                if digest != EXPECTED_SHA256:
                    raise ValueError('Checkpoint SHA256 mismatch')
                ck = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
                c = ck['config']
                if c['id'] != 'vgg_10' or ck['epoch'] != 20:
                    raise ValueError('Unexpected model or epoch')
                model = VGG11MNIST(dropout=c['dropout'], width=c['width'])
                model.load_state_dict(ck['state_dict'], strict=True)
                model.eval()
                MODEL = (model, dict(id='vgg_10', name='VGG 10 · 双底色增强', epoch=20,
                                     checkpoint_sha256=digest, device='cpu'))
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as e:
                app.logger.exception('Unable to load demonstration checkpoint')
                raise ModelUnavailable('模型暂不可用，请检查 VGG 10 权重文件及其版本。') from e
    return MODEL


def data_url(image):
    out = io.BytesIO()
    image.save(out, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(out.getvalue()).decode('ascii')


@app.get('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')


@app.get('/health')
def health():
    try:
        _, info = get_model()
        return jsonify(status='ready', model=info, max_image_bytes=MAX_IMAGE_BYTES)
    except ModelUnavailable as e:
        return jsonify(status='unavailable', error=str(e)), 503


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(error='图片超过 5 MB，请压缩后重新上传。'), 413


@app.post('/predict')
def predict():
    if 'image' not in request.files or not request.files['image'].filename:
        return jsonify(error='请先选择一张 PNG 或 JPG 图片。'), 400
    uploaded = request.files['image']
    payload = uploaded.read(MAX_IMAGE_BYTES+1)
    if not payload:
        return jsonify(error='上传文件为空，请重新选择。'), 400
    if len(payload) > MAX_IMAGE_BYTES:
        return too_large(None)
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format not in ('PNG', 'JPEG'):
                return jsonify(error='暂支持 PNG、JPG / JPEG 格式图片。'), 400
            normalized, preprocessing = preprocess_upload(image)
    except ImageInputError as e:
        return jsonify(error=str(e)), 422
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        return jsonify(error='图片尺寸过大，请缩小后重新上传。'), 413
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return jsonify(error='无法读取图片，请上传完整有效的 PNG 或 JPG 文件。'), 400
    try:
        model, info = get_model()
        x = torch.from_numpy(np.array(normalized, dtype=np.uint8).copy())[None,None]
        with torch.inference_mode():
            probabilities = model(prepare(x)).softmax(1)[0].numpy()
        order = np.argsort(-probabilities)
        return jsonify(digit=int(order[0]), probabilities=probabilities.tolist(),
            top3=[dict(digit=int(i), probability=float(probabilities[i])) for i in order[:3]],
            model=info, preprocessing=preprocessing, preview=data_url(normalized))
    except ModelUnavailable as e:
        return jsonify(error=str(e)), 503


if __name__ == '__main__':
    # Load once before accepting uploads; no datasets are opened.
    get_model()
    print('MNIST upload demo: http://127.0.0.1:5000', flush=True)
    app.run(host='127.0.0.1', port=5000, debug=False)
