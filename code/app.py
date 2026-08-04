import os
import gc
import torch
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from flask_wtf import FlaskForm
from werkzeug.utils import secure_filename
from wtforms import FileField, SubmitField, FloatField, HiddenField, BooleanField
from wtforms.validators import InputRequired
from PIL import Image
from torchvision import transforms
import torch.nn.functional as F
import io

# Memory optimizations for low-resource deployment (Render <512MB RAM)
torch.set_num_threads(2)
torch.set_grad_enabled(False)

# Import your existing AdaIN code
from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization, calc_mean_std


import tempfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(tempfile.gettempdir(), 'adastyl_uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'supersecretkey'
app.config['UPLOAD_FOLDER'] = UPLOAD_DIR
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

class UploadForm(FlaskForm):
    content = FileField('Content Image')
    style = FileField('Style Image')
    content_path = HiddenField()
    style_path = HiddenField()
    alpha = FloatField('Alpha', default=0.75)
    preserve_color = BooleanField('Preserve Content Color', default=False)
    detail_weight = FloatField('Detail Weight', default=0.25)
    submit = SubmitField('Transfer Style')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

vgg_path = os.path.join(BASE_DIR, 'vgg_normalised.pth')
decoder_path = os.path.join(BASE_DIR, 'decoder.pth')

encoder = VGGEncoder(vgg_path).to(device)
decoder = Decoder().to(device)

def get_decoder_weights(model, device):
    if os.path.exists(decoder_path) and os.path.getsize(decoder_path) > 1000:
        try:
            model.load_state_dict(torch.load(decoder_path, map_location=device))
            print(f"Loaded decoder from {decoder_path}")
            return True
        except Exception as e:
            print(f"Failed loading decoder from {decoder_path}: {e}")

    import urllib.request
    import ssl
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    urls = [
        "https://huggingface.co/BhupatiNadar/adain-style-transfer-models/resolve/main/decoder_final.pth",
        "https://huggingface.co/wb21/AdaIN2017-32BS/resolve/main/decoder_iter_0004500.pth"
    ]
    os.makedirs(os.path.dirname(decoder_path), exist_ok=True)
    for url in urls:
        try:
            print(f"Downloading trained decoder weights from {url}...")
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, context=ctx) as response, open(decoder_path, 'wb') as out_file:
                out_file.write(response.read())
            if os.path.exists(decoder_path) and os.path.getsize(decoder_path) > 1000:
                model.load_state_dict(torch.load(decoder_path, map_location=device))
                print(f"Successfully downloaded and loaded decoder to {decoder_path}")
                return True
        except Exception as e:
            print(f"Mirror download failed for decoder from {url}: {e}")
    return False

get_decoder_weights(decoder, device)

encoder.eval()
decoder.eval()
for p in decoder.parameters():
    p.requires_grad = False

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def preserve_content_color(content_tensor, stylized_tensor):
    """
    Transfers style features in Luminance channel only, preserving natural content colors and skin tones.
    """
    if content_tensor.shape[2:] != stylized_tensor.shape[2:]:
        content_tensor = F.interpolate(content_tensor, size=stylized_tensor.shape[2:], mode='bilinear', align_corners=False)

    content_clamped = torch.clamp(content_tensor, 0.0, 1.0)
    stylized_clamped = torch.clamp(stylized_tensor, 0.0, 1.0)

    r_c, g_c, b_c = content_clamped[:, 0:1, :, :], content_clamped[:, 1:2, :, :], content_clamped[:, 2:3, :, :]
    r_s, g_s, b_s = stylized_clamped[:, 0:1, :, :], stylized_clamped[:, 1:2, :, :], stylized_clamped[:, 2:3, :, :]

    cb_c = -0.168736 * r_c - 0.331264 * g_c + 0.5 * b_c + 0.5
    cr_c = 0.5 * r_c - 0.418688 * g_c - 0.081312 * b_c + 0.5

    y_s = 0.299 * r_s + 0.587 * g_s + 0.114 * b_s

    r_out = y_s + 1.402 * (cr_c - 0.5)
    g_out = y_s - 0.344136 * (cb_c - 0.5) - 0.714136 * (cr_c - 0.5)
    b_out = y_s + 1.772 * (cb_c - 0.5)

    res = torch.cat([r_out, g_out, b_out], dim=1)
    return torch.clamp(res, 0.0, 1.0)

def enhance_content_details(content_tensor, stylized_tensor, weight=0.25):
    """
    Extracts high-frequency structural details (facial contours, eyes, lips, sharp edges)
    from content image and blends them into the stylized output for crisp, clear results.
    """
    if content_tensor.shape[2:] != stylized_tensor.shape[2:]:
        content_tensor = F.interpolate(content_tensor, size=stylized_tensor.shape[2:], mode='bilinear', align_corners=False)

    content_clamped = torch.clamp(content_tensor, 0.0, 1.0)
    stylized_clamped = torch.clamp(stylized_tensor, 0.0, 1.0)

    kernel_size = 7
    padding = 3
    content_low_freq = F.avg_pool2d(content_clamped, kernel_size=kernel_size, stride=1, padding=padding)

    content_detail = content_clamped - content_low_freq

    enhanced = stylized_clamped + weight * content_detail
    return torch.clamp(enhanced, 0.0, 1.0)

def prepare_image(image, max_dim=512):
    w, h = image.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        new_w, new_h = int(w * scale), int(h * scale)
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return image

def style_transfer(content_image, style_image, encoder, decoder, alpha, device, preserve_color=False, detail_weight=0.25):
    content_image = prepare_image(content_image, max_dim=512)
    style_image = prepare_image(style_image, max_dim=512)

    content_transform = transforms.Compose([
        transforms.ToTensor()
    ])

    style_transform = transforms.Compose([
        transforms.ToTensor()
    ])
    content_tensor = content_transform(content_image).unsqueeze(0).to(device)
    style_tensor = style_transform(style_image).unsqueeze(0).to(device)

    with torch.inference_mode():
        content_feats = encoder(content_tensor, is_test=True)
        style_feats = encoder(style_tensor, is_test=True)

        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)

        stylized_feats = alpha * stylized_feats + (1 - alpha) * content_feats

        stylized_image = decoder(stylized_feats)

        if preserve_color:
            stylized_image = preserve_content_color(content_tensor, stylized_image)

        if detail_weight > 0:
            stylized_image = enhance_content_details(content_tensor, stylized_image, weight=detail_weight)

    return stylized_image


def save_image(image, path):
    image = image.cpu().clone()
    image = image.squeeze(0)
    image = image.clamp(0, 1)
    image = transforms.ToPILImage()(image)
    image.save(path)



def resolve_image_path(filename):
    if not filename:
        return None
    upload_p = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if os.path.exists(upload_p):
        return upload_p
    style_p = os.path.join(BASE_DIR, 'style_data', filename)
    if os.path.exists(style_p):
        return style_p
    return upload_p

PRESET_STYLES = [
    {"filename": "la_muse.jpg", "title": "La Muse", "subtitle": "Pablo Picasso"},
    {"filename": "woman_with_hat_matisse.jpg", "title": "Woman with Hat", "subtitle": "Henri Matisse"},
    {"filename": "mondrian.jpg", "title": "Composition", "subtitle": "Piet Mondrian"},
    {"filename": "contrast_of_forms.jpg", "title": "Contrast of Forms", "subtitle": "Fernand Léger"},
    {"filename": "flower_of_life.jpg", "title": "Flower of Life", "subtitle": "Sacred Geometry"},
    {"filename": "brushstrokes.jpg", "title": "Brushstrokes", "subtitle": "Expressionism"},
    {"filename": "picasso_self_portrait.jpg", "title": "Self Portrait", "subtitle": "Pablo Picasso"},
    {"filename": "sketch.png", "title": "Pencil Sketch", "subtitle": "Monochrome Line Art"},
    {"filename": "the_resevoir_at_poitiers.jpg", "title": "Reservoir Poitiers", "subtitle": "Post-Impressionism"},
    {"filename": "woman_in_peasant_dress.jpg", "title": "Peasant Dress", "subtitle": "Kazimir Malevich"},
    {"filename": "antimonocromatismo.jpg", "title": "Antimonocromatico", "subtitle": "Modern Abstraction"},
    {"filename": "scene_de_rue.jpg", "title": "Scène de Rue", "subtitle": "Parisian Scene"},
]

@app.route('/', methods=['GET', 'POST'])
def index():
    form = UploadForm()
    result_image = None
    content_filename = None
    style_filename = None
    error = None

    if form.validate_on_submit():
        if form.content.data and form.content.data.filename:
            if allowed_file(form.content.data.filename):
                content_filename = secure_filename(form.content.data.filename)
                form.content.data.save(os.path.join(app.config['UPLOAD_FOLDER'], content_filename))
                form.content_path.data = content_filename
        else:
            content_filename = form.content_path.data

        if form.style.data and form.style.data.filename:
            if allowed_file(form.style.data.filename):
                style_filename = secure_filename(form.style.data.filename)
                form.style.data.save(os.path.join(app.config['UPLOAD_FOLDER'], style_filename))
                form.style_path.data = style_filename
        else:
            style_filename = form.style_path.data

        if content_filename and style_filename:
            content_path = resolve_image_path(content_filename)
            style_path = resolve_image_path(style_filename)
            
            try:
                if not content_path or not os.path.exists(content_path):
                    raise FileNotFoundError(f"Content image not found: {content_filename}")
                if not style_path or not os.path.exists(style_path):
                    raise FileNotFoundError(f"Style image not found: {style_filename}")

                content_image = Image.open(content_path).convert('RGB')
                style_image = Image.open(style_path).convert('RGB')

                alpha = float(form.alpha.data) if form.alpha.data is not None else 0.75
                preserve_color = bool(form.preserve_color.data)
                detail_weight = float(form.detail_weight.data) if form.detail_weight.data is not None else 0.25

                stylized_image = style_transfer(
                    content_image, style_image, encoder, decoder, 
                    alpha, device, preserve_color=preserve_color, detail_weight=detail_weight
                )

                result_filename = 'stylized_' + os.path.basename(content_filename)
                result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
                save_image(stylized_image, result_path)
                
                result_image = result_filename
                gc.collect()
            except Exception as e:
                error = str(e)
    else:
        if request.method == 'POST':
            if not content_filename:
                error = 'Please upload a content image'
            if not style_filename:
                error = 'Please select or upload a style image'

    # Determine preview URLs
    is_preset_style = False
    if style_filename:
        style_in_data = os.path.join(BASE_DIR, 'style_data', style_filename)
        if os.path.exists(style_in_data) and not os.path.exists(os.path.join(app.config['UPLOAD_FOLDER'], style_filename)):
            is_preset_style = True

    return render_template(
        'index.html', 
        form=form, 
        result_image=result_image, 
        content_image=content_filename,
        style_image=style_filename,
        is_preset_style=is_preset_style,
        preset_styles=PRESET_STYLES,
        error=error
    )


@app.route('/uploads/<filename>')
def send_image(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/style_data/<filename>')
def send_style_data(filename):
    return send_from_directory(os.path.join(BASE_DIR, 'style_data'), filename)


@app.route('/examples/<path:filename>')
def send_example(filename):
    return send_from_directory('examples', filename)


if __name__ == '__main__':
    from werkzeug.serving import run_simple
    run_simple('localhost', 5000, app, use_reloader=True, use_debugger=True)






