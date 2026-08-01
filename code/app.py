import os
import torch
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from flask_wtf import FlaskForm
from werkzeug.utils import secure_filename
from wtforms import FileField, SubmitField, FloatField, HiddenField
from wtforms.validators import InputRequired
from PIL import Image
from torchvision import transforms
import io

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
    alpha = FloatField('Alpha', default=1.0)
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

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def style_transfer(content_image, style_image, encoder, decoder, alpha, device):
    content_transform = transforms.Compose([
        transforms.Resize(512),
        transforms.ToTensor()
    ])

    style_transform = transforms.Compose([
        transforms.Resize(512),
        transforms.ToTensor()
    ])
    content_image = content_transform(content_image).unsqueeze(0).to(device)
    style_image = style_transform(style_image).unsqueeze(0).to(device)

    with torch.no_grad():
        content_feats = encoder(content_image, is_test=True)
        style_feats = encoder(style_image, is_test=True)

        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)

        stylized_feats = alpha * stylized_feats + (1 - alpha) * content_feats

        stylized_image = decoder(stylized_feats)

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

                alpha = float(form.alpha.data)
                stylized_image = style_transfer(content_image, style_image, encoder, decoder, alpha, device)

                result_filename = 'stylized_' + os.path.basename(content_filename)
                result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
                save_image(stylized_image, result_path)
                
                result_image = result_filename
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






