from flask import Flask, render_template, request, send_from_directory
import random, os
from werkzeug.utils import secure_filename
import os
import joblib



app = Flask(__name__)  
random.seed(0)
app.config['SECRET_KEY'] = os.urandom(24)

UPLOAD_FOLDER = 'static/uploads'
STATIC_FOLDER = 'static'

dir_path = os.path.dirname(os.path.realpath(__file__))

@app.route('/', methods=['GET', 'POST'])
def index():
	return render_template('index.html')

@app.route('/data', methods=['GET', 'POST'])
def data():
	return render_template('dataset.html')

@app.route('/algo', methods=['GET', 'POST'])
def algo():
	return render_template('algo.html')

@app.route('/res', methods=['GET', 'POST'])
def res():
	return render_template('r.html')









from flask import Flask, render_template, send_file, request
from io import BytesIO
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import os

@app.route('/download_pdf/<name>/<diagnosis>/<score>', methods=['GET'])
def download_pdf(name, diagnosis, score):
    # Retrieve the image based on the name or another identifier
    UPLOAD_FOLDER = os.path.join('static', 'uploads')
    image_path = os.path.join(UPLOAD_FOLDER, f"{name}.jpg")
    
    # Generate the PDF dynamically
    pdf_file = generate_pdf(image_path, name, diagnosis, score)
    
    # Send the PDF for download
    return send_file(pdf_file, as_attachment=True, download_name=f"{name}_report.pdf", mimetype='application/pdf')


def generate_pdf(image_path, name, diagnosis, score):
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)

    # Title of the PDF
    c.setFont("Helvetica-Bold", 16)
    c.drawString(100, 750, "Skin Cancer Prediction Report")

    # Add content to the PDF (name, diagnosis, tumor type, score)
    c.setFont("Helvetica", 12)
    c.drawString(100, 730, f"Name: {name}")
    c.drawString(100, 700, f"Diagnosis: {diagnosis}")
    c.drawString(100, 670, f"Score: {score}")

    # Add the image to the PDF (adjust image path and size accordingly)
    c.drawImage(image_path, 100, 450, width=200, height=200)

    c.save()
    buffer.seek(0)  # Move to the start of the buffer
    return buffer

import tensorflow as tf
import numpy as np
from tensorflow.keras.applications import VGG19
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.preprocessing.image import load_img, img_to_array

def create_model():
    img_size = (224, 224)
    channels = 3
    img_shape = (img_size[0], img_size[1], channels)
    class_count = 2
    
    # Create base model
    base_model = VGG19(weights='imagenet', 
                      include_top=False, 
                      input_shape=img_shape)
    base_model.trainable = False
    
    # Create the model
    model = Sequential([
        base_model,
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.3),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(class_count, activation='softmax')
    ])
    
    return model

# Load the model
model_path = 'models/skd3.h5'

try:
    # Try loading the model directly first
    model = tf.keras.models.load_model(model_path)
except:
    try:
        # If direct loading fails, try rebuilding and loading weights
        model = create_model()
        model.load_weights(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")

# Compile the model
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
             loss='categorical_crossentropy',
             metrics=['accuracy'])

# Class labels
classes = {0: 'benign', 1: 'malignant'}

def predict_skin_cancer(image_path):
    # Load and preprocess the image
    img = load_img(image_path, target_size=(224, 224))
    img_array = img_to_array(img)
    
    # Preprocess input (as required by VGG19)
    img_array = tf.keras.applications.vgg19.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Predict
    prediction = model.predict(img_array)
    pred_class = np.argmax(prediction[0])
    class_label = classes[pred_class]
    confidence = prediction[0][pred_class]
    
    return class_label, confidence


@app.route('/pred', methods=['GET', 'POST'])
def pred():
    if request.method == 'GET':
        return render_template('pred.html')
    
    # Check if the form has the image
    if 'mri_image' not in request.files:
        return render_template('pred.html', message='No image file selected')
    
    # Get the name and the image from the form
    name = request.form.get('name')
    image = request.files['mri_image']
    
    # Check if name is provided
    if not name:
        return render_template('pred.html', message='Name is required')
    
    # Check if image file is selected
    if image.filename == '':
        return render_template('pred.html', message='No image file selected')
    
    # Ensure the upload folder exists
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    
    # Save the image with the name provided
    image_filename = f"{name}.jpg"
    image_path = os.path.join(UPLOAD_FOLDER, image_filename)
    image.save(image_path)
    
    # Predict skin cancer based on the uploaded image
    predicted_label, probability = predict_skin_cancer(image_path)
    probability = round(probability * 100, 2)  # Convert probability to percentage
    
    # Render the result page with prediction details
    return render_template('result.html', name=name, label=predicted_label, probability=probability, image_path=image_path)



if __name__ == '__main__':
	app.run(debug=True)