from flask import Flask, request, jsonify, render_template
import numpy as np
import librosa
import joblib
import os

app = Flask(__name__)

# Create uploads directory if it doesn't exist
if not os.path.exists('uploads'):
    os.makedirs('uploads')

# Load the trained model, scaler, and encoder
model = joblib.load('models/saved_model.pkl')
scaler = joblib.load('models/scaler.pkl')
encoder = joblib.load('models/label_encoder.pkl')

# Function to extract features from an audio file
def extract_features(file_path):
    try:
        data, sample_rate = librosa.load(file_path, duration=2.5, offset=0.6)
        
        result = np.array([])
        # ZCR
        zcr = np.mean(librosa.feature.zero_crossing_rate(y=data).T, axis=0)
        result = np.hstack((result, zcr))
        # Chroma_stft
        stft = np.abs(librosa.stft(data))
        chroma_stft = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
        result = np.hstack((result, chroma_stft))
        # MFCC
        mfcc = np.mean(librosa.feature.mfcc(y=data, sr=sample_rate).T, axis=0)
        result = np.hstack((result, mfcc))
        # RMS Value
        rms = np.mean(librosa.feature.rms(y=data).T, axis=0)
        result = np.hstack((result, rms))
        # MelSpectogram
        mel = np.mean(librosa.feature.melspectrogram(y=data, sr=sample_rate).T, axis=0)
        result = np.hstack((result, mel))
        
        return result
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    temp_upload_path = None
    try:
        temp_upload_path = os.path.join('uploads', "temp_" + file.filename)
        file.save(temp_upload_path)

        # Extract features
        features = extract_features(temp_upload_path)
        
        if features is not None:
            # Scale features and reshape for the model
            features = scaler.transform(features.reshape(1, -1))
            
            # Predict using the MLP model
            prediction = model.predict(features)
            
            # Inverse transform to get the emotion label
            emotion = encoder.inverse_transform(prediction)[0]
            
            return jsonify({'emotion': emotion})
        else:
            return jsonify({'error': 'Feature extraction failed.'})

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'error': 'Failed to process audio file.'})
    finally:
        if temp_upload_path and os.path.exists(temp_upload_path):
            os.remove(temp_upload_path)

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    if 'files' not in request.files:
        return jsonify({'error': 'No file part'})

    files = request.files.getlist('files')
    
    if not files or all(f.filename == '' for f in files):
        return jsonify({'error': 'No selected files'})

    results = []
    for file in files:
        temp_upload_path = None
        try:
            temp_upload_path = os.path.join('uploads', "temp_" + file.filename)
            file.save(temp_upload_path)

            features = extract_features(temp_upload_path)
            
            if features is not None:
                features = scaler.transform(features.reshape(1, -1))
                prediction = model.predict(features)
                emotion = encoder.inverse_transform(prediction)[0]
                results.append({'file': file.filename, 'emotion': emotion})
            else:
                results.append({'file': file.filename, 'emotion': 'Error processing file'})

        except Exception as e:
            print(f"Error during batch prediction for {file.filename}: {e}")
            results.append({'file': file.filename, 'emotion': 'Prediction failed'})
        finally:
            if temp_upload_path and os.path.exists(temp_upload_path):
                os.remove(temp_upload_path)

    return jsonify({'results': results})

if __name__ == '__main__':
    app.run(debug=True)