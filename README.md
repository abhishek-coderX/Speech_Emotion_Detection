# Speech Emotion Detection

![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)
![Flask](https://img.shields.io/badge/Flask-2.0-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-0.24-blue.svg)
![Librosa](https://img.shields.io/badge/Librosa-0.8-blue.svg)

A web-based application that predicts the emotion from a given speech audio file. It uses a machine learning model trained on the RAVDESS dataset to classify emotions into one of eight categories: neutral, calm, happy, sad, angry, fearful, disgust, or surprised.

## Features

-   **Simple Web Interface**: Upload an audio file and see the predicted emotion.
-   **Eight Emotions**: Classifies speech into neutral, calm, happy, sad, angry, fearful, disgust, or surprised.
-   **Visual Feedback**: The predicted emotion is displayed with a corresponding emoji.

## Project Structure

```
Speech_Emotion_Detection/
├── app/
│   ├── app.py              # Flask application
│   └── templates/
│       └── index.html      # Web interface
├── data/
│   ├── sample_data.csv     # Data manifest
│   └── RAVDESS/            # RAVDESS dataset
├── models/
│   ├── train_models.py     # Model training script
│   ├── saved_model.pkl     # Trained model
│   ├── scaler.pkl          # Feature scaler
│   └── label_encoder.pkl   # Label encoder
├── uploads/                # Directory for uploaded files
├── .gitignore
├── main.py                 # Data preparation script
├── README.md
└── requirements.txt
```

## How It Works

1.  **Data Preparation (`main.py`)**: Scans the RAVDESS dataset and creates a `sample_data.csv` file, which maps each audio file to its emotion.
2.  **Model Training (`models/train_models.py`)**: Extracts audio features (MFCC, Chroma, etc.) using `librosa` and trains a Multi-Layer Perceptron (MLP) classifier. It saves the trained model, a feature scaler, and a label encoder.
3.  **Web Application (`app/app.py`)**: A Flask app that serves the UI. When you upload a file, it extracts features, uses the saved model to predict the emotion, and displays the result.

## Model

The emotion recognition model is a Multi-Layer Perceptron (MLP) classifier implemented using scikit-learn. The following audio features are extracted using `librosa`:

-   **MFCC (Mel-Frequency Cepstral Coefficients)**: Represents the short-term power spectrum of a sound.
-   **Chroma**: Represents the 12 different pitch classes.
-   **Mel Spectrogram**: A spectrogram where the frequencies are scaled to the mel scale.

The model is trained on the RAVDESS dataset and achieves an accuracy of XX% on the test set.

## Technologies Used

-   **Python**: The core programming language.
-   **Flask**: A web framework for the application.
-   **scikit-learn**: For the machine learning model.
-   **librosa**: For audio feature extraction.
-   **pandas**: For data manipulation.
-   **numpy**: For numerical operations.

## Setup and Usage

Follow these steps to get the project running on your local machine.

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd Speech_Emotion_Detection
```

### 2. Create a Virtual Environment

It is highly recommended to use a virtual environment to manage dependencies.

-   **On Windows:**
    ```bash
    python -m venv venv
    venv\Scripts\activate
    ```
-   **On macOS/Linux:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

The model is trained on the **Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)**.

-   Download the "Audio_Speech_Actors_01-24.zip" file from [this Zenodo page](https://zenodo.org/record/1188976).
-   Unzip the file. You will have folders named `Actor_01`, `Actor_02`, etc.
-   Place all these `Actor_*` folders inside the `data/RAVDESS/` directory in the project.

Your directory structure should look like this:

```
Speech_Emotion_Detection/
└── data/
    └── RAVDESS/
        ├── Actor_01/
        │   └── *.wav
        ├── Actor_02/
        │   └── *.wav
        └── ...
```

### 5. Prepare the Data Manifest

Run the `main.py` script to scan the audio files and create the `data/sample_data.csv` file. This is required for training the model.

```bash
python main.py
```

### 6. Train the Model

Run the training script to process the audio data and generate the model files (`.pkl`).

```bash
python models/train_models.py
```

This will create `saved_model.pkl`, `scaler.pkl`, and `label_encoder.pkl` in the `models/` directory.

### 7. Run the Application

Start the Flask web server.

```bash
python app/app.py
```

Open your web browser and navigate to **http://127.0.0.1:5000** to use the application.

## Contributing

Contributions are welcome! Please feel free to submit a pull request or open an issue.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
