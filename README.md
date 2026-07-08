# Image Caption Generator

This project is an image captioning system built in TensorFlow/Keras. It combines a pretrained CNN encoder with an LSTM-based language decoder to generate captions for input images.

## Overview

The notebook in this workspace trains an image captioning model on the Flickr8k dataset. Images are encoded with InceptionV3, and captions are generated token by token using a neural decoder. The trained model and tokenizer are saved as:

- `image_caption_model.keras`
- `tokenizer.json`

## Architecture

The model uses a two-branch architecture:

1. Image branch
   - Pretrained `InceptionV3` is used as the feature extractor.
   - The final classification layer is removed.
   - The extracted image feature vector has dimension 2048.
   - Features are passed through batch normalization and a dense layer with 256 units.

2. Caption branch
   - Captions are tokenized with Keras `Tokenizer`.
   - Input sequences are padded to the maximum caption length.
   - An `Embedding` layer maps words to 256-dimensional vectors.
   - An `LSTM(256)` layer encodes the partial caption sequence.

3. Fusion and output
   - Image and text representations are merged with `add()`.
   - The combined vector goes through a dense layer with 256 units.
   - The final layer is a softmax classifier over the vocabulary.

### Model Summary

- Image feature input: 2048
- Caption sequence input: 34 tokens
- Embedding size: 256
- LSTM units: 256
- Output vocabulary size: 8586
- Total parameters: 5,529,482
- Trainable parameters: 5,524,874
- Non-trainable parameters: 4,608

## Model Used

The main model components are:

- `InceptionV3` for image feature extraction
- `Embedding` for word representation
- `LSTM` for sequence modeling
- Dense classification head for next-word prediction

## Libraries and Frameworks

The notebook uses the following tools:

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- scikit-learn
- Pillow (`PIL`)
- NLTK
- `tqdm`

## Dataset Used

The notebook is trained on the **Flickr8k** image caption dataset.

- Images are loaded from the Flickr8k `Images` folder.
- Captions are read from `captions.txt`.
- Each image has multiple human-written captions.
- Captions are cleaned by lowercasing, removing punctuation, and stripping numbers.
- Training/validation/test split is performed at the image level.

## Training Process

1. Load and clean captions.
2. Build a tokenizer on the cleaned captions.
3. Compute the vocabulary size and maximum caption length.
4. Split image IDs into train, validation, and test sets.
5. Extract CNN features for each image using `InceptionV3`.
6. Build a batch generator that creates partial-caption / next-word training samples.
7. Train the captioning model with:
   - `Adam(learning_rate=0.01, clipnorm=1.0)`
   - `categorical_crossentropy` loss
   - `EarlyStopping(patience=3, restore_best_weights=True)`
   - `LearningRateScheduler` with exponential decay
8. Save the trained model and tokenizer.

### Training Configuration

- Epochs requested: 15
- Training stopped after 12 epochs due to early stopping
- Batch size for training: 270
- Batch size for validation: 150
- Best validation loss observed: 3.2206

### Recorded Training Loss

The logged training curve shows steady loss reduction:

- Epoch 1: train loss 4.4127, val loss 3.6971
- Epoch 6: train loss 2.4867, val loss 3.2372
- Epoch 12: train loss 2.3777, val loss 3.2223

## Evaluation

This is a caption generation model, so it does not use classification accuracy in the usual sense. The notebook evaluates output quality with BLEU metrics and visual inspection of generated captions.

### Metrics Used

- BLEU-1
- BLEU-2

### In-Notebook Observation

The notebook displays sample generations using both greedy decoding and beam search. In the shown examples, the reported BLEU scores for the displayed captions were 0.0, which suggests the model still has room for improvement.

## Caption Generation

Two decoding strategies are implemented:

- Greedy decoding: selects the most probable next word at each step.
- Beam search: keeps the top candidate sequences and expands them over multiple steps.

## Files

- `image_cap.ipynb` - full training and inference notebook
- `image_caption_model.keras` - saved captioning model
- `tokenizer.json` - saved tokenizer configuration

## Notes

- The notebook runs with TensorFlow on CPU in native Windows, because TensorFlow GPU support is not available for TensorFlow 2.11+ on native Windows.
- The project is designed for experimentation and can be improved with stronger decoding, more training, or better image-text preprocessing.