# MonReader – Page Flip Detection

## Overview

This project explores computer vision and deep learning techniques to detect page-flipping actions in images captured from a camera.

The objective is to develop models capable of distinguishing between two classes:

- **Flip:** An image or sequence containing a page-flipping action.
- **Notflip:** An image or sequence where no page-flipping action occurs.

The project approaches this problem through two independent classification components:

1. **Single-Image Classification:** Determines whether an individual image represents a page flip.
2. **Sequence Classification:** Determines whether a sequence of consecutive images contains a page-flipping action.

Although both components solve the same classification problem, they approach it differently. The single-image model identifies visual characteristics within an individual frame, whereas the sequence model learns temporal patterns across multiple frames.

# 1. Single-Image Classification

## Objective

The single-image classification component predicts whether an individual image contains a page-flipping action.

Each image is classified independently, without considering the frames that came before or after it.

The classification problem is binary:

0 – Notflip
1 – Flip

## Implementation Process

### 1. Dataset Preparation

The original dataset consists of two image categories:

- `flip`
- `notflip`

Images are organized according to their corresponding labels.

The dataset is prepared by associating each image with its classification label and extracting the necessary information for model training.

An important consideration during dataset preparation is preventing data leakage.

Since multiple images can originate from the same video, randomly splitting individual images between training and validation sets could result in nearly identical frames appearing in both datasets.

To prevent this, images are grouped by their original video before splitting. This ensures that images originating from the same video remain within the same dataset partition.

### 2. Image Preprocessing

Before being passed into the model, images undergo preprocessing to ensure consistent input dimensions and pixel values.

The preprocessing pipeline includes:

- Decoding images into three-channel RGB format.
- Converting pixel values into floating-point values normalized between 0 and 1.
- Resizing images to 224 × 224 pixels.
- Preserving the original image aspect ratio through padding.

This ensures that all images have a consistent input shape while minimizing distortion of the original visual information.

### 3. Model Development

Transfer learning is used to leverage pretrained convolutional neural networks rather than training an image classification model entirely from scratch.

Two architectures are explored:

**ResNet18**

ResNet18 uses residual connections to help information and gradients flow through the network. Its pretrained convolutional layers extract visual features such as edges, textures, shapes, and other image patterns.

The pretrained feature extractor is frozen during training, allowing the classification layers to learn how to distinguish between flipping and non-flipping images.

The classification architecture consists of:

- Pretrained ResNet18 feature extractor.
- Global Average Pooling.
- Dropout regularization.
- Dense output layer with sigmoid activation.

**EfficientNet-B0**

EfficientNet-B0 is also investigated as an alternative pretrained feature extractor.

It uses a compound scaling approach to balance network depth, width, and resolution.

The same general transfer learning approach is used to evaluate whether its extracted visual features improve classification performance.

### 4. Model Training

The models are trained using binary classification.

Binary cross-entropy is used as the loss function, while the Adam optimizer updates the trainable classification parameters.

Training performance is monitored using validation metrics to evaluate how well the models generalize to previously unseen images.

### 5. Model Evaluation

The primary evaluation metric is the **F1-score**.

F1-score combines precision and recall into a single metric, making it useful for evaluating the model's ability to identify page flips while accounting for false positives and false negatives.

Additional evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score

Training and validation performance are also monitored to identify potential overfitting and evaluate model convergence.

### 6. Experimental Results and Model Selection

Two pretrained CNN architectures were evaluated for the single-image classification task: ResNet18 and EfficientNet-B0.

Both architectures were investigated using transfer learning to determine which feature extractor was better suited to the dataset.

**ResNet18**

ResNet18 demonstrated better overall generalization and was selected as the preferred architecture for the single-image classification component.

Its residual connections provide an effective feature extraction approach without introducing unnecessary model complexity for this classification task.

**EfficientNet-B0**

EfficientNet-B0 was also evaluated but showed signs of overfitting during training.

The training performance did not translate as effectively to the validation dataset, suggesting that the model was learning patterns specific to the training images rather than generalizing as consistently to unseen data.

One possible explanation is that the additional architectural complexity was unnecessary for the relatively straightforward visual classification task.

**Model Selection**

ResNet18 was selected as the preferred single-image model because it demonstrated better generalization than EfficientNet-B0.

This experiment highlighted that a more complex architecture does not necessarily produce better results, particularly when working with a relatively small or visually straightforward dataset.

---

# 2. Sequence Classification

## Objective

The sequence classification component extends page-flip detection beyond individual images.

Instead of analyzing a single frame, the model receives a sequence of consecutive images and determines whether that sequence contains a page-flipping action.

This approach allows the model to learn temporal patterns and visual changes that occur throughout a page flip.

The classification problem remains binary:

0 – Notflip
1 – Flip

Unlike the single-image component, this model must learn from both spatial information within individual frames and temporal relationships between frames.

## Implementation Process

### 1. Dataset Preparation

The original video frames are organized into their corresponding `flip` and `notflip` categories.

The dataset is structured to preserve video identifiers and frame ordering.

Rather than treating every frame as an independent training example, consecutive frames are grouped into fixed-length sequences.

The sequence generation process involves:

1. Grouping frames by their original video identifier.
2. Ordering frames according to their frame numbers.
3. Dividing frames into sequences of a fixed length.
4. Assigning each sequence its corresponding classification label.
5. Recording sequence metadata, including the video identifier, starting frame, ending frame, and frame paths.

The sequence length used in the current implementation is eight frames.

A critical consideration is ensuring that sequences do not cross video boundaries or combine frames from different classification categories.

### 2. Dataset Splitting

To prevent data leakage, videos are assigned to training, validation, and testing partitions before sequences are generated.

This ensures that sequences originating from the same video cannot appear across multiple dataset partitions.

The resulting datasets are stored in separate CSV files:

- `train.csv`
- `validation.csv`
- `testing.csv`

Each record contains information about the sequence, including:

- `video_group`
- `split`
- `label`
- `frame_paths`
- `start_frame`
- `end_frame`
- `segment_id`

This metadata provides a structured way to track the original video and frames associated with each sequence.

### 3. Sequence Preprocessing

Each sequence consists of eight consecutive images.

The images undergo the same general preprocessing operations as the single-image component:

- Decoding images into RGB format.
- Converting pixel values into floating-point values between 0 and 1.
- Resizing images to 224 × 224 pixels.
- Preserving image proportions through padding.

The resulting input has the following dimensions:

`(8, 224, 224, 3)`

Where:

- 8 represents the number of frames.
- 224 represents the image height.
- 224 represents the image width.
- 3 represents the RGB color channels.

### 4. CNN-LSTM Architecture

A hybrid CNN-LSTM architecture is implemented to capture both spatial and temporal information.

The architecture combines two types of neural networks:

**Convolutional Neural Network (CNN)**

A pretrained ResNet18 is used as the feature extractor.

The CNN processes each frame independently and extracts meaningful visual representations.

Rather than passing the raw image pixels directly into the LSTM, the CNN converts each frame into a feature vector.

The ResNet18 feature extractor is frozen during training to reuse its pretrained visual representations and reduce the number of trainable parameters.

**Long Short-Term Memory (LSTM)**

The extracted frame features are passed into an LSTM network.

Unlike a traditional feedforward neural network, an LSTM can learn relationships between information occurring at different positions in a sequence.

This allows the model to learn how the visual appearance of a page changes over consecutive frames.

For example, a page flip may involve:

- A stationary page.
- Initial movement of the page.
- Continued movement across the camera's field of view.
- The page settling into a new position.

The LSTM learns temporal patterns from the extracted frame features to help distinguish these actions from sequences where no page flip occurs.

**Classification Layer**

The final LSTM output is passed through:

1. Dropout regularization.
2. A dense output layer.
3. A sigmoid activation function.

The sigmoid activation produces a probability between 0 and 1, representing the model's confidence that the sequence contains a page flip.

### 5. Model Training

The CNN-LSTM model is trained using binary cross-entropy and the Adam optimizer.

The training process incorporates several techniques to improve generalization:

- Frozen pretrained ResNet18 feature extraction.
- Dropout regularization within the recurrent and classification layers.
- Early stopping to prevent unnecessary training once validation performance stops improving.
- Model checkpointing to preserve the best-performing model.
- Learning rate reduction when validation loss plateaus.

The model is monitored using accuracy, precision, recall, AUC, and F1-score.

F1-score is the primary evaluation metric because it balances precision and recall.

### 6. Model Evaluation

The sequence model is evaluated using the held-out testing dataset.

The evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score

### 7. Experimental Results and Model Evaluation

The ResNet18-LSTM model was trained for up to 25 epochs, using early stopping and model checkpointing to preserve the best-performing weights.

The best validation F1-score was achieved at epoch 24, reaching 81.11%.

The final model was evaluated on the held-out testing dataset using accuracy, precision, recall, F1-score, AUC, and binary cross-entropy loss.

**Final Testing Results**

Accuracy - 77.98%
Precision - 80.56%
Recall - 76.32%
F1-score - 77.97%
AUC - 82.36%
Loss - 0.5279

The model achieved a test F1-score of 77.97%, demonstrating its ability to identify page-flipping actions across sequences of consecutive images.

Precision was higher than recall, indicating that the model was relatively effective at avoiding false-positive flip predictions, although some actual page-flipping sequences were still missed.

The difference between validation F1-score (81.11%) and testing F1-score (77.97%) also suggests a moderate reduction in performance when generalizing to unseen data.

### 7. Model Training Observations

Several observations emerged during training:

- Validation performance improved substantially throughout training, with the best F1-score occurring at epoch 24.
- The combination of a frozen pretrained ResNet18 feature extractor and an LSTM allowed the model to learn spatial and temporal representations.
- Dropout regularization helped reduce the risk of overfitting.
- Early stopping and model checkpointing ensured that the best-performing validation weights were retained rather than simply using the final training epoch.

The final model demonstrates that incorporating temporal information through an LSTM can provide a useful approach to identifying page-flipping actions across consecutive images.

---

# 3. Technologies Used

- **Python** – Primary programming language.
- **TensorFlow / Keras** – Deep learning model development and training.
- **KerasHub** – Access to pretrained ResNet18 architecture.
- **NumPy** – Numerical operations and array manipulation.
- **Pandas** – Dataset organization and sequence metadata management.
- **Scikit-learn** – Dataset splitting and model evaluation.
- **OpenCV / Pillow** – Image processing.
- **Matplotlib / Seaborn** – Data visualization and performance analysis.

---

## 4. Conclusion

This project explored two independent approaches to automated page-flip detection using computer vision and deep learning: single-image classification and sequence classification.

The first approach focused on identifying whether an individual image contained visual characteristics associated with a page flip. Transfer learning was applied using pretrained CNN architectures, including ResNet18 and EfficientNet-B0. In these experiments, ResNet18 demonstrated better generalization, while EfficientNet-B0 showed signs of overfitting. This highlighted the importance of selecting an architecture that performs well on unseen data rather than relying solely on training performance.

The second approach extended the task to sequence classification using a CNN-LSTM architecture. By combining ResNet18 feature extraction with LSTM-based temporal modeling, the model could learn from both the visual information within individual frames and the relationships between consecutive frames. The final model achieved a **77.97% F1-score on the held-out test set**, with an accuracy of 77.98% and an AUC of 82.36%.

An important part of the development process was preventing data leakage by splitting the datasets at the video level rather than randomly distributing individual images or sequences. This ensured that frames from the same source video were not shared across training, validation, and testing sets, providing a more reliable evaluation of performance on unseen videos.

Overall, the project demonstrates two distinct approaches to page-flip detection and highlights the value of temporal information when identifying actions from visual data. While the sequence model showed promising results, its performance on the test set also indicates opportunities for further improvement through experimentation with sequence length, model architecture, and training strategies. The project provided practical experience applying transfer learning, convolutional neural networks, recurrent neural networks, and evaluation techniques to a real-world computer vision problem.
