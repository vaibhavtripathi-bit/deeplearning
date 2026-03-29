# Deep Learning Learning Tutorials - Project Plan

## Overview

A comprehensive, hands-on tutorial series covering deep learning from fundamentals to advanced
architectures. Builds on top of the ML & Data Visualization foundation (folders 01-09).

**Prerequisites:** Complete folders 01-09 (especially NumPy, Pandas, Matplotlib, Scikit-learn).

**Recommended Learning Order:**

```
DL Math Foundations → TensorFlow/Keras Basics → ANNs → CNNs → RNNs/LSTMs → NLP with DL
→ Transfer Learning → GANs → Autoencoders → Reinforcement Learning → DL Projects
```

---

## Environment Compatibility

| Environment | Setup Required | Notes |
|---|---|---|
| **Local (Jupyter)** | `pip install -r requirements_dl.txt` | GPU optional but recommended for CNNs onwards |
| **Google Colab** | Nothing (TF/PyTorch pre-installed) | Free GPU via Runtime → Change runtime type → GPU |
| **Kaggle** | Nothing (TF/PyTorch pre-installed) | Free GPU (30hrs/week), enable in Settings → Accelerator |

Colab and Kaggle are strongly recommended for deep learning due to free GPU access.

---

## Project Structure

```
machine_learning/
├── ... (existing folders 01-09) ...
│
├── 10_dl_math_foundations/                  # Math needed for deep learning
│   ├── 01_linear_algebra_essentials.ipynb
│   ├── 02_calculus_and_gradients.ipynb
│   └── 03_probability_and_information_theory.ipynb
│
├── 11_tensorflow_keras_basics/              # Framework fundamentals
│   ├── 01_tensorflow_intro_and_tensors.ipynb
│   ├── 02_keras_sequential_api.ipynb
│   ├── 03_keras_functional_api.ipynb
│   └── 04_training_loop_and_callbacks.ipynb
│
├── 12_artificial_neural_networks/           # ANN fundamentals
│   ├── 01_perceptron_and_activation_functions.ipynb
│   ├── 02_feedforward_neural_network.ipynb
│   ├── 03_backpropagation_deep_dive.ipynb
│   ├── 04_optimizers_compared.ipynb
│   └── 05_regularization_techniques.ipynb
│
├── 13_convolutional_neural_networks/        # CNNs for image tasks
│   ├── 01_convolution_and_pooling.ipynb
│   ├── 02_cnn_from_scratch.ipynb
│   ├── 03_classic_architectures.ipynb
│   ├── 04_data_augmentation.ipynb
│   └── 05_object_detection_intro.ipynb
│
├── 14_recurrent_neural_networks/            # RNNs for sequential data
│   ├── 01_rnn_fundamentals.ipynb
│   ├── 02_lstm_and_gru.ipynb
│   ├── 03_time_series_forecasting.ipynb
│   └── 04_bidirectional_and_stacked_rnns.ipynb
│
├── 15_nlp_with_deep_learning/               # NLP with neural networks
│   ├── 01_word_embeddings.ipynb
│   ├── 02_text_classification_with_rnns.ipynb
│   ├── 03_attention_mechanism.ipynb
│   ├── 04_transformers_intro.ipynb
│   └── 05_huggingface_and_bert.ipynb
│
├── 16_transfer_learning/                    # Leveraging pretrained models
│   ├── 01_transfer_learning_concepts.ipynb
│   ├── 02_fine_tuning_image_models.ipynb
│   └── 03_fine_tuning_nlp_models.ipynb
│
├── 17_generative_models/                    # GANs & Autoencoders
│   ├── 01_autoencoders.ipynb
│   ├── 02_variational_autoencoders.ipynb
│   ├── 03_gan_fundamentals.ipynb
│   ├── 04_dcgan_image_generation.ipynb
│   └── 05_style_transfer.ipynb
│
├── 18_advanced_topics/                      # Cutting-edge topics
│   ├── 01_reinforcement_learning_intro.ipynb
│   ├── 02_graph_neural_networks_intro.ipynb
│   ├── 03_model_deployment_basics.ipynb
│   └── 04_mlops_and_experiment_tracking.ipynb
│
└── 19_dl_projects/                          # End-to-end DL projects
    ├── project_01_image_classifier_cifar10.ipynb
    ├── project_02_stock_price_predictor.ipynb
    ├── project_03_text_generator.ipynb
    ├── project_04_face_detection.ipynb
    └── project_05_chatbot_with_transformers.ipynb
```

---

## Detailed Notebook Breakdown

### 10. DL Math Foundations

| Notebook | Topics Covered |
|---|---|
| `01_linear_algebra_essentials` | Vectors, matrices, dot product, matrix multiplication, eigenvalues/eigenvectors, SVD, why it matters for neural networks (weight matrices, transformations) |
| `02_calculus_and_gradients` | Derivatives, partial derivatives, chain rule, gradient vector, gradient descent (batch, stochastic, mini-batch), learning rate, loss landscapes, local minima vs saddle points |
| `03_probability_and_information_theory` | Bayes theorem, probability distributions (Gaussian, Bernoulli), entropy, cross-entropy loss, KL divergence, softmax as probability distribution |

---

### 11. TensorFlow / Keras Basics

| Notebook | Topics Covered |
|---|---|
| `01_tensorflow_intro_and_tensors` | What is TensorFlow, tensors vs NumPy arrays, `tf.constant`, `tf.Variable`, tensor operations, GPU detection (`tf.config.list_physical_devices`), eager execution, `tf.GradientTape` |
| `02_keras_sequential_api` | `tf.keras.Sequential`, `Dense` layer, compiling (`optimizer`, `loss`, `metrics`), `model.fit()`, `model.evaluate()`, `model.predict()`, `model.summary()` |
| `03_keras_functional_api` | When Sequential isn't enough, `Input()`, multi-input/multi-output models, shared layers, model visualization with `plot_model()` |
| `04_training_loop_and_callbacks` | `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`, `TensorBoard`, `LearningRateScheduler`, custom callbacks, plotting training history (loss/accuracy curves) |

---

### 12. Artificial Neural Networks (ANNs)

| Notebook | Topics Covered |
|---|---|
| `01_perceptron_and_activation_functions` | Single perceptron, step function, sigmoid, tanh, ReLU, Leaky ReLU, ELU, Swish, softmax, vanishing/exploding gradient problem, choosing activation functions |
| `02_feedforward_neural_network` | Architecture (input, hidden, output layers), building an ANN for classification (MNIST digits), building an ANN for regression, neuron count and layer depth decisions |
| `03_backpropagation_deep_dive` | Forward pass step-by-step, loss computation, backward pass (chain rule), weight updates, implementing a tiny network from scratch in NumPy, then comparing with Keras |
| `04_optimizers_compared` | SGD, SGD+Momentum, Nesterov, AdaGrad, RMSProp, Adam, AdamW, learning rate schedules, visual comparison of optimizer paths on a loss surface |
| `05_regularization_techniques` | Overfitting diagnosis (train vs val curves), L1/L2 regularization, Dropout, Batch Normalization, early stopping, data augmentation as regularization |

---

### 13. Convolutional Neural Networks (CNNs)

| Notebook | Topics Covered |
|---|---|
| `01_convolution_and_pooling` | Convolution operation visualized, filters/kernels, stride, padding (valid vs same), feature maps, max pooling, average pooling, global average pooling, parameter counting |
| `02_cnn_from_scratch` | Building a CNN for MNIST/Fashion-MNIST, Conv2D → MaxPool → Flatten → Dense pipeline, training and evaluating, visualizing learned filters and feature maps |
| `03_classic_architectures` | LeNet-5, AlexNet, VGG16, GoogLeNet/Inception, ResNet (skip connections), architecture evolution timeline, when to use which |
| `04_data_augmentation` | `ImageDataGenerator`, `tf.image` transforms, rotation, flip, zoom, brightness, cutout/random erasing, effect on model performance, `tf.data` pipeline |
| `05_object_detection_intro` | Bounding boxes, IoU, sliding window concept, anchor boxes, YOLO concept overview, using a pretrained model for detection (brief, conceptual) |

---

### 14. Recurrent Neural Networks (RNNs)

| Notebook | Topics Covered |
|---|---|
| `01_rnn_fundamentals` | Sequential data, vanilla RNN architecture, hidden state, unrolling through time, `SimpleRNN` in Keras, vanishing gradient in RNNs, sequence-to-one vs sequence-to-sequence |
| `02_lstm_and_gru` | LSTM cell (forget gate, input gate, output gate, cell state), GRU cell (reset gate, update gate), `LSTM` and `GRU` layers in Keras, comparing RNN vs LSTM vs GRU on a task |
| `03_time_series_forecasting` | Windowing data for time series, single-step vs multi-step prediction, LSTM for stock/weather forecasting, evaluation metrics (MAE, RMSE), plotting predictions vs actual |
| `04_bidirectional_and_stacked_rnns` | `Bidirectional` wrapper, stacking multiple LSTM layers, `return_sequences=True`, encoder-decoder architecture intro |

---

### 15. NLP with Deep Learning

| Notebook | Topics Covered |
|---|---|
| `01_word_embeddings` | One-hot limitations, Word2Vec (Skip-gram, CBOW) concept, `Embedding` layer in Keras, pretrained embeddings (GloVe), visualizing embeddings with PCA/t-SNE, word analogies |
| `02_text_classification_with_rnns` | Tokenization, padding sequences, `Tokenizer` and `pad_sequences`, Embedding → LSTM → Dense pipeline for sentiment analysis, IMDB dataset |
| `03_attention_mechanism` | Why attention (long sequence problem), Bahdanau attention, self-attention, attention weights visualization, seq2seq with attention |
| `04_transformers_intro` | Transformer architecture (encoder-decoder), multi-head self-attention, positional encoding, why transformers replaced RNNs, BERT vs GPT (encoder vs decoder), brief implementation |
| `05_huggingface_and_bert` | Hugging Face `transformers` library, `pipeline()` for quick inference, `AutoTokenizer`, `AutoModel`, fine-tuning BERT for text classification, `Trainer` API |

---

### 16. Transfer Learning

| Notebook | Topics Covered |
|---|---|
| `01_transfer_learning_concepts` | What is transfer learning, feature extraction vs fine-tuning, when to use which, domain similarity considerations, freezing/unfreezing layers |
| `02_fine_tuning_image_models` | Loading pretrained VGG16/ResNet50 from `tf.keras.applications`, removing top layers, adding custom classifier, freezing base, gradual unfreezing, training on a small custom dataset |
| `03_fine_tuning_nlp_models` | Loading pretrained BERT/DistilBERT, tokenizer usage, fine-tuning for classification, fine-tuning for NER (named entity recognition), saving and loading fine-tuned models |

---

### 17. Generative Models

| Notebook | Topics Covered |
|---|---|
| `01_autoencoders` | Encoder-decoder architecture, bottleneck/latent space, building an autoencoder for MNIST, denoising autoencoder, anomaly detection with autoencoders |
| `02_variational_autoencoders` | VAE concept (latent space as distribution), reparameterization trick, KL divergence loss, generating new samples, latent space interpolation |
| `03_gan_fundamentals` | Generator vs Discriminator, adversarial training, minimax game, building a simple GAN for MNIST, mode collapse, training instability, tips for stable training |
| `04_dcgan_image_generation` | Deep Convolutional GAN, architecture guidelines (strided convolutions, batch norm), generating realistic images, interpolation in latent space |
| `05_style_transfer` | Neural style transfer concept, content loss and style loss (Gram matrix), using VGG19 as feature extractor, implementing style transfer, fast style transfer mention |

---

### 18. Advanced Topics

| Notebook | Topics Covered |
|---|---|
| `01_reinforcement_learning_intro` | Agent, environment, state, action, reward, policy, Q-learning concept, OpenAI Gym, building a simple RL agent (CartPole), Deep Q-Network (DQN) concept |
| `02_graph_neural_networks_intro` | Graph data (nodes, edges), why standard NNs fail on graphs, message passing, GCN concept, node classification example, libraries (PyTorch Geometric, DGL) |
| `03_model_deployment_basics` | Saving models (`model.save()`, ONNX, TorchScript), Flask/FastAPI REST API for model serving, TensorFlow Serving, TensorFlow Lite for mobile, Streamlit for quick demos |
| `04_mlops_and_experiment_tracking` | MLflow for experiment tracking, Weights & Biases intro, DVC for data versioning, model registry concept, CI/CD for ML pipelines, reproducibility best practices |

---

### 19. DL Projects (End-to-End)

Each project uses the full workflow: Problem Definition → Data Prep → Model Architecture → Train → Evaluate → Interpret → Deploy considerations.

| Notebook | Topics Covered |
|---|---|
| `project_01_image_classifier_cifar10` | CNN project: CIFAR-10 dataset, data augmentation, custom CNN vs transfer learning (ResNet50), training curves, confusion matrix, per-class accuracy, Grad-CAM visualization |
| `project_02_stock_price_predictor` | Time series project: historical stock data (synthetic), feature engineering (moving averages, RSI), LSTM model, multi-step prediction, backtesting, visualization of predictions |
| `project_03_text_generator` | NLP generative project: character-level or word-level LSTM, training on text corpus, temperature-based sampling, generating new text, perplexity evaluation |
| `project_04_face_detection` | Computer vision project: face detection using pretrained models (Haar cascades + CNN-based), face landmark detection, building a simple face recognition pipeline with embeddings |
| `project_05_chatbot_with_transformers` | NLP conversational project: intent classification, Hugging Face pipeline, building a simple retrieval-based chatbot, fine-tuning a small language model for Q&A |

---

## Dependencies (requirements_dl.txt)

```
# Core (from Phase 1)
numpy
pandas
matplotlib
seaborn
scikit-learn

# Deep Learning Frameworks
tensorflow>=2.12
torch>=2.0
torchvision
torchaudio

# NLP
transformers
tokenizers
datasets
sentencepiece

# Utilities
jupyter
notebook
pillow
opencv-python-headless
tqdm
tensorboard

# Deployment & MLOps (optional)
flask
fastapi
uvicorn
mlflow
streamlit
onnx
onnxruntime

# Reinforcement Learning (optional)
gymnasium
```

---

## How This Connects to Phase 1

| Phase 1 Skill | How It's Used in Deep Learning |
|---|---|
| NumPy | Tensor operations, implementing backprop from scratch, data preprocessing |
| Pandas | Loading/cleaning datasets, feature engineering, results analysis |
| Matplotlib / Seaborn | Training curves, confusion matrices, feature maps, attention heatmaps, generated images |
| Plotly | Interactive model comparison dashboards, 3D loss surface visualization |
| Scikit-learn | Preprocessing pipelines, train/test split, evaluation metrics, PCA for embedding visualization |

---

## Estimated Effort

| Folder | Notebooks | Estimated Complexity |
|---|---|---|
| 10 - DL Math Foundations | 3 | Medium |
| 11 - TensorFlow/Keras Basics | 4 | Medium |
| 12 - ANNs | 5 | Medium-High |
| 13 - CNNs | 5 | High (GPU recommended) |
| 14 - RNNs | 4 | High |
| 15 - NLP with DL | 5 | High |
| 16 - Transfer Learning | 3 | Medium |
| 17 - Generative Models | 5 | Very High |
| 18 - Advanced Topics | 4 | Very High |
| 19 - DL Projects | 5 | Very High |
| **Total** | **43** | |

---

## Total Deliverables Summary (Phase 1 + Phase 2)

| Phase | Folders | Notebooks | Python Scripts | Total Files |
|---|---|---|---|---|
| Phase 1 (ML & Viz) | 9 | 40 | 2 | 42 |
| Phase 2 (Deep Learning) | 10 | 43 | 0 | 43 |
| **Grand Total** | **19** | **83** | **2** | **85** |

---

## Recommended GPU Resources

Deep learning (especially folders 13-19) benefits significantly from GPU acceleration:

| Resource | Cost | GPU | Best For |
|---|---|---|---|
| Google Colab (free) | Free | T4 (15GB) | Learning, small models |
| Google Colab Pro | $10/month | T4/V100 | Longer training, larger models |
| Kaggle | Free (30hrs/week) | P100/T4 | Competitions, medium models |
| Local (if available) | One-time | Your GPU | Full control, large datasets |

For folders 10-12 (math, basics, ANNs), CPU is sufficient.
For folders 13+ (CNNs, RNNs, NLP, GANs), GPU is strongly recommended.
