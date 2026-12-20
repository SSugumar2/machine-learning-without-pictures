# Machine Learning and Deep Learning Without Pictures

Machine learning and deep learning, with all the maths behind them, explained in words, coordinates and worked numbers, for blind and visually impaired learners.

## Author

**Sugumar S**, blind software engineer and accessibility researcher.

- Email: [ssugumar2001@gmail.com](mailto:ssugumar2001@gmail.com)
- GitHub: [SSugumar2](https://github.com/SSugumar2)

Sugumar S designed the research and the method, and directs and reviews the material. The walkthroughs are written by an AI assistant following his method.

## About this project

Machine learning is taught through graphs, network drawings and animations. A blind learner often gets the formula, but not the explanation that the picture was meant to give.

This project applies the method of two earlier projects, [DSA Walkthroughs Without Pictures](https://github.com/SSugumar2/screen-reader-dsa-guides) and [Primary Maths Without Pictures](https://github.com/SSugumar2/screen-reader-primary-maths-guides), to machine learning and deep learning.

- Each topic uses one small example from beginning to end.
- Graphs are given by coordinates, with the meaning of every important point.
- Every equation is in plain text, with the words to read it aloud and the job of each symbol.
- Every formula is derived, one change per line.
- Each topic ends with a mental model in two forms: a picture from everyday life, and a rule for learners who do not picture things.
- The numbers are checked by Python files that you can run.

## Progress

The project is being built in stages. See [the coverage list](COVERAGE.md) for all planned topics. Written so far:

- **Foundations**: complete, 21 walkthroughs
- **Data preparation**: complete, 11 walkthroughs
- **Statistics and hypothesis tests**: complete, 9 walkthroughs
- **Loss and cost functions**: complete, 11 walkthroughs
- **Measuring a model**: complete, 7 walkthroughs
- **Gradient descent and optimisers**: complete, 12 walkthroughs
- **Regression models**: complete, 15 walkthroughs
- **Neighbours, probability and margins**: complete, 8 walkthroughs
- **Trees and ensembles**: complete, 12 walkthroughs
- **Clustering, reduction and patterns**: complete, 13 walkthroughs
- **Recommendation and networks**: complete, 5 walkthroughs
- **Text and topics**: complete, 8 walkthroughs
- **Time series and survival**: complete, 11 walkthroughs
- **Neural network basics**: complete, 7 walkthroughs
- **Backpropagation**: complete, 10 walkthroughs
- **Training deep networks well**: complete, 7 walkthroughs
- **Convolutional networks**: complete, 10 walkthroughs
- **Recurrent networks and sequences**: complete, 7 walkthroughs
- **Transformers and language models**: complete, 12 walkthroughs
- **Models that create data**: complete, 8 walkthroughs
- **Reinforcement learning**: complete, 9 walkthroughs
- **Speech**: complete, 5 walkthroughs
- **Explaining models, AutoML and graph networks**: complete, 6 walkthroughs

## Where to start

This is the shortest path to your first model:

1. [How to read these walkthroughs](00-foundations/01-how-to-read-these-walkthroughs.md)
2. [The graph picture in your mind](00-foundations/02-the-graph-picture-in-your-mind.md)
3. [Reading equations](00-foundations/04-reading-equations.md)
4. [Derivatives by the nudge test](00-foundations/07-derivatives-by-the-nudge-test.md)
5. [Simple linear regression](06-regression-models/01-simple-linear-regression.md)

## Foundations

### Graphs and equations

- [How to read these walkthroughs](00-foundations/01-how-to-read-these-walkthroughs.md)
- [The graph picture in your mind](00-foundations/02-the-graph-picture-in-your-mind.md)
- [The graph language](00-foundations/03-the-graph-language.md)
- [Reading equations](00-foundations/04-reading-equations.md)
- [Functions and their shapes](00-foundations/05-functions-and-their-shapes.md)
- [Powers, the number e, and logarithms](00-foundations/06-powers-e-and-logarithms.md)

### Derivatives

- [Derivatives by the nudge test](00-foundations/07-derivatives-by-the-nudge-test.md)
- [The chain rule](00-foundations/08-the-chain-rule.md)
- [Partial derivatives and gradients](00-foundations/09-partial-derivatives-and-gradients.md)

### Vectors and matrices

- [Vectors](00-foundations/10-vectors.md)
- [Matrices](00-foundations/11-matrices.md)
- [Eigenvalues and eigenvectors](00-foundations/12-eigenvalues-and-eigenvectors.md)
- [Tensors and shapes](00-foundations/13-tensors-and-shapes.md)

### Data and probability

- [Describing data with numbers](00-foundations/14-describing-data-with-numbers.md)
- [Covariance and correlation](00-foundations/15-covariance-and-correlation.md)
- [Probability by counting people](00-foundations/16-probability-by-counting.md)
- [Probability distributions](00-foundations/17-probability-distributions.md)
- [Maximum likelihood and maximum a posteriori](00-foundations/18-maximum-likelihood.md)
- [Information](00-foundations/19-information.md)

### Finding the lowest point

- [The shape of a cost surface](00-foundations/20-the-shape-of-a-cost-surface.md)
- [Optimising with limits](00-foundations/21-optimising-with-limits.md)

## Data preparation

- [Types of learning and the project steps](01-data-preparation/01-types-of-learning-and-the-project-steps.md)
- [Missing values](01-data-preparation/02-missing-values.md)
- [Outliers](01-data-preparation/03-outliers.md)
- [Scaling](01-data-preparation/04-scaling.md)
- [Turning categories into numbers](01-data-preparation/05-turning-categories-into-numbers.md)
- [Changing the shape of a column](01-data-preparation/06-changing-the-shape-of-a-column.md)
- [Unequal classes](01-data-preparation/07-unequal-classes.md)
- [Choosing features](01-data-preparation/08-choosing-features.md)
- [Splitting and cross-validation](01-data-preparation/09-splitting-and-cross-validation.md)
- [Searching for settings](01-data-preparation/10-searching-for-settings.md)
- [Underfitting, overfitting, bias and variance](01-data-preparation/11-underfitting-overfitting-bias-and-variance.md)

## Statistics and hypothesis tests

- [Sampling and the central limit theorem](02-statistics-and-hypothesis-tests/01-sampling-and-the-central-limit-theorem.md)
- [Confidence intervals](02-statistics-and-hypothesis-tests/02-confidence-intervals.md)
- [The logic of a hypothesis test](02-statistics-and-hypothesis-tests/03-the-logic-of-a-hypothesis-test.md)
- [Checking assumptions](02-statistics-and-hypothesis-tests/04-checking-assumptions.md)
- [Tests for means and proportions](02-statistics-and-hypothesis-tests/05-tests-for-means-and-proportions.md)
- [t tests](02-statistics-and-hypothesis-tests/06-t-tests.md)
- [ANOVA](02-statistics-and-hypothesis-tests/07-anova.md)
- [Chi-square test](02-statistics-and-hypothesis-tests/08-chi-square-test.md)
- [Tests without the normal assumption](02-statistics-and-hypothesis-tests/09-tests-without-the-normal-assumption.md)

## Loss and cost functions

- [Loss, cost and objective](03-loss-and-cost-functions/01-loss-cost-and-objective.md)
- [Squared losses](03-loss-and-cost-functions/02-squared-losses.md)
- [Absolute losses](03-loss-and-cost-functions/03-absolute-losses.md)
- [In-between losses](03-loss-and-cost-functions/04-in-between-losses.md)
- [Binary cross-entropy](03-loss-and-cost-functions/05-binary-cross-entropy.md)
- [Categorical cross-entropy](03-loss-and-cost-functions/06-categorical-cross-entropy.md)
- [Losses for unequal classes](03-loss-and-cost-functions/07-losses-for-unequal-classes.md)
- [Margin losses](03-loss-and-cost-functions/08-margin-losses.md)
- [Losses between distributions](03-loss-and-cost-functions/09-losses-between-distributions.md)
- [Losses on distances](03-loss-and-cost-functions/10-losses-on-distances.md)
- [Count losses](03-loss-and-cost-functions/11-count-losses.md)

## Measuring a model

- [Regression metrics](04-measuring-a-model/01-regression-metrics.md)
- [Confusion matrix metrics](04-measuring-a-model/02-confusion-matrix-metrics.md)
- [ROC curve and AUC](04-measuring-a-model/03-roc-curve-and-auc.md)
- [Precision-recall curve](04-measuring-a-model/04-precision-recall-curve.md)
- [Metrics for many classes](04-measuring-a-model/05-metrics-for-many-classes.md)
- [Clustering metrics](04-measuring-a-model/06-clustering-metrics.md)
- [Text and speech metrics](04-measuring-a-model/07-text-and-speech-metrics.md)

## Gradient descent and optimisers

- [Gradient descent with one knob, then two](05-gradient-descent-and-optimisers/01-gradient-descent-with-one-knob-then-two.md)
- [Gradient descent by amount of data](05-gradient-descent-and-optimisers/02-gradient-descent-by-amount-of-data.md)
- [The learning rate](05-gradient-descent-and-optimisers/03-the-learning-rate.md)
- [Learning rate schedules](05-gradient-descent-and-optimisers/04-learning-rate-schedules.md)
- [Momentum](05-gradient-descent-and-optimisers/05-momentum.md)
- [AdaGrad and AdaDelta](05-gradient-descent-and-optimisers/06-adagrad-and-adadelta.md)
- [RMSprop](05-gradient-descent-and-optimisers/07-rmsprop.md)
- [Adam](05-gradient-descent-and-optimisers/08-adam.md)
- [The Adam family](05-gradient-descent-and-optimisers/09-the-adam-family.md)
- [Coordinate, subgradient, proximal and projected descent](05-gradient-descent-and-optimisers/10-coordinate-subgradient-proximal-and-projected-descent.md)
- [Second-order methods](05-gradient-descent-and-optimisers/11-second-order-methods.md)
- [Gradient clipping](05-gradient-descent-and-optimisers/12-gradient-clipping.md)

## Regression models

- [Simple linear regression](06-regression-models/01-simple-linear-regression.md)
- [Multiple linear regression](06-regression-models/02-multiple-linear-regression.md)
- [Checking a linear regression](06-regression-models/03-checking-a-linear-regression.md)
- [Polynomial regression](06-regression-models/04-polynomial-regression.md)
- [Ridge regression (L2)](06-regression-models/05-ridge-regression-l2.md)
- [Lasso regression (L1)](06-regression-models/06-lasso-regression-l1.md)
- [Elastic net](06-regression-models/07-elastic-net.md)
- [Robust and quantile regression](06-regression-models/08-robust-and-quantile-regression.md)
- [Bayesian linear regression](06-regression-models/09-bayesian-linear-regression.md)
- [Logistic regression](06-regression-models/10-logistic-regression.md)
- [Multinomial regression](06-regression-models/11-multinomial-regression.md)
- [Ordinal regression](06-regression-models/12-ordinal-regression.md)
- [Generalised linear models](06-regression-models/13-generalised-linear-models.md)
- [Poisson regression](06-regression-models/14-poisson-regression.md)
- [Negative binomial and zero-inflated regression](06-regression-models/15-negative-binomial-and-zero-inflated-regression.md)

## Neighbours, probability and margins

- [Distance measures](07-neighbours-probability-and-margins/01-distance-measures.md)
- [K-nearest neighbours](07-neighbours-probability-and-margins/02-k-nearest-neighbours.md)
- [Naive Bayes](07-neighbours-probability-and-margins/03-naive-bayes.md)
- [Discriminant analysis](07-neighbours-probability-and-margins/04-discriminant-analysis.md)
- [Support vector machine: the widest street](07-neighbours-probability-and-margins/05-support-vector-machine-the-widest-street.md)
- [Support vector machine: soft margin](07-neighbours-probability-and-margins/06-support-vector-machine-soft-margin.md)
- [Kernels](07-neighbours-probability-and-margins/07-kernels.md)
- [Support vector regression and multi-class SVM](07-neighbours-probability-and-margins/08-support-vector-regression-and-multi-class-svm.md)

## Trees and ensembles

- [How a split is chosen](08-trees-and-ensembles/01-how-a-split-is-chosen.md)
- [Decision tree for classification](08-trees-and-ensembles/02-decision-tree-for-classification.md)
- [Regression tree](08-trees-and-ensembles/03-regression-tree.md)
- [Pruning](08-trees-and-ensembles/04-pruning.md)
- [Bagging](08-trees-and-ensembles/05-bagging.md)
- [Random forest](08-trees-and-ensembles/06-random-forest.md)
- [AdaBoost](08-trees-and-ensembles/07-adaboost.md)
- [Gradient boosting](08-trees-and-ensembles/08-gradient-boosting.md)
- [XGBoost](08-trees-and-ensembles/09-xgboost.md)
- [LightGBM and CatBoost](08-trees-and-ensembles/10-lightgbm-and-catboost.md)
- [Voting and averaging](08-trees-and-ensembles/11-voting-and-averaging.md)
- [Stacking and blending](08-trees-and-ensembles/12-stacking-and-blending.md)

## Clustering, reduction and patterns

- [Hierarchical clustering](09-clustering-reduction-and-patterns/01-hierarchical-clustering.md)
- [K-means](09-clustering-reduction-and-patterns/02-k-means.md)
- [K-medoids and k-modes](09-clustering-reduction-and-patterns/03-k-medoids-and-k-modes.md)
- [DBSCAN](09-clustering-reduction-and-patterns/04-dbscan.md)
- [Gaussian mixture and the EM algorithm](09-clustering-reduction-and-patterns/05-gaussian-mixture-and-the-em-algorithm.md)
- [Mean shift and spectral clustering](09-clustering-reduction-and-patterns/06-mean-shift-and-spectral-clustering.md)
- [Principal component analysis](09-clustering-reduction-and-patterns/07-principal-component-analysis.md)
- [Singular value decomposition](09-clustering-reduction-and-patterns/08-singular-value-decomposition.md)
- [t-SNE and UMAP](09-clustering-reduction-and-patterns/09-t-sne-and-umap.md)
- [ICA, NMF and factor analysis](09-clustering-reduction-and-patterns/10-ica-nmf-and-factor-analysis.md)
- [Self-organising map](09-clustering-reduction-and-patterns/11-self-organising-map.md)
- [Association rules](09-clustering-reduction-and-patterns/12-association-rules.md)
- [Anomaly detection](09-clustering-reduction-and-patterns/13-anomaly-detection.md)

## Recommendation and networks

- [Content-based recommendation](10-recommendation-and-networks/01-content-based-recommendation.md)
- [Collaborative filtering](10-recommendation-and-networks/02-collaborative-filtering.md)
- [Matrix factorisation](10-recommendation-and-networks/03-matrix-factorisation.md)
- [Networks and their centralities](10-recommendation-and-networks/04-networks-and-their-centralities.md)
- [PageRank, clustering coefficient and communities](10-recommendation-and-networks/05-pagerank-clustering-coefficient-and-communities.md)

## Text and topics

- [Preparing text](11-text-and-topics/01-preparing-text.md)
- [Bag of words and TF-IDF](11-text-and-topics/02-bag-of-words-and-tf-idf.md)
- [Tagging words](11-text-and-topics/03-tagging-words.md)
- [Sentiment and emotion scoring](11-text-and-topics/04-sentiment-and-emotion-scoring.md)
- [Text summarisation](11-text-and-topics/05-text-summarisation.md)
- [Latent semantic analysis](11-text-and-topics/06-latent-semantic-analysis.md)
- [Topic modelling with LDA](11-text-and-topics/07-topic-modelling-with-lda.md)
- [Word embeddings](11-text-and-topics/08-word-embeddings.md)

## Time series and survival

- [Parts of a time series](12-time-series-and-survival/01-parts-of-a-time-series.md)
- [Simple forecasts](12-time-series-and-survival/02-simple-forecasts.md)
- [Exponential smoothing](12-time-series-and-survival/03-exponential-smoothing.md)
- [Regression forecasts](12-time-series-and-survival/04-regression-forecasts.md)
- [Stationarity and differencing](12-time-series-and-survival/05-stationarity-and-differencing.md)
- [ACF and PACF](12-time-series-and-survival/06-acf-and-pacf.md)
- [AR, MA and ARMA](12-time-series-and-survival/07-ar-ma-and-arma.md)
- [ARIMA family](12-time-series-and-survival/08-arima-family.md)
- [Prophet](12-time-series-and-survival/09-prophet.md)
- [Kaplan-Meier survival curve](12-time-series-and-survival/10-kaplan-meier-survival-curve.md)
- [Cox proportional hazards](12-time-series-and-survival/11-cox-proportional-hazards.md)

## Neural network basics

- [One neuron and the perceptron](13-neural-network-basics/01-one-neuron-and-the-perceptron.md)
- [Multi-layer network: the forward pass](13-neural-network-basics/02-multi-layer-network-the-forward-pass.md)
- [Activations with an S shape](13-neural-network-basics/03-activations-with-an-s-shape.md)
- [The ReLU family](13-neural-network-basics/04-the-relu-family.md)
- [Output activations](13-neural-network-basics/05-output-activations.md)
- [Starting weights](13-neural-network-basics/06-starting-weights.md)
- [Building networks in code](13-neural-network-basics/07-building-networks-in-code.md)

## Backpropagation

- [Backpropagation through one neuron](14-backpropagation/01-backpropagation-through-one-neuron.md)
- [Backpropagation through a two-layer network](14-backpropagation/02-backpropagation-through-a-two-layer-network.md)
- [Backpropagation in matrix form](14-backpropagation/03-backpropagation-in-matrix-form.md)
- [Computational graphs and automatic differentiation](14-backpropagation/04-computational-graphs-and-automatic-differentiation.md)
- [Through softmax and cross-entropy](14-backpropagation/05-through-softmax-and-cross-entropy.md)
- [Through convolution and pooling](14-backpropagation/06-through-convolution-and-pooling.md)
- [Through time](14-backpropagation/07-through-time.md)
- [Through batch norm, dropout and skip connections](14-backpropagation/08-through-batch-norm-dropout-and-skip-connections.md)
- [Types of backpropagation and other ways to train](14-backpropagation/09-types-of-backpropagation-and-other-ways-to-train.md)
- [Vanishing and exploding gradients](14-backpropagation/10-vanishing-and-exploding-gradients.md)

## Training deep networks well

- [L1, L2 and weight decay](15-training-deep-networks-well/01-l1-l2-and-weight-decay.md)
- [Dropout](15-training-deep-networks-well/02-dropout.md)
- [Normalisation layers](15-training-deep-networks-well/03-normalisation-layers.md)
- [Early stopping and checkpoints](15-training-deep-networks-well/04-early-stopping-and-checkpoints.md)
- [Data augmentation](15-training-deep-networks-well/05-data-augmentation.md)
- [Skip connections](15-training-deep-networks-well/06-skip-connections.md)
- [Transfer learning and fine-tuning](15-training-deep-networks-well/07-transfer-learning-and-fine-tuning.md)

## Convolutional networks

- [Images as grids of numbers](16-convolutional-networks/01-images-as-grids-of-numbers.md)
- [Convolution](16-convolutional-networks/02-convolution.md)
- [Padding, stride, dilation and output size](16-convolutional-networks/03-padding-stride-dilation-and-output-size.md)
- [Pooling](16-convolutional-networks/04-pooling.md)
- [Transposed convolution and upsampling](16-convolutional-networks/05-transposed-convolution-and-upsampling.md)
- [Types of convolution](16-convolutional-networks/06-types-of-convolution.md)
- [A full CNN, traced end to end](16-convolutional-networks/07-a-full-cnn-traced-end-to-end.md)
- [Well-known CNN designs](16-convolutional-networks/08-well-known-cnn-designs.md)
- [Object detection](16-convolutional-networks/09-object-detection.md)
- [Image segmentation](16-convolutional-networks/10-image-segmentation.md)

## Recurrent networks and sequences

- [Embedding layers](17-recurrent-networks-and-sequences/01-embedding-layers.md)
- [Simple RNN](17-recurrent-networks-and-sequences/02-simple-rnn.md)
- [LSTM](17-recurrent-networks-and-sequences/03-lstm.md)
- [GRU](17-recurrent-networks-and-sequences/04-gru.md)
- [Bidirectional and stacked RNNs](17-recurrent-networks-and-sequences/05-bidirectional-and-stacked-rnns.md)
- [Encoder-decoder](17-recurrent-networks-and-sequences/06-encoder-decoder.md)
- [Attention on RNNs](17-recurrent-networks-and-sequences/07-attention-on-rnns.md)

## Transformers and language models

- [Self-attention](18-transformers-and-language-models/01-self-attention.md)
- [Multi-head, masked and cross-attention](18-transformers-and-language-models/02-multi-head-masked-and-cross-attention.md)
- [Position information](18-transformers-and-language-models/03-position-information.md)
- [The full transformer](18-transformers-and-language-models/04-the-full-transformer.md)
- [Subword tokenization](18-transformers-and-language-models/05-subword-tokenization.md)
- [BERT](18-transformers-and-language-models/06-bert.md)
- [GPT-2 and text generation](18-transformers-and-language-models/07-gpt-2-and-text-generation.md)
- [T5](18-transformers-and-language-models/08-t5.md)
- [Fine-tuning large models](18-transformers-and-language-models/09-fine-tuning-large-models.md)
- [Retrieval-augmented generation](18-transformers-and-language-models/10-retrieval-augmented-generation.md)
- [Chatbots with Rasa](18-transformers-and-language-models/11-chatbots-with-rasa.md)
- [Vision transformer](18-transformers-and-language-models/12-vision-transformer.md)

## Models that create data

- [Autoencoder](19-models-that-create-data/01-autoencoder.md)
- [Denoising, sparse and contractive autoencoders](19-models-that-create-data/02-denoising-sparse-and-contractive-autoencoders.md)
- [Autoencoder for anomaly detection](19-models-that-create-data/03-autoencoder-for-anomaly-detection.md)
- [Variational autoencoder](19-models-that-create-data/04-variational-autoencoder.md)
- [GAN](19-models-that-create-data/05-gan.md)
- [Types of GAN](19-models-that-create-data/06-types-of-gan.md)
- [Diffusion models](19-models-that-create-data/07-diffusion-models.md)
- [Boltzmann machines and normalizing flows](19-models-that-create-data/08-boltzmann-machines-and-normalizing-flows.md)

## Reinforcement learning

- [Agent, states, actions and rewards](20-reinforcement-learning/01-agent-states-actions-and-rewards.md)
- [Explore or exploit](20-reinforcement-learning/02-explore-or-exploit.md)
- [Value functions and the Bellman equation](20-reinforcement-learning/03-value-functions-and-the-bellman-equation.md)
- [Monte Carlo and temporal difference learning](20-reinforcement-learning/04-monte-carlo-and-temporal-difference-learning.md)
- [Q-learning](20-reinforcement-learning/05-q-learning.md)
- [SARSA and expected SARSA](20-reinforcement-learning/06-sarsa-and-expected-sarsa.md)
- [Deep Q-network](20-reinforcement-learning/07-deep-q-network.md)
- [Policy gradient](20-reinforcement-learning/08-policy-gradient.md)
- [Actor-critic family](20-reinforcement-learning/09-actor-critic-family.md)

## Speech

- [Sound as numbers](21-speech/01-sound-as-numbers.md)
- [Fourier transform and spectrogram](21-speech/02-fourier-transform-and-spectrogram.md)
- [Mel scale and MFCC](21-speech/03-mel-scale-and-mfcc.md)
- [CTC](21-speech/04-ctc.md)
- [wav2vec 2.0](21-speech/05-wav2vec-2-0.md)

## Explaining models, AutoML and graph networks

- [Feature importance](22-explaining-models-automl-and-graph-networks/01-feature-importance.md)
- [LIME](22-explaining-models-automl-and-graph-networks/02-lime.md)
- [SHAP](22-explaining-models-automl-and-graph-networks/03-shap.md)
- [Explaining neural networks](22-explaining-models-automl-and-graph-networks/04-explaining-neural-networks.md)
- [AutoML](22-explaining-models-automl-and-graph-networks/05-automl.md)
- [Graph neural networks](22-explaining-models-automl-and-graph-networks/06-graph-neural-networks.md)

## Running the code

You need Python 3.9 or later.

```
pip install -r requirements.txt
python code/run_all.py
```

Each code file prints one line for each check, starting with PASS.

The file `code/tinynet.py` is a small neural network written in NumPy. The walkthroughs on training deep networks well all use it, so each idea is tested on the same network.

The file `code/gridworld.py` holds the small map of rooms used across the reinforcement learning walkthroughs: its size, the goal, trap and wall, and the rule for moving.

The neural network walkthroughs also show short examples in Keras, PyTorch, Hugging Face transformers and Rasa. Those library examples are not run by the code files; every number in the text comes from the NumPy code.

## Contributing and feedback

If a description is unclear, please say which heading, and whether you follow it as a picture or as a rule. Write to [ssugumar2001@gmail.com](mailto:ssugumar2001@gmail.com) or open an issue. Contributors should read the [writing guide](WRITING-GUIDE.md) first.

## Credits

- Research, method, direction and review: Sugumar S.
- Writing of the walkthroughs and the checking code: an AI assistant, following his method.
- Topic list: drawn from Sugumar S's [Comprehensive Data Science and Machine Learning Projects](https://github.com/SSugumar2/Comprehensive-Data-Science-and-Machine-Learning-Projects) and [Advanced AI and Deep Learning Projects Portfolio](https://github.com/SSugumar2/Advanced-AI-and-Deep-Learning-Projects-Portfolio). Only the topics were used; all examples are new.
- The open-source libraries used to check the numbers, and the original authors of every method explained here, are listed in [CREDITS.md](CREDITS.md).

## License

- Code: MIT, see [LICENSE](LICENSE)
- Written material: CC BY 4.0, see [LICENSE-CONTENT.md](LICENSE-CONTENT.md). When you reuse a walkthrough, credit Sugumar S and link to this repository.
