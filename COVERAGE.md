# Coverage

**224 walkthroughs are planned, in 23 categories. 224 are written.**

A written walkthrough has a link. The others are planned. One number is one walkthrough, and the types listed after the title are all taught inside it.

Press 2 to move between categories.

The topics were drawn from Sugumar S's [Comprehensive Data Science and Machine Learning Projects](https://github.com/SSugumar2/Comprehensive-Data-Science-and-Machine-Learning-Projects) and [Advanced AI and Deep Learning Projects Portfolio](https://github.com/SSugumar2/Advanced-AI-and-Deep-Learning-Projects-Portfolio), with missing topics added. See [CREDITS.md](CREDITS.md).

## Category 0: Foundations

21 of 21 written. These files set the shared language. Every later walkthrough depends on them.

1. [How to read these walkthroughs](00-foundations/01-how-to-read-these-walkthroughs.md): the sections, screen reader settings, studying by picture or by rule
2. [The graph picture in your mind](00-foundations/02-the-graph-picture-in-your-mind.md): axes, origin, scale, coordinates, the four quadrants and when we reach them, common shapes
3. [The graph language](00-foundations/03-the-graph-language.md): bar graphs, histograms, box plots, scatter plots, heat maps, 3D surfaces, contour maps, log scale
4. [Reading equations](00-foundations/04-reading-equations.md): subscripts, powers, hats and bars, sum and product signs, Greek letters by name, moving terms across an equation, writing LaTeX
5. [Functions and their shapes](00-foundations/05-functions-and-their-shapes.md): straight, quadratic, polynomial, exponential, logarithm, S-shaped and piecewise functions
6. [Powers, the number e, and logarithms](00-foundations/06-powers-e-and-logarithms.md): log rules, why loss functions use logs
7. [Derivatives by the nudge test](00-foundations/07-derivatives-by-the-nudge-test.md): power, sum, product and quotient rules; second derivative as the change of the slope
8. [The chain rule](00-foundations/08-the-chain-rule.md): one link, many links, branching paths
9. [Partial derivatives and gradients](00-foundations/09-partial-derivatives-and-gradients.md): gradient vector, Jacobian, Hessian
10. [Vectors](00-foundations/10-vectors.md): length, L1, L2 and max norms, dot product, angle and cosine
11. [Matrices](00-foundations/11-matrices.md): shapes, multiplication, transpose, identity, inverse, determinant, rank
12. [Eigenvalues and eigenvectors](00-foundations/12-eigenvalues-and-eigenvectors.md): directions that a matrix only stretches
13. [Tensors and shapes](00-foundations/13-tensors-and-shapes.md): batches, broadcasting, keeping a shape list
14. [Describing data with numbers](00-foundations/14-describing-data-with-numbers.md): mean, median, mode, variance, standard deviation, quartiles, skewness, kurtosis
15. [Covariance and correlation](00-foundations/15-covariance-and-correlation.md): Pearson, Spearman, correlation heat map as a list
16. [Probability by counting people](00-foundations/16-probability-by-counting.md): joint, conditional, independence, Bayes rule, expected value
17. [Probability distributions](00-foundations/17-probability-distributions.md): Bernoulli, binomial, Poisson, uniform, normal, exponential, t, chi-square, F
18. [Maximum likelihood and maximum a posteriori](00-foundations/18-maximum-likelihood.md): where most loss functions come from
19. [Information](00-foundations/19-information.md): entropy, cross-entropy, KL divergence, Jensen-Shannon divergence, mutual information
20. [The shape of a cost surface](00-foundations/20-the-shape-of-a-cost-surface.md): convex and non-convex, local and global minimum, saddle point, plateau, ravine
21. [Optimising with limits](00-foundations/21-optimising-with-limits.md): Lagrange multipliers and KKT conditions

## Category 1: Data preparation

11 of 11 written. Small tables of 5 to 8 rows, shown before and after each change.

22. [Types of learning and the project steps](01-data-preparation/01-types-of-learning-and-the-project-steps.md): supervised, unsupervised, semi-supervised, self-supervised, reinforcement; CRISP-ML(Q)
23. [Missing values](01-data-preparation/02-missing-values.md): mean, median, mode, constant and KNN filling
24. [Outliers](01-data-preparation/03-outliers.md): interquartile range, z-score, Winsorizing, trimming
25. [Scaling](01-data-preparation/04-scaling.md): min-max, standard, robust, max-absolute, unit length
26. [Turning categories into numbers](01-data-preparation/05-turning-categories-into-numbers.md): label, ordinal, one-hot, dummy trap, target encoding
27. [Changing the shape of a column](01-data-preparation/06-changing-the-shape-of-a-column.md): log, square root, Box-Cox, Yeo-Johnson, polynomial features
28. [Unequal classes](01-data-preparation/07-unequal-classes.md): random over-sampling, under-sampling, SMOTE, class weights
29. [Choosing features](01-data-preparation/08-choosing-features.md): filter, wrapper, embedded methods; recursive feature elimination; SelectFromModel
30. [Splitting and cross-validation](01-data-preparation/09-splitting-and-cross-validation.md): hold-out, k-fold, stratified, leave-one-out, time series split, data leakage
31. [Searching for settings](01-data-preparation/10-searching-for-settings.md): grid, random and Bayesian search
32. [Underfitting, overfitting, bias and variance](01-data-preparation/11-underfitting-overfitting-bias-and-variance.md): learning curves and validation curves

## Category 2: Statistics and hypothesis tests

9 of 9 written. A bell curve becomes 100 people standing in order. An area under the curve becomes a count of people.

33. [Sampling and the central limit theorem](02-statistics-and-hypothesis-tests/01-sampling-and-the-central-limit-theorem.md): standard error
34. [Confidence intervals](02-statistics-and-hypothesis-tests/02-confidence-intervals.md): z, t, proportion, sample size, margin of error
35. [The logic of a hypothesis test](02-statistics-and-hypothesis-tests/03-the-logic-of-a-hypothesis-test.md): null and alternative, p-value, type 1 and type 2 errors, power, one-tailed and two-tailed
36. [Checking assumptions](02-statistics-and-hypothesis-tests/04-checking-assumptions.md): Shapiro-Wilk, Q-Q plot, Levene test
37. [Tests for means and proportions](02-statistics-and-hypothesis-tests/05-tests-for-means-and-proportions.md): one-sample z, one-proportion and two-proportion z
38. [t tests](02-statistics-and-hypothesis-tests/06-t-tests.md): one-sample, two-sample, Welch, paired
39. [ANOVA](02-statistics-and-hypothesis-tests/07-anova.md): one-way, F value, two-way in brief
40. [Chi-square test](02-statistics-and-hypothesis-tests/08-chi-square-test.md): independence and goodness of fit
41. [Tests without the normal assumption](02-statistics-and-hypothesis-tests/09-tests-without-the-normal-assumption.md): Mann-Whitney, Mood median, Wilcoxon, Kruskal-Wallis

## Category 3: Loss and cost functions

11 of 11 written. Each loss is a curve, given by coordinates. Two losses are compared at the same x, by the gap between them.

42. [Loss, cost and objective](03-loss-and-cost-functions/01-loss-cost-and-objective.md): one example, the average, and the average plus a penalty
43. [Squared losses](03-loss-and-cost-functions/02-squared-losses.md): squared error, MSE, RMSE, mean squared log error
44. [Absolute losses](03-loss-and-cost-functions/03-absolute-losses.md): MAE, quantile (pinball) loss
45. [In-between losses](03-loss-and-cost-functions/04-in-between-losses.md): Huber, smooth L1, log-cosh
46. [Binary cross-entropy](03-loss-and-cost-functions/05-binary-cross-entropy.md): derived from likelihood; with logits
47. [Categorical cross-entropy](03-loss-and-cost-functions/06-categorical-cross-entropy.md): one-hot and sparse forms, negative log-likelihood, label smoothing
48. [Losses for unequal classes](03-loss-and-cost-functions/07-losses-for-unequal-classes.md): weighted cross-entropy, focal loss, Dice loss
49. [Margin losses](03-loss-and-cost-functions/08-margin-losses.md): hinge, squared hinge
50. [Losses between distributions](03-loss-and-cost-functions/09-losses-between-distributions.md): KL, Jensen-Shannon, Wasserstein
51. [Losses on distances](03-loss-and-cost-functions/10-losses-on-distances.md): contrastive, triplet, cosine, InfoNCE
52. [Count losses](03-loss-and-cost-functions/11-count-losses.md): Poisson and negative binomial likelihood

## Category 4: Measuring a model

7 of 7 written. Counts first, then the curve by coordinates.

53. [Regression metrics](04-measuring-a-model/01-regression-metrics.md): MAE, MSE, RMSE, MAPE, R squared, adjusted R squared, AIC and BIC
54. [Confusion matrix metrics](04-measuring-a-model/02-confusion-matrix-metrics.md): accuracy, precision, recall, specificity, F1, F-beta, balanced accuracy, kappa, MCC
55. [ROC curve and AUC](04-measuring-a-model/03-roc-curve-and-auc.md): built one person at a time; threshold choice
56. [Precision-recall curve](04-measuring-a-model/04-precision-recall-curve.md): average precision; when it is better than ROC; log loss and calibration
57. [Metrics for many classes](04-measuring-a-model/05-metrics-for-many-classes.md): macro, micro, weighted, top-k
58. [Clustering metrics](04-measuring-a-model/06-clustering-metrics.md): inertia and elbow, silhouette, Calinski-Harabasz, Davies-Bouldin, adjusted Rand
59. [Text and speech metrics](04-measuring-a-model/07-text-and-speech-metrics.md): perplexity, BLEU, ROUGE, word error rate, topic coherence

## Category 5: Gradient descent and optimisers

12 of 12 written. The slope at the present place, then a table of the state after every step. All optimisers start from the same place on the same valley, so they can be compared.

60. [Gradient descent with one knob, then two](05-gradient-descent-and-optimisers/01-gradient-descent-with-one-knob-then-two.md): update rule, stopping, when it converges
61. [Gradient descent by amount of data](05-gradient-descent-and-optimisers/02-gradient-descent-by-amount-of-data.md): batch, stochastic, mini-batch; epoch, batch and iteration; gradient accumulation
62. [The learning rate](05-gradient-descent-and-optimisers/03-the-learning-rate.md): too small, right, too large
63. [Learning rate schedules](05-gradient-descent-and-optimisers/04-learning-rate-schedules.md): step, exponential, cosine, warm-up, cyclical, one-cycle, reduce on plateau
64. [Momentum](05-gradient-descent-and-optimisers/05-momentum.md): classical momentum, Nesterov
65. [AdaGrad and AdaDelta](05-gradient-descent-and-optimisers/06-adagrad-and-adadelta.md): a separate step size for every knob
66. [RMSprop](05-gradient-descent-and-optimisers/07-rmsprop.md): a fading memory of squared gradients
67. [Adam](05-gradient-descent-and-optimisers/08-adam.md): both memories, bias correction, full numeric trace
68. [The Adam family](05-gradient-descent-and-optimisers/09-the-adam-family.md): AdamW, AMSGrad, AdaMax, Nadam
69. [Coordinate, subgradient, proximal and projected descent](05-gradient-descent-and-optimisers/10-coordinate-subgradient-proximal-and-projected-descent.md): how lasso is solved at its corner
70. [Second-order methods](05-gradient-descent-and-optimisers/11-second-order-methods.md): Newton, quasi-Newton, BFGS, L-BFGS, Newton-CG, conjugate gradient, natural gradient
71. [Gradient clipping](05-gradient-descent-and-optimisers/12-gradient-clipping.md): by value, by norm

## Category 6: Regression models

15 of 15 written. The line, by coordinates. With two inputs, the line becomes a tilted flat surface.

72. [Simple linear regression](06-regression-models/01-simple-linear-regression.md): line, slope, intercept, cost, gradient, exact formula
73. [Multiple linear regression](06-regression-models/02-multiple-linear-regression.md): tilted flat surface, matrix form, normal equation, reading each coefficient
74. [Checking a linear regression](06-regression-models/03-checking-a-linear-regression.md): residual plots, VIF, leverage, Cook's distance, the usual assumptions
75. [Polynomial regression](06-regression-models/04-polynomial-regression.md): bending the line; degree and overfitting
76. [Ridge regression (L2)](06-regression-models/05-ridge-regression-l2.md): penalty, shrinking, derivation
77. [Lasso regression (L1)](06-regression-models/06-lasso-regression-l1.md): why some slopes become exactly 0
78. [Elastic net](06-regression-models/07-elastic-net.md): mixing L1 and L2
79. [Robust and quantile regression](06-regression-models/08-robust-and-quantile-regression.md): Huber regression, RANSAC, quantile lines
80. [Bayesian linear regression](06-regression-models/09-bayesian-linear-regression.md): a spread of lines in place of one line
81. [Logistic regression](06-regression-models/10-logistic-regression.md): sigmoid, odds, log-odds, decision boundary, full derivation
82. [Multinomial regression](06-regression-models/11-multinomial-regression.md): softmax, one-vs-rest, one-vs-one
83. [Ordinal regression](06-regression-models/12-ordinal-regression.md): ordered classes, cut points
84. [Generalised linear models](06-regression-models/13-generalised-linear-models.md): link functions: one frame for linear, logistic and count models
85. [Poisson regression](06-regression-models/14-poisson-regression.md): counts, log link
86. [Negative binomial and zero-inflated regression](06-regression-models/15-negative-binomial-and-zero-inflated-regression.md): when counts spread too much, or have too many zeros

## Category 7: Neighbours, probability and margins

8 of 8 written. Named people standing in a room. Distances are listed, and a boundary is a rule you test, not a drawn line.

87. [Distance measures](07-neighbours-probability-and-margins/01-distance-measures.md): Euclidean, Manhattan, Minkowski, Chebyshev, Hamming, cosine, Jaccard, Mahalanobis
88. [K-nearest neighbours](07-neighbours-probability-and-margins/02-k-nearest-neighbours.md): classification, regression, weighted votes, choosing k, curse of dimensionality
89. [Naive Bayes](07-neighbours-probability-and-margins/03-naive-bayes.md): Gaussian, multinomial, Bernoulli, complement; Laplace smoothing; working in logs
90. [Discriminant analysis](07-neighbours-probability-and-margins/04-discriminant-analysis.md): linear and quadratic
91. [Support vector machine: the widest street](07-neighbours-probability-and-margins/05-support-vector-machine-the-widest-street.md): hard margin, support vectors, derivation
92. [Support vector machine: soft margin](07-neighbours-probability-and-margins/06-support-vector-machine-soft-margin.md): C, slack, hinge loss, dual form
93. [Kernels](07-neighbours-probability-and-margins/07-kernels.md): linear, polynomial, RBF, sigmoid; gamma; the kernel trick by numbers
94. [Support vector regression and multi-class SVM](07-neighbours-probability-and-margins/08-support-vector-regression-and-multi-class-svm.md): epsilon tube, one-vs-rest, one-vs-one

## Category 8: Trees and ensembles

12 of 12 written. Trees are described as relationships, such as: node 1's left child is node 2. Every split is calculated.

95. [How a split is chosen](08-trees-and-ensembles/01-how-a-split-is-chosen.md): entropy, information gain, gain ratio, Gini, variance reduction
96. [Decision tree for classification](08-trees-and-ensembles/02-decision-tree-for-classification.md): ID3, C4.5, CART; full tree built by hand
97. [Regression tree](08-trees-and-ensembles/03-regression-tree.md): prediction as flat steps
98. [Pruning](08-trees-and-ensembles/04-pruning.md): pre-pruning, cost-complexity pruning
99. [Bagging](08-trees-and-ensembles/05-bagging.md): bootstrap samples, out-of-bag score
100. [Random forest](08-trees-and-ensembles/06-random-forest.md): random features, feature importance, extra trees
101. [AdaBoost](08-trees-and-ensembles/07-adaboost.md): sample weights, the say of each stump, derivation
102. [Gradient boosting](08-trees-and-ensembles/08-gradient-boosting.md): regression and classification; gradient descent on predictions
103. [XGBoost](08-trees-and-ensembles/09-xgboost.md): gradient and Hessian, gain, regularisation
104. [LightGBM and CatBoost](08-trees-and-ensembles/10-lightgbm-and-catboost.md): leaf-wise growth, histograms, ordered boosting
105. [Voting and averaging](08-trees-and-ensembles/11-voting-and-averaging.md): hard, soft, weighted
106. [Stacking and blending](08-trees-and-ensembles/12-stacking-and-blending.md): classifier and regressor, meta-model

## Category 9: Clustering, reduction and patterns

13 of 13 written. People in a room again. We say who joins whom, in order, and at what distance.

107. [Hierarchical clustering](09-clustering-reduction-and-patterns/01-hierarchical-clustering.md): agglomerative, divisive; single, complete, average, centroid and Ward linkage; the dendrogram as a nested list
108. [K-means](09-clustering-reduction-and-patterns/02-k-means.md): k-means++, mini-batch, choosing k, why the cost always falls
109. [K-medoids and k-modes](09-clustering-reduction-and-patterns/03-k-medoids-and-k-modes.md): when an average makes no sense
110. [DBSCAN](09-clustering-reduction-and-patterns/04-dbscan.md): core, border and noise points; OPTICS and HDBSCAN
111. [Gaussian mixture and the EM algorithm](09-clustering-reduction-and-patterns/05-gaussian-mixture-and-the-em-algorithm.md): soft membership, derivation
112. [Mean shift and spectral clustering](09-clustering-reduction-and-patterns/06-mean-shift-and-spectral-clustering.md): clusters by density peaks and by connections
113. [Principal component analysis](09-clustering-reduction-and-patterns/07-principal-component-analysis.md): directions of spread, explained variance, scree plot, derivation
114. [Singular value decomposition](09-clustering-reduction-and-patterns/08-singular-value-decomposition.md): full and truncated, link to PCA
115. [t-SNE and UMAP](09-clustering-reduction-and-patterns/09-t-sne-and-umap.md): neighbours kept, distances not
116. [ICA, NMF and factor analysis](09-clustering-reduction-and-patterns/10-ica-nmf-and-factor-analysis.md): separating mixed sources, parts that only add
117. [Self-organising map](09-clustering-reduction-and-patterns/11-self-organising-map.md): a grid of neurons that learns neighbours
118. [Association rules](09-clustering-reduction-and-patterns/12-association-rules.md): support, confidence, lift, leverage, conviction; Apriori, FP-growth
119. [Anomaly detection](09-clustering-reduction-and-patterns/13-anomaly-detection.md): isolation forest, local outlier factor, one-class SVM

## Category 10: Recommendation and networks

5 of 5 written. Tables of people and items; networks as lists of who is connected to whom.

120. [Content-based recommendation](10-recommendation-and-networks/01-content-based-recommendation.md): TF-IDF and cosine similarity
121. [Collaborative filtering](10-recommendation-and-networks/02-collaborative-filtering.md): user-based, item-based, missing ratings
122. [Matrix factorisation](10-recommendation-and-networks/03-matrix-factorisation.md): learned by gradient descent
123. [Networks and their centralities](10-recommendation-and-networks/04-networks-and-their-centralities.md): directed and undirected; degree, closeness, betweenness, eigenvector
124. [PageRank, clustering coefficient and communities](10-recommendation-and-networks/05-pagerank-clustering-coefficient-and-communities.md): a random walker's visits

## Category 11: Text and topics

8 of 8 written. Sentences as numbered lists of words.

125. [Preparing text](11-text-and-topics/01-preparing-text.md): tokenizers, stop words, stemming, lemmatization, n-grams
126. [Bag of words and TF-IDF](11-text-and-topics/02-bag-of-words-and-tf-idf.md): count vectors, document similarity
127. [Tagging words](11-text-and-topics/03-tagging-words.md): part of speech, named entities, word sense (Lesk), hidden Markov model and Viterbi
128. [Sentiment and emotion scoring](11-text-and-topics/04-sentiment-and-emotion-scoring.md): word lists, VADER rules
129. [Text summarisation](11-text-and-topics/05-text-summarisation.md): frequency-based, TextRank
130. [Latent semantic analysis](11-text-and-topics/06-latent-semantic-analysis.md): SVD on words and documents
131. [Topic modelling with LDA](11-text-and-topics/07-topic-modelling-with-lda.md): documents as mixtures of topics, Gibbs sampling, coherence
132. [Word embeddings](11-text-and-topics/08-word-embeddings.md): Word2Vec CBOW and skip-gram, negative sampling, GloVe, FastText

## Category 12: Time series and survival

11 of 11 written. The x axis is time, so the values are given one period at a time, quarter by quarter.

133. [Parts of a time series](12-time-series-and-survival/01-parts-of-a-time-series.md): level, trend, season, noise; additive and multiplicative
134. [Simple forecasts](12-time-series-and-survival/02-simple-forecasts.md): naive, seasonal naive, moving average
135. [Exponential smoothing](12-time-series-and-survival/03-exponential-smoothing.md): simple, Holt, Holt-Winters additive and multiplicative
136. [Regression forecasts](12-time-series-and-survival/04-regression-forecasts.md): linear, exponential and quadratic trend; additive and multiplicative season
137. [Stationarity and differencing](12-time-series-and-survival/05-stationarity-and-differencing.md): ADF test
138. [ACF and PACF](12-time-series-and-survival/06-acf-and-pacf.md): bar graphs read lag by lag
139. [AR, MA and ARMA](12-time-series-and-survival/07-ar-ma-and-arma.md): each one traced by hand
140. [ARIMA family](12-time-series-and-survival/08-arima-family.md): ARIMA, SARIMA, automatic order choice, forecasting on residuals
141. [Prophet](12-time-series-and-survival/09-prophet.md): trend, season and holidays added together
142. [Kaplan-Meier survival curve](12-time-series-and-survival/10-kaplan-meier-survival-curve.md): censoring, steps down, log-rank test
143. [Cox proportional hazards](12-time-series-and-survival/11-cox-proportional-hazards.md): hazard ratio, partial likelihood

## Category 13: Neural network basics

7 of 7 written. Layers are rooms of people. A wire has a name, such as 'wire from h1 to o1', and a weight.

144. [One neuron and the perceptron](13-neural-network-basics/01-one-neuron-and-the-perceptron.md): weighted sum, bias, learning rule, why XOR fails
145. [Multi-layer network: the forward pass](13-neural-network-basics/02-multi-layer-network-the-forward-pass.md): XOR solved; matrix form; shapes and parameter counts
146. [Activations with an S shape](13-neural-network-basics/03-activations-with-an-s-shape.md): step, sigmoid, tanh, hard sigmoid
147. [The ReLU family](13-neural-network-basics/04-the-relu-family.md): ReLU, Leaky ReLU, PReLU, ELU, SELU, GELU, Swish, softplus, Mish
148. [Output activations](13-neural-network-basics/05-output-activations.md): linear, sigmoid, softmax, log-softmax; which one goes with which loss
149. [Starting weights](13-neural-network-basics/06-starting-weights.md): zeros and why they fail, random, Xavier, He, orthogonal
150. [Building networks in code](13-neural-network-basics/07-building-networks-in-code.md): Keras Sequential, Functional and subclassing; PyTorch Sequential and Module

## Category 14: Backpropagation

10 of 10 written. Like a recursive call: values go in, gradients return. Every gradient is checked with the nudge test.

151. [Backpropagation through one neuron](14-backpropagation/01-backpropagation-through-one-neuron.md): the chain rule, one wire at a time
152. [Backpropagation through a two-layer network](14-backpropagation/02-backpropagation-through-a-two-layer-network.md): every weight, full numbers, one complete update
153. [Backpropagation in matrix form](14-backpropagation/03-backpropagation-in-matrix-form.md): the same network, shapes tracked, with a batch
154. [Computational graphs and automatic differentiation](14-backpropagation/04-computational-graphs-and-automatic-differentiation.md): forward mode, reverse mode, how PyTorch and TensorFlow do it
155. [Through softmax and cross-entropy](14-backpropagation/05-through-softmax-and-cross-entropy.md): why the answer is just prediction minus target
156. [Through convolution and pooling](14-backpropagation/06-through-convolution-and-pooling.md): shared weights add their gradients
157. [Through time](14-backpropagation/07-through-time.md): recurrent backpropagation, BPTT, truncated BPTT
158. [Through batch norm, dropout and skip connections](14-backpropagation/08-through-batch-norm-dropout-and-skip-connections.md): branches add, masks block
159. [Types of backpropagation and other ways to train](14-backpropagation/09-types-of-backpropagation-and-other-ways-to-train.md): static and recurrent; online and batch; numerical gradient check; straight-through estimator; feedback alignment
160. [Vanishing and exploding gradients](14-backpropagation/10-vanishing-and-exploding-gradients.md): multiplied many times; which cures work

## Category 15: Training deep networks well

7 of 7 written. The same small network, trained with and without each idea.

161. [L1, L2 and weight decay](15-training-deep-networks-well/01-l1-l2-and-weight-decay.md): how the update changes
162. [Dropout](15-training-deep-networks-well/02-dropout.md): training and prediction, inverted dropout
163. [Normalisation layers](15-training-deep-networks-well/03-normalisation-layers.md): batch, layer, instance, group, RMS norm
164. [Early stopping and checkpoints](15-training-deep-networks-well/04-early-stopping-and-checkpoints.md): two loss curves compared
165. [Data augmentation](15-training-deep-networks-well/05-data-augmentation.md): flip, shift, rotate, noise, mixup, cutout
166. [Skip connections](15-training-deep-networks-well/06-skip-connections.md): why very deep networks can learn
167. [Transfer learning and fine-tuning](15-training-deep-networks-well/07-transfer-learning-and-fine-tuning.md): freezing layers, small learning rates, knowledge distillation

## Category 16: Convolutional networks

10 of 10 written. Positions are (row, column), with a small window moving over the grid.

168. [Images as grids of numbers](16-convolutional-networks/01-images-as-grids-of-numbers.md): greyscale, colour channels, scaling pixels
169. [Convolution](16-convolutional-networks/02-convolution.md): 1D and 2D, kernels that find edges, many channels, many filters
170. [Padding, stride, dilation and output size](16-convolutional-networks/03-padding-stride-dilation-and-output-size.md): size formula, receptive field
171. [Pooling](16-convolutional-networks/04-pooling.md): max, average, global
172. [Transposed convolution and upsampling](16-convolutional-networks/05-transposed-convolution-and-upsampling.md): growing a grid
173. [Types of convolution](16-convolutional-networks/06-types-of-convolution.md): 1 by 1, grouped, depthwise separable
174. [A full CNN, traced end to end](16-convolutional-networks/07-a-full-cnn-traced-end-to-end.md): parameter counts at every layer
175. [Well-known CNN designs](16-convolutional-networks/08-well-known-cnn-designs.md): LeNet, AlexNet, VGG, Inception, ResNet, DenseNet, MobileNet, EfficientNet
176. [Object detection](16-convolutional-networks/09-object-detection.md): boxes, intersection over union, non-maximum suppression, R-CNN family, YOLO, SSD
177. [Image segmentation](16-convolutional-networks/10-image-segmentation.md): U-Net, Mask R-CNN

## Category 17: Recurrent networks and sequences

7 of 7 written. A notebook passed along a line of people. Gates say what fraction to keep.

178. [Embedding layers](17-recurrent-networks-and-sequences/01-embedding-layers.md): a table of word vectors that learns
179. [Simple RNN](17-recurrent-networks-and-sequences/02-simple-rnn.md): one-to-many, many-to-one, many-to-many; unrolled in time
180. [LSTM](17-recurrent-networks-and-sequences/03-lstm.md): forget, input and output gates; cell state; full numeric trace
181. [GRU](17-recurrent-networks-and-sequences/04-gru.md): update and reset gates; compared with LSTM
182. [Bidirectional and stacked RNNs](17-recurrent-networks-and-sequences/05-bidirectional-and-stacked-rnns.md): reading from both ends; 1D convolution on sequences
183. [Encoder-decoder](17-recurrent-networks-and-sequences/06-encoder-decoder.md): sequence to sequence, teacher forcing, beam search
184. [Attention on RNNs](17-recurrent-networks-and-sequences/07-attention-on-rnns.md): additive (Bahdanau) and multiplicative (Luong)

## Category 18: Transformers and language models

12 of 12 written. Each word asks a question to every other word. The answers are a table of shares that add up to 1.

185. [Self-attention](18-transformers-and-language-models/01-self-attention.md): query, key, value; scaling; full trace with 3 words
186. [Multi-head, masked and cross-attention](18-transformers-and-language-models/02-multi-head-masked-and-cross-attention.md): many questions at once; hiding the future
187. [Position information](18-transformers-and-language-models/03-position-information.md): sine and cosine, learned, relative, rotary
188. [The full transformer](18-transformers-and-language-models/04-the-full-transformer.md): encoder block, decoder block, residuals, layer norm, feed-forward
189. [Subword tokenization](18-transformers-and-language-models/05-subword-tokenization.md): byte-pair encoding, WordPiece, SentencePiece
190. [BERT](18-transformers-and-language-models/06-bert.md): masked words, next sentence, fine-tuning
191. [GPT-2 and text generation](18-transformers-and-language-models/07-gpt-2-and-text-generation.md): next-word training; greedy, beam, temperature, top-k, top-p
192. [T5](18-transformers-and-language-models/08-t5.md): every task as text to text, span filling
193. [Fine-tuning large models](18-transformers-and-language-models/09-fine-tuning-large-models.md): LoRA, adapters, instruction tuning, RLHF and DPO
194. [Retrieval-augmented generation](18-transformers-and-language-models/10-retrieval-augmented-generation.md): embedding search, chunks, adding context
195. [Chatbots with Rasa](18-transformers-and-language-models/11-chatbots-with-rasa.md): intents, entities, dialogue policy
196. [Vision transformer](18-transformers-and-language-models/12-vision-transformer.md): an image as a sentence of patches

## Category 19: Models that create data

8 of 8 written. Two players with a score table, or a squeeze and a rebuild.

197. [Autoencoder](19-models-that-create-data/01-autoencoder.md): undercomplete, deep, convolutional
198. [Denoising, sparse and contractive autoencoders](19-models-that-create-data/02-denoising-sparse-and-contractive-autoencoders.md): each type with its own loss
199. [Autoencoder for anomaly detection](19-models-that-create-data/03-autoencoder-for-anomaly-detection.md): error threshold
200. [Variational autoencoder](19-models-that-create-data/04-variational-autoencoder.md): mean and spread, sampling trick, reconstruction plus KL, derivation
201. [GAN](19-models-that-create-data/05-gan.md): generator and discriminator, min-max game, losses, mode collapse
202. [Types of GAN](19-models-that-create-data/06-types-of-gan.md): DCGAN, conditional, WGAN, WGAN-GP, CycleGAN, SRGAN, StyleGAN
203. [Diffusion models](19-models-that-create-data/07-diffusion-models.md): adding noise step by step, learning to remove it
204. [Boltzmann machines and normalizing flows](19-models-that-create-data/08-boltzmann-machines-and-normalizing-flows.md): energy of a state; reversible steps

## Category 20: Reinforcement learning

9 of 9 written. A map of rooms on a grid, and a score table that changes after every move.

205. [Agent, states, actions and rewards](20-reinforcement-learning/01-agent-states-actions-and-rewards.md): return, discount, policy, Markov decision process
206. [Explore or exploit](20-reinforcement-learning/02-explore-or-exploit.md): epsilon-greedy, UCB, Thompson sampling
207. [Value functions and the Bellman equation](20-reinforcement-learning/03-value-functions-and-the-bellman-equation.md): value iteration, policy iteration
208. [Monte Carlo and temporal difference learning](20-reinforcement-learning/04-monte-carlo-and-temporal-difference-learning.md): waiting for the end, or learning at every step
209. [Q-learning](20-reinforcement-learning/05-q-learning.md): full table trace
210. [SARSA and expected SARSA](20-reinforcement-learning/06-sarsa-and-expected-sarsa.md): compared with Q-learning on the same map
211. [Deep Q-network](20-reinforcement-learning/07-deep-q-network.md): replay memory, target network, double and dueling
212. [Policy gradient](20-reinforcement-learning/08-policy-gradient.md): REINFORCE, baseline, derivation
213. [Actor-critic family](20-reinforcement-learning/09-actor-critic-family.md): A2C, PPO, DDPG, SAC

## Category 21: Speech

5 of 5 written. Sound is a list of numbers over time, so blind learners can hear the same data the graph shows.

214. [Sound as numbers](21-speech/01-sound-as-numbers.md): sampling rate, resampling, loudness
215. [Fourier transform and spectrogram](21-speech/02-fourier-transform-and-spectrogram.md): which pitches are present, moment by moment
216. [Mel scale and MFCC](21-speech/03-mel-scale-and-mfcc.md): spacing pitches the way ears do
217. [CTC](21-speech/04-ctc.md): lining up sounds with letters, greedy decoding
218. [wav2vec 2.0](21-speech/05-wav2vec-2-0.md): self-supervised speech, then fine-tuning

## Category 22: Explaining models, AutoML and graph networks

6 of 6 written. Each explanation is a list of features with a share of the answer.

219. [Feature importance](22-explaining-models-automl-and-graph-networks/01-feature-importance.md): permutation importance, partial dependence, ICE
220. [LIME](22-explaining-models-automl-and-graph-networks/02-lime.md): a simple line fitted near one example
221. [SHAP](22-explaining-models-automl-and-graph-networks/03-shap.md): sharing a prize fairly between players; tree and kernel versions
222. [Explaining neural networks](22-explaining-models-automl-and-graph-networks/04-explaining-neural-networks.md): saliency, integrated gradients, Grad-CAM
223. [AutoML](22-explaining-models-automl-and-graph-networks/05-automl.md): TPOT, auto-sklearn, AutoKeras, neural architecture search
224. [Graph neural networks](22-explaining-models-automl-and-graph-networks/06-graph-neural-networks.md): messages between neighbours, GCN, GraphSAGE, GAT
